/* Achievability goals: the Desert Treasure I chain (Priest in Peril, Death Plateau, Waterfall Quest, Troll Stronghold, Temple of Ikov, The
   Dig Site, The Tourist Trap, Lost City, Desert Treasure I), Ancient Magicks, teleports and charges. Quest steps follow test_world_quest.c
   and the test_world_quest_*_e2e.c playthroughs; here every item comes from the world and every step is travelled to. */


/** The agent's live owned spawn of npc (a quest spawn), WORLD_NONE32 for none. */
static uint32_t owned_npc(uint16_t npc) {
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == (uint32_t)AI && W->owned[k].npc == npc) return W->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

static int step_ok(const char* what, int ok) {
    if (ok) return dv_note("%s", what), 1;
    char why[256];
    snprintf(why, sizeof(why), "%s", dv_why);
    return dv_fail("%s%s%s", what, why[0] ? ": " : "", why);
}

/** action, then up to 20 ticks for cond: one step. */
#define STEP_WAIT(what, action, cond)  \
    do {                               \
        STEP(what, action);            \
        UNTIL(cond, 20);               \
        STEP(what, cond);              \
    } while (0)

#define STEP(what, cond)                         \
    do {                                         \
        dv_why[0] = 0;                           \
        if (!step_ok(what, (cond))) return 0;    \
    } while (0)

/** Uses held obj on loc l (travelling next to it), then the dialogue through opts. */
static int use_loc(uint16_t obj, WorldLoc l, const char* const* opts, int n) {
    DV_TRY(go_loc(l, 1));
    wait_idle(20);
    if (!select_item(obj)) return dv_fail("cannot select %s", osrs_obj_gameval_name(obj));
    int c = loc_class(l, 1);
    if (!click(c)) return dv_fail("%s on loc %u masked", osrs_obj_gameval_name(obj), W->s->loc_def_cache_id[l.def]);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(opts, n) : 1;
}

/** Uses held obj on loc l from where the agent stands (an ap loc across water). */
static int use_here(uint16_t obj, WorldLoc l) {
    wait_idle(20);
    if (!select_item(obj)) return dv_fail("cannot select %s", osrs_obj_gameval_name(obj));
    if (!click(loc_class(l, 1))) return dv_fail("%s on loc %u masked here", osrs_obj_gameval_name(obj), W->s->loc_def_cache_id[l.def]);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(OPTS()) : 1;
}

/** Uses held obj on npc spawn i (travelling to it), then the dialogue through opts. */
static int use_npc(uint16_t obj, uint32_t i, const char* const* opts, int n) {
    if (i < W->s->npc_spawn_count) DV_TRY(go_npc(i));
    wait_idle(20);
    if (!select_item(obj)) return dv_fail("cannot select %s", osrs_obj_gameval_name(obj));
    if (!click(npc_class(i, 1))) return dv_fail("%s on npc spawn %u masked", osrs_obj_gameval_name(obj), i);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(opts, n) : 1;
}

#define USE_LOC(obj, l, ...) use_loc(obj, l, OPTS(__VA_ARGS__))
#define USE_NPC(obj, i, ...) use_npc(obj, i, OPTS(__VA_ARGS__))

/** Talk-to npc spawn i from where the agent stands (an npc behind bars answers in ap range), then the dialogue. */
static int talk_here(uint32_t i, const char* const* opts, int n) {
    wait_idle(20);
    int c = npc_class(i, 1);
    for (int k = 0; k < 6 && !c; k++) tick(), c = npc_class(i, 1);
    if (!click(c)) return dv_fail("Talk-to npc spawn %u masked or not in view", i);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(opts, n) : 1;
}

#define TALK_HERE(i, ...) talk_here(i, OPTS(__VA_ARGS__))

/** Banks every held obj but coins (keep lists objs to keep as well). */
static OSRS_THREAD_LOCAL const uint16_t* dv_keep;
static int keep_listed(uint16_t obj) {
    if (obj == COINS) return 1;
    for (const uint16_t* k = dv_keep; k && *k; k++)
        if (*k == obj) return 1;
    return 0;
}

static int bank_except(const uint16_t* keep) {
    dv_keep = keep;
    DV_TRY(bank_all_but(keep_listed));
    close_modal();
    return 1;
}

/** Holds n of obj, bought on the GE (shops for trout and bread are far or in the Warriors' Guild), earned and offered again (3 rounds)
    when a death on the way took the coins. */
static int ge_get(uint16_t obj, uint32_t n) {
    if (held(obj) >= n) return 1;
    uint16_t item = wm_item_of_obj(obj);
    if (item == WM_NO_ITEM) return dv_fail("%s is not GE tradeable", osrs_obj_gameval_name(obj));
    if (dv_cramped(obj, n)) DV_TRY(dv_make_room(obj, n));
    for (int round = 0; round < 3 && held(obj) < n; round++) {
        uint32_t d0 = W->tally[AI].deaths;
        DV_TRY(earn_ge(dv_ge_price(item, 0), n - held(obj)));
        if (!ge_offer(obj, n - held(obj), 0, 0) && W->tally[AI].deaths == d0) return 0;
        close_modal();
    }
    return held(obj) >= n ? 1 : dv_fail("bought %u %s of %u", held(obj), osrs_obj_gameval_name(obj), n);
}

/** Holds n trout. */
static int food(uint32_t n) { return ge_get(obj_named("trout"), n); }

/** Opens quest door l (its op 1) when the engine travel graph has no route to within 1 of (x, y, plane) from here. */
static int enter_via(WorldLoc l, int x, int y, int plane) {
    uint32_t path[256], cost;
    nv_goal_r = 1;
    int n = nav_route(tile_of(x, y, plane), path, 256, &cost);
    nv_goal_r = 3;
    return n >= 0 || LOC_OP(l, 1);
}


/** Drinks a dose of the potion named "<n>dose<kind>" with the most doses held, through the DRINK head (waits out a food or potion delay). */
static int drink(const char* kind) {
    char name[64];
    int s = -1;
    for (int n = 4; n >= 1 && s < 0; n--) snprintf(name, sizeof(name), "%ddose%s", n, kind), s = inv_slot(obj_named(name));
    if (s < 0) return dv_fail("no %s potion", kind);
    UNTIL(mask()[WMASK_DRINK + 1 + s], 10);
    if (!mask()[WMASK_DRINK + 1 + s]) return dv_fail("cannot drink %s", name);
    act[WHEAD_DRINK] = 1 + s;
    tick();
    return 1;
}

/* ---- melee readiness ---- */

static const char* const DV_SCIMS[] = {"rune_scimitar", "adamant_scimitar", "mithril_scimitar", "steel_scimitar", "iron_scimitar"};
static const int DV_SCIM_LEVEL[] = {40, 30, 20, 5, 1};

/** Wears the best scimitar the Attack level wields (bought on the GE or in a shop). */
static int best_scimitar(void) {
    for (int k = 0; k < 5; k++) {
        uint16_t s = obj_named(DV_SCIMS[k]);
        if (AG->p.base[OSRS_SKILL_ATTACK] < DV_SCIM_LEVEL[k]) continue;
        return AG->worn.obj[osrs_obj_equip(s)->wearpos[0]] == s || (get(s, 1) && wear(s));
    }
    return 1;
}

/** Every obj of a NULL-ended set got (get) and worn. */
static int wear_set(const char* const* set) {
    for (; *set; set++) {
        uint16_t o = obj_named(*set);
        if (AG->worn.obj[osrs_obj_equip(o)->wearpos[0]] == o) continue;
        DV_TRY(get(o, 1) && wear(o));
    }
    return 1;
}

static const char* const DV_RUNE_SET[] = {"rune_full_helm", "rune_chainbody", "rune_platelegs", "rune_kiteshield", "amulet_of_power", NULL};

/** With Defence 40: rune full helm, chainbody (the platebody needs Dragon Slayer I), platelegs, kiteshield and an amulet of power. */
static int armour_up(void) { return AG->p.base[OSRS_SKILL_DEFENCE] < 40 || wear_set(DV_RUNE_SET); }

static OSRS_THREAD_LOCAL uint32_t mr_banned[64], mr_n_banned;

/** A cow not left out after a fight that never landed an attack (behind a fence). */
static int mr_cow(uint32_t i) {
    for (uint32_t k = 0; k < mr_n_banned && k < 64; k++)
        if (mr_banned[k] == i) return 0;
    return is_cow(i);
}

/** Attack, Strength and Defence to level on cows (the lowest skill first, by its stance), their hides sold on the GE whenever the inventory
    fills, the best scimitar bought as the Attack level allows; then n_food trout held. */
static int melee_ready(int level, uint32_t n_food) {
    static const OsrsSkill sk[3] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE};
    static const int st[3] = {0, 1, 3};
    uint16_t hide = obj_named("cow_hide"), sword = obj_named("bronze_sword");
    if (held(sword) && AG->worn.obj[osrs_obj_equip(sword)->wearpos[0]] == OSRS_OBJ_NONE) DV_TRY(wear(sword));
    int scim_at = -1;
    for (;;) {
        int low = 0;
        for (int k = 1; k < 3; k++)
            if (AG->p.base[sk[k]] < AG->p.base[sk[low]]) low = k;
        if (AG->p.base[sk[low]] >= level) break;
        if (!osrs_obj_inv_free_slots(&AG->inv)) {
            DV_TRY(ge_offer(hide, 0, 1, 0));
            close_modal();
        }
        if (AG->p.base[OSRS_SKILL_ATTACK] / 10 != scim_at && coins() >= 2000) {
            DV_TRY(best_scimitar());
            scim_at = AG->p.base[OSRS_SKILL_ATTACK] / 10;
        }
        if (!stance(st[low])) stance(2);
        rest();
        uint32_t cow = pick_prey(1, 5, mr_cow);
        if (cow == WORLD_NONE32) return dv_fail("no cow to kill");
        if (fight(cow, 600)) take(hide, 15);
        else if (!strncmp(dv_why, "no attack", 9)) mr_banned[mr_n_banned++ % 64] = cow;
        dv_why[0] = 0;
    }
    DV_TRY(best_scimitar());
    return food(n_food);
}

/* ---- Priest in Peril ---- */

/** Out of the Paterdomus temple through its door when inside (an attacker fought and the door clicked again while still inside). */
static int pip_out(void) {
    if (AG->p.y > 9000 || AG->p.x < 3409 || AG->p.x > 3420 || AG->p.y < 3482 || AG->p.y > 3497) return 1;
    DV_TRY(go(3409, 3489, 0, 1));
    for (int k = 0; k < 3 && AG->p.x > 3408; k++) {
        if (attacker() != WORLD_NONE32) DV_TRY(fight(attacker(), 600));
        DV_TRY(LOC_OP(loc_near(3489, 3408, 3489, 0), 1));
    }
    return AG->p.x <= 3408 || dv_fail("the temple door left the agent at %d,%d (message %u)", AG->p.x, AG->p.y, AG->message);
}

/** From the dungeon or the mausoleum back out of the mausoleum gate and the gate past the dog room. */
static int pip_dungeon_out(void) {
    if (AG->p.y > 9000 && AG->p.x >= 3432) DV_TRY(LOC_OP(loc_near(3445, 3431, 9897, 0), 1) && AG->p.x <= 3431);
    if (AG->p.y > 9000 && nav_route(tile_of(3405, 9902, 0), (uint32_t[256]){0}, 256, (uint32_t[1]){0}) < 0)
        DV_TRY(LOC_OP(loc_near(3444, 3405, 9895, 0), 1) && AG->p.y >= 9895);
    return 1;
}

/** From anywhere: up from the dungeon, into the temple, up to Drezel's cell (3415, 3489, 2). */
static int pip_cell(void) {
    DV_TRY(pip_dungeon_out());
    if (AG->p.y > 9000) DV_TRY(go(3405, 3505, 0, 2));
    if (AG->plane == 0 && AG->p.x <= 3408) DV_TRY(LOC_OP(loc_near(3489, 3408, 3489, 0), 1) && AG->p.x >= 3409);
    return go(3415, 3489, 2, 0);
}

/** From anywhere: out of the temple, the trapdoor north of it, the gate past the dog room, the mausoleum gate. */
static int pip_mausoleum(void) {
    if (AG->p.y > 9000 && AG->p.x >= 3432) return 1;
    DV_TRY(pip_out());
    if (AG->p.y < 9000) DV_TRY(LOC_OP(loc_near(1579, 3405, 3507, 0), trigger_op(OSRS_QT_OPLOC, 1579, 0)) && AG->p.y > 9000);
    if (AG->p.y > 9894) DV_TRY(LOC_OP(loc_near(3444, 3405, 9895, 0), 1) && AG->p.y <= 9894);
    if (AG->p.x < 3432) DV_TRY(LOC_OP(loc_near(3445, 3431, 9897, 0), 1) && AG->p.x >= 3432);
    return 1;
}

static int q_priest_in_peril(void) {
    const int Q = OSRS_QUEST_PRIESTINPERIL;
    if (qdone(Q)) return 1;
    uint16_t gold = obj_named("pipkey_gold"), iron = obj_named("pipkey_iron"), bucket = obj_named("bucket_empty"), murky = obj_named("bucket_murkywater"),
             blessed = obj_named("bucket_blessedwater"), pure = obj_named("blankrune_high"), trout = obj_named("trout");
    uint32_t king = spawn_near(5215, 3222, 3473, 0);
    STEP("PiP: King Roald", NPC_OP(king, 1, "Sure.") && qvar(Q) == 1);
    WorldLoc door = loc_near(3489, 3408, 3489, 0);
    STEP("PiP: temple door knock", LOC_OP(door, 1, "Roald sent me to check on Drezel.", "Sure.") && qvar(Q) == 2);
    if (getenv("ACHIEVE_PIP_STOP")) return dv_fail("stopped after the knock");
    DV_TRY(melee_ready(40, 0));
    const uint16_t keep[] = {trout, 0};
    DV_TRY(bank_except(keep));
    DV_TRY(food(15));
    STEP("PiP: trapdoor down", LOC_OP(loc_near(1579, 3405, 3507, 0), trigger_op(OSRS_QT_OPLOC, 1579, 0)) && AG->p.y > 9000);
    STEP("PiP: temple guardian killed", fight(spawn_near(7620, 3405, 9902, 0), 1500) && qvar(Q) == 3);
    STEP("PiP: Roald again", NPC_OP(king, 1) && qvar(Q) == 4);
    STEP("PiP: 50 pure essence bought", get(pure, 50));
    DV_TRY(get(bucket, 1));
    DV_TRY(ge_get(obj_named("shark"), 20));
    STEP("PiP: into the temple", LOC_OP(door, 1) && AG->p.x >= 3409);
    uint32_t drezel1 = spawn_near(9804, 3418, 3489, 2);
    STEP("PiP: up to Drezel's cell", go(3415, 3489, 2, 0));
    STEP("PiP: Drezel's tale", TALK_HERE(drezel1, "Tell me anyway.", "Yes.") && qvar(Q) == 5);
    STEP("PiP: down to the monks", go(3412, 3487, 0, 3));
    uint32_t monks[2] = {spawn_near(3486, 3411, 3489, 0), spawn_near(3486, 3415, 3485, 0)};
    int killed = 0;
    for (int k = 0; k < 12 && !killed; k++) killed = fight(monks[k & 1], 1500) || (ticks(10), 0);
    STEP("PiP: a hooded monk killed", killed);
    STEP("PiP: golden key taken", take(gold, 30));
    for (uint32_t a; (a = attacker()) != WORLD_NONE32;) STEP("PiP: the other monk that attacks fought off", fight(a, 1500));
    STEP("PiP: back down the trapdoor", pip_out() && LOC_OP(loc_near(1579, 3405, 3507, 0), trigger_op(OSRS_QT_OPLOC, 1579, 0)) && AG->p.y > 9000);
    STEP("PiP: the gate past the dog room", LOC_OP(loc_near(3444, 3405, 9895, 0), 1) && AG->p.y <= 9894);
    static const int graves[7] = {3493, 3494, 3495, 3496, 3497, 3498, 3499};
    int grave = 0;
    for (int g = 0; g < 7 && !grave; g++) {
        WorldLoc l = loc_near((uint32_t)graves[g], 3423, 9890, 0);
        DV_TRY(go(tx(l.tile), ty(l.tile), 0, 2));
        wait_idle(20);
        if (!click(loc_class(l, 1))) return dv_fail("monument %d Study masked", graves[g]);
        UNTIL(AG->modal == WORLD_MODAL_DIALOG || !busy(), 30);
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_PAGE_OBJBOX && OSRS_QUEST_NODES[node].b == iron) grave = graves[g];
        converse(OPTS());
    }
    STEP("PiP: the monument holding the iron key", grave != 0);
    STEP("PiP: golden key swapped for the iron key", USE_LOC(gold, loc_near((uint32_t)grave, 3423, 9890, 0)) && held(iron));
    STEP("PiP: murky water from the well", USE_LOC(bucket, loc_near(3485, 3423, 9890, 0)) && held(murky));
    STEP("PiP: back up to the cell", pip_cell());
    WorldLoc cell = loc_near(3463, 3415, 3489, 2);
    STEP("PiP: cell unlocked", USE_LOC(iron, cell) && qvar(Q) == 6);
    STEP("PiP: into the cell", LOC_OP(cell, 1) && AG->p.x >= 3416);
    STEP("PiP: water blessed", TALK_HERE(drezel1) && held(blessed));
    STEP("PiP: out of the cell", LOC_OP(cell, 1) && AG->p.x <= 3415);
    STEP("PiP: coffin doused", USE_LOC(blessed, loc_near(3480, 3413, 3486, 2)) && qvar(Q) == 7);
    STEP("PiP: back at the cell", pip_cell());
    STEP("PiP: Drezel freed", TALK_HERE(drezel1) && qvar(Q) == 8);
    STEP("PiP: down to the mausoleum", pip_mausoleum() && qvar(Q) == 8);
    uint32_t drezel2 = spawn_near(9805, 3437, 9897, 0);
    STEP("PiP: Drezel in the mausoleum", TALK_HERE(drezel2) && qvar(Q) == 10);
    for (int trip = 0; trip < 2; trip++) {
        STEP("PiP: 25 essence withdrawn", pip_dungeon_out() && bank_except(NULL) && bank_withdraw_n(pure, 25));
        close_modal();
        STEP("PiP: back to Drezel", pip_mausoleum());
        STEP("PiP: essence handed in", USE_NPC(pure, drezel2) && !held(pure));
    }
    return qdone(Q) ? 1 : dv_fail("Priest in Peril not done (progress %d)", qvar(Q));
}

static int goal_priest_in_peril(void) { return q_priest_in_peril(); }

/** Priest in Peril, then Drezel's warning in the mausoleum (progress 61, which opens the holy barrier) unless heard already. */
static int pip_warned(void) {
    DV_TRY(q_priest_in_peril());
    if (qvar(OSRS_QUEST_PRIESTINPERIL) >= 61) return 1;
    uint32_t drezel2 = spawn_near(9805, 3437, 9897, 0);
    STEP("Drezel's warning", pip_mausoleum() && TALK_HERE(drezel2) && qvar(OSRS_QUEST_PRIESTINPERIL) == 61);
    return 1;
}

/** Filliman's spirit, called up by the grotto door when not standing at his camp (the door's dialogue runs through seq). */
static int ns_filliman(const char* const* seq, int n) {
    enum { GROTTO_DOOR = 3516, FILLIMAN = 943 };
    if (owned_spawn(FILLIMAN) != WORLD_NONE32) return 1;
    return q_loc(GROTTO_DOOR, 3440, 3337, 0, 1, seq, n);
}

/** Into the grotto (an attacker fought, and while still outside the travel to the door again, over its stepping stone shortcut whose roll
    may fail, before the door is clicked again), its pool searched: Filliman or the Nature Spirit
    appears and talks through seq. */
static int ns_grotto(const char* const* seq, int n) {
    enum { GROTTO_DOOR = 3516, POOL = 3520 };
    for (int k = 0; k < 6 && AG->p.y < 9000; k++) {
        if (attacker() != WORLD_NONE32) DV_TRY(fight(attacker(), 600));
        if (k) DV_TRY(go(3440, 3336, 0, 1));
        DV_TRY(QLOC(GROTTO_DOOR, 3440, 3337, 0, 1));
    }
    if (AG->p.y < 9000) return dv_fail("the grotto door left the agent at %d,%d (message %u)", AG->p.x, AG->p.y, AG->message);
    return q_loc(POOL, 3441, 9740, 0, 1, seq, n);
}

/** The rotting log at (3456, 3340) bloomed by held obj's iop from beside it and picked. */
static int ns_bloom_pick(const char* obj, int iop) {
    enum { FUNGI = 3509 };
    uint32_t before = held(O("mortmyremushroom"));
    DV_TRY(go(3456, 3341, 0, 0));
    DV_TRY(inv_op(O(obj), iop));
    ticks(2);
    WorldLoc l = world_loc_find(W, tile_of(3456, 3340, 0), osrs_world_def_of_cache_id(W->s, FUNGI), 10 << 2 | 1);
    if (l.src == WORLD_NONE32) return dv_fail("the log at 3456,3340 did not bloom");
    DV_TRY(LOC_OP(l, 2));
    return expect(held(O("mortmyremushroom")) > before, "no fungus from the bloomed log");
}

/** Nature Spirit: Priest in Peril and The Restless Ghost first, Drezel's errand, Filliman's spirit met in a ghostspeak amulet, the mirror
    under his washing bowl, the journal in the grotto tree, Drezel's blessing, the bloom spell's fungus, the fungus and the used spell on
    their stones with the agent on the faith stone, the grotto, a silver sickle blessed, three fungi into the druid pouch, three Ghasts. */
static int q_nature_spirit(void) {
    enum { Q = OSRS_QUEST_NATURESPIRIT, NATURE_STONE = 3527, SPIRIT_STONE = 3529, GHAST = 946, FILLIMAN = 943 };
    if (qdone(Q)) return 1;
    DV_TRY(q_restless_ghost());
    DV_TRY(pip_warned());
    DV_TRY(prepare(40, "lobster", 10));
    uint16_t amulet = O("amulet_of_ghostspeak");
    if (AG->worn.obj[osrs_obj_equip(amulet)->wearpos[0]] != amulet) {
        if (!held(amulet) && !banked(amulet)) DV_TRY(TALK(QN_FATHER_URHNEY, "I've lost the Amulet of Ghostspeak."));
        DV_TRY(get(amulet, 1) && wear(amulet));
    }
    uint32_t drezel = spawn_near(9805, 3437, 9897, 0);
    STEP("NS: Drezel's errand", pip_mausoleum() && TALK_HERE(drezel, "Well, what is it, I may be able to help?", "Yes.", "I'd better get going.") && qvar(Q) == 5);
    STEP("NS: Filliman met", ns_filliman(QSEQ("I'm wearing an amulet of ghost speak!", "Ok, thanks.")) && qvar(Q) == 20);
    STEP("NS: the mirror", go(3437, 3338, 0, 1) && take(O("bowl_empty_filliman"), 10) && take(O("mirror"), 10));
    STEP("NS: the mirror shown", ns_filliman(QSEQ("Ok, thanks.")) && q_npc(owned_spawn(FILLIMAN), 1, O("mirror"), QSEQ()) && qvar(Q) == 25);
    STEP("NS: the journal", QLOC(3517, 3439, 3338, 0, 2) && held(O("filliman_journal")));
    STEP("NS: the bloom spell", ns_filliman(QSEQ()) && q_npc(owned_spawn(FILLIMAN), 1, O("filliman_journal"), QSEQ("How can I help?")) && qvar(Q) == 35);
    STEP("NS: blessed", pip_mausoleum() && TALK_HERE(drezel) && qvar(Q) == 40);
    STEP("NS: the fungus", ns_bloom_pick("bloom_spell", 1) && qvar(Q) == 50);
    STEP("NS: the fungus shown", ns_filliman(QSEQ("Ok, thanks.")) && qvar(Q) == 55);
    STEP("NS: the nature stone", QUSE_LOC(O("mortmyremushroom"), NATURE_STONE, 3439, 3336, 0));
    STEP("NS: the spirit stone", QUSE_LOC(O("used_bloom_spell"), SPIRIT_STONE, 3441, 3336, 0));
    STEP("NS: the puzzle", ns_filliman(QSEQ("Ok, thanks.")) && go(3440, 3335, 0, 0) && q_npc(owned_spawn(FILLIMAN), 1, OSRS_OBJ_NONE, QSEQ("I think I've solved the puzzle!")) && qvar(Q) == 60);
    STEP("NS: the Nature Spirit", ns_grotto(QSEQ("Ok, thanks.")) && qvar(Q) == 70);
    STEP("NS: a silver sickle", get(O("silver_sickle"), 1));
    STEP("NS: the sickle blessed", ns_grotto(QSEQ()) && qvar(Q) == 75 && held(O("druid_pouch_empty")));
    for (int k = 0; k < 3; k++) STEP("NS: a fungus by the sickle", ns_bloom_pick("silver_sickle_blessed", 1));
    STEP("NS: the pouch filled", inv_op(O("druid_pouch_empty"), 4) && qvar(Q) == 90);
    uint32_t gban[8];
    int ngban = 0;
    for (int k = 0; k < 3; k++) {
        uint32_t before = (uint32_t)qvar(Q);
        for (int tries = 0; tries < 6 && qvar(Q) == (int)before; tries++) {
            uint32_t g = spawn_reach(GHAST, gban, ngban);
            if (g == WORLD_NONE32) break;
            if (!fight(g, 1500)) {
                dv_why[0] = 0;
                if (ngban < 8) gban[ngban++] = g;
            }
        }
        STEP("NS: a Ghast", qvar(Q) == (int)before + 5);
    }
    STEP("NS: done", ns_grotto(QSEQ()));
    return expect(qdone(Q), "Nature Spirit not done");
}

/** Priest in Peril, Drezel's warning, the holy barrier into Morytania, a walk into Canifis. */
static int goal_canifis(void) {
    DV_TRY(pip_warned());
    STEP("the holy barrier", LOC_OP(loc_near(3443, 3440, 9886, 0), 1) && AG->p.y < 9000);
    return go(3494, 3486, 0, 3);
}

/** The Restless Ghost and Drezel's warning done, the ghostspeak amulet worn. */
static int ecto_ready(void) {
    uint16_t amulet = O("amulet_of_ghostspeak");
    DV_TRY(q_restless_ghost());
    DV_TRY(pip_warned());
    if (AG->worn.obj[osrs_obj_equip(amulet)->wearpos[0]] == amulet) return 1;
    if (!held(amulet) && !banked(amulet)) DV_TRY(TALK(QN_FATHER_URHNEY, "I've lost the Amulet of Ghostspeak."));
    return get(amulet, 1) && wear(amulet);
}

static int in_morytania(void) { return AG->p.x >= 3420 && AG->p.y < 9000; }

/** Through the holy barrier under Paterdomus unless the agent is in Morytania. */
static int to_morytania(void) {
    if (in_morytania()) return 1;
    STEP("the holy barrier", LOC_OP(loc_near(3443, 3440, 9886, 0), 1) && in_morytania());
    return 1;
}

/** Ectofuntus worship for at least want ectotokens, sets bones a trip (the inventory banked, the set bought, the agent left in Morytania): the trapdoor to
    the slime caverns, every bucket filled at the pool (spare more than the sets, kept), the bones ground at the loader upstairs, every set worshipped, the tokens from a ghost
    disciple. */
static int ecto_tokens(uint32_t want, uint32_t sets, uint32_t spare) {
    enum { TRAPDOOR = 16113, POOL = 17116, LOADER = 16654, ECTOFUNTUS = 16648, DISCIPLE = 2988 };
    uint16_t bucket = O("bucket_empty"), slime = O("bucket_ectoplasm"), meal = O("pot_bonemeal"), bones = O("bones"), token = O("ectotoken");
    DV_TRY(ecto_ready());
    for (int trip = 0; held(token) + banked(token) < want; trip++) {
        if (trip == 4) return dv_fail("%u ectotokens after four trips", held(token) + banked(token));
        DV_TRY(bank_except(NULL));
        DV_TRY(get(bucket, sets + spare) && get(O("pot_empty"), sets) && get(bones, sets));
        DV_TRY(to_morytania());
        STEP("ecto: the trapdoor", LOC_OP(loc_near(TRAPDOOR, 3653, 3519, 0), 1) && AG->plane == 3);
        STEP("ecto: buckets used on the pool of slime", USE_LOC(bucket, loc_near(POOL, 3683, 9886, 0)));
        UNTIL(held(slime) >= sets + spare, 3 * (sets + spare) + 10);
        DV_TRY(expect(held(slime) >= sets + spare, "the buckets not filled with slime"));
        STEP("ecto: the bones used on the loader", USE_LOC(bones, loc_near(LOADER, 3660, 3525, 1)));
        UNTIL(held(meal) >= sets, 21 * sets + 20);
        DV_TRY(expect(held(meal) >= sets, "the bones not ground"));
        STEP("ecto: worship", LOC_OP(loc_near(ECTOFUNTUS, 3658, 3518, 0), 1));
        UNTIL(!held(meal), 6 * sets + 10);
        DV_TRY(expect(!held(meal), "the bonemeal not worshipped"));
        STEP("ecto: the tokens", TALK(DISCIPLE));
    }
    return 1;
}

/** The Ectofuntus: one set worshipped and its 5 tokens claimed. */
static int goal_ectofuntus(void) {
    DV_TRY(ecto_tokens(5, 1, 0));
    return expect(held(O("ectotoken")) == 5, "no 5 ectotokens from the disciple");
}

/* ---- Ghosts Ahoy ---- */

static int unwear(uint16_t obj);

enum { GA_VELORINA = 2985, GA_NECROVARUS = 2986, GA_GRAVINGAS = 2987, GA_AKHARANU = 2989, GA_LOBSTER = 2994, GA_ROBIN = 2995, GA_CRONE = 2996,
       GA_OLDMAN = 2997, GA_VILLAGER = 2998, GA_INNKEEPER = 3001, GA_CAPTAIN = 3005, GA_MAST = 16640, GA_LOCKED = 16116, GA_CLOSED = 16118,
       GA_OPEN = 16119, GA_DOOR = 5244, GA_COFFIN = 16644, GA_COFFIN_OPEN = 16645, GA_BARRIER = 57722 };

static int ga_in_town(void) { return AG->plane == 0 && AG->p.x >= 3653 && AG->p.x <= 3711 && AG->p.y >= 3454 && AG->p.y <= 3507; }

/** Through Port Phasmatys's north barrier: in for 2 ectotokens (op 4 Pay-toll), out free (op 1 Pass). */
static int ga_barrier(int in) {
    if (ga_in_town() == in) return 1;
    WorldLoc b = loc_near(GA_BARRIER, 3659, 3508, 0);
    DV_TRY(go(3659, in ? 3509 : 3507, 0, 0));
    DV_TRY(loc_op(b, in ? 4 : 1, OPTS()));
    UNTIL(ga_in_town() == in, 10);
    return ga_in_town() == in ? 1 : dv_fail("the barrier left the agent at %d,%d (%s)", AG->p.x, AG->p.y, in ? "going in" : "going out");
}

/** The wrecked ship's mast searched until every flag part's colour (1 red .. 6 purple) is read off its page. */
static int ga_mast(int colour[3]) {
    static const char* const names[6] = {"red", "yellow", "blue", "orange", "green", "purple"};
    static const char* const parts[3] = {"The top half of the flag", "The bottom half of the flag", "The skull emblem"};
    WorldLoc mast = loc_near(GA_MAST, 3619, 3543, 2);
    DV_TRY(go_loc(mast, 1));
    for (int tries = 0; tries < 60 && !(colour[0] && colour[1] && colour[2]); tries++) {
        wait_idle(20);
        if (!click(loc_class(mast, 1))) return dv_fail("the mast's Search masked");
        for (int t = 0; t < 12; t++) {
            uint16_t n = world_quest_dialog_node(W, (uint32_t)AI);
            if (n != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[n].kind == OSRS_QN_PAGE_MESBOX) {
                char want[48];
                for (int p = 0; p < 3; p++)
                    for (int c = 0; c < 6; c++)
                        if (snprintf(want, sizeof want, "%s is coloured %s.", parts[p], names[c]) > 0 &&
                            strstr(OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[n]], want))
                            colour[p] = c + 1;
            }
            tick();
        }
    }
    return colour[0] && colour[1] && colour[2] ? 1 : dv_fail("the mast never showed every flag part");
}

/** Op on the wrecked ship's chest at tile opened from ahoy_chest_closed (a loc change), then its dialogue. */
static int ga_opened(WorldLoc closed) {
    uint16_t open_def = osrs_world_def_of_cache_id(W->s, GA_OPEN);
    WorldLoc l = world_loc_find(W, closed.tile, open_def, closed.shape_angle);
    if (l.src == WORLD_NONE32) {
        DV_TRY(loc_op(closed, 1, OPTS()));
        l = world_loc_find(W, closed.tile, open_def, closed.shape_angle);
    }
    if (l.src == WORLD_NONE32) return dv_fail("the chest at %d,%d,%d is not open", tx(closed.tile), ty(closed.tile), tp(closed.tile));
    return loc_op(l, 1, OPTS());
}

/** Talk-to npc spawn i, then its dialogue: at a menu the first of opts it offers, except Runedraw's turn (Draw twice a game, then Hold);
    1 when it closed, 2 when a page read needle. */
static int ga_dialog(uint32_t i, const char* const* opts, int n, const char* needle) {
    DV_TRY(go_npc(i));
    int c = npc_class(i, 1);
    for (int k = 0; k < 8 && !c; k++) tick(), c = npc_class(i, 1);
    if (!click(c)) return dv_fail("npc %u Talk-to masked", world_npc_spawn(W, i)->npc);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
    int found = 1, draws = 0;
    for (int t = 0; t < 4000; t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END && AG->modal != WORLD_MODAL_DIALOG) {
            UNTIL(AG->modal == WORLD_MODAL_DIALOG || (AG->delay_state == WORLD_DELAY_NONE && AG->queue_n == 0), 30);
            if (AG->modal != WORLD_MODAL_DIALOG) return found;
            continue;
        }
        if (node != OSRS_QUEST_NODE_END && needle && OSRS_QUEST_NODES[node].kind == OSRS_QN_PAGE_OBJBOX &&
            strstr(OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[node]], needle))
            found = 2;
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            int turn = 0;
            for (int k = 0; k < m->a; k++) turn |= !strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], "Draw");
            if (turn) draws = draws < 2 ? (pick_option(OPTS("Draw")), draws + 1) : (pick_option(OPTS("Hold")), 0);
            else if (!pick_option(opts, n)) return dv_fail("a dialogue menu offers none of the listed options");
        }
        tick();
    }
    return dv_fail("dialogue never closed");
}

/** Everything Ghosts Ahoy needs from outside Morytania, bought and banked (the bank is one across its booths): the gloves for nettles,
    bowls of water, milk, the model ship's repair kit, two of each dye, a spade, an oak longbow, food and
    Runedraw's coins (the bedsheet's slime is the Ectofuntus trip's spare). */
static int ga_stock(void) {
    static const struct { const char* obj; uint32_t n; } kit[] = {
        {"leather_gloves", 1}, {"bowl_water", 3}, {"bucket_milk", 1}, {"silk", 1}, {"needle", 1}, {"thread", 1}, {"knife", 1}, {"spade", 1},
        {"oak_longbow", 1}, {"lobster", 8}, {"reddye", 2}, {"yellowdye", 2}, {"bluedye", 2}, {"orangedye", 2},
        {"greendye", 2}, {"purpledye", 2}};
    for (size_t k = 0; k < sizeof kit / sizeof kit[0]; k++)
        if (held(O(kit[k].obj)) + banked(O(kit[k].obj)) < kit[k].n) DV_TRY(bank_except(NULL) && get(O(kit[k].obj), kit[k].n));
    DV_TRY(earn(2500));
    return bank_except(NULL);
}

/** A bowl of nettle tea: gloves worn, nettles picked by Canifis, put in a bowl of water and boiled (a burnt bowl tries again). */
static int ga_nettle_tea(void) {
    static const int16_t patch[10][2] = {{3527, 3490}, {3528, 3489}, {3528, 3492}, {3530, 3490}, {3530, 3492},
                                         {3524, 3511}, {3526, 3510}, {3527, 3511}, {3524, 3512}, {3525, 3513}};
    uint16_t gloves = O("leather_gloves"), water = O("bowl_water"), nettle = O("nettles_picked"), tea = O("bowl_nettletea");
    DV_TRY(get(gloves, 1) && wear(gloves));
    uint16_t nettles = osrs_world_def_of_cache_id(W->s, 1181);
    for (int tries = 0; tries < 12 && !held(tea); tries++) {
        DV_TRY(get(water, 1));
        for (int k = 0; k < 10 && !held(nettle); k++) {
            WorldLoc l = loc_near(1181, patch[k][0], patch[k][1], 0);
            if (world_loc_find(W, l.tile, nettles, l.shape_angle).src == WORLD_NONE32) continue;
            if (!LOC_OP(l, 1)) dv_why[0] = 0;
            UNTIL(held(nettle), 6);
        }
        DV_TRY(expect(held(nettle), "no nettles picked"));
        DV_TRY(sk_use_make(nettle, water, O("bowl_nettlewater")));
        DV_TRY(cook_all("bowl_nettlewater", "bowl_nettletea"));
    }
    return expect(held(tea), "every nettle tea burnt");
}

/** Ghosts Ahoy from a fresh account: the requirements, 40 ectotokens worshipped (four barrier tolls and the boat, the villagers' bribes refused), Velorina and Necrovarus, the crone's milky nettle tea and
    her son's model ship repaired and dyed to the mast's flag, the old man's key and the three map scraps (the captain's chest, the rocky
    island over its stepping stones, the hold's giant lobster), the ghost captain to Dragontooth Island and the Book of Haricanto dug up,
    Runedraw until Robin signs the oak longbow for Ak-Haranu's manual, the slimy bedsheet, the petition signed and burned, the bone key, the
    tomb's robes, the crone's ritual, Necrovarus commanded, Velorina's Ectophial, and the Ectophial emptied to the Ectofuntus. */
static int goal_ghosts_ahoy(void) {
    enum { Q = OSRS_QUEST_GHOSTSAHOY };
    static const char* const dyes[7] = {"", "reddye", "yellowdye", "bluedye", "orangedye", "greendye", "purpledye"};
    static const char* const parts[3] = {"Top half", "Bottom half", "Skull emblem"};
    DV_TRY(train(OSRS_SKILL_AGILITY, 25) && train(OSRS_SKILL_COOKING, 20));
    DV_TRY(prepare(40, "lobster", 8));
    DV_TRY(ga_stock());
    DV_TRY(ecto_tokens(40, 8, 1));
    uint16_t token = O("ectotoken");
    if (!held(token)) DV_TRY(get(token, banked(token)));
    STEP("GA: into Port Phasmatys", ga_barrier(1));
    STEP("GA: Velorina", QTALK(GA_VELORINA, "Why, what is the matter?", "Yes, I do. It is a very sad story.", "Yes.") && qvar(Q) == 1);
    STEP("GA: out to the temple", ga_barrier(0));
    STEP("GA: Necrovarus refuses", QTALK(GA_NECROVARUS) && qvar(Q) == 2);
    STEP("GA: back to Velorina", ga_barrier(1) && QTALK(GA_VELORINA, "Do you know where this woman can be found?") && qvar(Q) == 3);
    STEP("GA: out for the crone", ga_barrier(0));
    DV_TRY(ga_nettle_tea() && get(O("bucket_milk"), 1));
    STEP("GA: the crone's cup", QTALK(GA_CRONE) && held(O("chinacup_empty")));
    STEP("GA: the tea in the cup", use_held("bowl_nettletea", "chinacup_empty") && use_held("bucket_milk", "chinacup_of_nettletea"));
    STEP("GA: the crone remembers, the model ship",
         QTALK(GA_CRONE, "You are doing so much for me - is there anything I can do for you?") && qvar(Q) == 4 && held(O("ahoy_toy_boat")));
    DV_TRY(get(O("silk"), 1) && get(O("needle"), 1) && get(O("thread"), 1) && get(O("knife"), 1));
    STEP("GA: the model ship repaired", inv_op(O("ahoy_toy_boat"), 1) && held(O("ahoy_toy_boat_repaired")));
    int colour[3] = {0, 0, 0};
    STEP("GA: the mast read", ga_mast(colour));
    for (int p = 0; p < 3; p++) {
        DV_TRY(get(O(dyes[colour[p]]), 1));
        wait_idle(20);
        DV_TRY(use_on_item(O(dyes[colour[p]]), O("ahoy_toy_boat_repaired")));
        UNTIL(AG->modal == WORLD_MODAL_DIALOG, 5);
        STEP("GA: a flag part dyed", converse(OPTS(parts[p])));
    }
    STEP("GA: the old man's key", QTALK(GA_OLDMAN, "Is this your toy boat?") && held(O("ahoy_chest_key")));
    STEP("GA: the captain's chest unlocked", QUSE_LOC(O("ahoy_chest_key"), GA_LOCKED, 3619, 3545, 1));
    STEP("GA: the first map scrap", QLOC(GA_LOCKED, 3619, 3545, 1, 1) && held(O("ahoy_map_scrap_1")));
    WorldLoc rock = loc_near(GA_CLOSED, 3606, 3564, 0), hold = loc_near(GA_CLOSED, 3618, 3542, 0);
    STEP("GA: the rocky island's chest", QLOC(GA_CLOSED, 3606, 3564, 0, 1) && ga_opened(rock) && held(O("ahoy_map_scrap_3")));
    const uint16_t keep_hold[] = {COINS, token, O("ahoy_map_scrap_1"), O("ahoy_map_scrap_3"), O("bucket_ectoplasm"), 0};
    DV_TRY(bank_except(keep_hold) && get(O("lobster"), 6));
    STEP("GA: the hold's chest", QLOC(GA_CLOSED, 3618, 3542, 0, 1) && ga_opened(hold) && owned_spawn(GA_LOBSTER) != WORLD_NONE32);
    STEP("GA: the giant lobster", fight(owned_spawn(GA_LOBSTER), 1500));
    STEP("GA: the last map scrap", ga_opened(hold) && held(O("ahoy_map_scrap_2")));
    STEP("GA: the treasure map", use_held("ahoy_map_scrap_1", "ahoy_map_scrap_2") && held(O("ahoy_map_complete")));
    DV_TRY(get(O("spade"), 1) && get(token, 25 + 2));
    STEP("GA: to the dock", ga_barrier(1));
    STEP("GA: sailed to Dragontooth Island", QTALK(GA_CAPTAIN, "Okay, here's 25 ectotokens. Let's go.") && AG->p.x > 3770);
    STEP("GA: the Book of Haricanto", go(3803, 3530, 0, 0) && inv_op(O("spade"), 1) && (ticks(6), held(O("ahoy_book_of_haricanto"))));
    STEP("GA: back to Port Phasmatys", QTALK(GA_CAPTAIN, "Can you take me back to Phasmatys, now?") && ga_in_town());
    STEP("GA: Ak-Haranu's errand", QTALK(GA_AKHARANU, "Okay, wait here - I'll get you your bow."));
    DV_TRY(get(O("oak_longbow"), 1) && get(O("coins"), 25 * 60));
    for (int talk = 0; talk < 20 && !held(O("oak_longbow_signed")); talk++) {
        if (held(O("coins")) < 25) DV_TRY(get(O("coins"), 25 * 60));
        STEP("GA: Runedraw with Robin", ga_dialog(spawn_near(GA_ROBIN, AG->p.x, AG->p.y, AG->plane), OPTS("Yes, I'll give you a game."), NULL));
    }
    DV_TRY(expect(held(O("oak_longbow_signed")), "Robin never signed the longbow"));
    STEP("GA: the translation manual", QTALK(GA_AKHARANU) && held(O("ahoy_translation_manual")));
    const uint16_t keep[3] = {O("bucket_ectoplasm"), token, 0};
    DV_TRY(bank_except(keep));
    STEP("GA: the innkeeper's bedsheet", QTALK(GA_INNKEEPER, "Do you have any jobs I can do?", "Yes, I'd be delighted.") && held(O("ahoy_bedsheet")));
    DV_TRY(get(O("bucket_ectoplasm"), 1));
    STEP("GA: the bedsheet dipped in slime", use_held("bucket_ectoplasm", "ahoy_bedsheet") && held(O("ahoy_bedsheetgreen")));
    STEP("GA: Gravingas's petition", QTALK(GA_GRAVINGAS, "After hearing Velorina's story I will be happy to help out.") && held(O("ahoy_petition")));
    DV_TRY(wear(O("ahoy_bedsheetgreen")));
    int signed_all = 0;
    for (int k = 0; k < 120 && signed_all < 2; k++) {
        dv_why[0] = 0;
        signed_all = ga_dialog(spawn_near(GA_VILLAGER, AG->p.x, AG->p.y, AG->plane), OPTS("There's no way I'm giving in to corruption."),
                               "succeeded in obtaining 10 signatures");
    }
    DV_TRY(expect(signed_all == 2, "the petition never reached 10 signatures"));
    DV_TRY(unwear(O("ahoy_bedsheetgreen")));
    STEP("GA: out to Necrovarus", ga_barrier(0));
    STEP("GA: the petition burned", QTALK(GA_NECROVARUS) && held(O("ashes")) && !held(O("ahoy_petition")));
    STEP("GA: the bone key", take(O("ahoy_bone_key"), 20));
    STEP("GA: the tomb unlocked", QUSE_LOC(O("ahoy_bone_key"), GA_DOOR, 3656, 3514, 1) && !held(O("ahoy_bone_key")));
    STEP("GA: into the tomb", QLOC(GA_DOOR, 3656, 3514, 1, 1));
    WorldLoc coffin = loc_near(GA_COFFIN, 3659, 3513, 1);
    STEP("GA: the coffin opened", QLOC(GA_COFFIN, 3659, 3513, 1, 1));
    WorldLoc open = world_loc_find(W, coffin.tile, osrs_world_def_of_cache_id(W->s, GA_COFFIN_OPEN), coffin.shape_angle);
    STEP("GA: the robes", open.src != WORLD_NONE32 && loc_op(open, 1, OPTS()) && held(O("ahoy_robes_of_necrovarus")));
    DV_TRY(get(O("ahoy_book_of_haricanto"), 1) && get(O("ahoy_translation_manual"), 1));
    STEP("GA: the crone's ritual", QTALK(GA_CRONE, "I'll go and search for those items you wanted.") && qvar(Q) == 6);
    STEP("GA: Necrovarus commanded", QTALK(GA_NECROVARUS, "Let any ghost who so wishes pass on into the next world.") && qvar(Q) == 7);
    STEP("GA: Velorina's reward", ga_barrier(1) && QTALK(GA_VELORINA) && qdone(Q) && held(O("ectophial")));
    STEP("GA: the Ectophial emptied", inv_op(O("ectophial"), 1) && (ticks(8), held(O("ectophial_empty"))));
    return expect(cheb(AG->p.x, AG->p.y, 3659, 3522) <= 3 && AG->plane == 0, "the Ectophial did not land at the Ectofuntus");
}

/* ---- Creature of Fenkenstrain ---- */

/** Creature of Fenkenstrain from a fresh account: Crafting 20, Thieving 25, Priest in Peril, The Restless Ghost and ghostspeak amulet worn;
    Canifis signpost, Roavar's pickled brain, Dr Fenkenstrain's interview, upstairs bookcases and star amulet, Ed Lestwit's grave, memorial
    into Experiment Cave, level 51 Experiment killed for cavern key, cavern gate and mausoleum graves, body parts and needle+thread delivered,
    Gardener Ghost shed key, shed brush and canes extended with bronze wire, upstairs fireplace swept for conductor mould, silver conductor
    cast at a furnace, roof lightning conductor repaired, tower key and Fenkenstrain's Monster, Dr Fenkenstrain pickpocketed for the Ring of
    Charos, and post-quest re-entry into the Experiment Cave. */
static int goal_creature_of_fenkenstrain(void) {
    enum { Q = OSRS_QUEST_CREATUREOFFENKENSTRAIN, FENK = 2014, MONSTER = 2016, GARDENER = 2013, EXP51 = 1273,
           SIGNPOST = 5164, BOOKCASE = 5166, MEMORIAL = 5167, CAVERN_DOOR = 5170, LADDER = 17387,
           GRAVE = 5168, GRAVE_POOR = 5169, SHED_DOOR = 5174, CUPBOARD = 5156, CUPBOARD_OPEN = 5157, CANEPILE = 5158,
           FIREPLACE = 5165, BALCONY_DOOR = 5183, CONDUCTOR = 5176, TOWER_DOOR = 5172 };
    DV_TRY(train(OSRS_SKILL_CRAFTING, 20) && train(OSRS_SKILL_THIEVING, 25) && train(OSRS_SKILL_SMITHING, 4));
    DV_TRY(prepare(40, "lobster", 10));
    DV_TRY(ecto_ready());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("bronze_bar"), 3) && get(O("hammer"), 1));
    STEP("CF: smith 3 bronze wire", sk_make_at(sk_facility(SKILL_FACILITY_ANVIL, 0), O("bronze_bar"), O("bronzecraftwire")) && held(O("bronzecraftwire")) >= 3);
    const uint16_t keep[] = {O("spade"), O("needle"), O("thread"), O("bronzecraftwire"), O("silver_bar"), O("lobster"), 0};
    DV_TRY(bank_except(keep));
    DV_TRY(get(O("spade"), 1) && get(O("needle"), 1) && get(O("thread"), 5) && get(O("silver_bar"), 1) &&
           get(O("lobster"), 6) && earn(100));
    DV_TRY(pip_mausoleum() && to_morytania());
    STEP("CF: Canifis signpost", LOC_OP(loc_near(SIGNPOST, 3488, 3485, 0), 1, "Yes.") && qvar(Q) == 1);
    DV_TRY(go(3492, 3473, 0, 1));
    wait_idle(20);
    STEP("CF: click pickled brain", click(obj_take_class(O("fenk_brain"))));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 20);
    STEP("CF: buy pickled brain from Roavar", converse(OPTS("I'll buy one.")) && held(O("fenk_brain")));
    uint32_t fenk = spawn_near(FENK, 3551, 3550, 0);
    STEP("CF: Fenkenstrain interview", NPC_OP(fenk, 1, "Yes.", "Braindead", "Grave-digging") && qvar(Q) == 2);
    STEP("CF: west bookcase marble amulet", LOC_OP(loc_near(BOOKCASE, 3542, 3558, 1), 1, "The Joy of Gravedigging") && held(O("fenk_marble_amulet")));
    STEP("CF: east bookcase obsidian amulet", LOC_OP(loc_near(BOOKCASE, 3555, 3558, 1), 1, "Handy Maggot Avoidance Techniques") && held(O("fenk_obsidian_amulet")));
    STEP("CF: star amulet", use_held("fenk_marble_amulet", "fenk_obsidian_amulet") && held(O("fenk_star_amulet")));
    for (int k = 0; k < 6 && !held(O("fenk_head_empty")); k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        if (!LOC_OP(loc_near(GRAVE_POOR, 3608, 3491, 0), 2)) dv_why[0] = 0;
    }
    STEP("CF: Ed Lestwit's decapitated head", held(O("fenk_head_empty")));
    STEP("CF: brain in head", use_held("fenk_brain", "fenk_head_empty") && held(O("fenk_head_full")));
    STEP("CF: star amulet on memorial", USE_LOC(O("fenk_star_amulet"), loc_near(MEMORIAL, 3578, 3527, 0)) && !held(O("fenk_star_amulet")));
    STEP("CF: enter Experiment Cave", LOC_OP(loc_near(MEMORIAL, 3578, 3527, 0), 1) && AG->p.y > 9000);
    STEP("CF: level 51 Experiment killed", fight(spawn_near(EXP51, 3554, 9928, 0), 1500));
    STEP("CF: cavern key taken", take(O("fenk_mausoleum_key"), 30));
    STEP("CF: cavern gate unlocked", LOC_OP(loc_near(CAVERN_DOOR, 3510, 9957, 0), 1) && AG->p.x <= 3510 && !held(O("fenk_mausoleum_key")));
    STEP("CF: climb to mausoleum island", LOC_OP(loc_near(LADDER, 3504, 9970, 0), 1) && AG->p.y < 9000);
    STEP("CF: mausoleum graves dug", LOC_OP(loc_near(GRAVE, 3502, 3576, 0), 2) && LOC_OP(loc_near(GRAVE, 3504, 3577, 0), 2) &&
                                         LOC_OP(loc_near(GRAVE, 3506, 3576, 0), 2) &&
                                         held(O("fenk_torso")) && held(O("fenk_arms")) && held(O("fenk_legs")));
    STEP("CF: return from mausoleum", LOC_OP(loc_near(MEMORIAL, 3505, 3571, 0), 1) && AG->p.y > 9000 &&
                                          LOC_OP(loc_near(CAVERN_DOOR, 3510, 9957, 0), 1) && AG->p.x >= 3511 &&
                                          LOC_OP(loc_near(LADDER, 3578, 9927, 0), 1) && AG->p.y < 9000);
    STEP("CF: body parts delivered", NPC_OP(fenk, 1, "I have some body parts for you.") && qvar(Q) == 3);
    STEP("CF: needle and thread delivered", NPC_OP(fenk, 1) && qvar(Q) == 4);
    STEP("CF: Gardener Ghost shed key", NPC_OP(spawn_near(GARDENER, 3551, 3561, 0), 1, "Do you know where the key to the shed is?") && held(O("fenk_shed_key")));
    STEP("CF: unlock shed", LOC_OP(loc_near(SHED_DOOR, 3548, 3565, 0), 1) && AG->p.x <= 3547);
    WorldLoc cup = loc_near(CUPBOARD, 3546, 3563, 0);
    STEP("CF: open cupboard", LOC_OP(cup, 1));
    WorldLoc cup_open = world_loc_find(W, cup.tile, osrs_world_def_of_cache_id(W->s, CUPBOARD_OPEN), cup.shape_angle);
    STEP("CF: garden brush", cup_open.src != WORLD_NONE32 && loc_op(cup_open, 2, OPTS()) && held(O("fenk_brush0")));
    STEP("CF: exit shed", LOC_OP(loc_near(SHED_DOOR, 3548, 3565, 0), 1) && AG->p.x >= 3548);
    STEP("CF: three garden canes", LOC_OP(loc_near(CANEPILE, 3551, 3564, 0), 1) && LOC_OP(loc_near(CANEPILE, 3551, 3564, 0), 1) &&
                                       LOC_OP(loc_near(CANEPILE, 3551, 3564, 0), 1));
    STEP("CF: extended brush", use_held("fenk_cane", "fenk_brush0") && use_held("fenk_cane", "fenk_brush1") &&
                                   use_held("fenk_cane", "fenk_brush2") && held(O("fenk_brush3")));
    STEP("CF: sweep west fireplace", USE_LOC(O("fenk_brush3"), loc_near(FIREPLACE, 3544, 3555, 1)) && held(O("fenk_lightning_mould")));
    STEP("CF: home teleport to cast conductor", home_teleport());
    WorldLoc furnace = sk_facility(SKILL_FACILITY_FURNACE, 0);
    STEP("CF: cast silver conductor", furnace.src != WORLD_NONE32 && sk_make_at(furnace, O("silver_bar"), O("fenk_conductor")) && held(O("fenk_conductor")));
    DV_TRY(pip_mausoleum() && to_morytania());
    STEP("CF: balcony door", LOC_OP(loc_near(BALCONY_DOOR, 3549, 3543, 1), 1) && AG->p.y <= 3542);
    STEP("CF: repair lightning conductor", LOC_OP(loc_near(CONDUCTOR, 3548, 3536, 2), 1) && qvar(Q) == 5);
    STEP("CF: Fenkenstrain tower key", NPC_OP(fenk, 1) && qvar(Q) == 6 && held(O("fenk_tower_key")));
    STEP("CF: unlock tower door", LOC_OP(loc_near(TOWER_DOOR, 3548, 3551, 1), 1) && AG->p.y >= 3552);
    STEP("CF: Fenkenstrain's Monster", NPC_OP(spawn_near(MONSTER, 3547, 3555, 2), 1) && qvar(Q) == 7);
    STEP("CF: pickpocket Dr Fenkenstrain", NPC_OP(fenk, 3) && qdone(Q) && held(O("ring_of_charos")));
    STEP("CF: post-quest Experiment Cave", LOC_OP(loc_near(MEMORIAL, 3578, 3527, 0), 1) && AG->p.y > 9000);
    return 1;
}

/* ---- Animal Magnetism ---- */

/** Animal Magnetism from a fresh account: Ernest the Chicken, Priest in Peril, Restless Ghost, Slayer 18, Crafting 19, Ranged 30,
    Woodcutting 35, 20 ecto-tokens worshipped, Ava in Draynor Manor, Alice/Malcolm/Old crone for the Crone-made amulet and 2 undead
    chickens, the Witch's selected iron hammered facing north in Rimmington mine, undead tree bounced, Turael's blessed axe, undead twigs,
    research notes translated, container crafted, Ava's attractor awarded and worn. */
static int goal_animal_magnetism(void) {
    enum { Q = OSRS_QUEST_ANIMALMAGNETISM, AM_AVA = 4408, AM_WITCH = 4410, AM_ALICE = 504, AM_MALCOLM = 4415, AM_CRONE = 2996,
           AM_TREE = 4418, AM_TURAEL = 13618 };
    static const struct { const char* obj; uint32_t n; } kit[] = {
        {"iron_bar", 5}, {"hammer", 1}, {"mithril_axe", 1}, {"blessedstar", 1}, {"hard_leather", 1}, {"anma_p_buttons", 1}};
    DV_TRY(train(OSRS_SKILL_WOODCUTTING, 35) && train(OSRS_SKILL_CRAFTING, 19) && train(OSRS_SKILL_RANGED, 30) && train(OSRS_SKILL_SLAYER, 18));
    DV_TRY(q_ernest_the_chicken());
    for (size_t k = 0; k < sizeof kit / sizeof kit[0]; k++)
        if (held(O(kit[k].obj)) + banked(O(kit[k].obj)) < kit[k].n) DV_TRY(bank_except(NULL) && get(O(kit[k].obj), kit[k].n));
    DV_TRY(bank_except(NULL));
    DV_TRY(ecto_tokens(20, 4, 0));
    uint16_t token = O("ectotoken");
    if (held(token) < 20) DV_TRY(get(token, 20));
    STEP("AM: start at Ava", QTALK(AM_AVA, "Yes.") && qvar(Q) == 10);
    DV_TRY(to_morytania());
    STEP("AM: Malcolm 20", QTALK(AM_MALCOLM) && qvar(Q) == 20);
    STEP("AM: Alice 30", QTALK(AM_ALICE, "I'm here about a quest.") && qvar(Q) == 30);
    STEP("AM: Malcolm 40", QTALK(AM_MALCOLM) && qvar(Q) == 40);
    STEP("AM: Alice 50", QTALK(AM_ALICE, "I'm here about a quest.") && qvar(Q) == 50);
    STEP("AM: Malcolm 60", QTALK(AM_MALCOLM) && qvar(Q) == 60);
    STEP("AM: Alice 70", QTALK(AM_ALICE, "I'm here about a quest.") && qvar(Q) == 70);
    STEP("AM: Old crone hair", QTALK(AM_CRONE) && qvar(Q) == 73);
    STEP("AM: Crone-made amulet", QTALK(AM_CRONE) && qvar(Q) == 76 && held(O("amulet_of_humanspeak")));
    STEP("AM: amulet given to Malcolm", QTALK(AM_MALCOLM, "Okay, you need it more than I do, I suppose.") && qvar(Q) == 80);
    STEP("AM: Malcolm cutscene", QTALK(AM_MALCOLM) && qvar(Q) == 100);
    STEP("AM: buy 2 undead chickens",
         QTALK(AM_MALCOLM, "Could I buy those chickens now, then?", "Could I buy 2 chickens?") && held(O("anma_chicken_sack_full")) == 2);
    const uint16_t keep[2] = {O("anma_chicken_sack_full"), 0};
    DV_TRY(bank_except(keep));
    for (size_t k = 0; k < sizeof kit / sizeof kit[0]; k++) DV_TRY(get(O(kit[k].obj), kit[k].n));
    STEP("AM: give chickens to Ava", go(3094, 3357, 0, 1) && QTALK(AM_AVA) && qvar(Q) == 120);
    STEP("AM: Witch asks for iron", go(3100, 3370, 0, 1) && QTALK(AM_WITCH) && qvar(Q) == 130);
    STEP("AM: Witch gives selected iron", QTALK(AM_WITCH) && qvar(Q) == 140 && held(O("anma_iron_bar")));
    STEP("AM: hammer magnet facing north",
         go(2977, 3239, 0, 0) && go(2977, 3240, 0, 0) && use_held("hammer", "anma_iron_bar") && held(O("anma_magnet")));
    STEP("AM: give magnet to Ava", go(3094, 3357, 0, 1) && QTALK(AM_AVA) && qvar(Q) == 150);
    STEP("AM: undead tree bounce", NPC_OP(spawn_near(AM_TREE, 3103, 3347, 0), 1) && qvar(Q) == 160);
    STEP("AM: Turael explains blessed axe", QTALK(AM_TURAEL, "I'm here about a quest.") && qvar(Q) == 170);
    STEP("AM: Turael makes blessed axe",
         QTALK(AM_TURAEL, "Hello, I'm here about those trees again.", "I'd love one, thanks.") && qvar(Q) == 180 && held(O("anma_axe")));
    for (int k = 0; k < 20 && !held(O("anma_wood")); k++) {
        DV_TRY(NPC_OP(spawn_near(AM_TREE, 3103, 3347, 0), 1));
        ticks(4);
    }
    STEP("AM: undead twigs chopped", held(O("anma_wood")));
    STEP("AM: give twigs to Ava", go(3094, 3357, 0, 1) && QTALK(AM_AVA) && qvar(Q) == 190);
    STEP("AM: get research notes", QTALK(AM_AVA) && qvar(Q) == 200 && held(O("anma_garb_notes")));
    static const char* const picks[8] = {"Toggle switch 1", "Toggle switch 3", "Switches 4-6", "Toggle switch 4",
                                         "Toggle switch 6", "Switches 7-9",    "Toggle switch 7", "Toggle switch 8"};
    DV_TRY(inv_op(O("anma_garb_notes"), 1));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 5);
    for (int k = 0; k < 8; k++) {
        DV_TRY(pick_option(&picks[k], 1));
        tick();
    }
    STEP("AM: research notes translated", held(O("anma_trans_notes")) && qvar(Q) == 210);
    STEP("AM: give translated notes", QTALK(AM_AVA) && qvar(Q) == 220 && held(O("anma_pattern")));
    STEP("AM: make container", use_held("anma_pattern", "hard_leather") && held(O("anma_container")) && qvar(Q) == 230);
    STEP("AM: finish Animal Magnetism", QTALK(AM_AVA) && qdone(Q) && held(O("anma_30_reward")));
    return wear(O("anma_30_reward"));
}

/* ---- Shades of Mort'ton ---- */

enum { SM_SHELF = 4062, SM_RAZMIRE = 1289, SM_RAZMIRE_CURED = 1290, SM_ULSQUIRE = 1287, SM_ULSQUIRE_CURED = 1288, SM_SHADOW = 1276 };

/** The lowest dose of serum 207 held (withdrawn from the bank or freshly mixed if none is held), OSRS_OBJ_NONE on failure. */
static uint16_t sm_serum(void) {
    static const char* const doses[4] = {"mort_serum1", "mort_serum2", "mort_serum3", "mort_serum4"};
    for (int k = 0; k < 4; k++)
        if (held(O(doses[k]))) return O(doses[k]);
    for (int k = 0; k < 4; k++)
        if (banked(O(doses[k])) && get(O(doses[k]), 1)) return O(doses[k]);
    uint16_t tarromin = O("tarromin"), vial = O("vial_water"), unf = O("tarrominvial"), ashes = O("ashes");
    if (get(tarromin, 1) && get(vial, 1) && get(ashes, 1) && sk_use_make(tarromin, vial, unf) && sk_use_make(ashes, unf, O("mort_serum3")))
        return O("mort_serum3");
    return OSRS_OBJ_NONE;
}

/** Razmire or Ulsquire (spawn i, cured type cured) talked through opts until progress reaches want: the shades attacking fought off first
    (a hit closes the dialogue), serum 207 used on him while afflicted, a plain talk while cured; a failed try is retried. */
static int sm_talk(uint32_t i, uint16_t cured, int want, const char* const* opts, int n) {
    for (int k = 0; k < 6 && qvar(OSRS_QUEST_SHADESOFMORTTON) < want; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        uint16_t s = world_npc_type(W, i) == cured ? OSRS_OBJ_NONE : sm_serum();
        if (world_npc_type(W, i) != cured && s == OSRS_OBJ_NONE) return dv_fail("no serum 207 for npc %u", W->s->npc_spawns[i].npc);
        if (!(world_npc_type(W, i) == cured ? npc_op(i, 1, opts, n) : use_npc(s, i, opts, n))) dv_why[0] = 0, ticks(3);
    }
    return qvar(OSRS_QUEST_SHADESOFMORTTON) >= want ? 1 : dv_fail("progress %d, not %d", qvar(OSRS_QUEST_SHADESOFMORTTON), want);
}

#define SM_TALK(i, cured, want, ...) sm_talk(i, cured, want, OPTS(__VA_ARGS__))

/** Shades of Mort'ton to Ulsquire's word on the temple (progress 50): Herbi Flax's diary from his shelf, read; three serum 207 mixed from
    tarromin, vials of water and ashes; Razmire cured and his five shades taken on; Loar Shadows killed until five count and five remains
    are held; Razmire given two and his general store opened, Ulsquire cured and shown one, then asked about the temple. */
static int goal_mortton_temple_word(void) {
    enum { Q = OSRS_QUEST_SHADESOFMORTTON };
    uint16_t book = O("serum_book"), tarromin = O("tarromin"), vial = O("vial_water"), unf = O("tarrominvial"), ashes = O("ashes"),
             remains = O("shade_bones1");
    DV_TRY(train(OSRS_SKILL_HERBLORE, 15) && train(OSRS_SKILL_CRAFTING, 20) && train(OSRS_SKILL_FIREMAKING, 5));
    DV_TRY(pip_warned());
    DV_TRY(prepare(40, "lobster", 10));
    DV_TRY(get(tarromin, 3) && get(vial, 3) && get(ashes, 3));
    STEP("SM: the diary from Herbi Flax's shelf", LOC_OP(loc_near(SM_SHELF, 3481, 3279, 0), 1) && held(book));
    for (int k = 0; k < 6 && qvar(Q) < 5; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        inv_op(book, 1);
        wait_idle(40);
        converse(OPTS());
    }
    STEP("SM: the diary read", qvar(Q) == 5);
    for (int k = 0; k < 8 && (held(tarromin) || held(unf)); k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        if (held(tarromin) && !sk_use_make(tarromin, vial, unf)) dv_why[0] = 0;
        if (held(unf) && !sk_use_make(ashes, unf, O("mort_serum3"))) dv_why[0] = 0;
    }
    STEP("SM: three serum 207 mixed", (qvar(Q) == 10 && held(O("mort_serum3")) == 3) ||
         dv_fail("progress %d, %u serums, %u tarromin, %u unfinished", qvar(Q), held(O("mort_serum3")), held(tarromin), held(unf)));
    uint32_t razmire = spawn_near(SM_RAZMIRE, 3489, 3296, 0), ulsquire = spawn_near(SM_ULSQUIRE, 3496, 3289, 0);
    STEP("SM: Razmire cured, his five shades taken on",
         SM_TALK(razmire, SM_RAZMIRE_CURED, 15, "What are all these shadow creatures?", "Yes, I'll dispatch those dark and evil creatures."));
    static const int shadow[8][2] = {{3483, 3295}, {3493, 3293}, {3488, 3288}, {3492, 3285}, {3496, 3296}, {3501, 3294}, {3501, 3297}, {3500, 3286}};
    for (int k = 0; k < 64 && (qvar(Q) < 40 || held(remains) < 5); k++) {
        if (!fight(spawn_near(SM_SHADOW, shadow[k & 7][0], shadow[k & 7][1], 0), 1500)) {
            dv_why[0] = 0;
            ticks(5);
            continue;
        }
        take(remains, 20);
    }
    STEP("SM: five shades killed, five remains held", qvar(Q) == 40 && held(remains) >= 5);
    STEP("SM: two remains for Razmire, his general store", SM_TALK(razmire, SM_RAZMIRE_CURED, 45, "Can I see the general store please?"));
    for (int k = 0; k < 6 && AG->modal != WORLD_MODAL_SHOP; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        uint16_t s = world_npc_type(W, razmire) == SM_RAZMIRE_CURED ? OSRS_OBJ_NONE : sm_serum();
        if (world_npc_type(W, razmire) != SM_RAZMIRE_CURED && s == OSRS_OBJ_NONE) return dv_fail("no serum 207 for npc %u", W->s->npc_spawns[razmire].npc);
        if (!(s == OSRS_OBJ_NONE ? npc_op(razmire, 1, OPTS("Can I see the general store please?"))
                                 : use_npc(s, razmire, OPTS("Can I see the general store please?"))))
            dv_why[0] = 0, ticks(3);
    }
    STEP("SM: Razmire's general store open", AG->modal == WORLD_MODAL_SHOP);
    close_modal();
    STEP("SM: one shown to Ulsquire", SM_TALK(ulsquire, SM_ULSQUIRE_CURED, 47));
    STEP("SM: Ulsquire on the temple", SM_TALK(ulsquire, SM_ULSQUIRE_CURED, 50, "What can you tell me about that temple?", "Ok thanks"));
    return 1;
}

/** The temple wall or corner at the lowest stage, its stage in *level (11 when all are whole). */
static WorldLoc sm_low_wall(int* level) {
    static const int walls[15][2] = {{3504, 3314}, {3504, 3315}, {3504, 3316}, {3504, 3317}, {3504, 3318}, {3505, 3314}, {3505, 3318}, {3506, 3318},
                                     {3507, 3314}, {3507, 3318}, {3508, 3314}, {3508, 3315}, {3508, 3316}, {3508, 3317}, {3508, 3318}};
    WorldLoc best = {.src = WORLD_NONE32};
    *level = 11;
    for (int k = 0; k < 15; k++)
        for (int c = 0; c <= 10; c++)
            for (int corner = 0; corner < 2; corner++) {
                WorldLoc l = wmt_loc_at(W, tile_of(walls[k][0], walls[k][1], 0), (uint32_t)((corner ? WMT_CORNER : WMT_WALL) + c));
                if (l.src != WORLD_NONE32 && c < *level && c < 10) best = l, *level = c;
            }
    return best;
}

/** One repair op on the lowest temple wall (a whole one when all are), kept up for t ticks (the engine's repair re-ops it), the shades
    attacking fought first. */
static int sm_repair(int t) {
    for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
    int level;
    WorldLoc l = sm_low_wall(&level);
    if (l.src == WORLD_NONE32) l = wmt_loc_at(W, tile_of(3504, 3315, 0), WMT_WALL + 10);
    DV_TRY(go_loc(l, 1));
    if (!click(loc_class(l, 1))) return dv_fail("temple wall repair masked");
    ticks(t);
    return 1;
}

/** Shades of Mort'ton from a fresh account: to Ulsquire's word on the temple, then the temple repaired from Razmire's building store
    materials, more repairs until the sanctity holds 11%, the altar lit and olive oil sanctified, pyre logs made and a Loar shade cremated
    on a funeral pyre, Ulsquire told. */
static int goal_mortton(void) {
    enum { Q = OSRS_QUEST_SHADESOFMORTTON, PYRE = 4093, PYRE_LOGS = 4094, PYRE_BONES = 4100 };
    DV_TRY(goal_mortton_temple_word());
    uint16_t plank = O("woodplank"), paste = O("swamppaste"), brick = O("limestonebrick"), hammer = O("hammer"), tinder = O("tinderbox"),
             oil = O("oliveoil4"), sacred = O("sacred_oil4"), logs = O("logs"), pyre_logs = O("logs_pyre"), remains = O("shade_bones1");
    uint32_t ulsquire = spawn_near(SM_ULSQUIRE, 3496, 3289, 0);
    DV_TRY(get(hammer, 1) && get(tinder, 1) && get(oil, 1) && get(logs, 1));
    for (int k = 0; k < 400 && qvar(Q) < 60; k++) {
        if (wmt_get(W, (uint32_t)AI, OSRS_QUEST_VAR_MT_RESOURCES) < 200 && !(held(plank) && held(paste) >= 5 && held(brick)))
            DV_TRY(get(plank, 2) && get(paste, 10) && get(brick, 2));
        if (!sm_repair(8)) dv_why[0] = 0;
    }
    STEP("SM: the temple repaired", qvar(Q) == 60);
    WorldLoc altar = {.src = WORLD_NONE32};
    for (int k = 0; k < 60 && !held(sacred); k++) {
        uint32_t at = tile_of(WMT_ALTAR_X, WMT_ALTAR_Y, 0);
        if (wmt_get(W, (uint32_t)AI, OSRS_QUEST_VAR_MT_SANCTITY) < 330) {
            if (!sm_repair(40)) dv_why[0] = 0;
        } else if ((altar = wmt_loc_at(W, at, 4090)).src != WORLD_NONE32) {
            if (!USE_LOC(oil, altar)) dv_why[0] = 0;
        } else if ((altar = wmt_loc_at(W, at, WMT_ALTAR_NOFIRE)).src != WORLD_NONE32) {
            if (!LOC_OP(altar, 1)) dv_why[0] = 0;
            UNTIL(wmt_loc_at(W, at, 4090).src != WORLD_NONE32, 40);
        } else if (!sm_repair(5)) dv_why[0] = 0;
    }
    STEP("SM: sacred oil from the lit altar", (held(sacred) && qvar(Q) == 65) ||
         dv_fail("progress %d sanctity %u tinderbox %u oil %u message %u nofire %d lit %d", qvar(Q), wmt_get(W, (uint32_t)AI, OSRS_QUEST_VAR_MT_SANCTITY),
                 held(tinder), held(oil), AG->message, wmt_loc_at(W, tile_of(WMT_ALTAR_X, WMT_ALTAR_Y, 0), WMT_ALTAR_NOFIRE).src != WORLD_NONE32,
                 wmt_loc_at(W, tile_of(WMT_ALTAR_X, WMT_ALTAR_Y, 0), 4090).src != WORLD_NONE32));
    STEP("SM: pyre logs", use_held("sacred_oil4", "logs") && held(pyre_logs) && qvar(Q) == 70);
    WorldLoc pyre = loc_near(PYRE, 3504, 3275, 0);
    STEP("SM: logs on the pyre", USE_LOC(pyre_logs, pyre) && qvar(Q) == 75);
    WorldLoc stacked = wmt_loc_at(W, pyre.tile, PYRE_LOGS);
    STEP("SM: remains on the logs", stacked.src != WORLD_NONE32 && USE_LOC(remains, stacked));
    WorldLoc bones = wmt_loc_at(W, pyre.tile, PYRE_BONES);
    STEP("SM: the pyre lit", bones.src != WORLD_NONE32 && LOC_OP(bones, 1));
    UNTIL(qvar(Q) == 80, 60);
    STEP("SM: a shade cremated", qvar(Q) == 80);
    STEP("SM: Ulsquire told", SM_TALK(ulsquire, SM_ULSQUIRE_CURED, 85));
    return expect(qdone(Q), "Shades of Mort'ton not done");
}

/* ---- the Barrows ---- */

/** A fresh account through Priest in Peril to the Barrows chest: a dig on Ahrim's mound starts the run, the stairs and a dig on the tunnel
    brother's mound when Ahrim is not him, his sarcophagus into the tunnels, the outer room before the open centre door, one of its
    monsters killed (a reward needs a kill), the puzzle answered (again after the attackers die: a hit closes it), the chest opened and searched. The tunnel brother is left alive. */
static int goal_barrows(void) {
    static const int mound[6][2] = {{3565, 3289}, {3575, 3298}, {3577, 3283}, {3565, 3276}, {3554, 3283}, {3557, 3297}};
    static const uint32_t sarc[6] = {20770, 20720, 20722, 20771, 20721, 20772}, stairs_ahrim = 20667;
    /* The centre doors e, i, j, l (barrows_door_<x>_r is 20681 + the letter): the outer door tile, a tile of the room before it, its monster. */
    static const struct { int door; int dx, dy, rx, ry; uint32_t npc; } centre[4] = {{4, 3552, 9705, 3552, 9707, 1685}, {8, 3541, 9694, 3539, 9694, 1679},
                                                                                     {9, 3562, 9694, 3564, 9694, 1683}, {11, 3552, 9684, 3552, 9682, 1678}};
    DV_TRY(pip_warned());
    DV_TRY(prepare(40, "shark", 20));
    DV_TRY(get(O("spade"), 1));
    DV_TRY(go(mound[0][0], mound[0][1], 0, 0));
    STEP("Barrows: a dig into Ahrim's crypt", inv_op(O("spade"), 1) && (wait_idle(10), AG->plane == 3));
    uint32_t b = osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BR_TUNNEL) - 1;
    if (b) {
        STEP("Barrows: Ahrim's stairs", LOC_OP(qloc(stairs_ahrim), 1) && AG->plane == 0);
        DV_TRY(go(mound[b][0], mound[b][1], 0, 0));
        STEP("Barrows: a dig into the tunnel brother's crypt", inv_op(O("spade"), 1) && (wait_idle(10), AG->plane == 3));
    }
    STEP("Barrows: the hidden tunnel", LOC_OP(qloc(sarc[b]), 1, "Yeah I'm fearless!") && AG->plane == 0);
    int c = 0;
    while (osrs_quest_var_get(AG->quest, *WBR_DOORS[centre[c].door])) c++;
    DV_TRY(go(centre[c].rx, centre[c].ry, 0, 1));
    for (int k = 0; k < 6 && !osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BR_KILLED_MONSTER); k++) {
        uint32_t a = attacker();
        DV_TRY(fight(a != WORLD_NONE32 ? a : spawn_near(centre[c].npc, centre[c].rx, centre[c].ry, 0), 1500));
    }
    STEP("Barrows: a tunnel kill", osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BR_KILLED_MONSTER) > 0);
    WorldLoc door = loc_near(20681 + (uint32_t)centre[c].door, centre[c].dx, centre[c].dy, 0);
    for (int k = 0; k < 8 && !osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BR_SOLVED); k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        if (!LOC_OP(door, 1, "Picture 6731", "Picture 6725", "Picture 6719", "Picture 6713")) dv_why[0] = 0;
    }
    STEP("Barrows: the puzzle door", osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BR_SOLVED));
    WorldLoc chest = loc_near(20973, 3551, 9695, 0);
    STEP("Barrows: the chest opened", LOC_OP(chest, 1));
    STEP("Barrows: the chest searched", LOC_OP(chest, 1) && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_BR_LOOTED));
    return 1;
}

/* ---- Death Plateau ---- */

enum { DP_DENULTH = 4083, DP_SABA = 4093, DP_TENZING = 4094, DP_HAROLD = 4101, DP_EOHRIC = 4103, DP_DUNSTAN = 4105 };

static uint32_t dp_npc(uint32_t npc) { return spawn_near(npc, 2898, 3560, 0); }

/** Into Harold's room (the knocked door at 2906,3543 upstairs in the Burthorpe castle) unless already there. */
static int dp_harold_room(void) {
    if (AG->plane == 1 && AG->p.y < 3543 && AG->p.x <= 2906 && AG->p.x >= 2900) return 1;
    return LOC_OP(loc_near(3747, 2906, 3543, 1), 1) && AG->p.y < 3543;
}

/** One game of dice with Harold at the smallest bet he cannot cover (a win bankrupts him), else 1000. gold: his coins. */
static int dp_game(uint32_t gold) {
    static const char* const bets[] = {"10 coins", "50 coins", "100 coins", "500 coins", "1000 coins"};
    static const uint32_t amount[] = {10, 50, 100, 500, 1000};
    int k = 0;
    while (k < 4 && amount[k] <= gold) k++;
    return NPC_OP(dp_npc(DP_HAROLD), 1, "Would you like to gamble?", bets[k]);
}

static int q_death_plateau(void) {
    const int Q = OSRS_QUEST_DEATHPLATEAU;
    if (qdone(Q)) return 1;
    uint16_t ale = obj_named("asgarnian_ale"), blurb = obj_named("blurberry_special"), iou = obj_named("death_iou"), combo = obj_named("death_combination");
    DV_TRY(bank_except(NULL));
    DV_TRY(earn(25000));
    DV_TRY(get(ale, 1));
    DV_TRY(get(blurb, 1));

    STEP("DP: Denulth", NPC_OP(dp_npc(DP_DENULTH), 1, "Do you have any quests for me?", "No but perhaps I could try and find one?") && qvar(Q) == 10);
    STEP("DP: Eohric names Harold", NPC_OP(dp_npc(DP_EOHRIC), 1, "I'm looking for the guard that was on last night.") && qvar(Q) == 20);
    STEP("DP: Harold refuses", dp_harold_room() && NPC_OP(dp_npc(DP_HAROLD), 1, "You're the guard that was on duty last night?") && qvar(Q) == 30);
    STEP("DP: Eohric, a drink", NPC_OP(dp_npc(DP_EOHRIC), 1) && qvar(Q) == 40);
    uint32_t c0 = coins();
    STEP("DP: an ale for Harold, a first game", dp_harold_room() && NPC_OP(dp_npc(DP_HAROLD), 1, "Would you like to gamble?", "500 coins") && !held(ale));
    for (int games = 1; qvar(Q) == 50 && games < 60; games++) {
        if (games == 6) STEP("DP: a Blurberry Special for Harold", dp_harold_room() && USE_NPC(blurb, dp_npc(DP_HAROLD)) && !held(blurb));
        STEP("DP: dice with Harold", dp_harold_room() && dp_game(100 + c0 - coins()));
    }
    STEP("DP: Harold's IOU", qvar(Q) == 55 && held(iou));
    STEP("DP: the IOU read", inv_op(iou, 1) && (wait_idle(40), held(combo)));
    static const char* const color[] = {"death_cannonball_blue", "death_cannonball_yellow", "death_cannonball_red", "death_cannonball_purple",
                                        "death_cannonball_green"};
    static const int at[5][3] = {{2894, 3562, 3676}, {2895, 3562, 3676}, {2894, 3563, 3677}, {2895, 3563, 3677}, {2895, 3564, 3676}};
    for (int k = 0; k < 5; k++) STEP("DP: a stone ball", get(obj_named(color[k]), 1));
    for (int k = 0; k < 5; k++) STEP("DP: a stone ball placed", USE_LOC(obj_named(color[k]), loc_near((uint32_t)at[k][2], at[k][0], at[k][1], 0)) && !held(obj_named(color[k])));
    STEP("DP: the equipment room unlocked", qvar(Q) == 70);
    const uint16_t keep[] = {combo, 0};
    DV_TRY(bank_except(keep));
    DV_TRY(ge_get(obj_named("iron_bar"), 1) && ge_get(obj_named("bread"), 10) && food(10));
    STEP("DP: Saba", NPC_OP(dp_npc(DP_SABA), 1, "Do you know of another way up Death Plateau?"));
    uint32_t tenzing = dp_npc(DP_TENZING);
    WorldLoc sherpa_door = loc_near(3746, 2820, 3558, 0);
    STEP("DP: into Tenzing's hut", enter_via(sherpa_door, W->npcs[tenzing].x, W->npcs[tenzing].y, 0));
    STEP("DP: Tenzing's climbing boots", NPC_OP(dp_npc(DP_TENZING), 1, "OK, I'll get those for you.") && held(obj_named("death_climbingboots")));
    STEP("DP: Dunstan", NPC_OP(dp_npc(DP_DUNSTAN), 1));
    STEP("DP: Denulth's certificate", NPC_OP(dp_npc(DP_DENULTH), 1) && held(obj_named("death_entrancecert")));
    STEP("DP: Dunstan's spiked boots", NPC_OP(dp_npc(DP_DUNSTAN), 1) && held(obj_named("death_spikedboots")));
    STEP("DP: into Tenzing's hut again", enter_via(sherpa_door, W->npcs[tenzing].x, W->npcs[tenzing].y, 0));
    STEP("DP: Tenzing's supplies and the map", NPC_OP(dp_npc(DP_TENZING), 1) && held(obj_named("death_secretwaymap")));
    STEP("DP: the secret path scouted", go(2866, 3611, 0, 2) && (wait_idle(40), converse(OPTS())));
    STEP("DP: Denulth takes the map", NPC_OP(dp_npc(DP_DENULTH), 1));
    return qdone(Q) ? 1 : dv_fail("Death Plateau not done (stage %d)", qvar(Q));
}

static int goal_death_plateau(void) { return q_death_plateau(); }

/** Removes worn obj through its EQUIP slot class. */
static int wearing(uint16_t obj) {
    const OsrsObjEquip* e = osrs_obj_equip(obj);
    return e && AG->worn.obj[e->wearpos[0]] == obj;
}

static int unwear(uint16_t obj) {
    int pos = osrs_obj_equip(obj)->wearpos[0];
    if (AG->worn.obj[pos] != obj) return 1;
    int k = 0;
    while (WORLD_GEAR_WEARPOS[k] != pos) k++;
    UNTIL(mask()[WMASK_EQUIP + WACT_SLOT + k], 10);
    if (!mask()[WMASK_EQUIP + WACT_SLOT + k]) return dv_fail("Remove of %s masked (%d free)", osrs_obj_gameval_name(obj), osrs_obj_inv_free_slots(&AG->inv));
    act[WHEAD_EQUIP] = WACT_SLOT + k;
    tick();
    UNTIL(AG->worn.obj[pos] == OSRS_OBJ_NONE, 3);
    return AG->worn.obj[pos] == OSRS_OBJ_NONE ? 1 : dv_fail("%s still worn (message %u, %d free)", osrs_obj_gameval_name(obj), AG->message, osrs_obj_inv_free_slots(&AG->inv));
}

/** The inventory banked but keep, every worn obj with a negative magic attack bonus taken off and banked too (gear_up's metal helm,
    platebody, platelegs and kiteshield sum to -65, an attack roll of 0, so no cast in them hits), and the mystic set worn instead (wiki
    Mystic robes: Magic 40 and Defence 20, a positive magic attack bonus and some defence). */
static int bank_for_magic(const uint16_t* keep) {
    DV_TRY(bank_except(keep));
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        uint16_t o = AG->worn.obj[s];
        if (o != OSRS_OBJ_NONE && osrs_obj_equip(o)->bonus[OSRS_OBJ_BONUS_ATTACK_MAGIC] < 0) DV_TRY(unwear(o));
    }
    DV_TRY(bank_except(keep));
    static const char* const mystic[] = {"mystic_hat", "mystic_robe_top", "mystic_robe_bottom", "mystic_gloves", "mystic_boots"};
    for (int k = 0; k < 5; k++) DV_TRY(get(O(mystic[k]), 1) && wear(O(mystic[k])));
    return 1;
}


/* ---- Waterfall Quest ---- */

enum { WF_ALMERA = 4181, WF_GOLRIE = 4183, WF_RAFT = 1987, WF_BOOKCASE = 1989, WF_GOLRIE_CRATE = 1990, WF_GOLRIE_GATE = 1991, WF_TOMBSTONE = 1992,
       WF_TOMB = 1993, WF_CHEST = 1994, WF_ROCK = 1996, WF_FALLS_CRATE = 1999, WF_BAX_DOOR_2 = 2002, WF_PILLAR = 2005, WF_STATUE = 2006,
       WF_LEDGE_DOOR = 2010, WF_CHALICE = 2014, WF_TREE = 2020 };

/** From the mainland: the raft to Hudon's island, the rope to the rock and on the overhanging tree, onto the ledge at 2511,3463. */
static int wf_ledge(void) {
    uint16_t rope = obj_named("rope");
    if (AG->p.x == 2511 && AG->p.y == 3463) return 1;
    DV_TRY(LOC_OP(loc_near(WF_RAFT, 2509, 3494, 0), 1));
    UNTIL(AG->p.x == 2512 && AG->p.y == 3481, 20);
    DV_TRY(use_here(rope, loc_near(WF_ROCK, 2512, 3468, 0)));
    UNTIL(AG->p.x == 2513 && AG->p.y == 3468, 20);
    DV_TRY(use_here(rope, loc_near(WF_TREE, 2512, 3465, 0)));
    UNTIL(AG->p.x == 2511 && AG->p.y == 3463, 20);
    return AG->p.x == 2511 && AG->p.y == 3463 ? 1 : dv_fail("not on the ledge (at %d,%d)", AG->p.x, AG->p.y);
}

static int q_waterfall(void) {
    const int Q = OSRS_QUEST_WATERFALL;
    if (qdone(Q)) return 1;
    uint16_t rope = obj_named("rope"), book = obj_named("baxtorian_book_waterfall_quest"), key = obj_named("golrie_key_waterfall_quest"),
             pebble = obj_named("glarials_pebble_waterfall_quest"), amulet = obj_named("glarials_amulet_waterfall_quest"),
             urn = obj_named("glarials_urn_full_waterfall_quest");
    static const char* const runes[3] = {"airrune", "waterrune", "earthrune"};
    DV_TRY(melee_ready(40, 0));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(rope, 1));
    for (int r = 0; r < 3; r++) DV_TRY(get(obj_named(runes[r]), 6));
    DV_TRY(food(10));
    STEP("WF: Almera", NPC_OP(spawn_near(WF_ALMERA, 2521, 3495, 0), 1, "Yes.") && qvar(Q) >= 1);
    STEP("WF: the raft", LOC_OP(loc_near(WF_RAFT, 2509, 3494, 0), 1));
    UNTIL(qvar(Q) == 2, 10);
    STEP("WF: on Hudon's island", AG->p.x == 2512 && AG->p.y == 3481);
    STEP("WF: the bookcase", LOC_OP(loc_near(WF_BOOKCASE, 2519, 3426, 1), 1) && held(book));
    STEP("WF: the book read", inv_op(book, 1) && (wait_idle(40), converse(OPTS())) && qvar(Q) == 3);
    STEP("WF: Golrie's crate", LOC_OP(loc_near(WF_GOLRIE_CRATE, 2548, 9566, 0), 1) && held(key));
    STEP("WF: Golrie's gate unlocked", USE_LOC(key, loc_near(WF_GOLRIE_GATE, 2515, 9575, 0)));
    STEP("WF: Golrie's pebble", NPC_OP(spawn_near(WF_GOLRIE, 2515, 9580, 0), 1) && held(pebble));
    STEP("WF: out to Glarial's tombstone", go(2558, 3446, 0, 3));
    for (int k = 0; k < OSRS_WORN_SLOTS; k++)
        if (AG->worn.obj[k] != OSRS_OBJ_NONE && osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, AG->worn.obj[k])) DV_TRY(unwear(AG->worn.obj[k]));
    for (int k = 0; k < OSRS_INVENTORY_SIZE; k++)
        if (AG->inv.obj[k] != OSRS_OBJ_NONE && osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, AG->inv.obj[k])) {
            DV_TRY(drop(AG->inv.obj[k]));
            k = -1;
        }
    STEP("WF: the pebble on Glarial's tombstone", USE_LOC(pebble, loc_near(WF_TOMBSTONE, 2558, 3445, 0)));
    UNTIL(qvar(Q) == 4, 10);
    STEP("WF: down into Glarial's tomb", qvar(Q) == 4);
    STEP("WF: Glarial's chest and tomb", LOC_OP(loc_near(WF_CHEST, 2530, 9844, 0), 1) && LOC_OP(loc_near(WF_TOMB, 2542, 9812, 0), 1) && held(amulet) && held(urn));
    STEP("WF: the amulet worn", wear(amulet));
    for (int r = 0; r < 3; r++) DV_TRY(get(obj_named(runes[r]), 6));
    DV_TRY(get(rope, 1));
    STEP("WF: onto the ledge", wf_ledge());
    STEP_WAIT("WF: into the falls", LOC_OP(loc_near(WF_LEDGE_DOOR, 2511, 3464, 0), 1), qvar(Q) == 5);
    STEP("WF: the falls crate", LOC_OP(loc_near(WF_FALLS_CRATE, 2589, 9888, 0), 1));
    STEP_WAIT("WF: the chalice room door", LOC_OP(loc_near(WF_BAX_DOOR_2, 2566, 9901, 0), 1), qvar(Q) == 6);
    static const int pillar[6][2] = {{2562, 9910}, {2562, 9912}, {2562, 9914}, {2569, 9910}, {2569, 9912}, {2569, 9914}};
    for (int p = 0; p < 6; p++)
        for (int r = 0; r < 3; r++) STEP("WF: a rune on a pillar", USE_LOC(obj_named(runes[r]), loc_near(WF_PILLAR, pillar[p][0], pillar[p][1], 0)));
    STEP_WAIT("WF: the amulet on the statue", unwear(amulet) && USE_LOC(amulet, loc_near(WF_STATUE, 2565, 9916, 0)), qvar(Q) == 8);
    STEP_WAIT("WF: the urn on the chalice", USE_LOC(urn, loc_near(WF_CHALICE, AG->p.x, AG->p.y, AG->plane)), qdone(Q));
    return qdone(Q) ? 1 : dv_fail("Waterfall Quest not done (progress %d)", qvar(Q));
}

static int goal_waterfall(void) { return q_waterfall(); }

/* ---- Temple of Ikov ---- */

static int q_temple_of_ikov(void) {
    const int Q = OSRS_QUEST_TEMPLEOFIKOV;
    if (qdone(Q)) return 1;
    uint16_t pendant = obj_named("ikov_pendantoflucien"), armadyl = obj_named("ikov_pendantofarmardyl"), boots = obj_named("ikov_bootsoflightness"),
             lever = obj_named("ikov_lever"), arrows = obj_named("ice_arrow"), bow = obj_named("yew_shortbow"), roots = obj_named("limpwurt_root"),
             candle = obj_named("unlit_candle"), lit = obj_named("lit_candle"), tinder = obj_named("tinderbox"), knife = obj_named("knife");
    DV_TRY(train(OSRS_SKILL_THIEVING, 42));
    DV_TRY(train(OSRS_SKILL_RANGED, 40));
    DV_TRY(melee_ready(40, 0));
    DV_TRY(armour_up());
    DV_TRY(bank_except(NULL));
    uint16_t chaps = obj_named("dragonhide_chaps"), vambs = obj_named("dragon_vambraces"), recoil = obj_named("ring_of_recoil");
    uint16_t fish = obj_named("shark");
    DV_TRY(get(candle, 1) && get(tinder, 1) && get(knife, 1) && get(bow, 1) && get(chaps, 1) && get(vambs, 1) && wear(vambs) && ge_get(fish, 20) &&
           get(recoil, 1));
    STEP("Ikov: into the Flying Horse Inn", go(2570, 3321, 0, 1));
    uint32_t lucien = WORLD_NONE32;
    for (int t = 0; t < 10 && (lucien = owned_npc(13609)) == WORLD_NONE32; t++) tick();
    STEP("Ikov: Lucien", lucien != WORLD_NONE32 && TALK_HERE(lucien, "I'm a mighty hero!", "That sounds like a laugh!") && qvar(Q) == 10 && held(pendant));
    const uint16_t keep[] = {pendant, candle, tinder, knife, bow, fish, chaps, vambs, recoil, 0};
    STEP("Ikov: the pendant worn", wear(pendant));
    DV_TRY(bank_except(keep));
    STEP("Ikov: a candle lit", use_on_item(tinder, candle) && held(lit));
    STEP("Ikov: down the ladder", LOC_OP(loc_near(17384, 2677, 3405, 0), 1) && AG->p.y > 9000);
    STEP("Ikov: the dark stairs", LOC_OP(loc_near(98, 2650, 9804, 0), 1) && AG->p.y < 9790);
    WorldLoc web = loc_near(733, 2654, 9766, 0);
    for (int t = 0; t < 12 && AG->p.y < 9766; t++) LOC_OP(web, 1);
    STEP("Ikov: through the web", AG->p.y >= 9766 || go(2654, 9767, 0, 1));
    STEP("Ikov: the boots of lightness", take(boots, 40) && wear(boots));
    for (int t = 0; t < 12 && AG->p.y >= 9766; t++) LOC_OP(web, 1);
    STEP("Ikov: back through the web", AG->p.y < 9766);
    STEP("Ikov: back up the stairs", LOC_OP(loc_near(96, 2638, 9763, 0), 1) && AG->p.y > 9790);
    STEP("Ikov: the doors of fear", LOC_OP(loc_near(94, 2662, 9815, 0), 1) && AG->p.y >= 9815);
    STEP("Ikov: at the bridge", go(2651, 9828, 0, 0));
    uint16_t kit[OSRS_INVENTORY_SIZE + 5], worn[5];
    uint32_t kit_n[OSRS_INVENTORY_SIZE + 5];
    int nk = 0, nw = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        uint16_t o = AG->inv.obj[s];
        int seen = o == OSRS_OBJ_NONE || o == lit || o == COINS;
        for (int k = 0; k < nk; k++) seen |= kit[k] == o;
        if (!seen) kit[nk] = o, kit_n[nk++] = held(o);
    }
    for (int k = 0; k < nk; k++)
        while (held(kit[k])) STEP("Ikov: lightened for the bridge", drop(kit[k]));
    for (int k = 0; DV_RUNE_SET[k]; k++) {
        uint16_t o = obj_named(DV_RUNE_SET[k]);
        if (!wearing(o)) continue;
        STEP("Ikov: armour off for the bridge", unwear(o) && drop(o));
        worn[nw++] = o, kit[nk] = o, kit_n[nk++] = 1;
    }
    STEP("Ikov: over the bridge", go(2647, 9828, 0, 0));
    STEP("Ikov: the lever", go(2637, 9819, 0, 1) && take(lever, 40));
    STEP("Ikov: back over the bridge", go(2651, 9828, 0, 0));
    for (int t = 0, missing = 1; t < 400 && missing; t++) {
        missing = 0;
        for (int k = 0; k < nk; k++)
            if (held(kit[k]) + wearing(kit[k]) < kit_n[k])
                missing = 1, obj_take_class(kit[k]) && take(kit[k], 20);
        for (int k = 0; k < nw; k++)
            if (held(worn[k])) wear(worn[k]);
        tick();
    }
    STEP("Ikov: the dropped kit", held(bow) && held(knife) && held(tinder));
    for (int k = 0; k < 5 && held(lever); k++) defend() || USE_LOC(lever, loc_near(86, 2671, 9804, 0));
    STEP("Ikov: the lever fitted", !held(lever));
    STEP("Ikov: the south gate", LOC_OP(loc_near(89, 2662, 9803, 0), 1) && AG->p.y <= 9802);
    static const int chest[6][2] = {{2710, 9850}, {2719, 9838}, {2729, 9850}, {2738, 9835}, {2745, 9821}, {2747, 9848}};
    for (int r = 0; r < 400 && held(arrows) < 60; r++) LOC_OP(loc_near(103, chest[r % 6][0], chest[r % 6][1], 0), 1);
    STEP("Ikov: 60 ice arrows", held(arrows) >= 60);
    WorldLoc trap = loc_near(91, 2665, 9855, 0);
    STEP("Ikov: the trap searched and pulled", LOC_OP(trap, 2) && qvar(Q) == 20 && LOC_OP(trap, 1) && qvar(Q) == 30);
    STEP("Ikov: the next door", LOC_OP(loc_near(92, 2648, 9857, 0), 1) && AG->p.y >= 9858);
    STEP("Ikov: the Fire Warrior's door", LOC_OP(loc_near(93, 2646, 9870, 0), 1));
    uint32_t fw = WORLD_NONE32, deaths = W->tally[AI].deaths;
    for (int t = 0; t < 10 && (fw = owned_npc(3448)) == WORLD_NONE32; t++) tick();
    STEP("Ikov: d'hide and the bow on rapid", fw != WORLD_NONE32 && drop(knife) && drop(tinder) && wear(recoil) && wear(chaps) && wear(bow) && stance(1));
    for (int round = 0; round < 20 && qvar(Q) < 40 && W->tally[AI].deaths == deaths; round++) {
        if (held(arrows)) wear(arrows);
        fight(fw, 600);
        for (int t = 0; t < 40 && obj_take_class(arrows); t++) take(arrows, 10);
    }
    for (int t = 0; t < 600 && qvar(Q) < 40 && W->tally[AI].deaths == deaths; t++) upkeep(), tick();
    STEP("Ikov: the Fire Warrior killed with ice arrows and a ring of recoil", qvar(Q) == 40);
    STEP("Ikov: past the Fire Warrior", LOC_OP(loc_near(93, 2646, 9870, 0), 1) && AG->p.y >= 9871);
    const uint16_t keep2[] = {lit, 0};
    STEP("Ikov: 20 limpwurt roots fetched", bank_except(keep2) && get(roots, 20));
    STEP("Ikov: Winelda", NPC_OP(spawn_near(3447, 2664, 9876, 0), 1));
    UNTIL(qvar(Q) == 60 && AG->p.x >= 2660, 20);
    STEP("Ikov: over the lava", qvar(Q) == 60 && AG->p.x >= 2660);
    STEP("Ikov: the brick wall", LOC_OP(loc_near(1597, 2643, 9892, 0), 1) && AG->p.y >= 9893);
    STEP("Ikov: the Guardians", unwear(pendant) &&
                                    NPC_OP(spawn_near(3445, 2645, 9897, 0), 1, "I seek the Staff of Armadyl.", "Lucien will give me a grand reward for it!",
                                           "You're right, it's time for my yearly bath.", "Ok! I'll help!") &&
                                    qvar(Q) == 70 && held(armadyl));
    STEP("Ikov: home from the Guardians' room", home_teleport());
    STEP("Ikov: armed for Lucien", unwear(bow) && best_scimitar() && wear(armadyl));
    STEP("Ikov: Lucien's door", LOC_OP(loc_near(102, 3122, 3488, 0), 1));
    uint32_t l2 = WORLD_NONE32;
    for (int t = 0; t < 10 && (l2 = owned_npc(13607)) == WORLD_NONE32; t++) tick();
    STEP("Ikov: Lucien killed with the Armadyl pendant", l2 != WORLD_NONE32 && fight(l2, 1500));
    converse(OPTS());
    return qdone(Q) ? 1 : dv_fail("Temple of Ikov not done (progress %d)", qvar(Q));
}

static int goal_temple_of_ikov(void) { return q_temple_of_ikov(); }

/* ---- Troll Stronghold ---- */

enum { TS_DENULTH = 4083, TS_TENZING = 4094, TS_DUNSTAN = 4105, TS_GENERAL = 4120, TS_DAD = 4130, TS_TWIG = 4133, TS_BERRY = 4134 };

/** Pickpockets (op 3) npc spawn i until obj is held, taking it from the floor when it lands there (the npc died, or the pack was full);
    a full pack first drops its last slot when that holds nothing listed in dv_keep. */
static int steal(uint32_t i, uint16_t obj) {
    for (int t = 0; t < 3000 && !held(obj); t++) {
        uint16_t last = AG->inv.obj[OSRS_INVENTORY_SIZE - 1];
        if (!osrs_obj_inv_free_slots(&AG->inv) && !keep_listed(last) && !busy()) {
            DV_TRY(drop(last));
            continue;
        }
        if (obj_take_class(obj)) {
            DV_TRY(take(obj, 20));
            continue;
        }
        if (busy() || W->npcs[i].mode == WORLD_NPC_DEAD) {
            upkeep();
            tick();
            continue;
        }
        if (cheb(AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y) > 3) DV_TRY(go_npc(i));
        int c = npc_class(i, 3);
        if (c) act[WHEAD_PRIMARY] = c;
        upkeep();
        tick();
    }
    return held(obj) ? 1 : dv_fail("no %s from npc %u", osrs_obj_gameval_name(obj), W->s->npc_spawns[i].npc);
}

static int q_troll_stronghold(void) {
    const int Q = OSRS_QUEST_TROLLSTRONGHOLD;
    if (qdone(Q)) return 1;
    DV_TRY(q_death_plateau());
    DV_TRY(train(OSRS_SKILL_AGILITY, 15));
    DV_TRY(train(OSRS_SKILL_THIEVING, 30));
    DV_TRY(melee_ready(65, 0));
    uint16_t climbing = obj_named("death_climbingboots"), pkey = obj_named("troll_key_prison");
    const uint16_t keep[] = {climbing, 0};
    DV_TRY(get(climbing, 1));
    DV_TRY(bank_except(keep));
    DV_TRY(armour_up());
    DV_TRY(ge_get(obj_named("shark"), 23) && get(obj_named("4dose2attack"), 1) && get(obj_named("4dose2strength"), 1));
    STEP("TS: Denulth", NPC_OP(dp_npc(TS_DENULTH), 1, "How goes your fight with the trolls?", "Is there anything I can do to help?", "I'll get Godric back!") &&
                            qvar(Q) == 10);
    uint32_t tenzing = dp_npc(TS_TENZING);
    if (comp(tile_of(AG->p.x, AG->p.y, AG->plane)) != comp(tile_of(W->npcs[tenzing].x, W->npcs[tenzing].y, 0)))
        STEP("TS: into Tenzing's hut by the back door", LOC_OP(loc_near(3745, 2822, 3555, 0), 1) &&
                                                             comp(tile_of(AG->p.x, AG->p.y, AG->plane)) == comp(tile_of(W->npcs[tenzing].x, W->npcs[tenzing].y, 0)));
    if (!held(climbing)) STEP("TS: climbing boots", TALK_SEQ(tenzing, "Can I buy some Climbing boots?", "OK, sounds good.", "Nothing, thanks!") && held(climbing));
    STEP("TS: climbing boots worn", wear(climbing));
    WorldLoc rocks = loc_near(3748, 2856, 3612, 0);
    for (int k = 0; k < 20 && AG->p.y < 3613; k++) LOC_OP(rocks, 1);
    STEP("TS: the boots rock climbed", AG->p.y >= 3613);
    uint32_t dad = spawn_near(TS_DAD, 2913, 3618, 0);
    STEP("TS: Dad's challenge", NPC_OP(dad, 1, "I accept your challenge!"));
    STEP("TS: Dad killed", drink("2attack") && drink("2strength") && fight(dad, 3000) && qvar(Q) == 20);
    STEP("TS: the arena exit", LOC_OP(loc_near(3785, 2916, 3629, 0), 1) && AG->p.y >= 3629);
    STEP("TS: into the stronghold", LOC_OP(loc_near(3771, 2839, 3689, 0), 1) && AG->plane == 2);
    STEP("TS: a troll general killed", fight(spawn_near(TS_GENERAL, 2850, 10090, 2), 2000) && take(pkey, 30));
    STEP("TS: the prison door", LOC_OP(loc_near(3780, 2848, 10107, 1), 1) && !held(pkey));
    STEP("TS: Twig's key", steal(spawn_near(TS_TWIG, 2832, 10080, 0), obj_named("troll_key_godric")));
    STEP("TS: Godric's cell", LOC_OP(loc_near(3767, 2832, 10078, 0), 1));
    STEP("TS: Berry's key", steal(spawn_near(TS_BERRY, 2832, 10080, 0), obj_named("troll_key_eadgar")));
    STEP("TS: Eadgar's cell", LOC_OP(loc_near(3765, 2832, 10082, 0), 1));
    STEP("TS: the secret exit", LOC_OP(loc_near(3761, 2823, 10048, 0), 1) && AG->plane == 0 && AG->p.y < 4000);
    STEP("TS: Dunstan", NPC_OP(dp_npc(TS_DUNSTAN), 1) || (home_teleport() && NPC_OP(dp_npc(TS_DUNSTAN), 1)));
    return qdone(Q) ? 1 : dv_fail("Troll Stronghold not done (progress %d)", qvar(Q));
}

static int goal_troll_stronghold(void) { return q_troll_stronghold(); }

/** Eadgar's Ruse: Druidic Ritual, Death Plateau, Troll Stronghold and Herblore 31, Sanfew, Eadgar, Burntmeat, the zoo's drunk parrot,
    the parrot under the prison rack, the scarecrow's logs, chickens, grain and Tegid's robe, the troll truth potion, the parrot back, the
    fake man for Burntmeat, the kitchen drawer's key, the storeroom's goutweed, Sanfew. */
static int goal_eadgars_ruse(void) {
    enum { Q = OSRS_QUEST_EADGARSRUSE, SANFEW = 5044, EADGAR = 4118, BURNTMEAT = 4157, TEGID = 4766, PETE = 4769, THISTLE = 4767, HATCH = 4043,
           RACK = 3821, DRAWERS = 3816, DRAWERS_OPEN = 3817, STOREROOM = 3810, CRATE = 3822, FIRE = 26185 };
    if (qdone(Q)) return 1;
    if (!qdone(OSRS_QUEST_DRUIDICRITUAL)) DV_TRY(q_druidic_ritual());
    if (!qdone(OSRS_QUEST_TROLLSTRONGHOLD)) DV_TRY(q_troll_stronghold());
    DV_TRY(train(OSRS_SKILL_HERBLORE, 31));
    DV_TRY(QTALK(SANFEW, "Have you any more work for me, to help reclaim the circle?", "I'll do it."));
    DV_TRY(expect(qvar(Q) == 10, "Sanfew gave no quest"));
    uint32_t eadgar = spawn_near(EADGAR, 2890, 10086, 2);
    DV_TRY(TALK_SEQ(eadgar, "I need to find some goutweed.", "No thanks, Eadgar."));
    DV_TRY(QTALK(BURNTMEAT));
    DV_TRY(expect(qvar(Q) == 25, "Burntmeat set no task"));
    DV_TRY(TALK_SEQ(eadgar, "No thanks, Eadgar."));
    DV_TRY(expect(qvar(Q) == 30, "Eadgar asked for no parrot"));
    DV_TRY(get(O("pineapple"), 1) && get(O("knife"), 1) && get(O("vodka"), 1));
    DV_TRY(use_on_item(O("knife"), O("pineapple")) && qafter(QSEQ("Dice the pineapple.")));
    DV_TRY(QTALK(PETE, "When did you add it?"));
    DV_TRY(QTALK(PETE, "What do you feed them?"));
    DV_TRY(use_on_item(O("pineapple_chunks"), O("vodka")));
    DV_TRY(USE_LOC(O("eadgar_alco_chunks"), loc_near(HATCH, 2611, 3285, 0)));
    UNTIL(held(O("eadgar_drunk_parrot")), 10);
    DV_TRY(expect(held(O("eadgar_drunk_parrot")), "no parrot caught"));
    DV_TRY(TALK_SEQ(eadgar, "No thanks, Eadgar."));
    DV_TRY(expect(qvar(Q) == 50, "Eadgar explained no plan"));
    DV_TRY(USE_LOC(O("eadgar_drunk_parrot"), loc_near(RACK, 2828, 10096, 0)));
    DV_TRY(expect(qvar(Q) == 60, "the parrot is not hidden"));
    DV_TRY(get(O("logs"), 1) && get(O("raw_chicken"), 5) && get(O("grain"), 10));
    DV_TRY(TALK_SEQ(eadgar, "No thanks, Eadgar."));
    DV_TRY(QTALK(TEGID, "Sanfew won't be happy..."));
    DV_TRY(expect(held(O("eadgar_dirty_druid_robe")), "no robe from Tegid"));
    DV_TRY(TALK_SEQ(eadgar, "No thanks, Eadgar."));
    DV_TRY(expect(qvar(Q) == 80, "the scarecrow is not stuffed"));
    DV_TRY(get(O("ranarrvial"), 1) && get(O("pestle_and_mortar"), 1));
    DV_TRY(NPC_OP(spawn_near(THISTLE, 2891, 3676, 0), 1));
    UNTIL(held(O("eadgar_troll_thistle")), 10);
    for (int k = 0; k < 6 && !held(O("eadgar_dried_troll_thistle")); k++) {
        DV_TRY(get(O("logs"), 1) && sk_burn(O("logs")));
        UNTIL(world_quest_loc_near(W, AG, FIRE, 8).src != WORLD_NONE32, 60);
        WorldLoc fire = world_quest_loc_near(W, AG, FIRE, 8);
        if (fire.src != WORLD_NONE32) DV_TRY(USE_LOC(O("eadgar_troll_thistle"), fire));
    }
    UNTIL(held(O("eadgar_dried_troll_thistle")), 10);
    DV_TRY(use_on_item(O("pestle_and_mortar"), O("eadgar_dried_troll_thistle")));
    UNTIL(held(O("eadgar_ground_troll_thistle")), 10);
    DV_TRY(use_on_item(O("eadgar_ground_troll_thistle"), O("ranarrvial")));
    DV_TRY(expect(held(O("eadgar_ground_troll_thistle_potion")), "no troll potion"));
    DV_TRY(TALK_SEQ(eadgar));
    DV_TRY(expect(qvar(Q) == 85, "Eadgar took no potion"));
    DV_TRY(LOC_OP(loc_near(RACK, 2828, 10096, 0), 1));
    DV_TRY(expect(qvar(Q) == 86, "the parrot is still under the rack"));
    DV_TRY(TALK_SEQ(eadgar, "No thanks, Eadgar."));
    DV_TRY(expect(held(O("eadgar_fake_man")), "no fake man"));
    DV_TRY(USE_NPC(O("eadgar_fake_man"), spawn_near(BURNTMEAT, 2844, 10057, 1), "I'll be going now."));
    DV_TRY(expect(qvar(Q) == 90, "Burntmeat took no fake man"));
    DV_TRY(LOC_OP(loc_near(DRAWERS, 2852, 10049, 1), 1));
    UNTIL(world_quest_loc_near(W, AG, DRAWERS_OPEN, 3).src != WORLD_NONE32, 10);
    DV_TRY(LOC_OP(world_quest_loc_near(W, AG, DRAWERS_OPEN, 3), 2));
    UNTIL(held(O("eadgar_troll_storeroom_key")), 10);
    DV_TRY(expect(held(O("eadgar_troll_storeroom_key")), "no storeroom key"));
    DV_TRY(LOC_OP(loc_near(STOREROOM, 2869, 10085, 0), 1));
    DV_TRY(expect(qvar(Q) == 100, "the storeroom is still locked"));
    DV_TRY(LOC_OP(loc_near(CRATE, 2856, 10074, 0), 1));
    UNTIL(held(O("eadgar_goutweed_herb")), 10);
    DV_TRY(QTALK(SANFEW));
    return expect(qdone(Q), "Eadgar's Ruse not done");
}

/** One upkeep tick (eat at half Hitpoints), then op on l through opts. */
static int sv_retry_op(WorldLoc l, int op, const char* const* opts, int n) {
    upkeep();
    tick();
    return loc_op(l, op, opts, n);
}

/** The mound of Ah Za Rhoon as it stands now: the mound, its fissure or the roped fissure (a quest loc change). */
static WorldLoc sv_mound(void) {
    for (uint32_t id = 2217; id <= 2219; id++) {
        WorldLoc l = world_quest_loc_near(W, AG, id, 8);
        if (l.src != WORLD_NONE32) return l;
    }
    return loc_near(2217, 2921, 2999, 0);
}

/** Shilo Village (lostcity quest_zombiequeen): Jungle Potion, Agility 32 and Crafting 20, Mosol Rei's wampum belt shown to Trufitus, the
    mound dug, lit and roped into Ah Za Rhoon, its plaque, scrolls and Zadimus' corpse, the waterfall out, Zadimus buried, Bervirius'
    dolmen, the beads of the dead, the hidden doors and the bone key, the tomb door's bones, Nazastarool's three forms, Rashiliyia's
    remains on Bervirius' dolmen. */
static int goal_shilo_village(void) {
    enum { Q = OSRS_QUEST_SHILOVILLAGE, MOSOL = 8695, TRUFITUS = 4625, MOUND = 2217, STONE = 2221, RUBBLE = 2220, BOOK = 2222, SACKS = 2223,
           GALLOWS = 2224, WATERFALL = 2225, ROCKS = 2234, DOLMEN = 2235, TREE = 2237, DOORS = 34657, EXIT = 2242, TOMBDOOR = 2246, GATE = 2255,
           RASHROCKS = 2257, RASHDOLMEN = 2258, NAZASTAROOL = 5353 };
    if (qdone(Q)) return 1;
    DV_TRY(q_jungle_potion());
    DV_TRY(train(OSRS_SKILL_AGILITY, 32) && train(OSRS_SKILL_CRAFTING, 20) && train(OSRS_SKILL_SMITHING, 4));
    DV_TRY(melee_ready(60, 0));
    DV_TRY(armour_up());
    DV_TRY(bank_except(NULL));
    uint16_t spade = O("spade"), rope = O("rope"), candle = O("unlit_candle"), tinder = O("tinderbox"), chisel = O("chisel"), wire = O("bronzecraftwire"),
             bones = O("bones"), belt = O("mosol_wampum_belt"), key = O("zqbonekey"), corpse = O("zqcorpse");
    DV_TRY(get(O("bronze_bar"), 1) && get(O("hammer"), 1) && sk_make_at(sk_facility(SKILL_FACILITY_ANVIL, 0), O("bronze_bar"), wire));
    DV_TRY(get(spade, 1) && get(rope, 1) && get(candle, 1) && get(tinder, 1) && get(chisel, 1) && get(bones, 3) && ge_get(O("shark"), 10));
    STEP("SV: Mosol's belt", QTALK(MOSOL, "Why do I need to run?", "Rashiliyia? Who is she?", "What can we do?", "I'll go to see the Shaman.",
                                   "Yes, I'm sure and I'll take the Wampum belt to Trufitus.") &&
                                 held(belt));
    STEP("SV: Trufitus", USE_NPC(belt, spawn_near(TRUFITUS, 2809, 3086, 0), "Mosol Rei said something about a legend?", "Why was it called Ah Za Rhoon?",
                                 "I am going to search for Ah Za Rhoon!", "Yes, I will seriously look for Ah Za Rhoon and I'd appreciate your help.") &&
                             qvar(Q) == 1);
    WorldLoc mound = loc_near(MOUND, 2921, 2999, 0);
    STEP("SV: the mound", LOC_OP(mound, 1) && LOC_OP(mound, 2) && qvar(Q) == 3);
    STEP("SV: dug", USE_LOC(spade, mound) && qvar(Q) == 4);
    STEP("SV: lit", use_on_item(tinder, candle) && LOC_OP(sv_mound(), 1) && USE_LOC(O("lit_candle"), sv_mound()) && qvar(Q) == 5);
    STEP("SV: roped", LOC_OP(sv_mound(), 1) && USE_LOC(rope, sv_mound()) && qvar(Q) == 6);
    STEP("SV: into Ah Za Rhoon", LOC_OP(sv_mound(), 2, "Yes, I'll give it a go!") && qvar(Q) == 7);
    STEP("SV: the plaque", USE_LOC(chisel, loc_near(STONE, 2901, 9379, 0)) && held(O("zqplaque")));
    STEP("SV: through the rubble", LOC_OP(loc_near(RUBBLE, 2887, 9373, 0), 2, "Yes, I'll wriggle through.") && AG->p.y < 9344);
    for (int k = 0; k < 40 && !held(O("zqberviriusscroll")); k++) DV_TRY(sv_retry_op(loc_near(BOOK, 2885, 9317, 0), 2, OPTS("Yes, I'm quite sure.")));
    STEP("SV: the tattered scroll", held(O("zqberviriusscroll")));
    STEP("SV: the sacks", LOC_OP(loc_near(SACKS, 2939, 9285, 0), 2) && held(O("zqrashiliyiascroll")));
    for (int k = 0; k < 6 && !held(O("zqzadimusbones")); k++) defend() || LOC_OP(loc_near(GALLOWS, 2934, 9325, 0), 2, "Yes, I may find something else on the corpse.");
    STEP("SV: Zadimus", held(O("zqzadimusbones")));
    STEP("SV: the scrolls read", inv_op(O("zqberviriusscroll"), 1) && qafter(QSEQ("Yes please.")) && inv_op(O("zqrashiliyiascroll"), 1) &&
                                     qafter(QSEQ("Yes please.")));
    STEP("SV: back through the rubble", LOC_OP(loc_near(RUBBLE, 2886, 9283, 0), 2, "Yes, I'll wriggle through.") && AG->p.y > 9344);
    for (int k = 0; k < 40 && AG->p.y > 9000; k++) DV_TRY(sv_retry_op(loc_near(WATERFALL, 2940, 9353, 0), 2, OPTS("Yes, I'll follow the path.")));
    STEP("SV: out by the waterfall", AG->p.y < 9000 && qvar(Q) == 8);
    STEP("SV: Zadimus buried", go(2796, 3088, 0, 1) && inv_op(O("zqzadimusbones"), 1) && qafter(QSEQ()) && held(O("zqboneshard")));
    WorldLoc rocks = loc_near(ROCKS, 2762, 2990, 0), dolmen = loc_near(DOLMEN, 2766, 9364, 0);
    for (int k = 0; k < 40 && AG->p.y < 9000; k++) DV_TRY(sv_retry_op(rocks, 2, OPTS("Yes Please, I can think of nothing nicer!")));
    STEP("SV: the tomb of Bervirius", AG->p.y > 9000 && qvar(Q) == 9);
    STEP("SV: Bervirius' dolmen", LOC_OP(dolmen, 2) && held(O("zqbevsword")));
    STEP("SV: the beads of the dead", use_on_item(chisel, O("zqbevsword")) && qafter(QSEQ()) && sk_use_make(wire, O("zqbonebeads"), O("zqdeadbeads")) &&
                                          wear(O("zqdeadbeads")));
    WorldLoc tree = loc_near(TREE, 2915, 3092, 0), doors = loc_near(DOORS, 2917, 3090, 0);
    STEP("SV: the bone lock", LOC_OP(tree, 2) && LOC_OP(doors, 2));
    STEP("SV: the bone key", use_on_item(chisel, O("zqboneshard")) && qafter(QSEQ()) && held(key));
    ticks(55);
    STEP_WAIT("SV: the doors unlocked", LOC_OP(tree, 2) && USE_LOC(key, doors), qvar(Q) == 10);
    STEP("SV: into Rashiliyia's tomb", LOC_OP(doors, 1) && AG->p.y > 9000);
    WorldLoc gate = loc_near(GATE, 2928, 9516, 0), tombdoor = loc_near(TOMBDOOR, 2892, 9480, 0), rd = loc_near(RASHDOLMEN, 2892, 9487, 0);
    STEP("SV: the ancient gate", LOC_OP(gate, 1) && qvar(Q) == 11);
    for (int k = 0; k < 40 && AG->p.y > 9512; k++) DV_TRY(sv_retry_op(loc_near(RASHROCKS, AG->p.x, AG->p.y, 0), 1, OPTS()));
    STEP("SV: down the rocks", AG->p.y <= 9512);
    for (int k = 0; k < 3; k++) STEP("SV: a bone in the door", USE_LOC(bones, tombdoor) && qafter(QSEQ()));
    STEP("SV: into the tomb room", qvar(Q) == 12 && AG->p.y > 9480);
    STEP("SV: the dolmen touched", LOC_OP(rd, 2));
    for (int f = 0; f < 3; f++) STEP("SV: Nazastarool", kill_owned(NAZASTAROOL + f) && qafter(QSEQ()));
    STEP("SV: Rashiliyia's remains", LOC_OP(rd, 2) && qvar(Q) == 14 && held(corpse));
    STEP("SV: out of the tomb room", LOC_OP(tombdoor, 1) && AG->p.y <= 9480);
    for (int k = 0; k < 40 && AG->p.y < 9515; k++) DV_TRY(sv_retry_op(loc_near(RASHROCKS, AG->p.x, AG->p.y, 0), 1, OPTS()));
    STEP("SV: up the rocks", AG->p.y >= 9515 && LOC_OP(gate, 1) && AG->p.y > 9516);
    STEP_WAIT("SV: out of the tomb", USE_LOC(key, loc_near(EXIT, 2929, 9527, 0)), AG->p.y < 9000);
    for (int k = 0; k < 40 && AG->p.y < 9000; k++) DV_TRY(sv_retry_op(rocks, 2, OPTS("Yes Please, I can think of nothing nicer!")));
    STEP("SV: the remains on Bervirius' dolmen", AG->p.y > 9000 && USE_LOC(corpse, dolmen));
    return expect(qdone(Q), "Shilo Village not done");
}

static int dt_prayer(int level);

/** Casts the standard combat spell of level once at npc spawn i, done when its death rune is spent (every blast takes one: an
    auto-retaliate swing is no cast) or when i is gone; a cast refused because another npc fights the agent (WORLD_MSG_IN_COMBAT,
    single-way combat: the poison spiders by Chronozon) goes to that npc instead, until it dies. */
static int fc_cast(uint32_t i, int level) {
    sk_spell = book_class(SKILL_SPELL_COMBAT, level) - 1;
    uint32_t deaths = held(O("deathrune")), died = W->tally[AI].deaths, at = i;
    for (int t = 0; t < 600; t++) {
        if (W->tally[AI].deaths != died) return dv_fail("died casting on npc spawn %u", at);
        if (!world_npc_targetable(&W->npcs[at])) {
            if (at == i) return 1;
            at = i;
            continue;
        }
        if (held(O("deathrune")) < deaths) {
            ticks(6);
            deselect();
            return 1;
        }
        uint32_t aggr = attacker();
        if (AG->message == WORLD_MSG_IN_COMBAT && aggr != WORLD_NONE32 && aggr != at) at = aggr, deselect();
        if (cheb(W->npcs[at].x, W->npcs[at].y, AG->p.x, AG->p.y) > 7) DV_TRY(go_npc(at));
        upkeep();
        if (AG->delay_state == WORLD_DELAY_NONE && !act[WHEAD_DRINK] && !act[WHEAD_EAT]) {
            if (obs()[WOBS_SEL_AT] != 255 && mask()[WMASK_SPELL + sk_spell + 1]) act[WHEAD_SPELL] = sk_spell + 1;
            else if (obs()[WOBS_SEL_AT] == 255 && npc_class(at, 1)) act[WHEAD_PRIMARY] = npc_class(at, 1);
        }
        tick();
    }
    return dv_fail("no level %d spell cast on npc spawn %u (message %u)", level, at, AG->message);
}

/** Family Crest (lostcity quest_crest): Mining, Smithing and Crafting 40, Magic 59, melee 60 and Prayer 43 (Protect from Melee against the
    hellhound in the perfect gold room, Chronozon and the poison spiders by him, recharged at Lumbridge's altar before Chronozon), Dimintheis, Caleb's five cooked fish, the gem
    trader, Avan, Boot, the Witchaven Dungeon's levers and doors to the perfect gold room, a perfect gold ring and necklace with rubies for
    Avan, Johnathon cured with an antipoison, Chronozon hit by the four blasts and killed with Water Blasts (rounds of both until he dies:
    a blast refused for single-way combat goes to the spider fighting the agent), the crest restored for Dimintheis. */
static int goal_family_crest(void) {
    enum { Q = OSRS_QUEST_FAMILYCREST, AVAN = 4983, DIMINTHEIS = 4984, BOOT = 4985, CALEB = 4986, CHRONOZON = 4987, JOHNATHON = 4988,
           GEM_TRADER = 2874, LEVER_N = 2421, LEVER_S = 2423, LEVER_ROOM = 2425, DOOR_H2 = 2427, DOOR_G2H1 = 2429, DOOR_I2H1 = 2430,
           DOOR_H2G1 = 2431, GOLD_ROCK = 11371 };
    if (qdone(Q)) return 1;
    DV_TRY(prepare(60, "shark", 0));
    DV_TRY(train(OSRS_SKILL_MINING, 40) && train(OSRS_SKILL_SMITHING, 40) && train(OSRS_SKILL_CRAFTING, 40) && train(OSRS_SKILL_MAGIC, 59) &&
           dt_prayer(43));
    DV_TRY(bank_except(NULL));
    static const char* const fish[] = {"swordfish", "bass", "tuna", "salmon", "shrimp"};
    for (int k = 0; k < 5; k++) DV_TRY(get(O(fish[k]), 1));
    STEP("FC: Dimintheis", QTALK(DIMINTHEIS, "Hi, I am a bold adventurer.", "So where is this crest?", "Ok, I will help you.") && qvar(Q) == 1);
    uint32_t caleb = spawn_near(CALEB, 2819, 3451, 0);
    STEP("FC: Caleb's salad", q_npc(caleb, 1, OSRS_OBJ_NONE, QSEQ("Are you Caleb Fitzharmon?", "So can I have your bit?", "Ok, I will get those.")) && qvar(Q) == 2);
    STEP("FC: Caleb's piece", q_npc(caleb, 1, OSRS_OBJ_NONE, QSEQ("Uh... what happened to the rest of it?")) && qvar(Q) == 4 && held(O("avan_crest")));
    STEP("FC: the gem trader", QTALK(GEM_TRADER, "I'm in search of a man named Avan Fitzharmon.") && qvar(Q) == 5);
    STEP("FC: Avan", q_npc(spawn_near(AVAN, 3295, 3284, 0), 1, OSRS_OBJ_NONE, QSEQ("I'm looking for a man named Avan Fitzharmon.")) && qvar(Q) == 6);
    STEP("FC: Boot", q_npc(spawn_near(BOOT, 2985, 9812, 0), 1, OSRS_OBJ_NONE, QSEQ("Hello. I'm in search of very high quality gold.")) && qvar(Q) == 7);
    const uint16_t pieces[] = {O("avan_crest"), O("caleb_crest"), 0};
    DV_TRY(bank_except(pieces));
    DV_TRY(get(O("adamant_pickaxe"), 1) && get(O("shark"), 10));
    WorldLoc n = loc_near(LEVER_N, 2722, 9710, 0), s = loc_near(LEVER_S, 2724, 9669, 0), room = loc_near(LEVER_ROOM, 2722, 9718, 0);
    WorldLoc h2 = loc_near(DOOR_H2, 2719, 9671, 0), g2h1 = loc_near(DOOR_G2H1, 2722, 9671, 0), i2h1 = loc_near(DOOR_I2H1, 2727, 9690, 0),
             h2g1 = loc_near(DOOR_H2G1, 2723, 9711, 0);
    STEP("FC: the north lever up", LOC_OP(n, 1));
    STEP("FC: into the south room", LOC_OP(g2h1, 1) && AG->p.y <= 9671);
    STEP("FC: the south lever up", LOC_OP(s, 1));
    STEP("FC: back to the corridor", LOC_OP(h2, 1) && AG->p.y >= 9672);
    STEP("FC: the north lever down", LOC_OP(n, 1));
    STEP("FC: into the north room", LOC_OP(h2g1, 1) && AG->p.y >= 9711);
    STEP("FC: the north room's lever up", LOC_OP(room, 1));
    STEP("FC: back from the north room", LOC_OP(h2g1, 1) && AG->p.y <= 9710);
    STEP("FC: the north lever up again", LOC_OP(n, 1));
    STEP("FC: into the south room again", LOC_OP(h2, 1) && AG->p.y <= 9671);
    STEP("FC: the south lever down", LOC_OP(s, 1));
    STEP("FC: back to the corridor again", LOC_OP(g2h1, 1) && AG->p.y >= 9672);
    STEP("FC: into the perfect gold room", LOC_OP(i2h1, 1) && AG->p.x >= 2728);
    uint16_t ore = O("perfect_gold_ore");
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    for (int t = 0; t < 2000 && held(ore) < 2; t++) {
        if (LOC_OP(loc_near(GOLD_ROCK, 2732, 9680, 0), 1)) wait_idle(40);
        dv_why[0] = 0;
        upkeep();
        tick();
    }
    dv_prayer = -1;
    STEP("FC: two perfect gold ores", held(ore) >= 2);
    DV_TRY(get(O("ring_mould"), 1) && get(O("necklace_mould"), 1));
    WorldLoc furnace = sk_facility(SKILL_FACILITY_FURNACE, 0);
    STEP("FC: perfect gold bars", sk_make_at(furnace, OSRS_OBJ_NONE, O("perfect_gold_bar")) && held(O("perfect_gold_bar")) >= 2);
    STEP("FC: the perfect ring", get(O("ruby"), 1) && sk_make_at(furnace, O("perfect_gold_bar"), O("perfect_ruby_ring")) && held(O("perfect_ruby_ring")));
    STEP("FC: the perfect necklace", get(O("ruby"), 1) && sk_make_at(furnace, O("perfect_gold_bar"), O("perfect_ruby_necklace")) &&
                                         held(O("perfect_ruby_necklace")));
    STEP("FC: Avan's piece", q_npc(spawn_near(AVAN, 3295, 3284, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 8 && held(O("caleb_crest")));
    DV_TRY(get(O("4doseantipoison"), 1));
    uint32_t john = spawn_near(JOHNATHON, 3279, 3503, 1);
    STEP("FC: Johnathon", q_npc(john, 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 9);
    STEP("FC: Johnathon cured", USE_NPC(O("4doseantipoison"), john, "So how did you end up getting poisoned?", "I will be on my way now.") && qvar(Q) == 10);
    DV_TRY(bank_for_magic(pieces) && earn(110000) && get(O("shark"), 12));
    static const char* const runes[] = {"airrune", "waterrune", "earthrune", "firerune", "deathrune"};
    static const uint32_t counts[] = {300, 200, 10, 10, 80};
    for (int k = 0; k < 5; k++) DV_TRY(get(O(runes[k]), counts[k]));
    DV_TRY(get(O("4doseprayerrestore"), 6));
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
    uint32_t cz = spawn_near(CHRONOZON, 3087, 9937, 0);
    DV_TRY(go_npc(cz));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    for (int round = 0; round < 8 && world_npc_targetable(&W->npcs[cz]); round++) {
        DV_TRY(fc_cast(cz, 41) && fc_cast(cz, 47) && fc_cast(cz, 53) && fc_cast(cz, 59));
        for (int k = 0; k < 10 && world_npc_targetable(&W->npcs[cz]); k++) DV_TRY(fc_cast(cz, 47));
    }
    STEP("FC: Chronozon killed", !world_npc_targetable(&W->npcs[cz]));
    dv_prayer = -1;
    STEP("FC: Johnathon's piece", take(O("johnathon_crest"), 30));
    STEP("FC: the crest restored", use_on_item(O("avan_crest"), O("caleb_crest")) && (ticks(2), held(O("family_crest"))));
    STEP("FC: Dimintheis", QTALK(DIMINTHEIS));
    return expect(qdone(Q), "Family Crest not done");
}

/** The Watchtower's top floor: up the trellis (Agility 18) or the tower ladder once started, then the ladder to the wizard. */
static int wt_up(void) {
    if (AG->plane == 2 && AG->p.y < 4000) return 1;
    if (AG->plane == 0)
        DV_TRY(qvar(OSRS_QUEST_WATCHTOWER) ? LOC_OP(loc_near(2833, 2544, 3111, 0), 1) : LOC_OP(loc_near(20056, 2548, 3118, 0), 1));
    return LOC_OP(loc_near(2796, 2549, 3111, 1), 1) && AG->plane == 2;
}

/** call until cond (6 tries), an attacker fought off after each try that left cond false: a hit closes the dialogue (world_agent_struck). */
#define WT_UNTIL(cond, call)                          \
    for (int k_ = 0; k_ < 6 && !(cond); k_++)         \
        if (!(call) || !(cond)) dv_why[0] = 0, defend()

/** Talk-to npc spawn i through seq until a talk runs with no npc attacking the agent meanwhile, every attacker fought off between, for
    2000 ticks: the island's ogres respawn and attack in turn until their 1000-tick tolerance (wiki Aggressiveness) sets in. */
static int wt_calm_talk(uint32_t i, const char* const* seq, int n) {
    for (uint32_t start = W->tick; W->tick < start + 2000;) {
        uint32_t t0 = W->tick;
        if (q_npc(i, 1, OSRS_OBJ_NONE, seq, n) && AG->c.pvn_last < t0) return 1;
        dv_why[0] = 0;
        for (int f = 0; f < 12 && (ticks(2), defend()); f++) {}
    }
    return dv_fail("npc spawn %u: every talk was cut by an attack", i);
}

/** Whether obj is held within 20 ticks. */
static int wt_wait_held(uint16_t obj) {
    UNTIL(held(obj), 20);
    return held(obj) > 0;
}

/** Skavid cave k (1..6) entered with the map and a light. */
static int wt_cave(int k, int x, int y) {
    WorldLoc c = loc_near(2804 + (uint32_t)k, x, y, 0);
    return LOC_OP(c, 1) && AG->p.y > 9000;
}

/** Out of skavid cave k by its exit. */
static int wt_cave_out(int k) {
    static const int at[6][2] = {{2497, 9418}, {2532, 9470}, {2518, 9456}, {2497, 9452}, {2503, 9442}, {2521, 9411}};
    return LOC_OP(loc_near(2816 + (uint32_t)k, at[k - 1][0], at[k - 1][1], 0), 1) && AG->p.y < 4000;
}

/** Watchtower (lostcity quest_itwatchtower, wiki Watchtower/Quick guide): Agility 25, Thieving 20, Herblore 14, Magic 20, Mining 40 and melee
    65 (Gorad, the Ogre Enclave's dragons and ogres), the wizard up the trellis, the fingernails, Og's key, Grew's Gorad tooth, Toban's dragon
    bones and chest, the three relic parts, the relic shown at the west gate, a rock cake for the battlement's guard, the jump, the city
    guard's death rune riddle, the skavid words, the mad skavid's crystal, nightshade for the enclave guard, the ogre potion made and
    enchanted, the six shamans dissolved, the Rock of Dalgroth mined, the crystals for the wizard, the lever. */
static int goal_watchtower(void) {
    enum { Q = OSRS_QUEST_WATCHTOWER, WIZARD = 4397, OG = 4364, GREW = 4365, TOBAN = 4366, GORAD = 4367, GUARD1 = 4369, GUARD2 = 4370,
           GUARD3 = 4371, CITY_GUARD = 4373, SCARED = 4374, MAD = 4375, TALKER1 = 4376, ENCLAVE_GUARD = 4381, SHAMAN1 = 6208 };
    if (qdone(Q)) return 1;
    DV_TRY(prepare(65, "shark", 0));
    DV_TRY(train(OSRS_SKILL_AGILITY, 25) && train(OSRS_SKILL_THIEVING, 20) && train(OSRS_SKILL_HERBLORE, 14) && train(OSRS_SKILL_MAGIC, 20) &&
           train(OSRS_SKILL_MINING, 40));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("dragon_bones"), 1) && get(O("gold_bar"), 1) && get(O("deathrune"), 1) && get(O("shark"), 10) && earn(500));
    STEP("WT: up the tower", wt_up());
    uint32_t wizard = spawn_near(WIZARD, 2549, 3116, 2);
    STEP("WT: the wizard", q_npc(wizard, 1, OSRS_OBJ_NONE, QSEQ("What's the matter?", "So how come the spell doesn't work?", "Can I be of help?")) &&
                               qvar(Q) == 1);
    STEP("WT: the fingernails", LOC_OP(loc_near(2799, 2544, 3134, 0), 1) && held(O("fingernails")));
    STEP("WT: the nails for the wizard", wt_up() && USE_NPC(O("fingernails"), wizard, "What do you suggest I do?", "So what do I do?") && qvar(Q) == 2);
    uint32_t og = spawn_near(OG, 2506, 3116, 0), grew = spawn_near(GREW, 2513, 3084, 0), toban = spawn_near(TOBAN, 2576, 3027, 0);
    WT_UNTIL(held(O("toban_key")), q_npc(og, 1, OSRS_OBJ_NONE, QSEQ("I seek entrance to the city of ogres.")));
    STEP("WT: Og's key", held(O("toban_key")));
    STEP("WT: onto Grew's island", get(O("rope"), 2) && USE_LOC(O("rope"), loc_near(23638, 2499, 3087, 0)) && AG->p.x >= 2505);
    STEP("WT: Grew", wt_calm_talk(grew, QSEQ("Don't eat me; I can help you.")));
    STEP("WT: off Grew's island", LOC_OP(loc_near(23570, 2511, 3090, 0), 1) && AG->p.y >= 3096);
    STEP("WT: Toban's cave", LOC_OP(loc_near(2811, 2499, 2989, 0), 1) && AG->p.x > 2560);
    STEP("WT: Gorad's tooth", fight(spawn_near(GORAD, 2577, 3021, 0), 3000) && wt_wait_held(O("ogretooth")));
    WT_UNTIL(held(O("relicpart3")), q_npc(toban, 1, OSRS_OBJ_NONE, QSEQ("I seek entrance to the city of ogres.", "I could do something for you...")));
    STEP("WT: Toban's part", held(O("relicpart3")));
    STEP("WT: Toban's gold", LOC_OP(loc_near(2790, 2575, 3031, 0), 1) && held(O("stolen_gold")));
    STEP("WT: out of Toban's cave", LOC_OP(loc_near(2812, 2575, 3029, 0), 1) && AG->p.x < 2560);
    STEP("WT: onto Grew's island again", USE_LOC(O("rope"), loc_near(23638, 2499, 3087, 0)) && AG->p.x >= 2505);
    WT_UNTIL(held(O("relicpart2")) && held(O("powering_crystal1")), q_npc(grew, 1, OSRS_OBJ_NONE, QSEQ("I've lost the crystal you gave me.")));
    STEP("WT: Grew's part", held(O("relicpart2")) && held(O("powering_crystal1")));
    STEP("WT: off Grew's island again", LOC_OP(loc_near(23570, 2511, 3090, 0), 1) && AG->p.y >= 3096);
    WT_UNTIL(held(O("relicpart1")), q_npc(og, 1, OSRS_OBJ_NONE, QSEQ()));
    STEP("WT: Og's part", held(O("relicpart1")));
    STEP("WT: the relic", wt_up() && USE_NPC(O("relicpart1"), wizard) && USE_NPC(O("relicpart2"), wizard) && USE_NPC(O("relicpart3"), wizard) &&
                              held(O("ogrerelic")) && qvar(Q) == 3);
    uint32_t guard2 = spawn_near(GUARD2, 2507, 3062, 0);
    WT_UNTIL(qvar(Q) == 4, USE_NPC(O("ogrerelic"), guard2));
    STEP("WT: the relic at the west gate", qvar(Q) == 4);
    STEP("WT: into Gu'Tanoth", LOC_OP(loc_near(2788, 2504, 3062, 0), 1) && AG->p.x < 2504);
    WorldLoc counter = loc_near(2793, 2513, 3036, 0);
    for (int k = 0; k < 40 && !held(O("rockcake")); k++) {
        if (!LOC_OP(counter, 2)) dv_why[0] = 0;
        ticks(5);
    }
    STEP("WT: a rock cake", held(O("rockcake")));
    uint32_t guard3 = spawn_near(GUARD3, 2501, 3012, 0);
    WT_UNTIL(!held(O("rockcake")), q_npc(guard3, 1, OSRS_OBJ_NONE, QSEQ("But I am a friend to ogres...")) && USE_NPC(O("rockcake"), guard3));
    STEP("WT: the battlement's guard", !held(O("rockcake")));
    STEP("WT: over the battlement", LOC_OP(loc_near(2832, 2507, 3011, 0), 1) && AG->p.x >= 2508);
    STEP("WT: the jump", LOC_OP(loc_near(2830, 2530, 3026, 0), 1, "Okay, I'll pay it.") && AG->p.y >= 3029);
    uint32_t city = spawn_near(CITY_GUARD, 2541, 3029, 0);
    WT_UNTIL(qvar(Q) >= 5, q_npc(city, 1, OSRS_OBJ_NONE, QSEQ("I seek passage into the skavid caves.")));
    STEP("WT: the city guard's riddle", qvar(Q) == 5);
    WT_UNTIL(held(O("skavidmap")), USE_NPC(O("deathrune"), city));
    STEP("WT: the skavid map", held(O("skavidmap")) && qvar(Q) == 6);
    STEP("WT: a lit candle", get(O("unlit_candle"), 1) && get(O("tinderbox"), 1) && use_on_item(O("tinderbox"), O("unlit_candle")) &&
                                 (ticks(2), held(O("lit_candle"))));
    STEP("WT: the scared skavid", wt_cave(5, 2553, 3033) &&
                                      q_npc(spawn_near(SCARED, 2499, 9433, 0), 1, OSRS_OBJ_NONE, QSEQ("Okay, okay, I'm not going to hurt you.")) && wt_cave_out(5));
    static const int cave[4] = {2, 3, 4, 1}, cave_at[4][2] = {{2522, 3068}, {2539, 3052}, {2552, 3052}, {2560, 3022}},
                     talker_at[4][2] = {{2530, 9465}, {2515, 9452}, {2500, 9451}, {2503, 9415}};
    static const char* const word[4] = {"Ig.", "Ar.", "Cur.", "Nod."};
    for (int k = 0; k < 4; k++)
        STEP("WT: a skavid's word", wt_cave(cave[k], cave_at[k][0], cave_at[k][1]) &&
                                        q_npc(spawn_near(TALKER1 + (uint32_t)k, talker_at[k][0], talker_at[k][1], 0), 1, OSRS_OBJ_NONE, QSEQ(word[k])) &&
                                        wt_cave_out(cave[k]));
    uint32_t guard1 = spawn_near(GUARD1, 2549, 3029, 0);
    WT_UNTIL(!held(O("gold_bar")), q_npc(guard1, 1, OSRS_OBJ_NONE, QSEQ()));
    STEP("WT: the east gate's gold", !held(O("gold_bar")));
    STEP("WT: the mad skavid's cave", wt_cave(6, 2527, 3011));
    uint32_t mad = spawn_near(MAD, 2523, 9411, 0);
    for (int k = 0; k < 30 && qvar(Q) < 7; k++)
        if (!q_npc(mad, 1, OSRS_OBJ_NONE, QSEQ("Gor."))) dv_why[0] = 0;
    STEP("WT: the mad skavid's crystal", qvar(Q) == 7 && held(O("powering_crystal2")));
    STEP("WT: two nightshades", walk_to(2528, 9415, 0, 1) && take(O("nightshade"), 40) && take(O("nightshade"), 150) && held(O("nightshade")) == 2);
    STEP("WT: out of the mad skavid's cave", wt_cave_out(6));
    STEP("WT: back through the east gate", LOC_OP(loc_near(2787, 2549, 3028, 0), 1) && AG->p.y >= 3028);
    uint32_t enclave = spawn_near(ENCLAVE_GUARD, 2507, 3036, 0);
    WT_UNTIL(qvar(Q) == 8, USE_NPC(O("nightshade"), enclave));
    STEP("WT: the enclave guard fed", qvar(Q) == 8);
    STEP("WT: out of the enclave", LOC_OP(loc_near(2813, 2598, 9468, 0), 1) && AG->p.y < 4000);
    STEP("WT: the potion learned", wt_up() && q_npc(wizard, 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 9);
    DV_TRY(get(O("guam_leaf"), 1) && get(O("vial_water"), 1) && get(O("jangerberries"), 1) && get(O("pestle_and_mortar"), 1));
    STEP("WT: bat bones", go(2582, 3477, 0, 6) && kill_for("Giant bat", O("bat_bones")));
    close_modal();
    STEP("WT: back up the tower to mix", wt_up());
    STEP("WT: ground bat bones", use_on_item(O("pestle_and_mortar"), O("bat_bones")) && wt_wait_held(O("ground_bat_bones")));
    STEP("WT: the guam potion", sk_use_make(O("guam_leaf"), O("vial_water"), O("guamvial")) && held(O("guamvial")));
    STEP("WT: the ogre potion", use_on_item(O("jangerberries"), O("guamvial")) && (ticks(2), use_on_item(O("ground_bat_bones"), O("guamjangervial"))) &&
                                    (ticks(2), held(O("ogre_potion"))));
    STEP("WT: the magic ogre potion", USE_NPC(O("ogre_potion"), wizard) && held(O("magic_ogre_potion")) && qvar(Q) == 10);
    const uint16_t keep[] = {O("powering_crystal1"), O("powering_crystal2"), O("magic_ogre_potion"), O("nightshade"), 0};
    DV_TRY(bank_except(keep) && get(O("adamant_pickaxe"), 1) && get(O("shark"), 15) && get(O("antidragonbreathshield"), 1) &&
           wear(O("antidragonbreathshield")));
    WT_UNTIL(AG->p.y > 9000, USE_NPC(O("nightshade"), enclave));
    STEP("WT: into the enclave", AG->p.y > 9000);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    static const int shaman_at[6][2] = {{2592, 9436}, {2582, 9437}, {2577, 9451}, {2599, 9461}, {2607, 9451}, {2606, 9438}};
    for (int k = 0; k < 6; k++)
        STEP("WT: a shaman dissolved", USE_NPC(O("magic_ogre_potion"), spawn_near(SHAMAN1 + (uint32_t)k, shaman_at[k][0], shaman_at[k][1], 0)));
    STEP("WT: the shamans' crystal", held(O("powering_crystal3")));
    STEP("WT: the Rock of Dalgroth", LOC_OP(loc_near(2816, 2590, 9449, 0), 2) && wt_wait_held(O("powering_crystal4")));
    dv_prayer = -1;
    STEP("WT: out of the enclave again", LOC_OP(loc_near(2813, 2598, 9468, 0), 1) && AG->p.y < 4000);
    STEP("WT: the crystals", wt_up() && USE_NPC(O("powering_crystal1"), wizard) && qvar(Q) == 11);
    STEP("WT: the lever", LOC_OP(loc_near(2794, 2543, 3115, 2), 1));
    return expect(qdone(Q), "Watchtower not done");
}

/** The Fremennik Trials started (lostcity quest_viking viking_brundt): Crafting 40, Woodcutting 40 and Fletching 25 (the cache row's start
    requirements), Brundt in Rellekka's longhall, the council explained. */
static int goal_ft_started(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, BRUNDT = 3926 };
    if (qvar(Q) >= 1) return 1;
    DV_TRY(train(OSRS_SKILL_CRAFTING, 40) && train(OSRS_SKILL_WOODCUTTING, 40) && train(OSRS_SKILL_FLETCHING, 25));
    STEP("FT: Brundt", q_npc(spawn_near(BRUNDT, 2658, 3670, 0), 1, OSRS_OBJ_NONE, QSEQ("Do you have any quests?", "Yes, I am interested.", "I want to become a Fremennik!")) &&
                           qvar(Q) == 1);
    return 1;
}

/** Swensen the Navigator's vote (lostcity viking_hallifred): his maze under his house, its portals to the exit ladder (a wrong portal's
    landing rolled, the walk replanned from there), Swensen within 5 of the exit. */
static int goal_ft_swensen(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, SWENSEN = 3925, TOP = 4158, EXIT = 4160 };
    DV_TRY(goal_ft_started());
    uint32_t swensen = spawn_near(SWENSEN, 2645, 3660, 0);
    STEP("FT: Swensen's maze", q_npc(swensen, 1, OSRS_OBJ_NONE, QSEQ("Yes")));
    uint32_t q0 = (uint32_t)qvar(Q);
    STEP("FT: into the maze", LOC_OP(loc_near(TOP, 2645, 3657, 0), 1) && AG->p.y > 9000);
    for (int k = 0; k < 12 && AG->p.y > 9000; k++)
        if (!LOC_OP(loc_near(EXIT, 2660, 10040, 0), 1)) dv_why[0] = 0;
    STEP("FT: Swensen's vote", AG->p.y < 4000 && (uint32_t)qvar(Q) == q0 + 1);
    return 1;
}

/** Manni the Reveller's vote (lostcity viking_reveller, vt_council_workman, poison_salesman): a beer for the council workman's strange
    object, the Poison Salesman's low alcohol keg (250 coins), the keg from the longhall table, the strange object lit and put in the
    longhall pipe, the low alcohol beer swapped into the keg, the contest. */
static int goal_ft_manni(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, MANNI = 3920, WORKMAN = 3921, SALESMAN = 4227, PIPE = 4162 };
    DV_TRY(goal_ft_started());
    uint32_t manni = spawn_near(MANNI, 2658, 3676, 0);
    STEP("FT: Manni's contest", q_npc(manni, 1, OSRS_OBJ_NONE, QSEQ("Yes")));
    DV_TRY(bank_except(NULL) && earn(500) && get(O("beer"), 1) && get(O("tinderbox"), 1));
    STEP("FT: the strange object", USE_NPC(O("beer"), spawn_near(WORKMAN, 2650, 3600, 0)) && held(O("viking_firecracker")));
    STEP("FT: the low alcohol keg", q_npc(spawn_near(SALESMAN, 2716, 3496, 0), 1, OSRS_OBJ_NONE, QSEQ("Talk about the Fremennik Trials", "Yes")) &&
                                        held(O("viking_low_alcahol_beerkeg")));
    STEP("FT: the keg of beer", get(O("viking_beerkeg"), 1));
    WorldLoc pipe = loc_near(PIPE, 2659, 3682, 0);
    STEP("FT: the strange object lit", go_loc(pipe, 1) && use_on_item(O("tinderbox"), O("viking_firecracker")) && wt_wait_held(O("viking_firecracker_lit")));
    STEP("FT: into the pipe", LOC_OP(pipe, 1) && !held(O("viking_firecracker_lit")));
    STEP("FT: the keg swapped", walk_to(2658, 3672, 0, 2) && use_on_item(O("viking_low_alcahol_beerkeg"), O("viking_beerkeg")) &&
                                    (ticks(2), !held(O("viking_low_alcahol_beerkeg"))));
    uint32_t q0 = (uint32_t)qvar(Q);
    STEP("FT: Manni's vote", q_npc(manni, 1, OSRS_OBJ_NONE, QSEQ("Yes")) && (uint32_t)qvar(Q) == q0 + 1);
    return 1;
}

/** Sigli the Huntsman's vote (lostcity viking_sigil): melee 60 and sharks, the talisman's Locate at each of lostcity's four Draugen spots
    until the Draugen rises, the Draugen killed, the charged talisman for Sigli. */
static int goal_ft_sigli(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, SIGLI = 3924, DRAUGEN = 3922 };
    static const int spot[4][2] = {{2688, 3572}, {2720, 3616}, {2656, 3616}, {2720, 3680}};
    DV_TRY(goal_ft_started());
    DV_TRY(prepare(60, "shark", 0) && get(O("shark"), 15));
    uint32_t sigli = spawn_near(SIGLI, 2658, 3650, 0);
    STEP("FT: Sigli's hunt", q_npc(sigli, 1, OSRS_OBJ_NONE, QSEQ("What's a Draugen?", "Yes")) && held(O("viking_draugen_talisman_uncharged")));
    uint32_t draugen = WORLD_NONE32;
    for (int k = 0; k < 4 && draugen == WORLD_NONE32; k++) {
        DV_TRY(go(spot[k][0], spot[k][1], 0, 2));
        DV_TRY(inv_op(O("viking_draugen_talisman_uncharged"), 1));
        for (int t = 0; t < 6 && (draugen = owned_spawn(DRAUGEN)) == WORLD_NONE32; t++) tick();
    }
    STEP("FT: the Draugen", draugen != WORLD_NONE32 && fight(draugen, 3000) && wt_wait_held(O("viking_draugen_talisman")));
    uint32_t q0 = (uint32_t)qvar(Q);
    STEP("FT: Sigli's vote", q_npc(sigli, 1, OSRS_OBJ_NONE, QSEQ()) && (uint32_t)qvar(Q) == q0 + 1);
    return 1;
}

/** Thorvald the Warrior's vote (lostcity viking_thorvald): melee 70, every worn and held weapon and armour banked, sharks, the battleground
    under Thorvald's house, Koschei's first three forms beaten unarmed (their lines continued), the fourth left to land the honour death
    (no eating). */
static int goal_ft_thorvald(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, THORVALD = 3896, LADDER = 4187 };
    static const uint16_t forms[4] = {3897, 3898, 3899, 3900};
    DV_TRY(goal_ft_started());
    DV_TRY(prepare(70, "shark", 0));
    uint32_t thorvald = spawn_near(THORVALD, 2666, 3692, 0);
    STEP("FT: Thorvald's battle", q_npc(thorvald, 1, OSRS_OBJ_NONE, QSEQ("Yes")));
    DV_TRY(bank_except(NULL));
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (AG->worn.obj[s] != OSRS_OBJ_NONE && world_armed_obj(AG->worn.obj[s])) DV_TRY(unwear(AG->worn.obj[s]));
    DV_TRY(bank_except(NULL) && get(O("shark"), 20));
    uint32_t q0 = (uint32_t)qvar(Q);
    STEP("FT: the battleground", LOC_OP(loc_near(LADDER, 2666, 3693, 0), 2) && AG->plane == 2);
    uint32_t k = WORLD_NONE32;
    for (int t = 0; t < 120 && (k = owned_spawn(forms[0])) == WORLD_NONE32; t++) upkeep(), tick();
    STEP("FT: Koschei", k != WORLD_NONE32);
    for (int r = 0; r < 12 && world_npc_type(W, k) != forms[3]; r++) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
        if (!fight(k, 3000)) dv_why[0] = 0;
    }
    STEP("FT: Koschei's fourth form", world_npc_type(W, k) == forms[3]);
    dv_no_eat[dv_n_no_eat++] = O("shark");
    for (int t = 0; t < 1500 && (uint32_t)qvar(Q) == q0; t++) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
        tick();
    }
    dv_n_no_eat--;
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
    STEP("FT: Thorvald's vote", (uint32_t)qvar(Q) == q0 + 1 && AG->p.current[OSRS_SKILL_HITPOINTS] == AG->p.base[OSRS_SKILL_HITPOINTS]);
    return 1;
}

/** Olaf the Bard's vote (lostcity viking_olaf, viking_troll, viking_askelapen): Olaf's challenge, Lalli asked for wool (Askeladden named),
    Askeladden's pet rock, Lalli shown the rock, the rock, a cabbage, a potato and an onion in Lalli's cauldron, Lalli's golden fleece spun,
    a branch of the musical tree carved and strung, a raw shark for Fossegrimen, the epic on the longhall stage past the backstage door. */
static int goal_ft_olaf(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, OLAF = 802, LALLI = 803, ASKELADDEN = 3927, ALTAR = 4141, TREE = 4142, DOOR = 4148, CAULDRON = 4149 };
    static const char* const stew[4] = {"vt_useless_rock", "cabbage", "potato", "onion"};
    DV_TRY(goal_ft_started());
    for (int k = 1; k < 4; k++) dv_no_eat[dv_n_no_eat++] = O(stew[k]);
    static const char* const kit[6] = {"cabbage", "potato", "onion", "bronze_axe", "knife", "raw_shark"};
    for (int trip = 0, missing = 1; missing; trip++) {
        if (trip == 3) return dv_fail("Olaf's kit lost to deaths on three trips");
        missing = 0;
        for (int k = 0; k < 6; k++)
            if (!held(O(kit[k]))) {
                missing = 1;
                DV_TRY(get(O(kit[k]), 1));
            }
    }
    uint32_t olaf = spawn_near(OLAF, 2673, 3683, 0), lalli = spawn_near(LALLI, 2770, 3622, 0);
    STEP("FT: Olaf's epic", q_npc(olaf, 1, OSRS_OBJ_NONE, QSEQ("Yes")));
    STEP("FT: Lalli's wool", q_npc(lalli, 1, OSRS_OBJ_NONE, QSEQ("Other human?")));
    STEP("FT: Askeladden's pet rock", q_npc(spawn_near(ASKELADDEN, 2658, 3660, 0), 1, OSRS_OBJ_NONE, QSEQ()) && held(O("vt_useless_rock")));
    STEP("FT: Lalli shown the rock", q_npc(lalli, 1, OSRS_OBJ_NONE, QSEQ()));
    WorldLoc cauldron = loc_near(CAULDRON, 2772, 3623, 0);
    for (int k = 0; k < 4; k++) {
        for (int tries = 0;; tries++) {
            if (k >= 1 && !held(O(stew[k]))) DV_TRY(get(O(stew[k]), 1));
            if (USE_LOC(O(stew[k]), cauldron)) break;
            if (k == 0 || tries == 3 || held(O(stew[k]))) return 0;
            dv_why[0] = 0;
        }
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
    }
    dv_n_no_eat -= 3;
    STEP("FT: the golden fleece", q_npc(lalli, 1, OSRS_OBJ_NONE, QSEQ()) && held(O("viking_golden_fleece")));
    WorldLoc wheel = sk_facility(SKILL_FACILITY_SPINNING_WHEEL, 0);
    STEP("FT: the golden wool", wheel.src != WORLD_NONE32 && sk_make_at(wheel, OSRS_OBJ_NONE, O("viking_golden_wool")) && held(O("viking_golden_wool")));
    if (!held(O("bronze_axe"))) DV_TRY(get(O("bronze_axe"), 1));
    STEP("FT: the musical branch", LOC_OP(loc_near(TREE, 2738, 3638, 0), 1) && wt_wait_held(O("viking_musical_tree_branch")));
    if (!held(O("knife"))) DV_TRY(get(O("knife"), 1));
    STEP("FT: the unstrung lyre", sk_use_make(O("knife"), O("viking_musical_tree_branch"), O("viking_unstrung_lyre")) && held(O("viking_unstrung_lyre")));
    STEP("FT: the lyre", sk_use_make(O("viking_golden_wool"), O("viking_unstrung_lyre"), O("viking_strung_lyre")) && held(O("viking_strung_lyre")));
    if (!held(O("raw_shark"))) DV_TRY(get(O("raw_shark"), 1));
    STEP("FT: Fossegrimen's blessing", USE_LOC(O("raw_shark"), loc_near(ALTAR, 2626, 3598, 0)) && wt_wait_held(O("viking_enchanted_strung_lyre")));
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
    STEP("FT: backstage", LOC_OP(loc_near(DOOR, 2667, 3683, 0), 1) && AG->p.x <= 2666);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
    uint32_t q0 = (uint32_t)qvar(Q);
    STEP("FT: the stage", walk_to(2658, 3683, 0, 1) && inv_op(O("viking_enchanted_strung_lyre"), 1));
    for (int t = 0; t < 60 && (uint32_t)qvar(Q) == q0; t++) tick();
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
    STEP("FT: Olaf's vote", (uint32_t)qvar(Q) == q0 + 1 && held(O("viking_strung_lyre")));
    return 1;
}

/** Placement l as it shows once a locchange turned it into loc cache id cache. */
static WorldLoc loc_as(WorldLoc l, uint32_t cache) {
    l.def = osrs_world_def_of_cache_id(W->s, cache);
    return l;
}

/** Spells word on the open combination lock, each wheel turned the shorter way round, then Confirm. */
static int lock_enter(const char* word) {
    int n = (int)strlen(word);
    if (AG->modal != WORLD_MODAL_LOCK) return dv_fail("no combination lock open");
    for (int k = 0; k < n; k++) {
        int up = word[k] - 'A', dir = up <= 13;
        for (int c = 0; c < (dir ? up : 26 - up); c++) act[WHEAD_IFACE] = WIF_WIN + 2 * k + dir, tick();
    }
    act[WHEAD_IFACE] = WIF_WIN + 2 * n, tick();
    return AG->modal != WORLD_MODAL_LOCK || dv_fail("combination lock stayed open");
}

/** The seers' east trapdoor (shut placement trapdoor) opened when it shows shut, then climbed down. */
static int ft_seer_trapdoor_down(WorldLoc trapdoor) {
    WorldLoc open = loc_as(trapdoor, 4173);
    DV_TRY(go_loc(trapdoor, 1));
    if (!loc_class(open, 1)) DV_TRY(LOC_OP(trapdoor, 1));
    return LOC_OP(open, 1) && AG->plane == 0;
}

/** Peer the Seer's vote (lostcity viking_peer): his puzzle accepted and everything banked by his spell, the house door's riddle (each of the
    six answers tried until the door lets the agent in), upstairs the jug and bucket from the chest and cupboard measuring four on the tap and
    drain for the scales chest's vase, the bull's wooden disk reddened with the red herring's goop from the range, down the east trapdoor,
    both disks in the mural (a wall decoration reached from its own tile, east of its wall) for the lid, up the east ladder, the lidded vase
    of water frozen on the icy table into a key the range melts, down the trapdoor again and out by the locked door. */
static int goal_ft_peer(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, PEER = 3895, DOOR1 = 4165, DOOR2 = 4166, UP = 4163, DOWN = 4164, TRAP_SHUT = 4174, CHEST = 4167,
           CHEST_OPEN = 4168, ICE = 4169, SCALES = 4170, BOOKCASE = 4171, RANGE = 4172, DRAIN = 4175, TAP = 4176, CUPBOARD = 4177,
           CUPBOARD_OPEN = 4178, MURAL = 4179, UNICORN = 4181, BULL = 4182 };
    static const char* const answers[6] = {"MIND", "TREE", "LIFE", "FIRE", "TIME", "WIND"};
    DV_TRY(goal_ft_started());
    uint32_t q0 = (uint32_t)qvar(Q);
    STEP("FT: Peer's puzzle, everything banked", q_npc(spawn_near(PEER, 2634, 3668, 0), 1, OSRS_OBJ_NONE, QSEQ("Yes", "Yes")) &&
                                                     osrs_obj_inv_free_slots(&AG->inv) == OSRS_INVENTORY_SIZE);
    WorldLoc door1 = loc_near(DOOR1, 2631, 3667, 0);
    for (int k = 0; k < 6 && AG->p.y >= 3667; k++) {
        DV_TRY(LOC_OP(door1, 1, "Solve the riddle"));
        if (AG->p.y >= 3667) DV_TRY(lock_enter(answers[k]) && LOC_OP(door1, 1, "Forget it"));
    }
    STEP("FT: into the seer's house", AG->p.y < 3667);
    WorldLoc tap = loc_near(TAP, 2629, 3661, 2), drain = loc_near(DRAIN, 2629, 3662, 2), range = loc_near(RANGE, 2629, 3663, 2);
    STEP("FT: upstairs", LOC_OP(loc_near(UP, 2631, 3663, 0), 1) && AG->plane == 2);
    WorldLoc chest = loc_near(CHEST, 2635, 3660, 2), cupboard = loc_near(CUPBOARD, 2629, 3660, 2);
    STEP("FT: the jug", LOC_OP(chest, 1) && LOC_OP(loc_as(chest, CHEST_OPEN), 2) && wt_wait_held(O("viking_jug_empty")));
    STEP("FT: the bucket", LOC_OP(cupboard, 1) && LOC_OP(loc_as(cupboard, CUPBOARD_OPEN), 2) && wt_wait_held(O("viking_bucket_empty")));
    STEP("FT: the red disk", LOC_OP(loc_near(UNICORN, 2632, 3660, 2), 1) && held(O("viking_red_wooden_coin")));
    STEP("FT: the wooden disk", LOC_OP(loc_near(BULL, 2634, 3660, 2), 1) && held(O("viking_uncoloured_wooden_coin")));
    STEP("FT: the red herring", LOC_OP(loc_near(BOOKCASE, 2634, 3665, 2), 1) && wt_wait_held(O("viking_red_herring")));
    STEP("FT: the red goop", USE_LOC(O("viking_red_herring"), range) && wt_wait_held(O("viking_red_splat")));
    STEP("FT: the second red disk", use_on_item(O("viking_red_splat"), O("viking_uncoloured_wooden_coin")) && (ticks(2), held(O("viking_red_wooden_coin")) == 2));
    STEP("FT: five in the bucket", USE_LOC(O("viking_bucket_empty"), tap) && wt_wait_held(O("viking_bucket_5")));
    STEP("FT: three of it in the jug", use_on_item(O("viking_bucket_5"), O("viking_jug_empty")) && (ticks(2), held(O("viking_bucket_2"))));
    STEP("FT: the jug emptied", USE_LOC(O("viking_jug_3"), drain) && wt_wait_held(O("viking_jug_empty")));
    STEP("FT: two in the jug", use_on_item(O("viking_bucket_2"), O("viking_jug_empty")) && (ticks(2), held(O("viking_jug_2"))));
    STEP("FT: five again", USE_LOC(O("viking_bucket_empty"), tap) && wt_wait_held(O("viking_bucket_5")));
    STEP("FT: four in the bucket", use_on_item(O("viking_bucket_5"), O("viking_jug_2")) && (ticks(2), held(O("viking_bucket_4"))));
    STEP("FT: the vase", USE_LOC(O("viking_bucket_4"), loc_near(SCALES, 2632, 3665, 2)) && wt_wait_held(O("viking_airtight_vase")));
    STEP("FT: the vase filled", use_on_item(O("viking_bucket_4"), O("viking_airtight_vase")) && (ticks(2), held(O("viking_airtight_vase_water"))));
    WorldLoc trapdoor = loc_near(TRAP_SHUT, 2636, 3663, 2), mural = loc_near(MURAL, 2634, 3663, 0);
    STEP("FT: down the east trapdoor", ft_seer_trapdoor_down(trapdoor));
    STEP("FT: a disk in the mural", USE_LOC(O("viking_red_wooden_coin"), mural) && (ticks(2), held(O("viking_red_wooden_coin")) == 1));
    STEP("FT: the lid", USE_LOC(O("viking_red_wooden_coin"), mural) && wt_wait_held(O("viking_vase_lid")));
    STEP("FT: the lidded vase", use_on_item(O("viking_vase_lid"), O("viking_airtight_vase_water")) && (ticks(2), held(O("viking_airtight_vase_with_lid_water"))));
    STEP("FT: up the east ladder", LOC_OP(loc_near(DOWN, 2636, 3663, 0), 1) && AG->plane == 2);
    STEP("FT: the key in ice", USE_LOC(O("viking_airtight_vase_with_lid_water"), loc_near(ICE, 2638, 3665, 2)) && wt_wait_held(O("viking_key_in_ice")));
    STEP("FT: the key", USE_LOC(O("viking_key_in_ice"), range) && wt_wait_held(O("viking_key")));
    STEP("FT: down again", ft_seer_trapdoor_down(trapdoor));
    STEP("FT: out by the locked door", USE_LOC(O("viking_key"), loc_near(DOOR2, 2636, 3667, 0)) && AG->p.y >= 3667);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(qconv(QSEQ()));
    STEP("FT: Peer's vote", (uint32_t)qvar(Q) == q0 + 1 && !held(O("viking_key")));
    return 1;
}

/** Sigmund the Merchant's vote (lostcity viking_sigmund and every merchant label of quest_viking): Sigmund's flower asked for, the chain
    of asks down from the sailor to Askeladden (each npc's Merchant's trial answer moving the trial on), Askeladden's promise for 5000
    coins, then each trade back up to the sailor's flower, the flower for Sigmund. */
static int goal_ft_sigmund(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, SIGMUND = 3894 };
    static const struct { uint16_t npc; int16_t x, y; const char* name; } chain[13] = {
        {3936, 2629, 3693, "sailor"}, {802, 2673, 3683, "Olaf"}, {3933, 2625, 3675, "Yrsa"}, {3926, 2658, 3670, "Brundt"}, {3924, 2658, 3650, "Sigli"},
        {3935, 2663, 3694, "Skulgrimen"}, {3934, 2641, 3699, "the fisherman"}, {3925, 2645, 3660, "Swensen"}, {3895, 2634, 3668, "Peer"},
        {3896, 2666, 3692, "Thorvald"}, {3920, 2658, 3676, "Manni"}, {3932, 2662, 3673, "Thora"}, {3927, 2658, 3660, "Askeladden"}};
    DV_TRY(goal_ft_started());
    DV_TRY(earn(6000));
    uint32_t sigmund = spawn_near(SIGMUND, 2641, 3680, 0), q0 = (uint32_t)qvar(Q);
    STEP("FT: Sigmund's flower", q_npc(sigmund, 1, OSRS_OBJ_NONE, QSEQ("Yes")));
    for (int k = 0; k < 13; k++) {
        dv_note("FT: the merchant's trial asked of %s", chain[k].name);
        DV_TRY(q_npc(spawn_near(chain[k].npc, chain[k].x, chain[k].y, 0), 1, OSRS_OBJ_NONE, QSEQ("Ask about the Merchant's trial", "Yes")));
    }
    STEP("FT: Askeladden's promise", held(O("viking_promissary_note2")));
    for (int k = 11; k >= 0; k--) {
        dv_note("FT: the merchant's trade with %s", chain[k].name);
        DV_TRY(q_npc(spawn_near(chain[k].npc, chain[k].x, chain[k].y, 0), 1, OSRS_OBJ_NONE, QSEQ("Ask about the Merchant's trial")));
    }
    STEP("FT: the rare flower", held(O("viking_rare_flower")));
    STEP("FT: Sigmund's vote", q_npc(sigmund, 1, OSRS_OBJ_NONE, QSEQ()) && (uint32_t)qvar(Q) == q0 + 1);
    return 1;
}

/** The Fremennik Trials (lostcity quest_viking): the seven trials' votes (Swensen, Manni, Sigli, Thorvald, Olaf, Peer, Sigmund), then
    Brundt's welcome. */
static int goal_fremennik_trials(void) {
    enum { Q = OSRS_QUEST_FREMENNIKTRIALS, BRUNDT = 3926 };
    if (qdone(Q)) return 1;
    DV_TRY(goal_ft_swensen() && goal_ft_manni() && goal_ft_sigli() && goal_ft_thorvald() && goal_ft_olaf() && goal_ft_peer() && goal_ft_sigmund());
    STEP("FT: Brundt's welcome", q_npc(spawn_near(BRUNDT, 2658, 3670, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qdone(Q));
    return 1;
}

/** The Fremennik shops (lostcity quest_viking opnpc3): Skulgrimen's Trade refused before the trials, then after them the Trade of
    Sigmund, Yrsa, Skulgrimen, Thora, the fur trader and the fish monger each opening its shop. */
static int goal_ft_shops(void) {
    static const struct { uint16_t npc; int16_t x, y; } shop[6] = {
        {3894, 2641, 3680}, {3933, 2625, 3675}, {3935, 2663, 3694}, {3932, 2662, 3673}, {3948, 2640, 3675}, {3947, 2646, 3675}};
    if (!qdone(OSRS_QUEST_FREMENNIKTRIALS)) {
        DV_TRY(goal_ft_started());
        STEP("FT: Skulgrimen refuses an outerlander", NPC_OP(spawn_near(shop[2].npc, shop[2].x, shop[2].y, 0), 3) &&
                                                         (ticks(3), AG->modal == WORLD_MODAL_NONE));
        DV_TRY(goal_fremennik_trials());
    }
    for (int k = 0; k < 6; k++) {
        STEP("FT: a Fremennik shop open", NPC_OP(spawn_near(shop[k].npc, shop[k].x, shop[k].y, 0), 3) && (ticks(2), AG->modal == WORLD_MODAL_SHOP));
        close_modal();
    }
    return 1;
}

/** The God Wars Dungeon (wiki God Wars Dungeon, Transportation): Troll Stronghold (Dad, melee 65 so Strength past the boulder's 60), the
    climbing boots kept, a rope used on the hole, Climb-down. */
static int goal_godwars(void) {
    uint16_t rope = obj_named("rope"), climbing = obj_named("death_climbingboots");
    const uint16_t keep[] = {climbing, 0};
    DV_TRY(q_troll_stronghold());
    DV_TRY(bank_except(keep) && food(5) && get(rope, 1));
    if (AG->worn.obj[osrs_obj_equip(climbing)->wearpos[0]] != climbing) DV_TRY(wear(climbing));
    WorldLoc hole = loc_near(26419, 2916, 3746, 0);
    DV_TRY(USE_LOC(rope, hole) && !held(rope));
    DV_TRY(LOC_OP(hole, 1));
    UNTIL(AG->plane == 2, 10);
    return AG->plane == 2 && cheb(AG->p.x, AG->p.y, 2882, 5311) <= 2 ? 1 : dv_fail("Climb-down left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

/* ---- The Dig Site ---- */

enum { DS_STUDENT1 = 3632, DS_STUDENT3 = 3633, DS_STUDENT2 = 3634, DS_EXAMINER = 3635, DS_EXPERT = 3639, DS_GUIDE = 3640, DS_WORKMAN = 3628,
       DS_DOUG = 3629, DS_CURATOR = 5214 };

static uint32_t ds_npc(uint32_t npc) { return spawn_near(npc, 3360, 3380, 0); }

/** Drops every held obj dv_keep does not list. */
static int drop_except(void) {
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (AG->inv.obj[s] != OSRS_OBJ_NONE && !keep_listed(AG->inv.obj[s])) DV_TRY(drop(AG->inv.obj[s]));
    return 1;
}

/** The three students talked to in turn (each hands back or asks for a find, or tells an exam answer). */
static int ds_students(void) { return NPC_OP(ds_npc(DS_STUDENT1), 1) && NPC_OP(ds_npc(DS_STUDENT2), 1) && NPC_OP(ds_npc(DS_STUDENT3), 1); }

/** Uses held a on held b, then waits for the result. */
static int combine(uint16_t a, uint16_t b) {
    wait_idle(20);
    DV_TRY(use_on_item(a, b));
    wait_idle(20);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(OPTS()) : 1;
}

static int q_dig_site(void) {
    const int Q = OSRS_QUEST_DIGSITE;
    if (qdone(Q)) return 1;
    uint16_t plain = obj_named("digplainletter"), stamped = obj_named("recommendedletter"), teddy = obj_named("rock_sample3"),
             cup = obj_named("rock_sample2"), skull = obj_named("rock_sample1"), tray = obj_named("tray_empty"), mud = obj_named("tray_mud"),
             brush = obj_named("specimen_brush"), jar = obj_named("specimen_jar"), trowel = obj_named("trowel"), talisman = obj_named("digtalisman"),
             scroll = obj_named("digexpertscroll"), rope = obj_named("rope"), key = obj_named("digchestkey"), root = obj_named("arcenia_root"),
             powder = obj_named("unidentified_powder"), liquid = obj_named("unidentified_liquid"), vial = obj_named("vial_empty"),
             nitrate = obj_named("ammonium_nitrate"), nitro = obj_named("nitroglycerin"), charcoal = obj_named("charcoal"),
             ground = obj_named("ground_charcoal"), pestle = obj_named("pestle_and_mortar"), mix1 = obj_named("precharcoalmixture"),
             mix2 = obj_named("postcharcoalmixture"), compound = obj_named("digcompound"), tinder = obj_named("tinderbox"),
             tablet = obj_named("zarosstonetablet"), tea = obj_named("cup_of_tea"), opal = obj_named("opal");
    DV_TRY(train(OSRS_SKILL_AGILITY, 10));
    DV_TRY(train(OSRS_SKILL_HERBLORE, 10));
    DV_TRY(train(OSRS_SKILL_THIEVING, 25));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(tea, 1) && get(opal, 1) && get(rope, 1) && get(vial, 1) && get(pestle, 1) && get(tinder, 1) && ge_get(charcoal, 1));
    const uint16_t keep[] = {plain, stamped, teddy, cup, skull, tray, brush, jar, trowel, talisman, scroll, rope, key, root, powder, liquid, vial,
                             nitrate, nitro, charcoal, ground, pestle, mix1, mix2, compound, tinder, tablet, tea, opal, 0};
    dv_keep = keep;
    STEP("DS: the examiner's letter", NPC_OP(ds_npc(DS_EXAMINER), 1, "Can I take an exam?", "Yes.") && qvar(Q) == 1 && held(plain));
    STEP("DS: the curator's stamp", NPC_OP(spawn_near(DS_CURATOR, 3257, 3449, 0), 1) && held(stamped));
    STEP("DS: the first exam failed", NPC_OP(ds_npc(DS_EXAMINER), 1, "The study of planets and the history of the worlds.",
                                             "Professors, students and workmen only.", "Rubber chickens to be worn on the head at all times.") &&
                                          qvar(Q) == 2);
    STEP("DS: the students asked", ds_students());
    STEP("DS: the teddy from the bush", LOC_OP(loc_near(2358, 3357, 3372, 0), 1) && held(teddy));
    STEP("DS: tea for the panning guide", NPC_OP(ds_npc(DS_GUIDE), 1) && !held(tea));
    STEP("DS: the panning tray", go(3369, 3378, 0, 1) && take(tray, 40));
    WorldLoc point = loc_near(2363, 3378, 3374, 0);
    for (int k = 0; k < 150 && !held(cup); k++) {
        if (osrs_obj_inv_free_slots(&AG->inv) < 4) DV_TRY(drop_except());
        STEP("DS: a pan", LOC_OP(point, 1) && held(mud));
        STEP("DS: the tray searched", inv_op(mud, 2));
        wait_idle(20);
        if (AG->modal == WORLD_MODAL_DIALOG) converse(OPTS());
    }
    DV_TRY(drop_except());
    STEP("DS: the special cup", held(cup));
    uint32_t workman = ds_npc(DS_WORKMAN);
    STEP("DS: the animal skull", steal(workman, skull));
    STEP("DS: a specimen brush", steal(workman, brush));
    STEP("DS: the finds returned", ds_students() && !held(skull) && !held(teddy) && !held(cup));
    STEP("DS: exam 1", NPC_OP(ds_npc(DS_EXAMINER), 1, "Yes, I certainly am.", "The study of the earth, its contents and history.",
                              "All that have passed the appropriate Earth Sciences exam.", "Gloves and boots to be worn at all times; proper tools must be used.") &&
                           qvar(Q) == 3 && held(trowel));
    STEP("DS: exam 2", ds_students() && NPC_OP(ds_npc(DS_EXAMINER), 1, "I am ready for the next exam.", "Samples taken in rough form; kept only in sealed containers.",
                                               "Finds must be carefully handled, and gloves worn.", "Always handle with care; strike cleanly on its cleaving point.") &&
                           qvar(Q) == 4);
    STEP("DS: exam 3", ds_students() && NPC_OP(ds_npc(DS_STUDENT2), 1) &&
                           NPC_OP(ds_npc(DS_EXAMINER), 1, "I am ready for the last exam...", "Samples cleaned, and carried only in specimen jars.",
                                  "Brush carefully and slowly using short strokes.", "Handle bones very carefully and keep them away from other samples.") &&
                           qvar(Q) == 5);
    STEP("DS: the specimen jar", LOC_OP(loc_near(17302, 3354, 3332, 0), 1) && held(jar));
    WorldLoc soil = loc_near(2378, 3353, 3408, 0);
    for (int k = 0; k < 300 && !held(talisman); k++) {
        if (osrs_obj_inv_free_slots(&AG->inv) < 2) DV_TRY(drop_except());
        STEP("DS: a level 3 dig", USE_LOC(trowel, soil));
    }
    STEP("DS: the talisman", held(talisman));
    STEP("DS: Terry's letter to a workman", USE_NPC(talisman, ds_npc(DS_EXPERT)) && held(scroll) && USE_NPC(scroll, workman) && qvar(Q) == 6);
    WorldLoc winch1 = loc_near(2350, 3352, 3417, 0);
    STEP("DS: the west winch", USE_LOC(rope, winch1) && LOC_OP(winch1, 1) && AG->p.y > 9700);
    STEP("DS: back up the rope", LOC_OP(loc_near(2353, 3369, 9826, 0), 1) && AG->p.y < 9000);
    STEP("DS: down the north-east winch", LOC_OP(loc_near(2351, 3370, 3428, 0), 1) && AG->p.y > 9700);
    STEP("DS: Doug Deeping's key", NPC_OP(spawn_near(DS_DOUG, 3352, 9752, 0), 1, "How could I move a large pile of rocks?") && held(key));
    STEP("DS: an arcenia root", take(root, 40));
    STEP("DS: up the rope", LOC_OP(loc_near(2352, 3352, 9752, 0), 1) && AG->p.y < 9000);
    STEP("DS: the chest powder", USE_LOC(key, loc_near(2361, 3374, 3378, 0)) && held(powder));
    WorldLoc barrel = loc_near(2359, 3364, 3378, 0);
    STEP("DS: the barrel liquid", USE_LOC(trowel, barrel) && USE_LOC(vial, barrel) && held(liquid));
    uint32_t terry = ds_npc(DS_EXPERT);
    STEP("DS: the chemicals identified", USE_NPC(powder, terry) && USE_NPC(liquid, terry) && held(nitrate) && held(nitro));
    STEP("DS: the compound", combine(pestle, charcoal) && held(ground) && combine(nitrate, nitro) && held(mix1) && combine(ground, mix1) && held(mix2) &&
                                 combine(root, mix2) && held(compound));
    STEP("DS: down the west winch", LOC_OP(winch1, 1) && AG->p.y > 9800);
    WorldLoc brick = loc_near(2362, 3378, 9824, 0);
    STEP("DS: the compound poured", USE_LOC(compound, brick) && qvar(Q) == 7);
    STEP_WAIT("DS: the compound lit", USE_LOC(tinder, brick), qvar(Q) == 8 && !busy());
    STEP("DS: the stone tablet", LOC_OP(loc_near(17369, 3373, 9746, 0), 1) && held(tablet));
    STEP("DS: the tablet to Terry", USE_NPC(tablet, terry));
    return qdone(Q) ? 1 : dv_fail("The Dig Site not done (progress %d)", qvar(Q));
}

static int goal_dig_site(void) { return q_dig_site(); }

/* ---- The Tourist Trap ---- */

enum { TT_IRENA = 6233, TT_CAPTAIN = 4635, TT_SLAVE = 6232, TT_CAVE_GUARD = 4667, TT_SHABIM = 4637, TT_BGUARD = 4639, TT_SIAD = 15049, TT_ANA = 4629,
       TT_DRIVER = 4653 };

static int tt_robes(int on) {
    static const char* const robes[] = {"slave_shirt", "slave_robe", "slave_boots"};
    for (int k = 0; k < 3; k++) DV_TRY(on ? wear(obj_named(robes[k])) : unwear(obj_named(robes[k])));
    return 1;
}

/** Out of the camp cell: the window bars bent, the rocks, up and down the cliff (lands west of the camp). */
static int tt_escape(void) {
    if (AG->p.x < 3284 || AG->p.x > 3287 || AG->p.y < 3031 || AG->p.y > 3037) return 1;
    dv_note("caught: out of the cell");
    for (int k = 0; k < 8 && AG->p.x != 3283; k++) LOC_OP(loc_near(2679, 3283, 3034, 0), 1);
    for (int k = 0; k < 4 && AG->p.x != 3279; k++) LOC_OP(loc_near(18871, 3281, 3037, 0), 2);
    return LOC_OP(loc_near(18923, 3278, 3037, 0), 1) && LOC_OP(loc_near(18924, 3273, 3039, 0), 1) && AG->p.x <= 3270;
}

/** The metal gate key, which the guards searching a caught agent take 1 time in 5 (tourist_trap.qst tt_caught_gatekey): the captain, who
    respawns, killed again for another (tt_capt_key), the weapon then taken off. */
static int tt_key(void) {
    uint16_t key = obj_named("metal_key");
    if (held(key)) return 1;
    dv_note("the guards took the metal key: the captain again");
    if (held(obj_named("monkfish")) < 2) DV_TRY(ge_get(obj_named("monkfish"), 6));
    DV_TRY(best_scimitar() && fight(spawn_near(TT_CAPTAIN, 3270, 3029, 0), 1500));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || held(key), 20);
    if (AG->modal == WORLD_MODAL_DIALOG) converse(OPTS());
    if (!held(key) && !take(key, 40)) return dv_fail("the captain left no metal key");
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (world_armed_obj(AG->worn.obj[s])) DV_TRY(unwear(AG->worn.obj[s]));
    return 1;
}

/** Weapon and armour off, desert and slave clothes kept on: the mercenaries and camp guards attack whoever wields or wears either (wiki). */
static int tt_strip(void) {
    static const char* const clothes[] = {"desert_shirt", "desert_robe", "desert_boots", "slave_shirt", "slave_robe", "slave_boots"};
    for (int k = 0; k < NUM_GEAR_SLOTS; k++) {
        uint16_t o = AG->worn.obj[WORLD_GEAR_WEARPOS[k]];
        int keep = o == OSRS_OBJ_NONE;
        for (int c = 0; c < 6; c++) keep |= o == obj_named(clothes[c]);
        if (!keep) DV_TRY(unwear(o));
    }
    return 1;
}

/** Through the mining camp gate, inwards (holding the key, stripped) or out. */
static int tt_gate(int in) {
    DV_TRY(tt_escape());
    if (in) DV_TRY(tt_key() && tt_strip());
    if (in ? AG->p.x >= 3274 : AG->p.x <= 3273) return 1;
    DV_TRY(LOC_OP(loc_near(2673, 3273, 3029, 0), 1));
    return in ? AG->p.x >= 3274 : AG->p.x <= 3273;
}

static int tt_mine_in(void) { return tt_gate(1) && tt_robes(1) && LOC_OP(loc_near(2675, 3301, 3036, 0), 1) && AG->p.y > 9000; }

static int q_tourist_trap(void) {
    const int Q = OSRS_QUEST_TOURISTTRAP;
    if (qdone(Q)) return 1;
    uint16_t pass = obj_named("shantay_pass"), key = obj_named("metal_key"), plans = obj_named("thcaptplans"), tip = obj_named("thprotodarttip"),
             dart = obj_named("thprotodart"), barrel = obj_named("thminebarrel_empty"), ana = obj_named("thanainabarrel"), bar = obj_named("bronze_bar"),
             feather = obj_named("feather"), hammer = obj_named("hammer"), skin = obj_named("water_skin4");
    DV_TRY(train(OSRS_SKILL_FLETCHING, 10));
    DV_TRY(train(OSRS_SKILL_SMITHING, 20));
    DV_TRY(train(OSRS_SKILL_THIEVING, 53));
    DV_TRY(bank_except(NULL));
    for (int k = 0; k < NUM_GEAR_SLOTS; k++)
        if (AG->worn.obj[WORLD_GEAR_WEARPOS[k]] != OSRS_OBJ_NONE) DV_TRY(unwear(AG->worn.obj[WORLD_GEAR_WEARPOS[k]]));
    DV_TRY(melee_ready(40, 0));
    DV_TRY(armour_up());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(pass, 1) && get(skin, 4) && get(bar, 3) && get(hammer, 1) && get(feather, 200) && ge_get(obj_named("monkfish"), 6));
    static const char* const desert[] = {"desert_shirt", "desert_robe", "desert_boots", NULL};
    for (int k = 0; desert[k]; k++) DV_TRY(get(obj_named(desert[k]), 1));
    STEP("TT: the Shantay pass", LOC_OP(loc_near(4031, 3302, 3116, 0), 1, "Yeah, that poster doesn't scare me!") && AG->p.y <= 3115 && !held(pass));
    STEP("TT: Irena", NPC_OP(spawn_near(TT_IRENA, 3303, 3113, 0), 1, "What's the matter?", "Is there a reward if I get her back?",
                             "Okay Irena, calm down. I'll get your daughter back for you.") &&
                          qvar(Q) == 1);
    uint32_t captain = spawn_near(TT_CAPTAIN, 3270, 3029, 0);
    STEP("TT: the captain's challenge", tt_strip() && NPC_OP(captain, 1, "Wow! A real captain!", "I'd love to work for a tough guy like you!",
                                               "Can't I do something for a strong Captain like you?", "Sorry Sir, I don't think I can do that.",
                                               "It's a funny captain who can't fight his own battles!") &&
                                            qvar(Q) == 3);
    for (int k = 0; DV_RUNE_SET[k]; k++) DV_TRY(wear(obj_named(DV_RUNE_SET[k])));
    STEP("TT: the captain killed", best_scimitar() && fight(captain, 1500));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || held(key), 20);
    if (AG->modal == WORLD_MODAL_DIALOG) converse(OPTS());
    STEP("TT: the metal key", qvar(Q) == 4 && (held(key) || take(key, 40)));
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (world_armed_obj(AG->worn.obj[s])) DV_TRY(unwear(AG->worn.obj[s]));
    STEP("TT: the rune armour shed", tt_strip());
    for (int k = 0; DV_RUNE_SET[k]; k++) DV_TRY(drop(obj_named(DV_RUNE_SET[k])));
    DV_TRY(wear_set(desert));
    STEP("TT: into the camp", tt_gate(1) && qvar(Q) == 5);
    for (int k = 0; k < 3; k++) DV_TRY(unwear(obj_named(desert[k])));
    uint32_t slave = spawn_near(TT_SLAVE, 3303, 3025, 0);
    for (int k = 0; k < 20 && qvar(Q) < 8; k++)
        tt_gate(1) && !defend() && NPC_OP(slave, 1, "I've just arrived.", "Oh yes, that sounds interesting.", "What's that then?",
                                          "I can try to undo them for you.", "It's funny you should say that...", "Yeah, okay, let's give it a go.",
                                          "Yeah I'll give it another go.", "Yes, I'll trade.");
    STEP("TT: the slave's clothes for the desert clothes", qvar(Q) == 8);
    STEP("TT: into the mine in the robes", tt_mine_in() && qvar(Q) == 9);
    uint32_t cave_guard = spawn_near(TT_CAVE_GUARD, 3279, 9416, 0);
    STEP("TT: the cave guard wants a pineapple", NPC_OP(cave_guard, 1, "I'd like to mine in a different area.", "Yes sir, you're quite right sir.",
                                                        "Yes sir, we understand each other perfectly.") &&
                                                     qvar(Q) == 10);
    STEP("TT: out of the mine", LOC_OP(loc_near(2690, 3278, 9426, 0), 1) && AG->p.y < 9000 && tt_robes(0) && tt_gate(0));
    uint32_t shabim = spawn_near(TT_SHABIM, 3171, 3025, 0);
    STEP("TT: Al Shabim's errand", NPC_OP(shabim, 1, "I am looking for a pineapple.", "Yes, I'm interested.") && qvar(Q) == 11);
    STEP("TT: up to Captain Siad", tt_gate(1) && LOC_OP(loc_near(1533, 3291, 3030, 0), 1) && AG->p.y >= 3031 && LOC_OP(loc_near(18903, 3290, 3036, 0), 1) &&
                                       AG->plane == 1);
    STEP("TT: Siad's bookcase", LOC_OP(loc_near(2678, 3284, 3032, 1), 2));
    STEP("TT: Siad distracted", NPC_OP(spawn_near(TT_SIAD, 3291, 3033, 1), 1, "I wanted to have a chat?", "You seem to have a lot of books!",
                                       "So, you're interested in sailing?", "I could tell by the cut of your jib."));
    STEP("TT: the plans from the chest", LOC_OP(loc_near(2677, 3292, 3033, 1), 1) && qvar(Q) == 12 && held(plans));
    STEP("TT: down and out", LOC_OP(loc_near(18904, 3290, 3036, 1), 1) && AG->plane == 0 && LOC_OP(loc_near(1533, 3291, 3030, 0), 1) && AG->p.y <= 3030 &&
                                 tt_gate(0));
    STEP("TT: the plans shown", NPC_OP(shabim, 1, "Yes, I'm very interested.", "Yes, I'm kind of curious.") && qvar(Q) == 13);
    uint32_t bguard = spawn_near(TT_BGUARD, 3170, 3045, 0);
    WorldLoc anvil = loc_near(2672, 3171, 3048, 0), flap = loc_near(2700, 3169, 3046, 0);
    for (int round = 0; round < 4 && !held(tip); round++) {
        if (!held(bar)) DV_TRY((AG->p.y < 3046 || LOC_OP(flap, 1)) && get(bar, 3));
        STEP("TT: past the Bedabin guard", (AG->p.y >= 3046 || NPC_OP(bguard, 1)) && AG->p.y >= 3046);
        for (int k = 0; k < 3 && held(bar) && !held(tip); k++) USE_LOC(bar, anvil, "Yes, I'd like to try.");
    }
    STEP("TT: the dart tip", held(tip) && qvar(Q) == 14);
    for (int k = 0; k < 20 && !held(dart); k++) combine(feather, tip);
    STEP("TT: the prototype dart", held(dart) && qvar(Q) == 15);
    STEP("TT: out of the tent", LOC_OP(flap, 1) && AG->p.y <= 3045);
    STEP("TT: Al Shabim's darts and pineapple", NPC_OP(shabim, 1) && qvar(Q) == 16);
    STEP("TT: the pineapple for the cave guard", tt_mine_in() && NPC_OP(cave_guard, 1) && qvar(Q) == 17);
    STEP("TT: the deep mine", LOC_OP(loc_near(2699, 3281, 9415, 0), 1) && AG->p.x >= 3286);
    STEP("TT: an empty barrel", LOC_OP(loc_near(2681, 3290, 9422, 0), 2, "Yeah, cool!") && held(barrel));
    WorldLoc lower = loc_near(2684, 3303, 9417, 0), upper = loc_near(2684, 3318, 9430, 0);
    for (int k = 0; k < 12 && AG->p.x != 3319; k++) LOC_OP(lower, 2, "Yes, of course.");
    STEP("TT: the mine cart up", qvar(Q) == 18);
    STEP("TT: Ana in the barrel", USE_NPC(barrel, spawn_near(TT_ANA, 3302, 9466, 0)) && qvar(Q) == 19);
    STEP("TT: Ana on the cart", USE_LOC(ana, upper) && qvar(Q) == 20);
    for (int k = 0; k < 12 && AG->p.x != 3302; k++) LOC_OP(upper, 2, "Yes, of course.");
    STEP("TT: Ana retrieved", LOC_OP(loc_near(2681, 3303, 9418, 0), 2) && qvar(Q) == 21);
    STEP("TT: Ana on the lift", USE_LOC(ana, loc_near(18951, 3292, 9423, 0), "Yes please.", "I said you were very gregarious!") && qvar(Q) == 22);
    STEP("TT: out of the deep mine", LOC_OP(loc_near(2698, 3283, 9415, 0), 1) && AG->p.x <= 3278);
    STEP("TT: out of the mine", LOC_OP(loc_near(2690, 3278, 9426, 0), 1) && AG->p.y < 9000);
    STEP("TT: the winch", LOC_OP(loc_near(18888, 3279, 3017, 0), 2) && qvar(Q) == 24 && held(ana));
    WorldLoc cart = loc_near(2682, 3287, 3023, 0);
    STEP("TT: Ana on the flatback cart", USE_LOC(ana, cart) && qvar(Q) == 25);
    STEP("TT: the cart driver", NPC_OP(spawn_near(TT_DRIVER, 3287, 3022, 0), 1, "Nice cart.", "One wagon wheel says to the other, 'I'll see you around'.",
                                       "'One good turn deserves another'", "Fired... no, shot perhaps!", "In for a penny in for a pound.",
                                       "Well, you see, it's like this...", "Prison riot in ten minutes, get your cart out of here!",
                                       "You can't leave me here, I'll get killed!"));
    STEP("TT: out on the cart", LOC_OP(cart, 2, "Yes, I'll get on.") && qvar(Q) == 26);
    STEP("TT: Irena", tt_robes(0) && NPC_OP(spawn_near(TT_IRENA, 3303, 3113, 0), 1, "Agility."));
    return qdone(Q) ? 1 : dv_fail("The Tourist Trap not done (progress %d)", qvar(Q));
}

static int goal_tourist_trap(void) { return q_tourist_trap(); }

/* ---- Desert Treasure I ---- */

enum { DT_RASOLO = 679, DT_DAMIS = 682, DT_DAMIS_TOUGHER = 683, DT_ASGARNIA = 684, DT_MALAK = 686, DT_BARTENDER = 687,
       DT_EBLIS_VILLAGE = 1966, DT_EBLIS_MIRRORS = 1967, DT_TROLL_CHILD = 1968, DT_ICE_DAD = 1969, DT_ICE_MUM = 1970, DT_AZZANADRA = 1973,
       DT_FAREED = 3456, DT_KAMIL = 3458, DT_DESSOUS = 3459, DT_RUANTUN = 3461, DT_TERRY = 3639, DT_HIGH_PRIEST = 4062 };

/** Standard-book combat spell of element with the highest tier at most level top, its runes for n casts held: sk_spell set. */
static int dt_spell(int element, int n, int top) {
    int best = -1;
    for (int b = 0; b < WOBS_SPELLS; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][b];
        if (r == SKILL_NONE16) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->type != SKILL_SPELL_COMBAT || sp->element != element || SKILL_ROWS[r].level > top) continue;
        if (best < 0 || SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][best]].aux].tier < sp->tier) best = b;
    }
    if (best < 0) return dv_fail("no spell of element %d", element);
    const SkillRow* r = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][best]];
    for (int k = 0; k < r->in_count; k++) DV_TRY(get(SKILL_IO[r->io_first + k].obj, SKILL_IO[r->io_first + k].qty_min * (uint32_t)n));
    sk_spell = best;
    return 1;
}

/** Casts sk_spell on npc i until it dies, upkeep eating food and keeping dv_prayer on (no cast on a tick it eats or drinks: a selected
    spell masks both). A cast overrides the auto-retaliate attack the boss's hits start. Kamil and Fareed melee in melee reach and cast
    elsewhere: the prayer follows, Protect from Melee in reach, else Protect from Magic. */
static int dt_cast_kill(uint32_t i) {
    uint32_t kills = W->tally[AI].kills, deaths = W->tally[AI].deaths;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        if (AG->inv.obj[s] != OSRS_OBJ_NONE) dv_note("  holds %s x%u", osrs_obj_gameval_name(AG->inv.obj[s]), AG->inv.count[s]);
    for (int t = 0, quiet = 0; t < 6000 && world_npc_targetable(&W->npcs[i]); t++) {
        if (W->tally[AI].deaths != deaths) return dv_fail("died fighting npc spawn %u (npc hp %d)", i, W->combat.npc[i].hp);
        quiet++;
        for (int e = 0; e < W->combat_event_n; e++)
            if (W->combat_events[e].src == (uint32_t)AI && W->combat_events[e].kind == WORLD_EVENT_ATTACK) quiet = 0;
        if (quiet > 60) return dv_fail("no cast on npc spawn %u in 60 ticks (message %u)", i, AG->message);
        if (cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y) > 7) DV_TRY(go_npc(i));
        if (world_npc_type(W, i) == DT_KAMIL || world_npc_type(W, i) == DT_FAREED)
            dv_prayer = world_npc_reaches(W, &W->npcs[i], AG, ATTACK_STYLE_MELEE, 1) ? OSRS_PRAYER_PROTECT_FROM_MELEE : OSRS_PRAYER_PROTECT_FROM_MAGIC;
        upkeep();
        if (world_npc_type(W, i) == DT_DAMIS_TOUGHER && !act[WHEAD_DRINK] && AG->p.current[OSRS_SKILL_PRAYER] < 20)
            for (int n = 1; n <= 4 && !act[WHEAD_DRINK]; n++) {
                char name[32];
                snprintf(name, sizeof(name), "%ddoseprayerrestore", n);
                int s = inv_slot(obj_named(name));
                if (s >= 0 && mask()[WMASK_DRINK + 1 + s]) act[WHEAD_DRINK] = 1 + s;
            }
        int casting = AG->ix.kind == WORLD_TARGET_NPC && AG->ix.handle == i && AG->ix.op == WORLD_OP_SPELL;
        if (!casting && AG->delay_state == WORLD_DELAY_NONE && !act[WHEAD_DRINK] && !act[WHEAD_EAT]) {
            if (obs()[WOBS_SEL_AT] != 255 && mask()[WMASK_SPELL + sk_spell + 1]) act[WHEAD_SPELL] = sk_spell + 1;
            else if (obs()[WOBS_SEL_AT] == 255 && npc_class(i, 1)) act[WHEAD_PRIMARY] = npc_class(i, 1);
        }
        tick();
        if (t % 10 == 0)
            dv_note("boss spawn %u hp %d: agent hp %d prayer %d prayers %x, %d free slots, hands %s, spell %d, message %u", i, W->combat.npc[i].hp,
                    AG->p.current[OSRS_SKILL_HITPOINTS], AG->p.current[OSRS_SKILL_PRAYER], AG->c.prayers, osrs_obj_inv_free_slots(&AG->inv),
                    AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE ? "-" : osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND]), sk_spell,
                    AG->message);
    }
    int dying = W->npcs[i].mode == WORLD_NPC_DYING;
    UNTIL(!world_npc_targetable(&W->npcs[i]), 30);
    deselect();
    return W->tally[AI].kills != kills || dying ? 1 : dv_fail("npc spawn %u not killed (hp %d, mode %u)", i, W->combat.npc[i].hp, W->npcs[i].mode);
}

/** Casts on the Dagannoth mother (spawn i) the spell of her colour's element (spell[], SkillSpellElement order) until she dies, eating as
    upkeep does; while she is orange or green no spell lands, the agent's auto-retaliate answers her hits. */
static int hd_mother_kill(uint32_t i, const int spell[4]) {
    static const uint16_t colour[4] = {983, 984, 986, 985};
    uint32_t kills = W->tally[AI].kills, deaths = W->tally[AI].deaths;
    for (int t = 0, quiet = 0, last = -2; t < 12000 && W->tally[AI].kills == kills && world_npc_targetable(&W->npcs[i]); t++) {
        if (W->tally[AI].deaths != deaths) return dv_fail("died fighting the Dagannoth mother (hp %d)", W->combat.npc[i].hp);
        if (cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y) > 7) DV_TRY(go_npc(i));
        upkeep();
        int e = -1;
        for (int k = 0; k < 4; k++) e = world_npc_type(W, i) == colour[k] ? k : e;
        if (e != last) deselect(), last = e, quiet = 0;
        for (int v = 0; v < W->combat_event_n; v++)
            if (W->combat_events[v].src == (uint32_t)AI && W->combat_events[v].kind == WORLD_EVENT_ATTACK) quiet = 0;
        if (e >= 0 && ++quiet > 60) return dv_fail("no cast on the Dagannoth mother in 60 ticks (message %u)", AG->message);
        int casting = AG->ix.kind == WORLD_TARGET_NPC && AG->ix.handle == i && AG->ix.op == WORLD_OP_SPELL;
        if (e >= 0 && !casting && AG->delay_state == WORLD_DELAY_NONE && !act[WHEAD_DRINK] && !act[WHEAD_EAT]) {
            sk_spell = spell[e];
            if (obs()[WOBS_SEL_AT] != 255 && mask()[WMASK_SPELL + sk_spell + 1]) act[WHEAD_SPELL] = sk_spell + 1;
            else if (obs()[WOBS_SEL_AT] == 255 && npc_class(i, 1)) act[WHEAD_PRIMARY] = npc_class(i, 1);
        }
        tick();
    }
    int dying = W->npcs[i].mode == WORLD_NPC_DYING;
    UNTIL(!world_npc_targetable(&W->npcs[i]), 30);
    deselect();
    return W->tally[AI].kills != kills || dying ? 1 : dv_fail("the Dagannoth mother not killed (hp %d)", W->combat.npc[i].hp);
}

/** Horror from the Deep (lostcity quest_horror): the Barcrawl and Agility 35 for Gunnjorn's course (its entrance pipe), Magic 59 and melee 40, Larrissa, a plank on each half
    of the broken bridge, Gunnjorn's key, the lighthouse door, the torch tarred, its lens and its flame, the four runes, a sword and an
    arrow in the strange wall, Jossik, the young Dagannoth and the Dagannoth mother killed with blasts of her colour's element. */
static int goal_horror_from_the_deep(void) {
    enum { Q = OSRS_QUEST_HORRORFROMTHEDEEP, LARRISSA = 4425, GUNNJORN = 2153, JOSSIK = 4424, YOUNG = 979, MOTHER = 983, DOORWAY = 4577,
           BRIDGE_L = 4615, BRIDGE_R = 4616, LADDER_TOP = 4383, STAIRS_TOP = 4570, COG = 4588, WALL_MID = 4543, WALL_RIGHT = 4545,
           CAVE_LADDER = 4485 };
    if (qdone(Q)) return 1;
    if (!qdone(OSRS_QUEST_MINIQUEST_BARCRAWL)) DV_TRY(q_barcrawl());
    DV_TRY(prepare(40, "shark", 0) && train(OSRS_SKILL_AGILITY, 35) && train(OSRS_SKILL_MAGIC, 59));
    DV_TRY(bank_for_magic(NULL));
    static const char* const kit[] = {"shark", "woodplank", "nails", "hammer", "swamp_tar", "tinderbox", "molten_glass", "bronze_sword", "bronze_arrow"};
    static const uint32_t kit_n[] = {12, 2, 8, 1, 1, 1, 1, 1, 1};
    for (int k = 0; k < 9; k++) DV_TRY(get(O(kit[k]), kit_n[k]));
    int spell[4];
    for (int e = 0; e < 4; e++) {
        DV_TRY(dt_spell(e, 40, AG->p.base[OSRS_SKILL_MAGIC]));
        spell[e] = sk_spell;
    }
    uint16_t plank = O("woodplank"), key = O("horror_key");
    STEP("HD: Larrissa", q_npc(spawn_near(LARRISSA, 2508, 3635, 0), 1, OSRS_OBJ_NONE,
                               QSEQ("With what?", "But how can I help?", "Okay, I'll help!", "I'll see what I can do")) && qvar(Q) == 1);
    STEP("HD: the bridge's east half", USE_LOC(plank, loc_near(BRIDGE_R, 2598, 3608, 0)) && held(plank) == 1);
    STEP("HD: the bridge's west half", USE_LOC(plank, loc_near(BRIDGE_L, 2596, 3608, 0)) && !held(plank));
    STEP("HD: Gunnjorn's key", q_npc(spawn_near(GUNNJORN, 2540, 3548, 0), 1, OSRS_OBJ_NONE, QSEQ()) && held(key));
    WorldLoc door = loc_near(DOORWAY, 2509, 3636, 0);
    STEP("HD: the door unlocked", LOC_OP(door, 1) && !held(key));
    STEP("HD: into the lighthouse", LOC_OP(door, 1) && qvar(Q) == 2 && AG->p.y > 4000);
    WorldLoc cog = loc_near(COG, 2445, 4602, 2);
    STEP("HD: the torch tarred", USE_LOC(O("swamp_tar"), cog) && !held(O("swamp_tar")));
    STEP("HD: the lens repaired", USE_LOC(O("molten_glass"), cog) && !held(O("molten_glass")));
    STEP("HD: the torch lit", USE_LOC(O("tinderbox"), cog) && qvar(Q) == 4 && AG->p.y < 4000);
    STEP("HD: back down the lighthouse", LOC_OP(loc_near(STAIRS_TOP, 2506, 3641, 2), 1) && AG->p.y > 4000);
    STEP("HD: the basement", LOC_OP(loc_near(LADDER_TOP, 2445, 4604, 0), 1) && AG->p.y > 4610);
    WorldLoc wall = loc_near(WALL_MID, 2514, 4627, 0);
    static const char* const slots[] = {"firerune", "waterrune", "earthrune", "airrune", "bronze_sword", "bronze_arrow"};
    for (int k = 0; k < 6; k++) {
        uint32_t n = held(O(slots[k]));
        STEP("HD: a wall slot filled", USE_LOC(O(slots[k]), wall, "Yes") && held(O(slots[k])) == n - 1);
    }
    STEP("HD: through the strange wall", LOC_OP(loc_near(WALL_RIGHT, 2516, 4627, 0), 1) && AG->p.y >= 4627);
    STEP("HD: down to Jossik", LOC_OP(loc_near(CAVE_LADDER, 2515, 4630, 0), 1) && AG->p.y >= 4632);
    STEP("HD: Jossik", q_npc(spawn_near(JOSSIK, 2518, 4633, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    uint32_t young = WORLD_NONE32, mother = WORLD_NONE32;
    for (int t = 0; t < 10 && (young = owned_npc(YOUNG)) == WORLD_NONE32; t++) tick();
    sk_spell = spell[SKILL_ELEMENT_FIRE];
    STEP_WAIT("HD: the young Dagannoth", young != WORLD_NONE32 && dt_cast_kill(young), qvar(Q) == 5);
    converse(OPTS());
    for (int t = 0; t < 10 && (mother = owned_npc(MOTHER)) == WORLD_NONE32; t++) tick();
    STEP_WAIT("HD: the Dagannoth mother", mother != WORLD_NONE32 && hd_mother_kill(mother, spell), qdone(Q));
    converse(OPTS());
    return expect(qdone(Q) && held(O("horror_casket")), "Horror from the Deep not done");
}

static int dt_quest_obj(uint16_t o) { return o == COINS || !strncmp(osrs_obj_gameval_name(o), "fd_", 3); }

/** Banks everything held but coins and the quest's own objs (the diamonds, the pot, the keys): the last leg's kit. */
static int dt_bank(void) {
    DV_TRY(bank_all_but(dt_quest_obj));
    close_modal();
    return 1;
}

/** Sharks bought on the GE to fill the pack but three slots (the leg's diamond or key, a waterskin, a Shantay pass). */
static int dt_food(void) {
    uint16_t shark = obj_named("shark");
    return ge_get(shark, held(shark) + (uint32_t)osrs_obj_inv_free_slots(&AG->inv) - 3);
}

static uint32_t dt_owned(uint16_t npc) {
    uint32_t i = WORLD_NONE32;
    for (int t = 0; t < 20 && (i = owned_npc(npc)) == WORLD_NONE32; t++) tick();
    if (i == WORLD_NONE32) {
        char buf[160] = "";
        for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
            if (W->owned_by[k] == (uint32_t)AI) snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), " %u", W->owned[k].npc);
        dv_fail("no owned npc %u in 20 ticks (owned:%s)", npc, buf);
    }
    return i;
}

/** Eats sharks while 10 Hitpoints short and drinks super restores while a dose's Prayer is missing: topped up before a boss. */
static void dt_top_up(void) {
    uint16_t shark = obj_named("shark");
    while (AG->p.current[OSRS_SKILL_HITPOINTS] + 10 < AG->p.base[OSRS_SKILL_HITPOINTS] && held(shark)) {
        int s = inv_slot(shark);
        UNTIL(mask()[WMASK_EAT + 1 + s], 10);
        act[WHEAD_EAT] = 1 + s;
        tick();
    }
    while (AG->p.current[OSRS_SKILL_PRAYER] + 8 + AG->p.base[OSRS_SKILL_PRAYER] / 4 <= AG->p.base[OSRS_SKILL_PRAYER] && drink("2restore")) tick();
}

/** Kamil's leg from the bank to his death: the kit (the diamonds banked, so a death loses none), the troll child's cake unless *sweet, the
    ice gate, ice trolls until *trolls is 5 (the quest counts them across deaths), the troll cave, Hitpoints and Prayer topped up, Kamil
    killed with fire spells. 0 on a death. */
static int dt_kamil_leg(int* sweet, uint32_t* trolls) {
    uint16_t climbing = obj_named("death_climbingboots");
    uint32_t deaths = W->tally[AI].deaths;
    dv_prayer = -1;
    DV_TRY(bank_except(NULL) && best_scimitar() && (wearing(climbing) || (get(climbing, 1) && wear(climbing))) &&
           (*sweet || get(obj_named("cake"), 1)) && get(obj_named("death_spikedboots"), 1) &&
           dt_spell(SKILL_ELEMENT_FIRE, 80, AG->p.base[OSRS_SKILL_MAGIC] - 20) && get(obj_named("4dose2restore"), 7) && dt_food());
    if (!*sweet) {
        uint32_t child = spawn_near(DT_TROLL_CHILD, 2836, 3740, 0);
        STEP("DT: cake for the troll child", USE_NPC(obj_named("cake"), child) && NPC_OP(child, 1, "Yes"));
        *sweet = 1;
    }
    WorldLoc icegate = loc_near(5043, 2838, 3739, 0);
    for (int k = 0; k < 3 && (AG->p.x < 2839 || AG->p.y < 3700); k++) LOC_OP(icegate, 1);
    STEP("DT: through the ice gate", AG->p.x >= 2839 && AG->p.y >= 3700);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    for (uint32_t n = 0; *trolls < 5 && n < 30; n++) {
        uint32_t t = attacker(), kills = W->tally[AI].kills;
        if (t == WORLD_NONE32) t = pick_prey(1, 255, sk_named);
        if (t == WORLD_NONE32) return dv_fail("no ice troll");
        fight(t, 1500);
        if (W->tally[AI].deaths != deaths) return 0;
        *trolls += W->tally[AI].kills - kills;
        dv_why[0] = 0;
    }
    STEP("DT: the troll cave", LOC_OP(loc_near(6440, 2868, 3718, 0), 1));
    dt_top_up();
    STEP("DT: Kamil's ice", go(2865, 3758, 0, 2));
    uint32_t kamil = dt_owned(DT_KAMIL);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    STEP("DT: Kamil killed with fire spells", kamil != WORLD_NONE32 && dt_cast_kill(kamil));
    return 1;
}

static int q_desert_treasure(void) {
    const int Q = OSRS_QUEST_DESERTTREASURE;
    if (qdone(Q)) return 1;
    DV_TRY(pip_warned() && q_waterfall() && q_troll_stronghold() && q_temple_of_ikov() && q_dig_site() && q_tourist_trap());
    DV_TRY(go(3222, 3218, 0, 3) && train(OSRS_SKILL_FIREMAKING, 50));
    DV_TRY(dt_prayer(43));
    DV_TRY(train(OSRS_SKILL_THIEVING, 53) && train(OSRS_SKILL_AGILITY, 40) && train(OSRS_SKILL_SLAYER, 10) && train(OSRS_SKILL_MAGIC, 59));
    DV_TRY(bank_except(NULL));
    DV_TRY(gear_up() && get(O("shark"), 8));
    retaliate(0);
    uint32_t asg = spawn_near(DT_ASGARNIA, 3178, 3043, 0), terry = spawn_near(DT_TERRY, 3355, 3333, 0), eblis = spawn_near(DT_EBLIS_VILLAGE, 3185, 2983, 0);
    STEP("DT: the archaeologist's etchings", NPC_OP(asg, 1, "Do you have any quests?", "Yes.") && qvar(Q) == 1);
    STEP("DT: Terry's translation", NPC_OP(terry, 1) && NPC_OP(terry, 1) && qvar(Q) == 3);
    STEP("DT: partners", NPC_OP(asg, 1, "Don't read book") && NPC_OP(asg, 1, "Help him") && qvar(Q) == 5);
    uint32_t bar = spawn_near(DT_BARTENDER, 3159, 2981, 0);
    STEP("DT: a beer for the bartender", earn(800) && NPC_OP(bar, 1, "Buy a drink", "Buy a beer") && qvar(Q) == 6);
    STEP("DT: the four diamonds", NPC_OP(bar, 1, "I heard about four diamonds...") &&
                                      NPC_OP(eblis, 1, "Tell me of The four diamonds of Azzanadra", "Yes", "Yes, I will go get those for you.") && qvar(Q) == 8);
    DV_TRY(bank_except(NULL));
    DV_TRY(get(obj_named("magic_logs"), 12) && get(obj_named("steel_bar"), 6) && get(obj_named("ashes"), 1) && get(obj_named("charcoal"), 1) &&
           get(obj_named("bloodrune"), 1) && get(obj_named("bones"), 1));
    STEP("DT: Eblis' ingredients, the logs and bars", NPC_OP(eblis, 1) && USE_NPC(obj_named("bones"), eblis));
    DV_TRY(get(obj_named("molten_glass"), 6));
    STEP("DT: Eblis' ingredients, the glass", NPC_OP(eblis, 1) && qvar(Q) == 10);
    uint32_t mirrors = spawn_near(DT_EBLIS_MIRRORS, 3213, 2956, 0);
    STEP("DT: the mirrors", NPC_OP(mirrors, 1) && qvar(Q) == 11);

    uint16_t shark = obj_named("shark"), tinder = obj_named("tinderbox");
    DV_TRY(dt_bank() && get(tinder, 1) && get(obj_named("slayer_facemask"), 1) && wear(obj_named("slayer_facemask")));
    DV_TRY(dt_spell(SKILL_ELEMENT_WATER, 120, AG->p.base[OSRS_SKILL_MAGIC]) && get(obj_named("water_skin4"), 2) &&
           get(obj_named("4doseprayerrestore"), 6) && get(obj_named("4dosestamina"), 2) && dt_food());
    static const int torch[4][3] = {{6405, 3323, 9398}, {6407, 3321, 9355}, {6411, 3207, 9395}, {6409, 3204, 9350}};
    for (int round = 0; round < 3 && !held(obj_named("fd_firekey")); round++) {
        DV_TRY(go(torch[0][1], torch[0][2], 0, 3));
        dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
        if (!osrs_obj_inv_free_slots(&AG->inv)) DV_TRY(drop(shark));
        while (AG->p.run_energy < OSRS_RUN_ENERGY_FULL * 6 / 10 && drink("stamina")) ticks(2);
        dv_why[0] = 0;
        for (int k = 0; k < 4; k++)
            STEP("DT: a smoke dungeon torch lit", USE_LOC(tinder, loc_near((uint32_t)torch[k][0], torch[k][1], torch[k][2], 0)));
        LOC_OP(loc_near(6420, 3248, 9364, 0), 1);
    }
    STEP("DT: the fire key", held(obj_named("fd_firekey")));
    STEP("DT: Fareed's gate", LOC_OP(loc_near(6451, 3305, 9375, 0), 1));
    uint32_t fareed = dt_owned(DT_FAREED);
    STEP("DT: Fareed killed with water spells", fareed != WORLD_NONE32 && dt_cast_kill(fareed));
    STEP("DT: the smoke diamond", take(obj_named("fd_diamond_fire"), 40));
    dv_prayer = -1;
    DV_TRY(bank_except(NULL));

    uint16_t lockpick = obj_named("lockpick"), cross = obj_named("fd_sword_cross"), ring = obj_named("fd_ring_visibility");
    uint32_t rasolo = spawn_near(DT_RASOLO, 2535, 3432, 0);
    STEP("DT: Rasolo's deal", NPC_OP(rasolo, 1, "Ask about the Diamonds of Azzanadra", "Yes"));
    DV_TRY(get(obj_named("water_skin4"), 2) && get(lockpick, 10) && get(shark, 1) && get(shark, 2) && get(shark, 3) && get(shark, 4));
    WorldLoc chest = loc_near(6448, 3169, 2967, 0);
    for (int k = 0; k < 200 && !held(cross); k++) {
        if (!held(lockpick)) DV_TRY(get(lockpick, 10));
        USE_LOC(lockpick, chest);
    }
    STEP("DT: the gilded cross", held(cross));
    STEP("DT: the ring of visibility", NPC_OP(rasolo, 1) && held(ring) && wear(ring));
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        uint16_t o = AG->worn.obj[s];
        if (o != OSRS_OBJ_NONE && osrs_obj_equip(o)->bonus[OSRS_OBJ_BONUS_ATTACK_MAGIC] < 0) DV_TRY(unwear(o));
    }
    DV_TRY(dt_bank() && dt_spell(SKILL_ELEMENT_FIRE, 140, AG->p.base[OSRS_SKILL_MAGIC]) && get(obj_named("4doseprayerrestore"), 12) && dt_food());
    retaliate(0);
    STEP("DT: into the shadow dungeon", LOC_OP(loc_near(6560, 2547, 3421, 0), 1) && AG->p.y > 5000);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("DT: Damis' cave", go(2740, 5090, 0, 2));
    uint32_t damis = dt_owned(DT_DAMIS);
    STEP("DT: Damis killed", damis != WORLD_NONE32 && dt_cast_kill(damis));
    uint32_t damis2 = dt_owned(DT_DAMIS_TOUGHER);
    STEP("DT: Damis' second form killed", damis2 != WORLD_NONE32 && dt_cast_kill(damis2));
    STEP("DT: the shadow diamond", take(obj_named("fd_dark_diamond"), 40));
    retaliate(1);
    DV_TRY(bank_except(NULL));
    dv_prayer = -1;

    uint32_t malak = spawn_near(DT_MALAK, 3497, 3478, 0);
    STEP("DT: Malak",
         TALK_SEQ(malak, "I am looking for a special Diamond...", "Yes", "How can I kill Dessous?", "Actually, I don't need to know anything."));
    DV_TRY(get(obj_named("silver_bar"), 1));
    STEP("DT: the Draynor sewer", LOC_OP(loc_near(6434, 3118, 3244, 0), 1) && AG->p.y > 9000);
    STEP("DT: Ruantun's silver pot", NPC_OP(spawn_near(DT_RUANTUN, 3112, 9690, 0), 1) && held(obj_named("fd_silver_pot")));
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (world_armed_obj(AG->worn.obj[s])) DV_TRY(unwear(AG->worn.obj[s]));
    DV_TRY(dt_bank());
    STEP_WAIT("DT: the Entrana ferry", NPC_OP(spawn_near(1165, 3047, 3235, 0), trigger_op(OSRS_QT_OPNPC, 1165, 1)), AG->p.x < 2900);
    STEP("DT: the pot blessed on Entrana", USE_NPC(obj_named("fd_silver_pot"), spawn_near(DT_HIGH_PRIEST, 2851, 3349, 0)) &&
                                               held(obj_named("fd_silver_pot_blessed")));
    STEP("DT: Malak's blood", NPC_OP(malak, 1) && held(obj_named("fd_silver_pot_blood_blessed")));
    DV_TRY(get(obj_named("garlic"), 1) && get(obj_named("pestle_and_mortar"), 1) && get(obj_named("spicespot"), 1));
    STEP("DT: the pot finished", combine(obj_named("pestle_and_mortar"), obj_named("garlic")) &&
                                     combine(obj_named("fd_crushed_garlic"), obj_named("fd_silver_pot_blood_blessed")) &&
                                     combine(obj_named("spicespot"), obj_named("fd_silver_pot_blood_garlic_blessed")));
    DV_TRY(dt_bank() && armour_up() && dt_spell(SKILL_ELEMENT_FIRE, 80, AG->p.base[OSRS_SKILL_MAGIC]) && get(obj_named("4doseprayerrestore"), 4) &&
           dt_food());
    DV_TRY(go(3568, 3401, 0, 3));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    STEP("DT: Dessous raised", USE_LOC(obj_named("fd_silver_pot_blood_garlic_spiced_blessed"), loc_near(6437, 3568, 3401, 0)));
    uint32_t dessous = dt_owned(DT_DESSOUS);
    STEP("DT: Dessous killed", dessous != WORLD_NONE32 && dt_cast_kill(dessous));
    dv_prayer = -1;
    STEP("DT: the blood diamond", NPC_OP(malak, 1) && held(obj_named("fd_blood_diamond")));

    keep("cake");
    sk_kill_name = "Ice troll";
    int sweet = 0;
    uint32_t trolls = 0;
    for (int life = 0;; life++) {
        uint32_t deaths = W->tally[AI].deaths;
        if (dt_kamil_leg(&sweet, &trolls)) break;
        if (W->tally[AI].deaths == deaths || life == 2) return 0;
        dv_note("died on Kamil's leg (%s): the leg again", dv_why), dv_why[0] = 0;
        UNTIL(AG->c.life == WORLD_LIFE_ALIVE && AG->delay_state == WORLD_DELAY_NONE, 50);
    }
    dv_prayer = -1;
    STEP("DT: the ice ledge", wear(obj_named("death_spikedboots")) && LOC_OP(loc_near(6455, 2837, 3804, 0), 1) && AG->plane == 1);
    STEP("DT: the upper ice gate", LOC_OP(loc_near(6461, 2853, 3808, 1), 1) && AG->plane == 2);
    STEP("DT: the troll parents freed", NPC_OP(spawn_near(DT_ICE_DAD, 2825, 3807, 2), 2) && NPC_OP(spawn_near(DT_ICE_MUM, 2825, 3811, 2), 2) &&
                                            held(obj_named("fd_icediamond")));

    DV_TRY(dt_bank() && get(obj_named("fd_blood_diamond"), 1) && get(obj_named("fd_diamond_fire"), 1) && get(obj_named("fd_dark_diamond"), 1) &&
           get(obj_named("water_skin4"), 2) && get(obj_named("4doseprayerrestore"), 6) && dt_food());
    STEP("DT: Eblis at the mirrors", NPC_OP(mirrors, 1));
    STEP("DT: the obelisks", USE_LOC(obj_named("fd_blood_diamond"), loc_near(6482, 3220, 2909, 0)) &&
                                 USE_LOC(obj_named("fd_diamond_fire"), loc_near(6485, 3244, 2909, 0)) &&
                                 USE_LOC(obj_named("fd_icediamond"), loc_near(6488, 3244, 2885, 0)) &&
                                 USE_LOC(obj_named("fd_dark_diamond"), loc_near(6491, 3220, 2885, 0)) && qvar(Q) == 13);
    STEP("DT: into the pyramid", LOC_OP(loc_near(6545, 3233, 2899, 0), 1) && AG->p.y <= 2898);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    for (int k = 0; k < 24 && !qdone(Q); k++)
        if (!NPC_OP(spawn_near(DT_AZZANADRA, 3233, 9316, 0), 1)) dv_note("Azzanadra not reached (%s): again", dv_why), dv_why[0] = 0, nv_n_banned = 0;
    dv_prayer = -1;
    return qdone(Q) ? 1 : dv_fail("Desert Treasure I not done (progress %d)", qvar(Q));
}

/* ---- teleports ---- */

/** A ring of dueling bought on the GE, rubbed: the first destination of its menu. */
static int goal_jewel_teleport(void) {
    uint16_t ring = obj_named("ring_of_dueling_8");
    DV_TRY(get(ring, 1));
    wait_idle(20);
    int x0 = AG->p.x, y0 = AG->p.y;
    STEP("rub", inv_op(ring, WORLD_JEWEL_FAMILIES[wso_jewel(ring)->family].op));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 5);
    for (int k = 0; k < WOBS_WIN && !act[WHEAD_IFACE]; k++)
        if (mask()[WMASK_IFACE + WIF_WIN + k]) act[WHEAD_IFACE] = WIF_WIN + k;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, x0, y0) > 30, 20);
    return cheb(AG->p.x, AG->p.y, x0, y0) > 30 && held(obj_named("ring_of_dueling_7")) ? 1 : dv_fail("the ring did not teleport (at %d,%d)", AG->p.x, AG->p.y);
}

/** Crafting 13 and Magic 27, a jade ring made at a furnace (silver bar, jade, ring mould), Lvl-2 Enchant cast on it (the standard book
    spell whose recipe on it makes the ring of returning), the ring of returning(5) rubbed in Falador: the respawn point, ring of
    returning(4) left (wiki Ring of returning). */
static int goal_returning_crafted(void) {
    uint16_t jade_ring = O("jade_ring"), ret = O("ring_of_returning_5");
    DV_TRY(train(OSRS_SKILL_CRAFTING, 13) && train(OSRS_SKILL_MAGIC, 27));
    DV_TRY(get(O("ring_mould"), 1) && get(O("silver_bar"), 1) && get(O("jade"), 1));
    WorldLoc furnace = sk_facility(SKILL_FACILITY_FURNACE, 0);
    if (furnace.src == WORLD_NONE32) return dv_fail("no furnace");
    DV_TRY(sk_make_at(furnace, O("silver_bar"), jade_ring));
    if (!held(jade_ring)) return dv_fail("no jade ring made");
    DV_TRY(get(O("cosmicrune"), 1) && get(O("airrune"), 3));
    wait_idle(20);
    int k = 0;
    for (int b = 0; b < WOBS_SPELLS && !k; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][b];
        int recipe = r == SKILL_NONE16 ? -1 : wso_recipe_row(W, AI, r, jade_ring);
        if (recipe >= 0 && sk_row_out(&SKILL_ROWS[recipe]) == ret) k = b + 1;
    }
    if (!k || !mask()[WMASK_SPELL + k]) return dv_fail("no castable spell takes the jade ring (class %d)", k);
    act[WHEAD_SPELL] = k;
    tick();
    act[WHEAD_INV] = WACT_INV_USE + inv_slot(jade_ring);
    tick();
    UNTIL(held(ret), 10);
    if (!held(ret)) return dv_fail("Lvl-2 Enchant left no ring of returning (message %u)", AG->message);
    DV_TRY(go(2965, 3380, 0, 3));
    wait_idle(20);
    STEP("rub", inv_op(ret, WORLD_JEWEL_FAMILIES[wso_jewel(ret)->family].op));
    UNTIL(cheb(AG->p.x, AG->p.y, 3221, 3219) <= 2, 20);
    return cheb(AG->p.x, AG->p.y, 3221, 3219) <= 2 && held(O("ring_of_returning_4")) ? 1 : dv_fail("the ring left the agent at %d,%d", AG->p.x, AG->p.y);
}

/** Magic 25, the runes bought, Varrock Teleport cast from Lumbridge. */
static int goal_varrock_teleport(void) {
    DV_TRY(train(OSRS_SKILL_MAGIC, 25));
    DV_TRY(get(obj_named("lawrune"), 1) && get(obj_named("airrune"), 3) && get(obj_named("firerune"), 1));
    DV_TRY(go(3222, 3218, 0, 3));
    wait_idle(20);
    int k = book_class(SKILL_SPELL_TELEPORT, 25);
    if (!k || !mask()[WMASK_SPELL + k]) return dv_fail("Varrock Teleport class %d masked", k);
    act[WHEAD_SPELL] = k;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, 3212, 3424) <= 8, 20);
    return cheb(AG->p.x, AG->p.y, 3212, 3424) <= 8 ? 1 : dv_fail("Varrock Teleport landed at %d,%d", AG->p.x, AG->p.y);
}

/** Ancient-book SPELL class index of the lowest-level spell of type (combat with an element when combat), its runes for n casts held. */
static int anc_spell(int type, int n) {
    int best = -1;
    for (int b = 0; b < WOBS_SPELLS; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_ANCIENT][b];
        if (r == SKILL_NONE16 || SKILL_SPELL[SKILL_ROWS[r].aux].type != type) continue;
        if (best < 0 || SKILL_ROWS[r].level < SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][best]].level) best = b;
    }
    if (best < 0) return dv_fail("no ancient spell of type %d", type);
    const SkillRow* r = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][best]];
    DV_TRY(train(OSRS_SKILL_MAGIC, r->level));
    for (int k = 0; k < r->in_count; k++) DV_TRY(get(SKILL_IO[r->io_first + k].obj, SKILL_IO[r->io_first + k].qty_min * (uint32_t)n));
    dv_note("ancient spell %d (level %d)", best, r->level);
    return best + 1;
}

/** Desert Treasure I, then the cheapest Ancient Magicks combat spell cast until a cow dies, then the lowest Ancient teleport cast. */
static int goal_ancients(void) {
    DV_TRY(q_desert_treasure());
    int k = anc_spell(SKILL_SPELL_COMBAT, 20);
    if (!k) return 0;
    sk_spell = k - 1;
    uint32_t cow = pick_prey(1, 5, is_cow);
    if (cow == WORLD_NONE32 || !sk_cast_kill(cow)) return dv_fail("no cow killed with the ancient spell");
    k = anc_spell(SKILL_SPELL_TELEPORT, 1);
    if (!k) return 0;
    wait_idle(20);
    if (!mask()[WMASK_SPELL + k]) return dv_fail("ancient teleport class %d masked", k);
    int x0 = AG->p.x, y0 = AG->p.y;
    act[WHEAD_SPELL] = k;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, x0, y0) > 30, 20);
    return cheb(AG->p.x, AG->p.y, x0, y0) > 30 ? 1 : dv_fail("the ancient teleport left the agent at %d,%d", AG->p.x, AG->p.y);
}

static OSRS_THREAD_LOCAL uint16_t cw_spear;
static OSRS_THREAD_LOCAL uint32_t cw_xp;

/** The wielded warspear left its undamaged obj (combat spent a point of it) after an attack landed. */
static int cw_spent(void) {
    return AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != cw_spear && AG->p.xp_tenths[OSRS_SKILL_ATTACK] > cw_xp;
}

static int cw_fight(void) {
    DV_TRY(wear(cw_spear));
    DV_TRY(stance(0) || stance(1));
    cw_xp = AG->p.xp_tenths[OSRS_SKILL_ATTACK];
    sk_goal_skill = OSRS_SKILL_ATTACK, sk_goal_level = 1000;
    return sk_hunt_prey(cw_spent, NULL, OSRS_OBJ_NONE);
}

/** Barrows (wiki Barrows equipment): Guthan's warspear bought undamaged on the GE at Attack 70, wielded until combat spends a point of
    its 1,000, recharged by Bob's Repair, wielded again until combat spends one more. */
static int goal_charged_weapon(void) {
    cw_spear = O("barrows_guthan_weapon");
    DV_TRY(train(OSRS_SKILL_ATTACK, 70) && train(OSRS_SKILL_THIEVING, 45));
    DV_TRY(get(cw_spear, 1));
    DV_TRY(cw_fight());
    uint16_t spent = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    dv_note("%s at %u points", osrs_obj_gameval_name(spent), AG->worn.vars[OSRS_WEARPOS_RIGHT_HAND]);
    DV_TRY(unwear(spent) && earn(1000));
    DV_TRY(NPC_OP(spawn_near(WORLD_REPAIR_NPC, 3230, 3203, 0), WORLD_REPAIR_OP));
    if (!held(cw_spear)) return dv_fail("Bob's Repair left %s", osrs_obj_gameval_name(spent));
    return cw_fight();
}

/** The Kalphite Lair: melee 20 and 5 trout against the Shantay guards that hunt low levels (the rest banked), a rope and a Shantay pass, the
    travel graph through the Shantay gate, the rope used on the tunnel entrance (tied, spent; a death that took it buys another), Climb-down. */
static int goal_kalphite_lair(void) {
    uint16_t rope = obj_named("rope");
    WorldLoc entrance = loc_near(3827, 3227, 3108, 0);
    DV_TRY(melee_ready(20, 0));
    for (int tries = 0; tries < 3 && AG->plane != 2; tries++) {
        DV_TRY(bank_except(NULL) && food(5) && get(rope, 1) && get(obj_named("shantay_pass"), 1));
        close_modal();
        if (!USE_LOC(rope, entrance) || held(rope)) continue;
        DV_TRY(LOC_OP(entrance, 1));
        UNTIL(AG->plane == 2, 10);
    }
    return AG->plane == 2 && cheb(AG->p.x, AG->p.y, 3483, 9510) <= 2 ? 1 : dv_fail("Climb-down left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

/** Haunted Mine from a fresh account: Priest in Peril, Crafting 35, Agility 15, combat prep, Zealot dialogue and pickpocketed key,
    obstacle cart and tunnel traversal across all six levels, glowing fungus transported via points settings levers (A, B, E, I) and mine
    carts, water valve unlocked with Zealot's key and lift ridden down before the mischievous ghost shuts it off, Treus Dayth defeated,
    Crystal-mine key retrieved, Crystal outcrop cut for a Salve shard, Salve amulet strung and worn, and post-quest crystal shortcut used. */
static int goal_haunted_mine(void) {
    enum {
        Q = OSRS_QUEST_HAUNTEDMINE,
        ZEALOT = 3611, TREUS = 3616, BOSS_KEY = 3619,
        CART_OBS = 4918, TUNNEL_MAIN = 4913, TUNNEL_W1 = 4914, TUNNEL_W2 = 4915,
        EXIT_W1 = 4921, EXIT_W2 = 15830,
        L1_DOWN = 4965, L2_UP = 4966, L2_DOWN = 4969, L3_UP = 4970, L3_DOWN = 4967, L4_UP = 4968,
        FUNGUS = 4932, PUZZLE_CART = 4974, POINTS = 4949,
        LEVER_B = 4950, LEVER_A = 4951, LEVER_E = 4954, LEVER_I = 4955,
        VALVE = 4924, LIFT_BACK = 4940, DARK_STAIRS = 4971, LIT_STAIRS_UP = 4973,
        BOSS_DOOR = 4962, DOOR_L = 4963, CRYSTAL = 4926, SHORTCUT_OUT = 29333,
    };
    if (qdone(Q)) return 1;
    DV_TRY(pip_warned());
    DV_TRY(train(OSRS_SKILL_CRAFTING, 35) && train(OSRS_SKILL_AGILITY, 15));
    DV_TRY(prepare(60, NULL, 0) && armour_up() && best_scimitar() && bank_except(NULL) && get(O("shark"), 20));
    DV_TRY(get(O("chisel"), 1) && get(O("ball_of_wool"), 1));
    STEP("HM: Zealot start",
         QTALK(ZEALOT, "I follow the path of Saradomin.", "I come seeking challenges and quests.", "Yes.",
               "Is there any other way into the mines?", "Where is the second entrance to the mines?") &&
             qvar(Q) == 1);
    STEP("HM: Zealot's key", q_npc(spawn_near(ZEALOT, 3444, 3258, 0), 3, OSRS_OBJ_NONE, QSEQ()) && held(O("hauntedmine_lift_key")));
    STEP("HM: climb obstacle cart", QLOC(CART_OBS, 3445, 3236, 0, 1) && AG->p.x == 3444);
    STEP("HM: enter main tunnel", QLOC(TUNNEL_MAIN, 3440, 3232, 0, 1) && qvar(Q) == 2 && AG->p.y > 9000);
    STEP("HM: exit west tunnel 1", QLOC(EXIT_W1, 3404, 9631, 0, 1) && AG->p.y < 4000);
    STEP("HM: enter south tunnel 2", QLOC(TUNNEL_W2, 3429, 3225, 0, 1) && AG->p.y > 9000);
    STEP("HM: down to L2 south", QLOC(L1_DOWN, 3422, 9625, 0, 1) && AG->p.x < 2900);
    STEP("HM: down to L3 south", QLOC(L2_DOWN, 2798, 4567, 0, 1) && AG->p.y < 4550);
    STEP("HM: down to L4 south", QLOC(L3_DOWN, 2725, 4486, 0, 1) && qvar(Q) == 3 && AG->p.x > 2750);
    STEP("HM: pick glowing fungus", QLOC(FUNGUS, 2793, 4494, 0, 1) && held(O("glowing_fungus")));
    STEP("HM: place fungus in south cart", QUSE_LOC(O("glowing_fungus"), PUZZLE_CART, 2778, 4506, 0) && !held(O("glowing_fungus")));
    STEP("HM: pull lever A", QLOC(LEVER_A, 2784, 4517, 0, 1));
    STEP("HM: pull lever B", QLOC(LEVER_B, 2785, 4517, 0, 1));
    STEP("HM: pull lever E", QLOC(LEVER_E, 2785, 4515, 0, 1));
    STEP("HM: pull lever I", QLOC(LEVER_I, 2768, 4533, 0, 1));
    STEP("HM: start puzzle cart", QLOC(POINTS, 2769, 4522, 0, 1, "Start the mine cart."));
    STEP("HM: back up L4->L3", QLOC(L4_UP, 2789, 4486, 0, 1) && AG->p.x < 2750);
    STEP("HM: back up L3->L2", QLOC(L3_UP, 2734, 4503, 0, 1) && AG->p.y > 4550);
    STEP("HM: back up L2->L1", QLOC(L2_UP, 2782, 4569, 0, 1) && AG->p.y > 9000);
    STEP("HM: exit south tunnel 2", QLOC(EXIT_W2, 3408, 9623, 0, 1) && AG->p.y < 4000);
    STEP("HM: enter north tunnel 1", QLOC(TUNNEL_W1, 3430, 3233, 0, 1) && AG->p.y > 9000);
    STEP("HM: down to L2 north", QLOC(L1_DOWN, 3413, 9633, 0, 1) && AG->p.x < 2900);
    STEP("HM: down to L3 north", QLOC(L2_DOWN, 2797, 4599, 0, 1) && AG->p.y < 4550);
    STEP("HM: down to L4 NW", QLOC(L3_DOWN, 2710, 4540, 0, 1) && AG->p.x > 2750);
    STEP("HM: retrieve glowing fungus", QLOC(PUZZLE_CART, 2774, 4537, 0, 1, "Take it.") && held(O("glowing_fungus")));
    STEP("HM: up from L4 NW", QLOC(L4_UP, 2774, 4540, 0, 1) && AG->p.x < 2750);
    STEP("HM: down to L4 NE", QLOC(L3_DOWN, 2732, 4529, 0, 1) && AG->p.x > 2750);
    STEP("HM: reach valve", go(2807, 4496, 0, 1));
    UNTIL(AG->p.run_energy >= 6000, 600);
    STEP("HM: unlock water valve", QUSE_LOC(O("hauntedmine_lift_key"), VALVE, 2808, 4496, 0));
    STEP("HM: run to lift and descend to L5",
         go(2807, 4493, 0, 0) && QLOC(LIFT_BACK, 2808, 4493, 0, 1) && qvar(Q) == 4 && AG->p.x == 2725 && AG->p.y == 4452);
    STEP("HM: down east stairs to lit L6", QLOC(DARK_STAIRS, 2746, 4436, 0, 1) && qvar(Q) == 6 && AG->p.x == 2811 && AG->p.y == 4454);
    STEP("HM: enter Treus room", go(2799, 4453, 0, 0) && QLOC(BOSS_DOOR, 2799, 4453, 0, 1) && AG->p.x <= 2798);
    STEP("HM: spawn Treus Dayth", go(2788, 4454, 0, 0) && q_npc(spawn_near(BOSS_KEY, 2788, 4455, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 7);
    STEP("HM: defeat Treus Dayth", kill_owned(TREUS) && qvar(Q) == 8);
    STEP("HM: take Crystal-mine key", go(2788, 4454, 0, 0) && q_npc(spawn_near(BOSS_KEY, 2788, 4455, 0), 1, OSRS_OBJ_NONE, QSEQ()) && held(O("hauntedmine_reward_key")));
    STEP("HM: leave Treus room", go(2798, 4453, 0, 0) && QLOC(BOSS_DOOR, 2799, 4453, 0, 1) && AG->p.x >= 2799);
    STEP("HM: up east stairs to L5", QLOC(LIT_STAIRS_UP, 2812, 4452, 0, 1) && AG->p.x == 2750);
    STEP("HM: down west stairs to lit L6", QLOC(DARK_STAIRS, 2692, 4436, 0, 1) && AG->p.x == 2758 && AG->p.y == 4454);
    STEP("HM: unlock crystal door", go(2773, 4450, 0, 0) && QLOC(DOOR_L, 2773, 4450, 0, 1) && AG->p.y == 4449);
    STEP("HM: cut Salve shard", QLOC(CRYSTAL, 2787, 4428, 0, 1) && held(O("crystalshard_necklace_unstrung")) && qdone(Q));
    STEP("HM: string Salve amulet",
         sk_use_make(O("ball_of_wool"), O("crystalshard_necklace_unstrung"), O("crystalshard_necklace")) && held(O("crystalshard_necklace")));
    STEP("HM: wear Salve amulet", wear(O("crystalshard_necklace")));
    STEP("HM: post-quest crystal shortcut", QLOC(SHORTCUT_OUT, 2801, 4429, 0, 1) && AG->p.x == 3435 && AG->p.y == 9635);
    return expect(qdone(Q) && AG->worn.obj[OSRS_WEARPOS_FRONT] == O("crystalshard_necklace"), "Haunted Mine not finished with Salve amulet worn");
}

/** Retries a Tarn's Lair wall spear trap Search until the agent crosses to target_x on plane 1. */
static int lt_cross_wall_x(uint32_t cache, int lx, int ly, int target_x) {
    for (int k = 0; k < 20 && AG->p.x < target_x; k++) {
        upkeep();
        DV_TRY(QLOC(cache, lx, ly, 1, 5));
        tick();
    }
    return AG->p.x >= target_x ? 1 : dv_fail("wall trap %u at %d,%d did not cross to x>=%d (at %d,%d)", cache, lx, ly, target_x, AG->p.x, AG->p.y);
}

/** Lair of Tarn Razorlor miniquest from a fresh account: Haunted Mine (Salve amulet worn), Slayer 40, Prayer 43, Thieving 50,
    food + prayer potions, enter Tarn's Lair through Haunted Mine, navigate the multi-floor maze (disarming both log traps, jumping
    pillars, crossing wall spear traps, praying Magic past the Skeleton Mages), enter Tarn's boss chamber, defeat Mutant Tarn and
    Ghost Tarn with Protect from Melee, enter Tarn's study, take Tarn's diary (completes miniquest +5,000 Slayer XP), enchant and
    wear Salve amulet (e), and re-enter to verify post-miniquest Terror Dogs chamber access. */
static int goal_lair_of_tarn(void) {
    enum {
        Q = OSRS_QUEST_MINIQUEST_LAIROFTARNRAZORLOR,
        TARN_MUTANT = 6477,
        LOTR_ENTRANCE = 20822, DOOR_UP0 = 16132, STAIRS_L1 = 17098,
        BTN_L1 = 20634, WALL_L1 = 20590,
        P_LOG2_1 = 20540, P_LOG2_2 = 20541, P_LOG2_END = 20559,
        D_L1_TO_L0 = 20509, D_T_WEST = 20533, D_PUSH_EAST = 20535,
        P_LOG1_1 = 20542, P_LOG1_2 = 20543, P_LOG1_3 = 20544, P_LOG1_4 = 20545, P_LOG1_5 = 20546, P_LOG1_W = 20562,
        P_LOG1_GUARD = 20547, P_LOG1_N = 20548, P_LOG1_END = 20563,
        P_MAGE_1 = 20550, P_MAGE_2 = 20551, P_MAGE_3 = 20552, P_MAGE_4 = 20553, P_MAGE_5 = 20554, P_MAGE_6 = 20555, P_MAGE_END = 20566,
        BOSS_DOOR = 20539, BOSS_EXIT = 15770, TRAN_CLOSED = 15772, TRAN_OPEN = 15774, STUDY_EXIT = 16130,
    };
    if (qdone(Q)) return 1;
    DV_TRY(prepare(60, NULL, 0));
    sk_goal_skill = OSRS_SKILL_SLAYER, sk_goal_level = 40;
    DV_TRY(slayer_tasks(sk_master(WORLD_SLAYER_STANDARD, 40), 3147, 9914, 0, 70, sk_reached));
    DV_TRY(armour_up() && bank_except(NULL));
    DV_TRY(goal_haunted_mine());
    DV_TRY(dt_prayer(43) && train(OSRS_SKILL_THIEVING, 50));
    const uint16_t keep[] = {O("crystalshard_necklace"), 0};
    DV_TRY(bank_except(keep));
    DV_TRY(prepare(60, "shark", 18));
    DV_TRY(get(O("4doseprayerrestore"), 6));
    if (AG->worn.obj[OSRS_WEARPOS_FRONT] != O("crystalshard_necklace")) {
        if (!held(O("crystalshard_necklace"))) DV_TRY(bank_withdraw(O("crystalshard_necklace"), 1) && (close_modal(), 1));
        DV_TRY(wear(O("crystalshard_necklace")));
    }
    /* Recharge prayer at Lumbridge altar before heading to Morytania. */
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
    retaliate(0);
    /* Enter Abandoned Mine -> Tarn's Lair via lotr_entrance_door. */
    STEP("LT: enter Abandoned Mine", QLOC(4918, 3445, 3236, 0, 1) && QLOC(4913, 3440, 3232, 0, 1) && AG->p.y > 9000);
    STEP("LT: enter Tarn's Lair", go(3424, 9660, 0, 1) && QLOC(LOTR_ENTRANCE, 3424, 9661, 0, 1) && AG->p.x == 3166 && AG->p.y == 4547);
    /* Room 1 -> SE pillar room (Log trap 2). */
    STEP("LT: enter SE upper room", QLOC(DOOR_UP0, 3184, 4553, 0, 1) && AG->plane == 1);
    STEP("LT: disarm log trap 2", QLOC(BTN_L1, 3183, 4557, 1, 1));
    STEP("LT: cross log trap 2 pillars",
         walk_to(3184, 4558, 1, 0) && QLOC(P_LOG2_1, 3184, 4560, 1, 5) && QLOC(P_LOG2_2, 3184, 4562, 1, 5) &&
             QLOC(P_LOG2_END, 3184, 4564, 1, 5) && AG->p.y == 4564);
    /* Traverse middle maze rooms to west inverted-T doorway (3154,4597,1). */
    STEP("LT: reach west inverted-T door", go(3155, 4597, 1, 0) && QLOC(D_T_WEST, 3154, 4597, 1, 1) && AG->p.x == 3151);
    /* Log trap 1 room: jump west to button, disarm, then jump east and north across guarded pillar. */
    STEP("LT: reach log trap 1 button",
         QLOC(P_LOG1_1, 3148, 4597, 1, 5) && QLOC(P_LOG1_2, 3148, 4595, 1, 5) && QLOC(P_LOG1_3, 3146, 4595, 1, 5) &&
             QLOC(P_LOG1_4, 3144, 4595, 1, 5) && QLOC(P_LOG1_5, 3142, 4595, 1, 5) && QLOC(P_LOG1_W, 3140, 4595, 1, 5) &&
             QLOC(BTN_L1, 3138, 4595, 1, 1));
    STEP("LT: cross log trap 1 pillars",
         QLOC(P_LOG1_5, 3142, 4595, 1, 5) && QLOC(P_LOG1_4, 3144, 4595, 1, 5) && QLOC(P_LOG1_GUARD, 3144, 4597, 1, 5) &&
             QLOC(P_LOG1_N, 3144, 4599, 1, 5) && QLOC(P_LOG1_END, 3144, 4601, 1, 5) && AG->p.y == 4601 && AG->plane == 1);
    /* Cross the two plane-1 wall spear traps, walk south lane (y=4599) past push walls, enter Skeleton Mage pillar room. */
    STEP("LT: cross wall trap 1", go(3149, 4604, 1, 0) && lt_cross_wall_x(WALL_L1, 3149, 4603, 3150));
    STEP("LT: cross wall trap 2", go(3154, 4604, 1, 0) && lt_cross_wall_x(WALL_L1, 3154, 4604, 3155));
    STEP("LT: reach push-wall hall", walk_to(3160, 4600, 1, 0));
    UNTIL(AG->p.run_energy >= 2000, 300);
    UNTIL((W->tick & 7) == 1, 10);
    STEP("LT: cross west push walls", walk_to(3167, 4600, 1, 0));
    UNTIL((W->tick & 7) == 1, 10);
    STEP("LT: cross east push walls",
         walk_to(3175, 4600, 1, 0) && walk_to(3175, 4598, 1, 0) && QLOC(D_PUSH_EAST, 3176, 4598, 1, 1) && AG->p.x == 3179);
    /* Pray Protect from Magic across the Skeleton Mages zigzag pillars and climb down to Tarn's door. */
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    STEP("LT: cross mage pillars & descend",
         QLOC(P_MAGE_1, 3182, 4600, 1, 5) && QLOC(P_MAGE_2, 3184, 4600, 1, 5) && QLOC(P_MAGE_3, 3184, 4598, 1, 5) &&
             QLOC(P_MAGE_4, 3186, 4598, 1, 5) && QLOC(P_MAGE_5, 3186, 4596, 1, 5) && QLOC(P_MAGE_6, 3188, 4596, 1, 5) &&
             QLOC(P_MAGE_END, 3190, 4596, 1, 5) && QLOC(STAIRS_L1, 3193, 4598, 1, 1) && AG->plane == 0);
    /* Switch to Protect from Melee, enter Tarn's chamber, defeat Mutant Tarn + Ghost Tarn. */
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("LT: enter Tarn's boss chamber", QLOC(BOSS_DOOR, 3185, 4602, 0, 1) && AG->p.y == 4612 && qvar(Q) == 1);
    STEP("LT: defeat Mutant Tarn and Ghost Tarn", kill_owned(TARN_MUTANT) && qvar(Q) == 2);
    /* Enter Tarn's study through the unlocked northern doorway (TRAN_OPEN while active, else TRAN_CLOSED). */
    WorldLoc open_door = {0, tile_of(3186, 4627, 0), osrs_world_def_of_cache_id(W->s, TRAN_OPEN), 10 << 2 | 3};
    STEP("LT: enter Tarn's study",
         walk_to(3186, 4626, 0, 0) &&
             (loc_class(open_door, 1) ? (click(loc_class(open_door, 1)) && qafter(QSEQ())) : QLOC(TRAN_CLOSED, 3186, 4627, 0, 1)) &&
             AG->p.y == 4632);
    /* Pick up Tarn's diary from the table -> completes miniquest (+5,000 Slayer XP). */
    uint32_t slayer_before = AG->p.xp_tenths[OSRS_SKILL_SLAYER];
    STEP("LT: take Tarn's diary and complete miniquest",
         walk_to(3184, 4635, 0, 0) && take(O("lotr_diary"), 20) && qafter(QSEQ()) && qdone(Q) && AG->p.xp_tenths[OSRS_SKILL_SLAYER] >= slayer_before + 50000);
    dv_prayer = -1;
    /* Enchant Salve amulet -> Salve amulet (e) and wear it. */
    STEP("LT: unwear Salve amulet", unwear(O("crystalshard_necklace")));
    STEP("LT: enchant Salve amulet (e)",
         use_on_item(O("lotr_diary"), O("crystalshard_necklace")) && (ticks(2), held(O("lotr_crystalshard_necklace_upgrade"))));
    STEP("LT: wear Salve amulet (e)", wear(O("lotr_crystalshard_necklace_upgrade")));
    /* Exit study & boss room, verify post-miniquest Terror Dogs chamber access. */
    STEP("LT: exit to outside Tarn's door",
         QLOC(STUDY_EXIT, 3186, 4631, 0, 1) && QLOC(BOSS_EXIT, 3186, 4611, 0, 1) && AG->p.x == 3185 && AG->p.y == 4601);
    STEP("LT: enter post-quest Terror Dogs room", QLOC(BOSS_DOOR, 3185, 4602, 0, 1) && AG->p.x == 3149 && AG->p.y == 4644);
    retaliate(1);
    return expect(qdone(Q) && AG->worn.obj[OSRS_WEARPOS_FRONT] == O("lotr_crystalshard_necklace_upgrade"),
                  "Lair of Tarn Razorlor not finished with Salve amulet (e) worn");
}

/* ---- In Search of the Myreque ---- */

/** Talks to Curpile Fyod and answers whichever 3 random questions he asks about the Myreque. */
static int ism_curpile_quiz(uint32_t curpile) {
    DV_TRY(go_npc(curpile));
    wait_idle(20);
    int c = npc_class(curpile, 1);
    for (int k = 0; k < 6 && !c; k++) tick(), c = npc_class(curpile, 1);
    if (!click(c)) return dv_fail("Talk-to Curpile masked");
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 60);
    for (int t = 0; t < 400; t++) {
        uint16_t node = world_quest_dialog_node(W, (uint32_t)AI);
        if (node == OSRS_QUEST_NODE_END && AG->modal != WORLD_MODAL_DIALOG && AG->delay_state != WORLD_DELAY_ACTIVE) return 1;
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const char* title = OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[node]];
            const char* ans = "I've come to help the Myreque. I've brought weapons.";
            if (!strcmp(title, "Name the only female member of the Myreque.")) ans = "Sani Piliu.";
            else if (!strcmp(title, "Who is the youngest member of the Myreque?")) ans = "Ivan Strom.";
            else if (!strcmp(title, "Who is the leader of the Myreque in Mort Myre?")) ans = "Veliaf Hurtz.";
            else if (!strcmp(title, "Which member of the Myreque was originally a scholar?")) ans = "Polmafi Ferdygris.";
            else if (!strcmp(title, "What is the name of the boatman who helps the Myreque?")) ans = "Cyreg Paddlehorn.";
            else if (!strcmp(title, "What vampyre family rules over Morytania?")) ans = "Drakan.";
            if (!pick_option(&ans, 1)) return dv_fail("Curpile menu '%s' did not match '%s'", title, ans);
        }
        tick();
    }
    return dv_fail("Curpile dialogue never closed");
}

/** In Search of the Myreque from a fresh account: Nature Spirit, Agility 25, Prayer 43 (Protect from Melee), combat 55 + sharks,
    druid pouch filled to 6 charges via blessed silver sickle, 6 steel weapons + 6 planks + 225 steel nails + hammer + coins,
    Vanstrom Klause in Hair of the Dog, Cyreg Paddlehorn persuaded and given 3 planks, Swamp Boaty to the Hollows, rope bridge
    repaired across all 3 rungs, Curpile Fyod's 3-question quiz, wooden doors into caverns, hideout cave, Veliaf and all 5 Myreque
    members met, weapons delivered, Vanstrom ambush, level 97 Skeleton Hellhound defeated in combat, secret wall into inn basement,
    ladder to Canifis, Stranger in Hair of the Dog completes quest (+2 QP, +600 XP x5), and full post-quest Canifis trapdoor ->
    secret wall -> wooden doors -> Cross-bridge -> Swamp Boaty -> Mort'ton shortcut verified. */
static int goal_in_search_of_the_myreque(void) {
    enum {
        Q = OSRS_QUEST_INSEARCHOFTHEMYREQUE,
        VANSTROM_MULTI = 6269, CYREG = 5046, CURPILE = 8295, VELIAF = 9620,
        SANI = 8296, HAROLD = 9803, RADIGAD = 9626, POLMAFI = 9628, IVAN = 9630, HELLHOUND = 5054,
        BOAT_MORTTON = 6969, BOAT_HOLLOWS = 6970, BRIDGE_TREE = 5003, BRIDGE_RUNG = 5002,
        DOORS_IN = 5060, DOORS_OUT = 5056, CAVE = 5046, FALSE_WALL = 5052, LADDER = 5054, TRAPDOOR = 5055,
    };
    if (qdone(Q)) return 1;
    DV_TRY(train(OSRS_SKILL_AGILITY, 25));
    DV_TRY(dt_prayer(43));
    DV_TRY(prepare(45, NULL, 0));
    DV_TRY(armour_up());
    DV_TRY(q_nature_spirit());
    /* Fill druid pouch to 6 charges while still in Mort Myre with blessed silver sickle. */
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
    DV_TRY(pip_mausoleum() && to_morytania());
    for (int k = 0; k < 6; k++) STEP("ISM: bloom Mort Myre fungus", ns_bloom_pick("silver_sickle_blessed", 1));
    if (held(O("druid_pouch_empty"))) STEP("ISM: fill empty druid pouch", inv_op(O("druid_pouch_empty"), 4) && held(O("druid_pouch")) >= 3);
    STEP("ISM: top up druid pouch to 6 charges", inv_op(O("druid_pouch"), 4) && held(O("druid_pouch")) >= 5);

    const uint16_t keep[] = {O("druid_pouch"), 0};
    DV_TRY(bank_except(keep));
    DV_TRY(earn(40000));
    DV_TRY(get(O("woodplank"), 6) && get(O("nails"), 225) && get(O("hammer"), 1) && get(O("steel_warhammer"), 1) &&
           shop_buy(O("steel_longsword"), 1) && shop_buy(O("steel_sword"), 2) &&
           shop_buy(O("steel_dagger"), 1) && shop_buy(O("steel_mace"), 1));
    uint16_t ppot = O("4doseprayerrestore"), shark = O("shark");
    DV_TRY(banked(ppot) >= 2 ? bank_withdraw_n(ppot, 2) : get(ppot, 2));
    DV_TRY(banked(shark) >= 6 ? bank_withdraw_n(shark, 6) : get(shark, 6));
    close_modal();
    STEP("ISM: quest kit held",
         held(O("steel_longsword")) >= 1 && held(O("steel_sword")) >= 2 && held(O("steel_dagger")) >= 1 &&
             held(O("steel_mace")) >= 1 && held(O("steel_warhammer")) >= 1 && held(O("woodplank")) >= 6 &&
             held(O("nails")) >= 225 && held(O("hammer")) >= 1 && held(O("druid_pouch")) >= 5 && coins() >= 10);
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);

    /* Talk to Vanstrom Klause in Hair of the Dog tavern in Canifis. */
    DV_TRY(pip_mausoleum() && to_morytania());
    uint32_t vanstrom = spawn_near(VANSTROM_MULTI, 3503, 3477, 0);
    STEP("ISM: start with Vanstrom Klause",
         go(3503, 3476, 0, 1) && TALK_HERE(vanstrom, "Yes.", "I'd better be off.") && qvar(Q) == 5);

    /* Travel to Mort'ton, persuade Cyreg Paddlehorn, give 3 planks, board Swamp Boaty to the Hollows. */
    retaliate(0);
    uint32_t cyreg = spawn_near(CYREG, 3522, 3284, 0);
    for (int k = 0; k < 4 && qvar(Q) < 20; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        NPC_OP(cyreg, 1,
               "Well, I guess they'll just die without weapons.",
               "Resourceful enough to get their own steel weapons?",
               "If you don't tell me, their deaths are on your head!",
               "What kind of a man are you to say that you don't care?",
               "Here are some planks for you.");
        dv_why[0] = 0;
    }
    STEP("ISM: persuade Cyreg and give 3 planks", qvar(Q) == 20);
    /* A hit can close Cyreg's dialogue after the handoff and interrupt the fare menu next. */
    for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
    STEP("ISM: board Swamp Boaty to the Hollows",
         LOC_OP(loc_near(BOAT_MORTTON, 3523, 3284, 0), 1, "Yes. I'll pay the ten gold.") &&
             qvar(Q) == 25 && AG->p.x == 3498 && AG->p.y == 3380);
    /* Climb south bridge tree, repair all 3 rungs, climb down north tree. */
    STEP("ISM: climb south rope bridge tree",
         go(3502, 3425, 0, 1) && click(loc_class(loc_near(BRIDGE_TREE, 3502, 3426, 0), 2)) &&
             (dv_settle(), AG->p.x == 3502 && AG->p.y == 3427));
    STEP("ISM: repair bridge rung 1",
         click(loc_class(loc_near(BRIDGE_RUNG, 3502, 3428, 0), 1)) && (dv_settle(), AG->p.y == 3428));
    STEP("ISM: repair bridge rung 2",
         click(loc_class(loc_near(BRIDGE_RUNG, 3502, 3429, 0), 1)) && (dv_settle(), AG->p.y == 3429));
    STEP("ISM: repair bridge rung 3",
         click(loc_class(loc_near(BRIDGE_RUNG, 3502, 3430, 0), 1)) && (dv_settle(), AG->p.y == 3430));
    STEP("ISM: climb down north bridge tree",
         click(loc_class(loc_near(BRIDGE_TREE, 3502, 3431, 0), 2)) && (dv_settle(), AG->p.x == 3502 && AG->p.y == 3432));

    /* Pass Curpile Fyod's 3-question quiz, enter wooden doors and hideout cave. */
    uint32_t curpile = spawn_near(CURPILE, 3508, 3440, 0);
    for (int k = 0; k < 4 && qvar(Q) < 55; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        ism_curpile_quiz(curpile);
        dv_why[0] = 0;
    }
    STEP("ISM: pass Curpile Fyod's quiz", qvar(Q) == 55);
    STEP("ISM: enter wooden doors", QLOC(DOORS_IN, 3510, 3447, 0, 1) && qvar(Q) == 60 && AG->p.y > 9000);
    STEP("ISM: enter Myreque hideout cave", QLOC(CAVE, 3492, 9823, 0, 1) && AG->p.x == 3505 && AG->p.y == 9832);

    /* Meet Veliaf, introduce to all 5 Myreque members, deliver weapons and defeat Skeleton Hellhound. */
    uint32_t veliaf = spawn_near(VELIAF, 3506, 9838, 0);
    STEP("ISM: meet Veliaf Hurtz", NPC_OP(veliaf, 1) && qvar(Q) == 65);
    STEP("ISM: meet Harold Evans", NPC_OP(spawn_near(HAROLD, 3504, 9833, 0), 1, "I'll be back later."));
    STEP("ISM: meet Sani Piliu", NPC_OP(spawn_near(SANI, 3510, 9836, 0), 1, "I'll be back later."));
    STEP("ISM: meet Radigad Ponfit", NPC_OP(spawn_near(RADIGAD, 3509, 9831, 0), 1, "I'll be back later."));
    STEP("ISM: meet Polmafi Ferdygris", NPC_OP(spawn_near(POLMAFI, 3514, 9838, 0), 1, "I'll be back later."));
    STEP("ISM: meet Ivan Strom", NPC_OP(spawn_near(IVAN, 3513, 9843, 0), 1, "I'll be back later."));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("ISM: deliver weapons and survive Vanstrom ambush",
         NPC_OP(veliaf, 1, "Let's talk about the weapons.") && qvar(Q) == 80 && owned_npc(HELLHOUND) != WORLD_NONE32);
    STEP("ISM: defeat Skeleton Hellhound", kill_owned(HELLHOUND) && qvar(Q) == 85);
    dv_prayer = -1;

    /* Talk to Veliaf, exit hideout, search secret wall, climb ladder to Canifis, talk to Stranger. */
    STEP("ISM: Veliaf reveals secret wall", NPC_OP(veliaf, 1, "Okay, thanks.") && qvar(Q) == 90);
    STEP("ISM: exit hideout cave", QLOC(CAVE, 3505, 9831, 0, 1) && AG->p.x == 3492 && AG->p.y == 9824);
    STEP("ISM: search secret wall into inn basement",
         go(3480, 9836, 0, 0) && click(loc_class(loc_near(FALSE_WALL, 3480, 9837, 0), 1)) &&
             (dv_settle(), qvar(Q) == 95 && AG->p.y == 9837));
    STEP("ISM: climb ladder to Canifis", QLOC(LADDER, 3477, 9846, 0, 1) && qvar(Q) == 97 && AG->p.y < 9000);
    STEP("ISM: talk to Stranger in Hair of the Dog",
         go(3503, 3476, 0, 1) && TALK_HERE(vanstrom) && qdone(Q));

    /* Verify post-quest Canifis -> Mort'ton Myreque shortcut end-to-end. */
    STEP("ISM: post-quest trapdoor into basement", QLOC(TRAPDOOR, 3495, 3464, 0, 1) && AG->p.x == 3477 && AG->p.y == 9845);
    STEP("ISM: post-quest secret wall south",
         go(3480, 9837, 0, 0) && click(loc_class(loc_near(FALSE_WALL, 3480, 9837, 0), 1)) &&
             (dv_settle(), AG->p.x == 3480 && AG->p.y == 9836));
    STEP("ISM: post-quest exit wooden doors", QLOC(DOORS_OUT, 3500, 9812, 0, 1) && AG->p.x == 3509 && AG->p.y == 3449);
    STEP("ISM: post-quest Cross-bridge south", QLOC(BRIDGE_TREE, 3502, 3431, 0, 1) && AG->p.x == 3502 && AG->p.y == 3425);
    STEP("ISM: post-quest Swamp Boaty to Mort'ton", LOC_OP(loc_near(BOAT_HOLLOWS, 3498, 3377, 0), 1) && AG->p.x == 3522 && AG->p.y == 3285);
    retaliate(1);
    return expect(qdone(Q), "In Search of the Myreque not done");
}

/** The Golem from a fresh account: Crafting 20, Thieving 25, desert supplies, Uzer ruins (letter read, broken clay golem repaired with 4
    soft clay, black mushroom picked, stairs down for strange implement, desert phoenix feather stolen, black dye + phoenix quill pen
    crafted), Digsite Elissa -> Exam Centre bookcase -> Varmen's notes read -> Varrock Museum Curator Haig Halen -> pickpocket display
    cabinet key -> unlock upstairs display case for statuette -> Uzer basement alcove D + 4 statuettes turned north -> Thammaron's throne
    room portal + 6 throne gems prized -> tell golem demon is dead -> write golem program -> open skull + reprogram -> quest complete, and
    post-quest Uzer magic carpet ride back to Shantay Pass. */
static int goal_the_golem(void) {
    enum {
        Q = OSRS_QUEST_GOLEM,
        GOLEM = 6277, ELISSA = 5138, CURATOR = 5214, PHOENIX = 5137, RUG_UZER = 21,
        STAIRS_DOWN = 6373, STAIRS_UP = 6372, MUSHROOMS = 6311,
        BOOKCASE = 6292, DISPLAY_CASE = 24626,
        STAT_A = 6303, STAT_B = 6304, STAT_D = 6306,
        PORTAL_DOOR = 6310, PORTAL_EXIT = 6282, THRONE = 6300,
    };
    if (qdone(Q)) return 1;
    DV_TRY(train(OSRS_SKILL_CRAFTING, 20) && train(OSRS_SKILL_THIEVING, 25));
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("softclay"), 4) && get(O("vial_empty"), 1) && get(O("pestle_and_mortar"), 1) && get(O("papyrus"), 1) &&
           get(O("hammer"), 1) && get(O("chisel"), 1) && get(O("water_skin4"), 3) && get(O("shantay_pass"), 2) &&
           food(4) && earn(600));
    uint32_t golem = spawn_near(GOLEM, 3488, 3090, 0);
    STEP("Golem: pick up and read Elissa's letter",
         go(3479, 3091, 0, 1) && take(O("golem_letter"), 20) && inv_op(O("golem_letter"), 1) && qafter(QSEQ()));
    STEP("Golem: start quest", NPC_OP(golem, 1, "Yes.") && qvar(Q) == 1);
    for (int k = 0; k < 4; k++) STEP("Golem: apply soft clay", USE_NPC(O("softclay"), golem));
    STEP("Golem: fully repaired", qvar(Q) == 2);
    STEP("Golem: pick black mushroom", QLOC(MUSHROOMS, 3495, 3088, 0, 1) && held(O("golem_mushroom")));
    STEP("Golem: climb down Uzer stairs", QLOC(STAIRS_DOWN, 3492, 3090, 0, 1) && AG->p.y > 4800);
    STEP("Golem: take strange implement", go(2714, 4913, 0, 1) && take(O("golem_golemkey"), 20) && held(O("golem_golemkey")));
    STEP("Golem: climb back up", QLOC(STAIRS_UP, 2721, 4884, 0, 1) && AG->p.y < 3200);
    uint32_t phoenix = spawn_near(PHOENIX, 3414, 3156, 0);
    for (int tries = 0; tries < 40 && !held(O("golem_phoenixfeather")); tries++) {
        upkeep();
        if (!NPC_OP(phoenix, 3)) dv_why[0] = 0;
        wait_idle(20);
    }
    STEP("Golem: grab phoenix feather", held(O("golem_phoenixfeather")));
    STEP("Golem: crush mushroom into black dye", use_held("pestle_and_mortar", "golem_mushroom") && qafter(QSEQ()) && held(O("golem_ink")));
    STEP("Golem: craft phoenix quill pen", use_held("golem_ink", "golem_phoenixfeather") && qafter(QSEQ()) && held(O("golem_pen")));
    uint32_t elissa = spawn_near(ELISSA, 3376, 3429, 0);
    STEP("Golem: talk to Elissa", NPC_OP(elissa, 1, "I found a letter in the desert with your name on."));
    STEP("Golem: search Exam Centre bookcase and read Varmen's notes",
         QLOC(BOOKCASE, 3366, 3332, 0, 1) && held(O("golem_notes")) && inv_op(O("golem_notes"), 1) && qafter(QSEQ()));
    uint32_t curator = spawn_near(CURATOR, 3257, 3447, 0);
    STEP("Golem: talk to Curator Haig Halen",
         NPC_OP(curator, 1, "I'm looking for a statuette recovered from the city of Uzer.", "I want to open a portal to the lair of an elder-demon.") &&
             qvar(Q) == 3);
    STEP("Golem: pickpocket display cabinet key", NPC_OP(curator, 3) && held(O("golem_statuettekey")));
    STEP("Golem: open upstairs display case", QLOC(DISPLAY_CASE, 3257, 3453, 1, 2) && held(O("golem_statuette")));
    STEP("Golem: return to Uzer basement", QLOC(STAIRS_DOWN, 3492, 3090, 0, 1) && AG->p.y > 4800);
    STEP("Golem: place statuette in alcove D", QUSE_LOC(O("golem_statuette"), STAT_D, 2725, 4896, 0) && qvar(Q) == 4);
    STEP("Golem: turn statuettes north to open portal",
         QLOC(STAT_A, 2718, 4899, 0, 1) && QLOC(STAT_B, 2718, 4896, 0, 1) && QLOC(STAT_D, 2725, 4896, 0, 1) && qvar(Q) == 5);
    STEP("Golem: enter portal to Thammaron's throne room", QLOC(PORTAL_DOOR, 2720, 4912, 0, 1) && AG->plane == 2 && qvar(Q) == 6);
    STEP("Golem: prize 6 gems from throne",
         QUSE_LOC(O("chisel"), THRONE, 2719, 4913, 2) && held(O("ruby")) >= 2 && held(O("emerald")) >= 2 && held(O("sapphire")) >= 2);
    STEP("Golem: exit portal and climb up",
         QLOC(PORTAL_EXIT, 2719, 4883, 2, 1) && AG->plane == 0 && QLOC(STAIRS_UP, 2721, 4884, 0, 1) && AG->p.y < 3200);
    STEP("Golem: tell golem the demon is dead", NPC_OP(golem, 1) && qvar(Q) == 7);
    STEP("Golem: write golem program", use_held("papyrus", "golem_pen") && qafter(QSEQ()) && held(O("golem_program")));
    STEP("Golem: open skull and reprogram golem",
         USE_NPC(O("golem_golemkey"), golem) && USE_NPC(O("golem_program"), golem) && qdone(Q));
    uint32_t rug = spawn_near(RUG_UZER, 3467, 3110, 0);
    STEP("Golem: ride Uzer magic carpet to Shantay Pass",
         NPC_OP(rug, 3, "I want to travel to Shantay Pass.") && cheb(AG->p.x, AG->p.y, 3311, 3109) <= 2);
    return expect(qdone(Q), "The Golem not complete");
}

static int rd_ach_room(void) {
    int x = AG->p.x, y = AG->p.y;
    if (x >= 2471 && x <= 2490 && y >= 4968 && y <= 4976) return 1;
    if (x >= 2446 && x <= 2460 && y >= 4975 && y <= 4983) return 2;
    if (x >= 2455 && x <= 2464 && y >= 4960 && y <= 4967) return 3;
    if (x >= 2471 && x <= 2481 && y >= 4953 && y <= 4959) return 4;
    if (x >= 2439 && x <= 2447 && y >= 4953 && y <= 4959) return 5;
    if (x >= 2467 && x <= 2479 && y >= 4936 && y <= 4944) return 6;
    if (x >= 2449 && x <= 2455 && y >= 4935 && y <= 4944) return 7;
    return 0;
}

#define RD_R7_ANS "0", "10", "The number of false statements here is three.", "The wolves.", "Bucket A (32 degrees)"

static int rd_exit(uint32_t cache, int x, int y, uint16_t use_obj) {
    WorldLoc l = loc_near(cache, x, y, 0);
    if (use_obj != OSRS_OBJ_NONE) {
        if (!loc_class(l, 1) && !loc_any_class(l)) DV_TRY(go(tx(l.tile), ty(l.tile), 0, 1));
        if (!use_on_loc(use_obj, l)) return dv_fail("rd_exit: use on loc %u failed", cache);
    } else {
        int c = loc_class(l, 1);
        if (!c) {
            DV_TRY(go(tx(l.tile), ty(l.tile), 0, 1));
            for (int k = 0; k < 6 && !(c = loc_class(l, 1)); k++) tick();
        }
        if (!click(c)) return dv_fail("rd_exit: loc %u op 1 failed", cache);
    }
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(OPTS(RD_R7_ANS)) : 1;
}

static int rd_ach_solve_room(int room) {
    enum {
        NPC_TINLEY = 4683, NPC_REN = 4684, NPC_LEYE = 4682,
        LOC_R1_EXIT = 7274, LOC_FOX_L = 7275, LOC_CHICK_L = 7279, LOC_CHICK_R = 7280, LOC_GRAIN_L = 7282,
        LOC_BRIDGE_L = 7286, LOC_BRIDGE_R = 7287,
        LOC_R2_EXIT = 7302, LOC_R3_EXIT = 7317, LOC_R4_EXIT = 7320, LOC_R5_EXIT = 7323, LOC_R6_EXIT = 7326, LOC_R7_EXIT = 7354,
        LOC_BOOK_KNIFE = 7329, LOC_BURNER = 7332, LOC_SH_COPSULPH = 7334, LOC_SH_GYPSUM = 7335, LOC_SH_TIN = 7338,
        LOC_SH_COPPER = 7339, LOC_SH_WATER3 = 7340, LOC_STONE_DOOR = 7342, LOC_KEY_CHAIN = 7346, LOC_CRATE_TIN = 7347,
    };
    if (room == 1) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        DV_TRY(QLOC(LOC_CHICK_L, 2487, 4974, 0, 1) && QLOC(LOC_BRIDGE_L, 2483, 4972, 0, 1) && inv_op(O("rd_chicken"), 5));
        DV_TRY(QLOC(LOC_BRIDGE_R, 2477, 4972, 0, 1) && QLOC(LOC_FOX_L, 2485, 4974, 0, 1) && QLOC(LOC_BRIDGE_L, 2483, 4972, 0, 1) &&
               inv_op(O("rd_fox"), 5));
        DV_TRY(QLOC(LOC_CHICK_R, 2473, 4970, 0, 1) && QLOC(LOC_BRIDGE_R, 2477, 4972, 0, 1) && inv_op(O("rd_chicken"), 5));
        DV_TRY(QLOC(LOC_GRAIN_L, 2486, 4974, 0, 1) && QLOC(LOC_BRIDGE_L, 2483, 4972, 0, 1) && inv_op(O("rd_sack"), 5));
        DV_TRY(QLOC(LOC_BRIDGE_R, 2477, 4972, 0, 1) && QLOC(LOC_CHICK_L, 2487, 4974, 0, 1) && QLOC(LOC_BRIDGE_L, 2483, 4972, 0, 1) &&
               inv_op(O("rd_chicken"), 5));
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        return rd_exit(LOC_R1_EXIT, 2472, 4972, OSRS_OBJ_NONE);
    }
    if (room == 2) {
        int present[12] = {0};
        for (uint16_t b = 7290; b <= 7301; b++) {
            uint16_t v = world_quest_view(AG, OSRS_QUEST_MULTI_LOC, b);
            if (v >= 7303 && v <= 7314) present[v - 7303] = 1;
        }
        int missing = -1;
        for (int i = 0; i < 12; i++)
            if (!present[i]) missing = i;
        DV_TRY(expect(missing >= 0, "RD r2: no missing statue"));
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        ticks(22);
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        WorldLoc st = loc_near((uint32_t)(7290 + missing), 2453, 4979, 0);
        DV_TRY(LOC_OP(st, 1) && qafter(QSEQ()));
        return rd_exit(LOC_R2_EXIT, 2447, 4979, OSRS_OBJ_NONE);
    }
    if (room == 3) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        DV_TRY(walk_to(2461, 4966, 0, 0) && take(O("steel_warhammer"), 20) && wear(O("steel_warhammer")));
        DV_TRY(kill_owned(NPC_LEYE) && qafter(QSEQ()));
        return rd_exit(LOC_R3_EXIT, 2463, 4963, OSRS_OBJ_NONE);
    }
    if (room == 4) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        DV_TRY(q_npc(spawn_near(NPC_TINLEY, 2476, 4958, 0), 1, OSRS_OBJ_NONE, QSEQ()));
        ticks(18);
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        return rd_exit(LOC_R4_EXIT, 2480, 4956, OSRS_OBJ_NONE);
    }
    if (room == 5) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        uint32_t ren = spawn_near(NPC_REN, 2443, 4956, 0);
        DV_TRY(go_npc(ren));
        wait_idle(20);
        DV_TRY(click(npc_class(ren, 1)));
        UNTIL(AG->modal == WORLD_MODAL_DIALOG, 40);
        for (int t = 0; t < 20 && AG->modal == WORLD_MODAL_DIALOG && OSRS_QUEST_NODES[world_quest_dialog_node(W, AI)].kind != OSRS_QN_MENU; t++)
            tick();
        const OsrsQuestNode* m = &OSRS_QUEST_NODES[world_quest_dialog_node(W, AI)];
        int opt = -1;
        for (int k = 0; k < m->a; k++)
            if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], "Can I have the clue for the door?")) opt = k;
        DV_TRY(expect(opt >= 0, "RD r5: clue option missing"));
        act[WHEAD_IFACE] = WIF_WIN + opt, tick();
        uint16_t dnode = world_quest_dialog_node(W, AI);
        DV_TRY(expect(dnode != OSRS_QUEST_NODE_END && OSRS_QUEST_NODE_TEXT[dnode] != OSRS_QUEST_NONE, "RD r5: clue page missing"));
        char first = OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[dnode]][0];
        const char* word = first == 'B' ? "BITE" : first == 'T' ? "TIME" : first == 'F' ? "FISH" : first == 'M' ? "MEAT" : first == 'L' ? "LAST" : "RAIN";
        DV_TRY(qafter(QSEQ()));
        WorldLoc door = loc_near(LOC_R5_EXIT, 2446, 4956, 0);
        DV_TRY(LOC_OP(door, 1) && lock_enter(word) && qafter(QSEQ()));
        return rd_exit(LOC_R5_EXIT, 2446, 4956, OSRS_OBJ_NONE);
    }
    if (room == 6) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS()));
        DV_TRY(walk_to(2473, 4942, 0, 0) && take(O("rd_metal_spade"), 20));
        DV_TRY(QLOC(LOC_BOOK_KNIFE, 2468, 4937, 0, 1) && held(O("rd_knife")));
        DV_TRY(QLOC(LOC_CRATE_TIN, 2476, 4943, 0, 1) && held(O("rd_tin")));
        DV_TRY(QLOC(LOC_SH_COPSULPH, 2472, 4944, 0, 1, "YES") && held(O("rd_cupric_sulphate")));
        DV_TRY(QLOC(LOC_SH_GYPSUM, 2473, 4944, 0, 1, "YES") && held(O("rd_gypsum")));
        DV_TRY(QLOC(LOC_SH_TIN, 2473, 4936, 0, 1, "YES") && held(O("rd_tin_ore_powder")));
        DV_TRY(QLOC(LOC_SH_COPPER, 2472, 4936, 0, 1, "YES") && held(O("rd_copper_ore_powder")));
        DV_TRY(QLOC(LOC_SH_WATER3, 2471, 4936, 0, 1, "Take two vials.") && held(O("rd_dihydrogen_monoxide")) >= 2);
        DV_TRY(QUSE_LOC(O("rd_metal_spade"), LOC_BURNER, 2472, 4940, 0) && held(O("rd_metal_spade_no_handle")));
        DV_TRY(QUSE_LOC(O("rd_metal_spade_no_handle"), LOC_STONE_DOOR, 2477, 4940, 0));
        DV_TRY(QUSE_LOC(O("rd_cupric_sulphate"), LOC_STONE_DOOR, 2477, 4940, 0));
        DV_TRY(QUSE_LOC(O("rd_dihydrogen_monoxide"), LOC_STONE_DOOR, 2477, 4940, 0));
        DV_TRY(QLOC(LOC_STONE_DOOR, 2477, 4940, 0, 1));
        DV_TRY(use_on_item(O("rd_tin"), O("rd_gypsum")) && held(O("rd_tin_of_crap_empty")));
        DV_TRY(use_on_item(O("rd_tin_of_crap_empty"), O("rd_dihydrogen_monoxide")) && held(O("rd_tinfull")));
        DV_TRY(QUSE_LOC(O("rd_tinfull"), LOC_KEY_CHAIN, 2468, 4938, 0) && held(O("rd_keymould")));
        DV_TRY(use_on_item(O("rd_keymould"), O("rd_tin_ore_powder")) && held(O("rd_full_keymould_tin")));
        DV_TRY(use_on_item(O("rd_full_keymould_tin"), O("rd_copper_ore_powder")) && held(O("rd_full_keymould_unheated")));
        DV_TRY(QUSE_LOC(O("rd_full_keymould_unheated"), LOC_BURNER, 2472, 4940, 0) && held(O("rd_full_keymould_complete")));
        DV_TRY(use_on_item(O("rd_full_keymould_complete"), O("rd_knife")) && held(O("rd_puzzleroom_key")));
        DV_TRY(QLOC(LOC_STONE_DOOR, 2477, 4940, 0, 1) && AG->p.x == 2478);
        return rd_exit(LOC_R6_EXIT, 2478, 4940, O("rd_puzzleroom_key"));
    }
    if (room == 7) {
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(RD_R7_ANS)));
        return rd_exit(LOC_R7_EXIT, 2452, 4943, OSRS_OBJ_NONE);
    }
    return dv_fail("RD: unknown room");
}

static int goal_recruitment_drive(void) {
    enum { Q = OSRS_QUEST_RECRUITMENTDRIVE, TIFFY = 4687 };
    if (qdone(Q)) return 1;
    DV_TRY(q_black_knights_fortress());
    DV_TRY(q_druidic_ritual());
    DV_TRY(prepare(25, NULL, 0));
    CUR_Q = Q;
    STEP("RD: start with Sir Amik Varze", TALK(QN_AMIK, "Yes.") && qvar(Q) == 1);
    for (int k = 0; k < NUM_GEAR_SLOTS; k++)
        if (AG->worn.obj[WORLD_GEAR_WEARPOS[k]] != OSRS_OBJ_NONE) DV_TRY(unwear(AG->worn.obj[WORLD_GEAR_WEARPOS[k]]));
    DV_TRY(bank_all_but(NULL));
    close_modal();
    STEP("RD: enter testing grounds via Sir Tiffy", TALK(TIFFY, "Yes, let's go!", RD_R7_ANS) && rd_ach_room() != 0);
    for (int k = 0; k < 5 && !qdone(Q); k++) {
        int r = rd_ach_room();
        DV_TRY(expect(r >= 1 && r <= 7, "RD: not in a testing room"));
        DV_TRY(rd_ach_solve_room(r));
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(RD_R7_ANS)));
    }
    STEP("RD: quest complete with Initiate sallet and 3,000 gp", qdone(Q) && held(O("basic_tk_helm")) && coins() >= 3000);
    STEP("RD: Gaze of Saradomin respawn switch",
         TALK(TIFFY, "Can I switch respawns please?", "Yes, I want to respawn in Falador.") &&
             osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_FALADOR_SPAWN) == 1);
    STEP("RD: Sir Tiffy Initiate Armoury shop opens", TALK(TIFFY, "Can I buy some armour?") && AG->modal == WORLD_MODAL_SHOP);
    close_modal();
    return 1;
}

static int q_zogre_flesh_eaters(void);

static int rmd_farm_junk(uint16_t o) {
    return o == O("weeds") || o == O("plantpot_empty") ||
           (AG->p.base[OSRS_SKILL_FARMING] >= 30 && o == O("plantpot_oak_sapling"));
}

static int rmd_train_farming(int level) {
    if (AG->p.base[OSRS_SKILL_FARMING] >= level) return 1;
    DV_TRY(bank_except(NULL));
    if (AG->p.base[OSRS_SKILL_FARMING] < 15) DV_TRY(train_farming(15));
    if (AG->p.base[OSRS_SKILL_FARMING] >= level) return 1;
    sk_goal_skill = OSRS_SKILL_FARMING, sk_goal_level = level;
    DV_TRY(bank_except(NULL));
    DV_TRY(get(SKILL_FARM_RAKE, 1) && get(SKILL_FARM_SPADE, 1));
    sk_patch_type = SKILL_PATCH_TREE;
    WorldLoc patches[4] = {
        nearest_loc(3229, 3459, 0, sk_patch),
        nearest_loc(3193, 3231, 0, sk_patch),
        nearest_loc(3004, 3373, 0, sk_patch),
        nearest_loc(2936, 3438, 0, sk_patch),
    };
    for (int i = 0; i < 4; i++)
        if (patches[i].src == WORLD_NONE32) return dv_fail("no tree patch %d", i);
    while (!sk_reached()) {
        uint16_t sap = AG->p.base[OSRS_SKILL_FARMING] >= 30 ? O("plantpot_willow_sapling") : O("plantpot_oak_sapling");
        drop_all(rmd_farm_junk);
        if (held(sap) < 4) DV_TRY(ge_get(sap, 12));
        if (!held(SKILL_FARM_RAKE)) DV_TRY(get(SKILL_FARM_RAKE, 1));
        if (!held(SKILL_FARM_SPADE)) DV_TRY(get(SKILL_FARM_SPADE, 1));
        int any_action = 0;
        for (int i = 0; i < 4 && !sk_reached(); i++) {
            const WfmPatch* pt = sk_patch_state(patches[i]);
            if (pt->state == WFM_GROWING) continue;
            any_action = 1;
            if (pt->state == WFM_WEEDS && pt->weeds > 0) {
                DV_TRY(go_loc(patches[i], 1));
                int c = loc_class(patches[i], 1);
                if (!c) return dv_fail("tree patch rake op 1 masked");
                click(c);
                UNTIL(sk_patch_state(patches[i])->weeds == 0, 100);
                drop_all(rmd_farm_junk);
                pt = sk_patch_state(patches[i]);
            }
            if (pt->state == WFM_GROWN && !(pt->flags & WFM_F_CHECKED)) {
                DV_TRY(go_loc(patches[i], 1));
                int c = loc_class(patches[i], 1);
                if (!c) return dv_fail("tree patch check-health masked");
                click(c);
                UNTIL(sk_patch_state(patches[i])->flags & WFM_F_CHECKED, 40);
                pt = sk_patch_state(patches[i]);
                if (sk_reached()) break;
            }
            if (pt->state != WFM_WEEDS) {
                DV_TRY(go_loc(patches[i], WORLD_OP_USE));
                wait_idle(10);
                if (!use_on_loc(SKILL_FARM_SPADE, patches[i])) return dv_fail("spade on tree patch masked");
                UNTIL(sk_patch_state(patches[i])->state == WFM_WEEDS, 40);
                pt = sk_patch_state(patches[i]);
            }
            if (pt->state == WFM_WEEDS && pt->weeds == 0 && held(sap)) {
                DV_TRY(go_loc(patches[i], WORLD_OP_USE));
                wait_idle(10);
                if (!use_on_loc(sap, patches[i])) return dv_fail("sapling on tree patch masked");
                UNTIL(sk_patch_state(patches[i])->state == WFM_GROWING, 40);
                if (sk_patch_state(patches[i])->state != WFM_GROWING && !sk_patch_state(patches[i])->weeds)
                    return dv_fail("sapling not planted (spade=%u sap=%u msg=%u)", held(SKILL_FARM_SPADE), held(sap), AG->message);
                drop_all(rmd_farm_junk);
            }
        }
        if (!any_action)
            UNTIL(sk_patch_state(patches[0])->state != WFM_GROWING || sk_patch_state(patches[1])->state != WFM_GROWING ||
                      sk_patch_state(patches[2])->state != WFM_GROWING || sk_patch_state(patches[3])->state != WFM_GROWING,
                  30000);
    }
    return 1;
}

static int goal_rum_deal(void) {
    enum {
        Q = OSRS_QUEST_RUMDEAL,
        PETE_MAIN = 601, PETE_ISLAND = 602, BRAINDEATH = 603, DAVEY = 605, DONNIE = 606,
        EVIL_SPIRIT = 625, FEVER_SPIDER = 626, SQUID_SPOT = 635,
        BLINDWEED = 10096, CONTROLS = 10104, STAGNANT = 10105,
        STAIR_UP = 10136, STAIR_DOWN = 10137, TAP = 10148,
        CUPBOARD = 10162, CUPBOARD_OPEN = 10163, LEVER = 10164, LADDER_UP = 10167, LADDER_DOWN = 10168,
        HOPPER = 10170, BARREL = 10171, GATE = 10172,
    };
    if (qdone(Q)) return 1;
    /* Train combat & Slayer 42 BEFORE Priest in Peril (avoids Morytania Slayer Tower tasks like Banshees). */
    DV_TRY(prepare(60, NULL, 0));
    sk_goal_skill = OSRS_SKILL_SLAYER, sk_goal_level = 42;
    DV_TRY(slayer_tasks(sk_master(WORLD_SLAYER_STANDARD, 40), 3147, 9914, 0, 70, sk_reached));
    DV_TRY(armour_up() && bank_except(NULL));
    DV_TRY(q_zogre_flesh_eaters());
    DV_TRY(bank_except(NULL));
    DV_TRY(goal_priest_in_peril());
    DV_TRY(dt_prayer(47) && bank_except(NULL) && train(OSRS_SKILL_FISHING, 50) && rmd_train_farming(40));
    DV_TRY(armour_up() && best_scimitar() && bank_except(NULL));
    DV_TRY(ge_get(O("4doseprayerrestore"), 3) && get(O("deal_slayer_gloves"), 1) && ge_get(O("shark"), 8));
    /* Recharge prayer at Lumbridge altar so current prayer >= 47 for Davey. */
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
    retaliate(0);

    /* Pirate Pete north of Port Phasmatys -> Braindeath Island brewery. */
    STEP_WAIT("RMD: start with Pirate Pete",
              go(3680, 3536, 0, 2) &&
                  QTALK(PETE_MAIN, "Yes!", "Of course, I fear no demon!", "Nonsense! Keep the money!"),
              AG->p.x == 2144 && AG->p.y == 5108 && AG->plane == 1 && qvar(Q) == 2);
    STEP("RMD: Captain Braindeath intro",
         QTALK(BRAINDEATH) && qvar(Q) == 4 && held(O("deal_blindweed_seed")));

    /* Basement ladder & tool cupboard for rake and seed dibber. */
    STEP("RMD: get rake and seed dibber from basement cupboard",
         QLOC(LADDER_DOWN, 2139, 5105, 1, 1) && AG->plane == 0 &&
             QLOC(CUPBOARD, 2157, 5093, 0, 1) &&
             (ticks(2), LOC_OP(loc_as(loc_near(CUPBOARD, 2157, 5093, 0), CUPBOARD_OPEN), 2, "All of the above!")) &&
             held(O("rake")) && held(O("dibber")) &&
             QLOC(LADDER_UP, 2139, 5105, 0, 1) && AG->plane == 1);

    /* South yard -> rake & plant Blindweed -> wait 500 ticks -> pick -> Braindeath -> Hopper. */
    STEP("RMD: rake and plant Blindweed",
         QLOC(STAIR_DOWN, 2149, 5088, 1, 1) && AG->plane == 0 &&
             QUSE_LOC(O("rake"), BLINDWEED, 2162, 5069, 0) &&
             (ticks(12), QUSE_LOC(O("deal_blindweed_seed"), BLINDWEED, 2162, 5069, 0)) && !held(O("deal_blindweed_seed")));
    STEP("RMD: wait for Blindweed to grow and pick",
         (ticks(505), QLOC(BLINDWEED, 2162, 5069, 0, 1)) && qvar(Q) == 5 && held(O("deal_blindweed")));
    STEP("RMD: show Blindweed to Braindeath and stuff into Hopper",
         QLOC(STAIR_UP, 2149, 5088, 0, 1) && AG->plane == 1 &&
             QTALK(BRAINDEATH) && qvar(Q) == 6 &&
             QLOC(LADDER_UP, 2163, 5092, 1, 1) && AG->plane == 2 &&
             QUSE_LOC(O("deal_blindweed"), HOPPER, 2142, 5102, 2) && qvar(Q) == 7 &&
             QLOC(LADDER_DOWN, 2163, 5092, 2, 1) && AG->plane == 1);

    /* Stagnant water: Braindeath -> west stairs -> Luke's gate -> volcano Stagnant Lake -> Hopper. */
    STEP("RMD: stagnant water task from Braindeath",
         QTALK(BRAINDEATH) && qvar(Q) == 8 && held(O("bucket_empty")));
    STEP("RMD: pass Luke's gate, collect stagnant water, return",
         QLOC(STAIR_DOWN, 2129, 5096, 1, 1) && AG->plane == 0 &&
             walk_to(2120, 5098, 0, 0) && QLOC(GATE, 2120, 5098, 0, 1) && AG->p.y == 5099 &&
             go(2133, 5160, 0, 2) && QUSE_LOC(O("bucket_empty"), STAGNANT, 2133, 5161, 0) &&
             qvar(Q) == 9 && held(O("deal_stagnant_bucket")) &&
             go(2120, 5099, 0, 0) && QLOC(GATE, 2120, 5098, 0, 1) && AG->p.y == 5098 &&
             QLOC(STAIR_UP, 2129, 5094, 0, 1) && AG->plane == 1);
    STEP("RMD: pour stagnant water into Hopper",
         QLOC(LADDER_UP, 2163, 5092, 1, 1) && AG->plane == 2 &&
             QUSE_LOC(O("deal_stagnant_bucket"), HOPPER, 2142, 5102, 2) && qvar(Q) == 10 &&
             QLOC(LADDER_DOWN, 2163, 5092, 2, 1) && AG->plane == 1);

    /* Sluglings & Pressure Barrel -> pressurise 5 sea creatures. */
    STEP("RMD: get fishbowl and net from Braindeath",
         QTALK(BRAINDEATH) && qvar(Q) == 11 && held(O("fishbowl_net")));
    STEP("RMD: descend to fish 5 sea creatures",
         QLOC(STAIR_DOWN, 2149, 5088, 1, 1) && AG->plane == 0 && go(2162, 5062, 0, 2));
    for (int tries = 0; tries < 20 && held(O("deal_slugling")) + held(O("deal_karamthulhu")) < 5; tries++) {
        uint32_t spot = spawn_near(SQUID_SPOT, 2162, 5061, 0);
        if (spot == WORLD_NONE32) return dv_fail("no squid fishing spot");
        DV_TRY(NPC_OP(spot, 1));
        wait_idle(20);
        if (AG->p.current[OSRS_SKILL_HITPOINTS] < AG->p.base[OSRS_SKILL_HITPOINTS] / 2 && held(O("shark"))) inv_op(O("shark"), 1);
    }
    STEP("RMD: stuff 5 sea creatures in Pressure Barrel and pull lever",
         held(O("deal_slugling")) + held(O("deal_karamthulhu")) >= 5 &&
             QLOC(STAIR_UP, 2149, 5088, 0, 1) && AG->plane == 1 &&
             QLOC(LADDER_UP, 2163, 5092, 1, 1) && AG->plane == 2);
    for (int k = 0; k < 5; k++) {
        uint16_t item = held(O("deal_slugling")) ? O("deal_slugling") : O("deal_karamthulhu");
        STEP("RMD: add sea creature to Pressure Barrel", QUSE_LOC(item, BARREL, 2141, 5102, 2));
    }
    STEP("RMD: pull Pressure Lever and descend",
         QLOC(LEVER, 2141, 5103, 2, 1) && qvar(Q) == 12 &&
             QLOC(LADDER_DOWN, 2163, 5092, 2, 1) && AG->plane == 1);

    /* Holy wrench blessing by Davey & Evil Spirit boss fight. */
    STEP("RMD: get wrench from Braindeath",
         QTALK(BRAINDEATH) && qvar(Q) == 13 && held(O("deal_wrench")));
    while (AG->p.current[OSRS_SKILL_PRAYER] < 47 && drink("prayerrestore")) ticks(3);
    STEP("RMD: Davey blesses wrench",
         go(2132, 5099, 1, 2) && QTALK(DAVEY) && held(O("deal_wrench_blessed")));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("RMD: smite possessed controls and summon Evil Spirit",
         QUSE_LOC(O("deal_wrench_blessed"), CONTROLS, 2143, 5100, 1));
    retaliate(1);
    STEP("RMD: kill Evil Spirit", kill_owned(EVIL_SPIRIT) && qvar(Q) == 14);
    dv_prayer = -1;
    retaliate(0);

    /* Fever Spider in basement with Slayer gloves worn -> Hopper. */
    STEP("RMD: Fever Spider task from Braindeath",
         QTALK(BRAINDEATH) && qvar(Q) == 15);
    DV_TRY(wear(O("deal_slayer_gloves")));
    STEP("RMD: descend to basement and kill Fever Spider",
         QLOC(LADDER_DOWN, 2139, 5105, 1, 1) && AG->plane == 0);
    retaliate(1);
    uint32_t sp = spawn_near(FEVER_SPIDER, 2142, 5103, 0);
    if (sp == WORLD_NONE32) return dv_fail("no Fever spider spawn");
    STEP("RMD: kill Fever Spider", fight(sp, 300));
    retaliate(0);
    STEP("RMD: take Fever spider body", take(O("deal_spider_body"), 20) && held(O("deal_spider_body")));
    STEP("RMD: put Fever spider body in Hopper",
         QLOC(LADDER_UP, 2139, 5105, 0, 1) && AG->plane == 1 &&
             QLOC(LADDER_UP, 2163, 5092, 1, 1) && AG->plane == 2 &&
             QUSE_LOC(O("deal_spider_body"), HOPPER, 2142, 5102, 2) && qvar(Q) == 16 &&
             QLOC(LADDER_DOWN, 2163, 5092, 2, 1) && AG->plane == 1);

    /* Brew swill, fill bucket at Output Tap, give to Captain Donnie, complete with Braindeath. */
    STEP("RMD: brew swill and fill bucket at Output Tap",
         QTALK(BRAINDEATH) && qvar(Q) == 17 &&
             QUSE_LOC(O("bucket_empty"), TAP, 2142, 5093, 1) && held(O("deal_bucket_swill")));
    STEP("RMD: descend to south yard for Captain Donnie",
         QLOC(STAIR_DOWN, 2149, 5088, 1, 1) && AG->plane == 0 && go(2150, 5078, 0, 2));
    for (int k = 0; k < 8 && qvar(Q) < 18; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) {
            retaliate(1);
            DV_TRY(fight(a, 400));
            retaliate(0);
        }
        if (!QTALK(DONNIE)) dv_why[0] = 0;
    }
    STEP("RMD: deliver swill to Captain Donnie",
         qvar(Q) == 18 && QLOC(STAIR_UP, 2149, 5088, 0, 1) && AG->plane == 1);
    STEP("RMD: report Rabid Jack to Braindeath and complete Rum Deal",
         QTALK(BRAINDEATH) && qdone(Q) && held(O("deal_wrench_blessed")));
    STEP_WAIT("RMD: verify post-quest Pirate Pete ferry to Port Phasmatys",
              go(2162, 5114, 1, 2) && QTALK(PETE_ISLAND, "Okay!"),
              AG->p.x == 3680 && AG->p.y == 3536 && AG->plane == 0);
    retaliate(1);
    return expect(qdone(Q) && held(O("deal_wrench_blessed")), "Rum Deal not completed with Holy wrench");
}

static int sots_chant_words(const char* const words[5]) {
    DV_TRY(inv_op(O("agrith_sigil"), 1));
    for (int k = 0, t = 0; k < 5 && t < 400; t++) {
        if (pick_option(words + k, 1)) k++;
        upkeep();
        tick();
    }
    return converse(NULL, 0);
}

/** Shadow of the Storm from a fresh account: Demon Slayer, The Golem, Crafting 30, combat 50, Father Reen -> Father Badden -> dye
    Silverlight with black mushroom -> wear 3 black items -> infiltrate via Evil Dave -> Denath, Jennifer (sigil mould), Matthew ->
    cast Demonic sigil at a furnace -> Clay Golem + search 4 broken kilns for Demonic tome -> Ritual 1 backwards (Denath vanishes,
    sandstorms + Eric's rubble) -> take Denath/Tanya/Eric sigils -> rally Evil Dave, Badden, Reen, reprogram Clay Golem with Strange
    implement -> Ritual 2 forwards -> slay Agrith-Naar with dyed Silverlight -> Darklight + 10,000 Strength XP -> quest complete. */
static int goal_shadow_of_the_storm(void) {
    enum {
        Q = OSRS_QUEST_SHADOWOFTHESTORM,
        REEN_AK = 1984, REEN_UZER = 1985, BADDEN_UZER = 1986, DAVE_PORTAL = 1987, DAVE_PASSAGE = 913, GOLEM = 6277,
        AGRITH_MATTHEW = 903, AGRITH_JENNIFER = 905, AGRITH_NAAR = 911,
        STAIRS_DOWN = 6373, STAIRS_UP = 6372, PORTAL_DOOR = 6310, PORTAL_EXIT = 6282, MUSHROOMS = 6311,
        KILN_1 = 10242, KILN_2 = 10243, KILN_3 = 10244, KILN_4 = 10245,
    };
    static const char* const r1[5] = {"Nahudu", "Camerinthum", "Caldar", "Agrith-Naar", "Tarren"};
    static const char* const r2[5] = {"Tarren", "Agrith-Naar", "Caldar", "Camerinthum", "Nahudu"};
    static const uint32_t kilns[4][3] = {
        {KILN_1, 3467, 3123}, {KILN_2, 3478, 3082}, {KILN_3, 3472, 3092}, {KILN_4, 3500, 3084},
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_demon_slayer());
    DV_TRY(goal_the_golem());
    DV_TRY(train(OSRS_SKILL_CRAFTING, 30));
    DV_TRY(prepare(50, NULL, 0));
    uint16_t keep[] = {O("silverlight"), O("agrith_silverlight_dyed"), O("golem_golemkey"), 0};
    DV_TRY(bank_except(keep));
    if (!held(O("silverlight")) && !wearing(O("silverlight")) && banked(O("silverlight"))) DV_TRY(bank_withdraw_n(O("silverlight"), 1));
    DV_TRY(get(O("priest_gown"), 1) && get(O("priest_robe"), 1) && get(O("black_med_helm"), 1) && get(O("silver_bar"), 1) &&
           get(O("water_skin4"), 3) && get(O("shantay_pass"), 2) && food(6) && earn(600));
    STEP("SotS: start with Father Reen in Al Kharid",
         NPC_OP(spawn_near(REEN_AK, 3271, 3159, 0), 1, "Yes.") && qvar(Q) == 10 && held(O("silverlight")));
    STEP("SotS: talk to Father Badden in Uzer",
         NPC_OP(spawn_near(BADDEN_UZER, 3483, 3090, 0), 1, "Reen sent me.", "So what do you want me to do?", "How can I do that?") &&
             qvar(Q) == 20);
    STEP("SotS: pick black mushroom and dye Silverlight",
         QLOC(MUSHROOMS, 3495, 3088, 0, 1) && use_held("golem_mushroom", "silverlight") && qafter(QSEQ()) && held(O("agrith_silverlight_dyed")));
    STEP("SotS: wear 3 black items", wear(O("priest_gown")) && wear(O("priest_robe")) && wear(O("black_med_helm")));
    STEP("SotS: descend Uzer stairs", QLOC(STAIRS_DOWN, 3492, 3090, 0, 1) && AG->p.y > 4800);
    if (!held(O("golem_golemkey")))
        STEP("SotS: take strange implement", go(2714, 4913, 0, 1) && take(O("golem_golemkey"), 20) && held(O("golem_golemkey")));
    STEP("SotS: join cult via Evil Dave and talk to Denath",
         NPC_OP(spawn_near(DAVE_PORTAL, 2721, 4910, 0), 1, "I want to join your group.", "I'm evil!", "What do I have to do?") &&
             AG->plane == 2 && qvar(Q) == 40);
    STEP("SotS: get demonic sigil mould from Jennifer",
         NPC_OP(owned_spawn(AGRITH_JENNIFER), 1, "Do you have the demonic sigil mould?") && held(O("agrith_sigil_mould")));
    STEP("SotS: talk to Matthew about Josef",
         NPC_OP(owned_spawn(AGRITH_MATTHEW), 1, "Do you know what happened to Josef?") && qvar(Q) == 50);
    STEP("SotS: exit portal and climb up",
         QLOC(PORTAL_EXIT, 2719, 4883, 2, 1) && AG->plane == 0 && QLOC(STAIRS_UP, 2721, 4884, 0, 1) && AG->p.y < 3200);
    uint32_t golem = spawn_near(GOLEM, 3488, 3090, 0);
    STEP("SotS: ask Clay Golem about last night", NPC_OP(golem, 1, "Did you see anything happen last night?") && qvar(Q) == 60);
    for (int k = 0; k < 4 && !held(O("agrith_book")); k++)
        DV_TRY(QLOC(kilns[k][0], (int)kilns[k][1], (int)kilns[k][2], 0, 1));
    STEP("SotS: found and read Demonic tome", held(O("agrith_book")) && inv_op(O("agrith_book"), 1) && qafter(QSEQ()));
    STEP("SotS: home teleport to cast demonic sigil", home_teleport());
    WorldLoc furnace = sk_facility(SKILL_FACILITY_FURNACE, 0);
    STEP("SotS: cast demonic sigil at furnace",
         furnace.src != WORLD_NONE32 && sk_make_at(furnace, O("silver_bar"), O("agrith_sigil")) && held(O("agrith_sigil")));
    DV_TRY(prepare(50, NULL, 0));
    uint16_t keep2[] = {O("agrith_silverlight_dyed"), O("golem_golemkey"), O("agrith_book"), O("agrith_sigil"), O("water_skin4"), O("shantay_pass"), 0};
    DV_TRY(bank_except(keep2));
    DV_TRY(get(O("water_skin4"), 2) && get(O("shantay_pass"), 1) && food(10) && earn(200));
    STEP("SotS: return to throne room",
         QLOC(STAIRS_DOWN, 3492, 3090, 0, 1) && AG->p.y > 4800 && QLOC(PORTAL_DOOR, 2720, 4912, 0, 1) && AG->plane == 2);
    STEP("SotS: show Demonic tome to Matthew", NPC_OP(owned_spawn(AGRITH_MATTHEW), 1) && qvar(Q) == 80);
    STEP("SotS: chant ritual 1 backwards", sots_chant_words(r1) && qvar(Q) == 90);
    STEP("SotS: take Denath's sigil", walk_to(2720, 4900, 2, 0) && take(O("agrith_sigil"), 20) && held(O("agrith_sigil")) >= 2);
    STEP("SotS: exit portal and take Tanya's sigil",
         QLOC(PORTAL_EXIT, 2719, 4883, 2, 1) && AG->plane == 0 && take(O("agrith_sigil"), 20) && held(O("agrith_sigil")) >= 3);
    STEP("SotS: convince Evil Dave in passage",
         NPC_OP(spawn_near(DAVE_PASSAGE, 2723, 4897, 0), 1, "You've got to get back to the throne room!") && held(O("agrith_sigil")) >= 4);
    STEP("SotS: climb up to rally allies", QLOC(STAIRS_UP, 2721, 4884, 0, 1) && AG->p.y < 3200);
    STEP("SotS: rally Father Badden", NPC_OP(spawn_near(BADDEN_UZER, 3483, 3090, 0), 1) && held(O("agrith_sigil")) == 3);
    STEP("SotS: rally Father Reen",
         NPC_OP(spawn_near(REEN_UZER, 3483, 3093, 0), 1, "Oh, don't be so simple-minded!") && held(O("agrith_sigil")) == 2);
    STEP("SotS: reprogram and rally Clay Golem",
         NPC_OP(golem, 1, "I could just reprogram you again.") && USE_NPC(O("golem_golemkey"), golem) && NPC_OP(golem, 1) &&
             held(O("agrith_sigil")) == 1);
    STEP("SotS: enter throne room for final fight",
         QLOC(STAIRS_DOWN, 3492, 3090, 0, 1) && AG->p.y > 4800 && QLOC(PORTAL_DOOR, 2720, 4912, 0, 1) && AG->plane == 2);
    STEP("SotS: start ritual 2 with Matthew", NPC_OP(owned_spawn(AGRITH_MATTHEW), 1, "Yes.") && qvar(Q) == 100);
    STEP("SotS: wield dyed Silverlight", wear(O("agrith_silverlight_dyed")));
    STEP("SotS: chant ritual 2 forwards to summon Agrith-Naar", sots_chant_words(r2) && qvar(Q) == 110);
    STEP("SotS: slay Agrith-Naar with dyed Silverlight", kill_owned(AGRITH_NAAR));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 20);
    STEP("SotS: claim 10,000 Strength XP and Darklight",
         converse(OPTS("* Strength *")) && qdone(Q) && wearing(O("darklight")));
    return expect(qdone(Q), "Shadow of the Storm not complete");
}

static int wnt_go_rand(uint32_t loc) {
    static const uint16_t AT[16][2] = {
        {0, 0},
        {2556, 3078}, /* 1 Yanille Dragon Inn */
        {3109, 3163}, /* 2 Wizards' Tower */
        {3428, 3555}, /* 3 Slayer Tower */
        {2957, 3508}, /* 4 Goblin Village */
        {3304, 3211}, /* 5 Al Kharid Ali Morrisane */
        {2662, 3305}, /* 6 Ardougne Market */
        {2796, 3158}, /* 7 Brimhaven Pub */
        {2466, 3496}, /* 8 Grand Tree */
        {2448, 3090}, /* 9 Castle Wars */
        {2645, 3675}, /* 10 Rellekka */
        {3081, 3247}, /* 11 Draynor Village */
        {3224, 9547}, /* 12 Lumbridge Swamp Caves Giant Frogs */
        {2465, 3227}, /* 13 Shrine of Scorpius */
        {2645, 3488}, /* 14 McGrubor's Wood */
        {2925, 3162}, /* 15 Musa Point */
    };
    if (loc < 1 || loc > 15) return dv_fail("Wanted!: invalid random loc %u", loc);
    if (loc == 12) {
        enum { HOLE = 5947 };
        if (!held(O("lit_candle"))) {
            DV_TRY(get(O("unlit_candle"), 1) && get(O("tinderbox"), 1));
            DV_TRY(use_on_item(O("tinderbox"), O("unlit_candle")));
            UNTIL(held(O("lit_candle")), 10);
        }
        if (osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SWAMP_CAVES_ROPED) == 0) {
            DV_TRY(get(O("rope"), 1));
            DV_TRY(go(3169, 3171, 0, 1));
            DV_TRY(QUSE_LOC(O("rope"), HOLE, 3169, 3172, 0));
        }
        DV_TRY(go(3169, 3171, 0, 1));
        DV_TRY(QLOC(HOLE, 3169, 3172, 0, 1));
        UNTIL(AG->p.y > 9000, 15);
        DV_TRY(go(3221, 9556, 0, 0));
        for (int k = 0; k < 40 && AG->p.y > 9553; k++) {
            upkeep();
            WorldLoc st = loc_near(5949, 3221, 9554, 0);
            int c = loc_class(st, 1);
            if (c) click(c);
            UNTIL(AG->p.y <= 9553 || (!busy() && AG->delay_state == WORLD_DELAY_NONE), 10);
            ticks(2);
        }
        DV_TRY(expect(AG->p.y <= 9553, "Wanted!: did not cross Lumbridge Swamp Caves stepping stone"));
        return go(3224, 9547, 0, 2);
    }
    return go(AT[loc][0], AT[loc][1], 0, loc == 9 ? 1 : 2);
}

static int wnt_scan(void) {
    DV_TRY(inv_op(O("wanted_crystal_ball"), 1));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || !busy(), 10);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    return 1;
}

/** Wanted! from fresh: Recruitment Drive + 32 QP + The Lost Tribe + Priest in Peril + Enter the Abyss,
    Sir Tiffy -> Sir Amik -> crisis -> deputised -> buy Commorb -> Savant -> Lord Daquarius (kill Black Knight
    in Taverley Dungeon) + Varrock Chaos Temple Mage (20 pure essence) -> Canifis + full 7-stop chase ->
    defeat Solus Dellagar in Rune Essence Mine -> return Solus's hat to Sir Amik -> White Knight Armoury at Sir Vyvin. */
static int goal_wanted(void) {
    enum {
        Q = OSRS_QUEST_WANTED,
        TIFFY = 4687,
        VYVIN = 4736,
        DAQUARIUS = 4929,
        VARROCK_MAGE = 3229,
        AUBURY = 2886,
        BK = 516,
        SUMMONED_BK = 4959,
        SOLUS = 4962,
        TRAPDOOR = 14880,
        CELLAR_WALL = 6898,
        KAZGAR = 5325,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_enter_the_abyss());
    DV_TRY(home_teleport());
    DV_TRY(goal_recruitment_drive());
    DV_TRY(q_qp(32));
    DV_TRY(q_the_lost_tribe());
    DV_TRY(q_priest_in_peril());
    DV_TRY(bank_all_but(NULL));
    close_modal();

    DV_TRY(prepare(40, "trout", 0));
    DV_TRY(earn(15000));
    CUR_Q = Q;

    /* Start Wanted! with Sir Tiffy -> hear plan -> decline squire at Sir Amik -> crisis -> deputise -> buy Commorb. */
    STEP("Wanted!: start with Sir Tiffy",
         TALK(TIFFY, "Do you have any jobs for me yet?", "Yes.", "Ask about the Wanted! Quest", "What am I supposed to be doing again?") &&
             qvar(Q) == 2);
    STEP("Wanted!: visit Sir Amik and decline squire",
         TALK(QN_AMIK, "No, not right now...") && qvar(Q) == 3);
    STEP("Wanted!: Sir Tiffy announces Solus crisis",
         TALK(TIFFY, "Ask about the Wanted! Quest") && qvar(Q) == 4);
    STEP("Wanted!: Sir Amik deputises player",
         TALK(QN_AMIK, "Sure, I'll help you!") && qvar(Q) == 5);
    STEP("Wanted!: buy Commorb from Sir Tiffy",
         TALK(TIFFY, "Ask about the Wanted! Quest", "Buy One", "YES", "YES") && qvar(Q) == 6 && held(O("wanted_crystal_ball")));

    /* Contact Savant -> stage 7. */
    DV_TRY(inv_op(O("wanted_crystal_ball"), 2));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 10);
    STEP("Wanted!: contact Savant", converse(OPTS("Current Assignment")) && qvar(Q) == 7);

    /* Lord Daquarius in Taverley Dungeon Black Knights' Base -> kill a Black Knight -> confess fur hint. */
    uint16_t keep1[] = {O("wanted_crystal_ball"), O("coins"), 0};
    DV_TRY(bank_except(keep1));
    DV_TRY(food(10));
    DV_TRY(go(2892, 9680, 0, 2));
    for (int tries = 0; tries < 4; tries++) {
        if (attacker() != WORLD_NONE32) DV_TRY(fight(attacker(), 1500));
        DV_TRY(TALK(DAQUARIUS));
        if (attacker() == WORLD_NONE32) break;
    }
    uint32_t bk = spawn_near(BK, 2892, 9682, 0);
    STEP("Wanted!: kill Black Knight near Lord Daquarius", fight(bk, 1500));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || !busy(), 15);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    for (int tries = 0; tries < 4; tries++) {
        if (attacker() != WORLD_NONE32) DV_TRY(fight(attacker(), 1500));
        DV_TRY(TALK(DAQUARIUS));
        if (attacker() == WORLD_NONE32) break;
    }

    /* Varrock Chaos Temple Mage: pay 20 unnoted pure essence -> Canifis deduced (stage 8). */
    DV_TRY(bank_except(keep1));
    DV_TRY(get(O("blankrune_high"), 20));
    STEP("Wanted!: ask Varrock Chaos Temple Mage about Solus",
         TALK(VARROCK_MAGE, "Solus Dellagar.") && TALK(VARROCK_MAGE, "Solus Dellagar.") && qvar(Q) == 8);

    /* Prep for chase: Commorb, coins, food, lit candle for Dorgeshuun Mines / Swamp Caves. */
    DV_TRY(bank_except(keep1));
    DV_TRY(get(O("unlit_candle"), 1) && get(O("tinderbox"), 1) && food(12));
    DV_TRY(use_on_item(O("tinderbox"), O("unlit_candle")));
    UNTIL(held(O("lit_candle")), 10);

    /* Stop 1: Canifis. */
    DV_TRY(go(3493, 3485, 0, 2));
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    STEP("Wanted!: Stop 1 scan in Canifis",
         wnt_scan() && (osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 1 || wnt_scan()) &&
             osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 1);

    /* Stop 2: Random #1 -> Teleother Camelot + Blue cape. */
    uint32_t loc1 = osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_LOC);
    STEP("Wanted!: Stop 2 scan -> Teleother Camelot",
         wnt_go_rand(loc1) && wnt_scan() && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 2);

    /* Stop 3: Champions' Guild. */
    STEP("Wanted!: Stop 3 scan in Champions' Guild",
         go(3191, 3363, 0, 0) && OPLOC(QL_CHAMPION_DOOR, 1) && go(3189, 3358, 0, 1) && wnt_scan() &&
             osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 3);

    /* Stop 4: Random #2 -> Flames of Zamorak non-lethal + rescue to Falador Castle. */
    uint32_t loc2 = osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_LOC);
    STEP("Wanted!: Stop 4 scan -> Flames of Zamorak rescue",
         wnt_go_rand(loc2) && wnt_scan() && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 4);
    for (int k = 0; k < 6 && AG->p.current[OSRS_SKILL_HITPOINTS] < AG->p.base[OSRS_SKILL_HITPOINTS] - 10 && held(O("trout")); k++) {
        inv_op(O("trout"), 1);
        ticks(4);
    }

    /* Stop 5: Dorgeshuun Mines via Lumbridge Castle cellar + Kazgar. */
    DV_TRY(go(3209, 3216, 0, 2));
    DV_TRY(LOC_OP(loc_near(TRAPDOOR, 3209, 3216, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    DV_TRY(go(3218, 9618, 0, 2));
    DV_TRY(LOC_OP(loc_near(CELLAR_WALL, 3219, 9618, 0), 1));
    UNTIL(AG->p.x >= 3221, 15);
    DV_TRY(go(3231, 9610, 0, 2));
    DV_TRY(q_npc(spawn_near(KAZGAR, 3231, 9610, 0), 3, OSRS_OBJ_NONE, QSEQ()));
    UNTIL(AG->p.x >= 3310, 20);
    STEP("Wanted!: Stop 5 scan in Dorgeshuun Mines",
         wnt_scan() && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 5);
    DV_TRY(home_teleport());

    /* Stop 6: Random #3 -> kill summoned level 32 Black Knight -> stage 9. */
    uint32_t loc3 = osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_LOC);
    STEP("Wanted!: Stop 6 scan summons Black Knight",
         wnt_go_rand(loc3) && wnt_scan() && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_STEP) == 6);
    STEP("Wanted!: defeat summoned Black Knight", kill_owned(SUMMONED_BK));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || qvar(Q) == 9, 20);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    DV_TRY(expect(qvar(Q) == 9, "Wanted!: did not advance to stage 9"));

    /* Stop 7: Teleport into Rune Essence Mine via Aubury -> defeat Solus Dellagar -> Solus's hat. */
    if (AG->p.y > 9000 && AG->p.y <= 9552) {
        DV_TRY(go(3221, 9552, 0, 0));
        for (int k = 0; k < 40 && AG->p.y < 9556; k++) {
            upkeep();
            WorldLoc st = loc_near(5949, 3221, 9554, 0);
            int c = loc_class(st, 1);
            if (c) click(c);
            UNTIL(AG->p.y >= 9556 || (!busy() && AG->delay_state == WORLD_DELAY_NONE), 10);
            ticks(2);
        }
        DV_TRY(expect(AG->p.y >= 9556, "Wanted!: did not return across Lumbridge Swamp Caves stepping stone"));
    }
    DV_TRY(bank_except(keep1));
    DV_TRY(food(10));
    uint32_t aubury = spawn_near(AUBURY, 3253, 3401, 0);
    DV_TRY(go_npc(aubury));
    DV_TRY(click(npc_class(aubury, 4)) || dv_fail("Aubury Teleport masked"));
    UNTIL(AG->p.y > 4700 && (AG->modal == WORLD_MODAL_DIALOG || owned(SOLUS) != WORLD_NONE32), 25);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    STEP("Wanted!: defeat Solus Dellagar in Rune Essence Mine",
         owned(SOLUS) != WORLD_NONE32 && kill_owned(SOLUS));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || qvar(Q) == 10, 20);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    DV_TRY(expect(qvar(Q) == 10 && held(O("wanted_solus_trophy")), "Wanted!: Solus's hat missing after fight"));

    /* Turn in Solus's hat to Sir Amik -> quest complete, White equipment unlocked, Sir Vyvin armoury opens! */
    uint32_t slay0 = AG->p.xp_tenths[OSRS_SKILL_SLAYER];
    STEP("Wanted!: turn in Solus's hat to Sir Amik",
         TALK(QN_AMIK) && qdone(Q) && AG->p.xp_tenths[OSRS_SKILL_SLAYER] == slay0 + 50000 &&
             world_quest_unlock_open(W, AI, OSRS_QUEST_UNLOCK_WHITE_EQUIPMENT) &&
             osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_WANTED_KILLS) >= 100);
    STEP("Wanted!: Sir Vyvin White Knight Armoury shop opens",
         TALK(VYVIN, "Do you have anything to trade?") && AG->modal == WORLD_MODAL_SHOP);
    close_modal();
    return 1;
}

static int smn_enter_secret_dungeon(void) {
    enum { RUIN_ENTRANCE = 18270, HIDDEN_WALL = 19124 };
    DV_TRY(go(2697, 3283, 0, 2));
    DV_TRY(LOC_OP(loc_near(RUIN_ENTRANCE, 2696, 3283, 0), 1));
    UNTIL(AG->p.y > 9000, 15);
    DV_TRY(go(2700, 9688, 0, 1));
    DV_TRY(LOC_OP(loc_near(HIDDEN_WALL, 2701, 9688, 0), 1));
    if (AG->p.x > 2500) {
        DV_TRY(LOC_OP(loc_near(HIDDEN_WALL, 2701, 9688, 0), 1));
    }
    UNTIL(AG->p.x < 2400 && AG->p.y > 5000 && AG->p.y < 5200, 20);
    return 1;
}

static int smn_walk_to_doors(void) {
    DV_TRY(go(2320, 5090, 0, 2));
    DV_TRY(go(2312, 5067, 0, 2));
    DV_TRY(go(2335, 5096, 0, 2));
    DV_TRY(go(2351, 5095, 0, 1));
    return 1;
}

static int goal_slug_menace(void) {
    enum {
        Q = OSRS_QUEST_SLUGMENACE,
        TIFFY = 4687,
        ONIALL = 6242,
        HOBB = 6243,
        MALEDICT = 6244,
        LOVECRAFT = 4789,
        HOLGART = 5071,
        JEB_LAND = 6252,
        JEB_PLAT = 6241,
        BAILEY = 5066,
        JORRAL = 3490,
        PRINCE = 4797,
        DESK = 18224,
        CAVE_EXIT = 18412,
        DOORS = 18413,
    };
    if (qdone(Q)) return 1;
    DV_TRY(q_sea_slug());
    DV_TRY(train_slayer(26));
    DV_TRY(goal_wanted());
    DV_TRY(train_crafting(30));
    DV_TRY(train_runecraft(30));
    DV_TRY(train_thieving(30));
    DV_TRY(train_prayer(20));
    DV_TRY(prepare(45, "trout", 0));
    DV_TRY(earn(35000));
    CUR_Q = Q;

    /* Grab Commorb from bank if banked, keep coins. */
    uint16_t orb_v1 = O("wanted_crystal_ball"), orb_v2 = O("slug2_crystal_ball");
    DV_TRY(bank_all_but(NULL));
    if (banked(orb_v1)) DV_TRY(bank_withdraw(orb_v1, WE_AMT_1));
    if (banked(orb_v2)) DV_TRY(bank_withdraw(orb_v2, WE_AMT_1));
    close_modal();

    /* Start The Slug Menace at Sir Tiffy -> Commorb v2 (stage 1). */
    STEP("SMN: start at Sir Tiffy Cashien",
         TALK(TIFFY, "Do you have any jobs for me yet?", "Yes.") && qvar(Q) == 1 && held(orb_v2));

    /* Witchaven: O'Niall -> Holgart, Maledict, Hobb + scan -> report to O'Niall (stage 3). */
    STEP("SMN: talk to Col. O'Niall",
         TALK(ONIALL, "That's enough for now.") && qvar(Q) == 2);
    STEP("SMN: talk to Holgart", TALK(HOLGART));
    STEP("SMN: talk to Brother Maledict", TALK(MALEDICT, "That's enough for now."));
    STEP("SMN: talk to Mayor Hobb", TALK(HOBB, "I'm here to relax.", "Nothing at the moment thanks."));
    DV_TRY(go(2710, 3292, 0, 2));
    DV_TRY(inv_op(orb_v2, 1));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 10);
    STEP("SMN: scan Mayor Hobb with Commorb v2", converse(OPTS(NULL)));
    STEP("SMN: report to Col. O'Niall -> investigate shrine", TALK(ONIALL) && qvar(Q) == 3);

    /* Witchaven Dungeon secret section: approach & scan Imposing Doors, pick up Dead sea slug. */
    uint16_t keep_d[] = {orb_v2, 0};
    DV_TRY(bank_except(keep_d));
    DV_TRY(food(10));
    STEP("SMN: enter Witchaven Dungeon secret section", smn_enter_secret_dungeon());
    STEP("SMN: walk to Imposing Doors", smn_walk_to_doors());
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || qvar(Q) == 4, 15);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    DV_TRY(expect(qvar(Q) == 4, "SMN: did not advance to stage 4 at Imposing Doors"));
    DV_TRY(inv_op(orb_v2, 1));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 10);
    STEP("SMN: scan Imposing Doors -> Door transcription",
         converse(OPTS(NULL)) && qvar(Q) == 5 && held(O("slug2_transcript")));
    STEP("SMN: pick up Dead sea slug", take(O("slug2_seaslug_young"), 10) && held(O("slug2_seaslug_young")));
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    DV_TRY(home_teleport());

    /* Jorral translates Door transcription -> Savant Mother Mallum briefing (stage 7). */
    STEP("SMN: Jorral translates Door transcription",
         TALK(JORRAL, "Translations") && qvar(Q) == 7);

    /* Report Mother Mallum to O'Niall (stage 8) -> possessed Maledict (stage 9). */
    STEP("SMN: report Mother Mallum to O'Niall", TALK(ONIALL) && qvar(Q) == 8);
    STEP("SMN: talk to possessed Brother Maledict", TALK(MALEDICT) && qvar(Q) == 9);

    /* Collect Page 1 (desk), Page 2 (Lovecraft), Fragments 1-3 (possessed O'Niall). */
    uint16_t keep_p[] = {orb_v2, O("slug2_seaslug_young"), 0};
    DV_TRY(bank_except(keep_p));
    DV_TRY(get(O("swamppaste"), 1));
    STEP("SMN: search Mayor Hobb's desk for Page 1",
         go(2709, 3293, 0, 1) && LOC_OP(loc_near(DESK, 2708, 3294, 0), 1) && held(O("slug2_page1")));
    STEP("SMN: get Page 2 from Ezekial Lovecraft", TALK(LOVECRAFT) && held(O("slug2_page2")));
    STEP("SMN: get 3 torn fragments from possessed O'Niall",
         TALK(ONIALL) && held(O("slug2_page4a")) && held(O("slug2_page4b")) && held(O("slug2_page4c")));

    /* Swamp paste rejected by Savant (stage 10) -> Jeb to Fishing Platform -> Bailey makes glue -> glue Page 3 (stage 11). */
    DV_TRY(use_on_item(O("swamppaste"), O("slug2_page4a")));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 10);
    STEP("SMN: Savant rejects swamp paste", converse(OPTS(NULL)) && qvar(Q) == 10);
    STEP("SMN: sail to Fishing Platform via Jeb", TALK(JEB_LAND) && AG->p.x >= 2760 && AG->p.x <= 2800);
    STEP("SMN: Bailey cooks Dead sea slug into glue",
         TALK(BAILEY) && held(O("slug2_slug_paste")));
    STEP("SMN: return to Witchaven via Jeb", TALK(JEB_PLAT, "Okay, let's go back.") && AG->p.x <= 2740);
    DV_TRY(use_on_item(O("slug2_slug_paste"), O("slug2_page4a")));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || qvar(Q) == 11, 15);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    DV_TRY(expect(qvar(Q) == 11 && held(O("slug2_page3")), "SMN: Page 3 not glued"));

    /* Shape & empower all 5 runes at Air, Water, Earth, Fire, Mind altars. */
    static const struct { const char* tali; const char* page; int op; const char* blank; const char* emp; } RUNES[5] = {
        {"air_talisman", "slug2_page1", 3, "slug2_rune_air_blank", "slug2_rune_air"},
        {"mind_talisman", "slug2_page3", 2, "slug2_rune_mind_blank", "slug2_rune_mind"},
        {"water_talisman", "slug2_page2", 3, "slug2_rune_water_blank", "slug2_rune_water"},
        {"earth_talisman", "slug2_page1", 2, "slug2_rune_earth_blank", "slug2_rune_earth"},
        {"fire_talisman", "slug2_page2", 2, "slug2_rune_fire_blank", "slug2_rune_fire"},
    };
    const WsoIndex* ox = W->skill->other->ix;
    for (int r = 0; r < 5; r++) {
        uint16_t keep_r[] = {orb_v2, O("slug2_page1"), O("slug2_page2"), O("slug2_page3"), O("chisel"),
                             O("slug2_rune_air"), O("slug2_rune_mind"), O("slug2_rune_water"), O("slug2_rune_earth"), O("slug2_rune_fire"), 0};
        DV_TRY(bank_except(keep_r));
        uint16_t tali = O(RUNES[r].tali), page = O(RUNES[r].page), blank = O(RUNES[r].blank), emp = O(RUNES[r].emp);
        DV_TRY(get(O("chisel"), 1) && get(tali, 1) && get(O("blankrune_high"), 10));
        const SkillRuins* ru = NULL;
        for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++)
            if (SKILL_RUINS[i].talisman == tali) ru = &SKILL_RUINS[i];
        DV_TRY(expect(ru != NULL, "SMN: missing SKILL_RUINS entry"));
        WorldLoc ruins = loc_near(ru->ruins_loc, tx(ru->exit), ty(ru->exit), 0);
        DV_TRY(go(tx(ruins.tile), ty(ruins.tile), 0, 3));
        wait_idle(10);
        DV_TRY(use_on_loc(tali, ruins));
        UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->enter), ty(ru->enter)) <= 3, 20);
        WorldLoc altar = {.src = WORLD_NONE32}, portal = {.src = WORLD_NONE32};
        for (int k = 0; k < OA->n_loc; k++) {
            WorldLoc l = {OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
            if (ox->def_rc[l.def * WSO_RC_ROWS] != WORLD_NONE16) altar = l;
            if (ox->def_portal[l.def] != 0xFF) portal = l;
        }
        DV_TRY(expect(altar.src != WORLD_NONE32 && portal.src != WORLD_NONE32, "SMN: altar or portal not in view"));
        for (int tries = 0; tries < 20 && !held(emp); tries++) {
            if (!held(blank)) {
                if (!held(O("blankrune_high"))) break;
                DV_TRY(inv_op(page, RUNES[r].op));
                ticks(2);
            }
            if (held(blank)) {
                DV_TRY(use_on_loc(blank, altar));
                UNTIL(!held(blank), 25);
            }
        }
        DV_TRY(expect(held(emp), "SMN: failed to empower quest rune"));
        click(loc_class(portal, ox->def_portal_op[portal.def]));
        UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->exit), ty(ru->exit)) <= 3, 20);
    }

    /* Fight Slug Prince in Witchaven Dungeon lair -> Mother Mallum cutscene + Falador Park emergency teleport. */
    uint16_t keep_b[] = {orb_v2, O("slug2_rune_air"), O("slug2_rune_mind"), O("slug2_rune_water"), O("slug2_rune_earth"), O("slug2_rune_fire"), 0};
    DV_TRY(bank_except(keep_b));
    DV_TRY(food(15));
    STEP("SMN: return to Imposing Doors with 5 empowered runes", smn_enter_secret_dungeon() && smn_walk_to_doors());
    WorldLoc doors = loc_near(DOORS, 2348, 5093, 0);
    for (int r = 0; r < 5; r++) {
        uint16_t emp = O(RUNES[r].emp);
        DV_TRY(use_on_loc(emp, doors));
        UNTIL(!held(emp) || AG->modal == WORLD_MODAL_DIALOG, 25);
        if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    }
    DV_TRY(expect(qvar(Q) == 12 && owned(PRINCE) != WORLD_NONE32, "SMN: Slug Prince did not spawn"));
    STEP("SMN: defeat Slug Prince with melee", kill_owned(PRINCE));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || qvar(Q) == 13, 30);
    if (AG->modal == WORLD_MODAL_DIALOG) DV_TRY(converse(OPTS(NULL)));
    DV_TRY(expect(qvar(Q) == 13, "SMN: did not advance to stage 13 after Slug Prince"));

    /* Turn in to Sir Tiffy -> quest complete, buy Proselyte harness m from Sir Tiffy's shop, unpack & wear it! */
    uint32_t craft0 = AG->p.xp_tenths[OSRS_SKILL_CRAFTING];
    uint32_t rc0 = AG->p.xp_tenths[OSRS_SKILL_RUNECRAFT];
    uint32_t thiev0 = AG->p.xp_tenths[OSRS_SKILL_THIEVING];
    STEP("SMN: report to Sir Tiffy -> quest complete",
         TALK(TIFFY, "Slug Menace.") && qdone(Q) &&
             AG->p.xp_tenths[OSRS_SKILL_CRAFTING] == craft0 + 35000 &&
             AG->p.xp_tenths[OSRS_SKILL_RUNECRAFT] == rc0 + 35000 &&
             AG->p.xp_tenths[OSRS_SKILL_THIEVING] == thiev0 + 35000 &&
             world_quest_unlock_open(W, AI, OSRS_QUEST_UNLOCK_PROSELYTE_ARMOUR));

    DV_TRY(bank_all_but(NULL));
    if (banked(O("coins"))) DV_TRY(bank_withdraw(O("coins"), WE_AMT_ALL));
    close_modal();
    if (coins() < 25000) DV_TRY(earn(25000 - coins()));
    STEP("SMN: open Sir Tiffy's Proselyte Temple Knight Armoury",
         TALK(TIFFY, "Can I buy some armour?") && AG->modal == WORLD_MODAL_SHOP);
    int line = shop_line(O("basic_tk_pack_orange"));
    DV_TRY(expect(line >= 0 && mask()[WMASK_IFACE + WIF_WIN + line], "SMN: Proselyte harness m missing from shop"));
    act[WHEAD_IFACE] = WIF_WIN + line, act[WHEAD_COUNT] = WE_AMT_1 + 1;
    tick();
    close_modal();
    DV_TRY(expect(held(O("basic_tk_pack_orange")), "SMN: did not receive Proselyte harness m from shop"));
    DV_TRY(inv_op(O("basic_tk_pack_orange"), 1));
    UNTIL(held(O("basic_tk_rank2_helm")), 5);
    STEP("SMN: equip full Proselyte armour",
         held(O("basic_tk_rank2_helm")) && held(O("basic_tk_rank2_body")) && held(O("basic_tk_rank2_legs")) &&
             wear(O("basic_tk_rank2_helm")) && wear(O("basic_tk_rank2_body")) && wear(O("basic_tk_rank2_legs")));
    return 1;
}

static int cfv_train_smithing(int level) {
    if (AG->p.base[OSRS_SKILL_SMITHING] >= level) return 1;
    DV_TRY(q_knights_sword());
    if (AG->p.base[OSRS_SKILL_SMITHING] >= level) return 1;
    uint16_t hammer = O("hammer"), bar = O("bronze_bar"), body = O("bronze_platebody");
    const uint16_t keep[] = {hammer, 0};
    DV_TRY(bank_except(NULL));
    while (AG->p.base[OSRS_SKILL_SMITHING] < level) {
        if (held(bar) < 5) {
            DV_TRY(bank_except(keep));
            if (banked(bar) < 25) DV_TRY(get(bar, 1000));
            if (!held(hammer)) DV_TRY(get(hammer, 1));
            DV_TRY(bank_withdraw(bar, WE_AMT_ALL));
            close_modal();
        }
        WorldLoc anvil = sk_facility(SKILL_FACILITY_ANVIL, 0);
        if (anvil.src == WORLD_NONE32) return dv_fail("no anvil");
        DV_TRY(sk_make_at(anvil, bar, body));
    }
    return bank_except(NULL);
}

static int cfv_locker_take(uint32_t closed_id, uint32_t open_id, int lx, int ly, const char* opt) {
    WorldLoc cl = loc_near(closed_id, lx, ly, 0);
    WorldLoc op = world_loc_find(W, cl.tile, osrs_world_def_of_cache_id(W->s, open_id), cl.shape_angle);
    if (op.src == WORLD_NONE32) {
        DV_TRY(loc_op(cl, 1, OPTS()));
        ticks(2);
        op = world_loc_find(W, cl.tile, osrs_world_def_of_cache_id(W->s, open_id), cl.shape_angle);
        if (op.src == WORLD_NONE32) return dv_fail("locker %u did not open", closed_id);
    }
    return loc_op(op, 1, OPTS(opt));
}

static int cfv_swing(int to_enemy) {
    enum { NET_UP = 11310, SAIL = 11297, LADDER_UP = 11308, LADDER_DOWN = 11309,
           REPAIR_LOCKER = 11246, REPAIR_LOCKER_OPEN = 11247 };
    int target_x = to_enemy ? 1824 : 1815;
    for (int k = 0; k < 10; k++) {
        upkeep();
        if (!held(O("rope"))) {
            if (to_enemy) {
                DV_TRY(QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0);
                DV_TRY(cfv_locker_take(REPAIR_LOCKER, REPAIR_LOCKER_OPEN, 1814, 4832, "Rope"));
                DV_TRY(QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1);
            } else {
                DV_TRY(go(1822, 4827, 1, 1) && take(O("rope"), 10));
            }
        }
        if (to_enemy) {
            DV_TRY(QLOC(NET_UP, 1816, 4831, 1, 1) && AG->plane == 2);
            DV_TRY(use_on_loc(O("rope"), loc_near(SAIL, 1816, 4830, 2)));
        } else {
            DV_TRY(QLOC(NET_UP, 1823, 4834, 1, 1) && AG->plane == 2);
            DV_TRY(use_on_loc(O("rope"), loc_near(SAIL, 1821, 4835, 2)));
        }
        wait_idle(20);
        UNTIL(AG->plane == 1, 10);
        if (AG->plane == 1 && AG->p.x == target_x) return 1;
    }
    return dv_fail("rope swing to %s failed after 10 tries (at %d,%d,%d)", to_enemy ? "enemy" : "adventurous", AG->p.x, AG->p.y, AG->plane);
}

static int goal_cabin_fever(void) {
    enum {
        Q = OSRS_QUEST_CABINFEVER,
        TEACH_PUB = 4011, TEACH_PORT_SHIP = 4013, TEACH_BATTLE = 4014,
        TEACH_MLH_PUB = 4015, TEACH_MLH_SHIP = 4016,
        GANGPLANK_ON = 11209, GANGPLANK_MLH_ON = 11211, GANGPLANK_MLH_OFF = 11212,
        CANNON_MULTI = 11213, HOLE1 = 11221, HOLE2 = 11222, HOLE3 = 11223,
        CRATE = 11227, CHEST = 11230, BARREL = 11233, STORAGE = 11236,
        ENEMY_BARREL = 11237, ENEMY_FUSE = 11241, OUR_BARREL = 11245,
        REPAIR_LOCKER = 11246, REPAIR_LOCKER_OPEN = 11247, GUN_LOCKER = 11248, GUN_LOCKER_OPEN = 11249,
        LADDER_UP = 11308, LADDER_DOWN = 11309,
        CAVE_ENTER = 3650, CAVE_EXIT = 5553,
    };
    if (qdone(Q)) return 1;
    DV_TRY(train(OSRS_SKILL_RANGED, 40));
    DV_TRY(unwear(O("shortbow")) && unwear(O("bronze_arrow")) && bank_except(NULL));
    DV_TRY(q_pirates_treasure());
    DV_TRY(goal_rum_deal());
    DV_TRY(home_teleport() && bank_except(NULL));
    DV_TRY(train(OSRS_SKILL_AGILITY, 42) && train(OSRS_SKILL_CRAFTING, 45) && cfv_train_smithing(50));
    DV_TRY(ecto_tokens(5, 1, 0));
    DV_TRY(home_teleport() && armour_up() && best_scimitar() && bank_except(NULL));
    DV_TRY(ge_get(O("shark"), 6) && get(O("ectotoken"), 2));
    uint16_t amulet = O("amulet_of_ghostspeak");
    if (!wearing(amulet)) DV_TRY(get(amulet, 1) && wear(amulet));
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
    DV_TRY(to_morytania());
    STEP("CFV: enter Port Phasmatys", ga_barrier(1));
    retaliate(0);

    /* Start quest with Bill Teach in The Green Ghost inn, board The Adventurous, set sail into battle. */
    STEP("CFV: start with Bill Teach",
         go(3679, 3495, 0, 2) &&
             QTALK(TEACH_PUB, "Yes, I've always wanted to be a pirate!", "Yes, I am a man of my word.") && qvar(Q) == 10);
    STEP("CFV: board The Adventurous",
         QLOC(GANGPLANK_ON, 3710, 3496, 0, 1) && AG->plane == 1);
    STEP_WAIT("CFV: set sail into battle",
              QTALK(TEACH_PORT_SHIP, "Let's go Cap'n!"),
              qvar(Q) == 30 && AG->plane == 1 && AG->p.x == 1814 && AG->p.y == 4835);

    /* Bottom deck: take ship tinderbox, 6 ropes from Repair Locker, 1 fuse from Gun Locker. */
    STEP("CFV: descend to bottom deck", QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0);
    STEP("CFV: take ship tinderbox", go(1814, 4825, 0, 1) && take(O("tinderbox"), 20) && held(O("tinderbox")));
    for (int k = 0; k < 6; k++) STEP("CFV: take rope", cfv_locker_take(REPAIR_LOCKER, REPAIR_LOCKER_OPEN, 1814, 4832, "Rope"));
    STEP("CFV: take fuse", cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Fuse") && held(O("fever_fuse")));

    /* Swing to enemy ship, fuse & light enemy gunpowder barrel, swing back. */
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    upkeep();
    STEP("CFV: climb up and swing to enemy ship",
         QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1 && cfv_swing(1));
    STEP_WAIT("CFV: fuse and light enemy barrel",
              QUSE_LOC(O("fever_fuse"), ENEMY_BARREL, 1822, 4831, 1) &&
                  QUSE_LOC(O("tinderbox"), ENEMY_FUSE, 1823, 4831, 1),
              qvar(Q) == 40);
    STEP("CFV: swing back to The Adventurous", cfv_swing(0));
    dv_prayer = -1;
    upkeep();
    STEP("CFV: report cannon destroyed", QTALK(TEACH_BATTLE) && qvar(Q) == 50);

    /* Repair all 3 hull leaks. */
    STEP("CFV: descend for leak supplies", QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0);
    const char* repair_picks[] = {"Hammer", "Tacks", "Tacks", "Tacks", "Repair planks", "Repair planks", "Repair planks",
                                  "Swamp paste", "Swamp paste", "Swamp paste"};
    for (int k = 0; k < 10; k++) STEP("CFV: take repair supply", cfv_locker_take(REPAIR_LOCKER, REPAIR_LOCKER_OPEN, 1814, 4832, repair_picks[k]));
    const int hole_y[3] = {4834, 4832, 4830};
    const uint32_t holes[3] = {HOLE1, HOLE2, HOLE3};
    for (int h = 0; h < 3; h++) {
        STEP("CFV: fill and waterproof hull leak",
             QLOC(holes[h], 1816, hole_y[h], 0, 1) && QLOC(holes[h], 1816, hole_y[h], 0, 1));
    }
    STEP("CFV: report hull leaks repaired",
         qvar(Q) == 60 && QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1 &&
             QTALK(TEACH_BATTLE) && qvar(Q) == 70);

    /* Swing to enemy ship, plunder 10 loads from enemy hold, swing back and store. */
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    upkeep();
    STEP("CFV: swing to enemy ship and descend to hold",
         cfv_swing(1) && QLOC(LADDER_DOWN, 1824, 4829, 1, 1) && AG->plane == 0);
    STEP("CFV: first plunder sweep (6 loads)",
         QLOC(CHEST, 1823, 4840, 0, 1) && QLOC(CRATE, 1824, 4841, 0, 1) &&
             QLOC(BARREL, 1825, 4840, 0, 1) && held(O("fever_plunder")) == 6);
    for (int w = 0; w < 105; w++) {
        upkeep();
        tick();
    }
    STEP("CFV: second plunder sweep (10 loads)",
         QLOC(CHEST, 1823, 4840, 0, 1) && QLOC(BARREL, 1825, 4840, 0, 1) && held(O("fever_plunder")) == 10);
    STEP("CFV: return with plunder and deposit in storage",
         QLOC(LADDER_UP, 1824, 4829, 0, 1) && AG->plane == 1 && cfv_swing(0) &&
             QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0 &&
             QLOC(STORAGE, 1815, 4824, 0, 2) && qvar(Q) == 80);
    dv_prayer = -1;
    upkeep();
    STEP("CFV: report plunder to Bill",
         QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1 &&
             QTALK(TEACH_BATTLE) && qvar(Q) == 90);

    /* Repair broken cannon barrel. */
    STEP("CFV: take cannon barrel and repair cannon",
         QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0 &&
             cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Cannon barrel") &&
             QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1 &&
             QLOC(CANNON_MULTI, 1816, 4833, 1, 1) && qvar(Q) == 100);
    STEP("CFV: canister instructions from Bill", QTALK(TEACH_BATTLE) && qvar(Q) == 110);

    /* Fire canister shot until enemy crew is hit. */
    for (int tries = 0; tries < 20 && qvar(Q) == 110; tries++) {
        if (!held(O("fever_cannon_prod")) || !held(O("fever_cannister")) || !held(O("fever_fuse"))) {
            STEP("CFV: restock canister supplies", QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0);
            if (!held(O("fever_cannon_prod"))) STEP("CFV: take ramrod", cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Ramrod"));
            while (held(O("fever_cannister")) < 4) STEP("CFV: take canister", cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Canister"));
            while (held(O("fever_fuse")) < 4) STEP("CFV: take fuse", cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Fuse"));
            STEP("CFV: climb up to cannon", QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1);
        }
        if (tries > 0) STEP("CFV: clean cannon", QUSE_LOC(O("fever_cannon_prod"), CANNON_MULTI, 1816, 4833, 1));
        STEP("CFV: load and fire canister",
             QLOC(OUR_BARREL, 1817, 4832, 1, 1) &&
                 QUSE_LOC(O("fever_gunpowder"), CANNON_MULTI, 1816, 4833, 1) &&
                 QUSE_LOC(O("fever_cannon_prod"), CANNON_MULTI, 1816, 4833, 1) &&
                 QUSE_LOC(O("fever_cannister"), CANNON_MULTI, 1816, 4833, 1) &&
                 QUSE_LOC(O("fever_fuse"), CANNON_MULTI, 1816, 4833, 1) &&
                 QLOC(CANNON_MULTI, 1816, 4833, 1, 1));
    }
    STEP("CFV: sinking orders from Bill", qvar(Q) == 120 && QTALK(TEACH_BATTLE) && qvar(Q) == 130);

    /* Fire cannonballs until enemy ship sinks and quest completes on Mos Le'Harmless. */
    for (int tries = 0; tries < 30 && !qdone(Q); tries++) {
        if (!held(O("fever_cannon_ball")) || !held(O("fever_fuse"))) {
            STEP("CFV: restock cannonball supplies", QLOC(LADDER_DOWN, 1815, 4836, 1, 1) && AG->plane == 0);
            while (held(O("fever_cannon_ball")) < 4) STEP("CFV: take cannonball", cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Cannon ball"));
            while (held(O("fever_fuse")) < 4) STEP("CFV: take fuse", cfv_locker_take(GUN_LOCKER, GUN_LOCKER_OPEN, 1816, 4833, "Fuse"));
            STEP("CFV: climb up for cannonballs", QLOC(LADDER_UP, 1815, 4836, 0, 1) && AG->plane == 1);
        }
        STEP("CFV: clean, load, and fire cannonball",
             QUSE_LOC(O("fever_cannon_prod"), CANNON_MULTI, 1816, 4833, 1) &&
                 QLOC(OUR_BARREL, 1817, 4832, 1, 1) &&
                 QUSE_LOC(O("fever_gunpowder"), CANNON_MULTI, 1816, 4833, 1) &&
                 QUSE_LOC(O("fever_cannon_prod"), CANNON_MULTI, 1816, 4833, 1) &&
                 QUSE_LOC(O("fever_cannon_ball"), CANNON_MULTI, 1816, 4833, 1) &&
                 QUSE_LOC(O("fever_fuse"), CANNON_MULTI, 1816, 4833, 1) &&
                 QLOC(CANNON_MULTI, 1816, 4833, 1, 1));
        for (int c = 0; c < 4 && (AG->modal == WORLD_MODAL_DIALOG || busy()); c++) {
            converse(OPTS());
            wait_idle(20);
        }
    }
    STEP("CFV: quest complete on Mos Le'Harmless with Book o' Piracy",
         qdone(Q) && AG->plane == 0 && AG->p.x == 3667 && AG->p.y == 2981 && held(O("fever_piracy_book")));

    /* Post-quest: claim 10k gp, verify Cave Horror cave entry & exit, verify Bill Teach ferry both ways. */
    uint32_t coins0 = held(O("coins"));
    STEP("CFV: claim 10,000 gp from Bill Teach",
         QTALK(TEACH_MLH_PUB) && held(O("coins")) == coins0 + 10000);
    STEP("CFV: enter and exit Mos Le'Harmless Cave",
         go(3749, 2973, 0, 2) && LOC_OP(loc_near(CAVE_ENTER, 3748, 2973, 0), 1) && AG->p.y > 9000 &&
             LOC_OP(loc_near(CAVE_EXIT, 3749, 9373, 0), 1) && AG->p.y < 3100);
    STEP_WAIT("CFV: ferry to Port Phasmatys and back via Bill Teach",
              go(3684, 2953, 0, 2) && QLOC(GANGPLANK_MLH_ON, 3684, 2952, 0, 1) && AG->plane == 1 &&
                  NPC_OP(spawn_near(TEACH_MLH_SHIP, 3683, 2948, 1), 3),
              AG->plane == 1 && AG->p.x == 3712 && AG->p.y == 3496);
    STEP_WAIT("CFV: ferry back to Mos Le'Harmless",
              QTALK(TEACH_PORT_SHIP, "Yes Cap'n, I'd like a lift."),
              AG->plane == 1 && AG->p.x == 3684 && AG->p.y == 2950);
    STEP("CFV: disembark at Mos Le'Harmless",
         QLOC(GANGPLANK_MLH_OFF, 3684, 2951, 1, 1) && AG->plane == 0 && AG->p.x == 3684 && AG->p.y == 2953);
    retaliate(1);
    return expect(qdone(Q) && held(O("fever_piracy_book")), "Cabin Fever not completed with Book o' Piracy");
}

static int iam_to_hollows_hideout(void) {
    enum { TRAPDOOR = 5055, FALSE_WALL = 5052, CAVE = 5046 };
    DV_TRY(pip_mausoleum() && to_morytania());
    DV_TRY(QLOC(TRAPDOOR, 3495, 3464, 0, 1) && AG->p.x == 3477 && AG->p.y == 9845);
    DV_TRY(go(3480, 9837, 0, 0) && click(loc_class(loc_near(FALSE_WALL, 3480, 9837, 0), 1)) &&
           (dv_settle(), AG->p.x == 3480 && AG->p.y == 9836));
    return QLOC(CAVE, 3492, 9823, 0, 1) && AG->p.x == 3505 && AG->p.y == 9832;
}

static int iam_hollows_to_mortton(void) {
    enum { CAVE = 5046, DOORS_OUT = 5056, BRIDGE_TREE = 5003, BOAT_HOLLOWS = 6970 };
    if (AG->p.y > 9000 && AG->p.x >= 3503) DV_TRY(QLOC(CAVE, 3505, 9831, 0, 1) && AG->p.x == 3492 && AG->p.y == 9824);
    if (AG->p.y > 9000) DV_TRY(QLOC(DOORS_OUT, 3500, 9812, 0, 1) && AG->p.x == 3509 && AG->p.y == 3449);
    DV_TRY(QLOC(BRIDGE_TREE, 3502, 3431, 0, 1) && AG->p.x == 3502 && AG->p.y == 3425);
    return LOC_OP(loc_near(BOAT_HOLLOWS, 3498, 3377, 0), 1) && AG->p.x == 3522 && AG->p.y == 3285;
}

static int iam_canifis_to_mortton(void) {
    enum { TRAPDOOR = 5055, FALSE_WALL = 5052 };
    DV_TRY(pip_mausoleum() && to_morytania());
    DV_TRY(QLOC(TRAPDOOR, 3495, 3464, 0, 1) && AG->p.x == 3477 && AG->p.y == 9845);
    DV_TRY(go(3480, 9837, 0, 0) && click(loc_class(loc_near(FALSE_WALL, 3480, 9837, 0), 1)) &&
           (dv_settle(), AG->p.x == 3480 && AG->p.y == 9836));
    return iam_hollows_to_mortton();
}

static int iam_mortton_to_hollows_cave(void) {
    enum { BOAT_MORTTON = 6969, BRIDGE_TREE = 5003, DOORS_IN = 5060, CAVE = 5046 };
    DV_TRY(QLOC(BOAT_MORTTON, 3523, 3284, 0, 2) && AG->p.x == 3498 && AG->p.y == 3380);
    DV_TRY(QLOC(BRIDGE_TREE, 3502, 3426, 0, 1) && AG->p.x == 3502 && AG->p.y == 3432);
    DV_TRY(LOC_OP(loc_near(DOORS_IN, 3510, 3447, 0), 1) && AG->p.y > 9000);
    return QLOC(CAVE, 3492, 9823, 0, 1) && AG->p.x == 3505 && AG->p.y == 9832;
}

static int iam_enter_burgh(void) {
    enum { GATE_L = 12816 };
    if (AG->p.y <= 3243 && AG->p.y >= 3190 && AG->p.x >= 3470 && AG->p.x <= 3540) return 1;
    DV_TRY(go(3485, 3245, 0, 1));
    return LOC_OP(loc_near(GATE_L, 3485, 3244, 0), 1) && AG->p.y <= 3243;
}

static int iam_exit_burgh(void) {
    enum { GATE_L = 12816 };
    if (AG->p.y >= 3244) return 1;
    DV_TRY(go(3485, 3243, 0, 1));
    return LOC_OP(loc_near(GATE_L, 3485, 3244, 0), 1) && AG->p.y >= 3244;
}

/** In Aid of the Myreque from a fresh account: In Search of the Myreque, Crafting 25, Mining 15, Magic 7 -> Veliaf -> Florin food chest ->
    Burgh de Rott inn wall & 3 cellar rubble loads -> Ivandis plaque -> Razvan -> Aurel store roof, wall & stocked crate -> Burgh de Rott
    Bank repaired & opened with Cornelius -> Burgh de Rott Furnace repaired & lit -> defeat Gadderanks & two Vampyre Juvinates with blessed
    silver sickle (Gadderhammer & Guthix balance unlocked) -> relocate Myreque & escort Ivan Strom to Paterdomus -> Drezel library key ->
    The Sleeping Seven -> Ivandis Tomb rod mould -> cast Silvthrill rod at Burgh de Rott Furnace -> Lvl-1 Enchant -> sanctify at Paterdomus
    well into Rod of Ivandis (10) -> Veliaf in Burgh de Rott cellar -> quest complete. */
static int goal_in_aid_of_the_myreque(void) {
    enum {
        Q = OSRS_QUEST_INAIDOFTHEMYREQUE,
        VELIAF_OLD = 9620, POLMAFI_OLD = 9628, IVAN_OLD = 9630,
        FLORIN = 4454, RAZVAN = 4468, AUREL = 4445, CORNELIUS_PRE = 6214,
        GADDERANKS_MULTI = 6218, VELIAF_STORE_MULTI = 4479,
        GADDERANKS_ATK = 4484, JUVE1_ATK = 4486, JUVE2_ATK = 4487, GADDERANKS_WOUNDED = 4485,
        ESCORT_JUVE1 = 4442, DREZEL = 9805, VELIAF_BURGH = 8277,
        FOOD_CHEST = 12736, INN_CLIMB = 12737, INN_WALL = 12738, INN_TRAPDOOR = 12743,
        RUBBLE_1 = 12812, RUBBLE_4 = 12815, OUTSIDE_RUBBLE = 12749, CELLAR_LADDER = 12779, PLAQUE = 12750,
        LADDER_STORE_UP = 12780, LADDER_STORE_DOWN = 12781, STORE_ROOF = 12751, STORE_WALL = 12752,
        BANK_BOOTH = 12759, BANK_WALL = 12760, FURNACE = 12805,
        KEYHOLE = 12765, LIB_TRAPDOOR = 12762, LIB_LADDER = 12764, BOOKCASE_IV = 12767,
        TOMB_BOARDS = 12772, TOMB_ENTER = 12770, TOMB_EXIT = 12771, COFFIN = 12802, WELL = 3485,
    };
    if (qdone(Q)) return 1;
    DV_TRY(goal_in_search_of_the_myreque());
    DV_TRY(train(OSRS_SKILL_CRAFTING, 25));
    DV_TRY(train(OSRS_SKILL_MINING, 15));
    DV_TRY(train(OSRS_SKILL_MAGIC, 7));
    DV_TRY(prepare(50, NULL, 0));
    DV_TRY(armour_up());

    /* Trip 1: start with Veliaf, feed Florin, clear inn wall & cellar rubble, read plaque, repair store roof & wall, collect crate. */
    DV_TRY(bank_except(NULL));
    DV_TRY(earn(20000));
    DV_TRY(get(O("bread"), 1) && get(O("bronze_pickaxe"), 1) && get(O("spade"), 1) && get(O("bucket_empty"), 1) &&
           get(O("hammer"), 1) && get(O("woodplank"), 5) && get(O("nails"), 20) && get(O("swamppaste"), 2));
    DV_TRY(food(4));
    retaliate(0);
    STEP("IAM: reach Hollows hideout", iam_to_hollows_hideout());
    STEP("IAM: start with Veliaf",
         NPC_OP(spawn_near(VELIAF_OLD, 3506, 9838, 0), 1,
                "Is there anything else I can do to help the Myreque?",
                "Yes, I'll go and see what I can do in Burgh de Rott.") &&
             qvar(Q) == 20);
    STEP("IAM: travel Hollows to Mort'ton", iam_hollows_to_mortton());
    STEP("IAM: donate bread to Burgh de Rott food chest",
         go(3483, 3247, 0, 1) && USE_LOC(O("bread"), loc_near(FOOD_CHEST, 3483, 3246, 0)) && qvar(Q) == 40);
    STEP("IAM: enter Burgh de Rott gates", iam_enter_burgh());
    STEP("IAM: talk to Florin", NPC_OP(spawn_near(FLORIN, 3483, 3243, 0), 1) && qvar(Q) == 60);
    STEP("IAM: climb into ruined inn and clear collapsed wall",
         go(3491, 3229, 0, 0) && QLOC(INN_CLIMB, 3491, 3230, 0, 1) && AG->p.y == 3231 &&
             USE_LOC(O("bronze_pickaxe"), loc_near(INN_WALL, 3489, 3231, 0)) && qvar(Q) == 80);
    STEP("IAM: open inn trapdoor and descend cellar",
         QLOC(INN_TRAPDOOR, 3490, 3232, 0, 1) && QLOC(INN_TRAPDOOR, 3490, 3232, 0, 1) && AG->plane == 1);
    for (int k = 0; k < 3; k++) {
        WorldLoc r1 = world_loc_find(W, tile_of(3493, 9628, 1), osrs_world_def_of_cache_id(W->s, RUBBLE_1), 10 << 2);
        STEP("IAM: mine cellar rubble", r1.src != WORLD_NONE32 && LOC_OP(r1, 1));
        WorldLoc r4 = world_loc_find(W, tile_of(3493, 9628, 1), osrs_world_def_of_cache_id(W->s, RUBBLE_4), 10 << 2);
        STEP("IAM: scoop cellar rubble into bucket", r4.src != WORLD_NONE32 && LOC_OP(r4, 1) && held(O("burgh_rubble_bucket_1")));
        STEP("IAM: climb up cellar ladder", QLOC(CELLAR_LADDER, 3490, 9632, 1, 1) && AG->plane == 0);
        STEP("IAM: climb out of inn and dump rubble",
             QLOC(INN_CLIMB, 3491, 3230, 0, 1) && AG->p.y == 3229 &&
                 USE_LOC(O("burgh_rubble_bucket_1"), loc_near(OUTSIDE_RUBBLE, 3489, 3227, 0)) && held(O("bucket_empty")));
        STEP("IAM: re-enter inn and cellar",
             QLOC(INN_CLIMB, 3491, 3230, 0, 1) && AG->p.y == 3231 && QLOC(INN_TRAPDOOR, 3490, 3232, 0, 1) && AG->plane == 1);
    }
    STEP("IAM: read Ivandis plaque in cellar", QLOC(PLAQUE, 3494, 9632, 1, 1) && qvar(Q) == 100);
    STEP("IAM: leave cellar and inn",
         QLOC(CELLAR_LADDER, 3490, 9632, 1, 1) && AG->plane == 0 && QLOC(INN_CLIMB, 3491, 3230, 0, 1) && AG->p.y == 3229);
    STEP("IAM: talk to Razvan", NPC_OP(spawn_near(RAZVAN, 3492, 3235, 0), 1) && qvar(Q) == 110);
    STEP("IAM: talk to Aurel", NPC_OP(spawn_near(AUREL, 3517, 3241, 0), 1) && qvar(Q) == 120);
    STEP("IAM: climb store ladder and repair roof",
         LOC_OP(loc_near(LADDER_STORE_UP, 3513, 3238, 0), 1) && AG->plane == 2 &&
             QLOC(STORE_ROOF, 3515, 3240, 2, 1) && LOC_OP(loc_near(LADDER_STORE_DOWN, 3513, 3238, 2), 1) && AG->plane == 0);
    STEP("IAM: repair store wall", QLOC(STORE_WALL, 3517, 3238, 0, 1) && qvar(Q) == 140);
    STEP("IAM: get crate from Aurel", NPC_OP(spawn_near(AUREL, 3517, 3241, 0), 1) && qvar(Q) == 160 && held(O("burgh_generalstore_crate")));

    /* Trip 2: pack crate, repair bank & furnace, defeat Gadderanks & 2 Vampyre Juvinates, escort Ivan Strom, read Sleeping Seven. */
    STEP("IAM: home teleport for crate & bank/furnace supplies", home_teleport());
    const uint16_t keep_crate[] = {O("burgh_generalstore_crate"), O("coins"), 0};
    DV_TRY(bank_except(keep_crate));
    DV_TRY(earn(100));
    DV_TRY(get(O("bronze_axe"), 10) && get(O("tinderbox"), 3) && get(O("mackerel"), 10));
    STEP("IAM: pack bronze axes into crate", use_held("bronze_axe", "burgh_generalstore_crate") && !held(O("bronze_axe")));
    STEP("IAM: pack tinderboxes into crate", use_held("tinderbox", "burgh_generalstore_crate") && !held(O("tinderbox")));
    STEP("IAM: pack mackerel into crate", use_held("mackerel", "burgh_generalstore_crate") && !held(O("mackerel")));
    DV_TRY(bank_except(keep_crate));
    DV_TRY(get(O("woodplank"), 6) && get(O("nails"), 24) && get(O("swamppaste"), 2) && get(O("hammer"), 1) &&
           get(O("steel_bar"), 2) && get(O("coal"), 1) && get(O("tinderbox"), 1));
    uint16_t sickle = O("silver_sickle_blessed"), ppot = O("4doseprayerrestore"), shark = O("shark");
    DV_TRY(banked(sickle) ? bank_withdraw_n(sickle, 1) : get(O("silver_sickle"), 1));
    DV_TRY(banked(ppot) >= 2 ? bank_withdraw_n(ppot, 2) : get(ppot, 2));
    DV_TRY(banked(shark) >= 6 ? bank_withdraw_n(shark, 6) : get(shark, 6));
    DV_TRY(earn(200));
    close_modal();
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] >= AG->p.base[OSRS_SKILL_PRAYER], 10);
    STEP("IAM: return to Burgh de Rott", iam_canifis_to_mortton() && iam_enter_burgh());
    STEP("IAM: deliver stocked crate to Aurel",
         NPC_OP(spawn_near(AUREL, 3517, 3241, 0), 1) && qvar(Q) == 180 && !held(O("burgh_generalstore_crate")));
    STEP("IAM: repair Burgh de Rott Bank booth and wall",
         QLOC(BANK_BOOTH, 3494, 3211, 0, 1) && QLOC(BANK_WALL, 3491, 3211, 0, 1) && qvar(Q) == 200);
    STEP("IAM: recruit Cornelius to run Burgh de Rott Bank",
         NPC_OP(spawn_near(CORNELIUS_PRE, 3496, 3212, 0), 1) && qvar(Q) == 210);
    STEP("IAM: verify Burgh de Rott Bank booth opens bank modal",
         QLOC(BANK_BOOTH, 3494, 3211, 0, 1) && AG->modal == WORLD_MODAL_BANK && (close_modal(), 1));
    STEP("IAM: talk to Razvan about furnace", NPC_OP(spawn_near(RAZVAN, 3492, 3235, 0), 1) && qvar(Q) == 220);
    STEP("IAM: repair, fuel and light Burgh de Rott Furnace",
         QLOC(FURNACE, 3527, 3209, 0, 1) && QLOC(FURNACE, 3527, 3209, 0, 1) && QLOC(FURNACE, 3527, 3209, 0, 1) && qvar(Q) == 230);

    STEP("IAM: wield silver sickle for blood tithe battle", wear(held(sickle) ? sickle : O("silver_sickle")));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("IAM: confront Gadderanks in general store",
         NPC_OP(spawn_near(GADDERANKS_MULTI, 3514, 3241, 0), 1) && qvar(Q) == 240);
    STEP("IAM: defeat Gadderanks and both Vampyre Juvinates",
         kill_owned(GADDERANKS_ATK) && kill_owned(JUVE1_ATK) && kill_owned(JUVE2_ATK) && qvar(Q) == 250);
    dv_prayer = -1;
    STEP("IAM: talk to wounded Gadderanks for Gadderhammer & Guthix balance",
         NPC_OP(owned_spawn(GADDERANKS_WOUNDED), 1) && qvar(Q) == 260 && held(O("gadderanks_warhammer")));
    STEP("IAM: talk to Veliaf in store", NPC_OP(spawn_near(VELIAF_STORE_MULTI, 3515, 3242, 0), 1) && qvar(Q) == 270);

    STEP("IAM: return to Hollows hideout", iam_exit_burgh() && iam_mortton_to_hollows_cave());
    STEP("IAM: Veliaf relocation orders", NPC_OP(spawn_near(VELIAF_OLD, 3506, 9838, 0), 1) && qvar(Q) == 280);
    STEP("IAM: inform Polmafi", NPC_OP(spawn_near(POLMAFI_OLD, 3514, 9838, 0), 1) && qvar(Q) == 290);
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("IAM: start Ivan escort Route 1",
         NPC_OP(spawn_near(IVAN_OLD, 3513, 9843, 0), 1, "Route 1: Short path (fewer, stronger vampyres).") && qvar(Q) == 300);
    STEP("IAM: slay both ambush Vampyre Juvinates",
         kill_owned(ESCORT_JUVE1) && kill_owned(ESCORT_JUVE1) && qvar(Q) == 310 && AG->p.x == 3438 && AG->p.y == 9897);
    dv_prayer = -1;

    STEP("IAM: talk to Drezel for library key",
         NPC_OP(spawn_near(DREZEL, 3440, 9895, 0), 1) && qvar(Q) == 330 && held(O("burgh_key")));
    STEP("IAM: unlock temple library trapdoor and descend",
         USE_LOC(O("burgh_key"), loc_near(KEYHOLE, 3443, 9898, 0)) &&
             LOC_OP(loc_near(LIB_TRAPDOOR, 3441, 9899, 0), 1) && AG->p.x < 3370);
    STEP("IAM: find and read The Sleeping Seven",
         QLOC(BOOKCASE_IV, 3354, 9902, 0, 1) && held(O("burgh_book_sevenwarriors")) &&
             inv_op(O("burgh_book_sevenwarriors"), 1) && (wait_idle(20), qvar(Q) == 350));
    STEP("IAM: climb out of temple library", LOC_OP(loc_near(LIB_LADDER, 3361, 9904, 0), 1) && AG->p.x > 3430);

    /* Trip 3: rod mould from Ivandis's Tomb, cast Silvthrill rod at Burgh de Rott Furnace, Lvl-1 Enchant, dip in Paterdomus well, finish! */
    STEP("IAM: home teleport for Rod of Ivandis crafting kit", home_teleport());
    DV_TRY(bank_except(NULL));
    DV_TRY(get(O("hammer"), 1) && get(O("softclay"), 1) && get(O("silver_bar"), 1) && get(O("mithril_bar"), 1) &&
           get(O("sapphire"), 1) && get(O("cosmicrune"), 2) && get(O("waterrune"), 2) && get(O("rope"), 1));
    DV_TRY(food(4));
    STEP("IAM: enter Myreque cave to Ivandis's Tomb",
         pip_mausoleum() && to_morytania() && QLOC(5055, 3495, 3464, 0, 1) && AG->p.x == 3477 && AG->p.y == 9845 &&
             go(3480, 9837, 0, 0) && click(loc_class(loc_near(5052, 3480, 9837, 0), 1)) && (dv_settle(), AG->p.y == 9836));
    STEP("IAM: pry boards off tomb and enter",
         USE_LOC(O("hammer"), loc_near(TOMB_BOARDS, 3483, 9832, 0)) && QLOC(TOMB_ENTER, 3484, 9832, 0, 1) && AG->p.y == 9876);
    STEP("IAM: press soft clay on Ivandis coffin for rod mould",
         USE_LOC(O("softclay"), loc_near(COFFIN, 3511, 9863, 0)) && qvar(Q) == 370 && held(O("burgh_rod_clay")));
    STEP("IAM: exit Ivandis tomb and travel to Burgh de Rott Furnace",
         QLOC(TOMB_EXIT, 3491, 9877, 0, 1) && AG->p.y == 9832 && iam_hollows_to_mortton() && iam_enter_burgh());
    STEP("IAM: cast Silvthrill rod at Burgh de Rott Furnace",
         sk_make_at(loc_near(FURNACE, 3527, 3209, 0), O("silver_bar"), O("burgh_rod_command1")) && held(O("burgh_rod_command1")));
    wait_idle(10);
    int enc_k = 0;
    for (int b = 0; b < WOBS_SPELLS && !enc_k; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][b];
        int recipe = r == SKILL_NONE16 ? -1 : wso_recipe_row(W, AI, r, O("burgh_rod_command1"));
        if (recipe >= 0 && sk_row_out(&SKILL_ROWS[recipe]) == O("burgh_rod_command2")) enc_k = b + 1;
    }
    STEP("IAM: Lvl-1 Enchant spell ready for Silvthrill rod", enc_k && mask()[WMASK_SPELL + enc_k]);
    act[WHEAD_SPELL] = enc_k;
    tick();
    act[WHEAD_INV] = WACT_INV_USE + inv_slot(O("burgh_rod_command1"));
    tick();
    UNTIL(held(O("burgh_rod_command2")), 10);
    STEP("IAM: Silvthrill rod enchanted", held(O("burgh_rod_command2")));
    STEP("IAM: travel to Paterdomus well and bless Rod of Ivandis (10)",
         home_teleport() && pip_mausoleum() && LOC_OP(loc_near(3445, 3431, 9897, 0), 1) && AG->p.x <= 3431 &&
             USE_LOC(O("burgh_rod_command2"), loc_near(WELL, 3423, 9890, 0)) && qvar(Q) == 410 && held(O("burgh_rod_command_final_10")));
    STEP("IAM: return to Burgh de Rott cellar hideout",
         LOC_OP(loc_near(3445, 3431, 9897, 0), 1) && AG->p.x >= 3432 && iam_canifis_to_mortton() && iam_enter_burgh() &&
             go(3491, 3229, 0, 0) && QLOC(INN_CLIMB, 3491, 3230, 0, 1) && AG->p.y == 3231 &&
             QLOC(INN_TRAPDOOR, 3490, 3232, 0, 1) && AG->plane == 0 && AG->p.y > 9600);
    STEP("IAM: show Rod of Ivandis to Veliaf to complete quest",
         NPC_OP(spawn_near(VELIAF_BURGH, 3494, 9628, 0), 1) && qdone(Q));
    retaliate(1);
    return expect(qdone(Q), "In Aid of the Myreque not complete");
}

/** The Fremennik Isles (quests/fremennik_isles.qst): ferries via Mord/Maria Gunnars, Gjuki/Hrafn/ore, jester spying 1 & 2,
    split logs & bridge repairs 3 & 4, Window & Beard taxes (paying Vanligga's tax), yak-hide curing & crafting, Neitiznot shield,
    10 Frenzied ice trolls, Ice Troll King boss fight, decapitation, Helm of Neitiznot equipped, 2 x 10k combat XP. */
static int goal_fremennik_isles(void) {
    enum {
        Q = OSRS_QUEST_FREMENNIKISLES,
        MORD_REL = 1900, MORD_JAT = 1940, MARIA_REL = 1883, MARIA_NEI = 1882,
        GJUKI = 1897, HRAFN = 1898, SLUG = 1895, MAWNIS = 2979, THAKKRAD = 1881,
        HRING = 1941, FLOSI = 1942, RAUM = 1943, SKULI = 1944, KEEPA = 1945, VANLIGGA = 1990,
        BORK = 5827, KING = 5822,
        CHEST_CLOSED = 21299, CHEST_OPEN = 21300, STUMP = 21305,
        B1_S = 21306, B1_N = 21307, B2_S = 21308, B2_N = 21309,
        B3_S = 21310, B3_N = 21311, B4_S = 21312, B4_N = 21313,
        B6_N = 21316, B6_S = 21317, CAVE_EAST = 21584, CAVE_EXIT = 21598, CORPSE_HEAD = 21622,
    };
    if (qdone(Q)) return 1;
    DV_TRY(goal_fremennik_trials());
    const uint16_t keep0[] = {COINS, 0};
    DV_TRY(bank_except(keep0) && earn(30000) && train(OSRS_SKILL_CONSTRUCTION, 20) && train(OSRS_SKILL_WOODCUTTING, 56) &&
           train(OSRS_SKILL_CRAFTING, 46) && dt_prayer(43) && prepare(60, "shark", 0));

    uint16_t raw_tuna = O("raw_tuna"), rope = O("rope"), knife = O("knife"), hammer = O("hammer"), nails = O("nails_bronze"),
             needle = O("needle"), thread = O("thread"), pine = O("arctic_pine_log"), axe = O("bronze_axe"),
             jhat = O("frisd_jester_hat"), jtop = O("frisd_jester_top"), jlegs = O("frisd_jester_legs"), jboots = O("frisd_jester_boots"),
             yhide = O("yak_hide"), ycured = O("yak_hide_cured"), ybody = O("yak_hide_armour_body"), ylegs = O("yak_hide_armour_greaves"),
             nshield = O("fremmenik_round_shield"), praypot = O("4doseprayerrestore"), shark = O("shark");
    uint16_t ore = AG->p.base[OSRS_SKILL_MINING] >= 55 ? O("mithril_ore") : AG->p.base[OSRS_SKILL_MINING] >= 2 ? O("coal") : O("tin_ore");
    uint32_t ore_n = AG->p.base[OSRS_SKILL_MINING] >= 55 ? 6 : AG->p.base[OSRS_SKILL_MINING] >= 2 ? 7 : 8;
    const uint16_t keep1[] = {COINS, raw_tuna, ore, 0};
    DV_TRY(bank_except(keep1) && earn(20000) && get(raw_tuna, 1) && get(ore, ore_n));

    STEP("FI: start with Mord Gunnars and sail to Jatizso",
         q_npc(spawn_near(MORD_REL, 2644, 3709, 0), 1, OSRS_OBJ_NONE, QSEQ("Yes.", "Can you ferry me to Jatizso?")) &&
             qvar(Q) == 10 && cheb(AG->p.x, AG->p.y, 2421, 3781) <= 4);
    STEP("FI: meet King Gjuki", q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 20);
    STEP("FI: feed raw tuna to HRH Hrafn",
         q_npc(spawn_near(HRAFN, 2408, 3802, 0), 1, raw_tuna, QSEQ()) && qvar(Q) == 30);
    STEP("FI: King Gjuki assigns ore", q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 40);
    STEP("FI: deliver ore to King Gjuki", q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 50);

    WorldLoc chest = loc_near(CHEST_CLOSED, 2407, 3800, 0);
    STEP("FI: open and search jester chest",
         LOC_OP(chest, 1) && (ticks(1), 1) && LOC_OP(loc_as(chest, CHEST_OPEN), 1) &&
             held(jhat) && held(jtop) && held(jlegs) && held(jboots));

    STEP("FI: sail Jatizso -> Rellekka -> Neitiznot",
         NPC_OP(spawn_near(MORD_JAT, 2421, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3709) <= 4) &&
             NPC_OP(spawn_near(MARIA_REL, 2644, 3710, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2311, 3781) <= 4));

    STEP("FI: meet Slug Hemligssen",
         q_npc(spawn_near(SLUG, 2336, 3811, 0), 1, OSRS_OBJ_NONE, QSEQ("Free stuff please.")) && qvar(Q) == 60);
    static const int JSLOTS[6] = {OSRS_WEARPOS_HAT, OSRS_WEARPOS_TORSO, OSRS_WEARPOS_LEGS, OSRS_WEARPOS_FEET, OSRS_WEARPOS_RIGHT_HAND,
                                  OSRS_WEARPOS_LEFT_HAND};
    uint16_t saved[6];
    for (int k = 0; k < 6; k++) saved[k] = AG->worn.obj[JSLOTS[k]];
    if (saved[4] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_RIGHT_HAND));
    if (saved[5] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_LEFT_HAND));
    STEP("FI: wear Silly jester costume", wear(jhat) && wear(jtop) && wear(jlegs) && wear(jboots));
    STEP("FI: jester performance 1",
         q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ("Dance", "Juggle", "Pie in face")) && qvar(Q) == 70);
    STEP("FI: report mission 1 to Slug",
         q_npc(spawn_near(SLUG, 2336, 3811, 0), 1, OSRS_OBJ_NONE,
               QSEQ("Yes I have.", "They will be ready in two days.", "Seventeen militia have been trained.", "There are two bridges to repair.")) &&
             qvar(Q) == 80);
    DV_TRY(remove_worn(OSRS_WEARPOS_HAT) && remove_worn(OSRS_WEARPOS_TORSO) && remove_worn(OSRS_WEARPOS_LEGS) &&
           remove_worn(OSRS_WEARPOS_FEET));
    for (int k = 0; k < 6; k++)
        if (saved[k] != OSRS_OBJ_NONE) DV_TRY(wear(saved[k]));

    STEP("FI: sail Neitiznot -> Rellekka for bridge materials",
         NPC_OP(spawn_near(MARIA_NEI, 2311, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3710) <= 4));
    const uint16_t keep1b[] = {COINS, jhat, jtop, jlegs, jboots, rope, knife, axe, pine, 0};
    DV_TRY(bank_except(keep1b) && get(rope, 8) && get(knife, 1) && get(axe, 1) && get(pine, 8));
    STEP("FI: sail to Neitiznot for bridge materials",
         NPC_OP(spawn_near(MARIA_REL, 2644, 3710, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2311, 3781) <= 4));
    STEP("FI: show 8 ropes to Mawnis", q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 100);
    WorldLoc stump = loc_near(STUMP, 2342, 3807, 0);
    for (int k = 0; k < 8; k++) STEP("FI: split arctic pine log", LOC_OP(stump, 1) && (ticks(1), 1));
    STEP("FI: 8 split logs ready", held(O("arctic_pine_split")) >= 8);
    STEP("FI: show 8 split logs to Mawnis", q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 110);

    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("FI: cross Bridge 1 and repair Bridge 3",
         QLOC(B1_S, 2317, 3824, 0, 1) && (ticks(2), AG->p.y >= 3830) && QLOC(B3_S, 2314, 3840, 0, 2));
    STEP("FI: repair Bridge 4 and return via Bridge 2",
         QLOC(B4_S, 2355, 3840, 0, 2) && QLOC(B2_N, 2343, 3828, 0, 1) && (ticks(2), AG->p.y <= 3822));
    dv_prayer = -1;
    STEP("FI: report repaired bridges to Mawnis", q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 130);

    STEP("FI: sail Neitiznot -> Rellekka -> Jatizso for taxes",
         NPC_OP(spawn_near(MARIA_NEI, 2311, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3710) <= 4) &&
             NPC_OP(spawn_near(MORD_REL, 2644, 3709, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2421, 3781) <= 4));
    STEP("FI: start Window Tax", q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 150);
    STEP("FI: Window Tax Hring, Skuli, Flosi, Vanligga",
         q_npc(spawn_near(HRING, 2398, 3798, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(SKULI, 2394, 3805, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(FLOSI, 2418, 3813, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(VANLIGGA, 2404, 3813, 0), 1, OSRS_OBJ_NONE, QSEQ("I suppose I could pay the tax for you.")));
    STEP("FI: deliver Window Tax -> Beard Tax", q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 170);
    STEP("FI: Beard Tax Raum, Hring, Skuli, Flosi, Keepa",
         q_npc(spawn_near(RAUM, 2396, 3798, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(HRING, 2398, 3798, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(SKULI, 2394, 3805, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(FLOSI, 2418, 3813, 0), 1, OSRS_OBJ_NONE, QSEQ()) &&
             q_npc(spawn_near(KEEPA, 2417, 3817, 0), 1, OSRS_OBJ_NONE, QSEQ()));
    STEP("FI: deliver Beard Tax", q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 190);

    STEP("FI: sail Jatizso -> Rellekka -> Neitiznot for Jester 2",
         NPC_OP(spawn_near(MORD_JAT, 2421, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3709) <= 4) &&
             NPC_OP(spawn_near(MARIA_REL, 2644, 3710, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2311, 3781) <= 4));
    STEP("FI: Slug mission 2", q_npc(spawn_near(SLUG, 2336, 3811, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 200);
    for (int k = 0; k < 6; k++) saved[k] = AG->worn.obj[JSLOTS[k]];
    if (saved[4] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_RIGHT_HAND));
    if (saved[5] != OSRS_OBJ_NONE) DV_TRY(remove_worn(OSRS_WEARPOS_LEFT_HAND));
    STEP("FI: wear jester costume again", wear(jhat) && wear(jtop) && wear(jlegs) && wear(jboots));
    STEP("FI: jester performance 2",
         q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ("Bow", "Jig")) && qvar(Q) == 210);
    STEP("FI: report mission 2 to Slug",
         q_npc(spawn_near(SLUG, 2336, 3811, 0), 1, OSRS_OBJ_NONE,
               QSEQ("Yes, I am.", "They are in a secluded bay, near Etceteria.", "They will be given some potions.",
                    "I have been helping Neitiznot.")) &&
             qvar(Q) == 220);
    DV_TRY(remove_worn(OSRS_WEARPOS_HAT) && remove_worn(OSRS_WEARPOS_TORSO) && remove_worn(OSRS_WEARPOS_LEGS) &&
           remove_worn(OSRS_WEARPOS_FEET));
    for (int k = 0; k < 6; k++)
        if (saved[k] != OSRS_OBJ_NONE) DV_TRY(wear(saved[k]));

    STEP("FI: sail to Jatizso for Royal decree",
         NPC_OP(spawn_near(MARIA_NEI, 2311, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3710) <= 4) &&
             NPC_OP(spawn_near(MORD_REL, 2644, 3709, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2421, 3781) <= 4) &&
             q_npc(spawn_near(GJUKI, 2407, 3802, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 230);
    for (int k = 0; k < 3; k++)
        STEP("FI: buy contraband yak-hide from Vanligga",
             q_npc(spawn_near(VANLIGGA, 2404, 3813, 0), 1, OSRS_OBJ_NONE, QSEQ("Yak-hide (50 gp)")));
    STEP("FI: 3 yak-hides bought", held(yhide) >= 3);
    STEP("FI: sail Jatizso -> Rellekka for crafting materials",
         NPC_OP(spawn_near(MORD_JAT, 2421, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3709) <= 4));

    const uint16_t keep2[] = {COINS, O("frisd_reciept"), pine, rope, hammer, nails, needle, thread, yhide, 0};
    DV_TRY(bank_except(keep2) && get(needle, 1) && get(thread, 5) && get(hammer, 1) && get(nails, 1) && get(rope, 1) && get(pine, 2));
    STEP("FI: sail to Neitiznot and deliver Royal decree",
         NPC_OP(spawn_near(MARIA_REL, 2644, 3710, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2311, 3781) <= 4) &&
             q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 240);

    STEP("FI: Thakkrad cures 3 yak-hides",
         q_npc(spawn_near(THAKKRAD, 2334, 3798, 0), 3, OSRS_OBJ_NONE, QSEQ("Cure all my hides.")) && held(ycured) >= 3);
    STEP("FI: sew yak-hide armour top and legs",
         sk_use_make(needle, ycured, ybody) && sk_use_make(needle, ycured, ylegs) && held(ybody) && held(ylegs));
    STEP("FI: show yak-hide armour to Mawnis", q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 250);
    STEP("FI: craft Neitiznot shield on stump", QLOC(STUMP, 2342, 3807, 0, 1, "Neitiznot shield") && held(nshield));
    STEP("FI: show Neitiznot shield and swear oaths",
         q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ()) && qvar(Q) == 260);

    /* Gear up for eastern Ice Troll Cave: Neitiznot shield + melee weapon + prayer potions + sharks. */
    STEP("FI: sail Neitiznot -> Rellekka to gear up",
         NPC_OP(spawn_near(MARIA_NEI, 2311, 3781, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2644, 3710) <= 4));
    const uint16_t keep3[] = {nshield, 0};
    DV_TRY(bank_except(keep3) && wear(nshield) && get(praypot, 4) && get(shark, 16));
    STEP("FI: sail to Neitiznot for cave assault",
         NPC_OP(spawn_near(MARIA_REL, 2644, 3710, 0), 3) && (ticks(4), cheb(AG->p.x, AG->p.y, 2311, 3781) <= 4));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("FI: cross Bridges 2 & 4 and enter eastern Ice Troll Cave",
         QLOC(B2_S, 2343, 3821, 0, 1) && (ticks(2), AG->p.y >= 3827) &&
             QLOC(B4_S, 2355, 3840, 0, 1) && (ticks(2), AG->p.y >= 3846) &&
             QLOC(CAVE_EAST, 2401, 3889, 0, 1) && AG->plane == 1 && qvar(Q) == 280);
    STEP("FI: request Prayer potions from Bork",
         q_npc(spawn_near(BORK, 2397, 10294, 1), 3, OSRS_OBJ_NONE, QSEQ("I need Prayer potions!")) &&
             held(O("3doseprayerrestore")) >= 2);

    for (int fails = 0; qvar(Q) < 300;) {
        uint32_t best = WORLD_NONE32;
        int best_d = 999;
        for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
            uint16_t t = W->s->npc_spawns[i].npc;
            if ((t == 5823 || t == 5824 || t == 5825 || t == 5826) && world_npc_targetable(&W->npcs[i]) && W->npcs[i].plane == 1 && W->npcs[i].y >= 10264) {
                int d = cheb(AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y);
                if (d < best_d) best_d = d, best = i;
            }
        }
        if (best == WORLD_NONE32) {
            ticks(5);
            continue;
        }
        if (!fight(best, 1500)) {
            if (++fails > 6) return 0;
            dv_why[0] = 0;
            ticks(5);
        }
    }

    /* Switch to Protect from Magic (NEVER Protect from Melee) before crossing Bridge 6 to Ice Troll King! */
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MAGIC;
    STEP("FI: cross Bridge 6 to Ice Troll King lair",
         QLOC(B6_N, 2385, 10263, 1, 1) && (ticks(2), AG->p.y <= 10261) && owned_spawn(KING) != WORLD_NONE32);
    STEP("FI: slay Ice Troll King", kill_owned(KING) && qvar(Q) == 320);
    if (!osrs_obj_inv_free_slots(&AG->inv) && held(shark)) DV_TRY(drop(shark));
    WorldLoc corpse = {.src = WORLD_NONE32};
    for (uint32_t d = 0; d < WORLD_LOC_DELTA_CAP; d++)
        if (W->loc_deltas[d].tile != WORLD_NONE32 && W->s->loc_def_cache_id[W->loc_deltas[d].def] == CORPSE_HEAD) {
            corpse = (WorldLoc){d | WORLD_LOC_DELTA_BIT, W->loc_deltas[d].tile, W->loc_deltas[d].def, W->loc_deltas[d].shape_angle};
            break;
        }
    for (int tries = 0; tries < 10 && corpse.src != WORLD_NONE32 && !held(O("frisr_trollkinghead")); tries++) {
        int c = loc_class(corpse, 1);
        if (!c) {
            go(tx(corpse.tile), ty(corpse.tile), tp(corpse.tile), 1);
            c = loc_class(corpse, 1);
        }
        if (c && click(c)) {
            dv_settle();
            if (AG->modal == WORLD_MODAL_DIALOG) qconv(QSEQ());
        } else {
            ticks(2);
        }
    }
    STEP("FI: decapitate Ice Troll King corpse", corpse.src != WORLD_NONE32 && held(O("frisr_trollkinghead")));
    dv_prayer = OSRS_PRAYER_PROTECT_FROM_MELEE;
    STEP("FI: exit Ice Troll Caves and return to Neitiznot",
         QLOC(B6_S, 2385, 10260, 1, 1) && (ticks(2), AG->p.y >= 10263) &&
             QLOC(CAVE_EXIT, 2394, 10301, 1, 1) && (ticks(2), AG->plane == 0) &&
             QLOC(B4_N, 2355, 3847, 0, 1) && (ticks(2), AG->p.y <= 3841) &&
             QLOC(B2_N, 2343, 3828, 0, 1) && (ticks(2), AG->p.y <= 3822));
    dv_prayer = -1;

    STEP("FI: hand head to Mawnis, claim 2x10k XP and Helm of Neitiznot",
         q_npc(spawn_near(MAWNIS, 2335, 3799, 0), 1, OSRS_OBJ_NONE, QSEQ("Attack", "Strength")) &&
             qdone(Q) && held(O("fris_kingly_helm")));
    STEP("FI: equip Helm of Neitiznot", wear(O("fris_kingly_helm")) && wearing(O("fris_kingly_helm")));
    return 1;
}

static WorldLoc ld_loc_at(int x, int y, int plane, uint32_t cache) {
    uint32_t t = tile_of(x, y, plane);
    for (int k = 0; k < OA->n_loc; k++)
        if (OA->loc[k].tile == t && (!cache || W->s->loc_def_cache_id[OA->loc[k].def] == cache))
            return (WorldLoc){OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
    return (WorldLoc){.src = WORLD_NONE32};
}

static int ld_click_tile_loc(int x, int y, int plane, uint32_t cache, int walk) {
    if (walk) DV_TRY(walk_to(x, y, plane, 1));
    wait_idle(20);
    WorldLoc l = ld_loc_at(x, y, plane, cache);
    for (int k = 0; k < 4 && l.src == WORLD_NONE32; k++) tick(), l = ld_loc_at(x, y, plane, cache);
    if (l.src == WORLD_NONE32) return dv_fail("no loc %u in view at %d,%d,%d", cache, x, y, plane);
    int c = loc_class(l, 1);
    if (!click(c)) return dv_fail("loc %u at %d,%d,%d op 1 masked", W->s->loc_def_cache_id[l.def], x, y, plane);
    dv_settle();
    return AG->modal == WORLD_MODAL_DIALOG ? converse(OPTS()) : 1;
}

static int ld_charge_altar(uint16_t tali, uint16_t staff, uint16_t want) {
    const SkillRuins* ru = NULL;
    for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++)
        if (SKILL_RUINS[i].talisman == tali) ru = &SKILL_RUINS[i];
    if (!ru) return dv_fail("no ruins for talisman %u", tali);
    const WsoIndex* ox = W->skill->other->ix;
    WorldLoc ruins = loc_near(ru->ruins_loc, tx(ru->exit), ty(ru->exit), 0);
    DV_TRY(go(tx(ruins.tile), ty(ruins.tile), 0, 3));
    wait_idle(10);
    if (!use_on_loc(tali, ruins)) return dv_fail("talisman on ruins %u masked", ru->ruins_loc);
    UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->enter), ty(ru->enter)) <= 4, 20);
    WorldLoc altar = {.src = WORLD_NONE32}, portal = {.src = WORLD_NONE32};
    for (int k = 0; k < OA->n_loc; k++) {
        WorldLoc l = {OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
        if (ox->def_rc[l.def * WSO_RC_ROWS] != WORLD_NONE16) altar = l;
        if (ox->def_portal[l.def] != 0xFF) portal = l;
    }
    if (altar.src == WORLD_NONE32 || portal.src == WORLD_NONE32) return dv_fail("altar/portal missing inside ruins");
    DV_TRY(USE_LOC(staff, altar));
    if (!held(want)) return dv_fail("staff did not charge to %s", osrs_obj_gameval_name(want));
    DV_TRY(go_loc(portal, 2));
    click(loc_class(portal, ox->def_portal_op[portal.def]));
    UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->exit), ty(ru->exit)) <= 4, 20);
    return 1;
}

static int ld_npc_tele(uint32_t sp, int op, int gx, int gy, int r) {
    for (int tries = 0; tries < 4; tries++) {
        DV_TRY(go_npc(sp));
        int c = npc_class(sp, op);
        for (int k = 0; k < 4 && !c; k++) tick(), c = npc_class(sp, op);
        if (c && click(c)) {
            UNTIL(cheb(AG->p.x, AG->p.y, gx, gy) <= r, 30);
            if (cheb(AG->p.x, AG->p.y, gx, gy) <= r) return 1;
        }
        if (AG->modal == WORLD_MODAL_DIALOG) qconv(QSEQ());
        ticks(3);
    }
    return dv_fail("npc spawn %u op %d did not reach %d,%d", sp, op, gx, gy);
}

static int ld_sail_to_lunar(void) {
    enum { LOKAR = 3854, BENTLEY = 3857 };
    DV_TRY(ld_npc_tele(spawn_near(LOKAR, 2620, 3693, 0), 3, 2213, 3794, 6));
    DV_TRY(ld_npc_tele(spawn_near(BENTLEY, 2222, 3796, 2), 3, 2137, 3900, 6));
    return 1;
}

static int ld_sail_to_mainland(void) {
    DV_TRY(ld_npc_tele(spawn_near(3857, 2138, 3899, 2), 3, 2222, 3796, 6));
    DV_TRY(ld_npc_tele(spawn_near(9306, 2214, 3794, 0), 3, 2620, 3693, 6));
    return 1;
}

static int ld_train_crafting(int level) {
    if (sk_base(OSRS_SKILL_CRAFTING) >= level) return 1;
    uint16_t chisel = O("chisel"), uncut = O("uncut_emerald"), cut = O("emerald");
    uint32_t need_xp = OSRS_XP_TENTHS_FOR_LEVEL[level] - AG->p.xp_tenths[OSRS_SKILL_CRAFTING];
    uint32_t need = need_xp / 675u + 28u;
    DV_TRY(bank_all_but(NULL));
    close_modal();
    DV_TRY(get(chisel, 1) && get(uncut, need));
    while (sk_base(OSRS_SKILL_CRAFTING) < level) {
        if (held(cut)) DV_TRY(bank_deposit(cut, WE_AMT_ALL));
        if (!held(uncut)) DV_TRY(bank_withdraw(uncut, WE_AMT_ALL));
        close_modal();
        DV_TRY(sk_use_make(chisel, uncut, cut));
    }
    return 1;
}

static int ld_mine_junk(uint16_t o) {
    return o != COINS && o != O("bronze_pickaxe") && o != O("rune_pickaxe");
}

static int ld_train_mining(int level) {
    if (sk_base(OSRS_SKILL_MINING) >= level) return 1;
    DV_TRY(bank_all_but(NULL));
    close_modal();
    DV_TRY(train(OSRS_SKILL_MINING, 15));
    DV_TRY(bank_all_but(NULL));
    close_modal();
    DV_TRY(get(O("bronze_pickaxe"), 1) && get(O("rune_pickaxe"), 1));
    DV_TRY(go(3286, 3368, 0, 0));
    static const int rocks[2][2] = {{3285, 3368}, {3286, 3369}};
    int pick = 0;
    while (sk_base(OSRS_SKILL_MINING) < level) {
        if (sk_full()) drop_all(ld_mine_junk);
        WorldLoc l = ld_loc_at(rocks[pick][0], rocks[pick][1], 0, 11365);
        if (l.src == WORLD_NONE32) l = ld_loc_at(rocks[pick ^ 1][0], rocks[pick ^ 1][1], 0, 11365);
        if (l.src == WORLD_NONE32) {
            tick();
            continue;
        }
        pick ^= 1;
        int c = loc_class(l, 1);
        if (!c) {
            tick();
            continue;
        }
        uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_MINING];
        click(c);
        for (int t = 0; t < 40 && AG->p.xp_tenths[OSRS_SKILL_MINING] == xp0 &&
                        world_loc_find(W, l.tile, l.def, l.shape_angle).src != WORLD_NONE32; t++) {
            upkeep();
            tick();
        }
    }
    DV_TRY(bank_all_but(NULL));
    close_modal();
    return 1;
}

static int ld_use_make_one(uint16_t obj, uint16_t on, uint16_t product) {
    wait_idle(5);
    if (!use_on_item(obj, on)) return dv_fail("%s on %s masked", osrs_obj_gameval_name(obj), osrs_obj_gameval_name(on));
    UNTIL(AG->modal == WORLD_MODAL_MAKE, 8);
    if (AG->modal != WORLD_MODAL_MAKE || !make(product, WE_AMT_1)) return dv_fail("make-1 %s failed", osrs_obj_gameval_name(product));
    UNTIL(held(product) > 0, 12);
    return held(product) > 0;
}

static int ld_talk_oneiro(int want) {
    uint32_t sp = spawn_near(3835, 2151, 3868, 0);
    for (int k = 0; k < 6 && qvar(OSRS_QUEST_LUNARDIPLOMACY) < want; k++) {
        for (uint32_t a; (a = attacker()) != WORLD_NONE32;) DV_TRY(fight(a, 1500));
        if (!NPC_OP(sp, 1)) dv_why[0] = 0, ticks(2);
    }
    return qvar(OSRS_QUEST_LUNARDIPLOMACY) >= want;
}

static int ld_kill_one_suqah(int want_tiara) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint16_t n = W->s->npc_spawns[i].npc;
        if (n < 787 || n > 793 || !world_npc_active(W, i)) continue;
        int d = cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y);
        if (d < best_d) best = i, best_d = d;
    }
    if (best == WORLD_NONE32) {
        ticks(15);
        return 1;
    }
    if (!fight(best, 2000)) dv_why[0] = 0;
    if (want_tiara) {
        take(O("lunar_tiara"), 12);
    } else {
        if (!held(O("suqka_tooth"))) take(O("suqka_tooth"), 8);
        if (held(O("suqka_hide_untanned")) < 4) take(O("suqka_hide_untanned"), 8);
    }
    dv_why[0] = 0;
    return 1;
}

/** Lunar Diplomacy from a fresh account: Rune Mysteries, Shilo Village, Lost City, The Fremennik Trials; Magic 65, Crafting 61, Mining 60,
    Woodcutting 55, Firemaking 49, Defence 40, Herblore 5, Runecraft 40; Lokar -> Brundt Seal of Passage -> Pirates' Cove & Lady Zay jinx
    puzzle -> Lunar Isle -> Oneiromancer -> Baba Yaga & waking sleep potion -> Air/Fire/Water/Earth Lunar staff -> Lunar Mine & all 8
    ceremonial pieces -> Ceremonial Brazier -> Dream World (6 trials + Me boss) -> Lunar Diplomacy complete, Astral Altar spellbook toggle
    and Astral runecrafting verified. */
static int goal_lunar_diplomacy(void) {
    enum {
        Q = OSRS_QUEST_LUNARDIPLOMACY,
        LOKAR = 3854, BRUNDT = 3926,
        BENTLEY = 3857, JACK = 6163, SHULTZ = 3859, CABIN_BOY = 6162, BURNS = 3858, LEE = 3873, DAVEY = 3860,
        ONEIROMANCER = 3835, BABA_HOUSE = 3836, BABA_YAGA = 3837,
        PAULINE = 3838, METEORA = 3839, SELENE = 3841, RIMAE = 3842, ME = 785,
        DREAM_MAN = 777, DREAM_NUM = 779, DREAM_EXPERT = 780, DREAM_TREE = 781, DREAM_GUIDE = 782, DREAM_FLUKE = 783, DREAM_MIMIC = 784,
        LOC_BABA_DOOR = 16774, LOC_LUNAR_WELL = 14998, LOC_ASTRAL_ALTAR = 34771,
        LOC_MINE_DOWN = 14996, LOC_MINE_UP = 14995, LOC_STALAGMITE = 15250,
        LOC_BRAZIER = 17025, LOC_PLINTH = 16599,
        LOC_SPRING_MUSIC = 16632, LOC_SPRING_NUM = 16633, LOC_SPRING_POWER = 16634,
        LOC_SPRING_TREE = 16635, LOC_SPRING_JUMP = 16636, LOC_SPRING_DICE = 16637,
        LOC_NUM0 = 16619, LOC_NUM2 = 16621, LOC_NUM3 = 16622, LOC_NUM4 = 16623,
        LOC_NUM5 = 16624, LOC_NUM6 = 16625, LOC_NUM7 = 16626, LOC_NUM9 = 16628,
        LOC_DREAM_TREE = 16604, LOC_HURDLE = 16600,
    };
    if (qdone(Q)) return 1;
    if (!qdone(OSRS_QUEST_LOSTCITY)) {
        DV_TRY(q_lost_city());
        DV_TRY(home_teleport());
    }
    DV_TRY(q_rune_mysteries());
    DV_TRY(goal_shilo_village());
    DV_TRY(goal_fremennik_trials());
    DV_TRY(train(OSRS_SKILL_MAGIC, 65) && ld_train_crafting(61) && ld_train_mining(60) &&
           train(OSRS_SKILL_WOODCUTTING, 45) && train(OSRS_SKILL_WOODCUTTING, 55));
    DV_TRY(bank_except(NULL) && earn(50000));
    DV_TRY(train(OSRS_SKILL_FIREMAKING, 49) && train(OSRS_SKILL_DEFENCE, 40));
    DV_TRY(bank_except(NULL) && earn(50000));
    DV_TRY(train(OSRS_SKILL_HERBLORE, 5) && train(OSRS_SKILL_RUNECRAFT, 39));
    DV_TRY(prepare(70, NULL, 0));

    /* Part 1: Lokar -> Brundt -> Pirates' Cove -> Lady Zay crew -> Emerald lantern & 5 jinx symbols -> Lunar Isle. */
    uint16_t keep1[] = {O("dramen_staff"), 0};
    DV_TRY(bank_except(keep1));
    DV_TRY(get(O("bullseye_lantern_unlit"), 1) && get(O("tinderbox"), 1) && get(O("guam_leaf"), 1) &&
           get(O("marentill"), 1) && get(O("pestle_and_mortar"), 1) && get(O("shark"), 12) && earn(1000));
    STEP("LD: start with Lokar",
         NPC_OP(spawn_near(LOKAR, 2620, 3693, 0), 1,
                "You've been away from these parts a while?", "Why did you leave?",
                "Why not, I've always wondered what the state of my innards are!") && qvar(Q) == 10);
    STEP("LD: get Seal of Passage from Brundt",
         NPC_OP(spawn_near(BRUNDT, 2658, 3669, 0), 1, "Ask about a Seal of Passage.") &&
             qvar(Q) == 20 && held(O("lunar_seal_of_passage")));
    STEP("LD: sail with Lokar to Pirates' Cove",
         NPC_OP(spawn_near(LOKAR, 2620, 3693, 0), 1, "Arrr! Yar! Let's be on our way, yar!") &&
             qvar(Q) == 30 && AG->p.x < 2300);
    uint32_t bentley = spawn_near(BENTLEY, 2222, 3796, 2);
    uint32_t jack = spawn_near(JACK, 2222, 3788, 1);
    uint32_t cabin_boy = spawn_near(CABIN_BOY, 2223, 3788, 3);
    STEP("LD: Bentley first sail & baffled",
         NPC_OP(bentley, 1, "Can we sail to Lunar Isle now?") && qvar(Q) == 40 &&
         NPC_OP(bentley, 1) && qvar(Q) == 45);
    STEP("LD: Jack -> Bentley -> Jack -> Bentley -> crew interrogation -> emerald lens",
         NPC_OP(jack, 1) && qvar(Q) == 50 &&
         NPC_OP(bentley, 1, "Perhaps it's the Navigator's fault?") && qvar(Q) == 55 &&
         NPC_OP(jack, 1) && qvar(Q) == 60 &&
         NPC_OP(bentley, 1) && qvar(Q) == 65 &&
         NPC_OP(spawn_near(SHULTZ, 2224, 3813, 2), 1) && qvar(Q) == 70 &&
         NPC_OP(cabin_boy, 1) && qvar(Q) == 75 &&
         NPC_OP(spawn_near(BURNS, 2222, 3789, 0), 1) && qvar(Q) == 80 &&
         NPC_OP(spawn_near(LEE, 2226, 3791, 3), 1) && qvar(Q) == 85 &&
         NPC_OP(spawn_near(DAVEY, 2225, 3788, 2), 1) && qvar(Q) == 90 &&
         NPC_OP(cabin_boy, 1) && qvar(Q) == 100 &&
         held(O("bullseye_lantern_lens_lunar_quest")));
    STEP("LD: assemble and light emerald lantern",
         use_held("bullseye_lantern_lens_lunar_quest", "bullseye_lantern_unlit") &&
         use_held("tinderbox", "bullseye_lantern_unlit_lunar_quest") &&
         held(O("bullseye_lantern_lit_lunar_quest")));
    static const uint32_t syms[5][4] = {
        {15587, 2224, 3793, 0}, {17015, 2227, 3785, 3}, {17016, 2226, 3790, 0},
        {17017, 2222, 3790, 2}, {17018, 2223, 3811, 0},
    };
    for (int k = 0; k < 5; k++)
        STEP("LD: wipe jinx symbol",
             USE_LOC(O("bullseye_lantern_lit_lunar_quest"),
                     loc_near(syms[k][0], (int)syms[k][1], (int)syms[k][2], (int)syms[k][3])));
    STEP("LD: all 5 jinx symbols cleared", qvar(Q) == 120);
    STEP("LD: sail to Lunar Isle",
         NPC_OP(bentley, 1) && qvar(Q) == 125 && AG->p.x < 2175 && AG->p.y > 3840);

    /* Part 2a: Oneiromancer -> Baba Yaga vial -> Waking sleep potion (kill Suqahs for tooth + 4 hides). */
    STEP("LD: Oneiromancer intro", ld_talk_oneiro(130));
    uint32_t bh = spawn_near(BABA_HOUSE, 2082, 3929, 0);
    DV_TRY(go_npc(bh));
    click(npc_class(bh, 1));
    UNTIL(AG->p.y > 4600, 20);
    STEP("LD: enter Baba Yaga house & get vial",
         AG->p.y > 4600 &&
         NPC_OP(spawn_near(BABA_YAGA, 2450, 4647, 0), 1, "The Oneiromancer told me you may be able to help...") &&
         held(O("lunar_moonclan_liminal_vial_empty")) &&
         QLOC(LOC_BABA_DOOR, 2451, 4644, 0, 1) && AG->p.y < 4000);
    STEP("LD: fill special vial at Lunar well",
         USE_LOC(O("lunar_moonclan_liminal_vial_empty"), loc_near(LOC_LUNAR_WELL, 2086, 3895, 0)) &&
         held(O("lunar_moonclan_liminal_vial_water")));
    for (int k = 0; k < 40 && (!held(O("suqka_tooth")) || held(O("suqka_hide_untanned")) < 4); k++) {
        DV_TRY(go(2114, 3862, 0, 4));
        DV_TRY(ld_kill_one_suqah(0));
    }
    STEP("LD: Suqah tooth & 4 hides obtained", held(O("suqka_tooth")) && held(O("suqka_hide_untanned")) >= 4);
    STEP("LD: brew Waking sleep vial",
         sk_use_make(O("pestle_and_mortar"), O("suqka_tooth"), O("lunar_groundtooth")) &&
         use_held("guam_leaf", "lunar_moonclan_liminal_vial_water") &&
         use_held("marentill", "lunar_moonclan_liminal_guam") &&
         use_held("lunar_groundtooth", "lunar_moonclan_liminal_guammarr") &&
         held(O("lunar_moonclan_liminal_vial_full")));
    STEP("LD: turn in Waking sleep vial", ld_talk_oneiro(140));

    /* Part 2b: Return to mainland, charge Dramen staff at Air, Fire, Water, Earth altars. */
    STEP("LD: sail to mainland for elemental altars", ld_sail_to_mainland());
    uint16_t keep2[] = {O("lunar_seal_of_passage"), O("dramen_staff"), O("suqka_hide_untanned"), 0};
    DV_TRY(bank_except(keep2));
    if (!held(O("dramen_staff")) && banked(O("dramen_staff"))) DV_TRY(get(O("dramen_staff"), 1));
    DV_TRY(get(O("air_talisman"), 1) && get(O("fire_talisman"), 1) &&
           get(O("water_talisman"), 1) && get(O("earth_talisman"), 1));
    STEP("LD: charge staff at Air altar", ld_charge_altar(O("air_talisman"), O("dramen_staff"), O("dramen_staff_air")));
    STEP("LD: charge staff at Fire altar", ld_charge_altar(O("fire_talisman"), O("dramen_staff_air"), O("dramen_staff_fire")));
    STEP("LD: charge staff at Water altar", ld_charge_altar(O("water_talisman"), O("dramen_staff_fire"), O("dramen_staff_water")));
    STEP("LD: charge staff at Earth altar", ld_charge_altar(O("earth_talisman"), O("dramen_staff_water"), O("lunar_moonclan_liminal_staff")));

    /* Return to Lunar Isle: hand Lunar staff, mine Lunar ore -> smelt & smith Lunar helm on mainland. */
    uint16_t keep3[] = {O("lunar_seal_of_passage"), O("lunar_moonclan_liminal_staff"), O("suqka_hide_untanned"), 0};
    DV_TRY(bank_except(keep3));
    DV_TRY(get(O("rune_pickaxe"), 1) && get(O("shark"), 6));
    STEP("LD: sail back to Lunar Isle", ld_sail_to_lunar());
    STEP("LD: give Lunar staff to Oneiromancer", ld_talk_oneiro(145));
    STEP("LD: mine Lunar ore in Lunar Mine",
         QLOC(LOC_MINE_DOWN, 2142, 3944, 0, 1) && AG->plane == 2 &&
         QLOC(LOC_STALAGMITE, 2320, 10344, 2, 1) && held(O("quest_lunar_magic_ore")) &&
         QLOC(LOC_MINE_UP, 2330, 10353, 2, 1) && AG->plane == 0);
    STEP("LD: sail to mainland to smelt & smith Lunar helm", ld_sail_to_mainland());
    WorldLoc furnace = sk_facility(SKILL_FACILITY_FURNACE, 0);
    STEP("LD: smelt Lunar bar", furnace.src != WORLD_NONE32 && sk_make_at(furnace, OSRS_OBJ_NONE, O("quest_lunar_magic_bar")) &&
         held(O("quest_lunar_magic_bar")));
    DV_TRY(get(O("hammer"), 1));
    WorldLoc anvil = sk_facility(SKILL_FACILITY_ANVIL, 0);
    STEP("LD: smith Lunar helm", anvil.src != WORLD_NONE32 && sk_make_at(anvil, O("quest_lunar_magic_bar"), O("lunar_helmet")) &&
         held(O("lunar_helmet")));

    /* Restock for ceremonial clothes + Dream World + post-quest Astral crafting. */
    uint16_t keep4[] = {O("lunar_seal_of_passage"), O("lunar_helmet"), O("suqka_hide_untanned"), 0};
    DV_TRY(bank_except(keep4));
    DV_TRY(get(O("needle"), 1) && get(O("thread"), 10) && get(O("spade"), 1) && get(O("tinderbox"), 1) &&
           get(O("rune_axe"), 1) && get(O("blankrune_high"), 1) && get(O("shark"), 10) && earn(1000));
    STEP("LD: sail to Lunar Isle for ceremonial clothes & Dream World", ld_sail_to_lunar());

    /* Part 2c: Pauline cape, Meteora amulet, Rimae tan + craft 4 pieces, Selene ring. */
    STEP("LD: Pauline Polaris cape",
         NPC_OP(spawn_near(PAULINE, 2073, 3921, 0), 1, "Pauline", "Jane Blud-Hagic-Maid.") && held(O("lunar_cape")));
    STEP("LD: Meteora tiara request", NPC_OP(spawn_near(METEORA, 2082, 3894, 0), 1));
    for (int k = 0; k < 40 && !held(O("lunar_tiara")); k++) {
        DV_TRY(go(2114, 3862, 0, 4));
        DV_TRY(ld_kill_one_suqah(1));
    }
    STEP("LD: Meteora Lunar amulet",
         held(O("lunar_tiara")) && NPC_OP(spawn_near(METEORA, 2082, 3894, 0), 1) && held(O("lunar_amulet")));
    STEP("LD: Rimae tan 4 Suqah hides",
         NPC_OP(spawn_near(RIMAE, 2104, 3907, 0), 1, "You know the ceremonial clothes?", "That seems like a fair deal.") &&
         held(O("suqka_hide")) >= 4);
    STEP("LD: craft Lunar torso/legs/gloves/boots",
         ld_use_make_one(O("needle"), O("suqka_hide"), O("lunar_torso")) &&
         ld_use_make_one(O("needle"), O("suqka_hide"), O("lunar_legs")) &&
         ld_use_make_one(O("needle"), O("suqka_hide"), O("lunar_gloves")) &&
         ld_use_make_one(O("needle"), O("suqka_hide"), O("lunar_boots")) &&
         held(O("lunar_torso")) && held(O("lunar_legs")) && held(O("lunar_gloves")) && held(O("lunar_boots")));
    STEP("LD: Selene ring riddle & dig",
         NPC_OP(spawn_near(SELENE, 2085, 3914, 0), 1, "I'm looking for a ring.") &&
         go(2058, 3893, 0, 0) && inv_op(O("spade"), 1) && qafter(QSEQ()) && held(O("lunar_ring")));
    drop(O("needle"));
    drop(O("thread"));
    drop(O("spade"));
    while (held(O("suqka_tooth"))) drop(O("suqka_tooth"));
    while (held(O("suqka_hide_untanned"))) drop(O("suqka_hide_untanned"));
    while (held(O("suqka_hide"))) drop(O("suqka_hide"));
    STEP("LD: turn in all 8 clothes to Oneiromancer",
         ld_talk_oneiro(160) &&
         held(O("lunar_moonclan_kindling")) && held(O("lunar_moonclan_liminal_vial_full")) &&
         held(O("lunar_moonclan_liminal_staff")));

    /* Part 3: Soak kindling, wear all 9 Lunar pieces, light Ceremonial Brazier, enter Dream World. */
    STEP("LD: soak kindling",
         use_held("lunar_moonclan_liminal_vial_full", "lunar_moonclan_kindling") &&
         held(O("lunar_moonclan_kindling_soaked")));
    static const char* const gear[9] = {"lunar_helmet", "lunar_torso", "lunar_legs", "lunar_gloves", "lunar_boots",
                                        "lunar_cape", "lunar_amulet", "lunar_ring", "lunar_moonclan_liminal_staff"};
    for (int k = 0; k < 9; k++) STEP("LD: wear Lunar piece", wear(O(gear[k])));
    STEP("LD: light Ceremonial Brazier", USE_LOC(O("tinderbox"), loc_near(LOC_BRAZIER, 2072, 3911, 0)));
    STEP("LD: burn soaked kindling -> Dream World",
         USE_LOC(O("lunar_moonclan_kindling_soaked"), loc_near(LOC_BRAZIER, 2072, 3911, 0)) &&
         qvar(Q) == 165 && AG->plane == 2 && AG->p.y > 5050);
    STEP("LD: Ethereal Being intro", NPC_OP(spawn_near(DREAM_MAN, 1761, 5088, 2), 1));

    /* Dream World Trial 1: Dice (20, 17, 22, 25, 26). */
    STEP("LD: spring to Dice & start Fluke",
         QLOC(LOC_SPRING_DICE, 1751, 5080, 2, 1) && NPC_OP(spawn_near(DREAM_FLUKE, 1735, 5063, 2), 1));
    STEP("LD: Dice round 1 (20)", ld_click_tile_loc(1739, 5067, 2, 0, 1));
    STEP("LD: Dice round 2 (17)", ld_click_tile_loc(1732, 5067, 2, 0, 1));
    STEP("LD: Dice round 3 (22)", ld_click_tile_loc(1735, 5064, 2, 0, 1));
    STEP("LD: Dice round 4 (25)", ld_click_tile_loc(1732, 5060, 2, 0, 1));
    STEP("LD: Dice round 5 (26)", ld_click_tile_loc(1739, 5060, 2, 0, 1) && qvar(Q) == 167);

    /* Dream World Trial 2: Numbers (4,5 -> 7,9 -> 2,0 -> 3,6). */
    STEP("LD: spring to Numbers & start Numerator",
         QLOC(LOC_SPRING_NUM, 1768, 5080, 2, 1) && NPC_OP(spawn_near(DREAM_NUM, 1791, 5062, 2), 1));
    static const uint32_t nums[8] = {LOC_NUM4, LOC_NUM5, LOC_NUM7, LOC_NUM9, LOC_NUM2, LOC_NUM0, LOC_NUM3, LOC_NUM6};
    for (int k = 0; k < 8; k++) STEP("LD: press number", QLOC(nums[k], 1791, 5062, 2, 1));
    STEP("LD: Numbers complete", qvar(Q) == 169);

    /* Dream World Trial 3: Woodcutting (chop 20 dream logs, deposit on player log pile at 1759,5110,2). */
    STEP("LD: spring to Woodcutting & start Perceptive",
         QLOC(LOC_SPRING_TREE, 1764, 5098, 2, 1) && NPC_OP(spawn_near(DREAM_TREE, 1760, 5109, 2), 1, "Ok, let's go!"));
    for (int r = 0; r < 5 && qvar(Q) < 171; r++) {
        for (int c = 0; c < 4 && held(O("lunar_dream_logs")) < 4; c++)
            DV_TRY(QLOC(LOC_DREAM_TREE, 1767, 5108, 2, 1));
        DV_TRY(ld_click_tile_loc(1759, 5110, 2, 15586, 1));
    }
    STEP("LD: Woodcutting complete", qvar(Q) == 171);

    /* Dream World Trial 4: Memory (Dream puffs Path 1 + south edge). */
    STEP("LD: spring to Memory & start Guide",
         QLOC(LOC_SPRING_JUMP, 1751, 5095, 2, 1) && NPC_OP(spawn_near(DREAM_GUIDE, 1735, 5109, 2), 1));
    DV_TRY(walk_to(1734, 5108, 2, 0));
    static const int path1[16][2] = {
        {1734, 5106}, {1734, 5103}, {1737, 5103}, {1740, 5103}, {1740, 5100}, {1740, 5097},
        {1740, 5094}, {1737, 5094}, {1734, 5094}, {1731, 5094}, {1731, 5091}, {1731, 5088},
        {1734, 5088}, {1737, 5088}, {1740, 5088}, {1740, 5085},
    };
    for (int k = 0; k < 16; k++)
        STEP("LD: jump safe puff", ld_click_tile_loc(path1[k][0], path1[k][1], 2, 16638, 0) &&
             AG->p.x == path1[k][0] && AG->p.y == path1[k][1]);
    STEP("LD: jump south edge -> Memory complete", ld_click_tile_loc(1740, 5083, 2, 16858, 0) && qvar(Q) == 173);

    /* Dream World Trial 5: Hurdles race (retry from Expert if 3 stumbles reset the race). */
    STEP("LD: spring to Race", QLOC(LOC_SPRING_POWER, 1770, 5088, 2, 1));
    static const int hurdles[4][2] = {{1786, 5085}, {1784, 5091}, {1786, 5096}, {1784, 5101}};
    for (int race = 0; race < 10 && qvar(Q) < 175; race++) {
        DV_TRY(NPC_OP(spawn_near(DREAM_EXPERT, 1785, 5081, 2), 1, "Ok."));
        int ok = 1;
        for (int k = 0; k < 4 && ok; k++) {
            for (int tries = 0; tries < 6 && AG->p.y <= hurdles[k][1]; tries++) {
                DV_TRY(QLOC(LOC_HURDLE, hurdles[k][0], hurdles[k][1], 2, 1));
                if (AG->p.y <= 5080) { ok = 0; break; }
            }
            if (AG->p.y <= hurdles[k][1]) ok = 0;
        }
        if (!ok) continue;
        walk_to(1787, 5107, 2, 0);
        dv_why[0] = 0;
        converse(OPTS());
        UNTIL(AG->p.x == 1760 && AG->p.y == 5089, 20);
    }
    STEP("LD: cross finish line -> Race complete", qvar(Q) == 175 && AG->p.x == 1760 && AG->p.y == 5089);

    /* Dream World Trial 6: Mimic (5 emotes in sequence). */
    STEP("LD: spring to Mimic", QLOC(LOC_SPRING_MUSIC, 1765, 5079, 2, 1));
    uint32_t mimic = spawn_near(DREAM_MIMIC, 1771, 5066, 2);
    DV_TRY(go_npc(mimic));
    click(npc_class(mimic, 1));
    static const char* const emotes[6] = {"Suppose I may as well have a go.", "Bow", "Dance", "Wave", "Jump for joy", "Cheer"};
    for (int k = 0, t = 0; k < 6 && t < 200; t++) {
        if (pick_option(emotes + k, 1)) k++;
        tick();
    }
    converse(OPTS());
    STEP("LD: Mimic complete", qvar(Q) == 177 && AG->p.x == 1760 && AG->p.y == 5089);

    /* Final fight: Me -> wake up -> Oneiromancer -> quest complete -> Astral Altar spellbook + Astral crafting. */
    STEP("LD: enter Me arena",
         NPC_OP(spawn_near(DREAM_MAN, 1761, 5088, 2), 1, "Of course. I'm ready.") && qvar(Q) == 180 && AG->p.x > 1800);
    STEP("LD: defeat Me", fight(spawn_near(ME, 1823, 5087, 2), 2000) && qvar(Q) == 185);
    converse(OPTS());
    UNTIL(AG->p.x == 1760 && AG->p.y == 5089, 20);
    STEP("LD: wake up at Plinth",
         AG->p.x == 1760 && AG->p.y == 5089 &&
         NPC_OP(spawn_near(DREAM_MAN, 1761, 5088, 2), 1) &&
         QLOC(LOC_PLINTH, 1759, 5087, 2, 1, "Wake up and return to Lunar Isle.") && AG->plane == 0);
    STEP("LD: complete Lunar Diplomacy at Oneiromancer",
         ld_talk_oneiro(190) && qdone(Q) && held(O("astralrune")) >= 50);
    STEP("LD: switch to Lunar spellbook at Astral Altar",
         QLOC(LOC_ASTRAL_ALTAR, 2157, 3863, 0, 2) &&
         osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) == 2);
    STEP("LD: craft Astral rune at Astral Altar",
         QLOC(LOC_ASTRAL_ALTAR, 2157, 3863, 0, 1) && held(O("astralrune")) >= 51);
    return expect(qdone(Q) && osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SPELLBOOK) == 2,
                  "Lunar Diplomacy not complete with Lunar spellbook");
}

static const Goal ACHIEVE_DESERT[] = {
    {"travel: Kalphite Lair", goal_kalphite_lair, 1000000, 1, NULL},
    {"quest: Priest in Peril", goal_priest_in_peril, 400000, 1, NULL},
    {"travel: Canifis (after Priest in Peril)", goal_canifis, 400000, 1, NULL},
    {"prayer: the Ectofuntus worshipped, its tokens claimed", goal_ectofuntus, 600000, 1, NULL},
    {"quest: Ghosts Ahoy", goal_ghosts_ahoy, 3000000, 1, NULL},
    {"quest: Creature of Fenkenstrain", goal_creature_of_fenkenstrain, 3000000, 1, NULL},
    {"quest: Animal Magnetism", goal_animal_magnetism, 8000000, 1, NULL},
    {"quest: Haunted Mine", goal_haunted_mine, 3000000, 1, NULL},
    {"miniquest: Lair of Tarn Razorlor", goal_lair_of_tarn, 6000000, 1, NULL},
    {"quest: The Golem", goal_the_golem, 1500000, 1, NULL},
    {"quest: Shadow of the Storm", goal_shadow_of_the_storm, 4000000, 1, NULL},
    {"quest: Recruitment Drive", goal_recruitment_drive, 2000000, 1, NULL},
    {"quest: Wanted!", goal_wanted, 4000000, 1, NULL},
    {"quest: The Slug Menace", goal_slug_menace, 8000000, 1, NULL},
    {"quest: Rum Deal", goal_rum_deal, 12000000, 1, NULL},
    {"quest: Cabin Fever", goal_cabin_fever, 16000000, 1, NULL},
    {"quest: Nature Spirit", q_nature_spirit, 600000, 1, NULL},
    {"quest: In Search of the Myreque", goal_in_search_of_the_myreque, 4000000, 1, NULL},
    {"quest: In Aid of the Myreque", goal_in_aid_of_the_myreque, 6000000, 1, NULL},
    {"quest: Shades of Mort'ton, Ulsquire's word on the temple", goal_mortton_temple_word, 4000000, 1, NULL},
    {"quest: Shades of Mort'ton", goal_mortton, 6000000, 1, NULL},
    {"minigame: Barrows, the chest", goal_barrows, 6000000, 1, NULL},
    {"quest: Death Plateau", goal_death_plateau, 400000, 1, NULL},
    {"teleport: ring of dueling", goal_jewel_teleport, 40000, 1, NULL},
    {"teleport: a ring of returning crafted, enchanted and rubbed", goal_returning_crafted, 600000, 1, NULL},
    {"teleport: Varrock Teleport", goal_varrock_teleport, 200000, 1, NULL},
    {"quest: Waterfall Quest", goal_waterfall, 400000, 1, NULL},
    {"quest: Troll Stronghold", goal_troll_stronghold, 3000000, 1, NULL},
    {"quest: Eadgar's Ruse", goal_eadgars_ruse, 4000000, 1, NULL},
    {"quest: Shilo Village", goal_shilo_village, 4000000, 1, NULL},
    {"quest: Family Crest", goal_family_crest, 8000000, 1, NULL},
    {"quest: Horror from the Deep", goal_horror_from_the_deep, 8000000, 1, NULL},
    {"quest: Watchtower", goal_watchtower, 8000000, 1, NULL},
    {"quest: The Fremennik Trials started", goal_ft_started, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Swensen's vote", goal_ft_swensen, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Manni's vote", goal_ft_manni, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Sigli's vote", goal_ft_sigli, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Thorvald's vote", goal_ft_thorvald, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Olaf's vote", goal_ft_olaf, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Peer's vote", goal_ft_peer, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, Sigmund's vote", goal_ft_sigmund, 4000000, 1, NULL},
    {"quest: The Fremennik Trials", goal_fremennik_trials, 4000000, 1, NULL},
    {"quest: The Fremennik Trials, the Fremennik shops", goal_ft_shops, 4000000, 1, NULL},
    {"quest: The Fremennik Isles", goal_fremennik_isles, 12000000, 1, NULL},
    {"travel: God Wars Dungeon (after Troll Stronghold)", goal_godwars, 4000000, 1, NULL},
    {"quest: Temple of Ikov", goal_temple_of_ikov, 1000000, 1, NULL},
    {"quest: The Dig Site", goal_dig_site, 1000000, 1, NULL},
    {"quest: The Tourist Trap", goal_tourist_trap, 3000000, 1, NULL},
    {"quest: Lost City", q_lost_city, 6000000, 1, NULL},
    {"quest: Desert Treasure I, an Ancient Magicks spell and teleport", goal_ancients, 22000000, 1, NULL},
    {"quest: Lunar Diplomacy, Lunar spellbook and Astral runecrafting", goal_lunar_diplomacy, 12000000, 1, NULL},
    {"charges: a charged weapon charged and used", goal_charged_weapon, 30000000, 1, NULL},
};
