/* Priest in Peril and Temple of Ikov end to end through the osrs_world env's action heads (every class checked against the mask). One
   fresh account, every skill seeded to 99. Setup only places the agent next to the next target and adds what a player would have bought or
   gathered (a bucket, 50 essence, a candle, a tinderbox, a knife, a yew shortbow, 20 limpwurt roots); every quest step is a PRIMARY, INV,
   EQUIP or IFACE class chosen from the observation:
   - Priest in Peril: King Roald, the temple door knock, the guard dog killed, Roald again, Drezel through the bars, the hooded monk's golden
     key, the monument holding the iron key found by study and swapped, the well, the cell unlocked, the water blessed and poured on the
     coffin, Drezel in the mausoleum, 50 essence in two trips: done with the cache QP, Prayer XP and Wolfbane; the holy barrier refuses
     before Drezel's warning and passes into Morytania after
   - Temple of Ikov: Lucien in the Flying Horse Inn, a candle lit by Use, the dark stairs, the web slashed, the boots of lightness worn, the
     doors of fear with the pendant, the bridge failing under a heavy agent and carrying it across at -1 kg, the lever fitted to its bracket, the south
     gate, ice arrows from the chests, the lever trap searched and pulled, the Fire Warrior refusing an attack without ice arrows and dying
     to them, Winelda's roots and teleport, the Guardians' brick wall and their side taken, Lucien refusing an attack without the Armadyl
     pendant and dying with it: done with the cache QP and XP */
#include "ocean/osrs/tests/world_heads_fixture.h"

static uint32_t want_cache;
static int is_cache(uint32_t i, uint16_t def) { return (void)i, W->s->loc_def_cache_id[def] == want_cache; }

/** The static placement of loc cache id nearest (x, y, plane). */
static WorldLoc loc_of(uint32_t cache, int x, int y, int plane) {
    want_cache = cache;
    WorldLoc l = nearest_loc(x, y, plane, is_cache);
    if (l.src == WORLD_NONE32) world_abort("priest e2e: no placement of that loc");
    return l;
}

/** Setup: n of obj into the inventory, then a tick so the mask has seen it. */
static void give(uint16_t obj, uint32_t n) {
    if (!osrs_obj_inv_add(&AG->inv, obj, n)) world_abort("priest e2e: setup obj does not fit");
    tick();
}

/** Removes worn obj through its EQUIP slot class. */
static int unequip(uint16_t obj) {
    int pos = osrs_obj_equip(obj)->wearpos[0];
    tick();
    for (int k = 0; k < WOBS_WORN; k++)
        if (WORLD_GEAR_WEARPOS[k] == pos && mask()[WMASK_EQUIP + WACT_SLOT + k]) {
            act[WHEAD_EQUIP] = WACT_SLOT + k;
            tick();
            return AG->worn.obj[pos] == OSRS_OBJ_NONE;
        }
    return 0;
}

/** Attack on npc i through its class does nothing: no hit lands and the interaction ends. */
static int attack_refused(uint32_t i) {
    uint16_t hp = W->combat.npc[i].hp;
    int c = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
    if (c) act[WHEAD_PRIMARY] = c;
    ticks(8);
    return W->combat.npc[i].hp == hp && AG->ix.kind == WORLD_TARGET_NONE;
}

static int var_of(int quest) { return (int)osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[quest].progress); }

/** Steps until a dialogue opens or the agent is idle again. */
static void settle(void) { UNTIL(AG->modal == WORLD_MODAL_DIALOG || (AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state == WORLD_DELAY_NONE), 60); }

/** Op on loc l through its slot class, then the dialogue it opens with the listed options. */
static int op_loc(WorldLoc l, int op, const char* const* options, int n) {
    int c = loc_class(l, op);
    if (!c) {
        loc_debug("op_loc", l);
        return 0;
    }
    act[WHEAD_PRIMARY] = c;
    tick();
    settle();
    return dialog(options, n);
}

static int use_loc(uint16_t obj, WorldLoc l, const char* const* options, int n) {
    if (!use_on_loc(obj, l)) {
        loc_debug("use_loc", l);
        return 0;
    }
    settle();
    return dialog(options, n);
}

static int use_npc(uint16_t obj, uint32_t i, const char* const* options, int n) {
    if (!use_on_npc(obj, i)) return 0;
    settle();
    return dialog(options, n);
}

/** Talk-to npc i from tile (x, y, plane) (an npc behind bars answers in ap range), then the dialogue. */
static int talk_from(uint32_t i, int x, int y, int plane, const char* const* options, int n) {
    place_at(x, y, plane);
    int c = npc_class(i, 1);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    settle();
    return dialog(options, n);
}

static int talk_to(uint32_t i, const char* const* options, int n) { return talk(i, 1) && dialog(options, n); }

static uint32_t owned(uint16_t npc) {
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == 0 && W->owned[k].npc == npc) return W->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

static int take_obj(uint16_t obj) {
    uint32_t n = held(obj);
    int c = obj_take_class(obj);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(held(obj) > n, 40);
    return held(obj) > n;
}

static int here(int x, int y, int plane) { return AG->p.x == x && AG->p.y == y && AG->plane == plane; }

/** One walk class onto the neighbouring tile (x, y), then a few ticks for its trigger. */
static int step_to(int x, int y) {
    int c = WACT_WALK + (x - AG->p.x + WOBS_GRID_R) * WOBS_GRID + y - AG->p.y + WOBS_GRID_R;
    if (!mask()[WMASK_PRIMARY + c]) return 0;
    act[WHEAD_PRIMARY] = c;
    ticks(4);
    return 1;
}

typedef struct {
    uint32_t qp, xp[OSRS_SKILL_COUNT];
} Snap;

static Snap snap(void) {
    Snap s = {osrs_quest_points(AG->quest), {0}};
    memcpy(s.xp, AG->p.xp_tenths, sizeof(s.xp));
    return s;
}

/** Done, exactly the cache row's QP, and the cache row's XP on its skills. */
static int done_exactly(int quest, const Snap* s) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[quest];
    int ok = osrs_quest_status(AG->quest, quest) == OSRS_QUEST_DONE && osrs_quest_points(AG->quest) == s->qp + d->qp;
    for (int i = d->xp_first; i < d->xp_first + d->xp_count; i++)
        ok &= AG->p.xp_tenths[OSRS_QUEST_XPS[i].stat] - s->xp[OSRS_QUEST_XPS[i].stat] == OSRS_QUEST_XPS[i].xp_tenths;
    return ok;
}

/* ---- Priest in Peril ---- */

static int priest_in_peril(void) {
    static const char* const roald[] = {"Sure."};
    static const char* const knock[] = {"Roald sent me to check on Drezel.", "Sure."};
    static const char* const drezel[] = {"Tell me anyway.", "Yes."};
    static const char* const none[] = {"-"};
    uint16_t gold = obj_named("pipkey_gold"), iron = obj_named("pipkey_iron"), bucket = obj_named("bucket_empty"),
             murky = obj_named("bucket_murkywater"), blessed = obj_named("bucket_blessedwater"), ess = obj_named("blankrune"),
             pure = obj_named("blankrune_high"), wolfbane = obj_named("dagger_wolfbane");
    uint32_t king = spawn_of(5215), dog = spawn_of(7620), monk = spawn_of(3486), drezel1 = spawn_of(9804), drezel2 = spawn_of(9805);

    int ok = talk_to(king, roald, 1) && var_of(OSRS_QUEST_PRIESTINPERIL) == 1;
    report("PiP start", ok, "King Roald's quest menu: Sure. (progress %d)", var_of(OSRS_QUEST_PRIESTINPERIL));
    if (!ok) return 0;

    WorldLoc door = loc_of(3489, 3408, 3489, 0);
    place_at(3406, 3489, 0);
    ok = op_loc(door, 1, knock, 2) && var_of(OSRS_QUEST_PRIESTINPERIL) == 2 && AG->p.x <= 3408;
    report("PiP knock", ok, "the temple door's Open knocks while locked: Drevil asks for the dog (progress %d, at %d,%d)", var_of(OSRS_QUEST_PRIESTINPERIL),
           AG->p.x, AG->p.y);
    if (!ok) return 0;

    place_at(3405, 3505, 0);
    ok = op_loc(loc_of(1579, 3405, 3507, 0), 1, none, 0) && here(3405, 9906, 0);
    int killed = ok && kill_npc(dog, 400) && var_of(OSRS_QUEST_PRIESTINPERIL) == 3;
    report("PiP dog", killed, "the trapdoor north of the temple climbs down, the temple guardian dies to the agent: progress 3");
    if (!killed) return 0;

    ok = talk_to(king, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 4;
    place_at(3406, 3489, 0);
    int entered = op_loc(door, 1, none, 0) && AG->p.x == 3409;
    report("PiP roald 2", ok && entered, "Roald sends the agent back (progress %d); the temple door opens at 4", var_of(OSRS_QUEST_PRIESTINPERIL));
    if (!ok || !entered) return 0;

    ok = talk_from(drezel1, 3415, 3489, 2, drezel, 2) && var_of(OSRS_QUEST_PRIESTINPERIL) == 5;
    report("PiP drezel", ok, "Drezel's Talk-to through the cell gate (ap range): the tale, Yes: progress %d", var_of(OSRS_QUEST_PRIESTINPERIL));
    if (!ok) return 0;

    place_by_npc(monk);
    ok = kill_npc(monk, 400);
    ok = ok && take_obj(gold);
    report("PiP golden key", ok, "the hooded monk of Zamorak killed, the golden key taken from where he died");
    if (!ok) return 0;

    give(bucket, 1);
    place_at(3405, 9899, 0);
    ok = op_loc(loc_of(3444, 3405, 9895, 0), 1, none, 0) && AG->p.y == 9894;
    int grave = 0;
    static const int graves[7] = {3493, 3494, 3495, 3496, 3497, 3498, 3499};
    for (int g = 0; g < 7 && ok && !grave; g++) {
        WorldLoc l = loc_of((uint32_t)graves[g], 3423, 9890, 0);
        place_by_loc(l, 3);
        act[WHEAD_PRIMARY] = loc_class(l, 1);
        tick();
        settle();
        uint16_t node = world_quest_dialog_node(W, 0);
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_PAGE_OBJBOX && OSRS_QUEST_NODES[node].b == iron) grave = g + 1;
        dialog(none, 0);
    }
    ok = ok && grave && use_loc(gold, loc_of((uint32_t)graves[grave - 1], 3423, 9890, 0), none, 0) && held(iron) && !held(gold);
    WorldLoc well = loc_of(3485, 3423, 9890, 0);
    place_by_loc(well, 3);
    ok = ok && use_loc(bucket, well, none, 0) && held(murky);
    report("PiP monuments", ok, "gate past the dog room at 5, monument %d of 7 shows the iron key on study, the golden key swapped for it, murky water from the well", grave);
    if (!ok) return 0;

    WorldLoc cell = loc_of(3463, 3415, 3489, 2);
    place_at(3415, 3489, 2);
    ok = use_loc(iron, cell, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 6;
    ok = ok && op_loc(cell, 1, none, 0) && AG->p.x == 3416;
    ok = ok && talk_to(drezel1, none, 0) && held(blessed);
    ok = ok && op_loc(cell, 1, none, 0) && AG->p.x == 3415;
    WorldLoc coffin = loc_of(3480, 3413, 3486, 2);
    place_by_loc(coffin, 3);
    ok = ok && use_loc(blessed, coffin, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 7;
    ok = ok && talk_from(drezel1, 3415, 3489, 2, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 8;
    report("PiP vampire", ok, "iron key on the cell gate (6), into the cell, Drezel blesses the water, the coffin doused (7), Drezel freed (progress %d)",
           var_of(OSRS_QUEST_PRIESTINPERIL));
    if (!ok) return 0;

    WorldLoc barrier = loc_of(3443, 3440, 9886, 0);
    place_at(3430, 9897, 0);
    ok = op_loc(loc_of(3445, 3431, 9897, 0), 1, none, 0) && AG->p.x == 3432;
    ok = ok && talk_to(drezel2, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 10;
    place_by_loc(barrier, 3);
    int refused = op_loc(barrier, 1, none, 0) && AG->p.y > 9800;
    osrs_obj_inv_clear(&AG->inv);
    give(ess, 25);
    ok = ok && talk_to(drezel2, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 35 && !held(ess);
    Snap s = snap();
    uint32_t wb0 = held(wolfbane);
    give(pure, 25);
    ok = ok && use_npc(pure, drezel2, none, 0) && !held(pure);
    int done = ok && done_exactly(OSRS_QUEST_PRIESTINPERIL, &s) && held(wolfbane) == wb0 + 1;
    report("PiP essence", done, "Drezel downstairs (10), 25 rune essence by Talk-to (35), 25 pure essence by Use: done, +%u QP, Prayer xp +%.1f, Wolfbane",
           osrs_quest_points(AG->quest) - s.qp, (xp(OSRS_SKILL_PRAYER) - s.xp[OSRS_SKILL_PRAYER]) / 10.0);
    if (!done) return 0;

    ok = talk_to(drezel2, none, 0) && var_of(OSRS_QUEST_PRIESTINPERIL) == 61;
    place_by_loc(barrier, 3);
    ok = ok && op_loc(barrier, 1, none, 0) && here(3423, 3485, 0);
    report("PiP barrier", refused && ok, "the holy barrier stops the agent before the quest, passes into Morytania after Drezel's warning (61)");
    return ok;
}

/* ---- Temple of Ikov ---- */

static int walk_to(int x, int y) {
    int dx = x - AG->p.x, dy = y - AG->p.y;
    int c = WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R;
    if (abs(dx) > WOBS_GRID_R || abs(dy) > WOBS_GRID_R || !mask()[WMASK_PRIMARY + c]) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(AG->p.x == x && AG->p.y == y, 30);
    return AG->p.x == x && AG->p.y == y;
}

static int temple_of_ikov(void) {
    static const char* const lucien[] = {"I'm a mighty hero!", "That sounds like a laugh!"};
    static const char* const guardian[] = {"I seek the Staff of Armadyl.", "Lucien will give me a grand reward for it!",
                                           "You're right, it's time for my yearly bath.", "Ok! I'll help!"};
    static const char* const none[] = {"-"};
    uint16_t pendant = obj_named("ikov_pendantoflucien"), armadyl = obj_named("ikov_pendantofarmardyl"), boots = obj_named("ikov_bootsoflightness"),
             lever = obj_named("ikov_lever"), arrows = obj_named("ice_arrow"), bow = obj_named("yew_shortbow"), roots = obj_named("limpwurt_root"),
             candle = obj_named("unlit_candle"), lit = obj_named("lit_candle"), tinderbox = obj_named("tinderbox"), knife = obj_named("knife");

    place_at(2570, 3314, 0);
    int ok = walk_to(2570, 3321) && owned(13609) != WORLD_NONE32;
    ok = ok && talk_to(owned(13609), lucien, 2) && var_of(OSRS_QUEST_TEMPLEOFIKOV) == 10 && held(pendant);
    report("Ikov start", ok, "walking into the Flying Horse Inn raises Lucien; his menu: mighty hero, a laugh: progress 10, Lucien's pendant");
    if (!ok) return 0;

    osrs_obj_inv_clear(&AG->inv);
    give(pendant, 1);
    give(candle, 1);
    give(tinderbox, 1);
    give(knife, 1);
    ok = use_on_item(tinderbox, candle) && held(lit);
    place_at(2677, 3404, 0);
    ok = ok && op_loc(loc_of(17384, 2677, 3405, 0), 1, none, 0) && AG->p.y > 9000;
    place_at(2649, 9805, 0);
    ok = ok && op_loc(loc_of(98, 2650, 9804, 0), 1, none, 0) && here(2641, 9764, 0);
    WorldLoc web = loc_of(733, 2654, 9766, 0);
    place_at(2654, 9765, 0);
    for (int t = 0; t < 12 && ok && AG->p.y < 9766; t++) ok = op_loc(web, 1, none, 0);
    ok = ok && take_obj(boots) && equip(boots) && equip(pendant);
    WorldLoc stairs = loc_of(96, 2638, 9763, 0);
    ok = ok && place_by_loc(stairs, 3) && op_loc(stairs, 1, none, 0) && here(2649, 9806, 0);
    report("Ikov boots", ok, "a candle lit by Use, the ladder, the dark stairs with a light, the web slashed, the boots of lightness worn, back up");
    if (!ok) return 0;

    place_at(2662, 9814, 0);
    ok = op_loc(loc_of(94, 2662, 9815, 0), 1, none, 0) && AG->p.y == 9815;
    place_at(2651, 9828, 0);
    give(obj_named("rune_platebody"), 1);
    int hp0 = AG->p.current[OSRS_SKILL_HITPOINTS];
    uint32_t t0 = W->tick;
    int fell = step_to(2650, 9828) && here(2650, 9828, 0) &&
               (AG->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 20 || (t0 / 100 != W->tick / 100 && AG->p.current[OSRS_SKILL_HITPOINTS] == hp0 - 19));
    take_all(obj_named("rune_platebody"));
    AG->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)hp0;
    place_at(2651, 9828, 0);
    int weight = world_carried_weight_g(AG);
    ok = ok && fell && step_to(2650, 9828) && here(2647, 9828, 0);
    place_at(2643, 9828, 0);
    ok = ok && take_obj(lever);
    place_at(2647, 9828, 0);
    ok = ok && step_to(2648, 9828) && here(2651, 9828, 0);
    want_cache = 86;
    WorldLoc bracket = nearest_loc(2671, 9804, 0, is_cache);
    ok = ok && bracket.src != WORLD_NONE32 && place_by_loc(bracket, 4) && use_loc(lever, bracket, none, 0) && !held(lever);
    place_at(2662, 9803, 0);
    ok = ok && op_loc(loc_of(89, 2662, 9803, 0), 1, none, 0) && AG->p.y == 9802;
    report("Ikov lever", ok, "doors of fear with the pendant, the bridge failing with a rune platebody (20 damage, stays) and crossed both ways at %d g, the lever fitted, the south gate open",
           weight);
    if (!ok) return 0;

    static const int chest[6][2] = {{2710, 9850}, {2719, 9838}, {2729, 9850}, {2738, 9835}, {2745, 9821}, {2747, 9848}};
    for (int r = 0; r < 120 && held(arrows) < 30 && ok; r++) {
        WorldLoc l = loc_of(103, chest[r % 6][0], chest[r % 6][1], 0);
        ok = place_by_loc(l, 3) && op_loc(l, 1, none, 0);
    }
    report("Ikov ice arrows", ok && held(arrows) >= 30, "%u ice arrows from the chests", held(arrows));
    if (!ok) return 0;

    WorldLoc trap = loc_of(91, 2665, 9855, 0);
    place_by_loc(trap, 3);
    ok = op_loc(trap, 2, none, 0) && var_of(OSRS_QUEST_TEMPLEOFIKOV) == 20;
    ok = ok && op_loc(trap, 1, none, 0) && var_of(OSRS_QUEST_TEMPLEOFIKOV) == 30;
    place_at(2648, 9856, 0);
    ok = ok && op_loc(loc_of(92, 2648, 9857, 0), 1, none, 0) && AG->p.y == 9858;
    place_at(2646, 9869, 0);
    ok = ok && op_loc(loc_of(93, 2646, 9870, 0), 1, none, 0) && owned(3448) != WORLD_NONE32;
    uint32_t fw = owned(3448);
    give(bow, 1);
    ok = ok && equip(bow);
    int fw_refused = ok && attack_refused(fw);
    ok = ok && equip(arrows) && kill_npc(fw, 600) && var_of(OSRS_QUEST_TEMPLEOFIKOV) == 40;
    place_at(2646, 9869, 0);
    ok = ok && op_loc(loc_of(93, 2646, 9870, 0), 1, none, 0) && AG->p.y == 9871;
    report("Ikov fire warrior", ok && fw_refused, "trap searched (20) and pulled (30), the door, the Fire Warrior raised: an attack without ice arrows does nothing, killed with them (40)");
    if (!ok) return 0;

    give(roots, 20);
    ok = talk_to(spawn_of(3447), none, 0);
    UNTIL(here(2664, 9876, 0), 10);
    ok = ok && var_of(OSRS_QUEST_TEMPLEOFIKOV) == 60 && here(2664, 9876, 0) && !held(roots);
    WorldLoc wall = loc_of(1597, 2643, 9892, 0);
    place_at(2643, 9891, 0);
    ok = ok && op_loc(wall, 1, none, 0) && AG->p.y == 9893;
    ok = ok && unequip(pendant);
    ok = ok && talk_to(spawn_of(3445), guardian, 4) && var_of(OSRS_QUEST_TEMPLEOFIKOV) == 70 && held(armadyl);
    report("Ikov guardians", ok, "Winelda takes 20 limpwurt and teleports the agent over the lava (60), the brick wall, the Guardians' bath: helping them (70)");
    if (!ok) return 0;

    place_at(3122, 3489, 0);
    ok = op_loc(loc_of(102, 3122, 3488, 0), 1, none, 0) && AG->p.y == 3487 && owned(13607) != WORLD_NONE32;
    uint32_t l2 = owned(13607);
    int l_refused = ok && attack_refused(l2);
    ok = ok && unequip(bow);
    Snap s = snap();
    ok = ok && equip(armadyl) && kill_npc(l2, 400) && dialog(none, 0);
    int done = ok && done_exactly(OSRS_QUEST_TEMPLEOFIKOV, &s);
    report("Ikov Lucien", done && l_refused, "Lucien's door raises him; an attack without the Armadyl pendant does nothing, killed with it in melee: done, +%u QP, Ranged +%.1f, Fletching +%.1f",
           osrs_quest_points(AG->quest) - s.qp, (xp(OSRS_SKILL_RANGED) - s.xp[OSRS_SKILL_RANGED]) / 10.0,
           (xp(OSRS_SKILL_FLETCHING) - s.xp[OSRS_SKILL_FLETCHING]) / 10.0);
    return done;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    for (int k = 0; k < OSRS_SKILL_COUNT; k++) world_skill_set_level(&AG->p, (OsrsSkill)k, 99);
    tick();
    printf("priest in peril\n");
    priest_in_peril();
    printf("temple of ikov\n");
    temple_of_ikov();
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-20s %-5s evidence\n", "step", "works");
    for (int i = 0; i < n_rows; i++) printf("%-20s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
