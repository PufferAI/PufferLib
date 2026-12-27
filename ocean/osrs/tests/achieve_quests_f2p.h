/* Achievability goals: the free-to-play quests, each from a fresh account through world_drive.h. q_<quest> plays one quest from where
   the account stands (prerequisites first), goals wrap them. NPC and loc ids: osrs-dumps symbols as in test_world_quest.c. */

enum {
    QN_FRED = 732, QN_THE_THING = 731, QN_GUILDMASTER = 814, QN_DUKE = 815, QN_ELVARG = 816, QN_NED_ON_SHIP = 818, QN_KLARENSE = 819,
    QN_WORMBRAIN = 820, QN_ORACLE = 821, QN_OZIACH = 822, QN_MELZAR = 823, QN_RAT_KEY = 3969, QN_SKELETON_KEY = 3972, QN_GHOST_KEY = 3975,
    QN_ZOMBIE_KEY = 3980, QN_DEMON_KEY = 3982, QN_NED = 4280, QN_COOK = 4626, QN_RAT = 2854, QN_COW = 2793, QN_FATHER_URHNEY = 923, QN_FATHER_AERECK = 2812,
    QN_VERONICA = 3561, QN_ODDENSTEIN = 3562, QN_DORIC = 3893, QN_HETTY = 4619, QN_MIZGOG = 5005, QN_JULIET = 5035, QN_APOTHECARY = 5036,
    QN_ROMEO = 5037, QN_LAWRENCE = 5038, QN_RESTLESS_GHOST = 922, QN_BENTNOZE = 669, QN_WARTFACE = 670, QN_MORGAN = 3479, QN_HARLOW = 3480,
    QN_COUNT_DRAYNOR = 3481, QN_SQUIRE = 4737, QN_RELDO = 6203, QN_THURGO = 4733, QN_AMIK = 4771, QN_ARIS = 11868, QN_PRYSIN = 5083,
    QN_ROVIN = 5085, QN_TRAIBORN = 5081, QN_DELRITH = 5079, QN_FRANK = 3643, QN_LUTHAS = 3647, QN_WYDIN = 2890, QN_HASSAN = 4285,
    QN_OSMAN = 4286, QN_LEELA = 4274, QN_AGGIE = 4284, QN_JOE = 11642, QN_KELI = 11643, QN_PRINCE_ALI = 11644, QN_VEOS_LUMBRIDGE = 8632,
    QN_VEOS_SARIM = 1063, QN_VEOS_PISCARILIUS = 2147, QN_WYSON = 5422, QN_WILLOW_PATH = 10638, QN_WILLOW_RUINS = 10639, QN_MARLEY = 10642,
    QN_CHECKAL = 10645, QN_BURNTOF = 10648, QN_ANCIENT_GUARDIAN = 10654, QN_ATLAS = 10658, QN_BLUE_MOON_COOK = 2895,
    QN_TOCK_CROSSROADS = 7959, QN_TOCK_RIMMINGTON = 1064, QN_TOCK_COVE = 7980, QN_ITHOI = 7962, QN_ITHOI_FIGHT = 7964, QN_COLIN = 7968,
    QN_GNOCCI = 7973, QN_ARSEN = 7977, QN_TESS = 7988,
    QN_ABIGALE = 7428, QN_MANDY = 7434, QN_MM_MIRROR = 7436, QN_MM_ABIGALE = 7634,
};

enum {
    QL_CHAMPION_DOOR = 1805, QL_HETTY_CAULDRON = 2024, QL_GHOST_COFFIN = 2145, QL_GHOST_ALTAR = 2146, QL_VAMP_COFFIN = 46237,
    QL_CLOSET_DOOR = 131, QL_ED_1TO2 = 137, QL_ED_2TO3 = 138, QL_ED_4TO5 = 139, QL_ED_5TO6 = 140, QL_ED_8TO9 = 141, QL_ED_2TO5 = 142,
    QL_ED_3TO6 = 143, QL_ED_4TO7 = 144, QL_ED_5TO8 = 145, QL_LEVER_A = 146, QL_LEVER_B = 147, QL_LEVER_C = 148, QL_LEVER_D = 149, QL_LEVER_E = 150,
    QL_LEVER_F = 151, QL_COMPOST = 152, QL_FOUNTAIN = 153, QL_GOB_CRATE_1 = 16559,
    QL_GOB_CRATE_2 = 16560, QL_GOB_CRATE_3 = 16561, QL_VYVIN_CUPBOARD = 2271, QL_BK_HOLE = 2336, QL_BK_DOOR_1 = 2337, QL_BK_MEETING_DOOR = 2338, QL_BK_GRILL = 2342,
    QL_DRAIN = 2843, QL_BANANA_CRATE = 2072, QL_WYDIN_DOOR = 2069, QL_GROCERY_CRATE = 2071, QL_PIRATE_CHEST = 2079, QL_ALI_DOOR = 2881,
    QL_ORACLE_CHEST = 2587, QL_MELZAR_DOOR = 2595, QL_RED_DOOR = 2596, QL_ORANGE_DOOR = 2597, QL_YELLOW_DOOR = 2598, QL_BLUE_DOOR = 2599,
    QL_REDBERRY_BUSH = 23628, QL_MAGENTA_DOOR = 2600, QL_GREEN_DOOR = 2601, QL_MAZE_CHEST = 2603, QL_MAGIC_DOOR = 25115, QL_SHIPHOLE = 25036,
    QL_CC_TELESCOPE = 31632, QL_CC_SAND = 31720, QL_CC_DRIFTWOOD = 31724, QL_CC_RAMP = 31735,
    QL_MM_BOAT = 30108, QL_MM_BUCKET = 30147, QL_MM_BARREL = 29649, QL_MM_FRONT_DOOR = 30110, QL_MM_KNIFE = 30145, QL_MM_PINK_DOOR = 30112,
    QL_MM_NOTE_LIBRARY = 2266, QL_MM_PAINTING = 29650, QL_MM_RUBY_DOOR = 30116, QL_MM_SHELVES = 30146, QL_MM_CANDLE1 = 29652, QL_MM_CANDLE4 = 29655,
    QL_MM_FUSE = 29651, QL_MM_TREE = 30150, QL_MM_NOTE_OUTSIDE = 2267, QL_MM_PIANO = 29658, QL_MM_EMERALD_DOOR = 30117, QL_MM_KITCHEN_DOOR = 30118,
    QL_MM_NOTE_KITCHEN = 29648, QL_MM_FIREPLACE = 29659, QL_MM_SAPPHIRE_DOOR = 30119,
};


/* The quest the running q_ function plays, for the trace. */
static OSRS_THREAD_LOCAL int CUR_Q;
static uint16_t O(const char* name) { return obj_named(name); }

/** Banks everything held but coins and the objs named in keep (NULL-terminated). */
static int stash_but(const char* const* keep) {
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        uint16_t o = AG->inv.obj[s];
        int kept = o == OSRS_OBJ_NONE || o == COINS;
        for (int k = 0; keep && keep[k] && !kept; k++) kept = o == O(keep[k]);
        if (kept) continue;
        if (AG->modal != WORLD_MODAL_BANK) {
            DV_TRY(open_bank());
            s = -1;
            continue;
        }
        if (!mask()[WMASK_IFACE + WIF_INV + s]) return dv_fail("%s cannot be deposited", osrs_obj_gameval_name(o));
        act[WHEAD_IFACE] = WIF_INV + s, act[WHEAD_COUNT] = WE_AMT_ALL + 1;
        tick();
        s = -1;
    }
    close_modal();
    return 1;
}

static int stash(void) { return stash_but(NULL); }

/** Quest items upkeep must not eat. */
static void keep(const char* name) {
    if (!dv_eat_never(O(name))) dv_no_eat[dv_n_no_eat++] = O(name);
}

/** Holds n of obj, through get() in batches of at most 10. */
static int need(const char* name, uint32_t n) {
    uint16_t o = O(name);
    for (int guard = 0; guard < 20 && held(o) < n; guard++) DV_TRY(get(o, held(o) + (n - held(o) > 10 ? 10 : n - held(o))));
    return held(o) >= n ? 1 : dv_fail("could not get %u %s", n, name);
}

/** Talk-to (op) the spawn of npc nearest the agent, then the dialogue through options. */
static int talk_op(uint32_t npc, int op, const char* const* opts, int n) {
    uint32_t i = spawn_near(npc, AG->p.x, AG->p.y, AG->plane), opens = W->tally[AI].opens[WORLD_MODAL_DIALOG];
    for (int k = 0; k < 3 && W->tally[AI].opens[WORLD_MODAL_DIALOG] == opens; k++) DV_TRY(npc_op(i, op, opts, n));
    dv_note("talked to npc %u: quest %d progress %d", npc, CUR_Q, qvar(CUR_Q));
    return W->tally[AI].opens[WORLD_MODAL_DIALOG] != opens ? 1 : dv_fail("npc %u op %d opened no dialogue", npc, op);
}
#define TALK(npc, ...) talk_op(npc, 1, OPTS(__VA_ARGS__))

/** The live static spawn of npc (not in skip) nearest by travel among its 8 nearest by Chebyshev. */
static uint32_t spawn_reach(uint32_t npc, const uint32_t* skip, int n_skip) {
    uint32_t cand[8], best = WORLD_NONE32, best_c = UINT32_MAX, path[256], cost;
    int nc = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        int skipped = 0;
        for (int k = 0; k < n_skip; k++) skipped |= skip[k] == i;
        if (skipped || W->s->npc_spawns[i].npc != npc || !world_npc_targetable(&W->npcs[i])) continue;
        int d = cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y) + (W->npcs[i].plane != AG->plane) * 4096, at = nc < 8 ? nc++ : -1;
        for (int j = 0; at < 0 && j < 8; j++)
            if (cheb(W->npcs[cand[j]].x, W->npcs[cand[j]].y, AG->p.x, AG->p.y) + (W->npcs[cand[j]].plane != AG->plane) * 4096 > d) at = j;
        if (at >= 0) cand[at] = i;
    }
    for (int j = 0; j < nc; j++)
        if (nav_route(tile_of(W->npcs[cand[j]].x, W->npcs[cand[j]].y, W->npcs[cand[j]].plane), path, 256, &cost) >= 0 && cost < best_c)
            best_c = cost, best = cand[j];
    return best == WORLD_NONE32 ? spawn_near(npc, AG->p.x, AG->p.y, AG->plane) : best;
}

static WorldLoc qloc(uint32_t cache) { return loc_near(cache, AG->p.x, AG->p.y, AG->plane); }
#define OPLOC(cache, op, ...) loc_op(qloc(cache), op, OPTS(__VA_ARGS__))

/** Uses held obj on npc spawn i (travelling to it first), then the dialogue through options. */
static int fuse_npc(const char* item, uint32_t i, const char* const* opts, int n) {
    DV_TRY(go_npc(i));
    if (!select_item(O(item))) return dv_fail("cannot select %s", item);
    int c = npc_class(i, 1);
    if (!click(c)) return dv_fail("%s on npc %u masked", item, W->s->npc_spawns[i < W->s->npc_spawn_count ? i : 0].npc);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(opts, n) : 1;
}
#define FUSE_NPC(item, npc, ...) fuse_npc(item, spawn_near(npc, AG->p.x, AG->p.y, AG->plane), OPTS(__VA_ARGS__))

/** Uses held obj on loc l (travelling next to it first), then the dialogue through options. */
static int fuse_loc(const char* item, WorldLoc l, const char* const* opts, int n) {
    DV_TRY(go_loc(l, 1));
    if (!select_item(O(item))) return dv_fail("cannot select %s", item);
    int c = loc_class(l, 1);
    if (!click(c)) return dv_fail("%s on loc %u masked", item, W->s->loc_def_cache_id[l.def]);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG || (!busy() && AG->modal == WORLD_MODAL_NONE), 80);
    return AG->modal == WORLD_MODAL_DIALOG ? converse(opts, n) : 1;
}
#define FUSE_LOC(item, cache, ...) fuse_loc(item, qloc(cache), OPTS(__VA_ARGS__))

/** Uses held a on held b (one tick each). */
static int use_held(const char* a, const char* b) { return use_on_item(O(a), O(b)) ? (tick(), 1) : dv_fail("%s on %s masked", a, b); }

/** The agent's live owned spawn of npc, WORLD_NONE32 for none. */
static uint32_t owned(uint16_t npc) {
    for (uint32_t k = 0; k < WORLD_OWNED_NPCS; k++)
        if ((int)W->owned_by[k] == AI && W->owned[k].npc == npc) return W->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

static int wear_named(const char* name) { return wear(O(name)); }

static int expect(int ok, const char* what) { return ok ? 1 : dv_fail("%s", what); }

/** Cooks every held raw on the nearest fire or range (not the Lumbridge one) through make-X, product out; a range that cooks nothing
    (a guild's, behind a requirement) is left out for the goal. */
static int cook_all(const char* raw, const char* out) {
    for (int site = 0; site < 4 && held(O(raw)); site++) {
        const Wsite* s = nearest_site(WSITE_COOK);
        if (!s) return dv_fail("no reachable fire or range");
        uint32_t before = held(O(raw));
        for (int attempt = 0; attempt < 3 && held(O(raw)) == before; attempt++) {
            if (!go(s->x, s->y, 0, 2)) break;
            wait_idle(20);
            int c = wbot_loc_class(DV_BS, obs(), mask(), SKILL_FACILITY_FIRE | SKILL_FACILITY_RANGE, 0);
            if (!c) {
                ticks(2);
                continue;
            }
            click(c);
            if (make(O(out), WE_AMT_ALL)) UNTIL(!held(O(raw)), 200);
        }
        if (held(O(raw)) == before) dv_ban_site(s);
    }
    return held(O(raw)) ? dv_fail("%s left uncooked", raw) : 1;
}

/** Raw beef from cows until n are held (the last 8 cows tried are skipped). */
static int cow_beef(uint32_t n) {
    uint32_t tried[8];
    for (int k = 0; k < 8 * (int)n + 8 && held(O("raw_beef")) < n; k++) {
        uint32_t cow = tried[k % 8] = spawn_reach(QN_COW, tried, k < 8 ? k : 8);
        if (go_npc(cow) && fight(cow, 600)) take(O("raw_beef"), 20);
    }
    return held(O("raw_beef")) >= n ? 1 : dv_fail("no raw beef from cows");
}

/** Burnt meat: a cow's raw beef cooked until one burns (Cooking 1 burns most). */
static int burn_meat(void) {
    for (int k = 0; k < 8 && !held(O("burnt_meat")); k++) DV_TRY(cow_beef(1) && cook_all("raw_beef", "cooked_meat"));
    return held(O("burnt_meat")) ? 1 : dv_fail("no meat burnt");
}

/** n cooked meat from cows' beef (burnt pieces dropped). */
static int cow_food(uint32_t n) {
    for (int k = 0; k < 8 && held(O("cooked_meat")) < n; k++) {
        DV_TRY(cow_beef(n - held(O("cooked_meat"))) && cook_all("raw_beef", "cooked_meat"));
        while (held(O("burnt_meat"))) DV_TRY(drop(O("burnt_meat")));
    }
    return held(O("cooked_meat")) >= n ? 1 : dv_fail("cooked %u of %u meat", held(O("cooked_meat")), n);
}

/** The live static placement gathering out at the agent's level, nearest by travel among the 8 nearest; src WORLD_NONE32 for none. */
static WorldLoc gather_loc(uint16_t out) {
    const WskIndex* ix = W->skill->ix;
    WorldLoc cand[8], best = {.src = WORLD_NONE32};
    uint32_t best_c = UINT32_MAX, path[256], cost;
    int nc = 0;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        uint16_t def = W->s->locs[i].def, r = ix->def_gather[def];
        if (r == WORLD_NONE16 || SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj != out || SKILL_ROWS[r].level > AG->p.current[SKILL_ROWS[r].skill])
            continue;
        WorldLoc l = static_loc(i);
        if (world_loc_find(W, l.tile, l.def, l.shape_angle).src == WORLD_NONE32) continue;
        int d = cheb(tx(l.tile), ty(l.tile), AG->p.x, AG->p.y) + (tp(l.tile) != AG->plane) * 4096, at = nc < 8 ? nc++ : -1;
        for (int j = 0; at < 0 && j < 8; j++)
            if (cheb(tx(cand[j].tile), ty(cand[j].tile), AG->p.x, AG->p.y) + (tp(cand[j].tile) != AG->plane) * 4096 > d) at = j;
        if (at >= 0) cand[at] = l;
    }
    for (int j = 0; j < nc; j++)
        if (nav_route(cand[j].tile, path, 256, &cost) >= 0 && cost < best_c) best_c = cost, best = cand[j];
    return best;
}

/** Gathers out (a rock or tree the skill reaches, the tool held) until n are held or, with level, until the skill is at level (dropping
    the product when the inventory fills). */
static int gather(const char* out_name, uint32_t n, OsrsSkill skill, int level) {
    uint16_t out = O(out_name);
    for (int guard = 0; guard < 4000 && held(out) < n && AG->p.base[skill] < level; guard++) {
        if (!osrs_obj_inv_free_slots(&AG->inv)) {
            if (!held(out)) return dv_fail("inventory full before gathering %s", out_name);
            for (int k = 0; k < OSRS_INVENTORY_SIZE && held(out); k++) drop(out), tick();
            continue;
        }
        WorldLoc l = gather_loc(out);
        if (l.src == WORLD_NONE32) return dv_fail("no reachable placement gathers %s", out_name);
        uint32_t before = held(out);
        DV_TRY(loc_op(l, W->skill->ix->def_gather_op[l.def], NULL, 0));
        UNTIL(held(out) != before || world_loc_find(W, l.tile, l.def, l.shape_angle).src == WORLD_NONE32 || (!busy() && AG->modal == WORLD_MODAL_NONE), 200);
    }
    return held(out) >= n || AG->p.base[skill] >= level ? 1 : dv_fail("gathered %u of %u %s", held(out), n, out_name);
}

/* ---- the quests ---- */

static int q_cooks_assistant(void) {
    if (qdone(OSRS_QUEST_COOKSASSISTANT)) return 1;
    CUR_Q = OSRS_QUEST_COOKSASSISTANT;
    DV_TRY(stash());
    DV_TRY(need("bucket_milk", 1) && need("egg", 1) && need("pot_flour", 1));
    DV_TRY(TALK(QN_COOK, "What's wrong?", "Yes.", "Actually, I know where to find this stuff."));
    if (!qdone(OSRS_QUEST_COOKSASSISTANT)) DV_TRY(TALK(QN_COOK));
    return expect(qdone(OSRS_QUEST_COOKSASSISTANT), "Cook's Assistant not done after the hand-in");
}

static int q_sheep_shearer(void) {
    if (qdone(OSRS_QUEST_SHEEPSHEARER)) return 1;
    CUR_Q = OSRS_QUEST_SHEEPSHEARER;
    DV_TRY(stash());
    DV_TRY(TALK(QN_FRED, "I'm looking for a quest.", "Yes."));
    DV_TRY(need("ball_of_wool", 20));
    DV_TRY(TALK(QN_FRED, "I need to talk to you about shearing these sheep!"));
    return expect(qdone(OSRS_QUEST_SHEEPSHEARER), "Sheep Shearer not done after the hand-in");
}

static int q_imp_catcher(void) {
    if (qdone(OSRS_QUEST_IMPCATCHER)) return 1;
    CUR_Q = OSRS_QUEST_IMPCATCHER;
    DV_TRY(stash());
    DV_TRY(need("red_bead", 1) && need("yellow_bead", 1) && need("black_bead", 1) && need("white_bead", 1));
    DV_TRY(TALK(QN_MIZGOG, "Give me a quest please.", "Yes."));
    if (!qdone(OSRS_QUEST_IMPCATCHER)) DV_TRY(TALK(QN_MIZGOG));
    return expect(qdone(OSRS_QUEST_IMPCATCHER), "Imp Catcher not done after the beads");
}

static int q_witchs_potion(void) {
    if (qdone(OSRS_QUEST_WITCHSPOTION)) return 1;
    CUR_Q = OSRS_QUEST_WITCHSPOTION;
    keep("onion"), keep("burnt_meat");
    DV_TRY(stash());
    DV_TRY(TALK(QN_HETTY, "I am in search of a quest.", "Yes."));
    uint16_t tail = O("rats_tail");
    uint32_t tried[8];
    for (int k = 0; k < 8 && !held(tail); k++) {
        uint32_t rat = tried[k] = spawn_reach(QN_RAT, tried, k);
        if (go_npc(rat) && fight(rat, 600)) take(tail, 20);
    }
    DV_TRY(expect(held(tail), "no rat's tail"));
    DV_TRY(need("onion", 1) && need("eye_of_newt", 1) && burn_meat());
    DV_TRY(TALK(QN_HETTY));
    DV_TRY(OPLOC(QL_HETTY_CAULDRON, 1));
    return expect(qdone(OSRS_QUEST_WITCHSPOTION), "Witch's Potion not done after the cauldron");
}

static int q_dorics_quest(void) {
    if (qdone(OSRS_QUEST_DORICS)) return 1;
    CUR_Q = OSRS_QUEST_DORICS;
    DV_TRY(stash());
    DV_TRY(need("clay", 6) && need("copper_ore", 4) && need("iron_ore", 2));
    DV_TRY(TALK(QN_DORIC, "I wanted to use your anvils.", "Yes.", "Certainly, I'll be right back!"));
    if (!qdone(OSRS_QUEST_DORICS)) DV_TRY(TALK(QN_DORIC, "Certainly, I'll be right back!"));
    return expect(qdone(OSRS_QUEST_DORICS), "Doric's Quest not done after the materials");
}

static int q_romeo_juliet(void) {
    if (qdone(OSRS_QUEST_ROMEOANDJULIET)) return 1;
    CUR_Q = OSRS_QUEST_ROMEOANDJULIET;
    DV_TRY(stash());
    DV_TRY(TALK(QN_ROMEO, "Yes, I have seen her actually!", "Yes.", "Ok, thanks."));
    DV_TRY(TALK(QN_JULIET));
    DV_TRY(TALK(QN_ROMEO, "Ok, thanks."));
    DV_TRY(TALK(QN_LAWRENCE));
    DV_TRY(TALK(QN_APOTHECARY, "Talk about Romeo & Juliet.", "Ok, thanks."));
    DV_TRY(need("cadavaberries", 1));
    DV_TRY(TALK(QN_APOTHECARY, "Talk about Romeo & Juliet.", "Ok, thanks."));
    DV_TRY(expect(held(O("cadava")), "no cadava potion"));
    DV_TRY(TALK(QN_JULIET));
    DV_TRY(TALK(QN_ROMEO, "Ok, thanks."));
    return expect(qdone(OSRS_QUEST_ROMEOANDJULIET), "Romeo & Juliet not done");
}

static int q_restless_ghost(void) {
    if (qdone(OSRS_QUEST_RESTLESSGHOST)) return 1;
    CUR_Q = OSRS_QUEST_RESTLESSGHOST;
    DV_TRY(stash());
    DV_TRY(TALK(QN_FATHER_AERECK, "I'm looking for a quest!", "Yes"));
    DV_TRY(TALK(QN_FATHER_URHNEY, "Father Aereck sent me to talk to you.", "He's got a ghost haunting his graveyard."));
    DV_TRY(wear_named("amulet_of_ghostspeak"));
    DV_TRY(OPLOC(QL_GHOST_COFFIN, 1));
    UNTIL(owned(QN_RESTLESS_GHOST) != WORLD_NONE32, 10);
    uint32_t ghost = owned(QN_RESTLESS_GHOST);
    if (ghost == WORLD_NONE32) return dv_fail("the ghost did not rise");
    DV_TRY(npc_op(ghost, 1, OPTS("Yep, now tell me what the problem is.")));
    DV_TRY(OPLOC(QL_GHOST_ALTAR, 1));
    DV_TRY(expect(held(O("ghostskull")), "no ghost's skull"));
    DV_TRY(FUSE_LOC("ghostskull", QL_GHOST_COFFIN));
    return expect(qdone(OSRS_QUEST_RESTLESSGHOST), "The Restless Ghost not done");
}

/** 3 redberries from the two wild bushes south-east of Varrock (Pick-from gives one, a picked bush regrows in 200 ticks). */
static int gd_redberries(void) {
    static const int bush[2][2] = {{3272, 3375}, {3277, 3371}};
    uint16_t rb = O("redberries");
    for (int round = 0; round < 12 && held(rb) < 3; round++) {
        for (int b = 0; b < 2 && held(rb) < 3; b++) {
            WorldLoc l = loc_near(QL_REDBERRY_BUSH, bush[b][0], bush[b][1], 0);
            if (!loc_class(l, 1)) DV_TRY(go(tx(l.tile), ty(l.tile), tp(l.tile), 1));
            uint32_t before = held(rb);
            if (click(loc_class(l, 1))) UNTIL(held(rb) > before, 10);
        }
        if (held(rb) < 3) ticks(50);
    }
    return expect(held(rb) >= 3, "the wild redberry bushes gave fewer than 3 berries");
}

/** Goblin Diplomacy's red, yellow and blue dye from Aggie, none bought: two woad leaves from Wyson for 20 coins, 3 redberries from the
    wild bushes and 2 onions (kept uneaten), each used on Aggie with her 5 coins. */
static int gd_dyes(void) {
    keep("onion");
    DV_TRY(earn(40));
    if (held(O("woadleaf")) < 2) DV_TRY(TALK(QN_WYSON, "Yes please, I need woad leaves.", "How about 20 coins?"));
    DV_TRY(gd_redberries() && need("onion", 2));
    DV_TRY(FUSE_NPC("redberries", QN_AGGIE) && FUSE_NPC("onion", QN_AGGIE) && FUSE_NPC("woadleaf", QN_AGGIE));
    return expect(held(O("reddye")) && held(O("yellowdye")) && held(O("bluedye")), "Aggie made no red, yellow and blue dye");
}

static int q_goblin_diplomacy(void) {
    if (qdone(OSRS_QUEST_GOBLINDIPLOMACY)) return 1;
    CUR_Q = OSRS_QUEST_GOBLINDIPLOMACY;
    DV_TRY(stash());
    DV_TRY(gd_dyes());
    DV_TRY(TALK(QN_BENTNOZE, "Yes, he looks fat.", "Do you want me to pick an armour colour for you?", "What about a different colour?", "Yes.",
                "Okay, I'll be back soon."));
    DV_TRY(OPLOC(QL_GOB_CRATE_1, 1));
    DV_TRY(OPLOC(QL_GOB_CRATE_2, 1));
    DV_TRY(OPLOC(QL_GOB_CRATE_3, 1));
    DV_TRY(expect(held(O("goblin_armour")) == 3, "not three goblin mails from the crates"));
    DV_TRY(use_held("reddye", "yellowdye"));
    DV_TRY(use_held("orangedye", "goblin_armour"));
    DV_TRY(use_held("bluedye", "goblin_armour"));
    DV_TRY(FUSE_NPC("goblin_armour_orange", QN_WARTFACE));
    DV_TRY(FUSE_NPC("goblin_armour_darkblue", QN_BENTNOZE));
    DV_TRY(FUSE_NPC("goblin_armour", QN_BENTNOZE));
    return expect(qdone(OSRS_QUEST_GOBLINDIPLOMACY), "Goblin Diplomacy not done");
}

static int q_vampyre_slayer(void) {
    if (qdone(OSRS_QUEST_VAMPYRESLAYER)) return 1;
    CUR_Q = OSRS_QUEST_VAMPYRESLAYER;
    DV_TRY(prepare(30, NULL, 0));
    DV_TRY(stash_but((const char* const[]){"bronze_sword", NULL}));
    DV_TRY(need("beer", 1) && need("hammer", 1) && cow_food(20));
    DV_TRY(TALK(QN_MORGAN, "Yes.", "Alright, I'll see about paying him a visit."));
    DV_TRY(TALK(QN_HARLOW, "I need your help dealing with a vampyre.", "Yes, here you go.", "I'd best get going."));
    if (!held(O("stake"))) DV_TRY(TALK(QN_HARLOW, "Yes, here you go.", "I'd best get going."));
    DV_TRY(expect(held(O("stake")), "no stake from Harlow"));
    DV_TRY(OPLOC(QL_VAMP_COFFIN, 1));
    UNTIL(owned(QN_COUNT_DRAYNOR) != WORLD_NONE32 || qdone(OSRS_QUEST_VAMPYRESLAYER), 10);
    uint32_t count = owned(QN_COUNT_DRAYNOR);
    if (count == WORLD_NONE32 && !qdone(OSRS_QUEST_VAMPYRESLAYER)) return dv_fail("Count Draynor did not rise");
    if (count != WORLD_NONE32) DV_TRY(fight(count, 2000));
    return expect(qdone(OSRS_QUEST_VAMPYRESLAYER), "Vampyre Slayer not done after the Count");
}

static int q_knights_sword(void) {
    if (qdone(OSRS_QUEST_KNIGHTSSWORD)) return 1;
    CUR_Q = OSRS_QUEST_KNIGHTSSWORD;
    keep("redberry_pie");
    DV_TRY(stash());
    DV_TRY(prepare(20, NULL, 0) && earn_hides(700));
    DV_TRY(need("redberry_pie", 1) && need("iron_bar", 2) && need("bronze_pickaxe", 1));
    if (AG->p.base[OSRS_SKILL_MINING] < 10) DV_TRY(gather("copper_ore", 1000, OSRS_SKILL_MINING, 10));
    while (held(O("copper_ore"))) DV_TRY(drop(O("copper_ore")));
    DV_TRY(gather("blurite_ore", 1, OSRS_SKILL_MINING, 100));
    DV_TRY(TALK(QN_SQUIRE, "And how is life as a squire?", "I can make a new sword if you like...", "So would these dwarves make another one?", "Yes."));
    DV_TRY(TALK(QN_RELDO, "What do you know about the Imcando dwarves?"));
    DV_TRY(TALK(QN_THURGO, "Would you like a redberry pie?"));
    DV_TRY(TALK(QN_SQUIRE));
    DV_TRY(OPLOC(QL_VYVIN_CUPBOARD, 1));
    DV_TRY(expect(held(O("knights_portrait")), "no portrait from Vyvin's cupboard"));
    DV_TRY(TALK(QN_THURGO));
    DV_TRY(TALK(QN_THURGO));
    DV_TRY(expect(held(O("faladian_sword")), "Thurgo made no sword"));
    DV_TRY(TALK(QN_SQUIRE));
    return expect(qdone(OSRS_QUEST_KNIGHTSSWORD), "The Knight's Sword not done");
}

static int q_black_knights_fortress(void) {
    if (qdone(OSRS_QUEST_BLACKKNIGHTSFORTRESS)) return 1;
    CUR_Q = OSRS_QUEST_BLACKKNIGHTSFORTRESS;
    keep("cabbage");
    DV_TRY(q_cooks_assistant() && q_sheep_shearer() && q_romeo_juliet() && q_dorics_quest() && q_imp_catcher() && q_restless_ghost() &&
           q_goblin_diplomacy() && q_witchs_potion());
    DV_TRY(expect(osrs_quest_points(AG->quest) >= 12, "fewer than 12 QP after the chain"));
    DV_TRY(stash());
    DV_TRY(prepare(20, NULL, 0));
    DV_TRY(need("bronze_med_helm", 1) && need("iron_chainbody", 1) && need("cabbage", 1) && cow_food(10));
    DV_TRY(TALK(QN_AMIK, "I seek a quest!", "I laugh in the face of danger!", "Yes."));
    DV_TRY(wear_named("bronze_med_helm") && wear_named("iron_chainbody"));
    DV_TRY(OPLOC(QL_BK_GRILL, 1));
    DV_TRY(expect(qvar(OSRS_QUEST_BLACKKNIGHTSFORTRESS) == 2, "did not overhear the plan"));
    uint32_t meeting = comp(tile_of(3020, 3515, 0));
    for (int k = 0; k < 4 && comp(tile_of(AG->p.x, AG->p.y, AG->plane)) != meeting; k++) OPLOC(QL_BK_MEETING_DOOR, 1, "I don't care. I'm going in anyway.");
    DV_TRY(expect(comp(tile_of(AG->p.x, AG->p.y, AG->plane)) == meeting, "never got past the meeting room guard"));
    DV_TRY(FUSE_LOC("cabbage", QL_BK_HOLE));
    DV_TRY(TALK(QN_AMIK));
    return expect(qdone(OSRS_QUEST_BLACKKNIGHTSFORTRESS), "Black Knights' Fortress not done");
}

static int q_demon_slayer(void) {
    if (qdone(OSRS_QUEST_DEMONSLAYER)) return 1;
    CUR_Q = OSRS_QUEST_DEMONSLAYER;
    DV_TRY(prepare(40, NULL, 0));
    DV_TRY(stash());
    DV_TRY(need("bucket_water", 1) && need("trout", 1));
    DV_TRY(TALK(QN_ARIS, "Yes.", "So how did Wally kill Delrith?", "Okay, thanks. I'll do my best to stop the demon."));
    DV_TRY(TALK(QN_PRYSIN, "Aris said I should come and talk to you.", "I need to find Silverlight.", "Well, Aris' crystal ball seems to think otherwise.",
                "So give me the keys!", "Well I'd better go key hunting."));
    DV_TRY(TALK(QN_ROVIN, "Yes, very.", "It's not them who are going to fight the demon, it's me.", "Sir Prysin said you would give me the key.",
                "Why did he give you one of the keys then?"));
    DV_TRY(expect(held(O("silverlight_key_2")), "Rovin gave no key"));
    DV_TRY(FUSE_LOC("bucket_water", QL_DRAIN));
    DV_TRY(go(3226, 9897, 0, 0));
    DV_TRY(take(O("silverlight_key_3"), 20));
    DV_TRY(expect(held(O("silverlight_key_3")), "no key from the sewer"));
    DV_TRY(TALK(QN_TRAIBORN, "Talk about Demon Slayer.", "Well, have you got any keys knocking around?", "I'll get the bones for you."));
    for (int k = 0; k < 4 && !held(O("silverlight_key_1")); k++) DV_TRY(need("bones", 10) && TALK(QN_TRAIBORN, "Talk about Demon Slayer."));
    DV_TRY(TALK(QN_PRYSIN));
    DV_TRY(expect(held(O("silverlight")), "no Silverlight from Prysin"));
    DV_TRY(stash_but((const char* const[]){"silverlight", NULL}));
    DV_TRY(need("trout", 10));
    DV_TRY(wear_named("silverlight"));
    rest();
    DV_TRY(go(3228, 3358, 0, 1));
    DV_TRY(walk_to(3228, 3366, 0, 0));
    UNTIL(owned(QN_DELRITH) != WORLD_NONE32, 10);
    uint32_t delrith = owned(QN_DELRITH);
    if (delrith == WORLD_NONE32) return dv_fail("Delrith did not rise");
    fight(delrith, 3000);
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 10);
    static const char* const words[] = {"Carlem", "Aber", "Camerinthum", "Purchai", "Gabindo"};
    for (int w = 0, t = 0; w < 5 && t < 400; t++) {
        if (pick_option(words + w, 1)) w++;
        upkeep();
        tick();
    }
    DV_TRY(converse(NULL, 0));
    return expect(qdone(OSRS_QUEST_DEMONSLAYER), "Demon Slayer not done after Delrith");
}

/** op named opname on loc l. */
static int loc_op_named(WorldLoc l, const char* opname) {
    for (int op = 1; op <= 5; op++) {
        uint16_t name = W->s->loc_defs[l.def].op[op - 1];
        if (name && !strcmp(osrs_world_op_name(W->s, name), opname)) return loc_op(l, op, NULL, 0);
    }
    return dv_fail("loc %u has no %s", W->s->loc_def_cache_id[l.def], opname);
}

/** Port Sarim to Musa Point or back by a ship's Travel (30 coins). */
static int ship(int to_karamja) {
    DV_TRY(earn(30));
    uint32_t npc = to_karamja ? 14980 : 14984;
    DV_TRY(npc_op(spawn_near(npc, AG->p.x, AG->p.y, 0), trigger_op(OSRS_QT_OPNPC, npc, 1), NULL, 0));
    UNTIL(to_karamja ? AG->p.x < 3000 : AG->p.x > 3000, 20);
    return (to_karamja ? AG->p.x < 3000 : AG->p.x > 3000) ? 1 : dv_fail("the ship did not sail");
}

static int q_pirates_treasure(void) {
    if (qdone(OSRS_QUEST_PIRATESTREASURE)) return 1;
    CUR_Q = OSRS_QUEST_PIRATESTREASURE;
    keep("banana");
    DV_TRY(stash());
    DV_TRY(need("banana", 10) && need("spade", 1) && need("white_apron", 1) && earn(120));
    DV_TRY(TALK(QN_FRANK, "Yes."));
    DV_TRY(ship(1));
    DV_TRY(need("karamja_rum", 1));
    DV_TRY(TALK(QN_LUTHAS, "Could you offer me employment on your plantation?"));
    DV_TRY(FUSE_LOC("karamja_rum", QL_BANANA_CRATE));
    DV_TRY(loc_op_named(qloc(QL_BANANA_CRATE), "Fill"));
    DV_TRY(expect(!held(O("banana")) && !held(O("karamja_rum")), "the crate took no bananas or rum"));
    DV_TRY(TALK(QN_LUTHAS, "Thank you, I'll be on my way"));
    DV_TRY(ship(0));
    DV_TRY(TALK(QN_WYDIN, "Can I get a job here?"));
    DV_TRY(wear_named("white_apron"));
    DV_TRY(OPLOC(QL_WYDIN_DOOR, 1));
    DV_TRY(OPLOC(QL_GROCERY_CRATE, 1));
    DV_TRY(expect(held(O("karamja_rum")), "no rum in Wydin's crate"));
    DV_TRY(TALK(QN_FRANK, "Ok thanks, I'll go and get it."));
    DV_TRY(expect(held(O("chest_key")), "no chest key from Frank"));
    DV_TRY(fuse_loc("chest_key", loc_near(QL_PIRATE_CHEST, 3219, 3396, 1), NULL, 0));
    DV_TRY(inv_op(O("piratemessage"), 1));
    DV_TRY(go(2999, 3383, 0, 0));
    wait_idle(10);
    DV_TRY(inv_op(O("spade"), 1));
    UNTIL(qdone(OSRS_QUEST_PIRATESTREASURE), 20);
    return expect(qdone(OSRS_QUEST_PIRATESTREASURE), "Pirate's Treasure not done after the dig");
}

/** X Marks the Spot: Veos in the Sheared Ram, a spade, the four digs (Bob's, the castle's, the orb's, the pig pen's), the casket to Veos on
    his Port Sarim pier. */
static int q_x_marks_the_spot(void) {
    static const int spot[4][2] = {{3230, 3209}, {3203, 3212}, {3109, 3264}, {3078, 3259}};
    if (qdone(OSRS_QUEST_XMARKSTHESPOT)) return 1;
    CUR_Q = OSRS_QUEST_XMARKSTHESPOT;
    DV_TRY(stash());
    DV_TRY(need("spade", 1));
    DV_TRY(TALK(QN_VEOS_LUMBRIDGE, "I'm looking for a quest.", "Can I help?", "Yes."));
    DV_TRY(expect(qvar(CUR_Q) == 2, "Veos handed over no scroll"));
    for (int k = 0; k < 4; k++) {
        DV_TRY(go(spot[k][0], spot[k][1], 0, 0));
        wait_idle(10);
        DV_TRY(inv_op(O("spade"), 1));
        UNTIL(qvar(CUR_Q) == 3 + k, 20);
        DV_TRY(expect(qvar(CUR_Q) == 3 + k, "a dig found nothing"));
    }
    DV_TRY(TALK(QN_VEOS_SARIM));
    UNTIL(qdone(CUR_Q), 40);
    return expect(qdone(CUR_Q), "X Marks the Spot not done after the casket");
}

static int q_prince_ali_rescue(void) {
    if (qdone(OSRS_QUEST_PRINCEALIRESCUE)) return 1;
    CUR_Q = OSRS_QUEST_PRINCEALIRESCUE;
    DV_TRY(stash());
    DV_TRY(need("softclay", 1) && need("bronze_bar", 1) && earn(150));
    DV_TRY(TALK(QN_HASSAN, "Yes."));
    DV_TRY(TALK(QN_OSMAN, "No. I think I know everything I need to."));
    DV_TRY(TALK(QN_LEELA, "Don't think so. I'll go and prepare."));
    DV_TRY(TALK(QN_KELI, "Heard of you? You're famous in Gielinor!", "What's your latest plan then?", "How do you know someone won't try to free him?",
                "Could I see the key please?", "Could I touch the key for a moment please?"));
    DV_TRY(expect(held(O("keyprint")), "no key print from Keli"));
    DV_TRY(TALK(QN_OSMAN, "I'll get going."));
    DV_TRY(need("ball_of_wool", 3) && need("yellowdye", 1));
    DV_TRY(TALK(QN_NED, "Could you make other things apart from rope?", "How about some sort of wig?", "I have them here. Please make me a wig."));
    DV_TRY(expect(held(O("plainwig")), "Ned made no wig"));
    DV_TRY(use_held("yellowdye", "plainwig"));
    DV_TRY(need("kebab", 4) && need("ashes", 1) && need("pot_flour", 1) && need("bucket_water", 1) && need("redberries", 1));
    DV_TRY(TALK(QN_AGGIE, "Can you make skin paste?", "Yes please. Mix me some skin paste."));
    DV_TRY(expect(held(O("blondwig")) && held(O("skinpaste")), "no wig or skin paste"));
    DV_TRY(need("pink_skirt", 1) && need("rope", 1));
    DV_TRY(TALK(QN_LEELA));
    DV_TRY(expect(held(O("princeskey")), "no prison key from Leela"));
    DV_TRY(need("beer", 3));
    DV_TRY(TALK(QN_JOE, "I have some beer here. Fancy one?"));
    DV_TRY(FUSE_NPC("rope", QN_KELI));
    DV_TRY(expect(qvar(OSRS_QUEST_PRINCEALIRESCUE) == 50, "Keli not tied up"));
    DV_TRY(FUSE_LOC("princeskey", QL_ALI_DOOR));
    DV_TRY(TALK(QN_PRINCE_ALI));
    DV_TRY(TALK(QN_HASSAN));
    return expect(qdone(OSRS_QUEST_PRINCEALIRESCUE), "Prince Ali Rescue not done");
}

/** Pulls Ernest's lever cache id: the op that changes its multiloc view (up to down or back). */
static int pull(uint32_t cache) {
    WorldLoc l = qloc(cache);
    uint16_t v0 = world_quest_view(AG, OSRS_QUEST_MULTI_LOC, (uint16_t)cache);
    for (int op = 1; op <= 2 && world_quest_view(AG, OSRS_QUEST_MULTI_LOC, (uint16_t)cache) == v0; op++) {
        DV_TRY(loc_op(l, op, NULL, 0));
        wait_idle(10);
    }
    return world_quest_view(AG, OSRS_QUEST_MULTI_LOC, (uint16_t)cache) != v0 ? 1 : dv_fail("lever %u did not move", cache);
}

/** Opens Ernest's basement door cache id (a straight centrepiece) from the side along its angle's axis in the agent's component; 1 when
    the agent came out on the far side. */
static int ernest_door(uint32_t cache) {
    WorldLoc l = qloc(cache);
    static const int across[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    int dx = across[l.shape_angle & 3][0], dy = across[l.shape_angle & 3][1], x = tx(l.tile), y = ty(l.tile);
    uint32_t from = comp(tile_of(AG->p.x, AG->p.y, 0));
    int s = comp(tile_of(x + dx, y + dy, 0)) == from ? 1 : -1;
    DV_TRY(walk_to(x + s * dx, y + s * dy, 0, 0));
    wait_idle(10);
    if (!click(loc_class(l, 1))) return dv_fail("Ernest door %u is shut", cache);
    UNTIL(comp(tile_of(AG->p.x, AG->p.y, 0)) != from, 12);
    return comp(tile_of(AG->p.x, AG->p.y, 0)) != from ? 1 : dv_fail("Ernest door %u did not pass the agent (at %d,%d)", cache, AG->p.x, AG->p.y);
}

/** Takes one of obj from its nearest ground spawn by travel (the manor's poison, fish food and spade). */
static int pickup(const char* name) {
    uint16_t o = O(name);
    if (held(o)) return 1;
    uint32_t sp = ground_spawn(o);
    if (sp == WORLD_NONE32) return dv_fail("no ground spawn of %s", name);
    uint32_t t = W->s->obj_spawns[sp].tile;
    DV_TRY(go(tx(t), ty(t), tp(t), 1));
    return take(o, W->s->obj_spawns[sp].respawn_ticks + 20);
}

static int q_ernest_the_chicken(void) {
    if (qdone(OSRS_QUEST_ERNESTTHECHICKEN)) return 1;
    CUR_Q = OSRS_QUEST_ERNESTTHECHICKEN;
    DV_TRY(stash());
    DV_TRY(pickup("poison") && pickup("fish_food") && pickup("spade"));
    DV_TRY(TALK(QN_VERONICA, "Aha, sounds like a quest. I'll help."));
    DV_TRY(TALK(QN_ODDENSTEIN, "I'm looking for a guy called Ernest.", "Change him back this instant!"));
    DV_TRY(use_held("poison", "fish_food"));
    DV_TRY(FUSE_LOC("poisoned_fish_food", QL_FOUNTAIN));
    DV_TRY(OPLOC(QL_FOUNTAIN, 1));
    DV_TRY(expect(held(O("pressure_gauge")), "no pressure gauge from the fountain"));
    DV_TRY(FUSE_LOC("spade", QL_COMPOST));
    DV_TRY(expect(held(O("closet_key")), "no closet key from the compost heap"));
    DV_TRY(FUSE_LOC("closet_key", QL_CLOSET_DOOR));
    DV_TRY(take(O("rubber_tube"), 50));
    DV_TRY(pull(QL_LEVER_B) && pull(QL_LEVER_A) && ernest_door(QL_ED_4TO7));
    DV_TRY(pull(QL_LEVER_D) && ernest_door(QL_ED_4TO5) && ernest_door(QL_ED_5TO8));
    DV_TRY(pull(QL_LEVER_B) && pull(QL_LEVER_A) && ernest_door(QL_ED_5TO8) && ernest_door(QL_ED_5TO6) && ernest_door(QL_ED_3TO6));
    DV_TRY(pull(QL_LEVER_E) && pull(QL_LEVER_F) && ernest_door(QL_ED_2TO3) && ernest_door(QL_ED_1TO2));
    DV_TRY(pull(QL_LEVER_C) && ernest_door(QL_ED_1TO2) && ernest_door(QL_ED_2TO3));
    DV_TRY(pull(QL_LEVER_E) && ernest_door(QL_ED_2TO3) && ernest_door(QL_ED_2TO5) && ernest_door(QL_ED_5TO8) && ernest_door(QL_ED_8TO9));
    DV_TRY(take(O("oil_can"), 50));
    DV_TRY(TALK(QN_ODDENSTEIN));
    return expect(qdone(OSRS_QUEST_ERNESTTHECHICKEN), "Ernest the Chicken not done");
}

/** Agent from hands n of item (one offer per unit for unstacked objs) to agent to through the trade modal; from walks to to first. Leaves
    the driven agent as from. */
static int trade_give(int from, int to, const char* item, uint32_t n) {
    uint16_t o = O(item);
    drive(to);
    int fx = AG->p.x, fy = AG->p.y, fp = AG->plane;
    uint32_t got = osrs_obj_inv_count(&W->agents[to].inv, o);
    drive(from);
    DV_TRY(go(fx, fy, fp, 1));
    for (int k = 0; k < 4 && AG->p.x == fx && AG->p.y == fy; k++) {
        int nx = fx + (k == 0) - (k == 1), ny = fy + (k == 2) - (k == 3);
        if (comp(tile_of(nx, ny, fp)) == comp(tile_of(fx, fy, fp))) walk_to(nx, ny, fp, 0);
    }
    wait_idle(10);
    for (int side = 0; side < 2; side++) {
        int me = side ? to : from, other = side ? from : to, c = 0;
        drive(me);
        for (int k = 0; k < OA->n_player && !c; k++)
            if (OA->player[k] == other && mask()[WMASK_PRIMARY + WACT_PLAYER + k * WOBS_PLAYER_OPS + 1]) c = WACT_PLAYER + k * WOBS_PLAYER_OPS + 1;
        if (!c) return dv_fail("agent %d: no Trade-with class on agent %d", me, other);
        click(c);
        ticks(2);
    }
    drive(from);
    UNTIL(AG->modal == WORLD_MODAL_TRADE && W->agents[to].modal == WORLD_MODAL_TRADE, 20);
    if (AG->modal != WORLD_MODAL_TRADE) return dv_fail("trade never opened (modals %u %u)", AG->modal, W->agents[to].modal);
    for (uint32_t k = 0; k < n; k++) {
        int slot = inv_slot(o);
        if (slot < 0 || !mask()[WMASK_IFACE + WIF_INV + slot]) return dv_fail("%s offer masked", item);
        act[WHEAD_IFACE] = WIF_INV + slot, act[WHEAD_COUNT] = (osrs_obj_has(o, OSRS_OBJ_STACKABLE) ? (n == 1 ? WE_AMT_1 : WE_AMT_ALL) : WE_AMT_1) + 1;
        tick();
        if (osrs_obj_has(o, OSRS_OBJ_STACKABLE)) break;
    }
    for (int screen = 0; screen < 2; screen++)
        for (int side = 0; side < 2; side++) {
            drive(side ? to : from);
            UNTIL(mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT], 5);
            if (!mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_TRADE_ACCEPT]) return dv_fail("agent %d accept masked on screen %d", AI, screen + 1);
            act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_TRADE_ACCEPT;
            tick();
        }
    drive(from);
    ticks(2);
    return osrs_obj_inv_count(&W->agents[to].inv, o) >= got + n ? 1 : dv_fail("trade did not move %u %s", n, item);
}

/** Two agents, one per gang (agent 0 Phoenix, agent 1 Black Arm): the gangs' halves of the shield, the curator's half certificates,
    one swapped each way through the trade modal, each agent's certificate to King Roald. */
static int q_shield_of_arrav(void) {
    enum { RELDO = 6203, BARAEK = 2881, STRAVEN = 5212, KATRINE = 5210, TRAMP = 5209, JONNY = 5213, BOOKCASE = 2402, PHOENIX_CHEST = 2403,
           STORE_DOOR = 2398, BLACKARM_CUPBOARD = 2400, CURATOR = 5214, KING_ROALD = 5215 };
    CUR_Q = OSRS_QUEST_SHIELDOFARRAV;
    drive(1);
    DV_TRY(stash());
    drive(0);
    DV_TRY(stash());
    DV_TRY(earn(60));
    DV_TRY(TALK(RELDO, "I'm in search of a quest."));
    DV_TRY(OPLOC(BOOKCASE, 1));
    DV_TRY(inv_op(O("the_shield_of_arrav"), 1));
    DV_TRY(TALK(RELDO));
    DV_TRY(TALK(BARAEK, "Can you tell me where I can find the Phoenix Gang?", "Okay. Have 20 gold coins."));
    DV_TRY(TALK(STRAVEN, "I know who you are!", "I'd like to offer you my services."));
    for (int k = 0; k < 4 && !held(O("intelligence_report")); k++) {
        uint32_t jonny = spawn_near(JONNY, AG->p.x, AG->p.y, AG->plane);
        DV_TRY(go_npc(jonny));
        if (fight(jonny, 600)) take(O("intelligence_report"), 20);
    }
    DV_TRY(expect(held(O("intelligence_report")), "no intelligence report from Jonny the Beard"));
    DV_TRY(TALK(STRAVEN));
    DV_TRY(expect(held(O("phoenixkey2")), "Straven gave no key"));
    DV_TRY(OPLOC(PHOENIX_CHEST, 1));
    DV_TRY(expect(held(O("arravshield1")), "no half shield in the Phoenix chest"));
    DV_TRY(FUSE_LOC("phoenixkey2", STORE_DOOR));
    DV_TRY(need("phoenix_crossbow", 2));
    DV_TRY(trade_give(0, 1, "phoenix_crossbow", 2));
    drive(1);
    DV_TRY(TALK(TRAMP, "Is there anything down this alleyway?", "Do you think they would let me join?"));
    DV_TRY(TALK(KATRINE, "I've heard you're the Black Arm Gang.", "I'd rather not reveal my sources.", "I want to become a member of your gang.",
                "Well, you can give me a try can't you?", "Ok, no problem."));
    DV_TRY(TALK(KATRINE));
    DV_TRY(OPLOC(BLACKARM_CUPBOARD, 1));
    DV_TRY(expect(held(O("arravshield2")), "no half shield in the Black Arm cupboard"));
    DV_TRY(TALK(CURATOR));
    DV_TRY(expect(held(O("arravcertificate_rht")) == 2, "the curator gave the Black Arm agent no half certificates"));
    drive(0);
    DV_TRY(TALK(CURATOR));
    DV_TRY(expect(held(O("arravcertificate_lft")) == 2, "the curator gave the Phoenix agent no half certificates"));
    DV_TRY(trade_give(0, 1, "arravcertificate_lft", 1));
    DV_TRY(trade_give(1, 0, "arravcertificate_rht", 1));
    for (int a = 0; a < 2; a++) {
        drive(a);
        DV_TRY(use_held("arravcertificate_lft", "arravcertificate_rht"));
        DV_TRY(TALK(KING_ROALD));
        if (!qdone(OSRS_QUEST_SHIELDOFARRAV)) return dv_fail("agent %d: Shield of Arrav not done after the King", a);
    }
    drive(0);
    return 1;
}

/** Kills the static spawn of npc nearest the agent and takes key from its drop, then uses the key on the placement of door whose far side
    routes on to next (Melzar's maze has three yellow doors; the key disintegrates in whichever it opens). */
static int maze_door(uint32_t npc, const char* key, uint32_t door, uint32_t next) {
    for (int k = 0; k < 12 && !held(O(key)); k++) {
        uint32_t i = spawn_near(npc, AG->p.x, AG->p.y, AG->plane);
        if (go_npc(i) && fight(i, 3000)) take(O(key), 20);
        else ticks(20);
    }
    DV_TRY(expect(held(O(key)), "no maze key"));
    WorldLoc best = {.src = WORLD_NONE32};
    uint32_t best_c = UINT32_MAX, path[256], near_c, far_c, at[64];
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        if (W->s->loc_def_cache_id[W->s->locs[i].def] != door) continue;
        WorldLoc l = static_loc(i);
        WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = l.shape_angle};
        WorldAgent saved = *AG;
        int n = reach_tiles(&t, 0, at);
        *AG = saved;
        for (int a = 0; a < n; a++) {
            nv_goal_r = 0;
            int near = nav_route(at[a], path, 256, &near_c);
            nv_goal_r = 3;
            for (int b = 0; near >= 0 && b < n; b++) {
                if (comp(at[b]) == comp(at[a])) continue;
                AG->p.x = tx(at[b]), AG->p.y = ty(at[b]), AG->plane = (uint8_t)tp(at[b]);
                int far = nav_route(next, path, 256, &far_c);
                *AG = saved;
                if (far >= 0 && near_c + far_c < best_c) best = l, best_c = near_c + far_c;
            }
        }
    }
    if (best.src == WORLD_NONE32) return dv_fail("no %u door leads on toward %d,%d,%d", door, tx(next), ty(next), tp(next));
    return fuse_loc(key, best, NULL, 0);
}

/** Tile of the spawn of npc nearest the agent. */
static uint32_t spawn_tile(uint32_t npc) {
    const WorldNpc* n = &W->npcs[spawn_near(npc, AG->p.x, AG->p.y, AG->plane)];
    return tile_of(n->x, n->y, n->plane);
}

/** The free-to-play chain to qp quest points (Learning the Ropes counts 1); a quest that fails twice is passed over. */
static int q_qp(uint32_t qp) {
    int (*const chain[])(void) = {q_cooks_assistant, q_sheep_shearer, q_romeo_juliet, q_dorics_quest, q_imp_catcher, q_restless_ghost,
                                  q_goblin_diplomacy, q_witchs_potion, q_ernest_the_chicken, q_pirates_treasure, q_prince_ali_rescue,
                                  q_black_knights_fortress, q_knights_sword, q_vampyre_slayer, q_demon_slayer};
    for (size_t i = 0; i < sizeof(chain) / sizeof(chain[0]) && osrs_quest_points(AG->quest) < qp; i++)
        if (!chain[i]()) chain[i]();
    return expect(osrs_quest_points(AG->quest) >= qp, "the chain stops short of its QP");
}

/** Below Ice Mountain from the 16 QP chain: Willow, Checkal through Atlas's training, Burntof's beer and his game, Marley's steak sandwich
    from the Blue Moon cook's recipe, then the Ancient Guardian in the ruins. */
static int q_below_ice_mountain(void) {
    if (qdone(OSRS_QUEST_BELOWICEMOUNTAIN)) return 1;
    DV_TRY(q_qp(16));
    CUR_Q = OSRS_QUEST_BELOWICEMOUNTAIN;
    DV_TRY(prepare(30, NULL, 0));
    keep("beer"), keep("bread"), keep("cooked_meat"), keep("bim_steak_sandwich");
    DV_TRY(stash());
    DV_TRY(TALK(QN_WILLOW_PATH, "Yes."));
    DV_TRY(TALK(QN_CHECKAL));
    DV_TRY(TALK(QN_ATLAS, "Yes."));
    DV_TRY(TALK(QN_CHECKAL));
    DV_TRY(need("beer", 1));
    DV_TRY(TALK(QN_BURNTOF, "Rock."));
    DV_TRY(TALK(QN_MARLEY));
    DV_TRY(TALK(QN_BLUE_MOON_COOK, "I was wondering if you'd be able to make me a Steak sandwich?"));
    DV_TRY(need("knife", 1) && need("bread", 1) && need("cooked_meat", 1));
    uint16_t sandwich = O("bim_steak_sandwich");
    DV_TRY(expect(use_on_item(O("knife"), O("bread")), "knife on bread masked"));
    UNTIL(AG->modal == WORLD_MODAL_MAKE || held(sandwich), 8);
    if (AG->modal == WORLD_MODAL_MAKE) DV_TRY(make(sandwich, 1));
    UNTIL(held(sandwich), 10);
    DV_TRY(expect(held(sandwich), "no steak sandwich"));
    DV_TRY(TALK(QN_MARLEY));
    DV_TRY(expect(qvar(OSRS_QUEST_BELOWICEMOUNTAIN) == 25, "the crew is not gathered"));
    DV_TRY(need("trout", 10));
    DV_TRY(TALK(QN_WILLOW_RUINS, "Yes."));
    uint32_t guardian = owned(QN_ANCIENT_GUARDIAN);
    DV_TRY(expect(guardian != WORLD_NONE32, "no Ancient Guardian woke"));
    DV_TRY(fight(guardian, 3000));
    UNTIL(qdone(OSRS_QUEST_BELOWICEMOUNTAIN), 40);
    return expect(qdone(OSRS_QUEST_BELOWICEMOUNTAIN), "Below Ice Mountain not done after the Ancient Guardian");
}

static int q_dragon_slayer(void) {
    if (qdone(OSRS_QUEST_DRAGONSLAYER1)) return 1;
    DV_TRY(q_qp(32));
    CUR_Q = OSRS_QUEST_DRAGONSLAYER1;
    DV_TRY(prepare(60, NULL, 0));
    DV_TRY(stash());
    DV_TRY(TALK_SEQ(spawn_near(QN_GUILDMASTER, AG->p.x, AG->p.y, AG->plane), "Can I have a quest?", "Yes."));
    DV_TRY(TALK(QN_OZIACH, "Can you sell me a rune platebody?", "The Guildmaster of the Champions' Guild told me.", "I thought you were going to give me a quest.",
                "A dragon, that sounds like fun."));
    DV_TRY(TALK_SEQ(spawn_near(QN_GUILDMASTER, AG->p.x, AG->p.y, AG->plane), "I talked to Oziach...", "Where can I find a map to Crandor?", "Where is Melzar's map piece?",
                   "Where can I find a map to Crandor?", "Where is Thalzar's map piece?", "Where can I find a map to Crandor?", "Where is Lozar's map piece?",
                   "What kind of ship do I need?", "Okay, I'll get going!"));
    DV_TRY(expect(held(O("melzarkey")), "no Melzar's key from the Guildmaster"));
    DV_TRY(TALK(QN_ORACLE, "I seek a piece of the map to the island of Crandor."));
    DV_TRY(need("silk", 1) && need("lobster_pot", 1) && need("bowl_unfired", 1) && need("wizards_mind_bomb", 1));
    static const char* const door_items[4] = {"silk", "lobster_pot", "bowl_unfired", "wizards_mind_bomb"};
    for (int i = 0; i < 4; i++) DV_TRY(FUSE_LOC(door_items[i], QL_MAGIC_DOOR));
    DV_TRY(OPLOC(QL_ORACLE_CHEST, 1));
    DV_TRY(expect(held(O("mappart3")), "no Thalzar's piece"));
    DV_TRY(OPLOC(QL_MAGIC_DOOR, 1));
    static const char* const armour[4] = {"steel_full_helm", "steel_platebody", "steel_platelegs", "steel_kiteshield"};
    DV_TRY(earn_hides(9000));
    for (int i = 0; i < 4; i++) DV_TRY(need(armour[i], 1) && wear_named(armour[i]));
    DV_TRY(need("lobster", 18));
    DV_TRY(OPLOC(QL_MELZAR_DOOR, 1));
    DV_TRY(maze_door(QN_RAT_KEY, "redkey", QL_RED_DOOR, spawn_tile(QN_GHOST_KEY)));
    DV_TRY(maze_door(QN_GHOST_KEY, "orangekey", QL_ORANGE_DOOR, spawn_tile(QN_SKELETON_KEY)));
    DV_TRY(maze_door(QN_SKELETON_KEY, "yellowkey", QL_YELLOW_DOOR, spawn_tile(QN_ZOMBIE_KEY)));
    DV_TRY(maze_door(QN_ZOMBIE_KEY, "bluekey", QL_BLUE_DOOR, spawn_tile(QN_MELZAR)));
    DV_TRY(maze_door(QN_MELZAR, "magentakey", QL_MAGENTA_DOOR, spawn_tile(QN_DEMON_KEY)));
    DV_TRY(maze_door(QN_DEMON_KEY, "greenkey", QL_GREEN_DOOR, qloc(QL_MAZE_CHEST).tile));
    DV_TRY(OPLOC(QL_MAZE_CHEST, 1));
    DV_TRY(expect(held(O("mappart1")), "no Melzar's piece"));
    DV_TRY(earn(12100));
    DV_TRY(TALK(QN_WORMBRAIN, "I believe you've got a piece of map that I need.", "I suppose I could pay you for the map piece...", "Alright then, 10,000 it is."));
    DV_TRY(expect(held(O("mappart2")), "no Lozar's piece"));
    DV_TRY(use_held("mappart1", "mappart2"));
    DV_TRY(expect(held(O("dragonmap")), "the pieces did not join"));
    DV_TRY(TALK(QN_KLARENSE, "I'd like to buy her.", "Yep, sounds good."));
    DV_TRY(expect(qvar(OSRS_QUEST_DRAGONSLAYER1) == 3, "the ship was not bought"));
    DV_TRY(stash_but((const char* const[]){"dragonmap", NULL}) && need("woodplank", 3) && need("nails", 90) && need("hammer", 1));
    for (int i = 0; i < 3; i++) DV_TRY(OPLOC(QL_SHIPHOLE, 1));
    DV_TRY(TALK(QN_NED, "You're a sailor? Could you take me to Crandor?"));
    DV_TRY(expect(qvar(OSRS_QUEST_DRAGONSLAYER1) == 7, "Ned does not hold the map"));
    DV_TRY(TALK(QN_DUKE, "I seek a shield that will protect me from dragonbreath.", "Elvarg, the dragon of Crandor island!", "Yes.",
                "So, are you going to give me the shield or not?"));
    DV_TRY(wear_named("antidragonbreathshield"));
    DV_TRY(stash() && earn_hides(8000) && need("adamant_scimitar", 1) && wear_named("adamant_scimitar") && need("lobster", 25));
    DV_TRY(TALK(QN_NED_ON_SHIP, "Yep lets go!"));
    DV_TRY(expect(qvar(OSRS_QUEST_DRAGONSLAYER1) == 8, "Ned did not sail"));
    uint32_t elvarg = spawn_near(QN_ELVARG, AG->p.x, AG->p.y, AG->plane);
    DV_TRY(go(2848, 9640, 0, 2));
    for (int k = 0; k < 30 && AG->p.current[OSRS_SKILL_HITPOINTS] + 12 <= AG->p.base[OSRS_SKILL_HITPOINTS] && held(O("lobster")); k++) {
        if (mask()[WMASK_EAT + 1 + inv_slot(O("lobster"))]) act[WHEAD_EAT] = 1 + inv_slot(O("lobster"));
        ticks(3);
    }
    DV_TRY(go_npc(elvarg));
    DV_TRY(fight(elvarg, 5000));
    DV_TRY(TALK(QN_OZIACH));
    return expect(qdone(OSRS_QUEST_DRAGONSLAYER1), "Dragon Slayer I not done");
}

/** The Corsair Curse: Tock's voyage, the three theories ruled out (Tess's tooth-pick, the telescope's ogre, the clockwork doll), the
    gossip that Ithoi cooked and may be fired, his confession, the driftwood fire, then Ithoi up his ramp. */
static int q_corsair_curse(void) {
    if (qdone(OSRS_QUEST_CORSAIRCURSE)) return 1;
    CUR_Q = OSRS_QUEST_CORSAIRCURSE;
    DV_TRY(prepare(30, NULL, 0));
    DV_TRY(stash());
    DV_TRY(need("spade", 1) && need("tinderbox", 1) && need("trout", 10));
    DV_TRY(TALK(QN_TOCK_CROSSROADS, "What kind of help do you need?", "Sure, I'll try to help with your curse."));
    DV_TRY(TALK(QN_TOCK_RIMMINGTON, "Okay, I'm ready go to Corsair Cove."));
    DV_TRY(TALK(QN_ITHOI, "I hear you've been cursed."));
    DV_TRY(TALK(QN_ARSEN, "I hear you've been cursed."));
    DV_TRY(TALK(QN_COLIN, "I hear you've been cursed."));
    DV_TRY(TALK(QN_GNOCCI, "I hear you've been cursed."));
    DV_TRY(TALK(QN_TOCK_COVE, "Arsen says he gave you a sacred ogre relic."));
    DV_TRY(TALK(QN_TESS, "I've come to return what Arsen stole."));
    DV_TRY(TALK(QN_ARSEN));
    DV_TRY(OPLOC(QL_CC_TELESCOPE, 1));
    DV_TRY(TALK(QN_COLIN));
    DV_TRY(FUSE_LOC("spade", QL_CC_SAND, "Search for the possessed doll and face the consequences."));
    DV_TRY(TALK(QN_GNOCCI));
    DV_TRY(TALK(QN_TOCK_COVE, "I've ruled out all the Corsairs' theories...", "So what do I do now?"));
    DV_TRY(TALK(QN_GNOCCI, "I hear it happened straight after dinner."));
    DV_TRY(TALK(QN_ARSEN, "I hear Ithoi cooked the meal you ate that night.", "Okay, thanks."));
    DV_TRY(TALK(QN_ITHOI, "I hear you cooked the meal they ate before getting sick.", "Maybe because the Captain's thinking of firing you."));
    DV_TRY(TALK(QN_ITHOI, "I know you've faked the curse.", "I bet I can prove you're well enough to get up."));
    DV_TRY(FUSE_LOC("tinderbox", QL_CC_DRIFTWOOD));
    DV_TRY(TALK(QN_TOCK_COVE, "I've seen Ithoi running around. He's not sick at all.", "I'll be back."));
    DV_TRY(expect(qvar(OSRS_QUEST_CORSAIRCURSE) == 52, "Tock does not want Ithoi dead"));
    DV_TRY(LOC_OP(loc_near(QL_CC_RAMP, 2531, 2833, 0), 1));
    uint32_t ithoi = owned(QN_ITHOI_FIGHT);
    DV_TRY(expect(ithoi != WORLD_NONE32, "Ithoi did not come to fight"));
    DV_TRY(fight(ithoi, 3000));
    DV_TRY(TALK(QN_TOCK_COVE, "I've killed Ithoi for poisoning your crew."));
    return expect(qdone(OSRS_QUEST_CORSAIRCURSE), "The Corsair Curse not done");
}

/** Picks seq's options one menu after another in the open dialogue, then runs it to its end. */
static int menu_seq(const char* const* seq, int n) {
    for (int k = 0; k < n; k++) {
        UNTIL(world_quest_dialog_node(W, (uint32_t)AI) != OSRS_QUEST_NODE_END &&
                  OSRS_QUEST_NODES[world_quest_dialog_node(W, (uint32_t)AI)].kind == OSRS_QN_MENU, 20);
        if (!pick_option(&seq[k], 1)) return dv_fail("no menu offers %s", seq[k]);
        tick();
    }
    return converse(OPTS());
}
#define MENU_SEQ(...) menu_seq((const char* const[]){__VA_ARGS__}, (int)(sizeof((const char* const[]){__VA_ARGS__}) / sizeof(const char*)))

/** Reads held note obj (its Read op). */
static int read_note(const char* name) { return inv_op(O(name), 1) && (wait_idle(20), converse(OPTS())); }

/** Misthalin Mystery: Abigale's boat, Sid's barrel key, the three riddles (the painting's ruby key, the candles and the fuse, the piano's
    emerald key, the fireplace switches' sapphire key), the mirror, the killer's knife on Abigale, Mandy outside. */
static int q_misthalin_mystery(void) {
    if (qdone(OSRS_QUEST_MISTHALINMYSTERY)) return 1;
    CUR_Q = OSRS_QUEST_MISTHALINMYSTERY;
    DV_TRY(stash());
    for (int k = 0; k < 4 && !qvar(OSRS_QUEST_MISTHALINMYSTERY); k++) defend() || TALK(QN_ABIGALE, "Yes.");
    DV_TRY(expect(qvar(OSRS_QUEST_MISTHALINMYSTERY) == 5, "Abigale's plea never started the quest"));
    DV_TRY(OPLOC(QL_MM_BOAT, 1));
    DV_TRY(OPLOC(QL_MM_BUCKET, 1));
    DV_TRY(go(1615, 4828, 0, 0) && (wait_idle(80), converse(OPTS())));
    DV_TRY(expect(qvar(OSRS_QUEST_MISTHALINMYSTERY) == 20, "Sid never fell"));
    DV_TRY(FUSE_LOC("bucket_empty", QL_MM_BARREL));
    DV_TRY(OPLOC(QL_MM_BARREL, 1));
    DV_TRY(OPLOC(QL_MM_FRONT_DOOR, 1));
    DV_TRY(OPLOC(QL_MM_KNIFE, 1));
    DV_TRY(OPLOC(QL_MM_PINK_DOOR, 1));
    DV_TRY(OPLOC(QL_MM_NOTE_LIBRARY, 1) && read_note("mistmyst_clue_library"));
    DV_TRY(FUSE_LOC("knife", QL_MM_PAINTING));
    DV_TRY(OPLOC(QL_MM_PAINTING, 1));
    DV_TRY(OPLOC(QL_MM_RUBY_DOOR, 1));
    DV_TRY(OPLOC(QL_MM_SHELVES, 1));
    for (uint32_t c = QL_MM_CANDLE1; c <= QL_MM_CANDLE4; c++) DV_TRY(fuse_loc("tinderbox", qloc(c), OPTS()));
    DV_TRY(FUSE_LOC("tinderbox", QL_MM_FUSE));
    DV_TRY(OPLOC(QL_MM_RUBY_DOOR, 1));
    DV_TRY(expect(qvar(OSRS_QUEST_MISTHALINMYSTERY) == 65, "the wall never blew"));
    DV_TRY(OPLOC(QL_MM_TREE, 1, "Say nothing"));
    DV_TRY(OPLOC(QL_MM_NOTE_OUTSIDE, 1) && read_note("mistmyst_clue_outside"));
    DV_TRY(go_loc(qloc(QL_MM_PIANO), 1) && click(loc_class(qloc(QL_MM_PIANO), 1)) && MENU_SEQ("D", "E", "More keys", "A", "D"));
    DV_TRY(expect(qvar(OSRS_QUEST_MISTHALINMYSTERY) == 80, "the piano stayed shut"));
    DV_TRY(OPLOC(QL_MM_PIANO, 3));
    DV_TRY(OPLOC(QL_MM_EMERALD_DOOR, 1));
    DV_TRY(OPLOC(QL_MM_KITCHEN_DOOR, 1));
    DV_TRY(OPLOC(QL_MM_NOTE_KITCHEN, 1) && read_note("mistmyst_clue_kitchen"));
    DV_TRY(FUSE_LOC("knife", QL_MM_FIREPLACE));
    DV_TRY(go_loc(qloc(QL_MM_FIREPLACE), 1) && click(loc_class(qloc(QL_MM_FIREPLACE), 1)) &&
           MENU_SEQ("Sapphire", "More switches", "Diamond", "More switches", "Zenyte", "Emerald", "More switches", "Onyx", "Ruby"));
    DV_TRY(expect(qvar(OSRS_QUEST_MISTHALINMYSTERY) == 105, "the switches stayed locked"));
    DV_TRY(OPLOC(QL_MM_FIREPLACE, 1));
    DV_TRY(OPLOC(QL_MM_SAPPHIRE_DOOR, 1));
    uint32_t mirror = spawn_near(QN_MM_MIRROR, AG->p.x, AG->p.y, AG->plane);
    for (int k = 0; k < 4; k++) DV_TRY(NPC_OP(mirror, 1));
    DV_TRY(expect(qvar(OSRS_QUEST_MISTHALINMYSTERY) == 120, "the killer still stands"));
    DV_TRY(take(O("mistmyst_cutscene_knife"), 20) && wear_named("mistmyst_cutscene_knife"));
    DV_TRY(NPC_OP(owned(QN_MM_ABIGALE), 1));
    DV_TRY(OPLOC(QL_MM_SAPPHIRE_DOOR, 1));
    DV_TRY(TALK(QN_MANDY));
    return expect(qdone(OSRS_QUEST_MISTHALINMYSTERY), "Misthalin Mystery not done");
}

static int goal_cooks_assistant(void) { return q_cooks_assistant(); }
static int goal_below_ice_mountain(void) { return q_below_ice_mountain(); }
static int goal_corsair_curse(void) { return q_corsair_curse(); }
static int goal_misthalin_mystery(void) { return q_misthalin_mystery(); }
static int goal_dragon_slayer(void) { return q_dragon_slayer(); }
static int goal_shield_of_arrav(void) { return q_shield_of_arrav(); }
static int goal_pirates_treasure(void) { return q_pirates_treasure(); }
static int goal_x_marks_the_spot(void) { return q_x_marks_the_spot(); }

/** Great Kourend and back: X Marks the Spot, Veos's Port Piscarilius voyage (op 3) from his Port Sarim pier, the Port Piscarilius Veos's
    Port Sarim voyage (op 3) home. */
static int goal_kourend(void) {
    DV_TRY(q_x_marks_the_spot());
    DV_TRY(NPC_OP(spawn_near(QN_VEOS_SARIM, 3054, 3245, 0), 3));
    UNTIL(cheb(AG->p.x, AG->p.y, 1824, 3691) <= 1, 20);
    if (cheb(AG->p.x, AG->p.y, 1824, 3691) > 1) return dv_fail("Veos's voyage left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
    DV_TRY(NPC_OP(spawn_near(QN_VEOS_PISCARILIUS, 1825, 3691, 0), 3));
    UNTIL(cheb(AG->p.x, AG->p.y, 3055, 3245) <= 1, 20);
    return cheb(AG->p.x, AG->p.y, 3055, 3245) <= 1 ? 1 : dv_fail("the voyage home left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}
static int goal_prince_ali_rescue(void) { return q_prince_ali_rescue(); }
static int goal_ernest_the_chicken(void) { return q_ernest_the_chicken(); }
/** The Killerwatt plane (wiki Killerwatt plane): Ernest the Chicken, then Oddenstein's portal on the manor's top floor. */
static int goal_killerwatt(void) { return q_ernest_the_chicken() && go(2677, 5214, 2, 3); }
static int goal_sheep_shearer(void) { return q_sheep_shearer(); }
static int goal_imp_catcher(void) { return q_imp_catcher(); }
static int goal_witchs_potion(void) { return q_witchs_potion(); }
static int goal_dorics_quest(void) { return q_dorics_quest(); }
static int goal_romeo_juliet(void) { return q_romeo_juliet(); }
static int goal_restless_ghost(void) { return q_restless_ghost(); }
static int goal_goblin_diplomacy(void) { return q_goblin_diplomacy(); }
static int goal_vampyre_slayer(void) { return q_vampyre_slayer(); }
static int goal_knights_sword(void) { return q_knights_sword(); }
static int goal_black_knights_fortress(void) { return q_black_knights_fortress(); }
static int goal_demon_slayer(void) { return q_demon_slayer(); }

static const Goal ACHIEVE_QUESTS_F2P[] = {
    {"quest: Cook's Assistant", goal_cooks_assistant, 30000, 1, NULL},
    {"quest: Sheep Shearer", goal_sheep_shearer, 30000, 1, NULL},
    {"quest: X Marks the Spot", goal_x_marks_the_spot, 60000, 1, NULL},
    {"transport: Veos to Great Kourend and back (after X Marks the Spot)", goal_kourend, 80000, 1, NULL},
    {"quest: Imp Catcher", goal_imp_catcher, 60000, 1, NULL},
    {"quest: Witch's Potion", goal_witchs_potion, 40000, 1, NULL},
    {"quest: Doric's Quest", goal_dorics_quest, 40000, 1, NULL},
    {"quest: Romeo & Juliet", goal_romeo_juliet, 30000, 1, NULL},
    {"quest: The Restless Ghost", goal_restless_ghost, 20000, 1, NULL},
    {"quest: Goblin Diplomacy, dyes from Aggie", goal_goblin_diplomacy, 60000, 1, NULL},
    {"quest: Vampyre Slayer", goal_vampyre_slayer, 300000, 1, NULL},
    {"quest: The Knight's Sword", goal_knights_sword, 250000, 1, NULL},
    {"quest: Black Knights' Fortress", goal_black_knights_fortress, 400000, 1, NULL},
    {"quest: Demon Slayer", goal_demon_slayer, 300000, 1, NULL},
    {"quest: Pirate's Treasure", goal_pirates_treasure, 60000, 1, NULL},
    {"quest: Prince Ali Rescue", goal_prince_ali_rescue, 80000, 1, NULL},
    {"quest: Ernest the Chicken", goal_ernest_the_chicken, 40000, 1, NULL},
    {"travel: Killerwatt plane (after Ernest the Chicken)", goal_killerwatt, 60000, 1, NULL},
    {"quest: Shield of Arrav (both gangs)", goal_shield_of_arrav, 60000, 2, NULL},
    {"quest: Dragon Slayer I (from the 32 QP chain)", goal_dragon_slayer, 2000000, 1, NULL},
    {"quest: Below Ice Mountain (from the 16 QP chain)", goal_below_ice_mountain, 600000, 1, NULL},
    {"quest: The Corsair Curse", goal_corsair_curse, 300000, 1, NULL},
    {"quest: Misthalin Mystery", goal_misthalin_mystery, 200000, 1, NULL},
};
