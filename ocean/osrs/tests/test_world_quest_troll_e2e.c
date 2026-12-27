/* Death Plateau and Troll Stronghold end to end through the osrs_world env's action heads on one fresh account (every class checked
   against the mask). Setup between steps only moves the agent next to the next target, seeds the stats the quests ask for (combat 99,
   Agility 30, Thieving 60), heals between fights and adds what a player would buy or gather (Asgarnian ale, coins, an iron bar, bread,
   trout, a rune scimitar). Every quest action is a PRIMARY, INV, EQUIP or IFACE class:
   - Death Plateau: Denulth, Eohric, Harold (refuses, Eohric's tip, an ale, dice at 1000 coins until Harold is broke and writes the IOU),
     the IOU read into the combination, the five stone balls taken from the floor and used on the stone mechanism (door unlocks), Saba,
     Tenzing, Dunstan, Denulth's certificate, Dunstan's spiked boots, Tenzing's supplies and map, a walk into the scouting zone, Denulth:
     done with the cache QP and XP and steel claws.
   - Troll Stronghold: Denulth starts it, Tenzing sells climbing boots (worn through EQUIP), the boots rock at 2856,3612 climbed, Dad's
     challenge accepted and Dad killed, the arena exit opened, the stronghold entered, a troll general killed for the prison key, the
     prison door unlocked, Twig and Berry pickpocketed (or killed) for the cell keys, both cells unlocked, the secret exit, Dunstan: done
     with the cache QP, the wiki's 2,000 Agility XP and the law talisman. */
#include "ocean/osrs/tests/world_heads_fixture.h"

enum { NPC_DENULTH = 4083, NPC_SABA = 4093, NPC_TENZING = 4094, NPC_HAROLD = 4101, NPC_EOHRIC = 4103, NPC_DUNSTAN = 4105, NPC_EADGAR = 4118,
       NPC_GODRIC = 4119, NPC_GENERAL = 4120, NPC_DAD = 4130, NPC_TWIG = 4133, NPC_BERRY = 4134 };
enum { LOC_MECH_CORNER = 3676, LOC_MECH_SIDE = 3677, LOC_TROLL_ROCKS = 3748, LOC_ARENA_EXIT = 3785, LOC_STRONGHOLD_DOOR = 3771,
       LOC_PRISON_DOOR = 3780, LOC_CELL_EADGAR = 3765, LOC_CELL_GODRIC = 3767, LOC_STRONGHOLD_EXIT = 3761, LOC_SECRET_DOOR = 3762 };

#define TRY_STEP(x)       \
    do {                  \
        if (!(x)) return 0; \
    } while (0)

static WorldLoc loc_at(uint32_t cache_id, int x, int y, int plane) {
    uint32_t t = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane);
    for (uint32_t i = 0; i < W->s->loc_count; i++)
        if (W->s->loc_def_cache_id[W->s->locs[i].def] == cache_id && loc_tile(i) == t) return static_loc(i);
    world_abort("troll e2e: no such loc placement");
    return (WorldLoc){0};
}

static int idle(void) {
    return AG->ix.kind == WORLD_TARGET_NONE && AG->delay_state == WORLD_DELAY_NONE && AG->modal == WORLD_MODAL_NONE && AG->route_i >= AG->route_n;
}

/** Pages auto-continue, menus take options in order (IFACE window class), delays run out; 1 when the agent is idle with no dialogue. */
static int dialog_seq(const char* const* opts, int n) {
    int next = 0;
    for (int t = 0; t < 400; t++) {
        uint16_t node = world_quest_dialog_node(W, 0);
        if (node == OSRS_QUEST_NODE_END && idle()) return next == n;
        if (node != OSRS_QUEST_NODE_END && OSRS_QUEST_NODES[node].kind == OSRS_QN_MENU) {
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
            int pick = -1;
            for (int k = 0; k < m->a && next < n && pick < 0; k++)
                if (!strcmp(OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text], opts[next])) pick = k;
            if (pick < 0 || !mask()[WMASK_IFACE + WIF_WIN + pick]) {
                printf("  menu without option [%s]:", next < n ? opts[next] : "-");
                for (int k = 0; k < m->a; k++) printf(" [%s]", OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text]);
                printf("\n");
                return 0;
            }
            act[WHEAD_IFACE] = WIF_WIN + pick;
            next++;
        }
        tick();
    }
    return 0;
}

static int chat(uint16_t npc, const char* const* opts, int n) { return talk(spawn_of(npc), 1) && dialog_seq(opts, n); }

static int chat0(uint16_t npc) { return chat(npc, NULL, 0); }

/** PRIMARY class c, then steps until the agent is idle again. */
static int click(int c) {
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(idle() && world_quest_dialog_node(W, 0) == OSRS_QUEST_NODE_END, 60);
    return 1;
}

static int op_loc(WorldLoc l, int op) {
    if (!place_by_loc(l, 3)) return 0;
    return click(loc_class(l, op));
}

static int use_loc(uint16_t obj, WorldLoc l) {
    if (!place_by_loc(l, 3)) return 0;
    if (!use_on_loc(obj, l)) return 0;
    UNTIL(idle() && world_quest_dialog_node(W, 0) == OSRS_QUEST_NODE_END, 60);
    return 1;
}

static int take_near(uint16_t obj) {
    int c = obj_take_class(obj);
    uint32_t n0 = held(obj);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(held(obj) > n0, 40);
    return held(obj) > n0;
}

static void heal(void) { AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS]; }

static uint32_t var_of(int quest) { return osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[quest].progress); }

typedef struct {
    uint32_t qp, xp[OSRS_SKILL_COUNT], items[8];
} Snapshot;

static Snapshot snap(int q) {
    Snapshot s = {osrs_quest_points(AG->quest), {0}, {0}};
    memcpy(s.xp, AG->p.xp_tenths, sizeof(s.xp));
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
    for (int i = 0; i < d->reward_count; i++) s.items[i] = held(OSRS_QUEST_REWARDS[d->reward_first + i].obj);
    return s;
}

/** Done, exactly the cache row's QP and XP plus extra_xp tenths of extra_skill, and the reward items. */
static int check_done(const char* name, int q, const Snapshot* s, OsrsSkill extra_skill, uint32_t extra_xp) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
    int ok = osrs_quest_status(AG->quest, q) == OSRS_QUEST_DONE && osrs_quest_points(AG->quest) - s->qp == d->qp;
    uint32_t want[OSRS_SKILL_COUNT] = {0};
    for (int i = d->xp_first; i < d->xp_first + d->xp_count; i++) want[OSRS_QUEST_XPS[i].stat] += OSRS_QUEST_XPS[i].xp_tenths;
    want[extra_skill] += extra_xp;
    for (int k = 0; k < OSRS_SKILL_COUNT; k++) ok &= AG->p.xp_tenths[k] - s->xp[k] == want[k];
    for (int i = 0; i < d->reward_count; i++) ok &= held(OSRS_QUEST_REWARDS[d->reward_first + i].obj) - s->items[i] == OSRS_QUEST_REWARDS[d->reward_first + i].qty;
    CHECK(ok, "%s done with the exact QP, XP and rewards (status %d, qp +%u)", name, osrs_quest_status(AG->quest, q), osrs_quest_points(AG->quest) - s->qp);
    return ok;
}

/** One quest step: ok and the quest at stage want (0: any stage). */
static int step(int quest, const char* what, int ok, uint32_t want) {
    uint32_t p = var_of(quest);
    ok = ok && (!want || p == want);
    printf("  %-44s %s, stage %u at %d,%d,%d\n", what, ok ? "ok" : "FAILED", p, AG->p.x, AG->p.y, AG->plane);
    CHECK(ok, "%s (stage %u, want %u)", what, p, want);
    return ok;
}

#define DP(what, ok, want) TRY_STEP(step(OSRS_QUEST_DEATHPLATEAU, what, ok, want))
#define TS(what, ok, want) TRY_STEP(step(OSRS_QUEST_TROLLSTRONGHOLD, what, ok, want))

static void kit(const char* name, uint32_t n) {
    if (!osrs_obj_inv_add(&AG->inv, obj_named(name), n)) world_abort("troll e2e: kit does not fit");
}

/** Harold's gold, from the agent's coin ledger: 100 at the start plus the agent's net losses. */
static uint32_t harold_gold(void) { return 100 + 20000 - held(obj_named("coins")); }

/** One game at the smallest offered bet Harold cannot cover (a win bankrupts him), else 1000. */
static int harold_game(void) {
    static const char* const bets[] = {"10 coins", "50 coins", "100 coins", "500 coins", "1000 coins"};
    static const uint32_t amount[] = {10, 50, 100, 500, 1000};
    int k = 0;
    while (k < 4 && amount[k] <= harold_gold()) k++;
    const char* opts[] = {"Would you like to gamble?", bets[k]};
    return chat(NPC_HAROLD, opts, 2);
}

/** Up to six games sober, then a Blurberry Special (Harold can no longer count) and games until he writes the IOU. */
static int harold_dice(void) {
    static const char* const drink[] = {"Can I buy you a drink?"};
    int games = 0, blurb = 0;
    while (var_of(OSRS_QUEST_DEATHPLATEAU) == 50 && games < 40) {
        if (games == 6 && !blurb) {
            kit("blurberry_special", 1);
            blurb = chat(NPC_HAROLD, drink, 1) && !held(obj_named("blurberry_special"));
            if (!blurb) return 0;
        }
        games++;
        if (!harold_game()) return 0;
    }
    printf("  %d dice games until Harold wrote the IOU (%s), coins held %u\n", games, blurb ? "after a Blurberry Special" : "sober", held(obj_named("coins")));
    return var_of(OSRS_QUEST_DEATHPLATEAU) == 55 && held(obj_named("death_iou")) == 1;
}

/** The five balls taken from the floor of the mechanism room and used each on its tile of the stone mechanism; a second ball on an
    occupied tile stays held. */
static int stone_balls(void) {
    static const char* const color[] = {"death_cannonball_blue", "death_cannonball_yellow", "death_cannonball_red", "death_cannonball_purple",
                                        "death_cannonball_green"};
    static const int at[5][3] = {{2894, 3562, LOC_MECH_CORNER}, {2895, 3562, LOC_MECH_CORNER}, {2894, 3563, LOC_MECH_SIDE},
                                 {2895, 3563, LOC_MECH_SIDE},   {2895, 3564, LOC_MECH_CORNER}};
    place_at(2893, 3563, 0);
    for (int k = 0; k < 5; k++)
        if (!take_near(obj_named(color[k]))) return 0;
    for (int k = 0; k < 5; k++) {
        WorldLoc l = loc_at((uint32_t)at[k][2], at[k][0], at[k][1], 0);
        if (!use_loc(obj_named(color[k]), l) || held(obj_named(color[k]))) return 0;
        if (k == 0) {
            int refused = use_loc(obj_named(color[1]), l) && held(obj_named(color[1])) == 1;
            CHECK(refused, "a second stone ball on an occupied mechanism tile stays held");
        }
    }
    return 1;
}

/** Walks from the first open tile west of the scouting zone onto the zone's edge through a WALK class. */
static int scout_walk(void) {
    for (int y = 3608; y <= 3615; y++) {
        if (!world_step_mask(W, 2863, (uint32_t)y, 0) || !world_step_mask(W, 2864, (uint32_t)y, 0)) continue;
        world_agent_place(W, 0, 2863, (uint32_t)y, 0);
        tick();
        int c = WACT_WALK + (WOBS_GRID_R + 1) * WOBS_GRID + WOBS_GRID_R;
        if (!mask()[WMASK_PRIMARY + c]) continue;
        act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->p.x == 2864, 10);
        return dialog_seq(NULL, 0);
    }
    return 0;
}

static int death_plateau(void) {
    static const char* const start[] = {"Do you have any quests for me?", "No but perhaps I could try and find one?"};
    static const char* const guard[] = {"I'm looking for the guard that was on last night."};
    static const char* const duty[] = {"You're the guard that was on duty last night?"};
    static const char* const saba[] = {"Do you know of another way up Death Plateau?"};
    static const char* const tenzing[] = {"OK, I'll get those for you."};
    Snapshot s = snap(OSRS_QUEST_DEATHPLATEAU);
    DP("Denulth starts the quest", chat(NPC_DENULTH, start, 2), 10);
    DP("Eohric names Harold", chat(NPC_EOHRIC, guard, 1), 20);
    DP("Harold refuses to talk", chat(NPC_HAROLD, duty, 1), 30);
    DP("Eohric: buy him a drink", chat0(NPC_EOHRIC), 40);
    kit("asgarnian_ale", 1);
    kit("coins", 20000);
    static const char* const first[] = {"Would you like to gamble?", "500 coins"};
    DP("an Asgarnian ale for Harold, a first game", chat(NPC_HAROLD, first, 2) && !held(obj_named("asgarnian_ale")), 0);
    DP("dice with Harold until the IOU", harold_dice(), 55);
    tick();
    act[WHEAD_INV] = inv_class(obj_named("death_iou"), 1);
    tick();
    UNTIL(idle() && world_quest_dialog_node(W, 0) == OSRS_QUEST_NODE_END, 40);
    DP("the IOU read: the combination", held(obj_named("death_combination")) == 1, 60);
    DP("five stone balls on the stone mechanism", stone_balls(), 70);
    DP("Saba knows of a Sherpa", chat(NPC_SABA, saba, 1), 70);
    DP("Tenzing's climbing boots", chat(NPC_TENZING, tenzing, 1) && held(obj_named("death_climbingboots")) == 1, 70);
    DP("Dunstan wants his son in the Guard", chat0(NPC_DUNSTAN), 70);
    DP("Denulth's certificate", chat0(NPC_DENULTH) && held(obj_named("death_entrancecert")) == 1, 70);
    kit("iron_bar", 1);
    DP("Dunstan's spiked boots", chat0(NPC_DUNSTAN) && held(obj_named("death_spikedboots")) == 1, 70);
    kit("bread", 10);
    kit("trout", 10);
    DP("Tenzing's supplies and the map", chat0(NPC_TENZING) && held(obj_named("death_secretwaymap")) == 1 && !held(obj_named("trout")), 70);
    DP("the secret path scouted", scout_walk(), 70);
    DP("Denulth takes the map and the combination", chat0(NPC_DENULTH), 80);
    return check_done("death plateau", OSRS_QUEST_DEATHPLATEAU, &s, OSRS_SKILL_ATTACK, 0);
}

static int climb_boots_rock(void) {
    WorldLoc rock = loc_at(LOC_TROLL_ROCKS, 2856, 3612, 0);
    for (int attempt = 0; attempt < 20 && AG->p.y != 3613; attempt++) {
        world_agent_place(W, 0, 2856, 3611, 0);
        tick();
        click(loc_class(rock, 1));
        heal();
    }
    return AG->p.y == 3613;
}

/** Attack class clicks on npc's spawn until it despawns dead; hitpoints topped up every tick in place of the food a player eats. */
static int kill_type(uint16_t npc) {
    uint32_t i = spawn_of(npc);
    place_by_npc(i);
    for (int t = 0; t < 600 && W->npcs[i].mode != WORLD_NPC_DEAD; t++) {
        heal();
        if (AG->ix.kind == WORLD_TARGET_NONE) act[WHEAD_PRIMARY] = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
        tick();
    }
    heal();
    return W->npcs[i].mode == WORLD_NPC_DEAD;
}

static int pickpocket(uint16_t npc, uint16_t key) {
    uint32_t i = spawn_of(npc);
    for (int t = 0; t < 600 && !held(key); t++) {
        heal();
        if (take_near(key)) {
            printf("  %s killed, its key taken from the floor\n", OSRS_NPC_DEF_NAMES[W->combat.npc[i].def][0]);
            break;
        }
        if (!idle() || W->npcs[i].mode == WORLD_NPC_DEAD) {
            tick();
            continue;
        }
        if (W->npcs[i].plane != AG->plane || cheb(AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y) > 3) place_by_npc(i);
        int c = npc_class(i, 3);
        if (c) act[WHEAD_PRIMARY] = c;
        tick();
    }
    return held(key) == 1;
}

static int troll_stronghold(void) {
    static const char* const start[] = {"How goes your fight with the trolls?", "Is there anything I can do to help?", "I'll get Godric back!"};
    static const char* const boots[] = {"Can I buy some Climbing boots?", "OK, sounds good.", "Nothing, thanks!"};
    static const char* const dad[] = {"I accept your challenge!"};
    uint16_t climbing = obj_named("death_climbingboots");
    TS("Denulth: I'll get Godric back", chat(NPC_DENULTH, start, 3), 10);
    TS("Tenzing sells climbing boots", chat(NPC_TENZING, boots, 3) && held(climbing) == 1, 10);
    world_agent_place(W, 0, 2856, 3611, 0);
    tick();
    TS("the boots rock refused without boots worn", click(loc_class(loc_at(LOC_TROLL_ROCKS, 2856, 3612, 0), 1)) && AG->p.y == 3611, 10);
    TS("climbing boots worn", equip(climbing), 10);
    TS("the boots rock climbed", climb_boots_rock(), 10);
    WorldLoc exit = loc_at(LOC_ARENA_EXIT, 2916, 3629, 0);
    world_agent_place(W, 0, 2916, 3628, 0);
    tick();
    TS("the arena exit refused before Dad", click(loc_class(exit, 1)) && AG->p.y == 3628, 10);
    TS("Dad's challenge accepted", chat(NPC_DAD, dad, 1), 10);
    TS("Dad killed", kill_type(NPC_DAD), 20);
    world_agent_place(W, 0, 2916, 3628, 0);
    tick();
    TS("the arena exit opened", click(loc_class(exit, 1)) && AG->p.y == 3629, 20);
    TS("into the stronghold", op_loc(loc_at(LOC_STRONGHOLD_DOOR, 2839, 3689, 0), 1) && AG->plane == 2, 20);
    uint16_t pkey = obj_named("troll_key_prison");
    TS("a troll general killed", kill_type(NPC_GENERAL), 20);
    TS("the prison key taken", take_near(pkey), 20);
    TS("the prison door unlocked", op_loc(loc_at(LOC_PRISON_DOOR, 2848, 10107, 1), 1) && !held(pkey), 30);
    TS("Twig's key", pickpocket(NPC_TWIG, obj_named("troll_key_godric")), 30);
    TS("Godric's cell unlocked", op_loc(loc_at(LOC_CELL_GODRIC, 2832, 10078, 0), 1), 40);
    TS("Berry's key", pickpocket(NPC_BERRY, obj_named("troll_key_eadgar")), 40);
    TS("Eadgar's cell unlocked", op_loc(loc_at(LOC_CELL_EADGAR, 2832, 10082, 0), 1) && !held(obj_named("troll_key_eadgar")), 40);
    TS("out through the secret exit", op_loc(loc_at(LOC_STRONGHOLD_EXIT, 2823, 10048, 0), 1) && AG->plane == 0 && AG->p.y < 4000, 40);
    TS("the secret door opens from outside now", op_loc(loc_at(LOC_SECRET_DOOR, 2827, 3647, 0), 1) && AG->p.y > 9000, 40);
    Snapshot s = snap(OSRS_QUEST_TROLLSTRONGHOLD);
    TS("Dunstan: Godric is home", chat0(NPC_DUNSTAN), 50);
    return check_done("troll stronghold", OSRS_QUEST_TROLLSTRONGHOLD, &s, OSRS_SKILL_AGILITY, 20000);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    osrs_obj_inv_clear(&AG->inv);
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&AG->p, (OsrsSkill)k, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 30);
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 60);
    kit("rune_scimitar", 1);
    tick();
    CHECK(equip(obj_named("rune_scimitar")), "rune scimitar wielded");
    printf("death plateau\n");
    int dp = death_plateau();
    printf("troll stronghold\n");
    int ts = dp && troll_stronghold();
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("death plateau %s, troll stronghold %s\n", dp ? "done" : "NOT DONE", ts ? "done" : "NOT DONE");
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
