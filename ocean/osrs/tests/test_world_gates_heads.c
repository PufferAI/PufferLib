/* The Kalphite Lair ropes and the Underground Pass entrance through the osrs_world env's action heads (every class checked against the
   mask). Setup places the agent, gives ropes, sets quest progress and drops the agent's queue as a death does; every click is a head class:
   - the lair entrance shows no Climb-down until a rope is used on it (spent); the rope shows for this agent only; Climb-down lands in the
     lair and the lair's rope climbs back out; the rope is gone 2 minutes (200 ticks) after the tie
   - with the untie queue dropped (a death), a Climb-down past 200 ticks finds the rope gone and unties the entrance instead
   - the Queen's chamber entrance takes its own rope the same way and lands in her chamber, whose rope climbs back
   - the Underground Pass cave entrance refuses without Biohazard, then without the quest started, and lets the agent in once Koftik is met
     (progress 2)
   - the Killerwatt portal (a multiloc on a var Ernest the Chicken's completion writes; its edge needs Ernest done) is hidden before, shows
     Enter after, and lands in the plane
   - the Ranging Guild door refuses Ranged 39 from outside, lets Ranged 40 in and anyone out (an over-open edge gated in gates.qst)
   - agility shortcuts no skill row binds traverse their shortest-path edge: the Edgeville Dungeon monkey bars (Agility 15, 8 ticks, 20 xp)
     and the Wilderness Agility Course gate (Agility 52) refuse a level below and cross at it
   - on the Wilderness course the pipe requires 49 and a southern approach; the rocks require 52 and award no bonus outside a lap
   - the Ardougne log balance at Agility 33 rolls its wiki chart (90/250) on every walk across: over 30 walks both outcomes come up, a
     failure stays and pays 2 xp, a crossing 4
   - the Karamja log balance (a shortest-path transport) rolls its LostCity chart (90/250) at Agility 1 over 20 walks, poison cured: a
     failure stays, takes
     hp * 6 / 100 + 1 and pays 2 xp, a crossing lands on the far bank unhurt and pays its row's xp
   - Lumbridge Castle's south staircase (spiralstairsbottom_3, a new id for shortest-path's 16671): Climb-up lands on the first floor,
     Top-floor on the second, and the top's Bottom-floor back on the ground; the Grand Tree's bottom ladder Top-Floor lands on its top
   - the Watchtower ladder at quest completion and after reading the scroll: the same click from the same side changes destination
   - Krystilia, locked in the Edgeville jail cell, assigns a task on Assignment, opens her shop on Trade and the Slayer interface on Rewards
     from outside the bars
   - Aub, the Nemus Retreat gardener OpenRune spawns inside her tree patch (world_npc_move.tsv), opens her shop on Trade
   - a duck (moveRestrict Blocked) swims: over 400 ticks it leaves its spawn on water tiles only, and a magic shortbow shot from the bank
     lands on it
   - Peer the Seer's door (The Fremennik Trials, a combination lock): his Yes banks everything; the door's Solve opens the lock with four
     wheels at A in the obs and exactly the eight wheel buttons and Confirm in the IFACE mask; each button turns its wheel one letter with
     wrap (A up thrice is D, A down once is Z); a wrong word closes the lock and the door keeps showing its riddle; the riddle's word lets
     the door pass the agent in */
#include "ocean/osrs/tests/world_heads_fixture.h"

static uint32_t want_cache;
static int is_want(uint32_t i, uint16_t def) { return (void)i, W->s->loc_def_cache_id[def] == want_cache; }

static WorldLoc loc_at(uint32_t cache, int x, int y, int plane) {
    want_cache = cache;
    return nearest_loc(x, y, plane, is_want);
}

static int click_loc(WorldLoc l, int op) {
    int c = loc_class(l, op);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    return 1;
}

static int is_krystilia(uint32_t i) { return W->s->npc_spawns[i].npc == 7663; }
static int is_aub(uint32_t i) { return W->s->npc_spawns[i].npc == 14514; }

static void quest_set(int q, uint32_t value) { osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[q].progress, value); }

static int is_peer(uint32_t i) { return W->s->npc_spawns[i].npc == 3895; }

/** Waits for the quest dialogue's menu and picks option; 0 when no menu came or it lacks option. */
static int pick(const char* option) {
    UNTIL(quest_menu(), 30);
    if (!pick_option(&option, 1)) return 0;
    tick();
    return 1;
}

static void press(int button, int n) {
    for (int k = 0; k < n; k++) act[WHEAD_IFACE] = WIF_WIN + button, tick();
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 2, 1, over, 2);
    E = &v.envs[0], W = E->world;
    drive(0);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&AG->p, (OsrsSkill)s, 99);
    uint16_t rope = obj_named("rope");
    osrs_obj_inv_add(&AG->inv, rope, 3);
    tick();
    WorldLoc lair = loc_at(3827, 3227, 3108, 0), lair_rope = loc_at(3829, 3483, 3510, 2), chamber = loc_at(23609, 3509, 3497, 2),
             chamber_rope = loc_at(3832, 3508, 3494, 0), upass = loc_at(3213, 2433, 3313, 0);

    CHECK(place_by_loc(lair, 3), "placed by the lair entrance");
    int bare = !loc_class(lair, 1);
    int tied = use_on_loc(rope, lair);
    UNTIL(held(rope) == 2, 10);
    uint32_t tied_at = W->tick;
    tied &= held(rope) == 2 && loc_class(lair, 1);
    int own = world_quest_view(AG, OSRS_QUEST_MULTI_LOC, 3827) != world_quest_view(&W->agents[1], OSRS_QUEST_MULTI_LOC, 3827);
    int down = click_loc(lair, 1);
    UNTIL(AG->plane == 2, 10);
    down &= AG->plane == 2 && cheb(AG->p.x, AG->p.y, 3483, 9510) <= 1;
    int up = click_loc(lair_rope, 1);
    UNTIL(AG->plane == 0, 10);
    up &= AG->plane == 0 && cheb(AG->p.x, AG->p.y, 3226, 3108) <= 1;
    while (W->tick < tied_at + 195) tick();
    int kept = loc_class(lair, 1) != 0;
    while (W->tick < tied_at + 205) tick();
    int gone = !loc_class(lair, 1);
    report("lair rope", bare && tied && own && down && up && kept && gone,
           "no Climb-down bare %d; a rope used on it, spent, Climb-down shown %d, to this agent only %d; Climb-down into the lair %d, its rope "
           "out %d; still tied 195 ticks on %d, gone 205 ticks on %d",
           bare, tied, own, down, up, kept, gone);

    int retied = use_on_loc(rope, lair);
    UNTIL(held(rope) == 1, 10);
    tied_at = W->tick;
    retied &= held(rope) == 1;
    AG->queue_n = 0;
    while (W->tick < tied_at + 201) tick();
    int stale = loc_class(lair, 1) != 0, refused = click_loc(lair, 1);
    ticks(4);
    refused &= AG->plane == 0 && !loc_class(lair, 1);
    report("lair rope, death", retied && stale && refused,
           "tied again %d; its untie queue dropped, Climb-down still shown past 200 ticks %d, clicked: no climb and the rope gone %d", retied, stale,
           refused);

    CHECK(place_by_loc(chamber, 3), "placed by the Queen's chamber entrance");
    int chamber_bare = !loc_class(chamber, 1), chamber_tied = use_on_loc(rope, chamber);
    UNTIL(!held(rope), 10);
    chamber_tied &= !held(rope);
    int chamber_down = click_loc(chamber, 1);
    UNTIL(AG->plane == 0, 10);
    chamber_down &= AG->plane == 0 && cheb(AG->p.x, AG->p.y, 3508, 9493) <= 1;
    int chamber_up = click_loc(chamber_rope, 1);
    UNTIL(AG->plane == 2, 10);
    chamber_up &= AG->plane == 2;
    report("chamber rope", chamber_bare && chamber_tied && chamber_down && chamber_up,
           "no Climb-down bare %d; rope tied %d; Climb-down into the Queen's chamber %d; its rope back up %d", chamber_bare, chamber_tied, chamber_down,
           chamber_up);

    CHECK(place_by_loc(upass, 3), "placed by the Underground Pass entrance");
    int refusals = 0;
    for (int k = 0; k < 3; k++) {
        if (k == 1) quest_set(OSRS_QUEST_BIOHAZARD, OSRS_QUEST_DEFS[OSRS_QUEST_BIOHAZARD].endstate);
        if (k == 2) quest_set(OSRS_QUEST_UNDERGROUNDPASS, OSRS_QUEST_DEFS[OSRS_QUEST_UNDERGROUNDPASS].unstartedstate + 2u);
        if (!click_loc(upass, 1)) break;
        UNTIL(AG->p.y > 9000, 12);
        refusals += k < 2 && AG->p.y < 9000;
    }
    int entered = AG->p.y > 9000 && cheb(AG->p.x, AG->p.y, 2495, 9714) <= 1;
    report("underground pass", refusals == 2 && entered,
           "Enter refused without Biohazard and without the quest started (%d of 2), with Koftik met the pass at %d,%d", refusals, AG->p.x, AG->p.y);

    WorldLoc portal = loc_at(11355, 3110, 3363, 2);
    CHECK(place_by_loc(portal, 3), "placed by the Killerwatt portal");
    tick();
    int hidden = 1;
    for (int k = 1; k <= 5; k++) hidden &= !loc_class(portal, k);
    quest_set(OSRS_QUEST_ERNESTTHECHICKEN, OSRS_QUEST_DEFS[OSRS_QUEST_ERNESTTHECHICKEN].endstate);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_VAR_REFS[world_quest_multi(OSRS_QUEST_MULTI_LOC, 11355)->var], 1);
    tick();
    int shown = 0;
    for (int k = 1; k <= 5 && !shown; k++) shown = click_loc(portal, k) ? k : 0;
    UNTIL(AG->p.x < 3000, 30);
    report("killerwatt portal", hidden && shown && AG->plane == 2 && cheb(AG->p.x, AG->p.y, 2677, 5214) <= 2,
           "hidden before %d; op %d clicked after the var; the agent at %d,%d,%d (message %u)", hidden, shown, AG->p.x, AG->p.y, AG->plane, AG->message);

    WorldLoc rg = loc_at(11665, 2658, 3438, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 39);
    place_at(2657, 3439, 0);
    int out_refused = click_loc(rg, 1);
    ticks(6);
    out_refused &= AG->p.x <= 2658 && AG->p.y >= 3438;
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 40);
    int in = click_loc(rg, 1);
    ticks(6);
    in &= AG->p.x > 2658 || AG->p.y < 3438;
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 1);
    int left = click_loc(rg, 1);
    ticks(6);
    left &= AG->p.x <= 2658 && AG->p.y >= 3438;
    report("ranging guild", out_refused && in && left, "Ranged 39 refused %d; Ranged 40 in %d; Ranged 1 out %d (at %d,%d)", out_refused, in, left, AG->p.x, AG->p.y);

    const struct {
        const char* name;
        uint32_t loc;
        int x, y, to_x, to_y, level, wait;
        uint32_t xp;
    } cuts[] = {{"monkey bars", 23566, 3120, 9963, 3120, 9970, 15, 12, 200},
                {"wildy course gate", 23555, 2998, 3916, 2998, 3931, 52, 6, 0},
                {"wildy pipe", 23137, 3004, 3937, 3004, 3950, 49, 15, 125},
                {"wildy rocks", 23640, 2992, 3936, 2993, 3933, 52, 10, 0}};
    for (size_t k = 0; k < sizeof(cuts) / sizeof(cuts[0]); k++) {
        WorldLoc l = loc_at(cuts[k].loc, cuts[k].x, cuts[k].y, 0);
        world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, cuts[k].level - 1);
        place_at(cuts[k].x, cuts[k].y, 0);
        int refused = !click_loc(l, 1);
        world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, cuts[k].level);
        tick();
        uint32_t xp = AG->p.xp_tenths[OSRS_SKILL_AGILITY];
        int crossed = click_loc(l, 1);
        ticks(cuts[k].wait);
        crossed &= AG->p.x == cuts[k].to_x && AG->p.y == cuts[k].to_y && AG->plane == 0;
        report(cuts[k].name, refused && crossed && AG->p.xp_tenths[OSRS_SKILL_AGILITY] - xp == cuts[k].xp,
               "Agility %d refused %d; Agility %d crossed %d (at %d,%d), %u xp tenths", cuts[k].level - 1, refused, cuts[k].level, crossed, AG->p.x, AG->p.y,
               AG->p.xp_tenths[OSRS_SKILL_AGILITY] - xp);
    }

    WorldLoc pipe = loc_at(23137, 3004, 3938, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 49);
    place_at(3003, 3938, 0);
    uint32_t pipe_xp = xp(OSRS_SKILL_AGILITY);
    CHECK(click_loc(pipe, 1) && AG->message == WORLD_MSG_NOTHING_INTERESTING, "pipe click offered but refused from the west");
    ticks(15);
    CHECK(AG->p.x == 3003 && AG->p.y == 3938 && AG->plane == 0 && xp(OSRS_SKILL_AGILITY) == pipe_xp,
          "pipe refuses a western approach without moving or paying xp");

    WorldLoc west = loc_at(16546, 2599, 3336, 0), east = loc_at(16548, 2601, 3336, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 33);
    place_at(2598, 3336, 0);
    uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_AGILITY];
    int crossings = 0, failures = 0;
    for (int k = 0; k < 30; k++) {
        int x = AG->p.x;
        click_loc(x <= 2598 ? west : east, 1);
        ticks(20);
        crossings += AG->p.x != x, failures += AG->p.x == x;
    }
    uint32_t gained = AG->p.xp_tenths[OSRS_SKILL_AGILITY] - xp0;
    report("log balance", crossings && failures && gained == 40u * (uint32_t)crossings + 20u * (uint32_t)failures,
           "30 walks: %d crossings, %d failures, %u xp tenths", crossings, failures, gained);

    const SkillShortcut* kl = world_shortcut(23644);
    WorldLoc kw = loc_at(23644, 2907, 3049, 0), ke = loc_at(23644, 2909, 3049, 0);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_HITPOINTS, 99);
    AG->c.toxin = WORLD_TOXIN_NONE;
    place_at(2910, 3049, 0);
    xp0 = AG->p.xp_tenths[OSRS_SKILL_AGILITY];
    crossings = failures = 0;
    int hurt_ok = 1;
    for (int k = 0; k < 20; k++) {
        int x = AG->p.x;
        AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
        click_loc(x >= 2910 ? ke : kw, 1);
        ticks(8);
        int crossed = AG->p.x == (x >= 2910 ? 2906 : 2910);
        crossings += crossed, failures += AG->p.x == x;
        hurt_ok &= AG->p.current[OSRS_SKILL_HITPOINTS] == (crossed ? 99 : 93);
        ticks(12);
    }
    gained = AG->p.xp_tenths[OSRS_SKILL_AGILITY] - xp0;
    report("karamja log", kl && crossings && failures && crossings + failures == 20 && hurt_ok &&
                              gained == kl->xp_tenths * (uint32_t)crossings + 20u * (uint32_t)failures,
           "20 walks: %d crossings, %d failures, hits right %d, %u xp tenths (row %u)", crossings, failures, hurt_ok, gained, kl ? kl->xp_tenths : 0);

    const struct {
        const char* name;
        uint32_t loc;
        int x, y, plane, op, to_x, to_y, to_plane;
    } floors[] = {{"castle stairs up", 56230, 3204, 3207, 0, 1, 3205, 3209, 1},
                  {"castle top-floor", 56230, 3204, 3207, 0, 2, 3205, 3209, 2},
                  {"castle bottom-floor", 56231, 3205, 3208, 2, 2, 3206, 3208, 0},
                  {"grand tree top", 4458, 2466, 3495, 0, 2, 2466, 3495, 3}};
    for (int k = 0; k < 4; k++) {
        WorldLoc l = loc_at(floors[k].loc, floors[k].x, floors[k].y, floors[k].plane);
        CHECK(place_by_loc(l, 2), "placed by %s", floors[k].name);
        int shown = click_loc(l, floors[k].op);
        UNTIL(AG->plane == floors[k].to_plane, 10);
        report(floors[k].name, shown && near_xy(floors[k].to_x, floors[k].to_y, floors[k].to_plane, 1),
               "op %d shown %d; the agent at %d,%d,%d (message %u)", floors[k].op, shown, AG->p.x, AG->p.y, AG->plane, AG->message);
    }

    WorldLoc ladder = loc_at(2796, 2549, 3111, 1);
    quest_set(OSRS_QUEST_WATCHTOWER, OSRS_QUEST_DEFS[OSRS_QUEST_WATCHTOWER].endstate);
    place_at(2548, 3111, 1);
    int tower = click_loc(ladder, 1);
    UNTIL(AG->plane == 2, 10);
    tower &= near_xy(2549, 3112, 2, 0);
    quest_set(OSRS_QUEST_WATCHTOWER, 14); /* watchtower.qst: wt_scroll */
    place_at(2548, 3111, 1);
    int scroll = click_loc(ladder, 1);
    UNTIL(AG->plane == 2, 10);
    report("watchtower ladder", tower && scroll && near_xy(2933, 4712, 2, 0), "before scroll %d, after %d at %d,%d,%d",
           tower, scroll, AG->p.x, AG->p.y, AG->plane);

    uint32_t kr = nearest_npc_named(3109, 3516, "Krystilia", is_krystilia);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 10);
    AG->slayer.points = 100;
    place_at(3109, 3514, 0);
    AG->slayer.task = 0;
    act[WHEAD_PRIMARY] = npc_class(kr, 3);
    tick();
    UNTIL(AG->slayer.task, 12);
    int assigned = AG->slayer.task != 0;
    int opened[2] = {0};
    for (int k = 0; k < 2; k++) {
        place_at(3109, 3514, 0);
        AG->modal = WORLD_MODAL_NONE;
        tick();
        int c = npc_class(kr, 4 + k);
        if (c) act[WHEAD_PRIMARY] = c;
        tick();
        UNTIL(AG->modal != WORLD_MODAL_NONE, 12);
        opened[k] = AG->modal == (k ? WORLD_MODAL_SLAYER : WORLD_MODAL_SHOP);
    }
    AG->modal = WORLD_MODAL_NONE;
    report("krystilia", assigned && opened[0] && opened[1], "Assignment gave task %u, Trade opened her shop %d, Rewards the Slayer interface %d, "
           "through the cell bars at %d,%d", AG->slayer.task, opened[0], opened[1], AG->p.x, AG->p.y);

    uint32_t aub = nearest_npc_named(1366, 3321, "Aub", is_aub);
    place_at(W->npcs[aub].x - 1, W->npcs[aub].y, 0);
    AG->modal = WORLD_MODAL_NONE;
    tick();
    int trade = npc_class(aub, 5);
    if (trade) act[WHEAD_PRIMARY] = trade;
    tick();
    UNTIL(AG->modal != WORLD_MODAL_NONE, 12);
    report("aub", AG->modal == WORLD_MODAL_SHOP, "Trade on Aub at %d,%d opened modal %u (from %d,%d)", W->npcs[aub].x, W->npcs[aub].y, AG->modal, AG->p.x, AG->p.y);
    AG->modal = WORLD_MODAL_NONE;

    uint32_t duck = WORLD_NONE32;
    int bank_x = 0, bank_y = 0, best = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint32_t t = W->s->npc_spawns[i].tile;
        int x = (int)osrs_world_tile_x(t), y = (int)osrs_world_tile_y(t), d = cheb(x, y, 3222, 3218);
        if (W->s->npc_spawns[i].npc != 1838 || osrs_world_tile_plane(t) || d >= best) continue;
        for (int dx = -3; dx <= 3; dx++)
            for (int dy = -3; dy <= 3; dy++)
                if (d < best && world_step_mask(W, (uint32_t)(x + dx), (uint32_t)(y + dy), 0) &&
                    !(world_flags(W, (uint32_t)(x + dx), (uint32_t)(y + dy), 0) & OSRS_WORLD_FLOOR_BLOCKED))
                    duck = i, bank_x = x + dx, bank_y = y + dy, best = d;
    }
    CHECK(duck != WORLD_NONE32 && W->s->npc_spawns[duck].move == OSRS_WORLD_MOVE_BLOCKED, "a duck spawn by a bank, moving as BLOCKED");
    WorldNpc* dn = &W->npcs[duck];
    int spawn_x = dn->x, spawn_y = dn->y, swam = 0, dry = 0, shot = 0, landed = 0;
    place_at(bank_x, bank_y, 0);
    AG->modal = WORLD_MODAL_NONE;
    AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("magic_shortbow"), AG->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    AG->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("rune_arrow"), AG->worn.count[OSRS_WEARPOS_QUIVER] = 1000;
    for (int t = 0; t < 400 && !landed; t++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        if (swam && !shot && cheb(AG->p.x, AG->p.y, dn->x, dn->y) <= 7 && world_line_of_sight(W, 0, AG->p.x, AG->p.y, dn->x, dn->y, 1, 1)) {
            int c = npc_class(duck, OSRS_NPC_DEFS[W->combat.npc[duck].def].attack_op);
            if (c) act[WHEAD_PRIMARY] = c, shot = 1;
        }
        tick();
        swam += dn->x != spawn_x || dn->y != spawn_y;
        dry += !(world_flags(W, dn->x, dn->y, dn->plane) & OSRS_WORLD_BLOCK_WALK);
        for (int e = 0; e < W->combat_event_n; e++)
            landed |= W->combat_events[e].kind == WORLD_EVENT_ATTACK && W->combat_events[e].src == (uint32_t)AI &&
                      W->combat_events[e].dst == (WORLD_ENTITY_NPC | duck) && W->combat_events[e].swing == WORLD_SWING_RANGED;
    }
    report("duck", swam && !dry && landed, "duck spawn %u at %d,%d swam %d of the ticks, %d on a dry tile, a shortbow shot from %d,%d landed %d",
        duck, spawn_x, spawn_y, swam, dry, AG->p.x, AG->p.y, landed);

    quest_set(OSRS_QUEST_FREMENNIKTRIALS, 1);
    uint32_t peer = nearest_npc_named(2634, 3668, "Peer the Seer", is_peer);
    int banked = talk(peer, 1) && pick("Yes") && pick("Yes");
    UNTIL(AG->modal == WORLD_MODAL_NONE, 40);
    for (int k = 0; k < OSRS_INVENTORY_SIZE; k++) banked &= AG->inv.obj[k] == OSRS_OBJ_NONE;
    for (int k = 0; k < OSRS_WORN_SLOTS; k++) banked &= AG->worn.obj[k] == OSRS_OBJ_NONE;
    WorldLoc door = loc_at(4165, 2631, 3667, 0);
    place_at(2631, 3668, 0);
    int lock_open = click_loc(door, 1) && pick("Solve the riddle") && AG->modal == WORLD_MODAL_LOCK;
    const uint8_t* h = obs() + WOBS_MH_AT;
    int masked = lock_open && h[WOBS_MH_COUNT_LO] == 4;
    for (int k = 0; k < 4; k++) masked &= h[WOBS_MH_A + k] == 9;
    for (int c = 1; c < WACT_IFACE; c++) masked &= mask()[WMASK_IFACE + c] == ((c >= WIF_WIN && c <= WIF_WIN + 8) || c == WIF_BTN + WOBS_BTN_CLOSE);
    press(1, 3), press(2, 1);
    int turned = h[WOBS_MH_A] == 9 * 4 && h[WOBS_MH_A + 1] == 9 * 26 && h[WOBS_MH_A + 2] == 9;
    press(8, 1);
    int wrong_refused = AG->modal == WORLD_MODAL_NONE && click_loc(door, 1) && pick("Forget it") && AG->p.y >= 3667;
    static const char* const words[6] = {"MIND", "TREE", "LIFE", "FIRE", "TIME", "WIND"};
    for (int w = 0; w < 6 && AG->p.y >= 3667; w++) {
        UNTIL(AG->modal == WORLD_MODAL_NONE, 10);
        if (!click_loc(door, 1) || !pick("Solve the riddle")) break;
        for (int k = 0; k < 4; k++) press(2 * k + (words[w][k] - 'A' <= 13), words[w][k] - 'A' <= 13 ? words[w][k] - 'A' : 26 - (words[w][k] - 'A'));
        press(8, 1);
        click_loc(door, 1);
        UNTIL(AG->p.y < 3667 || quest_menu(), 30);
        if (AG->p.y >= 3667) pick("Forget it");
    }
    report("seer's lock", banked && lock_open && masked && turned && wrong_refused && AG->p.y < 3667,
        "banked %d, lock open %d, wheels and mask %d, turned %d, wrong word refused %d, inside at %d,%d", banked, lock_open, masked, turned, wrong_refused, AG->p.x,
        AG->p.y);

    /* The broken Myreque bridge has a quest Climb on the same tree as the later Cross-bridge edge. */
    quest_set(OSRS_QUEST_INSEARCHOFTHEMYREQUE, 25);
    WorldLoc tree = loc_at(5003, 3502, 3426, 0);
    place_at(3502, 3425, 0);
    CHECK(!loc_class(tree, 1) && click_loc(tree, 2), "only Climb is available before the bridge is repaired");
    UNTIL(near_xy(3502, 3427, 0, 0), 10);
    CHECK(near_xy(3502, 3427, 0, 0), "Climb reaches the first bridge landing, not the north bank");

    /* Reuse the second agent: the fixture must place and click for the same observer. */
    drive(1);
    osrs_obj_inv_clear(&AG->inv);
    CHECK(osrs_obj_inv_add(&AG->inv, rope, 2) && place_by_loc(lair, 3) && near_xy(3227, 3108, 0, 4), "place the driven agent by the lair");
    CHECK(!use_on_item(rope, rope) && OA->sel == WOBS_SEL_ITEM, "Cancel is not a second rope target");
    int drop = world_obj_drop_iop(rope);
    CHECK(!inv_class(rope, WOBS_OPS + drop) && OA->sel == WOBS_SEL_ITEM, "invalid iop must not cancel or drop the next rope");
    CHECK(inv_class(rope, drop) && OA->sel == WOBS_SEL_NONE, "cancel before resolving Drop");

    uint16_t logs = obj_named("logs"), knife = obj_named("knife"), shaft = obj_named("arrow_shaft");
    osrs_obj_inv_clear(&AG->inv);
    world_skill_set_level(&AG->p, OSRS_SKILL_FLETCHING, 99);
    CHECK(osrs_obj_inv_add(&AG->inv, knife, 1) && osrs_obj_inv_add(&AG->inv, logs, 3), "fletching setup");
    place_at(3222, 3218, 0);
    CHECK(near_xy(3222, 3218, 0, 5) && select_item(knife), "select the driven agent's knife");
    CHECK(!select_item(logs) && OA->sel == WOBS_SEL_ITEM && OA->sel_obj == knife && AG->modal == WORLD_MODAL_NONE,
          "selecting logs must not use a previously selected knife");
    CHECK(clear_item_selection() && use_on_item(knife, logs), "use knife on logs for the driven agent");
    UNTIL(AG->modal == WORLD_MODAL_MAKE, 10);
    CHECK(AG->modal == WORLD_MODAL_MAKE && !make(shaft, WE_AMT_ALL_BUT_ONE) && AG->modal == WORLD_MODAL_MAKE,
          "unsupported quantity must not click Make-All");
    CHECK(make(shaft, WE_AMT_ALL), "make arrow shafts with the offered quantity");
    UNTIL(!held(logs), 30);
    CHECK(!held(logs) && held(shaft), "Make-All must process all three logs");

    osrs_obj_inv_clear(&AG->inv);
    CHECK(osrs_obj_inv_add(&AG->inv, obj_named("tinderbox"), 1) && osrs_obj_inv_add(&AG->inv, logs, WOBS_INV - 1), "full bag with a tinderbox");
    uint32_t here = osrs_world_pack_tile(AG->p.x, AG->p.y, AG->plane);
    CHECK(world_obj_add(W, logs, 1, here, AI, WORLD_LOOT_REVEAL_TICKS, WORLD_LOOT_DESPAWN_TICKS) != WORLD_NONE16, "ground logs setup");
    tick();
    int light = 0;
    for (int k = 0; k < OA->n_obj; k++)
        if (OA->obj[k].obj == logs) light |= mask()[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + WSK_OBJ_OP_LIGHT - 1];
    CHECK(light && !obj_take_class(logs), "Light is not Take when a full bag masks pickup");
    CHECK(osrs_obj_inv_del(&AG->inv, logs, 1) == 1, "leave a slot for Take");
    tick();
    act[WHEAD_PRIMARY] = obj_take_class(logs);
    tick();
    CHECK(held(logs) == WOBS_INV - 1, "Take must pick up the logs once there is room");

    place_by_npc(kr);
    CHECK(near_xy(W->npcs[kr].x, W->npcs[kr].y, W->npcs[kr].plane, 6), "place the driven agent beside Krystilia");

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-18s %-5s evidence\n", "step", "works");
    for (int i = 0; i < n_rows; i++) printf("%-18s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
