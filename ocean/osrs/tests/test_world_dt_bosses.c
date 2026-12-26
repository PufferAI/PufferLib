/* Desert Treasure I guardian behaviours and the Ice Path / Smoke Dungeon area effects, through the osrs_world env's action heads (each
   class checked against the mask, stepped by puf_step). Setup spawns a guardian as the quest does (an owned slot at its quest tile) and
   places the agent; the agent's side is head classes (prayers on the SIDE head, gear on the EQUIP head, walks on PRIMARY).
   - Damis (second form): drains 5% + 1 of current Prayer every tick in melee reach (wiki Desert Treasure I, Defeating Damis)
   - Kamil: out of melee reach his ice is two 5 magic hits that freeze the agent as they land (a walk does not move it), Protect from
     Magic stops the damage; in melee reach about 1 in 3 attacks is the ice (wiki Kamil, 2009scape KamilBehavior)
   - Fareed: his melee takes the weapon off an agent without ice gloves (into the inventory), not with them; out of melee reach he casts
     (wiki Fareed)
   - Dessous: melee by default, bats (5 magic + 5 ranged) at an agent praying Protect from Melee; he teleports next to an agent 5 or more
     tiles away and leaves bored on the third time (wiki Dessous)
   - Chill (wiki Chill): every 10 ticks on the Ice Path each stat above 1 drops a level, the first pulse also empties run and special energy
   - Smoke (wiki Smoke (game mechanic)): 10 damage every 20 ticks in the Smoke Dungeon, never below 1 hitpoint, none with a facemask
   - Ancient Pyramid trapdoors (wiki Ancient Pyramid, 2009scape PyramidArea): walking level 1 at Agility and Thieving 1 springs one that
     drops the agent outside, at 99 300 steps spring none
   - The Barrows brothers' set effects (world_combat.h WORLD_NPC_AHRIM..VERAC) over many attacks each, and the Barrows prayer drain (8 every
     30 ticks with no brother killed, none with Ghommal's hilt 2) */
#include "ocean/osrs/tests/world_env_fixture.h"

static int fails, checks;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        checks++;                                               \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        } else {                                                \
            printf("ok   ");                                    \
            printf(__VA_ARGS__);                                \
            putchar('\n');                                      \
        }                                                       \
    } while (0)

enum { NPC_DAMIS_TOUGHER = 683, NPC_FAREED = 3456, NPC_KAMIL = 3458, NPC_DESSOUS = 3459 };

static Env* E;
static World* W;
static WorldAgent* AG;
static int act[WHEAD_N];
static int illegal, refill = 1;

static const unsigned char* mask(void) { return E->agents[0].action_mask; }

static uint16_t obj(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (!strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("dt bosses: no obj of that name");
    return OSRS_OBJ_NONE;
}

static void tick(void) {
    if (refill) AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
    for (int h = 0; h < WHEAD_N; h++) {
        if (!mask()[WMASK_AT[h] + act[h]]) {
            illegal++;
            fprintf(stderr, "tick %u head %d class %d is masked\n", W->tick, h, act[h]);
            act[h] = 0;
        }
        E->agents[0].actions[h] = (float)act[h];
    }
    puf_step(E);
    memset(act, 0, sizeof(act));
}

static void ticks(int n) {
    for (int t = 0; t < n; t++) tick();
}

/** Setup: the nearest tile to (x, y) a walker can stand on. */
static void place(int x, int y, int plane) {
    for (int d = 0; d < 8; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++)
                if (world_step_mask(W, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane) && !world_occupied(W, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane)) {
                    world_agent_place(W, 0, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane);
                    tick();
                    return;
                }
    world_abort("dt bosses: no standable tile");
}

static void reset_agent(void) {
    for (uint32_t k = W->s->npc_spawn_count; k < W->s->npc_spawn_count + WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k - W->s->npc_spawn_count] == 0) world_npc_owned_leave(W, k);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) AG->p.current[s] = AG->p.base[s];
    AG->c.in_n = 0, AG->c.pvn_last = 0;
    AG->frozen_until = AG->c.q->freeze_immune_until = 0;
}

/** Setup: guardian npc in agent 0's owned slot at (x, y, plane), as the quest spawns it. */
static uint32_t spawn(uint16_t npc, int x, int y, int plane) {
    return world_npc_spawn_owned(W, 0, npc, osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane));
}

static int prayer_click(OsrsPrayer p) {
    int c = WACT_SIDE_PRAYER + p;
    if (!mask()[WMASK_SIDE + c]) return 0;
    act[WHEAD_SIDE] = c;
    tick();
    return (AG->c.prayers & OSRS_PRAYER_BIT(p)) != 0;
}

static int equip(const char* name) {
    int s = -1;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] == obj(name)) s = i;
    act[WHEAD_EQUIP] = s >= 0 && mask()[WMASK_EQUIP + 1 + s] ? 1 + s : 0;
    tick();
    for (int k = 0; k < OSRS_WORN_SLOTS; k++)
        if (AG->worn.obj[k] == obj(name)) return 1;
    return 0;
}

/** Setup: the agent on a free tile beside NPC n that its melee reaches. */
static void place_melee(const WorldNpc* n) {
    static const int STEP[4][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
    for (int k = 0; k < 4; k++) {
        int x = n->x + STEP[k][0] * (STEP[k][0] > 0 ? n->size : 1), y = n->y + STEP[k][1] * (STEP[k][1] > 0 ? n->size : 1);
        if (!world_step_mask(W, (uint32_t)x, (uint32_t)y, n->plane) || world_occupied(W, (uint32_t)x, (uint32_t)y, n->plane)) continue;
        WorldAgent probe = *AG;
        probe.p.x = x, probe.p.y = y, probe.plane = n->plane;
        if (!world_npc_reaches(W, n, &probe, ATTACK_STYLE_MELEE, 1)) continue;
        world_agent_place(W, 0, (uint32_t)x, (uint32_t)y, n->plane);
        tick();
        return;
    }
    world_abort("dt bosses: no melee tile beside the npc");
}

static int walk(int dx, int dy) {
    int c = WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R;
    if (!mask()[WMASK_PRIMARY + c]) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    return 1;
}

static void land_hits(uint32_t i, int* dmg, int* n) {
    for (int e = 0; e < W->combat_event_n; e++) {
        const WorldCombatEvent* ev = &W->combat_events[e];
        if (ev->kind == WORLD_EVENT_HIT && ev->src == (WORLD_ENTITY_NPC | i) && ev->dst == 0 && *n < 4) dmg[(*n)++] = ev->damage;
    }
}

/** Steps until NPC i attacks (its attack clock moves), then until its next attack (at most 10 ticks); the hits that landed on the agent
    from i before that next attack (combat HIT events) go to dmg. Returns their count, -1 when it did not attack within 30 ticks. */
static int attack_hits(uint32_t i, int dmg[4]) {
    uint32_t clock = W->combat.npc[i].action_clock;
    for (int t = 0; t < 30 && W->combat.npc[i].action_clock == clock; t++) tick();
    if (W->combat.npc[i].action_clock == clock) return -1;
    int n = 0;
    land_hits(i, dmg, &n);
    clock = W->combat.npc[i].action_clock;
    for (int t = 0; t < 10; t++) {
        tick();
        if (W->combat.npc[i].action_clock != clock) break;
        land_hits(i, dmg, &n);
    }
    return n;
}

static void damis(void) {
    reset_agent();
    place(2739, 5090, 0);
    uint32_t i = spawn(NPC_DAMIS_TOUGHER, 2739, 5088, 0);
    int reached = 0, exact = 0;
    for (int t = 0; t < 40 && exact < 8; t++) {
        AG->p.current[OSRS_SKILL_PRAYER] = 43, AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        tick();
        reached |= AG->p.current[OSRS_SKILL_PRAYER] != 43;
        exact += reached && AG->p.current[OSRS_SKILL_PRAYER] == 40;
    }
    CHECK(exact == 8, "Damis (second form) in melee reach: %d of 8 ticks drained 43 prayer to 40 (5%% + 1 a tick)", exact);
    W->combat.npc[i].frozen_until = W->tick + 100000, W->npcs[i].flags |= WORLD_NPC_FROZEN;
    place(W->npcs[i].x + 3, W->npcs[i].y, 0);
    int kept = 0;
    for (int t = 0; t < 8; t++) {
        AG->p.current[OSRS_SKILL_PRAYER] = 43;
        tick();
        kept += AG->p.current[OSRS_SKILL_PRAYER] == 43;
    }
    CHECK(kept == 8, "Damis out of melee reach: %d of 8 ticks kept prayer", kept);
    reset_agent();
}

static void kamil(void) {
    reset_agent();
    place(2857, 3758, 0);
    uint32_t i = spawn(NPC_KAMIL, 2857, 3754, 0);
    WorldNpc* n = &W->npcs[i];
    W->combat.npc[i].frozen_until = W->tick + 100000, n->flags |= WORLD_NPC_FROZEN;
    int ranged = world_cheb(n->x, n->y, AG->p.x, AG->p.y) >= 2, dmg[4];
    uint32_t clock = W->combat.npc[i].action_clock;
    for (int t = 0; t < 30 && W->combat.npc[i].action_clock == clock; t++) tick();
    int hits = 0;
    for (int t = 0; t < 6 && hits < 2; t++) {
        tick();
        land_hits(i, dmg, &hits);
    }
    int frozen = W->tick < AG->frozen_until;
    int x = AG->p.x, y = AG->p.y;
    walk(0, 2);
    ticks(2);
    CHECK(ranged && hits == 2 && dmg[0] == 5 && dmg[1] == 5 && frozen && AG->p.x == x && AG->p.y == y,
          "Kamil out of melee reach: ice of two 5 hits (%d), the agent frozen as they land, a walk does not move it", hits);
    for (int t = 0; t < 20 && W->tick < AG->c.q->freeze_immune_until; t++) tick();
    CHECK(prayer_click(OSRS_PRAYER_PROTECT_FROM_MAGIC), "Protect from Magic on through the SIDE head");
    hits = attack_hits(i, dmg);
    CHECK(hits == 2 && !dmg[0] && !dmg[1], "Protect from Magic stops both ice hits (%d hits)", hits);
    prayer_click(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    reset_agent();
    i = spawn(NPC_KAMIL, 2857, 3754, 0);
    n = &W->npcs[i];
    place_melee(n);
    W->combat.npc[i].frozen_until = W->tick + 100000, n->flags |= WORLD_NPC_FROZEN;
    int melee = 0, ices = 0;
    for (int k = 0; k < 60; k++) {
        hits = attack_hits(i, dmg);
        ices += hits == 2, melee += hits == 1;
    }
    CHECK(melee + ices == 60 && ices >= 10 && ices <= 32, "Kamil in melee reach: %d melee and %d ice attacks of 60 (1 in 3 ice)", melee, ices);
    reset_agent();
}

static void fareed(void) {
    reset_agent();
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, obj("rune_scimitar"), 1);
    osrs_obj_inv_add(&AG->inv, obj("ice_gloves"), 1);
    place(3315, 9378, 0);
    uint32_t i = spawn(NPC_FAREED, 3315, 9376, 0);
    WorldNpc* n = &W->npcs[i];
    CHECK(equip("rune_scimitar"), "rune scimitar wielded through the EQUIP head");
    W->combat.npc[i].frozen_until = W->tick + 100000, n->flags |= WORLD_NPC_FROZEN;
    place_melee(n);
    int dmg[4], hits = attack_hits(i, dmg);
    CHECK(hits == 1 && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && osrs_obj_inv_count(&AG->inv, obj("rune_scimitar")) == 1,
          "Fareed's melee without ice gloves: the scimitar goes to the inventory");
    CHECK(equip("ice_gloves") && equip("rune_scimitar"), "ice gloves and the scimitar back on through the EQUIP head");
    int kept = 1;
    for (int k = 0; k < 4; k++) {
        hits = attack_hits(i, dmg);
        kept &= hits == 1 && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == obj("rune_scimitar") && dmg[0] <= WORLD_FAREED_GLOVED_MAX;
    }
    CHECK(kept, "with ice gloves 4 Fareed melee attacks leave the weapon wielded, none above 37");
    place(n->x, n->y + 3, 0);
    int style = world_npc_fight_style(W, n, AG, &OSRS_NPC_DEFS[W->combat.npc[i].def]);
    hits = attack_hits(i, dmg);
    CHECK(style == ATTACK_STYLE_MAGIC && hits == 1 && dmg[0] <= WORLD_FAREED_MAGIC_MAX && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE,
          "Fareed out of melee reach casts (at most 20), the weapon stays");
    reset_agent();
}

static void dessous(void) {
    reset_agent();
    place(3570, 3407, 0);
    uint32_t i = spawn(NPC_DESSOUS, 3570, 3405, 0);
    WorldNpc* n = &W->npcs[i];
    W->combat.npc[i].frozen_until = W->tick + 100000, n->flags |= WORLD_NPC_FROZEN;
    place_melee(n);
    int dmg[4], hits = attack_hits(i, dmg);
    CHECK(hits == 1, "Dessous attacks an unprotected agent with one melee hit (%d hits)", hits);
    CHECK(prayer_click(OSRS_PRAYER_PROTECT_FROM_MELEE), "Protect from Melee on through the SIDE head");
    hits = attack_hits(i, dmg);
    hits = attack_hits(i, dmg);
    CHECK(hits == 2 && dmg[0] == 5 && dmg[1] == 5, "under Protect from Melee he sends his bats: two 5 hits (%d hits)", hits);
    prayer_click(OSRS_PRAYER_PROTECT_FROM_MELEE);
    W->combat.npc[i].frozen_until = 0;
    int teleports = 0;
    for (int k = 0; k < 3 && world_npc_active(W, i); k++) {
        place(n->x + 6, n->y, 0);
        for (int t = 0; t < 3 && world_cheb(n->x, n->y, AG->p.x, AG->p.y) > 1 && world_npc_active(W, i); t++) tick();
        teleports += world_npc_active(W, i) && world_cheb(n->x, n->y, AG->p.x, AG->p.y) == 1;
    }
    CHECK(teleports == 2 && !world_npc_active(W, i), "Dessous teleports next to the agent at 6 tiles twice, the third time he leaves bored");
    reset_agent();
}


static void chill(void) {
    reset_agent();
    place(2870, 3800, 0);
    CHECK(AG->fx == WORLD_FX_CHILL, "on the Ice Path at %d,%d", AG->p.x, AG->p.y);
    int16_t before[OSRS_SKILL_COUNT];
    memcpy(before, AG->p.current, sizeof(before));
    AG->p.run_energy = OSRS_RUN_ENERGY_FULL, AG->p.special_energy = 100;
    uint32_t due = AG->cold->fx_at;
    while (W->tick <= due) tick();
    int dropped = 1;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++)
        if (s != OSRS_SKILL_HITPOINTS) dropped &= AG->p.current[s] == (before[s] > 1 ? before[s] - 1 : before[s]);
    CHECK(dropped && AG->p.run_energy < OSRS_RUN_ENERGY_UNITS_PER_PERCENT && !AG->p.special_energy,
          "the first chill pulse: every stat above 1 down a level, run energy (%d units after its regen) and special energy 0", AG->p.run_energy);
    AG->p.special_energy = 100;
    due = AG->cold->fx_at;
    while (W->tick <= due) tick();
    CHECK(AG->p.current[OSRS_SKILL_PRAYER] == before[OSRS_SKILL_PRAYER] - 2 && AG->p.special_energy == 100,
          "10 ticks later another prayer point, the special energy kept");
    reset_agent();
}

static void smoke(void) {
    reset_agent();
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, obj("slayer_facemask"), 1);
    refill = 0;
    place(3320, 9380, 0);
    uint32_t entered = W->tick;
    AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
    while (AG->p.current[OSRS_SKILL_HITPOINTS] == 99 && W->tick < entered + 40) tick();
    CHECK(AG->fx == WORLD_FX_SMOKE && W->tick - entered == WORLD_SMOKE_TICKS && AG->p.current[OSRS_SKILL_HITPOINTS] == 89,
          "the Smoke Dungeon unprotected: 10 damage %u ticks after entering (99 -> %d)", W->tick - entered, AG->p.current[OSRS_SKILL_HITPOINTS]);
    for (int k = 0; k < 2; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = 4;
        uint32_t due = AG->cold->fx_at;
        while (W->tick <= due) tick();
    }
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] == 1, "the smoke leaves 1 hitpoint (4 -> %d)", AG->p.current[OSRS_SKILL_HITPOINTS]);
    CHECK(equip("slayer_facemask"), "facemask worn through the EQUIP head");
    AG->p.current[OSRS_SKILL_HITPOINTS] = 50;
    ticks(41);
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] >= 50, "with a facemask 41 ticks of smoke do no damage");
    refill = 1;
    reset_agent();
}

/** Walk classes three tiles out, turning on a masked one, until the agent leaves plane 3 or takes max_steps steps. Returns the steps. */
static uint32_t roam(uint32_t max_steps) {
    static const int DIR[4][2] = {{3, 0}, {0, 3}, {-3, 0}, {0, -3}};
    uint32_t walked = W->tally[0].walked;
    for (int t = 0, k = 0; t < 6000 && AG->plane == 3 && W->tally[0].walked - walked < max_steps; t++) {
        if (AG->route_i < AG->route_n) {
            tick();
            continue;
        }
        for (int d = 0; d < 4 && !walk(DIR[k & 3][0], DIR[k & 3][1]); d++) k++;
        k++;
    }
    return W->tally[0].walked - walked;
}

static void pyramid(void) {
    reset_agent();
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 99);
    place(2909, 4962, 3);
    uint32_t steps = roam(300);
    CHECK(AG->plane == 3 && steps >= 300, "Agility and Thieving 99: %u steps on pyramid level 1 without a trapdoor", steps);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 1);
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 1);
    steps = roam(4000);
    CHECK(AG->plane == 0 && AG->p.x == WORLD_PYRAMID_OUT_X && AG->p.y == WORLD_PYRAMID_OUT_Y && AG->delay_state == WORLD_DELAY_ACTIVE && steps < 4000,
          "Agility and Thieving 1: a trapdoor after %u steps drops the agent outside the south side, busy", steps);
    for (int k = OSRS_SKILL_AGILITY; k <= OSRS_SKILL_THIEVING; k++) world_skill_set_level(&AG->p, (OsrsSkill)k, 99);
    reset_agent();
}

/** Setup: brother npc in agent 0's owned slot at (x, y, 3), frozen, the agent beside it (in its attack range for the ranged two). */
static uint32_t brother(uint16_t npc, int x, int y) {
    reset_agent();
    uint32_t i = spawn(npc, x, y, 3);
    W->combat.npc[i].frozen_until = W->tick + 100000, W->npcs[i].flags |= WORLD_NPC_FROZEN;
    place_melee(&W->npcs[i]);
    return i;
}

static void barrows(void) {
    enum { AHRIM = 1672, DHAROK, GUTHAN, KARIL, TORAG, VERAC };
    int dmg[4], top = 0, over = 0, hits;
    uint32_t i = brother(DHAROK, 3556, 9716);
    for (int k = 0; k < 30; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        for (int h = 0, n = attack_hits(i, dmg); h < n; h++) top = dmg[h] > top ? dmg[h] : top;
    }
    W->combat.npc[i].hp = 1;
    for (int k = 0; k < 40; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        for (int h = 0, n = attack_hits(i, dmg); h < n; h++) over += dmg[h] > 29, top = dmg[h] > top && dmg[h] > 57 ? 99 : top;
    }
    CHECK(top <= 29 && over > 0, "Dharok: at full health no hit above 29 in 30 attacks; at 1 hitpoint %d of 40 above 29, none above 57", over);
    i = brother(VERAC, 3576, 9706);
    CHECK(prayer_click(OSRS_PRAYER_PROTECT_FROM_MELEE), "Protect from Melee on against Verac");
    int through = 0, capped = 1;
    for (int k = 0; k < 60; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS], AG->p.current[OSRS_SKILL_PRAYER] = 99;
        for (int h = 0, n = attack_hits(i, dmg); h < n; h++) through += dmg[h] > 0, capped &= dmg[h] <= 15;
    }
    prayer_click(OSRS_PRAYER_PROTECT_FROM_MELEE);
    CHECK(through > 0 && through < 30 && capped, "Verac through Protect from Melee: %d of 60 attacks hit, none above 15", through);
    i = brother(GUTHAN, 3537, 9704);
    int healed = 0;
    for (int k = 0; k < 40 && !healed; k++) {
        W->combat.npc[i].hp = 50;
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        attack_hits(i, dmg);
        healed = W->combat.npc[i].hp > 50;
    }
    CHECK(healed, "Guthan heals by a landed hit");
    i = brother(TORAG, 3568, 9685);
    int twos = 0, tired = 0;
    for (int k = 0; k < 30; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS], AG->p.run_energy = 10000;
        hits = attack_hits(i, dmg);
        twos += hits == 2, tired += AG->p.run_energy < 10000;
    }
    CHECK(twos == 30 && tired > 0, "Torag hits twice every attack (%d of 30), %d drained run energy from full", twos, tired);
    i = brother(KARIL, 3549, 9683);
    int slowed = 0;
    for (int k = 0; k < 40 && !slowed; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS], AG->p.current[OSRS_SKILL_AGILITY] = 99;
        attack_hits(i, dmg);
        slowed = AG->p.current[OSRS_SKILL_AGILITY] == 80;
    }
    CHECK(slowed, "Karil takes 20%% of Agility (99 to 80)");
    i = brother(AHRIM, 3556, 9701);
    int weakened = 0;
    for (int k = 0; k < 60 && !weakened; k++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS], AG->p.current[OSRS_SKILL_STRENGTH] = 99;
        attack_hits(i, dmg);
        weakened = AG->p.current[OSRS_SKILL_STRENGTH] == 94;
    }
    CHECK(weakened, "Ahrim takes 5 Strength (99 to 94)");
    reset_agent();
    place(3557, 9703, 3);
    AG->p.current[OSRS_SKILL_PRAYER] = 50;
    for (int t = 0; t < 31; t++) tick();
    CHECK(AG->p.current[OSRS_SKILL_PRAYER] == 42, "the Barrows drain 8 prayer in 30 ticks with no brother killed (%d)", AG->p.current[OSRS_SKILL_PRAYER]);
    AG->worn.obj[OSRS_WEARPOS_LEFT_HAND] = obj("ca_offhand_medium"), AG->worn.rev = osrs_rev_next(AG->worn.rev);
    AG->p.current[OSRS_SKILL_PRAYER] = 50;
    for (int t = 0; t < 31; t++) tick();
    CHECK(AG->p.current[OSRS_SKILL_PRAYER] == 50, "Ghommal's hilt 2 in the shield slot (set up: it needs Combat Achievement tiers) stops the Barrows drain (%d)",
          AG->p.current[OSRS_SKILL_PRAYER]);
    AG->worn.obj[OSRS_WEARPOS_LEFT_HAND] = OSRS_OBJ_NONE, AG->worn.rev = osrs_rev_next(AG->worn.rev);
    reset_agent();
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = &v.envs[0], W = E->world, AG = &W->agents[0];
    for (int k = 0; k < OSRS_SKILL_COUNT; k++)
        if (k != OSRS_SKILL_SAILING) world_skill_set_level(&AG->p, (OsrsSkill)k, 99);
    osrs_obj_inv_clear(&AG->inv);
    AG->c.auto_retaliate = 0;
    tick();
    damis();
    kamil();
    fareed();
    dessous();
    chill();
    smoke();
    pyramid();
    barrows();
    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
