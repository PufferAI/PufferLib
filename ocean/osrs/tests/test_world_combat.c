/* Overworld combat on the real world.bin (OSRS_WORLD_BIN).
   Sources: rsmod api/combat PvNCombat.attackMelee (attack clock = clock + weapon rate, hit queued at delay 1, retaliation
   queued at delay 1, opnpc2 again), PlayerAttackManager.giveCombatXp (xp at the roll, damage capped by target hitpoints,
   4 per damage to the stance skill, 1.33 to hitpoints), NvPCombat (npc attack clock = clock + attackrate),
   NpcExtensions.combatDefaultRetaliate (actionDelay = clock + attackrate / 2), PlayerRetaliateScript (not while isBusy2: an
   interaction or a route destination) with wiki Auto Retaliate's flinch (ceil(speed / 2) from the attacked tick), NpcDeath and LostCity lootdrop.constant (lootdrop_duration 200,
   reveal at 100),
   PlayerDeath (delay(2), anim, delay(4), respawn); LostCity Npc.ts HeroPoints(16), NpcType regenrate 100;
   OpenRune NpcPlayerHuntProcessor (hunt every tick, reservoir pick) and area catacombs_of_kourend.toml (1585..1750,
   9975..10949); wiki Tolerance (two 21x21 regions, 10 minutes), Aggressiveness (twice the npc level), Hit delay (player
   hits on NPCs land a tick later), PJ timer (20 ticks both ways in single-way Wilderness, a player hit by another may hit
   only that player, the killer starts a fresh timer, singles-plus frees the NPC for 20 ticks), Spawning (Lumbridge (3221,3219) r=3),
   Grave (oldid=15352580: 15 active minutes after respawning, idle beyond 10 seconds, 7 tiles with line of sight), Death/Item Recovery Fees (1k/10k/100k per item from
   100k/1m/10m, cap 500k; Death's Office 5% from 100k), Items Kept on Death (3, 0 skulled, +1 Protect Item, PvP loot to
   the killer, PvP death within 30 seconds of player damage), Skull (status) (30 minutes after attacking a player,
   retaliation does not skull), Gem drop table (chaos talisman map). */
#include "ocean/osrs/tests/world_engine_only.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"
#include "ocean/osrs/tests/osrs_test_check.h"

static const OsrsWorldStatic* S;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

static void step(World* w) {
    world_step(w, SC, IN);
    memset(IN, 0, sizeof(IN));
}

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    printf("no obj %s\n", name);
    abort();
}

/** Nearest spawn of an npc whose def has this display name. */
static uint32_t spawn_named(const char* name, uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t best = WORLD_NONE32, best_d = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* s = &S->npc_spawns[i];
        if (osrs_world_tile_plane(s->tile) != plane || !osrs_npc_has_def(s->npc) || strcmp(OSRS_NPC_DEF_NAMES[osrs_npc_def_index(s->npc)][0], name)) continue;
        uint32_t d = (uint32_t)world_cheb((int)osrs_world_tile_x(s->tile), (int)osrs_world_tile_y(s->tile), (int)x, (int)y);
        if (d < best_d) best = i, best_d = d;
    }
    if (best == WORLD_NONE32) abort();
    return best;
}

static int open_tile(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return world_step_mask(w, x, y, plane) != 0 && !(world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED) && !world_occupied(w, x, y, plane);
}

static void levels(World* w, uint32_t agent, int att, int str, int def, int hp) {
    WorldPlayer* p = &w->agents[agent].p;
    world_skill_set_level(p, OSRS_SKILL_ATTACK, att);
    world_skill_set_level(p, OSRS_SKILL_STRENGTH, str);
    world_skill_set_level(p, OSRS_SKILL_DEFENCE, def);
    world_skill_set_level(p, OSRS_SKILL_HITPOINTS, hp);
}

/** Places the agent on the open tile west, south, east or north of the npc's footprint. */
static void place_beside(World* w, uint32_t agent, uint32_t npc) {
    const WorldNpc* n = &w->npcs[npc];
    int s = n->size;
    int cand[4][2] = {{n->x - 1, n->y}, {n->x, n->y - 1}, {n->x + s, n->y}, {n->x, n->y + s}};
    for (int k = 0; k < 4; k++)
        if (open_tile(w, (uint32_t)cand[k][0], (uint32_t)cand[k][1], n->plane)) {
            world_agent_place(w, agent, (uint32_t)cand[k][0], (uint32_t)cand[k][1], n->plane);
            return;
        }
    abort();
}

static WorldInput click_npc(const World* w, uint32_t npc) {
    return (WorldInput){.handle = npc, .click = WORLD_CLICK_NPC, .op = OSRS_NPC_DEFS[w->combat.npc[npc].def].attack_op};
}

static WorldInput click_player(uint32_t target) {
    return (WorldInput){.handle = target, .click = WORLD_CLICK_PLAYER, .op = WORLD_PLAYER_ATTACK_OP};
}

#define LOG_CAP 4096

typedef struct {
    uint32_t player_attack[LOG_CAP], npc_attack[LOG_CAP], hp_tick[LOG_CAP];
    int player_damage[LOG_CAP], hp_lost[LOG_CAP], capped[LOG_CAP];
    int np, nn, nh;
    uint32_t kill_tick, dying_tick;
    int ev_attack, ev_npc_attack, ev_hit, ev_slot_ok;
} FightLog;

/** Steps until the npc dies or limit ticks pass, logging the agent's attacks on it (attack clock moves), the npc's attacks
    (its clock moves) and hitpoint losses. */
static void fight(World* w, uint32_t agent, uint32_t npc, int limit, FightLog* log) {
    memset(log, 0, sizeof(*log));
    log->kill_tick = log->dying_tick = WORLD_NONE32;
    WorldAgent* a = &w->agents[agent];
    WorldNpcCombat* c = &w->combat.npc[npc];
    for (int t = 0; t < limit && w->npcs[npc].mode != WORLD_NPC_DEAD; t++) {
        uint32_t delay = a->action_delay, clock = c->action_clock;
        uint16_t hp = world_npc_hp(w, npc);
        step(w);
        if (a->action_delay == w->tick + (uint32_t)world_worn(a).speed && a->action_delay != delay &&
            a->c.q->out[a->c.out_n - 1].kind == WORLD_HIT_NPC && a->c.q->out[a->c.out_n - 1].target == npc) {
            log->player_attack[log->np] = w->tick;
            log->player_damage[log->np] = a->c.q->out[a->c.out_n - 1].damage;
            log->capped[log->np] = log->player_damage[log->np] < hp ? log->player_damage[log->np] : hp;
            log->np++;
        }
        if (c->action_clock != clock && c->action_clock == w->tick + OSRS_NPC_DEFS[c->def].attack_speed) log->npc_attack[log->nn++] = w->tick;
        uint16_t now = w->npcs[npc].mode == WORLD_NPC_DEAD ? 0 : world_npc_hp(w, npc);
        if (now < hp) {
            log->hp_tick[log->nh] = w->tick;
            log->hp_lost[log->nh++] = hp - now;
        }
        if (w->npcs[npc].mode == WORLD_NPC_DYING && log->dying_tick == WORLD_NONE32) log->dying_tick = w->tick;
        if (w->npcs[npc].mode == WORLD_NPC_DEAD) log->kill_tick = w->tick;
        for (int e = 0; e < w->combat_event_n; e++) {
            const WorldCombatEvent* ev = &w->combat_events[e];
            log->ev_attack += ev->kind == WORLD_EVENT_ATTACK && ev->src == agent && ev->dst == (WORLD_ENTITY_NPC | npc);
            log->ev_slot_ok += ev->kind == WORLD_EVENT_ATTACK && ev->src == agent && ev->stance == world_stance_slot(a);
            log->ev_npc_attack += ev->kind == WORLD_EVENT_ATTACK && ev->src == (WORLD_ENTITY_NPC | npc) && ev->dst == agent;
            log->ev_hit += ev->kind == WORLD_EVENT_HIT && ev->src == agent && ev->dst == (WORLD_ENTITY_NPC | npc);
        }
    }
}

static int ground_count(const World* w, uint32_t tile, uint16_t obj, uint32_t owner, uint32_t* public_tick, uint32_t* despawn) {
    const WorldZone* z = world_zone_find(w, world_tile_zone(w->s, tile));
    int n = 0;
    for (uint16_t i = z ? z->obj_head : WORLD_NONE16; i != WORLD_NONE16; i = w->objs[i].next) {
        const WorldObj* o = &w->objs[i];
        if (o->tile != tile || o->obj != obj || o->owner != owner) continue;
        n += (int)o->count;
        *public_tick = o->public_tick, *despawn = o->despawn_tick;
    }
    return n;
}

static void check_fight_laws(const char* who, World* w, uint32_t npc, const FightLog* log, int speed, int npc_speed) {
    char label[160];
    int intervals = 1;
    for (int k = 1; k < log->np; k++) intervals &= log->player_attack[k] - log->player_attack[k - 1] == (uint32_t)speed;
    snprintf(label, sizeof(label), "%s: agent attacks every %d ticks while engaged", who, speed);
    CHECK(label, intervals);
    int landed = 1;
    for (int k = 0, h = 0; k < log->np; k++) {
        if (!log->player_damage[k]) continue;
        while (h < log->nh && log->hp_tick[h] < log->player_attack[k] + 1) h++;
        landed &= h < log->nh && log->hp_tick[h] == log->player_attack[k] + 1 && log->hp_lost[h] == log->capped[k];
    }
    snprintf(label, sizeof(label), "%s: every damaging hit lands the tick after its roll", who);
    CHECK(label, landed);
    int npc_intervals = 1;
    for (int k = 1; k < log->nn; k++) npc_intervals &= log->npc_attack[k] - log->npc_attack[k - 1] == (uint32_t)npc_speed;
    snprintf(label, sizeof(label), "%s: npc attacks every %d ticks", who, npc_speed);
    CHECK(label, npc_intervals);
    (void)w, (void)npc;
}

/* A cow fight: retaliation at hit + 1 + ceil(rate / 2), xp at the roll capped by hitpoints, wiki-timed private loot, respawn. */
static void test_cow_fight(void) {
    printf("cow fight\n");
    World* w = world_create(S, 11, 1);
    uint32_t cow = spawn_named("Cow", 3258, 3275, 0);
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[w->combat.npc[cow].def];
    CHECK("cow attacks back", (w->combat.npc[cow].flags & WORLD_NPC_CAN_ATTACK) && !(w->combat.npc[cow].flags & WORLD_NPC_HUNTS));
    CHECK("cow Attack is a cache op", d->attack_op >= 1 && d->attack_op <= 5);
    levels(w, 0, 30, 30, 30, 30);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("bronze_sword"), w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    place_beside(w, 0, cow);
    IN[0] = click_npc(w, cow);
    uint32_t xp_att = w->agents[0].p.xp_tenths[OSRS_SKILL_ATTACK];
    FightLog log;
    fight(w, 0, cow, 400, &log);
    CHECK("cow dies", log.kill_tick != WORLD_NONE32);
    CHECK("agent attacked", log.np > 0);
    ASSERT_INT_EQ("the cow despawns its death seq's ticks after hitpoints 0 (rsmod NpcDeath, cow death 4)", (int)(log.kill_tick - log.dying_tick),
                  (int)osrs_npc_death_ticks(world_npc_spawn(w, cow)->npc));
    CHECK("cow death seq is 4 ticks", osrs_npc_death_ticks(world_npc_spawn(w, cow)->npc) == 4);
    ASSERT_INT_EQ("one attack event per agent swing", log.ev_attack, log.np);
    ASSERT_INT_EQ("every swing event carries the combat tab slot (weapon attack seqs are per slot)", log.ev_slot_ok, log.np);
    ASSERT_INT_EQ("one landed hit event per agent swing", log.ev_hit, log.np);
    ASSERT_INT_EQ("one attack event per cow swing", log.ev_npc_attack, log.nn);
    check_fight_laws("cow", w, cow, &log, osrs_obj_equip(obj_named("bronze_sword"))->attack_speed, d->attack_speed);
    CHECK("cow retaliates at the first hit + 1 + ceil(rate / 2)", log.nn == 0 || log.npc_attack[0] == log.player_attack[0] + 1 + (d->attack_speed + 1) / 2);
    int capped = 0;
    for (int k = 0; k < log.np; k++) capped += log.capped[k];
    ASSERT_INT_EQ("attack xp is 4 per capped damage", (int)(w->agents[0].p.xp_tenths[OSRS_SKILL_ATTACK] - xp_att), capped * 40);
    ASSERT_INT_EQ("capped damage sums to the cow's hitpoints", capped, d->hp);
    const OsrsDropTable* t = &OSRS_DROP_TABLES[d->drop_table];
    uint32_t tile = osrs_world_pack_tile(w->npcs[cow].x, w->npcs[cow].y, w->npcs[cow].plane);
    int always = 1;
    for (uint32_t r = 0; r < t->always_n; r++) {
        uint32_t pub = 0, gone = 0;
        always &= ground_count(w, tile, OSRS_DROP_ROWS[t->always_first + r].ref, 0, &pub, &gone) >= 1 && pub == log.kill_tick + 100 &&
                  gone == log.kill_tick + 200;
    }
    CHECK("every always drop lies at the cow, private 100 ticks, gone at 200", t->always_n > 0 && always);
    CHECK("agent stops attacking a dead cow", w->agents[0].ix.kind == WORLD_TARGET_NONE || w->tick == log.kill_tick);
    uint32_t respawn = log.kill_tick + world_npc_spawn(w, cow)->respawn_ticks;
    while (w->tick < respawn - 1) step(w);
    CHECK("dead until its respawn tick", w->npcs[cow].mode == WORLD_NPC_DEAD);
    step(w);
    CHECK("respawns at the spawn tile at full health", w->npcs[cow].mode != WORLD_NPC_DEAD && w->npcs[cow].x == osrs_world_tile_x(world_npc_spawn(w, cow)->tile) &&
                                                          world_npc_hp(w, cow) == d->hp);
    world_destroy(w);
}

/* A hill giant: size 2 from the def, it hunts a low-level agent in range, attacks every 6 ticks, the agent auto-retaliates
   after its flinch, and big bones drop. */
/* rsmod PvNCombatScript canAttack, single-way: an agent another npc is fighting is refused a new target, "I'm already under attack."
   (WORLD_MSG_IN_COMBAT), and the refused attack starts no combat. */
static void test_singles_refusal(void) {
    printf("singles refusal\n");
    World* w = world_create(S, 12, 1);
    uint32_t fighting = spawn_named("Cow", 3258, 3275, 0), other = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count && other == WORLD_NONE32; i++)
        if (i != fighting && w->combat.npc[i].def == w->combat.npc[fighting].def && w->npcs[i].plane == 0 &&
            world_cheb(w->npcs[i].x, w->npcs[i].y, w->npcs[fighting].x, w->npcs[fighting].y) < 12)
            other = i;
    CHECK("a second cow nearby", other != WORLD_NONE32);
    levels(w, 0, 30, 30, 30, 30);
    place_beside(w, 0, other);
    step(w);
    w->agents[0].c.pvn_last = w->tick, w->agents[0].c.aggr_npc = fighting;
    IN[0] = click_npc(w, other);
    step(w);
    ASSERT_INT_EQ("refused with the in-combat message", w->agents[0].message, WORLD_MSG_IN_COMBAT);
    CHECK("the refused attack starts no combat", w->combat.npc[other].last_combat == 0);
    world_destroy(w);
}

static void test_hill_giant_fight(void) {
    printf("hill giant fight\n");
    World* w = world_create(S, 23, 1);
    uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[w->combat.npc[g].def];
    ASSERT_INT_EQ("hill giant size", w->npcs[g].size, 2);
    ASSERT_INT_EQ("hill giant attack speed", d->attack_speed, 6);
    CHECK("hill giant hunts", (w->combat.npc[g].flags & WORLD_NPC_HUNTS) != 0);
    ASSERT_INT_EQ("hill giant main table sums to 127 (wiki Hill Giant)", (int)OSRS_DROP_TABLES[d->drop_table].main_total, 127);
    levels(w, 0, 30, 30, 30, 40);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("rune_scimitar"), w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    place_beside(w, 0, g);
    uint32_t placed = w->tick;
    FightLog log;
    fight(w, 0, g, 3000, &log);
    CHECK("giant hunts and attacks on the first tick in reach", log.nn > 0 && log.npc_attack[0] == placed + 1);
    int flinch = (osrs_obj_equip(obj_named("rune_scimitar"))->attack_speed + 1) / 2;
    CHECK("agent's first attack ceil(speed / 2) after being attacked (wiki Auto Retaliate)", log.np > 0 && log.player_attack[0] == log.npc_attack[0] + (uint32_t)flinch);
    check_fight_laws("hill giant", w, g, &log, osrs_obj_equip(obj_named("rune_scimitar"))->attack_speed, d->attack_speed);
    CHECK("giant dies", log.kill_tick != WORLD_NONE32);
    uint32_t tile = osrs_world_pack_tile(w->npcs[g].x, w->npcs[g].y, w->npcs[g].plane), pub, gone;
    CHECK("big bones drop", ground_count(w, tile, obj_named("big_bones"), 0, &pub, &gone) == 1);
    world_destroy(w);
}

/* rsmod isBusy2: an agent walking away from a hunting giant does not auto-retaliate, it keeps walking. */
static void test_flee_hunter(void) {
    printf("flee a hunting giant\n");
    World* w = world_create(S, 29, 1);
    uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
    WorldAgent* a = &w->agents[0];
    levels(w, 0, 20, 20, 20, 30);
    place_beside(w, 0, g);
    int x0 = a->p.x, y0 = a->p.y, dir[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}}, k = 0;
    while (k < 4 && !open_tile(w, (uint32_t)(x0 + 8 * dir[k][0]), (uint32_t)(y0 + 8 * dir[k][1]), 0)) k++;
    CHECK("open flee tile found", k < 4);
    IN[0] = (WorldInput){.tile = osrs_world_pack_tile((uint32_t)(x0 + 8 * dir[k][0]), (uint32_t)(y0 + 8 * dir[k][1]), 0), .click = WORLD_CLICK_WALK};
    uint32_t clock = w->combat.npc[g].action_clock;
    step(w);
    CHECK("giant attacks the agent as it starts walking", w->combat.npc[g].action_clock != clock && a->c.retal_tick == w->tick + 1);
    for (int t = 0; t < 4; t++) step(w);
    CHECK("agent keeps walking instead of retaliating", a->ix.kind == WORLD_TARGET_NONE && world_cheb(a->p.x, a->p.y, x0, y0) >= 4);
    world_destroy(w);
}

/* rsmod PlayerQueueProcessor: a hit queued on the agent (a strong queue from the attack to the landing) closes its modal and clears its
   weak queue on the attack's tick, before the hit lands (melee lands that same tick: queueHit delay 1, decremented on the tick it is added);
   with nothing attacking it both stay. */
static void test_hit_closes_modal(void) {
    printf("a queued hit closes the modal\n");
    for (int attacked = 0; attacked < 2; attacked++) {
        World* w = world_create(S, 31, 1);
        uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
        WorldAgent* a = &w->agents[0];
        levels(w, 0, 20, 20, 20, 30);
        if (attacked) place_beside(w, 0, g);
        else world_agent_place(w, 0, 3222, 3218, 0);
        w_open_modal(w, 0, WORLD_MODAL_BANK);
        w_queue(w, 0, WORLD_QUEUE_WEAK, WORLD_SCRIPT_CONTENT_FIRST, 100, 0);
        for (int t = 0; t < 4 && !a->c.pvn_last; t++) {
            CHECK("open until the giant attacks", a->modal == WORLD_MODAL_BANK && a->queue_n == 1);
            step(w);
        }
        printf("  attacked %d: tick %u, attacked at %u, modal %u, queue %u\n", attacked, w->tick, a->c.pvn_last, a->modal, a->queue_n);
        if (attacked) CHECK("the giant's attack closed the modal and cleared the weak queue that tick", a->c.pvn_last && a->modal == WORLD_MODAL_NONE && !a->queue_n);
        else CHECK("unattacked: the modal and the weak queue stay", a->modal == WORLD_MODAL_BANK && a->queue_n == 1);
        world_destroy(w);
    }
}

/* wiki Auto Retaliate: after 20 minutes without input the agent no longer retaliates; one input brings it back. */
static void test_idle_retaliate(void) {
    printf("auto retaliate idle cutoff\n");
    World* w = world_create(S, 31, 1);
    uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
    WorldAgent* a = &w->agents[0];
    levels(w, 0, 20, 20, 20, 60);
    world_agent_place(w, 0, 3222, 3218, 0);
    while (w->tick < WORLD_RETALIATE_IDLE_TICKS) step(w);
    place_beside(w, 0, g);
    int hit = 0;
    for (int t = 0; t < 20; t++, step(w)) hit |= a->c.retal_tick != 0;
    CHECK("attacked but no retaliation after 2000 idle ticks", hit && a->ix.kind == WORLD_TARGET_NONE && !a->c.out_n && !w->combat.npc[g].last_combat);
    IN[0].if_op = WORLD_IF_RUN_OFF;
    step(w);
    for (int t = 0; t < 12; t++) step(w);
    CHECK("one input and it retaliates again", a->ix.kind == WORLD_TARGET_NPC || w->combat.npc[g].last_combat != 0);
    world_destroy(w);
}

/* Aggression gate and tolerance timing. */
static void test_aggression_tolerance(void) {
    printf("aggression and tolerance\n");
    World* w = world_create(S, 31, 1);
    uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[w->combat.npc[g].def];
    levels(w, 0, 70, 70, 70, 70);
    CHECK("agent above twice the giant's level", world_combat_level(&w->agents[0].p) > 2 * d->combat_level);
    place_beside(w, 0, g);
    for (int t = 0; t < 30; t++) step(w);
    CHECK("giant ignores an agent above twice its level", w->npcs[g].mode != WORLD_NPC_COMBAT);
    world_destroy(w);

    w = world_create(S, 31, 1);
    levels(w, 0, 20, 20, 20, 30);
    place_beside(w, 0, g);
    w->agents[0].c.tol_r1 = w->agents[0].c.tol_r2 = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, 0);
    w->agents[0].c.tol_start = w->tick + 1 - d->tolerance_ticks;
    step(w);
    CHECK("tolerant exactly tolerance_ticks after the region timer starts", w->npcs[g].mode != WORLD_NPC_COMBAT);
    world_destroy(w);

    w = world_create(S, 31, 1);
    levels(w, 0, 20, 20, 20, 30);
    place_beside(w, 0, g);
    w->agents[0].c.tol_r1 = w->agents[0].c.tol_r2 = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, 0);
    w->agents[0].c.tol_start = w->tick + 2 - d->tolerance_ticks;
    step(w);
    CHECK("still aggressive one tick before", w->npcs[g].mode == WORLD_NPC_COMBAT);
    world_destroy(w);

    w = world_create(S, 37, 1);
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3222, 3218, 0);
    step(w);
    uint32_t home = osrs_world_pack_tile(3222, 3218, 0), start = a->c.tol_start;
    CHECK("regions start on placement", a->c.tol_r1 == home && a->c.tol_r2 == home);
    world_agent_place(w, 0, 3232, 3218, 0);
    step(w);
    CHECK("10 tiles out stays inside the region", a->c.tol_start == start);
    world_agent_place(w, 0, 3233, 3218, 0);
    step(w);
    CHECK("11 tiles out re-centres the first region and restarts the timer", a->c.tol_r1 == osrs_world_pack_tile(3233, 3218, 0) && a->c.tol_start == w->tick);
    start = a->c.tol_start;
    world_agent_place(w, 0, 3222, 3218, 0);
    step(w);
    CHECK("returning into the second region keeps the timer", a->c.tol_start == start && a->c.tol_r2 == home);
    world_destroy(w);
}

/* ---- drops: chi-square of per-item emission counts over many kills against the exact table expectation ---- */

#define OBJ_LIMIT 65536

static void expect_table(uint32_t table, double p, WorldDropWhere where, double* e, int depth);

static void expect_row(const OsrsDropRow* row, double p, WorldDropWhere where, double* e, int depth) {
    int ok = world_drop_cond(row->cond, where);
    uint8_t kind = ok ? row->kind : row->alt_kind;
    uint16_t ref = ok ? row->ref : row->alt_ref;
    if (kind == OSRS_DROP_TABLE) expect_table(ref, p, where, e, depth + 1);
    else if (kind == OSRS_DROP_ITEM) e[ref] += p;
}

static void expect_table(uint32_t table, double p, WorldDropWhere where, double* e, int depth) {
    const OsrsDropTable* t = &OSRS_DROP_TABLES[table];
    for (uint32_t i = 0; i < t->always_n; i++) expect_row(&OSRS_DROP_ROWS[t->always_first + i], p, where, e, depth);
    double none = 1.0;
    for (uint32_t i = 0; i < t->preroll_n; i++) {
        const OsrsDropRow* row = &OSRS_DROP_ROWS[t->preroll_first + i];
        double q = (double)row->num / (double)row->den;
        expect_row(row, p * none * q, where, e, depth);
        none *= 1.0 - q;
    }
    for (uint32_t i = 0; i < t->main_n; i++)
        expect_row(&OSRS_DROP_ROWS[t->main_first + i], p * none * t->main_rolls * (double)OSRS_DROP_ROWS[t->main_first + i].num / (double)t->main_total, where, e, depth);
    for (uint32_t i = 0; i < t->tert_n; i++) {
        const OsrsDropRow* row = &OSRS_DROP_ROWS[t->tert_first + i];
        expect_row(row, p * (double)row->num / (double)row->den, where, e, depth);
    }
}

static void chi_square(const char* name, uint32_t table, WorldDropWhere where, uint32_t kills) {
    static double e[OBJ_LIMIT];
    static uint32_t o[OBJ_LIMIT];
    memset(e, 0, sizeof(e));
    memset(o, 0, sizeof(o));
    expect_table(table, 1.0, where, e, 0);
    WorldDrop out[WORLD_DROP_CAP];
    for (uint32_t k = 0; k < kills; k++) {
        WorldDropRng r = {0xC0FFEEull, k, k * 2654435761u, WORLD_RNG_DROP, 0};
        int n = world_drop_table(table, where, &r, out, 0, WORLD_DROP_CAP, 0);
        for (int j = 0; j < n; j++) o[out[j].obj]++;
    }
    double chi = 0.0, worst = 0.0;
    int dof = 0, unexpected = 0;
    for (uint32_t i = 0; i < OBJ_LIMIT; i++) {
        double ei = e[i] * kills;
        if (ei == 0.0) {
            unexpected += o[i] != 0;
            continue;
        }
        if (ei < 5.0) continue;
        double z = ((double)o[i] - ei) * ((double)o[i] - ei) / ei;
        chi += z;
        if (z > worst) worst = z;
        dof++;
    }
    printf("  %s: %u kills, %d items with E >= 5, chi2 %.1f, worst cell %.1f\n", name, kills, dof, chi, worst);
    char label[128];
    snprintf(label, sizeof(label), "%s: no item outside the table", name);
    CHECK(label, unexpected == 0);
    snprintf(label, sizeof(label), "%s: chi-square within dof + 5 sqrt(2 dof)", name);
    CHECK(label, dof > 0 && chi < dof + 5.0 * sqrt(2.0 * dof));
}

static void test_drop_distribution(void) {
    printf("drop distribution\n");
    WorldDropWhere overworld = {0, 0, 0, 0}, wild = {1, 0, 0, 0};
    uint32_t giant = OSRS_NPC_DEFS[osrs_npc_def_index(2098)].drop_table;
    CHECK("npc 2098 is a Hill Giant", !strcmp(OSRS_NPC_DEF_NAMES[osrs_npc_def_index(2098)][0], "Hill Giant"));
    chi_square("Hill Giant", giant, overworld, 2000000);
    chi_square("Hill Giant (Wilderness)", giant, wild, 2000000);
    chi_square("Rare drop table", OSRS_DROP_TABLE_RARE_DROP_TABLE, overworld, 2000000);
    chi_square("Gem drop table, underground", OSRS_DROP_TABLE_GEM_DROP_TABLE, (WorldDropWhere){0, 0, 1, 0}, 2000000);
    CHECK("catacombs bounds", world_in_catacombs(1585, 9975) && world_in_catacombs(1750, 10949) && !world_in_catacombs(1584, 10000));
}

/* ---- death ---- */

static uint16_t obj_valued(uint32_t lo, uint32_t hi, int tradeable) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++) {
        if (osrs_obj_form(id) != OSRS_OBJ_FORM_NORMAL || osrs_obj_has(id, OSRS_OBJ_STACKABLE) || !!osrs_obj_has(id, OSRS_OBJ_TRADEABLE) != tradeable) continue;
        uint32_t v = world_death_value((uint16_t)id);
        if (v >= lo && v < hi) return (uint16_t)id;
    }
    abort();
}

static void kill_agent(World* w, uint32_t agent) {
    WorldCombatAgent* c = &w->agents[agent].c;
    c->q->in[c->in_n++] = (WorldHitIn){w->tick + 1, 0, (int16_t)w->agents[agent].p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0};
}

static void test_death_grave_office(void) {
    printf("death, grave, Death's Office\n");
    World* w = world_create(S, 41, 1);
    WorldAgent* a = &w->agents[0];
    levels(w, 0, 40, 40, 40, 40);
    world_agent_place(w, 0, 3200, 3240, 0);
    uint16_t coins = obj_named("coins"), big = obj_valued(150000, 900000, 1), mid = obj_valued(20000, 90000, 1), low = obj_valued(500, 2000, 1);
    ASSERT_INT_EQ("coins obj", coins, (int)WORLD_OBJ_COINS);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("bronze_sword"), a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    osrs_obj_inv_add(&a->inv, big, 1);
    osrs_obj_inv_add(&a->inv, mid, 1);
    osrs_obj_inv_add(&a->inv, mid, 1);
    osrs_obj_inv_add(&a->inv, low, 1);
    osrs_obj_inv_add(&a->inv, big, 1);
    osrs_obj_inv_add(&a->inv, coins, 50000);
    kill_agent(w, 0);
    step(w);
    uint32_t death = w->tick;
    CHECK("dying on the tick the hit empties hitpoints", a->c.life == WORLD_LIFE_DYING);
    while (w->tick < death + 5) step(w);
    CHECK("still dying 5 ticks later", a->c.life == WORLD_LIFE_DYING);
    CHECK("the death seq starts 2 ticks after the death (rsmod delay(2), anim(human_death))",
          a->cold->anim == OSRS_SEQ_HUMAN_DEATH && a->cold->anim_tick == death + 2);
    step(w);
    CHECK("respawned 6 ticks after death (rsmod delay(2) + delay(4))", a->c.life == WORLD_LIFE_ALIVE);
    CHECK("the respawn resets the anim, ending human_death's held last frame (rsmod telejump, resetAnim)",
          a->cold->anim == WORLD_ANIM_RESET && a->cold->anim_tick == w->tick);
    CHECK("respawn inside the Lumbridge square", abs(a->p.x - 3221) <= 3 && abs(a->p.y - 3219) <= 3 && a->plane == 0);
    CHECK("hitpoints restored", a->p.current[OSRS_SKILL_HITPOINTS] == 40);
    ASSERT_INT_EQ("kept: both big items", (int)osrs_obj_inv_count(&a->inv, big), 2);
    ASSERT_INT_EQ("kept: one mid item", (int)osrs_obj_inv_count(&a->inv, mid), 1);
    CHECK("lost: the rest", !osrs_obj_inv_count(&a->inv, low) && !osrs_obj_inv_count(&a->inv, coins) && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    WorldGrave* g = &w->combat.graves[0];
    CHECK("grave at the death tile", g->tile == osrs_world_pack_tile(3200, 3240, 0) && g->n == 4);
    CHECK("respawn starts a 1500-tick grave", g->started_tick == w->tick && g->expire_tick == w->tick + 1500);
    CHECK("loot out of reach", w_grave_loot(w, 0) == WORLD_RECLAIM_OUT_OF_REACH);
    world_destroy(w);

    w = world_create(S, 43, 1);
    a = &w->agents[0];
    levels(w, 0, 40, 40, 40, 40);
    world_agent_place(w, 0, 3200, 3240, 0);
    for (int k = 0; k < 4; k++) osrs_obj_inv_add(&a->inv, big, 1);
    kill_agent(w, 0);
    for (int t = 0; t < 7; t++) step(w);
    g = &w->combat.graves[0];
    CHECK("one big item in the grave", g->n == 1 && g->obj[0] == big);
    ASSERT_INT_EQ("grave wealth: liquidation value less the 1k fee", (int)g->value, (int)(wm_liquidation_value(big) - 1000));
    world_agent_place(w, 0, 3200, 3240, 0);
    CHECK("cannot pay the 1k fee", w_grave_loot(w, 0) == WORLD_RECLAIM_CANNOT_PAY && !w->tally[0].grave_fees);
    osrs_obj_inv_add(&a->inv, WORLD_OBJ_COINS, 1000);
    uint32_t gx = 3200, gy = 3240;
    for (gx = 3195; gx < 3206 && !(open_tile(w, gx, 3240, 0) && world_line_of_sight(w, 0, (int)gx, 3240, 3200, 3240, 1, 1) && abs((int)gx - 3200) >= 4);) gx++;
    CHECK("an open tile 4..5 west or east of the grave in sight", gx < 3206);
    world_agent_place(w, 0, gx, gy, 0);
    IN[0] = (WorldInput){.click = WORLD_CLICK_GRAVE, .op = 2};
    step(w);
    CHECK("Check opens in sight without charging or moving", a->modal == WORLD_MODAL_GRAVE && a->p.x == (int)gx &&
          g->n == 1 && w_inv_count(w, 0, coins) == 1000 && !w->tally[0].grave_fees);
    uint32_t deadline = g->expire_tick;
    for (int i = 0; i < 20; i++) step(w);
    CHECK("Check and idle together pause only once per tick", g->expire_tick == deadline + 20);
    IN[0].modal_op = WORLD_MODAL_OP_CLOSE;
    step(w);
    CHECK("Close resumes countdown without resetting the grave", a->modal == WORLD_MODAL_NONE && g->expire_tick == deadline + 20);
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    step(w);
    CHECK("banking does not pause the grave", g->expire_tick == deadline + 20);
    w_close_modal(w, 0);
    IN[0].click = WORLD_CLICK_GRAVE;
    step(w);
    CHECK("Loot click from 4+ tiles away loots in ap range for 1k", !g->n && !g->value && !osrs_obj_inv_count(&a->inv, WORLD_OBJ_COINS) &&
                                                                   osrs_obj_inv_count(&a->inv, big) == 4 && a->p.x == (int)gx &&
                                                                   a->modal == WORLD_MODAL_NONE && w->tally[0].grave_fees == 1000);
    world_destroy(w);

    w = world_create(S, 47, 2);
    a = &w->agents[0];
    levels(w, 0, 40, 40, 40, 40);
    world_agent_place(w, 0, 3200, 3240, 0);
    world_agent_place(w, 1, 3222, 3218, 0);
    for (int k = 0; k < 4; k++) osrs_obj_inv_add(&a->inv, big, 1);
    kill_agent(w, 0);
    for (int t = 0; t < 7; t++) step(w);
    g = &w->combat.graves[0];
    uint32_t start = w->tick, expire = start + 1500;
    for (int t = 0; t < 16; t++) step(w);
    CHECK("the first 9.6 seconds count even without input before death", g->expire_tick == expire);
    IN[1].if_op = WORLD_IF_RUN_ON;
    step(w);
    CHECK("another player's input does not interrupt the pause at 10.2 seconds", g->expire_tick == expire + 1);
    CHECK("repeated Loot queries cannot extend the pause", w_grave_loot(w, 0) == WORLD_RECLAIM_OUT_OF_REACH &&
          w_grave_loot(w, 0) == WORLD_RECLAIM_OUT_OF_REACH && g->expire_tick == expire + 1);
    for (int t = 1; t < 40; t++) step(w);
    expire += 40;
    CHECK("40 idle ticks preserve the remaining time without refreshing the grave", g->expire_tick == expire && g->started_tick == start);
    while (w->tick < expire - 17) {
        IN[0].if_op = a->move_speed == WORLD_MOVE_RUN ? WORLD_IF_RUN_OFF : WORLD_IF_RUN_ON;
        step(w);
    }
    for (int t = 0; t < 16; t++) step(w);
    CHECK("1499 active ticks leave one tick after the last 16 no-ops", g->expire_tick == w->tick + 1 && g->n == 1);
    step(w);
    CHECK("idle on the deadline pauses before expiry", g->n == 1 && g->expire_tick == w->tick + 1 &&
          !w->combat.offices[0].n && !w->tally[0].grave_expiries);
    uint64_t grave_value = g->value;
    IN[0].if_op = a->move_speed == WORLD_MOVE_RUN ? WORLD_IF_RUN_OFF : WORLD_IF_RUN_ON;
    step(w);
    CHECK("the 1500th active tick transfers the grave exactly once", !g->n && w->combat.offices[0].n == 1 &&
          w->tally[0].grave_expiries == 1 && !w->tally[0].grave_transfers);
    uint64_t fee = (uint64_t)world_death_value(big) * 5 / 100;
    CHECK("expiry is a wealth loss on its tick: grave fee 1k becomes office fee 5%",
          !g->value && w->combat.offices[0].value == wm_liquidation_value(big) - fee && w->combat.offices[0].value < grave_value);
    osrs_obj_inv_add(&a->inv, WORLD_OBJ_COINS, (uint32_t)fee);
    CHECK("office reclaim charges 5%", w_office_reclaim(w, 0) == WORLD_RECLAIM_OK && !osrs_obj_inv_count(&a->inv, WORLD_OBJ_COINS) &&
          osrs_obj_inv_count(&a->inv, big) == 4 && w->tally[0].office_fees == fee && !w->tally[0].grave_fees &&
          w->tally[0].grave_expiries == 1 && !w->tally[0].grave_transfers);
    WorldOffice* o = &w->combat.offices[0];
    while (o->n < WORLD_OFFICE_SLOTS) world_office_add(w, 0, big, 1, 0);
    world_office_add(w, 0, mid, 1, 0);
    CHECK("Death's Office keeps 120 entries and deletes the rest", o->n == WORLD_OFFICE_SLOTS && o->obj[WORLD_OFFICE_SLOTS - 1] == big);
    ASSERT_INT_EQ("grave fee tiers", (int)(world_grave_fee_item(99999) + world_grave_fee_item(100000) + world_grave_fee_item(1000000) +
                                           world_grave_fee_item(10000000)), 111000);
    world_destroy(w);
}

static void test_grave_check(void) {
    printf("grave inspection and selective recovery\n");
    World* w = world_create(S, 49, 1);
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    uint16_t big = obj_valued(150000, 900000, 1), low = obj_valued(500, 2000, 1);
    WorldGraveLoss loss = {0};
    g->tile = osrs_world_pack_tile(3200, 3240, 0);
    g->expire_tick = w->tick + WORLD_GRAVE_TICKS;
    world_grave_add(w, 0, &loss, big, 1, 0, 0);
    world_grave_add(w, 0, &loss, low, 1, 0, 0);
    loss.discount = 1;
    world_grave_add(w, 0, &loss, big, 1, 0, 0);
    world_store_revalue(w, 0);
    world_agent_place(w, 0, 3208, 3240, 0);
    w_grave_check(w, 0);
    CHECK("no remote inspection or selection", a->modal == WORLD_MODAL_NONE && w_grave_loot_slot(w, 0, 1) == WORLD_RECLAIM_OUT_OF_REACH);
    world_agent_place(w, 0, 3200, 3240, 0);
    CHECK("set up short payment", w_inv_add(w, 0, WORLD_OBJ_COINS, 249));
    IN[0] = (WorldInput){.click = WORLD_CLICK_GRAVE, .op = 2};
    step(w);
    CHECK("Check opens even when insolvent", a->modal == WORLD_MODAL_GRAVE && g->n == 3);
    IN[0].modal_op = 2;
    step(w);
    CHECK("unaffordable Loot-all is atomic", g->n == 3 && !w_inv_count(w, 0, low) && w_inv_count(w, 0, WORLD_OBJ_COINS) == 249);
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 1};
    step(w);
    CHECK("free selection compacts discounted row and stays open", a->modal == WORLD_MODAL_GRAVE && g->n == 2 &&
          g->discount_quarter[1] && w_inv_count(w, 0, low) == 1 && !w->tally[0].grave_fees);
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 1};
    step(w);
    CHECK("one coin short leaves both entries untouched", g->n == 2 && !g->paid && w_inv_count(w, 0, WORLD_OBJ_COINS) == 249);
    CHECK("fill inventory including the exact discounted fee", w_inv_add(w, 0, WORLD_OBJ_COINS, 1) && w_inv_add(w, 0, low, 26));
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 1};
    step(w);
    CHECK("discounted selection spends the coin slot, not the Office fee", g->n == 1 && g->paid == 250 &&
          w_inv_count(w, 0, big) == 1 && !w_inv_count(w, 0, WORLD_OBJ_COINS) && !w->tally[0].office_fees);
    CHECK("fund remaining item", w_inv_del(w, 0, low, 1) == 1 && w_inv_add(w, 0, WORLD_OBJ_COINS, 1000));
    IN[0] = (WorldInput){.modal_op = 1, .modal_slot = 1};
    step(w);
    CHECK("spent slot cannot loot another entry", g->n == 1 && w_inv_count(w, 0, WORLD_OBJ_COINS) == 1000);
    IN[0].modal_op = 2;
    step(w);
    CHECK("Loot-all completes and closes Check", !g->n && !g->paid && a->modal == WORLD_MODAL_NONE &&
          w_inv_count(w, 0, big) == 2 && !w_inv_count(w, 0, WORLD_OBJ_COINS) && w->tally[0].grave_fees == 1250 && w->tally[0].reclaims == 1);
    CHECK("spent grave rejects selection", w_grave_loot_slot(w, 0, 0) == WORLD_RECLAIM_NOTHING);

    osrs_obj_inv_clear(&a->inv);
    world_grave_add(w, 0, &loss, obj_valued(1000000, 10000000, 1), 1, 0, 0);
    g->discounted_cap = 1;
    g->paid = WORLD_GRAVE_FEE_CAP / 4 - 250;
    g->expire_tick = w->tick + 2;
    world_store_revalue(w, 0);
    CHECK("fund only the remaining cap", w_inv_add(w, 0, WORLD_OBJ_COINS, 250));
    IN[0] = (WorldInput){.click = WORLD_CLICK_GRAVE, .op = 2};
    step(w);
    IN[0].modal_op = 1;
    step(w);
    CHECK("last tick selection respects pause and remaining cap", !g->n && !w->combat.offices[0].n && a->modal == WORLD_MODAL_NONE &&
          !w_inv_count(w, 0, WORLD_OBJ_COINS) && w->tally[0].grave_fees == 1500 && w->tally[0].reclaims == 2);
    world_destroy(w);
}

/* ---- Wilderness PvP ---- */

/** Single-way Wilderness pair (x, y), (x + 1, y) at min_level or deeper, no spawn within 20 tiles. plus: singles-plus in the
    Revenant Caves (the only singles-plus area), no spawn within 10. */
static int find_wild_pair(const World* w, uint32_t* x, uint32_t* y, int min_level, int plus) {
    int clear = plus ? 10 : 20;
    for (uint32_t yy = plus ? 10048 : 3700; yy < (plus ? 10240u : 3800u); yy++)
        for (uint32_t xx = plus ? 3136 : 3080; xx < (plus ? 3263u : 3200u); xx++) {
            uint32_t a0 = osrs_world_area(w->s, xx, yy, 0), a1 = osrs_world_area(w->s, xx + 1, yy, 0);
            if (!(a0 & OSRS_WORLD_AREA_WILDERNESS) || (a0 & OSRS_WORLD_AREA_MULTI) || !(a0 & OSRS_WORLD_AREA_SINGLES_PLUS) != !plus ||
                (int)(a0 & 0xFF) < min_level ||
                (a1 & OSRS_WORLD_AREA_MULTI) || !open_tile(w, xx, yy, 0) || !open_tile(w, xx + 1, yy, 0) ||
                !(world_step_mask(w, xx, yy, 0) & world_step_bit(1, 0)))
                continue;
            int npc_near = 0;
            for (uint32_t i = 0; i < w->s->npc_spawn_count && !npc_near; i++) {
                uint32_t t = w->s->npc_spawns[i].tile;
                npc_near = osrs_world_tile_plane(t) == 0 && world_cheb((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), (int)xx, (int)yy) < clear;
            }
            if (npc_near) continue;
            *x = xx, *y = yy;
            return 1;
        }
    return 0;
}

static void test_pvp(void) {
    printf("wilderness pvp\n");
    World* w = world_create(S, 53, 4);
    uint32_t x = 0, y = 0;
    CHECK("single-way wilderness tile pair found", find_wild_pair(w, &x, &y, 10, 0));
    printf("  pvp at (%u, %u) wilderness level %u\n", x, y, osrs_world_area(S, x, y, 0) & 0xFF);
    WorldAgent* a = &w->agents[0];
    WorldAgent* b = &w->agents[1];
    levels(w, 0, 40, 40, 40, 40);
    levels(w, 1, 55, 55, 55, 55);
    levels(w, 2, 99, 99, 99, 99);
    levels(w, 3, 55, 55, 55, 55);
    CHECK("target out of combat range", abs(world_combat_level(&w->agents[2].p) - world_combat_level(&a->p)) > (int)(osrs_world_area(S, x, y, 0) & 0xFF));
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x + 1, y, 0);
    world_agent_place(w, 2, x, y + 1, 0);
    world_agent_place(w, 3, x + 1, y + 1, 0);
    uint16_t big = obj_valued(150000, 900000, 1), untradeable = obj_valued(0, 1u << 31, 0);
    osrs_obj_inv_add(&a->inv, big, 1);
    osrs_obj_inv_add(&a->inv, big, 1);
    osrs_obj_inv_add(&a->inv, untradeable, 1);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("bronze_sword"), a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    IN[0] = click_player(2);
    step(w);
    CHECK("out-of-range level attack refused", a->c.out_n == 0 && a->ix.kind == WORLD_TARGET_NONE && !a->c.skull_until);
    IN[0] = click_player(1);
    step(w);
    uint32_t attack = w->tick;
    CHECK("attacker skulled for 30 minutes", a->c.skull_until == attack + OSRS_WILDY_SKULL_TICKS);
    CHECK("victim may retaliate", world_aset_has(&b->c.q->attacked_by, 0));
    CHECK("PJ timer both ways", a->c.pvp_last == attack && b->c.pvp_last == attack && a->c.pvp_with == 1 && b->c.pvp_with == 0);
    CHECK("fourth player in combat range", abs(world_combat_level(&w->agents[3].p) - world_combat_level(&b->p)) <= (int)(osrs_world_area(S, x, y, 0) & 0xFF));
    IN[3] = click_player(1);
    step(w);
    CHECK("another player locked out by the PJ timer", w->agents[3].c.out_n == 0 && !w->agents[3].c.skull_until);
    for (int t = 0; t < 20; t++) step(w);
    CHECK("retaliation does not skull", b->c.skull_until == 0 && b->c.out_n + (b->action_delay > 0) > 0);
    a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    a->ix.kind = WORLD_TARGET_NONE;
    uint32_t dead = WORLD_NONE32;
    for (int t = 0; t < 600 && dead == WORLD_NONE32; t++) {
        step(w);
        if (a->c.life == WORLD_LIFE_DYING) dead = w->tick;
        if (a->p.current[OSRS_SKILL_HITPOINTS] > 1) a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    }
    CHECK("victim dies to the other player", dead != WORLD_NONE32);
    CHECK("killer protected by a fresh PJ timer, free to attack others", b->c.pvp_last == dead && !world_can_attack_player(w, 3, 1) &&
                                                                           world_can_attack_player(w, 1, 3));
    uint32_t death_tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    while (a->c.life != WORLD_LIFE_ALIVE) step(w);
    uint32_t respawn = w->tick, pub = 0, gone = 0;
    CHECK("skulled: nothing kept", !osrs_obj_inv_count(&a->inv, big) && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE);
    CHECK("skull cleared by death", !a->c.skull_until);
    ASSERT_INT_EQ("both big items to the killer", ground_count(w, death_tile, big, 1, &pub, &gone), 2);
    ASSERT_INT_EQ("killer-only for a minute", (int)pub, (int)(respawn + OSRS_WILDY_PVP_LOOT_PRIVATE_TICKS));
    ASSERT_INT_EQ("then everyone's for 59 minutes", (int)gone, (int)(respawn + WORLD_PVP_LOOT_DESPAWN));
    CHECK("above wildy 20: untradeable not sent to grave", w->combat.graves[0].n == 0);
    ASSERT_INT_EQ("above wildy 20: untradeable converted to alch coins for killer",
                  ground_count(w, death_tile, WORLD_OBJ_COINS, 1, &pub, &gone), (int)osrs_obj_high_alch(osrs_obj_uncert(untradeable)));
    world_destroy(w);

    /* Wildy <= 20 outside Revenant Caves: untradeable lost in PvP goes to the grave. */
    w = world_create(S, 57, 2);
    uint32_t lx = 0, ly = 0;
    int low_found = 0;
    for (uint32_t yy = 3550; yy < 3660u && !low_found; yy++)
        for (uint32_t xx = 3080; xx < 3200u && !low_found; xx++) {
            uint32_t a0 = osrs_world_area(w->s, xx, yy, 0), a1 = osrs_world_area(w->s, xx + 1, yy, 0);
            uint32_t wl = a0 & OSRS_WORLD_AREA_WILDY_LEVEL;
            if (!(a0 & OSRS_WORLD_AREA_WILDERNESS) || (a0 & (OSRS_WORLD_AREA_MULTI | OSRS_WORLD_AREA_SINGLES_PLUS)) ||
                wl == 0 || wl > OSRS_WILDY_PVP_GRAVE_MAX_LEVEL || (a1 & OSRS_WORLD_AREA_MULTI) ||
                !open_tile(w, xx, yy, 0) || !open_tile(w, xx + 1, yy, 0) ||
                !(world_step_mask(w, xx, yy, 0) & world_step_bit(1, 0)))
                continue;
            int npc_near = 0;
            for (uint32_t i = 0; i < w->s->npc_spawn_count && !npc_near; i++) {
                uint32_t t = w->s->npc_spawns[i].tile;
                npc_near = osrs_world_tile_plane(t) == 0 && world_cheb((int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), (int)xx, (int)yy) < 20;
            }
            if (npc_near) continue;
            lx = xx, ly = yy, low_found = 1;
        }
    CHECK("low-wilderness (<= 20) single-way tile pair found", low_found);
    a = &w->agents[0];
    b = &w->agents[1];
    levels(w, 0, 40, 40, 40, 40);
    levels(w, 1, 40, 40, 40, 40);
    world_agent_place(w, 0, lx, ly, 0);
    world_agent_place(w, 1, lx + 1, ly, 0);
    osrs_obj_inv_add(&a->inv, untradeable, 1);
    IN[0] = click_player(1);
    step(w);
    a->c.auto_retaliate = 0;
    a->ix.kind = WORLD_TARGET_NONE;
    a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    for (int t = 0; t < 600 && a->c.life == WORLD_LIFE_ALIVE; t++) {
        step(w);
        if (a->c.life == WORLD_LIFE_ALIVE && a->p.current[OSRS_SKILL_HITPOINTS] > 1) a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    }
    while (a->c.life != WORLD_LIFE_ALIVE) step(w);
    CHECK("wildy <= 20: untradeable to the grave", w->combat.graves[0].n == 1 && w->combat.graves[0].obj[0] == untradeable);
    world_destroy(w);

    w = world_create(S, 59, 2);
    a = &w->agents[0];
    levels(w, 0, 40, 40, 40, 40);
    levels(w, 1, 55, 55, 55, 55);
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x + 1, y, 0);
    osrs_obj_inv_add(&a->inv, big, 1);
    osrs_obj_inv_add(&a->inv, obj_valued(20000, 90000, 1), 1);
    IN[0] = click_player(1);
    step(w);
    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 25);
    IN[0] = (WorldInput){.if_op = WORLD_IF_BUTTON, .button = WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_ITEM};
    step(w);
    CHECK("Protect Item on through its SIDE button", a->c.prayers == OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_ITEM));
    a->c.auto_retaliate = 0;
    a->ix.kind = WORLD_TARGET_NONE;
    a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    for (int t = 0; t < 600 && a->c.life == WORLD_LIFE_ALIVE; t++) {
        step(w);
        if (a->c.life == WORLD_LIFE_ALIVE && a->p.current[OSRS_SKILL_HITPOINTS] > 1) a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    }
    while (a->c.life != WORLD_LIFE_ALIVE) step(w);
    CHECK("skulled with Protect Item keeps the single most valuable item", osrs_obj_inv_count(&a->inv, big) == 1 && osrs_obj_inv_free_slots(&a->inv) == 27);
    world_destroy(w);

    w = world_create(S, 61, 3);
    a = &w->agents[0];
    b = &w->agents[1];
    levels(w, 0, 40, 40, 40, 40);
    levels(w, 1, 45, 45, 45, 45);
    levels(w, 2, 45, 45, 45, 45);
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x + 1, y, 0);
    world_agent_place(w, 2, x, y + 1, 0);
    b->c.auto_retaliate = 0;
    IN[0] = click_player(1);
    step(w);
    CHECK("an attacker not hit back may switch targets", world_can_attack_player(w, 0, 2));
    CHECK("both sides of the exchange protected from a third player", !world_can_attack_player(w, 2, 1) && !world_can_attack_player(w, 2, 0));
    IN[1] = click_player(0);
    step(w);
    step(w);
    CHECK("hit back: the attacker is held to its attacker", a->c.last_pvp_hit && a->c.pvp_hitter == 1 && !world_can_attack_player(w, 0, 2) &&
                                                             world_can_attack_player(w, 0, 1));
    world_destroy(w);

    w = world_create(S, 67, 2);
    CHECK("singles-plus wilderness tile pair found", find_wild_pair(w, &x, &y, 1, 1));
    printf("  singles-plus at (%u, %u) wilderness level %u\n", x, y, osrs_world_area(S, x, y, 0) & 0xFF);
    a = &w->agents[0];
    b = &w->agents[1];
    levels(w, 0, 40, 40, 40, 40);
    levels(w, 1, 40, 40, 40, 40);
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x + 1, y, 0);
    uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
    step(w);
    b->c.pvn_last = w->tick;
    b->c.aggr_npc = g;
    IN[0] = click_player(1);
    step(w);
    CHECK("singles-plus: the player under NPC attack is attackable", a->c.skull_until == w->tick + OSRS_WILDY_SKULL_TICKS);
    ASSERT_INT_EQ("singles-plus: the NPC is locked for 20 ticks", (int)w->combat.npc[g].lock_until, (int)(w->tick + OSRS_WILDY_SINGLES_PLUS_NPC_LOCK_TICKS));
    CHECK("singles-plus: nobody may attack the locked NPC", !world_can_attack_npc(w, 1, g) && !world_can_attack_npc(w, 0, g));
    world_destroy(w);
}

static void side_click(uint32_t agent, int button) {
    IN[agent].if_op = WORLD_IF_BUTTON;
    IN[agent].button = (uint16_t)button;
}

static void eat(const WorldAgent* a, uint32_t agent, int k, int slot) {
    IN[agent].held_slot[k] = (uint8_t)slot;
    IN[agent].held_iop[k] = world_consumable(a->inv.obj[slot])->op;
}

static void fill(WorldAgent* a, const uint16_t* objs, int n) {
    osrs_obj_inv_clear(&a->inv);
    for (int i = 0; i < n; i++) osrs_obj_inv_add(&a->inv, objs[i], 1);
}

/* Sources: OpenRune ConsumeFoodScript, ConsumePotionScript, ConsumableDelayState (food on a 3-tick clock, combo food on its own
   clock locking food, potions and combo food, potions on their own clock with no attack delay, a bite at full hitpoints still
   eaten), FoodData (shrimp 3, shark 20, karambwan 18 combo, apple pie 7 with eat delays 1 then 2), PotionEffectData (attack
   potion 3 + 10%, super restore 8 + 25% with Prayer, never Hitpoints); wiki Food (food, potion and karambwan in one tick all land,
   delays 3 + 2 stack); wiki Anglerfish (floor(hp / 10) + 13 at 93-99, overheal); shared continuous attack clock
   (osrs_food_attack_clock: a meal on the due tick delays the swing in full, a long idle one not at all); wiki Plain pizza (7 a
   bite), wiki Purple sweets (stackable, 1-3 Hitpoints and 10% run energy each). */
static void test_consumables(void) {
    printf("consumables\n");
    World* w = world_create(S, 71, 1);
    WorldAgent* a = &w->agents[0];
    WorldPlayer* p = &a->p;
    levels(w, 0, 40, 40, 40, 60);
    world_agent_place(w, 0, 3222, 3218, 0);
    step(w);
    uint16_t shrimp = obj_named("shrimp"), shark = obj_named("shark"), kbw = obj_named("tbwt_cooked_karambwan");
    uint16_t att4 = obj_named("4dose1attack"), att3 = obj_named("3dose1attack"), att2 = obj_named("2dose1attack"), att1 = obj_named("1dose1attack");

    fill(a, (uint16_t[]){shrimp, shrimp}, 2);
    p->current[OSRS_SKILL_HITPOINTS] = 30;
    eat(a, 0, 0, 0);
    step(w);
    CHECK("shrimp heals 3 and leaves nothing", p->current[OSRS_SKILL_HITPOINTS] == 33 && a->inv.obj[0] == OSRS_OBJ_NONE);
    int refused = 1;
    for (int t = 1; t < 3; t++) {
        eat(a, 0, 0, 1);
        step(w);
        refused &= a->inv.obj[1] == shrimp && p->current[OSRS_SKILL_HITPOINTS] == 33;
    }
    CHECK("food refused 1 and 2 ticks after a bite", refused);
    eat(a, 0, 0, 1);
    step(w);
    CHECK("food eaten again 3 ticks after", p->current[OSRS_SKILL_HITPOINTS] == 36 && a->inv.obj[1] == OSRS_OBJ_NONE);

    for (int t = 0; t < 4; t++) step(w);
    fill(a, (uint16_t[]){shark, att4, kbw, att3}, 4);
    p->current[OSRS_SKILL_HITPOINTS] = 10;
    a->action_delay = w->tick + 1;
    uint32_t due = a->action_delay;
    eat(a, 0, 0, 0);
    eat(a, 0, 1, 1);
    eat(a, 0, 2, 2);
    step(w);
    CHECK("shark, potion and karambwan land in one tick", p->current[OSRS_SKILL_HITPOINTS] == 48 && a->inv.obj[0] == OSRS_OBJ_NONE &&
                                                             a->inv.obj[1] == att3 && a->inv.obj[2] == OSRS_OBJ_NONE);
    ASSERT_INT_EQ("attack potion: 3 + 10% of 40", p->current[OSRS_SKILL_ATTACK], 47);
    ASSERT_INT_EQ("on the due tick the swing moves 3 + 2 ticks, the potion adds none", (int)(a->action_delay - due), 5);
    eat(a, 0, 0, 3);
    step(w);
    CHECK("karambwan locks potions for 3 ticks", a->inv.obj[3] == att3);
    step(w);
    eat(a, 0, 0, 3);
    step(w);
    CHECK("potion drunk 3 ticks after the karambwan", a->inv.obj[3] == att2);
    ASSERT_INT_EQ("a boost never stacks past base + boost", p->current[OSRS_SKILL_ATTACK], 47);

    for (int t = 0; t < 4; t++) step(w);
    fill(a, (uint16_t[]){att1, shark}, 2);
    p->current[OSRS_SKILL_HITPOINTS] = 60;
    a->action_delay = 0;
    eat(a, 0, 0, 0);
    eat(a, 0, 1, 1);
    step(w);
    CHECK("last dose leaves an empty vial", a->inv.obj[0] == obj_named("vial_empty"));
    CHECK("a meal after a long idle adds no attack delay", a->action_delay < w->tick);
    CHECK("a bite at full hitpoints is still eaten", a->inv.obj[1] == OSRS_OBJ_NONE && p->current[OSRS_SKILL_HITPOINTS] == 60);

    for (int t = 0; t < 4; t++) step(w);
    fill(a, (uint16_t[]){obj_named("4dose2restore")}, 1);
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 40);
    p->current[OSRS_SKILL_PRAYER] = 10, p->current[OSRS_SKILL_ATTACK] = 30, p->current[OSRS_SKILL_HITPOINTS] = 20;
    eat(a, 0, 0, 0);
    step(w);
    ASSERT_INT_EQ("super restore: Prayer + 8 + 25% of 40", p->current[OSRS_SKILL_PRAYER], 28);
    ASSERT_INT_EQ("super restore: Attack up to base", p->current[OSRS_SKILL_ATTACK], 40);
    ASSERT_INT_EQ("super restore leaves Hitpoints", p->current[OSRS_SKILL_HITPOINTS], 20);

    for (int t = 0; t < 4; t++) step(w);
    levels(w, 0, 40, 40, 40, 99);
    fill(a, (uint16_t[]){obj_named("anglerfish")}, 1);
    eat(a, 0, 0, 0);
    step(w);
    ASSERT_INT_EQ("anglerfish at 99 overheals by 22", p->current[OSRS_SKILL_HITPOINTS], 121);
    levels(w, 0, 40, 40, 40, 50);
    p->current[OSRS_SKILL_HITPOINTS] = 20;
    for (int t = 0; t < 4; t++) step(w);
    fill(a, (uint16_t[]){obj_named("anglerfish")}, 1);
    eat(a, 0, 0, 0);
    step(w);
    ASSERT_INT_EQ("anglerfish at 50 heals 5 + 6", p->current[OSRS_SKILL_HITPOINTS], 31);

    for (int t = 0; t < 4; t++) step(w);
    fill(a, (uint16_t[]){obj_named("apple_pie")}, 1);
    p->current[OSRS_SKILL_HITPOINTS] = 20;
    eat(a, 0, 0, 0);
    step(w);
    CHECK("first pie bite heals 7, half a pie left", p->current[OSRS_SKILL_HITPOINTS] == 27 && a->inv.obj[0] == obj_named("half_an_apple_pie"));
    eat(a, 0, 0, 0);
    step(w);
    CHECK("second bite one tick later, a pie dish left", p->current[OSRS_SKILL_HITPOINTS] == 34 && a->inv.obj[0] == obj_named("piedish"));
    CHECK("a pie dish is no consumable", world_consumable(a->inv.obj[0]) == NULL);

    ASSERT_INT_EQ("plain pizza bite heals 7 (wiki over OpenRune's 3)", world_consumable(obj_named("plain_pizza"))->heal, 7);
    for (int t = 0; t < 4; t++) step(w);
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_inv_add(&a->inv, obj_named("trail_sweets"), 5);
    p->current[OSRS_SKILL_HITPOINTS] = 20;
    p->run_energy = 0;
    eat(a, 0, 0, 0);
    step(w);
    CHECK("one purple sweet from a stack of 5 leaves 4", a->inv.obj[0] == obj_named("trail_sweets") && a->inv.count[0] == 4);
    CHECK("a purple sweet heals 1 to 3", p->current[OSRS_SKILL_HITPOINTS] >= 21 && p->current[OSRS_SKILL_HITPOINTS] <= 23);
    ASSERT_INT_EQ("a purple sweet restores 10% run energy", osrs_run_energy_percent(p->run_energy), 10);

    for (int t = 0; t < 4; t++) step(w);
    world_skill_set_level(p, OSRS_SKILL_AGILITY, 30);
    fill(a, (uint16_t[]){obj_named("summer_pie"), obj_named("aluft_gnome_mint_cake")}, 2);
    p->current[OSRS_SKILL_HITPOINTS] = p->base[OSRS_SKILL_HITPOINTS], p->run_energy = 0;
    eat(a, 0, 0, 0);
    step(w);
    CHECK("summer pie bite: Agility +5 and 10% energy (wiki Energy)", p->current[OSRS_SKILL_AGILITY] == 35 && osrs_run_energy_percent(p->run_energy) == 10);
    for (int t = 0; t < 3; t++) step(w);
    eat(a, 0, 0, 1);
    step(w);
    CHECK("mint cake heals nothing, is eaten at full hitpoints and restores 50% energy",
          a->inv.obj[1] == OSRS_OBJ_NONE && osrs_run_energy_percent(p->run_energy) >= 60);

    for (int t = 0; t < 4; t++) step(w);
    levels(w, 0, 40, 40, 40, 50);
    fill(a, (uint16_t[]){obj_named("4dosedivineattack")}, 1);
    eat(a, 0, 0, 0);
    step(w);
    uint32_t drunk = w->tick;
    ASSERT_INT_EQ("divine super attack: 5 + 15% of 40", p->current[OSRS_SKILL_ATTACK], 51);
    int held = 1;
    while (w->tick < drunk + ENCOUNTER_DIVINE_POTION_TICKS - 1) {
        step(w);
        held &= p->current[OSRS_SKILL_ATTACK] == 51;
    }
    CHECK("divine boost holds for 500 ticks (wiki Divine super attack potion)", held);
    step(w);
    ASSERT_INT_EQ("then drops to base", p->current[OSRS_SKILL_ATTACK], 40);

    fill(a, (uint16_t[]){obj_named("4dosedivineattack"), obj_named("4dosepotionofsaradomin")}, 2);
    eat(a, 0, 0, 0);
    step(w);
    drunk = w->tick;
    for (int t = 0; t < 3; t++) step(w);
    eat(a, 0, 0, 1);
    step(w);
    int drained = p->current[OSRS_SKILL_ATTACK];
    CHECK("a brew drains a divine-held Attack", drained < 51);
    held = 1;
    while (w->tick < drunk + ENCOUNTER_DIVINE_POTION_TICKS - 1) {
        step(w);
        held &= p->current[OSRS_SKILL_ATTACK] == drained;
    }
    CHECK("the brew drain stays through the hold (wiki Divine super combat potion: only natural drain is disabled)", held);
    world_destroy(w);
}

/** Agent 0 beside an Edgeville Dungeon hill giant whose first swing comes at tick 4, after a prayer clicked on tick 0 or 1 is up. */
static World* giant_world(uint32_t* g) {
    World* w = world_create(S, 79, 1);
    *g = spawn_named("Hill Giant", 3110, 9840, 0);
    levels(w, 0, 30, 30, 30, 60);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    place_beside(w, 0, *g);
    w->combat.npc[*g].action_clock = 4;
    return w;
}

/* Sources: wiki Prayer (levels and drain effects, drain counter against 60 + 2 x prayer bonus, no drain on the tick a prayer comes
   on, conflicting prayers, Chivalry and up locked behind content the world lacks), wiki Protection prayers (100% of typed NPC
   damage), wiki Redemption (below 10% hitpoints: heal a quarter of base Prayer, prayer points drained). */
static void test_prayers(void) {
    printf("prayers\n");
    World* w = world_create(S, 73, 1);
    WorldAgent* a = &w->agents[0];
    WorldPlayer* p = &a->p;
    levels(w, 0, 40, 40, 40, 50);
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 43);
    world_agent_place(w, 0, 3222, 3218, 0);
    step(w);
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE);
    step(w);
    CHECK("Protect from Melee on", a->c.prayers == OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE) && p->prayer == PRAYER_PROTECT_MELEE);
    for (int t = 0; t < 5; t++) step(w);
    ASSERT_INT_EQ("drain 12 per tick: no point lost in the first 5 ticks after the activation tick", p->current[OSRS_SKILL_PRAYER], 43);
    step(w);
    ASSERT_INT_EQ("first point lost on the 6th (counter 72 > 60)", p->current[OSRS_SKILL_PRAYER], 42);
    for (int t = 0; t < 54; t++) step(w);
    ASSERT_INT_EQ("11 points in 60 ticks", p->current[OSRS_SKILL_PRAYER], 32);
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE);
    step(w);
    CHECK("a second click turns it off", a->c.prayers == 0 && p->prayer == PRAYER_NONE);

    int seq[][2] = {{OSRS_PRAYER_PROTECT_ITEM, 0}, {OSRS_PRAYER_ROCK_SKIN, 0}, {OSRS_PRAYER_STEEL_SKIN, 0}, {OSRS_PRAYER_BURST_OF_STRENGTH, 0},
                    {OSRS_PRAYER_CLARITY_OF_THOUGHT, 0}, {OSRS_PRAYER_SHARP_EYE, 0}};
    for (int k = 0; k < 6; k++) {
        side_click(0, WORLD_BUTTON_PRAYER + seq[k][0]);
        step(w);
    }
    CHECK("Steel Skin replaced Rock Skin, Sharp Eye turned off Burst and Clarity, Protect Item untouched",
          a->c.prayers == (OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_ITEM) | OSRS_PRAYER_BIT(OSRS_PRAYER_STEEL_SKIN) | OSRS_PRAYER_BIT(OSRS_PRAYER_SHARP_EYE)));
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 99);
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_PIETY);
    step(w);
    CHECK("Piety stays locked without the Knight Waves", !(a->c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PIETY)));
    world_prayers_set(a, 0);
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 9);
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_ROCK_SKIN);
    step(w);
    CHECK("Rock Skin needs Prayer 10", a->c.prayers == 0);

    world_skill_set_level(p, OSRS_SKILL_PRAYER, 43);
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_CLARITY_OF_THOUGHT);
    step(w);
    WorldWorn worn = world_worn(a);
    WorldRoll on = world_player_melee(a, &worn, world_style(a));
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_CLARITY_OF_THOUGHT);
    step(w);
    WorldRoll off = world_player_melee(a, &worn, world_style(a));
    ASSERT_INT_EQ("Clarity: effective attack floor(40 x 1.05) + 3 + 8 against 40 + 3 + 8", on.att_roll * (40 + 3 + 8), off.att_roll * (42 + 3 + 8));
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_THICK_SKIN);
    step(w);
    p->current[OSRS_SKILL_PRAYER] = 1;
    for (int t = 0; t < 70 && a->c.prayers; t++) step(w);
    CHECK("prayers go off when the points run out", a->c.prayers == 0 && p->current[OSRS_SKILL_PRAYER] == 0 && p->prayer == PRAYER_NONE);
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_THICK_SKIN);
    step(w);
    CHECK("no prayer comes on without points", a->c.prayers == 0);
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 49);
    world_prayers_set(a, OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION));
    step(w);
    p->current[OSRS_SKILL_HITPOINTS] = 7;
    a->c.q->in[a->c.in_n++] = (WorldHitIn){w->tick + 1, 0, 3, ATTACK_STYLE_MELEE, 0};
    step(w);
    CHECK("Redemption: a hit to 4 of 50 heals 49 / 4 = 12, drains prayer, turns off",
          p->current[OSRS_SKILL_HITPOINTS] == 16 && p->current[OSRS_SKILL_PRAYER] == 0 && a->c.prayers == 0);
    world_destroy(w);

    uint32_t g;
    w = giant_world(&g);
    a = &w->agents[0];
    p = &a->p;
    side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE);
    step(w);
    int attacks = 0;
    for (int t = 0; t < 60; t++) {
        uint32_t clock = w->combat.npc[g].action_clock;
        step(w);
        attacks += w->combat.npc[g].action_clock != clock;
        p->current[OSRS_SKILL_PRAYER] = 99;
    }
    CHECK("the giant attacked under Protect from Melee", attacks >= 5);
    ASSERT_INT_EQ("Protect from Melee blocks all of its melee damage", p->current[OSRS_SKILL_HITPOINTS], 60);
    world_destroy(w);

    uint32_t roll = 0;
    int hit = 0;
    w = giant_world(&g);
    for (int t = 0; t < 200 && !hit; t++) {
        uint32_t clock = w->combat.npc[g].action_clock;
        int hp = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
        step(w);
        if (w->combat.npc[g].action_clock == clock) continue;
        roll = w->tick;
        step(w);
        step(w);
        hit = hp - w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    }
    world_destroy(w);
    CHECK("the giant landed a hit", hit > 0);
    for (int early = 0; early < 2; early++) {
        w = giant_world(&g);
        while (w->tick + 1 + (uint32_t)early < roll) step(w);
        side_click(0, WORLD_BUTTON_PRAYER + OSRS_PRAYER_PROTECT_FROM_MELEE);
        int hp = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
        while (w->tick < roll + 2) step(w);
        if (early) ASSERT_INT_EQ("Protect from Melee clicked the tick before the roll blocks it", w->agents[0].p.current[OSRS_SKILL_HITPOINTS], hp);
        else ASSERT_INT_EQ("Protect from Melee clicked on the roll tick does not (wiki Prayer: prayers active at the start of the tick)",
                           hp - w->agents[0].p.current[OSRS_SKILL_HITPOINTS], hit);
        world_destroy(w);
    }
}

/* Sources: rsmod StyleEnums / TypeEnums (unarmed punch accurate, kick aggressive, block defensive, all crush; slash sword chop,
   slash, lunge (controlled stab), block) and CombatTabScript (stance saved per weapon category, first stance when the saved one
   has no button, a stance picked while delayed lands after the delay, auto retaliate toggles); wiki Combat Options (aggressive
   trains Strength). Stat clocks: wiki Hitpoints (1 per minute, Rapid Heal twice as fast), wiki Temporary skill boost (1 per
   minute, Preserve 50% longer). */
static void test_side_options(void) {
    printf("combat options and stat clocks\n");
    World* w = world_create(S, 83, 1);
    WorldAgent* a = &w->agents[0];
    WorldPlayer* p = &a->p;
    uint32_t cow = spawn_named("Cow", 3258, 3275, 0);
    levels(w, 0, 30, 30, 30, 30);
    place_beside(w, 0, cow);
    CHECK("unarmed has no third stance", world_stance_legal(a, 1) && !world_stance_legal(a, 2) && world_stance_legal(a, 3));
    side_click(0, WORLD_BUTTON_STANCE + 1);
    step(w);
    CHECK("kick: aggressive crush", world_style(a).stance == FIGHT_STYLE_AGGRESSIVE && world_style(a).type == MELEE_STYLE_CRUSH);
    uint32_t att = p->xp_tenths[OSRS_SKILL_ATTACK], str = p->xp_tenths[OSRS_SKILL_STRENGTH];
    IN[0] = click_npc(w, cow);
    FightLog log;
    fight(w, 0, cow, 400, &log);
    CHECK("aggressive xp goes to Strength", p->xp_tenths[OSRS_SKILL_ATTACK] == att && p->xp_tenths[OSRS_SKILL_STRENGTH] > str);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("rune_scimitar"), a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    CHECK("a scimitar starts on its own saved stance (chop)", world_stance_slot(a) == 0 && world_style(a).type == MELEE_STYLE_SLASH);
    side_click(0, WORLD_BUTTON_STANCE + 2);
    step(w);
    CHECK("lunge: controlled stab", world_style(a).stance == FIGHT_STYLE_CONTROLLED && world_style(a).type == MELEE_STYLE_STAB);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 0;
    CHECK("unarmed again: kick is back", world_stance_slot(a) == 1);
    side_click(0, WORLD_BUTTON_RETALIATE);
    step(w);
    CHECK("auto retaliate toggles off", a->c.auto_retaliate == 0);
    w_delay(w, 0, 2, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
    side_click(0, WORLD_BUTTON_STANCE + 3);
    step(w);
    CHECK("a stance picked while delayed waits", world_stance_slot(a) == 1 && a->c.stance_pending == 4);
    for (int t = 0; t < 3; t++) step(w);
    CHECK("and lands when the delay ends", world_stance_slot(a) == 3 && !a->c.stance_pending);

    p->current[OSRS_SKILL_HITPOINTS] = 10;
    p->current[OSRS_SKILL_ATTACK] = 35;
    a->c.clocks = (EncounterStatClocks){0, 0, 0};
    for (int t = 0; t < 99; t++) step(w);
    CHECK("nothing moves for 99 ticks", p->current[OSRS_SKILL_HITPOINTS] == 10 && p->current[OSRS_SKILL_ATTACK] == 35);
    step(w);
    CHECK("1 hitpoint and 1 boost level on the 100th", p->current[OSRS_SKILL_HITPOINTS] == 11 && p->current[OSRS_SKILL_ATTACK] == 34);
    world_skill_set_level(p, OSRS_SKILL_PRAYER, 55);
    world_prayers_set(a, OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_HEAL) | OSRS_PRAYER_BIT(OSRS_PRAYER_PRESERVE));
    a->c.clocks = (EncounterStatClocks){0, 0, 0};
    for (int t = 0; t < 50; t++) {
        step(w);
        p->current[OSRS_SKILL_PRAYER] = 55;
    }
    ASSERT_INT_EQ("Rapid Heal: 1 hitpoint per 50 ticks", p->current[OSRS_SKILL_HITPOINTS], 12);
    for (int t = 0; t < 99; t++) {
        step(w);
        p->current[OSRS_SKILL_PRAYER] = 55;
    }
    ASSERT_INT_EQ("Preserve: the boost holds for 149 ticks", p->current[OSRS_SKILL_ATTACK], 34);
    step(w);
    ASSERT_INT_EQ("and falls on the 150th", p->current[OSRS_SKILL_ATTACK], 33);
    world_destroy(w);
}

static void wield(WorldAgent* a, const char* name) {
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named(name), a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
}

static int out_at(const WorldAgent* a, uint32_t tick) {
    int n = 0;
    for (int h = 0; h < a->c.out_n; h++) n += a->c.q->out[h].tick == tick;
    return n;
}

/* Sources: wiki Special attacks (energy is the player's, 10% per 30 seconds = 50 ticks, twice as fast with Lightbearer, switching
   weapons turns the bar off), wiki Dragon dagger (Puncture: 25%, two hits), wiki Dragon claws (50%, hits 3 and 4 a tick after 1 and
   2, also own recordings in osrs_pvp_combat.h), wiki Granite maul (Quick Smash: 60%, fires at once, gives no attack cooldown), wiki
   Dragon warhammer (Smash: 50%, a landed hit lowers Defence by 30%), LostCity NpcType regenrate (drained stats back 1 per 100
   ticks), wiki Voidwaker (Disrupt: always hits, 50-150% of the max hit, magic damage). Rolls are the shared osrs_resolve_spec. */
static void test_specials(void) {
    printf("special attacks\n");
    World* w = world_create(S, 89, 2);
    WorldAgent* a = &w->agents[0];
    WorldPlayer* p = &a->p;
    world_agent_place(w, 0, 3221, 3219, 0);
    ASSERT_INT_EQ("a new account starts with a full bar", p->special_energy, 100);
    p->special_energy = 50;
    p->item_effect_state.special_regen_ticks = 0;
    for (int t = 0; t < 49; t++) step(w);
    ASSERT_INT_EQ("nothing for 49 ticks", p->special_energy, 50);
    step(w);
    ASSERT_INT_EQ("10% on the 50th", p->special_energy, 60);
    a->worn.obj[OSRS_WEARPOS_RING] = obj_named("lightbearer"), a->worn.count[OSRS_WEARPOS_RING] = 1;
    for (int t = 0; t < 25; t++) step(w);
    ASSERT_INT_EQ("Lightbearer: 10% per 25 ticks", p->special_energy, 70);
    a->worn.obj[OSRS_WEARPOS_RING] = OSRS_OBJ_NONE, a->worn.count[OSRS_WEARPOS_RING] = 0;

    uint32_t cow = spawn_named("Cow", 3258, 3275, 0);
    levels(w, 0, 99, 99, 99, 99);
    a->c.auto_retaliate = 0;
    place_beside(w, 0, cow);
    w->combat.npc[cow].hp = 1000;
    CHECK("unarmed: the bar does nothing", !world_spec_clickable(a));
    wield(a, "dragon_dagger");
    p->special_energy = 20;
    CHECK("20% cannot turn on a 25% special", !world_spec_clickable(a));
    p->special_energy = 100;
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("a plain dragon dagger turns the bar on", world_spec_on(a) && world_spec_armed(a) == ITEM_DRAGON_DAGGER);
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("a second click turns it off", !world_spec_on(a));
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    wield(a, "bronze_sword");
    CHECK("switching weapons turns it off", !world_spec_on(a));
    wield(a, "dragon_dagger");
    world_unequip(w, 0, OSRS_WEARPOS_RIGHT_HAND);
    CHECK("removing it turns the bar off for good", a->c.spec_obj == OSRS_OBJ_NONE);
    wield(a, "dragon_dagger");
    osrs_obj_inv_clear(&a->inv);
    CHECK("so it stays off when the weapon comes back", !world_spec_on(a));
    IN[0] = click_npc(w, cow);
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    ASSERT_INT_EQ("Puncture costs 25%", p->special_energy, 75);
    CHECK("the bar turns off once it fires", !world_spec_on(a));
    ASSERT_INT_EQ("two hits land next tick", out_at(a, w->tick + 1), 2);
    ASSERT_INT_EQ("on the dagger's attack clock", (int)(a->action_delay - w->tick), osrs_obj_equip(obj_named("dragon_dagger"))->attack_speed);
    a->ix.kind = WORLD_TARGET_NONE;
    for (int t = 0; t < 10; t++) step(w);
    w->combat.npc[cow].hp = 1000;

    wield(a, "dragon_claws");
    p->special_energy = 100;
    IN[0] = click_npc(w, cow);
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Slice and Dice: 50%, hits 1 and 2 next tick, 3 and 4 the tick after",
          p->special_energy == 50 && out_at(a, w->tick + 1) == 2 && out_at(a, w->tick + 2) == 2);
    a->ix.kind = WORLD_TARGET_NONE;
    for (int t = 0; t < 10; t++) step(w);
    w->combat.npc[cow].hp = 1000;

    wield(a, "granite_maul");
    p->special_energy = 100;
    IN[0] = click_npc(w, cow);
    step(w);
    uint32_t clock = a->action_delay;
    CHECK("a normal swing starts the 7-tick clock", clock == w->tick + 7);
    step(w);
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Quick Smash fires during the clock and adds none", p->special_energy == 40 && a->action_delay == clock && out_at(a, w->tick + 1) == 1);
    a->ix.kind = WORLD_TARGET_NONE;
    world_destroy(w);

    w = world_create(S, 97, 1);
    a = &w->agents[0];
    p = &a->p;
    uint32_t g = spawn_named("Hill Giant", 3110, 9840, 0);
    WorldNpcCombat* c = &w->combat.npc[g];
    int def = OSRS_NPC_COMBAT[c->def].def_level, max_hp = OSRS_NPC_DEFS[c->def].hp;
    levels(w, 0, 99, 99, 99, 99);
    a->c.auto_retaliate = 0;
    wield(a, "dragon_warhammer");
    place_beside(w, 0, g);
    for (int k = 0; k < 40 && !c->def_drain; k++) {
        p->special_energy = 100;
        p->current[OSRS_SKILL_HITPOINTS] = 99;
        a->action_delay = 0;
        c->hp = 1000;
        IN[0] = click_npc(w, g);
        side_click(0, WORLD_BUTTON_SPECIAL);
        step(w);
    }
    ASSERT_INT_EQ("Smash lowers the giant's Defence by 30%", c->def_drain, def * 30 / 100);
    a->ix.kind = WORLD_TARGET_NONE;
    world_agent_place(w, 0, 3221, 3219, 0);
    for (int t = 0; t < 20; t++) step(w);
    c->hp = (uint16_t)max_hp;
    c->hp_tick = w->tick;
    for (int t = 0; t < 99; t++) step(w);
    world_npc_hp(w, g);
    ASSERT_INT_EQ("drained Defence holds for 99 ticks", c->def_drain, def * 30 / 100);
    step(w);
    world_npc_hp(w, g);
    ASSERT_INT_EQ("and comes back 1 level on the 100th", c->def_drain, def * 30 / 100 - 1);
    world_destroy(w);

    w = world_create(S, 101, 2);
    uint32_t x = 0, y = 0;
    CHECK("single-way wilderness tile pair found", find_wild_pair(w, &x, &y, 10, 0));
    a = &w->agents[0];
    WorldAgent* b = &w->agents[1];
    levels(w, 0, 80, 80, 80, 80);
    levels(w, 1, 80, 80, 80, 80);
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x + 1, y, 0);
    b->c.auto_retaliate = 0;
    wield(a, "voidwaker");
    WorldWorn worn = world_worn(a);
    int max = world_spec_setup(a, &worn, world_style(a), ITEM_VOIDWAKER).roll.max_hit;
    IN[0] = click_player(1);
    side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    step(w);
    int lost = 80 - b->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("Disrupt on a player: one certain hit of 50-150% of the max hit", lost >= max / 2 && lost <= max * 3 / 2 && a->p.special_energy == 50);
    world_destroy(w);
}

/* Ranged (OpenRune RangedAmmunition and PvNCombat.attackRanged; wiki Ammunition, Ava's device, Hit delay, Ranged): ammo fits by category,
   levelrequire and kind (dragon arrows on any arrow bow at level; wiki Karil's crossbow: bolt racks only; wiki Brutal arrows: ogre bows up to
   mithril, the comp ogre bow all); one shot's keep/drop/break split over 4000 ticks without a device, with
   the accumulator and with it under a metal body; a thrown weapon takes no ranged bonus from the quiver; an NPC projectile's flight ticks
   equal the wiki formula of its kind for every world projanim at distances 1..10; a shortbow on a cow from 4 tiles: a shot every 4 ticks,
   3 on rapid, each hit landing the bow delay + 1 after its roll, arrows leaving the quiver one per shot. */
static void test_ranged(void) {
    printf("ranged\n");
    World* w = world_create(S, 13, 1);
    WorldAgent* a = &w->agents[0];
    uint16_t shortbow = obj_named("shortbow"), bronze = obj_named("bronze_arrow"), rune = obj_named("rune_arrow"), dragon = obj_named("dragon_arrow"),
             yew = obj_named("yew_shortbow"), xbow = obj_named("xbows_crossbow_bronze"), bolt = obj_named("bolt"), dart = obj_named("bronze_dart"),
             tbow = obj_named("twisted_bow"), device = obj_named("anma_50_reward"), plate = obj_named("iron_platebody"),
             karil = obj_named("barrows_karil_weapon"), rack = obj_named("barrows_karil_ammo"), ogre = obj_named("ogre_bow"),
             comp_ogre = obj_named("zogre_bow"), mithril_brutal = obj_named("zogre_brutal_mithril"), adamant_brutal = obj_named("zogre_brutal_adamant"),
             rune_brutal = obj_named("zogre_brutal_rune");
    const struct {
        uint16_t weapon, ammo;
        uint8_t msg;
    } fits[] = {
        {shortbow, bronze, WORLD_MSG_NONE}, {shortbow, rune, WORLD_MSG_LEVEL_TOO_LOW}, {yew, rune, WORLD_MSG_NONE}, {shortbow, bolt, WORLD_MSG_TOOL_REQUIRED},
        {xbow, bolt, WORLD_MSG_NONE},       {xbow, bronze, WORLD_MSG_TOOL_REQUIRED},  {tbow, dragon, WORLD_MSG_NONE}, {yew, dragon, WORLD_MSG_LEVEL_TOO_LOW},
        {shortbow, OSRS_OBJ_NONE, WORLD_MSG_TOOL_REQUIRED}, {karil, rack, WORLD_MSG_NONE}, {karil, bolt, WORLD_MSG_TOOL_REQUIRED},
        {xbow, rack, WORLD_MSG_TOOL_REQUIRED},  {ogre, mithril_brutal, WORLD_MSG_NONE}, {ogre, adamant_brutal, WORLD_MSG_LEVEL_TOO_LOW},
        {comp_ogre, rune_brutal, WORLD_MSG_NONE}, {shortbow, mithril_brutal, WORLD_MSG_TOOL_REQUIRED},
    };
    int fit_ok = 1;
    for (size_t k = 0; k < sizeof(fits) / sizeof(fits[0]); k++) {
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = fits[k].weapon, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
        a->worn.obj[OSRS_WEARPOS_QUIVER] = fits[k].ammo, a->worn.count[OSRS_WEARPOS_QUIVER] = fits[k].ammo == OSRS_OBJ_NONE ? 0 : 10;
        a->message = WORLD_MSG_NONE;
        uint16_t got = world_ranged_ammo(w, 0, world_ranged_weapon(a));
        fit_ok &= got == (fits[k].msg == WORLD_MSG_NONE ? fits[k].ammo : OSRS_OBJ_NONE) && a->message == fits[k].msg;
    }
    CHECK("ammo fits by category, levelrequire and weapon kind", fit_ok);

    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = shortbow, a->worn.obj[OSRS_WEARPOS_QUIVER] = bronze;
    const uint16_t capes[3] = {OSRS_OBJ_NONE, device, device}, bodies[3] = {OSRS_OBJ_NONE, OSRS_OBJ_NONE, plate};
    const int want[3][3] = {{0, 80, 20}, {72, 8, 20}, {0, 80, 20}};
    for (int c = 0; c < 3; c++) {
        int n[3] = {0};
        a->worn.obj[OSRS_WEARPOS_BACK] = capes[c], a->worn.obj[OSRS_WEARPOS_TORSO] = bodies[c];
        for (int t = 0; t < 4000; t++) {
            w->tick = 100000 + (uint32_t)t;
            a->worn.count[OSRS_WEARPOS_QUIVER] = 10;
            uint16_t drop = world_ranged_spend(w, 0, world_ranged_weapon(a));
            n[a->worn.count[OSRS_WEARPOS_QUIVER] == 10 ? 0 : drop == bronze ? 1 : 2]++;
        }
        char label[128];
        snprintf(label, sizeof(label), "ammo kept/dropped/broken %d/%d/%d per 4000 (wiki %d/%d/%d %%)", n[0], n[1], n[2], want[c][0], want[c][1], want[c][2]);
        CHECK(label, abs(n[0] - 40 * want[c][0]) < 120 && abs(n[1] - 40 * want[c][1]) < 120 && abs(n[2] - 40 * want[c][2]) < 120);
    }
    a->worn.obj[OSRS_WEARPOS_BACK] = a->worn.obj[OSRS_WEARPOS_TORSO] = OSRS_OBJ_NONE;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = dart;
    WorldWorn thrown = world_worn(a);
    a->worn.obj[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_NONE;
    WorldWorn alone = world_worn(a);
    CHECK("a thrown weapon takes no ranged attack or strength from the quiver",
          thrown.b[OSRS_OBJ_BONUS_RANGED_STRENGTH] == alone.b[OSRS_OBJ_BONUS_RANGED_STRENGTH] &&
              thrown.b[OSRS_OBJ_BONUS_ATTACK_RANGED] == alone.b[OSRS_OBJ_BONUS_ATTACK_RANGED]);

    int law = 1;
    for (int k = 0; k < OSRS_NPC_ATTACK_GFX_COUNT; k++) {
        const OsrsProjAnim* p = &OSRS_NPC_ATTACK_GFX[k].proj;
        int magic = world_npc_style(OSRS_NPC_DEFS[osrs_npc_def_index(OSRS_NPC_ATTACK_GFX[k].npc)].styles) == ATTACK_STYLE_MAGIC;
        EncounterProjectileDelayKind kind = magic ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : p->delay == 32 ? ENCOUNTER_PROJECTILE_DELAY_THROWN : ENCOUNTER_PROJECTILE_DELAY_RANGED;
        for (int d = 1; d <= 10; d++)
            if (world_projanim_ticks(p, d) != encounter_projectile_base_hit_delay(d, 0, kind)) {
                printf("  npc %u (%s) flight %d+%d+%d*%d: %d ticks, wiki %d\n", OSRS_NPC_ATTACK_GFX[k].npc, magic ? "magic" : "ranged", p->delay, p->length,
                       p->step, d, world_projanim_ticks(p, d), encounter_projectile_base_hit_delay(d, 0, kind));
                law = 0;
            }
    }
    CHECK("npc projectile flight ticks equal the wiki hit delay of their kind (distances 1..10)", law);
    world_destroy(w);

    w = world_create(S, 17, 1);
    a = &w->agents[0];
    uint32_t cow = spawn_named("Cow", 3258, 3275, 0);
    for (int t = 0; t < 2; t++) step(w);
    const WorldNpc* n = &w->npcs[cow];
    int placed = 0;
    for (int dx = -4; dx <= 4 && !placed; dx++)
        for (int dy = -4; dy <= 4 && !placed; dy++) {
            uint32_t x = (uint32_t)(n->x + dx), y = (uint32_t)(n->y + dy);
            if (world_cheb(dx, dy, 0, 0) != 4 || !open_tile(w, x, y, 0) || !world_line_of_sight(w, 0, (int)x, (int)y, n->x, n->y, n->size, n->size)) continue;
            world_agent_place(w, 0, x, y, 0);
            placed = 1;
        }
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = shortbow, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = bronze, a->worn.count[OSRS_WEARPOS_QUIVER] = 100;
    a->c.auto_retaliate = 0;
    levels(w, 0, 1, 1, 1, 40);
    world_skill_set_level(&a->p, OSRS_SKILL_RANGED, 20);
    uint32_t rolls[8], gaps_ok = 1, land_ok = 1, spent_ok = 1;
    int shots = 0;
    for (int rapid = 0; rapid < 2; rapid++) {
        world_set_stance(a, rapid);
        IN[0] = click_npc(w, cow);
        shots = 0;
        for (int t = 0; t < 30 && shots < 3 && w->npcs[cow].mode != WORLD_NPC_DEAD; t++) {
            uint32_t q = a->worn.count[OSRS_WEARPOS_QUIVER];
            step(w);
            for (int e = 0; e < w->combat_event_n; e++) {
                const WorldCombatEvent* ev = &w->combat_events[e];
                if (ev->kind != WORLD_EVENT_ATTACK || ev->src != 0 || ev->swing != WORLD_SWING_RANGED) continue;
                int d = encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size);
                land_ok &= ev->delay == (uint32_t)encounter_ranged_hit_delay(d, 1) && ev->arg == bronze;
                spent_ok &= a->worn.count[OSRS_WEARPOS_QUIVER] == q - 1;
                rolls[shots++] = w->tick;
            }
        }
        for (int k = 1; k < shots; k++) gaps_ok &= rolls[k] - rolls[k - 1] == (uint32_t)(4 - rapid);
        printf("  %s: %d shots from %d tiles at ticks", rapid ? "rapid" : "accurate", shots, encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size));
        for (int k = 0; k < shots; k++) printf(" %u", rolls[k]);
        printf("\n");
        a->ix.kind = WORLD_TARGET_NONE;
        for (int t = 0; t < 5; t++) step(w);
    }
    CHECK("placed 4 tiles from a cow with sight of it", placed);
    CHECK("shortbow: a shot every 4 ticks accurate, 3 on rapid", gaps_ok && shots >= 2);
    CHECK("each hit lands the bow delay + 1 after its roll (wiki Hit delay)", land_ok);
    CHECK("each shot spends one arrow from the quiver", spent_ok);
    world_destroy(w);
}

/** Spawn i is an attackable size-1 NPC on plane 0 in multi-way combat. */
static int multi_spawn(uint32_t i) {
    const OsrsWorldNpcSpawn* sp = &S->npc_spawns[i];
    if (osrs_world_tile_plane(sp->tile) || !osrs_npc_has_def(sp->npc)) return 0;
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[osrs_npc_def_index(sp->npc)];
    return d->attack_op && d->size == 1 && (osrs_world_area(S, osrs_world_tile_x(sp->tile), osrs_world_tile_y(sp->tile), 0) & OSRS_WORLD_AREA_MULTI);
}

/** Agent 0 with weapon and count of ammo beside a fresh 1000-hitpoint cow, a full bar and 99 Ranged and Hitpoints; returns the cow. */
static uint32_t ranged_setup(World* w, uint32_t cow, const char* weapon, const char* ammo, uint32_t count) {
    WorldAgent* a = &w->agents[0];
    wield(a, weapon);
    a->worn.obj[OSRS_WEARPOS_QUIVER] = ammo ? obj_named(ammo) : OSRS_OBJ_NONE, a->worn.count[OSRS_WEARPOS_QUIVER] = ammo ? count : 0;
    a->p.special_energy = 100;
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    a->action_delay = 0;
    a->ix.kind = WORLD_TARGET_NONE;
    a->c.out_n = 0;
    a->c.spec_obj = OSRS_OBJ_NONE;
    w->combat.npc[cow].hp = 1000;
    return cow;
}

/** Fires one attack on cow, the special bar on when spec. */
static void ranged_fire(World* w, uint32_t cow, int spec) {
    IN[0] = click_npc(w, cow);
    if (spec) side_click(0, WORLD_BUTTON_SPECIAL);
    step(w);
    w->agents[0].ix.kind = WORLD_TARGET_NONE;
}

/* Sources: wiki Magic shortbow (Snapshot: two arrows), Magic shortbow (i) (50%), Dark bow (two arrows with independent accuracy, one when
   one is left; the special 55%, needs more than one arrow, dragon arrows 8-48 per arrow), Hit delay (the dark bow's second arrow), Heavy
   ballista and Light ballista (Power Shot, 65%), Zaryte crossbow (Evoke 75%: the bolt effect is certain once it lands), Ruby bolts (e)
   (Blood Forfeit: 22% of the target's hitpoints up to 110 from a Zaryte crossbow, 10% of the attacker's own), Twisted bow, Chinchompa
   (fuse accuracy by distance; in multi-way combat a 3x3 area, one accuracy roll for all, one chinchompa spent, none dropped). Rolls are
   the shared osrs_resolve_spec_kind, osrs_resolve_bolt_proc_all, integer Twisted bow percentages and osrs_aoe_resolve. */
static void test_ranged_shared(void) {
    printf("ranged specials, bolt effects, twisted bow, chinchompas\n");
    World* w = world_create(S, 23, 1);
    WorldAgent* a = &w->agents[0];
    WorldPlayer* p = &a->p;
    uint32_t cow = spawn_named("Cow", 3258, 3275, 0);
    for (int t = 0; t < 2; t++) step(w);
    world_skill_set_level(p, OSRS_SKILL_RANGED, 99);
    levels(w, 0, 99, 99, 99, 99);
    a->c.auto_retaliate = 0;
    place_beside(w, 0, cow);
    const WorldNpc* n = &w->npcs[cow];
    int dist = encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size);

    int sorted = 1, own = 1;
    for (int k = 0; k < WORLD_ITEM_COUNT; k++) {
        sorted &= !k || WORLD_ITEMS[k - 1].obj < WORLD_ITEMS[k].obj;
        own &= world_item(osrs_item_index_obj(WORLD_ITEMS[k].item)) == WORLD_ITEMS[k].item;
    }
    CHECK("the obj to shared row table is sorted and holds every row's own cache id", sorted && own);

    ranged_setup(w, cow, "magic_shortbow_i", "rune_arrow", 100);
    CHECK("Snapshot is the magic shortbow (i)'s", world_spec_clickable(a) && world_spec_item(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]) == ITEM_MAGIC_SHORTBOW_I);
    ranged_fire(w, cow, 1);
    CHECK("Snapshot: 50%, two hits, two arrows", p->special_energy == 50 && a->c.out_n == 2 && a->worn.count[OSRS_WEARPOS_QUIVER] == 98);

    ranged_setup(w, cow, "darkbow", "dragon_arrow", 100);
    ranged_fire(w, cow, 0);
    uint32_t first = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 1, ENCOUNTER_PROJECTILE_DELAY_RANGED);
    uint32_t second = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 1, ENCOUNTER_PROJECTILE_DELAY_DARK_BOW_SECOND);
    CHECK("dark bow: two arrows, two hits, the second on its own delay",
          a->worn.count[OSRS_WEARPOS_QUIVER] == 98 && a->c.out_n == 2 && a->c.q->out[0].tick == first && a->c.q->out[1].tick == second);
    ranged_setup(w, cow, "darkbow", "dragon_arrow", 1);
    ranged_fire(w, cow, 0);
    CHECK("dark bow with one arrow left fires one", a->c.out_n == 1 && a->worn.obj[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_NONE);
    ranged_setup(w, cow, "darkbow", "dragon_arrow", 1);
    a->message = WORLD_MSG_NONE;
    ranged_fire(w, cow, 1);
    CHECK("Descent of Dragons with one arrow: refused, nothing spent", a->message == WORLD_MSG_TOOL_REQUIRED && a->c.out_n == 0 && p->special_energy == 100 &&
          a->worn.count[OSRS_WEARPOS_QUIVER] == 1);
    int dragons = 1, darkness = 1;
    for (int k = 0; k < 40; k++) {
        ranged_setup(w, cow, "darkbow", k & 1 ? "rune_arrow" : "dragon_arrow", 100);
        ranged_fire(w, cow, 1);
        for (int h = 0; h < a->c.out_n; h++) {
            int d = a->c.q->out[h].damage;
            if (k & 1) darkness &= d >= 5 && d <= 48;
            else dragons &= d >= 8 && d <= 48;
        }
        if (p->special_energy != 45 || a->c.out_n != 2) printf("  dark bow special %d: energy %d, hits %d\n", k, p->special_energy, a->c.out_n);
        dragons &= p->special_energy == 45 && a->c.out_n == 2;
    }
    CHECK("Descent of Dragons 8-48 per arrow, Descent of Darkness 5-48, 55%", dragons && darkness);

    ranged_setup(w, cow, "light_ballista", "dragon_javelin", 10);
    CHECK("the light ballista's Power Shot is the heavy ballista's", world_spec_item(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]) == ITEM_HEAVY_BALLISTA);
    ranged_fire(w, cow, 1);
    CHECK("Power Shot: 65%, one javelin", p->special_energy == 35 && a->c.out_n == 1 && a->worn.count[OSRS_WEARPOS_QUIVER] == 9);

    uint16_t crystal = obj_named("crystal_bow");
    ranged_setup(w, cow, "crystal_bow", NULL, 0);
    ranged_fire(w, cow, 0);
    CHECK("crystal bow (wiki: speed 5, range 10): fires its own arrow from an empty quiver at the bow delay, the hit drops nothing",
          osrs_obj_equip(crystal)->attack_speed == 5 && world_ranged_row(crystal)->range == 10 && a->c.out_n == 1 && a->c.q->out[0].drop == OSRS_OBJ_NONE &&
              a->c.q->out[0].tick == w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 1, ENCOUNTER_PROJECTILE_DELAY_RANGED) && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == crystal && a->worn.obj[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_NONE);
    ranged_setup(w, cow, "bow_of_faerdhinen_infinite", "rune_arrow", 10);
    WorldWorn quivered = world_worn(a);
    a->worn.obj[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_NONE;
    WorldWorn bare = world_worn(a);
    a->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("rune_arrow");
    ranged_fire(w, cow, 0);
    CHECK("bow of Faerdhinen (c) with rune arrows worn: none spent, the quiver adds no ranged bonus",
          a->c.out_n == 1 && a->c.q->out[0].drop == OSRS_OBJ_NONE && a->worn.count[OSRS_WEARPOS_QUIVER] == 10 &&
              quivered.b[OSRS_OBJ_BONUS_RANGED_STRENGTH] == bare.b[OSRS_OBJ_BONUS_RANGED_STRENGTH] &&
              quivered.b[OSRS_OBJ_BONUS_ATTACK_RANGED] == bare.b[OSRS_OBJ_BONUS_ATTACK_RANGED]);
    ranged_setup(w, cow, "barrows_karil_weapon", "barrows_karil_ammo", 10);
    ranged_fire(w, cow, 0);
    CHECK("Karil's crossbow fires a bolt rack", a->c.out_n == 1 && a->worn.count[OSRS_WEARPOS_QUIVER] == 9);
    ranged_setup(w, cow, "venator_bow", "rune_arrow", 10);
    a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 10;
    ranged_fire(w, cow, 0);
    CHECK("a charged venator bow fires through its ranged row: one arrow, one charge",
          world_ranged_weapon(a) == world_ranged_row(obj_named("venator_bow")) && a->c.out_n >= 1 &&
              a->worn.count[OSRS_WEARPOS_QUIVER] == 9 && a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] == 9);

    int evoke = 1, landed = 0;
    for (int k = 0; k < 40; k++) {
        ranged_setup(w, cow, "zaryte_xbow", "xbows_crossbow_bolts_adamantite_tipped_ruby_enchanted", 10);
        ranged_fire(w, cow, 1);
        int d = a->c.q->out[0].damage;
        landed += d == 110;
        evoke &= p->special_energy == 25 && a->c.out_n == 1 && (d == 110 ? p->current[OSRS_SKILL_HITPOINTS] == 99 - 9 : d == 0 && p->current[OSRS_SKILL_HITPOINTS] == 99);
    }
    CHECK("Evoke with ruby bolts (e): 75%, a landed shot hits 22% of 1000 capped at 110 for 10% of the agent's hitpoints, a miss nothing", evoke && landed);

    int ruby = 0, normal = 0;
    for (int k = 0; k < 256 && !(ruby && normal); k++) {
        ranged_setup(w, cow, "zaryte_xbow", "xbows_crossbow_bolts_adamantite_tipped_ruby_enchanted", 10);
        ranged_fire(w, cow, 0);
        if (a->c.out_n != 1) break;
        int d = a->c.q->out[0].damage;
        ruby |= d == 110 && p->current[OSRS_SKILL_HITPOINTS] == 90;
        normal |= d > 0 && d < 110 && p->current[OSRS_SKILL_HITPOINTS] == 99;
    }
    CHECK("without Evoke, ruby bolts (e) can still proc and only a proc costs hitpoints", ruby && normal);

    WorldRoll roll = {20000, 40, WORLD_RANGED_DEF_STANDARD};
    int bow = world_item(obj_named("twisted_bow"));
    WorldRoll high = world_ranged_effects_cap(bow, roll, 250, 0, 250);
    WorldRoll boosted = world_ranged_effects_cap(bow, roll, 100, 400, 250);
    WorldRoll chambers = world_ranged_effects_cap(bow, roll, 100, 400, 350);
    WorldRoll plain = world_ranged_effects_cap(ITEM_NONE, roll, 250, 0, 250);
    CHECK("twisted bow: Magic 250 gives 140% accuracy and 215% damage; other weapons are unchanged",
          high.att_roll == 28000 && high.max_hit == 86 && plain.att_roll == roll.att_roll && plain.max_hit == roll.max_hit);
    CHECK("twisted bow uses the higher Magic attack bonus, capped at 250 outside Chambers and 350 inside",
          boosted.att_roll == high.att_roll && boosted.max_hit == high.max_hit && chambers.att_roll == 28000 && chambers.max_hit == 99);
    CHECK("chinchompa fuse: short 100% within 3, 50% from 7; medium 100% at 4-6; long 75% at 4-6",
          world_chinchompa_fuse(roll, FIGHT_STYLE_ACCURATE, 3).att_roll == 20000 && world_chinchompa_fuse(roll, FIGHT_STYLE_ACCURATE, 7).att_roll == 10000 &&
              world_chinchompa_fuse(roll, FIGHT_STYLE_RAPID, 5).att_roll == 20000 && world_chinchompa_fuse(roll, FIGHT_STYLE_LONGRANGE, 5).att_roll == 15000);

    int same = 1, each_differs = 0;
    for (uint32_t seed = 1; seed < 400; seed++) {
        OsrsAoeTarget tg[3], te[3];
        for (int k = 0; k < 3; k++) tg[k] = te[k] = (OsrsAoeTarget){.active = 1, .x = k == 1, .y = k == 2, .size = 1, .def_roll = 20000};
        uint32_t s1 = seed * 2654435761u, s2 = s1;
        osrs_aoe_resolve(tg, 3, 20000, 30, CHINCHOMPA_MAX_HITS_NPC, OSRS_AOE_ACCURACY_PRIMARY, &s1, ENCOUNTER_SPELL_NONE, 0);
        osrs_aoe_resolve(te, 3, 20000, 30, OSRS_ANCIENT_AOE_TARGETS, OSRS_AOE_ACCURACY_EACH, &s2, ENCOUNTER_SPELL_NONE, 0);
        same &= tg[1].hit == tg[0].hit && tg[2].hit == tg[0].hit && (tg[0].hit || !(tg[1].damage | tg[2].damage));
        each_differs |= te[1].hit != te[0].hit;
    }
    printf("  aoe: primary decides all %d, each differs %d\n", same, each_differs);
    CHECK("osrs_aoe_resolve: PRIMARY hits or misses every target with the primary, EACH rolls each", same && each_differs);
    world_destroy(w);

    w = world_create(S, 29, 1);
    a = &w->agents[0];
    uint32_t cows[3] = {WORLD_NONE32, WORLD_NONE32, WORLD_NONE32};
    for (uint32_t i = 0; i < S->npc_spawn_count && cows[2] == WORLD_NONE32; i++) {
        if (!multi_spawn(i)) continue;
        int found = 1;
        cows[0] = i;
        for (uint32_t j = 0; j < S->npc_spawn_count && found < 3; j++)
            if (j != i && multi_spawn(j) && world_cheb((int)osrs_world_tile_x(S->npc_spawns[i].tile), (int)osrs_world_tile_y(S->npc_spawns[i].tile),
                                                       (int)osrs_world_tile_x(S->npc_spawns[j].tile), (int)osrs_world_tile_y(S->npc_spawns[j].tile)) <= 6)
                cows[found++] = j;
        if (found < 3) cows[1] = cows[2] = WORLD_NONE32;
    }
    CHECK("three attackable size-1 spawns within 6 tiles in multi-way combat", cows[2] != WORLD_NONE32);
    uint32_t home = S->npc_spawns[cows[0]].tile;
    world_agent_place(w, 0, osrs_world_tile_x(home), osrs_world_tile_y(home), 0);
    for (int t = 0; t < 2; t++) step(w);
    int px = w->npcs[cows[0]].x, py = w->npcs[cows[0]].y, moved = 1;
    for (int k = 0; k < 3; k++) {
        w->combat.npc[cows[k]].frozen_until = WORLD_NONE32 - 1;
        w->npcs[cows[k]].flags |= WORLD_NPC_FROZEN;
        w->combat.npc[cows[k]].hp = 1000;
    }
    for (int k = 1; k < 3; k++) {
        int x = px + (k == 1), y = py + (k == 2);
        moved &= open_tile(w, (uint32_t)x, (uint32_t)y, 0) && (osrs_world_area(S, (uint32_t)x, (uint32_t)y, 0) & OSRS_WORLD_AREA_MULTI);
        if (moved) world_npc_move_to(w, &w->npcs[cows[k]], (uint32_t)x, (uint32_t)y, 0);
    }
    int placed = 0;
    for (int r = 2; r <= 6 && !placed; r++)
        for (int dx = -r; dx <= r && !placed; dx++)
            for (int dy = -r; dy <= r && !placed; dy++) {
                uint32_t x = (uint32_t)(px + dx), y = (uint32_t)(py + dy);
                if (world_cheb(dx, dy, 0, 0) != r || !open_tile(w, x, y, 0) || !world_line_of_sight(w, 0, (int)x, (int)y, px, py, 1, 1)) continue;
                world_agent_place(w, 0, x, y, 0);
                placed = 1;
            }
    CHECK("the other two moved beside the first and the agent placed in sight of it", moved && placed);
    levels(w, 0, 99, 99, 99, 99);
    world_skill_set_level(&a->p, OSRS_SKILL_RANGED, 99);
    a->c.auto_retaliate = 0;
    wield(a, "chinchompa_captured");
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 50;
    step(w);
    IN[0] = click_npc(w, cows[0]);
    step(w);
    int on[3] = {0};
    for (int h = 0; h < a->c.out_n; h++)
        for (int k = 0; k < 3; k++) on[k] += a->c.q->out[h].target == cows[k];
    printf("  chinchompa at (%d, %d): %d hits on %d/%d/%d, %u chinchompas left\n", px, py, a->c.out_n, on[0], on[1], on[2], a->worn.count[OSRS_WEARPOS_RIGHT_HAND]);
    CHECK("chinchompa in multi: the target and the two cows within a tile hit, one chinchompa spent, none on the floor",
          a->c.out_n == 3 && on[0] == 1 && on[1] == 1 && on[2] == 1 && a->worn.count[OSRS_WEARPOS_RIGHT_HAND] == 49);
    world_destroy(w);
}

static void test_salve_amulet(void) {
    World* w = world_create(S, 17, 1);
    WorldAgent* a = &w->agents[0];
    uint32_t undead_def = osrs_npc_def_index(3616);
    uint32_t cow_def = osrs_npc_def_index(2790);
    CHECK("Treus Dayth is flagged undead, Cow is not",
          (OSRS_NPC_DEFS[undead_def].flags & OSRS_NPC_UNDEAD) != 0 && !(OSRS_NPC_DEFS[cow_def].flags & OSRS_NPC_UNDEAD));
    int att, mh;
    a->worn.obj[OSRS_WEARPOS_FRONT] = obj_named("crystalshard_necklace");
    att = 600, mh = 60;
    world_slayer_roll(a, undead_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Salve amulet: +1/6 melee vs undead", att == 700 && mh == 70);
    att = 600, mh = 60;
    world_slayer_roll(a, undead_def, ATTACK_STYLE_RANGED, &att, &mh);
    CHECK("Salve amulet: no ranged boost", att == 600 && mh == 60);
    att = 600, mh = 60;
    world_slayer_roll(a, cow_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Salve amulet: no boost vs non-undead", att == 600 && mh == 60);
    a->worn.obj[OSRS_WEARPOS_FRONT] = obj_named("lotr_crystalshard_necklace_upgrade");
    att = 500, mh = 50;
    world_slayer_roll(a, undead_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Salve amulet (e): +1/5 melee vs undead", att == 600 && mh == 60);
    a->worn.obj[OSRS_WEARPOS_FRONT] = obj_named("nzone_salve_amulet");
    att = 600, mh = 60;
    world_slayer_roll(a, undead_def, ATTACK_STYLE_RANGED, &att, &mh);
    CHECK("Salve amulet (i): +1/6 ranged vs undead", att == 700 && mh == 70);
    att = 200, mh = 20;
    world_slayer_roll(a, undead_def, ATTACK_STYLE_MAGIC, &att, &mh);
    CHECK("Salve amulet (i): +3/20 magic vs undead", att == 230 && mh == 23);
    a->worn.obj[OSRS_WEARPOS_FRONT] = obj_named("nzone_salve_amulet_e");
    att = 500, mh = 50;
    world_slayer_roll(a, undead_def, ATTACK_STYLE_MAGIC, &att, &mh);
    CHECK("Salve amulet (ei): +1/5 magic vs undead", att == 600 && mh == 60);
    world_destroy(w);
}

static void test_rum_deal_combat(void) {
    World* w = world_create(S, 31, 1);
    WorldAgent* a = &w->agents[0];
    WorldInput in[WORLD_MAX_AGENTS] = {0};
    levels(w, 0, 40, 40, 40, 80);
    world_agent_place(w, 0, 3222, 3218, 0);
    step(w);

    /* Holy wrench: +2% prayer restore on Prayer potion, Super restore, and Sanfew serum (wiki Holy wrench). */
    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 47);
    a->p.current[OSRS_SKILL_PRAYER] = 1;
    w_inv_add(w, 0, obj_named("4doseprayerrestore"), 1);
    in[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    world_step(w, SC, in);
    ASSERT_INT_EQ("Prayer potion at 47 Prayer without wrench restores 18", a->p.current[OSRS_SKILL_PRAYER], 19);

    for (int t = 0; t < 4; t++) world_step(w, SC, (WorldInput[WORLD_MAX_AGENTS]){0});
    a->p.current[OSRS_SKILL_PRAYER] = 1;
    w_inv_add(w, 0, obj_named("deal_wrench_blessed"), 1);
    in[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    world_step(w, SC, in);
    ASSERT_INT_EQ("Prayer potion at 47 Prayer with Holy wrench restores 19 (+1)", a->p.current[OSRS_SKILL_PRAYER], 20);

    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 99);
    for (int t = 0; t < 4; t++) world_step(w, SC, (WorldInput[WORLD_MAX_AGENTS]){0});
    a->p.current[OSRS_SKILL_PRAYER] = 1;
    osrs_obj_inv_clear(&a->inv);
    w_inv_add(w, 0, obj_named("4dose2restore"), 1);
    w_inv_add(w, 0, obj_named("deal_wrench_blessed"), 1);
    in[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    world_step(w, SC, in);
    ASSERT_INT_EQ("Super restore at 99 Prayer with Holy wrench restores 34 (+2)", a->p.current[OSRS_SKILL_PRAYER], 35);

    for (int t = 0; t < 4; t++) world_step(w, SC, (WorldInput[WORLD_MAX_AGENTS]){0});
    a->p.current[OSRS_SKILL_PRAYER] = 1;
    osrs_obj_inv_clear(&a->inv);
    w_inv_add(w, 0, obj_named("sanfew_salve_4_dose"), 1);
    w_inv_add(w, 0, obj_named("deal_wrench_blessed"), 1);
    in[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    world_step(w, SC, in);
    ASSERT_INT_EQ("Sanfew serum at 99 Prayer with Holy wrench restores 35 (+2)", a->p.current[OSRS_SKILL_PRAYER], 36);

    /* Fever spider: without Slayer gloves -> 12.5% base HP hit (blocked by Protect Melee) + Disease(40); with Slayer gloves -> no disease. */
    uint32_t spider = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == WORLD_NPC_FEVER_SPIDER) { spider = i; break; }
    CHECK("Fever spider static spawn present", spider != WORLD_NONE32);
    world_skill_set_level(&a->p, OSRS_SKILL_HITPOINTS, 80);
    a->p.current[OSRS_SKILL_HITPOINTS] = 80;
    a->c.disease_level = 0, a->c.q->disease_immune_until = 0;
    a->c.prayers_on = 0;
    world_agent_place(w, 0, w->npcs[spider].x - 1, w->npcs[spider].y, w->npcs[spider].plane);
    world_npc_attack(w, spider, 0, ATTACK_STYLE_MELEE);
    CHECK("Fever spider without Slayer gloves deals 12.5% HP (10) and inflicts Disease(40)",
          a->c.disease_level == 40 && a->c.in_n > 0 && a->c.q->in[a->c.in_n - 1].damage == 10);

    a->c.disease_level = 0, a->c.in_n = 0;
    a->c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MELEE;
    world_npc_attack(w, spider, 0, ATTACK_STYLE_MELEE);
    CHECK("Fever spider without Slayer gloves with Protect Melee deals 0 yet still inflicts Disease(40)",
          a->c.disease_level == 40 && a->c.in_n > 0 && a->c.q->in[a->c.in_n - 1].damage == 0);

    a->c.disease_level = 0, a->c.in_n = 0;
    a->c.prayers_on = 0;
    a->worn.obj[OSRS_WEARPOS_HANDS] = WORLD_OBJ_SLAYER_GLOVES;
    int max_seen = 0;
    for (int k = 0; k < 20; k++) {
        w->tick++;
        world_npc_attack(w, spider, 0, ATTACK_STYLE_MELEE);
        if (a->c.in_n && a->c.q->in[a->c.in_n - 1].damage > max_seen) max_seen = a->c.q->in[a->c.in_n - 1].damage;
        a->c.in_n = 0;
    }
    CHECK("Fever spider with Slayer gloves inflicts no disease and max hit <= 4", a->c.disease_level == 0 && max_seen <= 4);
    world_destroy(w);
}

static void test_demonbane(void) {
    World* w = world_create(S, 19, 1);
    WorldAgent* a = &w->agents[0];
    uint32_t demon_def = osrs_npc_def_index(WORLD_NPC_AGRITH_NAAR);
    uint32_t cow_def = osrs_npc_def_index(2790);
    CHECK("Agrith Naar is flagged demon, Cow is not",
          (OSRS_NPC_DEFS[demon_def].flags & OSRS_NPC_DEMON) != 0 && !(OSRS_NPC_DEFS[cow_def].flags & OSRS_NPC_DEMON));
    int att, mh;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("silverlight");
    att = 500, mh = 25;
    world_slayer_roll(a, demon_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Silverlight: +60% melee vs demon", att == 800 && mh == 40);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("agrith_silverlight_dyed");
    att = 500, mh = 25;
    world_slayer_roll(a, demon_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Silverlight (dyed): +60% melee vs demon", att == 800 && mh == 40);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("darklight");
    att = 500, mh = 25;
    world_slayer_roll(a, demon_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Darklight: +60% melee vs demon", att == 800 && mh == 40);
    att = 500, mh = 25;
    world_slayer_roll(a, demon_def, ATTACK_STYLE_MAGIC, &att, &mh);
    CHECK("Darklight: no magic boost vs demon", att == 500 && mh == 25);
    att = 500, mh = 25;
    world_slayer_roll(a, cow_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Darklight: no boost vs non-demon", att == 500 && mh == 25);
    world_destroy(w);
}

static uint32_t spawn_of_id(uint16_t npc_id) {
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == npc_id) return i;
    abort();
}

static void despawn_gwd_guards(World* w, uint16_t g0, uint16_t g1, uint16_t g2) {
    uint16_t ids[3] = {g0, g1, g2};
    for (int k = 0; k < 3; k++) {
        uint32_t sp = spawn_of_id(ids[k]);
        world_npc_despawn(w, sp);
        w->npcs[sp].respawn_tick = WORLD_NONE32;
    }
}

static void gwd_equip_range(WorldAgent* a) {
    world_skill_set_level(&a->p, OSRS_SKILL_RANGED, 99);
    wield(a, "xbows_crossbow_runite");
    a->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("xbows_crossbow_bolts_runite");
    a->worn.count[OSRS_WEARPOS_QUIVER] = 500;
}

static void test_gwd_bosses(void) {
    printf("gwd bosses\n");

    /* Verify all 4 generals and 12 bodyguards: static spawns, wiki stats, multi-combat rooms. */
    {
        uint16_t ids[16] = {
            WORLD_NPC_ZILYANA, WORLD_NPC_STARLIGHT, WORLD_NPC_GROWLER, WORLD_NPC_BREE,
            WORLD_NPC_GRAARDOR, WORLD_NPC_STRONGSTACK, WORLD_NPC_STEELWILL, WORLD_NPC_GRIMSPIKE,
            WORLD_NPC_KRIL, WORLD_NPC_TSTANON, WORLD_NPC_ZAKLN, WORLD_NPC_BALFRUG,
            WORLD_NPC_KREE_ARRA, WORLD_NPC_SKREE, WORLD_NPC_GEERIN, WORLD_NPC_KILISA,
        };
        int all_ok = 1;
        for (int k = 0; k < 16; k++) {
            uint32_t sp = spawn_of_id(ids[k]);
            uint32_t def = osrs_npc_def_index(ids[k]);
            const OsrsNpcDef* d = &OSRS_NPC_DEFS[def];
            uint32_t tile = S->npc_spawns[sp].tile;
            uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), p = osrs_world_tile_plane(tile);
            WorldGwdRoomId r = world_gwd_npc_room(ids[k]);
            all_ok &= !(d->flags & OSRS_NPC_CACHE_ONLY) && d->max_hit > 0 && d->attack_speed > 0 && r != WORLD_GWD_NONE &&
                      world_gwd_in_room(r, (int)x, (int)y, (int)p) && (osrs_world_area(S, x, y, p) & OSRS_WORLD_AREA_MULTI) != 0;
        }
        CHECK("all 16 GWD generals and bodyguards have wiki stats and spawn inside multi-combat rooms", all_ok);
    }

    /* 1. General Graardor: melee vs room-wide ranged AoE, protection prayers, bodyguards, aggro switch, top-DPS loot. */
    {
        World* w = world_create(S, 101, 3);
        uint32_t boss = spawn_of_id(WORLD_NPC_GRAARDOR);
        despawn_gwd_guards(w, WORLD_NPC_STRONGSTACK, WORLD_NPC_STEELWILL, WORLD_NPC_GRIMSPIKE);
        for (uint32_t k = 0; k < 3; k++) {
            levels(w, k, 99, 99, 99, 99);
            world_skill_set_level(&w->agents[k].p, OSRS_SKILL_PRAYER, 99);
            w->agents[k].c.auto_retaliate = 0;
        }
        world_agent_place(w, 0, (uint32_t)(w->npcs[boss].x - 1), w->npcs[boss].y, 2);
        world_agent_place(w, 1, 2865, 5353, 2);
        world_agent_place(w, 2, 2862, 5354, 2); /* outside Bandos door */
        w->combat.npc[boss].target = 0;
        w->npcs[boss].mode = WORLD_NPC_COMBAT;
        int melee_seen = 0, aoe_both = 0, outside_hit = 0, melee_max = 0, range_min = 999, range_max = 0;
        uint32_t last_atk = 0;
        int speed_ok = 1;
        for (int t = 0; t < 180; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].c.in_n = w->agents[1].c.in_n = w->agents[2].c.in_n = 0;
            uint32_t prev_clk = w->combat.npc[boss].action_clock;
            step(w);
            if (w->combat.npc[boss].action_clock != prev_clk && w->combat.npc[boss].action_clock == w->tick + 6) {
                if (last_atk) speed_ok &= (w->tick - last_atk == 6);
                last_atk = w->tick;
                int got0 = w->agents[0].c.in_n > 0, got1 = w->agents[1].c.in_n > 0;
                if (got0 && !got1 && w->agents[0].c.q->in[0].style == ATTACK_STYLE_MELEE) {
                    int dmg = w->agents[0].c.q->in[0].damage;
                    melee_seen++;
                    if (dmg > melee_max) melee_max = dmg;
                }
                if (got0 && got1 && w->agents[0].c.q->in[0].style == ATTACK_STYLE_RANGED &&
                    w->agents[1].c.q->in[0].style == ATTACK_STYLE_RANGED) {
                    aoe_both++;
                    int d0 = w->agents[0].c.q->in[0].damage;
                    int d1 = w->agents[1].c.q->in[0].damage;
                    if (d0 > range_max) range_max = d0;
                    if (d1 > range_max) range_max = d1;
                    if (d0 > 0 && d0 < range_min) range_min = d0;
                    if (d1 > 0 && d1 < range_min) range_min = d1;
                }
            }
            for (int h = 0; h < w->agents[2].c.in_n; h++)
                if (w->agents[2].c.q->in[h].source == boss) outside_hit++;
        }
        CHECK("Graardor: 6-tick attack cadence", speed_ok && last_atk > 0);
        CHECK("Graardor: melee crush hits primary target only (<= 60)", melee_seen >= 3 && melee_max <= 60);
        CHECK("Graardor: ranged shockwave AoE hits BOTH tank and ranged DPS (15..35), never hits outside door",
              aoe_both >= 3 && range_min >= 15 && range_max <= 35 && outside_hit == 0);

        /* Protection prayers: Tank prays Protect from Missiles, DPS unprayed -> Tank takes 0 on ranged AoE while DPS takes damage. */
        w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MISSILES;
        w->agents[1].c.prayers_on = 0;
        int tank_prayed_zero = 1, dps_hurt = 0;
        for (int k = 0; k < 20; k++) {
            w->tick++;
            w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
            world_npc_attack(w, boss, 0, ATTACK_STYLE_RANGED);
            if (w->agents[0].c.in_n && w->agents[0].c.q->in[0].damage != 0) tank_prayed_zero = 0;
            if (w->agents[1].c.in_n && w->agents[1].c.q->in[0].damage > 0) dps_hurt++;
        }
        CHECK("Graardor: Protect from Missiles blocks ranged AoE for praying agent while unprayed teammate takes hits",
              tank_prayed_zero && dps_hurt > 0);

        /* Out of melee reach: Graardor always fires ranged AoE when off cooldown. */
        world_agent_place(w, 0, 2865, 5368, 2);
        w->agents[0].c.prayers_on = 0;
        w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
        w->combat.npc[boss].action_clock = w->tick;
        step(w);
        CHECK("Graardor: target out of melee reach triggers ranged AoE on both room agents",
              w->agents[0].c.in_n > 0 && w->agents[1].c.in_n > 0 &&
              w->agents[0].c.q->in[w->agents[0].c.in_n - 1].style == ATTACK_STYLE_RANGED &&
              w->agents[1].c.q->in[w->agents[1].c.in_n - 1].style == ATTACK_STYLE_RANGED);

        /* Multi-agent aggro switch on Tank leaving, and boss HP reset when room empties. */
        w->combat.npc[boss].hp = 100;
        world_agent_place(w, 0, 2862, 5354, 2);
        step(w);
        ASSERT_INT_EQ("Graardor: switches aggro immediately to remaining agent in room when tank leaves", (int)w->combat.npc[boss].target, 1);
        world_agent_place(w, 1, 2862, 5354, 2);
        step(w);
        CHECK("Graardor: disengages and resets HP when room empties",
              w->npcs[boss].mode == WORLD_NPC_WANDER && w->combat.npc[boss].hp == OSRS_NPC_DEFS[w->combat.npc[boss].def].hp);

        /* Top-DPS loot drop in 2-agent kill (Tank deals tiny damage with bronze dagger, DPS kills with rune crossbow). */
        world_agent_place(w, 0, (uint32_t)(w->npcs[boss].x - 1), w->npcs[boss].y, 2);
        world_agent_place(w, 1, 2865, 5354, 2);
        levels(w, 0, 10, 10, 99, 99);
        wield(&w->agents[0], "bronze_dagger");
        gwd_equip_range(&w->agents[1]);
        w->agents[0].c.prayers = w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MELEE;
        w->agents[1].c.prayers = w->agents[1].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MISSILES;
        IN[0] = click_npc(w, boss);
        IN[1] = click_npc(w, boss);
        for (int t = 0; t < 600 && w->npcs[boss].mode != WORLD_NPC_DEAD; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
            w->agents[1].p.current[OSRS_SKILL_PRAYER] = 99;
            step(w);
        }
        CHECK("Graardor: killed by 2-agent team", w->npcs[boss].mode == WORLD_NPC_DEAD);
        uint32_t tile = osrs_world_pack_tile(w->npcs[boss].x, w->npcs[boss].y, w->npcs[boss].plane);
        uint32_t pub = 0, gone = 0;
        uint16_t big_bones = obj_named("big_bones");
        CHECK("Graardor: top-DPS agent 1 receives private Big bones loot drop (not tank agent 0)",
              ground_count(w, tile, big_bones, 1, &pub, &gone) >= 1 && ground_count(w, tile, big_bones, 0, &pub, &gone) == 0);
        world_destroy(w);
    }

    /* 2. Commander Zilyana: 2-tick attack cadence + melee crush (<= 27) + room-wide magic AoE (10..20). */
    {
        World* w = world_create(S, 202, 2);
        uint32_t boss = spawn_of_id(WORLD_NPC_ZILYANA);
        despawn_gwd_guards(w, WORLD_NPC_STARLIGHT, WORLD_NPC_GROWLER, WORLD_NPC_BREE);
        for (uint32_t k = 0; k < 2; k++) {
            levels(w, k, 99, 99, 99, 99);
            world_skill_set_level(&w->agents[k].p, OSRS_SKILL_PRAYER, 99);
            w->agents[k].c.auto_retaliate = 0;
        }
        world_agent_place(w, 0, (uint32_t)(w->npcs[boss].x - 1), w->npcs[boss].y, 0);
        world_agent_place(w, 1, 2905, 5260, 0);
        w->combat.npc[boss].target = 0;
        w->npcs[boss].mode = WORLD_NPC_COMBAT;
        uint32_t last_atk = 0;
        int speed_ok = 1, melee_seen = 0, magic_aoe = 0, melee_max = 0, magic_min = 999, magic_max = 0;
        for (int t = 0; t < 120; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
            uint32_t prev_clk = w->combat.npc[boss].action_clock;
            step(w);
            if (w->combat.npc[boss].action_clock != prev_clk && w->combat.npc[boss].action_clock == w->tick + 2) {
                if (last_atk) speed_ok &= (w->tick - last_atk == 2);
                last_atk = w->tick;
                int got0 = w->agents[0].c.in_n > 0, got1 = w->agents[1].c.in_n > 0;
                if (got0 && !got1 && w->agents[0].c.q->in[0].style == ATTACK_STYLE_MELEE) {
                    int dmg = w->agents[0].c.q->in[0].damage;
                    melee_seen++;
                    if (dmg > melee_max) melee_max = dmg;
                }
                if (got0 && got1 && w->agents[0].c.q->in[0].style == ATTACK_STYLE_MAGIC &&
                    w->agents[1].c.q->in[0].style == ATTACK_STYLE_MAGIC) {
                    magic_aoe++;
                    int d0 = w->agents[0].c.q->in[0].damage;
                    int d1 = w->agents[1].c.q->in[0].damage;
                    if (d0 > magic_max) magic_max = d0;
                    if (d1 > magic_max) magic_max = d1;
                    if (d0 > 0 && d0 < magic_min) magic_min = d0;
                    if (d1 > 0 && d1 < magic_min) magic_min = d1;
                }
            }
        }
        CHECK("Zilyana: 2-tick attack cadence", speed_ok && last_atk > 0);
        CHECK("Zilyana: melee crush hits primary target (<= 27)", melee_seen >= 5 && melee_max <= 27);
        CHECK("Zilyana: room-wide magic AoE hits BOTH agents (10..20)", magic_aoe >= 5 && magic_min >= 10 && magic_max <= 20);

        w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MAGIC;
        w->agents[1].c.prayers_on = 0;
        int prayed_zero = 1, unprayed_hit = 0;
        for (int k = 0; k < 20; k++) {
            w->tick++;
            w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
            world_npc_attack(w, boss, 0, ATTACK_STYLE_MAGIC);
            if (w->agents[0].c.in_n && w->agents[0].c.q->in[0].damage != 0) prayed_zero = 0;
            if (w->agents[1].c.in_n && w->agents[1].c.q->in[0].damage > 0) unprayed_hit++;
        }
        CHECK("Zilyana: Protect from Magic blocks magic AoE", prayed_zero && unprayed_hit > 0);
        world_destroy(w);
    }

    /* 3. Kree'arra: melee refusal, 3-tick cadence, melee when untargeted, room-wide ranged/magic tornados + knockback. */
    {
        World* w = world_create(S, 303, 2);
        uint32_t boss = spawn_of_id(WORLD_NPC_KREE_ARRA);
        uint32_t kilisa = spawn_of_id(WORLD_NPC_KILISA);
        despawn_gwd_guards(w, WORLD_NPC_SKREE, WORLD_NPC_GEERIN, WORLD_NPC_KILISA);
        for (uint32_t k = 0; k < 2; k++) {
            levels(w, k, 99, 99, 99, 99);
            world_skill_set_level(&w->agents[k].p, OSRS_SKILL_PRAYER, 99);
            w->agents[k].c.auto_retaliate = 0;
        }
        /* Melee refusal (adjacent and at range) on Kree'arra and Flight Kilisa. */
        wield(&w->agents[0], "rune_scimitar");
        world_agent_place(w, 0, (uint32_t)(w->npcs[boss].x - 1), w->npcs[boss].y, 2);
        step(w);
        IN[0] = click_npc(w, boss);
        step(w);
        CHECK("Kree'arra: adjacent melee attack refused with WORLD_MSG_CANT_NOW and 0 hits",
              w->agents[0].message == WORLD_MSG_CANT_NOW && w->agents[0].c.out_n == 0 && w->agents[0].ix.kind == WORLD_TARGET_NONE);

        world_agent_place(w, 0, 2826, 5297, 2);
        step(w);
        IN[0] = click_npc(w, boss);
        step(w);
        CHECK("Kree'arra: distant melee click refused immediately with WORLD_MSG_CANT_NOW",
              w->agents[0].message == WORLD_MSG_CANT_NOW && w->agents[0].ix.kind == WORLD_TARGET_NONE);

        /* Untargeted in melee reach: Kree'arra swings melee (<= 26, blocked by Protect from Melee). */
        world_agent_place(w, 0, (uint32_t)(w->npcs[boss].x - 1), w->npcs[boss].y, 2);
        world_agent_place(w, 1, 2840, 5298, 2);
        w->combat.npc[boss].target = 0;
        w->npcs[boss].mode = WORLD_NPC_COMBAT;
        int kree_melee = 0, kree_melee_max = 0;
        for (int t = 0; t < 24; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].c.in_n = 0;
            step(w);
            if (w->agents[0].c.in_n > 0 && w->agents[0].c.q->in[0].style == ATTACK_STYLE_MELEE) {
                int dmg = w->agents[0].c.q->in[0].damage;
                kree_melee++;
                if (dmg > kree_melee_max) kree_melee_max = dmg;
            }
        }
        CHECK("Kree'arra: uses melee (<= 26) when target is not attacking Kree'arra", kree_melee >= 3 && kree_melee_max <= 26);

        /* Both agents attack Kree'arra with crossbows -> 3-tick room-wide ranged & magic tornados + 1-tile knockback. */
        gwd_equip_range(&w->agents[0]);
        gwd_equip_range(&w->agents[1]);
        world_agent_place(w, 0, 2830, 5303, 2); /* west of Kree'arra -> knocks west */
        world_agent_place(w, 1, 2838, 5303, 2); /* east of Kree'arra -> knocks east */
        int x0_start = w->agents[0].p.x, x1_start = w->agents[1].p.x;
        IN[0] = click_npc(w, boss);
        IN[1] = click_npc(w, boss);
        int ranged_aoe = 0, magic_aoe = 0, ranged_max = 0, magic_max = 0, speed_ok = 1;
        uint32_t last_atk = 0;
        for (int t = 0; t < 60; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
            w->combat.npc[boss].hp = 255;
            uint32_t prev_clk = w->combat.npc[boss].action_clock;
            step(w);
            if (w->combat.npc[boss].action_clock != prev_clk && w->combat.npc[boss].action_clock == w->tick + 3) {
                if (last_atk) speed_ok &= (w->tick - last_atk == 3);
                last_atk = w->tick;
                if (w->agents[0].c.in_n > 0 && w->agents[1].c.in_n > 0) {
                    int s0 = w->agents[0].c.q->in[0].style;
                    int d0 = w->agents[0].c.q->in[0].damage;
                    int d1 = w->agents[1].c.q->in[0].damage;
                    if (s0 == ATTACK_STYLE_RANGED) {
                        ranged_aoe++;
                        if (d0 > ranged_max) ranged_max = d0;
                        if (d1 > ranged_max) ranged_max = d1;
                    } else if (s0 == ATTACK_STYLE_MAGIC) {
                        magic_aoe++;
                        if (d0 > magic_max) magic_max = d0;
                        if (d1 > magic_max) magic_max = d1;
                    }
                }
            }
        }
        CHECK("Kree'arra: 3-tick tornado cadence", speed_ok && last_atk > 0);
        CHECK("Kree'arra: room-wide ranged (<= 71) and magic (<= 21) tornados hit BOTH agents",
              ranged_aoe >= 3 && magic_aoe >= 3 && ranged_max <= 71 && magic_max <= 21);
        CHECK("Kree'arra: tornado knockback pushes agents away from Kree'arra inside room bounds",
              w->agents[0].p.x < x0_start && w->agents[1].p.x > x1_start &&
              world_gwd_in_room(WORLD_GWD_ARMADYL, w->agents[0].p.x, w->agents[0].p.y, 2) &&
              world_gwd_in_room(WORLD_GWD_ARMADYL, w->agents[1].p.x, w->agents[1].p.y, 2));

        /* Magic tornado rolls against RANGED defence (plate armour has huge ranged def and negative magic def -> takes fewer hits than naked). */
        osrs_obj_worn_clear(&w->agents[0].worn);
        osrs_obj_worn_clear(&w->agents[1].worn);
        w->agents[0].worn.obj[OSRS_WEARPOS_TORSO] = obj_named("rune_platebody"), w->agents[0].worn.count[OSRS_WEARPOS_TORSO] = 1;
        w->agents[0].worn.obj[OSRS_WEARPOS_LEGS] = obj_named("rune_platelegs"), w->agents[0].worn.count[OSRS_WEARPOS_LEGS] = 1;
        w->agents[0].worn.obj[OSRS_WEARPOS_LEFT_HAND] = obj_named("rune_kiteshield"), w->agents[0].worn.count[OSRS_WEARPOS_LEFT_HAND] = 1;
        w->agents[0].c.prayers_on = w->agents[1].c.prayers_on = 0;
        int plate_hits = 0, naked_hits = 0;
        for (int k = 0; k < 200; k++) {
            w->tick++;
            world_agent_place(w, 0, 2826, 5303, 2);
            world_agent_place(w, 1, 2840, 5303, 2);
            w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
            world_npc_attack(w, boss, 0, ATTACK_STYLE_MAGIC);
            if (w->agents[0].c.in_n && w->agents[0].c.q->in[0].damage > 0) plate_hits++;
            if (w->agents[1].c.in_n && w->agents[1].c.q->in[0].damage > 0) naked_hits++;
        }
        CHECK("Kree'arra: magic tornado rolls vs Ranged defence (rune plate mitigates vs naked)", plate_hits < naked_hits);

        /* Also verify Flight Kilisa refuses melee when alive. */
        world_destroy(w);
        w = world_create(S, 304, 1);
        levels(w, 0, 99, 99, 99, 99);
        w->agents[0].c.auto_retaliate = 0;
        wield(&w->agents[0], "rune_scimitar");
        world_agent_place(w, 0, (uint32_t)(w->npcs[kilisa].x - 1), w->npcs[kilisa].y, 2);
        step(w);
        IN[0] = click_npc(w, kilisa);
        step(w);
        CHECK("Flight Kilisa: melee attack refused with WORLD_MSG_CANT_NOW",
              w->agents[0].message == WORLD_MSG_CANT_NOW && w->agents[0].c.out_n == 0);
        world_destroy(w);
    }

    /* 4. K'ril Tsutsaroth: poison(16), prayer-piercing YARRR slam halving Prayer, room-wide magic AoE (10..30). */
    {
        World* w = world_create(S, 404, 2);
        uint32_t boss = spawn_of_id(WORLD_NPC_KRIL);
        despawn_gwd_guards(w, WORLD_NPC_TSTANON, WORLD_NPC_ZAKLN, WORLD_NPC_BALFRUG);
        for (uint32_t k = 0; k < 2; k++) {
            levels(w, k, 99, 99, 99, 99);
            world_skill_set_level(&w->agents[k].p, OSRS_SKILL_PRAYER, 99);
            w->agents[k].c.auto_retaliate = 0;
        }
        world_agent_place(w, 0, (uint32_t)(w->npcs[boss].x - 1), w->npcs[boss].y, 2);
        world_agent_place(w, 1, 2934, 5320, 2);
        w->combat.npc[boss].target = 0;
        w->npcs[boss].mode = WORLD_NPC_COMBAT;

        /* Unprayed melee inflicts poison(16). */
        int poisoned_16 = 0;
        for (int k = 0; k < 30 && !poisoned_16; k++) {
            w->tick++;
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].c.in_n = 0;
            w->agents[0].c.toxin = WORLD_TOXIN_NONE, w->agents[0].c.toxin_level = 0;
            world_npc_attack(w, boss, 0, ATTACK_STYLE_MELEE);
            if (w->agents[0].c.toxin == WORLD_TOXIN_POISON && osrs_poison_damage(w->agents[0].c.toxin_level) == 16) poisoned_16 = 1;
        }
        CHECK("K'ril: melee hit inflicts poison (16 initial damage)", poisoned_16);

        /* Praying Protect from Melee: YARRR slam pierces prayer (35..49) and halves Prayer points. */
        int slam_seen = 0, slam_dmg_ok = 1, slam_prayer_ok = 1, normal_blocked = 0;
        for (int k = 0; k < 40; k++) {
            w->tick++;
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].p.current[OSRS_SKILL_PRAYER] = 80;
            w->agents[0].c.prayers = w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MELEE;
            w->agents[0].c.in_n = 0;
            world_npc_attack(w, boss, 0, ATTACK_STYLE_MELEE);
            int dmg = w->agents[0].c.q->in[0].damage;
            if (dmg > 0) {
                slam_seen++;
                slam_dmg_ok &= (dmg >= 35 && dmg <= 49);
                slam_prayer_ok &= (w->agents[0].p.current[OSRS_SKILL_PRAYER] == 40);
            } else {
                normal_blocked++;
            }
        }
        CHECK("K'ril: YARRR slam pierces Protect from Melee (35..49) and halves Prayer (80 -> 40)",
              slam_seen >= 3 && normal_blocked >= 3 && slam_dmg_ok && slam_prayer_ok);

        /* Room-wide magic AoE hits BOTH agents (10..30) and is blocked by Protect from Magic. */
        w->agents[0].c.prayers = w->agents[0].c.prayers_on = 1u << OSRS_PRAYER_PROTECT_FROM_MAGIC;
        w->agents[1].c.prayers = w->agents[1].c.prayers_on = 0;
        int prayed_zero = 1, aoe_hits = 0, magic_min = 999, magic_max = 0;
        for (int k = 0; k < 30; k++) {
            w->tick++;
            w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
            world_npc_attack(w, boss, 0, ATTACK_STYLE_MAGIC);
            if (w->agents[0].c.in_n && w->agents[0].c.q->in[0].damage != 0) prayed_zero = 0;
            if (w->agents[1].c.in_n && w->agents[1].c.q->in[0].damage > 0) {
                int dmg = w->agents[1].c.q->in[0].damage;
                aoe_hits++;
                if (dmg < magic_min) magic_min = dmg;
                if (dmg > magic_max) magic_max = dmg;
            }
        }
        CHECK("K'ril: room-wide magic AoE hits unprayed teammate (10..30) and is blocked by Protect from Magic",
              prayed_zero && aoe_hits >= 3 && magic_min >= 10 && magic_max <= 30);
        world_destroy(w);
    }

    /* 5. Bodyguards active in room + Bandos altar Pray (in-combat block, restore, 10-min cooldown). */
    {
        World* w = world_create(S, 505, 1);
        uint32_t boss = spawn_of_id(WORLD_NPC_GRAARDOR);
        uint32_t steelwill = spawn_of_id(WORLD_NPC_STEELWILL);
        uint32_t grimspike = spawn_of_id(WORLD_NPC_GRIMSPIKE);
        levels(w, 0, 99, 99, 99, 99);
        world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 70);
        w->agents[0].c.auto_retaliate = 0;
        world_agent_place(w, 0, 2869, 5356, 2);
        int guard_magic = 0, guard_ranged = 0;
        for (int t = 0; t < 20; t++) {
            w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
            w->agents[0].c.in_n = 0;
            step(w);
            for (int h = 0; h < w->agents[0].c.in_n; h++) {
                if (w->agents[0].c.q->in[h].source == steelwill && w->agents[0].c.q->in[h].style == ATTACK_STYLE_MAGIC) guard_magic++;
                if (w->agents[0].c.q->in[h].source == grimspike && w->agents[0].c.q->in[h].style == ATTACK_STYLE_RANGED) guard_ranged++;
            }
        }
        CHECK("GWD bodyguards: Steelwill (magic) and Grimspike (ranged) attack agent inside Bandos room",
              guard_magic > 0 && guard_ranged > 0);

        /* Despawn Bandos room NPCs to test altar in-combat refusal, restore, and 1000-tick cooldown. */
        world_npc_despawn(w, boss);
        despawn_gwd_guards(w, WORLD_NPC_STRONGSTACK, WORLD_NPC_STEELWILL, WORLD_NPC_GRIMSPIKE);
        uint16_t altar_def = osrs_world_def_of_cache_id(S, 26366);
        WorldTarget altar = {.tile = osrs_world_pack_tile(2869, 5370, 2), .type = altar_def, .kind = WORLD_TARGET_LOC, .op = 1};
        w->agents[0].p.current[OSRS_SKILL_PRAYER] = 10;
        w->agents[0].c.pvn_last = w->tick;
        world_run_script(w, 0, world_target_script(w, &altar, WORLD_TRIGGER_OP), &altar, 0);
        CHECK("GWD altar: Pray refused while in combat",
              w->agents[0].message == WORLD_MSG_IN_COMBAT && w->agents[0].p.current[OSRS_SKILL_PRAYER] == 10);

        w->tick += OSRS_PJ_TICKS_NPC + 1;
        w->agents[0].message = WORLD_MSG_NONE;
        world_run_script(w, 0, world_target_script(w, &altar, WORLD_TRIGGER_OP), &altar, 0);
        ASSERT_INT_EQ("GWD altar: Pray restores Prayer to full out of combat", w->agents[0].p.current[OSRS_SKILL_PRAYER], 70);

        w->agents[0].p.current[OSRS_SKILL_PRAYER] = 20;
        world_run_script(w, 0, world_target_script(w, &altar, WORLD_TRIGGER_OP), &altar, 0);
        CHECK("GWD altar: Pray refused during 10-minute cooldown",
              w->agents[0].message == WORLD_MSG_COOLDOWN && w->agents[0].p.current[OSRS_SKILL_PRAYER] == 20);

        w->tick += WORLD_GWD_ALTAR_COOLDOWN;
        world_run_script(w, 0, world_target_script(w, &altar, WORLD_TRIGGER_OP), &altar, 0);
        ASSERT_INT_EQ("GWD altar: Pray restores Prayer again after 10-minute cooldown", w->agents[0].p.current[OSRS_SKILL_PRAYER], 70);
        world_destroy(w);
    }
}

static void test_kq_multi_agent(void) {
    printf("kalphite queen 2-phase multi-agent\n");
    CHECK("KQ P2 def 965 exists and is wiki-pinned",
          osrs_npc_has_def(WORLD_NPC_KQ_P2) && !(OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_KQ_P2)].flags & OSRS_NPC_CACHE_ONLY) &&
              OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_KQ_P2)].hp == 255 &&
              OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_KQ_P2)].max_hit == 31 &&
              OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_KQ_P2)].drop_table != OSRS_DROP_TABLE_NONE);

    World* w = world_create(S, 41, 2);
    uint32_t kq = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == WORLD_NPC_KQ_P1) { kq = i; break; }
    CHECK("KQ static spawn present", kq != WORLD_NONE32);
    WorldNpc* n = &w->npcs[kq];
    WorldNpcCombat* c = &w->combat.npc[kq];
    WorldAgent* a0 = &w->agents[0];
    WorldAgent* a1 = &w->agents[1];
    levels(w, 0, 99, 99, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    world_skill_set_level(&a0->p, OSRS_SKILL_PRAYER, 99);
    world_skill_set_level(&a1->p, OSRS_SKILL_PRAYER, 99);
    world_skill_set_level(&a1->p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(&a1->p, OSRS_SKILL_MAGIC, 99);
    a0->c.auto_retaliate = a1->c.auto_retaliate = 0;
    world_agent_place(w, 0, n->x - 1, n->y, n->plane);
    world_agent_place(w, 1, n->x - 3, n->y, n->plane);
    step(w);
    c->frozen_until = WORLD_NONE32 - 1;
    n->flags |= WORLD_NPC_FROZEN;
    CHECK("KQ lair is multi-combat", world_in_multi(w, a0) && world_in_multi(w, a1));

    /* Phase 1: Ranged and Magic deal 0 damage; Melee deals damage. */
    a1->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("magic_shortbow_i");
    a1->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a1->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("rune_arrow");
    a1->worn.count[OSRS_WEARPOS_QUIVER] = 500;
    int p1_rng_zero = 1;
    for (int k = 0; k < 6; k++) {
        a1->action_delay = 0, a1->c.out_n = 0;
        IN[1] = click_npc(w, kq);
        step(w);
        for (int h = 0; h < a1->c.out_n; h++) p1_rng_zero &= a1->c.q->out[h].damage == 0;
    }
    CHECK("KQ P1 immune to Ranged (0 damage)", p1_rng_zero && c->hp == 255);

    a1->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("tots_charged");
    a1->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a1->worn.vars[OSRS_WEARPOS_RIGHT_HAND] = 100;
    int p1_mag_zero = 1, trident_timing = 1;
    for (int k = 0; k < 6; k++) {
        a1->action_delay = 0, a1->c.out_n = 0;
        IN[1] = click_npc(w, kq);
        step(w);
        trident_timing &= a1->c.out_n == 1 && a1->c.q->out[0].tick == w->tick + 3 && a1->action_delay == w->tick + 4;
        for (int h = 0; h < a1->c.out_n; h++) p1_mag_zero &= a1->c.q->out[h].damage == 0;
    }
    CHECK("trident at three tiles: 3-tick flight, 4-tick cooldown, one charge per attack even against immunity",
          trident_timing && a1->worn.vars[OSRS_WEARPOS_RIGHT_HAND] == 94);
    CHECK("KQ P1 immune to Magic (0 damage)", p1_mag_zero && c->hp == 255);

    /* Signature attacks: melee (single), 100%-acc multi ranged + 1 prayer drain, 100%-acc chain magic. */
    int saw_melee = 0, saw_rng_both = 0, saw_rng_pray_drain = 0, saw_mag_chain = 0;
    int melee_blocked = 1, rng_blocked = 1, mag_blocked = 1;
    for (int k = 0; k < 120; k++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99, a1->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a0->p.current[OSRS_SKILL_PRAYER] = 99, a1->p.current[OSRS_SKILL_PRAYER] = 99;
        a0->c.in_n = a1->c.in_n = 0;
        int pray_mode = k % 4;
        a0->c.prayers_on = pray_mode == 1 ? OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE)
                         : pray_mode == 2 ? OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES)
                         : pray_mode == 3 ? OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)
                                          : 0;
        a1->c.prayers_on = a0->c.prayers_on;
        w->tick++;
        world_kq_attack(w, kq, 0);
        if (a0->c.in_n == 1) {
            WorldHitIn h0 = a0->c.q->in[0];
            if (h0.style == ATTACK_STYLE_MELEE) {
                saw_melee |= !pray_mode && a1->c.in_n == 0 && h0.damage <= 31;
                if (pray_mode == 1) melee_blocked &= h0.damage == 0;
            } else if (h0.style == ATTACK_STYLE_RANGED) {
                saw_rng_both |= !pray_mode && a1->c.in_n == 1 && a1->c.q->in[0].style == ATTACK_STYLE_RANGED && h0.damage <= 31 && a1->c.q->in[0].damage <= 31;
                saw_rng_pray_drain |= !pray_mode && h0.damage > 0 && a0->p.current[OSRS_SKILL_PRAYER] == 98;
                if (pray_mode == 2) rng_blocked &= h0.damage == 0 && a1->c.in_n == 1 && a1->c.q->in[0].damage == 0;
            } else if (h0.style == ATTACK_STYLE_MAGIC) {
                saw_mag_chain |= !pray_mode && a1->c.in_n == 1 && a1->c.q->in[0].style == ATTACK_STYLE_MAGIC && a1->c.q->in[0].tick == h0.tick + 1;
                if (pray_mode == 3) mag_blocked &= h0.damage == 0 && a1->c.in_n == 1 && a1->c.q->in[0].damage == 0;
            }
        }
    }
    CHECK("KQ signature attacks: melee, multi ranged + prayer drain, chain magic, and prayer blocks",
          saw_melee && saw_rng_both && saw_rng_pray_drain && saw_mag_chain && melee_blocked && rng_blocked && mag_blocked);
    a0->c.in_n = a1->c.in_n = 0;
    a0->c.prayers_on = a1->c.prayers_on = 0;

    /* Kill P1 with Agent 0 (160 melee) + Agent 1 (95 melee); verify morph to P2 preserves hero damage. */
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    a0->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a1->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    a1->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    world_agent_place(w, 1, n->x - 1, n->y + 1, n->plane);
    step(w);
    world_hero_add(w, kq, 0, 160);
    world_hero_add(w, kq, 1, 90);
    c->hp = 5;
    c->action_clock = w->tick + 500;
    int p1_killed = 0;
    for (int t = 0; t < 40 && !p1_killed; t++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99, a1->p.current[OSRS_SKILL_HITPOINTS] = 99;
        IN[1] = click_npc(w, kq);
        step(w);
        if (n->mode == WORLD_NPC_DYING) p1_killed = 1;
    }
    CHECK("KQ P1 enters 20-tick morph on 0 HP with no premature kill or loot",
          p1_killed && n->mode == WORLD_NPC_DYING && w->tally[0].kills == 0 && w->tally[1].kills == 0);
    for (int t = 0; t < WORLD_KQ_MORPH_TICKS + 2 && world_npc_type(w, kq) != WORLD_NPC_KQ_P2; t++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99, a1->p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    CHECK("KQ morphs in-place to P2 (965, 255 HP) preserving cumulative hero tracking",
          world_npc_type(w, kq) == WORLD_NPC_KQ_P2 && OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_KQ_P2 &&
              c->hp == 255 && (c->flags & WORLD_NPC_HERO) && world_hero(w, kq) == 0);

    /* Phase 2: Melee deals 0 damage; Agent 1 Ranged kills P2 and wins cumulative DPS loot drop! */
    int p2_mel_zero = 1;
    for (int k = 0; k < 6; k++) {
        a0->action_delay = 0, a0->c.out_n = 0;
        IN[0] = click_npc(w, kq);
        step(w);
        for (int h = 0; h < a0->c.out_n; h++) p2_mel_zero &= a0->c.q->out[h].damage == 0;
    }
    CHECK("KQ P2 immune to Melee (0 damage)", p2_mel_zero && c->hp == 255);

    world_agent_place(w, 1, n->x - 3, n->y, n->plane);
    a1->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("magic_shortbow_i");
    a1->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a1->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("rune_arrow");
    a1->worn.count[OSRS_WEARPOS_QUIVER] = 500;
    world_hero_add(w, kq, 1, 250);
    c->hp = 5;
    c->action_clock = w->tick + 500;
    for (int t = 0; t < 60 && w->tally[1].kills == 0; t++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99, a1->p.current[OSRS_SKILL_HITPOINTS] = 99;
        if (world_npc_targetable(n)) IN[1] = click_npc(w, kq);
        step(w);
    }
    uint32_t kq_tile = osrs_world_pack_tile(n->x, n->y, n->plane);
    int dropped = 0;
    for (int i = 0; i < WORLD_OBJ_CAP; i++)
        if (w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].tile == kq_tile && w->objs[i].owner == 1) dropped++;
    CHECK("KQ P2 death credits top cumulative DPS hero (Agent 1) and drops KQ loot",
          w->tally[1].kills == 1 && w->tally[0].kills == 0 && dropped >= 1 && n->mode == WORLD_NPC_DEAD);

    for (int t = 0; t < 60 && n->mode == WORLD_NPC_DEAD; t++) step(w);
    CHECK("KQ respawns back as Phase 1 (963, 255 HP)",
          n->mode != WORLD_NPC_DEAD && world_npc_type(w, kq) == WORLD_NPC_KQ_P1 &&
              OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_KQ_P1 && c->hp == 255);
    world_destroy(w);
}

static void test_giant_mole_combat(void) {
    printf("giant mole multi-agent and burrowing\n");
    World* w = world_create(S, 43, 2);
    uint32_t mole = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == WORLD_NPC_GIANT_MOLE) { mole = i; break; }
    CHECK("Giant Mole static spawn present", mole != WORLD_NONE32);
    WorldNpc* n = &w->npcs[mole];
    WorldNpcCombat* c = &w->combat.npc[mole];
    WorldAgent* a0 = &w->agents[0];
    WorldAgent* a1 = &w->agents[1];
    levels(w, 0, 99, 99, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    a0->c.auto_retaliate = a1->c.auto_retaliate = 0;
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    a0->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    world_agent_place(w, 0, n->x - 1, n->y, n->plane);
    world_agent_place(w, 1, n->x + n->size, n->y, n->plane);
    step(w);
    CHECK("Giant Mole lair is multi-combat", world_in_multi(w, a0) && world_in_multi(w, a1));

    /* Above 50% HP: never burrows. */
    uint16_t start_x = n->x, start_y = n->y;
    c->hp = 180;
    int burrowed_high = 0;
    for (int k = 0; k < 20; k++) {
        w->tick++;
        world_mole_hit(w, mole, 10);
        if (n->x != start_x || n->y != start_y) burrowed_high = 1;
    }
    CHECK("Giant Mole never burrows above 50% HP", !burrowed_high);

    /* Below 50% HP: burrows on surviving hit (damage > 0), clears locks, heals nothing, lands on 3x3 walkable multi tile. */
    c->hp = 90;
    c->target = 0;
    n->mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, mole);
    a0->ix = (WorldTarget){.handle = mole, .type = WORLD_NPC_GIANT_MOLE, .kind = WORLD_TARGET_NPC, .op = 2};
    a0->c.aggr_npc = mole, a0->c.pvn_last = w->tick;
    int burrowed = 0;
    for (int k = 0; k < 60 && !burrowed; k++) {
        w->tick++;
        world_mole_hit(w, mole, 10);
        if (n->x != start_x || n->y != start_y) burrowed = 1;
    }
    int spot_ok = 1;
    for (int dx = 0; dx < 3; dx++)
        for (int dy = 0; dy < 3; dy++)
            if (osrs_world_flags(S, (uint32_t)(n->x + dx), (uint32_t)(n->y + dy), 0) & OSRS_WORLD_FLOOR_BLOCKED) spot_ok = 0;
    CHECK("Giant Mole burrows below 50% HP, cancels locks, heals nothing, lands on walkable multi spot",
          burrowed && world_cheb(start_x, start_y, n->x, n->y) > 4 && c->hp == 90 && n->mode == WORLD_NPC_WANDER &&
              c->target == WORLD_NO_AGENT && a0->ix.kind == WORLD_TARGET_NONE && a0->c.pvn_last == 0 && spot_ok &&
              (osrs_world_area(S, n->x, n->y, 0) & OSRS_WORLD_AREA_MULTI));

    /* Fighting Giant Mole at burrowed spot: retaliates instead of escaping back to center spawn. */
    place_beside(w, 0, mole);
    step(w);
    IN[0] = click_npc(w, mole);
    for (int t = 0; t < 10; t++) step(w);
    CHECK("Giant Mole fights at burrowed spot without retreating to spawn", n->mode == WORLD_NPC_COMBAT && c->target == 0);
    world_destroy(w);
}

static void test_kbd_multi_agent(void) {
    printf("king black dragon dragonfire, special breaths, multi-agent\n");
    World* w = world_create(S, 47, 2);
    uint32_t kbd = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == WORLD_NPC_KBD) { kbd = i; break; }
    CHECK("KBD static spawn present", kbd != WORLD_NONE32);
    WorldNpc* n = &w->npcs[kbd];
    WorldNpcCombat* c = &w->combat.npc[kbd];
    WorldAgent* a0 = &w->agents[0];
    WorldAgent* a1 = &w->agents[1];
    levels(w, 0, 99, 99, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    world_skill_set_level(&a0->p, OSRS_SKILL_RANGED, 99);
    world_skill_set_level(&a0->p, OSRS_SKILL_MAGIC, 99);
    world_skill_set_level(&a1->p, OSRS_SKILL_RANGED, 99);
    a0->c.auto_retaliate = a1->c.auto_retaliate = 0;
    world_agent_place(w, 0, n->x - 1, n->y, n->plane);
    world_agent_place(w, 1, n->x + n->size, n->y, n->plane);
    step(w);
    c->frozen_until = WORLD_NONE32 - 1;
    n->flags |= WORLD_NPC_FROZEN;
    CHECK("KBD lair is multi-combat and NOT Wilderness (no PvP)",
          world_in_multi(w, a0) && !(world_agent_area(w, a0) & OSRS_WORLD_AREA_WILDERNESS) && !world_can_attack_player(w, 0, 1));

    /* Antifire potion consumption sets timers. */
    w_inv_add(w, 0, obj_named("4dose1antidragon"), 1);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    step(w);
    CHECK("Antifire potion grants 600 ticks of antifire", a0->c.q->antifire_until == w->tick + 600);
    for (int t = 0; t < 4; t++) step(w);
    osrs_obj_inv_clear(&a0->inv);
    w_inv_add(w, 0, obj_named("4dose2antidragon"), 1);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    step(w);
    CHECK("Extended antifire grants 1200 ticks of antifire", a0->c.q->antifire_until == w->tick + 1200);
    for (int t = 0; t < 4; t++) step(w);
    osrs_obj_inv_clear(&a0->inv);
    w_inv_add(w, 0, obj_named("4dose3antidragon"), 1);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 1};
    step(w);
    CHECK("Super antifire grants 300 ticks of super antifire", a0->c.q->super_antifire_until == w->tick + 300);

    /* Exact 12-row KBD dragonfire mitigation table (special breaths still cap at 10 even with shield+antifire/super). */
    a0->worn.obj[OSRS_WEARPOS_LEFT_HAND] = OSRS_OBJ_NONE;
    a0->c.prayers_on = 0, a0->c.q->antifire_until = 0, a0->c.q->super_antifire_until = 0;
    int table_ok = world_kbd_breath_max(a0, w->tick, 0) == 65 && world_kbd_breath_max(a0, w->tick, 1) == 50;
    a0->worn.obj[OSRS_WEARPOS_LEFT_HAND] = obj_named("antidragonbreathshield");
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 15 && world_kbd_breath_max(a0, w->tick, 1) == 10;
    a0->c.q->antifire_until = w->tick + 100;
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 0 && world_kbd_breath_max(a0, w->tick, 1) == 10;
    a0->c.q->super_antifire_until = w->tick + 100;
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 0 && world_kbd_breath_max(a0, w->tick, 1) == 10;
    a0->worn.obj[OSRS_WEARPOS_LEFT_HAND] = OSRS_OBJ_NONE;
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 0 && world_kbd_breath_max(a0, w->tick, 1) == 50;
    a0->c.q->super_antifire_until = 0;
    a0->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 5 && world_kbd_breath_max(a0, w->tick, 1) == 15;
    a0->c.q->antifire_until = 0;
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 20 && world_kbd_breath_max(a0, w->tick, 1) == 15;
    a0->worn.obj[OSRS_WEARPOS_LEFT_HAND] = obj_named("dragonfire_shield");
    a0->c.q->antifire_until = w->tick + 100;
    table_ok &= world_kbd_breath_max(a0, w->tick, 0) == 0 && world_kbd_breath_max(a0, w->tick, 1) == 10;
    CHECK("KBD dragonfire mitigation table matches OSRS wiki (fiery 0, special 10 with shield+antifire)", table_ok);

    /* Live KBD attacks: melee, fiery, poison (8, blocked by immunity), shock (-2 combat stats), freeze (5 ticks, blocked by immunity). */
    a0->worn.obj[OSRS_WEARPOS_LEFT_HAND] = obj_named("antidragonbreathshield");
    a0->c.q->antifire_until = w->tick + 5000;
    a0->c.q->super_antifire_until = 0;
    a0->c.prayers_on = 0;
    int saw_melee = 0, saw_poison = 0, saw_shock = 0, saw_freeze = 0, max_breath_mitigated = 0;
    for (int k = 0; k < 250; k++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99;
        for (int s = 0; s < 5; s++) a0->p.current[WORLD_DIVINE_SKILLS[s]] = 99;
        a0->c.toxin = WORLD_TOXIN_NONE, a0->c.toxin_level = 0, a0->c.q->poison_immune_until = 0;
        a0->c.in_n = 0;
        w->tick++;
        world_kbd_attack(w, kbd, 0);
        WorldHitIn h = a0->c.q->in[0];
        if (h.style == ATTACK_STYLE_MELEE) {
            saw_melee |= h.damage <= 25;
        } else {
            if (h.damage > max_breath_mitigated) max_breath_mitigated = h.damage;
            if (a0->c.toxin == WORLD_TOXIN_POISON && a0->c.toxin_level == osrs_poison_severity(8)) saw_poison = 1;
            if (a0->p.current[OSRS_SKILL_ATTACK] == 97 && a0->p.current[OSRS_SKILL_STRENGTH] == 97 &&
                a0->p.current[OSRS_SKILL_DEFENCE] == 97 && a0->p.current[OSRS_SKILL_RANGED] == 97 &&
                a0->p.current[OSRS_SKILL_MAGIC] == 97)
                saw_shock = 1;
            if (h.freeze == WORLD_KBD_FREEZE_TICKS && !saw_freeze) {
                saw_freeze = 1;
                a0->frozen_until = a0->c.q->freeze_immune_until = 0;
                uint32_t land = h.tick;
                int applied1 = world_freeze(land, h.freeze, &a0->frozen_until, &a0->c.q->freeze_immune_until);
                int applied2 = world_freeze(land + 2, h.freeze, &a0->frozen_until, &a0->c.q->freeze_immune_until);
                CHECK("KBD freeze holds 5 ticks and does not re-freeze while frozen/immune",
                      applied1 && a0->frozen_until == land + 5 && !applied2);
            }
        }
    }
    CHECK("KBD live attacks cover melee, poison(8), shock(-2 all 5), freeze(5), and cap mitigated breaths at 10",
          saw_melee && saw_poison && saw_shock && saw_freeze >= 1 && max_breath_mitigated > 0 && max_breath_mitigated <= 10);

    /* Poison immunity blocks KBD poison breath. */
    a0->c.toxin = WORLD_TOXIN_NONE, a0->c.toxin_level = 0, a0->c.q->poison_immune_until = w->tick + 1000;
    for (int k = 0; k < 80; k++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99, a0->c.in_n = 0;
        w->tick++;
        world_kbd_attack(w, kbd, 0);
    }
    CHECK("KBD poisonous breath respects poison immunity", a0->c.toxin == WORLD_TOXIN_NONE);

    /* Multi-agent KBD kill: both agents attack simultaneously, top DPS hero gets loot. */
    a0->c.in_n = a1->c.in_n = 0;
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    a0->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a1->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    a1->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a1->worn.obj[OSRS_WEARPOS_LEFT_HAND] = obj_named("antidragonbreathshield");
    a1->c.q->antifire_until = w->tick + 5000;
    world_hero_add(w, kbd, 0, 150);
    world_hero_add(w, kbd, 1, 80);
    c->hp = 10;
    c->action_clock = w->tick + 500;
    for (int t = 0; t < 40 && w->tally[0].kills == 0; t++) {
        a0->p.current[OSRS_SKILL_HITPOINTS] = 99, a1->p.current[OSRS_SKILL_HITPOINTS] = 99;
        if (world_npc_targetable(n)) IN[0] = click_npc(w, kbd), IN[1] = click_npc(w, kbd);
        step(w);
    }
    uint32_t kbd_tile = osrs_world_pack_tile(n->x, n->y, n->plane);
    int dropped = 0;
    for (int i = 0; i < WORLD_OBJ_CAP; i++)
        if (w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].tile == kbd_tile && w->objs[i].owner == 0) dropped++;
    CHECK("KBD multi-agent kill drops loot to top DPS hero", w->tally[0].kills == 1 && dropped >= 1);
    world_destroy(w);
}

static void test_chaos_elemental(void) {
    World* w = world_create(S, 101, 2);
    uint32_t ce = spawn_of_id(WORLD_NPC_CHAOS_ELEMENTAL);
    const WorldNpc* n = &w->npcs[ce];
    uint32_t area = world_area_at(w, n->x, n->y, n->plane);
    CHECK("Chaos Elemental spawns in multi-combat Wilderness",
          (area & OSRS_WORLD_AREA_WILDERNESS) != 0 && (area & OSRS_WORLD_AREA_MULTI) != 0);

    WorldAgent* a = &w->agents[0];
    levels(w, 0, 99, 99, 1, 99);
    world_agent_place(w, 0, n->x - 4, n->y, n->plane);
    uint16_t whip = obj_named("abyssal_whip"), helm = obj_named("rune_full_helm"), food = obj_named("shark");

    /* Full inventory immunity to Madness disarming + tribrid styles + Confusion teleport */
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = whip, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_HAT] = helm, a->worn.count[OSRS_WEARPOS_HAT] = 1;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) osrs_obj_inv_add(&a->inv, food, 1);
    CHECK("full inventory has 0 free slots", osrs_obj_inv_free_slots(&a->inv) == 0);

    int seen_style = 0, teleports = 0, max_dmg = 0, full_disarms = 0;
    for (int k = 0; k < 120; k++) {
        w->tick++;
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->c.in_n = 0;
        a->c.prayers_on = 0;
        a->ix = (WorldTarget){.handle = ce, .kind = WORLD_TARGET_NPC};
        world_agent_place(w, 0, n->x - 4, n->y, n->plane);
        int bx = a->p.x, by = a->p.y;
        world_npc_attack(w, ce, 0, ATTACK_STYLE_MAGIC);
        if (a->p.x != bx || a->p.y != by) {
            teleports++;
            CHECK("Chaos Elemental teleport lands walkable and breaks interaction lock",
                  world_boss_walkable(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) && a->ix.kind == WORLD_TARGET_NONE);
        }
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE || a->worn.obj[OSRS_WEARPOS_HAT] == OSRS_OBJ_NONE) full_disarms++;
        for (int h = 0; h < a->c.in_n; h++) {
            seen_style |= 1 << a->c.q->in[h].style;
            if (a->c.q->in[h].damage > max_dmg) max_dmg = a->c.q->in[h].damage;
        }
    }
    CHECK("Chaos Elemental uses all 3 styles (melee/ranged/magic) with max <= 28",
          (seen_style & ((1 << ATTACK_STYLE_MELEE) | (1 << ATTACK_STYLE_RANGED) | (1 << ATTACK_STYLE_MAGIC))) ==
              ((1 << ATTACK_STYLE_MELEE) | (1 << ATTACK_STYLE_RANGED) | (1 << ATTACK_STYLE_MAGIC)) &&
          max_dmg > 0 && max_dmg <= 28);
    CHECK("Chaos Elemental teleports target (Confusion)", teleports > 0);
    CHECK("Chaos Elemental Madness cannot disarm with full inventory", full_disarms == 0);

    /* Free slot allows Madness to unequip worn item into inventory */
    osrs_obj_inv_clear(&a->inv);
    int disarmed = 0;
    for (int k = 0; k < 80 && !disarmed; k++) {
        w->tick++;
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->c.in_n = 0;
        world_agent_place(w, 0, n->x - 4, n->y, n->plane);
        world_npc_attack(w, ce, 0, ATTACK_STYLE_MAGIC);
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE || a->worn.obj[OSRS_WEARPOS_HAT] == OSRS_OBJ_NONE) disarmed = 1;
    }
    CHECK("Chaos Elemental Madness unequips worn item into free inventory slot",
          disarmed && (osrs_obj_inv_count(&a->inv, whip) == 1 || osrs_obj_inv_count(&a->inv, helm) == 1));

    /* Protection prayer blocks matching Discord style */
    int prayed_magic_dmg = 0, unprayed_other_dmg = 0;
    for (int k = 0; k < 120; k++) {
        w->tick++;
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->c.in_n = 0;
        a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
        world_agent_place(w, 0, n->x - 4, n->y, n->plane);
        world_npc_attack(w, ce, 0, ATTACK_STYLE_MAGIC);
        for (int h = 0; h < a->c.in_n; h++) {
            if (a->c.q->in[h].style == ATTACK_STYLE_MAGIC) prayed_magic_dmg += a->c.q->in[h].damage;
            else unprayed_other_dmg += a->c.q->in[h].damage;
        }
    }
    CHECK("Chaos Elemental Protect from Magic blocks magic Discord hits while melee/ranged still hit",
          prayed_magic_dmg == 0 && unprayed_other_dmg > 0);
    world_destroy(w);

    /* Multi-agent fight + top-DPS world_hero loot credit */
    w = world_create(S, 102, 2);
    ce = spawn_of_id(WORLD_NPC_CHAOS_ELEMENTAL);
    n = &w->npcs[ce];
    levels(w, 0, 60, 60, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("bronze_sword"), w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    w->agents[1].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = whip, w->agents[1].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        osrs_obj_inv_add(&w->agents[0].inv, food, 1);
        osrs_obj_inv_add(&w->agents[1].inv, food, 1);
    }
    world_agent_place(w, 0, n->x - 1, n->y, n->plane);
    world_agent_place(w, 1, n->x + n->size, n->y, n->plane);
    w->agents[0].c.auto_retaliate = 0;
    w->agents[1].c.auto_retaliate = 0;
    for (int t = 0; t < 1200 && w->npcs[ce].mode != WORLD_NPC_DEAD; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        if (w->agents[0].ix.kind == WORLD_TARGET_NONE) IN[0] = click_npc(w, ce);
        if (w->agents[1].ix.kind == WORLD_TARGET_NONE) IN[1] = click_npc(w, ce);
        step(w);
    }
    int hero1_drops = 0;
    for (uint32_t o = 0; o < w->obj_used; o++)
        if (w->objs[o].obj != OSRS_OBJ_NONE && w->objs[o].owner == 1) hero1_drops++;
    CHECK("Chaos Elemental multi-agent kill credits top-DPS hero and drops loot for hero",
          w->npcs[ce].mode == WORLD_NPC_DEAD && w->tally[1].kills == 1 && w->tally[0].kills == 0 && hero1_drops > 0);
    world_destroy(w);
}

static void test_chaos_fanatic(void) {
    World* w = world_create(S, 103, 1);
    uint32_t cf = spawn_of_id(WORLD_NPC_CHAOS_FANATIC);
    const WorldNpc* n = &w->npcs[cf];
    CHECK("Chaos Fanatic spawns in Wilderness", (world_area_at(w, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS) != 0);

    WorldAgent* a = &w->agents[0];
    levels(w, 0, 99, 99, 1, 99);
    world_agent_place(w, 0, n->x + 3, n->y, n->plane);
    uint16_t whip = obj_named("abyssal_whip"), food = obj_named("shark");
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = whip, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;

    /* Attacks 1..4 with Protect from Magic: standard magic hits blocked; attack 5 spawns 3 explosive orbs */
    a->c.prayers = a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    int std_prayed_dmg = 0;
    for (int k = 0; k < 4; k++) {
        w->tick++;
        a->c.in_n = 0;
        world_npc_attack(w, cf, 0, ATTACK_STYLE_MAGIC);
        for (int h = 0; h < a->c.in_n; h++) std_prayed_dmg += a->c.q->in[h].damage;
    }
    CHECK("Chaos Fanatic Protect from Magic blocks primary magic attacks", std_prayed_dmg == 0 && w->combat.boss_blast_n == 0);

    /* 5th attack launches 3 explosive green orbs; staying on tile takes typeless damage through Protect from Magic */
    a->c.auto_retaliate = 0;
    a->c.in_n = 0;
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    world_npc_attack(w, cf, 0, ATTACK_STYLE_MAGIC);
    CHECK("Chaos Fanatic 5th attack queues 3 explosive orbs", w->combat.boss_blast_n == 3);
    int hp_before = a->p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 4; t++) {
        w->combat.npc[cf].action_clock = w->tick + 100;
        step(w);
    }
    int stayed_dmg = hp_before - a->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("Chaos Fanatic explosive orb hits stationary agent through Protect from Magic (1..31)",
          stayed_dmg >= 1 && stayed_dmg <= WORLD_FANATIC_MAX && w->combat.boss_blast_n == 0);

    /* Dodge test: trigger next special and move 4 tiles away before landing -> 0 damage */
    w->combat.boss_attacks[0] = 4;
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    a->c.in_n = 0;
    world_agent_place(w, 0, n->x + 3, n->y, n->plane);
    world_npc_attack(w, cf, 0, ATTACK_STYLE_MAGIC);
    CHECK("Chaos Fanatic queues 3 explosive orbs for dodge test", w->combat.boss_blast_n == 3);
    world_agent_place(w, 0, n->x + 7, n->y, n->plane);
    for (int t = 0; t < 4; t++) {
        w->combat.npc[cf].action_clock = w->tick + 100;
        step(w);
    }
    CHECK("Chaos Fanatic explosive orb avoided by moving off targeted tiles", a->p.current[OSRS_SKILL_HITPOINTS] == 99);

    /* Disarm test: free slot vs full inventory */
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = whip, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    osrs_obj_inv_clear(&a->inv);
    int disarmed = 0;
    for (int k = 0; k < 60 && !disarmed; k++) {
        w->tick++;
        w->combat.boss_attacks[0] = 0;
        a->c.in_n = 0;
        world_npc_attack(w, cf, 0, ATTACK_STYLE_MAGIC);
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) disarmed = 1;
    }
    CHECK("Chaos Fanatic disarms worn item when inventory has free space", disarmed && osrs_obj_inv_count(&a->inv, whip) == 1);

    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = whip, a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    osrs_obj_inv_clear(&a->inv);
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) osrs_obj_inv_add(&a->inv, food, 1);
    int full_disarm = 0;
    for (int k = 0; k < 60; k++) {
        w->tick++;
        w->combat.boss_attacks[0] = 0;
        a->c.in_n = 0;
        world_npc_attack(w, cf, 0, ATTACK_STYLE_MAGIC);
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) full_disarm = 1;
    }
    CHECK("Chaos Fanatic cannot disarm when inventory is full", !full_disarm);
    world_destroy(w);
}

static void test_archaeologist_boss(uint16_t npc_id, const char* label, int melee_max, int ranged_max, int blast_max) {
    World* w = world_create(S, 104 + npc_id, 1);
    uint32_t boss = spawn_of_id(npc_id);
    const WorldNpc* n = &w->npcs[boss];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[w->combat.npc[boss].def];
    WorldAgent* a = &w->agents[0];
    levels(w, 0, 99, 99, 1, 99);
    int slot_idx = npc_id == WORLD_NPC_DERANGED_ARCH ? 2 : 1;

    /* Adjacent -> melee style, blocked by Protect from Melee, max <= melee_max */
    place_beside(w, 0, boss);
    CHECK(label, world_npc_fight_style(w, n, a, d) == ATTACK_STYLE_MELEE);
    int m_max = 0, m_prayed = 0;
    for (int k = 0; k < 40; k++) {
        w->tick++;
        w->combat.boss_attacks[slot_idx] = 0;
        a->c.in_n = 0;
        a->c.prayers_on = 0;
        world_npc_attack(w, boss, 0, ATTACK_STYLE_MELEE);
        if (a->c.in_n && a->c.q->in[0].damage > m_max) m_max = a->c.q->in[0].damage;
        a->c.in_n = 0;
        a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
        w->combat.boss_attacks[slot_idx] = 0;
        world_npc_attack(w, boss, 0, ATTACK_STYLE_MELEE);
        if (a->c.in_n) m_prayed += a->c.q->in[0].damage;
    }
    CHECK("archaeologist melee hits <= melee_max and blocked by Protect from Melee", m_max > 0 && m_max <= melee_max && m_prayed == 0);

    /* At range -> ranged style, blocked by Protect from Missiles, max <= ranged_max */
    uint32_t rx = n->x, ry = n->y;
    for (int dx = -4; dx <= 4; dx++)
        if (abs(dx) >= 3 && world_boss_walkable(w, (uint32_t)((int)n->x + dx), n->y, n->plane) &&
            world_line_of_sight(w, n->plane, (int)n->x + dx, n->y, n->x, n->y, n->size, n->size)) {
            rx = (uint32_t)((int)n->x + dx);
            break;
        }
    world_agent_place(w, 0, rx, ry, n->plane);
    CHECK("archaeologist uses ranged at distance", world_npc_fight_style(w, n, a, d) == ATTACK_STYLE_RANGED);
    int r_max = 0, r_prayed = 0;
    for (int k = 0; k < 40; k++) {
        w->tick++;
        w->combat.boss_attacks[slot_idx] = 0;
        a->c.in_n = 0;
        a->c.prayers_on = 0;
        world_npc_attack(w, boss, 0, ATTACK_STYLE_RANGED);
        if (a->c.in_n && a->c.q->in[0].damage > r_max) r_max = a->c.q->in[0].damage;
        a->c.in_n = 0;
        a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES);
        w->combat.boss_attacks[slot_idx] = 0;
        world_npc_attack(w, boss, 0, ATTACK_STYLE_RANGED);
        if (a->c.in_n) r_prayed += a->c.q->in[0].damage;
    }
    CHECK("archaeologist ranged hits <= ranged_max and blocked by Protect from Missiles", r_max > 0 && r_max <= ranged_max && r_prayed == 0);

    /* Explosive book special: staying takes typeless damage + spawns 2 secondary bounce books; moving away takes 0 */
    a->c.auto_retaliate = 0;
    w->combat.boss_attacks[slot_idx] = 4;
    a->c.prayers = a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES);
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    a->c.in_n = 0;
    world_npc_attack(w, boss, 0, ATTACK_STYLE_RANGED);
    CHECK("archaeologist 5th attack queues 3 explosive books", w->combat.boss_blast_n == 3);
    int saw_bounce = 0;
    for (int t = 0; t < 3; t++) {
        w->combat.npc[boss].action_clock = w->tick + 100;
        step(w);
    }
    if (w->combat.boss_blast_n == 2) saw_bounce = 1;
    int dmg_stay = 99 - a->p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 3; t++) {
        w->combat.npc[boss].action_clock = w->tick + 100;
        step(w);
    }
    CHECK("archaeologist book special hits stationary agent through prayer and spawns 2 bounce books",
          dmg_stay >= 1 && dmg_stay <= blast_max && saw_bounce && w->combat.boss_blast_n == 0);

    /* Move off targeted tiles -> 0 damage */
    w->combat.boss_attacks[slot_idx] = 4;
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    a->c.in_n = 0;
    world_agent_place(w, 0, rx, ry, n->plane);
    world_npc_attack(w, boss, 0, ATTACK_STYLE_RANGED);
    uint32_t safe_x = rx, safe_y = ry;
    for (int dy = -6; dy <= 6; dy++)
        for (int dx = -6; dx <= 6; dx++)
            if (world_cheb(0, 0, dx, dy) >= 4 && world_boss_walkable(w, (uint32_t)((int)rx + dx), (uint32_t)((int)ry + dy), n->plane))
                safe_x = (uint32_t)((int)rx + dx), safe_y = (uint32_t)((int)ry + dy);
    world_agent_place(w, 0, safe_x, safe_y, n->plane);
    for (int t = 0; t < 6; t++) {
        w->combat.npc[boss].action_clock = w->tick + 100;
        step(w);
    }
    CHECK("archaeologist book special dodged cleanly when agent moves away", a->p.current[OSRS_SKILL_HITPOINTS] == 99);
    world_destroy(w);
}

static void test_scorpia(void) {
    World* w = world_create(S, 108, 2);
    uint32_t sc = spawn_of_id(WORLD_NPC_SCORPIA);
    const WorldNpc* n = &w->npcs[sc];
    uint32_t area = world_area_at(w, n->x, n->y, n->plane);
    CHECK("Scorpia spawns in multi-combat Wilderness Scorpion Pit cave",
          (area & OSRS_WORLD_AREA_WILDERNESS) != 0 && (area & OSRS_WORLD_AREA_MULTI) != 0);

    WorldAgent* a = &w->agents[0];
    levels(w, 0, 99, 99, 1, 99);
    world_skill_set_level(&a->p, OSRS_SKILL_PRAYER, 50);
    place_beside(w, 0, sc);

    /* Unprayed melee inflicts poison starting at 20, max hit <= 16 */
    int max_dmg = 0, poisoned20 = 0;
    for (int k = 0; k < 40; k++) {
        w->tick++;
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->c.in_n = 0;
        a->c.prayers_on = 0;
        world_npc_attack(w, sc, 0, ATTACK_STYLE_MELEE);
        if (a->c.in_n && a->c.q->in[0].damage > max_dmg) max_dmg = a->c.q->in[0].damage;
        if (a->c.toxin == WORLD_TOXIN_POISON && osrs_poison_damage(a->c.toxin_level) == 20) poisoned20 = 1;
    }
    CHECK("Scorpia melee max <= 16 and inflicts poison 20", max_dmg > 0 && max_dmg <= 16 && poisoned20);

    /* Protect from Melee blocks melee damage and drains 2 Prayer points per attack */
    a->c.prayers = a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    a->p.current[OSRS_SKILL_PRAYER] = 50;
    a->c.in_n = 0;
    world_npc_attack(w, sc, 0, ATTACK_STYLE_MELEE);
    CHECK("Scorpia Protect from Melee blocks damage and drains 2 prayer",
          a->c.in_n == 1 && a->c.q->in[0].damage == 0 && a->p.current[OSRS_SKILL_PRAYER] == 48);

    /* <50% HP summons 2 guardians that heal +8 each every 3 ticks; luring Scorpia away stops healing & despawns them after 25 ticks */
    w->combat.npc[sc].hp = 105;
    w->combat.npc[sc].hp_tick = w->tick;
    world_out_hit(w, 0, WORLD_HIT_NPC, sc, w->tick + 1, 20);
    w->combat.npc[sc].action_clock = w->tick + 200;
    step(w);
    CHECK("Scorpia dropping below 50% HP summons 2 guardians",
          w->combat.npc[sc].hp == 85 && w->combat.scorpia.summoned == 1 && w->combat.scorpia.active == 3);
    for (int t = 0; t < 6; t++) {
        w->combat.npc[sc].action_clock = w->tick + 200;
        w->npcs[sc].mode = WORLD_NPC_WANDER;
        w->npcs[sc].next_roll = w->tick + 200;
        step(w);
    }
    CHECK("Scorpia guardians heal +16 every 3 ticks (+32 over 6 ticks)", w->combat.npc[sc].hp == 117);

    /* Lure Scorpia > 3 tiles away from guardians: no more healing, despawn after 25 ticks */
    world_npc_move_to(w, &w->npcs[sc], n->x, n->y + 8, n->plane);
    w->npcs[sc].dest_x = w->npcs[sc].x, w->npcs[sc].dest_y = w->npcs[sc].y;
    uint16_t hp_after_lure = w->combat.npc[sc].hp;
    for (int t = 0; t < 26; t++) {
        w->combat.npc[sc].action_clock = w->tick + 200;
        w->npcs[sc].mode = WORLD_NPC_WANDER;
        w->npcs[sc].next_roll = w->tick + 200;
        w->npcs[sc].last_move = w->tick;
        step(w);
    }
    CHECK("Scorpia guardians stop healing when lured away and despawn after 25 ticks",
          w->combat.npc[sc].hp == hp_after_lure && w->combat.scorpia.active == 0 && w->combat.scorpia.summoned == 1);
    world_destroy(w);

    /* Multi-agent Scorpia fight + top-DPS world_hero loot credit + guardian reset on death */
    w = world_create(S, 109, 2);
    sc = spawn_of_id(WORLD_NPC_SCORPIA);
    n = &w->npcs[sc];
    levels(w, 0, 60, 60, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    w->agents[0].c.auto_retaliate = 0;
    w->agents[1].c.auto_retaliate = 0;
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("bronze_sword"), w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    w->agents[1].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip"), w->agents[1].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    world_agent_place(w, 0, n->x - 1, n->y, n->plane);
    world_agent_place(w, 1, n->x + n->size, n->y, n->plane);
    for (int t = 0; t < 1500 && w->npcs[sc].mode != WORLD_NPC_DEAD; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[0].c.toxin = 0, w->agents[1].c.toxin = 0;
        if (w->agents[0].ix.kind == WORLD_TARGET_NONE) IN[0] = click_npc(w, sc);
        if (w->agents[1].ix.kind == WORLD_TARGET_NONE) IN[1] = click_npc(w, sc);
        /* Lure guardians away once summoned so agents finish her cleanly */
        if (w->combat.scorpia.active) w->combat.scorpia.gx[0] = w->combat.scorpia.gx[1] = 0;
        step(w);
    }
    int sc_drops = 0;
    for (uint32_t o = 0; o < w->obj_used; o++)
        if (w->objs[o].obj != OSRS_OBJ_NONE && w->objs[o].owner == 1) sc_drops++;
    CHECK("Scorpia multi-agent kill credits top-DPS hero, drops loot, and resets guardian state",
          w->npcs[sc].mode == WORLD_NPC_DEAD && w->tally[1].kills == 1 && w->tally[0].kills == 0 && sc_drops > 0 &&
          w->combat.scorpia.summoned == 0 && w->combat.scorpia.active == 0);
    world_destroy(w);
}

static int loot_owned_at(const World* w, uint32_t tile, uint32_t owner) {
    int count = 0;
    for (int i = 0; i < WORLD_OBJ_CAP; i++)
        if (w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].tile == tile && w->objs[i].owner == owner) count++;
    return count;
}

static void set_prayer(WorldAgent* a, uint32_t bits) {
    world_prayers_set(a, bits);
    a->c.prayers_on = bits;
}

static void test_sarachnis(void) {
    printf("-- Sarachnis (Forthos Dungeon multi-agent boss)\n");
    uint32_t npc = spawn_named("Sarachnis", 1840, 9900, 0);
    World* w = world_create(S, 101, 2);
    levels(w, 0, 99, 99, 1, 99);
    levels(w, 1, 99, 99, 1, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    world_skill_set_level(&w->agents[1].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    w->agents[1].c.auto_retaliate = 0;
    world_agent_place(w, 0, 1839, 9902, 0);
    world_agent_place(w, 1, 1849, 9906, 0);
    w->agents[1].worn.obj[OSRS_WEARPOS_FEET] = WORLD_OBJ_ARANEA_BOOTS;
    w->agents[1].worn.count[OSRS_WEARPOS_FEET] = 1;
    w->npcs[npc].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, npc);
    w->combat.npc[npc].target = 0;
    w->combat.npc[npc].hp = 300;
    w->combat.npc[npc].hp_tick = w->tick;
    int melee_healed = 0;
    for (int t = 0; t < 20 && !melee_healed; t++) {
        uint16_t before = w->combat.npc[npc].hp;
        w->combat.boss[WORLD_BOSS_SARACHNIS].attacks = 0;
        step(w);
        if (w->combat.npc[npc].hp == before + 5) melee_healed = 1;
    }
    CHECK("Sarachnis: unprayed melee hit heals +5 HP", melee_healed);

    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    w->agents[0].c.in_n = 0;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->combat.npc[npc].hp = 300;
    w->combat.boss[WORLD_BOSS_SARACHNIS].attacks = 0;
    int dmg_prayed_melee = 0;
    uint16_t hp_before = w->combat.npc[npc].hp;
    for (int t = 0; t < 10; t++) {
        step(w);
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99) dmg_prayed_melee = 1;
    }
    CHECK("Sarachnis: Protect from Melee blocks damage and heal", !dmg_prayed_melee && w->combat.npc[npc].hp == hp_before);

    set_prayer(&w->agents[0], 0);
    set_prayer(&w->agents[1], 0);
    world_agent_place(w, 0, 1833, 9906, 0);
    w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
    w->combat.npc[npc].hp = 300;
    int ranged_healed = 0, hit0 = 0, hit1 = 0;
    for (int t = 0; t < 24 && (!ranged_healed || !hit0 || !hit1); t++) {
        uint16_t b_hp = w->combat.npc[npc].hp;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->combat.boss[WORLD_BOSS_SARACHNIS].attacks = 0;
        step(w);
        if (w->combat.npc[npc].hp >= b_hp + 10) ranged_healed = 1;
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99) hit0 = 1;
        if (w->agents[1].p.current[OSRS_SKILL_HITPOINTS] < 99) hit1 = 1;
    }
    CHECK("Sarachnis: unprayed ranged hits all crypt agents and heals +10", ranged_healed && hit0 && hit1);

    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES));
    set_prayer(&w->agents[1], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES));
    w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->combat.npc[npc].hp = 300;
    w->combat.boss[WORLD_BOSS_SARACHNIS].attacks = 0;
    uint16_t ox = w->npcs[npc].x, oy = w->npcs[npc].y;
    int bound0 = 0, bound1 = 0, moved = 0;
    for (int t = 0; t < 30; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (w->agents[0].frozen_until > w->tick) bound0 = 1;
        if (w->agents[1].frozen_until > w->tick) bound1 = 1;
        if (w->npcs[npc].x != ox || w->npcs[npc].y != oy) moved = 1;
    }
    CHECK("Sarachnis: 4th attack binds bare agent, Aranea boots immune, boss repositions", bound0 && !bound1 && moved);

    w->combat.npc[npc].hp = 250;
    w->combat.npc[npc].hp_tick = w->tick;
    step(w);
    CHECK("Sarachnis: spawns activate below 66% HP", w->combat.boss[WORLD_BOSS_SARACHNIS].minions >= 1);

    levels(w, 0, 10, 10, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    w->agents[1].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("sarachnis_cudgel");
    w->agents[1].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    set_prayer(&w->agents[1], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    w->combat.npc[npc].hp = 40;
    w->combat.npc[npc].hp_tick = w->tick;
    w->combat.boss[WORLD_BOSS_SARACHNIS].attacks = 0;
    world_hero_release(w, npc);
    world_hero_add(w, npc, 0, 5);
    world_hero_add(w, npc, 1, 50);
    place_beside(w, 0, npc);
    place_beside(w, 1, npc);
    IN[0] = click_npc(w, npc);
    IN[1] = click_npc(w, npc);
    uint32_t death_tile = 0;
    for (int t = 0; t < 120 && w->npcs[npc].mode != WORLD_NPC_DEAD; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        if (w->npcs[npc].mode == WORLD_NPC_DYING && !death_tile)
            death_tile = osrs_world_pack_tile(w->npcs[npc].x, w->npcs[npc].y, w->npcs[npc].plane);
        step(w);
    }
    CHECK("Sarachnis: multi-agent top-DPS loot to agent 1 and state reset",
          w->npcs[npc].mode == WORLD_NPC_DEAD && w->tally[1].kills == 1 && w->tally[0].kills == 0 &&
              loot_owned_at(w, death_tile, 1) > 0 && w->combat.boss[WORLD_BOSS_SARACHNIS].minions == 0);
    world_destroy(w);
}

static void test_callisto_artio(void) {
    printf("-- Callisto & Artio (Wilderness bear bosses)\n");
    uint32_t cal = spawn_named("Callisto", 3359, 10328, 0);
    World* w = world_create(S, 202, 2);
    levels(w, 0, 99, 99, 1, 99);
    levels(w, 1, 99, 99, 1, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    world_skill_set_level(&w->agents[1].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    w->agents[1].c.auto_retaliate = 0;
    world_agent_place(w, 0, 3358, 10330, 0);
    world_agent_place(w, 1, 3358, 10329, 0);
    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
    w->npcs[cal].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, cal);
    w->combat.npc[cal].target = 0;
    w->combat.npc[cal].action_clock = w->tick + 1;
    int melee_half_hit = 0, splash_hit = 0;
    for (int t = 0; t < 20 && (!melee_half_hit || !splash_hit); t++) {
        w->combat.boss[WORLD_BOSS_CALLISTO].attacks = 0;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        int d0 = 99 - w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
        int d1 = 99 - w->agents[1].p.current[OSRS_SKILL_HITPOINTS];
        if (d0 >= 17 && d0 <= 27) melee_half_hit = 1;
        if (d1 >= 35 && d1 <= 55) splash_hit = 1;
    }
    CHECK("Callisto: melee min 35..55, 50% with Protect Melee, splashes adjacent", melee_half_hit && splash_hit);

    world_agent_place(w, 0, 3356, 10332, 0);
    world_agent_place(w, 1, 3363, 10334, 0);
    set_prayer(&w->agents[0], 0);
    set_prayer(&w->agents[1], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    w->agents[0].ix = (WorldTarget){.handle = cal, .kind = WORLD_TARGET_NPC, .op = 2};
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->combat.boss[WORLD_BOSS_CALLISTO].attacks = 3;
    w->combat.npc[cal].action_clock = w->tick + 1;
    int x0 = w->agents[0].p.x, y0 = w->agents[0].p.y;
    step(w);
    step(w);
    int knocked = (w->agents[0].p.x != x0 || w->agents[0].p.y != y0) &&
                  !(osrs_world_flags(S, (uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, 0) & OSRS_WORLD_FLOOR_BLOCKED);
    CHECK("Callisto: magic knockback moves to walkable tile, breaks lock, damages",
          knocked && w->agents[0].ix.kind == WORLD_TARGET_NONE && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99);

    world_agent_place(w, 0, 3356, 10332, 0);
    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->combat.boss[WORLD_BOSS_CALLISTO].attacks = 3;
    w->combat.npc[cal].action_clock = w->tick + 1;
    step(w);
    step(w);
    CHECK("Callisto: Protect from Magic blocks knockback and damage",
          w->agents[0].p.x == 3356 && w->agents[0].p.y == 10332 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);

    w->combat.npc[cal].hp = 650;
    w->combat.npc[cal].hp_tick = w->tick;
    step(w);
    int traps_n = w->combat.boss_hazards_n;
    CHECK("Callisto: deploys bear traps at 66% HP", traps_n >= 4);
    uint16_t tx = w->combat.boss_hazards[0].x, ty = w->combat.boss_hazards[0].y;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].frozen_until = 0;
    world_agent_place(w, 0, tx, ty, 0);
    step(w);
    CHECK("Callisto: stepping on bear trap damages, binds, and consumes trap",
          w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99 && w->agents[0].frozen_until > w->tick && w->combat.boss_hazards_n < traps_n);

    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->combat.npc[cal].hp = 30;
    world_hero_release(w, cal);
    world_hero_add(w, cal, 0, 10);
    world_hero_add(w, cal, 1, 100);
    w->agents[1].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    w->agents[1].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    place_beside(w, 1, cal);
    IN[1] = click_npc(w, cal);
    uint32_t cal_tile = 0;
    for (int t = 0; t < 40 && w->npcs[cal].mode != WORLD_NPC_DEAD; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        if (w->npcs[cal].mode == WORLD_NPC_DYING && !cal_tile)
            cal_tile = osrs_world_pack_tile(w->npcs[cal].x, w->npcs[cal].y, w->npcs[cal].plane);
        step(w);
    }
    CHECK("Callisto: multi-agent top-DPS loot to agent 1 and traps cleared",
          w->npcs[cal].mode == WORLD_NPC_DEAD && w->tally[1].kills == 1 && loot_owned_at(w, cal_tile, 1) > 0 && w->combat.boss_hazards_n == 0);
    world_destroy(w);

    uint32_t art = spawn_named("Artio", 1756, 11538, 0);
    w = world_create(S, 203, 1);
    levels(w, 0, 99, 99, 1, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    world_agent_place(w, 0, 1759, 11548, 0);
    w->npcs[art].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, art);
    w->combat.npc[art].target = 0;
    w->combat.npc[art].frozen_until = w->tick + 50;
    w->npcs[art].flags |= WORLD_NPC_FROZEN;
    w->combat.npc[art].action_clock = w->tick + 1;
    int art_ranged = 0;
    for (int t = 0; t < 20 && !art_ranged; t++) {
        w->combat.boss[WORLD_BOSS_ARTIO].attacks = 0;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (w->agents[0].p.current[OSRS_SKILL_HITPOINTS] < 99) art_ranged = 1;
    }
    CHECK("Artio: ranged shockwave reaches across den when frozen", art_ranged);
    w->combat.npc[art].hp = 290;
    w->combat.npc[art].hp_tick = w->tick;
    step(w);
    CHECK("Artio: unfreezes and deploys bear traps at 66% HP", !(w->npcs[art].flags & WORLD_NPC_FROZEN) && w->combat.boss_hazards_n >= 4);
    world_destroy(w);
}

static void test_venenatis_spindel(void) {
    printf("-- Venenatis & Spindel (Wilderness spider bosses)\n");
    uint32_t ven = spawn_named("Venenatis", 3421, 10202, 2);
    World* w = world_create(S, 303, 2);
    levels(w, 0, 99, 99, 1, 99);
    levels(w, 1, 99, 99, 1, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    world_skill_set_level(&w->agents[1].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    w->agents[1].c.auto_retaliate = 0;
    world_agent_place(w, 0, 3420, 10203, 2);
    world_agent_place(w, 1, 3427, 10209, 2);
    w->npcs[ven].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, ven);
    w->combat.npc[ven].target = 0;
    w->combat.npc[ven].action_clock = w->tick + 1;
    int poisoned = 0;
    for (int t = 0; t < 16 && !poisoned; t++) {
        w->combat.boss[WORLD_BOSS_VENENATIS].attacks = 1;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
        if (w->agents[0].c.toxin) poisoned = 1;
    }
    CHECK("Venenatis: adjacent melee attack applies poison", poisoned);

    w->agents[0].c.toxin = 0;
    w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    w->combat.boss[WORLD_BOSS_VENENATIS].attacks = 0;
    w->combat.npc[ven].action_clock = w->tick + 1;
    for (int t = 0; t < 10; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w);
    }
    CHECK("Venenatis: cycle 0 spiderlings drain prayer", w->agents[0].p.current[OSRS_SKILL_PRAYER] < 99);

    world_agent_place(w, 0, 3423, 10210, 2);
    world_agent_place(w, 1, 3416, 10196, 2);
    w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
    w->agents[0].c.toxin = w->agents[1].c.toxin = 0;
    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    set_prayer(&w->agents[1], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    w->agents[0].p.run_energy = OSRS_RUN_ENERGY_FULL;
    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[1].p.current[OSRS_SKILL_PRAYER] = 99;
    w->agents[1].p.run_energy = OSRS_RUN_ENERGY_FULL;
    w->combat.boss[WORLD_BOSS_VENENATIS].attacks = 10;
    w->combat.boss[WORLD_BOSS_VENENATIS].minions = 0;
    w->combat.npc[ven].action_clock = w->tick + 1;
    step(w);
    int web_spawned = w->combat.boss_hazards_n == 1 && w->combat.boss_hazards[0].kind == WORLD_HAZARD_STICKY_WEB;
    int hp_in_web = w->agents[0].p.current[OSRS_SKILL_HITPOINTS];
    int pr_in_web = w->agents[0].p.current[OSRS_SKILL_PRAYER];
    int run_in_web = w->agents[0].p.run_energy;
    int hp_off_web = w->agents[1].p.current[OSRS_SKILL_HITPOINTS];
    CHECK("Venenatis: sticky web hits/drains standing agent while off-web agent safe",
          web_spawned && hp_in_web == 96 && pr_in_web <= 96 && run_in_web < OSRS_RUN_ENERGY_FULL && hp_off_web == 99);

    world_agent_place(w, 0, 3416, 10196, 2);
    w->agents[0].c.in_n = 0;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    w->combat.npc[ven].action_clock = w->tick + 20;
    for (int t = 0; t < 4; t++) step(w);
    CHECK("Venenatis: moving off sticky web avoids further damage", w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 99);

    w->combat.npc[ven].hp = 30;
    w->combat.npc[ven].hp_tick = w->tick;
    world_hero_release(w, ven);
    world_hero_add(w, ven, 0, 10);
    world_hero_add(w, ven, 1, 120);
    w->agents[1].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("sarachnis_cudgel");
    w->agents[1].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    place_beside(w, 1, ven);
    IN[1] = click_npc(w, ven);
    uint32_t ven_tile = 0;
    for (int t = 0; t < 200 && w->npcs[ven].mode != WORLD_NPC_DEAD; t++) {
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        if (w->npcs[ven].mode == WORLD_NPC_DYING && !ven_tile)
            ven_tile = osrs_world_pack_tile(w->npcs[ven].x, w->npcs[ven].y, w->npcs[ven].plane);
        step(w);
    }
    CHECK("Venenatis: multi-agent top-DPS loot to agent 1 and web cleared",
          w->npcs[ven].mode == WORLD_NPC_DEAD && w->tally[1].kills == 1 && loot_owned_at(w, ven_tile, 1) > 0 && w->combat.boss_hazards_n == 0);
    world_destroy(w);

    uint32_t sp = spawn_named("Spindel", 1629, 11546, 2);
    w = world_create(S, 304, 1);
    levels(w, 0, 99, 99, 1, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    world_agent_place(w, 0, 1631, 11554, 2);
    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    w->npcs[sp].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, sp);
    w->combat.npc[sp].target = 0;
    w->combat.boss[WORLD_BOSS_SPINDEL].attacks = 10;
    w->combat.npc[sp].action_clock = w->tick + 1;
    step(w);
    CHECK("Spindel: sticky web deploys on plane 2 and drains standing agent",
          w->combat.boss_hazards_n == 1 && w->combat.boss_hazards[0].plane == 2 && w->agents[0].p.current[OSRS_SKILL_HITPOINTS] == 96);
    uint64_t h1 = world_hash(w);
    world_destroy(w);

    w = world_create(S, 304, 1);
    levels(w, 0, 99, 99, 1, 99);
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_PRAYER, 99);
    w->agents[0].c.auto_retaliate = 0;
    world_agent_place(w, 0, 1631, 11554, 2);
    set_prayer(&w->agents[0], OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    w->npcs[sp].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, sp);
    w->combat.npc[sp].target = 0;
    w->combat.boss[WORLD_BOSS_SPINDEL].attacks = 10;
    w->combat.npc[sp].action_clock = w->tick + 1;
    step(w);
    CHECK("Boss state determinism: identical seed gives identical world_hash", world_hash(w) == h1);
    world_destroy(w);
}

static void test_dagannoth_kings_multi(void) {
    World* w = world_create(S, 31, 2);
    uint32_t rex = spawn_named("Dagannoth Rex", 2913, 4445, 0);
    uint32_t prime = spawn_named("Dagannoth Prime", 2911, 4451, 0);
    uint32_t supreme = spawn_named("Dagannoth Supreme", 2906, 4448, 0);
    uint32_t spino = spawn_named("Spinolyp", 2901, 4436, 0);
    CHECK("DK lair spawns present", rex != WORLD_NONE32 && prime != WORLD_NONE32 && supreme != WORLD_NONE32 && spino != WORLD_NONE32);
    CHECK("DK lair is multi-combat", (world_area_at(w, 2910, 4448, 0) & OSRS_WORLD_AREA_MULTI) != 0);

    for (uint32_t k = 0; k < 2; k++) {
        levels(w, k, 99, 99, 99, 99);
        world_skill_set_level(&w->agents[k].p, OSRS_SKILL_RANGED, 99);
        world_skill_set_level(&w->agents[k].p, OSRS_SKILL_MAGIC, 99);
        world_skill_set_level(&w->agents[k].p, OSRS_SKILL_PRAYER, 99);
    }

    /* Prime 3x3 magic AoE hits both adjacent agents; Protect from Magic blocks it. */
    world_agent_place(w, 0, 2911, 4447, 0);
    world_agent_place(w, 1, 2912, 4447, 0);
    step(w);
    w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
    w->agents[0].c.prayers_on = 0;
    w->agents[1].c.prayers_on = 0;
    int prime_both = 0;
    for (int t = 0; t < 20; t++) {
        w->tick++;
        w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
        world_npc_attack(w, prime, 0, ATTACK_STYLE_MAGIC);
        if (w->agents[0].c.in_n && w->agents[1].c.in_n) prime_both++;
    }
    CHECK("Dagannoth Prime 3x3 magic hits adjacent second agent", prime_both == 20);
    w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
    w->agents[0].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    w->agents[1].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    world_npc_attack(w, prime, 0, ATTACK_STYLE_MAGIC);
    CHECK("Protect from Magic blocks Prime for both agents", w->agents[0].c.q->in[0].damage == 0 && w->agents[1].c.q->in[0].damage == 0);

    /* Supreme 6x6 multi-target ranged hits both nearby agents and can poison. */
    world_agent_place(w, 0, 2906, 4444, 0);
    world_agent_place(w, 1, 2909, 4444, 0);
    w->agents[0].c.prayers_on = w->agents[1].c.prayers_on = 0;
    w->agents[0].c.toxin = w->agents[1].c.toxin = 0;
    int sup_both = 0, sup_poisoned = 0;
    for (int t = 0; t < 40; t++) {
        w->tick++;
        w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
        world_npc_attack(w, supreme, 0, ATTACK_STYLE_RANGED);
        if (w->agents[0].c.in_n && w->agents[1].c.in_n) sup_both++;
        if (w->agents[0].c.toxin || w->agents[1].c.toxin) sup_poisoned = 1;
    }
    CHECK("Dagannoth Supreme 6x6 ranged hits second agent and poisons", sup_both == 40 && sup_poisoned);

    /* Spinolyp: alternates Magic (prayer drain 1 on hit) and Ranged (poison on hit), both vs Ranged defence. */
    world_agent_place(w, 0, 2904, 4440, 0);
    w->agents[0].c.prayers_on = 0;
    w->agents[0].c.toxin = 0;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    w->agents[0].p.current[OSRS_SKILL_DEFENCE] = 1;
    int saw_mag = 0, saw_rng = 0, spino_poison = 0;
    for (int t = 0; t < 80; t++) {
        w->tick++;
        w->agents[0].c.in_n = 0;
        world_npc_attack(w, spino, 0, ATTACK_STYLE_MAGIC);
        if (w->agents[0].c.in_n) {
            if (w->agents[0].c.q->in[0].style == ATTACK_STYLE_MAGIC) saw_mag++;
            if (w->agents[0].c.q->in[0].style == ATTACK_STYLE_RANGED) saw_rng++;
        }
        if (w->agents[0].c.toxin) spino_poison = 1;
    }
    CHECK("Spinolyp uses both Magic and Ranged, drains prayer, and poisons",
          saw_mag > 0 && saw_rng > 0 && w->agents[0].p.current[OSRS_SKILL_PRAYER] < 99 && spino_poison);

    /* Multi-agent top-DPS hero credit on Dagannoth Rex kill. */
    levels(w, 0, 99, 99, 99, 99);
    levels(w, 1, 99, 99, 99, 99);
    world_agent_place(w, 0, w->npcs[rex].x - 1, w->npcs[rex].y, 0);
    world_agent_place(w, 1, w->npcs[rex].x, w->npcs[rex].y - 1, 0);
    w->agents[0].c.prayers = w->agents[0].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    w->agents[1].c.prayers = w->agents[1].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    world_hero_release(w, rex);
    w->combat.npc[rex].hp = 255;
    world_hero_add(w, rex, 0, 80);
    world_hero_add(w, rex, 1, 175);
    CHECK("Rex hero is top-DPS agent 1", world_hero(w, rex) == 1);
    uint32_t kills1 = w->tally[1].kills;
    w->combat.npc[rex].hp_tick = w->tick;
    w->combat.npc[rex].hp = 1;
    world_out_hit(w, 0, WORLD_HIT_NPC, rex, w->tick + 1, 1);
    for (int t = 0; t < 15 && w->npcs[rex].mode != WORLD_NPC_DEAD; t++) step(w);
    CHECK("Rex killed and credited to top-DPS hero (agent 1), not last hitter (agent 0)",
          w->npcs[rex].mode == WORLD_NPC_DEAD && w->tally[1].kills == kills1 + 1);
    world_destroy(w);
}

static void test_crowded_owned_combat(void) {
    World* w = world_create(S, 37, WORLD_MEGA_MAX_AGENTS);
    const OsrsWorldNpcSpawn* cow = &S->npc_spawns[spawn_named("Cow", 3258, 3275, 0)];
    uint32_t last = w->agent_count - 1;
    for (uint32_t k = 0; k < last; k++) world_npc_spawn_owned(w, k, cow->npc, cow->tile);
    uint32_t target = world_npc_spawn_owned(w, last, cow->npc, cow->tile);
    place_beside(w, last, target);
    CHECK("the last owner can target their own NPC but not another player's",
          world_gmaul_target_ready(w, last, WORLD_TARGET_NPC, target) &&
          !world_gmaul_target_ready(w, last, WORLD_TARGET_NPC, target - 1));
    world_npc_owned_leave(w, target);
    uint32_t corp = spawn_named("Corporeal Beast", 2993, 4382, 2);
    for (int t = 0; t < 40 && w->combat.corp_core.npc == WORLD_NONE32; t++) {
        w->tick++;
        world_corp_try_core(w, corp, last);
    }
    CHECK("Corp core reuses a high slot without displacing another player's NPC",
          w->combat.corp_core.npc == target && world_npc_owner(w, target - 1) == last - 1);
    world_destroy(w);
}

static void test_corporeal_beast_multi(void) {
    World* w = world_create(S, 37, 2);
    uint32_t corp = spawn_named("Corporeal Beast", 2993, 4382, 2);
    CHECK("Corporeal Beast spawn present in multi-combat lair",
          corp != WORLD_NONE32 && (world_area_at(w, 2993, 4382, 2) & OSRS_WORLD_AREA_MULTI) != 0);

    for (uint32_t k = 0; k < 2; k++) {
        levels(w, k, 99, 99, 99, 99);
        world_skill_set_level(&w->agents[k].p, OSRS_SKILL_RANGED, 99);
        world_skill_set_level(&w->agents[k].p, OSRS_SKILL_MAGIC, 99);
        world_skill_set_level(&w->agents[k].p, OSRS_SKILL_PRAYER, 99);
    }

    /* Corpbane 50% damage reduction checks: spear/halberd/fang on stab = full, whip/hasta/non-stab = halved. */
    WorldAgent* a0 = &w->agents[0];
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("zamorak_spear");
    CHECK("Zamorakian spear stab is full damage", world_corp_full_melee(a0, MELEE_STYLE_STAB) == 1);
    CHECK("Zamorakian spear slash is halved", world_corp_full_melee(a0, MELEE_STYLE_SLASH) == 0);
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("dragon_halberd");
    CHECK("Dragon halberd stab is full damage", world_corp_full_melee(a0, MELEE_STYLE_STAB) == 1);
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("osmumtens_fang");
    CHECK("Osmumten's fang stab is full damage", world_corp_full_melee(a0, MELEE_STYLE_STAB) == 1);
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("zamorak_hasta");
    CHECK("Zamorakian hasta is halved", world_corp_full_melee(a0, MELEE_STYLE_STAB) == 0);
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    CHECK("Abyssal whip is halved", world_corp_full_melee(a0, MELEE_STYLE_SLASH) == 0);

    /* Empirical attack roll comparison on Corp: spear stab max hit >> whip halved max hit. */
    world_agent_place(w, 0, w->npcs[corp].x - 1, w->npcs[corp].y + 2, 2);
    world_agent_place(w, 1, w->npcs[corp].x - 2, w->npcs[corp].y + 2, 2);
    step(w);
    WorldTarget ct = {.handle = corp, .type = WORLD_NPC_CORPOREAL_BEAST, .kind = WORLD_TARGET_NPC, .op = 2};
    int spear_max = 0, whip_max = 0;
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("zamorak_spear");
    world_set_stance(a0, 0);
    for (int t = 0; t < 60; t++) {
        w->tick++;
        a0->action_delay = 0;
        a0->c.out_n = 0;
        w->combat.npc[corp].hp = 2000;
        world_attack_npc(w, 0, &ct);
        if (a0->c.out_n && a0->c.q->out[0].damage > spear_max) spear_max = a0->c.q->out[0].damage;
    }
    a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("abyssal_whip");
    world_set_stance(a0, 0);
    for (int t = 0; t < 60; t++) {
        w->tick++;
        a0->action_delay = 0;
        a0->c.out_n = 0;
        w->combat.npc[corp].hp = 2000;
        world_attack_npc(w, 0, &ct);
        if (a0->c.out_n && a0->c.q->out[0].damage > whip_max) whip_max = a0->c.q->out[0].damage;
    }
    CHECK("Zamorakian spear stab hits much harder than halved whip on Corp", spear_max >= 20 && whip_max <= 16 && spear_max > whip_max);

    /* Corp attacks: melee blocked by Protect from Melee, magic reduced 1/3 by Protect from Magic, stat drain, AoE splash hitting both agents. */
    world_agent_place(w, 0, w->npcs[corp].x - 1, w->npcs[corp].y + 2, 2);
    world_agent_place(w, 1, w->npcs[corp].x - 1, w->npcs[corp].y + 3, 2);
    w->agents[0].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    w->agents[1].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    w->agents[0].p.current[OSRS_SKILL_DEFENCE] = 1;
    w->agents[0].p.current[OSRS_SKILL_MAGIC] = 99;
    w->agents[0].p.current[OSRS_SKILL_PRAYER] = 99;
    w->combat.npc[corp].hp = 1500;
    int saw_aoe_agent1 = 0, saw_mag_prayed = 0, max_mag_prayed = 0, saw_drain = 0, saw_heal = 0;
    for (int t = 0; t < 120; t++) {
        w->tick++;
        w->agents[0].c.in_n = w->agents[1].c.in_n = 0;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
        int m0 = w->agents[0].p.current[OSRS_SKILL_MAGIC], p0 = w->agents[0].p.current[OSRS_SKILL_PRAYER];
        uint16_t bhp = w->combat.npc[corp].hp;
        world_corp_attack(w, corp, 0);
        if (w->agents[1].c.in_n > 0) saw_aoe_agent1 = 1;
        for (int h = 0; h < w->agents[0].c.in_n; h++) {
            if (w->agents[0].c.q->in[h].style == ATTACK_STYLE_MAGIC && w->agents[0].c.q->in[h].damage > 0) {
                saw_mag_prayed = 1;
                if (w->agents[0].c.q->in[h].damage > max_mag_prayed) max_mag_prayed = w->agents[0].c.q->in[h].damage;
            }
        }
        if (w->agents[0].p.current[OSRS_SKILL_MAGIC] < m0 || w->agents[0].p.current[OSRS_SKILL_PRAYER] < p0) saw_drain = 1;
        if (w->combat.npc[corp].hp > bhp) saw_heal = 1;
    }
    CHECK("Corp Protect from Magic reduces magic by 1/3 (max <= 43), AoE hits 2nd agent, stat drain + heal work",
          saw_mag_prayed && max_mag_prayed <= 43 && saw_aoe_agent1 && saw_drain && saw_heal);

    /* Stomp underneath Corp: deals 30-51 damage bypassing Protect from Melee on tick % 7 == 0. */
    world_agent_place(w, 0, w->npcs[corp].x + 2, w->npcs[corp].y + 2, 2);
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->agents[0].c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE);
    w->agents[0].c.in_n = 0;
    while (w->tick % 7 != 0) w->tick++;
    world_corp_tick(w, corp);
    CHECK("Corp stomp deals 30-51 damage underneath bypassing protection prayer",
          w->agents[0].c.in_n == 1 && w->agents[0].c.q->in[0].damage >= 30 && w->agents[0].c.q->in[0].damage <= 51);

    /* Dark Energy Core: spawns below 1000 HP, drains adjacent player + heals Corp, leaps to remote player, attackable by agent 1. */
    world_agent_place(w, 0, w->npcs[corp].x - 2, w->npcs[corp].y + 2, 2);
    world_agent_place(w, 1, w->npcs[corp].x + 7, w->npcs[corp].y + 4, 2);
    w->combat.npc[corp].hp = 900;
    for (int t = 0; t < 40 && w->combat.corp_core.npc == WORLD_NONE32; t++) {
        w->tick++;
        world_corp_try_core(w, corp, 0);
    }
    uint32_t core = w->combat.corp_core.npc;
    CHECK("Dark energy core spawns and is attackable by both agents",
          core != WORLD_NONE32 && world_npc_for(w, core, 0) && world_npc_for(w, core, 1));
    w->agents[0].c.in_n = 0;
    w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->tick = w->combat.corp_core.next_tick;
    uint16_t corp_before_core = w->combat.npc[corp].hp;
    world_corp_core_turn(w, core);
    CHECK("Dark energy core drains 5-13 HP from adjacent agent and heals Corp",
          w->agents[0].c.in_n == 1 && w->agents[0].c.q->in[0].damage >= 5 && w->agents[0].c.q->in[0].damage <= 13 &&
          w->combat.npc[corp].hp == corp_before_core + w->agents[0].c.q->in[0].damage / 2);
    /* Move agent 0 away so nobody is adjacent -> core leaps to northernmost agent 1. */
    world_agent_place(w, 0, w->npcs[corp].x - 6, w->npcs[corp].y - 4, 2);
    w->tick = w->combat.corp_core.next_tick;
    world_corp_core_turn(w, core);
    CHECK("Dark energy core leaps to northernmost agent when nobody is adjacent",
          w->npcs[core].x == w->agents[1].p.x && w->npcs[core].y == w->agents[1].p.y);
    /* Verify world_step drives Dark energy core via derived bitsets even with zero outbound hits (any_out == 0) and updates world_hash. */
    w->agents[0].c.out_n = w->agents[1].c.out_n = 0;
    w->agents[1].p.current[OSRS_SKILL_HITPOINTS] = 99;
    w->combat.npc[corp].action_clock = w->tick + 20;
    uint64_t h_before_core_step = world_hash(w);
    uint16_t corp_before_step = w->combat.npc[corp].hp;
    for (int t = 0; t < 3; t++) step(w);
    CHECK("world_step ticks Dark energy core with any_out == 0 and updates world_hash",
          w->agents[1].p.current[OSRS_SKILL_HITPOINTS] < 99 && w->combat.npc[corp].hp > corp_before_step &&
          world_hash(w) != h_before_core_step);

    /* Room-empty reset: both agents leave boss chamber (west of x=2974) -> core despawns, HP heals to 2000, drains & hero clear. */
    w->combat.npc[corp].hp = 1800;
    w->combat.npc[corp].def_drain = 30;
    world_hero_add(w, corp, 0, 200);
    world_agent_place(w, 0, 2968, 4382, 2);
    world_agent_place(w, 1, 2969, 4382, 2);
    for (int t = 0; t < 28; t++) {
        w->tick++;
        world_corp_tick(w, corp);
    }
    CHECK("Corp resets HP, drains, hero, and despawns core when chamber empties",
          w->combat.corp_core.npc == WORLD_NONE32 && w->combat.npc[corp].hp == 2000 && w->combat.npc[corp].def_drain == 0 &&
          world_hero(w, corp) == WORLD_NO_AGENT);

    /* Top-DPS hero loot credit on Corporeal Beast kill. */
    world_agent_place(w, 0, w->npcs[corp].x - 1, w->npcs[corp].y + 2, 2);
    world_agent_place(w, 1, w->npcs[corp].x - 1, w->npcs[corp].y + 3, 2);
    world_hero_release(w, corp);
    world_hero_add(w, corp, 0, 700);
    world_hero_add(w, corp, 1, 1300);
    uint32_t corp_kills1 = w->tally[1].kills;
    w->combat.npc[corp].hp_tick = w->tick;
    w->combat.npc[corp].hp = 1;
    world_out_hit(w, 0, WORLD_HIT_NPC, corp, w->tick + 1, 1);
    for (int t = 0; t < 15 && w->npcs[corp].mode != WORLD_NPC_DEAD; t++) step(w);
    CHECK("Corp killed and credited to top-DPS hero (agent 1)",
          w->npcs[corp].mode == WORLD_NPC_DEAD && w->tally[1].kills == corp_kills1 + 1);
    world_destroy(w);
}

static void test_in_aid_of_the_myreque_combat(void) {
    World* w = world_create(S, 23, 1);
    WorldAgent* a = &w->agents[0];
    uint32_t shade_def = osrs_npc_def_index(1276);
    uint32_t juve_def = osrs_npc_def_index(4427);
    uint32_t juv_def = osrs_npc_def_index(4436);
    uint32_t cow_def = osrs_npc_def_index(2790);
    CHECK("Loar Shade flagged SHADE, Vampyre Juvinate flagged VAMPYRE|VAMPYRE2, Juvenile flagged VAMPYRE only",
          (OSRS_NPC_DEFS[shade_def].flags & OSRS_NPC_SHADE) != 0 &&
              (OSRS_NPC_DEFS[juve_def].flags & (OSRS_NPC_VAMPYRE | OSRS_NPC_VAMPYRE2)) == (OSRS_NPC_VAMPYRE | OSRS_NPC_VAMPYRE2) &&
              (OSRS_NPC_DEFS[juv_def].flags & (OSRS_NPC_VAMPYRE | OSRS_NPC_VAMPYRE2)) == OSRS_NPC_VAMPYRE &&
              !(OSRS_NPC_DEFS[cow_def].flags & (OSRS_NPC_SHADE | OSRS_NPC_VAMPYRE | OSRS_NPC_VAMPYRE2)));

    /* Silver weaponry: +10% melee max hit vs vampyres, Tier-2 immunity without silver/Efaritay's aid. */
    int att = 500, mh = 20;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("silver_sickle_blessed");
    world_slayer_roll(a, juve_def, ATTACK_STYLE_MELEE, &att, &mh);
    CHECK("Silver sickle (b): +10% melee max hit vs Vampyre Juvinate", att == 500 && mh == 22);
    CHECK("Tier-2 vampyre allows silver weapon", !world_vampyre2_immune(a, juve_def, OSRS_QUEST_HIT_MELEE));
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named("rune_scimitar");
    CHECK("Tier-2 vampyre immune to rune scimitar without Efaritay's aid", world_vampyre2_immune(a, juve_def, OSRS_QUEST_HIT_MELEE));
    a->worn.obj[OSRS_WEARPOS_RING] = WORLD_OBJ_VAMPYRE_RING;
    CHECK("Efaritay's aid bypasses Tier-2 vampyre immunity", !world_vampyre2_immune(a, juve_def, OSRS_QUEST_HIT_MELEE));
    a->worn.obj[OSRS_WEARPOS_RING] = OSRS_OBJ_NONE;

    /* Rod of Ivandis Retainer special attack on static wild Vampyre Juvinate. */
    uint32_t juve = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc >= WORLD_NPC_VAMP_JUVE_FIRST && S->npc_spawns[i].npc <= WORLD_NPC_VAMP_JUVE_LAST) {
            juve = i;
            break;
        }
    CHECK("wild Vampyre Juvinate static spawn present", juve != WORLD_NONE32);
    levels(w, 0, 70, 70, 70, 70);
    a->p.special_energy = 100;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ROD_IVANDIS_10;
    CHECK("Rod of Ivandis special bar clickable at >= 10% energy", world_spec_clickable(a));
    world_agent_place(w, 0, w->npcs[juve].x - 1, w->npcs[juve].y, w->npcs[juve].plane);
    step(w);
    WorldTarget tgt = {.handle = juve, .tile = osrs_world_pack_tile(w->npcs[juve].x, w->npcs[juve].y, w->npcs[juve].plane),
                       .type = world_npc_type(w, juve), .kind = WORLD_TARGET_NPC, .op = 2};
    /* Full HP -> spec refused, energy untouched, type unchanged. */
    world_spec_click(a);
    world_attack_npc(w, 0, &tgt);
    CHECK("Retainer refused on full HP Juvinate",
          a->p.special_energy == 100 && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WORLD_OBJ_ROD_IVANDIS_10 &&
              world_npc_type(w, juve) != WORLD_NPC_VAMP_JUVE_HELD);
    /* Below 50% HP -> spends 10% spec, degrades rod 10->9, holds Juvinate as 4432 and freezes combat. */
    w->combat.npc[juve].hp = 20;
    world_spec_click(a);
    world_attack_npc(w, 0, &tgt);
    CHECK("Retainer holds weakened Juvinate, spends 10% spec, degrades rod 10->9",
          a->p.special_energy == 90 && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WORLD_OBJ_ROD_IVANDIS_10 + 1 &&
              world_npc_type(w, juve) == WORLD_NPC_VAMP_JUVE_HELD && (w->npcs[juve].flags & WORLD_NPC_FROZEN) != 0);
    /* Final charge (1) crumbles weapon slot to empty and yields Rod of Ivandis dust. */
    world_npc_change_type(w, juve, S->npc_spawns[juve].npc, 1);
    w->tick += 10;
    w->combat.npc[juve].hp = 20;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_ROD_IVANDIS_1;
    world_spec_click(a);
    world_attack_npc(w, 0, &tgt);
    CHECK("Retainer final charge clears weapon slot and gives dust",
          a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && w_inv_count(w, 0, WORLD_OBJ_ROD_IVANDIS_DUST) == 1);
    world_destroy(w);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    static OsrsWorldStatic s;
    s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    SC = world_scratch_create();
    printf("sizeof World %zu, WorldAgent %zu, WorldNpcCombat %zu, spawns %u\n", sizeof(World), sizeof(WorldAgent), sizeof(WorldNpcCombat),
           S->npc_spawn_count);
    test_cow_fight();
    test_singles_refusal();
    test_hill_giant_fight();
    test_flee_hunter();
    test_hit_closes_modal();
    test_idle_retaliate();
    test_aggression_tolerance();
    test_drop_distribution();
    test_death_grave_office();
    test_grave_check();
    test_pvp();
    for (uint32_t obj = 0; obj < sizeof(OSRS_WEAPON_CATEGORY); obj++) {
        const WorldWeaponStyles* ws = &WORLD_WEAPON_STYLES[OSRS_WEAPON_CATEGORY[obj]];
        if (ws->stance[0] == WS__ && ws->stance[1] == WS__ && ws->stance[2] == WS__ && ws->stance[3] == WS__) {
            printf("obj %u has weapon category %u without a sourced stance row\n", obj, OSRS_WEAPON_CATEGORY[obj]);
            abort();
        }
    }
    test_consumables();
    test_prayers();
    test_side_options();
    test_specials();
    test_ranged();
    test_ranged_shared();
    test_salve_amulet();
    test_rum_deal_combat();
    test_demonbane();
    test_gwd_bosses();
    test_kq_multi_agent();
    test_giant_mole_combat();
    test_kbd_multi_agent();
    test_chaos_elemental();
    test_chaos_fanatic();
    test_archaeologist_boss(WORLD_NPC_CRAZY_ARCH, "Crazy archaeologist spawns and uses melee when adjacent",
                            WORLD_CRAZY_MELEE_MAX, WORLD_CRAZY_RANGED_MAX, WORLD_CRAZY_BLAST_MAX);
    test_archaeologist_boss(WORLD_NPC_DERANGED_ARCH, "Deranged archaeologist spawns and uses melee when adjacent",
                            WORLD_DERANGED_STD_MAX, WORLD_DERANGED_STD_MAX, WORLD_DERANGED_BLAST_MAX);
    test_scorpia();
    test_sarachnis();
    test_callisto_artio();
    test_venenatis_spindel();
    test_dagannoth_kings_multi();
    test_crowded_owned_combat();
    test_corporeal_beast_multi();
    test_in_aid_of_the_myreque_combat();
    world_scratch_destroy(SC);
    return osrs_test_summary();
}
