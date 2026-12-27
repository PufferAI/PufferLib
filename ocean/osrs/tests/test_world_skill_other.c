/* Run energy and the other skills on the real world.bin (OSRS_WORLD_BIN).
   Sources: wiki Energy (drain floor(60 + 67*clamp(kg,0,64)/64) * (1 - agility/300) per running tick: 170 ticks from full
   at 0 kg and Agility 1, 250 at 99; stamina 30%; regen floor(agility/10) + 15 per tick not running; walking one tile
   never drains; run toggles off at 0; Run needs 1%), rsmod PlayerRunUpdateProcessor (integer kg, drain when two steps),
   LC Player.updateEnergy (no change while delayed); wiki Thieving (pickpocket every 2 ticks, stun: no pickpocketing 8
   ticks, frozen 9, Man 1/8 xp/180-240/1 damage/3 coins), OR ThievingScript.kt (roll the tick after the click, the stun
   hit two ticks after the roll, busy until then; stalls: loot 2 ticks after the op, restock); LC trapped_chest.rs2 (loot
   6 ticks after Search for traps, 3 more busy), wiki Chest (10 coins) (13, 7.8 xp, 10 coins), wiki Thieving chests
   (3.5 s respawn); wiki Bones (4.5 xp, 2 ticks per bone), OR GildedAltarEvents.kt (offer every 3 ticks), wiki Bones
   (15.7 xp at the Chaos Temple, 50% kept); wiki High Level Alchemy (55, 65 xp, 1 nature + 5 fire, 5 ticks, 60% of
   value), OR AlchemyScript.kt (an early cast queues for the end of the skilling clock, no_alchemy objs refused);
   wiki Varrock Teleport (25, 35 xp), OR SpellTeleportScript.kt (landing 3 ticks after the cast within radius 2, xp on
   landing, skilling clock 5), wiki Wilderness (teleports blocked above level 20); wiki Superheat Item (43, 53 xp + the
   bar's smithing xp); OR AltarEvents.kt (talisman on the ruins jumps at once; portal to exit), wiki Runecraft (air: one
   more rune per essence at every multiple of 11, 5 xp per essence, multiples no extra xp; boosts count: base 99 + 5
   gives 5 earth runes per essence). */
#include <math.h>

#include "ocean/osrs/tests/world_skill_fixture.h"

static int failures;
#define CHECK(c) ((c) ? (void)0 : (void)(fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), failures++))

static const OsrsWorldStatic* S;
static WskIndex* IX;
static WsoIndex* OX;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

static World* mk(uint64_t seed, uint32_t agents) {
    World* w = world_create(S, seed, agents);
    wsk_world_attach(w, IX);
    wso_world_attach(w, OX);
    return w;
}

static void drop(World* w) {
    wso_world_detach(w);
    wsk_world_detach(w);
    world_destroy(w);
}

static void step(World* w) {
    world_step(w, SC, IN);
    wsk_world_tick(w);
    memset(IN, 0, sizeof(IN));
}

static void give(World* w, uint32_t a, const char* name, uint32_t n) { CHECK(w_inv_add(w, a, fx_obj(name), n)); }
static void lvl(World* w, uint32_t a, OsrsSkill s, int l) { world_skill_set_level(&w->agents[a].p, s, l); }
static uint32_t held(const World* w, uint32_t a, const char* name) { return w_inv_count(w, a, fx_obj(name)); }
static uint32_t xp(const World* w, uint32_t a, OsrsSkill s) { return w->agents[a].p.xp_tenths[s]; }

static int spell_row(SkillSpellType type, uint16_t out, uint16_t in) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_SPELL || SKILL_SPELL[row->aux].type != type || !OX->row_on[r]) continue;
        if (out != OSRS_OBJ_NONE && (!row->out_count || SKILL_IO[row->io_first + row->in_count].obj != out)) continue;
        if (in != OSRS_OBJ_NONE && SKILL_IO[row->io_first].obj != in) continue;
        return r;
    }
    fprintf(stderr, "no spell row type %d\n", type);
    abort();
}

static WorldLoc find_def(World* w, uint16_t def, uint32_t tile, int radius);

static void cast(World* w, uint32_t a, int row, int slot) { IN[a].spell = (uint16_t)(row + 1), IN[a].inv_slot = (uint8_t)(slot < 0 ? 0 : slot); }

/* ---- run energy ---- */

static void test_energy_formulas(void) {
    CHECK(world_run_drain(0, 1, 0) == 59 && world_run_drain(0, 99, 0) == 40);
    CHECK(world_run_drain(64999, 1, 0) == 126 && world_run_drain(1000000, 1, 0) == 126 && world_run_drain(-5000, 1, 0) == 59);
    CHECK(world_run_drain(0, 1, 1) == 17);
    CHECK(world_run_regen(1) == 15 && world_run_regen(9) == 15 && world_run_regen(10) == 16 && world_run_regen(99) == 24);
    for (int agi = 1; agi <= 99; agi += 98) {
        int e = OSRS_RUN_ENERGY_FULL, ticks = 0;
        while (e > 0) e -= world_run_drain(0, agi, 0), ticks++;
        CHECK(ticks == (agi == 1 ? 170 : 250));
    }
}

/** An open straight east-west line of n tiles from (x, y) on plane 0. */
static int open_line(const World* w, uint32_t x, uint32_t y, int n) {
    for (int i = 0; i < n; i++)
        if (!(world_step_mask(w, x + (uint32_t)i, y, 0) & world_step_bit(1, 0))) return 0;
    return 1;
}

static void test_energy_world(void) {
    World* w = mk(3, 1);
    uint32_t x = 3200, y = 3200;
    while (!open_line(w, x, y, 60)) y++;
    world_agent_place(w, 0, x, y, 0);
    WorldAgent* a = &w->agents[0];
    a->p.run_energy = 5000;
    IN[0].if_op = WORLD_IF_RUN_ON;
    IN[0].click = WORLD_CLICK_WALK, IN[0].tile = osrs_world_pack_tile(x + 40, y, 0);
    step(w);
    CHECK(a->steps_taken == 2 && a->p.run_energy == 5000 - 59);
    step(w);
    CHECK(a->p.run_energy == 5000 - 2 * 59);
    give(w, 0, "rune_platebody", 1);
    int g = world_carried_weight_g(a);
    step(w);
    CHECK(a->p.run_energy == 5000 - 3 * 59 - (world_run_drain(g, 1, 0) - 59));
    a->stamina_until = w->tick + 2;
    int before = a->p.run_energy;
    step(w);
    CHECK(before - a->p.run_energy == world_run_drain(g, 1, 1));
    a->route_n = a->route_i = 0;
    before = a->p.run_energy;
    step(w);
    CHECK(a->steps_taken == 0 && a->p.run_energy == before + 15);
    IN[0].click = WORLD_CLICK_WALK, IN[0].tile = osrs_world_pack_tile((uint32_t)a->p.x + 1, y, 0);
    before = a->p.run_energy;
    step(w);
    CHECK(a->steps_taken == 1 && a->p.run_energy == before + 15);
    a->p.run_energy = 30;
    IN[0].click = WORLD_CLICK_WALK, IN[0].tile = osrs_world_pack_tile(x, y, 0);
    step(w);
    CHECK(a->p.run_energy == 0 && a->move_speed == WORLD_MOVE_WALK);
    step(w);
    CHECK(a->steps_taken == 1 && a->p.run_energy == 15);
    IN[0].if_op = WORLD_IF_RUN_ON;
    step(w);
    CHECK(a->move_speed == WORLD_MOVE_WALK);
    a->p.run_energy = 100;
    IN[0].if_op = WORLD_IF_RUN_ON;
    step(w);
    CHECK(a->move_speed == WORLD_MOVE_RUN);
    a->p.run_energy = 0;
    lvl(w, 0, OSRS_SKILL_AGILITY, 99);
    a->route_n = a->route_i = 0;
    int full = 0;
    while (a->p.run_energy < OSRS_RUN_ENERGY_FULL) step(w), full++;
    CHECK(full == 417);
    printf("energy: 170/250 ticks to empty at 0 kg (Agility 1/99), regen 15..24, full from 0 in %d ticks at 99, stamina 30%%\n", full);
    drop(w);
}

/* ---- thieving ---- */

/** Man immediately north of the tutorial spawn. Other NPCs (including Citizen) have identical rewards. */
static int pick_row(void) {
    const SkillNpcOp* e = wsk_npc_op(3108, 3);
    if (!e || SKILL_ROWS[e->row].kind != SKILL_ROW_PICKPOCKET || !OX->row_on[e->row]) world_abort("missing Lumbridge Man pickpocket");
    return e->row;
}

static uint8_t pick_slot(const World* w, uint32_t n) {
    uint32_t npc = world_npc_spawn(w, n)->npc;
    for (size_t i = 0; i < sizeof(SKILL_NPC_OPS) / sizeof(SKILL_NPC_OPS[0]); i++)
        if (SKILL_NPC_OPS[i].npc == npc && SKILL_ROWS[SKILL_NPC_OPS[i].row].kind == SKILL_ROW_PICKPOCKET) return SKILL_NPC_OPS[i].slot;
    abort();
}

/* A regular level-2 Man near Lumbridge. Hold his tile fixed across the repeated clicks. */
static WorldInput man_click(World* w) {
    for (uint32_t n = 0; n < S->npc_spawn_count; n++) {
        const OsrsWorldNpcSpawn* sp = &S->npc_spawns[n];
        if (sp->npc < 3106 || sp->npc > 3110 || osrs_world_tile_plane(sp->tile)) continue;
        if (fx_cheb(sp->tile, WORLD_RESPAWN_X, WORLD_RESPAWN_Y) > 64 || !fx_stand_by_npc(w, 0, n)) continue;
        w->npcs[n].flags |= WORLD_NPC_SCRIPTED;
        return fx_click_npc(w, n, pick_slot(w, n));
    }
    abort();
}

static uint8_t wear_op(uint16_t obj) {
    for (uint8_t op = 1; op <= 5; op++)
        if (world_iop_equips(obj, op)) return op;
    abort();
}

/* Replay the same failed roll at 1 and 2 HP. Input precedes delay resumption, including on the respawn tick. */
static void test_pick_failure(uint64_t seed) {
    for (int hp = 1; hp <= 2; hp++) {
        World* w = mk(seed, 1);
        WorldAgent* a = w->agents;
        const WorldTally* t = w->tally;
        WorldInput pick = man_click(w);
        uint16_t necklace = fx_obj("dodgy_necklace");
        uint8_t wear = wear_op(necklace);
        CHECK(w_inv_add(w, 0, necklace, 1));
        a->p.current[OSRS_SKILL_HITPOINTS] = hp;
        uint32_t xp0 = xp(w, 0, OSRS_SKILL_THIEVING);
        IN[0] = pick;
        step(w);
        CHECK(!t->pick_rolls && a->delay_state == WORLD_DELAY_ACTIVE);
        for (int dt = 0; dt <= 8; dt++) {
            IN[0] = pick;
            if (hp == 1 && dt >= 2) IN[0].held_iop[0] = wear;
            step(w);
            CHECK(t->pick_rolls == 1 && !t->pick_successes && xp(w, 0, OSRS_SKILL_THIEVING) == xp0);
            CHECK(!w_inv_count(w, 0, 22521) && !held(w, 0, "coins"));
            CHECK(a->worn.obj[OSRS_WEARPOS_FRONT] == OSRS_OBJ_NONE);
            CHECK(t->deaths == (hp == 1 && dt >= 2) && t->deaths_pickpocket == t->deaths);
            CHECK(!t->deaths_npc && !t->deaths_pvp && !t->deaths_other);
            if (dt < 2) {
                CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == hp && a->delay_state == WORLD_DELAY_ACTIVE);
            } else if (hp == 2) {
                CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 1 && a->c.life == WORLD_LIFE_ALIVE);
                CHECK(a->delay_state == WORLD_DELAY_NONE);
            } else if (dt < 8) {
                CHECK(!a->p.current[OSRS_SKILL_HITPOINTS] && a->c.life == WORLD_LIFE_DYING && a->delay_state == WORLD_DELAY_ACTIVE);
                if (dt == 4) CHECK(a->cold->anim == OSRS_SEQ_HUMAN_DEATH && a->cold->anim_tick == w->tick);
            } else {
                CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 10 && a->c.life == WORLD_LIFE_ALIVE);
                CHECK(a->delay_state == WORLD_DELAY_NONE && a->ix.kind == WORLD_TARGET_NONE && !a->frozen_until);
                CHECK(!a->plane && fx_cheb(osrs_world_pack_tile(a->p.x, a->p.y, 0), WORLD_RESPAWN_X, WORLD_RESPAWN_Y) <= WORLD_RESPAWN_RADIUS);
            }
        }
        if (hp == 1) IN[0].held_iop[0] = wear;
        step(w);
        if (hp == 1) {
            CHECK(a->worn.obj[OSRS_WEARPOS_FRONT] == necklace && t->deaths == 1 && t->deaths_pickpocket == 1);
            CHECK(t->pick_rolls == 1 && xp(w, 0, OSRS_SKILL_THIEVING) == xp0);
        } else {
            /* The pending click starts at +9 without another input, then rolls at +10. */
            CHECK(a->delay_state == WORLD_DELAY_ACTIVE && t->pick_rolls == 1);
            step(w);
            CHECK(t->pick_rolls == 2);
        }
        drop(w);
    }
}

static void test_dodgy_necklace(void) {
    World* w = mk(17, 1);
    WorldInput pick = man_click(w);
    WorldAgent* a = w->agents;
    const WorldTally* t = w->tally;
    uint16_t necklace = fx_obj("dodgy_necklace");
    CHECK(w_inv_add(w, 0, necklace, 2));
    lvl(w, 0, OSRS_SKILL_HITPOINTS, 99);
    IN[0].held_iop[0] = wear_op(necklace);
    step(w);
    int saves = 0, stuns = 0;
    for (int k = 0; k < 2000 && saves < 10; k++) {
        if (w_inv_count(w, 0, 22521) == 28)
            IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = (uint8_t)fx_slot(w, 0, 22521), .inv_iop = 1};
        else IN[0] = pick;
        uint32_t rolls = t->pick_rolls, successes = t->pick_successes, rev = a->worn.rev;
        step(w);
        if (t->pick_rolls == rolls) continue;
        if (t->pick_successes == successes) {
            if (w_random(w, 0, WSO_RNG_DODGY, 4)) {
                CHECK(a->delay_state == WORLD_DELAY_ACTIVE);
                stuns++;
            } else {
                CHECK(a->delay_state == WORLD_DELAY_NONE && a->frozen_until <= w->tick);
                if (++saves == 9) {
                    IN[0].worn = OSRS_WEARPOS_FRONT + 1;
                    step(w);
                    CHECK(w_inv_count(w, 0, necklace) == 2);
                    IN[0].held_slot[0] = 1;
                    IN[0].held_iop[0] = wear_op(necklace);
                    step(w);
                    CHECK(w_inv_count(w, 0, necklace) == 1);
                }
            }
        }
        CHECK(a->cold->dodgy_used == saves % 10);
        if (saves < 10) CHECK(a->worn.obj[OSRS_WEARPOS_FRONT] == necklace);
        else CHECK(a->worn.rev != rev);
    }
    CHECK(saves == 10 && stuns && t->pick_successes && !t->deaths);
    CHECK(xp(w, 0, OSRS_SKILL_THIEVING) == 80 * t->pick_successes);
    CHECK(w_inv_count(w, 0, 22521) + t->pouches_opened == t->pick_successes);
    CHECK(a->worn.obj[OSRS_WEARPOS_FRONT] == OSRS_OBJ_NONE && !a->worn.count[OSRS_WEARPOS_FRONT] && w_inv_count(w, 0, necklace) == 1);
    drop(w);
}

static void test_pickpocket(void) {
    int man = pick_row();
    const SkillThieve* th = &SKILL_THIEVE[SKILL_ROWS[man].aux];
    CHECK(SKILL_ROWS[man].level == 1 && SKILL_ROWS[man].xp_tenths == 80 && SKILL_ROWS[man].low == 180 && SKILL_ROWS[man].high == 240);
    CHECK(th->stun_ticks == 8 && th->damage_min == 1 && th->damage_max == 1);
    CHECK(SKILL_PICKPOCKET_STUN_MOVE_TICKS == 9);
    uint32_t ok = 0, fail = 0, partial_bonus = 0, partial_normal = 0;
    uint64_t failure_seed = 0;
    for (uint64_t seed = 1; seed <= 400 && (!ok || !fail || ok + fail < 300); seed++) {
        World* w = mk(seed, 1);
        uint32_t n = fx_nearest_spot(S, man, 3222, 3218);
        w->npcs[n].flags |= WORLD_NPC_SCRIPTED;
        if (!fx_stand_by_npc(w, 0, n)) { drop(w); continue; }
        lvl(w, 0, OSRS_SKILL_THIEVING, seed & 1 ? 1 : 99);
        static const int slots[] = {OSRS_WEARPOS_TORSO, OSRS_WEARPOS_HAT, OSRS_WEARPOS_LEGS, OSRS_WEARPOS_HANDS, OSRS_WEARPOS_FEET};
        int pieces = seed % 3 == 0 ? 5 : seed % 3 == 1 ? 2 : 0;
        for (int i = 0; i < pieces; i++) {
            w->agents[0].worn.obj[slots[i]] = (uint16_t)(5553 + i);
            w->agents[0].worn.count[slots[i]] = 1;
        }
        uint32_t xp0 = xp(w, 0, OSRS_SKILL_THIEVING);
        IN[0] = fx_click_npc(w, n, pick_slot(w, n));
        step(w);
        uint32_t t0 = w->tick;
        WorldAgent* a = &w->agents[0];
        CHECK(a->delay_state == WORLD_DELAY_ACTIVE && xp(w, 0, OSRS_SKILL_THIEVING) == xp0);
        IN[0] = fx_click_npc(w, n, pick_slot(w, n));
        step(w);
        if (xp(w, 0, OSRS_SKILL_THIEVING) == xp0 + 80) {
            CHECK(w_inv_count(w, 0, 22521) == 1 && w->tally[0].pick_successes == 1);
            uint32_t coins = held(w, 0, "coins");
            if (pieces == 2) {
                partial_bonus += coins == 3;
                partial_normal += coins == 0;
            } else CHECK(coins == (pieces == 5 ? 3u : 0u));
            ok++;
        } else {
            CHECK(held(w, 0, "coins") == 0 && a->frozen_until == t0 + 1 + 9 && a->action_delay == t0 + 1 + 8);
            CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 10);
            step(w);
            CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 10 && a->delay_state == WORLD_DELAY_ACTIVE);
            step(w);
            CHECK(a->p.current[OSRS_SKILL_HITPOINTS] == 9);
            int splats = 0;
            for (uint32_t k = 0; k < w->combat_event_n; k++) {
                const WorldCombatEvent* ev = &w->combat_events[k];
                splats += ev->kind == WORLD_EVENT_HIT && ev->dst == 0 && ev->damage == 1;
            }
            CHECK(splats == 1);
            for (uint32_t k = 0; k < 5; k++) {
                IN[0] = fx_click_npc(w, n, pick_slot(w, n));
                step(w);
                CHECK(xp(w, 0, OSRS_SKILL_THIEVING) == xp0 && a->delay_state == WORLD_DELAY_NONE);
            }
            if (!fail) failure_seed = seed;
            fail++;
        }
        drop(w);
    }
    CHECK(ok > 0 && fail > 0 && partial_normal && partial_bonus);
    test_pick_failure(failure_seed);
    {
        World* w = mk(1234, 1);
        uint32_t n = fx_nearest_spot(S, man, 3222, 3218);
        CHECK(fx_stand_by_npc(w, 0, n));
        w->npcs[n].flags |= WORLD_NPC_SCRIPTED;
        WorldAgent* a = w->agents;
        give(w, 0, "coins", 3);
        give(w, 0, "bucket_empty", 27);
        IN[0] = fx_click_npc(w, n, pick_slot(w, n));
        step(w);
        CHECK(a->message == WORLD_MSG_INVENTORY_FULL && a->delay_state == WORLD_DELAY_NONE);
        CHECK(!w->tally[0].pouch_limit_hits);
        osrs_obj_inv_clear(&a->inv);
        CHECK(w_inv_add(w, 0, 22521, 28) && w_inv_add(w, 0, 22522, 28));
        IN[0] = fx_click_npc(w, n, pick_slot(w, n));
        step(w);
        CHECK(a->delay_state == WORLD_DELAY_NONE && a->message == WORLD_MSG_INVENTORY_FULL);
        CHECK(w->tally[0].pouch_limit_hits == 1 && !w->tally[0].pick_rolls);
        give(w, 0, "bucket_empty", 26);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 2};
        step(w);
        CHECK(w_inv_count(w, 0, 22521) == 28 && held(w, 0, "coins") == 0);
        CHECK(w_inv_del(w, 0, fx_obj("bucket_empty"), 1) == 1);
        IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = 2};
        step(w);
        CHECK(w_inv_count(w, 0, 22521) == 27 && held(w, 0, "coins") == 3);
        IN[0] = fx_click_npc(w, n, pick_slot(w, n));
        step(w);
        CHECK(a->delay_state == WORLD_DELAY_ACTIVE);
        step(w);
        CHECK(w->tally[0].pick_rolls == 1 && w->tally[0].pouches_opened == 1);
        osrs_obj_inv_clear(&a->inv);
        wso_loot_mult(w, 0, th->loot_first, th->loot_count, 2);
        CHECK(w_inv_count(w, 0, 22521) == 1 && held(w, 0, "coins") == 3);
        CHECK(w_inv_add(w, 0, WORLD_OBJ_COINS, OSRS_OBJ_STACK_LIMIT - 4));
        world_held_op(w, 0, 0, 1, OSRS_OBJ_NONE, 0);
        CHECK(w_inv_count(w, 0, 22521) == 1 && held(w, 0, "coins") == OSRS_OBJ_STACK_LIMIT - 1);
        osrs_obj_inv_clear(&a->inv);
        CHECK(w_inv_add(w, 0, 22538, 28));
        give(w, 0, "bucket_empty", 27);
        world_held_op(w, 0, 0, 1, OSRS_OBJ_NONE, 0);
        CHECK(!w_inv_count(w, 0, 22538) && held(w, 0, "coins") >= 28 * 280 && held(w, 0, "coins") <= 28 * 350);
        CHECK(w->tally[0].pouches_opened == 29);
        drop(w);
    }
    /* Regression: SKILL_LOOT contains OSRS_OBJ_NONE (65535) sentinel entries in SKILL_THIEVE[70] (H.A.M. Member, 1/50)
       and SKILL_HUNT[0] (Baby Impling, 1/10). Both full-inventory pickpocket scan and loot rolling must skip them. */
    int ham = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_PICKPOCKET) continue;
        const SkillThieve* hth = &SKILL_THIEVE[SKILL_ROWS[r].aux];
        for (uint16_t i = 0; i < hth->loot_count; i++)
            if (SKILL_LOOT[hth->loot_first + i].obj == OSRS_OBJ_NONE) { ham = r; break; }
        if (ham >= 0) break;
    }
    CHECK(ham >= 0);
    {
        World* w = mk(1234, 1);
        const SkillThieve* hth = &SKILL_THIEVE[SKILL_ROWS[ham].aux];
        /* H.A.M. has no sourced stun data. Exercise its loot without dispatching a disabled action. */
        uint16_t bucket = fx_obj("bucket_empty");
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) CHECK(osrs_obj_inv_add(&w->agents[0].inv, bucket, 1));
        CHECK(osrs_obj_inv_free_slots(&w->agents[0].inv) == 0);
        CHECK(!wso_pick_can_stack(w, 0, hth));
        uint32_t n = fx_nearest_spot(S, man, 3222, 3218);
        WorldTarget tgt = {.kind = WORLD_TARGET_NPC, .handle = n, .type = world_npc_type(w, n), .op = pick_slot(w, n)};
        wso_pick(w, 0, &tgt);
        CHECK(w->agents[0].message == WORLD_MSG_INVENTORY_FULL);
        /* Roll wso_loot_mult across 400 ticks for SKILL_THIEVE[70] (1/50) and 200 ticks for SKILL_HUNT[0] (1/10). */
        osrs_obj_inv_clear(&w->agents[0].inv);
        for (int k = 0; k < 400; k++) {
            w->tick++;
            wso_loot_mult(w, 0, hth->loot_first, hth->loot_count, 1);
            if (osrs_obj_inv_free_slots(&w->agents[0].inv) < 8) osrs_obj_inv_clear(&w->agents[0].inv);
        }
        int baby_has_none = 0;
        for (uint16_t i = 0; i < SKILL_HUNT[0].loot_count; i++)
            if (SKILL_LOOT[SKILL_HUNT[0].loot_first + i].obj == OSRS_OBJ_NONE) baby_has_none = 1;
        CHECK(baby_has_none);
        for (int k = 0; k < 200; k++) {
            w->tick++;
            wso_loot_mult(w, 0, SKILL_HUNT[0].loot_first, SKILL_HUNT[0].loot_count, 1);
            if (osrs_obj_inv_free_slots(&w->agents[0].inv) < 8) osrs_obj_inv_clear(&w->agents[0].inv);
        }
        drop(w);
    }
    printf("pickpocket man: %u successes, %u stuns over seeds; roll the tick after the click, stun 8/9, 1 damage two ticks after\n", ok, fail);
}

static double pick_rate(int level, uint32_t ticks) {
    World* w = mk(77 + (uint64_t)level, 1);
    int man = pick_row();
    uint32_t n = fx_nearest_spot(S, man, 3222, 3218);
    CHECK(fx_stand_by_npc(w, 0, n));
    lvl(w, 0, OSRS_SKILL_THIEVING, level);
    lvl(w, 0, OSRS_SKILL_HITPOINTS, 99);
    WorldInput pick = fx_click_npc(w, n, pick_slot(w, n));
    uint32_t base = xp(w, 0, OSRS_SKILL_THIEVING), earned = 0;
    for (uint32_t t = 0; t < ticks; t++) {
        if (w->agents[0].delay_state == WORLD_DELAY_NONE && w->agents[0].ix.kind == WORLD_TARGET_NONE) IN[0] = pick;
        step(w);
        earned += xp(w, 0, OSRS_SKILL_THIEVING) - base;
        w->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        lvl(w, 0, OSRS_SKILL_THIEVING, level);
        osrs_obj_inv_clear(&w->agents[0].inv);
    }
    const WorldTally* tally = w->tally;
    CHECK(earned == 80 * tally->pick_successes);
    double xph = (double)earned * 600.0 / ticks;
    printf("Lumbridge Man, fixed level %d, HP and inventory reset: %u/%u successes in %u ticks, %.0f xp/h\n",
           level, tally->pick_successes, tally->pick_rolls, ticks, xph);
    drop(w);
    return xph;
}

/* ---- prayer ---- */

static void test_bury(void) {
    World* w = mk(5, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    give(w, 0, "bones", 28);
    uint32_t t = 0;
    while (held(w, 0, "bones")) {
        IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bones"));
        step(w), t++;
    }
    CHECK(t == 28 * 2 && xp(w, 0, OSRS_SKILL_PRAYER) == 28 * 45);
    printf("bury: 28 bones in %u ticks clicking every tick (one per 2), %u xp tenths, %.0f xp/h\n", t, xp(w, 0, OSRS_SKILL_PRAYER), 45.0 / 2 * 6000 / 10);
    give(w, 0, "bones", 1);
    w->agents[0].frozen_until = w->tick + 5;
    IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bones"));
    step(w), step(w);
    CHECK(held(w, 0, "bones") == 1);
    while (w->tick < w->agents[0].frozen_until) step(w);
    IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bones"));
    step(w), step(w);
    CHECK(held(w, 0, "bones") == 0);
    drop(w);
}

/** Nearest static placement (any plane) to Lumbridge of a kind row at level and xp with an open reaching tile; the agent stands there. */
static WorldLoc thieve_loc(World* w, SkillRowKind kind, int level, uint32_t xp_tenths, int* row) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        int r = SKILL_NODES[i].row;
        if (SKILL_ROWS[r].kind != kind || SKILL_ROWS[r].level != level || SKILL_ROWS[r].xp_tenths != xp_tenths || !OX->row_on[r]) continue;
        WorldLoc l = fx_static_loc(w->s, SKILL_NODES[i].placement);
        if (OX->def_thieve[l.def] != r) continue;
        int d = fx_cheb(l.tile, 3222, 3218);
        if (d >= best_d || !fx_stand_by_loc(w, 0, l, 0)) continue;
        best = l, best_d = d, *row = r;
    }
    if (best.src == WORLD_NONE32) {
        fprintf(stderr, "no reachable thieving row kind %d level %d\n", kind, level);
        abort();
    }
    fx_stand_by_loc(w, 0, best, 0);
    return best;
}

static void test_stall_chest(void) {
    World* w = mk(17, 1);
    int r = -1;
    WorldLoc stall = thieve_loc(w, SKILL_ROW_STALL, 5, 160, &r);
    const SkillThieve* th = &SKILL_THIEVE[SKILL_ROWS[r].aux];
    CHECK(SKILL_ROWS[r].level == 5 && SKILL_ROWS[r].xp_tenths == 160);
    lvl(w, 0, OSRS_SKILL_THIEVING, 5);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_THIEVING);
    IN[0] = fx_click_loc(stall, OX->def_thieve_op[stall.def]);
    step(w);
    uint32_t t0 = w->tick;
    while (xp(w, 0, OSRS_SKILL_THIEVING) == xp0 && w->tick < t0 + 6) step(w);
    uint32_t loot = w->tick;
    CHECK(loot == t0 + 2 && xp(w, 0, OSRS_SKILL_THIEVING) == xp0 + 160 && osrs_obj_inv_free_slots(&w->agents[0].inv) == OSRS_INVENTORY_SIZE - 1);
    uint32_t steals = 1;
    for (uint32_t k = 0; k < th->respawn_ticks + 4; k++) {
        if (w->agents[0].delay_state == WORLD_DELAY_NONE) IN[0] = fx_click_loc(stall, OX->def_thieve_op[stall.def]);
        uint32_t before = xp(w, 0, OSRS_SKILL_THIEVING);
        step(w);
        if (xp(w, 0, OSRS_SKILL_THIEVING) > before) {
            CHECK(w->tick == loot + th->respawn_ticks + 2);
            steals++;
        }
    }
    CHECK(steals == 2);
    printf("stall (level 5, 16 xp): loot 2 ticks after the op, restock %u ticks, %u ticks between steals\n", th->respawn_ticks, th->respawn_ticks + 2);
    drop(w);

    w = mk(19, 1);
    WorldLoc chest = thieve_loc(w, SKILL_ROW_CHEST, 13, 78, &r);
    th = &SKILL_THIEVE[SKILL_ROWS[r].aux];
    CHECK(SKILL_ROWS[r].level == 13 && SKILL_ROWS[r].xp_tenths == 78 && th->respawn_ticks == 6);
    lvl(w, 0, OSRS_SKILL_THIEVING, 13);
    xp0 = xp(w, 0, OSRS_SKILL_THIEVING);
    IN[0] = fx_click_loc(chest, OX->def_thieve_op[chest.def]);
    step(w);
    t0 = w->tick;
    while (xp(w, 0, OSRS_SKILL_THIEVING) == xp0 && w->tick < t0 + 10) step(w);
    loot = w->tick;
    CHECK(loot == t0 + 6 && held(w, 0, "coins") == 10 && xp(w, 0, OSRS_SKILL_THIEVING) == xp0 + 78);
    uint32_t again = 0;
    for (uint32_t k = 0; k < 20 && !again; k++) {
        if (w->agents[0].delay_state == WORLD_DELAY_NONE) IN[0] = fx_click_loc(chest, OX->def_thieve_op[chest.def]);
        uint32_t before = xp(w, 0, OSRS_SKILL_THIEVING);
        step(w);
        if (xp(w, 0, OSRS_SKILL_THIEVING) > before) again = w->tick;
    }
    CHECK(again >= loot + 3 + th->respawn_ticks + 6);
    printf("chest (10 coins): loot 6 ticks after Search for traps, busy 3 more, restock %u, next loot %u ticks after the first\n", th->respawn_ticks, again - loot);
    drop(w);
}

static void test_altar(void) {
    World* w = mk(23, 1);
    uint16_t def = osrs_world_def_of_cache_id(S, SKILL_ALTARS[0].loc);
    WorldLoc altar = find_def(w, def, osrs_world_pack_tile(3239, 3609, 0), 16);
    CHECK(fx_stand_by_loc(w, 0, altar, 0));
    give(w, 0, "bones", 10);
    lvl(w, 0, OSRS_SKILL_HITPOINTS, 99);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_PRAYER);
    IN[0] = fx_click_loc(altar, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bones"));
    step(w);
    uint32_t t0 = w->tick, offers = 0, last = 0;
    for (uint32_t k = 0; k < 200; k++) {
        uint32_t before = xp(w, 0, OSRS_SKILL_PRAYER);
        step(w);
        if (xp(w, 0, OSRS_SKILL_PRAYER) == before) continue;
        CHECK(xp(w, 0, OSRS_SKILL_PRAYER) - before == 157);
        CHECK(offers ? w->tick == last + 3 : w->tick == t0 + 1);
        last = w->tick, offers++;
    }
    CHECK(held(w, 0, "bones") == 0 && offers > 10 && xp(w, 0, OSRS_SKILL_PRAYER) == xp0 + offers * 157);
    printf("chaos altar: bones offered every 3 ticks from the tick after the use, 15.7 xp each, 10 bones gave %u offerings\n", offers);
    drop(w);
}

/* ---- magic ---- */

static void test_alchemy(void) {
    World* w = mk(7, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    int ha = spell_row(SKILL_SPELL_HIGH_ALCH, OSRS_OBJ_NONE, OSRS_OBJ_NONE);
    CHECK(SKILL_ROWS[ha].level == 55 && SKILL_ROWS[ha].xp_tenths == 650 && SKILL_ROWS[ha].ticks == 5);
    lvl(w, 0, OSRS_SKILL_MAGIC, 55);
    give(w, 0, "rune_platebody", 3);
    give(w, 0, "naturerune", 3);
    give(w, 0, "firerune", 15);
    give(w, 0, "coins", 1);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_MAGIC);
    IN[0].spell = (uint16_t)(ha + 1), IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("coins"));
    step(w);
    CHECK(held(w, 0, "coins") == 1 && held(w, 0, "naturerune") == 3);
    uint32_t casts = 0, t0 = w->tick + 1;
    for (uint32_t t = 0; t < 15; t++) {
        int slot = fx_slot(w, 0, fx_obj("rune_platebody"));
        if (slot >= 0) cast(w, 0, ha, slot);
        uint32_t before = held(w, 0, "rune_platebody");
        step(w);
        if (held(w, 0, "rune_platebody") < before) {
            CHECK((w->tick - t0) % 5 == 0);
            casts++;
        }
    }
    CHECK(casts == 3 && held(w, 0, "coins") == 1 + 3u * (uint32_t)osrs_obj_high_alch(fx_obj("rune_platebody")));
    CHECK(held(w, 0, "naturerune") == 0 && held(w, 0, "firerune") == 0 && xp(w, 0, OSRS_SKILL_MAGIC) == xp0 + 3 * 650);
    drop(w);
    w = mk(8, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    lvl(w, 0, OSRS_SKILL_MAGIC, 55);
    give(w, 0, "rune_platebody", 2);
    give(w, 0, "naturerune", 2);
    give(w, 0, "firerune", 10);
    cast(w, 0, ha, fx_slot(w, 0, fx_obj("rune_platebody")));
    step(w);
    uint32_t first = w->tick;
    CHECK(held(w, 0, "rune_platebody") == 1 && w->agents[0].action_delay == first + 5);
    step(w);
    cast(w, 0, ha, fx_slot(w, 0, fx_obj("rune_platebody")));
    step(w);
    while (held(w, 0, "rune_platebody") && w->tick < first + 10) step(w);
    CHECK(held(w, 0, "rune_platebody") == 0 && w->tick == first + 5);
    uint16_t banned = OSRS_OBJ_NONE;
    for (size_t i = 0; i < sizeof(SKILL_NO_ALCH_OBJS) / sizeof(SKILL_NO_ALCH_OBJS[0]) && banned == OSRS_OBJ_NONE; i++)
        if (osrs_obj_form(SKILL_NO_ALCH_OBJS[i]) == OSRS_OBJ_FORM_NORMAL) banned = SKILL_NO_ALCH_OBJS[i];
    CHECK(banned != OSRS_OBJ_NONE && osrs_obj_has(fx_obj("rune_platebody"), OSRS_OBJ_TRADEABLE) && !wso_no_alch(fx_obj("rune_platebody")));
    give(w, 0, "naturerune", 1);
    give(w, 0, "firerune", 5);
    CHECK(w_inv_add(w, 0, banned, 1));
    for (int k = 0; k < 6; k++) step(w);
    cast(w, 0, ha, fx_slot(w, 0, banned));
    step(w);
    CHECK(w_inv_count(w, 0, banned) == 1 && held(w, 0, "naturerune") == 1);
    printf("high alch: one cast per 5 ticks, a cast 2 ticks early fires at the clock, %zu no_alchemy objs refused (%s), %d coins per rune platebody, %.0f xp/h\n",
           sizeof(SKILL_NO_ALCH_OBJS) / sizeof(SKILL_NO_ALCH_OBJS[0]), osrs_obj_gameval_name(banned), osrs_obj_high_alch(fx_obj("rune_platebody")), 65.0 * 6000 / 5);
    drop(w);
}

static void test_superheat(void) {
    World* w = mk(9, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    int r = spell_row(SKILL_SPELL_ITEM, fx_obj("bronze_bar"), fx_obj("copper_ore"));
    const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
    CHECK(SKILL_ROWS[r].level == 43 && SKILL_ROWS[r].xp_tenths == 530 && sp->xp2_skill == OSRS_SKILL_SMITHING);
    lvl(w, 0, OSRS_SKILL_MAGIC, 43);
    give(w, 0, "copper_ore", 1);
    give(w, 0, "tin_ore", 1);
    give(w, 0, "naturerune", 1);
    give(w, 0, "firerune", 4);
    uint32_t m0 = xp(w, 0, OSRS_SKILL_MAGIC), s0 = xp(w, 0, OSRS_SKILL_SMITHING);
    cast(w, 0, r, fx_slot(w, 0, fx_obj("copper_ore")));
    step(w);
    CHECK(held(w, 0, "bronze_bar") == 1 && held(w, 0, "copper_ore") == 0 && held(w, 0, "tin_ore") == 0);
    CHECK(xp(w, 0, OSRS_SKILL_MAGIC) == m0 + 530 && xp(w, 0, OSRS_SKILL_SMITHING) == s0 + sp->xp2_tenths);
    int gold = spell_row(SKILL_SPELL_ITEM, fx_obj("gold_bar"), fx_obj("gold_ore"));
    lvl(w, 0, OSRS_SKILL_SMITHING, 40);
    w->agents[0].worn.obj[OSRS_WEARPOS_HANDS] = fx_obj("gauntlets_of_goldsmithing"), w->agents[0].worn.count[OSRS_WEARPOS_HANDS] = 1;
    give(w, 0, "gold_ore", 1);
    give(w, 0, "naturerune", 1);
    give(w, 0, "firerune", 4);
    for (int k = 0; k < 6; k++) step(w);
    s0 = xp(w, 0, OSRS_SKILL_SMITHING);
    cast(w, 0, gold, fx_slot(w, 0, fx_obj("gold_ore")));
    step(w);
    CHECK(held(w, 0, "gold_bar") == 1 && xp(w, 0, OSRS_SKILL_SMITHING) == s0 + 562);
    drop(w);
}

/* wiki Chaos gauntlets: worn, a bolt spell's max hit +3; a blast's unchanged. */
static void test_chaos_gauntlets(void) {
    World* w = mk(11, 1);
    WorldAgent* a = &w->agents[0];
    a->p.current[OSRS_SKILL_MAGIC] = 99;
    const SkillSpell *bolt = NULL, *blast = NULL;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_SPELL) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->type != SKILL_SPELL_COMBAT || sp->book != SKILL_BOOK_STANDARD || sp->element != SKILL_ELEMENT_FIRE) continue;
        if (sp->tier == 1) bolt = sp;
        if (sp->tier == 2) blast = sp;
    }
    int bolt0 = world_cast_max(a, bolt), blast0 = world_cast_max(a, blast);
    a->worn.obj[OSRS_WEARPOS_HANDS] = fx_obj("gauntlets_of_chaos"), a->worn.count[OSRS_WEARPOS_HANDS] = 1;
    printf("chaos gauntlets: Fire Bolt max %d -> %d, Fire Blast %d -> %d\n", bolt0, world_cast_max(a, bolt), blast0, world_cast_max(a, blast));
    CHECK(world_cast_max(a, bolt) == bolt0 + 3 && world_cast_max(a, blast) == blast0);
    drop(w);
}

/* wiki Chronozon and Elemental weakness: 25% water, so a Water Blast's attack roll is 1.25 times and its max hit 16 + 4; a Fire Blast's
   unchanged. */
static void test_elemental_weakness(void) {
    const OsrsNpcCombat* cz = &OSRS_NPC_COMBAT[osrs_npc_def_index(4987)];
    CHECK(cz->weak_element == SKILL_ELEMENT_WATER && cz->weak_pct == 25);
    int water = -1, fire = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_SPELL) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->type != SKILL_SPELL_COMBAT || sp->book != SKILL_BOOK_STANDARD || sp->tier != 2) continue;
        if (sp->element == SKILL_ELEMENT_WATER) water = r;
        if (sp->element == SKILL_ELEMENT_FIRE) fire = r;
    }
    WorldSpellCast ws = {.row = (uint32_t)water, .base_max = 16, .ancient = SKILL_NONE8, .element = SKILL_ELEMENT_WATER};
    WorldSpellCast fs = {.row = (uint32_t)fire, .base_max = 16, .ancient = SKILL_NONE8, .element = SKILL_ELEMENT_FIRE};
    int wa = 1000, wm = 16, fa = 1000, fm = 16;
    world_spell_weakness(cz, &ws, &wa, &wm);
    world_spell_weakness(cz, &fs, &fa, &fm);
    printf("elemental weakness: Chronozon water %u%%, Water Blast roll 1000 -> %d max 16 -> %d, Fire Blast %d %d\n", cz->weak_pct, wa, wm, fa, fm);
    CHECK(wa == 1250 && wm == 20 && fa == 1000 && fm == 16);
}

/* Desert heat: the WORLD_ENV_HEAT rows are sorted by obj and world_heat_obj finds each one's ticks, ids past 32767 included. */
static void test_heat_table(void) {
    int high = 0;
    for (int k = 0; k < WORLD_ENV_HEAT_COUNT; k++) {
        CHECK(!k || WORLD_ENV_HEAT[k - 1].obj < WORLD_ENV_HEAT[k].obj);
        CHECK(world_heat_obj(WORLD_ENV_HEAT[k].obj) == WORLD_ENV_HEAT[k].ticks);
        high += WORLD_ENV_HEAT[k].obj > 32767;
    }
    printf("desert heat: %d worn objs, %d with ids past 32767\n", WORLD_ENV_HEAT_COUNT, high);
    CHECK(high > 0);
}

/* wiki High Level Alchemy and Staff of fire: a wielded staff of fire supplies the 5 fire runes, nothing else; wiki Lava
   battlestaff: fire and earth. */
static void test_rune_staves(void) {
    World* w = mk(10, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    int ha = spell_row(SKILL_SPELL_HIGH_ALCH, OSRS_OBJ_NONE, OSRS_OBJ_NONE);
    lvl(w, 0, OSRS_SKILL_MAGIC, 55);
    give(w, 0, "rune_platebody", 2);
    give(w, 0, "naturerune", 1);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = fx_obj("staff_of_fire"), w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    cast(w, 0, ha, fx_slot(w, 0, fx_obj("rune_platebody")));
    step(w);
    CHECK(held(w, 0, "rune_platebody") == 1 && held(w, 0, "naturerune") == 0 && held(w, 0, "coins") == (uint32_t)osrs_obj_high_alch(fx_obj("rune_platebody")));
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = fx_obj("staff_of_water");
    give(w, 0, "naturerune", 1);
    for (int k = 0; k < 6; k++) step(w);
    cast(w, 0, ha, fx_slot(w, 0, fx_obj("rune_platebody")));
    step(w);
    CHECK(held(w, 0, "rune_platebody") == 1 && held(w, 0, "naturerune") == 1);
    CHECK(world_staff_supplies(w, 0, fx_obj("waterrune")) && !world_staff_supplies(w, 0, fx_obj("firerune")));
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = fx_obj("lava_battlestaff");
    CHECK(world_staff_supplies(w, 0, fx_obj("firerune")) && world_staff_supplies(w, 0, fx_obj("earthrune")) && !world_staff_supplies(w, 0, fx_obj("airrune")));
    drop(w);
}

/* wiki Lvl-6 Enchant / Amulet of fury ticksnote: manual casting is 3 ticks; wiki Lvl-5 Enchant (68 Magic, 78 xp, 15 water
   15 earth 1 cosmic) on a dragonstone amulet makes an amulet of glory. */
static void test_enchant(void) {
    int stone = spell_row(SKILL_SPELL_ITEM, fx_obj("enchanted_onyx_ring"), OSRS_OBJ_NONE);
    int glory = spell_row(SKILL_SPELL_ITEM, fx_obj("amulet_of_glory"), OSRS_OBJ_NONE);
    CHECK(SKILL_ROWS[stone].ticks == 3 && SKILL_ROWS[glory].ticks == 3 && SKILL_ROWS[glory].level == 68 && SKILL_ROWS[glory].xp_tenths == 780);
    World* w = mk(11, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    lvl(w, 0, OSRS_SKILL_MAGIC, 99);
    const SkillRow* row = &SKILL_ROWS[stone];
    for (int i = 0; i < row->in_count; i++) w_inv_add(w, 0, SKILL_IO[row->io_first + i].obj, SKILL_IO[row->io_first + i].qty_min * 4);
    uint16_t in0 = SKILL_IO[row->io_first].obj;
    uint32_t casts[4], n = 0;
    for (int t = 0; t < 12 && n < 4; t++) {
        cast(w, 0, stone, fx_slot(w, 0, in0));
        uint32_t before = held(w, 0, "enchanted_onyx_ring");
        step(w);
        if (held(w, 0, "enchanted_onyx_ring") > before) casts[n++] = w->tick;
    }
    CHECK(n == 4 && casts[1] - casts[0] == 3 && casts[2] - casts[1] == 3 && casts[3] - casts[2] == 3);
    row = &SKILL_ROWS[glory];
    for (int i = 0; i < row->in_count; i++) w_inv_add(w, 0, SKILL_IO[row->io_first + i].obj, SKILL_IO[row->io_first + i].qty_min);
    for (int k = 0; k < 4; k++) step(w);
    uint32_t x0 = xp(w, 0, OSRS_SKILL_MAGIC);
    cast(w, 0, glory, fx_slot(w, 0, SKILL_IO[row->io_first].obj));
    step(w);
    CHECK(held(w, 0, "amulet_of_glory") == 1 && xp(w, 0, OSRS_SKILL_MAGIC) == x0 + 780);
    printf("enchant: ring of stone (enchanted_onyx_ring) every %u ticks (manual cast), Lvl-5 Enchant makes an amulet of glory\n", casts[1] - casts[0]);
    drop(w);
}

/* wiki Energy: death restores run energy fully. */
/* wiki Charge Water Orb (56, 66 xp, 30 water + 3 cosmic + an unpowered orb, 3 ticks, 6 on autocast), lostcity charge_orb.rs2: cast on the
   water obelisk north of Catherby an orb charges at once and again every 6 ticks while nothing else is clicked; Charge Air Orb there
   charges nothing. */
static void test_charge_orb(void) {
    World* w = mk(29, 1);
    int water = spell_row(SKILL_SPELL_LOC, fx_obj("water_orb"), OSRS_OBJ_NONE), air = spell_row(SKILL_SPELL_LOC, fx_obj("air_orb"), OSRS_OBJ_NONE);
    WorldLoc obelisk = find_def(w, osrs_world_def_of_cache_id(S, SKILL_TARGET_IDS[SKILL_TARGET_OFF[SKILL_ROWS[water].target]]), osrs_world_pack_tile(2844, 3422, 0), 16);
    CHECK(fx_stand_by_loc(w, 0, obelisk, 0));
    lvl(w, 0, OSRS_SKILL_MAGIC, 99);
    give(w, 0, "stafforb", 3), give(w, 0, "waterrune", 90), give(w, 0, "cosmicrune", 9), give(w, 0, "airrune", 30);
    IN[0] = fx_click_loc(obelisk, WORLD_OP_SPELL), IN[0].spell = (uint16_t)(air + 1);
    for (int k = 0; k < 4; k++) step(w);
    CHECK(held(w, 0, "air_orb") == 0 && held(w, 0, "stafforb") == 3 && held(w, 0, "airrune") == 30);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_MAGIC), casts[3] = {0}, n = 0;
    IN[0] = fx_click_loc(obelisk, WORLD_OP_SPELL), IN[0].spell = (uint16_t)(water + 1);
    for (int k = 0; k < 30; k++) {
        uint32_t before = held(w, 0, "water_orb");
        step(w);
        if (held(w, 0, "water_orb") > before && n < 3) casts[n++] = w->tick;
    }
    CHECK(n == 3 && casts[1] == casts[0] + 6 && casts[2] == casts[1] + 6);
    CHECK(held(w, 0, "stafforb") == 0 && held(w, 0, "waterrune") == 0 && held(w, 0, "cosmicrune") == 0 && xp(w, 0, OSRS_SKILL_MAGIC) == xp0 + 3 * 660);
    printf("charge water orb: 3 orbs at ticks %u, %u, %u (autocast every 6), 66 xp each; charge air orb on the water obelisk does nothing\n", casts[0],
           casts[1], casts[2]);
    drop(w);
}

/* The Ectofuntus (wiki Ectofuntus, Bone grinder, Pool of Slime): every bucket held filled at the pool 3 ticks apart, every bone of the kind
   ground at the loader with a pot 21 ticks apart, one Worship taking every set held at 18 xp (4x bones) and giving the pot and bucket back
   with 5 tokens owed a set (ectofuntus.qst ecto_owed), and none at 1000 owed. */
static void test_ectofuntus(void) {
    World* w = mk(31, 1);
    WorldLoc pool = world_loc_find(w, osrs_world_pack_tile(3683, 9886, 0), osrs_world_def_of_cache_id(S, 17116), 10 << 2);
    WorldLoc loader = find_def(w, osrs_world_def_of_cache_id(S, 16654), osrs_world_pack_tile(3660, 3525, 1), 4);
    WorldLoc font = find_def(w, osrs_world_def_of_cache_id(S, 16648), osrs_world_pack_tile(3658, 3518, 0), 4);
    uint32_t got[3], n = 0;
    CHECK(fx_stand_by_loc(w, 0, pool, 0));
    give(w, 0, "bucket_empty", 3);
    IN[0] = fx_click_loc(pool, WORLD_OP_USE), IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bucket_empty"));
    for (int k = 0; k < 20 && n < 3; k++) {
        uint32_t b = held(w, 0, "bucket_ectoplasm");
        step(w);
        if (held(w, 0, "bucket_ectoplasm") > b) got[n++] = w->tick;
    }
    CHECK(n == 3 && got[1] == got[0] + 3 && got[2] == got[1] + 3 && !held(w, 0, "bucket_empty"));
    CHECK(fx_stand_by_loc(w, 0, loader, 0));
    give(w, 0, "bones", 2), give(w, 0, "pot_empty", 2);
    IN[0] = fx_click_loc(loader, WORLD_OP_USE), IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("bones"));
    uint32_t t0 = w->tick;
    n = 0;
    for (int k = 0; k < 60 && n < 2; k++) {
        uint32_t b = held(w, 0, "pot_bonemeal");
        step(w);
        if (held(w, 0, "pot_bonemeal") > b) got[n++] = w->tick;
    }
    CHECK(n == 2 && got[1] == got[0] + 21 && !held(w, 0, "bones") && !held(w, 0, "pot_empty"));
    printf("ectofuntus: buckets filled 3 ticks apart; bonemeal %u ticks after the use, then 21 apart\n", got[0] - t0);
    CHECK(fx_stand_by_loc(w, 0, font, 0));
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_PRAYER);
    IN[0] = fx_click_loc(font, 1);
    for (int k = 0; k < 14; k++) step(w);
    CHECK(xp(w, 0, OSRS_SKILL_PRAYER) == xp0 + 360 && held(w, 0, "pot_empty") == 2 && held(w, 0, "bucket_empty") == 2 && held(w, 0, "bucket_ectoplasm") == 1 &&
          !held(w, 0, "pot_bonemeal") && osrs_quest_var_get(w->agents[0].quest, OSRS_QUEST_VAR_ECTO_OWED) == 10);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_VAR_ECTO_OWED, 1000);
    give(w, 0, "pot_bonemeal", 1);
    IN[0] = fx_click_loc(font, 1);
    for (int k = 0; k < 8; k++) step(w);
    CHECK(held(w, 0, "pot_bonemeal") == 1 && xp(w, 0, OSRS_SKILL_PRAYER) == xp0 + 360 && osrs_quest_var_get(w->agents[0].quest, OSRS_QUEST_VAR_ECTO_OWED) == 1000);
    drop(w);
}

static void test_death_energy(void) {
    World* w = mk(12, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    w->agents[0].p.run_energy = 1234;
    world_death_respawn(w, 0);
    CHECK(w->agents[0].p.run_energy == OSRS_RUN_ENERGY_FULL);
    drop(w);
}

/* Replacing the rubbed amulet while its menu is open must not spend either the replacement or another matching amulet. */
static void test_jewel_slot(void) {
    World* w = mk(12, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    give(w, 0, "amulet_of_glory_4", 2);
    uint16_t glory = fx_obj("amulet_of_glory_4");
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = WORLD_JEWEL_FAMILIES[wso_jewel(glory)->family].op};
    step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_DIALOG);
    CHECK(w_inv_del(w, 0, glory, 1) == 1);
    give(w, 0, "amulet_of_glory_3", 1);
    IN[0].modal_op = 1;
    for (int i = 0; i < 5; i++) step(w);
    CHECK(w->agents[0].modal == WORLD_MODAL_NONE && w->agents[0].p.x == 3222 && w->agents[0].p.y == 3218);
    CHECK(held(w, 0, "amulet_of_glory_4") == 1 && held(w, 0, "amulet_of_glory_3") == 1);
    drop(w);
}

static void test_teleport(void) {
    int r = -1;
    for (int k = 0; k < SKILL_ROW_COUNT && r < 0; k++)
        if (SKILL_ROWS[k].kind == SKILL_ROW_SPELL && OX->row_on[k] && SKILL_SPELL[SKILL_ROWS[k].aux].type == SKILL_SPELL_TELEPORT && SKILL_ROWS[k].level == 25)
            r = k;
    CHECK(r >= 0 && SKILL_ROWS[r].xp_tenths == 350);
    uint32_t dest = SKILL_DEST[SKILL_SPELL[SKILL_ROWS[r].aux].dest_first];
    for (uint64_t seed = 1; seed <= 20; seed++) {
        World* w = mk(seed, 1);
        world_agent_place(w, 0, 3222, 3218, 0);
        lvl(w, 0, OSRS_SKILL_MAGIC, 25);
        for (int i = 0; i < SKILL_ROWS[r].in_count; i++) w_inv_add(w, 0, SKILL_IO[SKILL_ROWS[r].io_first + i].obj, SKILL_IO[SKILL_ROWS[r].io_first + i].qty_min);
        uint32_t xp0 = xp(w, 0, OSRS_SKILL_MAGIC);
        cast(w, 0, r, -1);
        step(w);
        uint32_t t0 = w->tick;
        CHECK(osrs_obj_inv_free_slots(&w->agents[0].inv) == OSRS_INVENTORY_SIZE && xp(w, 0, OSRS_SKILL_MAGIC) == xp0 && w->agents[0].action_delay == t0 + 5);
        step(w);
        step(w);
        CHECK(w->agents[0].p.x == 3222 && xp(w, 0, OSRS_SKILL_MAGIC) == xp0);
        step(w);
        CHECK(w->agents[0].p.x != 3222 && fx_cheb(dest, (uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y) <= SKILL_TELEPORT_RADIUS);
        CHECK(xp(w, 0, OSRS_SKILL_MAGIC) == xp0 + 350);
        drop(w);
    }
    World* w = mk(1, 1);
    uint32_t wx = 0, wy = 0;
    for (uint32_t y = 3520; y < 4000 && !wx; y++)
        for (uint32_t x = 3000; x < 3300 && !wx; x++)
            if ((osrs_world_area(S, x, y, 0) & OSRS_WORLD_AREA_WILDY_LEVEL) == 21 && world_step_mask(w, x, y, 0)) wx = x, wy = y;
    world_agent_place(w, 0, wx, wy, 0);
    lvl(w, 0, OSRS_SKILL_MAGIC, 25);
    for (int i = 0; i < SKILL_ROWS[r].in_count; i++) w_inv_add(w, 0, SKILL_IO[SKILL_ROWS[r].io_first + i].obj, SKILL_IO[SKILL_ROWS[r].io_first + i].qty_min);
    uint32_t xpw = xp(w, 0, OSRS_SKILL_MAGIC);
    cast(w, 0, r, -1);
    step(w), step(w), step(w), step(w);
    CHECK(wx && w->agents[0].p.x == (int)wx && xp(w, 0, OSRS_SKILL_MAGIC) == xpw);
    printf("teleport: cast at t, landing and xp at t+3, skilling clock t+5, within %d of %u,%u; refused at wilderness level 21 (%u,%u)\n", SKILL_TELEPORT_RADIUS,
           osrs_world_tile_x(dest), osrs_world_tile_y(dest), wx, wy);
    drop(w);

    w = mk(2, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    CHECK(w->tick == 0 && wso_home_refusal(w, 0) == WORLD_MSG_NONE);
    step(w);
    CHECK(w->tick == 1 && wso_home_refusal(w, 0) == WORLD_MSG_NONE);
    w->agents[0].c.pvn_last = w->tick;
    CHECK(wso_home_refusal(w, 0) == WORLD_MSG_CANT_NOW);
    drop(w);
}

/* ---- runecraft ---- */

static WorldLoc find_def(World* w, uint16_t def, uint32_t tile, int radius) {
    WorldLoc locs[512];
    uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), plane = osrs_world_tile_plane(tile);
    for (int zx = -radius / 8 - 1; zx <= radius / 8 + 1; zx++)
        for (int zy = -radius / 8 - 1; zy <= radius / 8 + 1; zy++)
            for (uint32_t p = 0; p < 4; p++) {
                uint32_t zone = osrs_world_zone(S, x + (uint32_t)(zx * 8), y + (uint32_t)(zy * 8), p);
                if (zone >> 8 == OSRS_WORLD_VOID_SLOT) continue;
                int n = world_zone_locs(w, zone, locs, 512);
                for (int i = 0; i < n; i++)
                    if (locs[i].def == def) return locs[i];
            }
    (void)plane;
    fprintf(stderr, "no def %u near %u,%u\n", def, x, y);
    abort();
}

static void test_runecraft(void) {
    World* w = mk(13, 1);
    const SkillRuins* ru = &SKILL_RUINS[0];
    WorldLoc ruins = find_def(w, osrs_world_def_of_cache_id(S, ru->ruins_loc), osrs_world_pack_tile(2985, 3292, 0), 8);
    CHECK(fx_stand_by_loc(w, 0, ruins, 0));
    give(w, 0, "air_talisman", 1);
    give(w, 0, "blankrune_high", 27);
    lvl(w, 0, OSRS_SKILL_RUNECRAFT, 11);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_RUNECRAFT);
    IN[0] = fx_click_loc(ruins, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("air_talisman"));
    step(w);
    CHECK(osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, w->agents[0].plane) == ru->enter);
    uint16_t altar_def = WORLD_NONE16;
    for (uint32_t d = 0; d < S->loc_def_count && altar_def == WORLD_NONE16; d++)
        if (OX->def_rc[d * WSO_RC_ROWS] != WORLD_NONE16 && SKILL_IO[SKILL_ROWS[OX->def_rc[d * WSO_RC_ROWS]].io_first + 1].obj == fx_obj("airrune"))
            altar_def = (uint16_t)d;
    WorldLoc altar = find_def(w, altar_def, ru->enter, 24);
    CHECK(fx_stand_by_loc(w, 0, altar, 0));
    IN[0] = fx_click_loc(altar, OX->def_rc_op[altar_def]);
    step(w);
    CHECK(held(w, 0, "blankrune_high") == 0 && held(w, 0, "airrune") == 27 * 2 && xp(w, 0, OSRS_SKILL_RUNECRAFT) == xp0 + 27 * 50);
    WorldLoc portal = find_def(w, osrs_world_def_of_cache_id(S, ru->portal_loc), ru->enter, 24);
    CHECK(fx_stand_by_loc(w, 0, portal, 0));
    IN[0] = fx_click_loc(portal, OX->def_portal_op[portal.def]);
    step(w);
    CHECK(osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, w->agents[0].plane) == ru->exit);
    const SkillRuins* er = NULL;
    for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]) && !er; i++)
        if (SKILL_RUINS[i].talisman == fx_obj("earth_talisman")) er = &SKILL_RUINS[i];
    uint16_t earth_def = WORLD_NONE16;
    for (uint32_t d = 0; d < S->loc_def_count && earth_def == WORLD_NONE16; d++)
        if (OX->def_rc[d * WSO_RC_ROWS] != WORLD_NONE16 && SKILL_IO[SKILL_ROWS[OX->def_rc[d * WSO_RC_ROWS]].io_first + 1].obj == fx_obj("earthrune"))
            earth_def = (uint16_t)d;
    WorldLoc earth = find_def(w, earth_def, er->enter, 24);
    CHECK(fx_stand_by_loc(w, 0, earth, 0));
    lvl(w, 0, OSRS_SKILL_RUNECRAFT, 99);
    give(w, 0, "blankrune_high", 1);
    IN[0] = fx_click_loc(earth, OX->def_rc_op[earth_def]);
    step(w);
    CHECK(held(w, 0, "earthrune") == 4);
    w->agents[0].p.current[OSRS_SKILL_RUNECRAFT] = 104;
    give(w, 0, "blankrune_high", 1);
    IN[0] = fx_click_loc(earth, OX->def_rc_op[earth_def]);
    step(w);
    CHECK(held(w, 0, "earthrune") == 4 + 5);
    printf("runecraft earth: one essence gives 4 runes at 99, 5 at 99 + 5 boost\n");
    printf("runecraft air: talisman on the ruins lands inside at once, 27 pure essence -> 54 air runes at 11, 135 xp, portal to %u,%u\n",
           osrs_world_tile_x(ru->exit), osrs_world_tile_y(ru->exit));
    drop(w);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    OsrsWorldStatic s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    IX = wsk_index_create(S);
    OX = wso_index_create(S);
    SC = world_scratch_create();
    static const char* const kinds[] = {"gather_loc", "gather_npc", "produce", "firemaking", "tan", "pickpocket", "stall", "chest", "obstacle", "runecraft", "bury", "spell", "plant", "trap"};
    _Static_assert(sizeof(kinds) / sizeof(kinds[0]) == SKILL_ROW_KIND_COUNT, "missing skill row label");
    printf("disabled rows (masked):");
    for (int k = SKILL_ROW_PICKPOCKET; k < SKILL_ROW_KIND_COUNT; k++) printf(" %s %u", kinds[k], OX->disabled[k]);
    printf("\n");
    test_energy_formulas();
    test_energy_world();
    test_pickpocket();
    test_dodgy_necklace();
    double x1 = pick_rate(1, 6000), x99 = pick_rate(99, 6000);
    CHECK(x1 > 5000 && x1 < 12000 && x99 > x1 && x99 <= 24000);
    test_stall_chest();
    test_bury();
    test_altar();
    test_alchemy();
    test_superheat();
    test_chaos_gauntlets();
    test_elemental_weakness();
    test_heat_table();
    test_rune_staves();
    test_enchant();
    test_charge_orb();
    test_ectofuntus();
    test_death_energy();
    test_jewel_slot();
    test_teleport();
    test_runecraft();
    printf("test_world_skill_other: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
