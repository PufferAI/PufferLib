/* Solo instanced Vorkath encounter E2E tests against world.bin (OSRS_WORLD_BIN).
   Covers Dragon Slayer II gate, Rellekka <-> Ungael boat & Torfinn transport, Ice Chunks entry/exit,
   multi-agent solo instance isolation, Sleeping -> Awake Poke wake, Salve(ei)/DHCB/DHL boosts,
   standard attacks + OSRS Wiki Dragonfire mitigation + Venom + Pink prayer disable + Deadly Fireball
   dodge/ring/direct hit, 6-attack alternating special cycle, Acid Phase (25 rapid-fire strikes dodge/hit,
   acid pool damage & 100% boss leech, 50% damage taken), Zombified Spawn Phase (freeze, boss immunity,
   Crumble Undead guaranteed one-shot + non-undead refusal, explosion), kill + wiki loot + private drops +
   respawn to Sleeping Vorkath, Torfinn retrieval, and determinism. */
#include "ocean/osrs/tests/world_boss_fixture.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"

static void complete_ds2(World* w, uint32_t agent) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_DRAGONSLAYER2];
    osrs_quest_var_set(w->agents[agent].quest, d->progress, d->endstate);
}

static uint16_t find_crumble_undead_row(void) {
    for (uint16_t r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_SPELL && SKILL_SPELL[SKILL_ROWS[r].aux].tier == SKILL_CRUMBLE_UNDEAD_TIER)
            return r;
    fprintf(stderr, "missing Crumble Undead row\n");
    abort();
}

static void enter_and_wake(World* w, uint32_t agent) {
    world_agent_place(w, agent, WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_OUT_Y, 0);
    IN[agent] = click_loc_cid(w, WORLD_VORKATH_ICE_X, 4053, 0, WORLD_LOC_VORKATH_ICE_CHUNKS, 1);
    step(w);
    uint32_t boss = w->combat.vorkath[agent].boss_npc;
    IN[agent] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = 1};
    for (int t = 0; t < 20 && w->combat.vorkath[agent].state == WORLD_VORKATH_ASLEEP; t++) step(w);
    for (int t = 0; t < 10 && w->combat.vorkath[agent].state != WORLD_VORKATH_AWAKE; t++) step(w);
}

static void test_ds2_gate_and_transport(void) {
    printf("ds2 gate, Rellekka <-> Ungael boat, Torfinn, and Ice Chunks\n");
    World* w = world_create(S, 101, 1);
    max_combat_stats(w, 0);
    world_agent_place(w, 0, 2640, 3697, 0);
    uint32_t torf_rel = require_static_npc(WORLD_NPC_TORFINN_RELLEKKA);
    uint32_t torf_ung = require_static_npc(WORLD_NPC_TORFINN_UNGAEL);

    /* Without DS2: boat and Torfinn and Ice Chunks all refuse with WORLD_MSG_QUEST_REQUIRED. */
    IN[0] = click_loc_cid(w, 2638, 3696, 0, WORLD_LOC_UNGAEL_BOAT_RELLEKKA, 1);
    step(w);
    CHECK("Rellekka boat refuses without DS2", w->agents[0].message == WORLD_MSG_QUEST_REQUIRED && w->agents[0].p.x == 2640);

    IN[0] = (WorldInput){.handle = torf_rel, .click = WORLD_CLICK_NPC, .op = 3};
    step(w);
    CHECK("Torfinn refuses without DS2", w->agents[0].message == WORLD_MSG_QUEST_REQUIRED && w->agents[0].p.x < 2650 && w->agents[0].p.y < 3800);


    world_agent_place(w, 0, WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_OUT_Y, 0);
    IN[0] = click_loc_cid(w, WORLD_VORKATH_ICE_X, 4053, 0, WORLD_LOC_VORKATH_ICE_CHUNKS, 1);
    step(w);
    CHECK("Ice Chunks refuse without DS2", w->agents[0].message == WORLD_MSG_QUEST_REQUIRED &&
          w->agents[0].p.y == WORLD_VORKATH_ICE_OUT_Y && w->combat.vorkath == NULL && w->combat.vorkath_n == 0);

    /* Complete DS2: Rellekka boat -> Ungael -> Ungael boat -> Rellekka -> Torfinn -> Ungael -> Ice Chunks. */
    complete_ds2(w, 0);
    world_agent_place(w, 0, 2640, 3697, 0);
    IN[0] = click_loc_cid(w, 2638, 3696, 0, WORLD_LOC_UNGAEL_BOAT_RELLEKKA, 1);
    for (int t = 0; t < 10 && w->agents[0].p.x == 2640; t++) step(w);
    CHECK("Rellekka boat sails to Ungael", w->agents[0].p.x == WORLD_VORKATH_UNGAEL_X && w->agents[0].p.y == WORLD_VORKATH_UNGAEL_Y);

    IN[0] = click_loc_cid(w, 2275, 4032, 0, WORLD_LOC_UNGAEL_BOAT, 1);
    for (int t = 0; t < 10 && w->agents[0].p.x == WORLD_VORKATH_UNGAEL_X; t++) step(w);
    CHECK("Ungael boat sails to Rellekka", w->agents[0].p.x == WORLD_VORKATH_RELLEKKA_X && w->agents[0].p.y == WORLD_VORKATH_RELLEKKA_Y);

    IN[0] = (WorldInput){.handle = torf_rel, .click = WORLD_CLICK_NPC, .op = 3};
    for (int t = 0; t < 10 && w->agents[0].p.x == WORLD_VORKATH_RELLEKKA_X; t++) step(w);
    CHECK("Torfinn Rellekka sails to Ungael", w->agents[0].p.x == WORLD_VORKATH_UNGAEL_X && w->agents[0].p.y == WORLD_VORKATH_UNGAEL_Y);

    IN[0] = (WorldInput){.handle = torf_ung, .click = WORLD_CLICK_NPC, .op = 3};
    for (int t = 0; t < 10 && w->agents[0].p.x == WORLD_VORKATH_UNGAEL_X; t++) step(w);
    CHECK("Torfinn Ungael sails to Rellekka", w->agents[0].p.x == WORLD_VORKATH_RELLEKKA_X && w->agents[0].p.y == WORLD_VORKATH_RELLEKKA_Y);

    world_agent_place(w, 0, WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_OUT_Y, 0);
    IN[0] = click_loc_cid(w, WORLD_VORKATH_ICE_X, 4053, 0, WORLD_LOC_VORKATH_ICE_CHUNKS, 1);
    step(w);
    CHECK("Ice Chunks enter arena and spawn Sleeping Vorkath",
          w->agents[0].p.x == WORLD_VORKATH_ICE_X && w->agents[0].p.y == WORLD_VORKATH_ICE_IN_Y &&
          w->combat.vorkath_n == 1 && w->combat.vorkath[0].active && w->combat.vorkath[0].state == WORLD_VORKATH_ASLEEP &&
          world_npc_type(w, w->combat.vorkath[0].boss_npc) == WORLD_NPC_VORKATH_SLEEPING);

    IN[0] = click_loc_cid(w, WORLD_VORKATH_ICE_X, 4053, 0, WORLD_LOC_VORKATH_ICE_CHUNKS, 1);
    step(w);
    CHECK("Ice Chunks exit cleans up instance",
          w->agents[0].p.y == WORLD_VORKATH_ICE_OUT_Y && w->combat.vorkath_n == 0 && !w->combat.vorkath[0].active);
    world_destroy(w);
}

static void collect_from_torfinn(World* w, uint32_t torfinn) {
    IN[0] = (WorldInput){.handle = torfinn, .click = WORLD_CLICK_NPC, .op = 4};
    for (int t = 0; t < 4; t++) step(w);
}

static void test_torfinn_retrieval(void) {
    printf("Vorkath death, Torfinn collection, and loss on another unsafe death\n");
    const uint16_t bow = 20997, bones = 526;
    uint32_t torfinn = require_static_npc(WORLD_NPC_TORFINN_RELLEKKA);
    for (int funded = 0; funded <= 1; funded++) {
        World* w = world_create(S, 111, 1);
        WorldAgent* a = &w->agents[0];
        WorldBank* bank = &w->banks[0];
        complete_ds2(w, 0);
        max_combat_stats(w, 0);
        enter_and_wake(w, 0);
        CHECK("bring five twisted bows", w_inv_add(w, 0, bow, 5));
        if (funded) CHECK("bank two fees", wb_put(bank, WORLD_OBJ_COINS, 200000) == WB_OK);
        a->p.current[OSRS_SKILL_HITPOINTS] = 0;
        for (int t = 0; t < 10; t++) step(w);
        CHECK("normal respawn, three bows protected, no grave or automatic charge",
              a->c.life == WORLD_LIFE_ALIVE && world_cheb(a->p.x, a->p.y, WORLD_RESPAWN_X, WORLD_RESPAWN_Y) <= WORLD_RESPAWN_RADIUS &&
              !w->combat.vorkath_n && !w->combat.graves[0].n && !w->combat.offices[0].n &&
              w_inv_count(w, 0, bow) == 3 && !w->tally[0].retrieval_fees &&
              wb_count(bank, WORLD_OBJ_COINS) == (funded ? 200000u : 0u));
        CHECK("Torfinn holds both unprotected bows for a single flat fee",
              w->combat.retrieval && w->combat.retrieval[0].service == WORLD_RETRIEVAL_VORKATH &&
              w->combat.retrieval[0].n == 2 && w->combat.retrieval[0].fee == 100000);
        world_agent_place(w, 0, WORLD_VORKATH_RELLEKKA_X, WORLD_VORKATH_RELLEKKA_Y, 0);
        if (!funded) {
            collect_from_torfinn(w, torfinn);
            CHECK("no free collection when broke", w_inv_count(w, 0, bow) == 3 &&
                  w->combat.retrieval && w->combat.retrieval[0].fee == 100000 && w->combat.retrieval[0].n == 2);
            a->p.current[OSRS_SKILL_HITPOINTS] = 0;
            for (int t = 0; t < 10; t++) step(w);
            CHECK("second unsafe death forfeits the held bows",
                  w->tally[0].deaths == 2 && (!w->combat.retrieval || !w->combat.retrieval[0].n));
            CHECK("fund after forfeiture", wb_put(bank, WORLD_OBJ_COINS, 100000) == WB_OK);
            world_agent_place(w, 0, WORLD_VORKATH_RELLEKKA_X, WORLD_VORKATH_RELLEKKA_Y, 0);
            collect_from_torfinn(w, torfinn);
            CHECK("forfeited bows cannot be bought back", w_inv_count(w, 0, bow) == 3 &&
                  wb_count(bank, WORLD_OBJ_COINS) == 100000 && !w->tally[0].retrieval_fees);
        } else {
            CHECK("fill inventory", w_inv_add(w, 0, bones, OSRS_INVENTORY_SIZE - 3));
            collect_from_torfinn(w, torfinn);
            CHECK("full inventory leaves the bank and claim untouched",
                  wb_count(bank, WORLD_OBJ_COINS) == 200000 && !w->tally[0].retrieval_fees &&
                  w->combat.retrieval && w->combat.retrieval[0].n == 2 && w->combat.retrieval[0].fee == 100000);
            CHECK("make room for one bow", w_inv_del(w, 0, bones, 1) == 1);
            collect_from_torfinn(w, torfinn);
            CHECK("first bow costs the full fee", w_inv_count(w, 0, bow) == 4 &&
                  wb_count(bank, WORLD_OBJ_COINS) == 100000 && w->tally[0].retrieval_fees == 100000 &&
                  w->combat.retrieval && w->combat.retrieval[0].n == 1 && !w->combat.retrieval[0].fee);
            CHECK("make room for the rest and a repeat click", w_inv_del(w, 0, bones, 2) == 2);
            IN[0] = (WorldInput){.handle = torfinn, .click = WORLD_CLICK_NPC, .op = 3};
            for (int t = 0; t < 10 && a->p.y < 4000; t++) step(w);
            CHECK("sailing to Ungael does not collect the remaining bow",
                  a->p.x == WORLD_VORKATH_UNGAEL_X && a->p.y == WORLD_VORKATH_UNGAEL_Y && w_inv_count(w, 0, bow) == 4);
            uint32_t ungael = require_static_npc(WORLD_NPC_TORFINN_UNGAEL);
            collect_from_torfinn(w, ungael);
            CHECK("Ungael Torfinn returns the remaining bow for free", w_inv_count(w, 0, bow) == 5 && wb_count(bank, WORLD_OBJ_COINS) == 100000);
            collect_from_torfinn(w, ungael);
            CHECK("no duplicate items or fees", w_inv_count(w, 0, bow) == 5 &&
                  wb_count(bank, WORLD_OBJ_COINS) == 100000 && w->tally[0].retrieval_fees == 100000);
        }
        world_destroy(w);
    }
}

static void test_solo_instancing_isolation(void) {
    printf("solo instancing isolation (2 simultaneous agents)\n");
    World* w = world_create(S, 202, 2);
    for (uint32_t a = 0; a < 2; a++) {
        max_combat_stats(w, a);
        complete_ds2(w, a);
        world_agent_place(w, a, WORLD_VORKATH_ICE_X, WORLD_VORKATH_ICE_OUT_Y, 0);
        IN[a] = click_loc_cid(w, WORLD_VORKATH_ICE_X, 4053, 0, WORLD_LOC_VORKATH_ICE_CHUNKS, 1);
    }
    step(w);
    uint32_t b0 = w->combat.vorkath[0].boss_npc;
    uint32_t b1 = w->combat.vorkath[1].boss_npc;
    CHECK("both agents have distinct Vorkath instances",
          w->combat.vorkath_n == 2 && b0 != b1 && world_npc_for(w, b0, 0) && !world_npc_for(w, b0, 1) &&
          world_npc_for(w, b1, 1) && !world_npc_for(w, b1, 0));

    /* Agent 0 pokes and wakes its Vorkath; Agent 1's Vorkath stays asleep. */
    IN[0] = (WorldInput){.handle = b0, .click = WORLD_CLICK_NPC, .op = 1};
    for (int t = 0; t < 20 && w->combat.vorkath[0].state != WORLD_VORKATH_AWAKE; t++) step(w);
    CHECK("Agent 0 woke Awake Vorkath while Agent 1 stays asleep",
          w->combat.vorkath[0].state == WORLD_VORKATH_AWAKE && world_npc_type(w, b0) == WORLD_NPC_VORKATH_AWAKE &&
          w->combat.vorkath[1].state == WORLD_VORKATH_ASLEEP && world_npc_type(w, b1) == WORLD_NPC_VORKATH_SLEEPING);

    /* Agent 1 leaves via Ice Chunks; Agent 0's fight stays live. */
    IN[1] = click_loc_cid(w, WORLD_VORKATH_ICE_X, 4053, 0, WORLD_LOC_VORKATH_ICE_CHUNKS, 1);
    step(w);
    CHECK("Agent 1 exit does not disturb Agent 0",
          w->combat.vorkath_n == 1 && !w->combat.vorkath[1].active && w->combat.vorkath[0].active &&
          w->combat.vorkath[0].state == WORLD_VORKATH_AWAKE && world_npc_active(w, b0));
    world_destroy(w);
}

static void test_dragonfire_and_gear_bonuses(void) {
    printf("dragonfire mitigation table and Salve(ei)/DHCB/DHL boosts\n");
    World* w = world_create(S, 303, 1);
    max_combat_stats(w, 0);
    WorldAgent* a = &w->agents[0];
    uint32_t t = 100;

    CHECK("unprotected burnt=80 resist=50", world_vorkath_dragonfire_max(a, t, 0, 0) == 80 && world_vorkath_dragonfire_max(a, t, 1, 0) == 50);
    CHECK("unprotected coloured burnt=75", world_vorkath_dragonfire_max(a, t, 0, 1) == 75);

    a->worn.obj[OSRS_WEARPOS_LEFT_HAND] = 1540; /* Anti-dragon shield */
    a->worn.count[OSRS_WEARPOS_LEFT_HAND] = 1;
    CHECK("shield alone=20 coloured=15", world_vorkath_dragonfire_max(a, t, 0, 0) == 20 && world_vorkath_dragonfire_max(a, t, 0, 1) == 15);

    a->c.q->antifire_until = t + 100;
    CHECK("antifire+shield=10 coloured=5", world_vorkath_dragonfire_max(a, t, 0, 0) == 10 && world_vorkath_dragonfire_max(a, t, 0, 1) == 5);

    a->c.q->super_antifire_until = t + 100;
    CHECK("super antifire+shield=0", world_vorkath_dragonfire_max(a, t, 0, 0) == 0 && world_vorkath_dragonfire_max(a, t, 0, 1) == 0);

    a->worn.obj[OSRS_WEARPOS_LEFT_HAND] = OSRS_OBJ_NONE;
    a->worn.count[OSRS_WEARPOS_LEFT_HAND] = 0;
    a->c.prayers_on = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC);
    CHECK("super antifire+protect magic=10 coloured=5", world_vorkath_dragonfire_max(a, t, 0, 0) == 10 && world_vorkath_dragonfire_max(a, t, 0, 1) == 5);

    a->c.q->super_antifire_until = 0;
    a->c.q->antifire_until = 0;
    CHECK("protect magic alone=30 coloured=25", world_vorkath_dragonfire_max(a, t, 0, 0) == 30 && world_vorkath_dragonfire_max(a, t, 0, 1) == 25);

    /* Verify Vorkath NPC def flags: undead + dragon + boss + 750 HP + 7x7. */
    uint32_t vdef = osrs_npc_def_index(WORLD_NPC_VORKATH_AWAKE);
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[vdef];
    CHECK("Vorkath 8061 def has 750 HP, size 7, UNDEAD + DRAGON + BOSS",
          d->hp == 750 && d->size == 7 && d->attack_speed == 5 &&
          (d->flags & (OSRS_NPC_UNDEAD | OSRS_NPC_DRAGON | OSRS_NPC_BOSS)) == (OSRS_NPC_UNDEAD | OSRS_NPC_DRAGON | OSRS_NPC_BOSS));

    /* Verify Salve(ei) + DHCB and Salve(ei) + DHL multiplicative boosts (applied once each, no double-apply). */
    a->worn.obj[OSRS_WEARPOS_FRONT] = WORLD_OBJ_SALVE_EI;
    a->worn.count[OSRS_WEARPOS_FRONT] = 1;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_DRAGON_HUNTER_XBOW;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = 21944;
    a->worn.count[OSRS_WEARPOS_QUIVER] = 100;
    WorldWorn rw = world_worn(a);
    WorldGearRollMod rb = world_gear_ranged_mod(w, a, rw.b, FIGHT_STYLE_RAPID, 0, vdef, 0, 0);
    WorldGearRollMod rd = world_gear_ranged_mod(w, a, rw.b, FIGHT_STYLE_RAPID, 0, vdef, 1, 0);
    int ratt = rd.att_roll, rmh = rd.max_hit;
    world_slayer_roll(a, vdef, ATTACK_STYLE_RANGED, &ratt, &rmh);
    CHECK("Salve(ei) + DHCB boosts ranged (+30%/+25% once then +20% Salve)",
          rd.att_roll == rb.att_roll * 13 / 10 && rd.max_hit == rb.max_hit * 5 / 4 &&
          ratt == rd.att_roll * 6 / 5 && rmh == rd.max_hit * 6 / 5);

    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_DRAGON_HUNTER_LANCE;
    WorldWorn mw = world_worn(a);
    WorldGearRollMod mb = world_gear_melee_mod(w, a, mw.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_STAB, vdef, 7, 0, 0, 0);
    WorldGearRollMod md = world_gear_melee_mod(w, a, mw.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_STAB, vdef, 7, 0, 1, 0);
    int matt = md.att_roll, mmh = md.max_hit;
    world_slayer_roll(a, vdef, ATTACK_STYLE_MELEE, &matt, &mmh);
    CHECK("Salve(ei) + DHL boosts melee (+20% once then +20% Salve)",
          md.att_roll == mb.att_roll * 6 / 5 && md.max_hit == mb.max_hit * 6 / 5 &&
          matt == md.att_roll * 6 / 5 && mmh == md.max_hit * 6 / 5);
    world_destroy(w);
}

static void test_standard_attacks_and_fireball(void) {
    printf("standard attacks, venom, pink prayer disable, and deadly fireball dodge\n");
    World* w = world_create(S, 404, 1);
    max_combat_stats(w, 0);
    complete_ds2(w, 0);
    enter_and_wake(w, 0);
    WorldAgent* a = &w->agents[0];
    WorldVorkathInstance* v = &w->combat.vorkath[0];
    a->worn.obj[OSRS_WEARPOS_LEFT_HAND] = 1540;
    a->worn.count[OSRS_WEARPOS_LEFT_HAND] = 1;
    a->c.q->super_antifire_until = 100000;

    int seen_melee = 0, seen_magic = 0, seen_ranged = 0, seen_df = 0, seen_venom = 0, seen_pink = 0, seen_fb = 0;
    int pink_disabled_prayers = 0, venom_applied = 0, fb_dodged = 0;
    int specials_seen[2] = {0, 0};

    for (int t = 0; t < 600; t++) {
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->p.current[OSRS_SKILL_PRAYER] = 99;
        if (!a->c.prayers) {
            world_prayers_set(a, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
            a->c.prayers_on = a->c.prayers;
        }
        /* Stay adjacent to Vorkath so melee can also roll; dodge fireball if active. */
        if (v->fb_active && v->fb_tick == w->tick + 1) {
            int nx = v->fb_x >= 2273 ? v->fb_x - 2 : v->fb_x + 2;
            world_agent_place(w, 0, (uint32_t)nx, v->fb_y, 0);
            int hp_before = a->p.current[OSRS_SKILL_HITPOINTS];
            step(w);
            if (a->p.current[OSRS_SKILL_HITPOINTS] == hp_before) fb_dodged = 1;
            continue;
        }
        if (v->phase == WORLD_VORKATH_PHASE_ACID) {
            specials_seen[0]++;
            v->phase = WORLD_VORKATH_PHASE_NORMAL;
            v->strikes_left = 0;
            v->pool_n = 0;
            v->strike_n = 0;
        } else if (v->phase == WORLD_VORKATH_PHASE_SPAWN) {
            specials_seen[1]++;
            world_vorkath_clear_phase(w, 0, v);
        }
        if (a->p.y != 4061) world_agent_place(w, 0, 2272, 4061, 0);
        uint8_t prev_atk = v->last_attack;
        (void)prev_atk;
        uint32_t prev_clk = w->combat.npc[v->boss_npc].action_clock;
        step(w);
        if (w->combat.npc[v->boss_npc].action_clock != prev_clk) {
            switch (v->last_attack) {
                case WORLD_VORKATH_ATK_MELEE: seen_melee++; break;
                case WORLD_VORKATH_ATK_MAGIC: seen_magic++; break;
                case WORLD_VORKATH_ATK_RANGED: seen_ranged++; break;
                case WORLD_VORKATH_ATK_DRAGONFIRE: seen_df++; break;
                case WORLD_VORKATH_ATK_VENOM: seen_venom++; break;
                case WORLD_VORKATH_ATK_PINK: seen_pink++; break;
                case WORLD_VORKATH_ATK_FIREBALL: seen_fb++; break;
                default: break;
            }
        }
        if (seen_pink && !a->c.prayers && !a->c.prayers_on) pink_disabled_prayers = 1;
        if (a->c.toxin == WORLD_TOXIN_VENOM) {
            venom_applied = 1;
            a->c.toxin = 0;
        }
    }
    CHECK("observed all 7 standard attacks", seen_melee && seen_magic && seen_ranged && seen_df && seen_venom && seen_pink && seen_fb);
    CHECK("pink dragonfire disabled prayers", pink_disabled_prayers);
    CHECK("venomous dragonfire inflicted venom", venom_applied);
    CHECK("deadly fireball dodged cleanly when 2+ tiles away", fb_dodged);
    CHECK("both specials triggered in alternating cycle", specials_seen[0] > 0 && specials_seen[1] > 0);

    /* Direct hit and 1-tile ring hit on deadly fireball (ignores protection prayers + super antifire + DFS). */
    world_vorkath_clear_phase(w, 0, v);
    world_agent_place(w, 0, 2272, 4058, 0);
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    world_prayers_set(a, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC));
    a->c.prayers_on = a->c.prayers;
    v->fb_active = 1;
    v->fb_tick = w->tick + 1;
    v->fb_x = 2272;
    v->fb_y = 4058;
    w->combat.npc[v->boss_npc].action_clock = w->tick + 50;
    step(w);
    int direct_dmg = 99 - a->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("deadly fireball direct hit deals > 0 through prayer & super antifire", direct_dmg > 0);

    world_agent_place(w, 0, 2273, 4058, 0);
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    v->fb_active = 1;
    v->fb_tick = w->tick + 1;
    v->fb_x = 2272;
    v->fb_y = 4058;
    w->combat.npc[v->boss_npc].action_clock = w->tick + 50;
    step(w);
    int ring_dmg = 99 - a->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("deadly fireball 1-tile ring deals 1..60", ring_dmg >= 1 && ring_dmg <= 60);
    world_destroy(w);
}

static void test_acid_phase(void) {
    printf("acid phase: pool damage/heal, rapid-fire dodge & hit, 50%% boss damage taken\n");
    World* w = world_create(S, 505, 1);
    max_combat_stats(w, 0);
    complete_ds2(w, 0);
    enter_and_wake(w, 0);
    WorldAgent* a = &w->agents[0];
    WorldVorkathInstance* v = &w->combat.vorkath[0];
    uint32_t boss = v->boss_npc;
    WorldNpcCombat* bc = &w->combat.npc[boss];

    /* Trigger Acid Phase directly on next special turn (auto-retaliate off so player stands still). */
    a->c.auto_retaliate = 0;
    a->c.retal_tick = 0;
    a->ix.kind = WORLD_TARGET_NONE;
    a->route_n = a->route_i = 0;
    world_agent_place(w, 0, 2272, 4056, 0);
    v->attack_count = 6;
    v->next_special = 0;
    bc->action_clock = w->tick + 1;
    step(w);
    CHECK("Acid Phase entered with pools and 25 rapid-fire strikes",
          v->phase == WORLD_VORKATH_PHASE_ACID && v->pool_n == WORLD_VORKATH_POOLS && v->strikes_left == WORLD_VORKATH_ACID_STRIKES);

    /* Damage mod check: 50% damage during acid phase. */
    CHECK("Vorkath takes 50%% damage during Acid Phase", world_vorkath_damage_mod(w, boss, 40) == 20);

    /* Standing still gets hit by rapid-fire strike (25-41) and acid pool (1-10) + heals Vorkath. */
    bc->hp = 500;
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    int pool_healed = 0, strike_hit = 0;
    for (int t = 0; t < 4; t++) {
        uint16_t bhp0 = bc->hp;
        int php0 = a->p.current[OSRS_SKILL_HITPOINTS];
        step(w);
        int lost = php0 - a->p.current[OSRS_SKILL_HITPOINTS];
        int gained = (int)bc->hp - (int)bhp0;
        if (gained >= 1 && gained <= 10) pool_healed = 1;
        if (lost >= 25) strike_hit = 1;
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    }
    CHECK("standing on acid pool damages player and heals Vorkath 1-10", pool_healed);
    CHECK("standing still takes rapid-fire strike (25-41)", strike_hit);

    /* Walking continuously along 3+ clear arena tiles dodges ALL remaining rapid-fire strikes (delay 2) with 0 damage. */
    uint16_t safe_x[3], safe_y[3];
    int found = 0;
    for (int x = 2263; x <= 2281 && found < 3; x++) {
        int y = 4055;
        int clear = world_vorkath_arena_open(w, (uint32_t)x, (uint32_t)y);
        for (uint8_t p = 0; p < v->pool_n && clear; p++)
            if (v->pools[p].x == (uint16_t)x && v->pools[p].y == (uint16_t)y) clear = 0;
        if (clear) safe_x[found] = (uint16_t)x, safe_y[found] = (uint16_t)y, found++;
    }
    CHECK("found 3 clear arena tiles for acid-walk dodge", found == 3);
    /* Wait for any already-queued strikes from standing still to flush, then walk continuously across 3 safe tiles. */
    for (int t = 0; t < 3; t++) {
        world_agent_place(w, 0, safe_x[t % 3], safe_y[t % 3], 0);
        step(w);
    }
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    int dodge_dmg = 0;
    int toggle = 0;
    while (v->phase == WORLD_VORKATH_PHASE_ACID || v->strike_n > 0) {
        world_agent_place(w, 0, safe_x[toggle % 3], safe_y[toggle % 3], 0);
        toggle++;
        int before = a->p.current[OSRS_SKILL_HITPOINTS];
        step(w);
        dodge_dmg += before - a->p.current[OSRS_SKILL_HITPOINTS];
    }
    CHECK("walking continuously on clear tiles takes 0 rapid-fire and 0 acid damage", dodge_dmg == 0 && v->phase == WORLD_VORKATH_PHASE_NORMAL);
    world_destroy(w);
}

static void test_zombified_spawn_and_crumble_undead(void) {
    printf("zombified spawn: freeze, boss immunity, Crumble Undead one-shot, explosion\n");
    World* w = world_create(S, 606, 1);
    max_combat_stats(w, 0);
    complete_ds2(w, 0);
    enter_and_wake(w, 0);
    WorldAgent* a = &w->agents[0];
    WorldVorkathInstance* v = &w->combat.vorkath[0];
    uint32_t boss = v->boss_npc;
    uint16_t cu_row = find_crumble_undead_row();

    /* Give runes for Crumble Undead (Earth 557, Air 556, Chaos 562) + positive magic bonus. */
    w_inv_add(w, 0, 557, 100);
    w_inv_add(w, 0, 556, 100);
    w_inv_add(w, 0, 562, 100);

    /* Trigger Zombified Spawn phase. */
    world_agent_place(w, 0, 2272, 4056, 0);
    v->attack_count = 6;
    v->next_special = 1;
    w->combat.npc[boss].action_clock = w->tick + 1;
    step(w);
    CHECK("Zombified Spawn phase froze player and queued spawn drop",
          v->phase == WORLD_VORKATH_PHASE_SPAWN && a->frozen_until > w->tick && v->spawn_in_flight);
    CHECK("Vorkath is immune while Zombified Spawn in flight", world_vorkath_damage_mod(w, boss, 50) == 0);

    /* Wait for Zombified Spawn (8063) to land. */
    for (int t = 0; t < 6 && v->spawn_npc == WORLD_NONE32; t++) step(w);
    uint32_t sn = v->spawn_npc;
    CHECK("Zombified Spawn 8063 spawned with 38 HP and UNDEAD flag",
          sn != WORLD_NONE32 && world_npc_type(w, sn) == WORLD_NPC_ZOMBIFIED_SPAWN &&
          world_npc_hp(w, sn) == 38 && (OSRS_NPC_DEFS[w->combat.npc[sn].def].flags & OSRS_NPC_UNDEAD));
    CHECK("Vorkath stays immune while Zombified Spawn lives", world_vorkath_damage_mod(w, boss, 50) == 0);

    /* Cast Crumble Undead on Zombified Spawn -> guaranteed one-shot! */
    const WorldTarget cu_t = {.handle = sn, .type = WORLD_NPC_ZOMBIFIED_SPAWN, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_SPELL, .use_obj = cu_row};
    world_cast(w, 0, &cu_t, cu_row, WORLD_CAST_MANUAL);
    for (int t = 0; t < 6 && v->phase == WORLD_VORKATH_PHASE_SPAWN; t++) step(w);
    CHECK("Crumble Undead one-shots Zombified Spawn and immediately unfreezes player",
          v->phase == WORLD_VORKATH_PHASE_NORMAL && v->spawn_npc == WORLD_NONE32 && a->frozen_until == 0);

    /* Trigger a second Zombified Spawn and let it walk to player and explode! */
    a->p.current[OSRS_SKILL_HITPOINTS] = 99;
    v->attack_count = 6;
    v->next_special = 1;
    w->combat.npc[boss].action_clock = w->tick + 1;
    step(w);
    for (int t = 0; t < 6 && v->spawn_npc == WORLD_NONE32; t++) step(w);
    int hp_before_exp = a->p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 30 && v->phase == WORLD_VORKATH_PHASE_SPAWN; t++) step(w);
    int exp_dmg = hp_before_exp - a->p.current[OSRS_SKILL_HITPOINTS];
    CHECK("Zombified Spawn walks to player and explodes for 1..60 damage",
          v->phase == WORLD_VORKATH_PHASE_NORMAL && v->spawn_npc == WORLD_NONE32 && a->frozen_until == 0 &&
          exp_dmg >= 1 && exp_dmg <= 60);

    /* Verify Crumble Undead refuses non-undead NPCs. */
    uint32_t cow = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        uint16_t def = w->combat.npc[i].def;
        if (def != WORLD_NONE16 && OSRS_NPC_DEFS[def].attack_op && !(OSRS_NPC_DEFS[def].flags & OSRS_NPC_UNDEAD)) {
            cow = i;
            break;
        }
    }
    world_npc_wake(w, cow);
    world_agent_place(w, 0, w->npcs[cow].x, w->npcs[cow].y, w->npcs[cow].plane);
    a->action_delay = 0;
    const WorldTarget cow_t = {.handle = cow, .type = world_npc_type(w, cow), .kind = WORLD_TARGET_NPC, .op = WORLD_OP_SPELL, .use_obj = cu_row};
    world_cast(w, 0, &cow_t, cu_row, WORLD_CAST_MANUAL);
    CHECK("Crumble Undead refuses non-undead NPC", a->message == WORLD_MSG_CANT_NOW);
    world_destroy(w);
}

static void test_full_kill_loot_respawn_and_determinism(void) {
    printf("full kill, wiki drop table, private loot, sleeping respawn, determinism\n");
    World* w = world_create(S, 707, 2);
    max_combat_stats(w, 0);
    complete_ds2(w, 0);
    enter_and_wake(w, 0);
    WorldAgent* a = &w->agents[0];
    WorldVorkathInstance* v = &w->combat.vorkath[0];
    uint32_t boss = v->boss_npc;
    uint16_t cu_row = find_crumble_undead_row();

    /* Equip Salve(ei) + DHCB + Ruby dragon bolts (e) (21944) + Anti-dragon shield + Eagle Eye + Super antifire + Anti-venom immunity. */
    a->worn.obj[OSRS_WEARPOS_FRONT] = WORLD_OBJ_SALVE_EI;
    a->worn.count[OSRS_WEARPOS_FRONT] = 1;
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = WORLD_OBJ_DRAGON_HUNTER_XBOW;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = 21944;
    a->worn.count[OSRS_WEARPOS_QUIVER] = 500;
    a->worn.obj[OSRS_WEARPOS_LEFT_HAND] = 1540;
    a->worn.count[OSRS_WEARPOS_LEFT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_TORSO] = 2503; /* Black d'hide body */
    a->worn.count[OSRS_WEARPOS_TORSO] = 1;
    a->worn.obj[OSRS_WEARPOS_LEGS] = 2497; /* Black d'hide chaps */
    a->worn.count[OSRS_WEARPOS_LEGS] = 1;
    world_set_stance(a, 1); /* Rapid */
    a->c.q->super_antifire_until = 100000;
    a->c.q->venom_immune_until = 100000;
    w_inv_add(w, 0, 557, 200);
    w_inv_add(w, 0, 556, 200);
    w_inv_add(w, 0, 562, 200);
    world_agent_place(w, 0, 2272, 4056, 0);

    int killed = 0;
    for (int t = 0; t < 1000; t++) {
        a->p.current[OSRS_SKILL_HITPOINTS] = 99;
        a->p.current[OSRS_SKILL_PRAYER] = 99;
        world_prayers_set(a, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES) | OSRS_PRAYER_BIT(OSRS_PRAYER_EAGLE_EYE));
        a->c.prayers_on = a->c.prayers;
        if (v->fb_active && v->fb_tick == w->tick + 1) {
            int nx = v->fb_x >= 2273 ? v->fb_x - 2 : v->fb_x + 2;
            world_agent_place(w, 0, (uint32_t)nx, v->fb_y, 0);
        } else if (v->phase == WORLD_VORKATH_PHASE_ACID) {
            /* Step off acid pools while acid phase runs. */
            for (int x = 2263; x <= 2281; x++) {
                int y = 4056;
                int clear = (x != a->p.x);
                for (uint8_t p = 0; p < v->pool_n && clear; p++)
                    if (v->pools[p].x == (uint16_t)x && v->pools[p].y == (uint16_t)y) clear = 0;
                if (clear) { world_agent_place(w, 0, (uint32_t)x, (uint32_t)y, 0); break; }
            }
        }
        if (v->phase == WORLD_VORKATH_PHASE_SPAWN && v->spawn_npc != WORLD_NONE32) {
            const WorldTarget cu_t = {.handle = v->spawn_npc, .type = WORLD_NPC_ZOMBIFIED_SPAWN, .kind = WORLD_TARGET_NPC,
                                      .op = WORLD_OP_SPELL, .use_obj = cu_row};
            if (a->action_delay <= w->tick) world_cast(w, 0, &cu_t, cu_row, WORLD_CAST_MANUAL);
        } else if (v->state == WORLD_VORKATH_AWAKE && w->npcs[boss].mode != WORLD_NPC_DYING && a->ix.kind != WORLD_TARGET_NPC) {
            IN[0] = (WorldInput){.handle = boss, .click = WORLD_CLICK_NPC, .op = OSRS_NPC_DEFS[w->combat.npc[boss].def].attack_op};
        }
        step(w);
        if (w->tally[0].kills == 1) {
            killed = 1;
            break;
        }
    }
    CHECK("killed Awake Vorkath (750 HP) end-to-end", killed);

    /* Verify guaranteed drops (2x Superior dragon bones 22124, 2x Blue dragonhide 1751) + main rolls on walkable private tile. */
    int bones = 0, hides = 0, total_drops = 0, all_private = 1, all_walkable = 1;
    for (uint16_t idx = 0; idx < w->obj_used; idx++) {
        const WorldObj* o = &w->objs[idx];
        if (o->obj == OSRS_OBJ_NONE || o->owner != 0 || o->spawn != WORLD_NONE16) continue;
        uint32_t ox = osrs_world_tile_x(o->tile), oy = osrs_world_tile_y(o->tile);
        if (ox < WORLD_VORKATH_ARENA_X0 || ox > WORLD_VORKATH_ARENA_X1 || oy < WORLD_VORKATH_ARENA_Y0 || oy > WORLD_VORKATH_ARENA_Y1) continue;
        if (o->obj == 21944) continue; /* fired ammo */
        total_drops++;
        if (o->obj == 22124) bones += (int)o->count;
        if (o->obj == 1751) hides += (int)o->count;
        if (o->public_tick != WORLD_NONE32) all_private = 0;
        if (!world_vorkath_arena_open(w, ox, oy)) all_walkable = 0;
    }
    CHECK("Vorkath dropped 2x Superior dragon bones + 2x Blue dragonhide + main loot on walkable private tile",
          bones == 2 && hides >= 2 && total_drops >= 3 && all_private && all_walkable);

    /* Next tick Vorkath respawns as Sleeping Vorkath (8059) ready for next kill. */
    step(w);
    CHECK("Vorkath respawned as Sleeping Vorkath (8059)",
          v->state == WORLD_VORKATH_ASLEEP && v->boss_npc != WORLD_NONE32 &&
          world_npc_type(w, v->boss_npc) == WORLD_NPC_VORKATH_SLEEPING);

    /* Verify Vorkath drop table distribution over 200,000 kills includes all iconic tertiary drops. */
    uint16_t dt = OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_NPC_VORKATH_AWAKE)].drop_table;
    int heads = 0, necks = 0, jars = 0, dvis = 0, svis = 0, always_ok = 1;
    WorldDropWhere where = {0, 0, 0, 1, 1};
    for (uint32_t k = 0; k < 200000; k++) {
        WorldDrop drops[WORLD_DROP_CAP];
        WorldDropRng r = {999, k, 1, WORLD_RNG_DROP, 0};
        int n = world_drop_table(dt, where, &r, drops, 0, WORLD_DROP_CAP, 0);
        int kb = 0, kh = 0;
        for (int j = 0; j < n; j++) {
            if (drops[j].obj == 22124) kb += (int)drops[j].count;
            else if (drops[j].obj == 1751) kh += (int)drops[j].count;
            else if (drops[j].obj == 21907) heads++;
            else if (drops[j].obj == 22111) necks++;
            else if (drops[j].obj == 22106) jars++;
            else if (drops[j].obj == 11286) dvis++;
            else if (drops[j].obj == 22006) svis++;
        }
        if (kb != 2 || kh < 2) always_ok = 0;
    }
    CHECK("200k Vorkath drops match wiki rates (head ~4000, neck ~200, jar ~67, visages ~40)",
          always_ok && heads > 3500 && heads < 4500 && necks > 130 && necks < 270 &&
          jars > 35 && jars < 110 && dvis > 15 && dvis < 80 && svis > 15 && svis < 80);

    /* Determinism check: two identical worlds produce identical world_hash. */
    World* w1 = world_create(S, 808, 1);
    World* w2 = world_create(S, 808, 1);
    max_combat_stats(w1, 0), max_combat_stats(w2, 0);
    complete_ds2(w1, 0), complete_ds2(w2, 0);
    enter_and_wake(w1, 0), enter_and_wake(w2, 0);
    for (int t = 0; t < 40; t++) {
        w1->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        w2->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        step(w1);
        step(w2);
    }
    CHECK("Vorkath fight is bit-deterministic", world_hash(w1) == world_hash(w2));
    world_destroy(w1);
    world_destroy(w2);
    world_destroy(w);
}

int main(void) {
    boss_fixture_open();
    test_ds2_gate_and_transport();
    test_torfinn_retrieval();
    test_solo_instancing_isolation();
    test_dragonfire_and_gear_bonuses();
    test_standard_attacks_and_fireball();
    test_acid_phase();
    test_zombified_spawn_and_crumble_undead();
    test_full_kill_loot_respawn_and_determinism();
    boss_fixture_close();
    return osrs_test_summary();
}
