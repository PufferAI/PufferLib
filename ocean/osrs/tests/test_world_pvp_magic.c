/* Magic on players and autocast end to end through the osrs_world env's action heads (each class checked against the mask, decoded by
   wobs_decode, stepped by puf_step). Three accounts at Magic, Hitpoints, Defence and Prayer 99 with runes; setup only places agents, swaps
   staves, flips the spellbook varbit and tops up hitpoints:
   - autocast on an NPC: the SIDE autocast button opens the chooser (Fire Strike pickable, Bind not, stances hidden), a SPELL pick sets it,
     one Attack click casts on and on; defensive autocast gives Defence xp; a stance click turns autocast off
   - two agents in single-way Wilderness: Fire Strike on a player skulls the caster, Protect from Magic caps a hit at 60% of the max,
     the target casts back without a skull, Bind holds and a second Bind on the held target is refused with nothing spent
   - Ancient Magicks on a player: Ice Rush freezes (walks stay put) with 5 ticks of immunity, a freezer more than 10 tiles away releases
     it, Blood Rush heals 25%, Shadow Rush drains 10% Attack, Smoke Rush poisons; the Ancient staff autocasts Ice Blitz, a staff of air
     cannot open the Ancient chooser
   - Ice Burst on a player in multi-way Wilderness hits the player beside it too, runes spent once
   - Wilderness obelisks: Activate on the level 13 site's obelisk through PRIMARY, the activator walks onto the pad beside an agent standing
     there and a Tele Blocked one; the pad goes WSO_OBELISK_TICKS after Activate, the two land on an obelisk pad, the blocked one stays
   - Tele Block (re-cast until it lands): the target's Varrock Teleport class and worn glory ops go masked and no teleport passes, its obs
     byte shows the blocked ticks, a second cast is refused with nothing spent; leaving the Wilderness frees it; under Protect from Magic
     it holds half as long; killing its caster frees it */
#include <stdarg.h>

#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"

#define AGENTS 3

static int fails, checks;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        checks++;                                               \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        }                                                       \
    } while (0)

static Env* E;
static World* W;
static int act[AGENTS][WHEAD_N];
static int illegal;

static WorldAgent* ag(int k) { return &W->agents[k]; }
static const WobsAgent* oa(int k) { return &E->obs->agents[k]; }
static const unsigned char* mask(int k) { return E->agents[k].action_mask; }
static const uint8_t* obs(int k) { return E->agents[k].observations; }

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("pvp magic: no obj of that name");
    return OSRS_OBJ_NONE;
}

static uint32_t held(int k, const char* rune) { return osrs_obj_inv_count(&ag(k)->inv, obj_named(rune)); }

static void tick(void) {
    for (int k = 0; k < AGENTS; k++) {
        for (int h = 0; h < WHEAD_N; h++) {
            if (!mask(k)[WMASK_AT[h] + act[k][h]]) {
                illegal++;
                fprintf(stderr, "tick %u agent %d head %d class %d is masked\n", W->tick, k, h, act[k][h]);
                act[k][h] = 0;
            }
            E->agents[k].actions[h] = (float)act[k][h];
        }
        ag(k)->p.current[OSRS_SKILL_PRAYER] = 99;
    }
    puf_step(E);
    memset(act, 0, sizeof(act));
}

static void ticks(int n) {
    for (int t = 0; t < n; t++) tick();
}

static void wield(int k, const char* staff) {
    ag(k)->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = obj_named(staff), ag(k)->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1, ag(k)->worn.rev = osrs_rev_next(ag(k)->worn.rev);
}

static void set_book(int k, SkillBook book) { osrs_quest_var_set(ag(k)->quest, OSRS_QUEST_VAR_SPELLBOOK, (uint32_t)book); }

/** SPELL class (0-based) of the standard combat spell of level: an elemental one of element, or a curse (element < 0) holding a target. */
static int std_class(int level, int element) {
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        const SkillRow* r = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][k]];
        const SkillSpell* sp = &SKILL_SPELL[r->aux];
        if (sp->type == SKILL_SPELL_COMBAT && r->level == level && (element < 0 ? sp->freeze > 0 : sp->element == element)) return k;
    }
    world_abort("pvp magic: no such standard spell");
    return -1;
}

static int ancient_class(OsrsAncientSpell s) {
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_ANCIENT]; k++)
        if (SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][k]].aux].ancient == s) return k;
    world_abort("pvp magic: no such Ancient spell");
    return -1;
}

static void place(int k, uint32_t x, uint32_t y) {
    world_agent_place(W, (uint32_t)k, x, y, 0);
    ag(k)->ix.kind = WORLD_TARGET_NONE;
}

static void heal_all(void) {
    for (int k = 0; k < AGENTS; k++) ag(k)->p.current[OSRS_SKILL_HITPOINTS] = 99;
}

/** PRIMARY class of agent k's player slot holding agent target, op class j (0 attack); 0 when not shown or masked. */
static int player_class(int k, int target, int j) {
    for (int s = 0; s < oa(k)->n_player; s++)
        if (oa(k)->player[s] == (uint8_t)target) {
            int c = WACT_PLAYER + s * WOBS_PLAYER_OPS + j;
            return mask(k)[WMASK_PRIMARY + c] ? c : 0;
        }
    return 0;
}

static int npc_attack_class(int k, uint32_t spawn) {
    for (int s = 0; s < oa(k)->n_npc; s++)
        if (oa(k)->npc[s].idx == spawn) {
            int c = WACT_NPC + s * WOBS_OPS + OSRS_NPC_DEFS[W->combat.npc[spawn].def].attack_op - 1;
            return mask(k)[WMASK_PRIMARY + c] ? c : 0;
        }
    return 0;
}

/** Agent k selects SPELL class c and clicks player target with it: 1 when both classes were legal. */
static int cast_on_player(int k, int c, int target) {
    for (int t = 0; t < 12 && !(ag(k)->action_delay <= W->tick && mask(k)[WMASK_SPELL + 1 + c]); t++) tick();
    if (!mask(k)[WMASK_SPELL + 1 + c]) return 0;
    act[k][WHEAD_SPELL] = c + 1;
    tick();
    act[k][WHEAD_PRIMARY] = player_class(k, target, 0);
    int ok = act[k][WHEAD_PRIMARY] != 0;
    tick();
    return ok;
}

/** Ticks until agent k has no hit in flight. */
static void land(int k) {
    for (int t = 0; t < 8 && ag(k)->c.out_n; t++) tick();
}

/** The largest damage of agent k's queued hits on target. */
static int queued_on(int k, int target, int* n) {
    int best = -1;
    *n = 0;
    for (int h = 0; h < ag(k)->c.out_n; h++)
        if (ag(k)->c.q->out[h].kind == WORLD_HIT_PLAYER && ag(k)->c.q->out[h].target == (uint32_t)target) {
            (*n)++;
            best = ag(k)->c.q->out[h].damage > best ? ag(k)->c.q->out[h].damage : best;
        }
    return best;
}

static int open_tile(uint32_t x, uint32_t y) {
    return world_step_mask(W, x, y, 0) != 0 && !(world_flags(W, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED) && !world_occupied(W, x, y, 0);
}

/** (x, y) .. (x + 2, y) open Wilderness tiles, multi-way or single-way as asked, in sight of each other, no spawn within 20. */
static int find_wild_row(uint32_t* x, uint32_t* y, int multi) {
    for (uint32_t yy = 3530; yy < 3900; yy++)
        for (uint32_t xx = 2960; xx < 3380; xx++) {
            int ok = 1;
            for (uint32_t d = 0; d < 3 && ok; d++) {
                uint32_t a = osrs_world_area(W->s, xx + d, yy, 0);
                ok = (a & OSRS_WORLD_AREA_WILDERNESS) && !(a & OSRS_WORLD_AREA_SINGLES_PLUS) && !!(a & OSRS_WORLD_AREA_MULTI) == multi &&
                     open_tile(xx + d, yy);
            }
            if (!ok || !world_line_of_sight(W, 0, xx, yy, xx + 2, yy, 1, 1) || !world_line_of_sight(W, 0, xx + 2, yy, xx, yy, 1, 1)) continue;
            for (uint32_t i = 0; i < W->s->npc_spawn_count && ok; i++) {
                uint32_t t = W->s->npc_spawns[i].tile;
                ok = osrs_world_tile_plane(t) || abs((int)osrs_world_tile_x(t) - (int)xx) >= 20 || abs((int)osrs_world_tile_y(t) - (int)yy) >= 20;
            }
            if (!ok) continue;
            *x = xx, *y = yy;
            return 1;
        }
    return 0;
}

/** Spawn i: an attackable, unaggressive size-1 NPC of 20+ hitpoints (more than a hit) on plane 0 of the mainland outside the Wilderness and
    multi-way combat, with an open tile 4 east in sight. */
static int sturdy_npc(uint32_t i) {
    const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
    uint16_t def = W->combat.npc[i].def;
    uint32_t x = osrs_world_tile_x(sp->tile), y = osrs_world_tile_y(sp->tile);
    return !osrs_world_tile_plane(sp->tile) && def != WORLD_NONE16 && OSRS_NPC_DEFS[def].attack_op && OSRS_NPC_DEFS[def].size == 1 &&
           OSRS_NPC_DEFS[def].hp >= 20 && OSRS_NPC_DEFS[def].hunt_mode == OSRS_NPC_HUNT_NONE && x > 2900 && x < 3450 && y > 3100 && y < 3500 && !(osrs_world_area(W->s, x, y, 0) & (OSRS_WORLD_AREA_WILDERNESS | OSRS_WORLD_AREA_MULTI)) && open_tile(x + 4, y) &&
           world_line_of_sight(W, 0, x + 4, y, x, y, 1, 1);
}

static void hold(uint32_t i) {
    WorldNpcCombat* c = &W->combat.npc[i];
    c->frozen_until = WORLD_NONE32 - 1, c->immune_until = 0;
    W->npcs[i].flags |= WORLD_NPC_FROZEN;
    c->hp = OSRS_NPC_DEFS[c->def].hp;
}

static void autocast_npc(void) {
    uint32_t cow = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && cow == WORLD_NONE32; i++)
        if (sturdy_npc(i)) cow = i;
    hold(cow);
    printf("  target %s (spawn %u, hp %u) at %d,%d\n", OSRS_NPC_DEF_NAMES[W->combat.npc[cow].def][0], cow, OSRS_NPC_DEFS[W->combat.npc[cow].def].hp,
           W->npcs[cow].x, W->npcs[cow].y);
    place(0, W->npcs[cow].x + 4, W->npcs[cow].y);
    place(1, 3222, 3218);
    place(2, 3223, 3218);
    wield(0, "staff_of_air");
    ticks(3);
    int fire = std_class(13, SKILL_ELEMENT_FIRE), bind = std_class(20, -1);
    int open = mask(0)[WMASK_SIDE + WACT_SIDE_AUTOCAST];
    act[0][WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    int stances = 0;
    for (int s = 0; s < WOBS_STYLES; s++) stances |= mask(0)[WMASK_SIDE + WACT_SIDE_STYLE + s];
    printf("  autocast button %d, chooser byte %d, Fire Strike class %d pickable %d, Bind class %d pickable %d, stances %d\n", open,
           obs(0)[WOBS_SIDE_CHOOSER], fire, mask(0)[WMASK_SPELL + 1 + fire], bind, mask(0)[WMASK_SPELL + 1 + bind], stances);
    CHECK(open && obs(0)[WOBS_SIDE_CHOOSER] == 128 && mask(0)[WMASK_SPELL + 1 + fire] && !mask(0)[WMASK_SPELL + 1 + bind] && !stances,
          "the autocast button opens the chooser: Fire Strike pickable, Bind not, the stances hidden");
    act[0][WHEAD_SPELL] = fire + 1;
    tick();
    CHECK(obs(0)[WOBS_SIDE_CHOOSER] == 0 && obs(0)[WOBS_SIDE_AUTOCAST] == 128 && obs(0)[WOBS_SEL_AT + 1 + fire] == 128 && ag(0)->c.autocast_row == SKILL_BOOKS[0][fire],
          "the pick closes the chooser and sets Fire Strike (byte %d, spell byte %d)", obs(0)[WOBS_SIDE_AUTOCAST], obs(0)[WOBS_SEL_AT + 1 + fire]);
    uint32_t fire0 = held(0, "firerune"), air0 = held(0, "airrune"), xp0 = ag(0)->p.xp_tenths[OSRS_SKILL_MAGIC];
    act[0][WHEAD_PRIMARY] = npc_attack_class(0, cow);
    int attack = act[0][WHEAD_PRIMARY] != 0, spells = 0;
    for (int t = 0; t < 16; t++) {
        tick();
        hold(cow);
        for (uint32_t e = 0; e < W->combat_event_n; e++)
            spells += W->combat_events[e].kind == WORLD_EVENT_ATTACK && W->combat_events[e].src == 0 &&
                      (W->combat_events[e].swing == WORLD_SWING_SPELL || W->combat_events[e].swing == WORLD_SWING_SPLASH);
    }
    printf("  one Attack click: %d casts in 17 ticks, fire runes %u -> %u, air %u -> %u, magic xp +%.1f\n", spells, fire0, held(0, "firerune"),
           air0, held(0, "airrune"), (ag(0)->p.xp_tenths[OSRS_SKILL_MAGIC] - xp0) / 10.0);
    CHECK(attack && spells >= 3 && fire0 - held(0, "firerune") == (uint32_t)spells * 3 && held(0, "airrune") == air0 &&
              ag(0)->p.xp_tenths[OSRS_SKILL_MAGIC] - xp0 >= (uint32_t)spells * 115,
          "one Attack click autocasts Fire Strike every 5 ticks, 3 fire runes each, air from the staff, the cast xp each");

    act[0][WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    CHECK(obs(0)[WOBS_SIDE_AUTOCAST] == 128 && obs(0)[WOBS_SIDE_CHOOSER] == 128, "the button reopens the chooser over a running autocast");
    act[0][WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    CHECK(obs(0)[WOBS_SIDE_AUTOCAST] == 0 && obs(0)[WOBS_SIDE_CHOOSER] == 0 && obs(0)[WOBS_SEL_AT + 1 + fire] == 0, "the button again is Cancel: autocast off");
    act[0][WHEAD_SIDE] = WACT_SIDE_AUTOCAST_DEFENSIVE;
    tick();
    act[0][WHEAD_SPELL] = fire + 1;
    tick();
    uint32_t def0 = ag(0)->p.xp_tenths[OSRS_SKILL_DEFENCE];
    act[0][WHEAD_PRIMARY] = npc_attack_class(0, cow);
    for (int t = 0; t < 30 && ag(0)->p.xp_tenths[OSRS_SKILL_DEFENCE] == def0; t++) tick(), hold(cow);
    CHECK(obs(0)[WOBS_SIDE_AUTOCAST] == 255 && ag(0)->p.xp_tenths[OSRS_SKILL_DEFENCE] > def0, "defensive autocast gives Defence xp");
    act[0][WHEAD_SIDE] = WACT_SIDE_STYLE;
    tick();
    CHECK(obs(0)[WOBS_SIDE_AUTOCAST] == 0 && ag(0)->c.autocast == WORLD_CAST_MANUAL, "a stance click turns autocast off");
    ag(0)->ix.kind = WORLD_TARGET_NONE;
    ticks(6);
}

static void pvp_standard(uint32_t x, uint32_t y) {
    place(0, x, y);
    place(1, x + 2, y);
    place(2, 3222, 3218);
    for (int k = 0; k < 2; k++) ag(k)->c.skull_until = 0, world_aset_clear(&ag(k)->c.q->attacked_by);
    for (int t = 0; t < 40 && !world_can_attack_player(W, 0, 1); t++) tick();
    int fire = std_class(13, SKILL_ELEMENT_FIRE), wind = std_class(1, SKILL_ELEMENT_AIR), bind = std_class(20, -1);
    act[1][WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MAGIC;
    tick();
    int prayed = 0, over = 0, hits = 0, cast = 1;
    for (int n = 0; n < 30 && cast; n++) {
        heal_all();
        cast = cast_on_player(0, fire, 1);
        int q, d = queued_on(0, 1, &q);
        hits += d > 0;
        prayed = d > prayed ? d : prayed;
        land(0);
    }
    printf("  Protect from Magic on: %d damaging casts, largest hit %d (max 8, 60%% = 4); caster skulled %d\n", hits, prayed, ag(0)->c.skull_until > W->tick);
    CHECK(cast && hits > 3 && prayed <= 4 && ag(0)->c.skull_until > W->tick && ag(1)->c.pvp_last && ag(0)->c.pvp_with == 1,
          "Fire Strike on a player: Protect from Magic caps the hit at 60%%, the caster skulls, PJ timers both ways");
    act[1][WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MAGIC;
    tick();
    for (int n = 0; n < 30 && over <= 4 && cast; n++) {
        heal_all();
        cast = cast_on_player(0, fire, 1);
        int q, d = queued_on(0, 1, &q);
        over = d > over ? d : over;
        land(0);
    }
    CHECK(cast && over > 4 && !(ag(1)->c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)), "without the prayer a Fire Strike hits over 4 (%d)", over);
    int back = cast_on_player(1, wind, 0);
    CHECK(back && ag(1)->c.skull_until <= W->tick, "the target casts back without a skull");
    land(1);

    int held_on = 0;
    for (int n = 0; n < 20 && !held_on && cast; n++) {
        heal_all();
        ag(1)->frozen_until = 0, ag(1)->c.q->freeze_immune_until = 0;
        cast = cast_on_player(0, bind, 1);
        land(0);
        held_on = ag(1)->frozen_until > W->tick && ag(1)->c.q->freezer == 1;
    }
    ticks(5);
    uint32_t nat = held(0, "naturerune"), until = ag(1)->frozen_until;
    int again = cast_on_player(0, bind, 1);
    printf("  Bind holds %d (until %u, tick %u); second Bind cast %d, nature %u -> %u, message %d\n", held_on, until, W->tick, again, nat,
           held(0, "naturerune"), ag(0)->message);
    CHECK(held_on && again && held(0, "naturerune") == nat && ag(1)->frozen_until == until && ag(0)->message == WORLD_MSG_CANT_NOW,
          "Bind holds the player; Bind on the held player is refused with nothing spent");
    ticks(20);
}

/** SPELL class (0-based) of the standard book spell whose SKILL_SPELL matches type and tier at level (any level for -1). */
static int book_class(int type, int tier, int level) {
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (r != SKILL_NONE16 && SKILL_SPELL[SKILL_ROWS[r].aux].type == type && (tier < 0 || SKILL_SPELL[SKILL_ROWS[r].aux].tier == tier) &&
            (level < 0 || SKILL_ROWS[r].level == level))
            return k;
    }
    world_abort("pvp magic: no such standard spell");
    return -1;
}

/** Agent 0 casts Tele Block on agent 1 until it lands (or a cast is not legal); the blocked ticks left, 0 when none landed. */
static uint32_t tele_block_on_1(int tb) {
    for (int n = 0, cast = 1; n < 20 && cast && !world_teleblocked(ag(1), W->tick); n++) {
        heal_all();
        cast = cast_on_player(0, tb, 1);
        land(0);
    }
    return world_teleblocked(ag(1), W->tick) ? ag(1)->c.teleblock_end - WORLD_TELE_BLOCK_IMMUNE - W->tick : 0;
}

/** The obelisk site whose pad agent k stands on, -1 for none. */
static int on_pad(int k) {
    for (int j = 0; j < WSO_OBELISKS; j++) {
        uint32_t c = W->skill->other->ix->obelisk[j];
        if (abs(ag(k)->p.x - (int)osrs_world_tile_x(c)) <= 1 && abs(ag(k)->p.y - (int)osrs_world_tile_y(c)) <= 1 && !ag(k)->plane) return j;
    }
    return -1;
}

static void obelisk(void) {
    int k = 14829 - WSO_OBELISK_LOC;
    uint32_t c = W->skill->other->ix->obelisk[k];
    int cx = (int)osrs_world_tile_x(c), cy = (int)osrs_world_tile_y(c);
    for (int a = 0; a < AGENTS; a++) ag(a)->frozen_until = 0, ag(a)->c.teleblock_end = 0;
    place(1, (uint32_t)(cx + 3), (uint32_t)(cy + 2));
    place(2, (uint32_t)(cx - 1), (uint32_t)(cy - 1));
    place(0, (uint32_t)(cx + 1), (uint32_t)(cy - 1));
    ag(0)->c.teleblock_end = W->tick + 600;
    tick();
    for (int s = 0; s < oa(1)->n_loc && !act[1][WHEAD_PRIMARY]; s++)
        if (W->s->loc_def_cache_id[oa(1)->loc[s].def] == (uint32_t)(WSO_OBELISK_LOC + k) && mask(1)[WMASK_PRIMARY + WACT_LOC + s * WOBS_OPS])
            act[1][WHEAD_PRIMARY] = WACT_LOC + s * WOBS_OPS;
    int activate = act[1][WHEAD_PRIMARY];
    tick();
    for (int t = 0; t < 6 && !W->skill->other->obelisk_due[k]; t++) tick();
    uint32_t due = W->skill->other->obelisk_due[k];
    act[1][WHEAD_PRIMARY] = WACT_WALK + (cx - ag(1)->p.x + WOBS_GRID_R) * WOBS_GRID + cy - ag(1)->p.y + WOBS_GRID_R;
    tick();
    for (int t = 0; t < 4 && on_pad(1) != k; t++) tick();
    int on_before = on_pad(1);
    for (int t = 0; t < 12 && W->skill->other->obelisk_due[k]; t++) tick();
    printf("  obelisk site %d at %d,%d: Activate class %d, due in %d, activator on the pad %d; then agent 1 on pad %d at %d,%d, agent 2 on pad %d, "
           "blocked agent 0 at %d,%d\n", k, cx, cy, activate, (int)(due - W->tick), on_before, on_pad(1), ag(1)->p.x, ag(1)->p.y, on_pad(2), ag(0)->p.x,
           ag(0)->p.y);
    CHECK(activate && due && on_before == k && !W->skill->other->obelisk_due[k] && on_pad(1) >= 0 && on_pad(2) >= 0 && ag(0)->p.x == cx + 1 &&
              ag(0)->p.y == cy - 1,
          "Activate starts the pad, the agents on it land on an obelisk pad, the Tele Blocked one stays");
    ag(0)->c.teleblock_end = 0;
}

/** Agent 0 clicks op 1 of the loc in its slots standing on (x, y), then n ticks pass; the message it left. */
static int click_loc_at(uint32_t x, uint32_t y, int n) {
    tick();
    for (int s = 0; s < oa(0)->n_loc && !act[0][WHEAD_PRIMARY]; s++)
        if (osrs_world_tile_x(oa(0)->loc[s].tile) == x && osrs_world_tile_y(oa(0)->loc[s].tile) == y && mask(0)[WMASK_PRIMARY + WACT_LOC + s * WOBS_OPS])
            act[0][WHEAD_PRIMARY] = WACT_LOC + s * WOBS_OPS;
    CHECK(act[0][WHEAD_PRIMARY], "op 1 of the loc at %u,%u in a slot", x, y);
    tick();
    int m = ag(0)->message;
    for (int t = 0; t < n; t++) tick(), m = m ? m : ag(0)->message;
    return m;
}

/** wiki Tele Block: the Deserted Keep lever and the Corporeal Beast's cave refuse a Tele Blocked agent; unblocked, the lever teleports. */
static void teleblock_traverse(void) {
    for (int a = 0; a < AGENTS; a++) ag(a)->frozen_until = 0;
    place(0, 3154, 3924);
    ag(0)->c.teleblock_end = W->tick + 600;
    int lever = click_loc_at(3153, 3923, 6);
    int lever_held = ag(0)->p.y > 3900;
    place(0, 3205, 3681);
    int cave = click_loc_at(3201, 3679, 6);
    int cave_held = !ag(0)->plane && ag(0)->p.y < 4000;
    ag(0)->c.teleblock_end = 0;
    place(0, 3154, 3924);
    click_loc_at(3153, 3923, 8);
    printf("  Tele Blocked: lever message %d (held %d), Corp cave message %d (held %d); unblocked lever to %d,%d,%d\n", lever, lever_held, cave, cave_held,
           ag(0)->p.x, ag(0)->p.y, ag(0)->plane);
    CHECK(lever == WORLD_MSG_CANT_NOW && lever_held && cave == WORLD_MSG_CANT_NOW && cave_held && ag(0)->p.y < 3600,
          "a Tele Block stops the Deserted Keep lever and the Corp cave; without one the lever leaves the Wilderness");
}

static void pvp_teleblock(uint32_t x, uint32_t y) {
    set_book(0, SKILL_BOOK_STANDARD), set_book(1, SKILL_BOOK_STANDARD);
    for (int t = 0; t < 12 && ag(0)->c.life != WORLD_LIFE_ALIVE; t++) tick();
    place(0, x, y);
    place(1, x + 2, y);
    for (int k = 0; k < 2; k++) ag(k)->c.skull_until = 0, world_aset_clear(&ag(k)->c.q->attacked_by), ag(k)->frozen_until = 0;
    int neck = 0;
    while (WORLD_GEAR_WEARPOS[neck] != OSRS_WEARPOS_FRONT) neck++;
    ag(1)->worn.obj[OSRS_WEARPOS_FRONT] = obj_named("amulet_of_glory_4"), ag(1)->worn.count[OSRS_WEARPOS_FRONT] = 1, ag(1)->worn.rev = osrs_rev_next(ag(1)->worn.rev);
    tick();
    for (int t = 0; t < 40 && !world_can_attack_player(W, 0, 1); t++) tick();
    int tb = book_class(SKILL_SPELL_COMBAT, SKILL_TELE_BLOCK_TIER, -1), vt = book_class(SKILL_SPELL_TELEPORT, -1, 25);
    int free_vt = mask(1)[WMASK_SPELL + 1 + vt], free_glory = mask(1)[WMASK_EQUIP + WACT_WORN_OP + neck * WOBS_WORN_OPS];
    uint32_t left = tele_block_on_1(tb);
    printf("  Tele Block class %d: %u ticks blocked (obs %u), Varrock Teleport class %d %d -> %d, glory op %d -> %d\n", tb, left,
           obs(1)[WOBS_SELF_TELEBLOCK], vt, free_vt, mask(1)[WMASK_SPELL + 1 + vt], free_glory, mask(1)[WMASK_EQUIP + WACT_WORN_OP + neck * WOBS_WORN_OPS]);
    CHECK(left > 2 * WORLD_TELE_BLOCK_HALF - 12 && left <= 2 * WORLD_TELE_BLOCK_HALF && ag(1)->c.q->teleblocker == 1 && obs(1)[WOBS_SELF_TELEBLOCK] == (left + 1) / 2,
          "Tele Block lands for 5 minutes and the obs byte shows it");
    CHECK(free_vt && free_glory && !mask(1)[WMASK_SPELL + 1 + vt] && !mask(1)[WMASK_EQUIP + WACT_WORN_OP + neck * WOBS_WORN_OPS] &&
              !wso_can_teleport(W, 1, 30),
          "blocked: the Varrock Teleport class and the worn glory ops go masked, no teleport passes");
    ticks(5);
    uint32_t law = held(0, "lawrune"), end = ag(1)->c.teleblock_end;
    int again = cast_on_player(0, tb, 1);
    CHECK(again && held(0, "lawrune") == law && ag(1)->c.teleblock_end == end && ag(0)->message == WORLD_MSG_CANT_NOW,
          "a second Tele Block on the blocked player is refused with nothing spent");
    place(1, 3222, 3218);
    tick();
    CHECK(!ag(1)->c.teleblock_end && !obs(1)[WOBS_SELF_TELEBLOCK] && wso_can_teleport(W, 1, 20), "out of the Wilderness the block and its immunity end");
    place(1, x + 2, y);
    act[1][WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_PROTECT_FROM_MAGIC;
    for (int t = 0; t < 40 && !world_can_attack_player(W, 0, 1); t++) tick();
    left = tele_block_on_1(tb);
    CHECK(left > WORLD_TELE_BLOCK_HALF - 12 && left <= WORLD_TELE_BLOCK_HALF, "under Protect from Magic it holds half as long (%u ticks)", left);
    int fire = std_class(13, SKILL_ELEMENT_FIRE);
    for (int n = 0, cast = 1; n < 40 && cast && ag(0)->c.life == WORLD_LIFE_ALIVE; n++) {
        ag(0)->p.current[OSRS_SKILL_HITPOINTS] = 1, ag(1)->p.current[OSRS_SKILL_HITPOINTS] = 99;
        cast = cast_on_player(1, fire, 0);
        land(1);
    }
    CHECK(ag(0)->c.life != WORLD_LIFE_ALIVE && !world_teleblocked(ag(1), W->tick) && wso_can_teleport(W, 1, 20),
          "killing its caster frees the blocked player");
}

static void pvp_ancient(uint32_t x, uint32_t y) {
    place(0, x, y);
    place(1, x + 2, y);
    for (int k = 0; k < 2; k++) set_book(k, SKILL_BOOK_ANCIENT);
    wield(0, "staff_of_zaros");
    wield(1, "staff_of_air");
    ticks(3);
    CHECK(obs(0)[WOBS_SIDE_BOOK] == 64 && mask(0)[WMASK_SIDE + WACT_SIDE_AUTOCAST] && !mask(1)[WMASK_SIDE + WACT_SIDE_AUTOCAST],
          "Ancient book: the Ancient staff opens the chooser, a staff of air cannot");

    int froze = 0, stayed = 0, immune = 0;
    for (int n = 0; n < 20 && !froze; n++) {
        heal_all();
        ag(1)->frozen_until = 0, ag(1)->c.q->freeze_immune_until = 0;
        cast_on_player(0, ancient_class(OSRS_ICE_RUSH), 1);
        land(0);
        froze = ag(1)->frozen_until > W->tick && ag(1)->frozen_until - W->tick <= 8 && ag(1)->c.q->freezer == 1;
    }
    if (froze) {
        immune = ag(1)->c.q->freeze_immune_until == ag(1)->frozen_until + OSRS_FREEZE_IMMUNE_TICKS;
        int x0 = ag(1)->p.x, y0 = ag(1)->p.y, walk = WACT_WALK + (WOBS_GRID_R + 3) * WOBS_GRID + WOBS_GRID_R;
        int legal = mask(1)[WMASK_PRIMARY + walk];
        act[1][WHEAD_PRIMARY] = legal ? walk : 0;
        ticks(3);
        stayed = legal && ag(1)->p.x == x0 && ag(1)->p.y == y0;
        ag(1)->route_n = ag(1)->route_i = 0;
    }
    CHECK(froze && immune && stayed, "Ice Rush freezes the player up to 8 ticks with 5 ticks of immunity after, and it cannot walk");

    uint32_t fx = 0, fy = 0;
    for (int n = 0; n < 20 && !fx; n++) {
        heal_all();
        ag(1)->frozen_until = 0, ag(1)->c.q->freeze_immune_until = 0;
        cast_on_player(0, ancient_class(OSRS_ICE_RUSH), 1);
        land(0);
        if (ag(1)->frozen_until > W->tick + 3) fx = (uint32_t)ag(1)->p.x, fy = (uint32_t)ag(1)->p.y;
    }
    place(0, fx - 11, fy);
    int walk = WACT_WALK + (WOBS_GRID_R + 2) * WOBS_GRID + WOBS_GRID_R;
    tick();
    act[1][WHEAD_PRIMARY] = mask(1)[WMASK_PRIMARY + walk] ? walk : 0;
    ticks(3);
    printf("  freezer 11 tiles away: target at %d,%d from %u,%u, frozen until %u immune until %u tick %u\n", ag(1)->p.x, ag(1)->p.y, fx, fy,
           ag(1)->frozen_until, ag(1)->c.q->freeze_immune_until, W->tick);
    CHECK(fx && (uint32_t)ag(1)->p.x != fx && ag(1)->frozen_until <= W->tick && !ag(1)->c.q->freezer, "a freezer past 10 tiles releases the freeze");
    place(0, x, y);
    place(1, x + 2, y);
    ticks(8);

    int healed = 0;
    for (int n = 0; n < 30 && !healed; n++) {
        heal_all();
        ag(0)->p.current[OSRS_SKILL_HITPOINTS] = 50;
        cast_on_player(0, ancient_class(OSRS_BLOOD_RUSH), 1);
        int q, d = queued_on(0, 1, &q);
        land(0);
        healed = d >= 4 && ag(0)->p.current[OSRS_SKILL_HITPOINTS] == 50 + d / 4;
    }
    CHECK(healed, "Blood Rush on a player heals the caster 25%% of the damage");
    int drained = 0;
    for (int n = 0; n < 30 && !drained; n++) {
        heal_all();
        ag(1)->p.current[OSRS_SKILL_ATTACK] = ag(1)->p.base[OSRS_SKILL_ATTACK];
        cast_on_player(0, ancient_class(OSRS_SHADOW_RUSH), 1);
        land(0);
        drained = ag(1)->p.current[OSRS_SKILL_ATTACK] == ag(1)->p.base[OSRS_SKILL_ATTACK] - ag(1)->p.base[OSRS_SKILL_ATTACK] / 10;
    }
    CHECK(drained, "Shadow Rush drains 10%% of the player's Attack");
    int poisoned = 0;
    for (int n = 0; n < 80 && !poisoned; n++) {
        heal_all();
        cast_on_player(0, ancient_class(OSRS_SMOKE_RUSH), 1);
        land(0);
        poisoned = ag(1)->c.toxin == WORLD_TOXIN_POISON;
    }
    CHECK(poisoned, "Smoke Rush poisons the player (world_toxin_poison_agent)");
    ag(1)->c.toxin = WORLD_TOXIN_NONE;

    int blitz = ancient_class(OSRS_ICE_BLITZ);
    act[0][WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
    tick();
    int pick = mask(0)[WMASK_SPELL + 1 + blitz];
    act[0][WHEAD_SPELL] = pick ? blitz + 1 : 0;
    tick();
    heal_all();
    uint32_t death0 = held(0, "deathrune");
    act[0][WHEAD_PRIMARY] = player_class(0, 1, 0);
    int attack = act[0][WHEAD_PRIMARY] != 0;
    for (int t = 0; t < 12; t++) tick(), heal_all();
    printf("  Ice Blitz autocast: pick %d attack %d, death runes %u -> %u\n", pick, attack, death0, held(0, "deathrune"));
    CHECK(pick && attack && death0 - held(0, "deathrune") >= 4 && obs(0)[WOBS_SIDE_AUTOCAST] == 128, "the Ancient staff autocasts Ice Blitz on a player");
    act[0][WHEAD_SIDE] = WACT_SIDE_STYLE;
    tick();
    ag(0)->ix.kind = WORLD_TARGET_NONE;
    ticks(40);
}

static void burst_multi(uint32_t x, uint32_t y) {
    place(0, x, y);
    place(1, x + 2, y);
    place(2, x + 1, y);
    place(0, x, y);
    ticks(6);
    int burst = ancient_class(OSRS_ICE_BURST), both = 0, once = 1;
    set_book(2, SKILL_BOOK_ANCIENT);
    for (int n = 0; n < 30 && !both; n++) {
        heal_all();
        for (int k = 1; k < 3; k++) ag(k)->frozen_until = 0, ag(k)->c.q->freeze_immune_until = 0;
        uint32_t death0 = held(0, "deathrune");
        if (!cast_on_player(0, burst, 1)) break;
        int q1, q2;
        queued_on(0, 1, &q1), queued_on(0, 2, &q2);
        once &= death0 - held(0, "deathrune") == 2;
        land(0);
        both = q1 == 1 && q2 == 1 && ag(1)->frozen_until > W->tick && ag(2)->frozen_until > W->tick;
    }
    printf("  Ice Burst at %u,%u: both players frozen %d, runes once %d\n", x, y, both, once);
    CHECK(both && once, "Ice Burst on a player in multi-way combat hits and freezes the player beside it, runes spent once");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, AGENTS, 1, over, 2);
    E = &v.envs[0], W = E->world;
    const char* runes[] = {"airrune", "waterrune", "earthrune", "firerune", "mindrune", "chaosrune", "deathrune", "bloodrune", "naturerune",
                           "soulrune", "lawrune"};
    for (int k = 0; k < AGENTS; k++) {
        const OsrsSkill skills[] = {OSRS_SKILL_MAGIC, OSRS_SKILL_HITPOINTS, OSRS_SKILL_DEFENCE, OSRS_SKILL_PRAYER, OSRS_SKILL_ATTACK};
        for (int s = 0; s < 5; s++) world_skill_set_level(&ag(k)->p, skills[s], 99);
        ag(k)->c.auto_retaliate = 0;
        osrs_obj_inv_clear(&ag(k)->inv);
        osrs_obj_worn_clear(&ag(k)->worn);
        for (size_t r = 0; r < sizeof(runes) / sizeof(runes[0]); r++)
            if (!osrs_obj_inv_add(&ag(k)->inv, obj_named(runes[r]), 100000)) world_abort("pvp magic: runes do not fit");
    }
    tick();
    uint32_t sx = 0, sy = 0, mx = 0, my = 0;
    CHECK(find_wild_row(&sx, &sy, 0) && find_wild_row(&mx, &my, 1), "Wilderness rows found");
    printf("single-way row %u,%u (level %u), multi row %u,%u (level %u)\n", sx, sy, osrs_world_area(W->s, sx, sy, 0) & 0xFF, mx, my,
           osrs_world_area(W->s, mx, my, 0) & 0xFF);

    printf("autocast on an NPC\n");
    autocast_npc();
    printf("standard spells on a player\n");
    pvp_standard(sx, sy);
    printf("Ancient Magicks on a player\n");
    pvp_ancient(sx, sy);
    printf("burst in multi\n");
    burst_multi(mx, my);
    printf("Wilderness obelisk\n");
    obelisk();
    printf("Tele Block on levers and the Corp cave\n");
    teleblock_traverse();
    printf("Tele Block\n");
    pvp_teleblock(sx, sy);

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
