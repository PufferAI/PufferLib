/* The Ancient Magicks end to end through the osrs_world env's action heads (each class checked against the mask, decoded by wobs_decode,
   stepped by puf_step). One fresh account seeded to Magic and Hitpoints 99 with runes; setup only places the agent and the NPCs and
   flips the spellbook varbit (the Desert Treasure I altar owns the switch):
   - the spellbook byte and the SPELL classes follow the spellbook: standard classes before, Ancient classes after the switch, and an
     open spell selection ends with the switch
   - the four rushes on a single Wilderness NPC: Ice holds it for 8 ticks and immunity follows, Blood heals 25% of the rolled damage,
     Shadow drains 10% of its base Attack once, Smoke poisons (1 in 8 hits) and the poison pulses (world_toxin.h)
   - Ice Barrage on an NPC with a second one beside it in multi-way combat: one cast, both rolled, both held 32 ticks when hit, runes
     spent once, the cast xp once
   - a burst on a single-way NPC hits it alone
   - Paddewwa Teleport lands within 2 of the wiki destination with 64 xp; Edgeville Home Teleport is the Ancient book's home teleport */
#include <stdarg.h>

#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"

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
static WorldAgent* AG;
static const WobsAgent* OA;
static int act[WHEAD_N];
static int illegal;

static const unsigned char* mask(void) { return E->agents[0].action_mask; }
static const uint8_t* obs(void) { return E->agents[0].observations; }

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("ancients: no obj of that name");
    return OSRS_OBJ_NONE;
}

static uint32_t held(uint16_t obj) { return osrs_obj_inv_count(&AG->inv, obj); }

static void tick(void) {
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

static void place_at(int x, int y, int plane) {
    for (int d = 0; d < 6; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++)
                if (world_step_mask(W, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane)) {
                    world_agent_place(W, 0, (uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane);
                    tick();
                    return;
                }
    world_abort("ancients: no walkable tile near the placement");
}

static int npc_class(uint32_t spawn) {
    for (int k = 0; k < OA->n_npc; k++)
        if (OA->npc[k].idx == spawn) return mask()[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS] ? WACT_NPC + k * WOBS_OPS : 0;
    return 0;
}

static void set_book(SkillBook book) { osrs_quest_var_set(AG->quest, OSRS_QUEST_VAR_SPELLBOOK, (uint32_t)book); }

/** SPELL class (0-based) of the Ancient book casting OsrsAncientSpell s. */
static int ancient_class(OsrsAncientSpell s) {
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_ANCIENT]; k++)
        if (SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][k]].aux].ancient == s) return k;
    world_abort("ancients: spell not in the Ancient book");
    return -1;
}

/** Ancient class teleporting to (x, y). */
static int teleport_class(uint32_t x, uint32_t y) {
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_ANCIENT]; k++) {
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][k]].aux];
        if (sp->dest_count && osrs_world_tile_x(SKILL_DEST[sp->dest_first]) == x && osrs_world_tile_y(SKILL_DEST[sp->dest_first]) == y) return k;
    }
    world_abort("ancients: no teleport there");
    return -1;
}

/** Spawn i is an attackable size-1 NPC on plane 0 in the Wilderness, multi-way (multi) or single-way (!multi). */
static int wild_spawn(uint32_t i, int multi) {
    const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
    uint16_t def = W->combat.npc[i].def;
    uint32_t area = osrs_world_area(W->s, osrs_world_tile_x(sp->tile), osrs_world_tile_y(sp->tile), 0);
    return !osrs_world_tile_plane(sp->tile) && (area & OSRS_WORLD_AREA_WILDERNESS) && def != WORLD_NONE16 && OSRS_NPC_DEFS[def].attack_op &&
           OSRS_NPC_DEFS[def].size == 1 && OSRS_NPC_DEFS[def].hp >= 30 && OSRS_NPC_COMBAT[def].att_level >= 10 &&
           !(OSRS_NPC_DEFS[def].flags & OSRS_NPC_IMMUNE_POISON) && !!(area & OSRS_WORLD_AREA_MULTI) == multi &&
           osrs_world_tile_y(sp->tile) < 3700;
}

static uint32_t find_spawn(int multi) {
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++)
        if (wild_spawn(i, multi)) return i;
    world_abort("ancients: no Wilderness spawn");
    return WORLD_NONE32;
}

/** Holds spawn i where it stands (setup: a freeze that never ends) at full health and Attack. */
static void hold(uint32_t i) {
    WorldNpcCombat* c = &W->combat.npc[i];
    c->frozen_until = WORLD_NONE32 - 1, c->immune_until = 0;
    W->npcs[i].flags |= WORLD_NPC_FROZEN;
    c->hp = OSRS_NPC_DEFS[c->def].hp, c->att_drain = c->def_drain = 0;
    c->toxin = WORLD_TOXIN_NONE, c->toxin_level = 0;
}

/** Selects SPELL class k then clicks spawn i: 1 when both classes were legal. */
static int cast_on(int k, uint32_t i) {
    for (int t = 0; t < 12 && !(AG->action_delay <= W->tick && mask()[WMASK_SPELL + 1 + k]); t++) tick();
    if (!mask()[WMASK_SPELL + 1 + k]) return 0;
    act[WHEAD_SPELL] = k + 1;
    tick();
    act[WHEAD_PRIMARY] = npc_class(i);
    int ok = act[WHEAD_PRIMARY] != 0;
    if (!ok) {
        int slot = -1;
        for (int s = 0; s < OA->n_npc; s++) slot = OA->npc[s].idx == i ? s : slot;
        printf("  cast class %d on spawn %u refused: selection %d, slot %d of %d, agent at %d,%d npc at %d,%d, delay %u tick %u\n", k, i, OA->sel, slot,
               OA->n_npc, AG->p.x, AG->p.y, W->npcs[i].x, W->npcs[i].y, AG->action_delay, W->tick);
    }
    tick();
    return ok;
}

/** Ticks until no hit of the agent is still in flight. */
static void land(void) {
    for (int t = 0; t < 8 && AG->c.out_n; t++) tick();
}

static void spellbook_switch(void) {
    int std_mind = -1;
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        uint16_t row = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (row != WORLD_NONE16 && SKILL_SPELL[SKILL_ROWS[row].aux].type == SKILL_SPELL_COMBAT && SKILL_ROWS[row].level == 1)
            std_mind = k;
    }
    tick();
    int std_open = mask()[WMASK_SPELL + 1 + std_mind], book0 = obs()[WOBS_SIDE_BOOK];
    act[WHEAD_SPELL] = std_mind + 1;
    tick();
    int selected = OA->sel == WOBS_SEL_SPELL;
    set_book(SKILL_BOOK_ANCIENT);
    tick();
    int ice = ancient_class(OSRS_ICE_BARRAGE), any_std_class = 0;
    for (int k = SKILL_BOOK_COUNTS[SKILL_BOOK_ANCIENT]; k < WOBS_SPELLS; k++) any_std_class |= mask()[WMASK_SPELL + 1 + k];
    printf("  standard class %d open %d byte %d; after the switch byte %d, selection %d -> %d, Ice Barrage class %d open %d\n", std_mind, std_open, book0,
           obs()[WOBS_SIDE_BOOK], selected, OA->sel, ice, mask()[WMASK_SPELL + 1 + ice]);
    CHECK(std_open && book0 == 0 && selected, "standard book: Wind Strike class open, spellbook byte 0, selection taken");
    CHECK(obs()[WOBS_SIDE_BOOK] == 64 && OA->sel == WOBS_SEL_NONE && mask()[WMASK_SPELL + 1 + ice] && !any_std_class,
          "Ancient book: byte 64, the switch ended the selection, Ice Barrage open, no class past the Ancient book's 25");
}

static void rushes(void) {
    uint32_t i = find_spawn(1);
    const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
    place_at((int)osrs_world_tile_x(sp->tile) + 4, (int)osrs_world_tile_y(sp->tile), 0);
    WorldNpcCombat* c = &W->combat.npc[i];
    printf("  target %s (spawn %u, hp %u, attack %d) at %d,%d\n", OSRS_NPC_DEF_NAMES[c->def][0], i, OSRS_NPC_DEFS[c->def].hp, OSRS_NPC_COMBAT[c->def].att_level,
           W->npcs[i].x, W->npcs[i].y);

    hold(i);
    int froze = 0, immune_ok = 0;
    for (int n = 0; n < 20 && !froze; n++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
        c->frozen_until = 0, c->immune_until = 0;
        W->npcs[i].flags &= (uint8_t)~WORLD_NPC_FROZEN;
        cast_on(ancient_class(OSRS_ICE_RUSH), i);
        land();
        froze = c->frozen_until > W->tick && c->frozen_until - W->tick <= 8;
        immune_ok = c->immune_until == c->frozen_until + OSRS_FREEZE_IMMUNE_TICKS;
    }
    CHECK(froze && immune_ok, "Ice Rush holds the target up to 8 ticks, immunity 5 ticks past it (until %u, immune %u, tick %u)", c->frozen_until,
          c->immune_until, W->tick);

    hold(i);
    int healed = 0;
    for (int n = 0; n < 30 && !healed; n++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = 50;
        if (!cast_on(ancient_class(OSRS_BLOOD_RUSH), i)) break;
        int16_t dmg = AG->c.out_n ? AG->c.q->out[0].damage : 0;
        land();
        healed = dmg >= 4 && AG->p.current[OSRS_SKILL_HITPOINTS] == 50 + dmg / 4;
        hold(i);
    }
    CHECK(healed, "Blood Rush heals 25%% of the damage it rolled");

    hold(i);
    int base = OSRS_NPC_COMBAT[c->def].att_level, drained = 0, once = 0;
    for (int n = 0; n < 20 && !drained; n++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
        cast_on(ancient_class(OSRS_SHADOW_RUSH), i);
        land();
        drained = c->att_drain == base / 10;
    }
    for (int n = 0; n < 6 && drained; n++) cast_on(ancient_class(OSRS_SHADOW_RUSH), i), land(), c->hp = OSRS_NPC_DEFS[c->def].hp;
    once = c->att_drain == base / 10;
    CHECK(drained && once, "Shadow Rush drains 10%% of base Attack %d once (drain %u)", base, c->att_drain);

    hold(i);
    int poisoned = 0, pulsed = 0;
    for (int n = 0; n < 80 && !poisoned; n++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
        cast_on(ancient_class(OSRS_SMOKE_RUSH), i);
        land();
        poisoned = c->toxin == WORLD_TOXIN_POISON;
        c->hp = OSRS_NPC_DEFS[c->def].hp;
    }
    uint16_t hp0 = W->combat.npc[i].hp;
    for (int t = 0; t < 40 && poisoned && !pulsed; t++) {
        tick();
        for (uint32_t e = 0; e < W->combat_event_n; e++)
            pulsed |= W->combat_events[e].kind == WORLD_EVENT_HIT && W->combat_events[e].dst == (WORLD_ENTITY_NPC | i) && W->combat_events[e].src == (WORLD_ENTITY_NPC | i);
    }
    CHECK(AG->c.life == WORLD_LIFE_ALIVE, "the agent outlived the rushes (setup keeps its hitpoints up)");
    CHECK(poisoned && pulsed, "Smoke Rush poisons (severity %d) and the poison pulses (hp %u -> %u)", c->toxin_level, hp0, c->hp);
}

static void barrage(void) {
    uint32_t pi = WORLD_NONE32, pj = WORLD_NONE32;
    for (uint32_t a = 0; a < W->s->npc_spawn_count && pj == WORLD_NONE32; a++) {
        if (!wild_spawn(a, 1)) continue;
        for (uint32_t b = 0; b < W->s->npc_spawn_count && pj == WORLD_NONE32; b++)
            if (b != a && wild_spawn(b, 1)) pi = a, pj = b;
    }
    WorldNpc* n = &W->npcs[pi];
    place_at(n->x + 4, n->y, 0);
    int moved = 0;
    for (int k = 0; k < 9 && !moved; k++) {
        int x = n->x + (k % 3) - 1, y = n->y + (k / 3) - 1;
        if ((x == n->x && y == n->y) || !world_step_mask(W, (uint32_t)x, (uint32_t)y, 0) || world_occupied(W, (uint32_t)x, (uint32_t)y, 0) ||
            !(osrs_world_area(W->s, (uint32_t)x, (uint32_t)y, 0) & OSRS_WORLD_AREA_MULTI) || !world_line_of_sight(W, 0, n->x, n->y, x, y, 1, 1))
            continue;
        world_npc_move_to(W, &W->npcs[pj], (uint32_t)x, (uint32_t)y, 0);
        moved = 1;
    }
    uint16_t death = obj_named("deathrune"), blood = obj_named("bloodrune");
    int both = 0, k = ancient_class(OSRS_ICE_BARRAGE);
    for (int n2 = 0; n2 < 20 && !both; n2++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = 99;
        hold(pi), hold(pj);
        W->combat.npc[pi].frozen_until = W->combat.npc[pj].frozen_until = W->tick + 1;
        tick();
        uint32_t d0 = held(death), b0 = held(blood), x0 = AG->p.xp_tenths[OSRS_SKILL_MAGIC];
        if (!cast_on(k, pi)) break;
        int on_i = 0, on_j = 0;
        for (int h = 0; h < AG->c.out_n; h++) on_i += AG->c.q->out[h].target == pi, on_j += AG->c.q->out[h].target == pj;
        uint32_t gained = AG->p.xp_tenths[OSRS_SKILL_MAGIC] - x0;
        land();
        both = on_i == 1 && on_j == 1 && W->combat.npc[pi].frozen_until > W->tick + 20 && W->combat.npc[pj].frozen_until > W->tick + 20;
        if (both)
            printf("  barrage: %s (spawn %u) and %s (spawn %u) both held, death %u -> %u, blood %u -> %u, magic xp +%.1f\n",
                   OSRS_NPC_DEF_NAMES[W->combat.npc[pi].def][0], pi, OSRS_NPC_DEF_NAMES[W->combat.npc[pj].def][0], pj, d0, held(death), b0,
                   held(blood), gained / 10.0);
        CHECK(!both || (d0 - held(death) == 4 && b0 - held(blood) == 2 && gained >= 520), "one barrage spends its runes once and the cast xp once");
    }
    CHECK(moved && both, "Ice Barrage in multi-way combat hits and holds the target and the NPC beside it");
}

/** Spawn i is a cow on plane 0 in single-way combat near Lumbridge. */
static int lumbridge_cow(uint32_t i) {
    const OsrsWorldNpcSpawn* sp = &W->s->npc_spawns[i];
    uint16_t def = W->combat.npc[i].def;
    uint32_t x = osrs_world_tile_x(sp->tile), y = osrs_world_tile_y(sp->tile);
    return !osrs_world_tile_plane(sp->tile) && def != WORLD_NONE16 && !strcmp(OSRS_NPC_DEF_NAMES[def][0], "Cow") && x > 3240 && x < 3270 && y > 3250 &&
           y < 3300 && !(osrs_world_area(W->s, x, y, 0) & OSRS_WORLD_AREA_MULTI);
}

static void burst_single(void) {
    uint32_t i = WORLD_NONE32, j = WORLD_NONE32;
    for (uint32_t a = 0; a < W->s->npc_spawn_count && j == WORLD_NONE32; a++)
        for (uint32_t b = 0; lumbridge_cow(a) && b < W->s->npc_spawn_count && j == WORLD_NONE32; b++)
            if (b != a && lumbridge_cow(b)) i = a, j = b;
    WorldNpc* n = &W->npcs[i];
    place_at(n->x + 4, n->y, 0);
    hold(i);
    for (int t = 0; t < 20; t++) tick();
    for (int k = 0; k < 9; k++) {
        int x = n->x + (k % 3) - 1, y = n->y + (k / 3) - 1;
        if ((x == n->x && y == n->y) || !world_step_mask(W, (uint32_t)x, (uint32_t)y, 0) || world_occupied(W, (uint32_t)x, (uint32_t)y, 0)) continue;
        world_npc_move_to(W, &W->npcs[j], (uint32_t)x, (uint32_t)y, 0);
        break;
    }
    hold(i), hold(j);
    int k = ancient_class(OSRS_SMOKE_BURST), cast = cast_on(k, i), on_i = 0, others = 0;
    for (int h = 0; h < AG->c.out_n; h++) on_i += AG->c.q->out[h].target == i, others += AG->c.q->out[h].target != i;
    land();
    printf("  cows %u at %d,%d and %u at %d,%d, agent at %d,%d: cast %d, hits on the target %d, others %d\n", i, n->x, n->y, j, W->npcs[j].x, W->npcs[j].y,
           AG->p.x, AG->p.y, cast, on_i, others);
    CHECK(cast && on_i == 1 && !others && abs(W->npcs[j].x - n->x) <= 1 && abs(W->npcs[j].y - n->y) <= 1, "a burst on a cow in single-way combat hits it alone, not the cow beside it");
}

static void teleports(void) {
    place_at(3093, 3493, 0);
    for (int t = 0; t < 20; t++) tick();
    int k = teleport_class(3097, 9881);
    uint32_t x0 = AG->p.xp_tenths[OSRS_SKILL_MAGIC];
    int open = mask()[WMASK_SPELL + 1 + k];
    act[WHEAD_SPELL] = k + 1;
    tick();
    for (int t = 0; t < 6; t++) tick();
    int near = abs(AG->p.x - 3097) <= 2 && abs(AG->p.y - 9881) <= 2;
    printf("  Paddewwa class %d open %d: at %d,%d,%d, magic xp +%.1f\n", k, open, AG->p.x, AG->p.y, AG->plane, (AG->p.xp_tenths[OSRS_SKILL_MAGIC] - x0) / 10.0);
    CHECK(open && near && AG->p.xp_tenths[OSRS_SKILL_MAGIC] - x0 == 640, "Paddewwa Teleport lands by the Edgeville Dungeon entrance with 64 xp");
    int home = -1;
    for (int c = 0; c < SKILL_BOOK_COUNTS[SKILL_BOOK_ANCIENT]; c++)
        if (SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][c]].aux].type == SKILL_SPELL_HOME) home = c;
    const SkillSpell* hs = &SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_ANCIENT][home]].aux];
    CHECK(home == 0 && osrs_world_tile_x(SKILL_DEST[hs->dest_first]) == 3088 && osrs_world_tile_y(SKILL_DEST[hs->dest_first]) == 3502,
          "Edgeville Home Teleport is the Ancient book's first class and lands in Edgeville");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_HITPOINTS, 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_DEFENCE, 99);
    AG->c.auto_retaliate = 0;
    osrs_obj_inv_clear(&AG->inv);
    const char* runes[] = {"waterrune", "chaosrune", "deathrune", "bloodrune", "soulrune", "airrune", "firerune", "lawrune", "mindrune"};
    for (size_t r = 0; r < sizeof(runes) / sizeof(runes[0]); r++)
        if (!osrs_obj_inv_add(&AG->inv, obj_named(runes[r]), 100000)) world_abort("ancients: runes do not fit");
    tick();

    printf("spellbook switch\n");
    spellbook_switch();
    printf("rushes\n");
    rushes();
    printf("barrage\n");
    barrage();
    printf("burst single-way\n");
    burst_single();
    printf("teleports\n");
    teleports();

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
