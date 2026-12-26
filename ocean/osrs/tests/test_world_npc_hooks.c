/* Quest npc hooks on the combat path: an attack on a hooked npc runs its HIT_NPC trigger as it is rolled (world_npc_hit_gated), a hit taking
   it to 0 its DEATH_NPC trigger as it lands (world_combat_npc_phase); a spell runs it only when its accuracy roll hits (a splash never
   does). Chronozon (quests/chronozon.qst), hit by world_cast blasts, at 0 hitpoints heals to full until a Wind, Water, Earth and Fire Blast
   have each hit him, then dies; all four splashed (rune armour takes the magic attack bonus under -64) count for nothing; the Dagannoth mother
   (quests/dagannoth_mother.qst), spawned white (air), takes nothing and gives no xp from melee (world_attack_npc), takes a Wind Strike's
   damage, shows water 30 ticks after her spawn, where a Wind Strike gives its cast xp only, then melee 30 ticks later, where melee hurts
   (the agent does not retaliate, so only the test's attacks land). Koschei: see koschei(). */
#include "ocean/osrs/tests/world_env_fixture.h"

enum { CHRONOZON = 4987, MOTHER_AIR = 983, MOTHER_WATER = 984, MOTHER_MELEE = 988, KOSCHEI1 = 3897 };

static int fails;
static WenvVec V;
static World* W;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        }                                                       \
    } while (0)

static uint16_t obj(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("npc hooks: no obj of that name");
    return OSRS_OBJ_NONE;
}

static void step(int n) {
    for (int t = 0; t < n; t++) {
        W->agents[0].p.current[OSRS_SKILL_HITPOINTS] = 99;
        wenv_step(&V);
    }
}

/** The standard combat spell row of element at tier (0 Strike .. 4 Surge). */
static uint16_t spell_row(int element, int tier) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_SPELL) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->type == SKILL_SPELL_COMBAT && sp->book == SKILL_BOOK_STANDARD && sp->element == element && sp->tier == tier) return (uint16_t)r;
    }
    world_abort("npc hooks: no such spell");
    return 0;
}

static uint32_t spawn(uint16_t npc) {
    const WorldAgent* a = &W->agents[0];
    return world_npc_spawn_owned(W, 0, npc, osrs_world_pack_tile((uint32_t)a->p.x + 2, (uint32_t)a->p.y, a->plane));
}

static WorldTarget target(uint32_t i) { return (WorldTarget){.kind = WORLD_TARGET_NPC, .handle = i, .type = world_npc_type(W, i), .op = 2}; }

/** world_cast of row on npc i, stepped until its hit lands (the magic hit delay is at most 6 ticks here); whether it splashed. */
static int cast(uint32_t i, uint16_t row) {
    WorldTarget t = target(i);
    step(1);
    W->agents[0].action_delay = W->tick - 1;
    uint32_t casts = W->tally[0].casts;
    world_cast(W, 0, &t, row, WORLD_CAST_MANUAL);
    CHECK(W->tally[0].casts == casts + 1, "row %u cast (message %u)", row, W->agents[0].message);
    int splash = 0;
    for (int e = 0; e < W->combat_event_n; e++)
        if (W->combat_events[e].src == 0 && W->combat_events[e].kind == WORLD_EVENT_ATTACK) splash = W->combat_events[e].swing == WORLD_SWING_SPLASH;
    step(7);
    return splash;
}

/** The blast of element cast on Chronozon (spawn i) at full hitpoints until one hits. */
static void blast_hit(uint32_t i, int element) {
    WorldNpcCombat* c = &W->combat.npc[i];
    int splash = 1;
    for (int k = 0; k < 40 && splash; k++) c->hp = OSRS_NPC_DEFS[c->def].hp, splash = cast(i, spell_row(element, 2));
    CHECK(!splash, "a blast of element %d hits Chronozon within 40 casts", element);
}

/** One melee attack (world_attack_npc) on npc i, landed. */
static void melee(uint32_t i) {
    WorldTarget t = target(i);
    W->agents[0].action_delay = W->tick - 1;
    world_attack_npc(W, 0, &t);
    world_attack_stop(W, 0);
    step(2);
}

static uint32_t melee_xp(void) {
    const WorldAgent* a = &W->agents[0];
    return a->p.xp_tenths[OSRS_SKILL_ATTACK] + a->p.xp_tenths[OSRS_SKILL_STRENGTH] + a->p.xp_tenths[OSRS_SKILL_DEFENCE] + a->p.xp_tenths[OSRS_SKILL_HITPOINTS];
}

/** Melee attacks on Chronozon at 1 hitpoint until one lands a hit (his DEATH_NPC trigger runs or he dies). */
static void finish(uint32_t i) {
    WorldNpcCombat* c = &W->combat.npc[i];
    for (int k = 0; k < 60 && c->hp == 1; k++) melee(i);
}

/** Steps until agent 0 leaves plane 2 or dies (at most 60 ticks), its hitpoints left as they are. */
static void step_until_out(void) {
    uint32_t deaths = W->tally[0].deaths;
    for (int t = 0; t < 60 && W->agents[0].plane == 2 && W->tally[0].deaths == deaths; t++) wenv_step(&V);
}

/** Koschei (quests/fremennik_trials.qst): each of his first three forms at 0 hitpoints turns into the next at its full hitpoints (dienpc,
    changetype), the fourth form's killing blow inside the battleground is the honour death (dieagent, nohit): the agent alive above it with
    hitpoints and prayer at base and a vote counted; the same blow outside the battleground kills. */
static void koschei(void) {
    WorldAgent* a = &W->agents[0];
    OsrsQuestVarRef progress = OSRS_QUEST_DEFS[OSRS_QUEST_FREMENNIKTRIALS].progress;
    osrs_quest_var_set(a->quest, progress, 1);
    world_agent_place(W, 0, 2671, 10098, 2);
    uint32_t k = spawn(KOSCHEI1);
    WorldNpcCombat* c = &W->combat.npc[k];
    CHECK(W->npcs[k].flags & WORLD_NPC_QUEST_DEATH, "Koschei's first form carries the death hook (%u)", W->npcs[k].flags);
    for (int f = 1; f < 4; f++) {
        c->hp = 1;
        finish(k);
        CHECK(world_npc_type(W, k) == KOSCHEI1 + f && c->hp == OSRS_NPC_DEFS[c->def].hp && world_npc_targetable(&W->npcs[k]),
              "form %d at 0 turns into form %d at full (type %u, hitpoints %u)", f, f + 1, world_npc_type(W, k), c->hp);
    }
    CHECK(W->npcs[k].flags & WORLD_NPC_QUEST_KILLS, "the fourth form carries the agent death hook (%u)", W->npcs[k].flags);
    a->p.current[OSRS_SKILL_PRAYER] = 0;
    a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    uint32_t deaths = W->tally[0].deaths;
    step_until_out();
    printf("honour death: at %d,%d,%d, hitpoints %d of %d, prayer %d, progress %u, deaths +%u\n", a->p.x, a->p.y, a->plane,
           a->p.current[OSRS_SKILL_HITPOINTS], a->p.base[OSRS_SKILL_HITPOINTS], a->p.current[OSRS_SKILL_PRAYER], osrs_quest_var_get(a->quest, progress),
           W->tally[0].deaths - deaths);
    CHECK(W->tally[0].deaths == deaths && a->p.x == 2667 && a->p.y == 3692 && a->plane == 1 &&
              a->p.current[OSRS_SKILL_HITPOINTS] == a->p.base[OSRS_SKILL_HITPOINTS] && a->p.current[OSRS_SKILL_PRAYER] == a->p.base[OSRS_SKILL_PRAYER] &&
              osrs_quest_var_get(a->quest, progress) == 2 && !world_npc_targetable(&W->npcs[k]),
          "the fourth form's killing blow in the battleground: alive above it, healed, a vote counted, Koschei gone");
    world_agent_place(W, 0, 3222, 3218, 0);
    k = spawn(KOSCHEI1 + 3);
    a->p.current[OSRS_SKILL_HITPOINTS] = 1;
    deaths = W->tally[0].deaths;
    for (int t = 0; t < 60 && W->tally[0].deaths == deaths; t++) wenv_step(&V);
    CHECK(W->tally[0].deaths == deaths + 1, "the same blow outside the battleground kills (deaths +%u)", W->tally[0].deaths - deaths);
}

int main(void) {
    const char* over[] = {"env.score_world_every=0"};
    V = wenv_make(1, 1, 1, over, 1);
    W = V.envs[0].world;
    WorldAgent* a = &W->agents[0];
    a->c.auto_retaliate = 0;
    static const OsrsSkill skills[] = {OSRS_SKILL_MAGIC, OSRS_SKILL_HITPOINTS, OSRS_SKILL_DEFENCE, OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH};
    for (size_t k = 0; k < sizeof(skills) / sizeof(skills[0]); k++) a->p.base[skills[k]] = a->p.current[skills[k]] = 99;
    static const char* const runes[] = {"airrune", "waterrune", "earthrune", "firerune", "deathrune", "mindrune"};
    for (size_t k = 0; k < sizeof(runes) / sizeof(runes[0]); k++) osrs_obj_inv_add(&a->inv, obj(runes[k]), 1000);

    uint32_t cz = spawn(CHRONOZON);
    WorldNpcCombat* c = &W->combat.npc[cz];
    uint16_t full = OSRS_NPC_DEFS[c->def].hp;
    CHECK((W->npcs[cz].flags & (WORLD_NPC_QUEST_HIT | WORLD_NPC_QUEST_DEATH)) == (WORLD_NPC_QUEST_HIT | WORLD_NPC_QUEST_DEATH),
          "Chronozon carries both hook flags (%u)", W->npcs[cz].flags);
    static const char* const rune_armour[] = {"rune_full_helm", "rune_platebody", "rune_platelegs", "rune_kiteshield"};
    static const int armour_pos[] = {OSRS_WEARPOS_HAT, OSRS_WEARPOS_TORSO, OSRS_WEARPOS_LEGS, OSRS_WEARPOS_LEFT_HAND};
    for (int k = 0; k < 4; k++) a->worn.obj[armour_pos[k]] = obj(rune_armour[k]), a->worn.count[armour_pos[k]] = 1;
    int splashes = 0;
    for (int e = 0; e < 4; e++) splashes += cast(cz, spell_row(e, 2));
    CHECK(splashes == 4, "in rune armour every blast splashes (%d of 4)", splashes);
    c->hp = 1;
    finish(cz);
    printf("Chronozon after four splashed blasts and a hit at 1 hitpoint: %u of %u\n", c->hp, full);
    CHECK(c->hp == full && world_npc_targetable(&W->npcs[cz]), "at 0 after four splashed blasts he regenerates to full (%u)", c->hp);
    for (int k = 0; k < 4; k++) a->worn.obj[armour_pos[k]] = OSRS_OBJ_NONE, a->worn.count[armour_pos[k]] = 0;
    blast_hit(cz, SKILL_ELEMENT_AIR);
    blast_hit(cz, SKILL_ELEMENT_WATER);
    blast_hit(cz, SKILL_ELEMENT_EARTH);
    c->hp = 1;
    finish(cz);
    CHECK(c->hp == full, "at 0 with three blasts hit he regenerates to full (%u)", c->hp);
    blast_hit(cz, SKILL_ELEMENT_FIRE);
    c->hp = 1;
    finish(cz);
    step(2);
    printf("Chronozon after all four blasts and a hit at 1 hitpoint: %u, targetable %d\n", c->hp, world_npc_targetable(&W->npcs[cz]));
    CHECK(c->hp == 0 && !world_npc_targetable(&W->npcs[cz]), "with all four blasts he dies at 0 (%u)", c->hp);

    step(20);
    uint32_t born = W->tick;
    uint32_t m = spawn(MOTHER_AIR);
    WorldNpcCombat* mc = &W->combat.npc[m];
    CHECK(world_npc_type(W, m) == MOTHER_AIR, "the mother spawns white (%u)", world_npc_type(W, m));
    uint16_t hp0 = mc->hp;
    uint32_t xp0 = melee_xp();
    for (int k = 0; k < 4; k++) melee(m);
    CHECK(mc->hp == hp0 && melee_xp() == xp0, "melee on the white mother deals nothing and gives no xp (%u of %u, xp +%u)", mc->hp, hp0, melee_xp() - xp0);
    uint16_t wind = spell_row(SKILL_ELEMENT_AIR, 0);
    hp0 = mc->hp;
    for (int k = 0; k < 2 && mc->hp == hp0; k++) cast(m, wind);
    CHECK(mc->hp < hp0, "a Wind Strike hurts the white mother (%u of %u)", mc->hp, hp0);
    step((int)(born + 30 - W->tick));
    CHECK(world_npc_type(W, m) == MOTHER_WATER, "30 ticks after her spawn she is blue (%u)", world_npc_type(W, m));
    hp0 = mc->hp;
    uint32_t magic0 = a->p.xp_tenths[OSRS_SKILL_MAGIC];
    cast(m, wind);
    CHECK(mc->hp >= hp0 && a->p.xp_tenths[OSRS_SKILL_MAGIC] - magic0 == SKILL_ROWS[wind].xp_tenths,
          "a Wind Strike on the blue mother deals nothing and gives its cast xp only (%u of %u, magic xp +%u)", mc->hp, hp0, a->p.xp_tenths[OSRS_SKILL_MAGIC] - magic0);
    step((int)(born + 60 - W->tick));
    CHECK(world_npc_type(W, m) == MOTHER_MELEE, "60 ticks after her spawn she is orange (%u)", world_npc_type(W, m));
    hp0 = mc->hp;
    for (int k = 0; k < 40 && mc->hp >= hp0; k++) melee(m);
    printf("mother: type %u at +%u, hitpoints %u, %u before the melee\n", world_npc_type(W, m), W->tick - born, mc->hp, hp0);
    CHECK(mc->hp < hp0, "melee (unarmed against her wiki 150 stab, slash and crush defence, about 1 swing in 5 lands) hurts the orange mother (%u of %u)", mc->hp, hp0);

    koschei();
    wenv_free(&V);

    /* A pool index is not a player ID. A lethal burn must run the same
       Chronozon heal as a direct hit, for the player who damaged him. */
    V = wenv_make(1, 1, 1, over, 1);
    W = V.envs[0].world;
    world_hero_add(W, spawn(MOTHER_AIR), 0, 1);
    cz = spawn(CHRONOZON);
    world_hero_add(W, cz, 0, 1);
    c = &W->combat.npc[cz];
    c->hp = c->burn_remaining = 1;
    CHECK(!world_npc_burn(W, cz) && c->hp == full && world_npc_targetable(&W->npcs[cz]),
          "Chronozon heals instead of dying to burn without the four blasts (%u)", c->hp);
    wenv_free(&V);
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
