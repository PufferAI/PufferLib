/* Quest data contract: cache rows against wiki numbers, the status rule, start checks, trigger lookup, gates, the Glarial set. */
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/osrs_types.h"
#include "ocean/osrs/world/world_quest_data.h"
#include "ocean/osrs/world/world_static.h"
#include "ocean/osrs/osrs_obj_names_generated.h"

static int obj_named(const char* name) {
    for (int id = 0; id < OSRS_OBJ_COUNT; id++)
        if (!strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return id;
    printf("  no obj %s\n", name);
    return -1;
}

static uint32_t xp_of(int quest, int stat) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[quest];
    for (int i = d->xp_first; i < d->xp_first + d->xp_count; i++)
        if (OSRS_QUEST_XPS[i].stat == stat) return OSRS_QUEST_XPS[i].xp_tenths;
    return 0;
}

static int requires_quest(int quest, int other) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[quest];
    for (int i = d->req_first; i < d->req_first + d->req_count; i++)
        if (OSRS_QUEST_REQS[i].kind == OSRS_QUEST_REQ_QUEST && OSRS_QUEST_REQS[i].value == other) return 1;
    return 0;
}

static void finish(OsrsQuestVars* v, int quest) {
    osrs_quest_var_set(v, OSRS_QUEST_DEFS[quest].progress, OSRS_QUEST_DEFS[quest].endstate);
}

int main(void) {
    /* wiki Cook's Assistant, Rewards: 1 QP, 300 Cooking XP. wiki Waterfall Quest: 13,750 Attack and Strength. wiki Dragon Slayer I:
     * 32 QP to start, 18,650 Strength and Defence, 2 QP. wiki Druidic Ritual: 4 QP, 250 Herblore. wiki Sheep Shearer: 150 Crafting. */
    ASSERT_INT_EQ("cook qp", OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].qp, 1);
    ASSERT_INT_EQ("cook xp", (int)xp_of(OSRS_QUEST_COOKSASSISTANT, OSRS_SKILL_COOKING), 3000);
    ASSERT_INT_EQ("waterfall attack", (int)xp_of(OSRS_QUEST_WATERFALL, OSRS_SKILL_ATTACK), 137500);
    ASSERT_INT_EQ("waterfall strength", (int)xp_of(OSRS_QUEST_WATERFALL, OSRS_SKILL_STRENGTH), 137500);
    ASSERT_INT_EQ("ds1 req qp", OSRS_QUEST_DEFS[OSRS_QUEST_DRAGONSLAYER1].req_qp, 32);
    ASSERT_INT_EQ("ds1 defence", (int)xp_of(OSRS_QUEST_DRAGONSLAYER1, OSRS_SKILL_DEFENCE), 186500);
    ASSERT_INT_EQ("ds1 qp", OSRS_QUEST_DEFS[OSRS_QUEST_DRAGONSLAYER1].qp, 2);
    ASSERT_INT_EQ("druidic qp", OSRS_QUEST_DEFS[OSRS_QUEST_DRUIDICRITUAL].qp, 4);
    ASSERT_INT_EQ("druidic herblore", (int)xp_of(OSRS_QUEST_DRUIDICRITUAL, OSRS_SKILL_HERBLORE), 2500);
    ASSERT_INT_EQ("sheep crafting", (int)xp_of(OSRS_QUEST_SHEEPSHEARER, OSRS_SKILL_CRAFTING), 1500);
    /* wiki Legends' Quest: 107 QP and Waterfall Quest among its quest requirements. */
    ASSERT_INT_EQ("legends req qp", OSRS_QUEST_DEFS[OSRS_QUEST_LEGENDS].req_qp, 107);
    CHECK("legends needs waterfall", requires_quest(OSRS_QUEST_LEGENDS, OSRS_QUEST_WATERFALL));

    int qp = 0;
    for (int q = 0; q < OSRS_QUEST_COUNT; q++) qp += OSRS_QUEST_DEFS[q].qp;
    ASSERT_INT_EQ("qp max is the row sum", qp, OSRS_QUEST_QP_MAX);

    OsrsQuestVars v = {0};
    CHECK("fresh cook not started", osrs_quest_status(&v, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_NOT_STARTED);
    osrs_quest_var_set(&v, OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress, 1);
    CHECK("cook 1 in progress", osrs_quest_status(&v, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_IN_PROGRESS);
    finish(&v, OSRS_QUEST_COOKSASSISTANT);
    CHECK("cook endstate done", osrs_quest_status(&v, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_DONE);
    /* Rag and Bone Man I and II share one var (cache script 4024) with endstates 4 and 6: finishing I does not finish II. */
    OsrsQuestVars r = {0};
    finish(&r, OSRS_QUEST_RAGANDBONEMAN1);
    CHECK("rag I done", osrs_quest_status(&r, OSRS_QUEST_RAGANDBONEMAN1) == OSRS_QUEST_DONE);
    CHECK("rag II not done when I is", osrs_quest_status(&r, OSRS_QUEST_RAGANDBONEMAN2) != OSRS_QUEST_DONE);
    CHECK("rag shares a var", OSRS_QUEST_DEFS[OSRS_QUEST_RAGANDBONEMAN1].progress.varp == OSRS_QUEST_DEFS[OSRS_QUEST_RAGANDBONEMAN2].progress.varp);

    int16_t base[OSRS_SKILL_COUNT], current[OSRS_SKILL_COUNT];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) base[s] = current[s] = 1;
    ASSERT_INT_EQ("ds1 refused under 32 qp", osrs_quest_can_start(OSRS_QUEST_DRAGONSLAYER1, base, current, 3, &v), OSRS_QUEST_START_MISSING_QP);
    v.v[OSRS_QUEST_VARP_QP] = 32;
    ASSERT_INT_EQ("ds1 starts at 32 qp", osrs_quest_can_start(OSRS_QUEST_DRAGONSLAYER1, base, current, 3, &v), OSRS_QUEST_START_OK);
    CHECK("champions guild gate at 32", osrs_quest_gate_open(&v, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_CHAMPIONS_GUILD]));
    v.v[OSRS_QUEST_VARP_QP] = 31;
    CHECK("champions guild shut at 31", !osrs_quest_gate_open(&v, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_CHAMPIONS_GUILD]));
    /* Lost City: skills not checked at start (cache requirement_check_skills_on_start false). */
    ASSERT_INT_EQ("lost city starts at level 1", osrs_quest_can_start(OSRS_QUEST_LOSTCITY, base, current, 3, &v), OSRS_QUEST_START_OK);
    CHECK("herblore gate shut", !osrs_quest_gate_open(&v, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE]));
    finish(&v, OSRS_QUEST_DRUIDICRITUAL);
    CHECK("herblore gate open after druidic", osrs_quest_gate_open(&v, OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_HERBLORE]));

    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
        const OsrsQuestTrigger* t = &OSRS_QUEST_TRIGGERS[i];
        CHECK("every trigger finds its own entry", osrs_quest_trigger_entry(t->kind, t->type, t->obj, t->op, t->tile) == t->entry);
    }
    int pillar = -1, air = obj_named("airrune");
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++)
        if (OSRS_QUEST_TRIGGERS[i].kind == OSRS_QT_USE_ON_LOC && OSRS_QUEST_TRIGGERS[i].obj == air) pillar = OSRS_QUEST_TRIGGERS[i].type;
    CHECK("pillar trigger exists", pillar >= 0);
    uint16_t west = osrs_quest_trigger_entry(OSRS_QT_USE_ON_LOC, pillar, air, 0, osrs_world_pack_tile(2562, 9910, 0));
    uint16_t east = osrs_quest_trigger_entry(OSRS_QT_USE_ON_LOC, pillar, air, 0, osrs_world_pack_tile(2569, 9914, 0));
    CHECK("pillars resolve per tile", west != OSRS_QUEST_NODE_END && east != OSRS_QUEST_NODE_END && west != east);
    CHECK("raised copy pillar has no handler",
        osrs_quest_trigger_entry(OSRS_QT_USE_ON_LOC, pillar, air, 0, osrs_world_pack_tile(2600, 9909, 0)) == OSRS_QUEST_NODE_END);
    int part1 = obj_named("mappart1"), part3 = obj_named("mappart3");
    uint16_t join13 = osrs_quest_trigger_entry(OSRS_QT_USE_ON_HELD, part1, part3, 0, OSRS_QUEST_ANY_TILE);
    uint16_t join31 = osrs_quest_trigger_entry(OSRS_QT_USE_ON_HELD, part3, part1, 0, OSRS_QUEST_ANY_TILE);
    CHECK("map part join resolves in either order", join13 != OSRS_QUEST_NODE_END && join13 == join31);

    /* wiki Glarial's Tomb, Restricted items: weapons, armour, runes and logs refused; jewellery and coins allowed. */
    CHECK("glarial refuses a bronze sword", osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("bronze_sword")));
    CHECK("glarial refuses air runes", osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, air));
    CHECK("glarial refuses logs", osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("logs")));
    CHECK("glarial allows coins", !osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("coins")));
    CHECK("glarial allows an amulet of glory", !osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("amulet_of_glory")));
    /* wiki Glarial's Tomb: Nails restricted, Ice gloves and a Rune pouch without runes allowed (openrune gets all three wrong). */
    CHECK("glarial refuses steel nails", osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("nails")));
    CHECK("glarial refuses rune nails", osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("nails_rune")));
    CHECK("glarial allows ice gloves", !osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("ice_gloves")));
    CHECK("glarial allows the rune pouch", !osrs_quest_objset_has(OSRS_QUEST_OBJSET_GLARIAL, obj_named("bh_rune_pouch")));

    printf("test_quest_data: %d/%d passed\n", tests_passed, tests_run);
    return tests_failed != 0;
}
