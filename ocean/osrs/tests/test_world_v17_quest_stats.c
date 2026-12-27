#include "ocean/osrs/tests/world_env_fixture.h"
#include "ocean/osrs/osrs_obj_names_generated.h"

static uint16_t ref_of(OsrsQuestVarRef r) {
    for (uint16_t i = 0; i < OSRS_QUEST_VAR_REF_COUNT; i++) {
        OsrsQuestVarRef v = OSRS_QUEST_VAR_REFS[i];
        if (v.varp == r.varp && v.lo == r.lo && v.hi == r.hi) return i;
    }
    abort();
}

static uint16_t obj(const char* name) {
    for (int i = 0; i < OSRS_OBJ_COUNT; i++)
        if (!strcmp(osrs_obj_gameval_name((uint16_t)i), name)) return (uint16_t)i;
    abort();
}

static void effect(World* w, uint32_t agent, OsrsQuestEffect op, uint16_t b, int32_t c) {
    OsrsQuestNode x = {OSRS_QN_EFFECT, (uint8_t)op, b, c, 0, 0};
    world_quest_effect(w, agent, &x, NULL);
}

/* A quest completed before the measurement window emits no sparse or dense events. */
static void check_retirement(WenvVec* v) {
    Env* e = v->envs;
    FILE* records = tmpfile();
    assert(records && fflush(stderr) == 0);
    int saved = dup(STDERR_FILENO);
    assert(saved >= 0 && dup2(fileno(records), STDERR_FILENO) >= 0);
    e->life[0].retire_tick = e->life[1].retire_tick = e->world->tick + 1;
    wenv_step(v);
    assert(fflush(stderr) == 0 && dup2(saved, STDERR_FILENO) >= 0 && close(saved) == 0);
    rewind(records);
    char line[256];
    unsigned seen = 0;
    while (fgets(line, sizeof(line), records)) {
        long pid;
        int agent, q, initial, start, high, stage, done;
        char stall[16];
        assert(sscanf(line, "QUEST pid=%ld world=%*s agent=%d tick=%*u score=0 q=%d initial=%d start=%d high=%d stage=%d done=%d stall=%15s",
                      &pid, &agent, &q, &initial, &start, &high, &stage, &done, stall) == 9);
        assert(pid == (long)getpid());
        unsigned bit;
        if (agent == 0 && q == OSRS_QUEST_XMARKSTHESPOT) {
            assert(initial == 0 && start && high == 3 && stage == 2 && !done && !strcmp(stall, "missing"));
            bit = 1;
        } else if (agent == 0 && q == OSRS_QUEST_COOKSASSISTANT) {
            assert(start && high == OSRS_QUEST_DEFS[q].endstate && done && !strcmp(stall, "none"));
            bit = 2;
        } else if (agent == 1 && q == OSRS_QUEST_COOKSASSISTANT) {
            assert(initial == 1 && !start && !done && !strcmp(stall, "interact"));
            bit = 4;
        } else if (agent == 1 && q == OSRS_QUEST_SHEEPSHEARER) {
            assert(initial == 20 && !start && high == OSRS_QUEST_DEFS[q].endstate && done && !strcmp(stall, "none"));
            bit = 8;
        } else {
            assert(agent == 1 && q == OSRS_QUEST_ANIMALMAGNETISM && initial == 10 && !start && !done && !strcmp(stall, "unknown"));
            bit = 16;
        }
        assert(!(seen & bit));
        seen |= bit;
    }
    assert(seen == 31 && !ferror(records) && fclose(records) == 0);
    Dict out = {0};
    puf_log(&e->log, &out);
    assert(dict_get(&out, "quest_starts") == 1 && dict_get(&out, "quests_done") == 1);
    assert(dict_get(&out, "quest_advances") == 3 && dict_get(&out, "quest_aux") == 1.5);
    assert(dict_get(&out, "quest_stall_missing") == 0.5 && dict_get(&out, "quest_stall_interact") == 0.5);
    assert(dict_get(&out, "quest_stall_unknown") == 0.5 && dict_get(&out, "quest_stall_space") == 0);
    dict_clear(&out);
}

int main(void) {
    const char* ov[] = {"env.life_ticks=100", "env.life_report=0", "env.w_level=0.0625", "env.qp_levels=2",
                        "env.quest_step_levels=0.1", "env.breadth_levels=0", "env.wealth_levels=0", "env.explore_levels=0"};
    WenvVec v = wenv_make(1, 2, 1, ov, sizeof(ov) / sizeof(*ov));
    Env* e = v.envs;
    World* w = e->world;
    WorldLife* l = e->life;
    WorldAgent* a = w->agents;
    const OsrsQuestVarRef xm = OSRS_QUEST_DEFS[OSRS_QUEST_XMARKSTHESPOT].progress;
    const OsrsQuestVarRef sarim = {xm.varp, 22, 24}; /* veos_sarim_vis, in the same word as the main stage */
    const OsrsQuestVarRef intro = OSRS_QUEST_DEFS[OSRS_QUEST_SUBQUEST_RFD_INTRO].progress;
    const OsrsQuestVarRef cook = OSRS_QUEST_DEFS[OSRS_QUEST_COOKSASSISTANT].progress;
    const OsrsQuestVarRef sheep = OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER].progress;
    osrs_quest_var_set(a[0].quest, intro, 2);
    osrs_quest_var_set(a[1].quest, cook, 1);
    osrs_quest_var_set(a[1].quest, sheep, 20);
    osrs_quest_var_set(a[1].quest, OSRS_QUEST_DEFS[OSRS_QUEST_ANIMALMAGNETISM].progress, 10);
    for (int i = 0; i < 2; i++) {
        world_life_quest_init(&l[i], a[i].quest);
        osrs_obj_inv_clear(&a[i].inv);
    }
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(sarim), 3);
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(sarim), 3);
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(sarim), 0);
    effect(w, 0, OSRS_QE_ADD_VAR, ref_of(sarim), 3);
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(intro), 3); /* neither intro progress nor a finale start */
    wenv_step(&v);
    assert(w->tally[0].quest_aux == 3 && !w->tally[0].quest_steps && !l[0].quest_advances && l[0].ret == 0);

    effect(w, 0, OSRS_QE_SET_VAR, ref_of(xm), 1);
    wenv_step(&v);
    assert(l[0].quest_advances == 1 && l[0].ret == 0);
    effect(w, 0, OSRS_QE_ADD_VAR, ref_of(xm), 1);
    wenv_step(&v);
    const float step = 0.0625f * 0.1f;
    assert(l[0].quest_advances == 2 && v.rew[0] == step && l[0].ret == step);
    effect(w, 0, OSRS_QE_ADD_VAR, ref_of(xm), -1);
    wenv_step(&v);
    effect(w, 0, OSRS_QE_ADD_VAR, ref_of(xm), 1);
    wenv_step(&v);
    assert(w->tally[0].quest_steps == 3 && l[0].quest_advances == 2 && v.rew[0] == 0 && l[0].ret == step);
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(xm), 3);
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(cook), 1);
    wenv_step(&v);
    assert(l[0].quest_advances == 4 && v.rew[0] == step && l[0].ret == 2.0 * step);

    WorldLifeMarks before[] = {l[0].marks, l[1].marks};
    effect(w, 0, OSRS_QE_SET_VAR, ref_of(xm), 2);
    effect(w, 0, OSRS_QE_COMPLETE, OSRS_QUEST_COOKSASSISTANT, 0);
    assert(osrs_obj_inv_add(&a[1].inv, obj("bucket_milk"), 1));
    assert(osrs_obj_inv_add(&a[1].inv, obj("pot_flour"), 1));
    assert(osrs_obj_inv_add(&a[1].inv, obj("egg"), 1));
    uint16_t wool = obj("ball_of_wool");
    assert(osrs_obj_inv_add(&a[1].inv, wool, 1));
    effect(w, 1, OSRS_QE_DELIVER, wool, (21 << 16) | ref_of(sheep));
    effect(w, 1, OSRS_QE_COMPLETE, OSRS_QUEST_SHEEPSHEARER, 0);
    wenv_step(&v);
    assert(l[0].quest_advances == 5);
    assert(w->tally[1].quest_steps == 1 && l[1].quest_advances == 1);
    /* Completion pays XP and QP together, without an extra intermediate step. */
    for (uint32_t i = 0; i < 2; i++) {
        double raw = world_life_reward(&e->cfg, &before[i], a[i].p.xp_tenths, world_env_qp(e, i), world_env_wealth(e, i));
        assert(raw > 0 && raw < 1 && v.rew[i] == (float)raw);
    }
    check_retirement(&v);
    for (int i = 0; i < 2; i++) {
        assert(v.term[i] && !l[i].quest_advances && l[i].ret == 0);
        assert(!osrs_quest_var_get(a[i].quest, cook) && !osrs_quest_var_get(a[i].quest, sheep) && !osrs_quest_var_get(a[i].quest, xm));
    }
    wenv_free(&v);
    puts("PASS test_world_v17_quest_stats");
    return 0;
}
