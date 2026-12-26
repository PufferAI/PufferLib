/* Focused regression tests for v6 Worker 1:
   - w_obj_drop clears inv.vars[slot] and records charged world_obj_value in tally.dropped_gp
   - High/Low Alch (wso_item_spell) clears inv.vars[slot] when emptying a slot
   - world_hash determinism after drop/alch clearing vars[slot]
   - Mysterious Ruins WORLD_OP_USE binds WSO_S_RUINS only for the matching talisman
   - parallel puf_step matches single-thread stepping bit-identically */
#include "world_env_fixture.h"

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

static uint16_t find_obj(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("test_world_v6_w1: missing obj");
    return OSRS_OBJ_NONE;
}

static int find_spell_row(uint8_t spell_type) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_SPELL && SKILL_SPELL[SKILL_ROWS[r].aux].type == spell_type) return r;
    world_abort("test_world_v6_w1: missing spell row");
    return -1;
}

static void test_drop_vars_and_charged_gp(void) {
    const char* ov[] = {"env.seed=101"};
    WenvVec v1 = wenv_make(1, 1, 1, ov, 1);
    WenvVec v2 = wenv_make(1, 1, 1, ov, 1);
    World* w1 = v1.envs[0].world;
    World* w2 = v2.envs[0].world;
    WorldAgent* a1 = &w1->agents[0];
    WorldAgent* a2 = &w2->agents[0];
    uint16_t trident = find_obj("tots_charged");
    uint16_t logs = find_obj("logs");
    uint32_t charges = 500;
    uint64_t expected_gp = world_obj_value(trident, charges);
    uint64_t bare_gp = wm_liquidation_value(trident);
    CHECK(expected_gp > bare_gp, "charged trident value %llu should exceed bare %llu",
          (unsigned long long)expected_gp, (unsigned long long)bare_gp);

    memset(&a1->inv, 0, sizeof(a1->inv));
    memset(&a2->inv, 0, sizeof(a2->inv));
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a1->inv.obj[i] = a2->inv.obj[i] = OSRS_OBJ_NONE;
    a1->inv.obj[0] = trident;
    a1->inv.count[0] = 1;
    a1->inv.vars[0] = charges;
    a1->inv.rev = a2->inv.rev = osrs_rev_next(a1->inv.rev);

    WorldInput drop_in = {.inv_op = WORLD_INV_DROP, .inv_slot = 0};
    w1->tally[0].drops = 0;
    w1->tally[0].dropped_gp = 0;
    world_step(w1, v1.envs[0].scratch[0], &drop_in);

    CHECK(a1->inv.obj[0] == OSRS_OBJ_NONE, "drop emptied slot 0 obj");
    CHECK(a1->inv.count[0] == 0, "drop emptied slot 0 count");
    CHECK(a1->inv.vars[0] == 0, "drop zeroed slot 0 vars (got %u)", a1->inv.vars[0]);
    CHECK(w1->tally[0].drops == 1, "drop incremented tally.drops");
    CHECK(w1->tally[0].dropped_gp == expected_gp, "dropped_gp=%llu expected=%llu",
          (unsigned long long)w1->tally[0].dropped_gp, (unsigned long long)expected_gp);

    /* Same-tick w_obj_drop vs clean world_obj_drop_at: hash must match after re-adding an uncharged item to slot 0 */
    wenv_free(&v1);
    v1 = wenv_make(1, 1, 1, ov, 1);
    w1 = v1.envs[0].world;
    a1 = &w1->agents[0];
    memset(&a1->inv, 0, sizeof(a1->inv));
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a1->inv.obj[i] = OSRS_OBJ_NONE;
    a1->inv.obj[0] = trident;
    a1->inv.count[0] = 1;
    a1->inv.vars[0] = charges;
    a1->inv.rev = a2->inv.rev;
    w_obj_drop(w1, 0, 0);
    uint32_t tile = osrs_world_pack_tile((uint32_t)a2->p.x, (uint32_t)a2->p.y, a2->plane);
    WorldChargeParts parts = world_charge_parts(world_charge_obj(trident), charges);
    for (int k = 0; k < parts.n; k++) world_obj_drop_at(w2, parts.obj[k], parts.count[k], tile, 0);
    a2->inv.rev = a1->inv.rev;
    CHECK(w_inv_add(w1, 0, logs, 1) == 1 && w_inv_add(w2, 0, logs, 1) == 1, "re-added logs to slot 0");
    CHECK(a1->inv.vars[0] == 0 && a2->inv.vars[0] == 0, "re-added logs has zero vars");
    CHECK(world_hash(w1) == world_hash(w2), "world_hash matches clean world after charged drop + re-add");

    wenv_free(&v1);
    wenv_free(&v2);
}

static void test_alch_clears_vars(void) {
    const char* ov[] = {"env.seed=202"};
    WenvVec v1 = wenv_make(1, 1, 1, ov, 1);
    WenvVec v2 = wenv_make(1, 1, 1, ov, 1);
    World* w1 = v1.envs[0].world;
    World* w2 = v2.envs[0].world;
    WorldAgent* a1 = &w1->agents[0];
    WorldAgent* a2 = &w2->agents[0];
    uint16_t logs = find_obj("logs");
    uint16_t nat = find_obj("naturerune");
    uint16_t fire = find_obj("firerune");
    int high_r = find_spell_row(SKILL_SPELL_HIGH_ALCH);
    int low_r = find_spell_row(SKILL_SPELL_LOW_ALCH);

    a1->p.base[OSRS_SKILL_MAGIC] = a1->p.current[OSRS_SKILL_MAGIC] = 55;
    a2->p.base[OSRS_SKILL_MAGIC] = a2->p.current[OSRS_SKILL_MAGIC] = 55;
    for (int pass = 0; pass < 2; pass++) {
        memset(&a1->inv, 0, sizeof(a1->inv));
        memset(&a2->inv, 0, sizeof(a2->inv));
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) a1->inv.obj[i] = a2->inv.obj[i] = OSRS_OBJ_NONE;
        a1->inv.obj[0] = a2->inv.obj[0] = logs;
        a1->inv.count[0] = a2->inv.count[0] = 1;
        a1->inv.vars[0] = 0x1234u;
        a2->inv.vars[0] = 0;
        a1->inv.obj[1] = a2->inv.obj[1] = nat;
        a1->inv.count[1] = a2->inv.count[1] = 10;
        a1->inv.obj[2] = a2->inv.obj[2] = fire;
        a1->inv.count[2] = a2->inv.count[2] = 50;
        a1->inv.rev = a2->inv.rev = osrs_rev_next(a1->inv.rev);

        int r = pass == 0 ? high_r : low_r;
        wso_item_spell(w1, 0, r, 0, logs);
        wso_item_spell(w2, 0, r, 0, logs);
        CHECK(a1->inv.obj[0] == SKILL_COINS_OBJ || a1->inv.obj[0] == OSRS_OBJ_NONE, "alch pass %d consumed slot 0", pass);
        CHECK(a1->inv.vars[0] == 0, "alch pass %d zeroed slot 0 vars (got %u)", pass, a1->inv.vars[0]);
        CHECK(world_hash(w1) == world_hash(w2), "alch pass %d world_hash matches clean zero-vars world", pass);
    }
    wenv_free(&v1);
    wenv_free(&v2);
}

static void test_ruins_talisman_filter(void) {
    const char* ov[] = {"env.seed=303"};
    WenvVec v = wenv_make(1, 1, 1, ov, 1);
    World* w = v.envs[0].world;
    uint16_t logs = find_obj("logs");
    size_t n_ruins = sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]);
    for (size_t i = 0; i < n_ruins; i++) {
        uint16_t def = osrs_world_def_of_cache_id(w->s, SKILL_RUINS[i].ruins_loc);
        uint16_t right_tali = SKILL_RUINS[i].talisman;
        uint16_t wrong_tali = SKILL_RUINS[(i + 1) % n_ruins].talisman;
        WorldTarget t_enter = {.type = def, .kind = WORLD_TARGET_LOC, .op = 1};
        WorldTarget t_right = {.type = def, .kind = WORLD_TARGET_LOC, .op = WORLD_OP_USE, .use_obj = right_tali};
        WorldTarget t_wrong = {.type = def, .kind = WORLD_TARGET_LOC, .op = WORLD_OP_USE, .use_obj = wrong_tali};
        WorldTarget t_junk = {.type = def, .kind = WORLD_TARGET_LOC, .op = WORLD_OP_USE, .use_obj = logs};
        CHECK(world_skill_other_target_script(w, &t_enter, WORLD_TRIGGER_OP) == WSO_S_RUINS, "ruins %zu op=1 binds WSO_S_RUINS", i);
        CHECK(world_skill_other_target_script(w, &t_right, WORLD_TRIGGER_OP) == WSO_S_RUINS, "ruins %zu matching talisman binds WSO_S_RUINS", i);
        CHECK(world_skill_other_target_script(w, &t_wrong, WORLD_TRIGGER_OP) == WORLD_SCRIPT_NONE, "ruins %zu wrong talisman rejected", i);
        CHECK(world_skill_other_target_script(w, &t_junk, WORLD_TRIGGER_OP) == WORLD_SCRIPT_NONE, "ruins %zu non-talisman rejected", i);
    }
    wenv_free(&v);
}

static void test_vec_step_determinism(void) {
    const char* ov[] = {"env.seed=404"};
    WenvVec v1 = wenv_make(4, 1, 1, ov, 1);
    WenvVec v4 = wenv_make(4, 1, 4, ov, 1);
    for (uint32_t t = 0; t < 60; t++) {
        wenv_policy(&v1, 777, t, 0.85);
        wenv_policy(&v4, 777, t, 0.85);
        wenv_step(&v1);
        wenv_step(&v4);
    }
    CHECK(wenv_hash(&v1) == wenv_hash(&v4), "1T vs 4T puf_step obs/mask/rew/term hash matches");
    for (int e = 0; e < 4; e++) {
        CHECK(wenv_world_hash(v1.envs[e].world) == wenv_world_hash(v4.envs[e].world),
              "world %d full state hash matches 1T vs 4T puf_step", e);
    }
    wenv_free(&v1);
    wenv_free(&v4);
}

int main(void) {
    test_drop_vars_and_charged_gp();
    test_alch_clears_vars();
    test_ruins_talisman_filter();
    test_vec_step_determinism();
    printf("test_world_v6_w1: %d checks, %d fails\n", checks, fails);
    return fails != 0;
}
