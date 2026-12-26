/* Raw progression deltas, firsts per life, tick clipping, retirement hazard and fresh accounts. No world.bin needed. */
#include "ocean/osrs/world/world_life.h"
#include "ocean/osrs/tests/world_engine_only.h"

static int fails, checks;

#define CHECK(cond, ...)                          \
    do {                                          \
        checks++;                                 \
        if (!(cond)) {                            \
            fails++;                              \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);         \
            fputc('\n', stderr);                  \
        }                                         \
    } while (0)

static const WorldLifeConfig CFG = {.life_mean_ticks = 100000, .w_level = 0.01, .qp_levels = 5, .wealth_levels = 10, .wealth_w0 = 1000};

static WorldLifeMarks marks_at(uint32_t xp, uint32_t qp, uint64_t wealth) {
    WorldLifeMarks m = {0};
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) m.xp_tenths[s] = xp;
    m.qp = qp, m.wealth = wealth;
    return m;
}

static double rel(double a, double b) { return fabs(a - b) / fabs(b); }

/* Summed over a life, level rewards are w_level per level gained: 1 -> 99 in uneven xp drops pays w_level * 98. */
static void test_level_rewards_telescope(void) {
    WorldLifeMarks m = marks_at(0, 0, 0);
    uint32_t xp[OSRS_SKILL_COUNT];
    memcpy(xp, m.xp_tenths, sizeof(xp));
    double sum = 0;
    for (uint32_t tick = 0; xp[OSRS_SKILL_WOODCUTTING] < OSRS_XP_TENTHS_FOR_LEVEL[OSRS_MAX_SKILL_LEVEL]; tick++) {
        xp[OSRS_SKILL_WOODCUTTING] += 1 + world_rng_below(world_rng(1, tick, 0, 0), 2000000);
        sum += world_life_reward(&CFG, &m, xp, 0, 0);
    }
    CHECK(rel(sum, CFG.w_level * 98) < 1e-9, "1 -> 99 paid %.12f, want %.12f", sum, CFG.w_level * 98);
    xp[OSRS_SKILL_WOODCUTTING] += 5000000;
    CHECK(world_life_reward(&CFG, &m, xp, 0, 0) == 0.0, "xp past 99 pays nothing");
}

/* The float trap: 67.5 xp (a willow log) at level 80 is 3.3e-6 of Phi, 1.7 float ulp at Phi ~19. Differencing a float potential gets it
   wrong by a large share, the event delta gets it exact. */
static void test_float_trap(void) {
    uint32_t base = OSRS_XP_TENTHS_FOR_LEVEL[80] + 12345;
    WorldLifeMarks m = marks_at(base, 0, 0);
    uint32_t xp[OSRS_SKILL_COUNT];
    memcpy(xp, m.xp_tenths, sizeof(xp));
    xp[OSRS_SKILL_WOODCUTTING] += 675;
    double want = CFG.w_level * 675.0 / (double)(OSRS_XP_TENTHS_FOR_LEVEL[81] - OSRS_XP_TENTHS_FOR_LEVEL[80]);
    double got = world_life_reward(&CFG, &m, xp, 0, 0);
    CHECK(rel(got, want) < 1e-9, "event delta %.6e, want %.6e", got, want);
    float phi0 = 0, phi1 = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) {
        phi0 += (float)(CFG.w_level * world_life_fine_level(base));
        phi1 += (float)(CFG.w_level * world_life_fine_level(xp[s]));
    }
    CHECK(rel((double)(phi1 - phi0), want) > 0.05, "float Phi difference was accurate (%.3e vs %.3e): the trap test lost its teeth",
          (double)(phi1 - phi0), want);
    xp[OSRS_SKILL_WOODCUTTING] = OSRS_XP_TENTHS_FOR_LEVEL[50] + 10;
    m.xp_tenths[OSRS_SKILL_WOODCUTTING] = OSRS_XP_TENTHS_FOR_LEVEL[50] - 10;
    want = CFG.w_level * (10.0 / (double)(OSRS_XP_TENTHS_FOR_LEVEL[50] - OSRS_XP_TENTHS_FOR_LEVEL[49]) +
                          10.0 / (double)(OSRS_XP_TENTHS_FOR_LEVEL[51] - OSRS_XP_TENTHS_FOR_LEVEL[50]));
    got = world_life_reward(&CFG, &m, xp, 0, 0);
    CHECK(rel(got, want) < 1e-9, "level-boundary event %.6e, want %.6e", got, want);
}

/* Quest points pay w_level * qp_levels each. Wealth pays log2 differences, so dropping an item and picking it up again nets zero. */
static void test_qp_and_wealth(void) {
    WorldLifeMarks m = marks_at(0, 1, 5000);
    uint32_t xp[OSRS_SKILL_COUNT] = {0};
    CHECK(rel(world_life_reward(&CFG, &m, xp, 6, 5000), 5 * CFG.w_level * CFG.qp_levels) < 1e-12, "5 qp");
    double drop = world_life_reward(&CFG, &m, xp, 6, 3000);
    double take = world_life_reward(&CFG, &m, xp, 6, 5000);
    CHECK(drop < 0 && fabs(drop + take) < 1e-12, "drop %.6e take %.6e do not cancel", drop, take);
    double doubling = world_life_reward(&CFG, &m, xp, 6, 2 * 5000 + 1000);
    CHECK(rel(doubling, CFG.w_level * CFG.wealth_levels) < 1e-12, "doubling 1 + W/w0 pays w_level * wealth_levels, got %.6e", doubling);

    /* Above double's integer precision, a one-coin transfer still changes the potential. */
    m.wealth = 1ull << 54;
    double coin = world_life_reward(&CFG, &m, xp, 6, (1ull << 54) + 1);
    double back = world_life_reward(&CFG, &m, xp, 6, 1ull << 54);
    CHECK(rel(coin, CFG.w_level * CFG.wealth_levels / ((0x1p54 + CFG.wealth_w0) * log(2.0))) < 1e-12 && back == -coin,
          "one coin at high wealth: %.12e, reverse %.12e", coin, back);
}

static void test_breadth(void) {
    const WorldLifeConfig c = {.w_level = 0.5, .breadth_levels = 3};
    WorldLifeMarks m = marks_at(0, 0, 0);
    uint32_t xp[OSRS_SKILL_COUNT] = {0};
    xp[OSRS_SKILL_MINING] = OSRS_XP_TENTHS_FOR_LEVEL[2] / 2;
    CHECK(world_life_reward(&c, &m, xp, 0, 0) == 0.25, "fractional XP alone is not breadth");
    xp[OSRS_SKILL_MINING] = OSRS_XP_TENTHS_FOR_LEVEL[4];
    xp[OSRS_SKILL_FISHING] = OSRS_XP_TENTHS_FOR_LEVEL[2];
    CHECK(world_life_reward(&c, &m, xp, 0, 0) == 0.5 * (2.5 + 1 + 2 * 3), "two distinct skills, not four breadth bonuses");
    CHECK(world_life_reward(&c, &m, xp, 0, 0) == 0, "same XP paid twice");
    xp[OSRS_SKILL_MINING] = OSRS_XP_TENTHS_FOR_LEVEL[5];
    CHECK(world_life_reward(&c, &m, xp, 0, 0) == 0.5, "later level earns only its own delta");
    m = marks_at(OSRS_XP_TENTHS_FOR_LEVEL[10], 0, 0);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) xp[s] = m.xp_tenths[s];
    xp[OSRS_SKILL_HITPOINTS] = OSRS_XP_TENTHS_FOR_LEVEL[11];
    CHECK(world_life_reward(&c, &m, xp, 0, 0) == 2, "first level above a non-level-one baseline earns breadth");
}

static void test_quest_milestones(void) {
    const WorldLifeConfig c = {.w_level = 0.5, .quest_step_levels = 3, .qp_levels = 0};
    WorldLife l = {0};
    OsrsQuestVars qv = {0};
    const OsrsQuestDef* sheep = &OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER];
    const OsrsQuestDef* xm = &OSRS_QUEST_DEFS[OSRS_QUEST_XMARKSTHESPOT];
    world_life_quest_init(&l, &qv);
    osrs_quest_var_set(&qv, sheep->progress, 1);
    osrs_quest_var_set(&qv, xm->progress, 1);
    CHECK(world_life_quest_milestones(&c, &l, &qv) == 0, "quest starts");
    osrs_quest_var_set(&qv, sheep->progress, 2);
    osrs_quest_var_set(&qv, xm->progress, 3);
    CHECK(world_life_quest_milestones(&c, &l, &qv) == 3, "one milestone per advancing quest, independent of QP and stage gap");
    osrs_quest_var_set(&qv, xm->progress, 1);
    CHECK(world_life_quest_milestones(&c, &l, &qv) == 0, "regression");
    osrs_quest_var_set(&qv, xm->progress, 3);
    CHECK(world_life_quest_milestones(&c, &l, &qv) == 0, "return to high water");
    for (int stage = 3; stage <= 20; stage++) {
        osrs_quest_var_set(&qv, sheep->progress, stage);
        CHECK(world_life_quest_milestones(&c, &l, &qv) == 1.5, "wool delivery stage %d", stage);
    }
    osrs_quest_var_set(&qv, sheep->progress, sheep->endstate);
    osrs_quest_var_set(&qv, xm->progress, xm->endstate);
    CHECK(world_life_quest_milestones(&CFG, &l, &qv) == 0, "completion with milestones disabled");
    CHECK(world_life_quest_milestones(&c, &l, &qv) == 0, "completion cannot be replayed");
    osrs_quest_var_set(&qv, xm->progress, 1);
    world_life_quest_init(&l, &qv);
    osrs_quest_var_set(&qv, xm->progress, 2);
    CHECK(world_life_quest_milestones(&CFG, &l, &qv) == 0, "QP coefficient alone does not pay intermediate stages");
    WorldLifeConfig both = c;
    both.qp_levels = 5;
    osrs_quest_var_set(&qv, xm->progress, xm->endstate);
    double completion = world_life_quest_milestones(&both, &l, &qv);
    uint32_t xp[OSRS_SKILL_COUNT] = {0};
    completion += world_life_reward(&both, &l.marks, xp, xm->qp, 0);
    CHECK(completion == both.w_level * both.qp_levels * xm->qp, "only QP pays completion");
    CHECK(world_life_reward(&both, &l.marks, xp, xm->qp, 0) == 0, "unchanged QP paid twice");
}

static void test_social_reward(void) {
    const WorldLifeConfig c = {.w_level = 0.5, .ge_levels = 2, .trade_levels = 4, .cooperation_levels = 8};
    WorldLife l = {0};
    WorldTally y = {.empty_trades = 1, .neutral_trades = 1, .ge_offers = 1, .ge_collects = 1};
    CHECK(world_life_social_reward(&c, &l, &y) == 0, "empty or unchanged offers and GE activity without a fill");
    y.trades = y.trade_gifts = 1;
    CHECK(world_life_social_reward(&c, &l, &y) == 4, "gift is not bilateral trade");
    y.trades = y.trade_gifts = 2;
    CHECK(world_life_social_reward(&c, &l, &y) == 0, "repeat gift");
    y.trades++;
    CHECK(world_life_social_reward(&c, &l, &y) == 2, "first bilateral trade after gifts");
    y.ge_units_sold = 12;
    CHECK(world_life_social_reward(&c, &l, &y) == 1, "first sale by volume is one fill milestone");
    y.ge_units_bought = 1;
    y.trades++;
    CHECK(world_life_social_reward(&c, &l, &y) == 0, "buy after sale and repeat exchange");
    l = (WorldLife){0};
    y.ge_units_sold = 0;
    CHECK(world_life_social_reward(&c, &l, &y) == 7, "simultaneous purchase, exchange and gift");
    CHECK(world_life_social_reward(&c, &l, &y) == 0, "no repeat on unchanged tally");
    l = (WorldLife){0};
    CHECK(world_life_social_reward(&CFG, &l, &y) == 0, "disabled social bonuses");
    CHECK(world_life_social_reward(&c, &l, &y) == 0, "disabled events do not accumulate");
}

static void test_tick_clip(void) {
    CHECK(world_life_clip(3) == 1 && world_life_clip(-3) == -1, "signed trainer bounds");
    CHECK(world_life_clip(0.75) == 0.75f && world_life_clip(-0.75) == -0.75f, "in-range deltas are linear");
    CHECK(world_life_clip(0) == 0, "no backlog");
}

/* Geometric life: mean life_mean_ticks, never shorter than one tick, the same draw on any thread. */
static void test_retire_hazard(void) {
    double sum = 0;
    uint64_t shortest = UINT64_MAX;
    uint32_t n = 200000;
    CHECK(world_life_retire_tick(7, 0, 13, 1.0) == 14, "unit mean retires on the next tick");
    for (uint32_t i = 0; i < n; i++) {
        uint64_t life = world_life_retire_tick(7, i % 64, i, CFG.life_mean_ticks) - i;
        sum += life;
        shortest = life < shortest ? life : shortest;
    }
    CHECK(rel(sum / n, CFG.life_mean_ticks) < 0.01, "mean life %.1f", sum / n);
    CHECK(shortest >= 1, "a life shorter than one tick");
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; i++) m += world_life_retire_tick(7, i % 64, i, 4.0) - i == 1;
    CHECK(fabs((double)m / n - 0.25) < 0.01, "P(retire next tick) %.4f, want 1/4", (double)m / n);
    CHECK(world_life_retire_tick(9, 3, 100, 5000) == world_life_retire_tick(9, 3, 100, 5000), "draw is counter-based");
    uint32_t tail = 0;
    for (uint32_t i = 0; i < 4096; i++) tail += world_life_retire_tick(7, i, 0, 1e9) > UINT32_MAX;
    CHECK(fabs(tail / 4096.0 - pow(1.0 - 1e-9, UINT32_MAX)) < 0.01, "long geometric tail: %u lives beyond the world clock", tail);
}

/* Learning the Ropes rewards: done, 1 QP, its item list, 25 banked coins, every skill 1 and Hitpoints 10, Lumbridge. */
static void test_fresh_template(void) {
    WorldAccount a = world_account_fresh();
    CHECK(osrs_quest_points(&a.quest) == 1, "qp %u", osrs_quest_points(&a.quest));
    CHECK(osrs_quest_status(&a.quest, OSRS_QUEST_LEARNINGTHEROPES) == OSRS_QUEST_DONE, "Learning the Ropes done");
    CHECK(world_account_total_level(&a) == OSRS_SKILL_COUNT - 1 + 10, "total level %d", world_account_total_level(&a));
    CHECK(osrs_obj_inv_count(&a.inv, WORLD_ENV_TEMPLATE_OBJ[0]) == 1 && osrs_obj_inv_free_slots(&a.inv) == OSRS_INVENTORY_SIZE - WORLD_ENV_TEMPLATE_OBJS,
          "template inventory");
    CHECK(osrs_world_tile_x(a.tile) == 3221 && osrs_world_tile_y(a.tile) == 3218, "Lumbridge spawn");
    CHECK(wm_liquidation_value(WORLD_ENV_COINS) == 1, "coins count at face value");
    CHECK(a.bank.used == 1 && wb_count(&a.bank, WORLD_ENV_COINS) == 25, "25 coins in the bank (wiki Learning the Ropes Rewards)");

}

/* Travel on all four planes well past the reward budget and the 16-bit count boundary. */
static void test_seen_chunks(void) {
    WorldLife l = {0};
    int errors = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int plane = 0; plane < 4; plane++)
            for (int x = 0; x < 128; x++)
                for (int y = 0; y < 128; y++) {
                    uint32_t k = world_chunk_key(x * 16 + 15 * pass, y * 16, plane);
                    errors += world_seen_has(&l, k) != pass;
                    errors += world_seen_add(&l, k) != !pass;
                }
    CHECK(!errors && l.n_seen == 65536, "%d membership errors, %u unique chunks", errors, l.n_seen);
    CHECK(!world_seen_has(&l, world_chunk_key(2048, 0, 0)), "unvisited adjacent chunk");
    free(l.seen);
}

static void test_recent_deaths(void) {
    WorldLife l = {0};
    int errors = 0;
    for (uint32_t tick = 0; tick < 1400; tick++)
        errors += world_life_record_death(&l, tick) != (tick < 600 ? tick : 599);
    CHECK(!errors, "%d incorrect death counts across window wrap", errors);
    CHECK(world_life_record_death(&l, 1998) == 1, "only the death 599 ticks ago remains");
    CHECK(world_life_record_death(&l, 2598) == 0, "a death exactly 600 ticks ago expires");
    memset(&l, 0, sizeof(l));
    uint32_t tick = 2599;
    CHECK(world_life_record_death(&l, tick) == 0, "a new account inherits no deaths");

    /* Two deaths per 600 ticks. Moving the second one a tick later each time leaves exactly one prior death at either event. */
    errors = 0;
    for (uint32_t gap = 1; gap < 600; gap++) {
        errors += world_life_record_death(&l, tick + gap) != 1;
        tick += 600;
        errors += world_life_record_death(&l, tick) != 1;
    }
    CHECK(!errors, "%d incorrect death counts across gaps 1..599", errors);
}

static void test_mixed_death_spacing(void) {
    WorldLife l = {0};
    static const uint64_t gaps[] = {1, 63, 64, 65, 2, 128, 23, 24, 25, 127, 77, 1, 599, 1, 600, 640, 1, UINT32_MAX, 1ull << 32};
    uint64_t history[512], now = UINT32_MAX - 63;
    for (unsigned i = 0; i < sizeof(history) / sizeof(history[0]); i++) {
        uint32_t expected = 0;
        for (unsigned j = 0; j < i; j++) expected += now - history[j] < 600;
        uint32_t actual = world_life_record_death(&l, (uint32_t)now);
        CHECK(actual == expected, "death %u at tick %u: expected %u prior deaths, got %u", i, (uint32_t)now, expected, actual);
        history[i] = now;
        now += gaps[i % (sizeof(gaps) / sizeof(gaps[0]))];
    }
}

int main(void) {
    test_seen_chunks();
    test_recent_deaths();
    test_mixed_death_spacing();
    test_level_rewards_telescope();
    test_float_trap();
    test_qp_and_wealth();
    test_breadth();
    test_quest_milestones();
    test_social_reward();
    test_tick_clip();
    test_retire_hazard();
    test_fresh_template();
    printf("%d/%d tests passed\n", checks - fails, checks);
    return fails != 0;
}
