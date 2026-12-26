#include <float.h>
#include <signal.h>
#include <sys/wait.h>

#include "ocean/osrs/world/world_policy_cpu.h"
#include "ocean/osrs/tests/osrs_test_check.h"

/* Compute offsets independently of the loader, in weights_create order. */
#define RECORD_SLOTS(at, count, bytes, kind) + (count) * WPOL_BOTTLENECK
#define RECORD_WEIGHTS(at, count, bytes, kind) + WPOL_BOTTLENECK * (WTAB_##kind##_COLS + (bytes) - 1)
enum {
    WIDTH = 8,
    SLOTS = 0 WOBS_ENCODER_BRANCHES(RECORD_SLOTS),
    L2 = (WIDTH * WOBS_SCALARS + 7) & ~7,
    L1 = L2 + WIDTH * SLOTS,
    DECODER = L1 WOBS_ENCODER_BRANCHES(RECORD_WEIGHTS),
    GRU1 = DECODER + WIDTH * (WMASK_SIZE + 1),
    PAD = WIDTH * (((WMASK_SIZE + 8) & ~7) - (WMASK_SIZE + 1)),
    GRU2 = GRU1 + 3 * WIDTH * WIDTH,
    STRIDE = GRU2 + 3 * WIDTH * WIDTH,
};
#undef RECORD_SLOTS
#undef RECORD_WEIGHTS

static void write_policy(FILE* file, int p, int pad) {
    size_t stride = STRIDE + pad;
    float* w = calloc(stride, sizeof(*w));
    if (!w) world_abort("cannot allocate checkpoint fixture");
    /* A half-scale scalar plus the second inventory slot (GELU(16) = 16)
       drives channel 1 to 1 or 2. Zero gate weights give exact half gates. */
    w[WOBS_SCALARS + WOBS_SELF_RUN_MISSING] = 1 + 2 * p;
    w[L1 + 1 + WTAB_ITEM_COLS] = 32;
    w[L2 + SLOTS + WPOL_BOTTLENECK] = 1.0f / 32;
    for (int i = 0; i < pad; i++) w[GRU1 + i] = NAN;
    w[GRU1 + pad + WIDTH + 1] = 1;
    w[GRU2 + pad + WIDTH + 1] = 2;
    w[DECODER + WIDTH * WACT_WALK + 1] = 8; /* masked out */
    w[DECODER + WIDTH * (WACT_WALK + 1 + p) + 1] = 2;
    w[DECODER + WIDTH * WMASK_SIZE + 1] = p ? -1 : 1;
    if (fwrite(w, sizeof(*w), stride, file) != stride) world_abort("cannot write checkpoint fixture");
    free(w);
}

static int rejected(const char* path, int layers, int greedy, const uint8_t* obs, const uint8_t* mask) {
    pid_t pid = fork();
    if (pid < 0) world_abort("cannot fork policy test");
    if (!pid) {
        WorldPolicyCpu* pc = wpol_load(path, WIDTH, layers, 0, greedy, 1);
        if (obs) {
            WorldPolicyAgent agent;
            wpol_agent_init(pc, &agent, 0, 42);
            WorldPolicyAgent* agents[] = {&agent};
            wpol_forward_batch(pc, 0, 1, &obs, &mask, agents);
        }
        _exit(0);
    }
    int status;
    if (waitpid(pid, &status, 0) != pid) world_abort("cannot wait for policy test");
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void set_weight(int fd, int offset, float value) {
    if (pwrite(fd, &value, sizeof(value), (off_t)offset * sizeof(value)) != sizeof(value))
        world_abort("cannot patch policy fixture");
}

int main(void) {
    char path[] = "/tmp/osrs-policy-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) world_abort("cannot create checkpoint fixture");
    const off_t size = STRIDE * sizeof(float);
    if (ftruncate(fd, size - 1)) world_abort("cannot size checkpoint fixture");
    CHECK("partial float rejected", rejected(path, 2, 1, NULL, NULL));
    if (ftruncate(fd, size - sizeof(float))) world_abort("cannot truncate checkpoint fixture");
    CHECK("missing final float rejected", rejected(path, 2, 1, NULL, NULL));
    FILE* file = fdopen(fd, "wb");
    if (!file) world_abort("cannot open checkpoint fixture");
    write_policy(file, 1, 0);
    if (fflush(file)) world_abort("cannot flush checkpoint fixture");
    CHECK("excessive layers rejected", rejected(path, WPOL_MAX_LAYERS + 1, 1, NULL, NULL));
    CHECK("wrong layer count rejected", rejected(path, 3, 1, NULL, NULL));
    set_weight(fd, STRIDE - 1, NAN);
    CHECK("nonfinite final weight rejected at load", rejected(path, 2, 1, NULL, NULL));
    set_weight(fd, STRIDE - 1, 0);

    uint8_t obs[WOBS_SIZE] = {[WOBS_SELF_RUN_MISSING] = 128, [WOBS_INV_AT + WOBS_INV_BYTES + 2] = 128};
    uint8_t mask[WMASK_SIZE] = {[WACT_WALK + 1] = 1, [WACT_WALK + 2] = 1};
    for (int h = WHEAD_INV; h < WHEAD_SPELL; h++) mask[WMASK_AT[h]] = 1;
    CHECK("empty spell head rejected", rejected(path, 2, 1, obs, mask));
    mask[WMASK_SPELL + 1] = 1;
    obs[WOBS_PLAYER_AT] = WTAB_PLAYER_ROWS;
    CHECK("out-of-table player code rejected", rejected(path, 2, 1, obs, mask));
    obs[WOBS_PLAYER_AT] = 0;

    /* Policy 1 produces 1.75 on channel 1: a finite weight can overflow at inference. */
    const int logit = DECODER + WIDTH * (WACT_WALK + 2) + 1;
    set_weight(fd, logit, FLT_MAX);
    CHECK("greedy rejects infinite logit", rejected(path, 2, 1, obs, mask));
    CHECK("categorical rejects infinite logit", rejected(path, 2, 0, obs, mask));
    set_weight(fd, logit, 2);
    const int critic = DECODER + WIDTH * WMASK_SIZE + 1;
    set_weight(fd, critic, -FLT_MAX);
    CHECK("infinite critic rejected", rejected(path, 2, 0, obs, mask));
    set_weight(fd, critic, -1);
    write_policy(file, 0, 0);
    if (fflush(file)) world_abort("cannot flush checkpoint fixture");
    CHECK("concatenated upstream checkpoints rejected", rejected(path, 2, 1, NULL, NULL));
    if (fseek(file, 0, SEEK_SET)) world_abort("cannot rewind checkpoint fixture");
    write_policy(file, 0, PAD);
    write_policy(file, 1, PAD);
    if (fclose(file)) world_abort("cannot close checkpoint fixture");
    CHECK("legacy format requires explicit selection", rejected(path, 2, 1, NULL, NULL));

    enum { BATCH = WPOL_PARALLEL_MIN + 1 };
    WorldPolicyCpu* pc = wpol_load(path, WIDTH, 2, 1, 1, 1);
    ASSERT_INT_EQ("two legacy policies", pc->num_policies, 2);
    const uint8_t* observations[] = {obs};
    const uint8_t* masks[] = {mask};
    for (int p = 0; p < 2; p++) {
        WorldPolicyAgent agent;
        wpol_agent_init(pc, &agent, p, 42);
        WorldPolicyAgent* agents[] = {&agent};
        wpol_forward_batch(pc, p, 1, observations, masks, agents);
        float x = 1 + p;
        x /= sqrtf(x * x / WIDTH + 1e-5f);
        float h1 = 0.5f * (x + 0.5f);
        x = 0.5f * (x + h1);
        /* Other channels have a zero candidate preactivation, hence x=0.125. */
        x /= sqrtf((x * x + (WIDTH - 1) * 0.125f * 0.125f) / WIDTH + 1e-5f);
        float h2 = x + 0.25f;
        ASSERT_FLOAT_NEAR("legacy first state", agent.h[1], h1, 1e-5f);
        ASSERT_FLOAT_NEAR("legacy second state", agent.h[WIDTH + 1], h2, 1e-5f);
        ASSERT_FLOAT_NEAR("legacy critic", agent.last_value, (p ? -0.5f : 0.5f) * (x + h2), 1e-5f);
        ASSERT_INT_EQ("legacy action", agent.last_actions[WHEAD_PRIMARY], WACT_WALK + 1 + p);
        wpol_agent_free(&agent);
    }
    wpol_free(pc);

    static const float expected[2][2][3] = { /* GRU1 state, GRU2 state, critic */
        {{0.75f, 1.125f, 1.0f}, {1.125f, 1.875f, 1.46875f}},
        {{1.25f, 1.875f, -1.75f}, {1.875f, 3.125f, -2.53125f}},
    };
    for (int p = 1; p >= 0; p--) {
        file = fopen(path, "wb");
        if (!file) world_abort("cannot open checkpoint fixture");
        write_policy(file, p, 0);
        if (fclose(file)) world_abort("cannot close checkpoint fixture");
        pc = wpol_load(path, WIDTH, 2, 0, 1, BATCH);
        WorldPolicyAgent agent;
        wpol_agent_init(pc, &agent, 0, 42);
        WorldPolicyAgent* agents[] = {&agent};
        for (int step = 0; step < 2; step++) {
            wpol_forward_batch(pc, agent.policy_idx, 1, observations, masks, agents);
            const float* want = expected[p][step];
            ASSERT_FLOAT_NEAR("first recurrent state", agent.h[1], want[0], 1e-6f);
            ASSERT_FLOAT_NEAR("second recurrent state", agent.h[WIDTH + 1], want[1], 1e-6f);
            ASSERT_FLOAT_NEAR("critic", agent.last_value, want[2], 1e-6f);
            ASSERT_FLOAT_NEAR("winning legal logit", pc->logits[WACT_WALK + 1 + p], 2 * fabsf(want[2]), 1e-6f);
            ASSERT_INT_EQ("highest logit masked", agent.last_actions[WHEAD_PRIMARY], WACT_WALK + 1 + p);
            ASSERT_INT_EQ("last head mask", agent.last_actions[WHEAD_SPELL], 1);
        }
        wpol_agent_free(&agent);
        if (p) wpol_free(pc);
    }
    if (unlink(path)) world_abort("cannot remove checkpoint fixture");
    /* Uneven worker ranges, alternating both input contributions with neither. */
    uint8_t empty[WOBS_SIZE] = {0};
    WorldPolicyAgent rows[BATCH], *batch[BATCH];
    const uint8_t *inputs[BATCH], *legal[BATCH];
    for (int b = 0; b < BATCH; b++) {
        inputs[b] = b % 2 ? empty : obs;
        legal[b] = mask;
        batch[b] = &rows[b];
        wpol_agent_init(pc, batch[b], 0, 42);
    }
    wpol_forward_batch(pc, 0, BATCH, inputs, legal, batch);
    for (int b = 0; b < BATCH; b++) {
        ASSERT_FLOAT_NEAR("batch row critic", rows[b].last_value, b % 2 ? 0.25f : 1.0f, 1e-6f);
        wpol_agent_free(batch[b]);
    }

    /* Two equal legal logits. Greedy takes the first; seed 3 draws in the upper half. */
    mask[WACT_WALK + 1] = 0;
    mask[WACT_WALK + 3] = 1;
    for (int greedy = 0; greedy <= 1; greedy++) {
        pc->greedy = greedy;
        WorldPolicyAgent agent;
        wpol_agent_init(pc, &agent, 0, 3);
        WorldPolicyAgent* agents[] = {&agent};
        wpol_forward_batch(pc, 0, 1, observations, masks, agents);
        ASSERT_INT_EQ("masked tie", agent.last_actions[WHEAD_PRIMARY], WACT_WALK + (greedy ? 2 : 3));
        ASSERT_INT_EQ("forced spell class", agent.last_actions[WHEAD_SPELL], 1);
        wpol_agent_free(&agent);
    }
    wpol_free(pc);
    return osrs_test_summary();
}
