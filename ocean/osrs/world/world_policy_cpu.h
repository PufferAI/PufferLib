#ifndef OSRS_WORLD_POLICY_CPU_H
#define OSRS_WORLD_POLICY_CPU_H

/* Pure-C CPU inference for trained PufferLib 5.0 osrs_world checkpoints (.bin).
   Upstream saves one flat fp32 policy: world encoder, unpadded action/value
   decoder, then MinGRU layers. Legacy padded RMS checkpoints concatenate
   one or more policies and normalize the input of each recurrent layer. */

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include "world_obs.h"

enum {
    WPOL_BOTTLENECK = 16,
    WPOL_DEC_COLS = WMASK_SIZE + 1,
    WPOL_MAX_FEAT = 128,
    WPOL_MAX_POLICIES = 64,
    WPOL_MAX_LAYERS = 8,
    WPOL_MAX_THREADS = 8,
    WPOL_PARALLEL_MIN = 64,
};

typedef void (*WpolParallelFn)(int i0, int i1, void* ctx);

typedef struct WpolPool WpolPool;

typedef struct {
    WpolPool* pool;
    int tid;
} WpolWorkerArg;

struct WpolPool {
    pthread_t threads[WPOL_MAX_THREADS];
    WpolWorkerArg args[WPOL_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int inited;
    int n_threads;
    int n_workers;
    int shutdown;
    uint64_t gen;
    int pending;
    int n_items;
    WpolParallelFn fn;
    void* ctx;
};

enum { WPOL_ITEM, WPOL_NPC, WPOL_LOC, WPOL_PLAYER, WPOL_TABLES };

typedef struct {
    int obs_start, num_records, record_bytes, table, table_rows, table_cols, features;
} WorldPolBranch;

#define WPOL_BRANCH(at, count, bytes, kind) \
    {at, count, bytes, WPOL_##kind, WTAB_##kind##_ROWS, WTAB_##kind##_COLS, 1 + WTAB_##kind##_COLS + bytes - 2},
static const WorldPolBranch WPOL_RECORDS[] = {WOBS_ENCODER_BRANCHES(WPOL_BRANCH)};
#undef WPOL_BRANCH
#define WPOL_SLOTS(at, count, bytes, kind) + (count) * WPOL_BOTTLENECK
enum {
    WPOL_BRANCHES = sizeof(WPOL_RECORDS) / sizeof(WPOL_RECORDS[0]),
    WPOL_TOTAL_SLOTS = 0 WOBS_ENCODER_BRANCHES(WPOL_SLOTS),
};
#undef WPOL_SLOTS

typedef struct {
    const float* global_w;                 /* [H, WOBS_SCALARS] */
    const float* l2_w;                     /* [H, total_slots] */
    const float* l1_w[WPOL_BRANCHES];      /* [16, features[i]] */
    const float* dec_w;                    /* [dec_cols, H] */
    const float* mingru_w[WPOL_MAX_LAYERS];/* [3*H, H] */
} WorldPolWeights;

typedef struct {
    int hidden;
    int num_layers;
    int num_policies;
    int rms_norm;
    int max_batch;
    int greedy;

    float* raw_weights;                    /* flat fp32 checkpoint buffer */
    WorldPolWeights pol[WPOL_MAX_POLICIES];

    float* tables[WPOL_TABLES];

    /* Scratch buffers for batched forward pass (up to max_batch rows). */
    float* scalars;                        /* [B, WOBS_SCALARS] */
    float* h1_all;                         /* [B, total_slots] */
    float* hidden_buf;                     /* [B, H] */
    float* combined;                       /* [B, 3*H] */
    float* logits;                         /* [B, dec_cols] */

    WpolPool pool;
} WorldPolicyCpu;

typedef struct {
    float* h;                              /* [num_layers, hidden] */
    uint64_t rng;
    float last_value;
    int last_actions[WHEAD_N];
    uint8_t policy_idx;
} WorldPolicyAgent;

static inline float wpol_gelu(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static inline float wpol_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline uint64_t wpol_rng_next(uint64_t* s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static inline float wpol_rng_u01(uint64_t* s) {
    return (float)((wpol_rng_next(s) >> 40) * (1.0 / 16777216.0));
}

static void* wpol_worker_main(void* raw) {
    WpolWorkerArg* wa = (WpolWorkerArg*)raw;
    WpolPool* p = wa->pool;
    int tid = wa->tid;
    uint64_t seen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->shutdown && p->gen == seen) pthread_cond_wait(&p->cv_start, &p->mu);
        if (p->shutdown) break;
        seen = p->gen;
        int n = p->n_items;
        int nt = p->n_threads;
        WpolParallelFn fn = p->fn;
        void* ctx = p->ctx;
        pthread_mutex_unlock(&p->mu);

        int i0 = (int)(((int64_t)n * tid) / nt);
        int i1 = (int)(((int64_t)n * (tid + 1)) / nt);
        if (i0 < i1) fn(i0, i1, ctx);

        pthread_mutex_lock(&p->mu);
        if (--p->pending == 0) pthread_cond_signal(&p->cv_done);
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static void wpol_pool_init(WpolPool* p, int req_threads) {
    memset(p, 0, sizeof(*p));
    int nt = req_threads;
    if (nt <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        nt = ncpu > 0 ? (int)ncpu : 1;
    }
    if (nt < 1) nt = 1;
    if (nt > WPOL_MAX_THREADS) nt = WPOL_MAX_THREADS;
    p->n_threads = nt;
    p->n_workers = nt - 1;
    if (pthread_mutex_init(&p->mu, NULL) != 0) world_abort("world_policy_cpu: pthread_mutex_init failed");
    if (pthread_cond_init(&p->cv_start, NULL) != 0) world_abort("world_policy_cpu: pthread_cond_init failed");
    if (pthread_cond_init(&p->cv_done, NULL) != 0) world_abort("world_policy_cpu: pthread_cond_init failed");
    p->inited = 1;
    for (int i = 0; i < p->n_workers; i++) {
        p->args[i].pool = p;
        p->args[i].tid = i + 1;
        if (pthread_create(&p->threads[i], NULL, wpol_worker_main, &p->args[i]) != 0)
            world_abort("world_policy_cpu: pthread_create failed");
    }
}

static void wpol_pool_destroy(WpolPool* p) {
    if (!p || !p->inited) return;
    if (p->n_workers > 0) {
        pthread_mutex_lock(&p->mu);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
        for (int i = 0; i < p->n_workers; i++) pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
    p->inited = 0;
    p->n_workers = 0;
    p->n_threads = 1;
}

static void wpol_pool_run(WpolPool* p, int n, WpolParallelFn fn, void* ctx) {
    if (n <= 0) return;
    if (!p || p->n_workers <= 0 || n < WPOL_PARALLEL_MIN) {
        fn(0, n, ctx);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->n_items = n;
    p->fn = fn;
    p->ctx = ctx;
    p->pending = p->n_workers;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    int i1 = (int)((int64_t)n / p->n_threads);
    if (i1 > 0) fn(0, i1, ctx);

    pthread_mutex_lock(&p->mu);
    while (p->pending > 0) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

static inline void wpol_parallel_for(WorldPolicyCpu* pc, int n, WpolParallelFn fn, void* ctx) {
    wpol_pool_run(pc ? &pc->pool : NULL, n, fn, ctx);
}

/* A null base measures the same tensor sequence without forming pointers into a missing slab. */
static const float* wpol_tensor(const float* base, size_t* next, size_t count) {
    size_t off = *next;
    *next = off + count;
    if (!base) return NULL;
    for (size_t i = off; i < *next; i++) {
        if (!isfinite(base[i])) {
            fprintf(stderr, "world_policy_cpu: nonfinite checkpoint weight at policy offset %zu\n", i);
            abort();
        }
    }
    return base + off;
}

static size_t wpol_layout(int H, int L, int legacy, WorldPolWeights* pw, const float* base) {
    size_t n = 0;
    pw->global_w = wpol_tensor(base, &n, (size_t)H * WOBS_SCALARS);
    pw->l2_w = wpol_tensor(base, &n, (size_t)H * WPOL_TOTAL_SLOTS);
    for (int i = 0; i < WPOL_BRANCHES; i++)
        pw->l1_w[i] = wpol_tensor(base, &n, (size_t)WPOL_BOTTLENECK * WPOL_RECORDS[i].features);
    pw->dec_w = wpol_tensor(base, &n, (size_t)H * WPOL_DEC_COLS);
    if (legacy) n += (size_t)H * ((8 - WPOL_DEC_COLS % 8) % 8);
    for (int l = 0; l < L; l++) pw->mingru_w[l] = wpol_tensor(base, &n, 3u * (size_t)H * (size_t)H);
    return n;
}

/* C[M, N] = beta * C[M, N] + A[M, K] @ B[N, K]^T (row-major). */
static void wpol_sgemm_nt(int M, int N, int K, const float* A, const float* B, float* C, float beta) {
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, beta, C, N);
#else
    for (int m = 0; m < M; m++) {
        const float* ar = A + (size_t)m * (size_t)K;
        float* cr = C + (size_t)m * (size_t)N;
        for (int n = 0; n < N; n++) {
            const float* br = B + (size_t)n * (size_t)K;
            float acc = beta != 0.0f ? beta * cr[n] : 0.0f;
            for (int k = 0; k < K; k++) acc += ar[k] * br[k];
            cr[n] = acc;
        }
    }
#endif
}

static WorldPolicyCpu* wpol_load(const char* path, int H, int L, int legacy, int greedy, int max_batch) {
    if (H <= 0 || H > INT_MAX / 3 || H % 8 || L <= 0 || L > WPOL_MAX_LAYERS)
        world_abort("world_policy_cpu: expected hidden size divisible by 8 and 1..8 layers");
    if (max_batch < 1) world_abort("world_policy_cpu: invalid batch capacity");
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "world_policy_cpu: cannot stat checkpoint '%s'\n", path);
        abort();
    }
    if (st.st_size <= 0 || (st.st_size % (off_t)sizeof(float)) != 0) {
        fprintf(stderr, "world_policy_cpu: invalid checkpoint byte size %lld for '%s'\n", (long long)st.st_size, path);
        abort();
    }
    size_t total_floats = (size_t)st.st_size / sizeof(float);
    WorldPolWeights layout;
    size_t stride = wpol_layout(H, L, legacy, &layout, NULL);
    size_t count = total_floats / stride;
    if (total_floats % stride || count < 1 || count > (legacy ? WPOL_MAX_POLICIES : 1)) {
        fprintf(stderr, "world_policy_cpu: '%s' (%lld bytes) does not match %s H=%d L=%d (%zu bytes per policy)\n",
                path, (long long)st.st_size, legacy ? "legacy padded RMS" : "upstream single policy",
                H, L, stride * sizeof(float));
        abort();
    }
    int K = (int)count;

    WorldPolicyCpu* pc = (WorldPolicyCpu*)calloc(1, sizeof(*pc));
    if (!pc) world_abort("world_policy_cpu: OOM");
    pc->hidden = H;
    pc->num_layers = L;
    pc->num_policies = K;
    pc->rms_norm = legacy;
    pc->greedy = greedy != 0;
    pc->max_batch = max_batch;
    for (int i = 0; i < WPOL_BRANCHES; i++)
        if (WPOL_RECORDS[i].features > WPOL_MAX_FEAT) world_abort("world_policy_cpu: branch feature width overflow");
    pc->tables[WPOL_ITEM] = wtab_alloc(wtab_items, WTAB_ITEM_ROWS, WTAB_ITEM_COLS);
    pc->tables[WPOL_NPC] = wtab_alloc(wtab_npcs, WTAB_NPC_ROWS, WTAB_NPC_COLS);
    pc->tables[WPOL_LOC] = wtab_alloc(wtab_locs, WTAB_LOC_ROWS, WTAB_LOC_COLS);
    pc->tables[WPOL_PLAYER] = wtab_alloc(wtab_players, WTAB_PLAYER_ROWS, WTAB_PLAYER_COLS);

    pc->raw_weights = (float*)malloc(total_floats * sizeof(float));
    if (!pc->raw_weights) world_abort("world_policy_cpu: weight buffer OOM");
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "world_policy_cpu: cannot open '%s'\n", path);
        abort();
    }
    size_t nread = fread(pc->raw_weights, sizeof(float), total_floats, fp);
    int close_status = fclose(fp);
    if (nread != total_floats || close_status) {
        fprintf(stderr, "world_policy_cpu: %s on '%s'\n", nread != total_floats ? "short read" : "close failed", path);
        abort();
    }

    const float* slab = pc->raw_weights;
    for (int p = 0; p < K; p++) slab += wpol_layout(H, L, legacy, &pc->pol[p], slab);

    size_t B = (size_t)pc->max_batch;
    pc->scalars = (float*)malloc(B * (size_t)WOBS_SCALARS * sizeof(float));
    pc->h1_all = (float*)malloc(B * (size_t)WPOL_TOTAL_SLOTS * sizeof(float));
    pc->hidden_buf = (float*)malloc(B * (size_t)H * sizeof(float));
    pc->combined = (float*)malloc(B * 3u * (size_t)H * sizeof(float));
    pc->logits = (float*)malloc(B * (size_t)WPOL_DEC_COLS * sizeof(float));
    if (!pc->scalars || !pc->h1_all || !pc->hidden_buf || !pc->combined || !pc->logits)
        world_abort("world_policy_cpu: scratch OOM");
    wpol_pool_init(&pc->pool, 0);

    printf("world_policy_cpu: loaded '%s' (K=%d polic%s, H=%d, L=%d, rms_norm=%d, %s, max_batch=%d, threads=%d, %.1f MB)\n",
           path, K, K == 1 ? "y" : "ies", H, L, pc->rms_norm, pc->greedy ? "greedy" : "categorical",
           pc->max_batch, pc->pool.n_threads, (double)st.st_size / (1024.0 * 1024.0));
    return pc;
}

static void wpol_free(WorldPolicyCpu* pc) {
    if (!pc) return;
    wpol_pool_destroy(&pc->pool);
    free(pc->raw_weights);
    for (int i = 0; i < WPOL_TABLES; i++) free(pc->tables[i]);
    free(pc->scalars);
    free(pc->h1_all);
    free(pc->hidden_buf);
    free(pc->combined);
    free(pc->logits);
    free(pc);
}

static void wpol_agent_init(const WorldPolicyCpu* pc, WorldPolicyAgent* pa, uint8_t policy_idx, uint64_t seed) {
    if (policy_idx >= pc->num_policies) world_abort("world_policy_cpu: invalid agent policy index");
    memset(pa, 0, sizeof(*pa));
    pa->h = (float*)calloc((size_t)pc->num_layers * (size_t)pc->hidden, sizeof(float));
    if (!pa->h) world_abort("world_policy_cpu: agent state OOM");
    pa->rng = seed ? seed : 0x9E3779B97F4A7C15ull;
    pa->policy_idx = policy_idx;
}

static void wpol_agent_reset(const WorldPolicyCpu* pc, WorldPolicyAgent* pa) {
    if (pa->h) memset(pa->h, 0, (size_t)pc->num_layers * (size_t)pc->hidden * sizeof(float));
    pa->last_value = 0.0f;
    memset(pa->last_actions, 0, sizeof(pa->last_actions));
}

static void wpol_agent_free(WorldPolicyAgent* pa) {
    free(pa->h);
    pa->h = NULL;
}

typedef struct {
    WorldPolicyCpu* pc;
    const WorldPolWeights* pw;
    const uint8_t* const* obs_ptrs;
    const uint8_t* const* mask_ptrs;
    WorldPolicyAgent* const* agents;
    int layer;
} WpolBatchCtx;

static void wpol_task_inputs(int b0, int b1, void* raw) {
    const WpolBatchCtx* c = (const WpolBatchCtx*)raw;
    WorldPolicyCpu* pc = c->pc;
    const WorldPolWeights* pw = c->pw;
    const float inv256 = 1.0f / 256.0f;
    size_t row_slots = (size_t)WPOL_TOTAL_SLOTS;
    memset(pc->h1_all + (size_t)b0 * row_slots, 0, (size_t)(b1 - b0) * row_slots * sizeof(float));
    for (int b = b0; b < b1; b++) {
        const uint8_t* ob = c->obs_ptrs[b];
        float* dst = pc->scalars + (size_t)b * WOBS_SCALARS;
        for (int s = 0; s < WOBS_SCALARS; s++) dst[s] = (float)ob[s] * inv256;

        float* h1_base = pc->h1_all + (size_t)b * row_slots;
        for (int bi = 0; bi < WPOL_BRANCHES; bi++) {
            const WorldPolBranch* br = &WPOL_RECORDS[bi];
            const float* l1w = pw->l1_w[bi];
            const int F = br->features;
            const int tc = br->table_cols;
            const int rb = br->record_bytes;
            const float* table = pc->tables[br->table];
            for (int k = 0; k < br->num_records; k++) {
                const uint8_t* rec = ob + br->obs_start + k * rb;
                int code = (int)rec[0] + 256 * (int)rec[1];
                if (code >= br->table_rows) world_abort("world_policy_cpu: observation code outside feature table");
                int nz = code != 0;
                for (int j = 2; j < rb; j++) nz |= rec[j] != 0;
                if (!nz) continue;
                float x[WPOL_MAX_FEAT];
                x[0] = code ? 1.0f : 0.0f;
                if (code) memcpy(x + 1, table + (size_t)code * (size_t)tc, (size_t)tc * sizeof(float));
                else memset(x + 1, 0, (size_t)tc * sizeof(float));
                for (int j = 2; j < rb; j++) x[1 + tc + j - 2] = (float)rec[j] * inv256;
                float* out = h1_base + (size_t)k * WPOL_BOTTLENECK;
                for (int d = 0; d < WPOL_BOTTLENECK; d++) {
                    const float* wr = l1w + (size_t)d * (size_t)F;
                    float sum = 0.0f;
                    for (int f = 0; f < F; f++) sum += x[f] * wr[f];
                    out[d] = wpol_gelu(sum);
                }
            }
            h1_base += (size_t)br->num_records * WPOL_BOTTLENECK;
        }
    }
}

static void wpol_task_rmsnorm(int b0, int b1, void* raw) {
    const WpolBatchCtx* c = (const WpolBatchCtx*)raw;
    WorldPolicyCpu* pc = c->pc;
    const int H = pc->hidden;
    for (int b = b0; b < b1; b++) {
        float* xr = pc->hidden_buf + (size_t)b * (size_t)H;
        float ss = 0.0f;
        for (int h = 0; h < H; h++) ss += xr[h] * xr[h];
        float inv_r = 1.0f / sqrtf(ss / (float)H + 1e-5f);
        for (int h = 0; h < H; h++) xr[h] *= inv_r;
    }
}

static void wpol_task_mingru(int b0, int b1, void* raw) {
    const WpolBatchCtx* c = (const WpolBatchCtx*)raw;
    WorldPolicyCpu* pc = c->pc;
    const int H = pc->hidden;
    const int l = c->layer;
    for (int b = b0; b < b1; b++) {
        float* xr = pc->hidden_buf + (size_t)b * (size_t)H;
        float* sr = c->agents[b]->h + (size_t)l * (size_t)H;
        const float* cb = pc->combined + (size_t)b * 3u * (size_t)H;
        for (int h = 0; h < H; h++) {
            float hid = cb[h];
            float z = wpol_sigmoid(cb[H + h]);
            float proj = wpol_sigmoid(cb[2 * H + h]);
            float h_tilde = hid >= 0.0f ? hid + 0.5f : wpol_sigmoid(hid);
            float h_out = sr[h] + z * (h_tilde - sr[h]);
            sr[h] = h_out;
            xr[h] = xr[h] + proj * (h_out - xr[h]);
        }
    }
}

static void wpol_task_sample(int b0, int b1, void* raw) {
    const WpolBatchCtx* c = (const WpolBatchCtx*)raw;
    WorldPolicyCpu* pc = c->pc;
    static const int HEAD_SIZES[WHEAD_N] = WORLD_ACT_SIZES;
    for (int b = b0; b < b1; b++) {
        const float* lg = pc->logits + (size_t)b * (size_t)WPOL_DEC_COLS;
        const uint8_t* mk = c->mask_ptrs[b];
        WorldPolicyAgent* pa = c->agents[b];
        if (!isfinite(lg[WMASK_SIZE])) world_abort("world_policy_cpu: nonfinite critic value");
        pa->last_value = lg[WMASK_SIZE];
        for (int hd = 0; hd < WHEAD_N; hd++) {
            int off = WMASK_AT[hd];
            int dim = HEAD_SIZES[hd];
            float max_v = -INFINITY;
            int best_a = -1;
            for (int a = 0; a < dim; a++) {
                if (!mk[off + a]) continue;
                float v = lg[off + a];
                if (!isfinite(v)) world_abort("world_policy_cpu: nonfinite legal action logit");
                if (v > max_v) {
                    max_v = v;
                    best_a = a;
                }
            }
            if (best_a < 0) world_abort("world_policy_cpu: action head has no legal class");
            if (pc->greedy) {
                pa->last_actions[hd] = best_a;
            } else {
                float sum = 0.0f;
                for (int a = 0; a < dim; a++) {
                    if (mk[off + a]) sum += expf(lg[off + a] - max_v);
                }
                float u = wpol_rng_u01(&pa->rng) * sum;
                float acc = 0.0f;
                int chosen = best_a;
                for (int a = 0; a < dim; a++) {
                    if (!mk[off + a]) continue;
                    acc += expf(lg[off + a] - max_v);
                    if (u <= acc) {
                        chosen = a;
                        break;
                    }
                }
                pa->last_actions[hd] = chosen;
            }
        }
    }
}

/* Batched forward + masked multi-head sampling for B agents sharing one policy slab p. */
static void wpol_forward_batch(
    WorldPolicyCpu* pc,
    int policy_idx,
    int B,
    const uint8_t* const* obs_ptrs,
    const uint8_t* const* mask_ptrs,
    WorldPolicyAgent* const* agents
) {
    if (B == 0) return;
    if (B < 0 || B > pc->max_batch) world_abort("world_policy_cpu: invalid batch size");
    if (policy_idx < 0 || policy_idx >= pc->num_policies) world_abort("world_policy_cpu: invalid batch policy index");
    const WorldPolWeights* pw = &pc->pol[policy_idx];
    const int H = pc->hidden;
    const int L = pc->num_layers;
    WpolBatchCtx ctx = {pc, pw, obs_ptrs, mask_ptrs, agents, 0};

    /* Project scalars first, then accumulate the sparse entity contribution. */
    wpol_parallel_for(pc, B, wpol_task_inputs, &ctx);
    wpol_sgemm_nt(B, H, WOBS_SCALARS, pc->scalars, pw->global_w, pc->hidden_buf, 0.0f);
    wpol_sgemm_nt(B, H, WPOL_TOTAL_SLOTS, pc->h1_all, pw->l2_w, pc->hidden_buf, 1.0f);

    /* L-layer MinGRU with optional RMSNorm */
    for (int l = 0; l < L; l++) {
        if (pc->rms_norm) wpol_parallel_for(pc, B, wpol_task_rmsnorm, &ctx);
        wpol_sgemm_nt(B, 3 * H, H, pc->hidden_buf, pw->mingru_w[l], pc->combined, 0.0f);
        ctx.layer = l;
        wpol_parallel_for(pc, B, wpol_task_mingru, &ctx);
    }

    /* Decoder -> masked categorical (or greedy) sampling across WHEAD_N heads */
    wpol_sgemm_nt(B, WPOL_DEC_COLS, H, pc->hidden_buf, pw->dec_w, pc->logits, 0.0f);
    wpol_parallel_for(pc, B, wpol_task_sample, &ctx);
}


#endif
