/* The osrs_world env driven the way the trainer drives it: config/osrs_world.ini, my_vec_init, buffers bound as env_setup binds them,
   puf_reset, then puf_step in a static OpenMP loop. Policy: every head noop with p_noop, else a uniform legal class. */
#ifndef OSRS_WORLD_ENV_FIXTURE_H
#define OSRS_WORLD_ENV_FIXTURE_H

#include <limits.h>

#include "ocean/osrs_world/osrs_world.h"

static const int WENV_ACT_SIZES[WHEAD_N] = WORLD_ACT_SIZES;

typedef struct {
    Env* envs;
    int n_envs, n_agents, threads;
    obs_t* obs;
    float *act, *rew, *term;
    unsigned char* mask;
} WenvVec;

/** A world's simulated state: the engine's world_hash with the skill modules' state (patches, traps, restocks) folded in. */
static uint64_t wenv_world_hash(const World* w) { return world_hash(w) ^ wsk_hash(w) ^ wso_hash(w); }

/* Match env_setup: threads is the total across all buffer teams. */
static WenvVec wenv_make_buffers(int worlds, int agents_per_world, int threads, int buffers, int* starts, int* counts,
                                 const char* const* overrides, int n_overrides) {
    if (worlds < 1 || agents_per_world < 1 || worlds > INT_MAX / agents_per_world || threads < 1 || buffers < 1)
        world_abort("invalid world fixture dimensions");
    const int total = worlds * agents_per_world;
    Ini ini = {0};
    puf_ini_load_env(&ini, "osrs_world", 0, NULL);
    char raw[64];
    snprintf(raw, sizeof(raw), "%d", total);
    puf_ini_put(&ini, "vec.total_agents", raw);
    snprintf(raw, sizeof(raw), "%d", buffers);
    puf_ini_put(&ini, "vec.num_buffers", raw);
    snprintf(raw, sizeof(raw), "%d", threads);
    puf_ini_put(&ini, "vec.num_threads", raw);
    snprintf(raw, sizeof(raw), "%d", agents_per_world);
    puf_ini_put(&ini, "env.agents_per_world", raw);
    puf_ini_put(&ini, "env.world_bin", osrs_world_bin_path());
    puf_ini_put(&ini, "env.score_agents", "1");
    for (int i = 0; i < n_overrides; i++) {
        char key[256];
        const char* eq = strchr(overrides[i], '=');
        if (!eq || eq == overrides[i] || (size_t)(eq - overrides[i]) >= sizeof(key))
            world_abort("expected a section.key=value override");
        snprintf(key, sizeof(key), "%.*s", (int)(eq - overrides[i]), overrides[i]);
        puf_ini_put(&ini, key, eq + 1);
    }
    /* An override cannot change the allocated dimensions. */
    Dict* vec = puf_ini_section(&ini, "vec", 0);
    Dict* env = puf_ini_section(&ini, "env", 0);
    world_env_uint(vec, "num_buffers", buffers, buffers);
    world_env_uint(vec, "total_agents", total, total);
    world_env_uint(vec, "num_threads", threads, threads);
    world_env_uint(env, "agents_per_world", agents_per_world, agents_per_world);
    WenvVec v = {0};
    v.envs = my_vec_init(&v.n_envs, starts, counts, vec, env);
    puf_ini_free(&ini);
    v.threads = threads / buffers;
    if (v.threads < 1) v.threads = 1;
    v.n_agents = total;
    v.obs = (obs_t*)calloc((size_t)v.n_agents, OBS_SIZE);
    v.act = (float*)calloc((size_t)v.n_agents * NUM_ATNS, sizeof(float));
    v.rew = (float*)calloc((size_t)v.n_agents, sizeof(float));
    v.term = (float*)calloc((size_t)v.n_agents, sizeof(float));
    v.mask = (unsigned char*)calloc((size_t)v.n_agents, WMASK_SIZE);
    if (!v.obs || !v.act || !v.rew || !v.term || !v.mask) world_abort("world fixture buffer allocation failed");
    for (int e = 0, k = 0; e < v.n_envs; e++)
        for (int a = 0; a < v.envs[e].num_agents; a++, k++) {
            Agent* ag = &v.envs[e].agents[a];
            ag->observations = v.obs + (size_t)k * OBS_SIZE;
            ag->actions = v.act + (size_t)k * NUM_ATNS;
            ag->rewards = v.rew + k;
            ag->terminals = v.term + k;
            ag->action_mask = v.mask + (size_t)k * WMASK_SIZE;
        }
#pragma omp parallel for schedule(static) num_threads(v.threads)
    for (int e = 0; e < v.n_envs; e++) puf_reset(&v.envs[e]);
    return v;
}

static WenvVec wenv_make(int worlds, int agents_per_world, int threads, const char* const* overrides, int n_overrides) {
    int start, count;
    return wenv_make_buffers(worlds, agents_per_world, threads, 1, &start, &count, overrides, n_overrides);
}

/** One policy pass: head h of agent k is noop with probability p_noop, else uniform over its legal non-noop classes. */
static void wenv_policy(WenvVec* v, uint64_t seed, uint32_t tick, double p_noop) {
    for (int k = 0; k < v->n_agents; k++) {
        const unsigned char* m = v->mask + (size_t)k * WMASK_SIZE;
        for (int h = 0; h < WHEAD_N; h++) {
            uint64_t r = world_rng(seed, tick, (uint32_t)k, (uint32_t)h);
            int pick = 0;
            if ((double)(r >> 11) * 0x1.0p-53 >= p_noop) {
                int legal = 0;
                for (int c = 1; c < WENV_ACT_SIZES[h]; c++) legal += m[WMASK_AT[h] + c];
                if (legal) {
                    int nth = (int)world_rng_below(world_mix64(r), (uint32_t)legal);
                    for (int c = 1; c < WENV_ACT_SIZES[h]; c++)
                        if (m[WMASK_AT[h] + c] && nth-- == 0) {
                            pick = c;
                            break;
                        }
                }
            }
            v->act[(size_t)k * NUM_ATNS + h] = (float)pick;
        }
    }
}

static void wenv_step(WenvVec* v) {
#pragma omp parallel for schedule(static) num_threads(v->threads)
    for (int e = 0; e < v->n_envs; e++) puf_step(&v->envs[e]);
}

static uint64_t wenv_hash(const WenvVec* v) {
    uint64_t h = osrs_world_fnv(OSRS_WORLD_FNV_SEED, v->obs, (size_t)v->n_agents * OBS_SIZE);
    h = osrs_world_fnv(h, v->mask, (size_t)v->n_agents * WMASK_SIZE);
    h = osrs_world_fnv(h, v->rew, (size_t)v->n_agents * sizeof(float));
    return osrs_world_fnv(h, v->term, (size_t)v->n_agents * sizeof(float));
}

static void wenv_free(WenvVec* v) {
    /* Match env_close: per-env slots are released before the vector's shared resources. */
    for (int i = 0; i < v->n_envs; i++) puf_close(&v->envs[i]);
    my_vec_close(v->envs);
    free(v->obs), free(v->act), free(v->rew), free(v->term), free(v->mask);
}

#endif
