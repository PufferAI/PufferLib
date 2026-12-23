// Mario Kart Wii (BlueShell): 0-ULP GPU-resident Time Trial env for PufferLib 5.0 (--cu)
// Wraps vendor/blueshell/csrc/cuda/mkw_gpu_env.cu (PTX-audited --fmad=false -ftz=true).
#ifndef PUFFER_MARIOKART_GPU_CU
#define PUFFER_MARIOKART_GPU_CU

#define PUF_BACKEND PUF_GPU

#include <assert.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef float obs_t;
#include "pufferenv.h"

#ifdef __cplusplus
extern "C" {
#endif
#include "mkw_gpu_env.h"
#include "mkw_courses.h"
#ifdef __cplusplus
}
#endif

#ifdef BLUESHELL_DISCOVER
#define OBS_SIZE 312
#define MK_DISCOVERY 1
#define ACT_SIZES {15, 15, 6, 5}
#else
#define OBS_SIZE 248
#define MK_DISCOVERY 0
#define ACT_SIZES {15, 15, 5, 3}
#endif
#define NUM_ATNS 4

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float completion;
    float finish_rate;
    float avg_speed;
    float lap_time_s;
    float n;
};

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "completion", log->completion);
    dict_set(out, "finish_rate", log->finish_rate);
    dict_set(out, "avg_speed", log->avg_speed);
    dict_set(out, "lap_time_s", log->lap_time_s);
    dict_set(out, "n", log->n);
}

// Per-env device record. Log MUST come first (pufferl log_reduce reads envs[i].log).
// Trainer-facing fields (agents/tag/boundary_reached) are kept for runtime PUF_BACKEND branches.
struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;
    unsigned int rng;
    float ep_return;
    float ep_len;
    float best_comp;
    float speed_sum;
};

static struct {
    Env* envs;
    MkwGpuEnv* mkw;
    int n;
    int target_laps;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
} g_mk_gpu;

static const char* mk_gpu_disc_dir(Dict* kwargs) {
    DictItem* it = dict_find(kwargs, "disc_dir");
    if (it && it->str && it->str[0]) return it->str;
    const char* env_d = getenv("MKW_DISC_DIR");
    if (env_d && env_d[0]) return env_d;
    return "vendor/blueshell/out/data/files";
}

__global__ static void mk_gpu_unpack_actions(
    const float* __restrict__ f_actions,
    int* __restrict__ i_actions,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int base = i * 4;
    i_actions[base + 0] = (int)f_actions[base + 0];
    i_actions[base + 1] = (int)f_actions[base + 1];
    i_actions[base + 2] = (int)f_actions[base + 2];
    i_actions[base + 3] = (int)f_actions[base + 3];
}

__global__ static void mk_gpu_reset_meta(
    Env* __restrict__ envs,
    const float* __restrict__ d_best_comp,
    float* __restrict__ terminals,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    envs[i].ep_return = 0.0f;
    envs[i].ep_len = 0.0f;
    envs[i].best_comp = d_best_comp[i];
    envs[i].speed_sum = 0.0f;
    if (terminals) terminals[i] = 0.0f;
}

__global__ static void mk_gpu_post_step(
    Env* __restrict__ envs,
    const float* __restrict__ src_rew,
    const float* __restrict__ src_done,
    const float* __restrict__ d_best_comp,
    const uint32_t* __restrict__ d_raw,
    float* __restrict__ dst_rew,
    float* __restrict__ dst_done,
    int n,
    int target_laps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float r = src_rew[i];
    float dn = src_done[i];
    dst_rew[i] = r;
    dst_done[i] = dn;

    Env* e = &envs[i];
    e->ep_return += r;
    e->ep_len += 1.0f;

    if (dn > 0.5f) {
        float bc = e->best_comp;
        int won = (r > 2.0f && bc >= (float)target_laps + 0.85f) ? 1 : 0;
        if (won && bc < (float)(1 + target_laps)) {
            bc = (float)(1 + target_laps);
        }
        float prog = bc - 1.0f;
        e->log.perf += won ? 1.0f : (prog > 0.0f ? prog : 0.0f);
        e->log.score += prog;
        e->log.episode_return += e->ep_return;
        e->log.episode_length += e->ep_len;
        e->log.completion += bc;
        e->log.finish_rate += won ? 1.0f : 0.0f;
        e->log.avg_speed += e->speed_sum / (e->ep_len > 0.0f ? e->ep_len : 1.0f);
        if (won) {
            e->log.lap_time_s += e->ep_len / 59.94f;
        }
        e->log.n += 1.0f;

        e->ep_return = 0.0f;
        e->ep_len = 0.0f;
        e->best_comp = d_best_comp[i];
        e->speed_sum = 0.0f;
    } else {
        float bc = d_best_comp[i];
        if (bc > e->best_comp) e->best_comp = bc;
        float spd = __uint_as_float(d_raw[(size_t)i * MKW_NF + MKW_F_SPEED]);
        e->speed_sum += fabsf(spd);
    }
}

Env* puf_vec_create(int n, Dict* env_kwargs,
        obs_t* observations, float* actions, float* rewards, float* terminals) {
    const char* disc_dir = mk_gpu_disc_dir(env_kwargs);
    int course_cfg = dict_find(env_kwargs, "course") ? (int)dict_get(env_kwargs, "course") : 2;
    const char* env_c = getenv("MKW_COURSE");
    if (env_c && env_c[0]) course_cfg = atoi(env_c);
    uint32_t driver = dict_find(env_kwargs, "driver") ? (uint32_t)dict_get(env_kwargs, "driver") : 22u;
    uint32_t vehicle = dict_find(env_kwargs, "vehicle") ? (uint32_t)dict_get(env_kwargs, "vehicle") : 23u;
    uint32_t drift = dict_find(env_kwargs, "drift") ? (uint32_t)dict_get(env_kwargs, "drift") : 0u;
    int max_steps = dict_find(env_kwargs, "max_steps") ? (int)dict_get(env_kwargs, "max_steps") : 3600;
    int target_laps = dict_find(env_kwargs, "target_laps") ? (int)dict_get(env_kwargs, "target_laps") : 1;

    int course_ids[MKW_GPU_MAX_COURSES];
    int num_courses = 0;
    if (course_cfg >= 0 && course_cfg < MKW_GPU_MAX_COURSES) {
        course_ids[0] = course_cfg;
        num_courses = 1;
    } else {
        num_courses = MKW_GPU_MAX_COURSES;
        for (int c = 0; c < num_courses; c++) course_ids[c] = c;
    }

    MkwGpuEnv* mkw = mkw_gpu_env_create(
        disc_dir, course_ids, num_courses,
        driver, vehicle, drift,
        n, MK_DISCOVERY, max_steps, 1);
    assert(mkw != NULL && "mkw_gpu_env_create failed");
    mkw->target_laps = target_laps;

    Env* host_envs = (Env*)calloc((size_t)n, sizeof(Env));
    for (int i = 0; i < n; i++) {
        host_envs[i].num_agents = 1;
        host_envs[i].best_comp = 1.0f;
    }
    Env* d_envs = NULL;
    assert(cudaMalloc((void**)&d_envs, (size_t)n * sizeof(Env)) == cudaSuccess);
    assert(cudaMemcpy(d_envs, host_envs, (size_t)n * sizeof(Env), cudaMemcpyHostToDevice) == cudaSuccess);
    free(host_envs);

    g_mk_gpu.envs = d_envs;
    g_mk_gpu.mkw = mkw;
    g_mk_gpu.n = n;
    g_mk_gpu.target_laps = target_laps;
    g_mk_gpu.observations = observations;
    g_mk_gpu.actions = actions;
    g_mk_gpu.rewards = rewards;
    g_mk_gpu.terminals = terminals;
    g_mk_gpu.stream = 0;
    return d_envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_mk_gpu.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

void puf_reset(Env*) {
    int n = g_mk_gpu.n;
    int blk = 256;
    int grid = (n + blk - 1) / blk;
    mkw_gpu_env_reset_stream(g_mk_gpu.mkw, (void*)g_mk_gpu.stream);
    mk_gpu_reset_meta<<<grid, blk, 0, g_mk_gpu.stream>>>(
        g_mk_gpu.envs, g_mk_gpu.mkw->d_best_comp, g_mk_gpu.terminals, n);
    assert(cudaMemcpyAsync(
        g_mk_gpu.observations, g_mk_gpu.mkw->d_obs,
        (size_t)n * OBS_SIZE * sizeof(float),
        cudaMemcpyDeviceToDevice, g_mk_gpu.stream) == cudaSuccess);
    assert(cudaGetLastError() == cudaSuccess);
}

void puf_step(Env*) {
    int n = g_mk_gpu.n;
    int blk = 256;
    int grid = (n + blk - 1) / blk;
    mk_gpu_unpack_actions<<<grid, blk, 0, g_mk_gpu.stream>>>(
        g_mk_gpu.actions, g_mk_gpu.mkw->d_act, n);
    mkw_gpu_env_step_stream(g_mk_gpu.mkw, (void*)g_mk_gpu.stream);
    mk_gpu_post_step<<<grid, blk, 0, g_mk_gpu.stream>>>(
        g_mk_gpu.envs, g_mk_gpu.mkw->d_rew, g_mk_gpu.mkw->d_done,
        g_mk_gpu.mkw->d_best_comp, g_mk_gpu.mkw->d_raw,
        g_mk_gpu.rewards, g_mk_gpu.terminals, n, g_mk_gpu.target_laps);
    assert(cudaMemcpyAsync(
        g_mk_gpu.observations, g_mk_gpu.mkw->d_obs,
        (size_t)n * OBS_SIZE * sizeof(float),
        cudaMemcpyDeviceToDevice, g_mk_gpu.stream) == cudaSuccess);
    assert(cudaGetLastError() == cudaSuccess);
}

void puf_render(Env*) {
    // Use the CPU Raylib 3D viewer (`./build.sh mariokart --cpu && ./mariokart <ckpt.bin>`)
    // to inspect trained checkpoints interactively or render MP4s.
}

void puf_close(Env*) {
    if (g_mk_gpu.mkw) {
        mkw_gpu_env_destroy(g_mk_gpu.mkw);
        g_mk_gpu.mkw = NULL;
    }
    if (g_mk_gpu.envs) {
        cudaFree(g_mk_gpu.envs);
        g_mk_gpu.envs = NULL;
    }
}

#endif
