// CUDA Isaac env (./build.sh isaac --cu): the episodes of isaac_env.h, one thread per env (or
// one warp per env: ISAAC_LANES below).
// The simulation is isaac.h, bit-exact against the real game on the host
// (tests/test_isaac_parity.c) and device-equal to the host (tests/test_isaac_gpu.cu);
// build with --fmad=false (build.sh does for isaac). The CPU env (isaac_cpu.h, the default)
// runs the same episodes faster: every env walks its own 1.1 MB IsGame, which the GPU's
// memory system serves poorly.
#ifndef PUFFER_ISAAC_GPU_CU
#define PUFFER_ISAAC_GPU_CU

#define PUF_BACKEND PUF_GPU

#include <assert.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef __nv_bfloat16 obs_t;
#include "pufferenv.h"
#define IS_OBS_T __nv_bfloat16
#define IS_OBS_SET(p, v) (*(p) = __float2bfloat16(v))

// Threads per env (-DISAAC_LANES, build.sh's ISAAC_LANES): 1 steps each env on its own
// thread, 32 on a warp of its own whose lane 0 steps the game while the other lanes leave at
// once (one game per warp: no divergence between games, and the GPU's register-bound warp
// slots, 8 per SM for the 255-register step, all hold games instead of 1.6 per SM)
#ifndef ISAAC_LANES
#define ISAAC_LANES 1
#endif

// The sim asserts on every branch it does not port. In the env a failed assert ends that
// env's episode, not the training run: on the device it records its isaac.h line in the
// env's fault slot and ends the thread (PTX exit) before anything past it runs, the step's
// provisional outputs report the episode as ended, and the next step resets the env (and
// tallies the line: the content real floors need next). On the host it is assert's abort.
__device__ int* isaac_fault;        // per env: the line of its failed assert, 0 none

__host__ __device__ static inline void isaac_assert(int ok, int line, const char* expr) {
    if (ok) {
        return;
    }
#ifdef __CUDA_ARCH__
    isaac_fault[(blockIdx.x * blockDim.x + threadIdx.x) / ISAAC_LANES] = line;
    asm volatile("exit;");
#else
    fprintf(stderr, "isaac.h:%d: assertion failed: %s\n", line, expr);
    abort();
#endif
}

#undef assert
#define assert(c) isaac_assert((c) ? 1 : 0, __LINE__, #c)
#define IS_OWN_ASSERT
#include "isaac.h"
#undef assert
#include <assert.h>
#include "isaac_env.h"

// One warp per block: the envs' state (IsGame) bounds their count far below the GPU's warp
// slots, so the step is latency-bound and the warps are best spread over every SM
#define ISAAC_BLOCK 32

__constant__ IsaacConfig d_icfg;

__global__ void isaac_reset_kernel(Env* envs, const IsGame* bases, int n_base, obs_t* obs,
        float* rewards, float* terminals, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = t / ISAAC_LANES;
    if (i >= n || t % ISAAC_LANES != 0) {
        return;
    }
    isaac_start(&envs[i], &d_icfg, bases, n_base, obs + (long)i * OBS_SIZE, &rewards[i],
        &terminals[i]);
}

// One decision per env. A failed assert ends the thread inside isaac_step with the outputs
// reporting an ended episode; the next step finds the fault, tallies its line, logs the
// episode and reports only the new episode's first observation
__global__ void isaac_step_kernel(Env* envs, const IsGame* bases, int n_base,
        const float* actions, obs_t* obs, float* rewards, float* terminals, int* fault_lines,
        int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = t / ISAAC_LANES;
    if (i >= n || t % ISAAC_LANES != 0) {
        return;
    }
    obs_t* o = obs + (long)i * OBS_SIZE;
    if (isaac_fault[i]) {
        int line = isaac_fault[i];
        atomicAdd(&fault_lines[line < ISAAC_FAULT_LINES ? line : 0], 1);
        isaac_fault[i] = 0;
        isaac_fault_end(&envs[i], &d_icfg, bases, n_base, o, &rewards[i], &terminals[i], 0.0f);
        return;
    }
    isaac_step(&envs[i], &d_icfg, bases, n_base, actions + (long)i * NUM_ATNS, o, &rewards[i],
        &terminals[i]);
}

static struct {
    Env* envs;
    IsGame* bases;
    int n_base;
    int* fault;             // per env, the device's isaac_fault
    int* fault_lines;       // per isaac.h line, the episodes its assert ended
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
    IsaacConfig cfg;
    int rendering;
} g_isaac;

Env* puf_vec_create(int n, Dict* kwargs, obs_t* observations, float* actions, float* rewards,
        float* terminals) {
    IsaacConfig* c = &g_isaac.cfg;
    isaac_config(c, kwargs);
    cudaMemcpyToSymbol(d_icfg, c, sizeof(IsaacConfig));

    is_init_units();
    cudaMemcpyToSymbol(is_units_d, is_units_h, sizeof(is_units_h));
    // the large routines are real calls on the device (IS_NOINLINE), so a frame chain is a
    // few KB (the device test runs the same is_game_update at this limit)
    cudaDeviceSetLimit(cudaLimitStackSize, 8192);

    IsGame* bases = isaac_load_bases(c, kwargs, &g_isaac.n_base);
    cudaMalloc((void**)&g_isaac.bases, (size_t)g_isaac.n_base * sizeof(IsGame));
    cudaMemcpy(g_isaac.bases, bases, (size_t)g_isaac.n_base * sizeof(IsGame),
        cudaMemcpyHostToDevice);
    free(bases);
    cudaMalloc((void**)&g_isaac.fault, (size_t)n * sizeof(int));
    cudaMemset(g_isaac.fault, 0, (size_t)n * sizeof(int));
    cudaMemcpyToSymbol(isaac_fault, &g_isaac.fault, sizeof(int*));
    cudaMalloc((void**)&g_isaac.fault_lines, ISAAC_FAULT_LINES * sizeof(int));
    cudaMemset(g_isaac.fault_lines, 0, ISAAC_FAULT_LINES * sizeof(int));

    Env* host = (Env*)calloc(n, sizeof(Env));
    for (int i = 0; i < n; i++) {
        host[i].num_agents = 1;
        host[i].rng = 0x2545f491u * (uint32_t)(i + 1) + 1u;
    }
    Env* envs = NULL;
    cudaMalloc((void**)&envs, (size_t)n * sizeof(Env));
    cudaMemcpy(envs, host, (size_t)n * sizeof(Env), cudaMemcpyHostToDevice);
    free(host);

    g_isaac.envs = envs;
    g_isaac.n = n;
    g_isaac.observations = observations;
    g_isaac.actions = actions;
    g_isaac.rewards = rewards;
    g_isaac.terminals = terminals;
    g_isaac.stream = 0;
    return envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_isaac.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

// the blocks of ISAAC_BLOCK threads that hold n envs of ISAAC_LANES threads each
static int isaac_blocks(int n) {
    return (int)(((long)n * ISAAC_LANES + ISAAC_BLOCK - 1) / ISAAC_BLOCK);
}

void puf_reset(Env* env) {
    int n = g_isaac.n;
    isaac_reset_kernel<<<isaac_blocks(n), ISAAC_BLOCK, 0, g_isaac.stream>>>(
        g_isaac.envs, g_isaac.bases, g_isaac.n_base, g_isaac.observations, g_isaac.rewards,
        g_isaac.terminals, n);
}

void puf_step(Env* env) {
    int n = g_isaac.n;
    isaac_step_kernel<<<isaac_blocks(n), ISAAC_BLOCK, 0, g_isaac.stream>>>(
        g_isaac.envs, g_isaac.bases, g_isaac.n_base, g_isaac.actions, g_isaac.observations,
        g_isaac.rewards, g_isaac.terminals, g_isaac.fault_lines, n);
}

void puf_close(Env* env) {
    if (g_isaac.rendering) {
        CloseWindow();
        g_isaac.rendering = 0;
    }
    static int lines[ISAAC_FAULT_LINES];
    cudaMemcpy(lines, g_isaac.fault_lines, sizeof(lines), cudaMemcpyDeviceToHost);
    isaac_report_faults(lines);
    cudaFree(g_isaac.envs);
    cudaFree(g_isaac.bases);
    cudaFree(g_isaac.fault);
    cudaFree(g_isaac.fault_lines);
    g_isaac.envs = NULL;
    g_isaac.bases = NULL;
}

// Env 0, copied from the device
void puf_render(Env* env) {
    if (!g_isaac.envs) {
        return;
    }
    if (g_isaac.stream) {
        cudaStreamSynchronize(g_isaac.stream);
    }
    static Env h;
    cudaMemcpy(&h, g_isaac.envs, sizeof(Env), cudaMemcpyDeviceToHost);
    isaac_draw(&h, g_isaac.cfg.frameskip, &g_isaac.rendering);
}

#endif
