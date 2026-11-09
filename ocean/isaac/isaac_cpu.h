// CPU Isaac env (./build.sh isaac, the default): the episodes of isaac_env.h, each env
// stepped on the trainer's CPU threads ([vec] num_threads) by the host sim, the build that
// tests/test_isaac_parity.c checks against the real game. On this workload it is several
// times faster than the CUDA env (isaac.cu, --cu): every env walks its own 1.1 MB IsGame.
// The trainer's translation unit goes through nvcc, so the sim is compiled host-only
// (IS_HOST_ONLY), with -ffp-contract=off and without the host compiler's own folding of
// libm calls (build.sh).
#ifndef PUFFER_ISAAC_CPU_H
#define PUFFER_ISAAC_CPU_H

#include <assert.h>
#include <cuda_bf16.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef __nv_bfloat16 obs_t;
#include "pufferenv.h"
#define IS_OBS_T __nv_bfloat16
#define IS_OBS_SET(p, v) (*(p) = __float2bfloat16(v))
#define IS_HOST_ONLY

// The sim asserts on every branch it does not port. In the env a failed assert ends that
// env's episode, not the training run: it jumps back to the env's step (isaac_jmp, per
// trainer thread), which tallies its isaac.h line (the content real floors need next), logs
// the episode and reports the next episode's first observation. Outside a step it is
// assert's abort.
static thread_local jmp_buf* isaac_jmp;
static thread_local int isaac_fault_line;

static inline void isaac_assert(int ok, int line, const char* expr) {
    if (ok) {
        return;
    }
    if (!isaac_jmp) {
        fprintf(stderr, "isaac.h:%d: assertion failed: %s\n", line, expr);
        abort();
    }
    isaac_fault_line = line;
    longjmp(*isaac_jmp, 1);
}

#undef assert
#define assert(c) isaac_assert((c) ? 1 : 0, __LINE__, #c)
#define IS_OWN_ASSERT
#include "isaac.h"
#undef assert
#include <assert.h>
#include "isaac_env.h"

static struct {
    IsaacConfig cfg;
    IsGame* bases;
    int n_base;
    int lines[ISAAC_FAULT_LINES];   // per isaac.h line, the episodes its assert ended
    long faults;                    // their sum, for the periodic snapshot
    long nonfinite;                 // steps isaac_finite zeroed a value of
    int rendering;
} g_isaac;

// The trainer creates the envs one by one on its main thread, each with rng = its index
void puf_init(Env* env, Dict* kwargs) {
    if (!g_isaac.bases) {
        isaac_config(&g_isaac.cfg, kwargs);
        is_init_units();
        g_isaac.bases = isaac_load_bases(&g_isaac.cfg, kwargs, &g_isaac.n_base);
    }
    env->num_agents = 1;
    env->rng = 0x2545f491u * (env->rng + 1) + 1u;
}

// Every 20000 faults a snapshot of the tally goes to stderr (the trainer's log), so a long
// run shows what content its episodes end on without waiting for puf_close's report
static void isaac_tally(int line) {
    __atomic_fetch_add(&g_isaac.lines[line < ISAAC_FAULT_LINES ? line : 0], 1,
        __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&g_isaac.faults, 1, __ATOMIC_RELAXED) % 20000 == 0) {
        static int copy[ISAAC_FAULT_LINES];
        for (int l = 0; l < ISAAC_FAULT_LINES; l++) {
            copy[l] = __atomic_load_n(&g_isaac.lines[l], __ATOMIC_RELAXED);
        }
        isaac_report_faults(copy);
    }
}

// A non-finite observation or reward would turn the trainer's losses NaN for good (the 8
// November depth run's at 2.18B steps, its returns finite): each such value is zeroed, and
// the first twenty report where their env was. The game makes such values itself: Mr. Maw's
// head pulled back onto its body's exact position takes 0.7 / Length(0) (Entity_NPC::
// ai_mr_maw), and the sim follows it into a NaN position (an enemy record's offset)
static void isaac_finite(Env* env) {
    Agent* a = &env->agents[0];
    int first = -1, n = 0;
    for (int k = 0; k < IS_OBS_SIZE; k++) {
        if ((__bfloat16_as_ushort(a->observations[k]) & 0x7f80) == 0x7f80) {
            first = first < 0 ? k : first;
            n++;
            a->observations[k] = __float2bfloat16(0.0f);
        }
    }
    int reward = !isfinite(a->rewards[0]);
    if (n == 0 && !reward) {
        return;
    }
    if (reward) {
        a->rewards[0] = 0.0f;
    }
    if (__atomic_add_fetch(&g_isaac.nonfinite, 1, __ATOMIC_RELAXED) <= 20) {
        fprintf(stderr, "isaac: %d non-finite observation values (the first at %d), reward %s: "
            "stage %d, room type %d, frame %d\n", n, first, reward ? "non-finite" : "finite",
            env->g.stage, env->g.room.type, env->g.frame);
    }
}

// A new episode under the soft asserts: a fresh floor whose generation (Level::Init, the
// start room, its settling frames) reaches an unported branch is tallied like any fault
// and the reset retried on the env's next seed; 16 in a row are a bug, not content
static void isaac_cpu_reset(Env* env) {
    volatile int tries = 0;
    jmp_buf jb;
    if (setjmp(jb)) {
        isaac_jmp = NULL;
        isaac_tally(isaac_fault_line);
        if (++tries >= 16) {
            fprintf(stderr, "isaac.h:%d: 16 resets in a row failed\n", isaac_fault_line);
            abort();
        }
    }
    isaac_jmp = &jb;
    isaac_reset(env, &g_isaac.cfg, g_isaac.bases, g_isaac.n_base);
    isaac_jmp = NULL;
    env->resetting = 0;
    is_observe(&env->g, &env->mem, env->agents[0].observations);
    is_action_mask(&env->g, env->agents[0].action_mask);
}

void puf_reset(Env* env) {
    Agent* a = &env->agents[0];
    isaac_cpu_reset(env);
    a->rewards[0] = 0.0f;
    a->terminals[0] = 0.0f;
    isaac_finite(env);
}

void puf_step(Env* env) {
    Agent* a = &env->agents[0];
    jmp_buf jb;
    if (setjmp(jb)) {
        isaac_jmp = NULL;
        isaac_tally(isaac_fault_line);
        if (!env->resetting) {
            // a fault inside the episode (isaac_fault_end's bookkeeping): the step pays
            // nothing and cuts the episode short
            (void)isaac_gains(env, &g_isaac.cfg);
            isaac_log(env, g_isaac.cfg.mode == 1 ? env->bosses : 0, 0, 0, 1);
            a->rewards[0] = 0.0f;
            a->terminals[0] = 2.0f;
        }
        // else the ended episode was logged and its reward and terminal written: only its
        // successor's floor faulted
        isaac_cpu_reset(env);
        isaac_finite(env);
        return;
    }
    isaac_jmp = &jb;
    isaac_step(env, &g_isaac.cfg, g_isaac.bases, g_isaac.n_base, a->actions, a->observations,
        a->rewards, a->terminals);
    isaac_jmp = NULL;
    is_action_mask(&env->g, a->action_mask);
    isaac_finite(env);
}

// Called for every env: the first call reports the faults and frees the base states
void puf_close(Env* env) {
    if (g_isaac.rendering) {
        CloseWindow();
        g_isaac.rendering = 0;
    }
    if (g_isaac.bases) {
        isaac_report_faults(g_isaac.lines);
        if (g_isaac.nonfinite > 0) {
            fprintf(stderr, "isaac: %ld steps had a non-finite value zeroed\n",
                g_isaac.nonfinite);
        }
        free(g_isaac.bases);
        g_isaac.bases = NULL;
    }
}

void puf_render(Env* env) {
    isaac_draw(env, g_isaac.cfg.frameskip, &g_isaac.rendering);
}

#endif
