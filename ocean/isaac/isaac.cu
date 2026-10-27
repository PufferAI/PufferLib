// CUDA Isaac env (--cu builds; CUDA-only). The simulation is isaac.h, bit-exact against
// the real game on the host (tests/test_isaac_parity.c) and device-equal to the host
// (tests/test_isaac_gpu.cu); build with --fmad=false (build.sh does for isaac).
//
// Episodes (arena, until room loading and level generation run on the device): the settled
// start room of a real run (a state imported from the arena trace: env.state_file,
// env.state_index), shut at every reset as ocean/isaac/isaac_play.py shuts it in the real
// game (ARENA_LUA: Room:SetClear(false), then Door:Close(true) on every door), with
// 1..env.max_enemies flies and pooters spawned away from the player. The episode ends when
// they are all dead (cleared), the player dies, the player starts walking out through a door
// (left; the state carries no floor to walk into), or after env.max_steps steps. One thread
// per env runs env.frameskip logic frames per step.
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
#include "isaac.h"

#define OBS_SIZE IS_OBS_SIZE
#define NUM_ATNS 2
#define ACT_SIZES {9, 5}
// One warp per block: the envs' state (IsGame) bounds their count far below the GPU's warp
// slots, so the step is latency-bound and the warps are best spread over every SM
#define ISAAC_BLOCK 32

struct Log {
    float perf;             // rooms cleared per episode
    float score;            // enemies killed
    float episode_return;
    float episode_length;
    float damage_taken;     // half hearts
    float deaths;
    float timeouts;
    float left;             // walked out through a door (the room opened with enemies alive)
    float n;
};

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "damage_taken", log->damage_taken);
    dict_set(out, "deaths", log->deaths);
    dict_set(out, "timeouts", log->timeouts);
    dict_set(out, "left", log->left);
    dict_set(out, "n", log->n);
}

typedef struct IsaacConfig {
    int frameskip;
    int max_steps;
    int max_enemies;
    float reward_damage;    // per point of enemy HP removed
    float reward_kill;
    float reward_clear;
    float reward_hurt;      // per half heart lost (subtracted)
    float reward_death;     // subtracted
} IsaacConfig;

__constant__ IsaacConfig d_icfg;

// Per-env state. Log first (the trainer reduces it); trainer-facing fields as in the
// CPU Env contract.
typedef struct Env {
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    int steps;
    int kills;
    float ret;
    float hurt;
    uint32_t rng;           // the env's own choices (reset layout), not the game's MT
    float hp[IS_MAX_ENT];   // enemy HP by slot before the frame (reward bookkeeping)
    uint32_t id[IS_MAX_ENT];    // InitSeed + 1 of the live enemy in the slot, 0 none
    IsGame g;
} Env;

__device__ static uint32_t isaac_rand(Env* env) {
    uint32_t x = env->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    env->rng = x ? x : 0x9e3779b9u;
    return env->rng;
}

__device__ static int isaac_health(const IsPlayer* p) {
    return p->hearts + p->soul_hearts + p->eternal_hearts;
}

__device__ static void isaac_snapshot(Env* env) {
    const IsGame* g = &env->g;
    for (int s = 0; s < IS_MAX_ENT; s++) {
        const IsEnt* e = &g->ent[s];
        int live = is_obs_live_enemy(e);
        env->id[s] = live ? e->init_seed + 1 : 0;
        env->hp[s] = live ? e->hp : 0.0f;
    }
}

// Damage dealt and kills since the snapshot, over the enemies it saw
__device__ static float isaac_hits(Env* env, int* kills) {
    const IsGame* g = &env->g;
    float dmg = 0.0f;
    for (int s = 0; s < IS_MAX_ENT; s++) {
        if (!env->id[s]) {
            continue;
        }
        const IsEnt* e = &g->ent[s];
        int same = e->exists && e->init_seed + 1 == env->id[s];
        if (same && is_obs_live_enemy(e)) {
            dmg += env->hp[s] - (e->hp > 0 ? e->hp : 0.0f);
        } else {
            dmg += env->hp[s];
            (*kills)++;
        }
    }
    return dmg;
}

__device__ static int isaac_enemies(const IsGame* g) {
    int n = 0;
    for (int k = 1; k < g->n_order; k++) {
        n += is_obs_live_enemy(&g->ent[g->order[k]]);
    }
    return n;
}

// A new arena from the base state: a fresh MT, the room shut as isaac_play.py's ARENA_LUA
// shuts it, then the enemies (Fly 13, Attack Fly 18, Pooter 14 of both variants) on free
// cells at least 120 units away, spawned before the first frame as isaac_play.py spawns them
__device__ static void isaac_reset(Env* env, const IsGame* base) {
    IsGame* g = &env->g;
    *g = *base;
    is_mt_seed(&g->mt, isaac_rand(env));
    is_room_set_clear(g, 0);
    for (int s = 0; s < 8; s++) {
        // Room:GetDoor(s) is the door pointer of slot s (Room+0xe30)
        if (g->room.door_cell[s] >= 0) {
            is_door_close(g, g->room.door_cell[s], 1);
        }
    }
    int n = 1 + (int)(isaac_rand(env) % (uint32_t)d_icfg.max_enemies);
    V2 at = g->ent[0].pos;
    for (int k = 0; k < n; k++) {
        V2 p;
        do {
            int x = 1 + (int)(isaac_rand(env) % (uint32_t)(g->room.w - 2));
            int y = 1 + (int)(isaac_rand(env) % (uint32_t)(g->room.h - 2));
            p = is_grid_pos(&g->room, x + y * g->room.w);
        } while (is_grid_collision(&g->room, is_grid_index(&g->room, p)) != IS_GC_NONE
            || v2_dist(p, at) < 120.0f);
        uint32_t r = isaac_rand(env) % 4;
        int type = r == 0 ? 13 : r == 1 ? 18 : 14;
        int variant = r == 3 ? 1 : 0;
        is_spawn(g, type, variant, 0, p, v2(0, 0), -1, is_mt_u32(&g->mt));
    }
    env->steps = 0;
    env->kills = 0;
    env->ret = 0.0f;
    env->hurt = 0.0f;
}

// Movement: none, left, right, up, down, up-left, up-right, down-left, down-right;
// shooting: none, left, right, up, down
__device__ static uint32_t isaac_held(const float* a) {
    const uint32_t move[9] = {0, IS_BTN_LEFT, IS_BTN_RIGHT, IS_BTN_UP, IS_BTN_DOWN,
        IS_BTN_UP | IS_BTN_LEFT, IS_BTN_UP | IS_BTN_RIGHT, IS_BTN_DOWN | IS_BTN_LEFT,
        IS_BTN_DOWN | IS_BTN_RIGHT};
    const uint32_t shoot[5] = {0, IS_BTN_SHOOTLEFT, IS_BTN_SHOOTRIGHT, IS_BTN_SHOOTUP,
        IS_BTN_SHOOTDOWN};
    return move[(int)a[0]] | shoot[(int)a[1]];
}

__global__ void isaac_reset_kernel(Env* envs, const IsGame* base, obs_t* obs, float* rewards,
        float* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    Env* env = &envs[i];
    isaac_reset(env, base);
    rewards[i] = 0.0f;
    terminals[i] = 0.0f;
    is_observe(&env->g, obs + (long)i * OBS_SIZE);
}

__global__ void isaac_step_kernel(Env* envs, const IsGame* base, const float* actions,
        obs_t* obs, float* rewards, float* terminals, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    Env* env = &envs[i];
    IsGame* g = &env->g;
    const IsaacConfig* c = &d_icfg;
    uint32_t held = isaac_held(actions + (long)i * NUM_ATNS);
    float reward = 0.0f;
    int done = 0, cleared = 0, left = 0;
    for (int f = 0; f < c->frameskip && !done; f++) {
        isaac_snapshot(env);
        int health = isaac_health(&g->player);
        is_game_update(g, held);
        int kills = 0;
        reward += c->reward_damage * isaac_hits(env, &kills);
        reward += c->reward_kill * kills;
        env->kills += kills;
        int lost = health - isaac_health(&g->player);
        if (lost > 0) {
            reward -= c->reward_hurt * lost;
            env->hurt += lost;
        }
        if (g->player_dead) {
            reward -= c->reward_death;
            done = 1;
        } else if (isaac_enemies(g) == 0) {
            reward += c->reward_clear;
            cleared = 1;
            done = 1;
        } else if (g->trans_state != 0) {
            // Room::check_player_enter_door started the walk (isaac_play.py's "left")
            left = 1;
            done = 1;
        }
    }
    env->steps++;
    env->ret += reward;
    int timeout = !done && env->steps >= c->max_steps;
    if (done || timeout) {
        Log* l = &env->log;
        l->perf += cleared;
        l->score += env->kills;
        l->episode_return += env->ret;
        l->episode_length += env->steps;
        l->damage_taken += env->hurt;
        l->deaths += g->player_dead;
        l->timeouts += timeout;
        l->left += left;
        l->n += 1.0f;
        isaac_reset(env, base);
    }
    rewards[i] = reward;
    terminals[i] = (float)(done || timeout);
    is_observe(g, obs + (long)i * OBS_SIZE);
}

static struct {
    Env* envs;
    IsGame* base;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
    IsaacConfig cfg;
    int rendering;
} g_isaac;

static const char* isaac_str(Dict* kwargs, const char* key, const char* def) {
    DictItem* item = dict_find(kwargs, key);
    return item && item->str && item->str[0] && strcmp(item->str, "None") != 0 ? item->str : def;
}

// The base state: record state_index of a test_isaac_parity "states" file (build.sh writes
// it from the arena trace; the dump sets the trace up as the parity driver does, with the
// player's stat blocks and the run's item pools)
static void isaac_load_base(IsGame* out, const char* path, int index) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "isaac: cannot open %s (build.sh writes it)\n", path);
        exit(1);
    }
    uint32_t hdr[3];
    assert(fread(hdr, 4, 3, f) == 3 && hdr[0] == 0x54535349 && hdr[1] == sizeof(IsGame));
    assert(index >= 0 && (uint32_t)index < hdr[2]);
    fseek(f, 12 + (long)index * (4 + sizeof(IsGame)) + 4, SEEK_SET);
    assert(fread(out, sizeof(IsGame), 1, f) == 1);
    fclose(f);
}

Env* puf_vec_create(int n, Dict* kwargs, obs_t* observations, float* actions, float* rewards,
        float* terminals) {
    IsaacConfig* c = &g_isaac.cfg;
    c->frameskip = dict_get(kwargs, "frameskip");
    c->max_steps = dict_get(kwargs, "max_steps");
    c->max_enemies = dict_get(kwargs, "max_enemies");
    c->reward_damage = dict_get(kwargs, "reward_damage");
    c->reward_kill = dict_get(kwargs, "reward_kill");
    c->reward_clear = dict_get(kwargs, "reward_clear");
    c->reward_hurt = dict_get(kwargs, "reward_hurt");
    c->reward_death = dict_get(kwargs, "reward_death");
    assert(c->frameskip >= 1 && c->max_steps >= 1 && c->max_enemies >= 1);
    cudaMemcpyToSymbol(d_icfg, c, sizeof(IsaacConfig));

    is_init_units();
    cudaMemcpyToSymbol(is_units_d, is_units_h, sizeof(is_units_h));
    // the large routines are real calls on the device (IS_NOINLINE), so a frame chain is a
    // few KB (the device test runs the same is_game_update at this limit)
    cudaDeviceSetLimit(cudaLimitStackSize, 8192);

    static IsGame base;
    isaac_load_base(&base, isaac_str(kwargs, "state_file", "build/isaac/arena_states.bin"),
        (int)dict_get(kwargs, "state_index"));
    cudaMalloc((void**)&g_isaac.base, sizeof(IsGame));
    cudaMemcpy(g_isaac.base, &base, sizeof(IsGame), cudaMemcpyHostToDevice);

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

void puf_reset(Env* env) {
    int n = g_isaac.n;
    isaac_reset_kernel<<<(n + ISAAC_BLOCK - 1) / ISAAC_BLOCK, ISAAC_BLOCK, 0, g_isaac.stream>>>(
        g_isaac.envs, g_isaac.base, g_isaac.observations, g_isaac.rewards, g_isaac.terminals, n);
}

void puf_step(Env* env) {
    int n = g_isaac.n;
    isaac_step_kernel<<<(n + ISAAC_BLOCK - 1) / ISAAC_BLOCK, ISAAC_BLOCK, 0, g_isaac.stream>>>(
        g_isaac.envs, g_isaac.base, g_isaac.actions, g_isaac.observations, g_isaac.rewards,
        g_isaac.terminals, n);
}

void puf_close(Env* env) {
    if (g_isaac.rendering) {
        CloseWindow();
        g_isaac.rendering = 0;
    }
    cudaFree(g_isaac.envs);
    cudaFree(g_isaac.base);
    g_isaac.envs = NULL;
    g_isaac.base = NULL;
}

// Env 0 from the top: grid cells, then entities as circles of their collision radius
void puf_render(Env* env) {
    if (!g_isaac.envs) {
        return;
    }
    if (g_isaac.stream) {
        cudaStreamSynchronize(g_isaac.stream);
    }
    static Env h;
    cudaMemcpy(&h, g_isaac.envs, sizeof(Env), cudaMemcpyDeviceToHost);
    const IsGame* g = &h.g;
    const IsRoom* r = &g->room;
    float s = 1.5f;
    if (!g_isaac.rendering) {
        InitWindow((int)(40 * IS_OBS_W * s), (int)(40 * IS_OBS_H * s), "PufferLib Isaac (GPU)");
        SetTargetFPS(30 / g_isaac.cfg.frameskip > 0 ? 30 / g_isaac.cfg.frameskip : 1);
        g_isaac.rendering = 1;
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    BeginDrawing();
    ClearBackground((Color){24, 18, 14, 255});
    for (int i = 0; i < r->w * r->h; i++) {
        int c = is_grid_collision(r, i), t = r->grid[i].type;
        V2 p = is_grid_pos(r, i);
        Color col = t == IS_GRID_DOOR ? (Color){140, 100, 40, 255}
            : c == IS_GC_WALL ? (Color){60, 50, 45, 255}
            : c == IS_GC_PIT ? (Color){5, 5, 5, 255}
            : c != IS_GC_NONE ? (Color){120, 110, 100, 255}
            : (Color){70, 55, 45, 255};
        DrawRectangle((int)((p.x - 20) * s), (int)((p.y - 100) * s), (int)(40 * s),
            (int)(40 * s), col);
    }
    for (int k = 0; k < g->n_order; k++) {
        const IsEnt* e = &g->ent[g->order[k]];
        Color col = e->type == 1 ? (Color){240, 200, 180, 255}
            : e->type == 2 ? (Color){90, 160, 255, 255}
            : e->type == 9 ? (Color){255, 60, 60, 255}
            : (Color){200, 40, 120, 255};
        DrawCircle((int)((e->pos.x - 20) * s), (int)((e->pos.y - 100) * s),
            (e->size > 2 ? e->size : 2) * s, col);
    }
    DrawText(TextFormat("hearts %d  kills %d  step %d", g->player.hearts, h.kills, h.steps),
        10, 10, 20, RAYWHITE);
    EndDrawing();
    puf_web_vsync();
}

#endif
