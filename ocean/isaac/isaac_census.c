// The fault census of a checkpoint (ocean/isaac/PORTING.md): the env's own episodes (floor
// mode, fresh floors, frameskip 2, config/isaac.ini's rewards) played by the CPU PufferNet,
// every failed isaac.h assert ending the episode as in the trainer. One line per episode:
//   EP <death|timeout|fault|other> line <isaac.h line, 0 unless a fault> stage <stage>
//       type <stage type> room <room type> steps <episode steps> bosses <floors beaten>
//       item <collectible the faulting step added> trinket <trinket> pocket <pocket id>
//       card <1 card or rune, 0 pill colour>     (-1: the step added none)
// ocean/isaac/isaac_census.py sums them by floor, line and item.
//
// clang -O2 -ffp-contract=off -Iocean/isaac -Ibuild/isaac -Isrc ocean/isaac/isaac_census.c \
//     -lm -o build/isaac/isaac_census
// build/isaac/isaac_census CHECKPOINT build/isaac/floor_states.bin EPISODES SEED > out.txt
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef float obs_t;
typedef struct Dict Dict;
typedef struct Env Env;
typedef struct Log Log;
typedef struct Agent {
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    unsigned char* action_mask;
    int policy;
} Agent;
typedef struct DictItem {
    const char* str;
} DictItem;
typedef struct Color {
    unsigned char r, g, b, a;
} Color;

// the trainer's kwargs and the renderer, which the census never uses
static float dict_get(Dict* d, const char* k) {
    return 0.0f;
}

static void dict_set(Dict* d, const char* k, float v) {
}

static DictItem* dict_find(Dict* d, const char* k) {
    return NULL;
}

static void puf_web_vsync(void) {
}

#define InitWindow(...) ((void)0)
#define SetTargetFPS(...) ((void)0)
#define BeginDrawing(...) ((void)0)
#define EndDrawing(...) ((void)0)
#define ClearBackground(...) ((void)0)
#define DrawRectangle(...) ((void)0)
#define DrawCircle(...) ((void)0)
#define DrawText(...) ((void)0)
#define IsKeyDown(...) 0

// isaac.h's asserts end the step as the trainer's CPU env ends it (isaac_cpu.h)
#define IS_OBS_T float
#define IS_OBS_SET(p, v) (*(p) = (v))
static jmp_buf* census_jmp;
static int census_line;

static void census_assert(int ok, int line) {
    if (ok) {
        return;
    }
    census_line = line;
    if (census_jmp == NULL) {
        fprintf(stderr, "isaac.h:%d: assertion failed outside a step\n", line);
        abort();
    }
    longjmp(*census_jmp, 1);
}
#undef assert
#define assert(c) census_assert((c) ? 1 : 0, __LINE__)
#define IS_OWN_ASSERT
#include "isaac.h"
#undef assert
#include <assert.h>
#include "isaac_env.h"
#include "puffercpu.c"

static Env env;
static IsGame* bases;
static int16_t held[IS_MAX_COLLECTIBLE];

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: isaac_census CHECKPOINT STATES EPISODES SEED\n");
        return 1;
    }
    int act_sizes[3] = {IS_ACT_MOVE, IS_ACT_SHOOT, IS_ACT_USE};
    PufferNet* net = make_puffernet(load_weights(argv[1]), 1, IS_OBS_SIZE, 256, 2, act_sizes,
        3);
    is_init_units();
    int episodes = atoi(argv[3]), seed = atoi(argv[4]);
    srand((unsigned)seed);
    FILE* f = fopen(argv[2], "rb");
    uint32_t hdr[3];
    if (f == NULL || fread(hdr, 4, 3, f) != 3 || hdr[1] != sizeof(IsGame)) {
        fprintf(stderr, "%s: not this build's states file (build.sh writes it)\n", argv[2]);
        return 1;
    }
    int n_base = (int)hdr[2];
    bases = (IsGame*)malloc((size_t)n_base * sizeof(IsGame));
    for (int k = 0; k < n_base; k++) {
        fseek(f, 12 + k * (long)(4 + sizeof(IsGame)) + 4, SEEK_SET);
        if (fread(&bases[k], sizeof(IsGame), 1, f) != 1) {
            fprintf(stderr, "%s: truncated\n", argv[2]);
            return 1;
        }
    }
    fclose(f);
    IsaacConfig c = {.mode = 1, .frameskip = 2, .max_steps = 4500, .max_enemies = 6,
        .fresh_floors = 1, .reward_damage = 0.02f, .reward_kill = 0.1f, .reward_clear = 0.7f,
        .reward_room = 0.5f, .reward_treasure = 1.0f, .reward_boss = 1.0f,
        .reward_descent = 1.0f, .reward_item = 1.0f, .reward_coin = 0.4f, .reward_key = 0.8f,
        .reward_bomb = 0.5f, .reward_heart = 0.2f, .reward_pocket = 0.5f, .reward_hurt = 0.2f,
        .reward_death = 0.5f};
    static float obs[IS_OBS_SIZE];
    float act[3], reward = 0.0f, term = 1.0f;
    unsigned char mask[IS_ACT_N];
    env.rng = 0x2545f491u * ((uint32_t)seed + 1) + 1u;
    jmp_buf jb;
    for (int done = 0; done < episodes; done++) {
        // a reset can fault too (the trainer retries it on the next seed)
        while (setjmp(jb)) {
            printf("RESETFAULT line %d\n", census_line);
        }
        census_jmp = &jb;
        isaac_start(&env, &c, bases, n_base, obs, &reward, &term);
        census_jmp = NULL;
        term = 1.0f;
        float n0 = env.log.n, deaths0 = env.log.deaths, timeouts0 = env.log.timeouts;
        for (;;) {
            IsPlayer* p = &env.g.player;
            memcpy(held, p->n_collectible, sizeof(held));
            int trinkets[2] = {p->trinkets[0], p->trinkets[1]}, pocket = p->pocket_id[0];
            int stage = env.g.stage, stage_type = env.g.stage_type, room = env.g.room.type;
            int bosses = env.bosses, steps = env.steps;
            is_action_mask(&env.g, mask);
            forward_puffernet(net, obs, act, mask, &term);
            if (setjmp(jb)) {
                census_jmp = NULL;
                int item = -1;
                for (int k = 0; k < IS_MAX_COLLECTIBLE; k++) {
                    item = p->n_collectible[k] > held[k] ? k : item;
                }
                int trinket = p->trinkets[0] != trinkets[0] ? p->trinkets[0]
                    : p->trinkets[1] != trinkets[1] ? p->trinkets[1] : 0;
                int got = p->pocket_id[0] != pocket ? p->pocket_id[0] : 0;
                printf("EP fault line %d stage %d type %d room %d steps %d bosses %d item %d "
                    "trinket %d pocket %d card %d\n", census_line, stage, stage_type, room,
                    steps + 1, bosses, item, trinket > 0 ? trinket : -1, got > 0 ? got : -1,
                    p->pocket_card[0]);
                isaac_log(&env, env.bosses, 0, 0, 1);
                break;
            }
            census_jmp = &jb;
            isaac_step(&env, &c, bases, n_base, act, obs, &reward, &term);
            census_jmp = NULL;
            if (env.log.n != n0) {
                const char* end = env.log.deaths > deaths0 ? "death"
                    : env.log.timeouts > timeouts0 ? "timeout" : "other";
                printf("EP %s line 0 stage %d type %d room %d steps %d bosses %d item -1 "
                    "trinket -1 pocket -1 card 0\n", end, stage, stage_type, room, steps + 1,
                    env.bosses > bosses ? env.bosses : bosses);
                break;
            }
        }
    }
    return 0;
}
