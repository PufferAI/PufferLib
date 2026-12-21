// Mario Kart Wii (BlueShell): bit-exact Time Trial environment for PufferLib 5.0
// Wraps https://github.com/Infatoshi/blueshell (0-ULP verified across 32 courses).

#pragma once

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "raylib.h"
#include "rlgl.h"

typedef float obs_t;
#include "pufferenv.h"

#ifdef __cplusplus
extern "C" {
#endif
#include "mkw_types.h"
#ifdef MK_HD
#undef MK_HD
#define MK_HD
#endif
#include "mkw_sim.h"
#include "mkw_courses.h"
#include "mkw_pad.h"
#include "mkw_ego_obs.h"
#ifdef BLUESHELL_DISCOVER
#include "mkw_discover_obs.h"
#endif
#ifdef __cplusplus
}
#endif

#ifdef BLUESHELL_DISCOVER
#define OBS_SIZE MKW_DISCOVER_OBS_DIM
#define BS_BUTTONS 6
#define BS_TRICKS 5
#define ACT_SIZES {15, 15, 6, 5}
#else
#define OBS_SIZE MKW_EGO_OBS_DIM
#define BS_BUTTONS 5
#define BS_TRICKS 3
#define ACT_SIZES {15, 15, 5, 3}
#endif
#define NUM_ATNS 4

#define BS_NUM_COURSES 32
#define BS_INTRO_STEPS 172
#define BS_RACE_START 240
#define BS_TRAIL_LEN 360
#define BS_SCALE 0.01f
#define BS_WIN_W 1280
#define BS_WIN_H 720
#define BS_PI 3.14159265358979323846f

static const char* BS_COURSE_LABELS[BS_NUM_COURSES] = {
    "Mario Circuit", "Moo Moo Meadows", "Mushroom Gorge", "Grumble Volcano",
    "Toad's Factory", "Coconut Mall", "DK Summit", "Wario's Gold Mine",
    "Luigi Circuit", "Daisy Circuit", "Moonview Highway", "Maple Treeway",
    "Bowser's Castle", "Rainbow Road", "Dry Dry Ruins", "Koopa Cape",
    "GCN Peach Beach", "GCN Mario Circuit", "GCN Waluigi Stadium",
    "GCN DK Mountain", "DS Yoshi Falls", "DS Desert Hills",
    "DS Peach Gardens", "DS Delfino Square", "SNES Mario Circuit 3",
    "SNES Ghost Valley 2", "N64 Mario Raceway", "N64 Sherbet Land",
    "N64 Bowser's Castle", "N64 DK's Jungle Parkway",
    "GBA Bowser Castle 3", "GBA Shy Guy Beach"
};

typedef struct {
    int loaded;
    MkwCourse course;
    MkwEgoCourse ego;
    KclRayEgo* rays;
#ifdef BLUESHELL_DISCOVER
    MkwDiscoverTrack track;
#endif
    MkwParam param;
    int param_driver, param_vehicle, param_drift;
} BsCourseSlot;

static pthread_mutex_t g_bs_mu = PTHREAD_MUTEX_INITIALIZER;
static BsCourseSlot g_bs_courses[BS_NUM_COURSES];
static char g_bs_disc_dir[512] = "";

static const char* bs_opt_str(Dict* kwargs, const char* key) {
    DictItem* it = dict_find(kwargs, key);
    return (it && it->str && it->str[0]) ? it->str : NULL;
}

static const char* bs_resolve_disc_dir(Dict* kwargs) {
    const char* s = bs_opt_str(kwargs, "disc_dir");
    if (s) {
        return s;
    }
    const char* env_d = getenv("MKW_DISC_DIR");
    if (env_d && env_d[0]) {
        return env_d;
    }
    if (g_bs_disc_dir[0]) {
        return g_bs_disc_dir;
    }
    return "vendor/blueshell/out/data/files";
}

static BsCourseSlot* bs_get_course(const char* disc_dir, int course_id,
        int driver, int vehicle, int drift) {
    assert(course_id >= 0 && course_id < BS_NUM_COURSES);
    pthread_mutex_lock(&g_bs_mu);
    BsCourseSlot* slot = &g_bs_courses[course_id];
    if (!slot->loaded) {
        char szs[256];
        snprintf(szs, sizeof(szs), "Race/Course/%s.szs",
            MKW_COURSE_NAMES[course_id]);
        if (mkw_load_course(&slot->course, disc_dir, szs) != 0) {
            pthread_mutex_unlock(&g_bs_mu);
            fprintf(stderr,
                "mariokart: failed to load %s/%s\n"
                "Set MKW_DISC_DIR to your extracted RMCE01 DATA/files directory.\n"
                "See ocean/mariokart/README.md for setup instructions.\n",
                disc_dir, szs);
            exit(1);
        }
        if (mkw_load_param(&slot->param, disc_dir, driver, vehicle, drift) != 0) {
            pthread_mutex_unlock(&g_bs_mu);
            fprintf(stderr, "blueshell: failed to load Common.szs params from %s\n",
                disc_dir);
            exit(1);
        }
        slot->param_driver = driver;
        slot->param_vehicle = vehicle;
        slot->param_drift = drift;
#ifdef BLUESHELL_DISCOVER
        if (mkw_discover_init(&slot->track, &slot->course) != 0) {
            pthread_mutex_unlock(&g_bs_mu);
            fprintf(stderr, "blueshell: mkw_discover_init failed\n");
            exit(1);
        }
        slot->rays = slot->track.rays;
        slot->ego = slot->track.ego;
#else
        memset(&slot->ego, 0, sizeof(slot->ego));
        slot->ego.n = (int)(slot->course.num_ckpts < MKW_EGO_MAX_CKPT
            ? slot->course.num_ckpts : MKW_EGO_MAX_CKPT);
        for (int i = 0; i < slot->ego.n; i++) {
            slot->ego.lx[i] = slot->course.ckpts[i].lx;
            slot->ego.lz[i] = slot->course.ckpts[i].lz;
            slot->ego.rx[i] = slot->course.ckpts[i].rx;
            slot->ego.rz[i] = slot->course.ckpts[i].rz;
            slot->ego.next0[i] = slot->course.ckpts[i].n_next
                ? slot->course.ckpts[i].next[0] : (uint16_t)((i + 1) % slot->ego.n);
        }
        slot->rays = kclray_ego_open(&slot->course);
#endif
        snprintf(g_bs_disc_dir, sizeof(g_bs_disc_dir), "%s", disc_dir);
        slot->loaded = 1;
    }
    pthread_mutex_unlock(&g_bs_mu);
    return slot;
}

typedef struct {
    MkwPadIn* pads;
    int len;
    int cap;
    int driver, vehicle, drift;
} BsTape;

static int bs_load_pad(const char* path, BsTape* t) {
    memset(t, 0, sizeof(*t));
    t->driver = 22;
    t->vehicle = 23;
    t->drift = 0;
    FILE* f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') {
            char* p = line + 1;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
                if (!*p) break;
                if (strncmp(p, "driver=", 7) == 0) t->driver = atoi(p + 7);
                else if (strncmp(p, "vehicle=", 8) == 0) t->vehicle = atoi(p + 8);
                else if (strncmp(p, "drift=", 6) == 0) t->drift = atoi(p + 6);
                while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
            }
            continue;
        }
        int fr = 0, sx = 0, sy = 0;
        unsigned btn = 0;
        if (sscanf(line, "%d %x %d %d", &fr, &btn, &sx, &sy) == 4) {
            if (t->len == t->cap) {
                t->cap = t->cap ? t->cap * 2 : 4096;
                t->pads = (MkwPadIn*)realloc(t->pads, (size_t)t->cap * sizeof(MkwPadIn));
            }
            MkwPadIn pad;
            memset(&pad, 0, sizeof(pad));
            pad.button = (uint16_t)btn;
            pad.stick_x = (int8_t)sx;
            pad.stick_y = (int8_t)sy;
            t->pads[t->len++] = pad;
        }
    }
    fclose(f);
    return 0;
}

static void bs_pad_to_factored(MkwPadIn p, int out[4]) {
    int bx = 7, by = 7, best = 1000000;
    for (int x = 0; x < 15; x++) {
        for (int y = 0; y < 15; y++) {
            int dx = (int)p.stick_x - (int)MKW_STICK_S8[x][y][0];
            int dy = (int)p.stick_y - (int)MKW_STICK_S8[x][y][1];
            int d = dx * dx + dy * dy;
            if (d < best) {
                best = d;
                bx = x;
                by = y;
            }
        }
    }
    uint16_t mb = p.button & 0x0160u;
    int ab = 0;
    if (mb == 0x0160u && BS_BUTTONS >= 6) ab = 5;
    else if (mb == 0x0140u) ab = 4;
    else if (mb == 0x0120u) ab = 3;
    else if (mb == 0x0020u) ab = 2;
    else if (mb == 0x0100u) ab = 1;
    uint16_t mt = p.button & 0x000Fu;
    int at = 0;
    if (mt & 0x0008u) at = 1;
    else if (mt & 0x0004u) at = 2;
    else if ((mt & 0x0001u) && BS_TRICKS >= 4) at = 3;
    else if ((mt & 0x0002u) && BS_TRICKS >= 5) at = 4;
    out[0] = bx;
    out[1] = by;
    out[2] = ab;
    out[3] = at;
}

static inline int bs_bit(const MkwKart* k, int b) {
    return mkw_bit_on(&k->st, b) != 0;
}

typedef struct {
    Vector3 pos;
    float speed;
    uint8_t mode; // 0=cruise, 1=wheelie/drift, 2=shroom, 3=airborne
} BsTrailPt;

typedef struct {
    int width, height;
    Camera3D cam;
    Vector3 cam_pos_s, cam_tgt_s;
    float cam_fov;
    int cam_mode;
    int cam_script;
    int show_rays;
    int show_ghost;
    int show_hud;
    int slowmo;
    int paused;
    int frame_idx;
    int skip_banner_timer;
    int last_ckpt;
    int boost_ring_timer;
    Vector3 boost_ring_pos;

    int mesh_course_id;
    Model track_model;
    Model soft_model;
    int has_track_mesh;
    int has_soft_mesh;
    float min_x, max_x, min_y, max_y, min_z, max_z;

    BsTrailPt trail[BS_TRAIL_LEN];
    int trail_head, trail_count;
    BsTrailPt gtrail[BS_TRAIL_LEN];
    int gtrail_head, gtrail_count;

    RenderTexture2D rt;
    FILE* ff_pipe;
    int rec_frames;
    int max_rec_frames;
    int hold_after_finish;
    int rec_done;
} BsClient;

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

struct Env {
    BsClient* client;
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;

    char disc_dir[512];
    int course_cfg;
    int course_id;
    int driver;
    int vehicle;
    int drift;
    int max_steps;
    int target_laps;
    int max_shrooms;
    int start_frame;
    unsigned int rng;

    BsCourseSlot* slot;
    MkwKart kart;
    MkwKart ghost;
    int has_ghost;
    int ghost_lap2_frame;
    int kart_lap2_frame;
    int start_shrooms;
    int step_count;
    int prev_act[4];
    MkwPadIn last_pad;
    float episode_return;
    float best_completion;
    float speed_sum;
    float obs_cache[OBS_SIZE];

    BsTape replay_tape;
    BsTape ghost_tape;
    int has_replay;
    FILE* export_fp;
};

static unsigned int bs_xorshift(unsigned int* s) {
    unsigned int x = *s ? *s : 2463534242u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void bs_write_obs(Env* env) {
    float* dst = env->agents[0].observations;
    if (!dst) {
        dst = env->obs_cache;
    }
#ifdef BLUESHELL_DISCOVER
    mkwlo_discover_obs(&env->slot->track, &env->kart, env->step_count > 0,
        env->prev_act, BS_BUTTONS, BS_TRICKS, dst);
#else
    MkwRaw raw;
    mkw_export_raw(&env->kart, raw.w);
    mkw_ego_obs_write(raw.w, &env->slot->ego, env->slot->rays, 0,
        env->step_count > 0, env->prev_act, dst);
#endif
    if (dst != env->obs_cache) {
        memcpy(env->obs_cache, dst, sizeof(env->obs_cache));
    }
}

static void bs_advance_countdown_and_prefix(Env* env) {
    mkw_init_kart(&env->kart, &env->slot->course, &env->slot->param);
    MkwPadIn zero_pad;
    memset(&zero_pad, 0, sizeof(zero_pad));
    for (int i = 0; i < BS_INTRO_STEPS; i++) {
        mkw_step_kart(&env->kart, &env->slot->course, zero_pad);
    }
    if (env->has_ghost) {
        mkw_init_kart(&env->ghost, &env->slot->course, &env->slot->param);
        for (int i = 0; i < BS_INTRO_STEPS; i++) {
            mkw_step_kart(&env->ghost, &env->slot->course, zero_pad);
        }
    }
    int fast_fwd = env->start_frame > 0 ? env->start_frame : BS_RACE_START;
    if (!env->has_replay && env->start_frame <= 0) {
        // Perfect rocket start during countdown frames 0..239
        for (int f = 0; f < BS_RACE_START; f++) {
            MkwPadIn p = zero_pad;
            if (f >= 133) {
                p.button = 0x0100;
            }
            mkw_step_kart(&env->kart, &env->slot->course, p);
        }
        return;
    }
    for (int f = 0; f < fast_fwd; f++) {
        MkwPadIn p = (env->has_replay && f < env->replay_tape.len)
            ? env->replay_tape.pads[f] : zero_pad;
        mkw_step_kart(&env->kart, &env->slot->course, p);
        if (env->has_ghost) {
            MkwPadIn gp = (f < env->ghost_tape.len)
                ? env->ghost_tape.pads[f] : zero_pad;
            mkw_step_kart(&env->ghost, &env->slot->course, gp);
        }
    }
}

void puf_init(Env* env, Dict* kwargs) {
    memset(env, 0, sizeof(*env));
    env->num_agents = 1;
    snprintf(env->disc_dir, sizeof(env->disc_dir), "%s", bs_resolve_disc_dir(kwargs));

    env->course_cfg = dict_find(kwargs, "course") ? (int)dict_get(kwargs, "course") : 2;
    const char* env_c = getenv("MKW_COURSE");
    if (env_c && env_c[0]) {
        env->course_cfg = atoi(env_c);
    }
    env->driver = dict_find(kwargs, "driver") ? (int)dict_get(kwargs, "driver") : 22;
    env->vehicle = dict_find(kwargs, "vehicle") ? (int)dict_get(kwargs, "vehicle") : 23;
    env->drift = dict_find(kwargs, "drift") ? (int)dict_get(kwargs, "drift") : 0;
    env->max_steps = dict_find(kwargs, "max_steps") ? (int)dict_get(kwargs, "max_steps") : 3600;
    env->target_laps = dict_find(kwargs, "target_laps") ? (int)dict_get(kwargs, "target_laps") : 1;
    env->max_shrooms = dict_find(kwargs, "max_shrooms") ? (int)dict_get(kwargs, "max_shrooms") : -1;
    env->start_frame = dict_find(kwargs, "start_frame") ? (int)dict_get(kwargs, "start_frame") : 0;
    const char* env_sf = getenv("MKW_START_FRAME");
    if (env_sf && env_sf[0]) {
        env->start_frame = atoi(env_sf);
    }
    env->rng = 3719u ^ (unsigned int)(uintptr_t)env;

    const char* rpad = getenv("MKW_REPLAY_PAD");
    if (!rpad || !rpad[0]) {
        rpad = bs_opt_str(kwargs, "replay_pad");
    }
    if (rpad && rpad[0] && bs_load_pad(rpad, &env->replay_tape) == 0) {
        env->has_replay = 1;
        env->driver = env->replay_tape.driver;
        env->vehicle = env->replay_tape.vehicle;
        env->drift = env->replay_tape.drift;
    }
    const char* gpad = getenv("MKW_GHOST_PAD");
    if (!gpad || !gpad[0]) {
        gpad = bs_opt_str(kwargs, "ghost_pad");
    }
    if (gpad && gpad[0] && bs_load_pad(gpad, &env->ghost_tape) == 0) {
        env->has_ghost = 1;
    }
    const char* epad = getenv("MKW_EXPORT_PAD");
    if (epad && epad[0]) {
        env->export_fp = fopen(epad, "w");
        if (env->export_fp) {
            fprintf(env->export_fp, "# driver=%d vehicle=%d drift=%d\n",
                env->driver, env->vehicle, env->drift);
        }
    }
    env->course_id = (env->course_cfg >= 0 && env->course_cfg < BS_NUM_COURSES)
        ? env->course_cfg : (int)(bs_xorshift(&env->rng) % BS_NUM_COURSES);
    env->slot = bs_get_course(env->disc_dir, env->course_id,
        env->driver, env->vehicle, env->drift);
}

void puf_reset(Env* env) {
    if (env->course_cfg < 0) {
        env->course_id = (int)(bs_xorshift(&env->rng) % BS_NUM_COURSES);
        env->slot = bs_get_course(env->disc_dir, env->course_id,
            env->driver, env->vehicle, env->drift);
    }
    bs_advance_countdown_and_prefix(env);
    env->start_shrooms = env->kart.race.item_count;
    env->step_count = 0;
    env->episode_return = 0.0f;
    env->best_completion = env->kart.race.race_completion;
    env->speed_sum = 0.0f;
    env->kart_lap2_frame = -1;
    env->ghost_lap2_frame = -1;
    memset(env->prev_act, 0, sizeof(env->prev_act));
    memset(&env->last_pad, 0, sizeof(env->last_pad));
    if (env->client) {
        env->client->trail_head = 0;
        env->client->trail_count = 0;
        env->client->gtrail_head = 0;
        env->client->gtrail_count = 0;
        env->client->last_ckpt = env->kart.race.checkpoint_id;
        env->client->skip_banner_timer = 0;
        env->client->boost_ring_timer = 0;
        env->client->hold_after_finish = 0;
    }
    if (env->agents[0].terminals) {
        env->agents[0].terminals[0] = 0.0f;
    }
    bs_write_obs(env);
}

static MkwPadIn bs_human_pad(void) {
    int ax = 7, ay = 7, ab = 1, at = 0;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) ax = 0;
    else if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) ax = 14;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP)) ay = 14;
    else if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN)) ay = 0;
    int hop = IsKeyDown(KEY_K) || IsKeyDown(KEY_RIGHT_SHIFT);
    int item = IsKeyDown(KEY_J) || IsKeyDown(KEY_E);
    if (hop && item && BS_BUTTONS >= 6) ab = 5;
    else if (item) ab = 4;
    else if (hop) ab = 3;
    else if (IsKeyDown(KEY_SPACE)) ab = 1;
    if (IsKeyDown(KEY_I)) at = 1;
    return mkw_factored_pad(ax, ay, ab, at);
}

static void bs_render_impl(Env* env);

void puf_step(Env* env) {
    if (env->client && env->client->paused) {
        return;
    }
    if (env->client && env->client->rec_done) {
        return;
    }
    if (env->client && env->client->hold_after_finish > 0) {
        // Keep advancing ghost while winner holds finish pose in showcase video
        if (env->has_ghost) {
            int gf = (int)env->ghost.race.race_timer;
            MkwPadIn gp;
            memset(&gp, 0, sizeof(gp));
            gp.button = 0x0100;
            if (gf < env->ghost_tape.len) {
                gp = env->ghost_tape.pads[gf];
            }
            mkw_step_kart(&env->ghost, &env->slot->course, gp);
            if (env->ghost_lap2_frame < 0 && env->ghost.race.current_lap >= 2) {
                env->ghost_lap2_frame = (int)env->ghost.race.race_timer;
            }
        }
        env->client->hold_after_finish--;
        if (env->client->ff_pipe) {
            bs_render_impl(env);
        }
        if (env->client->hold_after_finish == 0 && env->client->ff_pipe) {
            env->client->rec_done = 1;
        }
        return;
    }

    int act[4] = {7, 7, 1, 0};
    MkwPadIn pad;
    int cur_f = (int)env->kart.race.race_timer;
    if (env->client && IsWindowReady() && IsKeyDown(KEY_LEFT_SHIFT)) {
        pad = bs_human_pad();
        bs_pad_to_factored(pad, act);
    } else if (env->has_replay) {
        if (cur_f < env->replay_tape.len) {
            pad = env->replay_tape.pads[cur_f];
        } else {
            memset(&pad, 0, sizeof(pad));
            pad.button = 0x0100;
        }
        bs_pad_to_factored(pad, act);
    } else {
        if (env->agents[0].actions) {
            act[0] = (int)env->agents[0].actions[0];
            act[1] = (int)env->agents[0].actions[1];
            act[2] = (int)env->agents[0].actions[2];
            act[3] = (int)env->agents[0].actions[3];
        }
        pad = mkw_factored_pad(act[0], act[1], act[2], act[3]);
    }
    if (env->max_shrooms >= 0 &&
            (env->start_shrooms - (int)env->kart.race.item_count) >= env->max_shrooms) {
        pad.button &= (uint16_t)~0x0040u;
    }
    memcpy(env->prev_act, act, sizeof(act));
    env->last_pad = pad;

    if (env->export_fp) {
        fprintf(env->export_fp, "%d %04x %d %d\n", cur_f, pad.button,
            (int)pad.stick_x, (int)pad.stick_y);
    }

    float prev_comp = env->kart.race.race_completion;
    int prev_resp = bs_bit(&env->kart, MK_ST_IN_RESPAWN);
    int prev_mush = env->kart.move.boost_mush_timer;
    mkw_step_kart(&env->kart, &env->slot->course, pad);
    env->step_count++;

    if (env->kart_lap2_frame < 0 && env->kart.race.current_lap >= 2) {
        env->kart_lap2_frame = (int)env->kart.race.race_timer;
    }
    if (env->client && env->kart.move.boost_mush_timer > prev_mush + 20) {
        env->client->boost_ring_timer = 35;
        env->client->boost_ring_pos = (Vector3){
            env->kart.dyn.pos.x * BS_SCALE,
            env->kart.dyn.pos.y * BS_SCALE,
            env->kart.dyn.pos.z * BS_SCALE
        };
    }

    if (env->has_ghost) {
        int gf = (int)env->ghost.race.race_timer;
        MkwPadIn gp;
        memset(&gp, 0, sizeof(gp));
        gp.button = 0x0100;
        if (gf < env->ghost_tape.len) {
            gp = env->ghost_tape.pads[gf];
        }
        mkw_step_kart(&env->ghost, &env->slot->course, gp);
        if (env->ghost_lap2_frame < 0 && env->ghost.race.current_lap >= 2) {
            env->ghost_lap2_frame = (int)env->ghost.race.race_timer;
        }
    }

    float d = env->kart.race.race_completion - prev_comp;
    if (d < -0.05f) d = -0.05f;
    if (d > 0.35f) d = 0.35f;
    float reward = 28.0f * d - 0.005f;
    if (env->kart.race.race_completion > env->best_completion) {
        env->best_completion = env->kart.race.race_completion;
    }

    int resp = !prev_resp && bs_bit(&env->kart, MK_ST_IN_RESPAWN);
    int won = (env->kart.race.current_lap >= 1 + env->target_laps) ||
        (env->kart.race.stage >= 4);
    int done = won || env->step_count >= env->max_steps ||
        (!env->has_replay && resp);

    if (won) {
        reward += 4.0f + 0.012f * (float)(env->max_steps - env->step_count);
    } else if (resp) {
        reward -= 2.5f;
    } else if (done) {
        reward -= 1.5f;
    }

    env->speed_sum += fabsf(env->kart.move.speed);
    env->episode_return += reward;
    if (env->agents[0].rewards) {
        env->agents[0].rewards[0] = reward;
    }
    if (env->agents[0].terminals) {
        env->agents[0].terminals[0] = done ? 1.0f : 0.0f;
    }

    if (done) {
        env->log.perf += won ? 1.0f : fmaxf(0.0f, env->best_completion - 1.0f);
        env->log.score += env->best_completion - 1.0f;
        env->log.episode_return += env->episode_return;
        env->log.episode_length += (float)env->step_count;
        env->log.completion += env->best_completion;
        env->log.finish_rate += won ? 1.0f : 0.0f;
        env->log.avg_speed += env->speed_sum / (float)(env->step_count > 0 ? env->step_count : 1);
        if (won) {
            env->log.lap_time_s += ((float)env->kart.race.race_timer - BS_RACE_START) / 59.94f;
        }
        env->log.n += 1.0f;
        if (env->has_replay && env->client && env->client->ff_pipe) {
            // In video showcase mode, hold finish frame so crimson ghost finishes too
            env->client->hold_after_finish = 145;
            bs_render_impl(env);
        } else {
            puf_reset(env);
        }
        return;
    }
    bs_write_obs(env);
    if (env->client && env->client->ff_pipe) {
        bs_render_impl(env);
    }
}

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

// ---- Creative 3D Raylib Cyber-Telemetry Renderer ----

static inline Vector3 bs_v3(MkwVec3 v) {
    return (Vector3){v.x * BS_SCALE, v.y * BS_SCALE, v.z * BS_SCALE};
}

static inline Vector3 bs_vadd(Vector3 a, Vector3 b) {
    return (Vector3){a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vector3 bs_vsub(Vector3 a, Vector3 b) {
    return (Vector3){a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vector3 bs_vscale(Vector3 a, float s) {
    return (Vector3){a.x * s, a.y * s, a.z * s};
}

static inline Vector3 bs_vlerp(Vector3 a, Vector3 b, float t) {
    return (Vector3){
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t
    };
}

static inline Vector3 bs_qrot(MkwQuat q, Vector3 v) {
    MkwVec3 mv = {v.x, v.y, v.z};
    MkwVec3 r = mkw_q_rotate(q, mv);
    return (Vector3){r.x, r.y, r.z};
}

static inline int bs_kcl_skip(uint16_t flags) {
    uint32_t low = (uint32_t)(flags & 0x1Fu);
    if (flags & 0x8000u) return 1;
    if (low == 0x09u || low == 0x0Eu || low == 0x11u || low == 0x12u ||
        low == 0x18u || low == 0x19u || low == 0x1Au || low == 0x1Cu) {
        return 1;
    }
    return 0;
}

static Color bs_shade_tri(uint16_t attr, MkwVec3 fn, float y, int is_obj,
        uint16_t obj_id) {
    uint32_t t = (uint32_t)(attr & 0x1Fu);
    float r = 74.0f, g = 96.0f, b = 138.0f;
    if (is_obj) {
        if (obj_id == 0x142u || obj_id == 0x1f5u) {
            r = 255.0f; g = 68.0f; b = 96.0f; // Red bouncy mushroom!
        } else if (obj_id == 0x1f6u) {
            r = 72.0f; g = 245.0f; b = 148.0f; // Green mushroom!
        } else {
            r = 235.0f; g = 185.0f; b = 82.0f;
        }
    } else if (t == 0x06u || t == 0x07u) {
        r = 0.0f; g = 238.0f; b = 255.0f; // Boost pad cyan
    } else if (t == 0x08u || (attr & 0x2000u)) {
        r = 255.0f; g = 188.0f; b = 45.0f; // Trick ramp gold
    } else if (t == 0x02u || t == 0x03u || t == 0x04u) {
        r = 42.0f; g = 158.0f; b = 112.0f; // Offroad emerald grass
    } else if (t == 0x0Cu || t == 0x0Du || t == 0x0Fu || t == 0x1Eu ||
            t == 0x0Au || t == 0x10u || fn.y < 0.25f) {
        r = 48.0f; g = 42.0f; b = 78.0f; // Basalt canyon wall
    } else if (t == 0x13u || t == 0x15u || t == 0x16u || t == 0x17u) {
        r = 128.0f; g = 116.0f; b = 158.0f; // Special road / bridge
    } else {
        r = 92.0f; g = 112.0f; b = 154.0f; // Primary road
    }
    // Crisp directional sun + hemisphere lighting
    float lx = 0.42f, ly = 0.82f, lz = -0.39f;
    float ndl = fn.x * lx + fn.y * ly + fn.z * lz;
    if (ndl < 0.0f) ndl = 0.0f;
    float hemi = 0.5f + 0.5f * fn.y;
    float shade = 0.36f + 0.52f * ndl + 0.24f * hemi;
    float h_boost = 0.92f + 0.08f * sinf(y * 0.0005f);
    shade *= h_boost;
    int rr = (int)(r * shade);
    int gg = (int)(g * shade);
    int bb = (int)(b * shade);
    if (rr > 255) rr = 255;
    if (gg > 255) gg = 255;
    if (bb > 255) bb = 255;
    return (Color){(unsigned char)rr, (unsigned char)gg, (unsigned char)bb, 255};
}

static void bs_build_track_meshes(BsClient* c, const MkwCourse* course) {
    if (c->has_track_mesh) {
        UnloadModel(c->track_model);
        c->has_track_mesh = 0;
    }
    if (c->has_soft_mesh) {
        UnloadModel(c->soft_model);
        c->has_soft_mesh = 0;
    }
    size_t cap = course->kcl.num_prisms;
    for (uint32_t j = 0; j < course->num_gobjs; j++) {
        int idx = course->gobjs[j].obj_kcl_idx;
        if (idx >= 0 && (course->gobjs[j].presence_flag & 1)) {
            cap += course->obj_kcls[idx].num_prisms;
        }
    }
    float* sv = (float*)malloc(cap * 9 * sizeof(float));
    unsigned char* sc = (unsigned char*)malloc(cap * 12);
    float* fv = (float*)malloc(cap * 9 * sizeof(float));
    unsigned char* fc = (unsigned char*)malloc(cap * 12);
    int sn = 0, fn_cnt = 0;
    c->min_x = 1e30f; c->max_x = -1e30f;
    c->min_y = 1e30f; c->max_y = -1e30f;
    c->min_z = 1e30f; c->max_z = -1e30f;

    for (int j = -1; j < (int)course->num_gobjs; j++) {
        const MkwGobj* g = j < 0 ? NULL : &course->gobjs[j];
        if (g && (g->obj_kcl_idx < 0 || !(g->presence_flag & 1))) {
            continue;
        }
        const MkwKcl* k = g ? &course->obj_kcls[g->obj_kcl_idx] : &course->kcl;
        for (uint32_t i = 1; i <= k->num_prisms; i++) {
            const MkwKclPrismFast* t = &k->prisms_fast[i];
            int soft = (t->attribute & 0x8000u) != 0;
            if (!soft && !g && bs_kcl_skip(t->attribute)) {
                continue;
            }
            MkwKclPrismFast placed;
            if (g) {
                placed = *t;
                float scy = g->scale.y ? g->scale.y : 1.0f;
                placed.vtx = mkw_v3_add(g->pos,
                    mkw_q_rotate(g->obj_q, mkw_v3_scale(t->vtx, scy)));
                placed.len *= scy;
                placed.fnrm = mkw_q_rotate(g->obj_q, t->fnrm);
                placed.enrm1 = mkw_q_rotate(g->obj_q, t->enrm1);
                placed.enrm2 = mkw_q_rotate(g->obj_q, t->enrm2);
                placed.enrm3 = mkw_q_rotate(g->obj_q, t->enrm3);
                t = &placed;
            }
            MkwVec3 v1 = t->vtx, fn = t->fnrm;
            MkwVec3 ca = mkw_v3_cross(fn, t->enrm1);
            MkwVec3 cb = mkw_v3_cross(t->enrm2, fn);
            float da = mkw_v3_dot(ca, t->enrm3);
            float db = mkw_v3_dot(cb, t->enrm3);
            if (fabsf(da) < 1e-6f || fabsf(db) < 1e-6f) {
                continue;
            }
            MkwVec3 v3 = mkw_v3_add(v1, mkw_v3_scale(ca, t->len / da));
            MkwVec3 v2 = mkw_v3_add(v1, mkw_v3_scale(cb, t->len / db));
            Vector3 p1 = bs_v3(v1), p2 = bs_v3(v2), p3 = bs_v3(v3);

            // Track bounds from solid road/floor geometry
            if (!soft && fn.y > 0.3f) {
                if (p1.x < c->min_x) c->min_x = p1.x;
                if (p1.x > c->max_x) c->max_x = p1.x;
                if (p1.y < c->min_y) c->min_y = p1.y;
                if (p1.y > c->max_y) c->max_y = p1.y;
                if (p1.z < c->min_z) c->min_z = p1.z;
                if (p1.z > c->max_z) c->max_z = p1.z;
            }

            if (soft) {
                int o = fn_cnt * 9, co = fn_cnt * 12;
                fv[o+0]=p1.x; fv[o+1]=p1.y; fv[o+2]=p1.z;
                fv[o+3]=p2.x; fv[o+4]=p2.y; fv[o+5]=p2.z;
                fv[o+6]=p3.x; fv[o+7]=p3.y; fv[o+8]=p3.z;
                for (int k2 = 0; k2 < 3; k2++) {
                    fc[co+k2*4+0] = 255; fc[co+k2*4+1] = 88;
                    fc[co+k2*4+2] = 210; fc[co+k2*4+3] = 86;
                }
                fn_cnt++;
            } else {
                Color col = bs_shade_tri(t->attribute, fn, v1.y, g != NULL,
                    g ? g->id : 0);
                int o = sn * 9, co = sn * 12;
                sv[o+0]=p1.x; sv[o+1]=p1.y; sv[o+2]=p1.z;
                sv[o+3]=p2.x; sv[o+4]=p2.y; sv[o+5]=p2.z;
                sv[o+6]=p3.x; sv[o+7]=p3.y; sv[o+8]=p3.z;
                for (int k2 = 0; k2 < 3; k2++) {
                    sc[co+k2*4+0] = col.r; sc[co+k2*4+1] = col.g;
                    sc[co+k2*4+2] = col.b; sc[co+k2*4+3] = 255;
                }
                sn++;
            }
        }
    }

    if (sn > 0) {
        Mesh m;
        memset(&m, 0, sizeof(m));
        m.vertexCount = sn * 3;
        m.triangleCount = sn;
        m.vertices = (float*)MemAlloc((unsigned int)(sn * 9 * sizeof(float)));
        m.colors = (unsigned char*)MemAlloc((unsigned int)(sn * 12));
        memcpy(m.vertices, sv, (size_t)sn * 9 * sizeof(float));
        memcpy(m.colors, sc, (size_t)sn * 12);
        UploadMesh(&m, false);
        c->track_model = LoadModelFromMesh(m);
        c->has_track_mesh = 1;
    }
    if (fn_cnt > 0) {
        Mesh sm;
        memset(&sm, 0, sizeof(sm));
        sm.vertexCount = fn_cnt * 3;
        sm.triangleCount = fn_cnt;
        sm.vertices = (float*)MemAlloc((unsigned int)(fn_cnt * 9 * sizeof(float)));
        sm.colors = (unsigned char*)MemAlloc((unsigned int)(fn_cnt * 12));
        memcpy(sm.vertices, fv, (size_t)fn_cnt * 9 * sizeof(float));
        memcpy(sm.colors, fc, (size_t)fn_cnt * 12);
        UploadMesh(&sm, false);
        c->soft_model = LoadModelFromMesh(sm);
        c->has_soft_mesh = 1;
    }
    free(sv); free(sc); free(fv); free(fc);
}

static void bs_draw_bike(const MkwKart* k, Color body_col, Color accent_col,
        int is_ghost) {
    Vector3 p = bs_v3(k->dyn.pos);
    MkwQuat q = k->dyn.main_rot;
    Vector3 right = bs_qrot(q, (Vector3){1, 0, 0});
    Vector3 up = bs_qrot(q, (Vector3){0, 1, 0});
    Vector3 fwd = bs_qrot(q, (Vector3){0, 0, 1});

    Vector3 base = bs_vadd(p, bs_vscale(up, 0.55f));
    Vector3 nose = bs_vadd(base, bs_vscale(fwd, 1.35f));
    Vector3 tail = bs_vsub(base, bs_vscale(fwd, 1.15f));
    Vector3 seat = bs_vadd(bs_vsub(base, bs_vscale(fwd, 0.15f)), bs_vscale(up, 0.65f));
    Vector3 head = bs_vadd(seat, bs_vscale(up, 0.62f));

    // Wheels
    Vector3 fwheel = bs_vadd(p, bs_vadd(bs_vscale(fwd, 0.95f), bs_vscale(up, 0.42f)));
    Vector3 rwheel = bs_vadd(p, bs_vadd(bs_vscale(fwd, -0.85f), bs_vscale(up, 0.44f)));
    Color wcol = is_ghost ? (Color){180, 60, 80, 130} : (Color){26, 28, 38, 255};
    DrawSphere(fwheel, 0.40f, wcol);
    DrawSphere(rwheel, 0.44f, wcol);

    // Main bike frame + nose cone
    DrawCylinderEx(tail, nose, 0.36f, 0.22f, 10, body_col);
    DrawCylinderEx(bs_vadd(tail, bs_vscale(up, 0.22f)),
        bs_vadd(nose, bs_vscale(up, 0.12f)), 0.18f, 0.10f, 8, accent_col);

    // Handlebars
    Vector3 hctr = bs_vadd(base, bs_vadd(bs_vscale(fwd, 0.55f), bs_vscale(up, 0.58f)));
    DrawCylinderEx(bs_vsub(hctr, bs_vscale(right, 0.58f)),
        bs_vadd(hctr, bs_vscale(right, 0.58f)), 0.06f, 0.06f, 6, accent_col);

    // Driver torso + helmet
    Color dcol = is_ghost ? (Color){255, 110, 110, 150} : (Color){230, 236, 250, 255};
    DrawCylinderEx(base, seat, 0.26f, 0.32f, 8, body_col);
    DrawSphere(head, 0.34f, dcol);
    // Visor / bandana accent
    DrawSphere(bs_vadd(head, bs_vscale(fwd, 0.20f)), 0.20f, accent_col);

    // Dynamic twin exhaust boost flames!
    float flame_len = 0.45f;
    Color fcol = (Color){80, 200, 255, is_ghost ? 90 : 180};
    if (k->move.boost_mush_timer > 0) {
        flame_len = 2.6f + 0.5f * sinf((float)k->race.race_timer * 0.9f);
        fcol = (Color){255, 220, 60, is_ghost ? 140 : 240};
    } else if (k->move.smt_charge > 0) {
        flame_len = 1.6f;
        fcol = (Color){255, 120, 30, is_ghost ? 120 : 220};
    } else if (k->move.mt_charge > 0) {
        flame_len = 1.2f;
        fcol = (Color){60, 195, 255, is_ghost ? 120 : 220};
    }
    for (int side = -1; side <= 1; side += 2) {
        Vector3 ex = bs_vadd(tail, bs_vadd(bs_vscale(right, 0.24f * side), bs_vscale(up, 0.16f)));
        Vector3 tip = bs_vsub(ex, bs_vscale(fwd, flame_len));
        DrawCylinderEx(ex, tip, 0.16f, 0.01f, 8, fcol);
    }
}

static void bs_push_trail(BsTrailPt* buf, int* head, int* cnt, const MkwKart* k) {
    BsTrailPt pt;
    pt.pos = bs_v3(k->dyn.pos);
    pt.pos.y += 0.22f;
    pt.speed = k->move.speed;
    if (k->st.airtime > 8) pt.mode = 3;
    else if (k->move.boost_mush_timer > 0) pt.mode = 2;
    else if (k->move.wheelie_frames > 0 || k->move.drift_state > 0) pt.mode = 1;
    else pt.mode = 0;
    buf[*head] = pt;
    *head = (*head + 1) % BS_TRAIL_LEN;
    if (*cnt < BS_TRAIL_LEN) (*cnt)++;
}

static void bs_draw_trail(const BsTrailPt* buf, int head, int cnt, int is_ghost) {
    if (cnt < 2) {
        return;
    }
    int start = (head - cnt + BS_TRAIL_LEN) % BS_TRAIL_LEN;
    rlDisableBackfaceCulling();
    for (int i = 1; i < cnt; i++) {
        const BsTrailPt* a = &buf[(start + i - 1) % BS_TRAIL_LEN];
        const BsTrailPt* b = &buf[(start + i) % BS_TRAIL_LEN];
        Vector3 d = bs_vsub(b->pos, a->pos);
        float len2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (len2 < 1e-4f || len2 > 64.0f) {
            continue;
        }
        float frac = (float)i / (float)cnt;
        unsigned char alpha = (unsigned char)((is_ghost ? 155.0f : 225.0f) * frac);
        Color col;
        if (is_ghost) {
            col = (Color){255, 72, 92, alpha};
        } else if (b->mode == 3) {
            col = (Color){68, 255, 146, alpha}; // Neon green airborne chasm jump!
        } else if (b->mode == 2) {
            col = (Color){255, 212, 48, alpha}; // Blazing gold mushroom boost!
        } else if (b->mode == 1) {
            col = (Color){176, 108, 255, alpha}; // Violet wheelie/drift
        } else {
            col = (Color){40, 215, 255, alpha}; // Cyan cruise
        }
        float inv = 1.0f / sqrtf(d.x * d.x + d.z * d.z + 1e-5f);
        float w = (is_ghost ? 0.24f : (b->mode == 3 ? 0.50f : 0.36f)) * (0.35f + 0.65f * frac);
        Vector3 side = {-d.z * inv * w, 0.0f, d.x * inv * w};
        Vector3 aL = bs_vsub(a->pos, side), aR = bs_vadd(a->pos, side);
        Vector3 bL = bs_vsub(b->pos, side), bR = bs_vadd(b->pos, side);
        DrawTriangle3D(aL, aR, bR, col);
        DrawTriangle3D(aL, bR, bL, col);
        // Vertical chasm drop-lines on airborne jump arc!
        if (!is_ghost && b->mode == 3 && (i % 6 == 0)) {
            Vector3 drop = {b->pos.x, b->pos.y - 6.0f, b->pos.z};
            DrawLine3D(b->pos, drop, (Color){68, 255, 146, (unsigned char)(alpha / 2)});
        }
    }
}

static void bs_draw_ego_rays_3d(const Env* env) {
    static const float h_deg[16] = {
        -180, -135, -90, -60, -40, -25, -14, -6, 0, 6, 14, 25, 40, 60, 90, 135
    };
    static const float d_deg[8] = {-60, -30, -12, 0, 12, 30, 60, 180};
    static const Color cls_col[6] = {
        {70, 185, 255, 170},  // 0 road
        {70, 235, 145, 190},  // 1 offroad
        {0, 255, 255, 230},   // 2 boost
        {255, 78, 95, 195},   // 3 wall
        {255, 200, 48, 220},  // 4 trick / bouncy mushroom
        {255, 92, 230, 235}   // 5 soft wall
    };
    const MkwKart* k = &env->kart;
    Vector3 origin = bs_v3(k->dyn.pos);
    Vector3 right = bs_qrot(k->dyn.main_rot, (Vector3){1, 0, 0});
    Vector3 up = bs_qrot(k->dyn.main_rot, (Vector3){0, 1, 0});
    Vector3 fwd = bs_qrot(k->dyn.main_rot, (Vector3){0, 0, 1});
    int stride = (OBS_SIZE >= 312) ? 7 : 6;
    int ncls = stride - 1;
    for (int r = 0; r < 24; r++) {
        float dn = env->obs_cache[r * stride];
        if (dn <= 0.001f || dn > 0.995f) {
            continue;
        }
        int best_c = 0;
        float best_v = -1.0f;
        for (int c = 0; c < ncls; c++) {
            float v = env->obs_cache[r * stride + 1 + c];
            if (v > best_v) {
                best_v = v;
                best_c = c;
            }
        }
        float dist = dn * 6000.0f * BS_SCALE;
        if (dist > 34.0f) dist = 34.0f;
        Vector3 ro = bs_vadd(origin, bs_vscale(up, (r < 16) ? 0.55f : 1.0f));
        Vector3 dir;
        if (r < 16) {
            float a = h_deg[r] * BS_PI / 180.0f;
            dir = bs_vadd(bs_vscale(right, sinf(a)), bs_vscale(fwd, cosf(a)));
        } else {
            float a = d_deg[r - 16] * BS_PI / 180.0f;
            float pitch = -28.0f * BS_PI / 180.0f;
            float cp = cosf(pitch);
            dir = bs_vadd(bs_vadd(bs_vscale(right, cp * sinf(a)),
                bs_vscale(up, sinf(pitch))), bs_vscale(fwd, cp * cosf(a)));
        }
        Vector3 hit = bs_vadd(ro, bs_vscale(dir, dist));
        Color col = cls_col[best_c < 6 ? best_c : 0];
        DrawLine3D(ro, hit, col);
        DrawSphere(hit, (best_c == 5 || best_c == 4) ? 0.24f : 0.14f, col);
    }
}

static void bs_draw_checkpoints_and_hazards(const Env* env) {
    const MkwCourse* co = &env->slot->course;
    float base_y = env->kart.dyn.pos.y * BS_SCALE;
    for (uint32_t i = 0; i < co->num_ckpts; i++) {
        const MkwCkpt* cp = &co->ckpts[i];
        int is_lap = (cp->type == 0);
        int is_cur = ((int)i == (int)env->kart.race.checkpoint_id);
        if (!is_lap && !is_cur && (i % 3 != 0)) {
            continue;
        }
        Vector3 L = {cp->lx * BS_SCALE, base_y - 1.5f, cp->lz * BS_SCALE};
        Vector3 R = {cp->rx * BS_SCALE, base_y - 1.5f, cp->rz * BS_SCALE};
        float h = is_lap ? 9.0f : 4.2f;
        Color col = is_lap ? (Color){68, 255, 150, 235}
            : (is_cur ? (Color){0, 240, 255, 190} : (Color){120, 140, 200, 65});
        Vector3 LT = {L.x, L.y + h, L.z};
        Vector3 RT = {R.x, R.y + h, R.z};
        DrawCylinderEx(L, LT, is_lap ? 0.35f : 0.14f, is_lap ? 0.35f : 0.14f, 8, col);
        DrawCylinderEx(R, RT, is_lap ? 0.35f : 0.14f, is_lap ? 0.35f : 0.14f, 8, col);
        if (is_lap || is_cur) {
            DrawCylinderEx(LT, RT, is_lap ? 0.40f : 0.12f, is_lap ? 0.40f : 0.12f, 8, col);
            DrawLine3D(L, R, col);
        }
    }
#ifdef BLUESHELL_DISCOVER
    // Live moving patrol hazards (Goombas, cars, boulders)
    for (int i = 0; i < (int)env->kart.race.num_patrol; i++) {
        const MkwPatrol* pt = &env->kart.race.patrol[i];
        if (pt->inactive) {
            continue;
        }
        Vector3 hp = bs_v3(pt->pos);
        DrawSphere(bs_vadd(hp, (Vector3){0, 0.75f, 0}), 0.85f, (Color){196, 112, 62, 255});
        DrawCylinderEx(hp, bs_vadd(hp, (Vector3){0, 0.55f, 0}), 0.48f, 0.55f, 8,
            (Color){236, 208, 168, 255});
        DrawCircle3D(bs_vadd(hp, (Vector3){0, 0.08f, 0}), 1.9f,
            (Vector3){1, 0, 0}, 90.0f, (Color){255, 70, 90, 200});
    }
    for (int i = 0; i < (int)env->kart.race.num_hazards; i++) {
        const MkwHazard* hz = &env->kart.race.hazards[i];
        if (!hz->active) {
            continue;
        }
        Vector3 hp = bs_v3(hz->pos);
        DrawSphere(hp, 1.35f, (Color){255, 110, 48, 235});
        DrawCircle3D(hp, 2.2f, (Vector3){1, 0, 0}, 90.0f, (Color){255, 90, 60, 180});
    }
#endif
}

static void bs_draw_controller_widget(int x, int y, MkwPadIn pad) {
    DrawRectangleRounded((Rectangle){(float)x, (float)y, 240, 146}, 0.12f, 8,
        (Color){12, 16, 28, 205});
    DrawRectangleRoundedLines((Rectangle){(float)x, (float)y, 240, 146}, 0.12f, 8,
        (Color){70, 110, 175, 160});
    DrawText("GC PAD (0-ULP)", x + 12, y + 8, 12, (Color){150, 190, 240, 230});

    // Octagonal analog stick gate
    int cx = x + 64, cy = y + 84;
    float R = 42.0f;
    for (int i = 0; i < 8; i++) {
        float a0 = i * BS_PI / 4.0f;
        float a1 = (i + 1) * BS_PI / 4.0f;
        DrawLineEx(
            (Vector2){cx + cosf(a0) * R, cy + sinf(a0) * R},
            (Vector2){cx + cosf(a1) * R, cy + sinf(a1) * R},
            2.0f, (Color){100, 140, 200, 200});
    }
    DrawLine(cx - 38, cy, cx + 38, cy, (Color){60, 80, 120, 120});
    DrawLine(cx, cy - 38, cx, cy + 38, (Color){60, 80, 120, 120});
    float sx = (float)pad.stick_x / 127.0f;
    float sy = (float)pad.stick_y / 127.0f;
    Vector2 tip = {cx + sx * 36.0f, cy - sy * 36.0f};
    DrawLineEx((Vector2){(float)cx, (float)cy}, tip, 3.0f, (Color){68, 255, 160, 230});
    DrawCircleV(tip, 6.5f, (Color){68, 255, 160, 255});

    // Buttons A, R, L
    int on_a = (pad.button & 0x0100u) != 0;
    int on_r = (pad.button & 0x0020u) != 0;
    int on_l = (pad.button & 0x0040u) != 0;
    DrawCircle(x + 152, y + 66, 17, on_a ? (Color){68, 245, 140, 255} : (Color){34, 48, 62, 220});
    DrawText("A", x + 147, y + 58, 16, on_a ? BLACK : LIGHTGRAY);
    DrawRectangleRounded((Rectangle){(float)(x + 184), (float)(y + 42), 42, 22}, 0.3f, 6,
        on_r ? (Color){70, 190, 255, 255} : (Color){34, 48, 62, 220});
    DrawText("R", x + 199, y + 46, 14, on_r ? BLACK : LIGHTGRAY);
    DrawRectangleRounded((Rectangle){(float)(x + 184), (float)(y + 70), 42, 22}, 0.3f, 6,
        on_l ? (Color){255, 212, 50, 255} : (Color){34, 48, 62, 220});
    DrawText("L", x + 199, y + 74, 14, on_l ? BLACK : LIGHTGRAY);

    // 5-way D-pad trick indicator
    int dx = x + 178, dy = y + 114;
    int tu = (pad.button & 0x0008u) != 0, td = (pad.button & 0x0004u) != 0;
    int tl = (pad.button & 0x0001u) != 0, tr = (pad.button & 0x0002u) != 0;
    DrawRectangle(dx - 6, dy - 18, 12, 12, tu ? GOLD : (Color){38, 46, 62, 220});
    DrawRectangle(dx - 6, dy + 6, 12, 12, td ? GOLD : (Color){38, 46, 62, 220});
    DrawRectangle(dx - 18, dy - 6, 12, 12, tl ? GOLD : (Color){38, 46, 62, 220});
    DrawRectangle(dx + 6, dy - 6, 12, 12, tr ? GOLD : (Color){38, 46, 62, 220});
    DrawRectangle(dx - 6, dy - 6, 12, 12, (Color){52, 62, 82, 220});
    DrawText("TRICK", x + 126, y + 109, 11, (Color){160, 175, 205, 210});
}

static void bs_draw_radar_widget(int x, int y, const Env* env) {
    static const float h_deg[16] = {
        -180, -135, -90, -60, -40, -25, -14, -6, 0, 6, 14, 25, 40, 60, 90, 135
    };
    static const Color cls_col[6] = {
        {70, 185, 255, 230}, {70, 235, 145, 230}, {0, 255, 255, 255},
        {255, 78, 95, 230}, {255, 200, 48, 255}, {255, 92, 230, 255}
    };
    DrawRectangleRounded((Rectangle){(float)x, (float)y, 172, 192}, 0.12f, 8,
        (Color){12, 16, 28, 205});
    DrawRectangleRoundedLines((Rectangle){(float)x, (float)y, 172, 192}, 0.12f, 8,
        (Color){70, 110, 175, 160});
    DrawText("EGO 24-RAY LIDAR", x + 18, y + 8, 12, (Color){150, 190, 240, 230});
    int cx = x + 86, cy = y + 96;
    DrawCircleLines(cx, cy, 62, (Color){55, 75, 115, 150});
    DrawCircleLines(cx, cy, 32, (Color){55, 75, 115, 110});
    int stride = (OBS_SIZE >= 312) ? 7 : 6;
    int ncls = stride - 1;
    for (int r = 0; r < 16; r++) {
        float dn = env->obs_cache[r * stride];
        int bc = 0;
        float bv = -1.0f;
        for (int c = 0; c < ncls; c++) {
            if (env->obs_cache[r * stride + 1 + c] > bv) {
                bv = env->obs_cache[r * stride + 1 + c];
                bc = c;
            }
        }
        float rad = h_deg[r] * BS_PI / 180.0f;
        float rr = 8.0f + fminf(1.0f, dn) * 54.0f;
        Vector2 pt = {cx + sinf(rad) * rr, cy - cosf(rad) * rr};
        Color col = cls_col[bc < 6 ? bc : 0];
        DrawLineEx((Vector2){(float)cx, (float)cy}, pt, 1.8f, col);
        DrawCircleV(pt, 3.0f, col);
    }
    DrawCircle(cx, cy, 4.0f, WHITE);
    DrawText("RD", x + 10, y + 172, 10, cls_col[0]);
    DrawText("OFF", x + 32, y + 172, 10, cls_col[1]);
    DrawText("BST", x + 60, y + 172, 10, cls_col[2]);
    DrawText("WL", x + 88, y + 172, 10, cls_col[3]);
    DrawText("TRK", x + 110, y + 172, 10, cls_col[4]);
    DrawText("SW", x + 142, y + 172, 10, cls_col[5]);
}

static void bs_draw_minimap(int x, int y, int w, int h, const Env* env,
        const BsClient* c) {
    DrawRectangleRounded((Rectangle){(float)x, (float)y, (float)w, (float)h},
        0.10f, 8, (Color){12, 16, 28, 205});
    DrawRectangleRoundedLines((Rectangle){(float)x, (float)y, (float)w, (float)h},
        0.10f, 8, (Color){70, 110, 175, 160});
    const MkwCourse* co = &env->slot->course;
    float span_x = fmaxf(10.0f, c->max_x - c->min_x);
    float span_z = fmaxf(10.0f, c->max_z - c->min_z);
    float sc = fminf((w - 24.0f) / span_x, (h - 28.0f) / span_z);
    float ox = x + (w - span_x * sc) * 0.5f;
    float oy = y + 18 + (h - 24 - span_z * sc) * 0.5f;

    // Course checkpoint centerline
    for (uint32_t i = 0; i < co->num_ckpts; i++) {
        const MkwCkpt* a = &co->ckpts[i];
        float ax = ((a->lx + a->rx) * 0.5f * BS_SCALE - c->min_x) * sc + ox;
        float ay = ((a->lz + a->rz) * 0.5f * BS_SCALE - c->min_z) * sc + oy;
        for (int k = 0; k < a->n_next; k++) {
            const MkwCkpt* b = &co->ckpts[a->next[k]];
            float bx = ((b->lx + b->rx) * 0.5f * BS_SCALE - c->min_x) * sc + ox;
            float by = ((b->lz + b->rz) * 0.5f * BS_SCALE - c->min_z) * sc + oy;
            DrawLineEx((Vector2){ax, ay}, (Vector2){bx, by}, 3.0f,
                (Color){80, 102, 148, 175});
        }
    }
    // Ghost trail + dot
    if (env->has_ghost && c->show_ghost) {
        int s = (c->gtrail_head - c->gtrail_count + BS_TRAIL_LEN) % BS_TRAIL_LEN;
        for (int i = 1; i < c->gtrail_count; i++) {
            Vector3 p0 = c->gtrail[(s + i - 1) % BS_TRAIL_LEN].pos;
            Vector3 p1 = c->gtrail[(s + i) % BS_TRAIL_LEN].pos;
            DrawLineEx(
                (Vector2){(p0.x - c->min_x) * sc + ox, (p0.z - c->min_z) * sc + oy},
                (Vector2){(p1.x - c->min_x) * sc + ox, (p1.z - c->min_z) * sc + oy},
                2.0f, (Color){255, 76, 94, 180});
        }
        Vector3 gp = bs_v3(env->ghost.dyn.pos);
        DrawCircle((int)((gp.x - c->min_x) * sc + ox),
            (int)((gp.z - c->min_z) * sc + oy), 4.5f, (Color){255, 76, 94, 255});
    }
    // Main kart trail + dot
    int s = (c->trail_head - c->trail_count + BS_TRAIL_LEN) % BS_TRAIL_LEN;
    for (int i = 1; i < c->trail_count; i++) {
        Vector3 p0 = c->trail[(s + i - 1) % BS_TRAIL_LEN].pos;
        Vector3 p1 = c->trail[(s + i) % BS_TRAIL_LEN].pos;
        Color tc = (c->trail[(s + i) % BS_TRAIL_LEN].mode == 3)
            ? (Color){68, 255, 146, 235} : (Color){50, 215, 255, 220};
        DrawLineEx(
            (Vector2){(p0.x - c->min_x) * sc + ox, (p0.z - c->min_z) * sc + oy},
            (Vector2){(p1.x - c->min_x) * sc + ox, (p1.z - c->min_z) * sc + oy},
            2.5f, tc);
    }
    Vector3 kp = bs_v3(env->kart.dyn.pos);
    DrawCircle((int)((kp.x - c->min_x) * sc + ox),
        (int)((kp.z - c->min_z) * sc + oy), 5.5f, (Color){68, 255, 146, 255});
    DrawText("TRACK MAP", x + 10, y + 6, 11, (Color){150, 190, 240, 225});
}

static void bs_init_client(Env* env) {
    BsClient* c = (BsClient*)calloc(1, sizeof(BsClient));
    c->width = BS_WIN_W;
    c->height = BS_WIN_H;
    c->cam_mode = 1;
    c->show_rays = 1;
    c->show_ghost = 1;
    c->show_hud = 1;
    c->cam_fov = 62.0f;
    c->mesh_course_id = -1;
    const char* cs = getenv("MKW_CAM_SCRIPT");
    c->cam_script = (cs && atoi(cs) > 0) ? 1 : 0;

    const char* rec = getenv("PUF_RECORD");
    int recording = (rec && rec[0]);
    SetTraceLogLevel(LOG_WARNING);
    if (!recording) {
        SetConfigFlags(FLAG_MSAA_4X_HINT);
    }
    InitWindow(c->width, c->height, "PufferLib 5.0 | Mario Kart Wii");
    SetTargetFPS(recording ? 0 : 60);

    c->cam.up = (Vector3){0, 1, 0};
    c->cam.fovy = 62.0f;
    c->cam.projection = CAMERA_PERSPECTIVE;

    const char* mrf = getenv("MKW_REC_FRAMES");
    c->max_rec_frames = (mrf && atoi(mrf) > 0) ? atoi(mrf) : 0;
    if (recording) {
        c->rt = LoadRenderTexture(c->width, c->height);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
            "ffmpeg -y -loglevel warning -f rawvideo -pix_fmt rgba -s %dx%d "
            "-r 60 -i - -vf vflip -an -c:v libx264 -profile:v main -level 4.0 -crf 17 -bf 0 -pix_fmt yuv420p -movflags +faststart '%s'",
            c->width, c->height, rec);
        c->ff_pipe = popen(cmd, "w");
        fprintf(stderr, "[mariokart] recording to %s (pipe=%d)\n", rec, c->ff_pipe != NULL);
    }
    env->client = c;
}

static void bs_fmt_clock(int timer_f, char* out, size_t n) {
    int rf = timer_f - BS_RACE_START;
    if (rf < 0) rf = 0;
    int ms = (int)lround((double)rf * 1001.0 / 60.0);
    int mins = ms / 60000;
    int secs = (ms / 1000) % 60;
    int rem = ms % 1000;
    snprintf(out, n, "%02d:%02d.%03d", mins, secs, rem);
}

static void bs_render_impl(Env* env) {
    if (!env->client) {
        bs_init_client(env);
    }
    BsClient* c = env->client;
    if (!IsWindowReady()) {
        return;
    }
    if (c->rec_done) {
        if (c->ff_pipe) {
            pclose(c->ff_pipe);
            c->ff_pipe = NULL;
            UnloadRenderTexture(c->rt);
        }
        CloseWindow();
        return;
    }
    if (c->mesh_course_id != env->course_id) {
        bs_build_track_meshes(c, &env->slot->course);
        c->mesh_course_id = env->course_id;
        Vector3 kp = bs_v3(env->kart.dyn.pos);
        Vector3 fwd = bs_qrot(env->kart.dyn.main_rot, (Vector3){0, 0, 1});
        c->cam_pos_s = bs_vadd(bs_vsub(kp, bs_vscale(fwd, 9.5f)), (Vector3){0, 4.5f, 0});
        c->cam_tgt_s = bs_vadd(kp, bs_vscale(fwd, 5.0f));
    }

    // Interactive hotkeys
    if (IsKeyPressed(KEY_ONE)) c->cam_mode = 1;
    if (IsKeyPressed(KEY_TWO)) c->cam_mode = 2;
    if (IsKeyPressed(KEY_THREE)) c->cam_mode = 3;
    if (IsKeyPressed(KEY_FOUR)) c->cam_mode = 4;
    if (IsKeyPressed(KEY_R)) c->show_rays = !c->show_rays;
    if (IsKeyPressed(KEY_G)) c->show_ghost = !c->show_ghost;
    if (IsKeyPressed(KEY_H)) c->show_hud = !c->show_hud;
    if (IsKeyPressed(KEY_P)) c->paused = !c->paused;

    if (!c->paused && c->hold_after_finish <= 0) {
        bs_push_trail(c->trail, &c->trail_head, &c->trail_count, &env->kart);
    }
    if (env->has_ghost && !c->paused) {
        bs_push_trail(c->gtrail, &c->gtrail_head, &c->gtrail_count, &env->ghost);
    }
    int cur_ckpt = (int)env->kart.race.checkpoint_id;
    if (c->last_ckpt > 0 && cur_ckpt > c->last_ckpt + 2) {
        c->skip_banner_timer = 75;
    }
    c->last_ckpt = cur_ckpt;
    if (c->skip_banner_timer > 0) c->skip_banner_timer--;
    if (c->boost_ring_timer > 0) c->boost_ring_timer--;

    Vector3 kp = bs_v3(env->kart.dyn.pos);
    Vector3 fwd = bs_qrot(env->kart.dyn.main_rot, (Vector3){0, 0, 1});
    Vector3 right = bs_qrot(env->kart.dyn.main_rot, (Vector3){1, 0, 0});
    int rf = (int)env->kart.race.race_timer;

    // Select camera target & position
    int mode = c->cam_mode;
    if (c->cam_script && env->course_id == 2) {
        if (rf >= 2135 && rf <= 2248) mode = 3;
        else if (rf > 2248) mode = 2;
        else mode = 1;
    }

    Vector3 want_pos, want_tgt;
    float want_fov = (env->kart.move.boost_mush_timer > 0) ? 75.0f : 62.0f;
    if (mode == 2) {
        // Low hero wheel-level cam
        want_pos = bs_vadd(bs_vsub(kp, bs_vscale(fwd, 6.8f)), (Vector3){0, 2.7f, 0});
        want_tgt = bs_vadd(kp, bs_vadd(bs_vscale(fwd, 7.5f), (Vector3){0, 0.9f, 0}));
    } else if (mode == 3) {
        // Cinematic wide chasm broadcast cam framing BOTH NN bike and ghost!
        Vector3 mid = kp;
        if (env->has_ghost) {
            mid = bs_vlerp(kp, bs_v3(env->ghost.dyn.pos), 0.30f);
        }
        want_pos = bs_vadd(mid, bs_vadd(bs_vscale(right, -15.5f),
            bs_vadd(bs_vscale(fwd, -11.5f), (Vector3){0, 11.5f, 0})));
        want_tgt = bs_vadd(mid, bs_vscale(fwd, 4.0f));
        want_fov = 66.0f;
    } else if (mode == 4) {
        want_pos = bs_vadd(kp, (Vector3){0, 48.0f, 12.0f});
        want_tgt = kp;
        want_fov = 58.0f;
    } else {
        // Dynamic chase cam
        want_pos = bs_vadd(bs_vsub(kp, bs_vscale(fwd, 9.6f)), (Vector3){0, 4.4f, 0});
        want_tgt = bs_vadd(kp, bs_vadd(bs_vscale(fwd, 6.0f), (Vector3){0, 1.0f, 0}));
    }
    float sm = (mode == 3) ? 0.08f : 0.16f;
    c->cam_pos_s = bs_vlerp(c->cam_pos_s, want_pos, sm);
    c->cam_tgt_s = bs_vlerp(c->cam_tgt_s, want_tgt, sm);
    c->cam_fov += (want_fov - c->cam_fov) * 0.12f;
    c->cam.position = c->cam_pos_s;
    c->cam.target = c->cam_tgt_s;
    c->cam.fovy = c->cam_fov;

    if (c->ff_pipe) {
        BeginTextureMode(c->rt);
    } else {
        BeginDrawing();
    }

    // Cyber-twilight gradient sky
    ClearBackground((Color){11, 14, 28, 255});
    DrawRectangleGradientV(0, 0, c->width, c->height,
        (Color){10, 15, 34, 255}, (Color){24, 18, 46, 255});

    BeginMode3D(c->cam);
    rlDisableBackfaceCulling();

    // Abyss synthwave reference grid below the gorge
    float gy = c->min_y - 26.0f;
    float gx0 = floorf(kp.x / 10.0f) * 10.0f;
    float gz0 = floorf(kp.z / 10.0f) * 10.0f;
    for (int i = -14; i <= 14; i++) {
        float off = i * 10.0f;
        DrawLine3D((Vector3){gx0 + off, gy, gz0 - 140.0f},
            (Vector3){gx0 + off, gy, gz0 + 140.0f}, (Color){44, 52, 98, 70});
        DrawLine3D((Vector3){gx0 - 140.0f, gy, gz0 + off},
            (Vector3){gx0 + 140.0f, gy, gz0 + off}, (Color){44, 52, 98, 70});
    }

    // Full 3D MKWii KCL + Object KCL course mesh!
    if (c->has_track_mesh) {
        DrawModel(c->track_model, (Vector3){0, 0, 0}, 1.0f, WHITE);
    }
    if (c->has_soft_mesh) {
        DrawModel(c->soft_model, (Vector3){0, 0, 0}, 1.0f, WHITE);
    }

    bs_draw_checkpoints_and_hazards(env);
    if (env->has_ghost && c->show_ghost) {
        bs_draw_trail(c->gtrail, c->gtrail_head, c->gtrail_count, 1);
        bs_draw_bike(&env->ghost, (Color){235, 58, 78, 165},
            (Color){255, 160, 110, 190}, 1);
    }
    bs_draw_trail(c->trail, c->trail_head, c->trail_count, 0);
    if (c->show_rays) {
        bs_draw_ego_rays_3d(env);
    }
    bs_draw_bike(&env->kart, (Color){38, 130, 255, 255},
        (Color){68, 255, 152, 255}, 0);

    // Mushroom boost shockwave ring
    if (c->boost_ring_timer > 0) {
        float prog = 1.0f - (float)c->boost_ring_timer / 35.0f;
        DrawCircle3D(bs_vadd(c->boost_ring_pos, (Vector3){0, 0.5f, 0}),
            1.2f + prog * 7.5f, (Vector3){1, 0, 0}, 90.0f,
            (Color){255, 220, 60, (unsigned char)(230 * (1.0f - prog))});
    }
    EndMode3D();

    // Floating 3D-to-2D world callout for the rival ghost (only when in front of cam & separated)
    if (env->has_ghost && c->show_ghost && c->show_hud) {
        Vector3 gp = bs_vadd(bs_v3(env->ghost.dyn.pos), (Vector3){0, 2.4f, 0});
        Vector3 sep = bs_vsub(gp, kp);
        float sep2 = sep.x * sep.x + sep.y * sep.y + sep.z * sep.z;
        Vector3 to_g = bs_vsub(gp, c->cam.position);
        Vector3 cdir = bs_vsub(c->cam.target, c->cam.position);
        float front = to_g.x * cdir.x + to_g.y * cdir.y + to_g.z * cdir.z;
        if (sep2 > 9.0f && front > 2.0f) {
            Vector2 sc = GetWorldToScreen(gp, c->cam);
            if (sc.x > 70 && sc.x < c->width - 140 && sc.y > 40 && sc.y < c->height - 60) {
                DrawRectangleRounded((Rectangle){sc.x - 62, sc.y - 16, 134, 24},
                    0.3f, 6, (Color){195, 32, 54, 215});
                DrawText("BEND GHOST", (int)sc.x - 46, (int)sc.y - 11, 14, WHITE);
            }
        }
    }

    if (c->show_hud) {
        // Top-left broadcast telemetry panel
        DrawRectangleRounded((Rectangle){16, 16, 336, 178}, 0.08f, 8,
            (Color){12, 16, 28, 212});
        DrawRectangleRoundedLines((Rectangle){16, 16, 336, 178}, 0.08f, 8,
            (Color){70, 125, 210, 180});
        DrawText("PUFFER 5.0 // MARIO KART WII", 28, 24, 13, (Color){100, 215, 255, 240});
        DrawText(BS_COURSE_LABELS[env->course_id], 28, 40, 20, WHITE);

        char clk[32];
        int disp_f = (env->kart_lap2_frame > 0) ? env->kart_lap2_frame : rf;
        bs_fmt_clock(disp_f, clk, sizeof(clk));
        DrawText(clk, 28, 66, 34, (env->kart_lap2_frame > 0)
            ? (Color){68, 255, 146, 255} : WHITE);

        char lap_s[32];
        snprintf(lap_s, sizeof(lap_s), "LAP %d/3",
            env->kart.race.current_lap > 0 ? env->kart.race.current_lap : 1);
        DrawText(lap_s, 232, 74, 20, (Color){185, 210, 250, 240});

        // Live split delta vs rival ghost
        if (env->has_ghost) {
            char delta_s[48];
            if (env->kart_lap2_frame > 0 && env->ghost_lap2_frame > 0) {
                float ds = (float)(env->kart_lap2_frame - env->ghost_lap2_frame) / 59.94f;
                snprintf(delta_s, sizeof(delta_s), "VS BEND: %+.3fs", ds);
            } else {
                float dc = env->kart.race.race_completion - env->ghost.race.race_completion;
                snprintf(delta_s, sizeof(delta_s), "LEAD: %+.1f%% LAP", dc * 100.0f);
            }
            DrawText(delta_s, 28, 104, 15, (Color){68, 255, 146, 255});
        }

        // Speed bar
        float spd = fabsf(env->kart.move.speed);
        float spf = fminf(1.0f, spd / 122.0f);
        DrawRectangleRounded((Rectangle){28, 128, 212, 16}, 0.4f, 6, (Color){26, 34, 54, 230});
        Color scol = (env->kart.move.boost_mush_timer > 0) ? GOLD
            : (env->kart.st.airtime > 8 ? (Color){68, 255, 146, 255} : (Color){50, 205, 255, 255});
        DrawRectangleRounded((Rectangle){28, 128, 212.0f * spf, 16}, 0.4f, 6, scol);
        char sp_s[32];
        snprintf(sp_s, sizeof(sp_s), "%.1f u/f", spd);
        DrawText(sp_s, 248, 128, 16, WHITE);

        // Mushroom pips + active physics state pills
        for (int m = 0; m < 3; m++) {
            int have = m < env->kart.race.item_count;
            DrawCircle(38 + m * 22, 164, 7.5f,
                have ? (Color){255, 72, 82, 255} : (Color){40, 48, 66, 180});
            if (have) DrawCircle(38 + m * 22, 162, 2.5f, WHITE);
        }
        int px = 110;
        if (env->kart.move.boost_mush_timer > 0) {
            DrawRectangleRounded((Rectangle){(float)px, 154, 82, 20}, 0.3f, 6, GOLD);
            DrawText("SHROOM", px + 10, 158, 12, BLACK);
            px += 88;
        }
        if (env->kart.st.airtime > 6) {
            DrawRectangleRounded((Rectangle){(float)px, 154, 88, 20}, 0.3f, 6,
                (Color){68, 255, 146, 255});
            char as[24];
            snprintf(as, sizeof(as), "AIR %uf", env->kart.st.airtime);
            DrawText(as, px + 10, 158, 12, BLACK);
            px += 94;
        } else if (env->kart.move.wheelie_frames > 0) {
            DrawRectangleRounded((Rectangle){(float)px, 154, 74, 20}, 0.3f, 6,
                (Color){176, 108, 255, 255});
            DrawText("WHEELIE", px + 8, 158, 12, WHITE);
            px += 80;
        }
        if (bs_bit(&env->kart, MK_ST_SOFT_WALL_SUSP) ||
                bs_bit(&env->kart, MK_ST_SOFT_WALL_PUSH)) {
            DrawRectangleRounded((Rectangle){(float)px, 154, 72, 20}, 0.3f, 6,
                (Color){255, 92, 230, 255});
            DrawText("SOFTWALL", px + 6, 158, 11, BLACK);
        }

        // Dramatic mid-air checkpoint skip flash banner!
        if (c->skip_banner_timer > 0) {
            DrawRectangleRounded((Rectangle){430, 24, 420, 44}, 0.25f, 8,
                (Color){18, 160, 92, 225});
            DrawText("CHASM GAP JUMP // CHECKPOINT SKIP!", 454, 38, 18, WHITE);
        }

        // Winner finish banner
        if (env->kart_lap2_frame > 0) {
            DrawRectangleRounded((Rectangle){390, 76, 500, 48}, 0.25f, 8,
                (Color){12, 20, 36, 232});
            DrawRectangleRoundedLines((Rectangle){390, 76, 500, 48}, 0.25f, 8,
                (Color){68, 255, 146, 255});
            char fin_s[96];
            snprintf(fin_s, sizeof(fin_s), "135k CLOSED-LOOP NN: %s (1 SHROOM)", clk);
            int tw = MeasureText(fin_s, 18);
            DrawText(fin_s, 390 + (500 - tw) / 2, 91, 18, (Color){68, 255, 146, 255});
        }

        bs_draw_controller_widget(16, c->height - 162, env->last_pad);
        bs_draw_radar_widget(c->width - 188, 16, env);
        bs_draw_minimap(c->width - 216, c->height - 208, 200, 192, env, c);

        // Subtle footer controls bar
        DrawRectangleRounded((Rectangle){266, (float)(c->height - 30), 592, 22}, 0.35f, 6,
            (Color){12, 16, 28, 195});
        DrawText("[1-4] Cam  [R] 24-Ray Lidar  [G] Ghost  [Shift] Drive  0-ULP Dolphin Exact",
            278, c->height - 25, 13, (Color){185, 205, 240, 225});
    }

    if (c->ff_pipe) {
        EndTextureMode();
        Image img = LoadImageFromTexture(c->rt.texture);
        if (img.data) {
            // Dramatic 2x slow-mo during peak chasm jump in scripted video!
            int dup = (c->cam_script && env->kart.st.airtime > 18 &&
                env->kart.st.airtime < 85 && c->hold_after_finish == 0) ? 2 : 1;
            for (int d = 0; d < dup; d++) {
                fwrite(img.data, 1, (size_t)c->width * c->height * 4, c->ff_pipe);
                c->rec_frames++;
            }
            UnloadImage(img);
        }
        if ((c->frame_idx % 60) == 0) {
            fprintf(stderr, "[mariokart] rec_frame=%d sim_t=%u hold=%d\n",
                c->rec_frames, env->kart.race.race_timer, c->hold_after_finish);
        }
        if (c->max_rec_frames > 0 && c->rec_frames >= c->max_rec_frames) {
            c->rec_done = 1;
            pclose(c->ff_pipe);
            c->ff_pipe = NULL;
            UnloadRenderTexture(c->rt);
            CloseWindow();
        }
        PollInputEvents();
    } else {
        EndDrawing();
    }
    c->frame_idx++;
}

void puf_render(Env* env) {
    if (!env->client) {
        bs_init_client(env);
    }
    BsClient* c = env->client;
    if (!IsWindowReady()) {
        return;
    }
    if (c->rec_done) {
        if (c->ff_pipe) {
            pclose(c->ff_pipe);
            c->ff_pipe = NULL;
            UnloadRenderTexture(c->rt);
        }
        CloseWindow();
        return;
    }
    if (c->ff_pipe && c->frame_idx > 0) {
        return;
    }
    bs_render_impl(env);
}

void puf_close(Env* env) {
    if (env->export_fp) {
        fclose(env->export_fp);
        env->export_fp = NULL;
    }
    if (env->replay_tape.pads) {
        free(env->replay_tape.pads);
        env->replay_tape.pads = NULL;
    }
    if (env->ghost_tape.pads) {
        free(env->ghost_tape.pads);
        env->ghost_tape.pads = NULL;
    }
    if (env->client) {
        BsClient* c = env->client;
        if (c->ff_pipe) {
            pclose(c->ff_pipe);
            c->ff_pipe = NULL;
            UnloadRenderTexture(c->rt);
        }
        if (c->has_track_mesh) UnloadModel(c->track_model);
        if (c->has_soft_mesh) UnloadModel(c->soft_model);
        if (IsWindowReady()) CloseWindow();
        free(c);
        env->client = NULL;
    }
}
