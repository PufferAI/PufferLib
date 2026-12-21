/* ocean/terraria/terraria.h - Clean-room Terraria 1.4.4.9 env (via Luminite) for PufferLib 5.0.
 *
 * Follows ocean/craftax/craftax.h conventions:
 *   - MY_VEC_INIT / MY_VEC_CLOSE pre-generates reset_pool_size real 107-pass
 *     Terraria worlds into a shared memfd CoW world bank (zero external files).
 *   - Each Env owns one MAP_PRIVATE CoW clone stepped by pufferl.cu's OpenMP loop.
 *   - Raylib 5.5 procedural renderer (zero Terraria sprites needed) covering all
 *     693 tile IDs, 347 wall IDs, 4-way slopes, half-blocks, liquids, chests,
 *     ores, NPCs, left milestones sidebar, 21x15 agent obs inset + V(o, h), and
 *     bottom HP/hotbar HUD.
 */
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "raylib.h"
#include "sim_api.h"

typedef float obs_t;
#include "pufferenv.h"

#define OBS_SIZE LUM_PUF_OBS_SIZE
#define NUM_ATNS LUM_PUF_NUM_ATNS
#define ACT_SIZES LUM_PUF_ACT_SIZES

#ifdef PUFFERCPU_EVAL_MAIN
#define PUF_TERRARIA_NET 1
#endif
#ifdef PUF_TERRARIA_NET
#include "terraria_net.h"
#endif

#define MY_VEC_INIT
#define MY_VEC_CLOSE

typedef Env Terraria;

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float milestones;
    float wood;
    float stone;
    float ore;
    float bars;
    float kills;
    float err_rate;
    float m_wood1;
    float m_wood10;
    float m_craft_wb;
    float m_place_wb;
    float m_stone20;
    float m_ore;
    float m_torch;
    float m_furnace;
    float m_place_furn;
    float m_bar;
    float m_anvil;
    float n;
};

typedef struct {
    int window_ready;
    int frame_idx;
    int tour_mode;
    lum_render_snap_t snap;
} LuminiteClient;

struct Env {
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    Log log;
    lum_bank_t* bank;
    lum_slot_t* slot;
    int owns_bank;
    int slot_id;
    uint64_t seed;
    int frame_skip;
    int max_steps;
    int stall_steps;
    int use_action_mask;
    float predicted_value;
    LuminiteClient* client;
};

static inline int lum_kw_int(Dict* kwargs, const char* key, int defval) {
    if (!kwargs) return defval;
    DictItem* it = dict_find(kwargs, key);
    return it ? (int)it->value : defval;
}

static inline void lum_add_log(Env* env, const lum_step_stats_t* st) {
    Log* l = &env->log;
    l->perf += (float)st->milestones / 20.0f;
    l->score += (float)st->milestones;
    l->episode_return += st->episode_return;
    l->episode_length += (float)st->episode_length;
    l->milestones += (float)st->milestones;
    l->wood += (float)st->wood;
    l->stone += (float)st->stone;
    l->ore += (float)st->ore;
    l->bars += (float)st->bars;
    l->kills += (float)st->kills;
    l->err_rate += st->err ? 1.0f : 0.0f;
    uint32_t m = st->milestone_mask;
    l->m_wood1      += (m & (1u << 0)) ? 1.0f : 0.0f;
    l->m_wood10     += (m & (1u << 1)) ? 1.0f : 0.0f;
    l->m_craft_wb   += (m & (1u << 2)) ? 1.0f : 0.0f;
    l->m_place_wb   += (m & (1u << 3)) ? 1.0f : 0.0f;
    l->m_stone20    += (m & (1u << 4)) ? 1.0f : 0.0f;
    l->m_ore        += (m & (1u << 5)) ? 1.0f : 0.0f;
    l->m_torch      += (m & (1u << 6)) ? 1.0f : 0.0f;
    l->m_furnace    += (m & (1u << 7)) ? 1.0f : 0.0f;
    l->m_place_furn += (m & (1u << 10)) ? 1.0f : 0.0f;
    l->m_bar        += (m & (1u << 11)) ? 1.0f : 0.0f;
    l->m_anvil      += (m & (1u << 12)) ? 1.0f : 0.0f;
    l->n += 1.0f;
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    env->agents[0].action_mask = NULL;
    env->agents[0].policy = 0;
    env->frame_skip      = lum_kw_int(kwargs, "frame_skip", 4);
    env->max_steps       = lum_kw_int(kwargs, "max_steps", 1500);
    env->stall_steps     = lum_kw_int(kwargs, "stall_steps", 600);
    env->use_action_mask = lum_kw_int(kwargs, "action_mask", 1);
    if (env->frame_skip < 1) env->frame_skip = 1;

    if (!env->bank) {
        int pool_sz = lum_kw_int(kwargs, "reset_pool_size", 1);
        if (pool_sz < 1) pool_sz = 1;
        int client_mode   = lum_kw_int(kwargs, "client_mode", 1);
        int skip_light    = lum_kw_int(kwargs, "skip_light", 1);
        int skip_dust     = lum_kw_int(kwargs, "skip_dust", 1);
        int skip_dirty    = lum_kw_int(kwargs, "skip_dirty", 1);
        int liquid_radius = lum_kw_int(kwargs, "liquid_radius", 200);
        int tile_updates  = lum_kw_int(kwargs, "tile_updates", 0);
        uint64_t seed     = (uint64_t)lum_kw_int(kwargs, "seed", 42);
        env->bank = lum_bank_create(pool_sz, seed, client_mode, skip_light,
                                    skip_dust, skip_dirty, liquid_radius, tile_updates);
        env->owns_bank = 1;
        env->seed = seed;
    }
    if (!env->slot && env->bank) {
        env->slot = lum_slot_create(env->bank, env->slot_id, env->seed);
    }
    memset(&env->log, 0, sizeof(Log));
    env->client = NULL;
}

Env* my_vec_init(int* num_envs_out, int* env_starts, int* env_counts,
                 Dict* vec_kwargs, Dict* env_kwargs) {
    int total_agents = (int)dict_get(vec_kwargs, "total_agents");
    int num_buffers  = (int)dict_get(vec_kwargs, "num_buffers");
    int agents_per_buf = total_agents / num_buffers;
    int num_envs = total_agents;

    int pool_sz       = lum_kw_int(env_kwargs, "reset_pool_size", 4);
    int client_mode   = lum_kw_int(env_kwargs, "client_mode", 1);
    int skip_light    = lum_kw_int(env_kwargs, "skip_light", 1);
    int skip_dust     = lum_kw_int(env_kwargs, "skip_dust", 1);
    int skip_dirty    = lum_kw_int(env_kwargs, "skip_dirty", 1);
    int liquid_radius = lum_kw_int(env_kwargs, "liquid_radius", 200);
    int tile_updates  = lum_kw_int(env_kwargs, "tile_updates", 0);
    uint64_t seed     = (uint64_t)lum_kw_int(env_kwargs, "seed", 42);

    lum_bank_t* bank = lum_bank_create(pool_sz, seed, client_mode, skip_light,
                                       skip_dust, skip_dirty, liquid_radius, tile_updates);
    if (!bank) {
        fprintf(stderr, "[luminite] FATAL: lum_bank_create failed\n");
        exit(1);
    }

    Env* envs = (Env*)calloc((size_t)num_envs, sizeof(Env));
    int buf = 0;
    int buf_agents = 0;
    env_starts[0] = 0;
    env_counts[0] = 0;
    for (int i = 0; i < num_envs; i++) {
        Env* env = &envs[i];
        env->bank = bank;
        env->owns_bank = 0;
        env->slot_id = i;
        env->seed = seed + (uint64_t)i;
        puf_init(env, env_kwargs);
        buf_agents += env->num_agents;
        env_counts[buf]++;
        if (buf_agents >= agents_per_buf && buf < num_buffers - 1) {
            buf++;
            env_starts[buf] = i + 1;
            env_counts[buf] = 0;
            buf_agents = 0;
        }
    }
    *num_envs_out = num_envs;
    return envs;
}

void my_vec_close(Env* envs) {
    if (!envs) return;
    lum_bank_t* bank = envs[0].bank;
    if (bank) lum_bank_destroy(bank);
}

/* Multi-discrete action mask across ACT_SIZES {3, 3, 3, 16, 10, 13} (48):
 * masks empty hotbar slots (head 4) and currently uncraftable recipes (head 5),
 * mirroring ocean/craftax's action_mask convention while reading directly from
 * the synchronized observation vector (hotbar stacks at 376+2*k+1, craft flags
 * at 405..414 and 431..432). */
static inline void lum_compute_action_mask(Env* env) {
    unsigned char* m = env->agents[0].action_mask;
    if (!m) return;
    memset(m, 1, 48);
    if (!env->use_action_mask || !env->agents[0].observations) return;
    const float* obs = env->agents[0].observations;
    int any_slot = 0;
    for (int k = 0; k < 10; k++) {
        unsigned char ok = obs[376 + 2 * k + 1] > 0.0f ? 1u : 0u;
        m[25 + k] = ok;
        any_slot |= ok;
    }
    if (!any_slot) m[25] = 1;
    m[35] = 1; /* no-craft is always valid */
    for (int k = 1; k <= 10; k++) {
        m[35 + k] = obs[405 + (k - 1)] > 0.5f ? 1u : 0u;
    }
    for (int k = 11; k <= 12; k++) {
        m[35 + k] = obs[431 + (k - 11)] > 0.5f ? 1u : 0u;
    }
}

void puf_reset(Env* env) {
    lum_slot_reset(env->slot, env->agents[0].observations);
    lum_compute_action_mask(env);
}

void puf_step(Env* env) {
    lum_step_stats_t st;
    lum_slot_step(env->slot, env->agents[0].actions,
                  env->frame_skip, env->max_steps, env->stall_steps,
                  env->agents[0].observations,
                  env->agents[0].rewards,
                  env->agents[0].terminals,
                  &st);
    lum_compute_action_mask(env);
    if (st.done) {
        lum_add_log(env, &st);
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "milestones", log->milestones);
    dict_set(out, "wood", log->wood);
    dict_set(out, "stone", log->stone);
    dict_set(out, "ore", log->ore);
    dict_set(out, "bars", log->bars);
    dict_set(out, "kills", log->kills);
    dict_set(out, "err_rate", log->err_rate);
    dict_set(out, "m_wood1", log->m_wood1);
    dict_set(out, "m_wood10", log->m_wood10);
    dict_set(out, "m_craft_wb", log->m_craft_wb);
    dict_set(out, "m_place_wb", log->m_place_wb);
    dict_set(out, "m_stone20", log->m_stone20);
    dict_set(out, "m_ore", log->m_ore);
    dict_set(out, "m_torch", log->m_torch);
    dict_set(out, "m_furnace", log->m_furnace);
    dict_set(out, "m_place_furn", log->m_place_furn);
    dict_set(out, "m_bar", log->m_bar);
    dict_set(out, "m_anvil", log->m_anvil);
    dict_set(out, "n", log->n);
}

static const char* k_lum_milestones[20] = {
    "Collect Wood",    "10 Wood",         "Craft Bench",    "Place Bench",
    "20 Stone",        "Mine Ore",        "Craft Torch",    "Craft Furnace",
    "Wood Sword",      "Kill Hostile",    "Place Furnace",  "Smelt Bar",
    "Craft Anvil",     "Place Anvil",     "Metal Pickaxe",  "Craft Bow",
    "Armor Piece",     "Life Crystal",    "Boss Summon",    "Kill Boss",
};

static inline unsigned char lum_clamp_u8(int v) {
    return (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static inline Color lum_shade(Color c, int d) {
    return (Color){lum_clamp_u8((int)c.r + d), lum_clamp_u8((int)c.g + d),
                   lum_clamp_u8((int)c.b + d), c.a};
}

static Color lum_obs_code_color(float v) {
    static const Color k_pal[15] = {
        {20, 26, 36, 255},    /* 0: air */
        {78, 168, 72, 255},   /* 1: foliage */
        {142, 92, 56, 255},   /* 2: soft solid */
        {184, 136, 78, 255},  /* 3: platform */
        {126, 132, 142, 255}, /* 4: stone */
        {114, 78, 44, 255},   /* 5: tree */
        {248, 214, 68, 255},  /* 6: special */
        {214, 150, 72, 255},  /* 7: ore */
        {222, 186, 136, 255}, /* 8: iron/lead */
        {206, 152, 86, 255},  /* 9: bench */
        {232, 96, 46, 255},   /* 10: furnace */
        {176, 188, 208, 255}, /* 11: anvil */
        {92, 96, 110, 255},   /* 12: solid / OOB */
        {44, 130, 232, 255},  /* 13: water */
        {240, 82, 24, 255},   /* 14: lava */
    };
    int id = (int)v;
    if (id < 0) id = 0;
    if (id >= 15) id = 12;
    return k_pal[id];
}

static const char* lum_hotbar_label(int32_t type) {
    switch (type) {
        case 3507: return "SWD";
        case 3509: return "PCK";
        case 3506: return "AXE";
        case 9:    return "WD";
        case 3:    return "STN";
        case 2:    return "DRT";
        case 8:    return "TRC";
        case 36:   return "WB";
        case 33:   return "FRN";
        case 35:   return "ANV";
        case 23:   return "GEL";
        case 11: case 699: return "ORE";
        case 12: case 700: return "CU";
        case 22: case 704: return "BAR";
        default:   return type > 0 ? "ITM" : "";
    }
}

static Color lum_hotbar_tint(int32_t type) {
    switch (type) {
        case 3507: case 3509: case 3506: return (Color){204, 132, 82, 255};
        case 9:    return (Color){154, 108, 62, 255};
        case 3:    return (Color){132, 138, 148, 255};
        case 8:    return (Color){255, 206, 62, 255};
        case 36:   return (Color){196, 146, 82, 255};
        case 33:   return (Color){228, 104, 52, 255};
        case 23:   return (Color){76, 176, 240, 255};
        case 11: case 699: case 22: case 704: return (Color){210, 178, 132, 255};
        default:   return (Color){120, 130, 146, 255};
    }
}

/* Clean-room palette covering all 347 Terraria 1.4.4.9 background walls. */
static Color lum_wall_color(uint16_t w) {
    switch (w) {
        case 1: case 54: case 61: case 185: case 212: case 213: case 214: case 215:
            return (Color){72, 54, 48, 255}; /* stone / cave */
        case 2: case 16: case 59: case 170: case 171: case 196: case 197: case 198: case 199:
            return (Color){78, 52, 36, 255}; /* dirt */
        case 3: case 69: case 77: case 83: case 217: case 218:
            return (Color){62, 48, 86, 255}; /* corruption / ebonstone */
        case 4: case 27: case 42: case 78: case 79: case 106:
            return (Color){92, 64, 42, 255}; /* wood / planked */
        case 7: case 94: case 95: case 98: case 99:
            return (Color){44, 62, 92, 255}; /* blue dungeon */
        case 8: case 96: case 97:
            return (Color){44, 78, 66, 255}; /* green dungeon */
        case 9: case 100: case 101:
            return (Color){94, 52, 78, 255}; /* pink dungeon */
        case 13: case 14: case 20:
            return (Color){44, 34, 52, 255}; /* obsidian / underworld */
        case 15: case 64: case 204: case 205: case 206: case 207:
            return (Color){54, 72, 44, 255}; /* jungle / mud */
        case 40: case 71: case 107:
            return (Color){82, 108, 128, 255}; /* snow / ice */
        case 62:
            return (Color){42, 40, 48, 255}; /* spider */
        case 63: case 65: case 66: case 67: case 68: case 70:
            return (Color){64, 78, 52, 255}; /* moss / foliage */
        case 73:
            return (Color){192, 206, 224, 255}; /* cloud */
        case 80:
            return (Color){46, 56, 118, 255}; /* glowing mushroom */
        case 81: case 83 + 100: case 200: case 201: case 202: case 203:
            return (Color){96, 38, 44, 255}; /* crimson */
        case 86: case 108:
            return (Color){122, 86, 32, 255}; /* hive */
        case 87:
            return (Color){98, 62, 34, 255}; /* lihzahrd temple */
        case 178: case 179:
            return (Color){142, 138, 148, 255}; /* marble */
        case 180: case 181:
            return (Color){32, 36, 62, 255}; /* granite */
        case 187: case 216: case 220: case 221: case 222: case 223:
            return (Color){126, 92, 54, 255}; /* sandstone / desert */
        default: {
            int h = (int)w * 2654435761u;
            return (Color){(unsigned char)(52 + ((h >> 8) & 31)),
                           (unsigned char)(46 + ((h >> 16) & 31)),
                           (unsigned char)(48 + ((h >> 24) & 31)), 255};
        }
    }
}

/* Clean-room palette covering all 693 Terraria 1.4.4.9 tile IDs. */
static Color lum_tile_color(uint16_t t, int* is_ore, int* is_glow) {
    *is_ore = 0;
    *is_glow = 0;
    switch (t) {
        case 0:   return (Color){142, 94, 58, 255};   /* dirt */
        case 1:   return (Color){122, 126, 134, 255}; /* stone */
        case 2:   return (Color){54, 178, 68, 255};   /* forest grass */
        case 6:   *is_ore = 1; return (Color){196, 146, 118, 255}; /* iron ore */
        case 7:   *is_ore = 1; return (Color){214, 124, 68, 255};  /* copper ore */
        case 8:   *is_ore = 1; return (Color){236, 198, 66, 255};  /* gold ore */
        case 9:   *is_ore = 1; return (Color){184, 196, 210, 255}; /* silver ore */
        case 22:  *is_ore = 1; *is_glow = 1; return (Color){118, 96, 186, 255}; /* demonite */
        case 23:  return (Color){118, 92, 166, 255};  /* corrupt grass */
        case 25:  return (Color){92, 76, 118, 255};   /* ebonstone */
        case 30:  return (Color){158, 114, 68, 255};  /* wood */
        case 37:  *is_ore = 1; *is_glow = 1; return (Color){176, 86, 56, 255}; /* meteorite */
        case 38:  return (Color){142, 146, 154, 255}; /* gray brick */
        case 39:  return (Color){166, 78, 62, 255};   /* red brick */
        case 40:  return (Color){158, 102, 82, 255};  /* clay */
        case 41:  return (Color){68, 92, 132, 255};   /* blue dungeon brick */
        case 43:  return (Color){68, 118, 98, 255};   /* green dungeon brick */
        case 44:  return (Color){136, 78, 112, 255};  /* pink dungeon brick */
        case 51:  return (Color){222, 226, 232, 180}; /* cobweb */
        case 53:  return (Color){224, 204, 134, 255}; /* sand */
        case 54:  return (Color){176, 224, 238, 185}; /* glass */
        case 56:  return (Color){54, 46, 76, 255};    /* obsidian */
        case 57:  return (Color){74, 68, 76, 255};    /* ash */
        case 58:  *is_ore = 1; *is_glow = 1; return (Color){226, 88, 36, 255}; /* hellstone */
        case 59:  return (Color){96, 72, 86, 255};    /* mud */
        case 60:  return (Color){88, 188, 52, 255};   /* jungle grass */
        case 63: case 64: case 65: case 66: case 67: case 68:
            *is_ore = 1; *is_glow = 1; return (Color){128, 222, 246, 255}; /* gems */
        case 70:  *is_glow = 1; return (Color){62, 112, 244, 255}; /* mushroom grass */
        case 75:  return (Color){68, 56, 84, 255};    /* obsidian brick */
        case 76:  return (Color){158, 72, 54, 255};   /* hellstone brick */
        case 107: *is_ore = 1; return (Color){44, 112, 214, 255}; /* cobalt */
        case 108: *is_ore = 1; return (Color){52, 186, 152, 255}; /* mythril */
        case 109: return (Color){62, 188, 214, 255};  /* hallow grass */
        case 111: *is_ore = 1; return (Color){212, 46, 74, 255};  /* adamantite */
        case 112: return (Color){114, 98, 138, 255};  /* ebonsand */
        case 116: return (Color){224, 214, 232, 255}; /* pearlsand */
        case 117: return (Color){176, 152, 188, 255}; /* pearlstone */
        case 123: return (Color){114, 118, 126, 255}; /* silt */
        case 147: return (Color){222, 236, 244, 255}; /* snow */
        case 161: return (Color){152, 206, 236, 255}; /* ice */
        case 162: return (Color){174, 222, 246, 230}; /* thin ice */
        case 163: return (Color){132, 108, 174, 255}; /* purple ice */
        case 164: return (Color){206, 146, 198, 255}; /* pink ice */
        case 166: *is_ore = 1; return (Color){182, 168, 126, 255}; /* tin ore */
        case 167: *is_ore = 1; return (Color){118, 134, 154, 255}; /* lead ore */
        case 168: *is_ore = 1; return (Color){142, 188, 156, 255}; /* tungsten ore */
        case 169: *is_ore = 1; return (Color){212, 224, 236, 255}; /* platinum ore */
        case 189: return (Color){236, 244, 252, 255}; /* cloud */
        case 190: return (Color){178, 192, 210, 255}; /* rain cloud */
        case 191: return (Color){138, 88, 52, 255};   /* living wood */
        case 192: return (Color){44, 142, 58, 255};   /* leaf block */
        case 199: return (Color){194, 52, 62, 255};   /* crimson grass */
        case 200: return (Color){166, 78, 92, 255};   /* red ice */
        case 202: return (Color){212, 182, 86, 255};  /* sunplate */
        case 203: return (Color){132, 62, 72, 255};   /* crimstone */
        case 204: *is_ore = 1; *is_glow = 1; return (Color){196, 46, 58, 255}; /* crimtane */
        case 211: *is_ore = 1; *is_glow = 1; return (Color){118, 214, 72, 255}; /* chlorophyte */
        case 221: *is_ore = 1; return (Color){226, 132, 64, 255}; /* palladium */
        case 222: *is_ore = 1; return (Color){226, 86, 198, 255}; /* orichalcum */
        case 223: *is_ore = 1; return (Color){168, 174, 186, 255}; /* titanium */
        case 224: return (Color){146, 162, 174, 255}; /* slush */
        case 225: return (Color){192, 134, 44, 255};  /* hive */
        case 226: return (Color){146, 92, 46, 255};   /* lihzahrd brick */
        case 229: return (Color){236, 176, 36, 255};  /* honey block */
        case 230: return (Color){224, 146, 52, 255};  /* crispy honey */
        case 234: return (Color){158, 72, 78, 255};   /* crimsand */
        case 367: return (Color){226, 224, 232, 255}; /* marble */
        case 368: return (Color){44, 52, 92, 255};    /* granite */
        case 396: return (Color){198, 146, 84, 255};  /* sandstone */
        case 397: return (Color){212, 172, 108, 255}; /* hardened sand */
        case 398: case 400: return (Color){126, 98, 142, 255}; /* corrupt sandstone */
        case 399: case 401: return (Color){166, 78, 78, 255};  /* crimson sandstone */
        case 402: case 403: return (Color){206, 186, 212, 255};/* hallow sandstone */
        case 404: return (Color){186, 146, 98, 255};  /* desert fossil */
        case 633: return (Color){176, 62, 36, 255};   /* ash grass */
        default: {
            int h = (int)t * 2654435761u;
            return (Color){(unsigned char)(96 + ((h >> 8) & 63)),
                           (unsigned char)(96 + ((h >> 16) & 63)),
                           (unsigned char)(104 + ((h >> 24) & 63)), 255};
        }
    }
}

static void lum_draw_shaped_block(int rx, int ry, int px, uint8_t tf, Color c) {
    int half = (tf & LUM_TF_HALF) != 0;
    int slope = (tf & LUM_TF_SLOPE_MK) >> LUM_TF_SLOPE_SH;
    if (half) {
        DrawRectangle(rx, ry + px / 2, px, px - px / 2, c);
        return;
    }
    if (slope == 0) {
        DrawRectangle(rx, ry, px, px, c);
        return;
    }
    Vector2 tl = {(float)rx, (float)ry};
    Vector2 tr = {(float)(rx + px), (float)ry};
    Vector2 bl = {(float)rx, (float)(ry + px)};
    Vector2 br = {(float)(rx + px), (float)(ry + px)};
    /* Terraria slopes: 1=down-right, 2=down-left, 3=up-right, 4=up-left */
    if (slope == 1)      DrawTriangle(tl, bl, br, c);
    else if (slope == 2) DrawTriangle(tr, bl, br, c);
    else if (slope == 3) DrawTriangle(tl, bl, tr, c);
    else                 DrawTriangle(tl, br, tr, c);
}

static void lum_draw_tile(const lum_render_snap_t* s, int x, int y, int rx, int ry, int px) {
    uint8_t tf = s->tile_flags[y][x];
    if (!(tf & LUM_TF_ACTIVE)) return;
    uint16_t t = s->tile_type[y][x];
    int hash = ((s->cam_tx + x) * 73856093) ^ ((s->cam_ty + y) * 19349663);
    int shade = ((hash & 7) - 3) * 3;

    /* Special recognizable non-solid / interactive Terraria tiles */
    if (t == 5 || t == 323 || t == 583 || t == 584 || t == 585 || t == 586 || t == 587 || t == 588 || t == 589 || t == 596 || t == 616 || t == 634) {
        /* Trees (forest, palm, gem, sakura, ash) */
        int is_palm = (t == 323);
        int has_below = (y + 1 < LUM_RENDER_H && (s->tile_flags[y + 1][x] & LUM_TF_ACTIVE) && s->tile_type[y + 1][x] == t);
        int has_above = (y > 0 && (s->tile_flags[y - 1][x] & LUM_TF_ACTIVE) && s->tile_type[y - 1][x] == t);
        int left_tr = (x > 0 && (s->tile_flags[y][x - 1] & LUM_TF_ACTIVE) && s->tile_type[y][x - 1] == t);
        int right_tr = (x + 1 < LUM_RENDER_W && (s->tile_flags[y][x + 1] & LUM_TF_ACTIVE) && s->tile_type[y][x + 1] == t);
        Color bark = is_palm ? (Color){168, 128, 76, 255} : (Color){114, 76, 44, 255};
        if (!has_below && !has_above && (left_tr || right_tr)) {
            int bx = left_tr ? rx - 2 : rx + 4;
            DrawRectangle(bx, ry + 5, px - 2, 5, bark);
            DrawCircle(left_tr ? rx + px - 3 : rx + 3, ry + 6, 5.5f, (Color){44, 146, 58, 235});
        } else {
            DrawRectangle(rx + 2, ry, px - 4, px, bark);
            DrawRectangle(rx + 4, ry, 2, px, lum_shade(bark, -24));
            DrawRectangle(rx + px - 5, ry, 2, px, lum_shade(bark, 18));
        }
        return;
    }
    if (t == 80) { /* cactus */
        DrawRectangle(rx + 2, ry, px - 4, px, (Color){54, 152, 62, 255});
        DrawRectangle(rx + 4, ry, 2, px, (Color){38, 124, 48, 255});
        return;
    }
    if (t == 19) { /* platform */
        DrawRectangle(rx, ry, px, 5, (Color){176, 130, 74, 255});
        DrawRectangle(rx, ry + 5, px, 2, (Color){126, 88, 46, 255});
        return;
    }
    if (t == 4) { /* torch */
        DrawCircle(rx + px / 2, ry + 4, (float)px * 1.4f, (Color){255, 198, 64, 52});
        DrawRectangle(rx + px / 2 - 2, ry + 5, 4, px - 5, (Color){132, 88, 48, 255});
        DrawCircle(rx + px / 2, ry + 4, 4.0f, (Color){255, 228, 86, 255});
        return;
    }
    if (t == 18) { /* workbench */
        DrawRectangle(rx, ry + 4, px, 4, (Color){198, 146, 82, 255});
        DrawRectangle(rx + 2, ry + 8, 3, px - 8, (Color){142, 98, 50, 255});
        DrawRectangle(rx + px - 5, ry + 8, 3, px - 8, (Color){142, 98, 50, 255});
        return;
    }
    if (t == 17 || t == 77) { /* furnace / hellforge */
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 1.2f, (Color){255, 132, 36, 48});
        DrawRectangle(rx, ry + 1, px, px - 1, (Color){110, 114, 122, 255});
        DrawRectangle(rx + 3, ry + 5, px - 6, px - 7, (Color){248, 132, 36, 255});
        DrawRectangle(rx + 5, ry + 7, px - 10, px - 10, (Color){255, 224, 96, 255});
        return;
    }
    if (t == 16 || t == 134) { /* anvil */
        DrawRectangle(rx + 1, ry + 4, px - 2, 4, (Color){178, 190, 208, 255});
        DrawRectangle(rx + 4, ry + 8, px - 8, px - 8, (Color){124, 134, 150, 255});
        return;
    }
    if (t == 21 || t == 467) { /* chests */
        DrawRectangle(rx + 1, ry + 2, px - 2, px - 2, (Color){222, 174, 52, 255});
        DrawRectangle(rx + 1, ry + 5, px - 2, 2, (Color){138, 96, 24, 255});
        DrawRectangle(rx + px / 2 - 1, ry + 4, 3, 4, (Color){255, 242, 168, 255});
        DrawRectangleLines(rx + 1, ry + 2, px - 2, px - 2, (Color){118, 78, 20, 255});
        return;
    }
    if (t == 12) { /* life crystal */
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 1.3f, (Color){255, 76, 128, 62});
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 0.45f, (Color){236, 52, 98, 255});
        DrawCircle(rx + px / 2 - 2, ry + px / 2 - 2, 2.5f, (Color){255, 190, 212, 255});
        return;
    }
    if (t == 28) { /* pot */
        DrawRectangle(rx + 2, ry + 3, px - 4, px - 3, (Color){168, 114, 78, 255});
        DrawRectangle(rx + 3, ry + 1, px - 6, 3, (Color){136, 86, 56, 255});
        return;
    }
    if (t == 31) { /* shadow orb / crimson heart */
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 1.2f, (Color){186, 82, 236, 58});
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 0.42f, (Color){166, 68, 212, 255});
        return;
    }
    if (t == 26) { /* demon / crimson altar */
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 1.1f, (Color){146, 72, 204, 48});
        DrawRectangle(rx + 1, ry + 4, px - 2, px - 4, (Color){112, 68, 146, 255});
        return;
    }
    if (t == 314) { /* minecart track */
        DrawRectangle(rx, ry + px - 4, px, 2, (Color){176, 184, 198, 255});
        DrawRectangle(rx + 2, ry + px - 2, px - 4, 2, (Color){126, 88, 52, 255});
        return;
    }
    if (t == 51) { /* cobweb */
        DrawLine(rx, ry, rx + px, ry + px, (Color){220, 224, 232, 165});
        DrawLine(rx + px, ry, rx, ry + px, (Color){220, 224, 232, 165});
        return;
    }
    if (t == 52 || t == 62 || t == 115 || t == 205 || t == 382 || t == 528 || t == 636) { /* vines */
        Color vc = (t == 205) ? (Color){186, 52, 62, 230}
                 : (t == 62) ? (Color){74, 174, 52, 230} : (Color){52, 152, 64, 225};
        DrawRectangle(rx + px / 2 - 2, ry, 4, px, vc);
        return;
    }
    if (t == 165) { /* stalactites/stalagmites */
        DrawTriangle((Vector2){(float)(rx + 2), (float)ry},
                     (Vector2){(float)(rx + px / 2), (float)(ry + px)},
                     (Vector2){(float)(rx + px - 2), (float)ry}, (Color){128, 134, 144, 240});
        return;
    }
    if (t == 71 || t == 72) { /* glowing mushrooms */
        DrawCircle(rx + px / 2, ry + px / 2, (float)px * 1.1f, (Color){56, 128, 255, 52});
        DrawRectangle(rx + px / 2 - 2, ry + 4, 4, px - 4, (Color){182, 198, 224, 255});
        DrawCircle(rx + px / 2, ry + 5, 5.5f, (Color){62, 132, 255, 255});
        return;
    }
    if (t == 3 || t == 24 || t == 61 || t == 73 || t == 74 || t == 82 || t == 83 || t == 84 || t == 110 || t == 113 || t == 201) {
        /* Surface grass tufts, flowers, herbs */
        Color fc = (t == 24) ? (Color){126, 86, 172, 255}
                 : (t == 201) ? (Color){196, 58, 68, 255}
                 : (t == 110 || t == 113) ? (Color){68, 196, 222, 255}
                 : (Color){56, 168, 66, 255};
        DrawRectangle(rx + 3, ry + px - 6, 2, 6, fc);
        DrawRectangle(rx + 8, ry + px - 8, 2, 8, lum_shade(fc, 16));
        if ((hash & 3) == 0) DrawRectangle(rx + 7, ry + px - 9, 4, 3, (Color){246, 214, 72, 255});
        return;
    }

    int is_ore = 0, is_glow = 0;
    Color base = lum_tile_color(t, &is_ore, &is_glow);

    /* Non-solid decorative furniture/statues/doors */
    if (!(tf & LUM_TF_SOLID)) {
        DrawRectangle(rx + 2, ry + 2, px - 4, px - 2, lum_shade(base, shade));
        return;
    }

    /* Grass-topped soils: soil underside + bright grass cap */
    if (t == 2 || t == 23 || t == 60 || t == 70 || t == 109 || t == 199 || t == 633) {
        Color soil = (t == 60 || t == 70) ? (Color){96, 72, 86, 255}
                   : (t == 633) ? (Color){74, 68, 76, 255}
                   : (Color){138, 90, 56, 255};
        lum_draw_shaped_block(rx, ry, px, tf, lum_shade(soil, shade));
        if ((tf & LUM_TF_SLOPE_MK) == 0 && !(tf & LUM_TF_HALF)) {
            DrawRectangle(rx, ry, px, 5, base);
            DrawRectangle(rx + 2, ry + 5, px - 4, 2, lum_shade(base, -24));
        }
        if (is_glow) DrawCircle(rx + px / 2, ry + 3, (float)px * 0.9f, (Color){base.r, base.g, base.b, 42});
        return;
    }

    /* Solid block with slope/half-block geometry + ore/stone detailing */
    if (is_ore) {
        lum_draw_shaped_block(rx, ry, px, tf, (Color){114, 118, 126, 255});
        DrawRectangle(rx + 2, ry + 2, 4, 4, base);
        DrawRectangle(rx + 7, ry + 6, 5, 4, lum_shade(base, 18));
        if (is_glow) DrawCircle(rx + px / 2, ry + px / 2, (float)px * 0.9f, (Color){base.r, base.g, base.b, 44});
        return;
    }

    lum_draw_shaped_block(rx, ry, px, tf, lum_shade(base, shade));
    if ((tf & LUM_TF_SLOPE_MK) == 0 && !(tf & LUM_TF_HALF)) {
        if (t == 1 || t == 25 || t == 117 || t == 203 || t == 368 || t == 367) {
            DrawRectangle(rx + 1, ry + 1, px - 2, 2, lum_shade(base, 18));
            if ((hash & 7) == 1) DrawRectangle(rx + 3, ry + 7, 5, 2, lum_shade(base, -26));
        } else if (t == 38 || t == 39 || t == 41 || t == 43 || t == 44 || t == 75 || t == 76 || t == 226) {
            DrawRectangleLines(rx, ry, px, px, lum_shade(base, -28));
            DrawLine(rx, ry + px / 2, rx + px, ry + px / 2, lum_shade(base, -22));
        } else if (t == 0 && (hash & 15) == 0) {
            DrawRectangle(rx + 4, ry + 5, 3, 2, (Color){108, 68, 40, 255});
        }
    }
}

static void lum_draw_tree_canopy(const lum_render_snap_t* s, int x, int y, int rx, int ry, int px) {
    if (!(s->tile_flags[y][x] & LUM_TF_ACTIVE)) return;
    uint16_t t = s->tile_type[y][x];
    if (t != 5 && t != 323 && t != 583 && t != 596 && t != 616 && t != 634) return;
    int is_top = (y == 0 || !(s->tile_flags[y - 1][x] & LUM_TF_ACTIVE) || s->tile_type[y - 1][x] != t);
    int has_below = (y + 2 < LUM_RENDER_H &&
                     (s->tile_flags[y + 1][x] & LUM_TF_ACTIVE) && s->tile_type[y + 1][x] == t &&
                     (s->tile_flags[y + 2][x] & LUM_TF_ACTIVE) && s->tile_type[y + 2][x] == t);
    int no_side = (x == 0 || !(s->tile_flags[y][x - 1] & LUM_TF_ACTIVE) || s->tile_type[y][x - 1] != t) &&
                  (x + 1 >= LUM_RENDER_W || !(s->tile_flags[y][x + 1] & LUM_TF_ACTIVE) || s->tile_type[y][x + 1] != t);
    if (!(is_top && has_below && no_side)) return;
    Color c0 = (t == 323) ? (Color){48, 152, 62, 248}
             : (t == 596) ? (Color){236, 152, 186, 248}
             : (t == 634) ? (Color){196, 72, 42, 248}
             : (Color){30, 114, 44, 248};
    DrawCircle(rx + px / 2, ry - 4, (float)px * 1.65f, c0);
    DrawCircle(rx + px / 2 - 9, ry + 1, (float)px * 1.15f, lum_shade(c0, 14));
    DrawCircle(rx + px / 2 + 9, ry + 1, (float)px * 1.15f, lum_shade(c0, 8));
    DrawCircle(rx + px / 2, ry - 9, (float)px * 1.05f, lum_shade(c0, 32));
}

void puf_render(Env* env) {
    const int px = 14;
    const int side_w = 204;
    const int view_w = LUM_RENDER_W * px;  /* 896 */
    const int view_h = LUM_RENDER_H * px;  /* 504 */
    const int hud_h = 56;
    const int win_w = side_w + view_w;     /* 1100 */
    const int win_h = view_h + hud_h;      /* 560 */

    if (!env->client) {
        env->client = (LuminiteClient*)calloc(1, sizeof(LuminiteClient));
        const char* tour = getenv("LUMINITE_BIOME_TOUR");
        env->client->tour_mode = (tour && tour[0] == '1') ? 1 : 0;
    }
    if (!env->client->window_ready) {
        InitWindow(win_w, win_h, "Terraria (Luminite C11) - PufferLib 5.0");
        SetTargetFPS(30);
        env->client->window_ready = 1;
    }

    lum_render_snap_t* s = &env->client->snap;
    const char* tour_label = NULL;
    if (env->client->tour_mode) {
        /* Multi-biome camera showcase across the live 107-pass generated world */
        lum_slot_render_snap(env->slot, s);
        int f = env->client->frame_idx++;
        int seg = (f / 45) % 6;
        int drift = (f % 45) - 22;
        int32_t base_tx = s->cam_tx, base_ty = s->cam_ty;
        int32_t tx = base_tx, ty = base_ty;
        if (seg == 0) {
            tx = base_tx + drift;
            ty = base_ty;
            tour_label = "FOREST SURFACE  (GUIDE & TREES)";
        } else if (seg == 1) {
            tx = base_tx + 120 + drift;
            ty = s->surface_ty + 48;
            tour_label = "UNDERGROUND CAVERNS  (CHESTS & ORES)";
        } else if (seg == 2) {
            tx = (int32_t)(s->world_w * 0.28f) + drift * 2;
            ty = s->surface_ty + 30;
            tour_label = "SNOW & ICE CAVERNS";
        } else if (seg == 3) {
            tx = (int32_t)(s->world_w * 0.72f) + drift * 2;
            ty = s->rock_ty + 60;
            tour_label = "UNDERGROUND JUNGLE & GEMS";
        } else if (seg == 4) {
            tx = (int32_t)(s->world_w * 0.14f) + drift;
            ty = base_ty;
            tour_label = "OUTER BIOMES  (107-PASS WORLDGEN)";
        } else {
            tx = s->world_w / 2 + drift * 2;
            ty = s->world_h - 115;
            tour_label = "THE UNDERWORLD  (HELLSTONE & LAVA)";
        }
        lum_slot_render_snap_at(env->slot, tx, ty, s);
    } else {
        lum_slot_render_snap(env->slot, s);
    }

    BeginDrawing();
    ClearBackground((Color){12, 14, 20, 255});

    /* Sky above surface + deep cavern / underworld backdrop below surface */
    Color sky_top = s->is_day ? (Color){74, 142, 224, 255} : (Color){12, 16, 38, 255};
    Color sky_bot = s->is_day ? (Color){158, 210, 248, 255} : (Color){26, 32, 64, 255};
    int surf_py = (s->surface_ty - s->cam_ty) * px;
    if (surf_py > 0) {
        int sh = surf_py < view_h ? surf_py : view_h;
        DrawRectangleGradientV(side_w, 0, view_w, sh, sky_top, sky_bot);
    }
    if (surf_py < view_h) {
        int uy = surf_py > 0 ? surf_py : 0;
        int is_hell = (s->cam_ty + LUM_RENDER_H / 2) > (s->world_h - 200);
        Color ug_top = is_hell ? (Color){44, 18, 18, 255} : (Color){32, 26, 28, 255};
        Color ug_bot = is_hell ? (Color){68, 22, 14, 255} : (Color){20, 18, 24, 255};
        DrawRectangleGradientV(side_w, uy, view_w, view_h - uy, ug_top, ug_bot);
    }

    /* Sun / Moon when sky visible */
    if (surf_py > 90) {
        int cel_x = side_w + 90 + (int)(s->day_time_frac * (float)(view_w - 260));
        int cel_y = 66 - (int)(sinf(s->day_time_frac * 3.14159f) * 34.0f);
        if (s->is_day) {
            DrawCircle(cel_x, cel_y, 26.0f, (Color){255, 236, 132, 70});
            DrawCircle(cel_x, cel_y, 16.0f, (Color){255, 242, 166, 255});
        } else {
            DrawCircle(cel_x, cel_y, 14.0f, (Color){222, 230, 244, 255});
        }
    }

    /* Pass 1: Background walls + tiles + partial-height liquids */
    for (int y = 0; y < LUM_RENDER_H; y++) {
        for (int x = 0; x < LUM_RENDER_W; x++) {
            int rx = side_w + x * px, ry = y * px;
            uint16_t wt = s->wall_type[y][x];
            if (wt != 0) {
                int wh = (((s->cam_tx + x) * 31) ^ ((s->cam_ty + y) * 17)) & 3;
                DrawRectangle(rx, ry, px, px, lum_shade(lum_wall_color(wt), (wh - 1) * 3));
            }
            lum_draw_tile(s, x, y, rx, ry, px);
            uint8_t liq = s->liquid_type[y][x];
            if (liq != 0) {
                int lh = (int)s->liquid_amt[y][x] * px / 255;
                if (lh < 3) lh = 3;
                int ly = ry + (px - lh);
                int top_surf = (y == 0 || s->liquid_type[y - 1][x] == 0);
                if (liq == 1) {
                    DrawRectangle(rx, ly, px, lh, (Color){36, 122, 232, 165});
                    if (top_surf) DrawRectangle(rx, ly, px, 2, (Color){126, 198, 255, 200});
                } else if (liq == 2) {
                    DrawRectangle(rx, ly, px, lh, (Color){244, 84, 22, 215});
                    if (top_surf) DrawRectangle(rx, ly, px, 2, (Color){255, 206, 72, 225});
                } else if (liq == 3) {
                    DrawRectangle(rx, ly, px, lh, (Color){236, 186, 36, 190});
                } else {
                    DrawRectangle(rx, ly, px, lh, (Color){186, 112, 248, 200});
                }
            }
        }
    }

    /* Pass 2: Tree crowns over trunks */
    for (int y = 0; y < LUM_RENDER_H; y++) {
        for (int x = 0; x < LUM_RENDER_W; x++) {
            lum_draw_tree_canopy(s, x, y, side_w + x * px, y * px, px);
        }
    }

    /* Ground dropped items */
    for (int i = 0; i < s->num_items; i++) {
        int ix = side_w + (int)((s->item_x[i] / 16.0f - (float)s->cam_tx) * (float)px);
        int iy = (int)((s->item_y[i] / 16.0f - (float)s->cam_ty) * (float)px);
        Color ic = lum_hotbar_tint(s->item_type[i]);
        DrawRectangle(ix - 4, iy - 4, 8, 8, ic);
        DrawRectangleLines(ix - 4, iy - 4, 8, 8, WHITE);
    }

    /* NPCs */
    for (int i = 0; i < s->num_npcs; i++) {
        int nx = side_w + (int)((s->npc_x[i] / 16.0f - (float)s->cam_tx) * (float)px);
        int ny = (int)((s->npc_y[i] / 16.0f - (float)s->cam_ty) * (float)px);
        if (s->npc_boss[i]) {
            DrawCircle(nx, ny, 16.0f, (Color){220, 36, 52, 255});
            DrawCircleLines(nx, ny, 16.0f, WHITE);
        } else if (s->npc_friendly[i]) {
            /* Guide / Town NPC */
            DrawRectangle(nx - 5, ny - 15, 10, 5, (Color){132, 86, 46, 255});
            DrawRectangle(nx - 5, ny - 10, 10, 6, (Color){246, 206, 168, 255});
            DrawRectangle(nx - 5, ny - 4, 10, 11, (Color){186, 168, 128, 255});
            DrawRectangle(nx - 4, ny + 7, 8, 9, (Color){68, 96, 132, 255});
            DrawRectangleLines(nx - 5, ny - 15, 10, 31, (Color){22, 22, 26, 210});
        } else if (s->npc_type[i] == 1) {
            /* Slime */
            DrawCircle(nx, ny + 2, 8.0f, (Color){64, 198, 96, 225});
            DrawRectangle(nx - 8, ny + 2, 16, 6, (Color){54, 178, 84, 235});
            DrawRectangle(nx - 4, ny, 2, 2, BLACK);
            DrawRectangle(nx + 2, ny, 2, 2, BLACK);
        } else {
            DrawRectangle(nx - 5, ny - 12, 10, 24, (Color){188, 72, 72, 255});
            DrawRectangleLines(nx - 5, ny - 12, 10, 24, BLACK);
        }
    }

    /* Aim reticle & Player sprite (only when in viewport) */
    int ax = side_w + (s->aim_tx - s->cam_tx) * px;
    int ay = (s->aim_ty - s->cam_ty) * px;
    if (!env->client->tour_mode && ax >= side_w && ax < win_w && ay >= 0 && ay < view_h) {
        DrawRectangleLines(ax, ay, px, px, (Color){255, 230, 80, 180});
    }

    int plx = side_w + (int)((s->player_x / 16.0f - (float)s->cam_tx) * (float)px);
    int ply = (int)((s->player_y / 16.0f - (float)s->cam_ty) * (float)px);
    if (plx >= side_w && plx < win_w && ply >= 0 && ply < view_h) {
        DrawRectangle(plx - 6, ply - 16, 12, 5, (Color){118, 72, 42, 255});
        DrawRectangle(plx - 5, ply - 11, 10, 7, (Color){246, 206, 168, 255});
        DrawRectangle(plx + (s->player_dir > 0 ? 1 : -3), ply - 9, 2, 2, BLACK);
        DrawRectangle(plx - 6, ply - 4, 12, 11, (Color){74, 134, 214, 255});
        DrawRectangle(plx - 5, ply + 7, 10, 8, (Color){68, 74, 96, 255});
        DrawRectangle(plx - 6, ply + 15, 12, 4, (Color){82, 52, 34, 255});
        DrawRectangleLines(plx - 6, ply - 16, 12, 35, (Color){18, 18, 22, 220});

        if (s->item_anim > 0 && s->item_anim_max > 0) {
            float frac = 1.0f - (float)s->item_anim / (float)s->item_anim_max;
            float ang = (-1.3f + frac * 2.4f) * (float)s->player_dir;
            int tx2 = plx + (int)(sinf(ang) * 20.0f) + s->player_dir * 4;
            int ty2 = ply - 2 - (int)(cosf(ang) * 20.0f);
            DrawLineEx((Vector2){(float)plx, (float)(ply - 2)},
                       (Vector2){(float)tx2, (float)ty2}, 3.0f, (Color){222, 152, 92, 255});
        }
    }

    if (tour_label) {
        int tw = MeasureText(tour_label, 16) + 24;
        DrawRectangle(side_w + 14, 12, tw, 30, (Color){10, 12, 18, 215});
        DrawRectangleLines(side_w + 14, 12, tw, 30, (Color){0, 210, 220, 255});
        DrawText(tour_label, side_w + 26, 19, 16, RAYWHITE);
    }

    /* Top-right "agent obs" inset panel (PufferLib craftax.h style) */
    const int obs_cols = 21, obs_rows = 15, cell = 7;
    const int panel_w = obs_cols * cell + 16;
    const int panel_h = obs_rows * cell + 58;
    const int panel_x = win_w - panel_w - 10;
    const int panel_y = 10;
    DrawRectangle(panel_x, panel_y, panel_w, panel_h, (Color){8, 10, 14, 232});
    DrawRectangleLines(panel_x, panel_y, panel_w, panel_h, (Color){0, 210, 220, 255});
    DrawText("agent obs", panel_x + 8, panel_y + 6, 14, WHITE);
    DrawText("21x15 tiles", panel_x + panel_w - 68, panel_y + 8, 10, (Color){140, 168, 174, 255});
    const float* obs = env->agents[0].observations;
    int gx = panel_x + 8, gy = panel_y + 24;
    if (obs) {
        for (int r = 0; r < obs_rows; r++) {
            for (int c = 0; c < obs_cols; c++) {
                float v = obs[r * obs_cols + c];
                DrawRectangle(gx + c * cell, gy + r * cell, cell, cell, lum_obs_code_color(v));
            }
        }
    }
    DrawRectangleLines(gx + (obs_cols / 2) * cell, gy + (obs_rows / 2) * cell, cell, cell, WHITE);
    float val = env->predicted_value;
    Color vc = val > 0.05f ? (Color){110, 255, 140, 255}
             : val < -0.05f ? (Color){255, 120, 120, 255} : WHITE;
    const char* vlabel = TextFormat("V(o, h) = %.2f", val);
    DrawText(vlabel, panel_x + (panel_w - MeasureText(vlabel, 14)) / 2,
             gy + obs_rows * cell + 10, 14, vc);

    /* Left sidebar: PufferLib Milestones + Resources */
    DrawRectangle(0, 0, side_w, win_h, (Color){14, 16, 22, 255});
    DrawLine(side_w - 1, 0, side_w - 1, win_h, (Color){44, 52, 66, 255});
    DrawText("TERRARIA", 14, 12, 18, (Color){0, 214, 226, 255});
    DrawText("Luminite 1.4.4.9 C11", 14, 32, 11, (Color){144, 154, 170, 255});

    int n_ms = __builtin_popcount(s->milestone_mask);
    DrawText(TextFormat("Milestones  %d / 20", n_ms), 14, 54, 13, RAYWHITE);
    for (int i = 0; i < 20; i++) {
        int my = 74 + i * 18;
        int done = (s->milestone_mask & (1u << i)) != 0;
        DrawCircle(20, my + 5, 3.5f, done ? (Color){68, 226, 118, 255} : (Color){54, 60, 74, 255});
        DrawText(k_lum_milestones[i], 30, my, 12,
                 done ? (Color){220, 255, 226, 255} : (Color){106, 114, 128, 255});
    }

    int ry_res = 444;
    DrawLine(12, ry_res - 6, side_w - 12, ry_res - 6, (Color){40, 46, 58, 255});
    DrawText(TextFormat("Wood   %3d   Stone %3d", s->wood, s->stone), 14, ry_res, 12, (Color){216, 222, 232, 255});
    DrawText(TextFormat("Ore    %3d   Bars  %3d", s->ore, s->bars), 14, ry_res + 17, 12, (Color){216, 222, 232, 255});
    DrawText(TextFormat("Kills  %3d   Ret %+.2f", s->kills, s->ep_ret), 14, ry_res + 34, 12, (Color){130, 232, 168, 255});
    DrawText(TextFormat("Seed %d  (%dx%d)", s->world_seed, s->world_w, s->world_h), 14, ry_res + 56, 11, (Color){120, 130, 146, 255});
    DrawText(TextFormat("Step %d  Tick %d", s->ep_len, s->ticks), 14, ry_res + 72, 11, (Color){120, 130, 146, 255});
    DrawText("PufferLib 5.0", 14, win_h - 20, 11, (Color){0, 186, 198, 255});

    /* Bottom HUD bar */
    DrawRectangle(side_w, view_h, view_w, hud_h, (Color){16, 18, 25, 255});
    DrawLine(side_w, view_h, win_w, view_h, (Color){44, 52, 66, 255});

    int hp_x = side_w + 14, hp_y = view_h + 14, hp_w = 136, hp_h = 26;
    float hp_frac = s->life_max > 0 ? (float)s->life / (float)s->life_max : 0.0f;
    if (hp_frac < 0.0f) hp_frac = 0.0f;
    if (hp_frac > 1.0f) hp_frac = 1.0f;
    DrawRectangle(hp_x, hp_y, hp_w, hp_h, (Color){46, 22, 28, 255});
    DrawRectangle(hp_x, hp_y, (int)((float)hp_w * hp_frac), hp_h, (Color){214, 52, 68, 255});
    DrawRectangleLines(hp_x, hp_y, hp_w, hp_h, (Color){244, 120, 130, 255});
    DrawText(TextFormat("HP %d/%d", s->life, s->life_max), hp_x + 26, hp_y + 6, 14, WHITE);

    int hb_x = hp_x + hp_w + 18;
    int hb_y = view_h + 10;
    for (int i = 0; i < 10; i++) {
        int sx = hb_x + i * 42;
        int sel = (i == s->selected_slot);
        DrawRectangle(sx, hb_y, 38, 36, sel ? (Color){44, 52, 72, 255} : (Color){26, 30, 40, 255});
        DrawRectangleLines(sx, hb_y, 38, 36, sel ? (Color){250, 214, 72, 255} : (Color){68, 76, 94, 255});
        if (s->hotbar_type[i] > 0 && s->hotbar_stack[i] > 0) {
            const char* lbl = lum_hotbar_label(s->hotbar_type[i]);
            DrawText(lbl, sx + 5, hb_y + 6, 11, lum_hotbar_tint(s->hotbar_type[i]));
            if (s->hotbar_stack[i] > 1) {
                DrawText(TextFormat("%d", s->hotbar_stack[i]), sx + 5, hb_y + 21, 11, RAYWHITE);
            }
        }
    }

    DrawText("Hold SHIFT to play", win_w - 156, view_h + 20, 14, (Color){142, 162, 178, 255});

    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env* env) {
    if (!env) return;
    if (env->client) {
        if (env->client->window_ready) CloseWindow();
        free(env->client);
        env->client = NULL;
    }
    if (env->slot) {
        lum_slot_destroy(env->slot);
        env->slot = NULL;
    }
    if (env->owns_bank && env->bank) {
        lum_bank_destroy(env->bank);
        env->bank = NULL;
    }
}
