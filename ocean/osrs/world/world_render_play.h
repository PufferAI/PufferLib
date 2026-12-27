#ifndef OSRS_WORLD_RENDER_PLAY_H
#define OSRS_WORLD_RENDER_PLAY_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "world_render_scene.h"
#include "world_content.h"
#include "world_obs.h"
#include "world_policy_cpu.h"
#include "ocean/osrs_world/world_bot.h"
#include "gen/npc_data.h"
#include "gen/quests/osrs_quest_text_generated.h"

enum {
    PLAY_MENU_MAX = 64,
    PLAY_MENU_HDR_H = 19,
    PLAY_MENU_ROW_H = 15,
    PLAY_MENU_PAD_X = 3,
    PLAY_MENU_CLOSE_MARGIN = 10,
    PLAY_MINIMAP_SIZE = 152,
    PLAY_MINIMAP_R = 73,
    PLAY_MM_TILES = 64,
    PLAY_MM_PX = 256,
    PLAY_MM_REBUILD_MARGIN = 10,
    PLAY_CACHE_SLOTS = 256,
    PLAY_MAX_WORLDS = 16,
    PLAY_TAG_MAX_OTHER = 24,
};

typedef struct {
    int ready;
    int rx0, ry0, rx1, ry1;
    Texture2D tex;
} WorldMapLayer;

typedef struct {
    int open;
    int underground;
    float zoom;
    float cx, cy;
    int dragging;
    Vector2 drag_prev;
    WorldMapLayer surf;
    WorldMapLayer ug;
} WorldMapOverlay;

typedef struct {
    int bot_count;
    int world_count;
    const char* checkpoint;
    uint64_t seed;
    uint32_t life_ticks;
    uint32_t skip_ticks;
    int hidden_hint;
    int layers_hint;
    int rms_norm;
    int greedy;
} PlayConfig;

typedef struct {
    World* w;
    WorldViewMemory mem;
    int mem_dirty;
    WorldEcon econ;
    WobsWorld* obs;
    WbotState* bots;
    WorldLife* life;
    WorldPolicyAgent* pol_agents;
    uint8_t* bot_obs;
    uint8_t* bot_mask;
    WorldInput* inputs;
    uint64_t last_house_zones;
    uint64_t seed;
} PlayWorldSlot;

typedef struct {
    const World* w;
    uint32_t agent;
} PlayVarpCtx;

typedef enum { PLAY_ACT_NOOP, PLAY_ACT_CANCEL, PLAY_ACT_EXAMINE, PLAY_ACT_SPECTATE_FOLLOW } PlayEntryKind;

typedef struct {
    PlayEntryKind kind;
    char verb[32];
    char target[160];
    char suffix[24];
    Color target_col;
    Color suffix_col;
    uint32_t aux_u32;
} PlayMenuEntry;

typedef struct {
    int open;
    int x, y, w, h;
    int scroll, vis_rows;
    PlayMenuEntry entries[PLAY_MENU_MAX];
    int count;
} PlayContextMenu;

typedef struct {
    int id;
    WorldCacheLocInfo info;
} PlayLocCacheSlot;

typedef struct {
    int id;
    WorldCacheNpcInfo info;
} PlayNpcCacheSlot;

typedef struct {
    int id;
    WorldCacheObjInfo info;
} PlayObjCacheSlot;

static const struct { int x, y, plane; } PLAY_CAMERA_PRESETS[] = {
    {3222, 3218, 0},
    {3092, 3243, 0},
    {3212, 3428, 0},
    {3165, 3487, 0},
    {2965, 3380, 0},
    {3096, 9876, 0},
    {2271, 4680, 0},
    {2882, 5311, 2},
    {3565, 3306, 0},
};

typedef struct PlayState {
    WorldScene* scene;
    OsrsWorldStatic* s;
    WorldScratch* sc;
    WorldContentIndex content;
    OsrsWorldReach* reach;
    WorldMarket* market;
    WobsStatic* obs_st;
    WbotStatic* bot_st;
    WorldPolicyCpu* policy;
    const uint8_t** pol_obs_ptrs;
    const uint8_t** pol_mask_ptrs;
    WorldPolicyAgent** pol_pa_ptrs;
    int policy_batch;
    WpolPool obs_pool;
    PlayConfig cfg;

    PlayWorldSlot worlds[PLAY_MAX_WORLDS];
    int world_count;
    int cur_world;

    World* w;

    int bot_count;
    int admin_panel;
    int show_labels;
    uint32_t tag_vis_ids[PLAY_TAG_MAX_OTHER + 1];
    int tag_vis_n;
    uint32_t inspected_agent;
    int cam_free;
    int step_once;
    int life_ended_notified;
    uint32_t pending_ff_ticks;
    int roster_scroll;
    int sync_cx, sync_cy, sync_plane;
    WorldMapOverlay wmap;

    ViewCam cam;
    int dragging;
    Vector2 drag_prev;

    double tick_accum_ms;
    int paused;
    int speed_idx;

    PlayMenuEntry hover[PLAY_MENU_MAX];
    int hover_n;
    PlayContextMenu menu;

    Image mm_img;
    Texture2D mm_tex;
    int mm_ready;
    int mm_cx, mm_cy, mm_plane, mm_baked;
    uint32_t mm_loc_clock;
    double client_accum_ms;

    int quest_scroll;

    PlayLocCacheSlot loc_cache[PLAY_CACHE_SLOTS];
    PlayNpcCacheSlot npc_cache[PLAY_CACHE_SLOTS];
    PlayObjCacheSlot obj_cache[PLAY_CACHE_SLOTS];
} PlayState;

static inline uint32_t play_obs_id(const PlayState* ps) {
    return ps->inspected_agent;
}

static const char* const PLAY_SKILL_NAMES[OSRS_SKILL_COUNT] = {
    "Attack", "Defence", "Strength", "Hitpoints", "Ranged", "Prayer", "Magic", "Cooking",
    "Woodcutting", "Fletching", "Fishing", "Firemaking", "Crafting", "Smithing", "Mining", "Herblore",
    "Agility", "Thieving", "Slayer", "Farming", "Runecraft", "Hunter", "Construction", "Sailing",
};

static const OsrsPrayer PLAY_PRAYER_GRID[29] = {
    OSRS_PRAYER_THICK_SKIN, OSRS_PRAYER_BURST_OF_STRENGTH, OSRS_PRAYER_CLARITY_OF_THOUGHT, OSRS_PRAYER_SHARP_EYE, OSRS_PRAYER_MYSTIC_WILL,
    OSRS_PRAYER_ROCK_SKIN, OSRS_PRAYER_SUPERHUMAN_STRENGTH, OSRS_PRAYER_IMPROVED_REFLEXES, OSRS_PRAYER_RAPID_RESTORE, OSRS_PRAYER_RAPID_HEAL,
    OSRS_PRAYER_PROTECT_ITEM, OSRS_PRAYER_HAWK_EYE, OSRS_PRAYER_MYSTIC_LORE, OSRS_PRAYER_STEEL_SKIN, OSRS_PRAYER_ULTIMATE_STRENGTH,
    OSRS_PRAYER_INCREDIBLE_REFLEXES, OSRS_PRAYER_PROTECT_FROM_MAGIC, OSRS_PRAYER_PROTECT_FROM_MISSILES, OSRS_PRAYER_PROTECT_FROM_MELEE, OSRS_PRAYER_EAGLE_EYE,
    OSRS_PRAYER_MYSTIC_MIGHT, OSRS_PRAYER_RETRIBUTION, OSRS_PRAYER_REDEMPTION, OSRS_PRAYER_SMITE, OSRS_PRAYER_PRESERVE,
    OSRS_PRAYER_CHIVALRY, OSRS_PRAYER_PIETY, OSRS_PRAYER_RIGOUR, OSRS_PRAYER_AUGURY,
};

static const char* const PLAY_PRAYER_NAMES[OSRS_PRAYER_COUNT] = {
    "Thick Skin", "Burst of Strength", "Clarity of Thought", "Sharp Eye", "Mystic Will",
    "Rock Skin", "Superhuman Strength", "Improved Reflexes", "Rapid Restore", "Rapid Heal",
    "Protect Item", "Hawk Eye", "Mystic Lore", "Steel Skin", "Ultimate Strength",
    "Incredible Reflexes", "Protect from Magic", "Protect from Missiles", "Protect from Melee", "Eagle Eye",
    "Mystic Might", "Retribution", "Redemption", "Smite", "Preserve",
    "Chivalry", "Deadeye", "Mystic Vigour", "Piety", "Rigour", "Augury", "Zeal",
};

static const char* const PLAY_STD_SPELL_NAMES[SKILL_BOOK_SLOTS] = {
    "Home Tele", NULL, NULL, "Wind Strike", NULL, "Opal Bolt", "Water Strike", "Sapph Bolt", "Lvl-1 Ench", "Earth Strike",
    NULL, "Fire Strike", "Jade Bolt", "Bones->Ban", "Wind Bolt", NULL, "Bind", "Low Alch", "Water Bolt", "Pearl Bolt",
    "Varrock Tele", "Emer Bolt", "Lvl-2 Ench", "Earth Bolt", "Topaz Bolt", "Lumby Tele", "Telegrab", "Fire Bolt", "Falador Tele", NULL,
    NULL, "Wind Blast", NULL, "Superheat", "Camelot Tele", "Water Blast", NULL, "Ruby Bolt", "Lvl-3 Ench", NULL,
    NULL, "Snare", NULL, "Earth Blast", NULL, "High Alch", "Chg Water", NULL, "Diam Bolt", "Lvl-4 Ench",
    NULL, "Fire Blast", "Bones->Pch", "Chg Earth", NULL, NULL, NULL, NULL, "Wind Wave", "Chg Fire",
    NULL, "Water Wave", "Chg Air", NULL, NULL, "Dstone Bolt", "Lvl-5 Ench", "Earth Wave", NULL, NULL,
    "Fire Wave", "Entangle", NULL, NULL, "Wind Surge", NULL, "Tele Block", "Water Surge", "Onyx Bolt", "Lvl-6 Ench",
    "Earth Surge", NULL, "Lvl-7 Ench", "Fire Surge",
};

static const char* const PLAY_ANC_SPELL_NAMES[25] = {
    "Edge Home", "Smoke Rush", "Shadow Rush", "Paddewwa", "Blood Rush", "Ice Rush", "Senntisten", "Smoke Burst",
    "Shadow Burst", "Kharyrll", "Blood Burst", "Ice Burst", "Lassar", "Smoke Blitz", "Shadow Blitz", "Dareeyak",
    "Blood Blitz", "Ice Blitz", "Carrallanger", "Smoke Barr", "Shadow Barr", "Annakarl", "Blood Barr", "Ice Barr", "Ghorrock",
};

/* Exact live-cache graphic.sym archive IDs (on, off) for Standard, Ancient, and Lunar SKILL_BOOKS slots. */
static const int16_t PLAY_STD_SPELL_SPRITES[SKILL_BOOK_SLOTS][2] = {
    [0] = {356, 406},  [3] = {15, 65},    [5] = {358, 408},  [6] = {17, 67},    [7] = {358, 408},
    [8] = {18, 68},    [9] = {19, 69},    [11] = {21, 71},   [12] = {358, 408}, [13] = {22, 72},
    [14] = {23, 73},   [16] = {319, 369}, [17] = {25, 75},   [18] = {26, 76},   [19] = {358, 408},
    [20] = {27, 77},   [21] = {358, 408}, [22] = {28, 78},   [23] = {29, 79},   [24] = {358, 408},
    [25] = {30, 80},   [26] = {31, 81},   [27] = {32, 82},   [28] = {33, 83},   [29] = {34, 84},
    [31] = {35, 85},   [33] = {36, 86},   [34] = {37, 87},   [35] = {38, 88},   [37] = {358, 408},
    [38] = {39, 89},   [41] = {320, 370}, [43] = {40, 90},   [45] = {41, 91},   [46] = {42, 92},
    [48] = {358, 408}, [49] = {43, 93},   [51] = {44, 94},   [52] = {354, 404}, [53] = {45, 95},
    [58] = {46, 96},   [59] = {47, 97},   [61] = {48, 98},   [62] = {49, 99},   [65] = {358, 408},
    [66] = {50, 100},  [67] = {51, 101},  [70] = {52, 102},  [71] = {321, 371}, [74] = {362, 412},
    [76] = {352, 402}, [77] = {363, 413}, [78] = {358, 408}, [79] = {353, 403}, [80] = {364, 414},
    [82] = {361, 411}, [83] = {365, 415},
};

static const int16_t PLAY_ANC_SPELL_SPRITES[25][2] = {
    {356, 406}, {329, 379}, {337, 387}, {341, 391}, {333, 383},
    {325, 375}, {342, 392}, {330, 380}, {338, 388}, {343, 393},
    {334, 384}, {326, 376}, {344, 394}, {331, 381}, {339, 389},
    {345, 395}, {335, 385}, {327, 377}, {346, 396}, {332, 382},
    {340, 390}, {347, 397}, {336, 386}, {328, 378}, {348, 398},
};

static const int16_t PLAY_LUN_SPELL_SPRITES[44][2] = {
    [1] = {543, 593},  [5] = {568, 618},  [18] = {585, 635}, [20] = {548, 598},
    [22] = {583, 633}, [25] = {550, 600}, [27] = {552, 602},
};

static const char* const PLAY_LUN_SPELL_NAMES[44] = {
    [1] = "Bake Pie", [5] = "Astral Contact", [18] = "Spin Flax", [20] = "Superglass Make",
    [22] = "Tan Leather", [25] = "String Jewellery", [27] = "Magic Imbue",
};

static const WorldCacheLocInfo* play_loc_info(PlayState* ps, int loc_id) {
    int idx = (int)((uint32_t)loc_id * 2654435761u) & (PLAY_CACHE_SLOTS - 1);
    PlayLocCacheSlot* s = &ps->loc_cache[idx];
    if (s->id != loc_id) {
        s->id = loc_id;
        world_cache_loc_info(ps->scene->cache, loc_id, &s->info);
    }
    return &s->info;
}

static const WorldCacheNpcInfo* play_npc_info(PlayState* ps, int npc_id) {
    int idx = (int)((uint32_t)npc_id * 2654435761u) & (PLAY_CACHE_SLOTS - 1);
    PlayNpcCacheSlot* s = &ps->npc_cache[idx];
    if (s->id != npc_id) {
        s->id = npc_id;
        world_cache_npc_info(ps->scene->cache, npc_id, &s->info);
    }
    return &s->info;
}

static const WorldCacheObjInfo* play_obj_info(PlayState* ps, int obj_id) {
    int idx = (int)((uint32_t)obj_id * 2654435761u) & (PLAY_CACHE_SLOTS - 1);
    PlayObjCacheSlot* s = &ps->obj_cache[idx];
    if (s->id != obj_id) {
        s->id = obj_id;
        world_cache_obj_info(ps->scene->cache, obj_id, &s->info);
    }
    return &s->info;
}

static uint32_t play_icon_bucket_qty(uint32_t qty) {
    if (qty >= 10000) return 10000;
    if (qty >= 1000) return 1000;
    if (qty >= 250) return 250;
    if (qty >= 100) return 100;
    if (qty >= 25) return 25;
    if (qty >= 5) return 5;
    return qty ? qty : 1;
}

static Texture2D play_item_icon(PlayState* ps, uint16_t obj, uint32_t qty) {
    return world_ui_icon(&ps->scene->ui, obj, play_icon_bucket_qty(qty));
}

static void play_draw_item_icon(PlayState* ps, uint16_t obj, uint32_t qty, int x, int y) {
    Texture2D tex = play_item_icon(ps, obj, qty);
    DrawTexture(tex, x, y, WHITE);
    if (qty > 1 || osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
        char buf[16];
        gui_format_stack_quantity((int)qty, buf, sizeof(buf));
        Color col = gui_stack_text_color((int)qty);
        osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], buf, x + 1, y + 10, col, OSRS_TEXT_SHADOWED);
    }
}

static void play_worn_cb(const void* ctx, uint32_t agent, uint16_t out[WORLD_WORN_SLOTS]) {
    memcpy(out, ((const World*)ctx)->agents[agent].worn.obj, sizeof(uint16_t) * WORLD_WORN_SLOTS);
}

static int32_t play_varp_cb(const void* ctx, uint32_t varp) {
    const PlayVarpCtx* vc = (const PlayVarpCtx*)ctx;
    if (!vc || !vc->w || vc->agent >= vc->w->agent_count || varp > 0xFFFFu) return 0;
    return (int32_t)osrs_quest_var_get(vc->w->agents[vc->agent].quest, (OsrsQuestVarRef){(uint16_t)varp, 0, 31});
}

static void play_bind_world(PlayState* ps, int wi) {
    if (wi < 0) wi = 0;
    if (wi >= ps->world_count) wi = ps->world_count - 1;
    ps->cur_world = wi;
    ps->w = ps->worlds[wi].w;
    if (ps->inspected_agent >= ps->w->agent_count) ps->inspected_agent = 0;
}

static void play_sync_view(PlayState* ps) {
    WorldViewWorn worn = {play_worn_cb, ps->w};
    uint32_t obs_a = play_obs_id(ps);
    int cx = (int)floorf(ps->cam.tx), cy = (int)floorf(ps->cam.ty), pl = ps->cam.plane;
    int rad = ps->scene->stream.draw_radius > WORLD_SCENE_VIEW_RADIUS ? ps->scene->stream.draw_radius : WORLD_SCENE_VIEW_RADIUS;
    world_scene_sync_at(ps->scene, ps->w, &ps->worlds[ps->cur_world].mem, &worn, obs_a, cx, cy, pl, rad);
    ps->sync_cx = cx, ps->sync_cy = cy, ps->sync_plane = pl;
}

static const char* admin_agent_controller(const PlayState* ps, uint32_t agent);
static void admin_select_agent(PlayState* ps, uint32_t agent, int lock_follow);

static inline int play_agent_combat_level(const WorldAgent* a) {
    return world_combat_level(&a->p);
}

static void play_exec_entry(PlayState* ps, const PlayMenuEntry* e) {
    if (e->kind == PLAY_ACT_SPECTATE_FOLLOW) admin_select_agent(ps, e->aux_u32, 1);
}

/* Exact 9-band OSRS combat-level suffix coloring (dn.java:213-273, xy.java:648-693). */
static Color play_combat_col(int local_cb, int target_cb) {
    int d = local_cb - target_cb;
    if (d < -9) return (Color){255,   0,   0, 255}; /* #FF0000 */
    if (d < -6) return (Color){255,  48,   0, 255}; /* #FF3000 */
    if (d < -3) return (Color){255, 112,   0, 255}; /* #FF7000 */
    if (d <  0) return (Color){255, 176,   0, 255}; /* #FFB000 */
    if (d >  9) return (Color){  0, 255,   0, 255}; /* #00FF00 */
    if (d >  6) return (Color){ 64, 255,   0, 255}; /* #40FF00 */
    if (d >  3) return (Color){128, 255,   0, 255}; /* #80FF00 */
    if (d >  0) return (Color){192, 255,   0, 255}; /* #C0FF00 */
    return             (Color){255, 255,   0, 255}; /* #FFFF00 */
}

static void play_push_entry(PlayMenuEntry* out, int* n, PlayMenuEntry e) {
    if (*n < PLAY_MENU_MAX) out[(*n)++] = e;
}

static void wmap_free(WorldMapOverlay* m);

static void play_obs_slice(int i0, int i1, void* raw) {
    PlayWorldSlot* sl = raw;
    for (uint32_t a = (uint32_t)i0; a < (uint32_t)i1; a++) {
        uint8_t* ob = sl->bot_obs + (size_t)a * WOBS_SIZE;
        uint8_t* mk = sl->bot_mask + (size_t)a * WMASK_SIZE;
        WorldLife* l = &sl->life[a];
        const WorldAgent* ag = &sl->w->agents[a];
        l->marks.wealth = world_econ_available_wealth(&sl->econ, sl->w, a);
        world_life_visit(l, ag);
        wobs_write(sl->w, sl->obs, a, l->marks.wealth, ob, mk);
        world_seen_neighbors(l, ag, ob + WOBS_SELF_SEEN);
    }
}

/* Mirrors osrs_world.h:world_env_observe so checkpoint policies receive exact training/eval obs bytes. */
static void play_world_observe(PlayState* ps, PlayWorldSlot* sl) {
    wobs_index(sl->w, sl->obs);
    int n = (int)sl->w->agent_count;
    if (ps->policy) wpol_parallel_for(ps->policy, n, play_obs_slice, sl);
    else wpol_pool_run(&ps->obs_pool, n, play_obs_slice, sl);
}

static void play_world_free(PlayWorldSlot* sl) {
    world_view_memory_free(&sl->mem);
    wobs_world_free(sl->obs);
    free(sl->obs);
    free(sl->bots);
    world_life_free_slots(sl->life, sl->w->agent_count);
    if (sl->pol_agents) {
        for (uint32_t a = 0; a < sl->w->agent_count; a++) wpol_agent_free(&sl->pol_agents[a]);
        free(sl->pol_agents);
    }
    free(sl->bot_obs);
    free(sl->bot_mask);
    free(sl->inputs);
    world_content_detach(sl->w);
    world_econ_free(&sl->econ);
    world_destroy(sl->w);
}

static void play_spawn_worlds(PlayState* ps) {
    uint32_t agents = (uint32_t)ps->bot_count;
    uint64_t base_seed = ps->cfg.seed;
    if (ps->market) {
        memset(ps->market->worlds, 0, sizeof(WmWorld*) * ps->market->n_worlds);
        wm_market_reset(ps->market);
    } else {
        uint64_t market_seed = world_mix64(base_seed + (ps->world_count == 1 ? 0x5C0Eull : 0x4745ull));
        ps->market = wm_market_create((uint32_t)ps->world_count, agents, market_seed);
    }

    const WorldAccount acct = world_account_fresh();

    for (int wi = 0; wi < ps->world_count; wi++) {
        PlayWorldSlot* sl = &ps->worlds[wi];
        if (sl->w) {
            play_world_free(sl);
            *sl = (PlayWorldSlot){0};
        }
        sl->seed = world_mix64(base_seed * 0x9E3779B97F4A7C15ull + (uint64_t)wi);
        sl->w = world_create(ps->s, sl->seed, agents);
        sl->w->reach = ps->reach;
        world_npc_spot_enable(sl->w);
        world_content_attach(sl->w, &ps->content);
        world_econ_init(&sl->econ, sl->w, ps->market, (uint32_t)wi, 1024);
        sl->w->econ = &sl->econ;
        sl->inputs = (WorldInput*)calloc(agents, sizeof(WorldInput));
        sl->life = (WorldLife*)calloc(agents, sizeof(WorldLife));
        if (!sl->inputs || !sl->life) world_abort("world_render_play: slot allocation failed");
        for (uint32_t a = 0; a < agents; a++) world_content_login(sl->w, a, &acct);
        if (!ps->obs_st) ps->obs_st = wobs_static_create(sl->w);
        sl->obs = malloc(sizeof(WobsWorld));
        sl->bot_obs = calloc(agents, WOBS_SIZE);
        sl->bot_mask = calloc(agents, WMASK_SIZE);
        if (!sl->obs || !sl->bot_obs || !sl->bot_mask) world_abort("world_render_play: observation allocation failed");
        wobs_world_init(sl->obs, ps->s, ps->obs_st, agents);
        for (uint32_t a = 0; a < agents; a++) wobs_invalidate(sl->obs, a);
        if (ps->policy) {
            uint32_t group = agents / (uint32_t)ps->policy->num_policies;
            sl->pol_agents = calloc(agents, sizeof(WorldPolicyAgent));
            if (!sl->pol_agents) world_abort("world_render_play: policy agent allocation failed");
            for (uint32_t a = 0; a < agents; a++) {
                uint8_t pidx = (uint8_t)(a / group);
                uint64_t rseed = world_mix64(sl->seed ^ ((uint64_t)a * 0xBF58476D1CE4E5B9ull) ^ 0xA0761D6478BD642Full);
                wpol_agent_init(ps->policy, &sl->pol_agents[a], pidx, rseed);
                /* Batch pointers stay valid until reset. Group by policy, then world, then seat. */
                int row = pidx * ps->policy_batch + wi * (int)group + (int)(a % group);
                ps->pol_obs_ptrs[row] = sl->bot_obs + (size_t)a * WOBS_SIZE;
                ps->pol_mask_ptrs[row] = sl->bot_mask + (size_t)a * WMASK_SIZE;
                ps->pol_pa_ptrs[row] = &sl->pol_agents[a];
            }
        } else {
            if (!ps->bot_st) {
                ps->bot_st = wbot_static_create(ps->s, ps->content.skill, ps->content.other);
                wbot_fields_create(ps->bot_st);
            }
            sl->bots = calloc(agents, sizeof(WbotState));
            if (!sl->bots) world_abort("world_render_play: scripted agent allocation failed");
            for (uint32_t a = 0; a < agents; a++)
                wbot_init(ps->bot_st, &sl->bots[a], (WbotKind)((a + (uint32_t)wi * 5u) % WBOT_KINDS));
        }
        play_world_observe(ps, sl);
        world_view_memory_init(&sl->mem, sl->w);
        sl->mem_dirty = 0;
        sl->last_house_zones = 0;
    }
    ps->life_ended_notified = 0;
    ps->pending_ff_ticks = 0;
    play_bind_world(ps, ps->cur_world < ps->world_count ? ps->cur_world : 0);
}

static void play_step_tick_raw(PlayState* ps, int with_view) {
    /* If running a neural checkpoint, run one batched forward per policy slab across all worlds. */
    if (ps->policy) {
        for (int p = 0; p < ps->policy->num_policies; p++) {
            int first = p * ps->policy_batch;
            wpol_forward_batch(ps->policy, p, ps->policy_batch, ps->pol_obs_ptrs + first,
                               ps->pol_mask_ptrs + first, ps->pol_pa_ptrs + first);
        }
    }

    for (int wi = 0; wi < ps->world_count; wi++) {
        PlayWorldSlot* sl = &ps->worlds[wi];
        memset(sl->inputs, 0, (size_t)sl->w->agent_count * sizeof(WorldInput));
        if (sl->pol_agents) {
            for (uint32_t a = 0; a < sl->w->agent_count; a++) {
                uint8_t* mk = sl->bot_mask + (size_t)a * WMASK_SIZE;
                wobs_decode(sl->w, sl->obs, a, sl->pol_agents[a].last_actions, mk, &sl->inputs[a]);
            }
        } else {
            for (uint32_t a = 0; a < sl->w->agent_count; a++) {
                int act[WHEAD_N] = {0};
                uint8_t* ob = sl->bot_obs + (size_t)a * WOBS_SIZE;
                uint8_t* mk = sl->bot_mask + (size_t)a * WMASK_SIZE;
                wbot_act(ps->bot_st, &sl->bots[a], sl->w, a, ob, mk, act);
                wobs_decode(sl->w, sl->obs, a, act, mk, &sl->inputs[a]);
            }
        }
        if (with_view) {
            if (sl->mem_dirty) {
                world_view_memory_reset(&sl->mem, sl->w);
                sl->mem_dirty = 0;
            }
            world_view_tick_begin(&sl->mem, sl->w);
        }
        world_econ_tick_begin(&sl->econ);
        world_step(sl->w, ps->sc, sl->inputs);
        world_content_tick(sl->w);
        world_econ_settle_shops(&sl->econ, sl->w);
        if (with_view) world_view_tick_end(&sl->mem, sl->w);
        play_world_observe(ps, sl);
        wm_world_done(ps->market, sl->w->tick);
    }

    if (ps->cfg.life_ticks > 0 && !ps->life_ended_notified && ps->w->tick >= ps->cfg.life_ticks) {
        ps->life_ended_notified = 1;
        ps->paused = 1;
        ps->pending_ff_ticks = 0;
    }
}

static void play_center_observer(PlayState* ps) {
    const WorldAgent* a = &ps->w->agents[play_obs_id(ps)];
    ps->cam.tx = a->p.x + 0.5f;
    ps->cam.ty = a->p.y + 0.5f;
    ps->cam.plane = a->plane;
}

static void play_update_observer(PlayState* ps) {
    PlayWorldSlot* cur = &ps->worlds[ps->cur_world];
    uint32_t obs_a = play_obs_id(ps);
    if (ps->w->con && ps->w->con->agents[obs_a].zones != cur->last_house_zones) {
        cur->last_house_zones = ps->w->con->agents[obs_a].zones;
        world_scene_houses(ps->scene, ps->w);
    }
    if (!ps->cam_free) play_center_observer(ps);
}

static void play_sync_after_jump(PlayState* ps, int settle_scene) {
    for (int wi = 0; wi < ps->world_count; wi++) {
        PlayWorldSlot* sl = &ps->worlds[wi];
        sl->mem_dirty = wi != ps->cur_world;
        if (!sl->mem_dirty) world_view_memory_reset(&sl->mem, sl->w);
    }
    play_update_observer(ps);
    ps->mm_cx = -1;
    if (settle_scene) world_scene_settle(ps->scene, ps->cam.tx, ps->cam.ty);
    play_sync_view(ps);
}

static void play_fast_forward(PlayState* ps, uint32_t ticks, int log_progress) {
    if (!ticks) return;
    double t0 = world_scene_now_ms();
    for (uint32_t k = 0; k < ticks; k++) {
        play_step_tick_raw(ps, 0);
        if (log_progress && ((k + 1) % 10000u == 0u || k + 1 == ticks)) {
            double dt = (world_scene_now_ms() - t0) * 0.001;
            printf("world_view: fast-forward %u / %u ticks (t=%u, %.1f ticks/s)\n",
                   k + 1, ticks, ps->w->tick, dt > 1e-6 ? (double)(k + 1) / dt : 0.0);
            fflush(stdout);
        }
        if (ps->cfg.life_ticks > 0 && ps->life_ended_notified && ps->w->tick >= ps->cfg.life_ticks) break;
    }
    play_sync_after_jump(ps, 1);
}

static void play_reset_server(PlayState* ps) {
    play_spawn_worlds(ps);
    world_scene_reset_locs(ps->scene);
    ps->cam_free = 0;
    play_center_observer(ps);
    ps->tick_accum_ms = 0.0;
    ps->paused = 0;
    ps->mm_cx = -1;
    world_scene_settle(ps->scene, ps->cam.tx, ps->cam.ty);
    play_sync_view(ps);
}

typedef struct {
    const OsrsWorldStatic* s;
    OsrsWorldReach* out;
} PlayReachBootCtx;

static void* play_reach_boot_worker(void* arg) {
    PlayReachBootCtx* ctx = (PlayReachBootCtx*)arg;
    ctx->out = osrs_world_reach_create(ctx->s);
    return NULL;
}

static void play_init_cfg(PlayState* ps, WorldScene* scene, OsrsWorldStatic* s, WorldScratch* sc, const PlayConfig* cfg) {
    memset(ps, 0, sizeof(*ps));
    ps->scene = scene;
    ps->s = s;
    ps->sc = sc;
    ps->cfg = *cfg;
    ps->admin_panel = 1;
    ps->show_labels = 1;
    ps->speed_idx = 2; /* 1.0x = 600ms/tick (OSRS real-time default) */
    if (cfg->world_count < 1 || cfg->world_count > PLAY_MAX_WORLDS) world_abort("world_render_play: invalid world count");
    if (cfg->bot_count < 1 || cfg->bot_count > WORLD_MEGA_MAX_AGENTS)
        world_abort("world_render_play: invalid agents per world");
    ps->world_count = cfg->world_count;
    ps->bot_count = cfg->bot_count;
    for (int i = 0; i < PLAY_CACHE_SLOTS; i++) ps->loc_cache[i].id = ps->npc_cache[i].id = ps->obj_cache[i].id = -1;

    /* Overlap full-world reachability table construction (~0.9s) with skill/obs/checkpoint initialization. */
    PlayReachBootCtx reach_ctx = {s, NULL};
    pthread_t reach_tid;
    int reach_async = (pthread_create(&reach_tid, NULL, play_reach_boot_worker, &reach_ctx) == 0);

    ps->content = world_content_index_create(s);

    uint32_t agents = (uint32_t)ps->bot_count;
    if (cfg->checkpoint) {
        int seats = ps->world_count * (int)agents;
        ps->policy = wpol_load(cfg->checkpoint, cfg->hidden_hint, cfg->layers_hint, cfg->rms_norm, cfg->greedy, seats);
        if (agents % (uint32_t)ps->policy->num_policies)
            world_abort("world_render_play: agents per world must be a multiple of checkpoint policies");
        ps->policy_batch = seats / ps->policy->num_policies;
        ps->pol_obs_ptrs = malloc((size_t)seats * sizeof(*ps->pol_obs_ptrs));
        ps->pol_mask_ptrs = malloc((size_t)seats * sizeof(*ps->pol_mask_ptrs));
        ps->pol_pa_ptrs = malloc((size_t)seats * sizeof(*ps->pol_pa_ptrs));
        if (!ps->pol_obs_ptrs || !ps->pol_mask_ptrs || !ps->pol_pa_ptrs)
            world_abort("world_render_play: policy pointer buffer OOM");
    } else if (agents >= (uint32_t)WPOL_PARALLEL_MIN) {
        wpol_pool_init(&ps->obs_pool, 0);
    }
    if (reach_async) {
        pthread_join(reach_tid, NULL);
        ps->reach = reach_ctx.out;
    } else {
        ps->reach = osrs_world_reach_create(s);
    }
    play_spawn_worlds(ps);
    world_scene_reset_locs(scene);
    scene->gui.active_tab = GUI_TAB_STATS;

    const WorldAgent* a0 = &ps->w->agents[0];
    ps->cam = (ViewCam){a0->p.x + 0.5f, a0->p.y + 0.5f, 0.0f, 0.72f, 20.0f, a0->plane, 0, WORLD_LEVELS - 1};
    world_scene_settle(scene, ps->cam.tx, ps->cam.ty);
    play_sync_view(ps);

    if (cfg->skip_ticks > 0) play_fast_forward(ps, cfg->skip_ticks, 1);
}

static void play_destroy(PlayState* ps) {
    wmap_free(&ps->wmap);
    if (ps->mm_ready) {
        UnloadTexture(ps->mm_tex);
        UnloadImage(ps->mm_img);
    }
    for (int wi = 0; wi < ps->world_count; wi++) play_world_free(&ps->worlds[wi]);
    free(ps->pol_obs_ptrs);
    free(ps->pol_mask_ptrs);
    free(ps->pol_pa_ptrs);
    wpol_pool_destroy(&ps->obs_pool);
    wpol_free(ps->policy);

    free(ps->obs_st);
    if (ps->bot_st) wbot_static_free(ps->bot_st);
    wm_market_free(ps->market);
    world_content_index_destroy(&ps->content);
    osrs_world_reach_free(ps->reach);
}

static void play_step_tick(PlayState* ps) {
    play_step_tick_raw(ps, 1);
    play_update_observer(ps);
    play_sync_view(ps);
}

/* ---- 3D picking ---- */

static int play_pick_terrain(const WorldStream* s, Ray ray, int plane, int* out_tx, int* out_ty, float* out_dist) {
    float prev_t = 0.5f;
    float prev_diff = 1e9f;
    int have_prev = 0;
    for (float t = 0.5f; t < 110.0f; t += 0.35f) {
        Vector3 p = {ray.position.x + ray.direction.x * t, ray.position.y + ray.direction.y * t, ray.position.z + ray.direction.z * t};
        float wx = p.x, wy = -p.z;
        const WorldRegionBake* b = world_stream_region(s, (int)floorf(wx), (int)floorf(wy));
        if (!b) { have_prev = 0; continue; }
        float g = world_bake_ground(b, wx, wy, plane);
        float diff = p.y - g;
        if (have_prev && prev_diff >= 0.0f && diff <= 0.0f) {
            float lo = prev_t, hi = t;
            for (int k = 0; k < 6; k++) {
                float mid = 0.5f * (lo + hi);
                Vector3 mp = {ray.position.x + ray.direction.x * mid, ray.position.y + ray.direction.y * mid, ray.position.z + ray.direction.z * mid};
                const WorldRegionBake* mb = world_stream_region(s, (int)floorf(mp.x), (int)floorf(-mp.z));
                float mg = mb ? world_bake_ground(mb, mp.x, -mp.z, plane) : g;
                if (mp.y - mg >= 0.0f) lo = mid;
                else hi = mid;
            }
            float hit_t = 0.5f * (lo + hi);
            Vector3 hp = {ray.position.x + ray.direction.x * hit_t, ray.position.y + ray.direction.y * hit_t, ray.position.z + ray.direction.z * hit_t};
            *out_tx = (int)floorf(hp.x);
            *out_ty = (int)floorf(-hp.z);
            *out_dist = hit_t;
            return 1;
        }
        prev_t = t;
        prev_diff = diff;
        have_prev = 1;
    }
    return 0;
}

enum {
    PLAY_PICK_NPC = 0,
    PLAY_PICK_OBJ = 1,
    PLAY_PICK_PLAYER = 2,
    PLAY_PICK_SIM_LOC = 3,
    PLAY_PICK_STATIC_LOC = 4,
};

typedef struct {
    float dist;
    int prio;
    int kind;
    uint32_t handle;
    uint32_t tile;
    uint32_t cache_id;
    uint16_t type;
    uint8_t shape_angle;
} PlayPickHit;

static int play_pick_cmp(const void* pa, const void* pb) {
    const PlayPickHit* a = (const PlayPickHit*)pa;
    const PlayPickHit* b = (const PlayPickHit*)pb;
    float dd = a->dist - b->dist;
    if (dd < -0.05f) return -1;
    if (dd > 0.05f) return 1;
    if (a->prio != b->prio) return a->prio - b->prio;
    return (a->dist > b->dist) - (a->dist < b->dist);
}

static int play_pick_has_loc(const PlayPickHit* hits, int n, uint32_t tile, uint8_t shape_angle) {
    for (int i = 0; i < n; i++) {
        if ((hits[i].kind == PLAY_PICK_SIM_LOC || hits[i].kind == PLAY_PICK_STATIC_LOC) &&
            hits[i].tile == tile && hits[i].shape_angle == shape_angle)
            return 1;
    }
    return 0;
}

static float play_loc_ground(const WorldRegionBake* b, float wx, float wy, int logical_plane, uint8_t loc_plane, uint8_t loc_level) {
    if (loc_plane != 0xFF) return world_bake_ground(b, wx, wy, logical_plane);
    float lx = wx - (float)(b->rx * WORLD_SQUARE), ly = wy - (float)(b->ry * WORLD_SQUARE);
    if (lx < 0.0f) lx = 0.0f;
    if (ly < 0.0f) ly = 0.0f;
    if (lx >= (float)WORLD_SQUARE) lx = (float)WORLD_SQUARE - 1e-4f;
    if (ly >= (float)WORLD_SQUARE) ly = (float)WORLD_SQUARE - 1e-4f;
    return -world_region_height(b, loc_level, lx, ly) / 128.0f;
}

static BoundingBox play_loc_bbox(int lx, int ly, float sx, float sy, float g, float h, uint8_t shape_angle) {
    int loc_type = shape_angle >> 2;
    int rot = shape_angle & 3;
    if (loc_type == 0 || loc_type == 4 || loc_type == 5) {
        const float thick = 0.25f;
        if (rot == 0) return (BoundingBox){{(float)lx, g, -(ly + sy)}, {(float)lx + thick, g + h, -(float)ly}};
        if (rot == 1) return (BoundingBox){{(float)lx, g, -(ly + sy)}, {(float)lx + sx, g + h, -(ly + sy - thick)}};
        if (rot == 2) return (BoundingBox){{(float)lx + sx - thick, g, -(ly + sy)}, {(float)lx + sx, g + h, -(float)ly}};
        return (BoundingBox){{(float)lx, g, -(ly + thick)}, {(float)lx + sx, g + h, -(float)ly}};
    }
    return (BoundingBox){{(float)lx, g, -(ly + sy)}, {(float)lx + sx, g + h, -(float)ly}};
}

static void play_build_world_hover(PlayState* ps, Camera3D cam, float mx, float my, float frac) {
    ps->hover_n = 0;
    uint32_t obs_a = play_obs_id(ps);
    const WorldAgent* obs_agent = &ps->w->agents[obs_a];
    int plane = ps->cam_free ? ps->cam.plane : obs_agent->plane;
    int local_cb = play_agent_combat_level(obs_agent);
    PlayVarpCtx vctx = {ps->w, obs_a};
    WorldViewVars vars = {play_varp_cb, &vctx};

    Ray ray = GetScreenToWorldRay((Vector2){mx, my}, cam);
    int tx = 0, ty = 0;
    float tdist = 1e9f;
    int hit_terrain = play_pick_terrain(&ps->scene->stream, ray, plane, &tx, &ty, &tdist);

    PlayPickHit hits[128];
    int hit_n = 0;

    /* 1. Entities: Players/Agents, NPCs, Ground items (interpolated by frac). */
    for (int i = 0; i < ps->scene->view_count && hit_n < 128; i++) {
        const WorldViewEntity* e = &ps->scene->view[i];
        if (e->kind == WORLD_VIEW_SPOT) continue;
        if ((int)osrs_world_tile_plane(e->tile) != plane) continue;
        float px = (float)osrs_world_tile_x(e->prev_tile), py = (float)osrs_world_tile_y(e->prev_tile);
        float ex = (float)osrs_world_tile_x(e->tile), ey = (float)osrs_world_tile_y(e->tile);
        if (fabsf(ex - px) > 2.0f || fabsf(ey - py) > 2.0f) px = ex, py = ey;
        float size = 1.0f, h = 1.85f;
        uint32_t cache_id = 0;
        if (e->kind == WORLD_VIEW_NPC) {
            uint32_t spawn = e->id & ~WORLD_VIEW_ID_NPC;
            uint16_t raw_npc = world_npc_type(ps->w, spawn);
            int resolved = world_cache_npc_resolve(ps->scene->cache, (int)raw_npc, &vars);
            if (resolved < 0) continue;
            cache_id = (uint32_t)resolved;
            size = (float)ps->w->npcs[spawn].size;
            if (size < 1.0f) size = 1.0f;
            h = size > 1.0f ? 2.2f : 1.55f;
        } else if (e->kind == WORLD_VIEW_OBJ) {
            h = 0.45f;
            cache_id = e->obj;
        }
        float cx = px + (ex - px) * frac + size * 0.5f;
        float cy = py + (ey - py) * frac + size * 0.5f;
        const WorldRegionBake* b = world_stream_region(&ps->scene->stream, (int)floorf(cx), (int)floorf(cy));
        if (!b) continue;
        float g = world_bake_ground(b, cx, cy, plane);
        float half = e->kind == WORLD_VIEW_OBJ ? 0.30f : size * 0.42f;
        BoundingBox box = {{cx - half, g, -(cy + half)}, {cx + half, g + h, -(cy - half)}};
        RayCollision rc = GetRayCollisionBox(ray, box);
        if (!rc.hit || (hit_terrain && rc.distance > tdist + 0.5f)) continue;
        int kind = e->kind == WORLD_VIEW_NPC ? PLAY_PICK_NPC : e->kind == WORLD_VIEW_OBJ ? PLAY_PICK_OBJ : PLAY_PICK_PLAYER;
        int prio = kind;
        hits[hit_n++] = (PlayPickHit){rc.distance, prio, kind, e->id, e->tile, cache_id,
                                      e->kind == WORLD_VIEW_OBJ ? e->obj : e->npc, 0};
    }

    /* Local ray tile window covering terrain hit and foreground objects along the ray. */
    int win_x0, win_x1, win_y0, win_y1;
    if (hit_terrain) {
        win_x0 = tx - 8; win_x1 = tx + 8;
        win_y0 = ty - 8; win_y1 = ty + 8;
        float t_fg = tdist > 10.0f ? tdist - 10.0f : 1.0f;
        int fx = (int)floorf(ray.position.x + ray.direction.x * t_fg);
        int fy = (int)floorf(-(ray.position.z + ray.direction.z * t_fg));
        if (fx - 3 < win_x0) win_x0 = fx - 3;
        if (fx + 3 > win_x1) win_x1 = fx + 3;
        if (fy - 3 < win_y0) win_y0 = fy - 3;
        if (fy + 3 > win_y1) win_y1 = fy + 3;
    } else {
        int cx0 = (int)floorf(ps->cam.tx), cy0 = (int)floorf(ps->cam.ty);
        win_x0 = cx0 - 12; win_x1 = cx0 + 12;
        win_y0 = cy0 - 12; win_y1 = cy0 + 12;
    }
    if (win_x1 - win_x0 > 32) { int mid = (win_x0 + win_x1) / 2; win_x0 = mid - 16; win_x1 = mid + 16; }
    if (win_y1 - win_y0 > 32) { int mid = (win_y0 + win_y1) / 2; win_y0 = mid - 16; win_y1 = mid + 16; }

    /* 2a. Sim/interactive locs from world_zone_locs (carries exact sim def & shape_angle for gameplay). */
    int zx0 = win_x0 >> 3, zx1 = win_x1 >> 3;
    int zy0 = win_y0 >> 3, zy1 = win_y1 >> 3;
    WorldLoc zlocs[256];
    for (int zx = zx0; zx <= zx1; zx++) {
        for (int zy = zy0; zy <= zy1; zy++) {
            uint32_t zone = osrs_world_zone(ps->s, (uint32_t)(zx << 3), (uint32_t)(zy << 3), (uint32_t)plane);
            if (zone >> 8 == OSRS_WORLD_VOID_SLOT) continue;
            int n = world_zone_locs(ps->w, zone, zlocs, 256);
            for (int i = 0; i < n && hit_n < 128; i++) {
                const WorldLoc* l = &zlocs[i];
                int lx = (int)osrs_world_tile_x(l->tile), ly = (int)osrs_world_tile_y(l->tile);
                if (lx < win_x0 || lx > win_x1 || ly < win_y0 || ly > win_y1) continue;
                uint16_t shown = world_loc_view(ps->w, obs_agent, l->def);
                if (shown == WORLD_NONE16) continue;
                int cache_id = (int)ps->s->loc_def_cache_id[shown];
                const WorldCacheLocInfo* li = play_loc_info(ps, cache_id);
                if (!li->interactive || !li->name[0] || !strcmp(li->name, "null")) continue;
                int rot = l->shape_angle & 3;
                float sx = (rot & 1) ? (float)li->size_y : (float)li->size_x;
                float sy = (rot & 1) ? (float)li->size_x : (float)li->size_y;
                if (sx < 1.0f) sx = 1.0f;
                if (sy < 1.0f) sy = 1.0f;
                float mx_c = lx + sx * 0.5f, my_c = ly + sy * 0.5f;
                const WorldRegionBake* b = world_stream_region(&ps->scene->stream, (int)floorf(mx_c), (int)floorf(my_c));
                if (!b) continue;
                float g = world_bake_ground(b, mx_c, my_c, plane);
                float h = (l->shape_angle >> 2) == 22 ? 0.35f : 1.9f;
                BoundingBox box = play_loc_bbox(lx, ly, sx, sy, g, h, l->shape_angle);
                RayCollision rc = GetRayCollisionBox(ray, box);
                if (!rc.hit || (hit_terrain && rc.distance > tdist + 0.5f)) continue;
                hits[hit_n++] = (PlayPickHit){rc.distance, PLAY_PICK_SIM_LOC, PLAY_PICK_SIM_LOC,
                                              l->src, l->tile, (uint32_t)cache_id, l->def, l->shape_angle};
            }
        }
    }

    /* 2b. Resident dynamic/multiloc scenery & inert static scenery from baked regions. */
    for (int si = 0; si < WORLD_STREAM_SLOTS && hit_n < 128; si++) {
        const WorldSlot* sl = &ps->scene->stream.slots[si];
        if (sl->state != WORLD_SLOT_RESIDENT || !sl->bake->present) continue;
        int rx0 = sl->rx * WORLD_SQUARE, ry0 = sl->ry * WORLD_SQUARE;
        if (rx0 + WORLD_SQUARE - 1 < win_x0 || rx0 > win_x1 || ry0 + WORLD_SQUARE - 1 < win_y0 || ry0 > win_y1) continue;
        const WorldRegionBake* b = sl->bake;

        for (uint32_t di = 0; di < b->dyn_count && hit_n < 128; di++) {
            const WorldDynamicLoc* dl = &b->dyn[di];
            if (dl->level > ps->cam.max_level) continue;
            if (dl->plane != (uint8_t)plane && !(dl->plane == 0xFF && dl->level == (uint8_t)plane)) continue;
            int wx = rx0 + (dl->tile >> 6), wy = ry0 + (dl->tile & 63);
            if (wx < win_x0 || wx > win_x1 || wy < win_y0 || wy > win_y1) continue;
            int shown_id = world_render_dyn_shown(&ps->scene->stream, sl, di, &vars);
            if (shown_id < 0) continue;
            uint32_t packed = osrs_world_pack_tile((uint32_t)wx, (uint32_t)wy, (uint32_t)plane);
            if (play_pick_has_loc(hits, hit_n, packed, dl->shape_angle)) continue;
            const WorldCacheLocInfo* li = play_loc_info(ps, shown_id);
            if (!li->interactive || !li->name[0] || !strcmp(li->name, "null")) continue;
            int rot = dl->shape_angle & 3;
            float sx = (rot & 1) ? (float)li->size_y : (float)li->size_x;
            float sy = (rot & 1) ? (float)li->size_x : (float)li->size_y;
            if (sx < 1.0f) sx = 1.0f;
            if (sy < 1.0f) sy = 1.0f;
            float g = play_loc_ground(b, wx + sx * 0.5f, wy + sy * 0.5f, plane, dl->plane, dl->level);
            float h = (dl->shape_angle >> 2) == 22 ? 0.35f : 1.9f;
            BoundingBox box = play_loc_bbox(wx, wy, sx, sy, g, h, dl->shape_angle);
            RayCollision rc = GetRayCollisionBox(ray, box);
            if (!rc.hit || (hit_terrain && rc.distance > tdist + 0.5f)) continue;
            hits[hit_n++] = (PlayPickHit){rc.distance, PLAY_PICK_STATIC_LOC, PLAY_PICK_STATIC_LOC,
                                          0, packed, (uint32_t)shown_id, 0, dl->shape_angle};
        }

        for (uint32_t pi = 0; pi < b->static_pick_count && hit_n < 128; pi++) {
            const WorldStaticPickLoc* sp = &b->static_picks[pi];
            if (sp->level > ps->cam.max_level) continue;
            if (sp->plane != (uint8_t)plane && !(sp->plane == 0xFF && sp->level == (uint8_t)plane)) continue;
            int wx = rx0 + (sp->tile >> 6), wy = ry0 + (sp->tile & 63);
            if (wx < win_x0 || wx > win_x1 || wy < win_y0 || wy > win_y1) continue;
            uint32_t packed = osrs_world_pack_tile((uint32_t)wx, (uint32_t)wy, (uint32_t)plane);
            if (play_pick_has_loc(hits, hit_n, packed, sp->shape_angle)) continue;
            float sx = sp->size_x > 0 ? (float)sp->size_x : 1.0f;
            float sy = sp->size_y > 0 ? (float)sp->size_y : 1.0f;
            float g = play_loc_ground(b, wx + sx * 0.5f, wy + sy * 0.5f, plane, sp->plane, sp->level);
            float h = (float)sp->height_16 / 16.0f;
            BoundingBox box = play_loc_bbox(wx, wy, sx, sy, g, h, sp->shape_angle);
            RayCollision rc = GetRayCollisionBox(ray, box);
            if (!rc.hit || (hit_terrain && rc.distance > tdist + 0.5f)) continue;
            const WorldCacheLocInfo* li = play_loc_info(ps, (int)sp->loc_id);
            if (!li->interactive || !li->name[0] || !strcmp(li->name, "null")) continue;
            hits[hit_n++] = (PlayPickHit){rc.distance, PLAY_PICK_STATIC_LOC, PLAY_PICK_STATIC_LOC,
                                          0, packed, sp->loc_id, 0, sp->shape_angle};
        }
    }

    if (hit_n > 1) qsort(hits, (size_t)hit_n, sizeof(PlayPickHit), play_pick_cmp);

    /* 3. Stable priority partition (client.java:35465-35504): hi -> Walk here -> lo (Examine + slot-4 loc) -> Cancel. */
    const Color COL_LOC = {0, 255, 255, 255};   /* #00FFFF */
    const Color COL_NPC = {255, 255, 0, 255};   /* #FFFF00 */
    const Color COL_OBJ = {255, 144, 64, 255};  /* #FF9040 */
    const Color COL_PLR = {255, 255, 255, 255}; /* #FFFFFF */
    PlayMenuEntry hi[PLAY_MENU_MAX], lo[PLAY_MENU_MAX];
    int hi_n = 0, lo_n = 0;

    for (int i = 0; i < hit_n; i++) {
        const PlayPickHit* h = &hits[i];
        if (h->kind == PLAY_PICK_NPC) {
            const WorldCacheNpcInfo* ni = play_npc_info(ps, (int)h->cache_id);
            if (!ni->name[0] || !strcmp(ni->name, "null")) continue;
            char suf[24] = {0};
            Color scol = COL_NPC;
            if (ni->combat_level > 0) {
                snprintf(suf, sizeof(suf), "  (level-%d)", ni->combat_level);
                scol = play_combat_col(local_cb, ni->combat_level);
            }
            for (int op = 0; op < 5; op++) {
                if (!ni->ops[op][0]) continue;
                PlayMenuEntry e = {.kind = PLAY_ACT_NOOP, .target_col = COL_NPC, .suffix_col = scol};
                snprintf(e.verb, sizeof(e.verb), "%s", ni->ops[op]);
                snprintf(e.target, sizeof(e.target), "%s", ni->name);
                snprintf(e.suffix, sizeof(e.suffix), "%s", suf);
                play_push_entry(hi, &hi_n, e);
            }
            PlayMenuEntry ex = {.kind = PLAY_ACT_EXAMINE, .target_col = COL_NPC};
            snprintf(ex.verb, sizeof(ex.verb), "Examine");
            snprintf(ex.target, sizeof(ex.target), "%s", ni->name);
            play_push_entry(lo, &lo_n, ex);
        } else if (h->kind == PLAY_PICK_OBJ) {
            const WorldCacheObjInfo* oi = play_obj_info(ps, (int)h->type);
            const char* name = (oi->name[0] && strcmp(oi->name, "null")) ? oi->name : "Item";
            for (int op = 0; op < 5; op++) {
                const char* verb = oi->ops[op][0] ? oi->ops[op] : (op == 2 ? "Take" : NULL);
                if (!verb) continue;
                PlayMenuEntry e = {.kind = PLAY_ACT_NOOP, .target_col = COL_OBJ};
                snprintf(e.verb, sizeof(e.verb), "%s", verb);
                snprintf(e.target, sizeof(e.target), "%s", name);
                play_push_entry(hi, &hi_n, e);
            }
            PlayMenuEntry ex = {.kind = PLAY_ACT_EXAMINE, .target_col = COL_OBJ};
            snprintf(ex.verb, sizeof(ex.verb), "Examine");
            snprintf(ex.target, sizeof(ex.target), "%s", name);
            play_push_entry(lo, &lo_n, ex);
        } else if (h->kind == PLAY_PICK_SIM_LOC || h->kind == PLAY_PICK_STATIC_LOC) {
            const WorldCacheLocInfo* li = play_loc_info(ps, (int)h->cache_id);
            if (!li->interactive || !li->name[0] || !strcmp(li->name, "null")) continue;
            const char* name = li->name;
            for (int op = 0; op < 5; op++) {
                if (!li->ops[op][0]) continue;
                PlayMenuEntry e = {.kind = PLAY_ACT_NOOP, .target_col = COL_LOC};
                snprintf(e.verb, sizeof(e.verb), "%s", li->ops[op]);
                snprintf(e.target, sizeof(e.target), "%s", name);
                if (op < 4) play_push_entry(hi, &hi_n, e);
                else play_push_entry(lo, &lo_n, e);
            }
            PlayMenuEntry ex = {.kind = PLAY_ACT_EXAMINE, .target_col = COL_LOC};
            snprintf(ex.verb, sizeof(ex.verb), "Examine");
            snprintf(ex.target, sizeof(ex.target), "%s", name);
            play_push_entry(lo, &lo_n, ex);
        } else if (h->kind == PLAY_PICK_PLAYER) {
            uint32_t id = h->handle;
            if (id >= ps->w->agent_count) continue;
            int tcb = play_agent_combat_level(&ps->w->agents[id]);
            char pname[128], suf[24];
            snprintf(pname, sizeof(pname), "a%u %s", id, admin_agent_controller(ps, id));
            snprintf(suf, sizeof(suf), "  (level-%d)", tcb);
            Color scol = play_combat_col(local_cb, tcb);
            PlayMenuEntry fol = {.kind = PLAY_ACT_SPECTATE_FOLLOW, .target_col = COL_PLR, .suffix_col = scol, .aux_u32 = id};
            snprintf(fol.verb, sizeof(fol.verb), "Follow");
            snprintf(fol.target, sizeof(fol.target), "%s", pname);
            snprintf(fol.suffix, sizeof(fol.suffix), "%s", suf);
            play_push_entry(hi, &hi_n, fol);

            PlayMenuEntry tr = {.kind = PLAY_ACT_NOOP, .target_col = COL_PLR, .suffix_col = scol, .aux_u32 = id};
            snprintf(tr.verb, sizeof(tr.verb), "Trade with");
            snprintf(tr.target, sizeof(tr.target), "%s", pname);
            snprintf(tr.suffix, sizeof(tr.suffix), "%s", suf);
            play_push_entry(hi, &hi_n, tr);
        }
    }

    int hi_cap = hit_terrain ? (PLAY_MENU_MAX - 2) : (PLAY_MENU_MAX - 1);
    for (int i = 0; i < hi_n && ps->hover_n < hi_cap; i++) play_push_entry(ps->hover, &ps->hover_n, hi[i]);
    if (hit_terrain) {
        PlayMenuEntry w = {.kind = PLAY_ACT_NOOP, .target_col = WHITE};
        snprintf(w.verb, sizeof(w.verb), "Walk here");
        play_push_entry(ps->hover, &ps->hover_n, w);
    }
    for (int i = 0; i < lo_n && ps->hover_n < PLAY_MENU_MAX - 1; i++) play_push_entry(ps->hover, &ps->hover_n, lo[i]);
    PlayMenuEntry cancel = {.kind = PLAY_ACT_CANCEL, .target_col = WHITE};
    snprintf(cancel.verb, sizeof(cancel.verb), "Cancel");
    play_push_entry(ps->hover, &ps->hover_n, cancel);
}

/* ---- Context menu (exact OSRS client xa.java / client.java:30706-30732 spec) ---- */

static inline int play_menu_contains_margin(const PlayContextMenu* m, int mx, int my) {
    return mx >= m->x - PLAY_MENU_CLOSE_MARGIN && mx <= m->x + m->w + PLAY_MENU_CLOSE_MARGIN &&
           my >= m->y - PLAY_MENU_CLOSE_MARGIN && my <= m->y + m->h + PLAY_MENU_CLOSE_MARGIN;
}

static inline void play_menu_scroll(PlayContextMenu* m, int delta) {
    if (!m->open || m->count <= m->vis_rows) { m->scroll = 0; return; }
    int max_scroll = m->count - m->vis_rows;
    m->scroll += delta;
    if (m->scroll < 0) m->scroll = 0;
    if (m->scroll > max_scroll) m->scroll = max_scroll;
}

static inline int play_menu_row_at(const PlayContextMenu* m, int mx, int my) {
    if (!m->open || mx <= m->x || mx >= m->x + m->w) return -1;
    int vis = m->vis_rows > 0 && m->vis_rows < m->count ? m->vis_rows : m->count;
    for (int v = 0; v < vis; v++) {
        int baseline = m->y + 31 + v * PLAY_MENU_ROW_H;
        if (my > baseline - 13 && my < baseline + 3) {
            int idx = m->scroll + v;
            return idx < m->count ? idx : -1;
        }
    }
    return -1;
}

static int play_menu_update_hover(PlayState* ps, int mx, int my) {
    if (!ps->menu.open) return -1;
    if (!play_menu_contains_margin(&ps->menu, mx, my)) {
        ps->menu.open = 0;
        return -1;
    }
    return play_menu_row_at(&ps->menu, mx, my);
}

static int play_menu_entry_width(const OsrsFont* b12, const PlayMenuEntry* e) {
    int w = osrs_font_width(b12, e->verb);
    if (e->target[0]) w += osrs_font_width(b12, " ") + osrs_font_width(b12, e->target);
    if (e->suffix[0]) w += osrs_font_width(b12, e->suffix);
    return w;
}

static void play_open_menu(PlayState* ps, int ax, int ay, const PlayMenuEntry* entries, int count) {
    if (count <= 0) return;
    if (count > PLAY_MENU_MAX) count = PLAY_MENU_MAX;
    PlayContextMenu* m = &ps->menu;
    memcpy(m->entries, entries, sizeof(PlayMenuEntry) * (size_t)count);
    m->count = count;
    int max_vis = (WORLD_SCENE_H - 22) / PLAY_MENU_ROW_H;
    if (max_vis < 1) max_vis = 1;
    m->vis_rows = count > max_vis ? max_vis : count;
    m->scroll = 0;
    const OsrsFont* b12 = &ps->scene->ui.fonts[OSRS_FONT_B12];
    int max_w = osrs_font_width(b12, "Choose Option");
    for (int i = 0; i < count; i++) {
        int w = play_menu_entry_width(b12, &entries[i]);
        if (w > max_w) max_w = w;
    }
    int scrollable = m->count > m->vis_rows;
    m->w = max_w + 8 + (scrollable ? 7 : 0);
    m->h = 22 + m->vis_rows * PLAY_MENU_ROW_H;
    m->x = ax - m->w / 2;
    m->y = ay;
    if (m->x + m->w > WORLD_SCENE_W) m->x = WORLD_SCENE_W - m->w;
    if (m->x < 0) m->x = 0;
    if (m->y + m->h > WORLD_SCENE_H) m->y = WORLD_SCENE_H - m->h;
    if (m->y < 0) m->y = 0;
    m->open = 1;
}

static void play_draw_menu(PlayState* ps, int mx, int my) {
    const PlayContextMenu* m = &ps->menu;
    if (!m->open) return;
    const Color menu_bg = {93, 84, 71, 255}; /* #5D5447 */
    const OsrsFont* b12 = &ps->scene->ui.fonts[OSRS_FONT_B12];
    DrawRectangle(m->x, m->y, m->w, m->h, menu_bg);
    DrawRectangle(m->x + 1, m->y + 1, m->w - 2, 16, BLACK);
    DrawRectangleLines(m->x + 1, m->y + 18, m->w - 2, m->h - 19, BLACK);
    osrs_font_draw(b12, "Choose Option", m->x + PLAY_MENU_PAD_X, m->y + 14, menu_bg, OSRS_TEXT_PLAIN);
    int hover_row = play_menu_row_at(m, mx, my);
    int space_w = osrs_font_width(b12, " ");
    int vis = m->vis_rows > 0 && m->vis_rows < m->count ? m->vis_rows : m->count;
    for (int v = 0; v < vis; v++) {
        int i = m->scroll + v;
        if (i >= m->count) break;
        int baseline = m->y + 31 + v * PLAY_MENU_ROW_H;
        const PlayMenuEntry* e = &m->entries[i];
        Color vcol = (i == hover_row) ? (Color){255, 255, 0, 255} : WHITE;
        int tx = m->x + PLAY_MENU_PAD_X;
        osrs_font_draw(b12, e->verb, tx, baseline, vcol, OSRS_TEXT_SHADOWED);
        tx += osrs_font_width(b12, e->verb);
        if (e->target[0]) {
            tx += space_w;
            osrs_font_draw(b12, e->target, tx, baseline, e->target_col, OSRS_TEXT_SHADOWED);
            tx += osrs_font_width(b12, e->target);
        }
        if (e->suffix[0]) {
            osrs_font_draw(b12, e->suffix, tx, baseline, e->suffix_col, OSRS_TEXT_SHADOWED);
        }
    }
    if (m->count > vis) {
        int track_x = m->x + m->w - 6;
        int track_y = m->y + 20;
        int track_h = m->h - 23;
        DrawRectangle(track_x, track_y, 4, track_h, (Color){44, 38, 30, 220});
        int thumb_h = (track_h * vis) / m->count;
        if (thumb_h < 14) thumb_h = 14;
        int max_s = m->count - vis;
        int thumb_y = track_y + (max_s > 0 ? ((track_h - thumb_h) * m->scroll) / max_s : 0);
        DrawRectangle(track_x, thumb_y, 4, thumb_h, (Color){185, 168, 134, 255});
    }
}

/* ---- Minimap & Orbs ---- */

static Rectangle play_minimap_rect(void) {
    return (Rectangle){(float)(WORLD_SCENE_W - PLAY_MINIMAP_SIZE - 18), 10.0f, (float)PLAY_MINIMAP_SIZE, (float)PLAY_MINIMAP_SIZE};
}

#include "world_render_admin.h"

static void play_refresh_camera(PlayState* ps) {
    ps->mm_cx = -1;
    world_stream_request(&ps->scene->stream, ps->cam.tx, ps->cam.ty);
    world_stream_drain(&ps->scene->stream, ps->cam.tx, ps->cam.ty, 4);
    play_sync_view(ps);
}

static void admin_select_agent(PlayState* ps, uint32_t agent, int lock_follow) {
    if (agent >= ps->w->agent_count) agent = 0;
    ps->inspected_agent = agent;
    if (lock_follow) {
        ps->cam_free = 0;
        play_center_observer(ps);
    }
    play_refresh_camera(ps);
}

static void admin_jump_camera(PlayState* ps, float wx, float wy, int plane, int detach_free) {
    if (plane < 0) plane = 0;
    if (plane >= WORLD_LEVELS) plane = WORLD_LEVELS - 1;
    if (detach_free) ps->cam_free = 1;
    ps->cam.tx = wx;
    ps->cam.ty = wy;
    ps->cam.plane = plane;
    play_refresh_camera(ps);
}

static void admin_switch_world(PlayState* ps, int world_idx) {
    if (world_idx < 0 || world_idx >= ps->world_count || world_idx == ps->cur_world) return;
    play_bind_world(ps, world_idx);
    PlayWorldSlot* sl = &ps->worlds[ps->cur_world];
    if (sl->mem_dirty) {
        world_view_memory_reset(&sl->mem, sl->w);
        sl->mem_dirty = 0;
    }
    world_scene_reset_locs(ps->scene);
    world_scene_houses(ps->scene, ps->w);
    if (!ps->cam_free) play_center_observer(ps);
    ps->menu.open = 0;
    ps->tag_vis_n = 0;
    play_refresh_camera(ps);
}

static void admin_set_speed(PlayState* ps, int new_idx) {
    if (new_idx < 0) new_idx = 0;
    if (new_idx >= PLAY_SPEED_COUNT) new_idx = PLAY_SPEED_COUNT - 1;
    if (new_idx == ps->speed_idx) return;
    double old_ms = PLAY_SPEEDS[ps->speed_idx].tick_ms;
    double frac = ps->tick_accum_ms / (old_ms > 0.0 ? old_ms : 600.0);
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    ps->speed_idx = new_idx;
    ps->tick_accum_ms = frac * PLAY_SPEEDS[new_idx].tick_ms;
}

/* North-up cached 64x64 tile (256x256 px) minimap canvas; GPU DrawTexturePro handles smooth sub-tile scroll & rotation at full FPS. */
static void play_minimap_rebuild(PlayState* ps, float cam_x, float cam_y, int mpl) {
    int mcx = (int)floorf(cam_x);
    int mcy = (int)floorf(cam_y);
    int bakes = ps->scene->stream.bakes;
    uint32_t loc_clock = ps->w->loc_clock;
    if (ps->mm_ready && ps->mm_cx >= 0 && abs(mcx - ps->mm_cx) <= PLAY_MM_REBUILD_MARGIN &&
        abs(mcy - ps->mm_cy) <= PLAY_MM_REBUILD_MARGIN && ps->mm_plane == mpl && ps->mm_baked == bakes &&
        ps->mm_loc_clock == loc_clock)
        return;
    if (!ps->mm_ready) {
        ps->mm_img = GenImageColor(PLAY_MM_PX, PLAY_MM_PX, BLACK);
        ps->mm_tex = LoadTextureFromImage(ps->mm_img);
        SetTextureFilter(ps->mm_tex, TEXTURE_FILTER_BILINEAR);
        ps->mm_ready = 1;
    }
    Color* px = (Color*)ps->mm_img.data;
    int ox = mcx - PLAY_MM_TILES / 2;
    int oy = mcy - PLAY_MM_TILES / 2;
    const Color wall_col = {236, 236, 236, 255};
    for (int ty = 0; ty < PLAY_MM_TILES; ty++) {
        int wy = oy + (PLAY_MM_TILES - 1 - ty); /* top texture row = north (+Y) */
        int py0 = ty * 4;
        for (int tx = 0; tx < PLAY_MM_TILES; tx++) {
            int wx = ox + tx;
            uint32_t fl = world_flags(ps->w, (uint32_t)wx, (uint32_t)wy, (uint32_t)mpl);
            const WorldRegionBake* b = world_stream_region(&ps->scene->stream, wx, wy);
            Color col;
            if (b) {
                uint32_t rgb = b->minimap[mpl][(wy & 63) * 64 + (wx & 63)];
                col = rgb ? (Color){(unsigned char)(rgb >> 16), (unsigned char)(rgb >> 8), (unsigned char)rgb, 255}
                          : (Color){16, 16, 16, 255};
            } else {
                col = (fl & OSRS_WORLD_BLOCK_WALK) ? (Color){44, 88, 148, 255}
                    : (fl & OSRS_WORLD_LOC) ? (Color){110, 96, 74, 255}
                    : (Color){74, 112, 56, 255};
            }
            int px0 = tx * 4;
            for (int sy = 0; sy < 4; sy++) {
                Color* row = px + (py0 + sy) * PLAY_MM_PX + px0;
                row[0] = row[1] = row[2] = row[3] = col;
            }
            if (fl & OSRS_WORLD_WALL_NORTH) {
                Color* row = px + py0 * PLAY_MM_PX + px0;
                row[0] = row[1] = row[2] = row[3] = wall_col;
            }
            if (fl & OSRS_WORLD_WALL_SOUTH) {
                Color* row = px + (py0 + 3) * PLAY_MM_PX + px0;
                row[0] = row[1] = row[2] = row[3] = wall_col;
            }
            if (fl & OSRS_WORLD_WALL_WEST) {
                for (int sy = 0; sy < 4; sy++) px[(py0 + sy) * PLAY_MM_PX + px0] = wall_col;
            }
            if (fl & OSRS_WORLD_WALL_EAST) {
                for (int sy = 0; sy < 4; sy++) px[(py0 + sy) * PLAY_MM_PX + px0 + 3] = wall_col;
            }
        }
    }
    UpdateTexture(ps->mm_tex, ps->mm_img.data);
    ps->mm_cx = mcx;
    ps->mm_cy = mcy;
    ps->mm_plane = mpl;
    ps->mm_baked = bakes;
    ps->mm_loc_clock = loc_clock;
}

static void play_draw_orb(PlayState* ps, int cx, int cy, int cur, int maxv, const char* filler_asset, const char* icon_asset, int active) {
    GuiState* gs = &ps->scene->gui;
    Rectangle rect = {(float)(cx - 40), (float)(cy - 17), 57.0f, 34.0f};
    gui_draw_named_asset(gs, active ? "orb_frame_1" : "orb_frame_0", rect, WHITE);
    Rectangle fill = {rect.x + 27.0f, rect.y + 4.0f, 26.0f, 26.0f};
    gui_draw_named_asset(gs, "orb_filler_0", fill, WHITE);
    float pct = maxv > 0 ? (float)cur / (float)maxv : 0.0f;
    if (pct < 0.0f) pct = 0.0f;
    if (pct > 1.0f) pct = 1.0f;
    int fh = (int)lroundf(fill.height * pct);
    if (fh > 0) {
        BeginScissorMode((int)fill.x, (int)(fill.y + fill.height) - fh, (int)fill.width, fh);
        gui_draw_named_asset(gs, filler_asset, fill, WHITE);
        EndScissorMode();
    }
    world_draw_named_asset_centered(gs, icon_asset, fill, WHITE);
    char text[16];
    snprintf(text, sizeof(text), "%d", cur);
    Color text_col = maxv > 0 && cur <= maxv / 4 ? (Color){255, 80, 70, 255}
                   : maxv > 0 && cur <= maxv / 2 ? (Color){255, 220, 64, 255}
                   : (Color){70, 255, 70, 255};
    osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], text, (int)(rect.x + 15.0f), (int)(rect.y + 24.0f), text_col, OSRS_TEXT_SHADOWED);
}

static int play_handle_minimap_and_orbs(PlayState* ps, int mx, int my, int lclick, int draw_only, float frac) {
    Rectangle mm = play_minimap_rect();
    float cx = mm.x + mm.width * 0.5f, cy = mm.y + mm.height * 0.5f;
    uint32_t obs_a = play_obs_id(ps);
    const WorldAgent* a0 = &ps->w->agents[obs_a];
    float cam_x = ps->cam.tx;
    float cam_y = ps->cam.ty;
    int mpl = ps->cam_free ? ps->cam.plane : a0->plane;
    int orb_x = (int)mm.x - 18;
    int comp_x = (int)mm.x + 4, comp_y = (int)mm.y + 16;
    int hp_y = (int)mm.y + 48, pray_y = (int)mm.y + 84, run_y = (int)mm.y + 120, spec_y = (int)mm.y + 156;
    int map_x = (int)(mm.x + mm.width - 14), map_y = (int)(mm.y + mm.height - 10);
    const int orb_r = 16;

    if (!draw_only && lclick) {
        if ((mx - comp_x) * (mx - comp_x) + (my - comp_y) * (my - comp_y) <= 15 * 15) {
            ps->cam.yaw = 0.0f;
            return 1;
        }
        if ((mx - map_x) * (mx - map_x) + (my - map_y) * (my - map_y) <= 15 * 15) {
            admin_toggle_map(ps);
            return 1;
        }
        float sx = (float)mx - cx, sy = (float)my - cy;
        if (sx * sx + sy * sy <= PLAY_MINIMAP_R * PLAY_MINIMAP_R) {
            float s = sinf(ps->cam.yaw), c = cosf(ps->cam.yaw);
            float wx = cam_x + (sx * c + sy * s) / 4.0f;
            float wy = cam_y + (sx * s - sy * c) / 4.0f;
            admin_jump_camera(ps, wx, wy, mpl, 1);
            return 1;
        }
        return 0;
    }

    if (!draw_only) {
        if ((mx - comp_x) * (mx - comp_x) + (my - comp_y) * (my - comp_y) <= 15 * 15) return 1;
        if ((mx - map_x) * (mx - map_x) + (my - map_y) * (my - map_y) <= 15 * 15) return 1;
        float sx = (float)mx - cx, sy = (float)my - cy;
        if (sx * sx + sy * sy <= PLAY_MINIMAP_R * PLAY_MINIMAP_R) return 1;
        if (mx >= orb_x - orb_r - 28 && mx <= orb_x + orb_r + 4 && my >= hp_y - orb_r && my <= spec_y + orb_r) return 1;
        return 0;
    }

    play_minimap_rebuild(ps, cam_x, cam_y, mpl);
    DrawCircle((int)cx, (int)cy, (float)(PLAY_MINIMAP_R + 4), (Color){44, 38, 30, 240});
    float s = sinf(ps->cam.yaw), c = cosf(ps->cam.yaw);
    rlDrawRenderBatchActive();
    glClearStencil(0);
    glClear(GL_STENCIL_BUFFER_BIT);
    glEnable(GL_STENCIL_TEST);
    glStencilMask(0xFF);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glStencilFunc(GL_ALWAYS, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    DrawCircle((int)cx, (int)cy, (float)PLAY_MINIMAP_R, WHITE);
    rlDrawRenderBatchActive();
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_EQUAL, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    {
        int ox = ps->mm_cx - PLAY_MM_TILES / 2;
        int oy = ps->mm_cy - PLAY_MM_TILES / 2;
        Rectangle src = {0.0f, 0.0f, (float)PLAY_MM_PX, (float)PLAY_MM_PX};
        Rectangle dst = {cx, cy, (float)PLAY_MM_PX, (float)PLAY_MM_PX};
        Vector2 origin = {(cam_x - (float)ox) * 4.0f, ((float)(oy + PLAY_MM_TILES) - cam_y) * 4.0f};
        DrawTexturePro(ps->mm_tex, src, dst, origin, ps->cam.yaw * RAD2DEG, WHITE);
    }
    const float icon_r2 = (float)((PLAY_MINIMAP_R + 8) * (PLAY_MINIMAP_R + 8));
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++) {
        const WorldSlot* sl = &ps->scene->stream.slots[i];
        if (sl->state != WORLD_SLOT_RESIDENT || !sl->bake->present || !sl->bake->map_icon_count) continue;
        if (!world_region_wanted(sl->rx, sl->ry, cam_x, cam_y, 24)) continue;
        int rx0 = sl->rx * WORLD_SQUARE, ry0 = sl->ry * WORLD_SQUARE;
        for (uint16_t k = 0; k < sl->bake->map_icon_count; k++) {
            const WorldMapIcon* ic = &sl->bake->map_icons[k];
            if (ic->level != mpl) continue;
            float dx = (float)(rx0 + ic->lx) + 0.5f - cam_x;
            float dy = (float)(ry0 + ic->ly) + 0.5f - cam_y;
            float px = cx + (dx * c + dy * s) * 4.0f;
            float py = cy + (dx * s - dy * c) * 4.0f;
            if ((px - cx) * (px - cx) + (py - cy) * (py - cy) > icon_r2) continue;
            Texture2D tex = world_ui_sprite(&ps->scene->ui, ic->sprite, 0);
            DrawTexture(tex, (int)lroundf(px) - tex.width / 2, (int)lroundf(py) - tex.height / 2, WHITE);
        }
    }
    rlDrawRenderBatchActive();
    glDisable(GL_STENCIL_TEST);
    for (int i = 0; i < ps->scene->view_count; i++) {
        const WorldViewEntity* e = &ps->scene->view[i];
        if ((int)osrs_world_tile_plane(e->tile) != mpl) continue;
        if (!ps->cam_free && e->kind == WORLD_VIEW_PLAYER && e->id == obs_a) continue;
        float ex = (float)osrs_world_tile_x(e->tile) + 0.5f;
        float ey = (float)osrs_world_tile_y(e->tile) + 0.5f;
        if (e->kind == WORLD_VIEW_PLAYER || e->kind == WORLD_VIEW_NPC) {
            float px0 = (float)osrs_world_tile_x(e->prev_tile) + 0.5f;
            float py0 = (float)osrs_world_tile_y(e->prev_tile) + 0.5f;
            if (fabsf(ex - px0) <= 2.0f && fabsf(ey - py0) <= 2.0f) {
                ex = px0 + (ex - px0) * frac;
                ey = py0 + (ey - py0) * frac;
            }
        }
        float dx = ex - cam_x;
        float dy = ey - cam_y;
        float px = cx + (dx * c + dy * s) * 4.0f;
        float py = cy + (dx * s - dy * c) * 4.0f;
        if ((px - cx) * (px - cx) + (py - cy) * (py - cy) > (PLAY_MINIMAP_R - 3) * (PLAY_MINIMAP_R - 3)) continue;
        Color dot = e->kind == WORLD_VIEW_NPC ? YELLOW : e->kind == WORLD_VIEW_OBJ ? RED : (e->id == obs_a ? (Color){255, 224, 64, 255} : WHITE);
        DrawRectangle((int)lroundf(px) - 1, (int)lroundf(py) - 1, 3, 3, dot);
    }
    DrawRectangle((int)cx - 1, (int)cy - 1, 3, 3, WHITE);
    DrawCircleLines((int)cx, (int)cy, (float)(PLAY_MINIMAP_R + 1), (Color){140, 126, 102, 255});

    DrawCircle(comp_x, comp_y, 14, (Color){52, 42, 30, 255});
    DrawCircleLines(comp_x, comp_y, 14, (Color){180, 160, 120, 255});
    float nx = comp_x + sinf(ps->cam.yaw) * 8.0f, ny = comp_y - cosf(ps->cam.yaw) * 8.0f;
    DrawLine(comp_x, comp_y, (int)nx, (int)ny, RED);
    osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], "N", (int)nx, (int)ny + 3, RED, OSRS_TEXT_SHADOWED);

    play_draw_orb(ps, orb_x, hp_y, a0->p.current[OSRS_SKILL_HITPOINTS], a0->p.base[OSRS_SKILL_HITPOINTS], "orb_filler_1", "orb_icon_0", 0);
    play_draw_orb(ps, orb_x, pray_y, a0->p.current[OSRS_SKILL_PRAYER], a0->p.base[OSRS_SKILL_PRAYER], "orb_filler_4", "orb_icon_1", a0->c.prayers != 0);
    play_draw_orb(ps, orb_x, run_y, a0->p.run_energy / OSRS_RUN_ENERGY_UNITS_PER_PERCENT, 100, "orb_filler_5", "orb_icon_2", a0->move_speed == WORLD_MOVE_RUN);
    play_draw_orb(ps, orb_x, spec_y, a0->p.special_energy, 100, "orb_filler_9", "orb_icon_6", world_spec_on(a0));
    /* Authentic OSRS world map globe button at bottom-right of minimap. */
    Rectangle map_btn = {(float)(map_x - 15), (float)(map_y - 15), 30.0f, 30.0f};
    gui_draw_named_asset(&ps->scene->gui, "ring_30", map_btn, WHITE);
    world_draw_named_asset_centered(&ps->scene->gui, "worldmap_icon_0", map_btn, WHITE);
    return 0;
}

/* ---- Interactive Side Panel ---- */

static void play_inv_slot_rect(const GuiState* gs, int slot, int* x, int* y) {
    int col = slot % 4, row = slot / 4;
    *x = gs->panel_x + GUI_SIDE_CONTENT_X + 12 + col * 42;
    *y = gs->panel_y + GUI_SIDE_CONTENT_Y + 6 + row * 36;
}

static void play_inventory_hover(PlayState* ps, const WorldAgent* a, uint16_t obj) {
    const WorldCacheObjInfo* oi = play_obj_info(ps, obj);
    PlayMenuEntry* e = &ps->hover[0];
    *e = (PlayMenuEntry){.target_col = (Color){255, 144, 64, 255}};
    snprintf(e->target, sizeof(e->target), "%s", oi->name[0] ? oi->name : "Item");
    const char* verb;
    if (a->modal == WORLD_MODAL_BANK || a->modal == WORLD_MODAL_SHOP || a->modal == WORLD_MODAL_TRADE) {
        verb = a->modal == WORLD_MODAL_BANK ? "Deposit-1" : a->modal == WORLD_MODAL_SHOP ? "Sell 1" : "Offer-1";
        ps->hover_n = 4;
    } else if (a->modal == WORLD_MODAL_GE) {
        verb = "Offer";
        ps->hover_n = 1;
    } else {
        /* The side panel shows the first verb and the number of other options. */
        verb = NULL;
        ps->hover_n = 3; /* Use, Examine, Cancel */
        uint32_t ops = WORLD_ENV_OBJ_OPS[obj];
        for (int i = 0; i < 5; i++) {
            int kind = (int)(ops >> (3 * i) & 7u);
            if (!kind) continue;
            ps->hover_n++;
            if (!verb && kind != WORLD_ENV_OBJ_VERB_DROP && kind != WORLD_ENV_OBJ_VERB_DESTROY)
                verb = oi->iops[i][0] ? oi->iops[i] : "Activate";
        }
        if (!verb) verb = "Use";
    }
    snprintf(e->verb, sizeof(e->verb), "%s", verb);
}

static void play_draw_and_handle_side(PlayState* ps, int mx, int my, int lclick, float wheel) {
    GuiState* gs = &ps->scene->gui;
    const WorldAgent* a0 = &ps->w->agents[play_obs_id(ps)];
    gui_draw_tab_bar(gs);
    if (lclick) gui_handle_tab_click(gs, mx, my);

    Rectangle cr = gui_side_content_rect(gs);
    int cx = (int)cr.x, cy = (int)cr.y, cw = (int)cr.width, ch = (int)cr.height;

    if (gs->active_tab == GUI_TAB_INVENTORY) {
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
            int sx, sy;
            play_inv_slot_rect(gs, i, &sx, &sy);
            uint16_t obj = a0->inv.obj[i];
            if (obj == OSRS_OBJ_NONE) continue;
            play_draw_item_icon(ps, obj, a0->inv.count[i], sx, sy);
            if (mx >= sx && mx < sx + 36 && my >= sy && my < sy + 32) play_inventory_hover(ps, a0, obj);
        }
    } else if (gs->active_tab == GUI_TAB_EQUIPMENT) {
        /* Authentic OSRS worn-equipment paper-doll layout using real slot_tile + wornicons_0..11 + connecting lines. */
        static const struct { uint8_t wp; const char* asset; const char* lbl; Rectangle fallback; } SLOTS[11] = {
            {OSRS_WEARPOS_HAT,        "wornicons_0",  "Head",   {77,  4,   36, 36}},
            {OSRS_WEARPOS_BACK,       "wornicons_1",  "Cape",   {36,  43,  36, 36}},
            {OSRS_WEARPOS_FRONT,      "wornicons_2",  "Neck",   {77,  43,  36, 36}},
            {OSRS_WEARPOS_QUIVER,     "wornicons_6",  "Ammo",   {133, 43,  36, 36}},
            {OSRS_WEARPOS_RIGHT_HAND, "wornicons_3",  "Weapon", {21,  82,  36, 36}},
            {OSRS_WEARPOS_TORSO,      "wornicons_4",  "Body",   {77,  82,  36, 36}},
            {OSRS_WEARPOS_LEFT_HAND,  "wornicons_5",  "Shield", {133, 82,  36, 36}},
            {OSRS_WEARPOS_LEGS,       "wornicons_7",  "Legs",   {77,  122, 36, 36}},
            {OSRS_WEARPOS_HANDS,      "wornicons_9",  "Gloves", {21,  162, 36, 36}},
            {OSRS_WEARPOS_FEET,       "wornicons_10", "Boots",  {77,  162, 36, 36}},
            {OSRS_WEARPOS_RING,       "wornicons_11", "Ring",   {133, 162, 36, 36}},
        };
        /* Paper-doll connecting bars behind the 11 equipment slots. */
        Color bar_col = (Color){44, 38, 30, 235};
        DrawRectangle(cx + 93, cy + 22, 4, 158, bar_col);
        DrawRectangle(cx + 54, cy + 59, 96, 4, bar_col);
        DrawRectangle(cx + 39, cy + 98, 112, 4, bar_col);
        DrawRectangle(cx + 39, cy + 178, 112, 4, bar_col);
        for (int k = 0; k < 11; k++) {
            Rectangle r = gui_side_component_rect(gs, "wornitems", GUI_WORN_SLOT_REFS[k].component_name, SLOTS[k].fallback);
            int sx = (int)r.x, sy = (int)r.y;
            gui_draw_texture(gs->slot_tile, r, WHITE);
            uint16_t obj = a0->worn.obj[SLOTS[k].wp];
            if (obj == OSRS_OBJ_NONE) {
                world_draw_named_asset_centered(gs, SLOTS[k].asset, r, WHITE);
                continue;
            }
            play_draw_item_icon(ps, obj, a0->worn.count[SLOTS[k].wp], sx, sy + 2);
            if (mx >= sx && mx < sx + 36 && my >= sy && my < sy + 36) {
                const WorldCacheObjInfo* oi = play_obj_info(ps, obj);
                PlayMenuEntry e = {.target_col = (Color){255, 144, 64, 255}};
                snprintf(e.verb, sizeof(e.verb), "Remove");
                snprintf(e.target, sizeof(e.target), "%s", oi->name[0] ? oi->name : SLOTS[k].lbl);
                ps->hover[0] = e;
                ps->hover_n = 1;
            }
        }
        int btn_count = (int)(sizeof(GUI_WORN_BUTTON_REFS) / sizeof(GUI_WORN_BUTTON_REFS[0]));
        for (int i = 0; i < btn_count; i++) {
            const GuiWornButtonRef* ref = &GUI_WORN_BUTTON_REFS[i];
            Rectangle rect = gui_side_component_rect(gs, "wornitems", ref->component_name, ref->rect);
            gui_draw_named_asset(gs, "combatboxes_0", rect, WHITE);
            world_draw_named_asset_centered(gs, ref->asset, rect, WHITE);
        }
    } else if (gs->active_tab == GUI_TAB_PRAYER) {
        int gx, gy, cell, gap;
        gui_prayer_grid_metrics(gs, &gx, &gy, &cell, &gap);
        int hover_pray = -1;
        for (int i = 0; i < GUI_NUM_PRAYERS; i++) {
            OsrsPrayer p = PLAY_PRAYER_GRID[i];
            int px = gx + (i % GUI_PRAYER_GRID_COLS) * (cell + gap);
            int py = gy + (i / GUI_PRAYER_GRID_COLS) * (cell + gap);
            Rectangle r = {(float)px, (float)py, (float)cell, (float)cell};
            int active = (a0->c.prayers & (1u << p)) != 0;
            int usable = world_prayer_usable(a0, p);
            if (active) gui_draw_named_asset(gs, "prayerglow_0", r, WHITE);
            world_draw_texture_centered(gs->prayer_on[i], r, (active || usable) ? WHITE : (Color){96, 96, 96, 130});
            if (mx >= px && mx < px + cell && my >= py && my < py + cell) {
                hover_pray = i;
                PlayMenuEntry e = {.target_col = (Color){255, 192, 64, 255}};
                snprintf(e.verb, sizeof(e.verb), active ? "Deactivate" : "Activate");
                snprintf(e.target, sizeof(e.target), "%s (lvl %d)", PLAY_PRAYER_NAMES[p], OSRS_PRAYER_DEFS[p].level);
                ps->hover[0] = e;
                ps->hover_n = 1;
            }
        }
        osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("Prayer: %d / %d", a0->p.current[OSRS_SKILL_PRAYER], a0->p.base[OSRS_SKILL_PRAYER]),
                                cx + cw / 2, cy + ch - 8, (Color){255, 180, 64, 255}, OSRS_TEXT_SHADOWED);
        if (hover_pray >= 0) {
            OsrsPrayer p = PLAY_PRAYER_GRID[hover_pray];
            int tx = cx - 156, ty = my - 18;
            if (ty < 10) ty = 10;
            DrawRectangle(tx, ty, 152, 32, (Color){255, 255, 170, 245});
            DrawRectangleLines(tx, ty, 152, 32, BLACK);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], PLAY_PRAYER_NAMES[p], tx + 5, ty + 13, BLACK, 0);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("Level %d Prayer", OSRS_PRAYER_DEFS[p].level), tx + 5, ty + 26, (Color){60, 48, 20, 255}, 0);
        }
    } else if (gs->active_tab == GUI_TAB_SPELLBOOK) {
        int book = world_book(a0);
        uint32_t obs_a = play_obs_id(ps);
        int cols = book == 0 ? 7 : 4;
        int cell = book == 0 ? 24 : 32;
        int pitch_x = book == 0 ? 26 : 44;
        int pitch_y = book == 0 ? 25 : 34;
        int gx = cx + (cw - ((cols - 1) * pitch_x + cell)) / 2;
        int gy = cy + 6;
        int shown = 0, max_show = book == 0 ? 70 : 28;
        const char* hov_name = NULL;
        int hov_lvl = 0;
        for (int k = 0; k < SKILL_BOOK_COUNTS[book] && shown < max_show; k++) {
            WsoBookKind bk = (WsoBookKind)ps->w->skill->other->ix->book[book][k];
            if (bk == WSO_BOOK_NONE) continue;
            uint16_t row = SKILL_BOOKS[book][k];
            const SkillRow* sr = &SKILL_ROWS[row];
            const char* sname = (book == 0 && PLAY_STD_SPELL_NAMES[k]) ? PLAY_STD_SPELL_NAMES[k]
                              : (book == 1 && k < 25 && PLAY_ANC_SPELL_NAMES[k]) ? PLAY_ANC_SPELL_NAMES[k]
                              : (book == 2 && k < 44 && PLAY_LUN_SPELL_NAMES[k]) ? PLAY_LUN_SPELL_NAMES[k]
                              : "Spell";
            int on_id = (book == 0) ? PLAY_STD_SPELL_SPRITES[k][0]
                      : (book == 1 && k < 25) ? PLAY_ANC_SPELL_SPRITES[k][0]
                      : (book == 2 && k < 44) ? PLAY_LUN_SPELL_SPRITES[k][0] : 0;
            int off_id = (book == 0) ? PLAY_STD_SPELL_SPRITES[k][1]
                       : (book == 1 && k < 25) ? PLAY_ANC_SPELL_SPRITES[k][1]
                       : (book == 2 && k < 44) ? PLAY_LUN_SPELL_SPRITES[k][1] : 0;
            int col = shown % cols, ridx = shown / cols;
            int sx = gx + col * pitch_x, sy = gy + ridx * pitch_y;
            int castable = wso_book_castable(ps->w, obs_a, k);
            Rectangle r = {(float)sx, (float)sy, (float)cell, (float)cell};
            if (on_id > 0) {
                Texture2D tex = world_ui_sprite(&ps->scene->ui, castable ? on_id : (off_id > 0 ? off_id : on_id), 0);
                world_draw_texture_centered(tex, r, WHITE);
            } else {
                DrawRectangleRec(r, castable ? (Color){52, 74, 112, 220} : (Color){40, 36, 32, 200});
                osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("%.3s", sname), sx + cell / 2, sy + cell / 2 + 4, WHITE, OSRS_TEXT_SHADOWED);
            }
            if (mx >= sx && mx < sx + cell && my >= sy && my < sy + cell) {
                hov_name = sname;
                hov_lvl = sr->level;
                PlayMenuEntry e = {.target_col = (Color){120, 240, 140, 255}};
                snprintf(e.verb, sizeof(e.verb), "Cast");
                snprintf(e.target, sizeof(e.target), "%s (lvl %d)", sname, sr->level);
                ps->hover[0] = e;
                ps->hover_n = 1;
            }
            shown++;
        }
        if (hov_name) {
            int tx = cx - 156, ty = my - 18;
            if (ty < 10) ty = 10;
            DrawRectangle(tx, ty, 152, 32, (Color){255, 255, 170, 245});
            DrawRectangleLines(tx, ty, 152, 32, BLACK);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], hov_name, tx + 5, ty + 13, BLACK, 0);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("Level %d Magic", hov_lvl), tx + 5, ty + 26, (Color){60, 48, 20, 255}, 0);
        }
    } else if (gs->active_tab == GUI_TAB_COMBAT) {
        uint16_t wep = a0->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
        const char* wname = wep != OSRS_OBJ_NONE ? play_obj_info(ps, wep)->name : "Unarmed";
        osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_B12], wname[0] ? wname : "Unarmed", cx + cw / 2, cy + 16, (Color){255, 176, 64, 255}, OSRS_TEXT_SHADOWED);
        osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("Combat Lvl: %d", world_combat_level(&a0->p)), cx + cw / 2, cy + 31, (Color){220, 200, 160, 255}, OSRS_TEXT_SHADOWED);
        WorldViewCombatTab tab = world_view_combat_tab(a0);
        for (int k = 0; k < tab.count; k++) {
            Rectangle br = {(float)(cx + 20 + (k & 1) * 79), (float)(cy + 45 + (k >> 1) * 54), 71.0f, 47.0f};
            int sel = k == tab.selected;
            gui_draw_named_asset(gs, sel ? "combatboxes_large_1" : "combatboxes_large_0", br, WHITE);
            const char* lbl = tab.buttons[k]->label;
            world_draw_named_asset_centered(gs, tab.buttons[k]->icon, (Rectangle){br.x, br.y + 5, br.width, 24}, WHITE);
            osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], lbl, (int)(br.x + br.width * 0.5f), (int)(br.y + 39),
                                    sel ? (Color){255, 240, 140, 255} : (Color){255, 168, 64, 255}, OSRS_TEXT_SHADOWED);
            if (mx >= br.x && mx < br.x + br.width && my >= br.y && my < br.y + br.height) {
                PlayMenuEntry e = {.target_col = YELLOW};
                snprintf(e.verb, sizeof(e.verb), "Select");
                snprintf(e.target, sizeof(e.target), "%s", lbl);
                ps->hover[0] = e;
                ps->hover_n = 1;
            }
        }
        Rectangle rr = {(float)(cx + 20), (float)(cy + 153), 150.0f, 44.0f};
        gui_draw_named_asset(gs, a0->c.auto_retaliate ? "combatboxes_very_large_1" : "combatboxes_very_large_0", rr, WHITE);
        world_draw_named_asset_centered(gs, "combat_shield", (Rectangle){rr.x + 8, rr.y + 4, 28, 32}, WHITE);
        osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], "Auto Retaliate", (int)(rr.x + rr.width * 0.5f + 12), (int)(rr.y + 18),
                                (Color){255, 168, 64, 255}, OSRS_TEXT_SHADOWED);
        osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], a0->c.auto_retaliate ? "(On)" : "(Off)", (int)(rr.x + rr.width * 0.5f + 12), (int)(rr.y + 32),
                                a0->c.auto_retaliate ? (Color){120, 255, 120, 255} : (Color){220, 140, 120, 255}, OSRS_TEXT_SHADOWED);
        if (tab.special) {
            Rectangle sr = {(float)(cx + 20), (float)(cy + 204), 150.0f, 26.0f};
            int spec_on = world_spec_on(a0);
            gui_draw_named_asset(gs, "combatboxes_special_attack", sr, WHITE);
            Rectangle empty = {sr.x + 2, sr.y + 6, sr.width - 4, 14};
            DrawRectangleRec(empty, (Color){115, 6, 6, 255});
            Rectangle fill = empty;
            fill.width *= (float)a0->p.special_energy / 100.0f;
            DrawRectangleRec(fill, spec_on ? GUI_SPEC_GREEN : (Color){57, 125, 59, 255});
            DrawRectangleLinesEx(empty, 1, (Color){44, 42, 35, 255});
            osrs_font_draw_centered(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("Special Attack: %d%%", a0->p.special_energy),
                                    (int)(sr.x + sr.width * 0.5f), (int)(sr.y + 18), spec_on ? YELLOW : WHITE, OSRS_TEXT_SHADOWED);
        }
    } else if (gs->active_tab == GUI_TAB_STATS) {
        int hover_skill = world_scene_stats(ps->scene, &a0->p, mx, my, 1);
        if (hover_skill >= 0) {
            uint32_t xp = a0->p.xp_tenths[hover_skill] / 10u;
            int lvl = a0->p.base[hover_skill];
            uint32_t next_xp = lvl < OSRS_MAX_SKILL_LEVEL ? OSRS_XP_TENTHS_FOR_LEVEL[lvl + 1] / 10u : xp;
            int tx = cx - 150, ty = my - 22;
            if (ty < 10) ty = 10;
            DrawRectangle(tx, ty, 146, 46, (Color){255, 255, 170, 245});
            DrawRectangleLines(tx, ty, 146, 46, BLACK);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("%s: %d/%d", PLAY_SKILL_NAMES[hover_skill], a0->p.current[hover_skill], lvl), tx + 5, ty + 14, BLACK, 0);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("XP: %u", xp), tx + 5, ty + 27, BLACK, 0);
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], TextFormat("Next: %u", next_xp > xp ? next_xp - xp : 0u), tx + 5, ty + 40, BLACK, 0);
        }
    } else if (gs->active_tab == GUI_TAB_QUESTS) {
        if (mx >= cx && mx < cx + cw && my >= cy && my < cy + ch && wheel != 0.0f) {
            ps->quest_scroll -= (int)(wheel * 3.0f);
            if (ps->quest_scroll < 0) ps->quest_scroll = 0;
            if (ps->quest_scroll > OSRS_QUEST_COUNT - 15) ps->quest_scroll = OSRS_QUEST_COUNT - 15;
        }
        osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_B12], TextFormat("Quest Points: %u", osrs_quest_points(a0->quest)), cx + 8, cy + 16, (Color){255, 180, 64, 255}, OSRS_TEXT_SHADOWED);
        for (int i = 0; i < 15 && ps->quest_scroll + i < OSRS_QUEST_COUNT; i++) {
            int q = ps->quest_scroll + i;
            OsrsQuestStatus st = osrs_quest_status(a0->quest, q);
            Color col = st == OSRS_QUEST_DONE ? (Color){80, 255, 80, 255} : st == OSRS_QUEST_IN_PROGRESS ? YELLOW : (Color){240, 84, 84, 255};
            osrs_font_draw(&ps->scene->ui.fonts[OSRS_FONT_P11], OSRS_QUEST_DISPLAY_NAMES[q], cx + 6, cy + 32 + i * 15, col, OSRS_TEXT_SHADOWED);
        }
    }
}

static void play_draw_hud(PlayState* ps) {
    if (ps->hover_n > 0 && !ps->menu.open && !ps->wmap.open) {
        const OsrsFont* b12 = &ps->scene->ui.fonts[OSRS_FONT_B12];
        int space_w = osrs_font_width(b12, " ");
        int hx = ps->admin_panel ? ADMIN_PANEL_W + 14 : 8;
        int hy = ADMIN_BAR_H + 6;
        const PlayMenuEntry* e = &ps->hover[0];
        int extra = ps->hover_n - 2;
        char more_buf[32] = {0};
        if (extra > 0) snprintf(more_buf, sizeof(more_buf), " / %d more options", extra);
        int tw = play_menu_entry_width(b12, e) + (more_buf[0] ? osrs_font_width(b12, more_buf) : 0);
        DrawRectangle(hx, hy, tw + 12, 20, (Color){0, 0, 0, 140});
        int x = hx + 6;
        osrs_font_draw(b12, e->verb, x, hy + 14, WHITE, OSRS_TEXT_SHADOWED);
        x += osrs_font_width(b12, e->verb);
        if (e->target[0]) {
            x += space_w;
            osrs_font_draw(b12, e->target, x, hy + 14, e->target_col, OSRS_TEXT_SHADOWED);
            x += osrs_font_width(b12, e->target);
        }
        if (e->suffix[0]) {
            osrs_font_draw(b12, e->suffix, x, hy + 14, e->suffix_col, OSRS_TEXT_SHADOWED);
            x += osrs_font_width(b12, e->suffix);
        }
        if (more_buf[0]) {
            osrs_font_draw(b12, more_buf, x, hy + 14, WHITE, OSRS_TEXT_SHADOWED);
        }
    }
}

/* ---- Interactive Main Loop ---- */

static void world_play_run_cfg(WorldScene* scene, OsrsWorldStatic* s, WorldScratch* sc, const PlayConfig* cfg) {
    PlayState* ps = calloc(1, sizeof(PlayState));
    play_init_cfg(ps, scene, s, sc, cfg);
    SetTargetFPS(0); /* VSync (FLAG_VSYNC_HINT) locks to native display refresh (e.g. 120Hz ProMotion) with zero busy-spin */

    double prev_ms = world_scene_now_ms();
    while (!WindowShouldClose()) {
        double now_ms = world_scene_now_ms();
        double dt_ms = now_ms - prev_ms;
        prev_ms = now_ms;
        if (dt_ms > 100.0) dt_ms = 100.0;
        float dt_s = (float)(dt_ms * 0.001);

        /* Non-blocking incremental fast-forward (+1k / +10k buttons) so UI stays responsive. */
        if (ps->pending_ff_ticks > 0) {
            double budget_ms = 14.0;
            double f0 = world_scene_now_ms();
            uint32_t ran = 0;
            while (ps->pending_ff_ticks > 0 && (ran < 4 || (world_scene_now_ms() - f0) < budget_ms)) {
                ps->pending_ff_ticks--; /* The life boundary can cancel the remaining jump. */
                play_step_tick_raw(ps, 0);
                ran++;
                if (ps->cfg.life_ticks > 0 && ps->life_ended_notified && ps->w->tick >= ps->cfg.life_ticks) break;
            }
            play_sync_after_jump(ps, 0);
        }

        double tick_ms = PLAY_SPEEDS[ps->speed_idx].tick_ms;
        int is_max_speed = tick_ms == 0.0;
        if (ps->step_once) {
            ps->step_once = 0;
            ps->tick_accum_ms = 0.0;
            play_step_tick(ps);
        } else if (!ps->paused && ps->pending_ff_ticks == 0) {
            if (is_max_speed) {
                /* Uncapped live warp: step up to ~12ms/frame so map & agents stream smoothly at ~1k-3k ticks/s. */
                double s0 = world_scene_now_ms();
                int stepped = 0;
                while (stepped < 48 && (stepped < 2 || (world_scene_now_ms() - s0) < 11.0)) {
                    play_step_tick_raw(ps, 0);
                    stepped++;
                    if (ps->cfg.life_ticks > 0 && ps->life_ended_notified && ps->w->tick >= ps->cfg.life_ticks) break;
                }
                play_sync_after_jump(ps, 0);
                ps->tick_accum_ms = 0.0;
            } else {
                ps->tick_accum_ms += dt_ms;
                int stepped = 0;
                while (ps->tick_accum_ms >= tick_ms && stepped < 8) {
                    ps->tick_accum_ms -= tick_ms;
                    play_step_tick(ps);
                    stepped++;
                    if (ps->paused) break;
                }
                if (ps->tick_accum_ms >= tick_ms) ps->tick_accum_ms = 0.0;
            }
        }
        float frac = is_max_speed ? 0.0f : (float)(ps->tick_accum_ms / tick_ms);
        if (frac < 0.0f) frac = 0.0f;
        if (frac > 1.0f) frac = 1.0f;

        if (IsKeyPressed(KEY_M)) admin_toggle_map(ps);
        if (IsKeyPressed(KEY_TAB)) ps->admin_panel = !ps->admin_panel;
        if (IsKeyPressed(KEY_L) && !ps->wmap.open) ps->show_labels = !ps->show_labels;
        if (IsKeyPressed(KEY_P) || IsKeyPressed(KEY_SPACE)) ps->paused = !ps->paused;
        if (IsKeyPressed(KEY_N)) ps->paused = 1, ps->step_once = 1;
        if (IsKeyPressed(KEY_LEFT_BRACKET)) {
            if (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT))
                admin_switch_world(ps, (ps->cur_world + ps->world_count - 1) % ps->world_count);
            else admin_set_speed(ps, ps->speed_idx - 1);
        }
        if (IsKeyPressed(KEY_RIGHT_BRACKET)) {
            if (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT))
                admin_switch_world(ps, (ps->cur_world + 1) % ps->world_count);
            else admin_set_speed(ps, ps->speed_idx + 1);
        }
        if (!ps->wmap.open) {
            if (IsKeyPressed(KEY_F)) admin_select_agent(ps, ps->inspected_agent, 1);
            if (IsKeyPressed(KEY_COMMA)) admin_cycle_agent(ps, -1);
            if (IsKeyPressed(KEY_PERIOD)) admin_cycle_agent(ps, 1);
            if (IsKeyPressed(KEY_Q) && ps->cam.plane > 0)
                admin_jump_camera(ps, ps->cam.tx, ps->cam.ty, ps->cam.plane - 1, 1);
            if (IsKeyPressed(KEY_E) && ps->cam.plane < WORLD_LEVELS - 1)
                admin_jump_camera(ps, ps->cam.tx, ps->cam.ty, ps->cam.plane + 1, 1);
            for (int k = 0; k < 8; k++) {
                if (IsKeyPressed(KEY_ONE + k) && (uint32_t)k < ps->w->agent_count)
                    admin_select_agent(ps, (uint32_t)k, 1);
            }
            if (IsKeyPressed(KEY_ESCAPE)) ps->menu.open = 0;
            for (int f = 0; f < (int)(sizeof(PLAY_CAMERA_PRESETS) / sizeof(*PLAY_CAMERA_PRESETS)); f++) {
                if (!IsKeyPressed(KEY_F1 + f)) continue;
                ps->cam_free = 1;
                ps->cam.tx = PLAY_CAMERA_PRESETS[f].x + 0.5f;
                ps->cam.ty = PLAY_CAMERA_PRESETS[f].y + 0.5f;
                ps->cam.plane = PLAY_CAMERA_PRESETS[f].plane;
                world_scene_settle(ps->scene, ps->cam.tx, ps->cam.ty);
                play_sync_view(ps);
            }
            if (IsKeyDown(KEY_LEFT)) ps->cam.yaw += 2.2f * dt_s;
            if (IsKeyDown(KEY_RIGHT)) ps->cam.yaw -= 2.2f * dt_s;
            if (IsKeyDown(KEY_UP)) ps->cam.pitch += 1.6f * dt_s;
            if (IsKeyDown(KEY_DOWN)) ps->cam.pitch -= 1.6f * dt_s;

            /* WASD smooth camera-relative Free-Cam movement (detaches follow automatically). */
            float fwd = (IsKeyDown(KEY_W) ? 1.0f : 0.0f) - (IsKeyDown(KEY_S) ? 1.0f : 0.0f);
            float strafe = (IsKeyDown(KEY_D) ? 1.0f : 0.0f) - (IsKeyDown(KEY_A) ? 1.0f : 0.0f);
            if (fwd != 0.0f || strafe != 0.0f) {
                ps->cam_free = 1;
                float len = sqrtf(fwd * fwd + strafe * strafe);
                fwd /= len, strafe /= len;
                float speed = (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT) ? 68.0f : 24.0f) * (0.55f + ps->cam.dist * 0.03f);
                float sy = sinf(ps->cam.yaw), cy = cosf(ps->cam.yaw);
                ps->cam.tx += (-sy * fwd + cy * strafe) * speed * dt_s;
                ps->cam.ty += (cy * fwd + sy * strafe) * speed * dt_s;
                if (ps->cam.tx < 1152.0f) ps->cam.tx = 1152.0f;
                if (ps->cam.tx > 3967.0f) ps->cam.tx = 3967.0f;
                if (ps->cam.ty < 2496.0f) ps->cam.ty = 2496.0f;
                if (ps->cam.ty > 10559.0f) ps->cam.ty = 10559.0f;
            }
        }

        Vector2 mouse = GetMousePosition();
        int mx = (int)mouse.x, my = (int)mouse.y;
        float wheel = GetMouseWheelMove();
        int over_side = mx >= scene->gui.panel_x && my >= scene->gui.panel_y;
        int over_roster = ps->admin_panel && mx >= 6 && mx < 6 + ADMIN_PANEL_W && my >= ADMIN_BAR_H + 6;
        int over_bar = my < ADMIN_BAR_H && mx < (int)play_minimap_rect().x - 44;

        if (ps->menu.open && !ps->wmap.open && wheel != 0.0f) {
            play_menu_scroll(&ps->menu, wheel > 0.0f ? -3 : 3);
            wheel = 0.0f;
        }
        if (!ps->wmap.open && !over_side && !over_roster && !over_bar && wheel != 0.0f) {
            ps->cam.dist -= wheel * 1.8f;
            if (ps->cam.dist < 5.0f) ps->cam.dist = 5.0f;
            if (ps->cam.dist > 64.0f) ps->cam.dist = 64.0f;
        }

        int lclick = IsMouseButtonPressed(MOUSE_BUTTON_LEFT);
        int rclick = !ps->wmap.open && IsMouseButtonPressed(MOUSE_BUTTON_RIGHT);
        if (!ps->wmap.open && IsMouseButtonPressed(MOUSE_BUTTON_MIDDLE)) {
            ps->dragging = 1;
            ps->drag_prev = mouse;
        }
        if (ps->dragging) {
            if (!ps->wmap.open && IsMouseButtonDown(MOUSE_BUTTON_MIDDLE)) {
                float dx = mouse.x - ps->drag_prev.x, dy = mouse.y - ps->drag_prev.y;
                ps->cam.yaw -= dx * 0.008f;
                ps->cam.pitch += dy * 0.007f;
                ps->drag_prev = mouse;
            } else {
                ps->dragging = 0;
            }
        }
        if (ps->cam.pitch < 0.20f) ps->cam.pitch = 0.20f;
        if (ps->cam.pitch > 1.38f) ps->cam.pitch = 1.38f;

        int menu_consumed = 0;
        if (ps->menu.open && !ps->wmap.open) {
            int row = play_menu_update_hover(ps, mx, my);
            if (ps->menu.open && lclick) {
                ps->menu.open = 0;
                if (row >= 0 && row < ps->menu.count) play_exec_entry(ps, &ps->menu.entries[row]);
                menu_consumed = 1;
                lclick = 0;
            }
        }

        uint32_t obs_a = play_obs_id(ps);
        if (!ps->cam_free) {
            const WorldAgent* fa = &ps->w->agents[obs_a];
            uint32_t prev = ps->worlds[ps->cur_world].mem.agent_tile[obs_a];
            float px = (float)osrs_world_tile_x(prev), py = (float)osrs_world_tile_y(prev);
            float tx = (float)fa->p.x, ty = (float)fa->p.y;
            if (fabsf(tx - px) > 2 || fabsf(ty - py) > 2) px = tx, py = ty;
            ps->cam.tx = px + (tx - px) * frac + 0.5f;
            ps->cam.ty = py + (ty - py) * frac + 0.5f;
            ps->cam.plane = fa->plane;
        }
        if (abs((int)floorf(ps->cam.tx) - ps->sync_cx) >= 4 || abs((int)floorf(ps->cam.ty) - ps->sync_cy) >= 4 ||
            ps->cam.plane != ps->sync_plane) {
            play_sync_view(ps);
        }
        world_stream_request(&scene->stream, ps->cam.tx, ps->cam.ty);
        world_stream_drain(&scene->stream, ps->cam.tx, ps->cam.ty, 3);

        ps->hover_n = 0;
        scene->frame_t0 = world_scene_now_ms();
        uint64_t client_tick = (uint64_t)ps->w->tick * 30u + (uint64_t)(frac * 30.0f);
        PlayVarpCtx vctx = {ps->w, obs_a};
        WorldViewVars vars = {play_varp_cb, &vctx};

        BeginDrawing();
        Camera3D cam = world_scene_draw_3d(scene, &ps->cam, ps->w, obs_a, &vars, frac, client_tick);
        int tag_picked = admin_draw_3d_labels(ps, cam, mx, my, (!ps->wmap.open && !over_bar && !over_roster && !over_side) ? lclick : 0, frac);
        if (tag_picked >= 0) {
            admin_select_agent(ps, (uint32_t)tag_picked, 1);
            lclick = 0;
        }

        int bar_consumed = admin_draw_top_bar(ps, mx, my, lclick);
        if (bar_consumed) lclick = 0;
        int roster_over = admin_draw_roster(ps, mx, my, ps->wmap.open ? 0 : lclick, ps->wmap.open ? 0.0f : wheel);
        if (roster_over && lclick) lclick = 0;

        int ui_consumed = ps->wmap.open || menu_consumed || bar_consumed || roster_over || over_side ||
                          play_handle_minimap_and_orbs(ps, mx, my, ps->wmap.open ? 0 : lclick, 0, frac);
        if (!ui_consumed && !ps->menu.open) {
            play_build_world_hover(ps, cam, (float)mx, (float)my, frac);
            if (rclick && ps->hover_n > 0) {
                play_open_menu(ps, mx, my, ps->hover, ps->hover_n);
            } else if (lclick && ps->hover_n > 0) {
                play_exec_entry(ps, &ps->hover[0]);
            }
        }

        ps->client_accum_ms += dt_ms;
        while (ps->client_accum_ms >= 20.0) {
            ps->client_accum_ms -= 20.0;
            gui_tick(&scene->gui);
        }
        play_draw_and_handle_side(ps, mx, my, !ps->wmap.open && over_side && lclick, ps->wmap.open ? 0.0f : wheel);
        play_handle_minimap_and_orbs(ps, mx, my, 0, 1, frac);
        play_draw_hud(ps);
        if (!ps->wmap.open) play_draw_menu(ps, mx, my);
        admin_draw_world_map(ps, mx, my, lclick, rclick, wheel);
        if (ps->wmap.open) admin_draw_top_bar(ps, mx, my, 0); /* keep top bar crisp above map dim */
        world_scene_end(scene);
    }

    play_destroy(ps);
    free(ps);
}

static void play_smoke_render_frame_at(PlayState* ps, int mx, int my, const char* dir, const char* name) {
    WorldScene* scene = ps->scene;
    uint32_t obs_a = play_obs_id(ps);
    PlayVarpCtx vctx = {ps->w, obs_a};
    WorldViewVars vars = {play_varp_cb, &vctx};
    for (int f = 0; f < 3; f++) {
        scene->frame_t0 = world_scene_now_ms();
        BeginDrawing();
        Camera3D cam = world_scene_draw_3d(scene, &ps->cam, ps->w, obs_a, &vars, 0.0f, (uint64_t)ps->w->tick * 30u);
        admin_draw_3d_labels(ps, cam, 0, 0, 0, 0.0f);
        admin_draw_top_bar(ps, 0, 0, 0);
        admin_draw_roster(ps, 0, 0, 0, 0.0f);
        play_draw_and_handle_side(ps, 0, 0, 0, 0.0f);
        play_handle_minimap_and_orbs(ps, 0, 0, 0, 1, 0.0f);
        play_draw_hud(ps);
        play_draw_menu(ps, mx, my);
        admin_draw_world_map(ps, 0, 0, 0, 0, 0.0f);
        if (ps->wmap.open) admin_draw_top_bar(ps, 0, 0, 0);
        world_scene_end(scene);
    }
    if (dir) world_scene_shot(dir, name);
}

static void play_smoke_render_frame(PlayState* ps, const char* dir, const char* name) {
    play_smoke_render_frame_at(ps, 0, 0, dir, name);
}

#endif
