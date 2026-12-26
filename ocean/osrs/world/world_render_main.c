#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include "world_render_scene.h"
#include "../osrs_player_consumables.h"
#include "../osrs_skills.h"
#include "world_engine.h"
#include "world_market.h"
#include "world_render_play.h"
#include "world_content.h"
#include "gen/npc_data.h"
#include "gen/npc_names_generated.h"
#include "gen/skill_tables_generated.h"
#include "gen/skill_nodes_generated.h"
#include "world_quest_data.h"
#include "gen/quests/osrs_quest_text_generated.h"

enum { MEASURE_FRAMES = 60, WARM_FRAMES = 5, AGENTS = 32, CHATBOX_W = 519, CHATBOX_H = 142, MODAL_W = 512, MODAL_H = 334 };

typedef struct {
    const char* name;
    int x, y, plane;
    float yaw;
} TourStop;

static const TourStop TOUR[] = {
    {"lumbridge_castle", 3222, 3218, 0, 0.6f},
    {"lumbridge_castle_top", 3208, 3220, 2, 0.6f},
    {"varrock_square", 3212, 3428, 0, 2.4f},
    {"varrock_fountain", 3212, 3428, 0, 2.4f},
    {"grand_exchange", 3165, 3487, 0, 0.9f},
    {"grand_exchange_outside", 3165, 3466, 0, 0.0f},
    {"falador", 2965, 3380, 0, 3.6f},
    {"edgeville_dungeon", 3096, 9876, 0, 1.2f},
    {"wilderness", 3100, 3650, 0, 0.3f},
};

static long rss_kb(void) {
#ifdef __APPLE__
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return -1;
    return (long)(info.resident_size / 1024);
#else
    FILE* f = fopen("/proc/self/status", "r");
    assert(f);
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
    fclose(f);
    return kb;
#endif
}

/* Scripted visual regression scenes only. Spectated worlds use the training environment's content dispatch. */

typedef enum { MODAL_VIEW_NONE, MODAL_VIEW_BANK, MODAL_VIEW_GE, MODAL_VIEW_CHAT_NPC, MODAL_VIEW_CHATMENU } ModalView;

typedef struct {
    uint16_t worn[AGENTS][WORLD_WORN_SLOTS];
    int32_t chop_seq, attack_seq;
    uint16_t bank_obj[64];
    uint32_t bank_qty[64];
    int bank_count;
    WorldUiGeOffer ge;
    char ge_name[128];
    uint16_t chat_node, chat_npc;
    const char* menu[5];
    int menu_count;
    ModalView modal;
} Harness;

static Harness g_harness;

enum { WATCH_SCRIPT_HOLD = WORLD_SCRIPT_CONTENT_FIRST };

static int watch_woodcutting_loc(const World* w, const WorldTarget* t) {
    WorldLoc l = world_loc_find(w, t->tile, t->type, t->shape_angle);
    if (l.src == WORLD_NONE32 || (l.src & WORLD_LOC_DELTA_BIT)) return 0;
    int lo = 0, hi = SKILL_NODE_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (SKILL_NODES[mid].placement < l.src) lo = mid + 1;
        else hi = mid;
    }
    for (int i = lo; i < SKILL_NODE_COUNT && SKILL_NODES[i].placement == l.src; i++) {
        const SkillRow* r = &SKILL_ROWS[SKILL_NODES[i].row];
        if (r->kind == SKILL_ROW_GATHER_LOC && r->skill == OSRS_SKILL_WOODCUTTING) return 1;
    }
    return 0;
}

static int g_spectating;

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (g_spectating) return world_content_bind(w, t, trigger);
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC && t->op == 1 && watch_woodcutting_loc(w, t)) return WATCH_SCRIPT_HOLD;
    if (t->kind == WORLD_TARGET_NPC && t->op == 2) return WATCH_SCRIPT_HOLD;
    return WORLD_SCRIPT_NONE;
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    if (g_spectating) {
        world_content_run(w, agent, script, t, arg);
        return;
    }
    assert(script == WATCH_SCRIPT_HOLD);
    WorldAgent* a = &w->agents[agent];
    if (!a->cold->anim_tick || w->tick - a->cold->anim_tick >= 4)
        w_anim(w, agent, (uint16_t)(t->kind == WORLD_TARGET_LOC ? g_harness.chop_seq : g_harness.attack_seq));
    w_reop(w, agent, t, t->op);
}

static void harness_worn(const void* ctx, uint32_t agent, uint16_t out[WORLD_WORN_SLOTS]) {
    memcpy(out, ((const Harness*)ctx)->worn[agent], sizeof(uint16_t) * WORLD_WORN_SLOTS);
}

static int32_t harness_varp(const void* ctx, uint32_t varp) {
    (void)ctx, (void)varp;
    return 0;
}

static void harness_wear(uint32_t agent, const uint16_t* objs, int n) {
    for (int s = 0; s < WORLD_WORN_SLOTS; s++) g_harness.worn[agent][s] = 0xFFFF;
    for (int i = 0; i < n; i++) {
        const OsrsObjEquip* e = osrs_obj_equip(objs[i]);
        assert(e);
        if (e->wearpos[0] < WORLD_WORN_SLOTS) g_harness.worn[agent][e->wearpos[0]] = objs[i];
    }
}

static const uint16_t OUTFITS[6][4] = {
    {1351, 1129, 1095, 1061}, {1349, 1131, 1099, 1067}, {1353, 1115, 1067, 1061},
    {1355, 1127, 1079, 1163}, {1357, 1121, 1071, 1153}, {1359, 1113, 1073, 1155},
};

typedef struct {
    WorldScene scene;
    OsrsWorldStatic world;
    World* w;
    WorldScratch* sc;
    WorldViewMemory mem;
    WorldInput input[WORLD_MAX_AGENTS];
    uint32_t follow;
} Viewer;

static void viewer_world_new(Viewer* v, uint64_t seed, uint32_t agents) {
    if (v->w) {
        world_view_memory_free(&v->mem);
        world_destroy(v->w);
    }
    v->w = world_create(&v->world, seed, agents);
    world_npc_spot_enable(v->w);
    world_view_memory_init(&v->mem, v->w);
    world_scene_reset_locs(&v->scene);
    v->follow = 0;
    memset(v->input, 0, sizeof(v->input));
}

static void viewer_step(Viewer* v) {
    world_view_tick_begin(&v->mem, v->w);
    world_step(v->w, v->sc, v->input);
    world_view_tick_end(&v->mem, v->w);
    memset(v->input, 0, sizeof(v->input));
}

static void viewer_sync(Viewer* v) {
    WorldViewWorn worn = {harness_worn, &g_harness};
    world_scene_sync(&v->scene, v->w, &v->mem, &worn, v->follow);
}

static void viewer_draw_modal(Viewer* v) {
    Rectangle area = world_scene_game_area();
    Rectangle modal = {area.x + (area.width - MODAL_W) / 2, area.y + (area.height - CHATBOX_H - MODAL_H) / 2, MODAL_W, MODAL_H};
    Rectangle chat = {area.x + 4, area.y + area.height - CHATBOX_H - 4, CHATBOX_W, CHATBOX_H};
    const Harness* h = &g_harness;
    WorldUiTree* t = NULL;
    switch (h->modal) {
        case MODAL_VIEW_NONE: return;
        case MODAL_VIEW_BANK: t = world_iface_bank(&v->scene.ui, &(WorldUiBank){h->bank_obj, h->bank_qty, h->bank_count, 800}); break;
        case MODAL_VIEW_GE: t = world_iface_ge_setup(&v->scene.ui, &h->ge); break;
        case MODAL_VIEW_CHAT_NPC: {
            const OsrsQuestNode* n = &OSRS_QUEST_NODES[h->chat_node];
            const char* name = OSRS_NPC_DEF_NAMES[osrs_npc_def_index(n->b == OSRS_QUEST_NONE ? h->chat_npc : n->b)][0];
            t = world_iface_chat_page(&v->scene.ui, 1, name, OSRS_QUEST_STRINGS[OSRS_QUEST_NODE_TEXT[h->chat_node]]);
            break;
        }
        case MODAL_VIEW_CHATMENU: t = world_iface_chatmenu(&v->scene.ui, h->menu, h->menu_count); break;
    }
    if (h->modal == MODAL_VIEW_CHAT_NPC || h->modal == MODAL_VIEW_CHATMENU) {
        Texture2D bg = world_ui_sprite(&v->scene.ui, world_cache_sprite_id(v->scene.cache, "chat_background"), 0);
        DrawTexturePro(bg, (Rectangle){0, 0, (float)bg.width, (float)bg.height}, chat, (Vector2){0, 0}, 0, WHITE);
        world_ui_draw(&v->scene.ui, t, (Rectangle){chat.x + 7, chat.y + 7, 506, 129});
    } else {
        world_ui_draw(&v->scene.ui, t, modal);
    }
}

static double viewer_frame(Viewer* v, ViewCam* c, const char* label, float frac) {
    WorldViewVars vars = {harness_varp, &g_harness};
    world_scene_begin(&v->scene, c, v->w, v->follow, &vars, frac, label);
    viewer_draw_modal(v);
    return world_scene_end(&v->scene);
}

static int compare_double(const void* a, const void* b) {
    double d = *(const double*)a - *(const double*)b;
    return d < 0 ? -1 : d > 0;
}

/* Places agents [first, first + n) in a ring of radius r around (x, y) on walkable tiles. */
static void viewer_place_ring(Viewer* v, uint32_t first, uint32_t n, int x, int y, int plane, int r) {
    uint32_t placed = 0;
    for (int ring = 0; placed < n; ring++) {
        assert(ring < 64);
        int rr = r + ring;
        for (int k = 0; k < 8 * rr && placed < n; k++) {
            double a = 2.0 * PI * k / (8 * rr);
            int px = x + (int)lround(rr * cos(a)), py = y + (int)lround(rr * sin(a));
            if (world_flags(v->w, (uint32_t)px, (uint32_t)py, (uint32_t)plane) & OSRS_WORLD_FLOOR_BLOCKED) continue;
            int taken = 0;
            for (uint32_t j = first; j < first + placed && !taken; j++) taken = v->w->agents[j].p.x == px && v->w->agents[j].p.y == py;
            if (taken) continue;
            world_agent_place(v->w, first + placed++, (uint32_t)px, (uint32_t)py, (uint32_t)plane);
        }
    }
}

static void viewer_stop(Viewer* v, const TourStop* stop, const char* out_dir) {
    viewer_world_new(v, 1, 6);
    viewer_place_ring(v, 0, 6, stop->x, stop->y, stop->plane, 5);
    for (int a = 0; a < 6; a++) harness_wear((uint32_t)a, OUTFITS[a], 4);
    for (int i = 0; i < 3; i++) viewer_step(v);
    ViewCam c = {(float)stop->x + 0.5f, (float)stop->y + 0.5f, stop->yaw, 0.75f, 28.0f, stop->plane, 0, WORLD_LEVELS - 1};
    if (!strcmp(stop->name, "varrock_fountain")) c.pitch = 1.2f, c.dist = 12.0f;
    int bakes0 = v->scene.stream.bakes_present;
    double wall0 = v->scene.stream.bake_wall_ms_sum, cpu0 = v->scene.stream.bake_cpu_ms_sum;
    v->scene.stream.bake_wall_ms_max = 0;
    double t0 = world_scene_now_ms();
    world_scene_settle(&v->scene, c.tx, c.ty);
    double ready_ms = world_scene_now_ms() - t0;
    viewer_sync(v);
    for (int i = 0; i < WARM_FRAMES; i++) viewer_frame(v, &c, stop->name, 0);
    double frames[MEASURE_FRAMES], submits[MEASURE_FRAMES];
    for (int i = 0; i < MEASURE_FRAMES; i++) {
        frames[i] = viewer_frame(v, &c, stop->name, 0);
        submits[i] = v->scene.last_submit_ms;
    }
    qsort(frames, MEASURE_FRAMES, sizeof(double), compare_double);
    qsort(submits, MEASURE_FRAMES, sizeof(double), compare_double);
    world_scene_shot(out_dir, stop->name);
    int baked = v->scene.stream.bakes_present - bakes0;
    size_t static_bytes, dyn_bytes;
    int squares;
    world_stream_resident(&v->scene.stream, &static_bytes, &dyn_bytes, &squares);
    int dyn_locs = 0, animated = 0, multi = 0;
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++) {
        const WorldSlot* sl = &v->scene.stream.slots[i];
        if (sl->state != WORLD_SLOT_RESIDENT) continue;
        dyn_locs += (int)sl->bake->dyn_count;
        for (uint32_t d = 0; d < sl->bake->dyn_count; d++) {
            const WorldDynamicLoc* dl = &sl->bake->dyn[d];
            animated += dl->variant_count == 1 && sl->bake->variants[dl->variant_first].frame_count > 1;
            multi += dl->variant_count > 1;
        }
    }
    printf("stop %-22s baked %2d squares wall %6.1f ms/sq (max %6.1f) cpu %6.1f ms/sq  ready %7.1f ms  frame median %6.2f p95 %6.2f max %6.2f ms (cpu submit median %5.2f)  "
           "entities %4d (fill %.1f us)  visuals %4d  resident %2d squares static %6.1f MB dynamic %5.1f MB (%d locs, %d animated, %d multiloc)  regions-cpu %5.1f MB  "
           "entity-gpu %5.1f MB  multiloc looks %d (%d baked)  rss %6.1f MB\n",
           stop->name, baked, baked ? (v->scene.stream.bake_wall_ms_sum - wall0) / baked : 0, v->scene.stream.bake_wall_ms_max,
           baked ? (v->scene.stream.bake_cpu_ms_sum - cpu0) / baked : 0, ready_ms, frames[MEASURE_FRAMES / 2], frames[MEASURE_FRAMES * 95 / 100],
           frames[MEASURE_FRAMES - 1], submits[MEASURE_FRAMES / 2], v->scene.view_count, v->scene.fill_ns / 1e3, v->scene.entities.visual_count, squares,
           static_bytes / 1048576.0, dyn_bytes / 1048576.0, dyn_locs, animated, multi, world_stream_resident_cpu_bytes(&v->scene.stream) / 1048576.0,
           v->scene.entities.gpu_bytes / 1048576.0, v->scene.stream.multi_count, v->scene.stream.multi_bakes, rss_kb() / 1024.0);
    fflush(stdout);
}

/* Teleports through every tour stop with no drain in between, then settles on the last: stale queued squares must be
   reclaimed, never pinned. */
static void viewer_teleport_spam(Viewer* v) {
    int dropped0 = v->scene.stream.bakes_dropped;
    double t0 = world_scene_now_ms();
    for (int round = 0; round < 3; round++)
        for (size_t i = 0; i < sizeof(TOUR) / sizeof(*TOUR); i++) world_stream_request(&v->scene.stream, TOUR[i].x + 0.5f, TOUR[i].y + 0.5f);
    const TourStop* last = &TOUR[sizeof(TOUR) / sizeof(*TOUR) - 1];
    world_scene_settle(&v->scene, last->x + 0.5f, last->y + 0.5f);
    printf("teleport spam %d teleports, no drain between: settled in %.1f ms, %d stale bakes dropped\n",
           3 * (int)(sizeof(TOUR) / sizeof(*TOUR)), world_scene_now_ms() - t0, v->scene.stream.bakes_dropped - dropped0);
}

/* Lumbridge to Varrock at one tile per frame (15x run speed at 50 fps), streaming without blocking: the hitch gate.
   The start square is settled first, so the gate measures streaming while moving, not the teleport load. */
static void viewer_walk(Viewer* v) {
    viewer_world_new(v, 3, 1);
    world_agent_place(v->w, 0, 3222, 3218, 0);
    ViewCam c = {3222.5f, 3218.5f, 3.1f, 0.75f, 28.0f, 0, 0, WORLD_LEVELS - 1};
    world_scene_settle(&v->scene, c.tx, c.ty);
    viewer_sync(v);
    double worst = 0, sum = 0;
    int blank = 0, frames = 0;
    v->scene.stream.bake_wall_ms_max = 0;
    for (float y = 3218.5f; y <= 3428.5f; y += 1.0f, frames++) {
        c.ty = y;
        c.tx = 3222.5f + (3212.5f - 3222.5f) * (y - 3218.5f) / 210.0f;
        blank += world_stream_request(&v->scene.stream, c.tx, c.ty) > 0;
        world_stream_drain(&v->scene.stream, c.tx, c.ty, 2);
        double ms = viewer_frame(v, &c, "walk", 0);
        sum += ms;
        worst = ms > worst ? ms : worst;
    }
    printf("walk lumbridge->varrock %d frames  frame mean %.2f max %.2f ms  frames with a drawn square not resident %d  worst bake %.1f ms (square %d,%d)  "
           "dropped bakes %d\n",
           frames, sum / frames, worst, blank, v->scene.stream.bake_wall_ms_max, v->scene.stream.worst_rx, v->scene.stream.worst_ry, v->scene.stream.bakes_dropped);
}

/* Shows the scene around the followed agent: settles streaming, renders warm frames at game-tick fraction frac, saves name.png. */
static void viewer_scene_shot(Viewer* v, const char* out_dir, const char* name, float yaw, float pitch, float dist, float frac) {
    const WorldAgent* a = &v->w->agents[v->follow];
    ViewCam c = {(float)a->p.x + 0.5f, (float)a->p.y + 0.5f, yaw, pitch, dist, a->plane, 0, WORLD_LEVELS - 1};
    world_scene_settle(&v->scene, c.tx, c.ty);
    viewer_sync(v);
    for (int i = 0; i < WARM_FRAMES; i++) viewer_frame(v, &c, name, frac);
    world_scene_shot(out_dir, name);
    printf("scene %-18s tick %u  entities %d  fill %.1f us  loc rows %d  added placements %d  frame %.1f ms\n", name, v->w->tick, v->scene.view_count,
           v->scene.fill_ns / 1e3, v->scene.stream.row_count, v->scene.stream.placement_count, viewer_frame(v, &c, name, frac));
    fflush(stdout);
}

static WorldLoc scene_static_loc(const World* w, uint32_t src) {
    const OsrsWorldLoc* l = &w->s->locs[src];
    uint32_t tile = world_zone_tile_packed(w->s, world_static_loc_zone(w->s, src), l->tile);
    return (WorldLoc){src, tile, l->def, l->shape_angle};
}

/* Woodcutting gather placements within r tiles of (x, y), in placement order. */
static int scene_trees(const World* w, int x, int y, int r, WorldLoc* out, int cap) {
    int n = 0;
    for (int i = 0; i < SKILL_NODE_COUNT && n < cap; i++) {
        const SkillRow* row = &SKILL_ROWS[SKILL_NODES[i].row];
        if (row->kind != SKILL_ROW_GATHER_LOC || row->skill != OSRS_SKILL_WOODCUTTING) continue;
        if (n && out[n - 1].src == SKILL_NODES[i].placement) continue;
        WorldLoc l = scene_static_loc(w, SKILL_NODES[i].placement);
        if (osrs_world_tile_plane(l.tile) == 0 && world_view_near(osrs_world_tile_x(l.tile), osrs_world_tile_y(l.tile), x, y, r)) out[n++] = l;
    }
    return n;
}

/* The depleted form of a tree as a world def, or WORLD_NONE16 when world.bin has no def for it (the loc delta then removes the tree). */
static uint16_t scene_depleted(const World* w, uint16_t def) {
    uint32_t cache_id = w->s->loc_def_cache_id[def];
    for (size_t i = 0; i < sizeof(SKILL_DEPLETED) / sizeof(*SKILL_DEPLETED); i++)
        if (SKILL_DEPLETED[i].loc == cache_id) {
            uint16_t d = osrs_world_def_of_cache_id(w->s, SKILL_DEPLETED[i].depleted);
            if (d == OSRS_WORLD_NONE16) printf("scene draynor: depleted loc %u of tree %u has no world.bin def, the tree is removed instead\n", SKILL_DEPLETED[i].depleted, cache_id);
            return d == OSRS_WORLD_NONE16 ? WORLD_NONE16 : d;
        }
    fprintf(stderr, "scene: tree %u has no depleted loc\n", cache_id);
    abort();
}

static void scene_draynor_willows(Viewer* v, const char* out_dir) {
    const int cx = 3087, cy = 3235;
    viewer_world_new(v, 7, 24);
    WorldLoc trees[64];
    int n = scene_trees(v->w, cx, cy, 10, trees, 64);
    printf("scene draynor: %d trees within 10 tiles\n", n);
    assert(n >= 4);
    viewer_place_ring(v, 0, 24, cx, cy, 0, 3);
    for (uint32_t a = 0; a < 24; a++) harness_wear(a, OUTFITS[a % 6], 4);
    for (uint32_t a = 0; a < 24; a++) {
        const WorldLoc* t = &trees[2 + a % (uint32_t)(n - 2)];
        v->input[a] = (WorldInput){.tile = t->tile, .type = t->def, .click = WORLD_CLICK_LOC, .op = 1, .shape_angle = t->shape_angle};
    }
    for (int i = 0; i < 2; i++) world_loc_change(v->w, trees[i].src, scene_depleted(v->w, trees[i].def), trees[i].tile, trees[i].shape_angle, 100);
    for (int i = 0; i < 14; i++) viewer_step(v);
    uint16_t logs[3] = {1519, 1511, 1521};
    for (int i = 0; i < 6; i++)
        world_obj_add(v->w, logs[i % 3], 1, osrs_world_pack_tile((uint32_t)(cx - 2 + i), (uint32_t)(cy - 4), 0), 0, 0, 200);
    viewer_step(v);
    viewer_scene_shot(v, out_dir, "draynor_willows", 5.6f, 0.8f, 20.0f, 0.5f);
}

static void scene_bank(Viewer* v, const char* out_dir) {
    viewer_world_new(v, 11, 4);
    viewer_place_ring(v, 0, 4, 3092, 3243, 0, 1);
    for (uint32_t a = 0; a < 4; a++) harness_wear(a, OUTFITS[a], 4);
    static const uint16_t objs[] = {995, 1519, 1511, 1521, 1517, 1515, 1513, 1351, 1349, 1353, 1355, 1357, 1359, 436, 438, 440, 453, 444, 447,
                                    449, 317, 321, 335, 331, 377, 371, 379, 385, 314, 1739, 526, 532, 554, 555, 556, 557, 558, 561, 563, 1333,
                                    1127, 1079, 1163, 1201, 1215, 2434, 2440, 2436, 2442};
    g_harness.bank_count = (int)(sizeof(objs) / sizeof(*objs));
    for (int i = 0; i < g_harness.bank_count; i++) {
        g_harness.bank_obj[i] = objs[i];
        g_harness.bank_qty[i] = objs[i] == 995 ? 1234567 : osrs_obj_has(objs[i], OSRS_OBJ_STACKABLE) ? 2500 : 1 + (uint32_t)(i * 37 % 300);
    }
    w_open_modal(v->w, 0, WORLD_MODAL_BANK);
    g_harness.modal = MODAL_VIEW_BANK;
    viewer_step(v);
    viewer_scene_shot(v, out_dir, "bank", 0.4f, 0.8f, 18.0f, 0);
    g_harness.modal = MODAL_VIEW_NONE;
}

static void scene_ge(Viewer* v, const char* out_dir) {
    viewer_world_new(v, 13, 8);
    viewer_place_ring(v, 0, 8, 3165, 3489, 0, 2);
    for (uint32_t a = 0; a < 8; a++) harness_wear(a, OUTFITS[a % 6], 4);
    uint16_t obj = 1519;
    uint16_t item = wm_item_of_obj(obj);
    assert(item != WM_NO_ITEM);
    world_cache_obj_name(v->scene.cache, obj, g_harness.ge_name);
    /* A manually priced draft in a scene with no trade history. */
    uint32_t price = 100;
    g_harness.ge = (WorldUiGeOffer){.side = WORLD_GE_SELL, .obj = obj, .name = g_harness.ge_name, .qty = 1000, .price = price,
                                    .guide = 0, .fee = (uint64_t)wm_tax(price, WM_ITEMS[item].flags) * 1000};
    w_open_modal(v->w, 0, WORLD_MODAL_GE);
    g_harness.modal = MODAL_VIEW_GE;
    viewer_step(v);
    viewer_scene_shot(v, out_dir, "ge_offer", 0.9f, 0.8f, 20.0f, 0);
    g_harness.modal = MODAL_VIEW_NONE;
}

static void scene_dialogue(Viewer* v, const char* out_dir) {
    uint16_t entry = OSRS_QUEST_NODE_END, npc = 0;
    uint32_t spawn = 0;
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT && entry == OSRS_QUEST_NODE_END; i++) {
        const OsrsQuestTrigger* t = &OSRS_QUEST_TRIGGERS[i];
        if (t->kind != OSRS_QT_OPNPC || t->op != 1 || !osrs_npc_has_def(t->type)) continue;
        const OsrsQuestNode* page = &OSRS_QUEST_NODES[t->entry];
        if (page->kind != OSRS_QN_PAGE_NPC || (page->b != OSRS_QUEST_NONE && page->b != t->type) ||
            OSRS_QUEST_NODES[page->next].kind != OSRS_QN_MENU) continue;
        for (spawn = 0; spawn < v->world.npc_spawn_count && v->world.npc_spawns[spawn].npc != t->type; spawn++) {}
        if (spawn < v->world.npc_spawn_count) entry = t->entry, npc = t->type;
    }
    if (entry == OSRS_QUEST_NODE_END) world_abort("scene: no spawned NPC with an opening page followed by a menu");
    printf("scene dialogue: npc %u (%s), entry node %u\n", npc, OSRS_NPC_DEF_NAMES[osrs_npc_def_index(npc)][0], entry);
    uint32_t tile = v->world.npc_spawns[spawn].tile;
    viewer_world_new(v, 17, 2);
    viewer_place_ring(v, 0, 2, (int)osrs_world_tile_x(tile), (int)osrs_world_tile_y(tile), (int)osrs_world_tile_plane(tile), 1);
    for (uint32_t a = 0; a < 2; a++) harness_wear(a, OUTFITS[a], 4);
    v->input[0] = (WorldInput){.handle = spawn, .click = WORLD_CLICK_NPC, .op = 1};
    for (int i = 0; i < 3; i++) viewer_step(v);
    w_open_modal(v->w, 0, WORLD_MODAL_DIALOG);
    g_harness.chat_node = entry, g_harness.chat_npc = npc;
    g_harness.modal = MODAL_VIEW_CHAT_NPC;
    viewer_scene_shot(v, out_dir, "dialogue", 1.0f, 0.7f, 12.0f, 0);
    const OsrsQuestNode* m = &OSRS_QUEST_NODES[OSRS_QUEST_NODES[entry].next];
    g_harness.menu_count = m->a;
    for (int k = 0; k < m->a; k++) g_harness.menu[k] = OSRS_QUEST_STRINGS[OSRS_QUEST_OPTIONS[m->b + k].text];
    g_harness.modal = MODAL_VIEW_CHATMENU;
    viewer_scene_shot(v, out_dir, "dialogue_menu", 1.0f, 0.7f, 12.0f, 0);
    g_harness.modal = MODAL_VIEW_NONE;
}

/* Agent 0's player-owned house: a garden with its exit portal, the parlour north of it with a kitchen east and a dining room west of
   that, every slot holding its first buildable option, shot in building mode (hotspots and door hotspots) and outside it. */
static void scene_house(Viewer* v, const char* out_dir) {
    static WcnIndex* ix;
    if (!ix) ix = wcn_index_create(&v->world);
    viewer_world_new(v, 23, 1);
    harness_wear(0, OUTFITS[0], 4);
    wcn_world_attach(v->w, ix);
    WcnHouse* h = &v->w->con->houses[0];
    wcn_new_house(ix, h);
    h->rooms[h->n++] = (WcnRoom){.type = 2, .rot = 3, .x = WCN_START_X + 1, .y = WCN_START_Y + 1};
    h->rooms[h->n++] = (WcnRoom){.type = 3, .rot = 0, .x = WCN_START_X - 1, .y = WCN_START_Y + 1};
    for (int i = 0; i < h->n; i++)
        for (int s = 0; s < WCN_ROOMS[h->rooms[i].type].slot_n; s++)
            for (int k = 0; k < wcn_hotspot(&h->rooms[i], s)->opt_n && !h->rooms[i].furn[s]; k++)
                if (wcn_opt(&h->rooms[i], s, k)->supported) h->rooms[i].furn[s] = (uint8_t)(k + 1);
    h->rooms[1].furn[1] = 0;
    world_agent_place(v->w, 0, wcn_origin_x(0) + WCN_START_X * 8 + 3, wcn_origin_y(0) + WCN_START_Y * 8 + 6, WCN_PLANE);
    for (int build = 1; build >= 0; build--) {
        wcn_load(v->w, 0, build);
        world_scene_houses(&v->scene, v->w);
        viewer_step(v);
        viewer_scene_shot(v, out_dir, build ? "house_build" : "house", 0.6f, 1.1f, 20.0f, 0);
        viewer_scene_shot(v, out_dir, build ? "house_build_close" : "house_close", 2.2f, 0.75f, 9.0f, 0);
        wcn_unload(v->w, 0);
    }
    world_scene_houses(&v->scene, v->w);
    wcn_world_detach(v->w);
}

/* Agents attack the nearest cow not yet taken in the Lumbridge east field (visual stand-in for combat); after 8 ticks the
   followed agent's cow dies and drops its always-drop rows (bones, beef, hide) private to it. */
static void scene_fight(Viewer* v, const char* out_dir) {
    const uint16_t cow = 2790;
    const int cx = 3258, cy = 3275;
    viewer_world_new(v, 19, 6);
    viewer_place_ring(v, 0, 6, cx, cy, 0, 2);
    static const uint16_t gear[6][4] = {{1277, 1117, 1075, 1155}, {1291, 1101, 1087, 1137}, {1321, 1119, 1069, 1139},
                                        {1323, 1121, 1071, 1141}, {1325, 1123, 1073, 1143}, {1329, 1125, 1077, 1145}};
    for (uint32_t a = 0; a < 6; a++) harness_wear(a, gear[a], 4);
    for (int i = 0; i < 2; i++) viewer_step(v);
    uint32_t target[6];
    for (uint32_t a = 0; a < 6; a++) {
        int best = 1 << 30;
        for (uint32_t i = 0; i < v->world.npc_spawn_count; i++) {
            if (v->world.npc_spawns[i].npc != cow || !world_npc_active(v->w, i) || v->w->npcs[i].mode == WORLD_NPC_DEAD) continue;
            int taken = 0;
            for (uint32_t b = 0; b < a; b++) taken += target[b] == i;
            int d = abs(v->w->npcs[i].x - v->w->agents[a].p.x) + abs(v->w->npcs[i].y - v->w->agents[a].p.y) + 64 * taken;
            if (d < best) best = d, target[a] = i;
        }
        assert(best < 1 << 30);
        v->input[a] = (WorldInput){.handle = target[a], .click = WORLD_CLICK_NPC, .op = 2};
    }
    for (int i = 0; i < 10; i++) viewer_step(v);
    const OsrsNpcDef* def = &OSRS_NPC_DEFS[osrs_npc_def_index(cow)];
    assert(def->drop_table != OSRS_DROP_TABLE_NONE);
    const OsrsDropTable* table = &OSRS_DROP_TABLES[def->drop_table];
    uint32_t tile = world_view_npc_tile(&v->w->npcs[target[0]]);
    world_npc_despawn(v->w, target[0]);
    for (uint32_t r = table->always_first; r < table->always_first + table->always_n; r++)
        if (OSRS_DROP_ROWS[r].kind == OSRS_DROP_ITEM) world_obj_add(v->w, OSRS_DROP_ROWS[r].ref, OSRS_DROP_ROWS[r].qty_min, tile, 0, 100, 200);
    for (int i = 0; i < 2; i++) viewer_step(v);
    viewer_scene_shot(v, out_dir, "fight_loot", 2.6f, 0.95f, 26.0f, 0.4f);
}

/* The Home Teleport stage seqs and spotanims (SKILL_HOME_STAGES) on an agent in Lumbridge, one shot a few ticks into each stage; a shorn
   sheep beside its unshorn flock (the npc type change); Aubury's curse_casting spotanim (an npc spotanim). Visuals set as the content sets
   them: the viewer world carries no skill owner. */
static void scene_content_gaps(Viewer* v, const char* out_dir) {
    viewer_world_new(v, 29, 1);
    viewer_place_ring(v, 0, 1, 3222, 3218, 0, 1);
    viewer_step(v);
    uint32_t cast = v->w->tick;
    const int n = (int)(sizeof(SKILL_HOME_STAGES) / sizeof(SKILL_HOME_STAGES[0]));
    for (int s = 0; s < n; s++) {
        uint32_t next = s + 1 < n ? cast + SKILL_HOME_STAGES[s + 1].tick : cast + SKILL_HOME_TELEPORT_LAND;
        while (v->w->tick < cast + SKILL_HOME_STAGES[s].tick) viewer_step(v);
        if (SKILL_HOME_STAGES[s].spot != SKILL_NONE16) w_spotanim(v->w, 0, 0, SKILL_HOME_STAGES[s].spot, SKILL_HOME_STAGES[s].height, 0);
        w_anim(v->w, 0, SKILL_HOME_STAGES[s].seq);
        while (v->w->tick < (next + cast + SKILL_HOME_STAGES[s].tick) / 2) viewer_step(v);
        char name[32];
        snprintf(name, sizeof(name), "home_teleport_%d", s + 1);
        viewer_scene_shot(v, out_dir, name, 0.6f, 0.55f, 7.0f, 0.5f);
    }
    uint32_t sheep = WORLD_NONE32;
    viewer_world_new(v, 31, 1);
    viewer_place_ring(v, 0, 1, 3200, 3266, 0, 1);
    for (int i = 0; i < 2; i++) viewer_step(v);
    for (uint32_t i = 0; i < v->world.npc_spawn_count && sheep == WORLD_NONE32; i++)
        if (world_npc_active(v->w, i) && world_npc_type(v->w, i) == SKILL_SHEAR[0].npc) sheep = i;
    assert(sheep != WORLD_NONE32);
    world_npc_change_type(v->w, sheep, (uint16_t)SKILL_SHEAR[0].sheared, SKILL_SHEAR[0].regrow_ticks);
    w_anim(v->w, 0, SKILL_SHEAR[0].anim);
    viewer_step(v);
    printf("scene sheep: spawn %u at %u,%u shows npc %u\n", sheep, v->w->npcs[sheep].x, v->w->npcs[sheep].y, world_npc_type(v->w, sheep));
    world_agent_place(v->w, 0, v->w->npcs[sheep].x + 1u, v->w->npcs[sheep].y, 0);
    viewer_scene_shot(v, out_dir, "sheep_shorn", 2.2f, 0.7f, 9.0f, 0.3f);
    uint32_t aubury = WORLD_NONE32;
    viewer_world_new(v, 37, 1);
    for (uint32_t i = 0; i < v->world.npc_spawn_count; i++)
        if (v->world.npc_spawns[i].npc == SKILL_ESS_TELEPORTERS[0].npc) aubury = i;
    assert(aubury != WORLD_NONE32);
    viewer_place_ring(v, 0, 1, (int)osrs_world_tile_x(v->world.npc_spawns[aubury].tile), (int)osrs_world_tile_y(v->world.npc_spawns[aubury].tile), 0, 1);
    viewer_step(v);
    w_npc_spotanim(v->w, aubury, 0, SKILL_ESSENCE_SPOT_CURSE_CASTING, SKILL_ESSENCE_SPOT_CURSE_CASTING_HEIGHT, SKILL_ESSENCE_SPOT_CURSE_CASTING_DELAY);
    w_spotanim(v->w, 0, 0, SKILL_ESSENCE_SPOT_CURSE_IMPACT, SKILL_ESSENCE_SPOT_CURSE_IMPACT_HEIGHT, 0);
    w_spotanim(v->w, 0, 1, SKILL_HOME_STAGES[0].spot, SKILL_HOME_STAGES[0].height, 0);
    viewer_step(v);
    viewer_scene_shot(v, out_dir, "essence_teleport", 1.2f, 0.6f, 8.0f, 0.2f);
}

/* One tick with combat events appended to the sim's (synthetic attacks: the viewer world has no skill owner and fires no ranged). */
static void viewer_step_events(Viewer* v, const WorldCombatEvent* ev, int n) {
    world_view_tick_begin(&v->mem, v->w);
    world_step(v->w, v->sc, v->input);
    for (int k = 0; k < n; k++) v->w->combat_events[v->w->combat_event_n++] = ev[k];
    world_view_tick_end(&v->mem, v->w);
    memset(v->input, 0, sizeof(v->input));
}

/* An attack by src on dst next tick (swing, arg) whose hit of damage lands delay ticks after it, shot every 5 client cycles from the swing
   until the hit has landed. */
static void scene_attack(Viewer* v, const char* out_dir, const char* name, uint32_t src, uint32_t dst, WorldSwing swing, uint32_t arg, int delay,
                         int damage, float yaw) {
    WorldCombatEvent attack = {src, dst, 0, (uint16_t)arg, WORLD_EVENT_ATTACK, (uint8_t)swing, 0, (uint8_t)delay, 0};
    WorldCombatEvent hit = {src, dst, (int16_t)damage, 0, WORLD_EVENT_HIT, (uint8_t)swing, 0, 0, 0};
    viewer_step_events(v, &attack, 1);
    uint32_t t0 = v->w->tick;
    const WorldViewSpot* spot = &world_view_actor(&v->mem, dst)->spot[0];
    printf("scene %s: tick %u, projectile cycles %d..%d after the swing, target spotanim %d from cycle %u, hit lands tick %u\n", name, t0,
           v->mem.proj_n ? (int)(v->mem.proj[v->mem.proj_n - 1].start - t0 * 30) : -1, v->mem.proj_n ? (int)(v->mem.proj[v->mem.proj_n - 1].end - t0 * 30) : -1,
           spot->tick == t0 ? spot->spot - 1 : -1, spot->delay, t0 + (uint32_t)delay);
    for (uint32_t c = 0; c <= (uint32_t)delay * 30 + 20; c += 5) {
        while (v->w->tick < t0 + c / 30) viewer_step_events(v, &hit, v->w->tick + 1 == t0 + (uint32_t)delay);
        char shot[64];
        snprintf(shot, sizeof(shot), "%s_c%03u", name, c);
        viewer_scene_shot(v, out_dir, shot, yaw, 0.55f, 9.0f, (float)(c % 30) / 30.0f);
    }
}

/* The first spawn of an npc with ranged or magic graphics (impact: a magic one) on the surface. */
static uint32_t scene_npc_with_gfx(const Viewer* v, int magic) {
    for (uint32_t i = 0; i < v->world.npc_spawn_count; i++) {
        const OsrsNpcAttackGfx* g = osrs_npc_attack_gfx(v->world.npc_spawns[i].npc);
        uint32_t t = v->world.npc_spawns[i].tile;
        if (g && (g->impact != OSRS_SPOT_NONE) == magic && !osrs_world_tile_plane(t) && osrs_world_tile_y(t) < 4000) return i;
    }
    fprintf(stderr, "scene: no %s npc with attack graphics\n", magic ? "magic" : "ranged");
    abort();
}

static uint16_t scene_spell_row(uint16_t impact) {
    for (int k = 0; k < OSRS_SPELL_GFX_COUNT; k++)
        if (OSRS_SPELL_GFX[k].impact == impact) return OSRS_SPELL_GFX[k].row;
    fprintf(stderr, "scene: no combat spell with impact %u\n", impact);
    abort();
}

static uint32_t scene_cow(Viewer* v) {
    viewer_world_new(v, 41, 1);
    viewer_place_ring(v, 0, 1, 3258, 3275, 0, 1);
    for (int t = 0; t < 2; t++) viewer_step(v);
    for (uint32_t i = 0; i < v->world.npc_spawn_count; i++)
        if (v->world.npc_spawns[i].npc == 2790 && world_npc_active(v->w, i) && v->w->npcs[i].mode != WORLD_NPC_DEAD) return i;
    fprintf(stderr, "scene: no live cow for combat graphics\n");
    abort();
}

/* Combat graphics against real flights: wind strike unarmed and fire strike with a staff of fire on a cow (cast seq, launch spotanim,
   projectile, impact), a splashing fire strike, a dragon dagger special, an npc ranged and an npc magic attack on an agent. */
static void scene_combat_gfx(Viewer* v, const char* out_dir) {
    const uint16_t staff_of_fire = 1387, dragon_dagger = 5698;
    uint32_t i = scene_cow(v);
    const WorldNpc* n = &v->w->npcs[i];
    world_agent_place(v->w, 0, n->x - 4u, n->y, 0);
    harness_wear(0, OUTFITS[0], 4);
    viewer_step(v);
    uint16_t wind = scene_spell_row(92), fire = scene_spell_row(101);
    int d = encounter_dist_to_npc(v->w->agents[0].p.x, v->w->agents[0].p.y, n->x, n->y, n->size);
    scene_attack(v, out_dir, "spell_wind_strike", 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPELL, wind, encounter_magic_hit_delay(d, 1), 2, 1.6f);
    uint16_t staff[4] = {staff_of_fire, 1129, 1095, 1061};
    harness_wear(0, staff, 4);
    v->w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = staff_of_fire;
    scene_attack(v, out_dir, "spell_fire_strike_staff", 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPELL, fire, encounter_magic_hit_delay(d, 1), 6, 1.6f);
    scene_attack(v, out_dir, "spell_fire_strike_splash", 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPLASH, fire, encounter_magic_hit_delay(d, 1), 0, 1.6f);
    uint16_t dds[4] = {dragon_dagger, 1129, 1095, 1061};
    harness_wear(0, dds, 4);
    v->w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = dragon_dagger;
    world_agent_place(v->w, 0, n->x - 1u, n->y, 0);
    viewer_step(v);
    scene_attack(v, out_dir, "spec_dragon_dagger", 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPEC, ITEM_DRAGON_DAGGER, 1, 7, 1.6f);
    for (int magic = 0; magic < 2; magic++) {
        viewer_world_new(v, 43 + (uint64_t)magic, 1);
        uint32_t s = scene_npc_with_gfx(v, magic);
        viewer_place_ring(v, 0, 1, (int)osrs_world_tile_x(v->world.npc_spawns[s].tile), (int)osrs_world_tile_y(v->world.npc_spawns[s].tile), 0, 5);
        for (int t = 0; t < 2; t++) viewer_step(v);
        assert(world_npc_active(v->w, s));
        const WorldNpc* m = &v->w->npcs[s];
        printf("scene npc %s: spawn %u npc %u (%s) at %u,%u\n", magic ? "magic" : "ranged", s, world_npc_type(v->w, s),
               OSRS_NPC_DEF_NAMES[osrs_npc_def_index(world_npc_type(v->w, s))][0], m->x, m->y);
        world_agent_place(v->w, 0, m->x + 3u, m->y, 0);
        harness_wear(0, OUTFITS[1], 4);
        viewer_step(v);
        int dn = encounter_rect_distance(m->x, m->y, m->size, v->w->agents[0].p.x, v->w->agents[0].p.y, 1);
        int delay = encounter_projectile_base_hit_delay(dn, 0, magic ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
        scene_attack(v, out_dir, magic ? "npc_magic" : "npc_ranged", WORLD_ENTITY_NPC | s, 0, WORLD_SWING_NPC, 0, delay, 3, 4.7f);
    }
}

/* Agent ranged through the sim on a cow 5 tiles west of it: one Attack click each with a shortbow and bronze arrows, a bronze crossbow and
   bronze bolts, and bronze darts (accurate), frames every 5 client cycles from the first shot until its hit has landed; then Bind on the
   cow (a synthetic event: the viewer world has no spell owner). */
static void scene_ranged_gfx(Viewer* v, const char* out_dir) {
    static const uint16_t kits[3][2] = {{841, 882}, {9174, 877}, {806, OSRS_OBJ_NONE}};
    static const char* const names[3] = {"ranged_shortbow", "ranged_crossbow", "ranged_darts"};
    uint32_t i = scene_cow(v);
    WorldAgent* a = &v->w->agents[0];
    for (int k = 0; k < 3; k++) {
        const WorldNpc* n = &v->w->npcs[i];
        uint16_t kit[4] = {kits[k][0], 1129, 1095, 1061};
        harness_wear(0, kit, 4);
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = kits[k][0], a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = k == 2 ? 100 : 1;
        a->worn.obj[OSRS_WEARPOS_QUIVER] = kits[k][1], a->worn.count[OSRS_WEARPOS_QUIVER] = kits[k][1] == OSRS_OBJ_NONE ? 0 : 100;
        a->c.stances = 0, a->action_delay = 0;
        world_agent_place(v->w, 0, n->x - 5u, n->y, 0);
        viewer_step(v);
        v->input[0] = (WorldInput){.handle = i, .type = world_npc_type(v->w, i), .click = WORLD_CLICK_NPC,
                                   .op = OSRS_NPC_DEFS[v->w->combat.npc[i].def].attack_op};
        int shot = -1;
        for (int t = 0; t < 10 && shot < 0; t++) {
            viewer_step(v);
            for (uint32_t e = 0; e < v->w->combat_event_n; e++)
                if (v->w->combat_events[e].kind == WORLD_EVENT_ATTACK && v->w->combat_events[e].swing == WORLD_SWING_RANGED) shot = (int)e;
        }
        assert(shot >= 0);
        uint32_t t0 = v->w->tick, delay = v->w->combat_events[shot].delay;
        printf("scene %s: shot %u at tick %u from %d tiles, hit lands tick %u, quiver %u, hand %u\n", names[k], v->w->combat_events[shot].arg, t0,
               encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size), t0 + delay, a->worn.count[OSRS_WEARPOS_QUIVER], a->worn.count[OSRS_WEARPOS_RIGHT_HAND]);
        for (uint32_t c = 0; c <= delay * 30 + 20; c += 5) {
            while (v->w->tick < t0 + c / 30) viewer_step(v);
            char name[64];
            snprintf(name, sizeof(name), "%s_c%03u", names[k], c);
            viewer_scene_shot(v, out_dir, name, 1.6f, 0.55f, 11.0f, (float)(c % 30) / 30.0f);
        }
        a->ix.kind = WORLD_TARGET_NONE;
        for (int t = 0; t < 12; t++) viewer_step(v);
    }
    uint16_t bind = scene_spell_row(181);
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE, a->worn.obj[OSRS_WEARPOS_QUIVER] = OSRS_OBJ_NONE;
    harness_wear(0, OUTFITS[0], 4);
    const WorldNpc* n = &v->w->npcs[i];
    world_agent_place(v->w, 0, n->x - 5u, n->y, 0);
    viewer_step(v);
    scene_attack(v, out_dir, "spell_bind", 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPELL, bind,
                 encounter_magic_hit_delay(encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size), 1), 0, 1.6f);
}

/* Random policy watch: every agent clicks a random nearby tile, loc, npc or obj each few ticks. Reports the viewer's per-tick cost. */
static void scene_watch_random(Viewer* v, const char* out_dir, int ticks) {
    viewer_world_new(v, 23, AGENTS);
    viewer_place_ring(v, 0, AGENTS, 3222, 3218, 0, 3);
    for (uint32_t a = 0; a < AGENTS; a++) harness_wear(a, OUTFITS[a % 6], 4);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    double step_ms = 0, sync_ms = 0;
    ViewCam c = {3222.5f, 3218.5f, 0.6f, 0.75f, 28.0f, 0, 0, WORLD_LEVELS - 1};
    world_scene_settle(&v->scene, c.tx, c.ty);
    for (int t = 0; t < ticks; t++) {
        for (uint32_t a = 0; a < AGENTS; a++) {
            rng = world_mix64(rng + a);
            if (rng % 4) continue;
            const WorldAgent* ag = &v->w->agents[a];
            int dx = (int)(rng >> 8 & 15) - 7, dy = (int)(rng >> 16 & 15) - 7;
            v->input[a] = (WorldInput){.tile = osrs_world_pack_tile((uint32_t)(ag->p.x + dx), (uint32_t)(ag->p.y + dy), ag->plane), .click = WORLD_CLICK_WALK};
            if (rng >> 32 & 1) v->input[a].if_op = WORLD_IF_RUN_ON;
        }
        double t0 = world_scene_now_ms();
        viewer_step(v);
        double t1 = world_scene_now_ms();
        viewer_sync(v);
        step_ms += t1 - t0, sync_ms += world_scene_now_ms() - t1;
        const WorldAgent* f = &v->w->agents[v->follow];
        c.tx = f->p.x + 0.5f, c.ty = f->p.y + 0.5f;
        world_stream_request(&v->scene.stream, c.tx, c.ty);
        world_stream_drain(&v->scene.stream, c.tx, c.ty, 2);
        for (int k = 0; k < 3; k++) viewer_frame(v, &c, "watch_random", k / 3.0f);
    }
    world_scene_shot(out_dir, "watch_random");
    printf("watch random %d agents %d ticks: world_step %.3f ms/tick, view sync (locs + fill) %.1f us/tick = %.0f ns per agent-step (viewer only, shared box)\n",
           AGENTS, ticks, step_ms / ticks, sync_ms * 1e3 / ticks, sync_ms * 1e6 / ticks / AGENTS);
}

static uint64_t viewer_number(char** option, uint64_t min, uint64_t max) {
    const char* text = option[1];
    if (text && *text >= '0' && *text <= '9') {
        char* end;
        errno = 0;
        unsigned long long value = strtoull(text, &end, 10);
        if (!errno && !*end && value >= min && value <= max) return value;
    }
    fprintf(stderr, "world_view: %s requires a decimal integer in %llu..%llu, got '%s'\n",
            option[0], (unsigned long long)min, (unsigned long long)max, text ? text : "");
    exit(2);
}

int main(int argc, char** argv) {
    const char* cache_dir = getenv("OSRS_LIVE_CACHE");
    const char* world_bin = osrs_world_bin_path();
    const char* out_dir = NULL;
    const char* checkpoint = NULL;
    int workers = 4, radius = 32, tour = 1, scenes = 1, watch_ticks = 40, spectate_smoke = 0, ckpt_smoke = 0;
    int bots = -1, worlds = 0, hidden_hint = 512, layers_hint = 2, legacy = 0, greedy = 0;
    uint64_t seed = 73ull;
    uint32_t life_ticks = 0, skip_ticks = 0;
    int seed_set = 0, life_ticks_set = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cache") && i + 1 < argc) cache_dir = argv[++i];
        else if (!strcmp(argv[i], "--world") && i + 1 < argc) world_bin = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--checkpoint") && i + 1 < argc) checkpoint = argv[++i];
        else if (!strcmp(argv[i], "--workers")) workers = (int)viewer_number(&argv[i++], 1, WORLD_STREAM_MAX_WORKERS);
        else if (!strcmp(argv[i], "--radius")) radius = (int)viewer_number(&argv[i++], WORLD_DRAW_RADIUS_MIN, WORLD_DRAW_RADIUS_MAX);
        else if (!strcmp(argv[i], "--watch")) watch_ticks = (int)viewer_number(&argv[i++], 1, INT_MAX);
        else if (!strcmp(argv[i], "--agents")) bots = (int)viewer_number(&argv[i++], 1, WORLD_MEGA_MAX_AGENTS);
        else if (!strcmp(argv[i], "--worlds")) worlds = (int)viewer_number(&argv[i++], 1, PLAY_MAX_WORLDS);
        else if (!strcmp(argv[i], "--seed")) {
            seed = viewer_number(&argv[i++], 0, UINT64_MAX);
            seed_set = 1;
        }
        else if (!strcmp(argv[i], "--life-ticks")) {
            life_ticks = (uint32_t)viewer_number(&argv[i++], 0, UINT32_MAX);
            life_ticks_set = 1;
        }
        else if (!strcmp(argv[i], "--skip-ticks")) skip_ticks = (uint32_t)viewer_number(&argv[i++], 0, UINT32_MAX);
        /* The recurrent projection passes 3 * hidden as an int to SGEMM. */
        else if (!strcmp(argv[i], "--hidden")) hidden_hint = (int)viewer_number(&argv[i++], 1, INT_MAX / 3);
        else if (!strcmp(argv[i], "--layers")) layers_hint = (int)viewer_number(&argv[i++], 1, WPOL_MAX_LAYERS);
        else if (!strcmp(argv[i], "--legacy-padded-rms")) legacy = 1;
        else if (!strcmp(argv[i], "--greedy")) greedy = 1;
        else if (!strcmp(argv[i], "--spectate")) g_spectating = 1;
        else if (!strcmp(argv[i], "--spectate-smoke")) spectate_smoke = 1;
        else if (!strcmp(argv[i], "--checkpoint-smoke")) ckpt_smoke = 1;
        else if (!strcmp(argv[i], "--no-tour")) tour = 0;
        else if (!strcmp(argv[i], "--no-scenes")) scenes = 0;
        else {
            fprintf(stderr, "usage: world_view [--cache DIR] [--world world.bin] [--out DIR] [--checkpoint PATH.bin] [--agents 1..2048] [--worlds 1..16] [--seed N] [--life-ticks N] [--skip-ticks N] [--greedy] [--legacy-padded-rms] [--hidden H] [--layers L] [--spectate] [--spectate-smoke] [--checkpoint-smoke]\n");
            return 2;
        }
    }
    if (legacy && !checkpoint) { fprintf(stderr, "world_view: --legacy-padded-rms requires --checkpoint PATH.bin\n"); return 2; }
    if (checkpoint && spectate_smoke) {
        fprintf(stderr, "world_view: use --checkpoint-smoke for checkpoint playback\n");
        return 2;
    }
    if (ckpt_smoke && !checkpoint) { fprintf(stderr, "world_view: --checkpoint-smoke requires --checkpoint PATH.bin\n"); return 2; }
    /* world_view_check.sh selects the scripted tour and scenes with --out. */
    if (!out_dir || spectate_smoke || checkpoint) g_spectating = 1;
    if (!out_dir) out_dir = ".";
    if (!seed_set && checkpoint) seed = 20073ull;
    if (!life_ticks_set && checkpoint) life_ticks = 500000u;
    if (bots < 0) bots = checkpoint ? (ckpt_smoke ? 64 : WORLD_MEGA_MAX_AGENTS) : 32;
    if (!worlds) worlds = checkpoint ? 1 : 4;
    if (!cache_dir || !*cache_dir) {
        fprintf(stderr, "world_view: set OSRS_LIVE_CACHE or pass --cache DIR\n");
        return 2;
    }
    PlayConfig cfg = {
        .bot_count = bots, .world_count = worlds, .checkpoint = checkpoint,
        .seed = seed, .life_ticks = life_ticks, .skip_ticks = skip_ticks,
        .hidden_hint = hidden_hint, .layers_hint = layers_hint, .rms_norm = legacy, .greedy = greedy,
    };
    static Viewer v;
    v.world = osrs_world_open(world_bin);
    wsk_check_static(&v.world);
    v.sc = world_scratch_create();
    world_scene_init(&v.scene, cache_dir, v.world.header->cache_hash, workers, radius);
    g_harness.chop_seq = world_cache_seq_id(v.scene.cache, "human_woodcutting_bronze_axe");
    g_harness.attack_seq = world_cache_seq_id(v.scene.cache, "human_sword_slash");
    printf("viewer: %d workers, draw radius %d tiles, %d slots, rlgl GL version enum %d\n", workers, v.scene.stream.draw_radius, WORLD_STREAM_SLOTS,
           rlGetVersion());
    if (spectate_smoke) {
        PlayState* ps = calloc(1, sizeof(PlayState));
        if (!ps) world_abort("world_view: spectator state allocation failed");
        play_init_cfg(ps, &v.scene, &v.world, v.sc, &cfg);
        for (int t = 0; t < 20; t++) play_step_tick(ps);
        play_smoke_render_frame(ps, out_dir, "spectate_3d");

        /* Verify OSRS right-click mini-menu + universal picking in spectator mode:
           1) Agent pick (Follow / Inspect / Examine + combat level suffix + read-only no-op),
           2) Exact 10px stay-open vs 11px auto-close & horizontal row hit-test,
           3) Screenshot of live open mini-menu (spectate_minimenu.png),
           4) NPC pick (yellow name + ops above Walk here + Examine below Walk here),
           5) Inert static scenery pick (0 ops -> Walk here, cyan Examine <Name>, Cancel). */
        uint32_t obs_a = play_obs_id(ps);
        const WorldAgent* oa = &ps->w->agents[obs_a];
        const WorldRegionBake* ab = world_stream_region(&v.scene.stream, oa->p.x, oa->p.y);
        assert(ab != NULL);
        float ag = world_bake_ground(ab, oa->p.x + 0.5f, oa->p.y + 0.5f, oa->plane);
        view_follow_focus(&v.scene.stream, &ps->cam);
        Camera3D acam = view_camera(&ps->cam);
        Vector2 asp = GetWorldToScreen((Vector3){oa->p.x + 0.5f, ag + 0.9f, -(oa->p.y + 0.5f)}, acam);
        play_build_world_hover(ps, acam, asp.x, asp.y, 1.0f);
        char exp_suf[24], exp_name[128];
        snprintf(exp_name, sizeof(exp_name), "a%u %s", obs_a, admin_agent_controller(ps, obs_a));
        snprintf(exp_suf, sizeof(exp_suf), "  (level-%d)", play_agent_combat_level(oa));
        int found_follow = 0, found_trade = 0, found_bad = 0, tested_noop = 0;
        for (int i = 0; i < ps->hover_n; i++) {
            const PlayMenuEntry* e = &ps->hover[i];
            if (!strcmp(e->verb, "Follow") && e->kind == PLAY_ACT_SPECTATE_FOLLOW && e->aux_u32 == obs_a &&
                !strcmp(e->target, exp_name) && !strcmp(e->suffix, exp_suf) &&
                e->target_col.r == 255 && e->target_col.g == 255 && e->target_col.b == 255)
                found_follow = 1;
            if (!strcmp(e->verb, "Trade with") && e->kind == PLAY_ACT_NOOP && e->aux_u32 == obs_a &&
                !strcmp(e->target, exp_name) && !strcmp(e->suffix, exp_suf) &&
                e->target_col.r == 255 && e->target_col.g == 255 && e->target_col.b == 255)
                found_trade = 1;
            if ((!strcmp(e->verb, "Inspect") || !strcmp(e->verb, "Examine")) && !strcmp(e->target, exp_name))
                found_bad = 1;
            if (!tested_noop && e->kind == PLAY_ACT_NOOP) {
                play_exec_entry(ps, e);
                assert(play_obs_id(ps) == obs_a);
                tested_noop = 1;
            }
        }
        assert(found_follow && found_trade && !found_bad && tested_noop);
        assert(ps->hover_n > 0 && !strcmp(ps->hover[ps->hover_n - 1].verb, "Cancel"));

        /* Exact 10px stay-open vs 11px close margin + horizontal row bounds. */
        play_open_menu(ps, (int)asp.x, (int)asp.y, ps->hover, ps->hover_n);
        assert(ps->menu.open && ps->menu.count == ps->hover_n && ps->menu.h == 22 + ps->menu.count * PLAY_MENU_ROW_H);
        assert(play_menu_update_hover(ps, ps->menu.x + 10, ps->menu.y + 24) == 0 && ps->menu.open == 1);
        assert(play_menu_update_hover(ps, ps->menu.x - 5, ps->menu.y + 24) == -1 && ps->menu.open == 1);
        play_menu_update_hover(ps, ps->menu.x - 10, ps->menu.y);
        assert(ps->menu.open == 1);
        play_menu_update_hover(ps, ps->menu.x + ps->menu.w + 10, ps->menu.y);
        assert(ps->menu.open == 1);
        play_menu_update_hover(ps, ps->menu.x, ps->menu.y - 10);
        assert(ps->menu.open == 1);
        play_menu_update_hover(ps, ps->menu.x, ps->menu.y + ps->menu.h + 10);
        assert(ps->menu.open == 1);
        play_menu_update_hover(ps, ps->menu.x - 11, ps->menu.y);
        assert(ps->menu.open == 0);
        play_open_menu(ps, (int)asp.x, (int)asp.y, ps->hover, ps->hover_n);
        play_menu_update_hover(ps, ps->menu.x + ps->menu.w + 11, ps->menu.y);
        assert(ps->menu.open == 0);
        play_open_menu(ps, (int)asp.x, (int)asp.y, ps->hover, ps->hover_n);
        play_menu_update_hover(ps, ps->menu.x, ps->menu.y - 11);
        assert(ps->menu.open == 0);
        play_open_menu(ps, (int)asp.x, (int)asp.y, ps->hover, ps->hover_n);
        play_menu_update_hover(ps, ps->menu.x, ps->menu.y + ps->menu.h + 11);
        assert(ps->menu.open == 0);

        /* Capture screenshot of open OSRS right-click mini-menu with row 0 hovered in yellow. */
        play_open_menu(ps, (int)asp.x, (int)asp.y, ps->hover, ps->hover_n);
        play_smoke_render_frame_at(ps, ps->menu.x + 16, ps->menu.y + 24, out_dir, "spectate_minimenu");
        ps->menu.open = 0;

        /* Pick a nearby NPC on plane 0 and assert ops above Walk here + yellow Examine below Walk here. */
        PlayVarpCtx vctx_s = {ps->w, obs_a};
        WorldViewVars vars_s = {play_varp_cb, &vctx_s};
        int npc_vi = -1;
        float npc_best_d2 = 1e9f;
        char picked_npc_name[128] = {0};
        for (int i = 0; i < v.scene.view_count; i++) {
            const WorldViewEntity* e = &v.scene.view[i];
            if (e->kind != WORLD_VIEW_NPC || osrs_world_tile_plane(e->tile) != 0) continue;
            uint32_t spawn = e->id & ~WORLD_VIEW_ID_NPC;
            int resolved = world_cache_npc_resolve(v.scene.cache, (int)world_npc_type(ps->w, spawn), &vars_s);
            if (resolved < 0) continue;
            const WorldCacheNpcInfo* ni = play_npc_info(ps, resolved);
            if (!ni->name[0] || !strcmp(ni->name, "null")) continue;
            int has_op = 0;
            for (int k = 0; k < 5; k++) has_op |= ni->ops[k][0] != 0;
            if (!has_op) continue;
            float dx = (float)osrs_world_tile_x(e->tile) - ps->cam.tx;
            float dy = (float)osrs_world_tile_y(e->tile) - ps->cam.ty;
            float d2 = dx * dx + dy * dy;
            if (d2 < npc_best_d2) {
                npc_best_d2 = d2;
                npc_vi = i;
                snprintf(picked_npc_name, sizeof(picked_npc_name), "%s", ni->name);
            }
        }
        assert(npc_vi >= 0);
        {
            const WorldViewEntity* ne = &v.scene.view[npc_vi];
            uint32_t spawn = ne->id & ~WORLD_VIEW_ID_NPC;
            float nsz = (float)ps->w->npcs[spawn].size;
            if (nsz < 1.0f) nsz = 1.0f;
            float nx = (float)osrs_world_tile_x(ne->tile) + nsz * 0.5f;
            float ny = (float)osrs_world_tile_y(ne->tile) + nsz * 0.5f;
            ps->cam_free = 1;
            ps->cam.tx = nx; ps->cam.ty = ny; ps->cam.plane = 0;
            ps->cam.dist = 9.0f; ps->cam.pitch = 0.85f;
            view_follow_focus(&v.scene.stream, &ps->cam);
            const WorldRegionBake* nb = world_stream_region(&v.scene.stream, (int)floorf(nx), (int)floorf(ny));
            assert(nb != NULL);
            float ng = world_bake_ground(nb, nx, ny, 0);
            Camera3D ncam = view_camera(&ps->cam);
            Vector2 nsp = GetWorldToScreen((Vector3){nx, ng + 0.8f, -ny}, ncam);
            play_build_world_hover(ps, ncam, nsp.x, nsp.y, 0.0f);
            int walk_i = -1, npc_op_i = -1, npc_ex_i = -1;
            for (int i = 0; i < ps->hover_n; i++) {
                const PlayMenuEntry* e = &ps->hover[i];
                if (!strcmp(e->verb, "Walk here") && walk_i < 0) walk_i = i;
                if (!strcmp(e->target, picked_npc_name) && e->target_col.r == 255 && e->target_col.g == 255 && e->target_col.b == 0) {
                    if (!strcmp(e->verb, "Examine")) npc_ex_i = i;
                    else if (npc_op_i < 0) npc_op_i = i;
                }
            }
            assert(walk_i >= 0 && npc_op_i >= 0 && npc_op_i < walk_i && npc_ex_i > walk_i);
        }

        /* Pick an inert static scenery object (0 actions) near Lumbridge courtyard -> Walk here, cyan Examine, Cancel. */
        int found_inert = 0;
        float inert_wx = 0.0f, inert_wy = 0.0f, inert_h = 1.0f, inert_best_d2 = 1e9f;
        char picked_inert_name[128] = {0};
        for (int si = 0; si < WORLD_STREAM_SLOTS; si++) {
            const WorldSlot* sl = &v.scene.stream.slots[si];
            if (sl->state != WORLD_SLOT_RESIDENT || !sl->bake->present) continue;
            const WorldRegionBake* b = sl->bake;
            int rx0 = sl->rx * WORLD_SQUARE, ry0 = sl->ry * WORLD_SQUARE;
            for (uint32_t pi = 0; pi < b->static_pick_count; pi++) {
                const WorldStaticPickLoc* sp = &b->static_picks[pi];
                if (sp->plane != 0 || (sp->shape_angle >> 2) != 10 || sp->height_16 < 12) continue;
                int wx = rx0 + (sp->tile >> 6), wy = ry0 + (sp->tile & 63);
                float dx = (float)wx - 3222.0f, dy = (float)wy - 3218.0f;
                float d2 = dx * dx + dy * dy;
                if (d2 > 32.0f * 32.0f || d2 >= inert_best_d2) continue;
                const WorldCacheLocInfo* li = play_loc_info(ps, (int)sp->loc_id);
                if (!li->interactive || !li->name[0] || !strcmp(li->name, "null")) continue;
                int has_op = 0;
                for (int k = 0; k < 5; k++) has_op |= li->ops[k][0] != 0;
                if (has_op) continue;
                inert_best_d2 = d2;
                inert_wx = (float)wx + (sp->size_x > 0 ? (float)sp->size_x : 1.0f) * 0.5f;
                inert_wy = (float)wy + (sp->size_y > 0 ? (float)sp->size_y : 1.0f) * 0.5f;
                inert_h = (float)sp->height_16 / 16.0f;
                snprintf(picked_inert_name, sizeof(picked_inert_name), "%s", li->name);
                found_inert = 1;
            }
        }
        assert(found_inert);
        {
            ps->cam_free = 1;
            ps->cam.tx = inert_wx; ps->cam.ty = inert_wy; ps->cam.plane = 0;
            ps->cam.dist = 8.0f; ps->cam.pitch = 1.05f;
            view_follow_focus(&v.scene.stream, &ps->cam);
            const WorldRegionBake* sb = world_stream_region(&v.scene.stream, (int)floorf(inert_wx), (int)floorf(inert_wy));
            assert(sb != NULL);
            float sg = world_bake_ground(sb, inert_wx, inert_wy, 0);
            Camera3D scam = view_camera(&ps->cam);
            Vector2 ssp = GetWorldToScreen((Vector3){inert_wx, sg + inert_h * 0.5f, -inert_wy}, scam);
            play_build_world_hover(ps, scam, ssp.x, ssp.y, 0.0f);
            int walk_i = -1, ex_i = -1;
            for (int i = 0; i < ps->hover_n; i++) {
                const PlayMenuEntry* e = &ps->hover[i];
                if (!strcmp(e->verb, "Walk here") && walk_i < 0) walk_i = i;
                if (!strcmp(e->verb, "Examine") && !strcmp(e->target, picked_inert_name) &&
                    e->target_col.r == 0 && e->target_col.g == 255 && e->target_col.b == 255)
                    ex_i = i;
            }
            assert(walk_i >= 0 && ex_i > walk_i);
            assert(ps->hover_n > 0 && !strcmp(ps->hover[ps->hover_n - 1].verb, "Cancel"));
        }
        /* Verify 64-row stacked mini-menu clamps inside 840px canvas and scrolls cleanly to Cancel (row 63). */
        {
            PlayMenuEntry big[PLAY_MENU_MAX];
            memset(big, 0, sizeof(big));
            for (int i = 0; i < PLAY_MENU_MAX - 1; i++) {
                big[i].kind = PLAY_ACT_SPECTATE_FOLLOW;
                snprintf(big[i].verb, sizeof(big[i].verb), "Follow");
                snprintf(big[i].target, sizeof(big[i].target), "a%d", i);
                big[i].target_col = WHITE;
            }
            big[PLAY_MENU_MAX - 1].kind = PLAY_ACT_CANCEL;
            snprintf(big[PLAY_MENU_MAX - 1].verb, sizeof(big[PLAY_MENU_MAX - 1].verb), "Cancel");
            big[PLAY_MENU_MAX - 1].target_col = WHITE;
            play_open_menu(ps, 620, 420, big, PLAY_MENU_MAX);
            assert(ps->menu.open && ps->menu.count == PLAY_MENU_MAX);
            assert(ps->menu.vis_rows > 0 && ps->menu.vis_rows < PLAY_MENU_MAX);
            assert(ps->menu.y >= 0 && ps->menu.y + ps->menu.h <= WORLD_SCENE_H);
            int cx = ps->menu.x + ps->menu.w / 2;
            int first_y = ps->menu.y + 26;
            int last_vis_y = ps->menu.y + 26 + (ps->menu.vis_rows - 1) * PLAY_MENU_ROW_H;
            assert(play_menu_row_at(&ps->menu, cx, first_y) == 0);
            assert(play_menu_row_at(&ps->menu, cx, last_vis_y) == ps->menu.vis_rows - 1);
            play_menu_scroll(&ps->menu, PLAY_MENU_MAX);
            assert(ps->menu.scroll == PLAY_MENU_MAX - ps->menu.vis_rows);
            assert(play_menu_row_at(&ps->menu, cx, first_y) == PLAY_MENU_MAX - ps->menu.vis_rows);
            assert(play_menu_row_at(&ps->menu, cx, last_vis_y) == PLAY_MENU_MAX - 1);
            assert(!strcmp(ps->menu.entries[play_menu_row_at(&ps->menu, cx, last_vis_y)].verb, "Cancel"));
            play_menu_scroll(&ps->menu, -PLAY_MENU_MAX);
            assert(ps->menu.scroll == 0);
            ps->menu.open = 0;
        }
        ps->cam.dist = 20.0f;
        ps->cam.pitch = 0.72f;

        /* Verify world switch, agent switch, free-cam jump, and 2D world map render. */
        admin_switch_world(ps, ps->world_count > 1 ? 1 : 0);
        admin_select_agent(ps, ps->w->agent_count > 2 ? 2 : 0, 1);
        for (int t = 0; t < 5; t++) play_step_tick(ps);
        admin_jump_camera(ps, 3165.5f, 3487.5f, 0, 1); /* Grand Exchange free-cam */
        world_scene_settle(&v.scene, ps->cam.tx, ps->cam.ty);
        play_sync_view(ps);
        play_smoke_render_frame(ps, out_dir, "spectate_ge_freecam");
        wmap_open(&ps->wmap, &v.scene, &v.world, ps->cam.tx, ps->cam.ty);
        ps->wmap.zoom = 1.35f;
        play_smoke_render_frame(ps, out_dir, "spectate_2d_map");
        /* Verify clicking Underground -> Cam -> Surface resolves the toggled layer before clamping bounds. */
        int map_ox = 28, map_oy = ADMIN_BAR_H + 10, map_ow = WORLD_SCENE_W - 56;
        int btn_surf_x = map_ox + map_ow - 328 + 36;
        int btn_ug_x   = map_ox + map_ow - 328 + 76 + 43;
        int btn_cam_x  = map_ox + map_ow - 328 + 76 + 90 + 64 + 23;
        int btn_y      = map_oy + 15;
        BeginDrawing();
        admin_draw_world_map(ps, btn_ug_x, btn_y, 1, 0, 0.0f);
        world_scene_end(&v.scene);
        assert(ps->wmap.underground == 1 && ps->wmap.ug.ready && fabsf(ps->wmap.cy - 9800.0f) < 1.0f);
        BeginDrawing();
        admin_draw_world_map(ps, btn_cam_x, btn_y, 1, 0, 0.0f);
        world_scene_end(&v.scene);
        assert(ps->wmap.underground == 0 && fabsf(ps->wmap.cy - 3487.5f) < 1.0f);
        BeginDrawing();
        admin_draw_world_map(ps, btn_ug_x, btn_y, 1, 0, 0.0f);
        world_scene_end(&v.scene);
        assert(ps->wmap.underground == 1 && fabsf(ps->wmap.cy - 9800.0f) < 1.0f);
        BeginDrawing();
        admin_draw_world_map(ps, btn_surf_x, btn_y, 1, 0, 0.0f);
        world_scene_end(&v.scene);
        assert(ps->wmap.underground == 0 && fabsf(ps->wmap.cy - 3380.0f) < 1.0f);
        printf("spectate_smoke: worlds=%d bots=%d minimenu(agent+npc='%s'+inert='%s'+10px/11px) + W301/W302 + GE free-cam + 2D map PASS\n",
               ps->world_count, ps->bot_count, picked_npc_name, picked_inert_name);
        play_destroy(ps);
        free(ps);
        world_scene_shutdown(&v.scene);
        CloseWindow();
        return 0;
    }
    if (ckpt_smoke) {
        PlayState* ps = calloc(1, sizeof(PlayState));
        if (!ps) world_abort("world_view: checkpoint state allocation failed");
        cfg.skip_ticks = 0;
        play_init_cfg(ps, &v.scene, &v.world, v.sc, &cfg);
        for (int wi = 0; wi < ps->world_count; wi++) {
            const PlayWorldSlot* sl = &ps->worlds[wi];
            const World* w = sl->w;
            for (uint32_t a = 0; a < w->agent_count; a++) {
                assert(sl->pol_agents[a].policy_idx == a * (uint32_t)ps->policy->num_policies / w->agent_count);
                const WorldAgent* ag = &w->agents[a];
                assert(ag->p.x == WORLD_ENV_SPAWN_X && ag->p.y == WORLD_ENV_SPAWN_Y && ag->plane == WORLD_ENV_SPAWN_PLANE);
                assert(!(world_flags(w, ag->p.x, ag->p.y, ag->plane) & (OSRS_WORLD_FLOOR_BLOCKED | OSRS_WORLD_WALL_BITS)));
                assert(world_step_mask(w, ag->p.x, ag->p.y, ag->plane) != 0);
            }
        }
        if (skip_ticks) play_fast_forward(ps, skip_ticks, 1);
        /* Verify ALL 7 side-panel tabs render cleanly with zero missing-sprite aborts (incl. Prayer, Stats, Equipment, Combat, Spellbook). */
        static const GuiTab ALL_TABS[7] = {
            GUI_TAB_COMBAT, GUI_TAB_STATS, GUI_TAB_QUESTS, GUI_TAB_INVENTORY,
            GUI_TAB_EQUIPMENT, GUI_TAB_PRAYER, GUI_TAB_SPELLBOOK,
        };
        const char* capture_dir = strcmp(out_dir, ".") ? out_dir : NULL;
        for (int ti = 0; ti < 7; ti++) {
            v.scene.gui.active_tab = ALL_TABS[ti];
            char name[16];
            snprintf(name, sizeof(name), "tab_%d", ti);
            play_smoke_render_frame(ps, capture_dir, name);
        }
        v.scene.gui.active_tab = GUI_TAB_STATS;
        double t0 = world_scene_now_ms();
        uint32_t ff = 200;
        play_fast_forward(ps, ff, 0);
        double dt = world_scene_now_ms() - t0;
        for (int t = 0; t < 5; t++) play_step_tick(ps);
        int moved = 0, leveled = 0, xp_gained = 0;
        for (uint32_t a = 0; a < ps->w->agent_count; a++) {
            if (ps->w->tally[a].walked > 0) moved++;
            if (world_total_level(&ps->w->agents[a].p) > 33) leveled++;
            uint64_t xpt = 0;
            for (int sk = 0; sk < OSRS_SKILL_COUNT; sk++) xpt += ps->w->agents[a].p.xp_tenths[sk];
            if (xpt > 11540u) xp_gained++;
        }
        assert(ps->w->tick == skip_ticks + ff + 5u);
        assert(moved > 0);
        play_smoke_render_frame(ps, capture_dir, "ckpt_3d");
        wmap_open(&ps->wmap, &v.scene, &v.world, ps->cam.tx, ps->cam.ty);
        ps->wmap.zoom = 1.65f;
        play_smoke_render_frame(ps, capture_dir, "ckpt_2d_map");
        play_reset_server(ps);
        assert(ps->w->tick == 0);
        printf("checkpoint_smoke: K=%d H=%d L=%d worlds=%d agents=%u %u ticks in %.1f ms (%.0f ticks/s) moved=%d/%u xp=%d/%u leveled=%d/%u reset=OK PASS\n",
               ps->policy->num_policies, ps->policy->hidden, ps->policy->num_layers, ps->world_count, ps->w->agent_count,
               ff, dt, dt > 0.0 ? (double)ff * 1000.0 / dt : 0.0, moved, ps->w->agent_count, xp_gained, ps->w->agent_count, leveled, ps->w->agent_count);
        play_destroy(ps);
        free(ps);
        world_scene_shutdown(&v.scene);
        CloseWindow();
        return 0;
    }
    if (g_spectating) {
        world_play_run_cfg(&v.scene, &v.world, v.sc, &cfg);
        world_scene_shutdown(&v.scene);
        CloseWindow();
        return 0;
    }
    if (tour) {
        for (size_t i = 0; i < sizeof(TOUR) / sizeof(*TOUR); i++) viewer_stop(&v, &TOUR[i], out_dir);
        viewer_teleport_spam(&v);
        viewer_walk(&v);
    }
    if (scenes) {
        scene_draynor_willows(&v, out_dir);
        scene_bank(&v, out_dir);
        scene_ge(&v, out_dir);
        scene_dialogue(&v, out_dir);
        scene_fight(&v, out_dir);
        scene_house(&v, out_dir);
        scene_content_gaps(&v, out_dir);
        scene_combat_gfx(&v, out_dir);
        scene_ranged_gfx(&v, out_dir);
        scene_watch_random(&v, out_dir, watch_ticks);
    }
    world_scene_shutdown(&v.scene);
    CloseWindow();
    return 0;
}
