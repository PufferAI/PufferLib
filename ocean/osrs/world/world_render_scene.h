#ifndef OSRS_WORLD_RENDER_SCENE_H
#define OSRS_WORLD_RENDER_SCENE_H

#include <math.h>
#include <time.h>
#include <unistd.h>

#include "world_render.h"
#include "world_render_iface.h"
#include "world_view.h"

/* One window drawing a World around a followed agent: region streaming, entities, the side panel and agent labels. Shared by
   the scripted viewer (world_render_main.c) and the policy watch (world_watch.c). */

enum {
    WORLD_SCENE_W = 1240, WORLD_SCENE_H = 840, WORLD_SCENE_TAB_ROW_H = 37, WORLD_SCENE_ENTITIES = 8192,
    WORLD_SCENE_VIEW_RADIUS = 32, WORLD_SCENE_PATH = 4096,
};

/* ground and max_level follow the focus tile while its square is resident and hold their last value while it streams in. */
typedef struct {
    float tx, ty, yaw, pitch, dist;
    int plane;
    float ground;
    int max_level;
} ViewCam;

typedef struct {
    WorldStream stream;
    WorldEntities entities;
    WorldGl gl;
    GuiState gui;
    WorldUi ui;
    OsrsCacheHandle* cache;
    WorldViewEntity view[WORLD_SCENE_ENTITIES];
    WorldOverlayAnchor anchors[WORLD_SCENE_ENTITIES];
    int anchor_n;
    int hitmark[8], bar_full, bar_empty, headicon_prayer, headicon_pk;
    WorldViewHouse houses[WORLD_VIEW_HOUSES];
    WorldViewProjectile proj[WORLD_VIEW_PROJECTILES];
    int view_count, proj_count;
    uint32_t loc_version;
    double t0, frame_t0, last_submit_ms, fill_ns;
} WorldScene;

static double world_scene_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* Highest render level drawn (client class33): the focus plane when the focus tile has the roof flag or, with the camera pitch under
   310 of 2048 turns, any tile on the client's line walk from the camera tile to the focus tile has it; else every level. -1 while a
   tile's square streams in. */
static int view_max_level(const WorldStream* s, int fx, int fy, int x, int y, float pitch, int plane) {
    int roof = 0;
    if (pitch < 310.0f * (2.0f * PI / 2048.0f)) {
        int r = world_stream_roof(s, x, y, plane);
        if (r < 0) return -1;
        roof |= r;
        int dx = abs(fx - x), dy = abs(fy - y);
        int major_x = dx > dy;
        int steps = major_x ? dx : dy, slope = steps ? (major_x ? dy : dx) * 65536 / steps : 0, acc = 32768;
        for (int k = 0; k < steps; k++) {
            if (major_x) x += x < fx ? 1 : -1;
            else y += y < fy ? 1 : -1;
            if ((r = world_stream_roof(s, x, y, plane)) < 0) return -1;
            roof |= r;
            acc += slope;
            if (acc < 65536) continue;
            acc -= 65536;
            if (major_x) y += y < fy ? 1 : y > fy ? -1 : 0;
            else x += x < fx ? 1 : x > fx ? -1 : 0;
            if ((r = world_stream_roof(s, x, y, plane)) < 0) return -1;
            roof |= r;
        }
    }
    int r = world_stream_roof(s, fx, fy, plane);
    if (r < 0) return -1;
    return roof | r ? plane : WORLD_LEVELS - 1;
}

static void view_follow_focus(const WorldStream* s, ViewCam* c) {
    const WorldRegionBake* b = world_stream_region(s, (int)c->tx, (int)c->ty);
    if (!b) return;
    c->ground = world_bake_ground(b, c->tx, c->ty, c->plane);
    float reach = c->dist * cosf(c->pitch);
    int level = view_max_level(s, (int)c->tx, (int)c->ty, (int)floorf(c->tx + reach * sinf(c->yaw)), (int)floorf(c->ty - reach * cosf(c->yaw)),
                               c->pitch, c->plane);
    if (level >= 0) c->max_level = level;
}

static Camera3D view_camera(const ViewCam* c) {
    Vector3 target = {c->tx, c->ground + 1.0f, -c->ty};
    Vector3 pos = {target.x + c->dist * cosf(c->pitch) * sinf(c->yaw), target.y + c->dist * sinf(c->pitch),
                   target.z + c->dist * cosf(c->pitch) * cosf(c->yaw)};
    return (Camera3D){.position = pos, .target = target, .up = {0, 1, 0}, .fovy = 45.0f, .projection = CAMERA_PERSPECTIVE};
}

/** Opens the window, the cache at cache_dir and the region streamer, with the stats tab showing. */
static void world_scene_init(WorldScene* s, const char* cache_dir, uint64_t cache_hash, int workers, int radius) {
    s->cache = world_cache_open(cache_dir, cache_hash);
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_VSYNC_HINT);
    InitWindow(WORLD_SCENE_W, WORLD_SCENE_H, "osrs world");
    s->entities.src = world_entity_source_new(s->cache);
    s->gl = world_gl_init(s->entities.src);
    world_stream_init(&s->stream, s->cache, workers, radius);
    s->gui.active_tab = GUI_TAB_STATS;
    s->gui.panel_x = WORLD_SCENE_W - GUI_SIDE_MENU_W;
    s->gui.panel_w = GUI_SIDE_MENU_W;
    s->gui.panel_h = WORLD_SCENE_TAB_ROW_H + GUI_SIDE_CONTENT_H + WORLD_SCENE_TAB_ROW_H;
    s->gui.panel_y = WORLD_SCENE_H - s->gui.panel_h;
    s->gui.tab_h = WORLD_SCENE_TAB_ROW_H;
    gui_load_panel_sprites(&s->gui);
    gui_load_named_asset_range(&s->gui, "combatboxes_large", 0, 1);
    gui_load_named_asset_range(&s->gui, "combatboxes_very_large", 0, 1);
    world_ui_init(&s->ui, s->cache, &s->gui);
    const char* hitmarks[8] = {"hitmark,9", "hitmark,10", "hitmark,0", "hitmark,1", "hitmark,2", "hitmark,11", "hitmark,3", "hitmark,24"};
    for (int k = 0; k < 8; k++) s->hitmark[k] = world_cache_sprite_id(s->cache, hitmarks[k]);
    s->bar_full = world_cache_sprite_id(s->cache, "standard_health_30,0");
    s->bar_empty = world_cache_sprite_id(s->cache, "standard_health_30,1");
    s->headicon_prayer = world_cache_sprite_id(s->cache, "headicons_prayer");
    s->headicon_pk = world_cache_sprite_id(s->cache, "headicons_pk");
    s->t0 = world_scene_now_ms();
}

static void world_scene_shutdown(WorldScene* s) {
    world_stream_shutdown(&s->stream);
    world_entities_free(&s->entities);
    world_ui_free(&s->ui);
    gui_unload_panel_sprites(&s->gui);
    world_gl_free(&s->gl);
    world_cache_close(s->cache);
    s->cache = NULL;
}

/** Forgets the loc rows of a previous World. */
static void world_scene_reset_locs(WorldScene* s) {
    s->loc_version = 0;
    world_stream_set_locs(&s->stream, 0);
}

/** Loc deltas, the entity list and the projectiles around (cx, cy, plane) within radius, with private state for observer. */
static void world_scene_sync_at(WorldScene* s, const World* w, const WorldViewMemory* mem, const WorldViewWorn* worn, uint32_t observer,
                                int cx, int cy, int plane, int radius) {
    uint32_t version = world_view_loc_version(w);
    if (version != s->loc_version) {
        int n = world_view_locs(w, s->stream.rows, WORLD_LOC_ROWS);
        world_stream_set_locs(&s->stream, n);
        s->loc_version = version;
    }
    double t0 = world_scene_now_ms();
    s->view_count = world_view_fill_at(w, mem, worn, observer, cx, cy, (uint32_t)plane, radius, s->view, WORLD_SCENE_ENTITIES);
    s->proj_count = world_view_projectiles_at(w, mem, cx, cy, (uint32_t)plane, radius, s->proj, WORLD_VIEW_PROJECTILES);
    s->fill_ns = (world_scene_now_ms() - t0) * 1e6;
}

/** Loc deltas, the entity list and the projectiles of follow's view. */
static void world_scene_sync(WorldScene* s, const World* w, const WorldViewMemory* mem, const WorldViewWorn* worn, uint32_t follow) {
    const WorldAgent* f = &w->agents[follow];
    world_scene_sync_at(s, w, mem, worn, follow, f->p.x, f->p.y, f->plane, WORLD_SCENE_VIEW_RADIUS);
}

static inline Color world_scene_sky_color(float ty) {
    return ty >= 6400.0f ? (Color){8, 8, 12, 255} : (Color){164, 198, 226, 255};
}

/** The loaded player-owned houses of a World with Construction attached (w->con). */
static void world_scene_houses(WorldScene* s, const World* w) {
    world_stream_set_houses(&s->stream, s->houses, world_view_houses(w, s->houses, WORLD_VIEW_HOUSES));
}

/** Streams every square around (x, y) in before returning. */
static void world_scene_settle(WorldScene* s, float x, float y) {
    while (world_stream_request(&s->stream, x, y)) {
        world_stream_drain(&s->stream, x, y, WORLD_STREAM_SLOTS);
        usleep(500);
    }
    world_stream_drain(&s->stream, x, y, WORLD_STREAM_SLOTS);
}

static inline Rectangle world_scene_game_area(void) { return (Rectangle){0, 0, (float)(WORLD_SCENE_W - GUI_SIDE_MENU_W), (float)WORLD_SCENE_H}; }

static int world_project_screen(Vector3 p, Camera3D cam, Vector2* out) {
    float fx = cam.target.x - cam.position.x, fy = cam.target.y - cam.position.y, fz = cam.target.z - cam.position.z;
    float vx = p.x - cam.position.x, vy = p.y - cam.position.y, vz = p.z - cam.position.z;
    if (fx * vx + fy * vy + fz * vz <= 0.1f * sqrtf(fx * fx + fy * fy + fz * fz)) return 0;
    *out = GetWorldToScreen(p, cam);
    return 1;
}

static void world_scene_labels(WorldScene* s, Camera3D cam, uint32_t follow) {
    for (int i = 0; i < s->view_count; i++) {
        const WorldViewEntity* e = &s->view[i];
        if (e->kind != WORLD_VIEW_PLAYER) continue;
        const WorldRegionBake* b = world_stream_region(&s->stream, (int)osrs_world_tile_x(e->tile), (int)osrs_world_tile_y(e->tile));
        if (!b) continue;
        float x = osrs_world_tile_x(e->tile) + 0.5f, y = osrs_world_tile_y(e->tile) + 0.5f;
        Vector2 p;
        if (!world_project_screen((Vector3){x, world_bake_ground(b, x, y, (int)osrs_world_tile_plane(e->tile)) + 1.6f, -y}, cam, &p)) continue;
        osrs_font_draw_centered(&s->ui.fonts[OSRS_FONT_P11], TextFormat("a%u%s", e->id, e->id == follow ? "*" : ""), (int)p.x, (int)p.y,
                                e->id == follow ? YELLOW : WHITE, OSRS_TEXT_SHADOWED);
    }
}

/* Health bars, overhead prayers, PvP skulls, and hitsplats over the anchored entities. */
static void world_scene_combat(WorldScene* s, Camera3D cam, uint64_t now) {
    static const int dx[WORLD_VIEW_SPLATS] = {0, 0, -15, 15}, dy[WORLD_VIEW_SPLATS] = {0, -20, -10, -10};
    for (int i = 0; i < s->anchor_n; i++) {
        const WorldOverlayAnchor* a = &s->anchors[i];
        const WorldViewEntity* v = &s->view[a->view];
        int bar_shown = v->bar_cycle && now < (uint64_t)v->bar_cycle + WORLD_BAR_CYCLES;
        Vector2 p;
        if ((bar_shown || v->overhead_prayer >= 0 || v->skulled) &&
            world_project_screen((Vector3){a->x, a->ground + a->height + 15.0f / 128.0f, -a->y}, cam, &p)) {
            int top_y = (int)p.y - 2;
            if (bar_shown) {
                Texture2D full = world_ui_sprite(&s->ui, s->bar_full, 0), empty = world_ui_sprite(&s->ui, s->bar_empty, 0);
                int bx = (int)p.x - full.width / 2, by = (int)p.y - (empty.height - 2);
                int fill = full.width * v->hp30 / 30;
                DrawTexture(empty, bx, by, WHITE);
                DrawTextureRec(full, (Rectangle){0, 0, (float)fill, (float)full.height}, (Vector2){(float)bx, (float)by}, WHITE);
                top_y = by - 2;
            }
            if (v->overhead_prayer >= 0) {
                Texture2D icon = world_ui_sprite(&s->ui, s->headicon_prayer, v->overhead_prayer);
                DrawTexture(icon, (int)p.x - icon.width / 2, top_y - icon.height, WHITE);
                top_y -= icon.height + 1;
            }
            if (v->skulled) {
                Texture2D skull = world_ui_sprite(&s->ui, s->headicon_pk, 0);
                DrawTexture(skull, (int)p.x - skull.width / 2, top_y - skull.height, WHITE);
            }
        }
        Vector2 c;
        if (!world_project_screen((Vector3){a->x, a->ground + a->height * 0.5f, -a->y}, cam, &c)) continue;
        for (int k = 0; k < WORLD_VIEW_SPLATS; k++) {
            const WorldViewSplat* h = &v->splat[k];
            if (!h->cycle || now < h->cycle || now >= (uint64_t)h->cycle + WORLD_SPLAT_CYCLES) continue;
            int hm = h->kind == WORLD_SPLAT_POISON ? 4
                   : h->kind == WORLD_SPLAT_VENOM ? 5
                   : h->kind == WORLD_SPLAT_DISEASE ? 6
                   : h->kind == WORLD_SPLAT_MAX ? (h->lit ? 7 : 1)
                   : (h->lit ? 2 : 0) + (h->value > 0);
            Texture2D t = world_ui_sprite(&s->ui, s->hitmark[hm], 0);
            int x = (int)c.x + dx[k], top = (int)c.y + dy[k] - 12;
            DrawTexture(t, x - t.width / 2, top, WHITE);
            osrs_font_draw_centered(&s->ui.fonts[OSRS_FONT_P11], TextFormat("%d", h->value), x, top + 16, WHITE, OSRS_TEXT_SHADOWED);
        }
    }
}

/** Draws the 3D world with OSRS horizon fog, entities, and combat overlays into an active raylib frame. */
static Camera3D world_scene_draw_3d(WorldScene* s, ViewCam* c, const World* w, uint32_t follow, const WorldViewVars* vars, float frac, uint64_t client_tick) {
    world_gl_animate_textures(&s->gl, client_tick);
    view_follow_focus(&s->stream, c);
    WorldViewClock clock = {w->tick, frac};
    Camera3D cam = view_camera(c);
    Color sky = world_scene_sky_color(c->ty);
    float r_end = (float)s->stream.draw_radius;
    float r_start = r_end * 0.70f;
    world_gl_set_fog(&s->gl, c->tx, c->ty, r_start, r_end, sky);
    ClearBackground(sky);
    rlSetClipPlanes(0.5, 500.0);
    BeginMode3D(cam);
    world_gl_begin(&s->gl);
    world_stream_draw(&s->stream, &s->gl, c->tx, c->ty, c->max_level, client_tick, vars);
    s->anchor_n = world_entities_draw(&s->entities, &s->gl, &s->stream, s->view, s->view_count, s->proj, s->proj_count, c->max_level, follow, clock, vars,
                                      s->anchors, WORLD_SCENE_ENTITIES);
    world_gl_end(&s->gl);
    EndMode3D();
    world_scene_combat(s, cam, (uint64_t)w->tick * 30 + (uint64_t)(frac * 30));
    return cam;
}

/* Cache sprites already have their client pixel size, including transparent padding. */
static void world_draw_texture_centered(Texture2D tex, Rectangle rect, Color tint) {
    DrawTexture(tex, (int)rect.x + ((int)rect.width - tex.width) / 2, (int)rect.y + ((int)rect.height - tex.height) / 2, tint);
}

static void world_draw_named_asset_centered(GuiState* gs, const char* name, Rectangle rect, Color tint) {
    world_draw_texture_centered(gui_asset(gs, name), rect, tint);
}

static int world_scene_stats(WorldScene* s, const WorldPlayer* p, int mx, int my, int show_combat) {
    GuiState* gs = &s->gui;
    const OsrsFont* font = &s->ui.fonts[OSRS_FONT_P11];
    int hover_skill = -1;
    int count = (int)(sizeof(GUI_SKILL_PANEL_SLOTS) / sizeof(GUI_SKILL_PANEL_SLOTS[0]));
    for (int i = 0; i < count; i++) {
        const GuiSkillPanelSlot* slot = &GUI_SKILL_PANEL_SLOTS[i];
        int current = p->current[slot->skill], base = p->base[slot->skill];
        Rectangle r = gui_side_component_rect(gs, "stats", slot->component_name, slot->fallback);
        DrawRectangleRec(r, (Color){72, 70, 60, 232});
        DrawRectangleRec((Rectangle){r.x, r.y, r.width, 1}, (Color){139, 130, 104, 255});
        DrawRectangleRec((Rectangle){r.x, r.y, 1, r.height}, (Color){139, 130, 104, 255});
        DrawRectangleRec((Rectangle){r.x, r.y + r.height - 1, r.width, 1}, (Color){28, 25, 21, 255});
        DrawRectangleRec((Rectangle){r.x + r.width - 1, r.y, 1, r.height}, (Color){28, 25, 21, 255});
        world_draw_named_asset_centered(gs, slot->icon_asset, (Rectangle){r.x + 3, r.y + 3, 24, 24}, WHITE);
        osrs_font_draw(font, TextFormat("%d", current), (int)r.x + 39, (int)r.y + 12, gui_skill_current_color(current, base), OSRS_TEXT_SHADOWED);
        osrs_font_draw(font, TextFormat("%d", base), (int)r.x + 39, (int)r.y + 27, GUI_TEXT_GREEN, OSRS_TEXT_SHADOWED);
        if (mx >= r.x && mx < r.x + r.width && my >= r.y && my < r.y + r.height) hover_skill = slot->skill;
    }
    Rectangle total = gui_side_component_rect(gs, "stats", "total", (Rectangle){0, 241, 190, 19});
    DrawRectangleRec(total, (Color){7, 7, 7, 238});
    DrawRectangleLinesEx(total, 1, (Color){99, 91, 68, 255});
    int level = world_total_level(p);
    if (show_combat) {
        osrs_font_draw_centered(font, TextFormat("Total level: %d   CB: %d", level, world_combat_level(p)),
                                (int)(total.x + total.width * 0.5f), (int)(total.y + 15), GUI_TEXT_YELLOW, OSRS_TEXT_SHADOWED);
    } else {
        const char* text = TextFormat("Total level: %d", level);
        osrs_font_draw(font, text, (int)(total.x + (total.width - osrs_font_width(font, text)) * 0.5f),
                       (int)(total.y + 15), GUI_TEXT_YELLOW, OSRS_TEXT_SHADOWED);
    }
    return hover_skill;
}

/** Begins a frame: the world at game-tick fraction frac seen through c, health bars and hitsplats, follow's side panel, and with a
    label the agent labels and the label line. The caller may draw overlays, then ends the frame with world_scene_end. */
static void world_scene_begin(WorldScene* s, ViewCam* c, const World* w, uint32_t follow, const WorldViewVars* vars, float frac, const char* label) {
    s->frame_t0 = world_scene_now_ms();
    uint64_t client_tick = (uint64_t)((s->frame_t0 - s->t0) / 20.0);
    BeginDrawing();
    Camera3D cam = world_scene_draw_3d(s, c, w, follow, vars, frac, client_tick);
    if (label) world_scene_labels(s, cam, follow);
    gui_draw_tab_bar(&s->gui);
    world_scene_stats(s, &w->agents[follow].p, -1, -1, 0);
    if (label)
        DrawText(TextFormat("%s  %d,%d,%d  tick %u  levels 0..%d  entities %d", label, (int)c->tx, (int)c->ty, c->plane, w->tick, c->max_level,
                            s->view_count),
                 8, 8, 20, YELLOW);
}

/** Ends the frame; returns its wall ms. */
static double world_scene_end(WorldScene* s) {
    rlDrawRenderBatchActive();
    s->last_submit_ms = world_scene_now_ms() - s->frame_t0;
    EndDrawing();
    return world_scene_now_ms() - s->frame_t0;
}

static void world_scene_path(char path[WORLD_SCENE_PATH], const char* dir, const char* name, const char* ext) {
    int n = snprintf(path, WORLD_SCENE_PATH, "%s/%s.%s", dir, name, ext);
    if (n < 0 || n >= WORLD_SCENE_PATH) {
        fprintf(stderr, "world_view: cannot format capture path: %s/%s.%s\n", dir, name, ext);
        exit(EXIT_FAILURE);
    }
}

static void world_scene_shot(const char* dir, const char* name) {
    char path[WORLD_SCENE_PATH];
    world_scene_path(path, dir, name, "png");
    Image shot = LoadImageFromScreen();
    int saved = IsImageValid(shot) && ExportImage(shot, path);
    UnloadImage(shot);
    if (!saved) {
        fprintf(stderr, "world_view: failed to save screenshot: %s\n", path);
        exit(EXIT_FAILURE);
    }
}

#endif
