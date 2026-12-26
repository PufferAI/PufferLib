#ifndef WORLD_RENDER_UI_H
#define WORLD_RENDER_UI_H

#include <stdarg.h>

#include "world_render_api.h"
#include "../cache/osrs_cache_interfaces.h"
#include "../osrs_obj_table.h"
#include "../osrs_player_consumables.h"
#include "../osrs_gui.h"
#include "../osrs_font.h"

/* Cache IF3 interfaces drawn at runtime: the static component tree from the cache, plus the dynamic children a cs2 build
   proc creates (cc_create), which a binder ports by hand. No cs2 VM. Sprites and item icons decode from the cache on first use. */

enum {
    WORLD_UI_TEXTURES = 2048,
    WORLD_UI_GROUPS = 32,
    WORLD_UI_NODES = 4096,
    WORLD_UI_ARENA = 1 << 16,
    WORLD_UI_DYN_FILE = 0x8000,
    WORLD_UI_NO_OBJ = 0xFFFF,
};

typedef enum { WORLD_UI_LAYER = 0, WORLD_UI_RECT = 3, WORLD_UI_TEXT = 4, WORLD_UI_GRAPHIC = 5, WORLD_UI_MODEL = 6, WORLD_UI_LINE = 9 } WorldUiType;

typedef struct {
    OsrsUiComponent c;
    uint16_t obj;
    uint32_t qty;
} WorldUiNode;

typedef struct {
    uint32_t group;
    WorldUiNode* base;
    int base_count;
    WorldUiNode nodes[WORLD_UI_NODES];
    int count;
    char arena[WORLD_UI_ARENA];
    int arena_used;
} WorldUiTree;

typedef struct {
    uint64_t key;
    Texture2D tex;
} WorldUiTex;

typedef struct {
    OsrsCacheHandle* cache;
    const GuiState* gui;
    OsrsFont fonts[OSRS_FONT_COUNT];
    WorldUiTex tex[WORLD_UI_TEXTURES];
    int tex_count;
    WorldUiTree* trees[WORLD_UI_GROUPS];
    int tree_count;
} WorldUi;

static void world_ui_init(WorldUi* ui, OsrsCacheHandle* cache, const GuiState* gui) {
    memset(ui, 0, sizeof(*ui));
    ui->cache = cache;
    ui->gui = gui;
    for (int i = 0; i < OSRS_FONT_COUNT; i++) ui->fonts[i] = osrs_font_load(OSRS_ASSET(OSRS_FONT_FILES[i]));
}

static void world_ui_free(WorldUi* ui) {
    for (int i = 0; i < OSRS_FONT_COUNT; i++) UnloadTexture(ui->fonts[i].atlas);
    for (int i = 0; i < ui->tex_count; i++) UnloadTexture(ui->tex[i].tex);
    for (int i = 0; i < ui->tree_count; i++) {
        WorldUiTree* t = ui->trees[i];
        for (int j = 0; j < t->base_count; j++) {
            free((void*)t->base[j].c.name);
            free((void*)t->base[j].c.text);
        }
        free(t->base);
        free(t);
    }
    memset(ui, 0, sizeof(*ui));
}

static Texture2D world_ui_texture(WorldUi* ui, uint64_t key, uint32_t* (*decode)(WorldUi*, uint64_t, int*, int*)) {
    for (int i = 0; i < ui->tex_count; i++)
        if (ui->tex[i].key == key) return ui->tex[i].tex;
    if (ui->tex_count == WORLD_UI_TEXTURES) {
        fprintf(stderr, "world_ui: more than %d interface textures\n", WORLD_UI_TEXTURES);
        abort();
    }
    int w, h;
    uint32_t* px = decode(ui, key, &w, &h);
    Image img = {.data = px, .width = w, .height = h, .mipmaps = 1, .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
    Texture2D t = LoadTextureFromImage(img);
    free(px);
    ui->tex[ui->tex_count++] = (WorldUiTex){key, t};
    return t;
}

static uint32_t* world_ui_decode_sprite(WorldUi* ui, uint64_t key, int* w, int* h) {
    return world_cache_sprite(ui->cache, (int)(key & 0xFFFFFFu), (int)(key >> 24 & 0xFF), w, h);
}

static uint32_t* world_ui_decode_icon(WorldUi* ui, uint64_t key, int* w, int* h) {
    return world_cache_item_icon(ui->cache, (int)(key >> 32 & 0xFFFF), (int)(key & 0xFFFFFFFFu), w, h);
}

static Texture2D world_ui_sprite(WorldUi* ui, int id, int frame) {
    return world_ui_texture(ui, (uint64_t)frame << 24 | (uint32_t)id, world_ui_decode_sprite);
}

static Texture2D world_ui_icon(WorldUi* ui, int obj, uint32_t qty) {
    return world_ui_texture(ui, 1ull << 63 | (uint64_t)obj << 32 | qty, world_ui_decode_icon);
}

static char* world_ui_dup(const char* s) { return s ? strdup(s) : NULL; }

static void world_ui_load_group(WorldUi* ui, WorldUiTree* t, uint32_t group) {
    OsrsCache* cache = world_cache_raw(ui->cache);
    CacheGroup g = cache_read_group(cache, CACHE_INDEX_INTERFACES, (int)group);
    assert(g.file_count > 0);
    t->group = group;
    t->base = calloc((size_t)g.file_count, sizeof(WorldUiNode));
    t->base_count = g.file_count;
    for (int i = 0; i < g.file_count; i++) {
        uint32_t id = group << 16 | (uint32_t)g.file_ids[i];
        IfComponent c = if_component_decode(id, &g.files[i]);
        OsrsUiComponent* o = &t->base[i].c;
        *o = (OsrsUiComponent){
            .id = c.id, .parent_id = c.parent_id, .group_id = c.group_id, .file_id = c.file_id, .is_if3 = (unsigned char)c.is_if3,
            .type = (unsigned char)c.type, .hidden = (unsigned char)c.hidden, .sprite_tiling = (unsigned char)c.sprite_tiling,
            .filled = (unsigned char)c.filled, .line_direction = (unsigned char)c.line_direction, .text_shadowed = (unsigned char)c.text_shadowed,
            .flipped_vertically = (unsigned char)c.flipped_vertically, .flipped_horizontally = (unsigned char)c.flipped_horizontally,
            .no_click_through = (unsigned char)c.no_click_through, .opacity = (unsigned char)c.opacity, .border_type = (unsigned char)c.border_type,
            .line_width = (unsigned char)c.line_width, .line_height = (unsigned char)c.line_height, .content_type = c.content_type,
            .x = c.x, .y = c.y, .width = c.width, .height = c.height, .width_mode = c.width_mode, .height_mode = c.height_mode,
            .x_position_mode = c.x_position_mode, .y_position_mode = c.y_position_mode, .scroll_width = c.scroll_width,
            .scroll_height = c.scroll_height, .sprite_id = c.sprite_id, .texture_id = c.texture_id, .shadow_color = c.shadow_color,
            .model_id = c.model_id, .model_type = c.model_type, .font_id = c.font_id, .text_color = c.text_color, .click_mask = c.click_mask,
            .x_text_alignment = c.x_text_alignment, .y_text_alignment = c.y_text_alignment, .name = world_ui_dup(c.name),
            .text = world_ui_dup(c.text),
        };
        t->base[i].obj = WORLD_UI_NO_OBJ;
        if_component_free(&c);
    }
    cache_group_free(&g);
}

/* A fresh copy of group's static tree for this frame: binders edit it, then world_ui_draw draws it. */
static WorldUiTree* world_ui_tree(WorldUi* ui, uint32_t group) {
    WorldUiTree* t = NULL;
    for (int i = 0; i < ui->tree_count && !t; i++)
        if (ui->trees[i]->group == group) t = ui->trees[i];
    if (!t) {
        assert(ui->tree_count < WORLD_UI_GROUPS);
        t = ui->trees[ui->tree_count++] = calloc(1, sizeof(WorldUiTree));
        world_ui_load_group(ui, t, group);
    }
    assert(t->base_count <= WORLD_UI_NODES);
    memcpy(t->nodes, t->base, sizeof(WorldUiNode) * (size_t)t->base_count);
    t->count = t->base_count;
    t->arena_used = 0;
    return t;
}

static OsrsUiComponent* world_ui_com(WorldUiTree* t, uint32_t file) {
    for (int i = 0; i < t->base_count; i++)
        if (t->nodes[i].c.file_id == file) return &t->nodes[i].c;
    fprintf(stderr, "world_ui: interface %u has no component %u\n", t->group, file);
    abort();
}

/* Frame-lived formatted string. */
static char* world_ui_strf(WorldUiTree* t, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char* out = t->arena + t->arena_used;
    int n = vsnprintf(out, (size_t)(WORLD_UI_ARENA - t->arena_used), fmt, ap);
    va_end(ap);
    if (n < 0 || t->arena_used + n + 1 > WORLD_UI_ARENA) {
        fprintf(stderr, "world_ui: string arena full\n");
        abort();
    }
    t->arena_used += n + 1;
    return out;
}

static void world_ui_set_text(WorldUiTree* t, uint32_t file, const char* text) { world_ui_com(t, file)->text = world_ui_strf(t, "%s", text); }

static void world_ui_hide(WorldUiTree* t, uint32_t file, int hidden) { world_ui_com(t, file)->hidden = (unsigned char)hidden; }

/* cc_create: a dynamic child of component file, absolute position and size until the binder changes them. */
static WorldUiNode* world_ui_cc_create(WorldUiTree* t, uint32_t parent_file, WorldUiType type) {
    if (t->count == WORLD_UI_NODES) {
        fprintf(stderr, "world_ui: more than %d nodes in interface %u\n", WORLD_UI_NODES, t->group);
        abort();
    }
    WorldUiNode* n = &t->nodes[t->count];
    uint32_t file = WORLD_UI_DYN_FILE + (uint32_t)(t->count - t->base_count);
    *n = (WorldUiNode){.obj = WORLD_UI_NO_OBJ};
    n->c.id = t->group << 16 | file;
    n->c.parent_id = (int32_t)world_ui_com(t, parent_file)->id;
    n->c.group_id = t->group, n->c.file_id = file, n->c.is_if3 = 1, n->c.type = (unsigned char)type;
    n->c.sprite_id = -1, n->c.model_id = -1, n->c.font_id = -1, n->c.line_width = 1;
    t->count++;
    return n;
}

static void world_ui_place(WorldUiNode* n, int x, int y, int xmode, int ymode, int w, int h, int wmode, int hmode) {
    n->c.x = x, n->c.y = y, n->c.x_position_mode = xmode, n->c.y_position_mode = ymode;
    n->c.width = w, n->c.height = h, n->c.width_mode = wmode, n->c.height_mode = hmode;
}

static WorldUiNode* world_ui_graphic(WorldUi* ui, WorldUiTree* t, uint32_t parent, const char* name, int x, int y, int xmode, int ymode, int w,
                                     int h, int wmode, int hmode, int tiling) {
    WorldUiNode* n = world_ui_cc_create(t, parent, WORLD_UI_GRAPHIC);
    world_ui_place(n, x, y, xmode, ymode, w, h, wmode, hmode);
    n->c.sprite_id = world_cache_sprite_id(ui->cache, name);
    n->c.sprite_tiling = (unsigned char)tiling;
    return n;
}

static WorldUiNode* world_ui_text(WorldUiTree* t, uint32_t parent, const char* text, int x, int y, int w, int h, int font, int colour,
                                  int align_h, int align_v, int shadow) {
    WorldUiNode* n = world_ui_cc_create(t, parent, WORLD_UI_TEXT);
    world_ui_place(n, x, y, 0, 0, w, h, 0, 0);
    n->c.text = world_ui_strf(t, "%s", text);
    n->c.font_id = font, n->c.text_color = colour, n->c.x_text_alignment = align_h, n->c.y_text_alignment = align_v;
    n->c.text_shadowed = (unsigned char)shadow;
    return n;
}

static WorldUiNode* world_ui_rect(WorldUiTree* t, uint32_t parent, int x, int y, int w, int h, int colour, int filled, int trans) {
    WorldUiNode* n = world_ui_cc_create(t, parent, WORLD_UI_RECT);
    world_ui_place(n, x, y, 0, 0, w, h, 0, 0);
    n->c.text_color = colour, n->c.filled = (unsigned char)filled, n->c.opacity = (unsigned char)trans;
    return n;
}

static WorldUiNode* world_ui_item(WorldUiTree* t, uint32_t parent, uint16_t obj, uint32_t qty, int x, int y) {
    WorldUiNode* n = world_ui_cc_create(t, parent, WORLD_UI_GRAPHIC);
    world_ui_place(n, x, y, 0, 0, 36, 32, 0, 0);
    n->obj = obj, n->qty = qty;
    return n;
}

enum { WORLD_UI_POS_LEFT = 0, WORLD_UI_POS_CENTRE = 1, WORLD_UI_POS_RIGHT = 2, WORLD_UI_SIZE_ABS = 0, WORLD_UI_SIZE_MINUS = 1 };
enum { WORLD_UI_FONT_P11 = 494, WORLD_UI_FONT_P12 = 495, WORLD_UI_FONT_B12 = 496, WORLD_UI_FONT_Q8 = 497 };

/* [proc,steelborder](component, title, 0): tiled backing, title, corners, edges, divider and close button. */
static void world_ui_steelborder(WorldUi* ui, WorldUiTree* t, uint32_t file, const char* title) {
    world_ui_graphic(ui, t, file, "tradebacking", 0, 0, WORLD_UI_POS_CENTRE, WORLD_UI_POS_CENTRE, 2, 2, WORLD_UI_SIZE_MINUS, WORLD_UI_SIZE_MINUS, 1);
    WorldUiNode* text = world_ui_cc_create(t, file, WORLD_UI_TEXT);
    world_ui_place(text, 0, 6, WORLD_UI_POS_CENTRE, WORLD_UI_POS_LEFT, 12, 24, WORLD_UI_SIZE_MINUS, WORLD_UI_SIZE_ABS);
    text->c.text = world_ui_strf(t, "%s", title);
    text->c.font_id = WORLD_UI_FONT_B12, text->c.text_color = 0xff981f, text->c.text_shadowed = 1;
    text->c.x_text_alignment = OSRS_TEXT_ALIGN_CENTER, text->c.y_text_alignment = OSRS_TEXT_ALIGN_CENTER;
    world_ui_graphic(ui, t, file, "steelborder,0", 0, 0, WORLD_UI_POS_LEFT, WORLD_UI_POS_LEFT, 25, 30, 0, 0, 1);
    world_ui_graphic(ui, t, file, "steelborder,1", 0, 0, WORLD_UI_POS_RIGHT, WORLD_UI_POS_LEFT, 25, 30, 0, 0, 1);
    world_ui_graphic(ui, t, file, "steelborder,2", 0, 0, WORLD_UI_POS_LEFT, WORLD_UI_POS_RIGHT, 25, 30, 0, 0, 1);
    world_ui_graphic(ui, t, file, "steelborder,3", 0, 0, WORLD_UI_POS_RIGHT, WORLD_UI_POS_RIGHT, 25, 30, 0, 0, 1);
    world_ui_graphic(ui, t, file, "miscgraphics,2", -15, 0, WORLD_UI_POS_LEFT, WORLD_UI_POS_CENTRE, 36, 60, 0, WORLD_UI_SIZE_MINUS, 1);
    world_ui_graphic(ui, t, file, "steelborder2,1", -15, 0, WORLD_UI_POS_RIGHT, WORLD_UI_POS_CENTRE, 36, 60, 0, WORLD_UI_SIZE_MINUS, 1);
    world_ui_graphic(ui, t, file, "steelborder2,0", 0, -15, WORLD_UI_POS_CENTRE, WORLD_UI_POS_LEFT, 50, 36, WORLD_UI_SIZE_MINUS, 0, 1);
    world_ui_graphic(ui, t, file, "miscgraphics,3", 0, -15, WORLD_UI_POS_CENTRE, WORLD_UI_POS_RIGHT, 50, 36, WORLD_UI_SIZE_MINUS, 0, 1);
    world_ui_graphic(ui, t, file, "steelborder_divider,0", 0, 14, WORLD_UI_POS_CENTRE, WORLD_UI_POS_LEFT, 10, 26, WORLD_UI_SIZE_MINUS, 0, 1);
    world_ui_graphic(ui, t, file, "close_buttons,0", 3, 6, WORLD_UI_POS_RIGHT, WORLD_UI_POS_LEFT, 26, 23, 0, 0, 1);
}

static Color world_ui_colour(int rgb, int trans) {
    return (Color){(unsigned char)(rgb >> 16 & 0xFF), (unsigned char)(rgb >> 8 & 0xFF), (unsigned char)(rgb & 0xFF), (unsigned char)(255 - trans)};
}

static void world_ui_draw_graphic(WorldUi* ui, const WorldUiNode* n, Rectangle r) {
    if (n->obj != WORLD_UI_NO_OBJ) {
        Texture2D tex = world_ui_icon(ui, n->obj, n->qty);
        DrawTexturePro(tex, (Rectangle){0, 0, (float)tex.width, (float)tex.height}, (Rectangle){r.x, r.y, (float)tex.width, (float)tex.height},
                       (Vector2){0, 0}, 0, world_ui_colour(0xFFFFFF, n->c.opacity));
        if (n->qty != 1 || osrs_obj_has(n->obj, OSRS_OBJ_STACKABLE)) {
            char text[16];
            gui_format_stack_quantity((int)n->qty, text, sizeof(text));
            osrs_font_draw(&ui->fonts[OSRS_FONT_P11], text, (int)r.x, (int)r.y + 9, gui_stack_text_color((int)n->qty), OSRS_TEXT_SHADOWED);
        }
        return;
    }
    if (n->c.sprite_id < 0) return;
    Texture2D tex = world_ui_sprite(ui, n->c.sprite_id, 0);
    Color tint = world_ui_colour(0xFFFFFF, n->c.opacity);
    float sw = n->c.flipped_horizontally ? -(float)tex.width : (float)tex.width, sh = n->c.flipped_vertically ? -(float)tex.height : (float)tex.height;
    if (!n->c.sprite_tiling) {
        DrawTexturePro(tex, (Rectangle){0, 0, sw, sh}, r, (Vector2){0, 0}, 0, tint);
        return;
    }
    for (float y = r.y; y < r.y + r.height; y += (float)tex.height)
        for (float x = r.x; x < r.x + r.width; x += (float)tex.width) {
            float w = fminf((float)tex.width, r.x + r.width - x), h = fminf((float)tex.height, r.y + r.height - y);
            DrawTexturePro(tex, (Rectangle){0, 0, sw < 0 ? -w : w, sh < 0 ? -h : h}, (Rectangle){x, y, w, h}, (Vector2){0, 0}, 0, tint);
        }
}

static void world_ui_draw_node(WorldUi* ui, const WorldUiTree* t, const WorldUiNode* n, Rectangle r, GuiUiClipState* clip) {
    if (n->c.hidden) return;
    switch (n->c.type) {
        case WORLD_UI_RECT:
            if (n->c.filled) DrawRectangleRec(r, world_ui_colour(n->c.text_color, n->c.opacity));
            else DrawRectangleLinesEx(r, 1, world_ui_colour(n->c.text_color, n->c.opacity));
            break;
        case WORLD_UI_TEXT:
            if (n->c.text && n->c.text[0])
                osrs_font_draw_lines(&ui->fonts[osrs_font_from_cache_id(n->c.font_id)], n->c.text, r, world_ui_colour(n->c.text_color, n->c.opacity),
                                     n->c.text_shadowed ? OSRS_TEXT_SHADOWED : OSRS_TEXT_PLAIN, (OsrsTextAlign)n->c.x_text_alignment,
                                     (OsrsTextAlign)n->c.y_text_alignment, n->c.line_height);
            break;
        case WORLD_UI_GRAPHIC: world_ui_draw_graphic(ui, n, r); break;
        case WORLD_UI_LINE: {
            Vector2 a = {r.x, n->c.line_direction ? r.y + r.height : r.y}, b = {r.x + r.width, n->c.line_direction ? r.y : r.y + r.height};
            DrawLineEx(a, b, (float)(n->c.line_width ? n->c.line_width : 1), world_ui_colour(n->c.text_color, n->c.opacity));
            break;
        }
        default: break;
    }
    Rectangle inner = n->c.type == WORLD_UI_LAYER ? osrs_ui_rect_expand_to_scroll(r, &n->c) : r;
    for (int i = 0; i < t->count; i++) {
        const WorldUiNode* child = &t->nodes[i];
        if (child->c.parent_id != (int32_t)n->c.id) continue;
        Rectangle cr = osrs_ui_layout_component(&child->c, inner, 0);
        if (n->c.type == WORLD_UI_LAYER && gui_rect_has_area(r)) {
            Rectangle prev;
            int prev_active;
            gui_push_clip(ui->gui, clip, r, &prev, &prev_active);
            world_ui_draw_node(ui, t, child, cr, clip);
            gui_pop_clip(ui->gui, clip, prev, prev_active);
        } else {
            world_ui_draw_node(ui, t, child, cr, clip);
        }
    }
}

/* Draws the tree's roots into mount (a root at file 0 takes the mount rect, as the client's toplevel sub-interface). */
static inline void world_ui_draw(WorldUi* ui, const WorldUiTree* t, Rectangle mount) {
    GuiUiClipState clip = {0};
    for (int i = 0; i < t->count; i++) {
        const WorldUiNode* n = &t->nodes[i];
        if (n->c.parent_id != -1) continue;
        world_ui_draw_node(ui, t, n, osrs_ui_layout_component(&n->c, mount, osrs_ui_component_uses_mount_rect(&n->c)), &clip);
    }
}

#endif
