#ifndef OSRS_SCENE_BAKE_H
#define OSRS_SCENE_BAKE_H

#include "osrs_cache_item.h"
#include "osrs_cache_map.h"
#include "osrs_cache_model.h"
#include "osrs_cache_sprites.h"

typedef struct {
    int x0, y0, x1, y1;
} RegionRect;

typedef struct {
    OsrsCache* cache;
    CacheGroup loc_files;
    LocDef* locs;
    uint8_t* loc_decoded;
    int8_t* loc_shadow;
    Underlay* underlays;
    int underlay_count;
    Overlay* overlays;
    int overlay_count;
    TextureDef* textures;
    int texture_count;
    Model* models;
    uint8_t* model_decoded;
    int model_limit;
    int model_decoded_count;
} Defs;

static void defs_load_floors(Defs* d) {
    CacheGroup u = cache_read_group(d->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_UNDERLAY);
    CacheGroup o = cache_read_group(d->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OVERLAY);
    CacheGroup t = cache_read_group(d->cache, CACHE_INDEX_TEXTURES, 0);
    d->underlay_count = u.file_ids[u.file_count - 1] + 1;
    d->overlay_count = o.file_ids[o.file_count - 1] + 1;
    d->texture_count = t.file_ids[t.file_count - 1] + 1;
    d->underlays = calloc((size_t)d->underlay_count, sizeof(Underlay));
    d->overlays = calloc((size_t)d->overlay_count, sizeof(Overlay));
    d->textures = calloc((size_t)d->texture_count, sizeof(TextureDef));
    for (int i = 0; i < u.file_count; i++) d->underlays[u.file_ids[i]] = underlay_decode(&u.files[i]);
    for (int i = 0; i < o.file_count; i++) d->overlays[o.file_ids[i]] = overlay_decode(&o.files[i]);
    for (int i = 0; i < t.file_count; i++) d->textures[t.file_ids[i]] = texture_decode(&t.files[i]);
    cache_group_free(&u);
    cache_group_free(&o);
    cache_group_free(&t);
    d->model_limit = cache_index(d->cache, CACHE_INDEX_MODELS)->id_limit;
    d->models = calloc((size_t)d->model_limit, sizeof(Model));
    d->model_decoded = calloc((size_t)d->model_limit, 1);
}

static const Model* defs_model(Defs* d, int id) {
    assert(id < d->model_limit);
    if (!d->model_decoded[id]) {
        CacheFile f = cache_read_file(d->cache, CACHE_INDEX_MODELS, id, 0);
        assert(f.data);
        d->models[id] = model_decode(&f);
        d->model_decoded[id] = 1;
        d->model_decoded_count++;
        free(f.data);
    }
    return &d->models[id];
}

/* Frees every decoded model, so a long-lived Defs holds only what the current job pulled in. */
static void defs_release_models(Defs* d) {
    if (!d->model_decoded_count) return;
    for (int id = 0; id < d->model_limit; id++)
        if (d->model_decoded[id]) {
            model_free(&d->models[id]);
            d->model_decoded[id] = 0;
        }
    d->model_decoded_count = 0;
}

static inline void defs_free(Defs* d) {
    defs_release_models(d);
    free(d->models);
    free(d->model_decoded);
    free(d->underlays);
    free(d->overlays);
    free(d->textures);
    if (d->locs) {
        cache_group_free(&d->loc_files);
        free(d->locs);
        free(d->loc_decoded);
        free(d->loc_shadow);
    }
    *d = (Defs){0};
}

enum { LOC_SHADOW_UNKNOWN = -2, LOC_SHADOW_NO_MODEL = -1 };

static const LocDef* defs_loc(Defs* d, int id) {
    if (!d->locs) {
        d->loc_files = cache_read_group(d->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_LOC);
        int limit = d->loc_files.file_ids[d->loc_files.file_count - 1] + 1;
        d->locs = calloc((size_t)limit, sizeof(LocDef));
        d->loc_decoded = calloc((size_t)limit, 1);
        d->loc_shadow = malloc((size_t)limit * 4);
        memset(d->loc_shadow, LOC_SHADOW_UNKNOWN, (size_t)limit * 4);
    }
    if (!d->loc_decoded[id]) {
        const CacheFile* file = cache_group_file(&d->loc_files, id);
        assert(file);
        d->locs[id] = loc_decode(file);
        d->loc_decoded[id] = 1;
    }
    return &d->locs[id];
}
typedef struct {
    float* xyz;
    uint8_t* rgba;
    float* uv;
    int count, capacity;
} Soup;

static void soup_push(Soup* s, float x, float y, float z, int rgb, int alpha, float u, float v) {
    if (s->count == s->capacity) {
        s->capacity = s->capacity ? s->capacity * 2 : 1 << 16;
        s->xyz = realloc(s->xyz, sizeof(float) * 3 * (size_t)s->capacity);
        s->rgba = realloc(s->rgba, 4 * (size_t)s->capacity);
        s->uv = realloc(s->uv, sizeof(float) * 2 * (size_t)s->capacity);
    }
    int i = s->count++;
    s->xyz[i * 3] = x, s->xyz[i * 3 + 1] = y, s->xyz[i * 3 + 2] = z;
    s->rgba[i * 4] = (uint8_t)(rgb >> 16), s->rgba[i * 4 + 1] = (uint8_t)(rgb >> 8);
    s->rgba[i * 4 + 2] = (uint8_t)rgb, s->rgba[i * 4 + 3] = (uint8_t)alpha;
    s->uv[i * 2] = u, s->uv[i * 2 + 1] = v;
}

static int hsl_encode(int hue, int saturation, int lightness) {
    if (lightness > 179) saturation /= 2;
    if (lightness > 192) saturation /= 2;
    if (lightness > 217) saturation /= 2;
    if (lightness > 243) saturation /= 2;
    return saturation / 32 * 128 + hue / 4 * 1024 + lightness / 2;
}

static int tile_light_level(int light) { return light < 2 ? 2 : light > 126 ? 126 : light; }

static int tile_light_underlay(int hsl, int light) {
    if (hsl == -1) return MODEL_HIDDEN_COLOR;
    return (hsl & 0xFF80) + tile_light_level((hsl & 127) * light / 128);
}

static int tile_light_overlay(int hsl, int light) {
    if (hsl == -2) return MODEL_HIDDEN_COLOR;
    if (hsl == -1) return tile_light_level(light);
    return (hsl & 0xFF80) + tile_light_level((hsl & 127) * light / 128);
}

typedef struct {
    Defs* defs;
    const MapGrid* g;
    RegionRect r;
    int* light;
    uint8_t* shadow;
    int textured_tiles;
    uint32_t (*minimap)[MAP_REGION * MAP_REGION];
} Scene;

static int scene_corner(const MapGrid* g, int plane, int x, int y) { return map_corner(g, plane, x, y); }

static int scene_in_rect(const Scene* s, int x, int y, int margin) {
    int wx = s->g->base_x + x, wy = s->g->base_y + y;
    return wx >= s->r.x0 * MAP_REGION - margin && wy >= s->r.y0 * MAP_REGION - margin &&
        wx < (s->r.x1 + 1) * MAP_REGION + margin && wy < (s->r.y1 + 1) * MAP_REGION + margin;
}

static void scene_shadow(Scene* s, int plane, int x, int y, int value) {
    uint8_t* v = &s->shadow[scene_corner(s->g, plane, x, y)];
    if (value > *v) *v = (uint8_t)value;
}

static void scene_light(Scene* s) {
    const MapGrid* g = s->g;
    int distribution = (int)sqrt(5100.0) * 768 >> 8;
    for (int plane = 0; plane < MAP_PLANES; plane++)
        for (int y = 1; y < g->height; y++)
            for (int x = 1; x < g->width; x++) {
                const int* h = g->heights;
                int dx = h[scene_corner(g, plane, x + 1, y)] - h[scene_corner(g, plane, x - 1, y)];
                int dy = h[scene_corner(g, plane, x, y + 1)] - h[scene_corner(g, plane, x, y - 1)];
                int len = (int)sqrt((double)(dx * dx + dy * dy + 65536));
                int nx = dx * 256 / len, ny = 65536 / len, nz = dy * 256 / len;
                int light = (nz * -50 + nx * -50 + ny * -10) / distribution + 96;
                const uint8_t* sh = s->shadow;
                int shade = (sh[scene_corner(g, plane, x, y + 1)] >> 3) + (sh[scene_corner(g, plane, x - 1, y)] >> 2)
                    + (sh[scene_corner(g, plane, x, y - 1)] >> 2) + (sh[scene_corner(g, plane, x + 1, y)] >> 3)
                    + (sh[scene_corner(g, plane, x, y)] >> 1);
                s->light[scene_corner(g, plane, x, y)] = light - shade;
            }
}

static const int TILE_SHAPE_VERTICES[13][6] = {
    {1, 3, 5, 7}, {1, 3, 5, 7}, {1, 3, 5, 7}, {1, 3, 5, 7, 6}, {1, 3, 5, 7, 6}, {1, 3, 5, 7, 6},
    {1, 3, 5, 7, 6}, {1, 3, 5, 7, 2, 6}, {1, 3, 5, 7, 2, 8}, {1, 3, 5, 7, 2, 8}, {1, 3, 5, 7, 11, 12},
    {1, 3, 5, 7, 11, 12}, {1, 3, 5, 7, 13, 14},
};
static const int TILE_SHAPE_VERTEX_COUNT[13] = {4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6};
static const int TILE_SHAPE_FACES[13][24] = {
    {0, 1, 2, 3, 0, 0, 1, 3}, {1, 1, 2, 3, 1, 0, 1, 3}, {0, 1, 2, 3, 1, 0, 1, 3},
    {0, 0, 1, 2, 0, 0, 2, 4, 1, 0, 4, 3}, {0, 0, 1, 4, 0, 0, 4, 3, 1, 1, 2, 4},
    {0, 0, 4, 3, 1, 0, 1, 2, 1, 0, 2, 4}, {0, 1, 2, 4, 1, 0, 1, 4, 1, 0, 4, 3},
    {0, 4, 1, 2, 0, 4, 2, 5, 1, 0, 4, 5, 1, 0, 5, 3}, {0, 4, 1, 2, 0, 4, 2, 3, 0, 4, 3, 5, 1, 0, 4, 5},
    {0, 0, 4, 5, 1, 4, 1, 2, 1, 4, 2, 3, 1, 4, 3, 5},
    {0, 0, 1, 5, 0, 1, 4, 5, 0, 1, 2, 4, 1, 0, 5, 3, 1, 5, 4, 3, 1, 4, 2, 3},
    {1, 0, 1, 5, 1, 1, 4, 5, 1, 1, 2, 4, 0, 0, 5, 3, 0, 5, 4, 3, 0, 4, 2, 3},
    {1, 0, 5, 4, 1, 0, 1, 5, 0, 0, 4, 3, 0, 4, 5, 3, 0, 5, 2, 3, 0, 1, 2, 5},
};
static const int TILE_SHAPE_FACE_COUNT[13] = {2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 6};

typedef struct {
    int x, z, h, under, over;
} TileVertex;

static TileVertex tile_shape_vertex(int code, int rotation, const int h[4], const int u[4], const int o[4]) {
    if ((code & 1) == 0 && code <= 8) code = ((code - rotation - rotation - 1) & 7) + 1;
    if (code > 8 && code <= 12) code = ((code - 9 - rotation) & 3) + 9;
    if (code > 12 && code <= 16) code = ((code - 13 - rotation) & 3) + 13;
    static const int px[17] = {0, 0, 64, 128, 128, 128, 64, 0, 0, 64, 96, 64, 32, 32, 96, 96, 32};
    static const int pz[17] = {0, 0, 0, 0, 64, 128, 128, 128, 64, 32, 64, 96, 64, 32, 32, 96, 96};
    static const int ca[17] = {0, 0, 0, 1, 2, 2, 2, 3, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    static const int cb[17] = {0, 0, 1, 1, 1, 2, 3, 3, 0, 1, 2, 3, 0, 0, 1, 2, 3};
    int a = ca[code], b = cb[code];
    return (TileVertex){px[code], pz[code], (h[a] + h[b]) >> 1, (u[a] + u[b]) >> 1, (o[a] + o[b]) >> 1};
}

enum { ATLAS_COLUMNS = 16, ATLAS_CELL = 128 };

typedef struct {
    int width, height, white_cell;
} AtlasLayout;

static AtlasLayout atlas_layout(const Defs* d) {
    int cells = d->texture_count + 1;
    return (AtlasLayout){ATLAS_COLUMNS * ATLAS_CELL, (cells + ATLAS_COLUMNS - 1) / ATLAS_COLUMNS * ATLAS_CELL, d->texture_count};
}

static void atlas_uv(const AtlasLayout* a, int cell, float u, float v, float* out_u, float* out_v) {
    u = u < 0 ? 0 : u > 1 ? 1 : u;
    v = v < 0 ? 0 : v > 1 ? 1 : v;
    float cx = (float)(cell % ATLAS_COLUMNS * ATLAS_CELL), cy = (float)(cell / ATLAS_COLUMNS * ATLAS_CELL);
    *out_u = (cx + 0.5f + u * (ATLAS_CELL - 1)) / a->width;
    *out_v = (cy + 0.5f + v * (ATLAS_CELL - 1)) / a->height;
}

/* texture -1 paints the vertex colour over the atlas white cell, else the texture tile-mapped across the tile. */
static void scene_push_tile_vertex(Soup* out, const Scene* s, int x, int y, int dx, int dz, int height, int hsl, int texture) {
    float wx = (float)(s->g->base_x + x) + dx / 128.0f;
    float wy = (float)(s->g->base_y + y) + dz / 128.0f;
    AtlasLayout atlas = atlas_layout(s->defs);
    float u, v;
    int rgb;
    if (texture >= 0) {
        int grey = tile_light_level(hsl) * 2;
        rgb = grey << 16 | grey << 8 | grey;
        atlas_uv(&atlas, texture, dx / 128.0f, 1.0f - dz / 128.0f, &u, &v);
    } else {
        rgb = model_palette[hsl & 0xFFFF];
        atlas_uv(&atlas, atlas.white_cell, 0.5f, 0.5f, &u, &v);
    }
    soup_push(out, wx, -height / 128.0f, -wy, rgb, 255, u, v);
}

static void scene_paint_tile(Soup* out, const Scene* s, int x, int y, const int h[4], const int c[4], int texture) {
    static const int dx[4] = {0, 128, 128, 0}, dz[4] = {0, 0, 128, 128};
    static const int tris[2][3] = {{2, 3, 1}, {0, 1, 3}};
    for (int t = 0; t < 2; t++) {
        if (c[tris[t][0]] == MODEL_HIDDEN_COLOR) continue;
        for (int k = 0; k < 3; k++) {
            int v = tris[t][k];
            scene_push_tile_vertex(out, s, x, y, dx[v], dz[v], h[v], c[v], texture);
        }
    }
}

static void scene_shape_tile(Soup* out, const Scene* s, int x, int y, int shape, int rotation, const int h[4], const int u[4],
                             const int o[4], int texture) {
    TileVertex v[6];
    for (int i = 0; i < TILE_SHAPE_VERTEX_COUNT[shape]; i++) v[i] = tile_shape_vertex(TILE_SHAPE_VERTICES[shape][i], rotation, h, u, o);
    for (int f = 0; f < TILE_SHAPE_FACE_COUNT[shape]; f++) {
        const int* face = &TILE_SHAPE_FACES[shape][f * 4];
        int idx[3];
        for (int k = 0; k < 3; k++) idx[k] = face[k + 1] < 4 ? (face[k + 1] - rotation) & 3 : face[k + 1];
        int overlay = face[0];
        if ((overlay ? v[idx[0]].over : v[idx[0]].under) == MODEL_HIDDEN_COLOR) continue;
        long cross = (long)(v[idx[1]].x - v[idx[0]].x) * (v[idx[2]].z - v[idx[0]].z)
            - (long)(v[idx[1]].z - v[idx[0]].z) * (v[idx[2]].x - v[idx[0]].x);
        if (cross < 0) {
            int t = idx[1];
            idx[1] = idx[2], idx[2] = t;
        }
        for (int k = 0; k < 3; k++) {
            TileVertex* p = &v[idx[k]];
            scene_push_tile_vertex(out, s, x, y, p->x, p->z, p->h, overlay ? p->over : p->under, overlay ? texture : -1);
        }
    }
}

static int* scene_underlay_hsl(const Scene* s, int plane) {
    const MapGrid* g = s->g;
    const Defs* d = s->defs;
    size_t n = (size_t)(g->width + 1) * (g->height + 1);
    long* sums[5];
    for (int k = 0; k < 5; k++) sums[k] = calloc(n, sizeof(long));
    for (int y = 0; y < g->height; y++)
        for (int x = 0; x < g->width; x++) {
            int u = g->underlays[map_tile(g, plane, x, y)];
            long add[5] = {0};
            if (u > 0) {
                const Underlay* def = &d->underlays[u - 1];
                add[0] = def->hue, add[1] = def->saturation, add[2] = def->lightness, add[3] = def->hue_multiplier, add[4] = 1;
            }
            size_t i = (size_t)(y + 1) * (g->width + 1) + (x + 1);
            for (int k = 0; k < 5; k++)
                sums[k][i] = add[k] + sums[k][i - 1] + sums[k][i - (g->width + 1)] - sums[k][i - (g->width + 1) - 1];
        }
    int* out = malloc(sizeof(int) * (size_t)g->width * g->height);
    for (int y = 0; y < g->height; y++)
        for (int x = 0; x < g->width; x++) {
            int x0 = x - 4 < 0 ? 0 : x - 4, x1 = x + 5 >= g->width ? g->width - 1 : x + 5;
            int y0 = y - 4 < 0 ? 0 : y - 4, y1 = y + 5 >= g->height ? g->height - 1 : y + 5;
            long w[5];
            for (int k = 0; k < 5; k++) {
                long* S = sums[k];
                int W = g->width + 1;
                w[k] = S[(size_t)(y1 + 1) * W + x1 + 1] - S[(size_t)y0 * W + x1 + 1] - S[(size_t)(y1 + 1) * W + x0] + S[(size_t)y0 * W + x0];
            }
            out[y * g->width + x] = g->underlays[map_tile(g, plane, x, y)] > 0
                ? hsl_encode((int)(w[0] * 256 / w[3]), (int)(w[1] / w[4]), (int)(w[2] / w[4])) : -1;
        }
    for (int k = 0; k < 5; k++) free(sums[k]);
    return out;
}

static int overlay_hsl(const Defs* d, const Overlay* o) {
    return o->texture >= 0 ? d->textures[o->texture].average_hsl
        : o->rgb == 0xFF00FF ? -2 : hsl_encode(o->hue, o->saturation, o->lightness);
}

typedef enum { SCENE_TILES_ALL, SCENE_TILES_LINKED, SCENE_TILES_UNLINKED } SceneTiles;

static void scene_terrain_plane(Soup* out, Scene* s, int plane, SceneTiles tiles) {
    const MapGrid* g = s->g;
    Defs* d = s->defs;
    int* underlay = scene_underlay_hsl(s, plane);
    for (int y = 1; y < g->height - 1; y++)
        for (int x = 1; x < g->width - 1; x++) {
            if (!scene_in_rect(s, x, y, 0)) continue;
            int linked = g->settings[map_tile(g, 1, x, y)] & 2;
            if ((tiles == SCENE_TILES_LINKED && !linked) || (tiles == SCENE_TILES_UNLINKED && linked)) continue;
            int t = map_tile(g, plane, x, y);
            int under = g->underlays[t], over = g->overlays[t];
            if (!under && !over) continue;
            int h[4] = {
                g->heights[map_corner(g, plane, x, y)], g->heights[map_corner(g, plane, x + 1, y)],
                g->heights[map_corner(g, plane, x + 1, y + 1)], g->heights[map_corner(g, plane, x, y + 1)],
            };
            int l[4] = {
                s->light[map_corner(g, plane, x, y)], s->light[map_corner(g, plane, x + 1, y)],
                s->light[map_corner(g, plane, x + 1, y + 1)], s->light[map_corner(g, plane, x, y + 1)],
            };
            int underlay_hsl = underlay[y * g->width + x];
            int uc[4];
            for (int k = 0; k < 4; k++) uc[k] = tile_light_underlay(underlay_hsl, l[k]);
            if (!over) {
                if (s->minimap) {
                    int lvl = linked && plane > 0 ? plane - 1 : plane;
                    int lx = s->g->base_x + x - s->r.x0 * MAP_REGION, ly = s->g->base_y + y - s->r.y0 * MAP_REGION;
                    if (uc[0] != MODEL_HIDDEN_COLOR) s->minimap[lvl][ly * MAP_REGION + lx] = (uint32_t)model_palette[uc[0] & 0xFFFF];
                }
                scene_paint_tile(out, s, x, y, h, uc, -1);
                continue;
            }
            const Overlay* o = &d->overlays[over - 1];
            int texture = s->textured_tiles && o->texture >= 0 && o->texture < d->texture_count && d->textures[o->texture].present ? o->texture : -1;
            int oc[4];
            for (int k = 0; k < 4; k++) oc[k] = tile_light_overlay(texture >= 0 ? -1 : overlay_hsl(d, o), l[k]);
            if (s->minimap) {
                int lvl = linked && plane > 0 ? plane - 1 : plane;
                int lx = s->g->base_x + x - s->r.x0 * MAP_REGION, ly = s->g->base_y + y - s->r.y0 * MAP_REGION;
                int oh = overlay_hsl(d, o);
                int mc = oh != -2 ? tile_light_overlay(oh, l[0]) : uc[0];
                if (mc != MODEL_HIDDEN_COLOR) s->minimap[lvl][ly * MAP_REGION + lx] = (uint32_t)model_palette[mc & 0xFFFF];
            }
            int shape = g->shapes[t] + 1;
            if (shape == 1) scene_paint_tile(out, s, x, y, h, oc, texture);
            else scene_shape_tile(out, s, x, y, shape, g->rotations[t], h, uc, oc, texture);
        }
    free(underlay);
}

typedef struct {
    void (*apply)(Model* m, const void* ctx);
    const void* ctx;
} SceneLocAnim;

static int loc_model(Defs* d, const LocDef* def, int type, int rotation, const SceneLocAnim* anim, Model* out) {
    int ids[16], count = 0;
    int typed = def->model_count && def->model_types[0] != -1;
    if (typed) {
        for (int i = 0; i < def->model_count && !count; i++)
            if (def->model_types[i] == type) ids[count++] = def->model_ids[i];
    } else if (type == 10) {
        for (int i = 0; i < def->model_count; i++) ids[count++] = def->model_ids[i];
    }
    if (!count) return 0;
    int mirror = def->mirrored ^ (rotation > 3);
    Model parts[16];
    for (int i = 0; i < count; i++) {
        parts[i] = model_copy(defs_model(d, ids[i]));
        if (mirror) model_mirror(&parts[i]);
    }
    if (count == 1) {
        *out = parts[0];
    } else {
        *out = model_merge(parts, count);
        for (int i = 0; i < count; i++) model_free(&parts[i]);
    }
    if (type == 4 && rotation > 3) {
        model_rotate_y(out, 256);
        model_translate(out, 45, 0, -45);
    }
    if (anim) anim->apply(out, anim->ctx);
    model_rotate_quarter(out, rotation & 3);
    for (int i = 0; i < def->recolor_count; i++) model_recolor(out, def->recolor_from[i], def->recolor_to[i]);
    for (int i = 0; i < def->retexture_count; i++) model_retexture(out, def->retexture_from[i], def->retexture_to[i]);
    if (def->scale_x != 128 || def->scale_height != 128 || def->scale_y != 128)
        model_resize(out, def->scale_x, def->scale_height, def->scale_y);
    if (def->offset_x || def->offset_height || def->offset_y) model_translate(out, def->offset_x, def->offset_height, def->offset_y);
    return 1;
}

typedef struct {
    const MapGrid* g;
    int plane;
} Ground;

static int ground_height(const void* ctx, int x, int z) {
    const Ground* gr = ctx;
    assert(x >= 0 && z >= 0 && x <= gr->g->width && z <= gr->g->height);
    return gr->g->heights[map_corner(gr->g, gr->plane, x, z)];
}

static int model_xz_radius(const Model* m) {
    int r = 0;
    for (int v = 0; v < m->vertex_count; v++)
        if (m->x[v] * m->x[v] + m->z[v] * m->z[v] > r) r = m->x[v] * m->x[v] + m->z[v] * m->z[v];
    return (int)(sqrt((double)r) + 0.99);
}

static void face_uvs(const Model* m, int f, float u[3], float v[3]) {
    int t = m->tex_coords[f];
    int planar = t >= 0 && t < m->tex_count && m->tex_types[t] == 0;
    int p = planar ? m->tex_p[t] : m->a[f], q = planar ? m->tex_m[t] : m->b[f], r = planar ? m->tex_n[t] : m->c[f];
    double ox = m->x[p], oy = m->y[p], oz = m->z[p];
    double ax = m->x[q] - ox, ay = m->y[q] - oy, az = m->z[q] - oz;
    double bx = m->x[r] - ox, by = m->y[r] - oy, bz = m->z[r] - oz;
    double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    double ux = by * nz - bz * ny, uy = bz * nx - bx * nz, uz = bx * ny - by * nx;
    double vx = ay * nz - az * ny, vy = az * nx - ax * nz, vz = ax * ny - ay * nx;
    double du = ux * ax + uy * ay + uz * az, dv = vx * bx + vy * by + vz * bz;
    int corners[3] = {m->a[f], m->b[f], m->c[f]};
    for (int k = 0; k < 3; k++) {
        double px = m->x[corners[k]] - ox, py = m->y[corners[k]] - oy, pz = m->z[corners[k]] - oz;
        u[k] = du ? (float)((ux * px + uy * py + uz * pz) / du) : (float)(k == 1);
        v[k] = dv ? (float)((vx * px + vy * py + vz * pz) / dv) : (float)(k == 2);
    }
}

static void emit_model(Soup* out, const Defs* d, const Model* m, const ModelShade* shade, float px, float py, float pz) {
    AtlasLayout atlas = atlas_layout(d);
    int min_priority = 127;
    for (int f = 0; f < m->face_count; f++) min_priority = m->priorities[f] < min_priority ? m->priorities[f] : min_priority;
    for (int f = 0; f < m->face_count; f++) {
        if (shade->c3[f] == -2) continue;
        int textured = m->textures[f] >= 0 && m->textures[f] < d->texture_count;
        int corner[3] = {m->a[f], m->b[f], m->c[f]};
        int light[3] = {shade->c1[f], shade->c3[f] == -1 ? shade->c1[f] : shade->c2[f], shade->c3[f] == -1 ? shade->c1[f] : shade->c3[f]};
        float fu[3] = {0}, fv[3] = {0};
        if (textured) face_uvs(m, f, fu, fv);
        float bias[3] = {0};
        int delta = m->priorities[f] - min_priority;
        if (delta > 0) {
            float e1[3] = {(float)(m->x[corner[1]] - m->x[corner[0]]), (float)(m->y[corner[1]] - m->y[corner[0]]), (float)(m->z[corner[1]] - m->z[corner[0]])};
            float e2[3] = {(float)(m->x[corner[2]] - m->x[corner[0]]), (float)(m->y[corner[2]] - m->y[corner[0]]), (float)(m->z[corner[2]] - m->z[corner[0]])};
            float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (len > 0.001f)
                for (int k = 0; k < 3; k++) bias[k] = n[k] * delta * 0.15f / len;
        }
        int alpha = 255 - (uint8_t)m->alphas[f];
        for (int k = 0; k < 3; k++) {
            int v = corner[k];
            float u = 0, w = 0;
            int rgb;
            if (textured) {
                int grey = tile_light_level(light[k]) * 2;
                rgb = grey << 16 | grey << 8 | grey;
                atlas_uv(&atlas, m->textures[f], fu[k], fv[k], &u, &w);
            } else {
                rgb = model_palette[light[k] & 0xFFFF];
                atlas_uv(&atlas, atlas.white_cell, 0.5f, 0.5f, &u, &w);
            }
            float x = px + m->x[v] - bias[0], y = py + m->y[v] - bias[1], z = pz + m->z[v] - bias[2];
            soup_push(out, x / 128.0f, -y / 128.0f, -z / 128.0f, rgb, alpha, u, w);
        }
    }
}

typedef struct {
    Model model;
    int type, rotation;
    int x, y, height;
} PlacedModel;

static void loc_footprint(const LocDef* def, int rotation, int* sx, int* sy) {
    int swap = rotation == 1 || rotation == 3;
    *sx = swap ? def->size_y : def->size_x;
    *sy = swap ? def->size_x : def->size_y;
}

static int place_loc(Scene* s, const MapLoc* loc, const LocDef* def, int type, int rotation, const SceneLocAnim* anim, PlacedModel* out) {
    const MapGrid* g = s->g;
    const LocDef* base = defs_loc(s->defs, loc->id);
    int sx, sy;
    loc_footprint(base, loc->rotation, &sx, &sy);
    int x0 = loc->x + (sx >> 1), x1 = loc->x + ((sx + 1) >> 1);
    int y0 = loc->y + (sy >> 1), y1 = loc->y + ((sy + 1) >> 1);
    if (loc->x + sx > g->width) x0 = loc->x, x1 = loc->x + 1;
    if (loc->y + sy > g->height) y0 = loc->y, y1 = loc->y + 1;
    const int* h = g->heights;
    int p = loc->plane;
    int height = (h[map_corner(g, p, x1, y0)] + h[map_corner(g, p, x0, y0)] + h[map_corner(g, p, x0, y1)] + h[map_corner(g, p, x1, y1)]) >> 2;
    if (!loc_model(s->defs, def, type, rotation, anim, &out->model)) return 0;
    out->type = type, out->rotation = rotation, out->height = height;
    out->x = (loc->x << 7) + (sx << 6);
    out->y = (loc->y << 7) + (sy << 6);
    return 1;
}

static const LocDef* loc_visual(Defs* d, const LocDef* def) {
    if (def->transform != -1) return defs_loc(d, def->transform);
    return def->model_count ? def : NULL;
}

static void scene_shadows(Scene* s) {
    const MapGrid* g = s->g;
    static const int wall[4][2][2] = {{{0, 0}, {0, 1}}, {{0, 1}, {1, 1}}, {{1, 0}, {1, 1}}, {{0, 0}, {1, 0}}};
    static const int corner[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    for (int i = 0; i < g->loc_count; i++) {
        const MapLoc* loc = &g->locs[i];
        if (!scene_in_rect(s, loc->x, loc->y, 2)) continue;
        const LocDef* def = defs_loc(s->defs, loc->id);
        if (!def->clipped) continue;
        int r = loc->rotation;
        if (loc->type == 0)
            for (int k = 0; k < 2; k++) scene_shadow(s, loc->plane, loc->x + wall[r][k][0], loc->y + wall[r][k][1], 50);
        if (loc->type == 1 || loc->type == 3) scene_shadow(s, loc->plane, loc->x + corner[r][0], loc->y + corner[r][1], 50);
        if (loc->type != 10 && loc->type != 11) continue;
        int value = 15;
        if (!def->animated) {
            int8_t* memo = &s->defs->loc_shadow[loc->id * 4 + r];
            if (*memo == LOC_SHADOW_UNKNOWN) {
                PlacedModel pm;
                *memo = LOC_SHADOW_NO_MODEL;
                if (place_loc(s, loc, def, 10, r, NULL, &pm)) {
                    int radius = model_xz_radius(&pm.model) / 4;
                    *memo = (int8_t)(radius > 30 ? 30 : radius);
                    model_free(&pm.model);
                }
            }
            if (*memo == LOC_SHADOW_NO_MODEL) continue;
            value = *memo;
        }
        int sx, sy;
        loc_footprint(def, r, &sx, &sy);
        for (int cx = 0; cx <= sx; cx++)
            for (int cy = 0; cy <= sy; cy++) scene_shadow(s, loc->plane, loc->x + cx, loc->y + cy, value);
    }
}

static int id_in_set(const int* ids, int count, int id) {
    for (int i = 0; i < count; i++)
        if (ids[i] == id) return 1;
    return 0;
}

/* Emits one placement (both halves of a type 2/8 wall) into out, posed by anim when given. */
static void scene_emit_loc(Scene* s, Soup* out, const MapLoc* loc, const LocDef* def, int boundary, const SceneLocAnim* anim) {
    const MapGrid* g = s->g;
    static const int deco_x[4] = {1, 0, -1, 0}, deco_y[4] = {0, -1, 0, 1};
    static const int diag_x[4] = {1, -1, -1, 1}, diag_y[4] = {-1, -1, 1, 1};
    int type = loc->type, r = loc->rotation;
    int requests[2][2] = {{type, r}, {-1, 0}};
    int ox = 0, oy = 0, yaw = 0;
    if (type == 11) requests[0][0] = 10, yaw = 256;
    if (type == 2) requests[0][1] = r + 4, requests[1][0] = 2, requests[1][1] = (r + 1) & 3;
    if (type >= 4 && type <= 8) requests[0][0] = 4;
    if (type == 5) {
        int off = boundary >= 0 ? boundary : 16;
        ox = deco_x[r] * off, oy = deco_y[r] * off;
    }
    if (type == 6 || type == 8) {
        int off = boundary >= 0 ? boundary / 2 : 8;
        requests[0][1] = r + 4;
        ox = diag_x[r] * off, oy = diag_y[r] * off;
        if (type == 8) requests[1][0] = 4, requests[1][1] = ((r + 2) & 3) + 4;
    }
    if (type == 7) requests[0][1] = ((r + 2) & 3) + 4;
    int tile_center = type <= 9 || type >= 12;
    for (int q = 0; q < 2 && requests[q][0] >= 0; q++) {
        PlacedModel pm;
        if (!place_loc(s, loc, def, requests[q][0], requests[q][1], anim, &pm)) continue;
        if (yaw) model_rotate_y(&pm.model, yaw);
        ModelShade shade = model_light(&pm.model, def->ambient + 64, def->contrast + 768, -50, -10, -50);
        if (def->contoured_ground >= 0) {
            Ground ground = {g, loc->plane};
            model_contour(&pm.model, ground_height, &ground, pm.x, pm.height, pm.y, def->contoured_ground);
        }
        float px = (float)(tile_center ? (loc->x << 7) + 64 : pm.x) + ox + g->base_x * 128.0f;
        float pz = (float)(tile_center ? (loc->y << 7) + 64 : pm.y) + oy + g->base_y * 128.0f;
        emit_model(out, s->defs, &pm.model, &shade, px, (float)pm.height, pz);
        model_shade_free(&shade);
        model_free(&pm.model);
    }
}

/* Sees every placement first with its base def; returns 1 when it took the placement (its look can change at runtime). */
typedef struct {
    int (*dynamic)(void* ctx, Scene* s, int loc_index, const LocDef* base, int level, int boundary);
    void* ctx;
} SceneLocSink;

/* Render level of a placement: bridge-linked tiles (plane 1 settings bit 2) move down one plane. */
static int scene_loc_level(const MapGrid* g, const MapLoc* loc) {
    int level = loc->plane - ((g->settings[map_tile(g, 1, loc->x, loc->y)] & 2) ? 1 : 0);
    return level < 0 ? 0 : level;
}

/* Emits every placement inside the scene rect into out[level]; levels with a NULL soup are skipped. */
static void scene_objects(Scene* s, Soup* const out[MAP_PLANES], const int* exclude_ids, int exclude_count, const SceneLocSink* sink) {
    const MapGrid* g = s->g;
    int* wall_offset = malloc(sizeof(int) * (size_t)MAP_PLANES * g->width * g->height);
    for (size_t i = 0; i < (size_t)MAP_PLANES * g->width * g->height; i++) wall_offset[i] = -1;
    for (int i = 0; i < g->loc_count; i++) {
        const MapLoc* loc = &g->locs[i];
        if (loc->type <= 3 && scene_in_rect(s, loc->x, loc->y, 2))
            wall_offset[map_tile(g, loc->plane, loc->x, loc->y)] = defs_loc(s->defs, loc->id)->decor_offset;
    }
    for (int i = 0; i < g->loc_count; i++) {
        const MapLoc* loc = &g->locs[i];
        if (!scene_in_rect(s, loc->x, loc->y, 0)) continue;
        if (id_in_set(exclude_ids, exclude_count, loc->id)) continue;
        int level = scene_loc_level(g, loc);
        if (!out[level]) continue;
        const LocDef* base = defs_loc(s->defs, loc->id);
        int boundary = wall_offset[map_tile(g, loc->plane, loc->x, loc->y)];
        if (sink && sink->dynamic(sink->ctx, s, i, base, level, boundary)) continue;
        const LocDef* def = loc_visual(s->defs, base);
        if (def) scene_emit_loc(s, out[level], loc, def, boundary, NULL);
    }
    free(wall_offset);
}

static void texture_pixels(OsrsCache* cache, const TextureDef* t, uint32_t* out) {
    CacheFile f = cache_read_file(cache, CACHE_INDEX_SPRITES, t->sprite, 0);
    assert(f.data);
    SpriteGroup g = sprite_group_decode(f.data, f.size, PALETTE_BRIGHTNESS_PERMILLE / 1000.0, SPRITE_ALPHA_INDEX);
    SpriteFrame* frame = &g.frames[0];
    int width = frame->width;
    assert(width == frame->height && (width == 64 || width == ATLAS_CELL));
    for (int y = 0; y < ATLAS_CELL; y++)
        for (int x = 0; x < ATLAS_CELL; x++) {
            int sx = width == ATLAS_CELL ? x : x >> 1, sy = width == ATLAS_CELL ? y : y >> 1;
            out[y * ATLAS_CELL + x] = frame->pixels[sy * width + sx];
        }
    sprite_group_free(&g);
    free(f.data);
}

/* Texture atlas, RGBA8 little-endian u32 per pixel, atlas_layout(d) sized. Caller frees. */
static uint32_t* atlas_build(Defs* d) {
    AtlasLayout a = atlas_layout(d);
    uint32_t* pixels = calloc((size_t)a.width * a.height, sizeof(uint32_t));
    uint32_t* cell = malloc(sizeof(uint32_t) * ATLAS_CELL * ATLAS_CELL);
    for (int t = 0; t <= d->texture_count; t++) {
        if (t == a.white_cell) {
            for (int i = 0; i < ATLAS_CELL * ATLAS_CELL; i++) cell[i] = 0xFFFFFFFFu;
        } else {
            if (!d->textures[t].present) continue;
            texture_pixels(d->cache, &d->textures[t], cell);
        }
        int cx = t % ATLAS_COLUMNS * ATLAS_CELL, cy = t / ATLAS_COLUMNS * ATLAS_CELL;
        for (int y = 0; y < ATLAS_CELL; y++) memcpy(&pixels[(size_t)(cy + y) * a.width + cx], &cell[y * ATLAS_CELL], ATLAS_CELL * 4);
    }
    free(cell);
    return pixels;
}

enum { BP_HEAD = 0, BP_JAW, BP_TORSO, BP_ARMS, BP_HANDS, BP_LEGS, BP_FEET, BODY_PART_COUNT };

static const int DEFAULT_MALE_KITS[BODY_PART_COUNT] = {0, 10, 18, 26, 34, 36, 42};

enum {
    WEARPOS_HAT = 0, WEARPOS_BACK = 1, WEARPOS_FRONT = 2, WEARPOS_RIGHT_HAND = 3, WEARPOS_TORSO = 4,
    WEARPOS_LEFT_HAND = 5, WEARPOS_ARMS = 6, WEARPOS_LEGS = 7, WEARPOS_HEAD = 8, WEARPOS_HANDS = 9,
    WEARPOS_FEET = 10, WEARPOS_JAW = 11,
};

/* Body parts (1 << BP_*) a worn item hides, from its cache wearpos fields. */
static uint32_t item_wearpos_hide_mask(const ItemDef* item) {
    uint32_t mask = 0;
    int wearpos[3] = {item->wearpos1, item->wearpos2, item->wearpos3};
    for (int i = 0; i < 3; i++) {
        if (wearpos[i] == WEARPOS_TORSO) mask |= 1u << BP_TORSO;
        else if (wearpos[i] == WEARPOS_ARMS) mask |= 1u << BP_ARMS;
        else if (wearpos[i] == WEARPOS_LEGS) mask |= 1u << BP_LEGS;
        else if (wearpos[i] == WEARPOS_HEAD) mask |= 1u << BP_HEAD;
        else if (wearpos[i] == WEARPOS_HANDS) mask |= 1u << BP_HANDS;
        else if (wearpos[i] == WEARPOS_FEET) mask |= 1u << BP_FEET;
        else if (wearpos[i] == WEARPOS_JAW) mask |= 1u << BP_JAW;
    }
    return mask;
}

static Model build_merged(Defs* d, const int* ids, int count) {
    Model parts[32] = {0};
    for (int i = 0; i < count; i++) parts[i] = model_copy(defs_model(d, ids[i]));
    if (count == 1) return parts[0];
    Model m = model_merge(parts, count);
    for (int i = 0; i < count; i++) model_free(&parts[i]);
    return m;
}

#endif
