#ifndef WORLD_RENDER_H
#define WORLD_RENDER_H

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#ifdef __APPLE__
#ifndef GL_SILENCE_DEPRECATION
#define GL_SILENCE_DEPRECATION
#endif
#include <OpenGL/gl3.h>
#else
#include <GL/gl.h>
#endif

#include "ocean/osrs/osrs_projectile.h"
#include "world_render_api.h"
#include "world_static.h"

enum {
    WORLD_GL_SHORT = 0x1402,
    WORLD_GL_UNSIGNED_SHORT = 0x1403,
    WORLD_GL_UNSIGNED_BYTE = 0x1401,
    WORLD_TEX_ANIM_MAX = 64,
    WORLD_STREAM_SLOTS = 25,
    WORLD_STREAM_JOBS = 64,
    WORLD_STREAM_MAX_WORKERS = 16,
    WORLD_DRAW_RADIUS_MIN = 25,
    WORLD_DRAW_RADIUS_MAX = 90,
    WORLD_PREFETCH = 8,
    WORLD_EVICT_HYSTERESIS = 16,
    WORLD_ENTITY_VISUALS = 1024,
    WORLD_ENTITY_VISUAL_HT = WORLD_ENTITY_VISUALS * 2,
    WORLD_ALPHA_DRAWS = 1 << 15,
    WORLD_LOC_ROWS = 16384,
    WORLD_PLACEMENTS = 8192,
    WORLD_MULTI_PLACEMENTS = 4096,
    WORLD_MULTI_PLACEMENT_HT = WORLD_MULTI_PLACEMENTS * 2,
    WORLD_NPC_MULTI_CACHE = 4096,
    WORLD_NPC_MULTI_HT = WORLD_NPC_MULTI_CACHE * 2,
    WORLD_MULTI_VARIANTS = 258,
    WORLD_CLIENT_TICKS_PER_GAME_TICK = 30,
    WORLD_FLIGHTS = 1024,
};

_Static_assert((WORLD_ENTITY_VISUAL_HT & (WORLD_ENTITY_VISUAL_HT - 1)) == 0, "visual hash table size must be power of 2");
_Static_assert(WORLD_ENTITY_VISUALS <= INT16_MAX, "visual index fits int16_t");
_Static_assert((WORLD_MULTI_PLACEMENT_HT & (WORLD_MULTI_PLACEMENT_HT - 1)) == 0, "multi placement hash table size must be power of 2");
_Static_assert(WORLD_MULTI_PLACEMENTS <= INT16_MAX, "multi placement index fits int16_t");
_Static_assert((WORLD_NPC_MULTI_HT & (WORLD_NPC_MULTI_HT - 1)) == 0, "npc multi hash table size must be power of 2");
_Static_assert(WORLD_NPC_MULTI_CACHE <= INT16_MAX, "npc multi index fits int16_t");
_Static_assert(sizeof(WorldViewLoc) == 16, "WorldViewLoc has no padding, memcmp and FNV-1a compare it");

static inline uint32_t world_fnv1a(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

static inline uint32_t world_hash_u32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

typedef struct {
    unsigned int vao, vbo;
    uint32_t count;
} WorldGpuMesh;

static WorldGpuMesh world_gpu_upload(const WorldVertex* v, uint32_t count) {
    WorldGpuMesh m = {.count = count};
    if (!count) return m;
    m.vao = rlLoadVertexArray();
    rlEnableVertexArray(m.vao);
    m.vbo = rlLoadVertexBuffer(v, (int)(count * sizeof(WorldVertex)), false);
    rlSetVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_POSITION, 3, WORLD_GL_SHORT, false, sizeof(WorldVertex), 0);
    rlEnableVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_POSITION);
    rlSetVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_COLOR, 4, WORLD_GL_UNSIGNED_BYTE, true, sizeof(WorldVertex), 8);
    rlEnableVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_COLOR);
    rlSetVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_TEXCOORD, 2, WORLD_GL_UNSIGNED_SHORT, true, sizeof(WorldVertex), 12);
    rlEnableVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_TEXCOORD);
    rlDisableVertexArray();
    return m;
}

static void world_gpu_free(WorldGpuMesh* m) {
    if (m->vao) rlUnloadVertexArray(m->vao);
    if (m->vbo) rlUnloadVertexBuffer(m->vbo);
    *m = (WorldGpuMesh){0};
}

static const char* WORLD_VS =
    "#version 330\n"
    "in vec3 vertexPosition; in vec2 vertexTexCoord; in vec4 vertexColor;\n"
    "uniform mat4 mvp; uniform mat4 modelMat; out vec2 uv; out vec4 col; out vec3 wpos;\n"
    "void main() { uv = vertexTexCoord; col = vertexColor; wpos = (modelMat * vec4(vertexPosition, 1.0)).xyz; gl_Position = mvp * vec4(vertexPosition, 1.0); }\n";

static const char* WORLD_FS =
    "#version 330\n"
    "in vec2 uv; in vec4 col; in vec3 wpos; uniform sampler2D texture0;\n"
    "uniform vec3 fogFocus; uniform vec3 fogColor; uniform vec2 fogRange; out vec4 o;\n"
    "void main() { vec4 c = texture(texture0, uv) * col; if (c.a < 0.02) discard;\n"
    "  float d = length(wpos.xz - fogFocus.xz);\n"
    "  float f = clamp((d - fogRange.x) / max(fogRange.y - fogRange.x, 0.001), 0.0, 1.0);\n"
    "  o = vec4(mix(c.rgb, fogColor, f * f), c.a); }\n";

typedef struct {
    const WorldGpuMesh* mesh;
    Matrix model;
    WorldRange range;
    float view_z;
} WorldAlphaDraw;

/* Alpha faces queue during the opaque pass and draw at world_gl_end back-to-front without depth writes, so a transparent face
   never hides what is behind it. */
typedef struct {
    Shader shader;
    int mvp_loc, model_loc, fog_focus_loc, fog_color_loc, fog_range_loc;
    Texture2D atlas;
    WorldTexAnim tex_anims[WORLD_TEX_ANIM_MAX];
    int tex_anim_n;
    uint32_t* tex_base;
    uint32_t* tex_scratch;
    uint64_t last_tex_tick;
    int has_tex_tick;
    Matrix view;
    WorldAlphaDraw* alpha;
    int alpha_count;
} WorldGl;

static WorldGl world_gl_init(WorldEntitySource* src) {
    WorldGl gl = {.shader = LoadShaderFromMemory(WORLD_VS, WORLD_FS), .alpha = malloc(sizeof(WorldAlphaDraw) * WORLD_ALPHA_DRAWS)};
    assert(gl.shader.id);
    gl.mvp_loc = GetShaderLocation(gl.shader, "mvp");
    gl.model_loc = GetShaderLocation(gl.shader, "modelMat");
    gl.fog_focus_loc = GetShaderLocation(gl.shader, "fogFocus");
    gl.fog_color_loc = GetShaderLocation(gl.shader, "fogColor");
    gl.fog_range_loc = GetShaderLocation(gl.shader, "fogRange");
    int w, h;
    uint32_t* pixels = world_entity_source_atlas(src, &w, &h);
    Image img = {.data = pixels, .width = w, .height = h, .mipmaps = 1, .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
    gl.atlas = LoadTextureFromImage(img);
    SetTextureFilter(gl.atlas, TEXTURE_FILTER_POINT);
    gl.tex_anim_n = world_entity_source_tex_anims(src, gl.tex_anims, WORLD_TEX_ANIM_MAX);
    if (gl.tex_anim_n > 0) {
        size_t cell_px = (size_t)WORLD_ATLAS_CELL * WORLD_ATLAS_CELL;
        gl.tex_base = malloc(sizeof(uint32_t) * cell_px * (size_t)gl.tex_anim_n);
        gl.tex_scratch = malloc(sizeof(uint32_t) * cell_px);
        for (int i = 0; i < gl.tex_anim_n; i++) {
            int cell = gl.tex_anims[i].cell;
            int cx = (cell % WORLD_ATLAS_COLUMNS) * WORLD_ATLAS_CELL;
            int cy = (cell / WORLD_ATLAS_COLUMNS) * WORLD_ATLAS_CELL;
            uint32_t* dst = gl.tex_base + (size_t)i * cell_px;
            for (int y = 0; y < WORLD_ATLAS_CELL; y++)
                memcpy(dst + (size_t)y * WORLD_ATLAS_CELL, pixels + (size_t)(cy + y) * (size_t)w + cx, sizeof(uint32_t) * WORLD_ATLAS_CELL);
        }
    }
    free(pixels);
    return gl;
}

static void world_gl_free(WorldGl* gl) {
    if (gl->atlas.id) UnloadTexture(gl->atlas);
    if (gl->shader.id) UnloadShader(gl->shader);
    free(gl->alpha);
    free(gl->tex_base);
    free(gl->tex_scratch);
    *gl = (WorldGl){0};
}

/* Scrolls every animated OSRS texture cell (water, lava, waterfalls, portals) in the GPU atlas once per client tick (50 fps). */
static void world_gl_animate_textures(WorldGl* gl, uint64_t client_tick) {
    if (!gl->tex_anim_n || (gl->has_tex_tick && client_tick == gl->last_tex_tick)) return;
    gl->last_tex_tick = client_tick;
    gl->has_tex_tick = 1;
    const int sz = WORLD_ATLAS_CELL;
    const size_t cell_px = (size_t)sz * sz;
    glBindTexture(GL_TEXTURE_2D, gl->atlas.id);
    for (int i = 0; i < gl->tex_anim_n; i++) {
        const WorldTexAnim* ta = &gl->tex_anims[i];
        int shift = (int)((client_tick * ta->speed) & (sz - 1));
        const uint32_t* src = gl->tex_base + (size_t)i * cell_px;
        uint32_t* dst = gl->tex_scratch;
        if (ta->direction == 1 || ta->direction == 3) {
            int off = ta->direction == 1 ? -shift : shift;
            for (int y = 0; y < sz; y++) {
                int sy = (y + off) & (sz - 1);
                memcpy(dst + (size_t)y * sz, src + (size_t)sy * sz, sizeof(uint32_t) * (size_t)sz);
            }
        } else if (ta->direction == 2 || ta->direction == 4) {
            int from = (ta->direction == 2 ? -shift : shift) & (sz - 1);
            for (int y = 0; y < sz; y++) {
                const uint32_t* srow = src + (size_t)y * sz;
                uint32_t* drow = dst + (size_t)y * sz;
                memcpy(drow, srow + from, sizeof(uint32_t) * (size_t)(sz - from));
                memcpy(drow + (sz - from), srow, sizeof(uint32_t) * (size_t)from);
            }
        } else {
            continue;
        }
        int cx = (ta->cell % WORLD_ATLAS_COLUMNS) * sz;
        int cy = (ta->cell / WORLD_ATLAS_COLUMNS) * sz;
        glTexSubImage2D(GL_TEXTURE_2D, 0, cx, cy, sz, sz, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

/* Model matrix for packed vertices whose origin sits at world tile (ox, oy) and height 0, turned to client orientation yaw
   (0 south, 512 west, 1024 north, 1536 east). The z mirror flips the turn direction, so the rotation is -yaw. */
static Matrix world_packed_matrix(float ox, float height_y, float oy, uint16_t yaw) {
    Matrix s = MatrixScale(1.0f / 128.0f, 1.0f / 128.0f, -1.0f / 128.0f);
    return MatrixMultiply(MatrixMultiply(s, MatrixRotateY(-(float)yaw * (2.0f * PI / 2048.0f))), MatrixTranslate(ox, height_y, -oy));
}

/* A projectile model at (x, height_y, y) tiles: tilted by pitch (client Model.rotateZ), then turned to client orientation yaw. */
static Matrix world_projectile_matrix(float x, float height_y, float y, int yaw, int pitch) {
    return MatrixMultiply(MatrixRotateX(-(float)pitch * (2.0f * PI / 2048.0f)), world_packed_matrix(x, height_y, y, (uint16_t)yaw));
}

static void world_gl_set_fog(const WorldGl* gl, float fx, float fy, float r_start, float r_end, Color sky) {
    float focus[3] = {fx, 0.0f, -fy};
    float col[3] = {sky.r / 255.0f, sky.g / 255.0f, sky.b / 255.0f};
    float range[2] = {r_start, r_end};
    if (gl->fog_focus_loc >= 0) SetShaderValue(gl->shader, gl->fog_focus_loc, focus, SHADER_UNIFORM_VEC3);
    if (gl->fog_color_loc >= 0) SetShaderValue(gl->shader, gl->fog_color_loc, col, SHADER_UNIFORM_VEC3);
    if (gl->fog_range_loc >= 0) SetShaderValue(gl->shader, gl->fog_range_loc, range, SHADER_UNIFORM_VEC2);
}

static void world_gl_begin(WorldGl* gl) {
    rlDrawRenderBatchActive();
    rlDisableBackfaceCulling();
    rlEnableShader(gl->shader.id);
    rlActiveTextureSlot(0);
    rlEnableTexture(gl->atlas.id);
    gl->view = rlGetMatrixModelview();
    gl->alpha_count = 0;
}

static void world_gl_range(const WorldGl* gl, const WorldGpuMesh* m, Matrix model, WorldRange r) {
    if (!r.count) return;
    Matrix mvp = MatrixMultiply(MatrixMultiply(model, gl->view), rlGetMatrixProjection());
    rlSetUniformMatrix(gl->mvp_loc, mvp);
    if (gl->model_loc >= 0) rlSetUniformMatrix(gl->model_loc, model);
    rlEnableVertexArray(m->vao);
    rlDrawVertexArray((int)r.first, (int)r.count);
}

static void world_gl_draw(WorldGl* gl, const WorldGpuMesh* m, Matrix model, WorldDraw d) {
    world_gl_range(gl, m, model, d.opaque);
    if (!d.alpha.count) return;
    if (gl->alpha_count == WORLD_ALPHA_DRAWS) {
        fprintf(stderr, "world_gl: more than %d alpha draws in one frame\n", WORLD_ALPHA_DRAWS);
        abort();
    }
    float vz = gl->view.m2 * model.m12 + gl->view.m6 * model.m13 + gl->view.m10 * model.m14 + gl->view.m14;
    gl->alpha[gl->alpha_count++] = (WorldAlphaDraw){m, model, d.alpha, vz};
}

static int world_alpha_cmp(const void* pa, const void* pb) {
    float a = ((const WorldAlphaDraw*)pa)->view_z, b = ((const WorldAlphaDraw*)pb)->view_z;
    return (a > b) - (a < b);
}

static void world_gl_end(WorldGl* gl) {
    if (gl->alpha_count > 1) qsort(gl->alpha, (size_t)gl->alpha_count, sizeof(WorldAlphaDraw), world_alpha_cmp);
    rlDisableDepthMask();
    for (int i = 0; i < gl->alpha_count; i++) world_gl_range(gl, gl->alpha[i].mesh, gl->alpha[i].model, gl->alpha[i].range);
    rlEnableDepthMask();
    rlDisableVertexArray();
    rlDisableTexture();
    rlDisableShader();
    rlEnableBackfaceCulling();
}

typedef enum { WORLD_SLOT_FREE, WORLD_SLOT_QUEUED, WORLD_SLOT_RESIDENT } WorldSlotState;

typedef struct {
    WorldSlotState state;
    int rx, ry;
    uint32_t gen, house_key;
    WorldRegionBake* bake;
    WorldGpuMesh mesh, dyn_mesh;
    uint8_t* dyn_hidden;
} WorldSlot;

/* gen names one slot assignment: a bake whose gen no longer matches its slot was cancelled and is dropped. */
typedef struct {
    int rx, ry, slot;
    uint32_t gen;
} WorldJob;

typedef struct {
    int slot;
    uint32_t gen;
    WorldRegionBake* bake;
} WorldDone;

/* A placement added by a sim loc delta, baked on the main thread and kept while its row stays live. */
typedef struct {
    WorldViewLoc row;
    WorldPlacementBake bake;
    WorldGpuMesh mesh;
    uint32_t seen, house_key;
} WorldPlacement;

typedef struct WorldStream WorldStream;

typedef struct {
    WorldStream* stream;
    WorldBaker* baker;
    pthread_t thread;
} WorldWorker;

struct WorldStream {
    WorldSlot slots[WORLD_STREAM_SLOTS];
    int16_t slot_of_region[256 * 256];
    uint32_t next_gen;
    pthread_mutex_t lock;
    float cx, cy;
    pthread_cond_t wake;
    WorldJob jobs[WORLD_STREAM_JOBS];
    int job_count;
    WorldDone done[WORLD_STREAM_JOBS];
    int done_count;
    int quit;
    WorldWorker workers[WORLD_STREAM_MAX_WORKERS];
    int worker_count;
    int draw_radius;
    double bake_wall_ms_sum, bake_wall_ms_max, bake_cpu_ms_sum;
    int bakes, bakes_present, bakes_dropped;
    int worst_rx, worst_ry;
    WorldBaker* main_baker;
    WorldVarbit* varbits;
    int varbit_count;
    WorldViewLoc rows[WORLD_LOC_ROWS];
    int row_count;
    WorldPlacement placements[WORLD_PLACEMENTS];
    int placement_count;
    uint32_t row_pass;
    WorldPlacement* multi;
    int16_t* multi_ht;
    int multi_count, multi_bakes;
    uint32_t draw_pass;
    WorldViewHouse houses[WORLD_VIEW_HOUSES];
    int house_count;
};

/* The loaded house on square (rx, ry), NULL for none. Caller holds the lock or is the main thread. */
static const WorldViewHouse* world_stream_house(const WorldStream* s, int rx, int ry) {
    for (int i = 0; i < s->house_count; i++)
        if (s->houses[i].rx == rx && s->houses[i].ry == ry) return &s->houses[i];
    return NULL;
}

static uint32_t world_stream_house_key(const WorldStream* s, int rx, int ry) {
    const WorldViewHouse* h = world_stream_house(s, rx, ry);
    return h ? h->key : 0;
}

static void world_stream_bake_rows(WorldStream* s);

static float world_region_dist2(int rx, int ry, float cx, float cy) {
    float dx = rx * WORLD_SQUARE + WORLD_SQUARE / 2 - cx, dy = ry * WORLD_SQUARE + WORLD_SQUARE / 2 - cy;
    return dx * dx + dy * dy;
}

static void* world_worker_main(void* arg) {
    WorldWorker* w = arg;
    WorldStream* s = w->stream;
    for (;;) {
        pthread_mutex_lock(&s->lock);
        while (!s->job_count && !s->quit) pthread_cond_wait(&s->wake, &s->lock);
        if (s->quit) {
            pthread_mutex_unlock(&s->lock);
            return NULL;
        }
        int best = 0;
        for (int j = 1; j < s->job_count; j++)
            if (world_region_dist2(s->jobs[j].rx, s->jobs[j].ry, s->cx, s->cy) <
                world_region_dist2(s->jobs[best].rx, s->jobs[best].ry, s->cx, s->cy))
                best = j;
        WorldJob job = s->jobs[best];
        s->jobs[best] = s->jobs[--s->job_count];
        pthread_mutex_unlock(&s->lock);
        WorldRegionBake* bake = malloc(sizeof(WorldRegionBake));
        WorldViewHouse house = {.key = 0};
        pthread_mutex_lock(&s->lock);
        for (int i = 0; i < s->house_count; i++)
            if (s->houses[i].rx == job.rx && s->houses[i].ry == job.ry) house = s->houses[i];
        pthread_mutex_unlock(&s->lock);
        if (house.key) world_bake_house(w->baker, &house, bake);
        else world_bake_region(w->baker, job.rx, job.ry, bake);
        pthread_mutex_lock(&s->lock);
        assert(s->done_count < WORLD_STREAM_JOBS);
        s->done[s->done_count++] = (WorldDone){job.slot, job.gen, bake};
        pthread_mutex_unlock(&s->lock);
    }
}

static void world_stream_init(WorldStream* s, OsrsCacheHandle* cache, int workers, int draw_radius) {
    assert(workers >= 1 && workers <= WORLD_STREAM_MAX_WORKERS);
    memset(s, 0, sizeof(*s));
    s->draw_radius = draw_radius < WORLD_DRAW_RADIUS_MIN ? WORLD_DRAW_RADIUS_MIN : draw_radius > WORLD_DRAW_RADIUS_MAX ? WORLD_DRAW_RADIUS_MAX : draw_radius;
    for (int i = 0; i < 256 * 256; i++) s->slot_of_region[i] = -1;
    s->main_baker = world_baker_new(cache);
    s->multi = calloc(WORLD_MULTI_PLACEMENTS, sizeof(WorldPlacement));
    s->multi_ht = (int16_t*)malloc(sizeof(int16_t) * WORLD_MULTI_PLACEMENT_HT);
    if (!s->multi || !s->multi_ht) {
        fprintf(stderr, "world_stream_init: multi cache allocation failed\n");
        abort();
    }
    for (int i = 0; i < WORLD_MULTI_PLACEMENT_HT; i++) s->multi_ht[i] = -1;
    s->varbits = world_cache_varbits(cache, &s->varbit_count);
    pthread_mutex_init(&s->lock, NULL);
    pthread_cond_init(&s->wake, NULL);
    s->worker_count = workers;
    for (int i = 0; i < workers; i++) {
        s->workers[i].stream = s;
        s->workers[i].baker = world_baker_new(cache);
        pthread_create(&s->workers[i].thread, NULL, world_worker_main, &s->workers[i]);
    }
}

static int world_region_wanted(int rx, int ry, float cx, float cy, int radius) {
    float x0 = (float)(rx * WORLD_SQUARE), y0 = (float)(ry * WORLD_SQUARE);
    float dx = cx < x0 ? x0 - cx : cx > x0 + WORLD_SQUARE ? cx - x0 - WORLD_SQUARE : 0;
    float dy = cy < y0 ? y0 - cy : cy > y0 + WORLD_SQUARE ? cy - y0 - WORLD_SQUARE : 0;
    return dx <= radius && dy <= radius;
}

/* Frees slot i. A QUEUED slot's job leaves the ring; a bake already in flight lands with a stale gen and is dropped. */
static void world_stream_release(WorldStream* s, int i) {
    WorldSlot* sl = &s->slots[i];
    if (sl->state == WORLD_SLOT_QUEUED) {
        pthread_mutex_lock(&s->lock);
        for (int j = 0; j < s->job_count; j++)
            if (s->jobs[j].gen == sl->gen) {
                s->jobs[j] = s->jobs[--s->job_count];
                break;
            }
        pthread_mutex_unlock(&s->lock);
    } else {
        world_gpu_free(&sl->mesh);
        world_gpu_free(&sl->dyn_mesh);
        world_region_bake_free(sl->bake);
        free(sl->bake);
        free(sl->dyn_hidden);
    }
    s->slot_of_region[sl->rx << 8 | sl->ry] = -1;
    *sl = (WorldSlot){0};
}

typedef struct {
    int rx, ry;
    float dist;
} WorldWant;

static int world_want_cmp(const void* a, const void* b) {
    float d = ((const WorldWant*)a)->dist - ((const WorldWant*)b)->dist;
    return d < 0 ? -1 : d > 0;
}

/* Every square within keep radius fits the slot pool, so a square inside it always finds a free slot. */
_Static_assert(((2 * (WORLD_DRAW_RADIUS_MAX + WORLD_EVICT_HYSTERESIS) + WORLD_SQUARE) / WORLD_SQUARE + 1) *
                   ((2 * (WORLD_DRAW_RADIUS_MAX + WORLD_EVICT_HYSTERESIS) + WORLD_SQUARE) / WORLD_SQUARE + 1) <= WORLD_STREAM_SLOTS,
               "the keep window fits the slot pool");
_Static_assert(WORLD_PREFETCH <= WORLD_EVICT_HYSTERESIS, "prefetched squares sit inside the keep window");

/* Releases squares past draw radius + hysteresis, queues missing squares within draw radius + prefetch nearest first.
   Returns how many squares within the draw radius are not resident. */
static int world_stream_request(WorldStream* s, float cx, float cy) {
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++)
        if (s->slots[i].state != WORLD_SLOT_FREE &&
            !world_region_wanted(s->slots[i].rx, s->slots[i].ry, cx, cy, s->draw_radius + WORLD_EVICT_HYSTERESIS))
            world_stream_release(s, i);
    WorldWant want[WORLD_STREAM_SLOTS];
    int n = 0;
    int r = s->draw_radius + WORLD_PREFETCH;
    for (int rx = ((int)cx - r) >> 6; rx <= ((int)cx + r) >> 6; rx++)
        for (int ry = ((int)cy - r) >> 6; ry <= ((int)cy + r) >> 6; ry++) {
            if (rx < 0 || ry < 0 || rx > 255 || ry > 255 || !world_region_wanted(rx, ry, cx, cy, r)) continue;
            assert(n < WORLD_STREAM_SLOTS);
            want[n++] = (WorldWant){rx, ry, world_region_dist2(rx, ry, cx, cy)};
        }
    qsort(want, (size_t)n, sizeof(WorldWant), world_want_cmp);
    pthread_mutex_lock(&s->lock);
    s->cx = cx, s->cy = cy;
    pthread_mutex_unlock(&s->lock);
    int missing = 0;
    for (int i = 0; i < n; i++) {
        int key = want[i].rx << 8 | want[i].ry;
        int slot = s->slot_of_region[key];
        int drawn = world_region_wanted(want[i].rx, want[i].ry, cx, cy, s->draw_radius);
        if (slot >= 0) {
            missing += drawn && s->slots[slot].state != WORLD_SLOT_RESIDENT;
            continue;
        }
        missing += drawn;
        slot = 0;
        while (s->slots[slot].state != WORLD_SLOT_FREE) slot++;
        assert(slot < WORLD_STREAM_SLOTS);
        uint32_t gen = ++s->next_gen;
        s->slots[slot] = (WorldSlot){.state = WORLD_SLOT_QUEUED, .rx = want[i].rx, .ry = want[i].ry, .gen = gen,
                                     .house_key = world_stream_house_key(s, want[i].rx, want[i].ry)};
        s->slot_of_region[key] = (int16_t)slot;
        pthread_mutex_lock(&s->lock);
        assert(s->job_count < WORLD_STREAM_JOBS);
        s->jobs[s->job_count++] = (WorldJob){want[i].rx, want[i].ry, slot, gen};
        pthread_cond_signal(&s->wake);
        pthread_mutex_unlock(&s->lock);
    }
    return missing;
}

/* Index of the dynamic placement (plane, world x, y, loc, shape) in a resident bake, or -1. */
static int world_bake_find_dyn(const WorldRegionBake* b, const WorldViewLoc* row) {
    uint64_t key = world_dyn_key(row->plane, (row->x & 63) << 6 | (row->y & 63), row->loc_id, row->shape_angle);
    int lo = 0, hi = (int)b->dyn_count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        const WorldDynamicLoc* d = &b->dyn[mid];
        if (world_dyn_key(d->plane, d->tile, d->loc_id, d->shape_angle) < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo == (int)b->dyn_count) return -1;
    const WorldDynamicLoc* d = &b->dyn[lo];
    return world_dyn_key(d->plane, d->tile, d->loc_id, d->shape_angle) == key ? lo : -1;
}

/* Applies the HIDE rows that fall in resident slot i. A HIDE row always names an interactive placement, which the bake keeps
   in its dynamic set: a miss means the bake and world.bin disagree, and aborts. */
static void world_slot_apply_rows(WorldStream* s, int i) {
    WorldSlot* sl = &s->slots[i];
    if (!sl->bake->present) return;
    memset(sl->dyn_hidden, 0, sl->bake->dyn_count);
    for (int r = 0; r < s->row_count; r++) {
        const WorldViewLoc* row = &s->rows[r];
        if (row->kind != WORLD_VIEW_LOC_HIDE || (int)(row->x >> 6) != sl->rx || (int)(row->y >> 6) != sl->ry) continue;
        int d = world_bake_find_dyn(sl->bake, row);
        if (d < 0) {
            fprintf(stderr, "world_stream: hidden loc %u at %u,%u,%u shape %u is not a baked dynamic placement\n", row->loc_id, row->x,
                    row->y, row->plane, row->shape_angle);
            abort();
        }
        sl->dyn_hidden[d] = 1;
    }
}

/* Uploads up to max_uploads finished bakes nearest (cx, cy) first (GL stays on the main thread), dropping cancelled ones.
   Returns how many were uploaded. */
static int world_stream_drain(WorldStream* s, float cx, float cy, int max_uploads) {
    int uploaded = 0;
    while (uploaded < max_uploads) {
        pthread_mutex_lock(&s->lock);
        int best = -1;
        float best_dist = 0;
        for (int j = 0; j < s->done_count;) {
            const WorldDone* d = &s->done[j];
            const WorldSlot* sl = &s->slots[d->slot];
            if (sl->state != WORLD_SLOT_QUEUED || sl->gen != d->gen) {
                world_region_bake_free(d->bake);
                free(d->bake);
                s->bakes_dropped++;
                s->done[j] = s->done[--s->done_count];
                continue;
            }
            float dist = world_region_dist2(sl->rx, sl->ry, cx, cy);
            if (best < 0 || dist < best_dist) best = j, best_dist = dist;
            j++;
        }
        WorldDone d = best >= 0 ? s->done[best] : (WorldDone){.slot = -1};
        if (best >= 0) s->done[best] = s->done[--s->done_count];
        pthread_mutex_unlock(&s->lock);
        if (d.slot < 0) break;
        WorldSlot* sl = &s->slots[d.slot];
        WorldRegionBake* b = d.bake;
        sl->bake = b;
        sl->mesh = world_gpu_upload(b->verts.v, b->verts.count);
        sl->dyn_mesh = world_gpu_upload(b->dyn_verts.v, b->dyn_verts.count);
        sl->dyn_hidden = calloc(b->dyn_count + 1, 1);
        world_region_bake_release_verts(b);
        sl->state = WORLD_SLOT_RESIDENT;
        world_slot_apply_rows(s, d.slot);
        s->bakes++;
        s->bakes_present += b->present;
        if (b->present) {
            s->bake_wall_ms_sum += b->wall_ms;
            s->bake_cpu_ms_sum += b->cpu_ms;
            if (b->wall_ms > s->bake_wall_ms_max) s->bake_wall_ms_max = b->wall_ms, s->worst_rx = b->rx, s->worst_ry = b->ry;
        }
        uploaded++;
    }
    return uploaded;
}

/* Replaces the loaded houses; a square baked for another layout (or none) is released and streams in again. */
static void world_stream_set_houses(WorldStream* s, const WorldViewHouse* houses, int n) {
    pthread_mutex_lock(&s->lock);
    memcpy(s->houses, houses, sizeof(WorldViewHouse) * (size_t)n);
    s->house_count = n;
    pthread_mutex_unlock(&s->lock);
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++)
        if (s->slots[i].state != WORLD_SLOT_FREE && s->slots[i].house_key != world_stream_house_key(s, s->slots[i].rx, s->slots[i].ry))
            world_stream_release(s, i);
    for (int p = 0; p < s->placement_count;) {
        WorldPlacement* pl = &s->placements[p];
        if (pl->house_key == world_stream_house_key(s, (int)pl->row.x >> 6, (int)pl->row.y >> 6)) {
            p++;
            continue;
        }
        world_gpu_free(&pl->mesh);
        world_placement_bake_free(&pl->bake);
        *pl = s->placements[--s->placement_count];
    }
    world_stream_bake_rows(s);
}

/* Apply the n rows written directly into s->rows by world_view_locs, or zero to clear the previous world. */
static void world_stream_set_locs(WorldStream* s, int n) {
    s->row_count = n;
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++)
        if (s->slots[i].state == WORLD_SLOT_RESIDENT) world_slot_apply_rows(s, i);
    world_stream_bake_rows(s);
}

/* Bakes each ADD row without a placement once, drops placements whose row left. */
static void world_stream_bake_rows(WorldStream* s) {
    const WorldViewLoc* rows = s->rows;
    int n = s->row_count;
    s->row_pass++;
    for (int r = 0; r < n; r++) {
        if (rows[r].kind != WORLD_VIEW_LOC_ADD) continue;
        int p = 0;
        while (p < s->placement_count && memcmp(&s->placements[p].row, &rows[r], sizeof(WorldViewLoc))) p++;
        if (p == s->placement_count) {
            if (p == WORLD_PLACEMENTS) {
                fprintf(stderr, "world_stream: more than %d added placements\n", WORLD_PLACEMENTS);
                abort();
            }
            WorldPlacement* pl = &s->placements[s->placement_count++];
            pl->row = rows[r];
            const WorldViewHouse* house = world_stream_house(s, (int)rows[r].x >> 6, (int)rows[r].y >> 6);
            pl->house_key = house ? house->key : 0;
            world_bake_placement(s->main_baker, (int)rows[r].loc_id, rows[r].shape_angle, (int)rows[r].x, (int)rows[r].y, rows[r].plane, house,
                                 &pl->bake);
            pl->mesh = world_gpu_upload(pl->bake.verts.v, pl->bake.verts.count);
            free(pl->bake.verts.v);
            pl->bake.verts = (WorldVertexBuf){0};
        }
        s->placements[p].seen = s->row_pass;
    }
    for (int p = 0; p < s->placement_count;) {
        WorldPlacement* pl = &s->placements[p];
        if (pl->seen == s->row_pass) {
            p++;
            continue;
        }
        world_gpu_free(&pl->mesh);
        world_placement_bake_free(&pl->bake);
        *pl = s->placements[--s->placement_count];
    }
}

/* Resident vertex bytes: static meshes, dynamic loc frames, and the number of resident squares. */
static inline void world_stream_resident(const WorldStream* s, size_t* static_bytes, size_t* dyn_bytes, int* squares) {
    *static_bytes = *dyn_bytes = 0, *squares = 0;
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++) {
        const WorldSlot* sl = &s->slots[i];
        if (sl->state != WORLD_SLOT_RESIDENT) continue;
        *static_bytes += (size_t)sl->mesh.count * sizeof(WorldVertex);
        *dyn_bytes += (size_t)sl->dyn_mesh.count * sizeof(WorldVertex);
        *squares += sl->bake->present;
    }
}

static inline size_t world_stream_resident_cpu_bytes(const WorldStream* s) {
    size_t total = 0;
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++) {
        const WorldSlot* sl = &s->slots[i];
        if (sl->state != WORLD_SLOT_RESIDENT) continue;
        const WorldRegionBake* b = sl->bake;
        total += sizeof(WorldRegionBake) + b->frame_cap * (sizeof(WorldDraw) + sizeof(uint16_t)) + b->dyn_cap * (sizeof(WorldDynamicLoc) + 1) +
            b->variant_cap * sizeof(WorldDynVariant) + b->map_icon_cap * sizeof(WorldMapIcon) +
            b->static_pick_cap * sizeof(WorldStaticPickLoc);
    }
    return total;
}

/* The resident present bake holding world tile (x, y), or NULL when out of range, streaming in, or empty void. */
static const WorldRegionBake* world_stream_region(const WorldStream* s, int x, int y) {
    if (x < 0 || y < 0 || x >= 256 * WORLD_SQUARE || y >= 256 * WORLD_SQUARE) return NULL;
    int slot = s->slot_of_region[(x >> 6) << 8 | (y >> 6)];
    if (slot < 0 || s->slots[slot].state != WORLD_SLOT_RESIDENT || !s->slots[slot].bake->present) return NULL;
    return s->slots[slot].bake;
}

/* Ground height in tiles (y up) at world position (x, y) inside resident present square b on a logical plane.
   Bridged tiles (plane 1 settings bit 2) sample plane + 1 (client Perspective.getTileHeight). */
static float world_bake_ground(const WorldRegionBake* b, float x, float y, int level) {
    assert(b->present);
    float lx = x - (float)(b->rx * WORLD_SQUARE), ly = y - (float)(b->ry * WORLD_SQUARE);
    if (lx < 0.0f) lx = 0.0f;
    if (ly < 0.0f) ly = 0.0f;
    if (lx >= (float)WORLD_SQUARE) lx = (float)WORLD_SQUARE - 1e-4f;
    if (ly >= (float)WORLD_SQUARE) ly = (float)WORLD_SQUARE - 1e-4f;
    int tx = (int)lx, ty = (int)ly;
    int p = level < WORLD_LEVELS - 1 && (b->settings[1][ty * WORLD_SQUARE + tx] & 2) ? level + 1 : level;
    return -world_region_height(b, p, lx, ly) / 128.0f;
}

/* Roof flag (settings bit 2) of tile (x, y) on logical plane inside resident square b (bridge-linked tiles check plane + 1). */
static int world_bake_roof(const WorldRegionBake* b, int x, int y, int plane) {
    assert(b->present && x >> 6 == b->rx && y >> 6 == b->ry);
    int idx = (y & 63) * 64 + (x & 63);
    int p = plane < WORLD_LEVELS - 1 && (b->settings[1][idx] & 2) ? plane + 1 : plane;
    return (b->settings[p][idx] & 4) != 0;
}

/* Roof flag of world tile (x, y) on plane: -1 while its square is not resident, 0 for OOB or resident empty void. */
static int world_stream_roof(const WorldStream* s, int x, int y, int plane) {
    if (x < 0 || y < 0 || x >= 256 * WORLD_SQUARE || y >= 256 * WORLD_SQUARE) return 0;
    int slot = s->slot_of_region[(x >> 6) << 8 | (y >> 6)];
    if (slot < 0 || s->slots[slot].state != WORLD_SLOT_RESIDENT) return -1;
    if (!s->slots[slot].bake->present) return 0;
    return world_bake_roof(s->slots[slot].bake, x, y, plane);
}

/* Var value of a multiloc or multinpc for the observer: its varbit when set, else its varp. */
static int32_t world_multi_value(const WorldStream* s, const WorldViewVars* vars, int32_t varbit, int32_t varp) {
    if (!vars || !vars->varp) return -1;
    if (varbit >= 0) {
        assert(varbit < s->varbit_count);
        WorldVarbit b = s->varbits[varbit];
        return world_varbit_value(b, vars->varp(vars->ctx, b.varp));
    }
    if (varp >= 0) return vars->varp(vars->ctx, (uint32_t)varp);
    return -1;
}

/* Shown cache loc_id for dynamic placement di in resident slot sl (-1 if hidden or resolved to none). */
static inline int world_render_dyn_shown(const WorldStream* s, const WorldSlot* sl, uint32_t di, const WorldViewVars* vars) {
    assert(s && sl && sl->state == WORLD_SLOT_RESIDENT && sl->bake && di < sl->bake->dyn_count);
    if (sl->dyn_hidden[di]) return -1;
    const WorldRegionBake* b = sl->bake;
    const WorldDynamicLoc* dl = &b->dyn[di];
    if (dl->variant_count == 1) return (int)b->variants[dl->variant_first].loc_id;
    if (dl->plane == 0xFF) return -1;
    int v = world_multi_variant(world_multi_value(s, vars, dl->multi_varbit, dl->multi_varp), dl->variant_count);
    return (int)b->variants[dl->variant_first + (uint32_t)v].loc_id;
}

static void world_draw_frames(WorldGl* gl, const WorldGpuMesh* mesh, Matrix m, const WorldDraw* frames, const uint16_t* delays, uint32_t first,
                              int count, uint32_t cycle, uint64_t t) {
    if (!count) return;
    int k = count > 1 ? world_seq_frame_at(delays + first, count, cycle, t) : 0;
    world_gl_draw(gl, mesh, m, frames[first + (uint32_t)k]);
}

static void world_stream_multi_ht_rebuild(WorldStream* s) {
    const uint32_t mask = WORLD_MULTI_PLACEMENT_HT - 1u;
    for (int i = 0; i < WORLD_MULTI_PLACEMENT_HT; i++) s->multi_ht[i] = -1;
    for (int i = 0; i < s->multi_count; i++) {
        uint32_t slot = world_fnv1a(&s->multi[i].row, sizeof(WorldViewLoc)) & mask;
        while (s->multi_ht[slot] >= 0) slot = (slot + 1u) & mask;
        s->multi_ht[slot] = (int16_t)i;
    }
}

/* The baked look of one multiloc variant at a placement, baked on first draw and kept while drawn; the entry drawn least
   recently makes room, never one drawn this pass. */
static const WorldPlacement* world_stream_multi(WorldStream* s, const WorldViewLoc* row) {
    const uint32_t mask = WORLD_MULTI_PLACEMENT_HT - 1u;
    uint32_t slot = world_fnv1a(row, sizeof(*row)) & mask;
    for (;;) {
        int16_t idx = s->multi_ht[slot];
        if (idx < 0) break;
        if (!memcmp(&s->multi[idx].row, row, sizeof(*row))) {
            s->multi[idx].seen = s->draw_pass;
            return &s->multi[idx];
        }
        slot = (slot + 1u) & mask;
    }
    WorldPlacement* pl;
    int evicted = 0;
    if (s->multi_count < WORLD_MULTI_PLACEMENTS) {
        int idx = s->multi_count++;
        pl = &s->multi[idx];
        s->multi_ht[slot] = (int16_t)idx;
    } else {
        pl = &s->multi[0];
        for (int i = 1; i < WORLD_MULTI_PLACEMENTS; i++)
            if (s->multi[i].seen < pl->seen) pl = &s->multi[i];
        if (pl->seen == s->draw_pass) {
            fprintf(stderr, "world_stream: more than %d multiloc looks drawn in one frame\n", WORLD_MULTI_PLACEMENTS);
            abort();
        }
        world_gpu_free(&pl->mesh);
        world_placement_bake_free(&pl->bake);
        evicted = 1;
    }
    pl->row = *row;
    if (evicted) world_stream_multi_ht_rebuild(s);
    world_bake_placement(s->main_baker, (int)row->loc_id, row->shape_angle, (int)row->x, (int)row->y, row->plane,
                         world_stream_house(s, (int)row->x >> 6, (int)row->y >> 6), &pl->bake);
    pl->mesh = world_gpu_upload(pl->bake.verts.v, pl->bake.verts.count);
    free(pl->bake.verts.v);
    pl->bake.verts = (WorldVertexBuf){0};
    pl->seen = s->draw_pass;
    s->multi_bakes++;
    return pl;
}

static void world_stream_draw(WorldStream* s, WorldGl* gl, float cx, float cy, int max_level, uint64_t client_tick, const WorldViewVars* vars) {
    s->draw_pass++;
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++) {
        WorldSlot* sl = &s->slots[i];
        if (sl->state != WORLD_SLOT_RESIDENT || !sl->bake->present) continue;
        if (!world_region_wanted(sl->rx, sl->ry, cx, cy, s->draw_radius)) continue;
        Matrix m = world_packed_matrix((float)(sl->rx * 64), 0, (float)(sl->ry * 64), 0);
        const WorldRegionBake* b = sl->bake;
        for (int l = 0; l <= max_level; l++) world_gl_draw(gl, &sl->mesh, m, b->level[l]);
        for (uint32_t d = 0; d < b->dyn_count; d++) {
            const WorldDynamicLoc* dl = &b->dyn[d];
            if (dl->level > max_level || sl->dyn_hidden[d]) continue;
            if (dl->variant_count == 1) {
                const WorldDynVariant* var = &b->variants[dl->variant_first];
                world_draw_frames(gl, &sl->dyn_mesh, m, b->frames, b->frame_delay, var->frame_first, var->frame_count, var->cycle, client_tick + dl->phase);
                continue;
            }
            int v = world_multi_variant(world_multi_value(s, vars, dl->multi_varbit, dl->multi_varp), dl->variant_count);
            int32_t loc = b->variants[dl->variant_first + (uint32_t)v].loc_id;
            if (loc < 0 || dl->plane == 0xFF) continue;
            WorldViewLoc row = {(uint32_t)(sl->rx * 64 + (dl->tile >> 6)), (uint32_t)(sl->ry * 64 + (dl->tile & 63)), (uint32_t)loc, dl->plane,
                                dl->shape_angle, WORLD_VIEW_LOC_ADD, 0};
            const WorldPlacement* pl = world_stream_multi(s, &row);
            world_draw_frames(gl, &pl->mesh, m, pl->bake.frames, pl->bake.frame_delay, 0, pl->bake.frame_count, pl->bake.cycle, client_tick + dl->phase);
        }
    }
    for (int p = 0; p < s->placement_count; p++) {
        const WorldPlacement* pl = &s->placements[p];
        if (pl->bake.level > max_level || !world_region_wanted((int)pl->row.x >> 6, (int)pl->row.y >> 6, cx, cy, s->draw_radius)) continue;
        Matrix m = world_packed_matrix((float)(pl->row.x & ~63u), 0, (float)(pl->row.y & ~63u), 0);
        world_draw_frames(gl, &pl->mesh, m, pl->bake.frames, pl->bake.frame_delay, 0, pl->bake.frame_count, pl->bake.cycle,
                          client_tick + world_tile_hash(pl->row.x, pl->row.y, pl->row.plane));
    }
}

static void world_stream_shutdown(WorldStream* s) {
    pthread_mutex_lock(&s->lock);
    s->quit = 1;
    pthread_cond_broadcast(&s->wake);
    pthread_mutex_unlock(&s->lock);
    for (int i = 0; i < s->worker_count; i++) {
        pthread_join(s->workers[i].thread, NULL);
        world_baker_free(s->workers[i].baker);
    }
    for (int i = 0; i < s->done_count; i++) {
        world_region_bake_free(s->done[i].bake);
        free(s->done[i].bake);
    }
    for (int i = 0; i < WORLD_STREAM_SLOTS; i++)
        if (s->slots[i].state != WORLD_SLOT_FREE) world_stream_release(s, i);
    for (int p = 0; p < s->placement_count; p++) {
        world_gpu_free(&s->placements[p].mesh);
        world_placement_bake_free(&s->placements[p].bake);
    }
    for (int p = 0; p < s->multi_count; p++) {
        world_gpu_free(&s->multi[p].mesh);
        world_placement_bake_free(&s->multi[p].bake);
    }
    free(s->multi);
    free(s->multi_ht);
    free(s->varbits);
    world_baker_free(s->main_baker);
    pthread_cond_destroy(&s->wake);
    pthread_mutex_destroy(&s->lock);
}

/* One shared visual per look: lazily skinned frame meshes, shared by every entity that looks the same. */
typedef struct {
    WorldEntityLook look;
    int id;
    WorldEntityAnim anim;
    WorldGpuMesh* frames;
    uint32_t* opaque;
    uint8_t* built;
    uint64_t last_drawn;
    size_t gpu_bytes;
} WorldEntityVisual;

typedef struct {
    uint16_t npc, count;
    int32_t varbit, varp;
    uint16_t ids[WORLD_MULTI_VARIANTS];
} WorldNpcMulti;

/* A projectile's flight as the client steps it: last, the client cycle it was stepped to; drawn, the draw pass that last drew it. */
typedef struct {
    uint32_t serial;
    uint64_t last, drawn;
    uint8_t started;
    OsrsProjectile p;
} WorldFlight;

/* Where an entity of the view list drew this pass: its centre in tiles and its plane (-1: not drawn). */
typedef struct {
    float x, y;
    int plane;
} WorldDrawnAt;

typedef struct {
    int idx, plane;
    uint32_t tile_key;
    int prio;
    float dist2;
    float x, y, ground, height;
    uint16_t yaw;
} WorldPlayerDraw;

typedef struct {
    WorldEntitySource* src;
    WorldEntityVisual visuals[WORLD_ENTITY_VISUALS];
    int16_t* visual_ht;
    int visual_count;
    uint64_t draw_pass;
    WorldVertexBuf packed;
    size_t gpu_bytes;
    WorldNpcMulti* multi;
    int16_t* multi_ht;
    int multi_count;
    WorldFlight flights[WORLD_FLIGHTS];
    int flight_n;
    WorldDrawnAt* at;
    int at_cap;
    WorldPlayerDraw* pdraw;
    uint8_t* pkept;
    int pdraw_cap;
    uint32_t* tk_keys;
    uint8_t* tk_cnt;
    uint32_t tk_cap;
} WorldEntities;

static void world_entity_visual_free(WorldEntities* e, WorldEntityVisual* vis) {
    int frames = vis->anim.frame_count ? vis->anim.frame_count : 1;
    for (int k = 0; k < frames; k++) world_gpu_free(&vis->frames[k]);
    free(vis->frames);
    free(vis->opaque);
    free(vis->built);
    world_entity_source_release(e->src, vis->id);
    e->gpu_bytes -= vis->gpu_bytes;
}

static void world_entities_free(WorldEntities* e) {
    for (int i = 0; i < e->visual_count; i++) world_entity_visual_free(e, &e->visuals[i]);
    free(e->visual_ht);
    free(e->packed.v);
    free(e->multi);
    free(e->multi_ht);
    free(e->at);
    free(e->pdraw);
    free(e->pkept);
    free(e->tk_keys);
    free(e->tk_cnt);
    world_entity_source_free(e->src);
    *e = (WorldEntities){0};
}

static void world_entity_visual_ht_rebuild(WorldEntities* e) {
    const uint32_t mask = WORLD_ENTITY_VISUAL_HT - 1u;
    for (int i = 0; i < WORLD_ENTITY_VISUAL_HT; i++) e->visual_ht[i] = -1;
    for (int i = 0; i < e->visual_count; i++) {
        uint32_t slot = world_fnv1a(&e->visuals[i].look, sizeof(WorldEntityLook)) & mask;
        while (e->visual_ht[slot] >= 0) slot = (slot + 1u) & mask;
        e->visual_ht[slot] = (int16_t)i;
    }
}

static int world_entity_visual_find_slot(const WorldEntities* e, const WorldEntityLook* look, uint32_t* slot_out) {
    const uint32_t mask = WORLD_ENTITY_VISUAL_HT - 1u;
    uint32_t slot = world_fnv1a(look, sizeof(*look)) & mask;
    for (;;) {
        int16_t idx = e->visual_ht[slot];
        if (idx < 0) {
            if (slot_out) *slot_out = slot;
            return -1;
        }
        if (!memcmp(&e->visuals[idx].look, look, sizeof(*look))) return idx;
        slot = (slot + 1u) & mask;
    }
}

/* Finds or builds the visual for look. A full table recycles the visual drawn least recently, never one drawn this pass. */
static WorldEntityVisual* world_entity_visual(WorldEntities* e, const WorldEntityLook* look) {
    if (!e->visual_ht) {
        e->visual_ht = (int16_t*)malloc(sizeof(int16_t) * WORLD_ENTITY_VISUAL_HT);
        if (!e->visual_ht) {
            fprintf(stderr, "world_entities: visual hash allocation failed\n");
            abort();
        }
        for (int i = 0; i < WORLD_ENTITY_VISUAL_HT; i++) e->visual_ht[i] = -1;
    }
    uint32_t slot = 0;
    int found = world_entity_visual_find_slot(e, look, &slot);
    if (found >= 0) return &e->visuals[found];
    WorldEntityVisual* vis;
    int evicted = 0;
    if (e->visual_count < WORLD_ENTITY_VISUALS) {
        int idx = e->visual_count++;
        vis = &e->visuals[idx];
        e->visual_ht[slot] = (int16_t)idx;
    } else {
        vis = &e->visuals[0];
        for (int i = 1; i < WORLD_ENTITY_VISUALS; i++)
            if (e->visuals[i].last_drawn < vis->last_drawn) vis = &e->visuals[i];
        if (vis->last_drawn == e->draw_pass) {
            fprintf(stderr, "world_entities: more than %d distinct entity visuals in one frame\n", WORLD_ENTITY_VISUALS);
            abort();
        }
        world_entity_visual_free(e, vis);
        evicted = 1;
    }
    *vis = (WorldEntityVisual){.look = *look};
    if (evicted) world_entity_visual_ht_rebuild(e);
    vis->id = world_entity_source_add(e->src, look, &vis->anim);
    int frames = vis->anim.frame_count ? vis->anim.frame_count : 1;
    vis->frames = calloc((size_t)frames, sizeof(WorldGpuMesh));
    vis->opaque = calloc((size_t)frames, sizeof(uint32_t));
    vis->built = calloc((size_t)frames, 1);
    return vis;
}

static WorldDraw world_entity_frame(WorldEntities* e, WorldEntityVisual* vis, int k, const WorldGpuMesh** mesh) {
    WorldGpuMesh* m = &vis->frames[k];
    if (!vis->built[k]) {
        vis->built[k] = 1;
        vis->opaque[k] = world_entity_source_frame(e->src, vis->id, k, &e->packed);
        *m = world_gpu_upload(e->packed.v, e->packed.count);
        size_t bytes = (size_t)e->packed.count * sizeof(WorldVertex);
        vis->gpu_bytes += bytes;
        e->gpu_bytes += bytes;
    }
    *mesh = m;
    return (WorldDraw){{0, vis->opaque[k]}, {vis->opaque[k], m->count - vis->opaque[k]}};
}

/* Multinpc variant npc shows to the observer (0xFFFF draws nothing), npc itself when it is not a multinpc. */
static uint16_t world_entities_npc_shown(WorldEntities* e, const WorldStream* s, const WorldViewVars* vars, uint16_t npc) {
    if (!e->multi) {
        e->multi = (WorldNpcMulti*)malloc(sizeof(WorldNpcMulti) * WORLD_NPC_MULTI_CACHE);
        e->multi_ht = (int16_t*)malloc(sizeof(int16_t) * WORLD_NPC_MULTI_HT);
        if (!e->multi || !e->multi_ht) {
            fprintf(stderr, "world_entities: npc multi cache allocation failed\n");
            abort();
        }
        for (int k = 0; k < WORLD_NPC_MULTI_HT; k++) e->multi_ht[k] = -1;
    }
    const uint32_t mask = WORLD_NPC_MULTI_HT - 1u;
    uint32_t slot = world_hash_u32((uint32_t)npc) & mask;
    int idx;
    for (;;) {
        idx = e->multi_ht[slot];
        if (idx < 0 || e->multi[idx].npc == npc) break;
        slot = (slot + 1u) & mask;
    }
    if (idx < 0) {
        if (e->multi_count == WORLD_NPC_MULTI_CACHE) {
            fprintf(stderr, "world_entities: more than %d distinct npc defs\n", WORLD_NPC_MULTI_CACHE);
            abort();
        }
        idx = e->multi_count++;
        WorldNpcMulti* m = &e->multi[idx];
        int varbit, varp;
        *m = (WorldNpcMulti){.npc = npc};
        m->count = (uint16_t)world_entity_source_npc_multi(e->src, npc, &varbit, &varp, m->ids, WORLD_MULTI_VARIANTS);
        m->varbit = varbit, m->varp = varp;
        e->multi_ht[slot] = (int16_t)idx;
    }
    const WorldNpcMulti* m = &e->multi[idx];
    if (!m->count) return npc;
    return m->ids[world_multi_variant(world_multi_value(s, vars, m->varbit, m->varp), m->count)];
}

/* Game clock for interpolation: tick is the last processed game tick, frac how far the client is into the next. */
typedef struct {
    uint32_t tick;
    float frac;
} WorldViewClock;

/* Where a drawn entity's overhead elements anchor: its interpolated centre in tiles, the ground under it, its model height in tiles
   and its index in the view list. */
typedef struct {
    float x, y, ground, height;
    int view;
} WorldOverlayAnchor;

/* The seq playing at client cycle now (client Actor sequence set, CameraViewMode.performPlayerAnimation): a different seq replaces
   the playing one when that has run out or the new priority is at least its priority, seq -1 (resetAnim) ends it, a request for
   the seq still playing follows its restart mode (1 plays it from the start, 2 keeps the frame and resets the loop count, 0
   nothing); a step taken after it started aborts a postanim abortanim seq. NULL plays the pose. */
static WorldEntityVisual* world_entities_seq(WorldEntities* e, const WorldViewEntity* v, const WorldEntityLook* look, uint64_t now, uint64_t tick_start,
                                             uint64_t* start_out) {
    WorldEntityVisual* cur = NULL;
    uint64_t cur_start = 0;
    int32_t cur_seq = -1;
    for (int k = 0; k < v->seq_n; k++) {
        uint64_t start = v->seq_cycle[k];
        if (start > now) break;
        if (v->seq[k] < 0) {
            cur = NULL, cur_seq = -1;
            continue;
        }
        if (cur && v->seq[k] == cur_seq && start < cur_start + cur->anim.cycle) {
            const WorldEntityAnim* a = &cur->anim;
            if (a->restart == 1) cur_start = start;
            if (a->restart == 2 && start - cur_start >= a->pass) cur_start = start - a->loop_at - (start - cur_start - a->pass) % (a->pass - a->loop_at);
            continue;
        }
        WorldEntityLook sl = *look;
        sl.pose = WORLD_POSE_SEQ, sl.seq = (int16_t)v->seq[k];
        WorldEntityVisual* sv = world_entity_visual(e, &sl);
        if (!cur || start >= cur_start + cur->anim.cycle || sv->anim.priority >= cur->anim.priority) cur = sv, cur_start = start, cur_seq = v->seq[k];
    }
    if (!cur || !cur->anim.frame_count || now - cur_start >= cur->anim.cycle) return NULL;
    if (cur->anim.postanim == 1 && v->pose != WORLD_POSE_IDLE && cur_start < tick_start) return NULL;
    *start_out = cur_start;
    return cur;
}

/* Position of view entity id as it drew this pass (fine units, 128 per tile) or the centre of tile when it did not, and the ground
   height there in model units (down); 0 when neither square is resident. */
static int world_flight_point(const WorldEntities* e, const WorldStream* s, const WorldViewEntity* list, int n, uint32_t id, uint32_t tile,
                              double* x, double* y, double* ground) {
    float tx = osrs_world_tile_x(tile) + 0.5f, ty = osrs_world_tile_y(tile) + 0.5f;
    int plane = (int)osrs_world_tile_plane(tile);
    for (int i = 0; i < n && id != WORLD_VIEW_NO_ID; i++)
        if (list[i].id == id && e->at[i].plane >= 0) {
            tx = e->at[i].x, ty = e->at[i].y, plane = e->at[i].plane;
            break;
        }
    const WorldRegionBake* b = world_stream_region(s, (int)tx, (int)ty);
    if (!b) return 0;
    *x = tx * 128.0, *y = ty * 128.0, *ground = -world_bake_ground(b, tx, ty, plane) * 128.0;
    return 1;
}

/* Draws the projectiles in flight at client cycle now, each stepped by the client's Projectile.setDestination once per client cycle
   since its last step (from its start on its first) as a 50 fps client does, its spotanim looping its seq from the start. Forgets
   flights not drawn. */
static void world_flights_draw(WorldEntities* e, WorldGl* gl, const WorldStream* s, const WorldViewEntity* list, int n,
                               const WorldViewProjectile* proj, int proj_n, int max_level, uint64_t now) {
    for (int k = 0; k < proj_n; k++) {
        const WorldViewProjectile* p = &proj[k];
        double sx, sy, sg, tx, ty, tg;
        if (now < p->start || now > p->end || (int)osrs_world_tile_plane(p->src_tile) > max_level ||
            !world_flight_point(e, s, list, n, p->src, p->src_tile, &sx, &sy, &sg) || !world_flight_point(e, s, list, n, p->dst, p->dst_tile, &tx, &ty, &tg))
            continue;
        int f = 0;
        while (f < e->flight_n && e->flights[f].serial != p->serial) f++;
        if (f == e->flight_n) {
            if (f == WORLD_FLIGHTS) {
                fprintf(stderr, "world_flights_draw: more than %d projectiles in flight\n", WORLD_FLIGHTS);
                abort();
            }
            e->flights[e->flight_n++] = (WorldFlight){.serial = p->serial};
        }
        WorldFlight* fl = &e->flights[f];
        if (fl->started && now < fl->last) fl->p = (OsrsProjectile){0}, fl->started = 0;
        uint64_t from = fl->started ? fl->last + 1 : p->start;
        for (uint64_t c = from; c <= now; c++)
            osrs_projectile_step(&fl->p, sx, sy, sg - p->start_height, tx, ty, tg - p->end_height, p->offset, p->slope, (int)p->end, (int)c, 1);
        fl->started = 1, fl->last = now, fl->drawn = e->draw_pass;
        WorldEntityLook sl;
        memset(&sl, 0, sizeof(sl));
        sl.kind = WORLD_VIEW_SPOT, sl.npc = p->spot;
        WorldEntityVisual* sv = world_entity_visual(e, &sl);
        sv->last_drawn = e->draw_pass;
        const WorldGpuMesh* mesh;
        int frame = sv->anim.frame_count ? world_seq_frame_at(sv->anim.delays, sv->anim.frame_count, sv->anim.cycle, now - p->start) : 0;
        WorldDraw d = world_entity_frame(e, sv, frame, &mesh);
        world_gl_draw(gl, mesh, world_projectile_matrix((float)(fl->p.x / 128.0), (float)(-fl->p.z / 128.0), (float)(fl->p.y / 128.0), fl->p.yaw, fl->p.pitch), d);
    }
    for (int f = 0; f < e->flight_n;) {
        if (e->flights[f].drawn != e->draw_pass) e->flights[f] = e->flights[--e->flight_n];
        else f++;
    }
}

static int world_player_draw_cmp(const void* pa, const void* pb) {
    const WorldPlayerDraw* a = (const WorldPlayerDraw*)pa;
    const WorldPlayerDraw* b = (const WorldPlayerDraw*)pb;
    if (a->dist2 != b->dist2) return (a->dist2 > b->dist2) - (a->dist2 < b->dist2);
    if (a->tile_key != b->tile_key) return (a->tile_key > b->tile_key) - (a->tile_key < b->tile_key);
    return b->prio - a->prio;
}

static void world_entity_spots_and_overlay(WorldEntities* e, WorldGl* gl, const WorldViewEntity* v, int idx, float x, float y, float ground,
                                           float height, uint16_t yaw, uint64_t now, WorldOverlayAnchor* anchors, int* anchor_n, int cap) {
    for (int slot = 0; slot < WORLD_VIEW_SPOTS; slot++) {
        const WorldViewSpot* vs = &v->spot[slot];
        uint64_t spot_start = (uint64_t)vs->tick * WORLD_CLIENT_TICKS_PER_GAME_TICK + vs->delay;
        if (!vs->spot || now < spot_start) continue;
        WorldEntityLook sl;
        memset(&sl, 0, sizeof(sl));
        sl.kind = WORLD_VIEW_SPOT, sl.npc = (uint16_t)(vs->spot - 1);
        WorldEntityVisual* sv = world_entity_visual(e, &sl);
        uint32_t dur = sv->anim.frame_count ? sv->anim.cycle : WORLD_CLIENT_TICKS_PER_GAME_TICK;
        if (now - spot_start < dur) {
            sv->last_drawn = e->draw_pass;
            const WorldGpuMesh* spot_mesh;
            int frame = sv->anim.frame_count ? world_seq_frame_at(sv->anim.delays, sv->anim.frame_count, sv->anim.cycle, now - spot_start) : 0;
            WorldDraw sd = world_entity_frame(e, sv, frame, &spot_mesh);
            world_gl_draw(gl, spot_mesh, world_packed_matrix(x, ground + vs->height / 128.0f, y, yaw), sd);
        }
    }
    int overlay = (v->bar_cycle && now < (uint64_t)v->bar_cycle + WORLD_BAR_CYCLES) || v->overhead_prayer >= 0 || v->skulled;
    for (int h = 0; h < WORLD_VIEW_SPLATS; h++)
        overlay |= v->splat[h].cycle && now >= v->splat[h].cycle && now < (uint64_t)v->splat[h].cycle + WORLD_SPLAT_CYCLES;
    if (!overlay) return;
    if (*anchor_n == cap) {
        fprintf(stderr, "world_entities_draw: more than %d overlay anchors\n", cap);
        abort();
    }
    anchors[(*anchor_n)++] = (WorldOverlayAnchor){x, y, ground, height, idx};
}

/* Cheap active-sequence check for player culling priority without baking or evicting visuals. */
static int world_entities_player_has_seq(const WorldEntities* e, const WorldViewEntity* v, uint64_t now, uint64_t tick_start) {
    if (!v->seq_n) return 0;
    WorldEntityLook look;
    memset(&look, 0, sizeof(look));
    look.kind = WORLD_VIEW_PLAYER;
    look.pose = WORLD_POSE_SEQ;
    memcpy(look.worn, v->worn, sizeof(look.worn));
    const WorldEntityVisual* cur = NULL;
    uint64_t cur_start = 0;
    int32_t cur_seq = -1;
    int uncached = 0;
    uint64_t uncached_start = 0;
    for (int k = 0; k < v->seq_n; k++) {
        uint64_t start = v->seq_cycle[k];
        if (start > now) break;
        if (v->seq[k] < 0) {
            cur = NULL, cur_seq = -1, uncached = 0;
            continue;
        }
        if (cur && v->seq[k] == cur_seq && start < cur_start + cur->anim.cycle) {
            const WorldEntityAnim* a = &cur->anim;
            if (a->restart == 1) cur_start = start;
            if (a->restart == 2 && start - cur_start >= a->pass) cur_start = start - a->loop_at - (start - cur_start - a->pass) % (a->pass - a->loop_at);
            continue;
        }
        look.seq = (int16_t)v->seq[k];
        int idx = e->visual_ht ? world_entity_visual_find_slot(e, &look, NULL) : -1;
        if (idx < 0) {
            uncached = 1, uncached_start = start;
            continue;
        }
        const WorldEntityVisual* sv = &e->visuals[idx];
        if (!cur || start >= cur_start + cur->anim.cycle || sv->anim.priority >= cur->anim.priority)
            cur = sv, cur_start = start, cur_seq = v->seq[k], uncached = 0;
    }
    if (uncached && now - uncached_start < WORLD_CLIENT_TICKS_PER_GAME_TICK * 4) return 1;
    if (!cur || !cur->anim.frame_count || now - cur_start >= cur->anim.cycle) return 0;
    if (cur->anim.postanim == 1 && v->pose != WORLD_POSE_IDLE && cur_start < tick_start) return 0;
    return 1;
}

/* Draws every entity whose square is resident; entities on squares still streaming in wait for their terrain. Movement
   interpolates from prev_tile to tile over the game tick and the model turns toward orient; a requested seq plays over the pose.
   Players render front-to-back with a 5-per-tile cap (Scene.newGameObject) and per-player stencil masking so stacked characters
   never Z-fight or clip through the top character while moving/animating silhouettes still peek out cleanly behind them. */
static int world_entities_draw(WorldEntities* e, WorldGl* gl, const WorldStream* s, const WorldViewEntity* list, int n, const WorldViewProjectile* proj,
                               int proj_n, int max_level, uint32_t follow, WorldViewClock clock, const WorldViewVars* vars, WorldOverlayAnchor* anchors,
                               int cap) {
    e->draw_pass++;
    uint64_t tick_start = (uint64_t)clock.tick * WORLD_CLIENT_TICKS_PER_GAME_TICK;
    uint32_t into = (uint32_t)(clock.frac * WORLD_CLIENT_TICKS_PER_GAME_TICK);
    uint64_t now = tick_start + into;
    int anchor_n = 0;
    if (n > e->at_cap) e->at_cap = n, e->at = realloc(e->at, sizeof(WorldDrawnAt) * (size_t)n);

    Matrix inv_v = MatrixInvert(gl->view);
    float cam_x = inv_v.m12, cam_y = inv_v.m13, cam_z = inv_v.m14;
    int pcount = 0;

    for (int i = 0; i < n; i++) {
        const WorldViewEntity* v = &list[i];
        int plane = (int)osrs_world_tile_plane(v->tile);
        e->at[i].plane = -1;
        if (plane > max_level) continue;
        if (v->kind == WORLD_VIEW_PLAYER) {
            float half = 0.5f;
            float f = clock.frac;
            float px = (float)osrs_world_tile_x(v->prev_tile), py = (float)osrs_world_tile_y(v->prev_tile);
            float tx = (float)osrs_world_tile_x(v->tile), ty = (float)osrs_world_tile_y(v->tile);
            if (fabsf(tx - px) > 2 || fabsf(ty - py) > 2) px = tx, py = ty;
            float x = px + (tx - px) * f + half, y = py + (ty - py) * f + half;
            const WorldRegionBake* b = world_stream_region(s, (int)x, (int)y);
            if (!b) continue;
            float ground = world_bake_ground(b, x, y, plane);
            if (pcount == e->pdraw_cap) {
                e->pdraw_cap = e->pdraw_cap ? e->pdraw_cap * 2 : 64;
                e->pdraw = realloc(e->pdraw, sizeof(WorldPlayerDraw) * (size_t)e->pdraw_cap);
                e->pkept = realloc(e->pkept, (size_t)e->pdraw_cap);
            }
            int tix = (int)x, tiy = (int)y;
            float tile_g = (x == tix + 0.5f && y == tiy + 0.5f) ? ground : world_bake_ground(b, tix + 0.5f, tiy + 0.5f, plane);
            float dx = (tix + 0.5f) - cam_x, dy = tile_g - cam_y, dz = -(tiy + 0.5f) - cam_z;
            int has_seq = world_entities_player_has_seq(e, v, now, tick_start);
            int prio = (v->id == follow ? (1 << 22) : 0) | (has_seq ? (1 << 21) : 0) | (v->pose != WORLD_POSE_IDLE ? (1 << 20) : 0) | (int)(v->id & 0xFFFFF);
            uint32_t tk = osrs_world_pack_tile((uint32_t)tix, (uint32_t)tiy, (uint32_t)plane);
            e->pdraw[pcount++] = (WorldPlayerDraw){i, plane, tk, prio, dx * dx + dy * dy + dz * dz, x, y, ground, 0.0f, 0};
            continue;
        }

        WorldEntityLook look;
        memset(&look, 0, sizeof(look));
        look.kind = v->kind, look.pose = v->pose;
        if (v->kind == WORLD_VIEW_NPC) look.npc = v->npc, look.shown = world_entities_npc_shown(e, s, vars, v->npc);
        if (v->kind == WORLD_VIEW_OBJ) look.obj = world_entity_source_obj_shown(e->src, v->obj, v->count), look.pose = WORLD_POSE_IDLE;
        uint64_t t = now + v->phase, start = 0;
        WorldEntityVisual* vis = world_entities_seq(e, v, &look, now, tick_start, &start);
        if (vis) t = now - start;
        else vis = world_entity_visual(e, &look);
        vis->last_drawn = e->draw_pass;
        float half = vis->anim.size * 0.5f;
        float f = clock.frac;
        float px = (float)osrs_world_tile_x(v->prev_tile), py = (float)osrs_world_tile_y(v->prev_tile);
        float tx = (float)osrs_world_tile_x(v->tile), ty = (float)osrs_world_tile_y(v->tile);
        if (fabsf(tx - px) > 2 || fabsf(ty - py) > 2) px = tx, py = ty;
        float x = px + (tx - px) * f + half, y = py + (ty - py) * f + half;
        const WorldRegionBake* b = world_stream_region(s, (int)x, (int)y);
        if (!b) continue;
        e->at[i] = (WorldDrawnAt){x, y, plane};
        int k = vis->anim.frame_count ? world_anim_frame_at(&vis->anim, t) : 0;
        const WorldGpuMesh* mesh;
        WorldDraw d = world_entity_frame(e, vis, k, &mesh);
        float ground = world_bake_ground(b, x, y, plane);
        uint16_t yaw = world_view_turn(v->rot, v->orient, into);
        Matrix model = world_packed_matrix(x, ground, y, yaw);
        world_gl_draw(gl, mesh, model, d);
        world_entity_spots_and_overlay(e, gl, v, i, x, y, ground, vis->anim.height, yaw, now, anchors, &anchor_n, cap);
    }

    if (pcount > 0) {
        qsort(e->pdraw, (size_t)pcount, sizeof(WorldPlayerDraw), world_player_draw_cmp);
        uint32_t need = (uint32_t)pcount * 2u;
        uint32_t tk_cap = 2048u;
        while (tk_cap < need) tk_cap <<= 1;
        if (tk_cap > e->tk_cap) {
            uint32_t* nk = (uint32_t*)realloc(e->tk_keys, sizeof(uint32_t) * (size_t)tk_cap);
            uint8_t* nc = (uint8_t*)realloc(e->tk_cnt, (size_t)tk_cap);
            if (!nk || !nc) {
                fprintf(stderr, "world_entities_draw: tile hash allocation failed (cap=%u)\n", tk_cap);
                abort();
            }
            e->tk_keys = nk;
            e->tk_cnt = nc;
            e->tk_cap = tk_cap;
        }
        memset(e->tk_cnt, 0, (size_t)tk_cap);
        memset(e->pkept, 0, (size_t)pcount);

        glClearStencil(0);
        glClear(GL_STENCIL_BUFFER_BIT);
        glEnable(GL_STENCIL_TEST);
        glStencilMask(0xFF);
        uint32_t tk_mask = tk_cap - 1u;
        for (int p = 0; p < pcount; p++) {
            WorldPlayerDraw* pd = &e->pdraw[p];
            uint32_t k = pd->tile_key;
            uint32_t slot = world_hash_u32(k) & tk_mask;
            while (e->tk_cnt[slot] && e->tk_keys[slot] != k) slot = (slot + 1u) & tk_mask;
            if (!e->tk_cnt[slot]) e->tk_keys[slot] = k;
            if (e->tk_cnt[slot] >= 5) continue;
            e->tk_cnt[slot]++;
            e->pkept[p] = 1;

            int idx = pd->idx;
            const WorldViewEntity* v = &list[idx];
            WorldEntityLook look;
            memset(&look, 0, sizeof(look));
            look.kind = WORLD_VIEW_PLAYER;
            look.pose = v->pose;
            memcpy(look.worn, v->worn, sizeof(look.worn));
            uint64_t t = now + v->phase, start = 0;
            WorldEntityVisual* vis = world_entities_seq(e, v, &look, now, tick_start, &start);
            if (vis) t = now - start;
            else vis = world_entity_visual(e, &look);
            vis->last_drawn = e->draw_pass;
            e->at[idx] = (WorldDrawnAt){pd->x, pd->y, pd->plane};
            int frame = vis->anim.frame_count ? world_anim_frame_at(&vis->anim, t) : 0;
            const WorldGpuMesh* mesh;
            WorldDraw d = world_entity_frame(e, vis, frame, &mesh);
            uint16_t yaw = world_view_turn(v->rot, v->orient, into);
            Matrix model = world_packed_matrix(pd->x, pd->ground, pd->y, yaw);
            pd->height = vis->anim.height;
            pd->yaw = yaw;

            glStencilFunc(GL_EQUAL, 0, 0xFF);
            glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
            world_gl_draw(gl, mesh, model, d);
            glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            glDepthMask(GL_FALSE);
            glDepthFunc(GL_LEQUAL);
            glStencilFunc(GL_EQUAL, 0, 0xFF);
            glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
            world_gl_range(gl, mesh, model, d.opaque);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glDepthMask(GL_TRUE);
        }
        glDisable(GL_STENCIL_TEST);
        for (int p = 0; p < pcount; p++) {
            if (!e->pkept[p]) continue;
            const WorldPlayerDraw* pd = &e->pdraw[p];
            world_entity_spots_and_overlay(e, gl, &list[pd->idx], pd->idx, pd->x, pd->y, pd->ground, pd->height, pd->yaw, now, anchors, &anchor_n, cap);
        }
    }
    world_flights_draw(e, gl, s, list, n, proj, proj_n, max_level, now);
    return anchor_n;
}

#endif
