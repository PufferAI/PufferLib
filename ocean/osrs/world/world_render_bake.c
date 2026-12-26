#include <time.h>

#include "world_render_api.h"
#include "gen/weapon_poses_generated.h"
#include "../cache/osrs_scene_bake.h"
#include "world_cache.h"
#include "../cache/osrs_cache_interfaces.h"
#include "../cache/osrs_cache_item_icon.h"
#include "../cache/osrs_cache_seq.h"
#include "../osrs_anim.h"

_Static_assert((int)WORLD_LEVELS == (int)MAP_PLANES && (int)WORLD_SQUARE == (int)MAP_REGION, "render levels are map planes, squares are map regions");
_Static_assert((int)WORLD_ATLAS_COLUMNS == (int)ATLAS_COLUMNS && (int)WORLD_ATLAS_CELL == (int)ATLAS_CELL, "atlas layout constants match");

enum { CACHE_CONFIG_VARBIT = 14, WORLD_NONE_LOC = 0xFFFF };

struct OsrsCacheHandle {
    OsrsCache* cache;
    GamevalTable seq_names, loc_names;
    IconSource icons;
    int icons_open;
    CacheGroup obj_files, loc_files, npc_files;
    int32_t* area_sprite;
    int area_count;
    WorldVarbit* varbits;
    int varbit_count;
};

static void world_vertex_reserve(WorldVertexBuf* b, uint32_t extra) {
    if (b->count + extra <= b->capacity) return;
    uint32_t cap = b->capacity ? b->capacity : 1u << 14;
    while (cap < b->count + extra) cap *= 2;
    b->v = realloc(b->v, sizeof(WorldVertex) * cap);
    assert(b->v);
    b->capacity = cap;
}

static int16_t world_pack_coord(float units) {
    long q = lroundf(units);
    if (q < INT16_MIN || q > INT16_MAX) {
        fprintf(stderr, "world_pack_coord: %ld outside int16, a model or region exceeds the packed range\n", q);
        abort();
    }
    return (int16_t)q;
}

/* Appends the triangles of a Soup (tile-unit floats, z = -north) whose alpha pass matches, relative to tile (ox, oy). */
static WorldRange world_pack_pass(WorldVertexBuf* out, const Soup* s, int ox, int oy, int alpha_pass) {
    WorldRange r = {out->count, 0};
    world_vertex_reserve(out, (uint32_t)s->count);
    for (int t = 0; t + 2 < s->count; t += 3) {
        if ((s->rgba[t * 4 + 3] != 255) != alpha_pass) continue;
        for (int i = t; i < t + 3; i++) {
            WorldVertex* v = &out->v[out->count++];
            v->x = world_pack_coord((s->xyz[i * 3] - (float)ox) * 128.0f);
            v->y = world_pack_coord(s->xyz[i * 3 + 1] * 128.0f);
            v->z = world_pack_coord((-s->xyz[i * 3 + 2] - (float)oy) * 128.0f);
            v->pad = 0;
            memcpy(v->rgba, &s->rgba[i * 4], 4);
            v->u = (uint16_t)lroundf(s->uv[i * 2] * 65535.0f);
            v->v = (uint16_t)lroundf(s->uv[i * 2 + 1] * 65535.0f);
        }
    }
    r.count = out->count - r.first;
    return r;
}

/* Packs a Soup as an opaque range followed by its alpha range: model alpha faces draw after every opaque face. */
static WorldDraw world_pack_draw(WorldVertexBuf* out, const Soup* s, int ox, int oy) {
    WorldDraw d;
    d.opaque = world_pack_pass(out, s, ox, oy, 0);
    d.alpha = world_pack_pass(out, s, ox, oy, 1);
    return d;
}

static void soup_free(Soup* s) {
    free(s->xyz); free(s->rgba); free(s->uv);
    *s = (Soup){0};
}

/* A seq baked once (ocean/osrs/cache/osrs_cache_seq.h) as frames the shared appliers of osrs_anim.h play: skeleton transforms with their
   base, or a Maya seq's bind model vertices per keyframe (pointing into bake). delays: client cycles per frame, at least 1. */
typedef struct {
    int id;
    BakedSeq bake;
    int frame_count;
    uint16_t* delays;
    AnimFrameData* frames;
    const AnimFrameBase** bases;
    AnimFrameBase* base_pool;
    int base_count;
    uint32_t cycle, loop_at, play;
    int priority, postanim, restart;
} WorldSeq;

/* Loads seq id posing bind (a Maya seq poses no frames without one: locs). */
static void world_seq_load(OsrsCache* cache, const CacheGroup* seq_files, SkeletonSet* skeletons, int id, const Model* bind, WorldSeq* out) {
    *out = (WorldSeq){.id = id, .bake = seq_bake(cache, seq_files, id, skeletons, bind, 128, 128)};
    const SeqDef* def = &out->bake.def;
    out->priority = def->priority, out->postanim = def->walk_flag, out->restart = def->restart;
    int n = out->frame_count = def->frame_count;
    out->delays = malloc(sizeof(uint16_t) * (size_t)(n + 1));
    out->frames = calloc((size_t)n + 1, sizeof(AnimFrameData));
    out->bases = calloc((size_t)n + 1, sizeof(AnimFrameBase*));
    out->base_pool = calloc((size_t)n + 1, sizeof(AnimFrameBase));
    for (int k = 0; k < n; k++) {
        AnimFrameData* d = &out->frames[k];
        if (def->maya >= 0) {
            out->delays[k] = 1;
            *d = (AnimFrameData){.kind = ANIM_FRAME_MAYA_BAKED, .maya_vertex_count = (uint16_t)out->bake.vertex_count,
                                 .maya_vertices = out->bake.maya + (size_t)k * (size_t)out->bake.vertex_count * 3};
            out->cycle += 1;
            continue;
        }
        const Frame* f = &out->bake.frames[k];
        out->delays[k] = (uint16_t)(def->delays[k] > 0 ? def->delays[k] : 1);
        out->cycle += out->delays[k];
        int b = 0;
        while (b < out->base_count && out->base_pool[b].base_id != f->skeleton) b++;
        if (b == out->base_count) {
            const Skeleton* sk = &skeletons->by_id[f->skeleton];
            out->base_pool[out->base_count++] = (AnimFrameBase){.base_id = (uint16_t)f->skeleton, .slot_count = (uint8_t)sk->count,
                                                                .types = (uint8_t*)sk->types, .map_lengths = (uint8_t*)sk->label_counts,
                                                                .frame_maps = (uint8_t**)sk->labels};
        }
        out->bases[k] = &out->base_pool[b];
        *d = (AnimFrameData){.kind = ANIM_FRAME_LEGACY, .framebase_id = (uint16_t)f->skeleton, .transform_count = (uint8_t)f->count,
                             .transforms = malloc(sizeof(AnimTransform) * (size_t)(f->count + 1))};
        for (int t = 0; t < f->count; t++) d->transforms[t] = (AnimTransform){f->slot[t], f->dx[t], f->dy[t], f->dz[t]};
    }
    out->play = out->cycle;
    if (def->frame_step >= 1 && def->frame_step <= n) {
        for (int k = 0; k < n - def->frame_step; k++) out->loop_at += out->delays[k];
        if (def->max_loops > 1) out->play += (uint32_t)(def->max_loops - 1) * (out->cycle - out->loop_at);
    }
}

static void world_seq_free(WorldSeq* q) {
    for (int k = 0; k < q->frame_count; k++) free(q->frames[k].transforms);
    free(q->delays), free(q->frames), free(q->bases), free(q->base_pool);
    baked_seq_free(&q->bake);
    *q = (WorldSeq){0};
}

/* Poses m in place with frame k through the shared appliers (skeleton transforms, face transparency by face skin, or Maya vertices).
   anim_init_trig() runs in world_cache_open. */
static void world_seq_pose(Model* m, const WorldSeq* q, int k) {
    int n = m->vertex_count;
    int16_t* base = malloc(sizeof(int16_t) * 3 * (size_t)(n + 1));
    for (int v = 0; v < n; v++) {
        base[v * 3] = world_pack_coord((float)m->x[v]);
        base[v * 3 + 1] = world_pack_coord((float)m->y[v]);
        base[v * 3 + 2] = world_pack_coord((float)m->z[v]);
    }
    AnimModelState* st = anim_model_state_create_with_face_alpha(m->vertex_skins, n, m->has_face_skins ? m->face_skins : NULL,
                                                                 (const uint8_t*)m->alphas, m->face_count);
    if (q->frames[k].kind == ANIM_FRAME_MAYA_BAKED) anim_apply_maya_baked_frame(st, &q->frames[k]);
    else anim_apply_frame(st, base, &q->frames[k], q->bases[k]);
    for (int v = 0; v < n; v++) m->x[v] = st->verts[v * 3], m->y[v] = st->verts[v * 3 + 1], m->z[v] = st->verts[v * 3 + 2];
    if (st->face_alphas) memcpy(m->alphas, st->face_alphas, (size_t)m->face_count);
    anim_model_state_free(st);
    free(base);
}

typedef struct {
    const WorldSeq* seq;
    int frame;
} WorldSeqPose;

static void world_pose_apply(Model* m, const void* ctx) {
    const WorldSeqPose* p = ctx;
    world_seq_pose(m, p->seq, p->frame);
}

OsrsCacheHandle* world_cache_open(const char* dir, uint64_t cache_hash) {
    OsrsCacheHandle* h = calloc(1, sizeof(*h));
    if (!h) {
        fprintf(stderr, "world_cache_open: cannot allocate cache handle\n");
        exit(1);
    }
    h->cache = osrs_world_open_cache(dir, cache_hash);
    int indexes[] = {CACHE_INDEX_ANIMS, CACHE_INDEX_BASES, CACHE_INDEX_CONFIGS, CACHE_INDEX_INTERFACES, CACHE_INDEX_MAPS,
                     CACHE_INDEX_MODELS, CACHE_INDEX_SPRITES, CACHE_INDEX_TEXTURES, CACHE_INDEX_GAMEVAL, CACHE_INDEX_MAYA};
    for (size_t i = 0; i < sizeof(indexes) / sizeof(*indexes); i++) cache_index(h->cache, indexes[i]);
    anim_init_trig();
    h->seq_names = gameval_load(h->cache, GAMEVAL_ANIMATIONS);
    h->loc_names = gameval_load(h->cache, GAMEVAL_OBJECTS);
    h->obj_files = cache_read_group(h->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    h->loc_files = cache_read_group(h->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_LOC);
    h->npc_files = cache_read_group(h->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    CacheGroup areas = cache_read_group(h->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_AREA);
    if (areas.file_count > 0) {
        h->area_count = areas.file_ids[areas.file_count - 1] + 1;
        h->area_sprite = malloc(sizeof(int32_t) * (size_t)h->area_count);
        for (int i = 0; i < h->area_count; i++) h->area_sprite[i] = -1;
        for (int i = 0; i < areas.file_count; i++) h->area_sprite[areas.file_ids[i]] = area_minimap_sprite(&areas.files[i]);
    }
    cache_group_free(&areas);
    h->varbits = world_cache_varbits(h, &h->varbit_count);
    return h;
}

void world_cache_close(OsrsCacheHandle* h) {
    if (!h) return;
    if (h->icons_open) icon_source_free(&h->icons);
    free(h->varbits);
    free(h->area_sprite);
    cache_group_free(&h->obj_files);
    cache_group_free(&h->loc_files);
    cache_group_free(&h->npc_files);
    gameval_table_free(&h->seq_names);
    gameval_table_free(&h->loc_names);
    osrs_cache_close(h->cache);
    free(h);
}

static void world_copy_str(char* dst, size_t cap, const char* src) {
    if (!src) { dst[0] = 0; return; }
    snprintf(dst, cap, "%s", src);
}

void world_cache_obj_name(OsrsCacheHandle* h, int obj, char out[128]) {
    const CacheFile* f = cache_group_file(&h->obj_files, obj);
    assert(f);
    ItemDef d = item_decode(f);
    memcpy(out, d.name, sizeof(d.name));
}

void world_cache_loc_info(OsrsCacheHandle* h, int loc_id, WorldCacheLocInfo* out) {
    memset(out, 0, sizeof(*out));
    out->size_x = out->size_y = 1;
    const CacheFile* f = cache_group_file(&h->loc_files, loc_id);
    if (!f) return;
    LocDef d = loc_decode(f);
    world_copy_str(out->name, sizeof(out->name), d.name);
    for (int i = 0; i < 5; i++) world_copy_str(out->ops[i], sizeof(out->ops[i]), d.ops[i]);
    out->size_x = (uint8_t)(d.size_x > 0 ? d.size_x : 1);
    out->size_y = (uint8_t)(d.size_y > 0 ? d.size_y : 1);
    out->interactive = (uint8_t)(d.interactive > 0 ? 1 : 0);
}

void world_cache_npc_info(OsrsCacheHandle* h, int npc_id, WorldCacheNpcInfo* out) {
    memset(out, 0, sizeof(*out));
    out->size = 1;
    const CacheFile* f = cache_group_file(&h->npc_files, npc_id);
    if (!f) return;
    NpcDef d = npc_decode(f);
    world_copy_str(out->name, sizeof(out->name), d.name);
    for (int i = 0; i < 5; i++) world_copy_str(out->ops[i], sizeof(out->ops[i]), d.ops[i]);
    out->combat_level = (int16_t)d.combat_level;
    out->size = (uint8_t)(d.size > 0 ? d.size : 1);
}

int world_cache_npc_resolve(OsrsCacheHandle* h, int npc_id, const WorldViewVars* vars) {
    const CacheFile* f = cache_group_file(&h->npc_files, npc_id);
    if (!f) return -1;
    NpcDef d = npc_decode(f);
    if (!d.multi_count) return npc_id;
    int32_t val = -1;
    if (vars && vars->varp) {
        if (d.multi_varbit >= 0) {
            assert(d.multi_varbit < h->varbit_count);
            WorldVarbit vb = h->varbits[d.multi_varbit];
            val = world_varbit_value(vb, vars->varp(vars->ctx, vb.varp));
        } else if (d.multi_varp >= 0) {
            val = vars->varp(vars->ctx, (uint32_t)d.multi_varp);
        }
    }
    int v = world_multi_variant(val, d.multi_count + 1);
    int id = v < d.multi_count
        ? (d.multi_ids[2 * v] << 8 | d.multi_ids[2 * v + 1])
        : (d.multi_fallback ? (d.multi_fallback[0] << 8 | d.multi_fallback[1]) : 0xFFFF);
    return id == 0xFFFF ? -1 : id;
}

void world_cache_obj_info(OsrsCacheHandle* h, int obj_id, WorldCacheObjInfo* out) {
    memset(out, 0, sizeof(*out));
    const CacheFile* f = cache_group_file(&h->obj_files, obj_id);
    if (!f) return;
    ItemDef d = item_decode(f);
    memcpy(out->name, d.name, sizeof(out->name));
    for (int i = 0; i < 5; i++) {
        world_copy_str(out->iops[i], sizeof(out->iops[i]), d.iops[i]);
        world_copy_str(out->ops[i], sizeof(out->ops[i]), d.ops[i]);
    }
}

void* world_cache_raw(OsrsCacheHandle* h) { return h->cache; }

WorldVarbit* world_cache_varbits(OsrsCacheHandle* h, int* count) {
    if (h->varbits) {
        *count = h->varbit_count;
        WorldVarbit* out = malloc(sizeof(WorldVarbit) * (size_t)h->varbit_count);
        if (!out) abort();
        memcpy(out, h->varbits, sizeof(WorldVarbit) * (size_t)h->varbit_count);
        return out;
    }
    CacheGroup g = cache_read_group(h->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_VARBIT);
    *count = g.file_ids[g.file_count - 1] + 1;
    WorldVarbit* out = calloc((size_t)*count, sizeof(WorldVarbit));
    for (int i = 0; i < g.file_count; i++) {
        CacheBuf b = {g.files[i].data, g.files[i].data + g.files[i].size};
        for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
            assert(op == 1);
            out[g.file_ids[i]].varp = cache_u16(&b);
            out[g.file_ids[i]].lsb = cache_u8(&b);
            out[g.file_ids[i]].msb = cache_u8(&b);
        }
    }
    cache_group_free(&g);
    return out;
}

int world_cache_sprite_id(OsrsCacheHandle* h, const char* name) {
    int id = cache_find_group(h->cache, CACHE_INDEX_SPRITES, name);
    if (id < 0) {
        fprintf(stderr, "world_cache_sprite_id: no sprite named %s\n", name);
        abort();
    }
    return id;
}

uint32_t* world_cache_sprite(OsrsCacheHandle* h, int id, int frame, int* width, int* height) {
    CacheFile f = cache_read_container(h->cache, CACHE_INDEX_SPRITES, id);
    assert(f.data);
    SpriteGroup g = sprite_group_decode(f.data, f.size, 1.0, SPRITE_ALPHA_CHANNEL);
    assert(frame < g.count);
    SpriteFrame* fr = &g.frames[frame];
    *width = fr->width, *height = fr->height;
    uint32_t* out = fr->pixels;
    fr->pixels = NULL;
    sprite_group_free(&g);
    free(f.data);
    return out;
}

uint32_t* world_cache_item_icon(OsrsCacheHandle* h, int obj, int quantity, int* width, int* height) {
    if (!h->icons_open) h->icons = icon_source_open(h->cache), h->icons_open = 1;
    int32_t px[ICON_W * ICON_H];
    IconResult drawn = icon_render(&h->icons, obj, quantity, 1, ICON_SHADOW, ICON_PLAIN, px);
    assert(drawn == ICON_DRAWN);
    uint32_t* rgba = malloc(sizeof(uint32_t) * ICON_W * ICON_H);
    for (int k = 0; k < ICON_W * ICON_H; k++)
        rgba[k] = px[k] ? 0xFF000000u | (uint32_t)(px[k] >> 16 & 0xFF) | (uint32_t)(px[k] & 0xFF00) | (uint32_t)(px[k] & 0xFF) << 16 : 0;
    *width = ICON_W, *height = ICON_H;
    return rgba;
}

int world_cache_seq_id(OsrsCacheHandle* h, const char* name) {
    for (int i = 0; i < h->seq_names.limit; i++)
        if (h->seq_names.names[i] && !strcmp(h->seq_names.names[i], name)) return i;
    fprintf(stderr, "world_cache_seq_id: no animation named %s\n", name);
    abort();
}

const char* world_cache_loc_name(OsrsCacheHandle* h, int loc) { return gameval_name(&h->loc_names, loc); }

const char* world_cache_seq_name(OsrsCacheHandle* h, int seq) { return gameval_name(&h->seq_names, seq); }

enum { WORLD_BAKER_GRIDS = 4 };

typedef struct {
    MapGrid grid;
    int rx, ry;
    uint32_t key, use;
} WorldBakerGrid;

struct WorldBaker {
    OsrsCache* cache;
    const int32_t* area_sprite;
    int area_count;
    Defs defs;
    CacheGroup seq_files;
    SkeletonSet skeletons;
    WorldSeq* seqs;
    int seq_count, seq_cap;
    Soup scratch;
    WorldBakerGrid grids[WORLD_BAKER_GRIDS];
    uint32_t grid_use;
};

WorldBaker* world_baker_new(OsrsCacheHandle* cache) {
    WorldBaker* b = calloc(1, sizeof(WorldBaker));
    b->cache = cache->cache;
    b->area_sprite = cache->area_sprite;
    b->area_count = cache->area_count;
    b->defs = (Defs){.cache = cache->cache};
    defs_load_floors(&b->defs);
    b->seq_files = cache_read_group(cache->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_SEQ);
    b->skeletons = skeleton_set_create(cache->cache);
    for (int i = 0; i < WORLD_BAKER_GRIDS; i++) b->grids[i].rx = -1;
    return b;
}

void world_baker_free(WorldBaker* b) {
    if (!b) return;
    for (int i = 0; i < b->seq_count; i++) world_seq_free(&b->seqs[i]);
    free(b->seqs);
    for (int i = 0; i < WORLD_BAKER_GRIDS; i++)
        if (b->grids[i].rx >= 0) map_free(&b->grids[i].grid);
    soup_free(&b->scratch);
    skeleton_set_free(&b->skeletons);
    cache_group_free(&b->seq_files);
    defs_free(&b->defs);
    free(b);
}

static const WorldSeq* world_baker_seq(WorldBaker* b, int id) {
    for (int i = 0; i < b->seq_count; i++)
        if (b->seqs[i].id == id) return &b->seqs[i];
    if (b->seq_count == b->seq_cap) {
        b->seq_cap = b->seq_cap ? b->seq_cap * 2 : 64;
        b->seqs = realloc(b->seqs, sizeof(WorldSeq) * (size_t)b->seq_cap);
    }
    world_seq_load(b->cache, &b->seq_files, &b->skeletons, id, NULL, &b->seqs[b->seq_count]);
    return &b->seqs[b->seq_count++];
}

static void world_baker_reset(WorldBaker* b) {
    for (int i = 0; i < b->seq_count; i++) world_seq_free(&b->seqs[i]);
    b->seq_count = 0;
    defs_release_models(&b->defs);
}

/* Growable frame table shared by region dyn frames and single placements. */
typedef struct {
    WorldVertexBuf* verts;
    WorldDraw** frames;
    uint16_t** delays;
    uint32_t* total;
    uint32_t* cap;
} WorldFrameSink;

/* Emits every frame of def at loc into the sink (one unposed frame when def does not animate). Returns the frame count, cycle in *cycle. */
static int world_emit_frames(WorldBaker* b, Scene* s, const MapLoc* loc, const LocDef* def, int boundary, int ox, int oy,
                             WorldFrameSink* fs, uint32_t* cycle) {
    const WorldSeq* seq = def->animation_id >= 0 ? world_baker_seq(b, def->animation_id) : NULL;
    int posed = seq && seq->frame_count;
    int frames = posed ? seq->frame_count : 1;
    if (*fs->total + (uint32_t)frames > *fs->cap) {
        while (*fs->total + (uint32_t)frames > *fs->cap) *fs->cap = *fs->cap ? *fs->cap * 2 : 1024;
        *fs->frames = realloc(*fs->frames, sizeof(WorldDraw) * *fs->cap);
        *fs->delays = realloc(*fs->delays, sizeof(uint16_t) * *fs->cap);
    }
    for (int k = 0; k < frames; k++) {
        WorldSeqPose pose = {seq, k};
        SceneLocAnim anim = {world_pose_apply, &pose};
        b->scratch.count = 0;
        scene_emit_loc(s, &b->scratch, loc, def, boundary, posed ? &anim : NULL);
        (*fs->frames)[*fs->total] = world_pack_draw(fs->verts, &b->scratch, ox, oy);
        (*fs->delays)[(*fs->total)++] = posed ? seq->delays[k] : 1;
    }
    *cycle = posed ? seq->cycle : 1;
    return frames;
}

typedef struct {
    WorldBaker* baker;
    WorldRegionBake* out;
} WorldDynamicCtx;

static int loc_has_op(const LocDef* d) {
    for (int k = 0; k < 5; k++)
        if (d->ops[k]) return 1;
    return 0;
}

/* Takes placements the sim can change (an op or a multiloc: the world.bin interactive set) and animated ones. A multiloc
   records every variant's loc, the default last (client LocType.transform), and bakes none: a farming patch has 257. */
static int world_bake_dynamic(void* ctx, Scene* s, int loc_index, const LocDef* base, int level, int boundary) {
    WorldDynamicCtx* c = ctx;
    const LocDef* shown = loc_visual(&c->baker->defs, base);
    int animated = shown && shown->animation_id >= 0;
    if (!base->multi_count && !loc_has_op(base) && !animated) {
        if (shown && shown->interactive > 0 && shown->name && shown->name[0] && strcmp(shown->name, "null") != 0) {
            WorldRegionBake* out = c->out;
            const MapLoc* loc = &s->g->locs[loc_index];
            int ox = out->rx * MAP_REGION, oy = out->ry * MAP_REGION;
            int lx = s->g->base_x + loc->x - ox, ly = s->g->base_y + loc->y - oy;
            if (lx >= 0 && lx < MAP_REGION && ly >= 0 && ly < MAP_REGION) {
                int rot = loc->rotation & 3;
                int sx = (rot & 1) ? base->size_y : base->size_x;
                int sy = (rot & 1) ? base->size_x : base->size_y;
                if (sx < 1) sx = 1;
                if (sy < 1) sy = 1;
                int plane = loc->plane - ((s->g->settings[map_tile(s->g, 1, loc->x, loc->y)] & 2) ? 1 : 0);
                int h16;
                if (loc->type == 22) {
                    h16 = 6;
                } else if (loc->type <= 8) {
                    h16 = 36;
                } else {
                    int sh = shown->scale_height > 0 ? shown->scale_height : 128;
                    h16 = (int)lroundf(30.0f * (float)sh / 128.0f);
                    if ((sx >= 2 || sy >= 2) && h16 < 44) h16 = 44;
                    if (h16 < 8) h16 = 8;
                    if (h16 > 120) h16 = 120;
                }
                if (out->static_pick_count == out->static_pick_cap) {
                    uint32_t new_cap = out->static_pick_cap ? out->static_pick_cap * 2 : 512;
                    WorldStaticPickLoc* np = realloc(out->static_picks, sizeof(WorldStaticPickLoc) * new_cap);
                    if (!np) abort();
                    out->static_picks = np;
                    out->static_pick_cap = new_cap;
                }
                out->static_picks[out->static_pick_count++] = (WorldStaticPickLoc){
                    .loc_id = (uint32_t)loc->id,
                    .tile = (uint16_t)((lx << 6) | ly),
                    .level = (uint8_t)level,
                    .plane = (uint8_t)(plane < 0 ? 0xFF : plane),
                    .shape_angle = (uint8_t)((loc->type << 2) | rot),
                    .size_x = (uint8_t)(sx > 255 ? 255 : sx),
                    .size_y = (uint8_t)(sy > 255 ? 255 : sy),
                    .height_16 = (uint8_t)h16,
                };
            }
        }
        return 0;
    }
    WorldRegionBake* out = c->out;
    const MapLoc* loc = &s->g->locs[loc_index];
    int variants = base->multi_count ? base->multi_count + 1 : 1;
    if (out->variant_total + (uint32_t)variants > out->variant_cap) {
        while (out->variant_total + (uint32_t)variants > out->variant_cap) out->variant_cap = out->variant_cap ? out->variant_cap * 2 : 1024;
        out->variants = realloc(out->variants, sizeof(WorldDynVariant) * out->variant_cap);
    }
    if (out->dyn_count == out->dyn_cap) {
        out->dyn_cap = out->dyn_cap ? out->dyn_cap * 2 : 256;
        out->dyn = realloc(out->dyn, sizeof(WorldDynamicLoc) * out->dyn_cap);
    }
    int ox = out->rx * MAP_REGION, oy = out->ry * MAP_REGION;
    int wx = s->g->base_x + loc->x, wy = s->g->base_y + loc->y;
    int plane = loc->plane - ((s->g->settings[map_tile(s->g, 1, loc->x, loc->y)] & 2) ? 1 : 0);
    out->dyn[out->dyn_count++] = (WorldDynamicLoc){
        .variant_first = out->variant_total, .variant_count = (uint16_t)variants,
        .tile = (uint16_t)((wx - ox) << 6 | (wy - oy)), .phase = world_tile_hash((uint32_t)wx, (uint32_t)wy, (uint32_t)loc->plane),
        .loc_id = (uint32_t)loc->id, .multi_varbit = base->multi_varbit, .multi_varp = base->multi_varp,
        .level = (uint8_t)level, .plane = (uint8_t)(plane < 0 ? 0xFF : plane), .shape_angle = (uint8_t)(loc->type << 2 | loc->rotation),
    };
    if (base->multi_count) {
        for (int v = 0; v < variants; v++) {
            int id = v < base->multi_count ? loc_multi_id(base, v)
                : base->multi_fallback ? (base->multi_fallback[0] << 8 | base->multi_fallback[1]) : -1;
            out->variants[out->variant_total++] = (WorldDynVariant){.cycle = 1, .loc_id = id == WORLD_NONE_LOC ? -1 : id};
        }
        return 1;
    }
    WorldFrameSink fs = {&out->dyn_verts, &out->frames, &out->frame_delay, &out->frame_total, &out->frame_cap};
    WorldDynVariant* var = &out->variants[out->variant_total++];
    *var = (WorldDynVariant){.frame_first = out->frame_total, .cycle = 1, .loc_id = loc->id};
    if (shown) var->frame_count = (uint16_t)world_emit_frames(c->baker, s, loc, shown, boundary, ox, oy, &fs, &var->cycle);
    return 1;
}

static int world_dyn_cmp(const void* a, const void* b) {
    const WorldDynamicLoc *x = a, *y = b;
    uint64_t kx = world_dyn_key(x->plane, x->tile, x->loc_id, x->shape_angle), ky = world_dyn_key(y->plane, y->tile, y->loc_id, y->shape_angle);
    return kx < ky ? -1 : kx > ky;
}

static double world_clock_ms(clockid_t clock) {
    struct timespec ts;
    clock_gettime(clock, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void world_bake_grid(WorldBaker* b, int rx, int ry, MapGrid g, WorldRegionBake* out, double wall0, double cpu0);

void world_bake_region(WorldBaker* b, int rx, int ry, WorldRegionBake* out) {
    double wall0 = world_clock_ms(CLOCK_MONOTONIC), cpu0 = world_clock_ms(CLOCK_THREAD_CPUTIME_ID);
    memset(out, 0, sizeof(*out));
    out->rx = rx, out->ry = ry;
    out->present = map_square_present(b->cache, rx, ry);
    if (!out->present) return;
    world_bake_grid(b, rx, ry, map_load(b->cache, rx - 1, ry - 1, rx + 1, ry + 1), out, wall0, cpu0);
}

/* Client dynamic region copy of one 8x8 chunk: tile (x, y) to (y, 7 - x) per clockwise turn, corners likewise on 9x9, overlay shapes
   turned with it, locs by rotateObjectX/Y (size swapped on odd angles) and angle + turns. Interactive template locs (an op or a
   multiloc) are left to the sim's loc rows. The bridge setting is dropped: a house plane stands on nothing. */
static MapGrid world_house_grid(WorldBaker* b, const WorldViewHouse* h) {
    MapGrid g = map_load(b->cache, h->rx - 1, h->ry - 1, h->rx + 1, h->ry + 1);
    int trx = h->template_x >> 6, try_ = h->template_y >> 6;
    MapGrid t = map_load(b->cache, trx, try_, trx, try_ + 1);
    int tp = h->template_plane, p = h->plane;
    for (int z = 0; z < h->zone_count; z++) {
        const WorldViewHouseZone* zn = &h->zones[z];
        int sx = (h->template_x & 63) + zn->sx, sy = (h->template_y & 63) + zn->sy;
        int dx0 = MAP_REGION + zn->gx * 8, dy0 = MAP_REGION + zn->gy * 8;
        for (int x = 0; x < 9; x++)
            for (int y = 0; y < 9; y++) {
                int cx = x, cy = y;
                for (int k = 0; k < zn->turns; k++) {
                    int nx = cy, ny = 8 - cx;
                    cx = nx, cy = ny;
                }
                g.heights[map_corner(&g, p, dx0 + cx, dy0 + cy)] = t.heights[map_corner(&t, tp, sx + x, sy + y)];
                if (x == 8 || y == 8) continue;
                cx = x, cy = y;
                for (int k = 0; k < zn->turns; k++) {
                    int nx = cy, ny = 7 - cx;
                    cx = nx, cy = ny;
                }
                int src = map_tile(&t, tp, sx + x, sy + y);
                for (int q = 0; q <= p; q++) g.present[map_tile(&g, q, dx0 + cx, dy0 + cy)] = 1;
                int dst = map_tile(&g, p, dx0 + cx, dy0 + cy);
                g.settings[dst] = (uint8_t)(t.settings[src] & ~2);
                g.underlays[dst] = t.underlays[src];
                g.overlays[dst] = t.overlays[src];
                g.shapes[dst] = t.shapes[src];
                g.rotations[dst] = (uint8_t)((t.rotations[src] + zn->turns) & 3);
            }
        for (int i = 0; i < t.loc_count; i++) {
            const MapLoc* l = &t.locs[i];
            if (l->plane != tp || l->x < sx || l->x >= sx + 8 || l->y < sy || l->y >= sy + 8) continue;
            const LocDef* d = defs_loc(&b->defs, l->id);
            if (loc_has_op(d) || d->multi_count) continue;
            int lx = l->x - sx, ly = l->y - sy, w = d->size_x, len = d->size_y, ox = lx, oy = ly;
            if (l->rotation & 1) w = d->size_y, len = d->size_x;
            switch (zn->turns & 3) {
                case 1: ox = ly, oy = 7 - lx - (w - 1); break;
                case 2: ox = 7 - lx - (w - 1), oy = 7 - ly - (len - 1); break;
                case 3: ox = 7 - ly - (len - 1), oy = lx; break;
                default: break;
            }
            if (g.loc_count == g.loc_capacity) {
                g.loc_capacity = g.loc_capacity ? g.loc_capacity * 2 : 1024;
                g.locs = realloc(g.locs, sizeof(MapLoc) * (size_t)g.loc_capacity);
            }
            g.locs[g.loc_count++] = (MapLoc){.id = l->id, .x = dx0 + ox, .y = dy0 + oy, .plane = p, .type = l->type, .rotation = (l->rotation + zn->turns) & 3};
        }
    }
    map_free(&t);
    return g;
}

void world_bake_house(WorldBaker* b, const WorldViewHouse* h, WorldRegionBake* out) {
    double wall0 = world_clock_ms(CLOCK_MONOTONIC), cpu0 = world_clock_ms(CLOCK_THREAD_CPUTIME_ID);
    memset(out, 0, sizeof(*out));
    out->rx = h->rx, out->ry = h->ry, out->present = 1;
    world_bake_grid(b, h->rx, h->ry, world_house_grid(b, h), out, wall0, cpu0);
}

static void world_bake_grid(WorldBaker* b, int rx, int ry, MapGrid g, WorldRegionBake* out, double wall0, double cpu0) {
    out->static_pick_count = 0;
    size_t corners = (size_t)MAP_PLANES * (g.width + 1) * (g.height + 1);
    Scene s = {.defs = &b->defs, .g = &g, .r = {rx, ry, rx, ry}, .light = calloc(corners, sizeof(int)), .shadow = calloc(corners, 1),
             .textured_tiles = 1, .minimap = out->minimap};
    scene_shadows(&s);
    scene_light(&s);
    Soup levels[MAP_PLANES] = {{0}};
    for (int l = 0; l < MAP_PLANES; l++) {
        scene_terrain_plane(&levels[l], &s, l, l == 0 ? SCENE_TILES_ALL : SCENE_TILES_UNLINKED);
        if (l + 1 < MAP_PLANES) scene_terrain_plane(&levels[l], &s, l + 1, SCENE_TILES_LINKED);
    }
    WorldDynamicCtx ctx = {b, out};
    SceneLocSink sink = {world_bake_dynamic, &ctx};
    scene_objects(&s, (Soup* const[MAP_PLANES]){&levels[0], &levels[1], &levels[2], &levels[3]}, NULL, 0, &sink);
    qsort(out->dyn, out->dyn_count, sizeof(WorldDynamicLoc), world_dyn_cmp);
    int ox = rx * MAP_REGION, oy = ry * MAP_REGION;
    if (b->area_count > 0) {
        for (int i = 0; i < g.loc_count; i++) {
            const MapLoc* loc = &g.locs[i];
            if (loc->type != 22 || !scene_in_rect(&s, loc->x, loc->y, 0)) continue;
            const LocDef* base = defs_loc(&b->defs, loc->id);
            if (base->map_icon < 0 || base->map_icon >= b->area_count) continue;
            int32_t sp = b->area_sprite[base->map_icon];
            if (sp < 0) continue;
            if (out->map_icon_count == out->map_icon_cap) {
                out->map_icon_cap = out->map_icon_cap ? (uint16_t)(out->map_icon_cap * 2) : 32;
                out->map_icons = realloc(out->map_icons, sizeof(WorldMapIcon) * (size_t)out->map_icon_cap);
            }
            int lx = g.base_x + loc->x - ox, ly = g.base_y + loc->y - oy;
            out->map_icons[out->map_icon_count++] = (WorldMapIcon){sp, (uint8_t)lx, (uint8_t)ly, (uint8_t)scene_loc_level(&g, loc), 0};
        }
    }
    for (int l = 0; l < MAP_PLANES; l++) {
        out->level[l] = world_pack_draw(&out->verts, &levels[l], ox, oy);
        soup_free(&levels[l]);
    }
    for (int l = 0; l < MAP_PLANES; l++)
        for (int y = 0; y <= MAP_REGION; y++)
            for (int x = 0; x <= MAP_REGION; x++)
                out->height[l][y * 65 + x] = (int16_t)g.heights[map_corner(&g, l, x + MAP_REGION, y + MAP_REGION)];
    for (int p = 0; p < MAP_PLANES; p++)
        for (int y = 0; y < MAP_REGION; y++)
            for (int x = 0; x < MAP_REGION; x++)
                out->settings[p][y * MAP_REGION + x] = g.settings[map_tile(&g, p, x + MAP_REGION, y + MAP_REGION)];
    free(s.light); free(s.shadow);
    map_free(&g);
    world_baker_reset(b);
    out->wall_ms = world_clock_ms(CLOCK_MONOTONIC) - wall0;
    out->cpu_ms = world_clock_ms(CLOCK_THREAD_CPUTIME_ID) - cpu0;
}

void world_region_bake_free(WorldRegionBake* r) {
    world_region_bake_release_verts(r);
    free(r->frames); free(r->frame_delay); free(r->dyn); free(r->variants); free(r->static_picks); free(r->map_icons);
    r->frames = NULL, r->frame_delay = NULL, r->dyn = NULL, r->variants = NULL, r->static_picks = NULL, r->map_icons = NULL;
    r->frame_total = r->frame_cap = 0;
    r->variant_total = r->variant_cap = 0;
    r->dyn_count = r->dyn_cap = 0;
    r->static_pick_count = r->static_pick_cap = 0;
    r->map_icon_count = r->map_icon_cap = 0;
}

void world_bake_placement(WorldBaker* b, int loc_id, int shape_angle, int x, int y, int plane, const WorldViewHouse* house, WorldPlacementBake* out) {
    memset(out, 0, sizeof(*out));
    int rx = x >> 6, ry = y >> 6;
    uint32_t key = house ? house->key : 0;
    int slot = -1;
    for (int i = 0; i < WORLD_BAKER_GRIDS; i++)
        if (b->grids[i].rx == rx && b->grids[i].ry == ry && b->grids[i].key == key) { slot = i; break; }
    if (slot < 0) {
        slot = 0;
        for (int i = 1; i < WORLD_BAKER_GRIDS; i++)
            if (b->grids[i].rx < 0 || (b->grids[slot].rx >= 0 && b->grids[i].use < b->grids[slot].use)) slot = i;
        if (b->grids[slot].rx >= 0) map_free(&b->grids[slot].grid);
        b->grids[slot].grid = house ? world_house_grid(b, house) : map_load(b->cache, rx - 1, ry - 1, rx + 1, ry + 1);
        b->grids[slot].rx = rx, b->grids[slot].ry = ry, b->grids[slot].key = key;
    }
    b->grids[slot].use = ++b->grid_use;
    MapGrid* g = &b->grids[slot].grid;
    Scene s = {.defs = &b->defs, .g = g, .r = {rx, ry, rx, ry}};
    int lx = x - g->base_x, ly = y - g->base_y;
    int bridged = (g->settings[map_tile(g, 1, lx, ly)] & 2) && plane + 1 < MAP_PLANES;
    MapLoc loc = {.id = loc_id, .x = lx, .y = ly, .plane = plane + bridged, .type = shape_angle >> 2, .rotation = shape_angle & 3};
    out->level = scene_loc_level(g, &loc);
    const LocDef* def = loc_visual(&b->defs, defs_loc(&b->defs, loc_id));
    uint32_t total = 0, cap = 0;
    WorldFrameSink fs = {&out->verts, &out->frames, &out->frame_delay, &total, &cap};
    if (def) out->frame_count = world_emit_frames(b, &s, &loc, def, -1, rx * MAP_REGION, ry * MAP_REGION, &fs, &out->cycle);
    if (b->defs.model_decoded_count > 512) world_baker_reset(b);
}

void world_placement_bake_free(WorldPlacementBake* p) {
    free(p->verts.v); free(p->frames); free(p->frame_delay);
    *p = (WorldPlacementBake){0};
}

typedef struct {
    Model base;
    ModelShade shade;
    int width_scale, height_scale, quarter;
    WorldSeq seq;
    int size;
} WorldEntityModel;

struct WorldEntitySource {
    OsrsCache* cache;
    Defs defs;
    CacheGroup npc_files, idk_files, obj_files, seq_files, spot_files;
    SkeletonSet skeletons;
    WorldEntityModel* models;
    int count, cap;
    int* free_ids;
    int free_count;
    Soup scratch;
    int player_seq[3];
};

WorldEntitySource* world_entity_source_new(OsrsCacheHandle* cache) {
    WorldEntitySource* e = calloc(1, sizeof(WorldEntitySource));
    e->cache = cache->cache;
    e->defs = (Defs){.cache = cache->cache};
    defs_load_floors(&e->defs);
    e->npc_files = cache_read_group(e->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    e->idk_files = cache_read_group(e->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_IDK);
    e->obj_files = cache_read_group(e->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    e->seq_files = cache_read_group(e->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_SEQ);
    e->spot_files = cache_read_group(e->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_SPOTANIM);
    e->skeletons = skeleton_set_create(e->cache);
    e->player_seq[WORLD_POSE_IDLE] = world_cache_seq_id(cache, "human_ready");
    e->player_seq[WORLD_POSE_WALK] = world_cache_seq_id(cache, "human_walk_f");
    e->player_seq[WORLD_POSE_RUN] = world_cache_seq_id(cache, "human_running");
    return e;
}

void world_entity_source_free(WorldEntitySource* e) {
    if (!e) return;
    for (int i = 0; i < e->count; i++) {
        model_free(&e->models[i].base);
        model_shade_free(&e->models[i].shade);
        world_seq_free(&e->models[i].seq);
    }
    free(e->models);
    free(e->free_ids);
    soup_free(&e->scratch);
    skeleton_set_free(&e->skeletons);
    cache_group_free(&e->npc_files);
    cache_group_free(&e->idk_files);
    cache_group_free(&e->obj_files);
    cache_group_free(&e->seq_files);
    cache_group_free(&e->spot_files);
    defs_free(&e->defs);
    free(e);
}

uint32_t* world_entity_source_atlas(WorldEntitySource* src, int* width, int* height) {
    AtlasLayout a = atlas_layout(&src->defs);
    *width = a.width, *height = a.height;
    return atlas_build(&src->defs);
}

int world_entity_source_tex_anims(WorldEntitySource* src, WorldTexAnim* out, int cap) {
    int n = 0;
    for (int t = 0; t < src->defs.texture_count; t++) {
        const TextureDef* td = &src->defs.textures[t];
        if (!td->present || !td->direction || !td->speed) continue;
        assert(n < cap);
        out[n++] = (WorldTexAnim){(uint16_t)t, (uint8_t)td->direction, (uint8_t)td->speed};
    }
    return n;
}

static NpcDef world_npc_def(WorldEntitySource* e, int npc) {
    const CacheFile* file = cache_group_file(&e->npc_files, npc);
    assert(file);
    return npc_decode(file);
}

int world_entity_source_npc_multi(WorldEntitySource* e, int npc, int* varbit, int* varp, uint16_t* ids, int cap) {
    NpcDef d = world_npc_def(e, npc);
    *varbit = d.multi_varbit, *varp = d.multi_varp;
    if (!d.multi_count) return 0;
    int n = d.multi_count + 1;
    assert(n <= cap);
    for (int k = 0; k < d.multi_count; k++) ids[k] = (uint16_t)(d.multi_ids[2 * k] << 8 | d.multi_ids[2 * k + 1]);
    ids[d.multi_count] = d.multi_fallback ? (uint16_t)(d.multi_fallback[0] << 8 | d.multi_fallback[1]) : 0xFFFF;
    return n;
}

static ItemDef world_obj_def(WorldEntitySource* e, int obj) {
    const CacheFile* f = cache_group_file(&e->obj_files, obj);
    assert(f);
    return item_decode(f);
}

uint16_t world_entity_source_obj_shown(WorldEntitySource* e, int obj, uint32_t count) {
    ItemDef d = world_obj_def(e, obj);
    int shown = obj;
    for (int i = 0; i < 10 && count > 1; i++)
        if (d.count_co[i] && count >= (uint32_t)d.count_co[i]) shown = d.count_obj[i];
    return (uint16_t)shown;
}

/* NPC model from the shown multinpc variant (models, recolours, lighting, scale), size and stance from the base def (client
   NPC.definition). Returns the base def's anim for pose. */
static int world_npc_model(WorldEntitySource* e, int npc, int shown, WorldPoseKind pose, WorldEntityModel* out) {
    NpcDef base = world_npc_def(e, npc);
    NpcDef n = shown == npc ? base : shown != 0xFFFF ? world_npc_def(e, shown) : (NpcDef){0};
    *out = (WorldEntityModel){.width_scale = n.width_scale, .height_scale = n.height_scale, .size = base.size};
    int anim = pose == WORLD_POSE_RUN && base.run >= 0 ? base.run
        : (pose == WORLD_POSE_WALK || pose == WORLD_POSE_RUN) && base.walk >= 0 ? base.walk : base.idle;
    if (shown == 0xFFFF || !n.model_count) {
        model_alloc(&out->base, 0, 0, 0);
        out->shade = model_light(&out->base, 64, 850, -30, -50, -30);
        return -1;
    }
    out->base = build_merged(&e->defs, n.model_ids, n.model_count);
    for (int k = 0; k < n.recolor_count; k++) model_recolor(&out->base, n.recolor_from[k], n.recolor_to[k]);
    for (int k = 0; k < n.retexture_count; k++) model_retexture(&out->base, n.retexture_from[k], n.retexture_to[k]);
    out->shade = model_light(&out->base, n.ambient + 64, n.contrast * 5 + 850, -30, -50, -30);
    return anim;
}

/* Player model: default male kits minus the body parts worn items hide, plus each worn obj's male models (exporter equipment rule). */
static void world_player_model(WorldEntitySource* e, const uint16_t worn[WORLD_WORN_SLOTS], WorldEntityModel* out) {
    Model parts[BODY_PART_COUNT + WORLD_WORN_SLOTS];
    int count = 0;
    uint32_t hidden = 0;
    ItemDef items[WORLD_WORN_SLOTS];
    for (int s = 0; s < WORLD_WORN_SLOTS; s++) {
        if (worn[s] == 0xFFFF) continue;
        items[s] = world_obj_def(e, worn[s]);
        hidden |= item_wearpos_hide_mask(&items[s]);
    }
    for (int bp = 0; bp < BODY_PART_COUNT; bp++) {
        if (hidden >> bp & 1) continue;
        const CacheFile* kf = cache_group_file(&e->idk_files, DEFAULT_MALE_KITS[bp]);
        assert(kf);
        IdentityKitDef kit = kit_decode(kf);
        Model m = build_merged(&e->defs, kit.model_ids, kit.model_count);
        for (int i = 0; i < kit.recolor_count; i++) model_recolor(&m, kit.recolor_from[i], kit.recolor_to[i]);
        for (int i = 0; i < kit.retexture_count; i++) model_retexture(&m, kit.retexture_from[i], kit.retexture_to[i]);
        parts[count++] = m;
    }
    for (int s = 0; s < WORLD_WORN_SLOTS; s++) {
        if (worn[s] == 0xFFFF) continue;
        const ItemDef* item = &items[s];
        int ids[3], n = 0;
        for (int k = 0; k < 3; k++)
            if (item->male_model[k] >= 0) ids[n++] = item->male_model[k];
        if (!n) continue;
        Model m = build_merged(&e->defs, ids, n);
        for (int r = 0; r < item->recolor_count; r++) model_recolor(&m, item->recolor_from[r], item->recolor_to[r]);
        for (int r = 0; r < item->retexture_count; r++) model_retexture(&m, item->retexture_from[r], item->retexture_to[r]);
        if (item->male_offset) model_translate(&m, 0, item->male_offset, 0);
        parts[count++] = m;
    }
    *out = (WorldEntityModel){.width_scale = 128, .height_scale = 128, .size = 1};
    out->base = model_merge(parts, count);
    for (int i = 0; i < count; i++) model_free(&parts[i]);
    out->shade = model_light(&out->base, 64, 850, -30, -50, -30);
}

/* Ground obj model (client ObjType.getModel): inventory model, resize, recolours, lit with the obj's ambient and contrast. */
static void world_obj_model(WorldEntitySource* e, int obj, WorldEntityModel* out) {
    ItemDef d = world_obj_def(e, obj);
    *out = (WorldEntityModel){.width_scale = 128, .height_scale = 128, .size = 1};
    assert(d.inv_model >= 0);
    out->base = model_copy(defs_model(&e->defs, d.inv_model));
    if (d.resize_x != 128 || d.resize_y != 128 || d.resize_z != 128) model_resize(&out->base, d.resize_x, d.resize_y, d.resize_z);
    for (int r = 0; r < d.recolor_count; r++) model_recolor(&out->base, d.recolor_from[r], d.recolor_to[r]);
    for (int r = 0; r < d.retexture_count; r++) model_retexture(&out->base, d.retexture_from[r], d.retexture_to[r]);
    out->shade = model_light(&out->base, d.ambient + 64, d.contrast * 5 + 768, -50, -10, -50);
}

/* Spotanim model (client SpotAnimationDefinition.getModel): its model recoloured and retextured, lit with ambient + 64 and contrast + 850,
   posed by its seq, then scaled and turned by its orientation. Returns the seq. */
static int world_spot_model(WorldEntitySource* e, int spot, WorldEntityModel* out) {
    const CacheFile* f = cache_group_file(&e->spot_files, spot);
    assert(f);
    SpotAnimDef d = spotanim_decode(f);
    assert(d.model_id >= 0 && d.rotation % 90 == 0);
    *out = (WorldEntityModel){.width_scale = d.width_scale, .height_scale = d.height_scale, .quarter = d.rotation / 90, .size = 1};
    out->base = model_copy(defs_model(&e->defs, d.model_id));
    for (int k = 0; k < d.recolor_count; k++) model_recolor(&out->base, d.recolor_from[k], d.recolor_to[k]);
    for (int k = 0; k < d.retexture_count; k++) model_retexture(&out->base, d.retexture_from[k], d.retexture_to[k]);
    out->shade = model_light(&out->base, d.ambient + 64, d.contrast + 850, -30, -50, -30);
    return d.sequence;
}

enum { WORLD_WEARPOS_WEAPON = 3, WORLD_WEARPOS_SHIELD = 5 };

/* The held objs while seq plays (client PlayerComposition.getModel): its shield and weapon replace the worn ones, below 512 hides. */
static void world_seq_held(WorldEntitySource* e, int seq, uint16_t worn[WORLD_WORN_SLOTS]) {
    const CacheFile* file = cache_group_file(&e->seq_files, seq);
    assert(file);
    SeqDef def = seq_decode(file);
    if (def.shield >= 0) worn[WORLD_WEARPOS_SHIELD] = def.shield >= 512 ? (uint16_t)(def.shield - 512) : 0xFFFF;
    if (def.weapon >= 0) worn[WORLD_WEARPOS_WEAPON] = def.weapon >= 512 ? (uint16_t)(def.weapon - 512) : 0xFFFF;
    free(def.delays); free(def.frames);
}

static int world_player_pose_seq(const WorldEntitySource* e, const uint16_t worn[WORLD_WORN_SLOTS], WorldPoseKind pose) {
    uint16_t wep = worn[WORLD_WEARPOS_WEAPON];
    if (wep != 0xFFFF) {
        const OsrsWeaponPose* p = osrs_weapon_pose(wep);
        if (p) {
            int s = pose == WORLD_POSE_WALK ? p->walk : pose == WORLD_POSE_RUN ? p->run : p->ready;
            if (s >= 0) return s;
        }
    }
    return e->player_seq[pose];
}

int world_entity_source_add(WorldEntitySource* e, const WorldEntityLook* look, WorldEntityAnim* anim) {
    if (!e->free_count && e->count == e->cap) {
        e->cap = e->cap ? e->cap * 2 : 64;
        e->models = realloc(e->models, sizeof(WorldEntityModel) * (size_t)e->cap);
        e->free_ids = realloc(e->free_ids, sizeof(int) * (size_t)e->cap);
    }
    int id = e->free_count ? e->free_ids[--e->free_count] : e->count++;
    WorldEntityModel* m = &e->models[id];
    int seq = -1;
    if (look->kind == WORLD_VIEW_NPC) {
        int stance = world_npc_model(e, look->npc, look->shown, look->pose == WORLD_POSE_SEQ ? WORLD_POSE_IDLE : (WorldPoseKind)look->pose, m);
        seq = look->pose == WORLD_POSE_SEQ ? look->seq : stance;
    } else if (look->kind == WORLD_VIEW_PLAYER) {
        uint16_t worn[WORLD_WORN_SLOTS];
        memcpy(worn, look->worn, sizeof(worn));
        seq = look->pose == WORLD_POSE_SEQ ? look->seq : world_player_pose_seq(e, worn, (WorldPoseKind)look->pose);
        if (look->pose == WORLD_POSE_SEQ) world_seq_held(e, seq, worn);
        world_player_model(e, worn, m);
    } else if (look->kind == WORLD_VIEW_SPOT) {
        seq = world_spot_model(e, look->npc, m);
    } else {
        world_obj_model(e, look->obj, m);
    }
    if (seq >= 0) world_seq_load(e->cache, &e->seq_files, &e->skeletons, seq, &m->base, &m->seq);
    defs_release_models(&e->defs);
    int top = 0;
    for (int v = 0; v < m->base.vertex_count; v++) top = -m->base.y[v] > top ? -m->base.y[v] : top;
    int pose = look->pose != WORLD_POSE_SEQ;
    *anim = (WorldEntityAnim){.size = m->size, .frame_count = m->seq.frame_count, .delays = m->seq.delays, .cycle = pose ? m->seq.cycle : m->seq.play,
                              .pass = m->seq.cycle, .loop_at = pose ? 0 : m->seq.loop_at, .priority = m->seq.priority, .postanim = m->seq.postanim,
                              .restart = m->seq.restart, .height = top * m->height_scale / (128.0f * 128.0f)};
    return id;
}

void world_entity_source_release(WorldEntitySource* e, int id) {
    assert(id >= 0 && id < e->count);
    WorldEntityModel* m = &e->models[id];
    model_free(&m->base);
    model_shade_free(&m->shade);
    world_seq_free(&m->seq);
    e->free_ids[e->free_count++] = id;
}

uint32_t world_entity_source_frame(WorldEntitySource* e, int id, int k, WorldVertexBuf* out) {
    assert(id >= 0 && id < e->count);
    const WorldEntityModel* em = &e->models[id];
    Model m = model_copy(&em->base);
    if (em->seq.frame_count) world_seq_pose(&m, &em->seq, k);
    if (em->width_scale != 128 || em->height_scale != 128) model_resize(&m, em->width_scale, em->height_scale, em->width_scale);
    if (em->quarter) model_rotate_quarter(&m, em->quarter);
    e->scratch.count = 0;
    emit_model(&e->scratch, &e->defs, &m, &em->shade, 0, 0, 0);
    out->count = 0;
    WorldDraw d = world_pack_draw(out, &e->scratch, 0, 0);
    model_free(&m);
    return d.opaque.count;
}

void world_bake_overview_map(WorldEntitySource* e, int rx0, int ry0, int rx1, int ry1, int step, int plane, uint32_t* out_rgba) {
    assert(e && out_rgba && step > 0 && (MAP_REGION % step) == 0 && plane >= 0 && plane < MAP_PLANES);
    int sp = MAP_REGION / step;
    int img_w = (rx1 - rx0 + 1) * sp;
    int img_h = (ry1 - ry0 + 1) * sp;
    uint32_t bg = ry0 >= 100 ? 0xFF100C0Au : 0xFF3E2614u; /* ABGR: dark cavern underground, deep ocean surface */
    for (int i = 0; i < img_w * img_h; i++) out_rgba[i] = bg;

    size_t tiles = (size_t)MAP_PLANES * MAP_REGION * MAP_REGION;
    MapGrid g = {
        .width = MAP_REGION, .height = MAP_REGION,
        .heights = calloc((size_t)MAP_PLANES * (MAP_REGION + 1) * (MAP_REGION + 1), sizeof(int)),
        .settings = calloc(tiles, 1),
        .underlays = calloc(tiles, sizeof(uint16_t)),
        .overlays = calloc(tiles, sizeof(uint16_t)),
        .shapes = calloc(tiles, 1),
        .rotations = calloc(tiles, 1),
        .present = calloc(tiles, 1),
    };
    for (int rx = rx0; rx <= rx1; rx++) {
        for (int ry = ry0; ry <= ry1; ry++) {
            if (!map_square_present(e->cache, rx, ry)) continue;
            CacheGroup sq = cache_read_group(e->cache, CACHE_INDEX_MAPS, rx << 8 | ry);
            const CacheFile* terrain = cache_group_file(&sq, 0);
            if (!terrain) { cache_group_free(&sq); continue; }
            memset(g.settings, 0, tiles);
            memset(g.underlays, 0, tiles * sizeof(uint16_t));
            memset(g.overlays, 0, tiles * sizeof(uint16_t));
            memset(g.present, 0, tiles);
            map_decode_terrain(&g, (CacheBuf){terrain->data, terrain->data + terrain->size}, 0, 0);
            cache_group_free(&sq);

            int px0 = (rx - rx0) * sp;
            int py_south = (ry1 - ry) * sp; /* ry1 at top (py=0), ry0 at bottom */
            for (int sy = 0; sy < sp; sy++) {
                int ly = sy * step;
                int py = py_south + (sp - 1 - sy);
                uint32_t* row = out_rgba + (size_t)py * (size_t)img_w + px0;
                for (int sx = 0; sx < sp; sx++) {
                    int lx = sx * step;
                    int t = map_tile(&g, plane, lx, ly);
                    int u = g.underlays[t], o = g.overlays[t];
                    int rgb = -1;
                    if (o > 0 && o - 1 < e->defs.overlay_count) {
                        const Overlay* ov = &e->defs.overlays[o - 1];
                        if (ov->texture >= 0 && ov->texture < e->defs.texture_count) {
                            int hsl = e->defs.textures[ov->texture].average_hsl;
                            rgb = model_palette[hsl & 0xFFFF];
                        } else if (ov->rgb != 0xFF00FF && ov->rgb >= 0) {
                            rgb = ov->rgb;
                        } else if (ov->secondary_rgb >= 0) {
                            rgb = ov->secondary_rgb;
                        }
                    }
                    if (rgb < 0 && u > 0 && u - 1 < e->defs.underlay_count) {
                        const Underlay* un = &e->defs.underlays[u - 1];
                        int hm = un->hue_multiplier > 0 ? un->hue_multiplier : 1;
                        int hsl = hsl_encode(un->hue * 256 / hm, un->saturation, un->lightness);
                        rgb = model_palette[hsl & 0xFFFF];
                    }
                    if (rgb >= 0) {
                        uint32_t r = (uint32_t)((rgb >> 16) & 0xFF);
                        uint32_t gr = (uint32_t)((rgb >> 8) & 0xFF);
                        uint32_t bl = (uint32_t)(rgb & 0xFF);
                        row[sx] = 0xFF000000u | (bl << 16) | (gr << 8) | r;
                    }
                }
            }
        }
    }
    map_free(&g);
}
