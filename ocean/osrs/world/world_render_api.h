#ifndef WORLD_RENDER_API_H
#define WORLD_RENDER_API_H

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

/* Boundary between the cache-side bake (world_render_bake.c, no raylib) and the GL side (world_render.h).
   The cache's Model and raylib's Model collide, so they never share a translation unit. */

enum { WORLD_LEVELS = 4, WORLD_SQUARE = 64, WORLD_WORN_SLOTS = 12, WORLD_ATLAS_COLUMNS = 16, WORLD_ATLAS_CELL = 128 };

/* 16 B packed vertex. Positions in 1/128 tile, x east, y up, z north, relative to the owner's origin. */
typedef struct {
    int16_t x, y, z, pad;
    uint8_t rgba[4];
    uint16_t u, v;
} WorldVertex;

_Static_assert(sizeof(WorldVertex) == 16, "WorldVertex is the 16 B GPU layout");

typedef struct {
    uint32_t first, count;
} WorldRange;

/* One drawable: opaque faces, then the faces with model alpha, drawn in a later pass without depth writes. */
typedef struct {
    WorldRange opaque, alpha;
} WorldDraw;

typedef struct {
    WorldVertex* v;
    uint32_t count, capacity;
} WorldVertexBuf;

/* One look of a dynamic placement: loc_id (-1 draws nothing). A single-look placement is baked with the square: frame_count
   frames from frame_first, cycle client ticks. A multiloc variant has no frames: the renderer bakes the variant it shows on demand. */
typedef struct {
    uint32_t frame_first;
    uint16_t frame_count;
    uint16_t pad;
    uint32_t cycle;
    int32_t loc_id;
} WorldDynVariant;

/* A placement drawn from the region's dynamic buffer: animated, multiloc, or interactive (the sim can change it).
   A multiloc has multi_count + 1 variants (the last is the default), resolved per observer through multi_varbit or
   multi_varp; any other placement has one. plane is the logical (sim) plane, level the render level. */
typedef struct {
    uint32_t variant_first;
    uint16_t variant_count;
    uint16_t tile;
    uint32_t phase;
    uint32_t loc_id;
    int32_t multi_varbit, multi_varp;
    uint8_t level, plane, shape_angle, pad;
} WorldDynamicLoc;

typedef struct {
    int32_t sprite;
    uint8_t lx, ly, level, pad;
} WorldMapIcon;

typedef struct {
    uint32_t loc_id;      /* cache LocDef id */
    uint16_t tile;        /* (lx << 6) | ly within the 64x64 map square (same encoding as WorldDynamicLoc.tile) */
    uint8_t level;        /* render level 0..3 */
    uint8_t plane;        /* logical plane 0..3 (or 0xFF below bridge) */
    uint8_t shape_angle;  /* (loc->type << 2) | loc->rotation */
    uint8_t size_x;       /* oriented footprint X (already swapped for odd rotations) */
    uint8_t size_y;       /* oriented footprint Y (already swapped for odd rotations) */
    uint8_t height_16;    /* approximate model/object height in 1/16 tile units (clamped 4..255) */
} WorldStaticPickLoc;

/* One baked map square. verts holds levels 0..3, dyn_verts the dynamic loc frames. dyn is sorted by world_dyn_key. */
typedef struct {
    int rx, ry;
    int present;
    WorldVertexBuf verts;
    WorldDraw level[WORLD_LEVELS];
    WorldVertexBuf dyn_verts;
    WorldDraw* frames;
    uint16_t* frame_delay;
    uint32_t frame_total, frame_cap;
    WorldDynVariant* variants;
    uint32_t variant_total, variant_cap;
    WorldDynamicLoc* dyn;
    uint32_t dyn_count, dyn_cap;
    WorldStaticPickLoc* static_picks;
    uint32_t static_pick_count, static_pick_cap;
    WorldMapIcon* map_icons;
    uint16_t map_icon_count, map_icon_cap;
    int16_t height[WORLD_LEVELS][(WORLD_SQUARE + 1) * (WORLD_SQUARE + 1)];
    uint8_t settings[WORLD_LEVELS][WORLD_SQUARE * WORLD_SQUARE];
    uint32_t minimap[WORLD_LEVELS][WORLD_SQUARE * WORLD_SQUARE];
    double wall_ms, cpu_ms;
} WorldRegionBake;

/* One placement baked on demand (a sim loc delta), in region-origin coordinates like a square's dyn frames. */
typedef struct {
    WorldVertexBuf verts;
    WorldDraw* frames;
    uint16_t* frame_delay;
    int frame_count;
    uint32_t cycle;
    int level;
} WorldPlacementBake;

typedef enum { WORLD_VIEW_NPC, WORLD_VIEW_PLAYER, WORLD_VIEW_OBJ, WORLD_VIEW_SPOT } WorldViewKind;
typedef enum { WORLD_POSE_IDLE, WORLD_POSE_WALK, WORLD_POSE_RUN, WORLD_POSE_SEQ } WorldPoseKind;

/* Everything a visual depends on, zeroed outside the fields its kind uses, so equal looks compare equal byte for byte.
   npc is the base def (size and stance anims), shown the multinpc variant drawn (0xFFFF draws nothing). seq is used
   by WORLD_POSE_SEQ only. obj is the count-resolved ground model obj. WORLD_VIEW_SPOT: npc is the spotanim id, its model posed by its seq. */
typedef struct {
    uint8_t kind, pose;
    uint16_t npc, shown;
    int16_t seq;
    uint16_t obj, pad;
    uint16_t worn[WORLD_WORN_SLOTS];
} WorldEntityLook;

_Static_assert(sizeof(WorldEntityLook) == 36, "WorldEntityLook has no padding, memcmp compares it");

#define WORLD_VIEW_ID_NPC 0x80000000u
#define WORLD_VIEW_ID_OBJ 0x40000000u

enum { WORLD_VIEW_SEQS = 4, WORLD_VIEW_SPLATS = 4, WORLD_SPLAT_CYCLES = 50, WORLD_BAR_CYCLES = 300 };

/* A spotanim slot as the viewer draws it: spot id + 1 (0 none), started at game tick tick + delay client cycles, raised by height. */
enum { WORLD_VIEW_SPOTS = 4 };
typedef struct {
    uint32_t tick;
    uint16_t spot;
    int16_t height;
    uint16_t delay, pad;
} WorldViewSpot;

typedef enum {
    WORLD_SPLAT_NORMAL = 0,
    WORLD_SPLAT_POISON = 1,
    WORLD_SPLAT_VENOM = 2,
    WORLD_SPLAT_DISEASE = 3,
    WORLD_SPLAT_MAX = 4,
} WorldSplatKind;

/* A hitsplat: value, lit (the observer dealt or took it; others' splats are the tinted hitmark), kind (WorldSplatKind),
   the client cycle it appeared (0: empty slot). It shows for WORLD_SPLAT_CYCLES (hitmark sticktime). */
typedef struct {
    int16_t value;
    uint8_t lit, kind;
    uint32_t cycle;
} WorldViewSplat;

/* What the viewer draws for one entity, filled from sim state by pure functions, never stored in sim structs.
   id is stable across ticks: agent index, WORLD_VIEW_ID_NPC | spawn index, WORLD_VIEW_ID_OBJ | obj slot. tile and prev_tile
   are packed world tiles at the end and start of the last game tick. pose is the movement pose. seq[0..seq_n) are the one-shot
   sequences requested to start at client cycles seq_cycle[], oldest first; the renderer plays them by the client's replace rule over pose.
   rot is the client orientation at the start of the tick, orient the one it turns toward (32 per client cycle). bar_cycle: the
   client cycle of the last hit (0: no health bar), hp30 the health it shows in 30ths. spot: the spotanims of the actor's slots (WorldSpot:
   id + 1, 0 none), each started at its game tick + delay client cycles, its model raised by height model units; each plays its seq once
   (client ActorSpotAnim, removed when the seq ends). */
typedef struct {
    uint8_t kind, pose, seq_n, hp30;
    uint16_t npc;
    uint32_t id;
    uint32_t tile, prev_tile;
    uint16_t worn[WORLD_WORN_SLOTS];
    uint16_t obj, rot, orient;
    int8_t overhead_prayer;
    uint8_t skulled;
    uint32_t count;
    int32_t seq[WORLD_VIEW_SEQS];
    uint32_t seq_cycle[WORLD_VIEW_SEQS];
    uint32_t phase, bar_cycle;
    WorldViewSplat splat[WORLD_VIEW_SPLATS];
    WorldViewSpot spot[WORLD_VIEW_SPOTS];
} WorldViewEntity;

#define WORLD_VIEW_NO_ID 0xFFFFFFFFu

/* A projectile in flight as the client draws it (Projectile.java, spotanim spot posed by its seq, looped): it flies from client cycle
   start to end from its source, the entity src (WORLD_VIEW_NO_ID: the centre of tile src_tile), to the entity dst (the centre of
   dst_tile while dst is out of view), leaving start_height and arriving end_height model units above the ground, launched at slope
   offset units along the line. serial tells flights apart. */
typedef struct {
    uint32_t serial, src, dst, src_tile, dst_tile, start, end;
    uint16_t spot;
    int16_t start_height, end_height, slope, offset, pad;
} WorldViewProjectile;

/* Client turn (class85): rot moves toward orient by 32 per client cycle, snapping once within a step. */
static inline uint16_t world_view_turn(uint16_t rot, uint16_t orient, uint32_t cycles) {
    for (uint32_t c = 0; c < cycles; c++) {
        int diff = (orient - rot) & 2047;
        if (diff < 32 || diff > 2048 - 32) return orient;
        rot = (uint16_t)((rot + (diff > 1024 ? -32 : 32)) & 2047);
    }
    return rot;
}

typedef enum { WORLD_VIEW_LOC_HIDE, WORLD_VIEW_LOC_ADD } WorldViewLocKind;

/* A sim loc delta as the renderer draws it: HIDE removes a baked placement, ADD bakes and draws a placement. A door toggle is
   one row of each. */
typedef struct {
    uint32_t x, y, loc_id;
    uint8_t plane, shape_angle, kind, pad;
} WorldViewLoc;

/* A loaded player-owned house as the renderer rebuilds its square (rx, ry): every zone (gx, gy) of it holding a room or the grass
   around one copies the template chunk at tile offset (sx, sy) from (template_x, template_y, template_plane), turned clockwise
   turns times, onto plane. Interactive template locs come as loc rows instead. key changes with the layout. */
enum { WORLD_VIEW_HOUSE_ZONES = 64, WORLD_VIEW_HOUSES = 64 };
typedef struct {
    uint8_t gx, gy, sx, sy, turns;
} WorldViewHouseZone;

typedef struct {
    int rx, ry, template_x, template_y, template_plane, plane, zone_count;
    uint32_t key;
    WorldViewHouseZone zones[WORLD_VIEW_HOUSE_ZONES];
} WorldViewHouse;

/* The followed agent's varps, for per-observer multiloc and multinpc resolution. */
typedef struct {
    int32_t (*varp)(const void* ctx, uint32_t varp);
    const void* ctx;
} WorldViewVars;

/* Animation timing of one entity visual. frame_count 0 means a Maya or absent sequence: one unposed frame. pass: client cycles
   of one pass over the frames; after it the frames from cycle loop_at repeat (client frameStep; a stance pose loops whole);
   cycle: how long a requested seq plays (pass plus max_loops - 1 repeats). priority: the seq's replace priority (a new seq
   replaces it at equal or higher), postanim: 1 when a step taken after it started aborts it (client postanim_move abortanim),
   restart: what a request for it while it plays does (client restartMode: 0 nothing, 1 restart, 2 reset the loop count).
   height: the bind-pose model height in tiles (the client's defaultHeight, hitsplat and health bar anchor). */
typedef struct {
    int size;
    int frame_count;
    const uint16_t* delays;
    uint32_t cycle, pass, loop_at;
    int priority, postanim, restart;
    float height;
} WorldEntityAnim;

typedef struct {
    uint16_t varp;
    uint8_t lsb, msb;
} WorldVarbit;

typedef struct OsrsCacheHandle OsrsCacheHandle;
typedef struct WorldBaker WorldBaker;
typedef struct WorldEntitySource WorldEntitySource;

typedef struct {
    uint16_t cell;
    uint8_t direction, speed;
} WorldTexAnim;

/* Opens the cache and decodes every index the bake reads, so workers never race cache_index()'s lazy init. */
OsrsCacheHandle* world_cache_open(const char* dir, uint64_t cache_hash);
void world_cache_close(OsrsCacheHandle* h);
/* The OsrsCache* for raylib-safe decoders (interfaces), every index it reads decoded by world_cache_open. */
void* world_cache_raw(OsrsCacheHandle* h);
/* Every varbit def, indexed by varbit id. Caller frees. */
WorldVarbit* world_cache_varbits(OsrsCacheHandle* h, int* count);
/* Sprite group id of a cache sprite name ("steelborder,0"), aborts when absent. */
int world_cache_sprite_id(OsrsCacheHandle* h, const char* name);
/* RGBA8 pixels of frame of sprite group id, alpha channel kept. Caller frees. */
uint32_t* world_cache_sprite(OsrsCacheHandle* h, int id, int frame, int* width, int* height);
/* RGBA8 36x32 inventory icon of obj at quantity (stack model, border and shadow as the client). Main thread only. Caller frees. */
uint32_t* world_cache_item_icon(OsrsCacheHandle* h, int obj, int quantity, int* width, int* height);
/* Display name of obj (cache ObjType.name). */
void world_cache_obj_name(OsrsCacheHandle* h, int obj, char out[128]);
typedef struct {
    char name[128];
    char ops[5][32];
    uint8_t size_x, size_y;
    uint8_t interactive;  /* LocDef.interactive (oa.java:508-510,697-705,723) */
    uint8_t pad;
} WorldCacheLocInfo;
typedef struct {
    char name[128];
    char ops[5][32];
    int16_t combat_level;
    uint8_t size;
} WorldCacheNpcInfo;
typedef struct {
    char name[128];
    char iops[5][32];
    char ops[5][32];
} WorldCacheObjInfo;
/* Decodes cache display name, ops and dimensions for a loc, npc or obj. */
void world_cache_loc_info(OsrsCacheHandle* h, int loc_id, WorldCacheLocInfo* out);
void world_cache_npc_info(OsrsCacheHandle* h, int npc_id, WorldCacheNpcInfo* out);
/* Resolves multinpc transforms using vars (returns -1 if hidden, else shown cache npc_id). */
int world_cache_npc_resolve(OsrsCacheHandle* h, int npc_id, const WorldViewVars* vars);
void world_cache_obj_info(OsrsCacheHandle* h, int obj_id, WorldCacheObjInfo* out);
/* Seq id of a gameval animation name ("human_woodcutting_bronze_axe"), aborts when absent. */
int world_cache_seq_id(OsrsCacheHandle* h, const char* name);
/* Gameval names of a loc def and a seq id, abort when absent. */
const char* world_cache_loc_name(OsrsCacheHandle* h, int loc);
const char* world_cache_seq_name(OsrsCacheHandle* h, int seq);

/* Per-thread bake state; one per worker plus one for the main thread's placement bakes. */
WorldBaker* world_baker_new(OsrsCacheHandle* cache);
void world_baker_free(WorldBaker* b);
/* Bakes map square (rx, ry): terrain and static locs per render level, dynamic loc frames, heights, settings. */
void world_bake_region(WorldBaker* b, int rx, int ry, WorldRegionBake* out);
/* Bakes a house square from its template chunks (the client's dynamic region copy). */
void world_bake_house(WorldBaker* b, const WorldViewHouse* h, WorldRegionBake* out);
void world_region_bake_free(WorldRegionBake* r);
/* Bakes loc_id with shape_angle (type << 2 | rotation) at world (x, y, plane), contoured to the terrain (of house when the square is a
   loaded house, else of the map square). */
void world_bake_placement(WorldBaker* b, int loc_id, int shape_angle, int x, int y, int plane, const WorldViewHouse* house, WorldPlacementBake* out);
void world_placement_bake_free(WorldPlacementBake* p);

/* Main-thread source of NPC, player and ground obj visuals plus the texture atlas. */
WorldEntitySource* world_entity_source_new(OsrsCacheHandle* cache);
void world_entity_source_free(WorldEntitySource* src);
/* RGBA8 atlas matching the bake's uvs. Caller frees. */
uint32_t* world_entity_source_atlas(WorldEntitySource* src, int* width, int* height);
/* Animated texture cells in the atlas (direction 1..4, speed > 0). Returns the count written. */
int world_entity_source_tex_anims(WorldEntitySource* src, WorldTexAnim* out, int cap);
/* Registers a visual for look. Returns its id. */
int world_entity_source_add(WorldEntitySource* src, const WorldEntityLook* look, WorldEntityAnim* anim);
/* Frees visual id; a later add reuses it. */
void world_entity_source_release(WorldEntitySource* src, int id);
/* Packed vertices of visual id at frame k centred on the entity origin, opaque faces first. Overwrites out, returns the opaque count. */
uint32_t world_entity_source_frame(WorldEntitySource* src, int id, int k, WorldVertexBuf* out);
/* Multinpc table of npc: writes varbit and varp (-1 when unused) and up to cap variant ids (0xFFFF draws nothing), returns the count (0 = not a multinpc). */
int world_entity_source_npc_multi(WorldEntitySource* src, int npc, int* varbit, int* varp, uint16_t* ids, int cap);
/* The obj whose model a ground stack of count shows (count_obj/count_co). */
uint16_t world_entity_source_obj_shown(WorldEntitySource* src, int obj, uint32_t count);

static inline uint32_t world_tile_hash(uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t h = x * 0x9E3779B1u ^ y * 0x85EBCA77u ^ plane * 0xC2B2AE3Du;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    return h ^ h >> 12;
}

/* Frame shown at client tick t (20 ms) for a sequence of frame delays summing to cycle. */
static inline int world_seq_frame_at(const uint16_t* delays, int frame_count, uint32_t cycle, uint64_t t) {
    uint32_t c = (uint32_t)(t % cycle);
    int k = 0;
    while (c >= delays[k]) c -= delays[k++];
    assert(k < frame_count);
    return k;
}

/* Frame index of an entity visual t client cycles into its seq: the first pass, then the loop (WorldEntityAnim). */
static inline int world_anim_frame_at(const WorldEntityAnim* a, uint64_t t) {
    if (t >= a->pass) t = a->loop_at + (t - a->pass) % (a->pass - a->loop_at);
    return world_seq_frame_at(a->delays, a->frame_count, a->pass, t);
}

/* Variant index a multiloc or multinpc shows for var value v with n variants (client LocType/NpcType.transform). */
static inline int world_multi_variant(int32_t v, int n) {
    return v >= 0 && v < n - 1 ? v : n - 1;
}

/* Value of varbit b read out of its varp value. */
static inline int32_t world_varbit_value(WorldVarbit b, int32_t varp_value) {
    uint32_t width = (uint32_t)(b.msb - b.lsb);
    uint32_t mask = width >= 31 ? 0xFFFFFFFFu : (1u << (width + 1)) - 1;
    return (int32_t)(((uint32_t)varp_value >> b.lsb) & mask);
}

/* Sort key of a dynamic placement: plane, tile, loc, shape. */
static inline uint64_t world_dyn_key(uint32_t plane, uint32_t tile, uint32_t loc_id, uint32_t shape_angle) {
    return (uint64_t)plane << 52 | (uint64_t)tile << 36 | (uint64_t)loc_id << 8 | shape_angle;
}

/* Ground height (model units, y down) at a tile-fraction position inside a baked square on a render level. */
static inline float world_region_height(const WorldRegionBake* r, int level, float lx, float ly) {
    assert(lx >= 0 && ly >= 0 && lx < WORLD_SQUARE && ly < WORLD_SQUARE);
    int x = (int)lx, y = (int)ly;
    float fx = lx - x, fy = ly - y;
    const int16_t* h = r->height[level];
    int w = WORLD_SQUARE + 1;
    float a = h[y * w + x] * (1 - fx) + h[y * w + x + 1] * fx;
    float c = h[(y + 1) * w + x] * (1 - fx) + h[(y + 1) * w + x + 1] * fx;
    return a * (1 - fy) + c * fy;
}

/* Bakes a north-up RGBA overview map for region rectangle [rx0..rx1] x [ry0..ry1] at `step` tiles/pixel (step divides 64)
   directly from OSRS cache terrain underlays/overlays. Output dimensions: ((rx1-rx0+1)*(64/step)) x ((ry1-ry0+1)*(64/step)). */
void world_bake_overview_map(WorldEntitySource* e, int rx0, int ry0, int rx1, int ry1, int step, int plane, uint32_t* out_rgba);

static inline void world_region_bake_release_verts(WorldRegionBake* r) {
    free(r->verts.v);
    free(r->dyn_verts.v);
    r->verts = r->dyn_verts = (WorldVertexBuf){0};
}

#endif
