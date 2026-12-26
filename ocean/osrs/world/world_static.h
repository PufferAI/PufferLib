#ifndef OSRS_WORLD_STATIC_H
#define OSRS_WORLD_STATIC_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ocean/osrs/osrs_collision.h"
#include "ocean/osrs/world/gen/construction_generated.h"

/* Collision bits: rsmod routefinder CollisionFlag layout (= client CollisionMap). */
#define OSRS_WORLD_WALL_NORTH_WEST 0x1u
#define OSRS_WORLD_WALL_NORTH 0x2u
#define OSRS_WORLD_WALL_NORTH_EAST 0x4u
#define OSRS_WORLD_WALL_EAST 0x8u
#define OSRS_WORLD_WALL_SOUTH_EAST 0x10u
#define OSRS_WORLD_WALL_SOUTH 0x20u
#define OSRS_WORLD_WALL_SOUTH_WEST 0x40u
#define OSRS_WORLD_WALL_WEST 0x80u
#define OSRS_WORLD_LOC 0x100u
#define OSRS_WORLD_WALL_PROJ_SHIFT 9
#define OSRS_WORLD_LOC_PROJ_BLOCKER 0x20000u
#define OSRS_WORLD_GROUND_DECOR 0x40000u
#define OSRS_WORLD_BLOCK_WALK 0x200000u
#define OSRS_WORLD_WALL_ROUTE_SHIFT 22
#define OSRS_WORLD_LOC_ROUTE_BLOCKER 0x40000000u
/* Every tile of an unallocated zone (rsmod CollisionFlagMap DEFAULT_COLLISION_FLAG, LostCity CollisionFlag.NULL): blocked to walking and
   to every move restriction, its projectile bits clear (lines of sight cross the void). */
#define OSRS_WORLD_UNALLOCATED (OSRS_WORLD_BLOCK_WALK | OSRS_WORLD_LOC)
/* rsmod CollisionFlag.ROOF: map tile rule REMOVE_ROOFS (0x4) on its own level (LostCity GameMap changeRoofCollision). */
#define OSRS_WORLD_ROOF 0x80000000u
#define OSRS_WORLD_WALL_BITS 0xFFu
#define OSRS_WORLD_FLOOR_BLOCKED (OSRS_WORLD_LOC | OSRS_WORLD_GROUND_DECOR | OSRS_WORLD_BLOCK_WALK)

#define OSRS_WORLD_MAGIC 0x444C5257u
#define OSRS_WORLD_VERSION 3u
#define OSRS_WORLD_VOID_SLOT 0u
#define OSRS_WORLD_NO_TILE 0xFFFFFFFFu
#define OSRS_WORLD_NONE16 0xFFFFu

/* Tools and tests run from the repository root. Native training records env.world_bin in its run config. */
static inline const char* osrs_world_bin_path(void) {
    const char* path = getenv("OSRS_WORLD_BIN");
    return path ? path : "ocean/osrs/data/world.bin";
}

/* Area value per tile. */
#define OSRS_WORLD_AREA_WILDY_LEVEL 0xFFu
#define OSRS_WORLD_AREA_WILDERNESS 0x100u
#define OSRS_WORLD_AREA_MULTI 0x200u
#define OSRS_WORLD_AREA_SINGLES_PLUS 0x400u

typedef enum {
    OSRS_WORLD_SEC_REGION_SLOT,
    OSRS_WORLD_SEC_SLOT_REGION,
    OSRS_WORLD_SEC_ZONE_STEP_REF,
    OSRS_WORLD_SEC_ZONE_FLAG_REF,
    OSRS_WORLD_SEC_ZONE_AREA_REF,
    OSRS_WORLD_SEC_STEP_POOL,
    OSRS_WORLD_SEC_FLAG_POOL,
    OSRS_WORLD_SEC_AREA_POOL,
    OSRS_WORLD_SEC_ZONE_LOC_BEGIN,
    OSRS_WORLD_SEC_LOCS,
    OSRS_WORLD_SEC_LOC_DEFS,
    OSRS_WORLD_SEC_LOC_DEF_CACHE_ID,
    OSRS_WORLD_SEC_LOC_DEF_INDEX,
    OSRS_WORLD_SEC_MULTI_TARGETS,
    OSRS_WORLD_SEC_EDGES,
    OSRS_WORLD_SEC_REQ_OFFSETS,
    OSRS_WORLD_SEC_OP_OFFSETS,
    OSRS_WORLD_SEC_STRINGS,
    OSRS_WORLD_SEC_NPC_SPAWNS,
    OSRS_WORLD_SEC_NPC_SPAWN_BEGIN,
    OSRS_WORLD_SEC_OBJ_SPAWNS,
    OSRS_WORLD_SEC_COUNT,
} OsrsWorldSectionId;

typedef struct {
    uint64_t offset, count;
    uint32_t stride, pad;
} OsrsWorldSection;

typedef struct {
    uint32_t magic, version, slot_count, section_count;
    uint64_t content_hash, cache_hash;
    OsrsWorldSection sections[OSRS_WORLD_SEC_COUNT];
} OsrsWorldHeader;

/* Interactive placement. Plane and zone come from the zone_loc_begin range it sits in. */
typedef struct {
    uint16_t def;
    uint8_t tile;
    uint8_t shape_angle;
    uint16_t edge_first;
    uint8_t edge_count;
    uint8_t pad;
} OsrsWorldLoc;

#define OSRS_WORLD_LOC_BLOCK_RANGE 0x1u
#define OSRS_WORLD_LOC_BREAK_ROUTE 0x2u
#define OSRS_WORLD_LOC_MULTI_VARP 0x4u

typedef struct {
    uint32_t multi_first;
    uint16_t op[5];
    uint16_t multi_var;
    uint16_t multi_count;
    uint8_t size_x, size_y;
    uint8_t blockwalk;
    uint8_t flags;
    uint8_t block_access;
    uint8_t pad;
} OsrsWorldLocDef;

typedef enum {
    OSRS_WORLD_EDGE_TRANSPORTS,
    OSRS_WORLD_EDGE_AGILITY_SHORTCUTS,
    OSRS_WORLD_EDGE_TELEPORTATION_LEVERS,
    OSRS_WORLD_EDGE_TELEPORTATION_PORTALS,
    OSRS_WORLD_EDGE_CANOES,
    OSRS_WORLD_EDGE_MINECARTS,
    OSRS_WORLD_EDGE_WILDERNESS_OBELISKS,
    OSRS_WORLD_EDGE_SPIRIT_TREES,
    OSRS_WORLD_EDGE_FAIRY_RINGS,
    OSRS_WORLD_EDGE_MAGIC_MUSHTREES,
    OSRS_WORLD_EDGE_HOT_AIR_BALLOONS,
    OSRS_WORLD_EDGE_GNOME_GLIDERS,
    OSRS_WORLD_EDGE_BOATS,
    OSRS_WORLD_EDGE_SHIPS,
    OSRS_WORLD_EDGE_CHARTER_SHIPS,
    OSRS_WORLD_EDGE_MAGIC_CARPETS,
    OSRS_WORLD_EDGE_QUETZALS,
    OSRS_WORLD_EDGE_GENERIC_CLIMB_UP,
    OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN,
    OSRS_WORLD_EDGE_SOURCE_COUNT,
} OsrsWorldEdgeSource;

/* The sources a loc op traverses itself when no content binds the op: a generic climb keeps the agent's x and y, an agility shortcut
   lands after its duration, the rest teleport to the edge's destination. */
#define OSRS_WORLD_EDGE_TRAVERSED                                                                                                          \
    (1u << OSRS_WORLD_EDGE_TRANSPORTS | 1u << OSRS_WORLD_EDGE_AGILITY_SHORTCUTS | 1u << OSRS_WORLD_EDGE_TELEPORTATION_LEVERS |          \
     1u << OSRS_WORLD_EDGE_TELEPORTATION_PORTALS | 1u << OSRS_WORLD_EDGE_BOATS | 1u << OSRS_WORLD_EDGE_GENERIC_CLIMB_UP |                 \
     1u << OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN)

/* Transport from Skretzo/shortest-path (4fd7d4a220c0) or the generic climb rule, owned by the loc placement or npc
   spawn whose edge range holds it. op: string id of the menu op. dest = OSRS_WORLD_NO_TILE: network transport,
   destinations are the other edges of the same source. Generic climbs: the agent keeps its own x,y and moves one
   plane; origin is the loc tile. req: requirement text (Skills=..;Items=..;Quests=..;Varbits=..;VarPlayers=..),
   0 none. duration: the TSV column, a pathfinder cost, not a tick timing. */
typedef struct {
    uint32_t origin;
    uint32_t dest;
    uint16_t op;
    uint16_t req;
    uint16_t duration;
    uint8_t source;
    uint8_t pad;
} OsrsWorldEdge;

/* An edge requirement compiled by gen_world_env_tables.c (WORLD_ENV_REQ_FIRST / WORLD_ENV_REQ_TERM): a term with or_next is ORed with
   the next one, those runs are ANDed. NEVER: what the world never grants (an account unlock, a quest without content, a value no
   content writes into a var). SKILL: current level of skill id >= value. QUEST: quest id done. ITEM: carried plus worn count of obj
   id >= value, none of it when value is 0. VAR_*: quest var slot id, bits lo..hi, against value. */
typedef enum { OSRS_WORLD_REQ_NEVER = 1, OSRS_WORLD_REQ_SKILL, OSRS_WORLD_REQ_QUEST, OSRS_WORLD_REQ_ITEM, OSRS_WORLD_REQ_VAR_EQ,
               OSRS_WORLD_REQ_VAR_GT, OSRS_WORLD_REQ_VAR_LT } OsrsWorldReqKind;

typedef struct {
    uint32_t value;
    uint16_t id;
    uint8_t kind, lo, hi, or_next;
} OsrsWorldReqTerm;

/* LostCity MoveRestrict of an npc type (OpenRune moveRestrict, else LostCity moverestrict) and the rsmod CollisionStrategy its steps
   take (LostCity PathingEntity getCollisionStrategy): BLOCKED only onto floor-blocked tiles (water), BLOCKED_NORMAL past anything but a
   projectile blocker (LineOfSight), INDOORS onto roofed tiles, OUTDOORS onto unroofed ones, NOMOVE never steps, PASSTHRU walks normally
   through agents. BLOCKED ignores occupancy (LostCity Npc blockWalkFlag). */
typedef enum {
    OSRS_WORLD_MOVE_NORMAL,
    OSRS_WORLD_MOVE_BLOCKED,
    OSRS_WORLD_MOVE_BLOCKED_NORMAL,
    OSRS_WORLD_MOVE_INDOORS,
    OSRS_WORLD_MOVE_OUTDOORS,
    OSRS_WORLD_MOVE_NOMOVE,
    OSRS_WORLD_MOVE_PASSTHRU,
    OSRS_WORLD_MOVE_COUNT,
} OsrsWorldMove;

typedef struct {
    uint32_t tile;
    uint16_t npc;
    uint16_t respawn_ticks;
    uint8_t wander;
    uint8_t edge_count;
    uint16_t edge_first;
    uint8_t move;
    uint8_t pad[3];
} OsrsWorldNpcSpawn;

/* Ground item spawn (OpenRune map/objs), sorted by zone then tile. respawn_ticks after it is taken. */
typedef struct {
    uint32_t tile;
    uint32_t count;
    uint16_t obj;
    uint16_t respawn_ticks;
} OsrsWorldObjSpawn;

typedef struct {
    const OsrsWorldHeader* header;
    size_t size;
    uint32_t slot_count;
    const uint16_t* region_slot;
    const uint16_t* slot_region;
    const uint32_t* zone_step_ref;
    const uint32_t* zone_flag_ref;
    const uint16_t* zone_area_ref;
    const uint8_t* step_pool;
    const uint32_t* flag_pool;
    const uint16_t* area_pool;
    const uint32_t* zone_loc_begin;
    const OsrsWorldLoc* locs;
    const OsrsWorldLocDef* loc_defs;
    const uint32_t* loc_def_cache_id;
    const uint16_t* loc_def_index;
    const uint16_t* multi_targets;
    const OsrsWorldEdge* edges;
    const uint32_t* req_offsets;
    const uint32_t* op_offsets;
    const char* strings;
    const OsrsWorldNpcSpawn* npc_spawns;
    const uint32_t* npc_spawn_begin;
    const OsrsWorldObjSpawn* obj_spawns;
    const uint32_t *zone_npc_begin, *zone_obj_begin;
    const uint32_t *npc_type_begin, *npc_type_spawns;
    uint32_t loc_count, loc_def_count, loc_def_index_count, edge_count, op_count, npc_spawn_count, obj_spawn_count, house_slot, npc_type_cap;
} OsrsWorldStatic;

/* Player-owned house instances: OSRS_WORLD_HOUSES void squares the loader appends after world.bin's slots (house h in slot house_slot + h),
   one per agent slot of a world, every other square of a block no map square uses, so no house sees another. */
#define OSRS_WORLD_HOUSES 255

static inline uint32_t osrs_world_house_region(uint32_t h) { return (16 + 2 * (h & 15)) << 8 | (224 + 2 * (h >> 4)); }

static inline uint32_t osrs_world_pack_tile(uint32_t x, uint32_t y, uint32_t plane) {
    return plane << 28 | x << 14 | y;
}
static inline uint32_t osrs_world_tile_x(uint32_t tile) { return tile >> 14 & 0x3FFF; }
static inline uint32_t osrs_world_tile_y(uint32_t tile) { return tile & 0x3FFF; }
static inline uint32_t osrs_world_tile_plane(uint32_t tile) { return tile >> 28; }

/* Coordinates outside 0..16383 wrap into region 255, which is never present, so they read as void. */
static inline uint32_t osrs_world_zone(const OsrsWorldStatic* w, uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t slot = w->region_slot[(x >> 6 & 0xFF) << 8 | (y >> 6 & 0xFF)];
    return slot << 8 | (plane & 3) << 6 | (x >> 3 & 7) << 3 | (y >> 3 & 7);
}

/* Tile within its 8x8 zone, y fastest (same axis order as EncounterArenaTopology). */
static inline uint32_t osrs_world_zone_tile(uint32_t x, uint32_t y) { return (x & 7) << 3 | (y & 7); }

static inline uint8_t osrs_world_step(const OsrsWorldStatic* w, uint32_t x, uint32_t y, uint32_t plane) {
    return w->step_pool[(size_t)w->zone_step_ref[osrs_world_zone(w, x, y, plane)] << 6 | osrs_world_zone_tile(x, y)];
}

static inline uint32_t osrs_world_flags(const OsrsWorldStatic* w, uint32_t x, uint32_t y, uint32_t plane) {
    return w->flag_pool[(size_t)w->zone_flag_ref[osrs_world_zone(w, x, y, plane)] << 6 | osrs_world_zone_tile(x, y)];
}

static inline uint32_t osrs_world_area(const OsrsWorldStatic* w, uint32_t x, uint32_t y, uint32_t plane) {
    return w->area_pool[(size_t)w->zone_area_ref[osrs_world_zone(w, x, y, plane)] << 6 | osrs_world_zone_tile(x, y)];
}

/* The 64 step masks of one zone, one cache line. */
static inline const uint8_t* osrs_world_zone_steps(const OsrsWorldStatic* w, uint32_t zone) {
    return w->step_pool + ((size_t)w->zone_step_ref[zone] << 6);
}

static inline const OsrsWorldLoc* osrs_world_zone_locs(const OsrsWorldStatic* w, uint32_t zone, uint32_t* count) {
    uint32_t begin = w->zone_loc_begin[zone];
    *count = w->zone_loc_begin[zone + 1] - begin;
    return w->locs + begin;
}

static inline uint32_t osrs_world_loc_shape(const OsrsWorldLoc* l) { return l->shape_angle >> 2; }
static inline uint32_t osrs_world_loc_angle(const OsrsWorldLoc* l) { return l->shape_angle & 3; }

/* Client getImpostor: value in 0..count-2 picks that transform, anything else the last (default) entry. */
static inline uint16_t osrs_world_multiloc(const OsrsWorldStatic* w, const OsrsWorldLocDef* d, int32_t value) {
    uint32_t last = (uint32_t)d->multi_count - 1;
    uint32_t i = value >= 0 && (uint32_t)value < last ? (uint32_t)value : last;
    return w->multi_targets[d->multi_first + i];
}

/** The def a placement of def shows a fresh account: its multiloc's var 0 view (OSRS_WORLD_NONE16 when hidden), else def. */
static inline uint16_t osrs_world_loc_shown(const OsrsWorldStatic* w, uint16_t def) {
    const OsrsWorldLocDef* d = &w->loc_defs[def];
    return d->multi_count ? osrs_world_multiloc(w, d, 0) : def;
}

static inline const char* osrs_world_op_name(const OsrsWorldStatic* w, uint16_t op) {
    return w->strings + w->op_offsets[op];
}

static inline uint16_t osrs_world_op_find(const OsrsWorldStatic* w, const char* name) {
    for (uint32_t i = 1; i < w->op_count; i++)
        if (strcmp(osrs_world_op_name(w, (uint16_t)i), name) == 0) return (uint16_t)i;
    fprintf(stderr, "osrs_world_op_find: no op '%s'\n", name);
    abort();
}

static inline const char* osrs_world_edge_req(const OsrsWorldStatic* w, const OsrsWorldEdge* e) {
    return w->strings + w->req_offsets[e->req];
}

static inline uint16_t osrs_world_def_of_cache_id(const OsrsWorldStatic* w, uint32_t cache_id) {
    return cache_id < w->loc_def_index_count ? w->loc_def_index[cache_id] : OSRS_WORLD_NONE16;
}

/* LOC, GROUND_DECOR and BLOCK_WALK are one floor block for movement (rsmod FLOOR_BLOCKED | LOC). */
static inline uint32_t osrs_world_walk_flags(uint32_t flags) {
    return (flags & (OSRS_WORLD_WALL_BITS | OSRS_WORLD_WALL_BITS << OSRS_WORLD_WALL_PROJ_SHIFT | OSRS_WORLD_LOC_PROJ_BLOCKER)) |
        ((flags & OSRS_WORLD_FLOOR_BLOCKED) ? COLLISION_BLOCKED : 0);
}

/* Size-1 step mask from a 10x10 flags window around one zone ([x+1][y+1] is zone tile x,y), bit order of
   encounter_route_osrs_step_mask. */
static inline void osrs_world_zone_step_masks(const uint32_t window[10][10], uint8_t out[64]) {
    for (int x = 0; x < 8; x++)
        for (int y = 0; y < 8; y++) {
            uint8_t mask = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if (!dx && !dy) continue;
                    int bit = (dy + 1) * 3 + (dx + 1);
                    bit -= bit > 4;
                    uint32_t dest = osrs_world_walk_flags(window[x + 1 + dx][y + 1 + dy]);
                    uint32_t horizontal = osrs_world_walk_flags(window[x + 1 + dx][y + 1]);
                    uint32_t vertical = osrs_world_walk_flags(window[x + 1][y + 1 + dy]);
                    mask |= (uint8_t)(collision_flags_traversable_step(dest, horizontal, vertical, dx, dy) << bit);
                }
            out[x << 3 | y] = mask;
        }
}

/* Collision one loc placement adds (client CollisionMap addWall/addLoc/addFloorDecoration): up to 4 wall marks
   (dx, dy from the loc tile, bits), plus a rect_w x rect_h block of rect_bits at the loc tile. Removal clears the same bits. */
typedef struct {
    int8_t dx[4], dy[4];
    uint32_t bits[4];
    uint8_t count;
    uint8_t rect_w, rect_h;
    uint32_t rect_bits;
} OsrsWorldLocCollision;

static inline void osrs_world_loc_collision_mark(OsrsWorldLocCollision* c, int dx, int dy, uint32_t bits) {
    for (int i = 0; i < c->count; i++)
        if (c->dx[i] == dx && c->dy[i] == dy) {
            c->bits[i] |= bits;
            return;
        }
    c->dx[c->count] = (int8_t)dx, c->dy[c->count] = (int8_t)dy, c->bits[c->count] = bits;
    c->count++;
}

static inline OsrsWorldLocCollision osrs_world_loc_collision(uint32_t shape, uint32_t angle, uint32_t size_x, uint32_t size_y,
                                                           uint32_t blockwalk, uint32_t block_range, uint32_t break_route) {
    static const int8_t side_dx[4] = {-1, 0, 1, 0}, side_dy[4] = {0, 1, 0, -1};
    static const uint32_t side[4] = {OSRS_WORLD_WALL_WEST, OSRS_WORLD_WALL_NORTH, OSRS_WORLD_WALL_EAST, OSRS_WORLD_WALL_SOUTH};
    static const uint32_t corner[4] = {OSRS_WORLD_WALL_NORTH_WEST, OSRS_WORLD_WALL_NORTH_EAST, OSRS_WORLD_WALL_SOUTH_EAST,
                                       OSRS_WORLD_WALL_SOUTH_WEST};
    static const int8_t corner_dx[4] = {-1, 1, 1, -1}, corner_dy[4] = {1, 1, -1, -1};
    OsrsWorldLocCollision c = {0};
    if (!blockwalk) return c;
    uint32_t shift = block_range ? OSRS_WORLD_WALL_PROJ_SHIFT : 0;
    uint32_t rshift = break_route ? OSRS_WORLD_WALL_ROUTE_SHIFT : 0;
    uint32_t r = angle & 3, opposite = (r + 2) & 3, n = (r + 1) & 3;
    if (shape == 22) {
        if (blockwalk == 1) osrs_world_loc_collision_mark(&c, 0, 0, OSRS_WORLD_GROUND_DECOR);
    } else if (shape == 9 || shape >= 10) {
        c.rect_w = (uint8_t)(r & 1 ? size_y : size_x);
        c.rect_h = (uint8_t)(r & 1 ? size_x : size_y);
        c.rect_bits = OSRS_WORLD_LOC | (block_range ? OSRS_WORLD_LOC_PROJ_BLOCKER : 0) | (break_route ? OSRS_WORLD_LOC_ROUTE_BLOCKER : 0);
    } else if (shape == 0 || shape == 2) {
        osrs_world_loc_collision_mark(&c, 0, 0, side[r] | side[r] << shift | side[r] << rshift);
        osrs_world_loc_collision_mark(&c, side_dx[r], side_dy[r], side[opposite] | side[opposite] << shift | side[opposite] << rshift);
        if (shape == 2) {
            osrs_world_loc_collision_mark(&c, 0, 0, side[n] | side[n] << shift | side[n] << rshift);
            osrs_world_loc_collision_mark(&c, side_dx[n], side_dy[n],
                                          side[(n + 2) & 3] | side[(n + 2) & 3] << shift | side[(n + 2) & 3] << rshift);
        }
    } else if (shape == 1 || shape == 3) {
        osrs_world_loc_collision_mark(&c, 0, 0, corner[r] | corner[r] << shift | corner[r] << rshift);
        osrs_world_loc_collision_mark(&c, corner_dx[r], corner_dy[r],
                                      corner[opposite] | corner[opposite] << shift | corner[opposite] << rshift);
    }
    return c;

}

static const uint32_t OSRS_WORLD_WALL_GROUP_SHIFTS[3] = {0, OSRS_WORLD_WALL_PROJ_SHIFT, OSRS_WORLD_WALL_ROUTE_SHIFT};

/* Clockwise quarter turns of one tile's flags: each 8-bit wall group runs NW,N,NE,E,SE,S,SW,W. */
static inline uint32_t osrs_world_rotate_flags(uint32_t flags, uint32_t turns) {
    uint32_t out = flags & ~(OSRS_WORLD_WALL_BITS | OSRS_WORLD_WALL_BITS << OSRS_WORLD_WALL_PROJ_SHIFT |
                             OSRS_WORLD_WALL_BITS << OSRS_WORLD_WALL_ROUTE_SHIFT);
    uint32_t s = (turns & 3) * 2;
    for (int i = 0; i < 3; i++) {
        uint32_t g = flags >> OSRS_WORLD_WALL_GROUP_SHIFTS[i] & OSRS_WORLD_WALL_BITS;
        out |= ((g << s | g >> (8 - s)) & OSRS_WORLD_WALL_BITS) << OSRS_WORLD_WALL_GROUP_SHIFTS[i];
    }
    return out;
}

/* Instance chunk copy: source zone flags rotated by `turns` clockwise into out, client chunk rotation
   (x,y) -> (y,7-x) per turn. The per-world overlay owns instance zones and derives their step masks. */
static inline void osrs_world_rotate_zone(const uint32_t in[64], uint32_t turns, uint32_t out[64]) {
    for (uint32_t x = 0; x < 8; x++)
        for (uint32_t y = 0; y < 8; y++) {
            uint32_t rx = x, ry = y;
            for (uint32_t t = 0; t < (turns & 3); t++) {
                uint32_t nx = ry, ny = 7 - rx;
                rx = nx, ry = ny;
            }
            out[rx << 3 | ry] = osrs_world_rotate_flags(in[x << 3 | y], turns);
        }
}

static inline uint64_t osrs_world_fnv(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
#define OSRS_WORLD_FNV_SEED 1469598103934665603ull

/* The payload hash excludes the section directory. Each section starts at the next 64-byte boundary and the last ends at EOF.
   Keep the bounds checks out of the hash loop's caller: Clang 18 otherwise expands all 21 sets of size constraints in ScalarEvolution. */
__attribute__((noinline)) static const void* osrs_world_section(const OsrsWorldStatic* w, const char* path, OsrsWorldSectionId id,
                                                               const char* name, uint32_t stride, int64_t rows) {
    const OsrsWorldSection* s = &w->header->sections[id];
    uint64_t begin = id ? s[-1].offset + s[-1].count * s[-1].stride : sizeof(OsrsWorldHeader);
    if (s->stride != stride || (s->offset & 63) || s->offset < begin || s->offset - begin >= 64 || s->offset > w->size ||
        s->count > UINT32_MAX || s->count > (w->size - s->offset) / stride ||
        (id == OSRS_WORLD_SEC_COUNT - 1 && s->count * stride != w->size - s->offset)) {
        fprintf(stderr, "osrs_world_open: %s: invalid %s section: stride %u (expected %u), offset %llu, count %llu, file size %zu\n",
                path, name, s->stride, stride, (unsigned long long)s->offset, (unsigned long long)s->count, w->size);
        abort();
    }
    if (rows >= 0 && s->count != (uint64_t)rows) {
        fprintf(stderr, "osrs_world_open: %s: %s has %llu rows, expected %lld\n", path, name, (unsigned long long)s->count, (long long)rows);
        abort();
    }
    return (const uint8_t*)w->header + s->offset;
}

static inline void osrs_world_bad_index(const char* path, const char* table, uint32_t i) {
    fprintf(stderr, "osrs_world_open: %s: invalid %s at index %u\n", path, table, i);
    abort();
}

/* Check references against the original sections, before any tables grow. */
static inline void osrs_world_validate_indices(const OsrsWorldStatic* w, const char* path) {
    const OsrsWorldSection* s = w->header->sections;
    for (uint32_t r = 0; r <= UINT16_MAX; r++) {
        uint32_t slot = w->region_slot[r];
        if (slot >= w->slot_count || (slot && w->slot_region[slot] != r)) osrs_world_bad_index(path, "region_slot", r);
    }
    for (uint32_t i = 1; i < w->slot_count; i++)
        if (w->region_slot[w->slot_region[i]] != i) osrs_world_bad_index(path, "slot_region", i);
    uint32_t zones = w->slot_count << 8;
    if (w->zone_loc_begin[0] || w->zone_loc_begin[zones] != w->loc_count) osrs_world_bad_index(path, "zone_loc_begin bounds", zones);
    for (uint32_t z = 0; z < zones; z++) {
        if (w->zone_step_ref[z] >= s[OSRS_WORLD_SEC_STEP_POOL].count || w->zone_flag_ref[z] >= s[OSRS_WORLD_SEC_FLAG_POOL].count ||
            w->zone_area_ref[z] >= s[OSRS_WORLD_SEC_AREA_POOL].count) osrs_world_bad_index(path, "zone pool reference", z);
        if (w->zone_loc_begin[z] > w->zone_loc_begin[z + 1]) osrs_world_bad_index(path, "zone_loc_begin", z);
    }
    uint32_t bytes = (uint32_t)s[OSRS_WORLD_SEC_STRINGS].count, reqs = (uint32_t)s[OSRS_WORLD_SEC_REQ_OFFSETS].count;
    if (!bytes || w->strings[bytes - 1]) osrs_world_bad_index(path, "strings terminator", bytes);
    if (!w->op_count || w->op_count > UINT16_MAX + 1u || !reqs || reqs > UINT16_MAX + 1u)
        osrs_world_bad_index(path, "op or requirement count", 0);
    for (uint32_t i = 0; i < w->op_count; i++)
        if (w->op_offsets[i] >= bytes) osrs_world_bad_index(path, "op_offsets", i);
    for (uint32_t i = 0; i < reqs; i++)
        if (w->req_offsets[i] >= bytes) osrs_world_bad_index(path, "req_offsets", i);
    for (uint32_t i = 0; i < w->loc_def_index_count; i++) {
        uint16_t d = w->loc_def_index[i];
        if (d != OSRS_WORLD_NONE16 && (d >= w->loc_def_count || w->loc_def_cache_id[d] != i)) osrs_world_bad_index(path, "loc_def_index", i);
    }
    for (uint32_t i = 0; i < w->loc_def_count; i++) {
        const OsrsWorldLocDef* d = &w->loc_defs[i];
        if (osrs_world_def_of_cache_id(w, w->loc_def_cache_id[i]) != i) osrs_world_bad_index(path, "loc_def_cache_id", i);
        if ((uint64_t)d->multi_first + d->multi_count > s[OSRS_WORLD_SEC_MULTI_TARGETS].count) osrs_world_bad_index(path, "multi range", i);
        for (int k = 0; k < 5; k++)
            if (d->op[k] >= w->op_count) osrs_world_bad_index(path, "loc op", i);
    }
    for (uint32_t i = 0; i < s[OSRS_WORLD_SEC_MULTI_TARGETS].count; i++)
        if (w->multi_targets[i] != OSRS_WORLD_NONE16 && w->multi_targets[i] >= w->loc_def_count) osrs_world_bad_index(path, "multi_targets", i);
    for (uint32_t i = 0; i < w->loc_count; i++) {
        const OsrsWorldLoc* l = &w->locs[i];
        if (l->tile >= 64 || l->def >= w->loc_def_count || (l->edge_count && l->edge_first + l->edge_count > w->edge_count))
            osrs_world_bad_index(path, "locs", i);
    }
    for (uint32_t i = 0; i < w->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* p = &w->npc_spawns[i];
        if (p->move >= OSRS_WORLD_MOVE_COUNT || (p->edge_count && p->edge_first + p->edge_count > w->edge_count))
            osrs_world_bad_index(path, "npc_spawns", i);
    }
    for (uint32_t i = 0; i < w->edge_count; i++) {
        const OsrsWorldEdge* e = &w->edges[i];
        if (e->op >= w->op_count || e->req >= reqs || e->source >= OSRS_WORLD_EDGE_SOURCE_COUNT) osrs_world_bad_index(path, "edges", i);
    }
}

static inline void* osrs_world_grow(const void* src, size_t keep, size_t total) {
    void* p = calloc(total, 1);
    if (!p) {
        fprintf(stderr, "osrs_world: allocation of %zu bytes failed\n", total);
        abort();
    }
    memcpy(p, src, keep);
    return p;
}

/** Appends the house squares (void, no locs or spawns) and the loc defs of every built Construction loc world.bin lacks, at the end of
    the def table so baked def indices keep their meaning. The grown sections are heap copies, the rest stays mapped; content_hash
    still hashes the file. */
static inline void osrs_world_add_houses(OsrsWorldStatic* w) {
    uint32_t old = w->slot_count, n = old + OSRS_WORLD_HOUSES;
    size_t zones_old = (size_t)old << 8, zones = (size_t)n << 8;
    uint16_t* region_slot = (uint16_t*)osrs_world_grow(w->region_slot, 65536 * sizeof(uint16_t), 65536 * sizeof(uint16_t));
    uint16_t* slot_region = (uint16_t*)osrs_world_grow(w->slot_region, old * sizeof(uint16_t), n * sizeof(uint16_t));
    for (uint32_t h = 0; h < OSRS_WORLD_HOUSES; h++) {
        uint32_t r = osrs_world_house_region(h);
        if (region_slot[r]) {
            fprintf(stderr, "osrs_world: house square %u,%u is a map square\n", r >> 8, r & 0xFF);
            abort();
        }
        region_slot[r] = (uint16_t)(old + h);
        slot_region[old + h] = (uint16_t)r;
    }
    uint32_t* loc_begin = (uint32_t*)osrs_world_grow(w->zone_loc_begin, (zones_old + 1) * sizeof(uint32_t), (zones + 1) * sizeof(uint32_t));
    for (size_t z = zones_old + 1; z <= zones; z++) loc_begin[z] = w->loc_count;
    uint32_t* spawn_begin = (uint32_t*)osrs_world_grow(w->npc_spawn_begin, (old + 1) * sizeof(uint32_t), (n + 1) * sizeof(uint32_t));
    for (uint32_t s = old + 1; s <= n; s++) spawn_begin[s] = w->npc_spawn_count;
    w->region_slot = region_slot, w->slot_region = slot_region, w->zone_loc_begin = loc_begin, w->npc_spawn_begin = spawn_begin;
    w->zone_step_ref = (const uint32_t*)osrs_world_grow(w->zone_step_ref, zones_old * sizeof(uint32_t), zones * sizeof(uint32_t));
    w->zone_flag_ref = (const uint32_t*)osrs_world_grow(w->zone_flag_ref, zones_old * sizeof(uint32_t), zones * sizeof(uint32_t));
    w->zone_area_ref = (const uint16_t*)osrs_world_grow(w->zone_area_ref, zones_old * sizeof(uint16_t), zones * sizeof(uint16_t));
    w->house_slot = old, w->slot_count = n;

    uint32_t add = 0, max_id = w->loc_def_index_count, ops = w->op_count;
    size_t used = w->header->sections[OSRS_WORLD_SEC_STRINGS].count, size = used;
    for (int i = 0; i < WCN_EXT_DEF_COUNT; i++) {
        for (int k = 0; k < 5; k++) size += WCN_EXT_DEFS[i].ops[k] ? strlen(WCN_EXT_DEFS[i].ops[k]) + 1 : 0;
        if (osrs_world_def_of_cache_id(w, WCN_EXT_DEFS[i].cache_id) != OSRS_WORLD_NONE16) continue;
        add++;
        if (WCN_EXT_DEFS[i].cache_id + 1 > max_id) max_id = WCN_EXT_DEFS[i].cache_id + 1;
    }
    uint32_t d = w->loc_def_count;
    if (d > OSRS_WORLD_NONE16 - add || size < used) {
        fprintf(stderr, "osrs_world: house definitions exceed world table capacity\n");
        abort();
    }
    OsrsWorldLocDef* loc_defs = (OsrsWorldLocDef*)osrs_world_grow(w->loc_defs, d * sizeof(OsrsWorldLocDef), (d + add) * sizeof(OsrsWorldLocDef));
    uint32_t* cache_id = (uint32_t*)osrs_world_grow(w->loc_def_cache_id, d * sizeof(uint32_t), (d + add) * sizeof(uint32_t));
    uint16_t* def_index = (uint16_t*)osrs_world_grow(w->loc_def_index, w->loc_def_index_count * sizeof(uint16_t), max_id * sizeof(uint16_t));
    for (uint32_t i = w->loc_def_index_count; i < max_id; i++) def_index[i] = OSRS_WORLD_NONE16;
    uint32_t* op_offsets = (uint32_t*)osrs_world_grow(w->op_offsets, ops * sizeof(uint32_t), (ops + 5 * WCN_EXT_DEF_COUNT) * sizeof(uint32_t));
    char* strings = (char*)osrs_world_grow(w->strings, used, size);
    for (int i = 0; i < WCN_EXT_DEF_COUNT; i++) {
        const WcnExtDef* e = &WCN_EXT_DEFS[i];
        if (def_index[e->cache_id] != OSRS_WORLD_NONE16) continue;
        OsrsWorldLocDef* o = &loc_defs[d];
        *o = (OsrsWorldLocDef){.multi_var = OSRS_WORLD_NONE16, .size_x = e->size_x, .size_y = e->size_y, .blockwalk = e->blockwalk,
                               .flags = (uint8_t)((e->block_range ? OSRS_WORLD_LOC_BLOCK_RANGE : 0) | (e->break_route ? OSRS_WORLD_LOC_BREAK_ROUTE : 0)),
                               .block_access = e->block_access};
        for (int k = 0; k < 5; k++) {
            if (!e->ops[k]) continue;
            uint32_t op = 1;
            while (op < ops && strcmp(strings + op_offsets[op], e->ops[k])) op++;
            if (op == ops) {
                if (op > UINT16_MAX || used > UINT32_MAX) {
                    fprintf(stderr, "osrs_world: house operations exceed world table capacity\n");
                    abort();
                }
                op_offsets[ops++] = (uint32_t)used;
                memcpy(strings + used, e->ops[k], strlen(e->ops[k]) + 1);
                used += strlen(e->ops[k]) + 1;
            }
            o->op[k] = (uint16_t)op;
        }
        cache_id[d] = e->cache_id;
        def_index[e->cache_id] = (uint16_t)d++;
    }
    w->loc_defs = loc_defs, w->loc_def_cache_id = cache_id, w->loc_def_index = def_index, w->op_offsets = op_offsets, w->strings = strings;
    w->loc_def_count = d, w->loc_def_index_count = max_id, w->op_count = ops;
}

static inline uint32_t osrs_world_spawn_zone(const OsrsWorldStatic* w, uint32_t tile) {
    return osrs_world_zone(w, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile));
}

/* Both spawn arrays are sorted by zone. Derive their lower bounds without indexing through unverified file offsets. */
static inline void osrs_world_zone_spawns(OsrsWorldStatic* w, const char* path) {
    size_t zones = (size_t)w->slot_count << 8;
    uint32_t *npc = (uint32_t*)malloc((zones + 1) * sizeof(uint32_t)), *obj = (uint32_t*)malloc((zones + 1) * sizeof(uint32_t));
    if (!npc || !obj) {
        fprintf(stderr, "osrs_world_open: %s: zone spawn index allocation failed\n", path);
        abort();
    }
    uint32_t n = 0, o = 0;
    for (uint32_t z = 0; z <= zones; z++) {
        if (!(z & 255) && w->npc_spawn_begin[z >> 8] != n) osrs_world_bad_index(path, "npc_spawn_begin", z >> 8);
        npc[z] = n;
        obj[z] = o;
        while (n < w->npc_spawn_count && osrs_world_spawn_zone(w, w->npc_spawns[n].tile) == z) n++;
        while (o < w->obj_spawn_count && osrs_world_spawn_zone(w, w->obj_spawns[o].tile) == z) o++;
    }
    if (n != w->npc_spawn_count) osrs_world_bad_index(path, "NPC spawn order", n);
    if (o != w->obj_spawn_count) osrs_world_bad_index(path, "object spawn order", o);
    w->zone_npc_begin = npc, w->zone_obj_begin = obj;
}

/** npc_type_begin, npc_type_spawns: CSR index mapping static NPC type id to strictly ascending static spawn indices. */
static inline void osrs_world_index_npc_types(OsrsWorldStatic* w) {
    uint32_t n = w->npc_spawn_count, max_npc = 0;
    for (uint32_t i = 0; i < n; i++)
        if ((uint32_t)w->npc_spawns[i].npc > max_npc) max_npc = w->npc_spawns[i].npc;
    uint32_t cap = n ? max_npc + 1 : 0;
    uint32_t* begin = (uint32_t*)calloc((size_t)cap + 1, sizeof(uint32_t));
    uint32_t* spawns = n ? (uint32_t*)malloc((size_t)n * sizeof(uint32_t)) : NULL;
    if (!begin || (n && !spawns)) {
        fprintf(stderr, "osrs_world: npc type index allocation failed\n");
        abort();
    }
    if (n) {
        for (uint32_t i = 0; i < n; i++) begin[w->npc_spawns[i].npc + 1]++;
        for (uint32_t t = 0; t < cap; t++) begin[t + 1] += begin[t];
        for (uint32_t i = 0; i < n; i++) spawns[begin[w->npc_spawns[i].npc]++] = i;
        for (uint32_t t = cap; t > 0; t--) begin[t] = begin[t - 1];
        begin[0] = 0;
    }
    w->npc_type_cap = cap;
    w->npc_type_begin = begin;
    w->npc_type_spawns = spawns;
}

/* Takes ownership of a mapping containing at least the fixed header. */
static inline OsrsWorldStatic osrs_world_bind(const char* path, const OsrsWorldHeader* header, size_t size) {
    OsrsWorldStatic w = {.header = header, .size = size, .slot_count = header->slot_count};
    if (header->magic != OSRS_WORLD_MAGIC || header->version != OSRS_WORLD_VERSION || header->section_count != OSRS_WORLD_SEC_COUNT) {
        fprintf(stderr, "osrs_world_open: %s: expected world.bin v%u with %u sections, got magic %08x, version %u, %u sections\n",
                path, OSRS_WORLD_VERSION, OSRS_WORLD_SEC_COUNT, header->magic, header->version, header->section_count);
        abort();
    }
    if (!w.slot_count || w.slot_count > UINT16_MAX + 1u - OSRS_WORLD_HOUSES) {
        fprintf(stderr, "osrs_world_open: %s: invalid slot count %u\n", path, w.slot_count);
        abort();
    }
    uint32_t zones = w.slot_count << 8;
    const OsrsWorldSection* s = header->sections;
#define BIND(field, id, type, width, rows) \
    w.field = (const type*)osrs_world_section(&w, path, OSRS_WORLD_SEC_##id, #field, sizeof(type) * (width), rows)
    BIND(region_slot, REGION_SLOT, uint16_t, 1, 65536);
    BIND(slot_region, SLOT_REGION, uint16_t, 1, w.slot_count);
    BIND(zone_step_ref, ZONE_STEP_REF, uint32_t, 1, zones);
    BIND(zone_flag_ref, ZONE_FLAG_REF, uint32_t, 1, zones);
    BIND(zone_area_ref, ZONE_AREA_REF, uint16_t, 1, zones);
    BIND(step_pool, STEP_POOL, uint8_t, 64, -1);
    BIND(flag_pool, FLAG_POOL, uint32_t, 64, -1);
    BIND(area_pool, AREA_POOL, uint16_t, 64, -1);
    BIND(zone_loc_begin, ZONE_LOC_BEGIN, uint32_t, 1, zones + 1);
    BIND(locs, LOCS, OsrsWorldLoc, 1, -1);
    BIND(loc_defs, LOC_DEFS, OsrsWorldLocDef, 1, -1);
    BIND(loc_def_cache_id, LOC_DEF_CACHE_ID, uint32_t, 1, s[OSRS_WORLD_SEC_LOC_DEFS].count);
    BIND(loc_def_index, LOC_DEF_INDEX, uint16_t, 1, -1);
    BIND(multi_targets, MULTI_TARGETS, uint16_t, 1, -1);
    BIND(edges, EDGES, OsrsWorldEdge, 1, -1);
    BIND(req_offsets, REQ_OFFSETS, uint32_t, 1, -1);
    BIND(op_offsets, OP_OFFSETS, uint32_t, 1, -1);
    BIND(strings, STRINGS, char, 1, -1);
    BIND(npc_spawns, NPC_SPAWNS, OsrsWorldNpcSpawn, 1, -1);
    BIND(npc_spawn_begin, NPC_SPAWN_BEGIN, uint32_t, 1, w.slot_count + 1);
    BIND(obj_spawns, OBJ_SPAWNS, OsrsWorldObjSpawn, 1, -1);
#undef BIND
    w.loc_count = (uint32_t)s[OSRS_WORLD_SEC_LOCS].count;
    w.loc_def_count = (uint32_t)s[OSRS_WORLD_SEC_LOC_DEFS].count;
    w.loc_def_index_count = (uint32_t)s[OSRS_WORLD_SEC_LOC_DEF_INDEX].count;
    w.edge_count = (uint32_t)s[OSRS_WORLD_SEC_EDGES].count;
    w.op_count = (uint32_t)s[OSRS_WORLD_SEC_OP_OFFSETS].count;
    w.npc_spawn_count = (uint32_t)s[OSRS_WORLD_SEC_NPC_SPAWNS].count;
    w.obj_spawn_count = (uint32_t)s[OSRS_WORLD_SEC_OBJ_SPAWNS].count;
    uint64_t hash = osrs_world_fnv(OSRS_WORLD_FNV_SEED, (const uint8_t*)header + sizeof(*header), size - sizeof(*header));
    if (hash != header->content_hash) {
        fprintf(stderr, "osrs_world_open: %s: content hash mismatch: header %016llx, payload %016llx\n", path,
                (unsigned long long)header->content_hash, (unsigned long long)hash);
        abort();
    }
    osrs_world_validate_indices(&w, path);
    osrs_world_add_houses(&w);
    osrs_world_zone_spawns(&w, path);
    osrs_world_index_npc_types(&w);
    return w;
}

/* The file must remain unchanged while mapped. Close the returned owner once, after all borrowers finish. */
static inline OsrsWorldStatic osrs_world_open(const char* path) {
    if (!*path) {
        fprintf(stderr, "osrs_world_open: empty world.bin path\n");
        abort();
    }
    int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        fprintf(stderr, "osrs_world_open: cannot open %s: %s\n", path, strerror(errno));
        abort();
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "osrs_world_open: cannot stat %s: %s\n", path, strerror(errno));
        abort();
    }
    if (!S_ISREG(st.st_mode)) {
        fprintf(stderr, "osrs_world_open: %s: expected a regular world.bin file\n", path);
        abort();
    }
    if (st.st_size < (off_t)sizeof(OsrsWorldHeader) || (uintmax_t)st.st_size > SIZE_MAX) {
        fprintf(stderr, "osrs_world_open: %s: invalid file size %lld (header needs %zu bytes)\n", path, (long long)st.st_size,
                sizeof(OsrsWorldHeader));
        abort();
    }
    size_t size = (size_t)st.st_size;
    void* base = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "osrs_world_open: cannot map %s: %s\n", path, strerror(errno));
        abort();
    }
    if (close(fd) != 0) {
        fprintf(stderr, "osrs_world_open: cannot close %s: %s\n", path, strerror(errno));
        abort();
    }
    return osrs_world_bind(path, (const OsrsWorldHeader*)base, size);
}

/* Verified once at open; all generated-table joins use the same immutable payload. */
static inline uint64_t osrs_world_content_hash(const OsrsWorldStatic* w) {
    return w->header->content_hash;
}

/* A valid bake can still be the wrong input for a generated table. */
static inline void osrs_world_require_hash(const OsrsWorldStatic* w, uint64_t expected, const char* table) {
    uint64_t actual = osrs_world_content_hash(w);
    if (actual != expected) {
        fprintf(stderr, "world: incompatible world.bin: %s requires content hash %016llx, got %016llx\n",
                table, (unsigned long long)expected, (unsigned long long)actual);
        abort();
    }
}

static inline void osrs_world_close(OsrsWorldStatic* w) {
    const void* heap[] = {w->region_slot,    w->slot_region,  w->zone_loc_begin,   w->npc_spawn_begin, w->zone_step_ref, w->zone_flag_ref,
                          w->zone_area_ref,  w->loc_defs,     w->loc_def_cache_id, w->loc_def_index,   w->op_offsets,    w->strings,
                          w->zone_npc_begin, w->zone_obj_begin, w->npc_type_begin, w->npc_type_spawns};
    for (size_t i = 0; i < sizeof(heap) / sizeof(heap[0]); i++) free((void*)heap[i]);
    if (munmap((void*)w->header, w->size) != 0) {
        perror("osrs_world_close: munmap");
        abort();
    }
    *w = (OsrsWorldStatic){0};
}

#endif
