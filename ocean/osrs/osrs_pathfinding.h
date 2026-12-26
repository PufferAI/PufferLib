#ifndef OSRS_PATHFINDING_H
#define OSRS_PATHFINDING_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __aarch64__
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#ifdef __SSE4_1__
#include <smmintrin.h>
#endif
#endif
#include "osrs_collision.h"

static inline int encounter_attack_rect_distance(
    int ax,
    int ay,
    int asize,
    int bx,
    int by,
    int bsize
) {
    int amax_x = ax + asize - 1;
    int amax_y = ay + asize - 1;
    int bmax_x = bx + bsize - 1;
    int bmax_y = by + bsize - 1;
    int dx = amax_x < bx ? bx - amax_x : (bmax_x < ax ? ax - bmax_x : 0);
    int dy = amax_y < by ? by - amax_y : (bmax_y < ay ? ay - bmax_y : 0);
    return dx > dy ? dx : dy;
}

static inline int encounter_entity_footprint_cardinal_reachable(
    const CollisionMap* cmap,
    int world_offset_x,
    int world_offset_y,
    int player_x,
    int player_y,
    int target_x,
    int target_y,
    int target_size
) {
    int target_max_x = target_x + target_size - 1;
    int target_max_y = target_y + target_size - 1;
    int flags = collision_get_flags(
        cmap, 0, player_x + world_offset_x, player_y + world_offset_y);

    if (player_x + 1 == target_x &&
            player_y >= target_y && player_y <= target_max_y)
        return (flags & COLLISION_WALL_EAST) == 0;
    if (player_x == target_max_x + 1 &&
            player_y >= target_y && player_y <= target_max_y)
        return (flags & COLLISION_WALL_WEST) == 0;
    if (player_y + 1 == target_y &&
            player_x >= target_x && player_x <= target_max_x)
        return (flags & COLLISION_WALL_NORTH) == 0;
    if (player_y == target_max_y + 1 &&
            player_x >= target_x && player_x <= target_max_x)
        return (flags & COLLISION_WALL_SOUTH) == 0;
    return 0;
}

static inline int encounter_entity_footprints_overlap(
    int ax, int ay, int a_size,
    int bx, int by, int b_size
) {
    return !(ax + a_size <= bx || bx + b_size <= ax ||
             ay + a_size <= by || by + b_size <= ay);
}

typedef enum {
    OSRS_LOS_OPEN = 0,
    OSRS_LOS_BLOCKERS,
    OSRS_LOS_TILE,
    OSRS_LOS_FLAGS,
} OsrsLosKind;

typedef struct {
    OsrsLosKind kind;
    const LOSBlocker* blockers;
    int blocker_count;
    los_tile_blocked_fn tile_blocked;
    los_tile_flags_fn tile_flags;
    void* tile_ctx;
} OsrsLosQuery;

static inline OsrsLosQuery osrs_los_open(void) {
    return (OsrsLosQuery){.kind = OSRS_LOS_OPEN};
}

static inline OsrsLosQuery osrs_los_blockers(
    const LOSBlocker* blockers,
    int blocker_count
) {
    return (OsrsLosQuery){
        .kind = OSRS_LOS_BLOCKERS,
        .blockers = blockers,
        .blocker_count = blocker_count,
    };
}

static inline OsrsLosQuery osrs_los_tile(
    los_tile_blocked_fn tile_blocked,
    void* tile_ctx
) {
    return (OsrsLosQuery){
        .kind = OSRS_LOS_TILE,
        .tile_blocked = tile_blocked,
        .tile_ctx = tile_ctx,
    };
}

static inline OsrsLosQuery osrs_los_flags(
    los_tile_flags_fn tile_flags,
    void* tile_ctx
) {
    return (OsrsLosQuery){
        .kind = OSRS_LOS_FLAGS,
        .tile_flags = tile_flags,
        .tile_ctx = tile_ctx,
    };
}

static inline const OsrsLosQuery* osrs_los_open_query(void) {
    static const OsrsLosQuery query = {.kind = OSRS_LOS_OPEN};
    return &query;
}

static inline int osrs_los_query_valid(
    const OsrsLosQuery* query,
    int attack_range
) {
    if (attack_range <= 1) return 1;
    if (!query || query->kind < OSRS_LOS_OPEN ||
            query->kind > OSRS_LOS_FLAGS)
        return 0;
    if (query->kind == OSRS_LOS_BLOCKERS &&
            (query->blocker_count < 0 ||
             (query->blocker_count > 0 && !query->blockers)))
        return 0;
    if (query->kind == OSRS_LOS_TILE && !query->tile_blocked)
        return 0;
    return query->kind != OSRS_LOS_FLAGS || query->tile_flags;
}

static inline void osrs_los_require_query(
    const OsrsLosQuery* query,
    int attack_range
) {
    if (osrs_los_query_valid(query, attack_range)) return;
    fprintf(stderr, "invalid OSRS LoS query for attack range %d\n", attack_range);
    abort();
}


static inline int osrs_los_clear(
    const OsrsLosQuery* query,
    int px, int py, int psize,
    int tx, int ty, int tsize,
    int attack_range
) {
    osrs_los_require_query(query, attack_range);
    if (attack_range <= 1) return 1;

    switch (query->kind) {
        case OSRS_LOS_OPEN:
            return 1;

        case OSRS_LOS_BLOCKERS:
            return entity_has_line_of_sight(
                query->blockers,
                query->blocker_count,
                px,
                py,
                psize,
                tx,
                ty,
                tsize,
                attack_range);

        case OSRS_LOS_TILE: {
            int p_los_x = tx;
            if (p_los_x < px) p_los_x = px;
            if (p_los_x >= px + psize) p_los_x = px + psize - 1;
            int p_los_y = ty;
            if (p_los_y < py) p_los_y = py;
            if (p_los_y >= py + psize) p_los_y = py + psize - 1;

            int t_los_x = px;
            if (t_los_x < tx) t_los_x = tx;
            if (t_los_x >= tx + tsize) t_los_x = tx + tsize - 1;
            int t_los_y = py;
            if (t_los_y < ty) t_los_y = ty;
            if (t_los_y >= ty + tsize) t_los_y = ty + tsize - 1;

            return los_tile_ray_clear(
                query->tile_blocked,
                query->tile_ctx,
                t_los_x,
                t_los_y,
                p_los_x,
                p_los_y);
        }

        case OSRS_LOS_FLAGS:
            return entity_has_line_of_sight_with_flags(
                query->tile_flags,
                query->tile_ctx,
                px,
                py,
                psize,
                tx,
                ty,
                tsize,
                attack_range);
    }

    fprintf(stderr, "unhandled OSRS LoS query kind: %d\n", (int)query->kind);
    abort();
}

static inline int encounter_attack_position_valid(
    int player_x,
    int player_y,
    int target_x,
    int target_y,
    int target_size,
    int attack_range,
    const CollisionMap* cmap,
    int world_offset_x,
    int world_offset_y,
    const OsrsLosQuery* los_query
) {
    int distance = encounter_attack_rect_distance(
        player_x, player_y, 1, target_x, target_y, target_size);
    if (distance < 1 || distance > attack_range) return 0;
    if (attack_range == 1)
        return encounter_entity_footprint_cardinal_reachable(
            cmap, world_offset_x, world_offset_y,
            player_x, player_y, target_x, target_y, target_size);
    return osrs_los_clear(
        los_query,
        player_x, player_y, 1,
        target_x, target_y, target_size,
        attack_range);
}

static inline int encounter_player_can_attack(
    int player_x, int player_y,
    int target_x, int target_y, int target_size, int attack_range,
    const CollisionMap* cmap, int world_offset_x, int world_offset_y,
    const OsrsLosQuery* los_query
) {
    return encounter_attack_position_valid(
        player_x, player_y,
        target_x, target_y, target_size, attack_range,
        cmap, world_offset_x, world_offset_y, los_query);
}

#ifdef __cplusplus
#define OSRS_THREAD_LOCAL thread_local
#else
#define OSRS_THREAD_LOCAL _Thread_local
#endif

#define PATHFIND_MAX_FALLBACK_RADIUS 10

#if defined(__GNUC__) || defined(__clang__)
#define OSRS_ROUTE_NOINLINE __attribute__((noinline))
#else
#define OSRS_ROUTE_NOINLINE
#endif
#define VIA_NONE  0
#define VIA_S     1
#define VIA_W     2
#define VIA_SW    3
#define VIA_N     4
#define VIA_NW    6
#define VIA_E     8
#define VIA_SE    9
#define VIA_NE    12
#define VIA_START 99
static const int8_t encounter_route_osrs_dx[8] =
    {-1, 1, 0, 0, -1, 1, -1, 1};
static const int8_t encounter_route_osrs_dy[8] =
    {0, 0, -1, 1, -1, -1, 1, 1};
static const int8_t encounter_route_osrs_via[8] =
    {VIA_W, VIA_E, VIA_S, VIA_N, VIA_SW, VIA_SE, VIA_NW, VIA_NE};
static const uint8_t encounter_route_osrs_step_mask[8] =
    {8, 16, 2, 64, 1, 4, 32, 128};
static const int8_t encounter_route_south_dx[8] =
    {0, -1, 0, 1, -1, -1, 1, 1};
static const int8_t encounter_route_south_dy[8] =
    {-1, 0, 1, 0, -1, 1, -1, 1};
static const int8_t encounter_route_south_via[8] =
    {VIA_S, VIA_W, VIA_N, VIA_E, VIA_SW, VIA_NW, VIA_SE, VIA_NE};
static const uint8_t encounter_route_south_step_mask[8] =
    {2, 8, 64, 16, 1, 32, 4, 128};


#define ENCOUNTER_ROUTE_MAX_WAYPOINTS 25

#define OSRS_REACH_FLAG_LOC          0x000100u
#define OSRS_REACH_FLAG_GROUND_DECOR 0x040000u
#define OSRS_REACH_FLOOR_BLOCKED \
    (COLLISION_BLOCKED | OSRS_REACH_FLAG_GROUND_DECOR)
#define OSRS_REACH_BLOCK_WEST \
    (COLLISION_WALL_EAST | OSRS_REACH_FLAG_LOC | OSRS_REACH_FLOOR_BLOCKED)
#define OSRS_REACH_BLOCK_EAST \
    (COLLISION_WALL_WEST | OSRS_REACH_FLAG_LOC | OSRS_REACH_FLOOR_BLOCKED)
#define OSRS_REACH_BLOCK_SOUTH \
    (COLLISION_WALL_NORTH | OSRS_REACH_FLAG_LOC | OSRS_REACH_FLOOR_BLOCKED)
#define OSRS_REACH_BLOCK_NORTH \
    (COLLISION_WALL_SOUTH | OSRS_REACH_FLAG_LOC | OSRS_REACH_FLOOR_BLOCKED)
#define OSRS_REACH_SIDE_CLOSED UINT32_MAX

typedef enum {
    OSRS_BLOCK_ACCESS_NORTH = 0x1,
    OSRS_BLOCK_ACCESS_EAST = 0x2,
    OSRS_BLOCK_ACCESS_SOUTH = 0x4,
    OSRS_BLOCK_ACCESS_WEST = 0x8,
} OsrsBlockAccess;

typedef enum {
    OSRS_REACH_SHAPE_ENTITY = -2,
    OSRS_REACH_SHAPE_TILE = -1,
} OsrsReachSpecialShape;

/* Reach target in rsmod ReachStrategy terms. shape: loc shape 0..22, or ENTITY / TILE.
   width, length: unrotated loc dimensions. block_access: loc forceapproach bits (OsrsBlockAccess). */
typedef struct {
    int8_t shape;
    uint8_t angle;
    uint8_t width;
    uint8_t length;
    uint8_t block_access;
} OsrsLocReach;

static inline int osrs_reach_rotated_width(const OsrsLocReach* reach) {
    return (reach->angle & 1) ? reach->length : reach->width;
}

static inline int osrs_reach_rotated_length(const OsrsLocReach* reach) {
    return (reach->angle & 1) ? reach->width : reach->length;
}

static inline uint32_t osrs_reach_rotated_block_access(
    const OsrsLocReach* reach
) {
    uint32_t flags = reach->block_access & 0xFu;
    if (reach->angle == 0) return flags;
    return ((flags << reach->angle) & 0xF) | (flags >> (4 - reach->angle));
}

/* Side of a 1x1 destination the source stands on: 0 west, 1 north, 2 east, 3 south, -1 none. */
static inline int osrs_reach_side(int sx, int sy, int tx, int ty) {
    if (sy == ty && sx == tx - 1) return 0;
    if (sx == tx && sy == ty + 1) return 1;
    if (sy == ty && sx == tx + 1) return 2;
    if (sx == tx && sy == ty - 1) return 3;
    return -1;
}

static const uint32_t osrs_reach_wall_side_masks[2][4][4] = {
    {
        {0, OSRS_REACH_BLOCK_NORTH, OSRS_REACH_SIDE_CLOSED, OSRS_REACH_BLOCK_SOUTH},
        {OSRS_REACH_BLOCK_WEST, 0, OSRS_REACH_BLOCK_EAST, OSRS_REACH_SIDE_CLOSED},
        {OSRS_REACH_SIDE_CLOSED, OSRS_REACH_BLOCK_NORTH, 0, OSRS_REACH_BLOCK_SOUTH},
        {OSRS_REACH_BLOCK_WEST, OSRS_REACH_SIDE_CLOSED, OSRS_REACH_BLOCK_EAST, 0},
    },
    {
        {0, 0, OSRS_REACH_BLOCK_EAST, OSRS_REACH_BLOCK_SOUTH},
        {OSRS_REACH_BLOCK_WEST, 0, 0, OSRS_REACH_BLOCK_SOUTH},
        {OSRS_REACH_BLOCK_WEST, OSRS_REACH_BLOCK_NORTH, 0, 0},
        {0, OSRS_REACH_BLOCK_NORTH, OSRS_REACH_BLOCK_EAST, 0},
    },
};

static const uint32_t osrs_reach_diagonal_side_masks[4] = {
    COLLISION_WALL_EAST, COLLISION_WALL_SOUTH,
    COLLISION_WALL_WEST, COLLISION_WALL_NORTH,
};

static const uint32_t osrs_reach_wall_decor_side_masks[4][4] = {
    {OSRS_REACH_SIDE_CLOSED, OSRS_REACH_SIDE_CLOSED, COLLISION_WALL_WEST, COLLISION_WALL_NORTH},
    {COLLISION_WALL_EAST, OSRS_REACH_SIDE_CLOSED, OSRS_REACH_SIDE_CLOSED, COLLISION_WALL_NORTH},
    {COLLISION_WALL_EAST, COLLISION_WALL_SOUTH, OSRS_REACH_SIDE_CLOSED, OSRS_REACH_SIDE_CLOSED},
    {OSRS_REACH_SIDE_CLOSED, COLLISION_WALL_SOUTH, COLLISION_WALL_WEST, OSRS_REACH_SIDE_CLOSED},
};

static inline int osrs_reach_side_open(uint32_t mask, uint32_t src_flags) {
    return mask != OSRS_REACH_SIDE_CLOSED && (src_flags & mask) == 0;
}

static inline int osrs_reach_rectangle_1(
    uint32_t src_flags,
    int sx,
    int sy,
    int tx,
    int ty,
    int width,
    int length,
    uint32_t block_access
) {
    int east = tx + width - 1;
    int north = ty + length - 1;
    if (sx == tx - 1 && sy >= ty && sy <= north)
        return (src_flags & COLLISION_WALL_EAST) == 0 &&
            (block_access & OSRS_BLOCK_ACCESS_WEST) == 0;
    if (sx == east + 1 && sy >= ty && sy <= north)
        return (src_flags & COLLISION_WALL_WEST) == 0 &&
            (block_access & OSRS_BLOCK_ACCESS_EAST) == 0;
    if (sy + 1 == ty && sx >= tx && sx <= east)
        return (src_flags & COLLISION_WALL_NORTH) == 0 &&
            (block_access & OSRS_BLOCK_ACCESS_SOUTH) == 0;
    return sy == north + 1 && sx >= tx && sx <= east &&
        (src_flags & COLLISION_WALL_SOUTH) == 0 &&
        (block_access & OSRS_BLOCK_ACCESS_NORTH) == 0;
}

/* rsmod ReachStrategy.reached for a size-1 source standing at (sx, sy) whose own collision flags are src_flags. */
static inline int osrs_reach_size1(
    uint32_t src_flags,
    int sx,
    int sy,
    int tx,
    int ty,
    const OsrsLocReach* reach
) {
    int shape = reach->shape;
    if (shape != OSRS_REACH_SHAPE_ENTITY && sx == tx && sy == ty) return 1;
    if (shape == OSRS_REACH_SHAPE_ENTITY ||
            shape == 10 || shape == 11 || shape == 22) {
        int width = osrs_reach_rotated_width(reach);
        int length = osrs_reach_rotated_length(reach);
        int inside = sx >= tx && sx < tx + width && sy >= ty && sy < ty + length;
        if (inside) return shape != OSRS_REACH_SHAPE_ENTITY;
        return osrs_reach_rectangle_1(
            src_flags, sx, sy, tx, ty, width, length,
            osrs_reach_rotated_block_access(reach));
    }
    int side = osrs_reach_side(sx, sy, tx, ty);
    if (side < 0) return 0;
    if (shape == 0 || shape == 2)
        return osrs_reach_side_open(
            osrs_reach_wall_side_masks[shape >> 1][reach->angle][side],
            src_flags);
    if (shape == 8 || shape == 9)
        return osrs_reach_side_open(
            osrs_reach_diagonal_side_masks[side], src_flags);
    if (shape == 6 || shape == 7) {
        int angle = shape == 7 ? (reach->angle + 2) & 3 : reach->angle;
        return osrs_reach_side_open(
            osrs_reach_wall_decor_side_masks[angle][side], src_flags);
    }
    return 0;
}

/* LostCity inOperableDistance for a ground obj: standing on it, or reachedEntity on its 1x1 rectangle. */
static inline int osrs_reach_obj(
    uint32_t src_flags,
    int sx,
    int sy,
    int ox,
    int oy
) {
    const OsrsLocReach entity = {
        .shape = OSRS_REACH_SHAPE_ENTITY, .width = 1, .length = 1,
    };
    return (sx == ox && sy == oy) ||
        osrs_reach_size1(src_flags, sx, sy, ox, oy, &entity);
}

typedef enum {
    ROUTE_REACHED_TARGET = 0,
    ROUTE_REACHED_FALLBACK,
    ROUTE_UNREACHABLE,
    ROUTE_INVALID_INPUT,
} EncounterRouteOutcome;

typedef enum {
    ENCOUNTER_ROUTE_TARGET_TILE = 0,
    ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY,
    ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE,
    ENCOUNTER_ROUTE_TARGET_LOC_REACH,
    ENCOUNTER_ROUTE_TARGET_OBJ,
} EncounterRouteTargetKind;
#define ENCOUNTER_ROUTE_TARGET_KIND_COUNT 5
typedef enum {
    ENCOUNTER_ROUTE_MOVEMENT_WALK = 0,
    ENCOUNTER_ROUTE_MOVEMENT_RUN,
} EncounterRouteMovementMode;
typedef enum {
    ENCOUNTER_ROUTE_RESULT_FULL = 0,
    ENCOUNTER_ROUTE_RESULT_NEXT_STEPS,
} EncounterRouteResultDetail;


typedef enum {
    ENCOUNTER_ROUTE_ATTACK_GEOMETRY_QUERY = 0,
    ENCOUNTER_ROUTE_ATTACK_GEOMETRY_TOPOLOGY,
} EncounterRouteAttackGeometry;

typedef enum {
    ENCOUNTER_ROUTE_COST_OSRS = 0,
    ENCOUNTER_ROUTE_COST_SOUTH_FIRST,
    ENCOUNTER_ROUTE_COST_DIRECT,
    ENCOUNTER_ROUTE_COST_SOUTH_FIRST_BFS,
    ENCOUNTER_ROUTE_COST_SOUTH_FIRST_REVERSE,
    ENCOUNTER_ROUTE_COST_OSRS_TARGET_BFS,
} EncounterRouteCostPolicy;
static inline int encounter_route_cost_is_osrs(
    EncounterRouteCostPolicy policy
) {
    return policy == ENCOUNTER_ROUTE_COST_OSRS ||
        policy == ENCOUNTER_ROUTE_COST_OSRS_TARGET_BFS;
}

typedef int (*encounter_route_blocked_fn)(
    void* ctx,
    int x,
    int y,
    int size);

typedef struct {
    encounter_route_blocked_fn is_blocked;
    void* ctx;
    uint64_t revision;
} EncounterRouteBlockers;

/* Static walk component of a tile (0 = no step enters it): a walk from a tile of component c > 0 stays in c.
   Set by world windows (world_reach.h), of = NULL on arena grids. */
typedef uint32_t (*encounter_route_component_fn)(const void* ctx, int x, int y);

/* Makes the step masks and transposed bitplanes of local columns [c0, c1] readable.
   NULL: all readable. Set only when the world field answers the solve. */
typedef void (*encounter_route_cover_fn)(const void* ctx, int c0, int c1);

/* Fills out[lx] (for lx in [x0-origin_x .. x1-origin_x]) with bits set for tiles in [x0..x1] x [y0..y1] whose
   live component equals comp. */
typedef void (*encounter_route_comp_mask_fn)(
    const void* ctx,
    int x0,
    int y0,
    int x1,
    int y1,
    uint32_t comp,
    int origin_x,
    int origin_y,
    unsigned __int128* out
);

typedef struct {
    encounter_route_component_fn of;
    const void* ctx;
    encounter_route_cover_fn cover;
    const unsigned __int128* step_planes;
    encounter_route_comp_mask_fn box_mask;
} EncounterRouteComponents;

/* Supply a finalized topology for an arena, or a clipped step grid for a world window. */
typedef struct {
    const EncounterArenaTopology* topology;
    EncounterRouteBlockers blockers;
    int source_x;
    int source_y;
    int actor_size;
    int target_x;
    int target_y;
    int target_size;
    EncounterRouteTargetKind target_kind;
    int attack_range;
    EncounterRouteAttackGeometry attack_geometry;
    const CollisionMap* collision_map;
    int world_offset_x;
    int world_offset_y;
    const OsrsLosQuery* los_query;
    EncounterRouteMovementMode movement_mode;
    EncounterRouteCostPolicy cost_policy;
    EncounterRouteResultDetail result_detail;
    const OsrsStepGrid* grid;
    OsrsLocReach loc;
    EncounterRouteComponents components;
} EncounterRouteInput;

static inline const OsrsStepGrid* encounter_route_grid(const EncounterRouteInput* input) {
    return input->topology ? &input->topology->grid : input->grid;
}

typedef struct {
    EncounterRouteOutcome outcome;
    int destination_x;
    int destination_y;
    int first_dx;
    int first_dy;
    int run_dx;
    int run_dy;
    uint16_t distance;
    uint8_t waypoint_count;
    int waypoint_x[ENCOUNTER_ROUTE_MAX_WAYPOINTS];
    int waypoint_y[ENCOUNTER_ROUTE_MAX_WAYPOINTS];
} EncounterRouteResult;

/* Lazily expanded BFS from one source, keyed on (grid, grid revision, blockers, source, actor size).
   Tile arrays are indexed local_x * grid height + local_y, bitsets by the packed tile. */
typedef struct {
    const OsrsStepGrid* grid;
    void* blocker_ctx;
    encounter_route_blocked_fn blocker;
    uint64_t grid_revision;
    uint64_t blocker_revision;
    int source_x;
    int source_y;
    uint16_t visited_count;
    uint16_t expanded_count;
    uint8_t actor_size;
    uint8_t valid;
    uint16_t* depth;
    uint16_t* queue;
    int8_t* via;
    uint64_t* visited;
    uint64_t* blocker_known;
    uint64_t* blocker_value;
} EncounterSourceRouteField;
#define ENCOUNTER_SOURCE_ROUTE_CACHE_SETS 32
#define ENCOUNTER_SOURCE_ROUTE_CACHE_WAYS 8
#define ENCOUNTER_REVERSE_ROUTE_CACHE_SLOTS 4
#define ENCOUNTER_SOURCE_ROUTE_CACHE_SLOTS \
    (ENCOUNTER_SOURCE_ROUTE_CACHE_SETS * ENCOUNTER_SOURCE_ROUTE_CACHE_WAYS)

typedef struct {
    const OsrsStepGrid* grid;
    void* blocker_ctx;
    encounter_route_blocked_fn blocker;
    uint64_t grid_revision;
    uint64_t blocker_revision;
    int target_x;
    int target_y;
    uint32_t* depth_generation;
    uint16_t* queue;
    uint16_t head;
    uint16_t tail;
    uint16_t generation;
    uint8_t actor_size;
    uint8_t target_size;
    uint8_t outcome;
    uint8_t valid;
} EncounterReverseRouteField;

#define OSRS_WORLD_BP_POOL_CAP 16384
#define OSRS_WORLD_BP_MAX_LAYERS 512

/* Route solver scratch for grids up to dimension x dimension tiles, dimension = 1 << pack_shift.
   Packed local tile = (local_x << pack_shift) | local_y. One heap block owns every array. */
typedef struct {
    int dimension;
    int pack_shift;
    int source_sets;
    int source_ways;
    int reverse_slots;
    size_t bytes;
    uint16_t current_generation;
    uint8_t next_reverse_field;
    uint64_t field_builds, field_nodes;
    uint16_t* generation;
    uint16_t* target_generation;
    uint16_t* queue;
    uint16_t* depth;
    int8_t* via;
    uint16_t* blocker_generation;
    uint8_t* blocker_value;
    EncounterSourceRouteField* source_fields;
    EncounterReverseRouteField* reverse_fields;
    uint8_t* next_source_field;
    unsigned __int128* bp_pool;
    uint32_t* bp_layer_off;
    uint8_t* bp_layer_c0;
    uint8_t* bp_layer_c1;
} EncounterRouteScratch;

#define OSRS_ROUTE_WINDOW_SHIFT 7
#define OSRS_ROUTE_WINDOW_MAX (1 << OSRS_ROUTE_WINDOW_SHIFT)
#define OSRS_WORLD_ROUTE_SOURCE_SETS 1
#define OSRS_WORLD_ROUTE_SOURCE_WAYS 1

static inline size_t encounter_route_scratch_carve(
    size_t* offset,
    size_t bytes
) {
    size_t start = (*offset + 63) & ~(size_t)63;
    *offset = start + bytes;
    return start;
}

static inline size_t encounter_route_scratch_layout(
    EncounterRouteScratch* scratch,
    unsigned char* base
) {
    size_t tiles = (size_t)scratch->dimension * (size_t)scratch->dimension;
    size_t words = tiles / 64;
    int source_slots = scratch->source_sets * scratch->source_ways;
    size_t offset = sizeof(EncounterRouteScratch);
    size_t at[7];
    at[0] = encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
    at[1] = encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
    at[2] = encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
    at[3] = encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
    at[4] = encounter_route_scratch_carve(&offset, tiles * sizeof(int8_t));
    at[5] = encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
    at[6] = encounter_route_scratch_carve(&offset, tiles * sizeof(uint8_t));
    size_t source_at = encounter_route_scratch_carve(
        &offset, (size_t)source_slots * sizeof(EncounterSourceRouteField));
    size_t reverse_at = encounter_route_scratch_carve(
        &offset,
        (size_t)scratch->reverse_slots * sizeof(EncounterReverseRouteField));
    size_t next_source_at = encounter_route_scratch_carve(
        &offset, (size_t)scratch->source_sets);
    size_t source_arrays_at[ENCOUNTER_SOURCE_ROUTE_CACHE_SLOTS][6];
    for (int slot = 0; slot < source_slots; slot++) {
        source_arrays_at[slot][0] =
            encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
        source_arrays_at[slot][1] =
            encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
        source_arrays_at[slot][2] =
            encounter_route_scratch_carve(&offset, tiles * sizeof(int8_t));
        for (int bitset = 3; bitset < 6; bitset++)
            source_arrays_at[slot][bitset] = encounter_route_scratch_carve(
                &offset, words * sizeof(uint64_t));
    }
    size_t reverse_arrays_at[ENCOUNTER_REVERSE_ROUTE_CACHE_SLOTS][2];
    for (int slot = 0; slot < scratch->reverse_slots; slot++) {
        reverse_arrays_at[slot][0] =
            encounter_route_scratch_carve(&offset, tiles * sizeof(uint32_t));
        reverse_arrays_at[slot][1] =
            encounter_route_scratch_carve(&offset, tiles * sizeof(uint16_t));
    }
    size_t bp_at[4] = {0, 0, 0, 0};
    if (scratch->pack_shift == OSRS_ROUTE_WINDOW_SHIFT) {
        bp_at[0] = encounter_route_scratch_carve(
            &offset, OSRS_WORLD_BP_POOL_CAP * sizeof(unsigned __int128));
        bp_at[1] = encounter_route_scratch_carve(
            &offset, OSRS_WORLD_BP_MAX_LAYERS * sizeof(uint32_t));
        bp_at[2] = encounter_route_scratch_carve(
            &offset, OSRS_WORLD_BP_MAX_LAYERS * sizeof(uint8_t));
        bp_at[3] = encounter_route_scratch_carve(
            &offset, OSRS_WORLD_BP_MAX_LAYERS * sizeof(uint8_t));
    }
    if (!base) return offset;
    if (scratch->pack_shift == OSRS_ROUTE_WINDOW_SHIFT) {
        scratch->bp_pool = (unsigned __int128*)(base + bp_at[0]);
        scratch->bp_layer_off = (uint32_t*)(base + bp_at[1]);
        scratch->bp_layer_c0 = (uint8_t*)(base + bp_at[2]);
        scratch->bp_layer_c1 = (uint8_t*)(base + bp_at[3]);
    }
    scratch->generation = (uint16_t*)(base + at[0]);
    scratch->target_generation = (uint16_t*)(base + at[1]);
    scratch->queue = (uint16_t*)(base + at[2]);
    scratch->depth = (uint16_t*)(base + at[3]);
    scratch->via = (int8_t*)(base + at[4]);
    scratch->blocker_generation = (uint16_t*)(base + at[5]);
    scratch->blocker_value = (uint8_t*)(base + at[6]);
    scratch->source_fields = (EncounterSourceRouteField*)(base + source_at);
    scratch->reverse_fields = (EncounterReverseRouteField*)(base + reverse_at);
    scratch->next_source_field = base + next_source_at;
    for (int slot = 0; slot < source_slots; slot++) {
        EncounterSourceRouteField* field = &scratch->source_fields[slot];
        field->depth = (uint16_t*)(base + source_arrays_at[slot][0]);
        field->queue = (uint16_t*)(base + source_arrays_at[slot][1]);
        field->via = (int8_t*)(base + source_arrays_at[slot][2]);
        field->visited = (uint64_t*)(base + source_arrays_at[slot][3]);
        field->blocker_known = (uint64_t*)(base + source_arrays_at[slot][4]);
        field->blocker_value = (uint64_t*)(base + source_arrays_at[slot][5]);
    }
    for (int slot = 0; slot < scratch->reverse_slots; slot++) {
        EncounterReverseRouteField* field = &scratch->reverse_fields[slot];
        field->depth_generation =
            (uint32_t*)(base + reverse_arrays_at[slot][0]);
        field->queue = (uint16_t*)(base + reverse_arrays_at[slot][1]);
    }
    return offset;
}

/* Allocates zeroed scratch for grids up to (1 << pack_shift) tiles per side. source_sets is a power of two.
   Aborts on bad sizes or allocation failure. Release with free(). */
static inline EncounterRouteScratch* encounter_route_scratch_create(
    int pack_shift,
    int source_sets,
    int source_ways,
    int reverse_slots
) {
    if (pack_shift < 6 || pack_shift > OSRS_ROUTE_WINDOW_SHIFT ||
            source_sets < 1 ||
            source_sets > ENCOUNTER_SOURCE_ROUTE_CACHE_SETS ||
            (source_sets & (source_sets - 1)) != 0 ||
            source_ways < 1 ||
            source_ways > ENCOUNTER_SOURCE_ROUTE_CACHE_WAYS ||
            reverse_slots < 0 ||
            reverse_slots > ENCOUNTER_REVERSE_ROUTE_CACHE_SLOTS) {
        fprintf(stderr, "invalid OSRS route scratch shape %d/%d/%d/%d\n",
            pack_shift, source_sets, source_ways, reverse_slots);
        abort();
    }
    EncounterRouteScratch shape = {
        .dimension = 1 << pack_shift,
        .pack_shift = pack_shift,
        .source_sets = source_sets,
        .source_ways = source_ways,
        .reverse_slots = reverse_slots,
    };
    size_t bytes = encounter_route_scratch_layout(&shape, NULL);
    unsigned char* base = (unsigned char*)calloc(1, bytes);
    if (!base) {
        fprintf(stderr, "OSRS route scratch allocation failed\n");
        abort();
    }
    EncounterRouteScratch* scratch = (EncounterRouteScratch*)base;
    *scratch = shape;
    scratch->bytes = bytes;
    encounter_route_scratch_layout(scratch, base);
    return scratch;
}

// Heap, not TLS: each TU that includes this header would otherwise reserve
// ~5.6MB of pthread stack (local-exec TLS). The trainer links two such TUs,
// leaving a few KB of worker stack; CUDA kernel launch then SIGSEGVs.
static EncounterRouteScratch* encounter_route_scratch_get(void) {
    static OSRS_THREAD_LOCAL EncounterRouteScratch* scratch;
    if (!scratch)
        scratch = encounter_route_scratch_create(
            6,
            ENCOUNTER_SOURCE_ROUTE_CACHE_SETS,
            ENCOUNTER_SOURCE_ROUTE_CACHE_WAYS,
            ENCOUNTER_REVERSE_ROUTE_CACHE_SLOTS);
    return scratch;
}

/* Scratch for one world worker thread: 128x128 OSRS route window, OSRS_WORLD_ROUTE_SOURCE_SETS x WAYS cached source
   fields (~86 KB each, touched only when used), no reverse cache. Every window routed with it must pass
   osrs_step_grid_require_clipped when built. */
static inline EncounterRouteScratch* osrs_world_route_scratch_create(void) {
    return encounter_route_scratch_create(
        OSRS_ROUTE_WINDOW_SHIFT, OSRS_WORLD_ROUTE_SOURCE_SETS, OSRS_WORLD_ROUTE_SOURCE_WAYS, 0);
}

static inline uint16_t encounter_route_next_generation(
    EncounterRouteScratch* scratch
) {
    scratch->current_generation++;
    if (scratch->current_generation != 0)
        return scratch->current_generation;
    size_t tiles = (size_t)scratch->dimension * (size_t)scratch->dimension;
    memset(scratch->generation, 0, tiles * sizeof(scratch->generation[0]));
    memset(scratch->target_generation, 0,
        tiles * sizeof(scratch->target_generation[0]));
    memset(scratch->blocker_generation, 0,
        tiles * sizeof(scratch->blocker_generation[0]));
    return ++scratch->current_generation;
}
static inline int encounter_route_is_target(
    const EncounterRouteInput* input,
    int x,
    int y
);
static inline int encounter_route_target_width(
    const EncounterRouteInput* input
) {
    return input->target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH
        ? osrs_reach_rotated_width(&input->loc)
        : input->target_size;
}

static inline int encounter_route_target_length(
    const EncounterRouteInput* input
) {
    return input->target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH
        ? osrs_reach_rotated_length(&input->loc)
        : input->target_size;
}

static inline void encounter_route_mark_targets(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    uint16_t generation
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE) {
        int local_x = input->target_x - grid->origin_x;
        int local_y = input->target_y - grid->origin_y;
        scratch->target_generation[
            local_x * grid->height + local_y] = generation;
        return;
    }
    int margin = input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE
        ? input->attack_range
        : 1;
    int min_x = input->target_x - margin;
    int min_y = input->target_y - margin;
    int max_x = input->target_x + encounter_route_target_width(input) - 1 +
        margin;
    int max_y = input->target_y + encounter_route_target_length(input) - 1 +
        margin;
    if (min_x < grid->origin_x) min_x = grid->origin_x;
    if (min_y < grid->origin_y) min_y = grid->origin_y;
    int grid_max_x = grid->origin_x + grid->width - 1;
    int grid_max_y = grid->origin_y + grid->height - 1;
    if (max_x > grid_max_x) max_x = grid_max_x;
    if (max_y > grid_max_y) max_y = grid_max_y;
    for (int x = min_x; x <= max_x; x++) {
        for (int y = min_y; y <= max_y; y++) {
            if (!encounter_route_is_target(input, x, y)) continue;
            int local_x = x - grid->origin_x;
            int local_y = y - grid->origin_y;
            scratch->target_generation[
                local_x * grid->height + local_y] = generation;
        }
    }
}

static inline int encounter_route_abs(int value) {
    return value < 0 ? -value : value;
}

static inline int encounter_route_dynamic_blocked(
    const EncounterRouteInput* input,
    int x,
    int y
) {
    return input->blockers.is_blocked &&
        input->blockers.is_blocked(
            input->blockers.ctx, x, y, input->actor_size);
}

static inline int encounter_route_step_allowed(
    const EncounterRouteInput* input,
    int x,
    int y,
    int dx,
    int dy
) {
    if (!osrs_step_grid_step_allowed(
            encounter_route_grid(input), x, y, input->actor_size, dx, dy))
        return 0;
    if (encounter_route_dynamic_blocked(input, x + dx, y + dy))
        return 0;
    if (dx != 0 && dy != 0 &&
            (encounter_route_dynamic_blocked(input, x + dx, y) ||
             encounter_route_dynamic_blocked(input, x, y + dy)))
        return 0;
    return 1;
}
static inline int encounter_route_dynamic_blocked_cached_at_index(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    uint16_t generation,
    int x,
    int y,
    int index
) {
    if (!input->blockers.is_blocked) return 0;
    if (scratch->blocker_generation[index] != generation) {
        scratch->blocker_generation[index] = generation;
        scratch->blocker_value[index] =
            (uint8_t)encounter_route_dynamic_blocked(input, x, y);
    }
    return scratch->blocker_value[index];
}





static inline int encounter_route_footprints_cardinal_adjacent(
    int actor_x,
    int actor_y,
    int actor_size,
    int target_x,
    int target_y,
    int target_size
) {
    int64_t actor_max_x = (int64_t)actor_x + actor_size - 1;
    int64_t actor_max_y = (int64_t)actor_y + actor_size - 1;
    int64_t target_max_x = (int64_t)target_x + target_size - 1;
    int64_t target_max_y = (int64_t)target_y + target_size - 1;
    int x_overlap =
        (int64_t)actor_x <= target_max_x &&
        (int64_t)target_x <= actor_max_x;
    int y_overlap =
        (int64_t)actor_y <= target_max_y &&
        (int64_t)target_y <= actor_max_y;
    return
        (actor_max_x + 1 == target_x && y_overlap) ||
        (target_max_x + 1 == actor_x && y_overlap) ||
        (actor_max_y + 1 == target_y && x_overlap) ||
        (target_max_y + 1 == actor_y && x_overlap);
}

static inline int encounter_route_cardinal_edge_open(
    const EncounterRouteInput* input,
    int actor_x,
    int actor_y
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int actor_max_x = actor_x + input->actor_size - 1;
    int actor_max_y = actor_y + input->actor_size - 1;
    int target_max_x = input->target_x + input->target_size - 1;
    int target_max_y = input->target_y + input->target_size - 1;
    if (actor_max_x + 1 == input->target_x) {
        int min_y = actor_y > input->target_y ? actor_y : input->target_y;
        int max_y = actor_max_y < target_max_y ? actor_max_y : target_max_y;
        for (int y = min_y; y <= max_y; y++) {
            int index = osrs_step_grid_index(grid, actor_max_x, y);
            if ((grid->flags[index] & COLLISION_WALL_EAST) == 0)
                return 1;
        }
        return 0;
    }
    if (target_max_x + 1 == actor_x) {
        int min_y = actor_y > input->target_y ? actor_y : input->target_y;
        int max_y = actor_max_y < target_max_y ? actor_max_y : target_max_y;
        for (int y = min_y; y <= max_y; y++) {
            int index = osrs_step_grid_index(grid, actor_x, y);
            if ((grid->flags[index] & COLLISION_WALL_WEST) == 0)
                return 1;
        }
        return 0;
    }
    if (actor_max_y + 1 == input->target_y) {
        int min_x = actor_x > input->target_x ? actor_x : input->target_x;
        int max_x = actor_max_x < target_max_x ? actor_max_x : target_max_x;
        for (int x = min_x; x <= max_x; x++) {
            int index = osrs_step_grid_index(grid, x, actor_max_y);
            if ((grid->flags[index] & COLLISION_WALL_NORTH) == 0)
                return 1;
        }
        return 0;
    }
    if (target_max_y + 1 == actor_y) {
        int min_x = actor_x > input->target_x ? actor_x : input->target_x;
        int max_x = actor_max_x < target_max_x ? actor_max_x : target_max_x;
        for (int x = min_x; x <= max_x; x++) {
            int index = osrs_step_grid_index(grid, x, actor_y);
            if ((grid->flags[index] & COLLISION_WALL_SOUTH) == 0)
                return 1;
        }
        return 0;
    }
    return 0;
}


static inline int encounter_route_is_target(
    const EncounterRouteInput* input,
    int x,
    int y
) {
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE)
        return x == input->target_x && y == input->target_y;
    const OsrsStepGrid* grid = encounter_route_grid(input);
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE) {
        if (input->attack_geometry ==
                ENCOUNTER_ROUTE_ATTACK_GEOMETRY_TOPOLOGY) {
            return encounter_arena_topology_player_can_attack_trusted(
                grid->los_topology,
                x,
                y,
                input->target_x,
                input->target_y,
                input->target_size,
                input->attack_range);
        }
        if (!input->topology && input->attack_range == 1)
            return encounter_route_cardinal_edge_open(input, x, y);
        return encounter_attack_position_valid(
            x, y,
            input->target_x, input->target_y, input->target_size,
            input->attack_range,
            input->collision_map,
            input->world_offset_x,
            input->world_offset_y,
            input->los_query);
    }
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH)
        return osrs_reach_size1(
            grid->flags[osrs_step_grid_index(grid, x, y)],
            x, y, input->target_x, input->target_y, &input->loc);
    return encounter_route_footprints_cardinal_adjacent(
            x, y, input->actor_size,
            input->target_x, input->target_y, input->target_size) &&
        encounter_route_cardinal_edge_open(input, x, y);
}

static inline int encounter_route_target_distance_squared(
    const EncounterRouteInput* input,
    int x,
    int y
) {
    int64_t target_max_x =
        (int64_t)input->target_x + encounter_route_target_width(input) - 1;
    int64_t target_max_y =
        (int64_t)input->target_y + encounter_route_target_length(input) - 1;
    int64_t actor_max_x = (int64_t)x + input->actor_size - 1;
    int64_t actor_max_y = (int64_t)y + input->actor_size - 1;
    int64_t dx = 0;
    int64_t dy = 0;
    if (actor_max_x < input->target_x) dx = input->target_x - actor_max_x;
    else if (target_max_x < x) dx = (int64_t)x - target_max_x;
    if (actor_max_y < input->target_y) dy = input->target_y - actor_max_y;
    else if (target_max_y < y) dy = (int64_t)y - target_max_y;
    int64_t squared = dx * dx + dy * dy;
    return squared > INT_MAX ? INT_MAX : (int)squared;
}

static inline int encounter_route_input_valid(
    const EncounterRouteInput* input
) {
    if (!input) return 0;
    if (input->topology && (!input->topology->finalized || input->grid)) return 0;
    const OsrsStepGrid* grid = encounter_route_grid(input);
    if (!grid || !grid->step_masks[0]) return 0;
    if (input->actor_size < 1 ||
            input->actor_size > grid->max_footprint_size)
        return 0;
    if (input->target_kind < ENCOUNTER_ROUTE_TARGET_TILE ||
            input->target_kind > ENCOUNTER_ROUTE_TARGET_OBJ)
        return 0;
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH) {
        if (input->actor_size != 1 || input->loc.angle > 3 ||
                input->loc.width < 1 || input->loc.length < 1)
            return 0;
    } else if (input->target_size < 1) {
        return 0;
    }
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE) {
        if (input->actor_size != 1 || input->attack_range < 1)
            return 0;
        if (input->attack_geometry ==
                ENCOUNTER_ROUTE_ATTACK_GEOMETRY_QUERY &&
                !osrs_los_query_valid(input->los_query, input->attack_range))
            return 0;
        if (input->attack_geometry <
                ENCOUNTER_ROUTE_ATTACK_GEOMETRY_QUERY ||
                input->attack_geometry >
                ENCOUNTER_ROUTE_ATTACK_GEOMETRY_TOPOLOGY)
            return 0;
        if (input->attack_geometry ==
                ENCOUNTER_ROUTE_ATTACK_GEOMETRY_TOPOLOGY) {
            if (!grid->los_topology ||
                    input->target_size >
                    grid->max_footprint_size)
                return 0;
            if (!osrs_step_grid_footprint_in_bounds(
                    grid,
                    input->target_x,
                    input->target_y,
                    input->target_size))
                return 0;
        }
    }
    if (input->movement_mode < ENCOUNTER_ROUTE_MOVEMENT_WALK ||
            input->movement_mode > ENCOUNTER_ROUTE_MOVEMENT_RUN)
        return 0;
    if (input->cost_policy < ENCOUNTER_ROUTE_COST_OSRS ||
            input->cost_policy > ENCOUNTER_ROUTE_COST_OSRS_TARGET_BFS)
        return 0;
    if (input->blockers.is_blocked && input->blockers.revision == 0) return 0;
    if (osrs_step_grid_footprint_blocked(
            grid,
            input->source_x,
            input->source_y,
            input->actor_size))
        return 0;
    return 1;
}

static inline void encounter_route_parent(
    const OsrsStepGrid* grid,
    int via,
    int* x,
    int* y
) {
    if (via == VIA_NONE || via == VIA_START) {
        fprintf(stderr, "broken OSRS route parent at (%d,%d)\n", *x, *y);
        abort();
    }
    if (via & VIA_W) (*x)++;
    else if (via & VIA_E) (*x)--;
    if (via & VIA_S) (*y)++;
    else if (via & VIA_N) (*y)--;
    if (*x < 0 || *x >= grid->width ||
            *y < 0 || *y >= grid->height) {
        fprintf(stderr, "OSRS route parent left the grid\n");
        abort();
    }
}

static inline void encounter_route_build_result_path(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    EncounterRouteResult* result,
    int destination_x,
    int destination_y,
    uint16_t generation
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int source_x = input->source_x - grid->origin_x;
    int source_y = input->source_y - grid->origin_y;
    int current_x = destination_x;
    int current_y = destination_y;
    int destination_index = current_x * grid->height + current_y;
    uint16_t distance = scratch->depth[destination_index];
    result->distance = distance;
    result->destination_x = grid->origin_x + destination_x;
    result->destination_y = grid->origin_y + destination_y;

    int first_x = source_x;
    int first_y = source_y;
    int second_x = source_x;
    int second_y = source_y;
    int direction = -1;
    while (current_x != source_x || current_y != source_y) {
        int index = current_x * grid->height + current_y;
        if (scratch->generation[index] != generation) {
            fprintf(stderr, "OSRS route read unstamped parent\n");
            abort();
        }
        uint16_t depth = scratch->depth[index];
        if (depth == 1) {
            first_x = current_x;
            first_y = current_y;
        } else if (depth == 2) {
            second_x = current_x;
            second_y = current_y;
        }
        int next_direction = scratch->via[index];
        if (direction != next_direction) {
            direction = next_direction;
            int count = result->waypoint_count;
            if (count == ENCOUNTER_ROUTE_MAX_WAYPOINTS) count--;
            memmove(
                &result->waypoint_x[1],
                &result->waypoint_x[0],
                (size_t)count * sizeof(result->waypoint_x[0]));
            memmove(
                &result->waypoint_y[1],
                &result->waypoint_y[0],
                (size_t)count * sizeof(result->waypoint_y[0]));
            result->waypoint_x[0] = grid->origin_x + current_x;
            result->waypoint_y[0] = grid->origin_y + current_y;
            result->waypoint_count = (uint8_t)(count + 1);
        }

        encounter_route_parent(grid, next_direction, &current_x, &current_y);
    }
    if (distance == 0) return;
    result->first_dx = first_x - source_x;
    result->first_dy = first_y - source_y;
    if (distance >= 2 &&
            input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN) {
        result->run_dx = second_x - first_x;
        result->run_dy = second_y - first_y;
    }
}
static inline int encounter_route_destination_allowed(
    const EncounterRouteInput* input,
    int x,
    int y
) {
    return
        !osrs_step_grid_footprint_blocked(
            encounter_route_grid(input), x, y, input->actor_size) &&
        !encounter_route_dynamic_blocked(input, x, y);
}

typedef struct {
    int dx, dy, count;
} EncounterRouteLeg;

/* A direct route takes all cardinal steps before any diagonal steps. */
static inline void encounter_route_direct_parts(
    const EncounterRouteInput* input,
    int destination_x,
    int destination_y,
    EncounterRouteLeg legs[2]
) {
    int dx = destination_x - input->source_x;
    int dy = destination_y - input->source_y;
    int ax = encounter_route_abs(dx), ay = encounter_route_abs(dy);
    int sx = (dx > 0) - (dx < 0), sy = (dy > 0) - (dy < 0);
    legs[0] = (EncounterRouteLeg){ax > ay ? sx : 0, ay > ax ? sy : 0, encounter_route_abs(ax - ay)};
    legs[1] = (EncounterRouteLeg){sx, sy, ax < ay ? ax : ay};
}

static inline int encounter_route_direction_rank(
    const EncounterRouteInput* input,
    int dx,
    int dy
) {
    const int8_t* rank_dx = encounter_route_cost_is_osrs(input->cost_policy)
        ? encounter_route_osrs_dx
        : encounter_route_south_dx;
    const int8_t* rank_dy = encounter_route_cost_is_osrs(input->cost_policy)
        ? encounter_route_osrs_dy
        : encounter_route_south_dy;
    for (int rank = 0; rank < 8; rank++) {
        if (rank_dx[rank] == dx && rank_dy[rank] == dy) return rank;
    }
    abort();
}

static inline int encounter_route_direct_candidate_before(
    const EncounterRouteInput* input,
    int candidate_x,
    int candidate_y,
    int selected_x,
    int selected_y
) {
    if (selected_x == INT_MIN) return 1;
    EncounterRouteLeg a[2], b[2];
    encounter_route_direct_parts(input, candidate_x, candidate_y, a);
    encounter_route_direct_parts(input, selected_x, selected_y, b);
    int da = a[0].count + a[1].count, db = b[0].count + b[1].count;
    if (da != db) return da < db;
    /* Both neighbour orders put every cardinal before every diagonal. After a
       shared prefix the longer cardinal leg wins, regardless of the turn. */
    for (int i = 0; i < 2; i++) {
        if (a[i].count && b[i].count && (a[i].dx != b[i].dx || a[i].dy != b[i].dy))
            return encounter_route_direction_rank(input, a[i].dx, a[i].dy) <
                   encounter_route_direction_rank(input, b[i].dx, b[i].dy);
        if (a[i].count != b[i].count) return a[i].count > b[i].count;
    }
    return 0;
}

/* Both the grid solver and the world's zone fast path have checked these legs. */
static inline int encounter_route_direct_result(
    const EncounterRouteInput* input,
    const EncounterRouteLeg legs[2],
    int destination_x,
    int destination_y,
    EncounterRouteResult* result
) {
    result->outcome = ROUTE_REACHED_TARGET;
    result->destination_x = destination_x;
    result->destination_y = destination_y;
    result->distance = (uint16_t)(legs[0].count + legs[1].count);
    if (!result->distance) return 1;
    const EncounterRouteLeg* first = legs[0].count ? &legs[0] : &legs[1];
    result->first_dx = first->dx;
    result->first_dy = first->dy;
    if (result->distance >= 2 && input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN) {
        const EncounterRouteLeg* second = legs[0].count >= 2 ? &legs[0] : &legs[1];
        result->run_dx = second->dx;
        result->run_dy = second->dy;
    }
    if (legs[0].count && legs[1].count) {
        result->waypoint_x[0] = input->source_x + legs[0].dx * legs[0].count;
        result->waypoint_y[0] = input->source_y + legs[0].dy * legs[0].count;
        result->waypoint_count = 1;
    }
    result->waypoint_x[result->waypoint_count] = destination_x;
    result->waypoint_y[result->waypoint_count] = destination_y;
    result->waypoint_count++;
    return 1;
}

static inline int encounter_route_try_direct_destination(
    const EncounterRouteInput* input,
    int destination_x,
    int destination_y,
    EncounterRouteResult* result
) {
    EncounterRouteLeg legs[2];
    encounter_route_direct_parts(input, destination_x, destination_y, legs);
    int x = input->source_x, y = input->source_y;
    for (int i = 0; i < 2; i++) {
        int dx = legs[i].dx, dy = legs[i].dy;
        for (int step = 0; step < legs[i].count; step++) {
            if (!encounter_route_step_allowed(input, x, y, dx, dy)) return 0;
            x += dx;
            y += dy;
        }
    }
    return encounter_route_direct_result(input, legs, destination_x, destination_y, result);
}

static inline void encounter_route_consider_direct_candidate(
    const EncounterRouteInput* input,
    int candidate_x,
    int candidate_y,
    int* selected_x,
    int* selected_y
) {
    if (!encounter_route_destination_allowed(input, candidate_x, candidate_y) ||
            !encounter_route_is_target(input, candidate_x, candidate_y))
        return;
    if (encounter_route_direct_candidate_before(
            input, candidate_x, candidate_y, *selected_x, *selected_y)) {
        *selected_x = candidate_x;
        *selected_y = candidate_y;
    }
}

static inline int encounter_route_try_direct(
    const EncounterRouteInput* input,
    EncounterRouteResult* result
) {
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE &&
            input->target_size == 1) {
        return encounter_route_try_direct_destination(
            input, input->target_x, input->target_y, result);
    }
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE) {
        if (encounter_route_is_target(
                input, input->source_x, input->source_y))
            return encounter_route_try_direct_destination(
                input, input->source_x, input->source_y, result);
        int selected_x = INT_MIN;
        int selected_y = INT_MIN;
        int target_max_x = input->target_x + input->target_size - 1;
        int target_max_y = input->target_y + input->target_size - 1;
        int min_x = input->target_x - input->attack_range;
        int max_x = target_max_x + input->attack_range;
        int min_y = input->target_y - input->attack_range;
        int max_y = target_max_y + input->attack_range;
        int distance_x = input->source_x < min_x
            ? min_x - input->source_x
            : (input->source_x > max_x
                ? input->source_x - max_x
                : 0);
        int distance_y = input->source_y < min_y
            ? min_y - input->source_y
            : (input->source_y > max_y
                ? input->source_y - max_y
                : 0);
        int nearest_distance =
            distance_x > distance_y ? distance_x : distance_y;
        int open_los =
            input->attack_geometry ==
                ENCOUNTER_ROUTE_ATTACK_GEOMETRY_TOPOLOGY
            ? encounter_route_grid(input)->los_topology->static_los_mode ==
                ENCOUNTER_ARENA_TOPOLOGY_LOS_OPEN
            : input->los_query->kind == OSRS_LOS_OPEN;
        if (open_los) {
            for (int x = min_x; x <= max_x; x++) {
                int min_y_distance = encounter_route_abs(x - input->source_x);
                int min_y_delta =
                    encounter_route_abs(min_y - input->source_y);
                if ((min_y_distance > min_y_delta
                        ? min_y_distance
                        : min_y_delta) == nearest_distance)
                    encounter_route_consider_direct_candidate(
                        input, x, min_y, &selected_x, &selected_y);
                int max_y_delta =
                    encounter_route_abs(max_y - input->source_y);
                if ((min_y_distance > max_y_delta
                        ? min_y_distance
                        : max_y_delta) == nearest_distance)
                    encounter_route_consider_direct_candidate(
                        input, x, max_y, &selected_x, &selected_y);
            }
            for (int y = min_y + 1; y < max_y; y++) {
                int y_distance = encounter_route_abs(y - input->source_y);
                int min_x_delta =
                    encounter_route_abs(min_x - input->source_x);
                if ((min_x_delta > y_distance
                        ? min_x_delta
                        : y_distance) == nearest_distance)
                    encounter_route_consider_direct_candidate(
                        input, min_x, y, &selected_x, &selected_y);
                int max_x_delta =
                    encounter_route_abs(max_x - input->source_x);
                if ((max_x_delta > y_distance
                        ? max_x_delta
                        : y_distance) == nearest_distance)
                    encounter_route_consider_direct_candidate(
                        input, max_x, y, &selected_x, &selected_y);
            }
        } else {
            for (int x = min_x; x <= max_x; x++) {
                for (int y = min_y; y <= max_y; y++) {
                    encounter_route_consider_direct_candidate(
                        input, x, y, &selected_x, &selected_y);
                }
            }
        }
        if (selected_x == INT_MIN) return 0;
        return encounter_route_try_direct_destination(
            input, selected_x, selected_y, result);
    }
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH &&
            input->actor_size == 1) {
        if (encounter_route_is_target(
                input, input->source_x, input->source_y))
            return encounter_route_try_direct_destination(
                input, input->source_x, input->source_y, result);
        int selected_x = INT_MIN;
        int selected_y = INT_MIN;
        int max_x = input->target_x + osrs_reach_rotated_width(&input->loc);
        int max_y = input->target_y + osrs_reach_rotated_length(&input->loc);
        for (int x = input->target_x - 1; x <= max_x; x++)
            for (int y = input->target_y - 1; y <= max_y; y++)
                encounter_route_consider_direct_candidate(input, x, y, &selected_x, &selected_y);
        if (selected_x == INT_MIN) return 0;
        return encounter_route_try_direct_destination(
            input, selected_x, selected_y, result);
    }
    if (input->target_kind != ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY ||
            input->actor_size != 1)
        return 0;
    int selected_x = INT_MIN;
    int selected_y = INT_MIN;
    int target_max_x = input->target_x + input->target_size - 1;
    int target_max_y = input->target_y + input->target_size - 1;
    for (int y = input->target_y; y <= target_max_y; y++) {
        encounter_route_consider_direct_candidate(input, input->target_x - 1, y, &selected_x, &selected_y);
        encounter_route_consider_direct_candidate(input, target_max_x + 1, y, &selected_x, &selected_y);
    }
    for (int x = input->target_x; x <= target_max_x; x++) {
        encounter_route_consider_direct_candidate(input, x, input->target_y - 1, &selected_x, &selected_y);
        encounter_route_consider_direct_candidate(input, x, target_max_y + 1, &selected_x, &selected_y);
    }

    if (selected_x == INT_MIN) return 0;
    return encounter_route_try_direct_destination(
        input, selected_x, selected_y, result);
}
static inline EncounterRouteResult encounter_route_greedy_direct(
    const EncounterRouteInput* input
) {
    EncounterRouteResult result;
    memset(&result, 0, sizeof(result));
    result.outcome = ROUTE_UNREACHABLE;
    if (input->target_kind != ENCOUNTER_ROUTE_TARGET_TILE)
        return result;
    int x = input->source_x;
    int y = input->source_y;
    int max_steps =
        input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN ? 2 : 1;
    for (int step = 0; step < max_steps; step++) {
        if (x == input->target_x && y == input->target_y) break;
        int dx = (input->target_x > x) - (input->target_x < x);
        int dy = (input->target_y > y) - (input->target_y < y);
        int moved_dx = 0;
        int moved_dy = 0;
        if (dx != 0 && dy != 0 &&
                encounter_route_step_allowed(input, x, y, dx, dy)) {
            moved_dx = dx;
            moved_dy = dy;
        } else if (dx != 0 &&
                encounter_route_step_allowed(input, x, y, dx, 0)) {
            moved_dx = dx;
        } else if (dy != 0 &&
                encounter_route_step_allowed(input, x, y, 0, dy)) {
            moved_dy = dy;
        } else {
            break;
        }
        x += moved_dx;
        y += moved_dy;
        if (result.distance == 0) {
            result.first_dx = moved_dx;
            result.first_dy = moved_dy;
        } else {
            result.run_dx = moved_dx;
            result.run_dy = moved_dy;
        }
        result.distance++;
    }
    result.destination_x = x;
    result.destination_y = y;
    if (result.distance > 0) {
        result.waypoint_x[0] = x;
        result.waypoint_y[0] = y;
        result.waypoint_count = 1;
    }
    if (x == input->target_x && y == input->target_y)
        result.outcome = ROUTE_REACHED_TARGET;
    else if (result.distance > 0)
        result.outcome = ROUTE_REACHED_FALLBACK;
    return result;
}

static inline EncounterRouteResult osrs_route_solve(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch);

static inline EncounterRouteResult encounter_route_escape_overlap(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch
) {
    EncounterRouteResult result;
    memset(&result, 0, sizeof(result));
    result.outcome = ROUTE_UNREACHABLE;
    int max_radius = (input->target_size + 1) / 2 + 1;
    int best_distance = INT_MAX;
    int candidate_x = -1;
    int candidate_y = -1;
    for (int dy = -max_radius; dy <= max_radius; dy++) {
        for (int dx = -max_radius; dx <= max_radius; dx++) {
            if (dx == 0 && dy == 0) continue;
            int x = input->source_x + dx;
            int y = input->source_y + dy;
            if (!encounter_route_destination_allowed(input, x, y)) continue;
            if (encounter_entity_footprints_overlap(
                    x, y, input->actor_size,
                    input->target_x, input->target_y, input->target_size))
                continue;
            int distance = dx * dx + dy * dy;
            if (distance < best_distance) {
                best_distance = distance;
                candidate_x = x;
                candidate_y = y;
            }
        }
    }
    if (candidate_x < 0) return result;

    EncounterRouteInput escape_input = *input;
    escape_input.target_x = candidate_x;
    escape_input.target_y = candidate_y;
    escape_input.target_size = 1;
    escape_input.target_kind = ENCOUNTER_ROUTE_TARGET_TILE;
    escape_input.movement_mode = ENCOUNTER_ROUTE_MOVEMENT_RUN;
    escape_input.cost_policy = ENCOUNTER_ROUTE_COST_SOUTH_FIRST;
    EncounterRouteResult escape = osrs_route_solve(&escape_input, scratch);
    if (escape.outcome == ROUTE_INVALID_INPUT ||
            escape.outcome == ROUTE_UNREACHABLE)
        return escape;
    if (escape.outcome == ROUTE_REACHED_TARGET &&
            escape.distance == 1)
        return escape;
    int landing_x = input->source_x + escape.first_dx + escape.run_dx;
    int landing_y = input->source_y + escape.first_dy + escape.run_dy;

    EncounterRouteInput landing_input = *input;
    landing_input.target_x = landing_x;
    landing_input.target_y = landing_y;
    landing_input.target_size = 1;
    landing_input.target_kind = ENCOUNTER_ROUTE_TARGET_TILE;
    return osrs_route_solve(&landing_input, scratch);
}

/* World-window under-target overlap escape: OSRS priority (W, E, S, N, then diagonals), checking directional walls
   and dynamic blockers via legal step masks, and preserving input->movement_mode (walk vs run). */
static inline EncounterRouteResult osrs_route_escape_overlap(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch
) {
    EncounterRouteResult result;
    memset(&result, 0, sizeof(result));
    result.outcome = ROUTE_UNREACHABLE;

    for (int i = 0; i < 4; i++) {
        int dx = encounter_route_osrs_dx[i];
        int dy = encounter_route_osrs_dy[i];
        int x = input->source_x + dx;
        int y = input->source_y + dy;
        if (encounter_entity_footprints_overlap(
                x, y, input->actor_size,
                input->target_x, input->target_y, input->target_size))
            continue;
        if (!encounter_route_step_allowed(
                input, input->source_x, input->source_y, dx, dy))
            continue;
        result.outcome = ROUTE_REACHED_TARGET;
        result.destination_x = x;
        result.destination_y = y;
        result.distance = 1;
        result.first_dx = dx;
        result.first_dy = dy;
        result.waypoint_x[0] = x;
        result.waypoint_y[0] = y;
        result.waypoint_count = 1;
        return result;
    }

    const OsrsStepGrid* grid = encounter_route_grid(input);
    uint16_t generation = encounter_route_next_generation(scratch);
    int source_local_x = input->source_x - grid->origin_x;
    int source_local_y = input->source_y - grid->origin_y;
    int source_index = source_local_x * grid->height + source_local_y;
    int pack_shift = scratch->pack_shift;
    int pack_mask = (1 << pack_shift) - 1;
    const uint8_t* legal_step_masks = grid->step_masks[input->actor_size - 1];
    scratch->generation[source_index] = generation;
    scratch->depth[source_index] = 0;
    scratch->via[source_index] = VIA_START;
    scratch->queue[0] =
        (uint16_t)((source_local_x << pack_shift) | source_local_y);
    int head = 0;
    int tail = 1;
    int selected_x = -1;
    int selected_y = -1;
    while (head < tail && selected_x < 0) {
        int current_packed = scratch->queue[head++];
        int current_x = current_packed >> pack_shift;
        int current_y = current_packed & pack_mask;
        int current_index = current_x * grid->height + current_y;
        uint16_t next_depth = (uint16_t)(scratch->depth[current_index] + 1);
        uint8_t legal_mask = legal_step_masks[current_index];
        int x = grid->origin_x + current_x;
        int y = grid->origin_y + current_y;
        for (int i = 0; i < 8; i++) {
            if ((legal_mask & encounter_route_osrs_step_mask[i]) == 0) continue;
            int dx = encounter_route_osrs_dx[i];
            int dy = encounter_route_osrs_dy[i];
            int next_x = current_x + dx;
            int next_y = current_y + dy;
            int next_index = next_x * grid->height + next_y;
            if (scratch->generation[next_index] == generation) continue;
            int next_wx = x + dx;
            int next_wy = y + dy;
            if (input->blockers.is_blocked) {
                if (encounter_route_dynamic_blocked_cached_at_index(
                        input, scratch, generation, next_wx, next_wy,
                        next_index))
                    continue;
                if (dx != 0 && dy != 0) {
                    if (encounter_route_dynamic_blocked_cached_at_index(
                            input, scratch, generation, x, next_wy,
                            current_x * grid->height + next_y) ||
                        encounter_route_dynamic_blocked_cached_at_index(
                            input, scratch, generation, next_wx, y,
                            next_x * grid->height + current_y))
                        continue;
                }
            }
            scratch->generation[next_index] = generation;
            scratch->depth[next_index] = next_depth;
            scratch->via[next_index] = (int8_t)encounter_route_osrs_via[i];
            if (!encounter_entity_footprints_overlap(
                    next_wx, next_wy, input->actor_size,
                    input->target_x, input->target_y, input->target_size)) {
                selected_x = next_x;
                selected_y = next_y;
                break;
            }
            if (tail >= grid->tile_count) {
                fprintf(stderr, "OSRS route escape queue overflow: %d\n", tail);
                abort();
            }
            scratch->queue[tail++] =
                (uint16_t)((next_x << pack_shift) | next_y);
        }
    }
    if (selected_x < 0) return result;
    result.outcome = ROUTE_REACHED_TARGET;
    encounter_route_build_result_path(
        input, scratch, &result, selected_x, selected_y, generation);
    return result;
}

static inline int encounter_route_reverse_field_contains(
    const EncounterReverseRouteField* field,
    int index
) {
    return (uint16_t)(field->depth_generation[index] >> 16) ==
        field->generation;
}

static inline uint16_t encounter_route_reverse_field_depth(
    const EncounterReverseRouteField* field,
    int index
) {
    return (uint16_t)field->depth_generation[index];
}

static inline void encounter_route_reverse_field_set_depth(
    EncounterReverseRouteField* field,
    int index,
    uint16_t depth
) {
    field->depth_generation[index] =
        ((uint32_t)field->generation << 16) | depth;
}

static inline int encounter_route_reverse_seed(
    const EncounterRouteInput* input,
    EncounterReverseRouteField* field,
    int pack_shift,
    int x,
    int y
) {
    if (!encounter_route_destination_allowed(input, x, y)) return 0;
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int local_x = x - grid->origin_x;
    int local_y = y - grid->origin_y;
    if (local_x < 0 || local_x >= grid->width ||
            local_y < 0 || local_y >= grid->height)
        return 0;
    int index = local_x * grid->height + local_y;
    if (encounter_route_reverse_field_contains(field, index)) return 0;
    encounter_route_reverse_field_set_depth(field, index, 0);
    field->queue[field->tail++] =
        (uint16_t)((local_x << pack_shift) | local_y);
    return 1;
}

static inline void encounter_route_reverse_seed_cardinal_edges(
    const EncounterRouteInput* input,
    EncounterReverseRouteField* field,
    int pack_shift,
    int require_target
) {
    int target_max_x = input->target_x + input->target_size - 1;
    int target_max_y = input->target_y + input->target_size - 1;
    int x_edges[2] = {
        input->target_x - input->actor_size,
        target_max_x + 1,
    };
    int y_edges[2] = {
        input->target_y - input->actor_size,
        target_max_y + 1,
    };
    for (int edge = 0; edge < 2; edge++) {
        int x = x_edges[edge];
        for (int y = input->target_y - input->actor_size + 1;
                y <= target_max_y;
                y++) {
            if (require_target &&
                    (!encounter_route_destination_allowed(input, x, y) ||
                     !encounter_route_is_target(input, x, y)))
                continue;
            encounter_route_reverse_seed(input, field, pack_shift, x, y);
        }
        int y = y_edges[edge];
        for (int x_scan = input->target_x - input->actor_size + 1;
                x_scan <= target_max_x;
                x_scan++) {
            if (require_target &&
                    (!encounter_route_destination_allowed(input, x_scan, y) ||
                     !encounter_route_is_target(input, x_scan, y)))
                continue;
            encounter_route_reverse_seed(
                input, field, pack_shift, x_scan, y);
        }
    }
}

static inline void encounter_route_reverse_build_result(
    const EncounterRouteInput* input,
    EncounterReverseRouteField* field,
    EncounterRouteResult* result
) {
    const int8_t* direction_dx =
        encounter_route_cost_is_osrs(input->cost_policy)
            ? encounter_route_osrs_dx
            : encounter_route_south_dx;
    const int8_t* direction_dy =
        encounter_route_cost_is_osrs(input->cost_policy)
            ? encounter_route_osrs_dy
            : encounter_route_south_dy;
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int current_x = input->source_x;
    int current_y = input->source_y;
    int source_index =
        (current_x - grid->origin_x) * grid->height +
        current_y - grid->origin_y;
    result->outcome = (EncounterRouteOutcome)field->outcome;
    result->distance =
        encounter_route_reverse_field_depth(field, source_index);
    int segment_dx = 0;
    int segment_dy = 0;
    int previous_x = current_x;
    int previous_y = current_y;
    uint16_t trace_distance =
        input->result_detail == ENCOUNTER_ROUTE_RESULT_NEXT_STEPS &&
            field->outcome == ROUTE_REACHED_TARGET &&
            result->distance > 2
        ? 2
        : result->distance;
    for (uint16_t step = 0; step < trace_distance; step++) {
        int current_index =
            (current_x - grid->origin_x) * grid->height +
            current_y - grid->origin_y;
        uint16_t depth =
            encounter_route_reverse_field_depth(field, current_index);
        int next_x = current_x;
        int next_y = current_y;
        int next_dx = 0;
        int next_dy = 0;
        for (int direction = 0; direction < 8; direction++) {
            int candidate_x = current_x + direction_dx[direction];
            int candidate_y = current_y + direction_dy[direction];
            if (!osrs_step_grid_contains(
                    grid, candidate_x, candidate_y))
                continue;
            int candidate_index =
                (candidate_x - grid->origin_x) * grid->height +
                candidate_y - grid->origin_y;
            if (!encounter_route_reverse_field_contains(
                    field, candidate_index) ||
                    encounter_route_reverse_field_depth(
                        field, candidate_index) + 1 != depth ||
                    !encounter_route_step_allowed(
                        input, current_x, current_y,
                        direction_dx[direction], direction_dy[direction]))
                continue;
            next_x = candidate_x;
            next_y = candidate_y;
            next_dx = direction_dx[direction];
            next_dy = direction_dy[direction];
            break;
        }
        if (next_dx == 0 && next_dy == 0) {
            fprintf(stderr, "broken OSRS reverse route\n");
            abort();
        }
        if (step == 0) {
            result->first_dx = next_dx;
            result->first_dy = next_dy;
        } else if (step == 1 &&
                input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN) {
            result->run_dx = next_dx;
            result->run_dy = next_dy;
        }
        if (trace_distance == result->distance &&
                step > 0 &&
                (next_dx != segment_dx || next_dy != segment_dy) &&
                result->waypoint_count < ENCOUNTER_ROUTE_MAX_WAYPOINTS) {
            result->waypoint_x[result->waypoint_count] = previous_x;
            result->waypoint_y[result->waypoint_count] = previous_y;
            result->waypoint_count++;
        }
        segment_dx = next_dx;
        segment_dy = next_dy;
        previous_x = next_x;
        previous_y = next_y;
        current_x = next_x;
        current_y = next_y;
    }
    if (trace_distance != result->distance) {
        result->destination_x = input->target_x;
        result->destination_y = input->target_y;
        return;
    }
    result->destination_x = current_x;
    result->destination_y = current_y;
    if (result->distance > 0 &&
            result->waypoint_count < ENCOUNTER_ROUTE_MAX_WAYPOINTS) {
        result->waypoint_x[result->waypoint_count] = current_x;
        result->waypoint_y[result->waypoint_count] = current_y;
        result->waypoint_count++;
    }
}

static inline int encounter_route_reverse_field_matches(
    const EncounterReverseRouteField* field,
    const EncounterRouteInput* input
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    return field->valid &&
        field->grid == grid &&
        field->blocker_ctx == input->blockers.ctx &&
        field->blocker == input->blockers.is_blocked &&
        field->grid_revision == grid->revision &&
        field->blocker_revision == input->blockers.revision &&
        field->target_x == input->target_x &&
        field->target_y == input->target_y &&
        field->target_size == input->target_size &&
        field->actor_size == input->actor_size;
}

static inline void encounter_route_reverse_field_init(
    EncounterReverseRouteField* field,
    const EncounterRouteInput* input,
    const EncounterRouteScratch* scratch
) {
    field->generation++;
    if (field->generation == 0) {
        memset(
            field->depth_generation,
            0,
            (size_t)scratch->dimension * (size_t)scratch->dimension *
                sizeof(field->depth_generation[0]));
        field->generation = 1;
    }
    const OsrsStepGrid* grid = encounter_route_grid(input);
    field->grid = grid;
    field->blocker_ctx = input->blockers.ctx;
    field->blocker = input->blockers.is_blocked;
    field->grid_revision = grid->revision;
    field->blocker_revision = input->blockers.revision;
    field->target_x = input->target_x;
    field->target_y = input->target_y;
    field->head = 0;
    field->tail = 0;
    field->actor_size = (uint8_t)input->actor_size;
    field->target_size = (uint8_t)input->target_size;
    field->outcome = ROUTE_REACHED_TARGET;
    field->valid = 1;
    if (!encounter_route_reverse_seed(
            input, field, scratch->pack_shift,
            input->target_x, input->target_y)) {
        encounter_route_reverse_seed_cardinal_edges(
            input, field, scratch->pack_shift, 0);
        field->outcome = ROUTE_REACHED_FALLBACK;
    }
}

static inline int osrs_route_try_reverse(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    EncounterRouteResult* result
) {
    if (input->target_kind != ENCOUNTER_ROUTE_TARGET_TILE ||
            input->cost_policy != ENCOUNTER_ROUTE_COST_SOUTH_FIRST_REVERSE)
        return 0;
    if (scratch->reverse_slots == 0) {
        fprintf(stderr, "OSRS reverse route query on scratch without reverse slots\n");
        abort();
    }
    EncounterReverseRouteField* field = NULL;
    for (int cache_idx = 0;
            cache_idx < scratch->reverse_slots;
            cache_idx++) {
        if (encounter_route_reverse_field_matches(
                &scratch->reverse_fields[cache_idx], input)) {
            field = &scratch->reverse_fields[cache_idx];
            break;
        }
    }
    if (!field) {
        field = &scratch->reverse_fields[scratch->next_reverse_field];
        scratch->next_reverse_field =
            (uint8_t)((scratch->next_reverse_field + 1) %
                scratch->reverse_slots);
        encounter_route_reverse_field_init(field, input, scratch);
    }
    if (field->tail == 0) return 0;

    const OsrsStepGrid* grid = encounter_route_grid(input);
    int pack_shift = scratch->pack_shift;
    int pack_mask = (1 << pack_shift) - 1;
    int source_local_x = input->source_x - grid->origin_x;
    int source_local_y = input->source_y - grid->origin_y;
    int source_index =
        source_local_x * grid->height + source_local_y;
    if (!encounter_route_reverse_field_contains(field, source_index) &&
            field->head < field->tail) {
        uint16_t blocker_generation =
            encounter_route_next_generation(scratch);
        while (field->head < field->tail &&
                !encounter_route_reverse_field_contains(field, source_index)) {
            int current_packed = field->queue[field->head++];
            int current_x = current_packed >> pack_shift;
            int current_y = current_packed & pack_mask;
            int current_index = current_x * grid->height + current_y;
            int current_abs_x = grid->origin_x + current_x;
            int current_abs_y = grid->origin_y + current_y;
            uint16_t next_depth = (uint16_t)(
                encounter_route_reverse_field_depth(field, current_index) + 1);
            const int8_t* dx = encounter_route_osrs_dx;
            const int8_t* dy = encounter_route_osrs_dy;
            const uint8_t* step_mask = encounter_route_osrs_step_mask;
            for (int direction = 0; direction < 8; direction++) {
                int predecessor_x = current_x - dx[direction];
                int predecessor_y = current_y - dy[direction];
                if (predecessor_x < 0 ||
                        predecessor_x >= grid->width ||
                        predecessor_y < 0 ||
                        predecessor_y >= grid->height)
                    continue;
                int predecessor_index =
                    predecessor_x * grid->height + predecessor_y;
                if (encounter_route_reverse_field_contains(
                        field, predecessor_index))
                    continue;
                int predecessor_abs_x =
                    current_abs_x - dx[direction];
                int predecessor_abs_y =
                    current_abs_y - dy[direction];
                if (encounter_route_dynamic_blocked_cached_at_index(
                        input,
                        scratch,
                        blocker_generation,
                        current_abs_x,
                        current_abs_y,
                        current_index))
                    continue;
                if (dx[direction] != 0 && dy[direction] != 0) {
                    int y_side_index =
                        predecessor_x * grid->height + current_y;
                    if (encounter_route_dynamic_blocked_cached_at_index(
                            input,
                            scratch,
                            blocker_generation,
                            predecessor_abs_x,
                            current_abs_y,
                            y_side_index))
                        continue;
                    int x_side_index =
                        current_x * grid->height + predecessor_y;
                    if (encounter_route_dynamic_blocked_cached_at_index(
                            input,
                            scratch,
                            blocker_generation,
                            current_abs_x,
                            predecessor_abs_y,
                            x_side_index))
                        continue;
                }
                if ((grid->step_masks[input->actor_size - 1]
                        [predecessor_index] & step_mask[direction]) == 0)
                    continue;
                if (field->tail >= grid->tile_count) {
                    fprintf(stderr,
                        "OSRS reverse route queue overflow: %u\n",
                        field->tail);
                    abort();
                }
                encounter_route_reverse_field_set_depth(
                    field, predecessor_index, next_depth);
                field->queue[field->tail++] =
                    (uint16_t)((predecessor_x << pack_shift) | predecessor_y);
            }
        }
    }
    if (!encounter_route_reverse_field_contains(field, source_index)) return 0;
    encounter_route_reverse_build_result(input, field, result);
    return 1;
}

static inline int encounter_route_try_reverse(
    const EncounterRouteInput* input,
    EncounterRouteResult* result
) {
    return osrs_route_try_reverse(input, encounter_route_scratch_get(), result);
}

#ifdef OSRS_ROUTE_PROBE
static uint64_t osrs_route_probe_source_builds;
static uint64_t osrs_route_probe_source_nodes;
#endif
typedef struct {
    int min_x;
    int max_x;
    int min_y;
    int max_y;
} EncounterRouteLocalBox;

/* Local tiles within PATHFIND_MAX_FALLBACK_RADIUS of the target rectangle, clipped to the grid (rsmod findClosestApproachPoint). */
static inline EncounterRouteLocalBox encounter_route_fallback_box(
    const EncounterRouteInput* input
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int64_t min_x = (int64_t)input->target_x - PATHFIND_MAX_FALLBACK_RADIUS -
        grid->origin_x;
    int64_t max_x = (int64_t)input->target_x +
        encounter_route_target_width(input) - 1 +
        PATHFIND_MAX_FALLBACK_RADIUS - grid->origin_x;
    int64_t min_y = (int64_t)input->target_y - PATHFIND_MAX_FALLBACK_RADIUS -
        grid->origin_y;
    int64_t max_y = (int64_t)input->target_y +
        encounter_route_target_length(input) - 1 +
        PATHFIND_MAX_FALLBACK_RADIUS - grid->origin_y;
    EncounterRouteLocalBox box = {
        .min_x = (int)(min_x < 0 ? 0 : min_x),
        .max_x = (int)(max_x >= grid->width ? grid->width - 1 : max_x),
        .min_y = (int)(min_y < 0 ? 0 : min_y),
        .max_y = (int)(max_y >= grid->height ? grid->height - 1 : max_y),
    };
    return box;
}

static inline int osrs_route_bit_test(const uint64_t* bits, int packed) {
    return (int)((bits[packed >> 6] >> (packed & 63)) & UINT64_C(1));
}

static inline void osrs_route_bit_set(uint64_t* bits, int packed) {
    bits[packed >> 6] |= UINT64_C(1) << (packed & 63);
}

static inline int encounter_route_source_field_matches(
    const EncounterSourceRouteField* field,
    const EncounterRouteInput* input
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    return field->valid &&
        field->grid == grid &&
        field->blocker_ctx == input->blockers.ctx &&
        field->blocker == input->blockers.is_blocked &&
        field->grid_revision == grid->revision &&
        field->blocker_revision == input->blockers.revision &&
        field->source_x == input->source_x &&
        field->source_y == input->source_y &&
        field->actor_size == input->actor_size;
}
static inline int encounter_route_source_field_set(
    const EncounterRouteInput* input,
    int source_sets
) {
    uint64_t key =
        encounter_route_grid(input)->revision * UINT64_C(0x165667b19e3779f9);
    key ^= (uint64_t)(uint32_t)input->source_x *
        UINT64_C(0x9e3779b185ebca87);
    key ^= (uint64_t)(uint32_t)input->source_y *
        UINT64_C(0xc2b2ae3d27d4eb4f);
    key ^= input->blockers.revision * UINT64_C(0x85ebca77c2b2ae63);
    key ^= (uint64_t)(uint32_t)input->actor_size << 56;
    key ^= key >> 33;
    key *= UINT64_C(0xff51afd7ed558ccd);
    key ^= key >> 33;
    return (int)(key & (uint64_t)(source_sets - 1));
}


static inline void encounter_route_build_source_field(
    const EncounterRouteInput* input,
    const EncounterRouteScratch* scratch,
    EncounterSourceRouteField* field
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
#ifdef OSRS_ROUTE_PROBE
    osrs_route_probe_source_builds++;
#endif
    size_t bitset_bytes =
        (size_t)scratch->dimension * (size_t)scratch->dimension / 8;
    memset(field->visited, 0, bitset_bytes);
    memset(field->blocker_known, 0, bitset_bytes);
    memset(field->blocker_value, 0, bitset_bytes);
    field->valid = 0;
    int source_local_x = input->source_x - grid->origin_x;
    int source_local_y = input->source_y - grid->origin_y;
    int source_index =
        source_local_x * grid->height + source_local_y;
    int source_packed =
        (source_local_x << scratch->pack_shift) | source_local_y;
    field->depth[source_index] = 0;
    osrs_route_bit_set(field->visited, source_packed);
    field->via[source_index] = VIA_START;
    field->queue[0] = (uint16_t)source_packed;
    field->grid = grid;
    field->blocker_ctx = input->blockers.ctx;
    field->blocker = input->blockers.is_blocked;
    field->grid_revision = grid->revision;
    field->blocker_revision = input->blockers.revision;
    field->source_x = input->source_x;
    field->source_y = input->source_y;
    field->visited_count = 1;
    field->expanded_count = 0;
    field->actor_size = (uint8_t)input->actor_size;
    field->valid = 1;
}

static inline int encounter_route_source_field_blocked(
    const EncounterRouteInput* input,
    EncounterSourceRouteField* field,
    int packed,
    int x,
    int y
) {
    if (!osrs_route_bit_test(field->blocker_known, packed)) {
        osrs_route_bit_set(field->blocker_known, packed);
        if (input->blockers.is_blocked(
                input->blockers.ctx, x, y, input->actor_size))
            osrs_route_bit_set(field->blocker_value, packed);
    }
    return osrs_route_bit_test(field->blocker_value, packed);
}

/* Expands the next queued tile of field in OSRS direction order. */
static inline void encounter_route_source_field_expand_next(
    const EncounterRouteInput* input,
    EncounterSourceRouteField* field,
    int pack_shift
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int pack_mask = (1 << pack_shift) - 1;
    const int8_t* direction_dx = encounter_route_osrs_dx;
    const int8_t* direction_dy = encounter_route_osrs_dy;
    const int8_t* direction_via = encounter_route_osrs_via;
    const uint8_t* direction_step_mask = encounter_route_osrs_step_mask;
    const uint8_t* legal_step_masks =
        grid->step_masks[input->actor_size - 1];
    int current_packed = field->queue[field->expanded_count++];
#ifdef OSRS_ROUTE_PROBE
    osrs_route_probe_source_nodes++;
#endif
    int current_x = current_packed >> pack_shift;
    int current_y = current_packed & pack_mask;
    int current_index = current_x * grid->height + current_y;
    int x = grid->origin_x + current_x;
    int y = grid->origin_y + current_y;
    uint16_t next_depth = (uint16_t)(field->depth[current_index] + 1);
    if (!input->blockers.is_blocked) {
        /* The OsrsStepGrid edge contract keeps every legal step inside the grid: no bounds tests. */
        uint8_t legal = legal_step_masks[current_index];
        uint64_t* visited = field->visited;
        uint16_t n = field->visited_count;
        for (int direction = 0; direction < 8; direction++) {
            if (!(legal & direction_step_mask[direction])) continue;
            int next_x = current_x + direction_dx[direction];
            int next_y = current_y + direction_dy[direction];
            int next_packed = (next_x << pack_shift) | next_y;
            if (osrs_route_bit_test(visited, next_packed)) continue;
            int next_index = next_x * grid->height + next_y;
            osrs_route_bit_set(visited, next_packed);
            field->depth[next_index] = next_depth;
            field->via[next_index] = direction_via[direction];
            field->queue[n++] = (uint16_t)next_packed;
        }
        field->visited_count = n;
        return;
    }
    for (int direction = 0; direction < 8; direction++) {
        int next_x = current_x + direction_dx[direction];
        int next_y = current_y + direction_dy[direction];
        if (next_x < 0 || next_x >= grid->width ||
                next_y < 0 || next_y >= grid->height)
            continue;
        int next_packed = (next_x << pack_shift) | next_y;
        if (osrs_route_bit_test(field->visited, next_packed)) continue;
        int next_index = next_x * grid->height + next_y;
        int dx = direction_dx[direction];
        int dy = direction_dy[direction];
        if (input->blockers.is_blocked) {
            if (encounter_route_source_field_blocked(
                    input, field, next_packed,
                    grid->origin_x + next_x, grid->origin_y + next_y))
                continue;
            if (dx != 0 && dy != 0 &&
                    (encounter_route_source_field_blocked(
                        input, field,
                        (current_x << pack_shift) | next_y,
                        x, grid->origin_y + next_y) ||
                     encounter_route_source_field_blocked(
                        input, field,
                        (next_x << pack_shift) | current_y,
                        grid->origin_x + next_x, y)))
                continue;
        }
        if ((legal_step_masks[current_index] &
                direction_step_mask[direction]) == 0)
            continue;
        if (field->visited_count >= grid->tile_count) {
            fprintf(stderr, "OSRS source field queue overflow: %u\n",
                field->visited_count);
            abort();
        }
        osrs_route_bit_set(field->visited, next_packed);
        field->depth[next_index] = next_depth;
        field->via[next_index] = direction_via[direction];
        field->queue[field->visited_count++] = (uint16_t)next_packed;
    }
}

/* Expands field until a tile of target_edges is queued; returns its index, or -1 once the field is exhausted. */
static OSRS_ROUTE_NOINLINE int encounter_route_expand_source_field(
    const EncounterRouteInput* input,
    EncounterSourceRouteField* field,
    int pack_shift,
    const uint64_t* target_edges
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int pack_mask = (1 << pack_shift) - 1;
    for (int i = 0; i < field->visited_count; i++) {
        int packed = field->queue[i];
        if (osrs_route_bit_test(target_edges, packed))
            return (packed >> pack_shift) * grid->height + (packed & pack_mask);
    }
    while (field->expanded_count < field->visited_count) {
        int first_new = field->visited_count;
        encounter_route_source_field_expand_next(input, field, pack_shift);
        for (int i = first_new; i < field->visited_count; i++) {
            int packed = field->queue[i];
            if (osrs_route_bit_test(target_edges, packed))
                return (packed >> pack_shift) * grid->height +
                    (packed & pack_mask);
        }
    }
    return -1;
}

static inline void encounter_route_build_source_field_result(
    const EncounterRouteInput* input,
    const EncounterSourceRouteField* field,
    EncounterRouteResult* result,
    int destination_x,
    int destination_y
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int source_x = input->source_x - grid->origin_x;
    int source_y = input->source_y - grid->origin_y;
    int current_x = destination_x;
    int current_y = destination_y;
    int destination_index = current_x * grid->height + current_y;
    uint16_t distance = field->depth[destination_index];
    result->distance = distance;
    result->destination_x = grid->origin_x + destination_x;
    result->destination_y = grid->origin_y + destination_y;
    int first_x = source_x;
    int first_y = source_y;
    int second_x = source_x;
    int second_y = source_y;
    int direction = -1;
    while (current_x != source_x || current_y != source_y) {
        int index = current_x * grid->height + current_y;
        uint16_t depth = field->depth[index];
        if (depth == 1) {
            first_x = current_x;
            first_y = current_y;
        } else if (depth == 2) {
            second_x = current_x;
            second_y = current_y;
        }
        int next_direction = field->via[index];
        if (direction != next_direction) {
            direction = next_direction;
            int count = result->waypoint_count;
            if (count == ENCOUNTER_ROUTE_MAX_WAYPOINTS) count--;
            memmove(
                &result->waypoint_x[1],
                &result->waypoint_x[0],
                (size_t)count * sizeof(result->waypoint_x[0]));
            memmove(
                &result->waypoint_y[1],
                &result->waypoint_y[0],
                (size_t)count * sizeof(result->waypoint_y[0]));
            result->waypoint_x[0] = grid->origin_x + current_x;
            result->waypoint_y[0] = grid->origin_y + current_y;
            result->waypoint_count = (uint8_t)(count + 1);
        }
        encounter_route_parent(grid, next_direction, &current_x, &current_y);
    }
    if (distance == 0) return;
    result->first_dx = first_x - source_x;
    result->first_dy = first_y - source_y;
    if (distance >= 2 &&
            input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN) {
        result->run_dx = second_x - first_x;
        result->run_dy = second_y - first_y;
    }
}

/* The cached field of input's source and window, built when absent (round robin within its set). */
static inline EncounterSourceRouteField* encounter_route_source_field_get(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch
) {
    int cache_set = encounter_route_source_field_set(
        input, scratch->source_sets);
    int first_cache_idx = cache_set * scratch->source_ways;
    for (int way = 0; way < scratch->source_ways; way++) {
        EncounterSourceRouteField* candidate =
            &scratch->source_fields[first_cache_idx + way];
        if (encounter_route_source_field_matches(candidate, input))
            return candidate;
    }
    uint8_t way = scratch->next_source_field[cache_set];
    EncounterSourceRouteField* field =
        &scratch->source_fields[first_cache_idx + way];
    scratch->next_source_field[cache_set] =
        (uint8_t)((way + 1) % scratch->source_ways);
    scratch->field_builds++;
    encounter_route_build_source_field(input, scratch, field);
    return field;
}

/* Marks the tiles cardinally adjacent to the target footprint that are open and reach it. */
static inline void encounter_route_mark_cardinal_edges(
    const EncounterRouteInput* input,
    int pack_shift,
    uint64_t* target_edges
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int target_max_x = input->target_x + input->target_size - 1;
    int target_max_y = input->target_y + input->target_size - 1;
    int x_edges[2] = {
        input->target_x - input->actor_size,
        target_max_x + 1,
    };
    int y_edges[2] = {
        input->target_y - input->actor_size,
        target_max_y + 1,
    };
    for (int edge = 0; edge < 2; edge++) {
        int x = x_edges[edge];
        for (int y = input->target_y - input->actor_size + 1;
                y <= target_max_y;
                y++) {
            if (!encounter_route_destination_allowed(input, x, y) ||
                    !encounter_route_is_target(input, x, y))
                continue;
            osrs_route_bit_set(target_edges,
                ((x - grid->origin_x) << pack_shift) | (y - grid->origin_y));
        }
        int y = y_edges[edge];
        for (int x_scan = input->target_x - input->actor_size + 1;
                x_scan <= target_max_x;
                x_scan++) {
            if (!encounter_route_destination_allowed(input, x_scan, y) ||
                    !encounter_route_is_target(input, x_scan, y))
                continue;
            osrs_route_bit_set(target_edges,
                ((x_scan - grid->origin_x) << pack_shift) |
                    (y - grid->origin_y));
        }
    }
}

/* Unreached target on a fully expanded field: the visited tile of the fallback box nearest the target, then shallowest
   (rsmod findClosestApproachPoint), else unreachable. */
static inline void encounter_route_source_field_fallback(
    const EncounterRouteInput* input,
    const EncounterSourceRouteField* field,
    int pack_shift,
    EncounterRouteResult* result
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int selected_index = -1;
    int best_distance = INT_MAX;
    uint16_t best_depth = UINT16_MAX;
    EncounterRouteLocalBox box = encounter_route_fallback_box(input);
    for (int local_x = box.min_x; local_x <= box.max_x; local_x++) {
        for (int local_y = box.min_y; local_y <= box.max_y; local_y++) {
            int index = local_x * grid->height + local_y;
            if (!osrs_route_bit_test(
                    field->visited, (local_x << pack_shift) | local_y))
                continue;
            int x = grid->origin_x + local_x;
            int y = grid->origin_y + local_y;
            int target_distance =
                encounter_route_target_distance_squared(input, x, y);
            uint16_t depth = field->depth[index];
            if (target_distance < best_distance ||
                    (target_distance == best_distance && depth < best_depth)) {
                selected_index = index;
                best_distance = target_distance;
                best_depth = depth;
            }
        }
    }
    int source_index =
        (input->source_x - grid->origin_x) * grid->height +
        input->source_y - grid->origin_y;
    if (selected_index < 0 ||
            (selected_index == source_index &&
             encounter_route_dynamic_blocked(
                input, input->source_x, input->source_y))) {
        result->outcome = ROUTE_UNREACHABLE;
        return;
    }
    result->outcome = ROUTE_REACHED_FALLBACK;
    encounter_route_build_source_field_result(
        input, field, result,
        selected_index / grid->height,
        selected_index % grid->height);
}

static inline int encounter_route_try_source_field(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    EncounterRouteResult* result
) {
    if ((input->target_kind != ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY &&
         input->target_kind != ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE) ||
            input->cost_policy != ENCOUNTER_ROUTE_COST_OSRS)
        return 0;
    EncounterSourceRouteField* field =
        encounter_route_source_field_get(input, scratch);
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int pack_shift = scratch->pack_shift;
    uint64_t target_edges
        [OSRS_ROUTE_WINDOW_MAX * OSRS_ROUTE_WINDOW_MAX / 64];
    memset(target_edges, 0,
        (size_t)((grid->width << pack_shift) >> 6) * sizeof(uint64_t));
    encounter_route_mark_cardinal_edges(input, pack_shift, target_edges);
    int selected_index = encounter_route_expand_source_field(
        input, field, pack_shift, target_edges);
    if (selected_index >= 0) {
        result->outcome = ROUTE_REACHED_TARGET;
        encounter_route_build_source_field_result(
            input, field, result,
            selected_index / grid->height,
            selected_index % grid->height);
        return 1;
    }
    encounter_route_source_field_fallback(input, field, pack_shift, result);
    return 1;
}

static inline uint32_t encounter_route_component(
    const EncounterRouteInput* input,
    int x,
    int y
) {
    return input->components.of(input->components.ctx, x, y);
}

#define ENCOUNTER_ROUTE_FALLBACK_D2_MAX \
    (2 * PATHFIND_MAX_FALLBACK_RADIUS * PATHFIND_MAX_FALLBACK_RADIUS)

static inline uint64_t osrs_route_popcount128(unsigned __int128 v) {
    return (uint64_t)__builtin_popcountll((uint64_t)v) +
        (uint64_t)__builtin_popcountll((uint64_t)(v >> 64));
}

static inline int osrs_route_ctz128(unsigned __int128 v) {
    uint64_t lo = (uint64_t)v;
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((uint64_t)(v >> 64));
}

static const int16_t osrs_world_osrs_delta[8] = {
    -128, 128, -1, 1, -129, 127, -127, 129
};

static const uint8_t osrs_world_step_to_ord[256] = {
    0x00, 0x10, 0x04, 0x14, 0x20, 0x30, 0x24, 0x34, 0x01, 0x11, 0x05, 0x15, 0x21, 0x31, 0x25, 0x35,
    0x02, 0x12, 0x06, 0x16, 0x22, 0x32, 0x26, 0x36, 0x03, 0x13, 0x07, 0x17, 0x23, 0x33, 0x27, 0x37,
    0x40, 0x50, 0x44, 0x54, 0x60, 0x70, 0x64, 0x74, 0x41, 0x51, 0x45, 0x55, 0x61, 0x71, 0x65, 0x75,
    0x42, 0x52, 0x46, 0x56, 0x62, 0x72, 0x66, 0x76, 0x43, 0x53, 0x47, 0x57, 0x63, 0x73, 0x67, 0x77,
    0x08, 0x18, 0x0c, 0x1c, 0x28, 0x38, 0x2c, 0x3c, 0x09, 0x19, 0x0d, 0x1d, 0x29, 0x39, 0x2d, 0x3d,
    0x0a, 0x1a, 0x0e, 0x1e, 0x2a, 0x3a, 0x2e, 0x3e, 0x0b, 0x1b, 0x0f, 0x1f, 0x2b, 0x3b, 0x2f, 0x3f,
    0x48, 0x58, 0x4c, 0x5c, 0x68, 0x78, 0x6c, 0x7c, 0x49, 0x59, 0x4d, 0x5d, 0x69, 0x79, 0x6d, 0x7d,
    0x4a, 0x5a, 0x4e, 0x5e, 0x6a, 0x7a, 0x6e, 0x7e, 0x4b, 0x5b, 0x4f, 0x5f, 0x6b, 0x7b, 0x6f, 0x7f,
    0x80, 0x90, 0x84, 0x94, 0xa0, 0xb0, 0xa4, 0xb4, 0x81, 0x91, 0x85, 0x95, 0xa1, 0xb1, 0xa5, 0xb5,
    0x82, 0x92, 0x86, 0x96, 0xa2, 0xb2, 0xa6, 0xb6, 0x83, 0x93, 0x87, 0x97, 0xa3, 0xb3, 0xa7, 0xb7,
    0xc0, 0xd0, 0xc4, 0xd4, 0xe0, 0xf0, 0xe4, 0xf4, 0xc1, 0xd1, 0xc5, 0xd5, 0xe1, 0xf1, 0xe5, 0xf5,
    0xc2, 0xd2, 0xc6, 0xd6, 0xe2, 0xf2, 0xe6, 0xf6, 0xc3, 0xd3, 0xc7, 0xd7, 0xe3, 0xf3, 0xe7, 0xf7,
    0x88, 0x98, 0x8c, 0x9c, 0xa8, 0xb8, 0xac, 0xbc, 0x89, 0x99, 0x8d, 0x9d, 0xa9, 0xb9, 0xad, 0xbd,
    0x8a, 0x9a, 0x8e, 0x9e, 0xaa, 0xba, 0xae, 0xbe, 0x8b, 0x9b, 0x8f, 0x9f, 0xab, 0xbb, 0xaf, 0xbf,
    0xc8, 0xd8, 0xcc, 0xdc, 0xe8, 0xf8, 0xec, 0xfc, 0xc9, 0xd9, 0xcd, 0xdd, 0xe9, 0xf9, 0xed, 0xfd,
    0xca, 0xda, 0xce, 0xde, 0xea, 0xfa, 0xee, 0xfe, 0xcb, 0xdb, 0xcf, 0xdf, 0xeb, 0xfb, 0xef, 0xff,
};

#ifdef __aarch64__
typedef uint64x2_t osrs_bp128_t;
static inline osrs_bp128_t osrs_bp_zero(void) { return vdupq_n_u64(0); }
static inline osrs_bp128_t osrs_bp_load(const unsigned __int128* p) { return vld1q_u64((const uint64_t*)p); }
static inline void osrs_bp_store(unsigned __int128* p, osrs_bp128_t v) { vst1q_u64((uint64_t*)p, v); }
static inline osrs_bp128_t osrs_bp_and(osrs_bp128_t a, osrs_bp128_t b) { return vandq_u64(a, b); }
static inline osrs_bp128_t osrs_bp_or(osrs_bp128_t a, osrs_bp128_t b) { return vorrq_u64(a, b); }
static inline osrs_bp128_t osrs_bp_bic(osrs_bp128_t a, osrs_bp128_t b) { return vbicq_u64(a, b); }
static inline osrs_bp128_t osrs_bp_shl1(osrs_bp128_t v) {
    return vorrq_u64(vshlq_n_u64(v, 1), vextq_u64(vdupq_n_u64(0), vshrq_n_u64(v, 63), 1));
}
static inline osrs_bp128_t osrs_bp_shr1(osrs_bp128_t v) {
    return vorrq_u64(vshrq_n_u64(v, 1), vextq_u64(vshlq_n_u64(v, 63), vdupq_n_u64(0), 1));
}
static inline int osrs_bp_nz(osrs_bp128_t v) {
    return (vgetq_lane_u64(v, 0) | vgetq_lane_u64(v, 1)) != 0;
}
#elif defined(__SSE2__)
typedef __m128i osrs_bp128_t;
static inline osrs_bp128_t osrs_bp_zero(void) { return _mm_setzero_si128(); }
static inline osrs_bp128_t osrs_bp_load(const unsigned __int128* p) { return _mm_loadu_si128((const __m128i*)p); }
static inline void osrs_bp_store(unsigned __int128* p, osrs_bp128_t v) { _mm_storeu_si128((__m128i*)p, v); }
static inline osrs_bp128_t osrs_bp_and(osrs_bp128_t a, osrs_bp128_t b) { return _mm_and_si128(a, b); }
static inline osrs_bp128_t osrs_bp_or(osrs_bp128_t a, osrs_bp128_t b) { return _mm_or_si128(a, b); }
static inline osrs_bp128_t osrs_bp_bic(osrs_bp128_t a, osrs_bp128_t b) { return _mm_andnot_si128(b, a); }
static inline osrs_bp128_t osrs_bp_shl1(osrs_bp128_t v) {
    return _mm_or_si128(_mm_slli_epi64(v, 1), _mm_srli_epi64(_mm_slli_si128(v, 8), 63));
}
static inline osrs_bp128_t osrs_bp_shr1(osrs_bp128_t v) {
    return _mm_or_si128(_mm_srli_epi64(v, 1), _mm_slli_epi64(_mm_srli_si128(v, 8), 63));
}
static inline int osrs_bp_nz(osrs_bp128_t v) {
#ifdef __SSE4_1__
    return !_mm_testz_si128(v, v);
#else
    return _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) != 0xFFFF;
#endif
}
#else
typedef unsigned __int128 osrs_bp128_t;
static inline osrs_bp128_t osrs_bp_zero(void) { return 0; }
static inline osrs_bp128_t osrs_bp_load(const unsigned __int128* p) { return *p; }
static inline void osrs_bp_store(unsigned __int128* p, osrs_bp128_t v) { *p = v; }
static inline osrs_bp128_t osrs_bp_and(osrs_bp128_t a, osrs_bp128_t b) { return a & b; }
static inline osrs_bp128_t osrs_bp_or(osrs_bp128_t a, osrs_bp128_t b) { return a | b; }
static inline osrs_bp128_t osrs_bp_bic(osrs_bp128_t a, osrs_bp128_t b) { return a & ~b; }
static inline osrs_bp128_t osrs_bp_shl1(osrs_bp128_t v) { return v << 1; }
static inline osrs_bp128_t osrs_bp_shr1(osrs_bp128_t v) { return v >> 1; }
static inline int osrs_bp_nz(osrs_bp128_t v) { return v != 0; }
#endif

/* Single-pass 2-shift SIMD bit-parallel forward-only BFS (used for full-component flood). */
static OSRS_ROUTE_NOINLINE int encounter_route_world_bp_flood(
    const unsigned __int128* __restrict__ planes,
    encounter_route_cover_fn cover,
    const void* cover_ctx,
    int src,
    unsigned __int128* __restrict__ visited,
    unsigned __int128* __restrict__ pool,
    uint32_t* layer_off,
    uint8_t* layer_c0,
    uint8_t* layer_c1,
    int* max_d_out,
    int* vmin_out,
    int* vmax_out,
    uint64_t* nodes_out
) {
    int sx = src >> 7;
    unsigned __int128 src_bit = (unsigned __int128)1 << (src & 127);
    visited[sx] = src_bit;
    pool[0] = src_bit;
    layer_off[0] = 0;
    layer_c0[0] = (uint8_t)sx;
    layer_c1[0] = (uint8_t)sx;
    uint32_t pool_used = 1;
    int c0 = sx, c1 = sx, vmin = sx, vmax = sx, d = 0;
    osrs_bp128_t zero = osrs_bp_zero();
    while (c0 <= c1) {
        if (cover) cover(cover_ctx, c0, c1);
        int nc0 = c0 > 0 ? c0 - 1 : 0;
        int nc1 = c1 < 127 ? c1 + 1 : 127;
        uint32_t span = (uint32_t)(nc1 - nc0 + 1);
        if (d + 1 >= OSRS_WORLD_BP_MAX_LAYERS || pool_used + span > OSRS_WORLD_BP_POOL_CAP) {
            for (int x = vmin; x <= vmax; x++) visited[x] = 0;
            *max_d_out = d;
            *vmin_out = 128;
            *vmax_out = -1;
            return -2;
        }
        const unsigned __int128* prev = pool + layer_off[d];
        unsigned __int128* dst = pool + pool_used;
        osrs_bp128_t ap_s = zero, ap_d = zero, ap_u = zero;
        osrs_bp128_t ac_s = zero, ac_d = zero, ac_u = zero;
        int new_c0 = 128, new_c1 = -1;
#define BP_F_EMIT(cx_e, s_e, d_e, u_e) do { \
            int cx_ = (cx_e); \
            osrs_bp128_t raw_ = osrs_bp_or(osrs_bp_or((s_e), osrs_bp_shr1(d_e)), osrs_bp_shl1(u_e)); \
            osrs_bp128_t v_ = osrs_bp_load(&visited[cx_]); \
            osrs_bp128_t nf_ = osrs_bp_bic(raw_, v_); \
            osrs_bp_store(&dst[cx_ - nc0], nf_); \
            osrs_bp_store(&visited[cx_], osrs_bp_or(v_, nf_)); \
            if (osrs_bp_nz(nf_)) { if (cx_ < new_c0) new_c0 = cx_; new_c1 = cx_; } \
        } while (0)
        int x = c0;
        if (x == 0) {
            osrs_bp128_t f = osrs_bp_load(&prev[0]);
            const unsigned __int128* p = planes;
            ap_d = osrs_bp_and(f, osrs_bp_load(&p[1]));
            ap_u = osrs_bp_and(f, osrs_bp_load(&p[6]));
            ac_s = osrs_bp_and(f, osrs_bp_load(&p[4]));
            ac_d = osrs_bp_and(f, osrs_bp_load(&p[2]));
            ac_u = osrs_bp_and(f, osrs_bp_load(&p[7]));
            x = 1;
        }
        for (; x <= c1; x++) {
            osrs_bp128_t f = osrs_bp_load(&prev[x - c0]);
            const unsigned __int128* p = planes + (x << 3);
            BP_F_EMIT(x - 1, osrs_bp_or(ap_s, osrs_bp_and(f, osrs_bp_load(&p[3]))),
                             osrs_bp_or(ap_d, osrs_bp_and(f, osrs_bp_load(&p[0]))),
                             osrs_bp_or(ap_u, osrs_bp_and(f, osrs_bp_load(&p[5]))));
            ap_s = ac_s;
            ap_d = osrs_bp_or(ac_d, osrs_bp_and(f, osrs_bp_load(&p[1])));
            ap_u = osrs_bp_or(ac_u, osrs_bp_and(f, osrs_bp_load(&p[6])));
            ac_s = osrs_bp_and(f, osrs_bp_load(&p[4]));
            ac_d = osrs_bp_and(f, osrs_bp_load(&p[2]));
            ac_u = osrs_bp_and(f, osrs_bp_load(&p[7]));
        }
        BP_F_EMIT(c1, ap_s, ap_d, ap_u);
        if (c1 < 127) BP_F_EMIT(c1 + 1, ac_s, ac_d, ac_u);
#undef BP_F_EMIT
        if (new_c0 > new_c1) break;
        d++;
        layer_off[d] = pool_used + (uint32_t)(new_c0 - nc0);
        layer_c0[d] = (uint8_t)new_c0;
        layer_c1[d] = (uint8_t)new_c1;
        pool_used = layer_off[d] + (uint32_t)(new_c1 - new_c0 + 1);
        if (new_c0 < vmin) vmin = new_c0;
        if (new_c1 > vmax) vmax = new_c1;
        c0 = new_c0;
        c1 = new_c1;
    }
#ifdef WORLD_PROFILE
    uint64_t nodes = 0;
    for (int x = vmin; x <= vmax; x++) nodes += osrs_route_popcount128(visited[x]);
    *nodes_out += nodes;
#else
    (void)nodes_out;
#endif
    *max_d_out = d;
    *vmin_out = vmin;
    *vmax_out = vmax;
    return -1;
}

/* Bidirectional single-pass 2-shift SIMD bit-parallel BFS on a 128x128 clipped step-plane grid.
   Always expands the narrower column frontier. Returns D >= 0 on meet, -1 on forward exhaustion (f_vis complete),
   -3 on reverse exhaustion (target unreachable, f_vis incomplete), -2 on pool overflow. */
static OSRS_ROUTE_NOINLINE int encounter_route_world_bp_bidir(
    const unsigned __int128* __restrict__ planes,
    encounter_route_cover_fn cover,
    const void* cover_ctx,
    int src,
    int single_target,
    const unsigned __int128* __restrict__ target_cols,
    int tmin_x,
    int tmax_x,
    unsigned __int128* __restrict__ f_vis,
    unsigned __int128* __restrict__ r_vis,
    unsigned __int128* __restrict__ f_pool,
    uint32_t* f_off,
    uint8_t* f_c0,
    uint8_t* f_c1,
    unsigned __int128* __restrict__ r_pool,
    uint32_t* r_off,
    uint8_t* r_c0,
    uint8_t* r_c1,
    int* fd_out,
    int* rd_out,
    int* fv_min_out,
    int* fv_max_out,
    uint64_t* nodes_out
) {
    enum { HALF_POOL = OSRS_WORLD_BP_POOL_CAP / 2, HALF_LAYERS = OSRS_WORLD_BP_MAX_LAYERS / 2 };
    int sx = src >> 7;
    unsigned __int128 src_bit = (unsigned __int128)1 << (src & 127);
    f_vis[sx] = src_bit;
    f_pool[0] = src_bit;
    f_off[0] = 0;
    f_c0[0] = (uint8_t)sx;
    f_c1[0] = (uint8_t)sx;
    uint32_t f_used = 1, r_used = 0;
    int fc0 = sx, fc1 = sx, f_vmin = sx, f_vmax = sx, fd = 0;
    int rc0, rc1, r_vmin, r_vmax, rd = 0;
    if (single_target >= 0) {
        int tx = single_target >> 7;
        unsigned __int128 tbit = (unsigned __int128)1 << (single_target & 127);
        r_vis[tx] = tbit;
        r_pool[0] = tbit;
        r_off[0] = 0;
        r_c0[0] = (uint8_t)tx;
        r_c1[0] = (uint8_t)tx;
        r_used = 1;
        rc0 = rc1 = r_vmin = r_vmax = tx;
    } else {
        rc0 = tmin_x;
        rc1 = tmax_x;
        for (int x = rc0; x <= rc1; x++) {
            r_vis[x] = target_cols[x];
            r_pool[x - rc0] = target_cols[x];
        }
        r_off[0] = 0;
        r_c0[0] = (uint8_t)rc0;
        r_c1[0] = (uint8_t)rc1;
        r_used = (uint32_t)(rc1 - rc0 + 1);
        r_vmin = rc0;
        r_vmax = rc1;
    }
    osrs_bp128_t zero = osrs_bp_zero();
    int status = -1;
    for (;;) {
        if ((fc1 - fc0) <= (rc1 - rc0)) {
            if (cover) cover(cover_ctx, fc0, fc1);
            int nc0 = fc0 > 0 ? fc0 - 1 : 0;
            int nc1 = fc1 < 127 ? fc1 + 1 : 127;
            uint32_t span = (uint32_t)(nc1 - nc0 + 1);
            if (fd + 1 >= HALF_LAYERS || f_used + span > HALF_POOL) {
                status = -2;
                break;
            }
            const unsigned __int128* prev = f_pool + f_off[fd];
            unsigned __int128* dst = f_pool + f_used;
            osrs_bp128_t ap_s = zero, ap_d = zero, ap_u = zero;
            osrs_bp128_t ac_s = zero, ac_d = zero, ac_u = zero;
            int new_c0 = 128, new_c1 = -1;
#define BP_BIDIR_F_EMIT(cx_e, s_e, d_e, u_e) do { \
                int cx_ = (cx_e); \
                osrs_bp128_t raw_ = osrs_bp_or(osrs_bp_or((s_e), osrs_bp_shr1(d_e)), osrs_bp_shl1(u_e)); \
                osrs_bp128_t v_ = osrs_bp_load(&f_vis[cx_]); \
                osrs_bp128_t nf_ = osrs_bp_bic(raw_, v_); \
                osrs_bp_store(&dst[cx_ - nc0], nf_); \
                osrs_bp_store(&f_vis[cx_], osrs_bp_or(v_, nf_)); \
                if (osrs_bp_nz(nf_)) { if (cx_ < new_c0) new_c0 = cx_; new_c1 = cx_; } \
            } while (0)
            int x = fc0;
            if (x == 0) {
                osrs_bp128_t f = osrs_bp_load(&prev[0]);
                const unsigned __int128* p = planes;
                ap_d = osrs_bp_and(f, osrs_bp_load(&p[1]));
                ap_u = osrs_bp_and(f, osrs_bp_load(&p[6]));
                ac_s = osrs_bp_and(f, osrs_bp_load(&p[4]));
                ac_d = osrs_bp_and(f, osrs_bp_load(&p[2]));
                ac_u = osrs_bp_and(f, osrs_bp_load(&p[7]));
                x = 1;
            }
            for (; x <= fc1; x++) {
                osrs_bp128_t f = osrs_bp_load(&prev[x - fc0]);
                const unsigned __int128* p = planes + (x << 3);
                BP_BIDIR_F_EMIT(x - 1, osrs_bp_or(ap_s, osrs_bp_and(f, osrs_bp_load(&p[3]))),
                                       osrs_bp_or(ap_d, osrs_bp_and(f, osrs_bp_load(&p[0]))),
                                       osrs_bp_or(ap_u, osrs_bp_and(f, osrs_bp_load(&p[5]))));
                ap_s = ac_s;
                ap_d = osrs_bp_or(ac_d, osrs_bp_and(f, osrs_bp_load(&p[1])));
                ap_u = osrs_bp_or(ac_u, osrs_bp_and(f, osrs_bp_load(&p[6])));
                ac_s = osrs_bp_and(f, osrs_bp_load(&p[4]));
                ac_d = osrs_bp_and(f, osrs_bp_load(&p[2]));
                ac_u = osrs_bp_and(f, osrs_bp_load(&p[7]));
            }
            BP_BIDIR_F_EMIT(fc1, ap_s, ap_d, ap_u);
            if (fc1 < 127) BP_BIDIR_F_EMIT(fc1 + 1, ac_s, ac_d, ac_u);
#undef BP_BIDIR_F_EMIT
            if (new_c0 > new_c1) {
                status = -1;
                break;
            }
            fd++;
            f_off[fd] = f_used + (uint32_t)(new_c0 - nc0);
            f_c0[fd] = (uint8_t)new_c0;
            f_c1[fd] = (uint8_t)new_c1;
            f_used = f_off[fd] + (uint32_t)(new_c1 - new_c0 + 1);
            if (new_c0 < f_vmin) f_vmin = new_c0;
            if (new_c1 > f_vmax) f_vmax = new_c1;
            fc0 = new_c0;
            fc1 = new_c1;
            int ov0 = fc0 > rc0 ? fc0 : rc0;
            int ov1 = fc1 < rc1 ? fc1 : rc1;
            if (ov0 <= ov1) {
                const unsigned __int128* fl = f_pool + f_off[fd];
                const unsigned __int128* rl = r_pool + r_off[rd];
                int met = 0;
                for (int cx = ov0; cx <= ov1; cx++)
                    if (fl[cx - fc0] & rl[cx - rc0]) { met = 1; break; }
                if (met) {
                    status = fd + rd;
                    break;
                }
            }
        } else {
            int rnc0 = rc0 > 0 ? rc0 - 1 : 0;
            int rnc1 = rc1 < 127 ? rc1 + 1 : 127;
            if (cover) cover(cover_ctx, rnc0, rnc1);
            uint32_t span = (uint32_t)(rnc1 - rnc0 + 1);
            if (rd + 1 >= HALF_LAYERS || r_used + span > HALF_POOL) {
                status = -2;
                break;
            }
            const unsigned __int128* prev = r_pool + r_off[rd];
            unsigned __int128* dst = r_pool + r_used;
            osrs_bp128_t rw = zero, rw_l = zero, rw_r = zero;
            osrs_bp128_t r0 = rnc0 >= rc0 ? osrs_bp_load(&prev[0]) : zero;
            osrs_bp128_t r0_l = osrs_bp_shl1(r0), r0_r = osrs_bp_shr1(r0);
            int new_c0 = 128, new_c1 = -1;
            for (int x = rnc0; x <= rnc1; x++) {
                osrs_bp128_t re = x < rc1 ? osrs_bp_load(&prev[x + 1 - rc0]) : zero;
                osrs_bp128_t re_l = osrs_bp_shl1(re), re_r = osrs_bp_shr1(re);
                const unsigned __int128* p = planes + (x << 3);
                osrs_bp128_t raw = osrs_bp_or(
                    osrs_bp_or(osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[3]), rw), osrs_bp_and(osrs_bp_load(&p[4]), re)),
                               osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[1]), r0_l), osrs_bp_and(osrs_bp_load(&p[6]), r0_r))),
                    osrs_bp_or(osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[0]), rw_l), osrs_bp_and(osrs_bp_load(&p[2]), re_l)),
                               osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[5]), rw_r), osrs_bp_and(osrs_bp_load(&p[7]), re_r))));
                osrs_bp128_t v = osrs_bp_load(&r_vis[x]);
                osrs_bp128_t nf = osrs_bp_bic(raw, v);
                osrs_bp_store(&dst[x - rnc0], nf);
                osrs_bp_store(&r_vis[x], osrs_bp_or(v, nf));
                if (osrs_bp_nz(nf)) {
                    if (x < new_c0) new_c0 = x;
                    new_c1 = x;
                }
                rw = r0; rw_l = r0_l; rw_r = r0_r;
                r0 = re; r0_l = re_l; r0_r = re_r;
            }
            if (new_c0 > new_c1) {
                status = -3;
                break;
            }
            rd++;
            r_off[rd] = r_used + (uint32_t)(new_c0 - rnc0);
            r_c0[rd] = (uint8_t)new_c0;
            r_c1[rd] = (uint8_t)new_c1;
            r_used = r_off[rd] + (uint32_t)(new_c1 - new_c0 + 1);
            if (new_c0 < r_vmin) r_vmin = new_c0;
            if (new_c1 > r_vmax) r_vmax = new_c1;
            rc0 = new_c0;
            rc1 = new_c1;
            int ov0 = fc0 > rc0 ? fc0 : rc0;
            int ov1 = fc1 < rc1 ? fc1 : rc1;
            if (ov0 <= ov1) {
                const unsigned __int128* fl = f_pool + f_off[fd];
                const unsigned __int128* rl = r_pool + r_off[rd];
                int met = 0;
                for (int cx = ov0; cx <= ov1; cx++)
                    if (fl[cx - fc0] & rl[cx - rc0]) { met = 1; break; }
                if (met) {
                    status = fd + rd;
                    break;
                }
            }
        }
    }
#ifdef WORLD_PROFILE
    uint64_t nodes = 0;
    if (status == -1) {
        for (int x = f_vmin; x <= f_vmax; x++) nodes += osrs_route_popcount128(f_vis[x]);
        *fv_min_out = f_vmin;
        *fv_max_out = f_vmax;
    } else {
        for (int x = f_vmin; x <= f_vmax; x++) {
            nodes += osrs_route_popcount128(f_vis[x]);
            f_vis[x] = 0;
        }
        *fv_min_out = 128;
        *fv_max_out = -1;
    }
    for (int x = r_vmin; x <= r_vmax; x++) {
        nodes += osrs_route_popcount128(r_vis[x]);
        r_vis[x] = 0;
    }
    if (status >= 0) {
        const unsigned __int128* fl = f_pool + f_off[fd];
        for (int x = fc0; x <= fc1; x++) nodes -= osrs_route_popcount128(fl[x - fc0]);
        const unsigned __int128* rl = r_pool + r_off[rd];
        for (int x = rc0; x <= rc1; x++) nodes -= osrs_route_popcount128(rl[x - rc0]);
    }
    *nodes_out += nodes;
#else
    (void)nodes_out;
    if (status == -1) {
        *fv_min_out = f_vmin;
        *fv_max_out = f_vmax;
    } else {
        for (int x = f_vmin; x <= f_vmax; x++) f_vis[x] = 0;
        *fv_min_out = 128;
        *fv_max_out = -1;
    }
    for (int x = r_vmin; x <= r_vmax; x++) r_vis[x] = 0;
#endif
    *fd_out = fd;
    *rd_out = rd;
    return status;
}

/* Prunes layer[d] in place backwards from sp_next (on [sc0..sc1]) into sp_cur, returning new tight [nsc0..nsc1]. */
static inline void encounter_route_world_bp_prune_back_step(
    const unsigned __int128* __restrict__ planes,
    unsigned __int128* __restrict__ lay,
    uint32_t* off_io,
    uint8_t* c0_io,
    uint8_t* c1_io,
    unsigned __int128* __restrict__ sp_next,
    unsigned __int128* __restrict__ sp_cur,
    int* sc0_io,
    int* sc1_io
) {
    int sc0 = *sc0_io, sc1 = *sc1_io;
    sp_next[sc0] = 0;
    sp_next[sc0 + 1] = 0;
    sp_next[sc1 + 3] = 0;
    sp_next[sc1 + 4] = 0;
    int lc0 = *c0_io, lc1 = *c1_io;
    int ax0 = sc0 - 1 > lc0 ? sc0 - 1 : lc0;
    int ax1 = sc1 + 1 < lc1 ? sc1 + 1 : lc1;
    osrs_bp128_t sw = osrs_bp_load(&sp_next[ax0 + 1]);
    osrs_bp128_t sw_l = osrs_bp_shl1(sw), sw_r = osrs_bp_shr1(sw);
    osrs_bp128_t s0 = osrs_bp_load(&sp_next[ax0 + 2]);
    osrs_bp128_t s0_l = osrs_bp_shl1(s0), s0_r = osrs_bp_shr1(s0);
    int nsc0 = 128, nsc1 = -1;
    for (int x = ax0; x <= ax1; x++) {
        osrs_bp128_t se = osrs_bp_load(&sp_next[x + 3]);
        osrs_bp128_t se_l = osrs_bp_shl1(se), se_r = osrs_bp_shr1(se);
        osrs_bp128_t l = osrs_bp_load(&lay[x - lc0]);
        const unsigned __int128* p = planes + (x << 3);
        osrs_bp128_t reach = osrs_bp_or(
            osrs_bp_or(osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[3]), sw), osrs_bp_and(osrs_bp_load(&p[4]), se)),
                       osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[1]), s0_l), osrs_bp_and(osrs_bp_load(&p[6]), s0_r))),
            osrs_bp_or(osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[0]), sw_l), osrs_bp_and(osrs_bp_load(&p[2]), se_l)),
                       osrs_bp_or(osrs_bp_and(osrs_bp_load(&p[5]), sw_r), osrs_bp_and(osrs_bp_load(&p[7]), se_r))));
        osrs_bp128_t s = osrs_bp_and(l, reach);
        osrs_bp_store(&lay[x - lc0], s);
        osrs_bp_store(&sp_cur[x + 2], s);
        if (osrs_bp_nz(s)) {
            if (x < nsc0) nsc0 = x;
            nsc1 = x;
        }
        sw = s0; sw_l = s0_l; sw_r = s0_r;
        s0 = se; s0_l = se_l; s0_r = se_r;
    }
    *off_io += (uint32_t)(nsc0 - lc0);
    *c0_io = (uint8_t)nsc0;
    *c1_io = (uint8_t)nsc1;
    *sc0_io = nsc0;
    *sc1_io = nsc1;
}

/* Prunes layer[k] in place forwards from sp_prev (on [sc0..sc1]) into sp_cur, returning new tight [nsc0..nsc1]. */
static inline void encounter_route_world_bp_prune_fwd_step(
    const unsigned __int128* __restrict__ planes,
    unsigned __int128* __restrict__ lay,
    uint32_t* off_io,
    uint8_t* c0_io,
    uint8_t* c1_io,
    const unsigned __int128* __restrict__ sp_prev,
    unsigned __int128* __restrict__ sp_cur,
    int* sc0_io,
    int* sc1_io
) {
    int sc0 = *sc0_io, sc1 = *sc1_io;
    int lc0 = *c0_io, lc1 = *c1_io;
    osrs_bp128_t zero = osrs_bp_zero();
    osrs_bp128_t ap_s = zero, ap_d = zero, ap_u = zero;
    osrs_bp128_t ac_s = zero, ac_d = zero, ac_u = zero;
    int nsc0 = 128, nsc1 = -1;
#define BP_PF_EMIT(cx_e, s_e, d_e, u_e) do { \
        int cx_ = (cx_e); \
        if (cx_ >= lc0 && cx_ <= lc1) { \
            osrs_bp128_t raw_ = osrs_bp_or(osrs_bp_or((s_e), osrs_bp_shr1(d_e)), osrs_bp_shl1(u_e)); \
            osrs_bp128_t s_ = osrs_bp_and(osrs_bp_load(&lay[cx_ - lc0]), raw_); \
            osrs_bp_store(&lay[cx_ - lc0], s_); \
            osrs_bp_store(&sp_cur[cx_ + 2], s_); \
            if (osrs_bp_nz(s_)) { if (cx_ < nsc0) nsc0 = cx_; nsc1 = cx_; } \
        } \
    } while (0)
    int x = sc0;
    if (x == 0) {
        osrs_bp128_t f = osrs_bp_load(&sp_prev[2]);
        const unsigned __int128* p = planes;
        ap_d = osrs_bp_and(f, osrs_bp_load(&p[1]));
        ap_u = osrs_bp_and(f, osrs_bp_load(&p[6]));
        ac_s = osrs_bp_and(f, osrs_bp_load(&p[4]));
        ac_d = osrs_bp_and(f, osrs_bp_load(&p[2]));
        ac_u = osrs_bp_and(f, osrs_bp_load(&p[7]));
        x = 1;
    }
    for (; x <= sc1; x++) {
        osrs_bp128_t f = osrs_bp_load(&sp_prev[x + 2]);
        const unsigned __int128* p = planes + (x << 3);
        BP_PF_EMIT(x - 1, osrs_bp_or(ap_s, osrs_bp_and(f, osrs_bp_load(&p[3]))),
                          osrs_bp_or(ap_d, osrs_bp_and(f, osrs_bp_load(&p[0]))),
                          osrs_bp_or(ap_u, osrs_bp_and(f, osrs_bp_load(&p[5]))));
        ap_s = ac_s;
        ap_d = osrs_bp_or(ac_d, osrs_bp_and(f, osrs_bp_load(&p[1])));
        ap_u = osrs_bp_or(ac_u, osrs_bp_and(f, osrs_bp_load(&p[6])));
        ac_s = osrs_bp_and(f, osrs_bp_load(&p[4]));
        ac_d = osrs_bp_and(f, osrs_bp_load(&p[2]));
        ac_u = osrs_bp_and(f, osrs_bp_load(&p[7]));
    }
    BP_PF_EMIT(sc1, ap_s, ap_d, ap_u);
    if (sc1 < 127) BP_PF_EMIT(sc1 + 1, ac_s, ac_d, ac_u);
#undef BP_PF_EMIT
    *off_io += (uint32_t)(nsc0 - lc0);
    *c0_io = (uint8_t)nsc0;
    *c1_io = (uint8_t)nsc1;
    *sc0_io = nsc0;
    *sc1_io = nsc1;
}

/* Extracts the exact OSRS BFS winning target and via[] parent chain from bidirectional (f_layer[0..fd], r_layer[0..rd]).
   If single_dest >= 0 (unidirectional fallback on f_layer only, rd == 0), prunes backward from single_dest.
   If fb_sorted != NULL && fb_n > 1, picks the first tile in fb_sorted reachable at depth fd+rd and extracts the exact path to it. */
static OSRS_ROUTE_NOINLINE int encounter_route_world_bp_extract(
    const uint8_t* __restrict__ legal_step_masks,
    const unsigned __int128* __restrict__ planes,
    int src,
    int fd,
    int rd,
    int single_dest,
    const uint16_t* fb_sorted,
    int fb_n,
    unsigned __int128* f_pool,
    uint32_t* f_off,
    uint8_t* f_c0,
    uint8_t* f_c1,
    unsigned __int128* r_pool,
    uint32_t* r_off,
    uint8_t* r_c0,
    uint8_t* r_c1,
    int8_t* __restrict__ via,
    uint16_t* q0,
    uint16_t* q1
) {
    unsigned __int128 sp_a[134], sp_b[132], sp_m[132];
    int mc0 = 128, mc1 = -1;
    if (single_dest >= 0) {
        int tx = single_dest >> 7;
        unsigned __int128 tbit = (unsigned __int128)1 << (single_dest & 127);
        sp_m[tx + 2] = tbit;
        f_pool[f_off[fd] + (uint32_t)(tx - f_c0[fd])] = tbit;
        f_off[fd] += (uint32_t)(tx - f_c0[fd]);
        f_c0[fd] = (uint8_t)tx;
        f_c1[fd] = (uint8_t)tx;
        mc0 = mc1 = tx;
    } else {
        int fc0 = f_c0[fd], fc1 = f_c1[fd];
        int rc0 = r_c0[rd], rc1 = r_c1[rd];
        int ov0 = fc0 > rc0 ? fc0 : rc0;
        int ov1 = fc1 < rc1 ? fc1 : rc1;
        unsigned __int128* fl = f_pool + f_off[fd];
        const unsigned __int128* rl = r_pool + r_off[rd];
        for (int x = ov0; x <= ov1; x++) {
            unsigned __int128 s = fl[x - fc0] & rl[x - rc0];
            fl[x - fc0] = s;
            sp_m[x + 2] = s;
            if (s) {
                if (x < mc0) mc0 = x;
                mc1 = x;
            }
        }
        f_off[fd] += (uint32_t)(mc0 - fc0);
        f_c0[fd] = (uint8_t)mc0;
        f_c1[fd] = (uint8_t)mc1;
    }
    if (rd > 0 && fb_sorted && fb_n > 1) {
        const unsigned __int128* sp_prev = sp_m;
        unsigned __int128* sp_cur = sp_a;
        unsigned __int128* sp_alt = sp_b;
        int sc0 = mc0, sc1 = mc1;
        for (int k = rd - 1; k >= 0; k--) {
            encounter_route_world_bp_prune_fwd_step(
                planes, r_pool + r_off[k], &r_off[k], &r_c0[k], &r_c1[k],
                sp_prev, sp_cur, &sc0, &sc1);
            sp_prev = sp_cur;
            unsigned __int128* tmp = sp_cur;
            sp_cur = sp_alt;
            sp_alt = tmp;
        }
    }
    if (fb_sorted && fb_n > 1) {
        int dest = -1;
        int lc0 = rd > 0 ? r_c0[0] : f_c0[fd];
        int lc1 = rd > 0 ? r_c1[0] : f_c1[fd];
        const unsigned __int128* lay = rd > 0 ? (r_pool + r_off[0]) : (f_pool + f_off[fd]);
        for (int i = 0; i < fb_n; i++) {
            int p = fb_sorted[i], lx = p >> 7;
            if (lx >= lc0 && lx <= lc1 && (lay[lx - lc0] & ((unsigned __int128)1 << (p & 127)))) {
                dest = p;
                break;
            }
        }
        int tx = dest >> 7;
        unsigned __int128 tbit = (unsigned __int128)1 << (dest & 127);
        if (rd == 0) {
            sp_m[tx + 2] = tbit;
            f_pool[f_off[fd] + (uint32_t)(tx - f_c0[fd])] = tbit;
            f_off[fd] += (uint32_t)(tx - f_c0[fd]);
            f_c0[fd] = (uint8_t)tx;
            f_c1[fd] = (uint8_t)tx;
            mc0 = mc1 = tx;
        } else {
            unsigned __int128* sp_next = sp_a;
            unsigned __int128* sp_cur = sp_b;
            sp_next[tx + 2] = tbit;
            r_pool[r_off[0] + (uint32_t)(tx - r_c0[0])] = tbit;
            r_off[0] += (uint32_t)(tx - r_c0[0]);
            r_c0[0] = (uint8_t)tx;
            r_c1[0] = (uint8_t)tx;
            int sc0 = tx, sc1 = tx;
            for (int k = 1; k < rd; k++) {
                encounter_route_world_bp_prune_back_step(
                    planes, r_pool + r_off[k], &r_off[k], &r_c0[k], &r_c1[k],
                    sp_next, sp_cur, &sc0, &sc1);
                unsigned __int128* tmp = sp_next;
                sp_next = sp_cur;
                sp_cur = tmp;
            }
            encounter_route_world_bp_prune_back_step(
                planes, f_pool + f_off[fd], &f_off[fd], &f_c0[fd], &f_c1[fd],
                sp_next, sp_m, &sc0, &sc1);
            mc0 = sc0;
            mc1 = sc1;
        }
    }
    if (fd > 1) {
        unsigned __int128* sp_next = sp_m;
        unsigned __int128* sp_cur = sp_a;
        int sc0 = mc0, sc1 = mc1;
        for (int d = fd - 1; d >= 1; d--) {
            encounter_route_world_bp_prune_back_step(
                planes, f_pool + f_off[d], &f_off[d], &f_c0[d], &f_c1[d],
                sp_next, sp_cur, &sc0, &sc1);
            unsigned __int128* tmp = sp_next;
            sp_next = sp_cur;
            sp_cur = tmp;
        }
    }
    int best_d = fd + rd;
    int cur_x = src >> 7, cur_y = src & 127;
    via[src] = VIA_START;
    for (int d = 0; d < best_d; d++) {
        int nc0, nc1;
        const unsigned __int128* nsp;
        if (d + 1 <= fd) {
            nc0 = f_c0[d + 1];
            nc1 = f_c1[d + 1];
            nsp = f_pool + f_off[d + 1];
        } else {
            int rk = best_d - 1 - d;
            nc0 = r_c0[rk];
            nc1 = r_c1[rk];
            nsp = r_pool + r_off[rk];
        }
        unsigned __int128 wm = (cur_x - 1 >= nc0 && cur_x - 1 <= nc1) ? nsp[cur_x - 1 - nc0] : 0;
        unsigned __int128 w0 = (cur_x >= nc0 && cur_x <= nc1) ? nsp[cur_x - nc0] : 0;
        unsigned __int128 wp = (cur_x + 1 >= nc0 && cur_x + 1 <= nc1) ? nsp[cur_x + 1 - nc0] : 0;
        uint32_t lm, l0, lp;
        if (cur_y) {
            int sh = cur_y - 1;
            lm = (uint32_t)(wm >> sh) & 7u;
            l0 = (uint32_t)(w0 >> sh) & 7u;
            lp = (uint32_t)(wp >> sh) & 7u;
        } else {
            lm = (uint32_t)((wm << 1) & 6u);
            l0 = (uint32_t)((w0 << 1) & 6u);
            lp = (uint32_t)((wp << 1) & 6u);
        }
        uint8_t sp8 = (uint8_t)(
            ((UINT64_C(0x2928212009080100) >> (lm * 8)) & 0xFFu) |
            ((l0 & 1u) << 1) | ((l0 & 4u) << 4) |
            ((UINT64_C(0x9490848014100400) >> (lp * 8)) & 0xFFu));
        int cur = (cur_x << 7) | cur_y;
        uint8_t m = legal_step_masks[cur] & sp8;
        if (!m) {
            fprintf(stderr, "OSRS world bit-parallel SP-DAG lost its target\n");
            abort();
        }
        int od = __builtin_ctz(osrs_world_step_to_ord[m]);
        cur_x += encounter_route_osrs_dx[od];
        cur_y += encounter_route_osrs_dy[od];
        via[(cur_x << 7) | cur_y] = encounter_route_osrs_via[od];
    }
    (void)q0;
    (void)q1;
    return (cur_x << 7) | cur_y;
}

static inline void encounter_route_world_build_result(
    const EncounterRouteInput* input,
    const int8_t* via,
    EncounterRouteResult* result,
    int dest,
    uint16_t distance
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    int source_x = input->source_x - grid->origin_x;
    int source_y = input->source_y - grid->origin_y;
    int current_x = dest >> 7;
    int current_y = dest & 127;
    result->distance = distance;
    result->destination_x = grid->origin_x + current_x;
    result->destination_y = grid->origin_y + current_y;
    int first_x = source_x, first_y = source_y;
    int second_x = source_x, second_y = source_y;
    int direction = -1;
    uint16_t rem = distance;
    int wx_rev[ENCOUNTER_ROUTE_MAX_WAYPOINTS], wy_rev[ENCOUNTER_ROUTE_MAX_WAYPOINTS];
    int wp_head = 0, wp_n = 0;
    while (current_x != source_x || current_y != source_y) {
        if (rem == 1) {
            first_x = current_x;
            first_y = current_y;
        } else if (rem == 2) {
            second_x = current_x;
            second_y = current_y;
        }
        int next_direction = via[(current_x << 7) | current_y];
        if (direction != next_direction) {
            direction = next_direction;
            wx_rev[wp_head] = grid->origin_x + current_x;
            wy_rev[wp_head] = grid->origin_y + current_y;
            wp_head = wp_head + 1 == ENCOUNTER_ROUTE_MAX_WAYPOINTS ? 0 : wp_head + 1;
            if (wp_n < ENCOUNTER_ROUTE_MAX_WAYPOINTS) wp_n++;
        }
        encounter_route_parent(grid, next_direction, &current_x, &current_y);
        rem--;
    }
    for (int i = 0; i < wp_n; i++) {
        wp_head = wp_head ? wp_head - 1 : ENCOUNTER_ROUTE_MAX_WAYPOINTS - 1;
        result->waypoint_x[i] = wx_rev[wp_head];
        result->waypoint_y[i] = wy_rev[wp_head];
    }
    result->waypoint_count = (uint8_t)wp_n;
    if (distance == 0) return;
    result->first_dx = first_x - source_x;
    result->first_dy = first_y - source_y;
    if (distance >= 2 && input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN) {
        result->run_dx = second_x - first_x;
        result->run_dy = second_y - first_y;
    }
}

/* Finds the earliest layer d in [0..max_d] containing any tile in cands[0..n-1] and returns the first matching tile in scan order. */
static inline int encounter_route_world_bp_first_layer(
    const unsigned __int128* pool,
    const uint32_t* layer_off,
    const uint8_t* layer_c0,
    const uint8_t* layer_c1,
    int max_d,
    const uint16_t* cands,
    int n,
    int* depth_out
) {
    for (int d = 0; d <= max_d; d++) {
        int lc0 = layer_c0[d], lc1 = layer_c1[d];
        const unsigned __int128* lay = pool + layer_off[d];
        for (int i = 0; i < n; i++) {
            int p = cands[i], lx = p >> 7;
            if (lx < lc0 || lx > lc1) continue;
            if (lay[lx - lc0] & ((unsigned __int128)1 << (p & 127))) {
                *depth_out = d;
                return p;
            }
        }
    }
    fprintf(stderr, "OSRS world bit-parallel fallback lost its layer\n");
    abort();
}

static const int16_t osrs_strip64_osrs_delta[8] = {
    -64, 64, -1, 1, -65, 63, -63, 65
};

static inline void osrs_strip64_prune_back(
    const uint64_t* __restrict__ planes,
    uint64_t* __restrict__ lay,
    uint32_t* off_io,
    uint8_t* c0_io,
    uint8_t* c1_io,
    uint64_t* __restrict__ sp_next,
    uint64_t* __restrict__ sp_cur,
    int* sc0_io,
    int* sc1_io
) {
    int sc0 = *sc0_io, sc1 = *sc1_io;
    sp_next[sc0] = 0;
    sp_next[sc0 + 1] = 0;
    sp_next[sc1 + 3] = 0;
    sp_next[sc1 + 4] = 0;
    int lc0 = *c0_io, lc1 = *c1_io;
    int ax0 = sc0 - 1 > lc0 ? sc0 - 1 : lc0;
    int ax1 = sc1 + 1 < lc1 ? sc1 + 1 : lc1;
    uint64_t sw = sp_next[ax0 + 1], sw_l = sw << 1, sw_r = sw >> 1;
    uint64_t s0 = sp_next[ax0 + 2], s0_l = s0 << 1, s0_r = s0 >> 1;
    int nsc0 = 64, nsc1 = -1;
    for (int x = ax0; x <= ax1; x++) {
        uint64_t se = sp_next[x + 3], se_l = se << 1, se_r = se >> 1;
        const uint64_t* p = planes + (x << 3);
        uint64_t reach = (p[3] & sw) | (p[4] & se) | (p[1] & s0_l) | (p[6] & s0_r) |
                         (p[0] & sw_l) | (p[2] & se_l) | (p[5] & sw_r) | (p[7] & se_r);
        uint64_t s = lay[x - lc0] & reach;
        lay[x - lc0] = s;
        sp_cur[x + 2] = s;
        if (s) {
            if (x < nsc0) nsc0 = x;
            nsc1 = x;
        }
        sw = s0; sw_l = s0_l; sw_r = s0_r;
        s0 = se; s0_l = se_l; s0_r = se_r;
    }
    *off_io += (uint32_t)(nsc0 - lc0);
    *c0_io = (uint8_t)nsc0;
    *c1_io = (uint8_t)nsc1;
    *sc0_io = nsc0;
    *sc1_io = nsc1;
}

static inline void osrs_strip64_prune_fwd(
    const uint64_t* __restrict__ planes,
    uint64_t* __restrict__ lay,
    uint32_t* off_io,
    uint8_t* c0_io,
    uint8_t* c1_io,
    const uint64_t* __restrict__ sp_prev,
    uint64_t* __restrict__ sp_cur,
    int* sc0_io,
    int* sc1_io
) {
    int sc0 = *sc0_io, sc1 = *sc1_io;
    int lc0 = *c0_io, lc1 = *c1_io;
    uint64_t ap_s = 0, ap_d = 0, ap_u = 0, ac_s = 0, ac_d = 0, ac_u = 0;
    int nsc0 = 64, nsc1 = -1;
#define S64_PF_EMIT(cx_e, s_e, d_e, u_e) do { \
        int cx_ = (cx_e); \
        if (cx_ >= lc0 && cx_ <= lc1) { \
            uint64_t s_ = lay[cx_ - lc0] & ((s_e) | ((d_e) >> 1) | ((u_e) << 1)); \
            lay[cx_ - lc0] = s_; \
            sp_cur[cx_ + 2] = s_; \
            if (s_) { if (cx_ < nsc0) nsc0 = cx_; nsc1 = cx_; } \
        } \
    } while (0)
    for (int x = sc0; x <= sc1; x++) {
        uint64_t f = sp_prev[x + 2];
        const uint64_t* p = planes + (x << 3);
        S64_PF_EMIT(x - 1, ap_s | (f & p[3]), ap_d | (f & p[0]), ap_u | (f & p[5]));
        ap_s = ac_s;
        ap_d = ac_d | (f & p[1]);
        ap_u = ac_u | (f & p[6]);
        ac_s = f & p[4];
        ac_d = f & p[2];
        ac_u = f & p[7];
    }
    S64_PF_EMIT(sc1, ap_s, ap_d, ap_u);
    S64_PF_EMIT(sc1 + 1, ac_s, ac_d, ac_u);
#undef S64_PF_EMIT
    *off_io += (uint32_t)(nsc0 - lc0);
    *c0_io = (uint8_t)nsc0;
    *c1_io = (uint8_t)nsc1;
    *sc0_io = nsc0;
    *sc1_io = nsc1;
}

/* 64x64 pure-64-bit bidirectional BFS + OSRS tie-break extraction on [origin_x..origin_x+63] x [origin_y..origin_y+63].
   Source and targets must lie strictly inside [1..62] x [1..62].
   When fb_sorted != NULL && fb_n > 1, picks the first tile in fb_sorted reachable at minimum depth (exact fallback tie-break).
   Returns 1 with exact ROUTE_REACHED_TARGET iff frontiers meet without touching rows {0,63} or cols {0,63};
   otherwise returns 0 so caller falls back to full 128x128 solver. */
static OSRS_ROUTE_NOINLINE int osrs_route_try_strip64(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    const uint64_t* __restrict__ planes64,
    encounter_route_cover_fn cover,
    const void* cover_ctx,
    int origin_x,
    int origin_y,
    const uint64_t* __restrict__ target_cols,
    int tmin_x,
    int tmax_x,
    const uint16_t* fb_sorted,
    int fb_n,
    EncounterRouteResult* result
) {
    enum { HALF_POOL = OSRS_WORLD_BP_POOL_CAP, HALF_LAYERS = OSRS_WORLD_BP_MAX_LAYERS / 2 };
    uint64_t* f_pool = (uint64_t*)scratch->bp_pool;
    uint64_t* r_pool = f_pool + HALF_POOL;
    uint32_t* f_off = scratch->bp_layer_off;
    uint32_t* r_off = scratch->bp_layer_off + HALF_LAYERS;
    uint8_t* f_c0 = scratch->bp_layer_c0;
    uint8_t* r_c0 = scratch->bp_layer_c0 + HALF_LAYERS;
    uint8_t* f_c1 = scratch->bp_layer_c1;
    uint8_t* r_c1 = scratch->bp_layer_c1 + HALF_LAYERS;
    EncounterSourceRouteField* f0 = &scratch->source_fields[0];
    if (__builtin_expect(f0->valid, 0)) {
        memset(f0->visited, 0, 256 * sizeof(uint64_t));
        memset(f0->blocker_known, 0, 256 * sizeof(uint64_t));
        memset(f0->blocker_value, 0, 256 * sizeof(uint64_t));
        f0->valid = 0;
    }
    uint64_t* f_vis = f0->visited;
    uint64_t* r_vis = f0->blocker_value;
    const int sx = input->source_x - origin_x;
    const int sy = input->source_y - origin_y;
    const int src = (sx << 6) | sy;
    const uint64_t src_bit = 1ull << sy;
    f_vis[sx] = src_bit;
    f_pool[0] = src_bit;
    f_off[0] = 0;
    f_c0[0] = (uint8_t)sx;
    f_c1[0] = (uint8_t)sx;
    uint32_t f_used = 1, r_used = (uint32_t)(tmax_x - tmin_x + 1);
    int fc0 = sx, fc1 = sx, f_vmin = sx, f_vmax = sx, fd = 0;
    int rc0 = tmin_x, rc1 = tmax_x, r_vmin = tmin_x, r_vmax = tmax_x, rd = 0;
    for (int x = rc0; x <= rc1; x++) {
        r_vis[x] = target_cols[x];
        r_pool[x - rc0] = target_cols[x];
    }
    r_off[0] = 0;
    r_c0[0] = (uint8_t)rc0;
    r_c1[0] = (uint8_t)rc1;
    uint64_t y_edge = 0;
    int status = -1;
    for (;;) {
        if ((fc1 - fc0) <= (rc1 - rc0)) {
            cover(cover_ctx, fc0, fc1);
            int nc0 = fc0 - 1, nc1 = fc1 + 1;
            uint32_t span = (uint32_t)(nc1 - nc0 + 1);
            if (fd + 1 >= HALF_LAYERS || f_used + span > HALF_POOL) goto strip64_fail;
            const uint64_t* prev = f_pool + f_off[fd];
            uint64_t* dst = f_pool + f_used;
            uint64_t ap_s = 0, ap_d = 0, ap_u = 0, ac_s = 0, ac_d = 0, ac_u = 0;
            int new_c0 = 64, new_c1 = -1;
#define S64_F_EMIT(cx_e, s_e, d_e, u_e) do { \
                int cx_ = (cx_e); \
                uint64_t raw_ = (s_e) | ((d_e) >> 1) | ((u_e) << 1); \
                uint64_t v_ = f_vis[cx_]; \
                uint64_t nf_ = raw_ & ~v_; \
                dst[cx_ - nc0] = nf_; \
                f_vis[cx_] = v_ | nf_; \
                y_edge |= nf_; \
                if (nf_) { if (cx_ < new_c0) new_c0 = cx_; new_c1 = cx_; } \
            } while (0)
            for (int x = fc0; x <= fc1; x++) {
                uint64_t f = prev[x - fc0];
                const uint64_t* p = planes64 + (x << 3);
                S64_F_EMIT(x - 1, ap_s | (f & p[3]), ap_d | (f & p[0]), ap_u | (f & p[5]));
                ap_s = ac_s;
                ap_d = ac_d | (f & p[1]);
                ap_u = ac_u | (f & p[6]);
                ac_s = f & p[4];
                ac_d = f & p[2];
                ac_u = f & p[7];
            }
            S64_F_EMIT(fc1, ap_s, ap_d, ap_u);
            S64_F_EMIT(fc1 + 1, ac_s, ac_d, ac_u);
#undef S64_F_EMIT
            if (nc0 < f_vmin) f_vmin = nc0;
            if (nc1 > f_vmax) f_vmax = nc1;
            if (new_c0 > new_c1 || new_c0 == 0 || new_c1 == 63 || (y_edge & (1ull | (1ull << 63)))) goto strip64_fail;
            fd++;
            f_off[fd] = f_used + (uint32_t)(new_c0 - nc0);
            f_c0[fd] = (uint8_t)new_c0;
            f_c1[fd] = (uint8_t)new_c1;
            f_used = f_off[fd] + (uint32_t)(new_c1 - new_c0 + 1);
            fc0 = new_c0;
            fc1 = new_c1;
            int ov0 = fc0 > rc0 ? fc0 : rc0, ov1 = fc1 < rc1 ? fc1 : rc1;
            if (ov0 <= ov1) {
                const uint64_t* fl = f_pool + f_off[fd];
                const uint64_t* rl = r_pool + r_off[rd];
                for (int cx = ov0; cx <= ov1; cx++)
                    if (fl[cx - fc0] & rl[cx - rc0]) { status = fd + rd; break; }
                if (status >= 0) break;
            }
        } else {
            int rnc0 = rc0 - 1, rnc1 = rc1 + 1;
            cover(cover_ctx, rnc0, rnc1);
            uint32_t span = (uint32_t)(rnc1 - rnc0 + 1);
            if (rd + 1 >= HALF_LAYERS || r_used + span > HALF_POOL) goto strip64_fail;
            const uint64_t* prev = r_pool + r_off[rd];
            uint64_t* dst = r_pool + r_used;
            uint64_t rw = 0, rw_l = 0, rw_r = 0;
            uint64_t r0 = rnc0 >= rc0 ? prev[0] : 0;
            uint64_t r0_l = r0 << 1, r0_r = r0 >> 1;
            int new_c0 = 64, new_c1 = -1;
            for (int x = rnc0; x <= rnc1; x++) {
                uint64_t re = x < rc1 ? prev[x + 1 - rc0] : 0;
                uint64_t re_l = re << 1, re_r = re >> 1;
                const uint64_t* p = planes64 + (x << 3);
                uint64_t raw = (p[3] & rw) | (p[4] & re) | (p[1] & r0_l) | (p[6] & r0_r) |
                               (p[0] & rw_l) | (p[2] & re_l) | (p[5] & rw_r) | (p[7] & re_r);
                uint64_t v = r_vis[x];
                uint64_t nf = raw & ~v;
                dst[x - rnc0] = nf;
                r_vis[x] = v | nf;
                y_edge |= nf;
                if (nf) { if (x < new_c0) new_c0 = x; new_c1 = x; }
                rw = r0; rw_l = r0_l; rw_r = r0_r;
                r0 = re; r0_l = re_l; r0_r = re_r;
            }
            if (rnc0 < r_vmin) r_vmin = rnc0;
            if (rnc1 > r_vmax) r_vmax = rnc1;
            if (new_c0 > new_c1 || new_c0 == 0 || new_c1 == 63 || (y_edge & (1ull | (1ull << 63)))) goto strip64_fail;
            rd++;
            r_off[rd] = r_used + (uint32_t)(new_c0 - rnc0);
            r_c0[rd] = (uint8_t)new_c0;
            r_c1[rd] = (uint8_t)new_c1;
            r_used = r_off[rd] + (uint32_t)(new_c1 - new_c0 + 1);
            rc0 = new_c0;
            rc1 = new_c1;
            int ov0 = fc0 > rc0 ? fc0 : rc0, ov1 = fc1 < rc1 ? fc1 : rc1;
            if (ov0 <= ov1) {
                const uint64_t* fl = f_pool + f_off[fd];
                const uint64_t* rl = r_pool + r_off[rd];
                for (int cx = ov0; cx <= ov1; cx++)
                    if (fl[cx - fc0] & rl[cx - rc0]) { status = fd + rd; break; }
                if (status >= 0) break;
            }
        }
    }
    scratch->field_builds++;
#ifdef WORLD_PROFILE
    uint64_t nodes = 0;
    for (int x = f_vmin; x <= f_vmax; x++) { nodes += (uint64_t)__builtin_popcountll(f_vis[x]); f_vis[x] = 0; }
    for (int x = r_vmin; x <= r_vmax; x++) { nodes += (uint64_t)__builtin_popcountll(r_vis[x]); r_vis[x] = 0; }
    {
        const uint64_t* fl = f_pool + f_off[fd];
        for (int x = fc0; x <= fc1; x++) nodes -= (uint64_t)__builtin_popcountll(fl[x - fc0]);
        const uint64_t* rl = r_pool + r_off[rd];
        for (int x = rc0; x <= rc1; x++) nodes -= (uint64_t)__builtin_popcountll(rl[x - rc0]);
    }
    scratch->field_nodes += nodes;
#else
    for (int x = f_vmin; x <= f_vmax; x++) f_vis[x] = 0;
    for (int x = r_vmin; x <= r_vmax; x++) r_vis[x] = 0;
#endif

    {
        uint64_t sp_a[68], sp_b[68], sp_m[68];
        int mc0 = 64, mc1 = -1;
        {
            int ov0 = fc0 > rc0 ? fc0 : rc0, ov1 = fc1 < rc1 ? fc1 : rc1;
            uint64_t* fl = f_pool + f_off[fd];
            const uint64_t* rl = r_pool + r_off[rd];
            for (int x = ov0; x <= ov1; x++) {
                uint64_t s = fl[x - fc0] & rl[x - rc0];
                fl[x - fc0] = s;
                sp_m[x + 2] = s;
                if (s) { if (x < mc0) mc0 = x; mc1 = x; }
            }
            f_off[fd] += (uint32_t)(mc0 - fc0);
            f_c0[fd] = (uint8_t)mc0;
            f_c1[fd] = (uint8_t)mc1;
        }
        if (rd > 0 && fb_sorted && fb_n > 1) {
            const uint64_t* sp_prev = sp_m;
            uint64_t* sp_cur = sp_a;
            uint64_t* sp_alt = sp_b;
            int sc0 = mc0, sc1 = mc1;
            for (int k = rd - 1; k >= 0; k--) {
                osrs_strip64_prune_fwd(planes64, r_pool + r_off[k], &r_off[k], &r_c0[k], &r_c1[k], sp_prev, sp_cur, &sc0, &sc1);
                sp_prev = sp_cur;
                uint64_t* tmp = sp_cur; sp_cur = sp_alt; sp_alt = tmp;
            }
        }
        if (fb_sorted && fb_n > 1) {
            int dest_fb = -1;
            int lc0 = rd > 0 ? r_c0[0] : f_c0[fd];
            int lc1 = rd > 0 ? r_c1[0] : f_c1[fd];
            const uint64_t* lay = rd > 0 ? (r_pool + r_off[0]) : (f_pool + f_off[fd]);
            for (int i = 0; i < fb_n; i++) {
                int p = fb_sorted[i], lx = p >> 6;
                if (lx >= lc0 && lx <= lc1 && (lay[lx - lc0] & (1ull << (p & 63)))) {
                    dest_fb = p;
                    break;
                }
            }
            int tx = dest_fb >> 6;
            uint64_t tbit = 1ull << (dest_fb & 63);
            if (rd == 0) {
                sp_m[tx + 2] = tbit;
                f_pool[f_off[fd] + (uint32_t)(tx - f_c0[fd])] = tbit;
                f_off[fd] += (uint32_t)(tx - f_c0[fd]);
                f_c0[fd] = (uint8_t)tx;
                f_c1[fd] = (uint8_t)tx;
                mc0 = mc1 = tx;
            } else {
                uint64_t* sp_next = sp_a;
                uint64_t* sp_cur = sp_b;
                sp_next[tx + 2] = tbit;
                r_pool[r_off[0] + (uint32_t)(tx - r_c0[0])] = tbit;
                r_off[0] += (uint32_t)(tx - r_c0[0]);
                r_c0[0] = (uint8_t)tx;
                r_c1[0] = (uint8_t)tx;
                int sc0 = tx, sc1 = tx;
                for (int k = 1; k < rd; k++) {
                    osrs_strip64_prune_back(planes64, r_pool + r_off[k], &r_off[k], &r_c0[k], &r_c1[k], sp_next, sp_cur, &sc0, &sc1);
                    uint64_t* tmp = sp_next; sp_next = sp_cur; sp_cur = tmp;
                }
                osrs_strip64_prune_back(planes64, f_pool + f_off[fd], &f_off[fd], &f_c0[fd], &f_c1[fd], sp_next, sp_m, &sc0, &sc1);
                mc0 = sc0;
                mc1 = sc1;
            }
        }
        if (fd > 1) {
            uint64_t* sp_next = sp_m;
            uint64_t* sp_cur = sp_a;
            int sc0 = mc0, sc1 = mc1;
            for (int d = fd - 1; d >= 1; d--) {
                osrs_strip64_prune_back(planes64, f_pool + f_off[d], &f_off[d], &f_c0[d], &f_c1[d], sp_next, sp_cur, &sc0, &sc1);
                uint64_t* tmp = sp_next; sp_next = sp_cur; sp_cur = tmp;
            }
        }
        memset(result, 0, sizeof(*result));
        result->outcome = ROUTE_REACHED_TARGET;
        result->distance = (uint16_t)status;
        int cur_x = sx, cur_y = sy, prev_dir = -1, wp_n = 0;
        for (int d = 0; d < status; d++) {
            int nc0, nc1;
            const uint64_t* nsp;
            if (d + 1 <= fd) { nc0 = f_c0[d + 1]; nc1 = f_c1[d + 1]; nsp = f_pool + f_off[d + 1]; }
            else { int rk = status - 1 - d; nc0 = r_c0[rk]; nc1 = r_c1[rk]; nsp = r_pool + r_off[rk]; }
            uint64_t wm = (cur_x - 1 >= nc0 && cur_x - 1 <= nc1) ? nsp[cur_x - 1 - nc0] : 0;
            uint64_t w0 = (cur_x >= nc0 && cur_x <= nc1) ? nsp[cur_x - nc0] : 0;
            uint64_t wp = (cur_x + 1 >= nc0 && cur_x + 1 <= nc1) ? nsp[cur_x + 1 - nc0] : 0;
            uint32_t lm = (uint32_t)(wm >> (cur_y - 1)) & 7u;
            uint32_t l0 = (uint32_t)(w0 >> (cur_y - 1)) & 7u;
            uint32_t lp = (uint32_t)(wp >> (cur_y - 1)) & 7u;
            uint8_t sp8 = (uint8_t)(
                ((UINT64_C(0x2928212009080100) >> (lm * 8)) & 0xFFu) |
                ((l0 & 1u) << 1) | ((l0 & 4u) << 4) |
                ((UINT64_C(0x9490848014100400) >> (lp * 8)) & 0xFFu));
            const uint64_t* p = planes64 + (cur_x << 3);
            uint8_t step = (uint8_t)(
                ((p[0] >> cur_y) & 1u)        | (((p[1] >> cur_y) & 1u) << 1) |
                (((p[2] >> cur_y) & 1u) << 2) | (((p[3] >> cur_y) & 1u) << 3) |
                (((p[4] >> cur_y) & 1u) << 4) | (((p[5] >> cur_y) & 1u) << 5) |
                (((p[6] >> cur_y) & 1u) << 6) | (((p[7] >> cur_y) & 1u) << 7));
            uint8_t m = step & sp8;
            if (!m) {
                fprintf(stderr, "OSRS strip64 SP-DAG lost its target\n");
                abort();
            }
            int od = __builtin_ctz(osrs_world_step_to_ord[m]);
            if (prev_dir >= 0 && od != prev_dir && wp_n < ENCOUNTER_ROUTE_MAX_WAYPOINTS) {
                result->waypoint_x[wp_n] = origin_x + cur_x;
                result->waypoint_y[wp_n] = origin_y + cur_y;
                wp_n++;
            }
            prev_dir = od;
            int dx = encounter_route_osrs_dx[od], dy = encounter_route_osrs_dy[od];
            if (d == 0) { result->first_dx = dx; result->first_dy = dy; }
            else if (d == 1 && input->movement_mode == ENCOUNTER_ROUTE_MOVEMENT_RUN) { result->run_dx = dx; result->run_dy = dy; }
            cur_x += dx;
            cur_y += dy;
        }
        if (wp_n < ENCOUNTER_ROUTE_MAX_WAYPOINTS) {
            result->waypoint_x[wp_n] = origin_x + cur_x;
            result->waypoint_y[wp_n] = origin_y + cur_y;
            wp_n++;
        }
        result->destination_x = origin_x + cur_x;
        result->destination_y = origin_y + cur_y;
        result->waypoint_count = (uint8_t)wp_n;
        return 1;
    }
strip64_fail:
    for (int x = f_vmin; x <= f_vmax; x++) f_vis[x] = 0;
    for (int x = r_vmin; x <= r_vmax; x++) r_vis[x] = 0;
    return 0;
}

/* Keep every closest tile in x-major order. BFS breaks ties by depth, then by this order. */
static inline int encounter_route_world_nearest(
    const unsigned __int128* cols, int first, int last, unsigned __int128 ymask,
    EncounterRouteLocalBox target, uint16_t* tiles
) {
    int best = INT_MAX, count = 0;
    for (int x = first; x <= last; x++) {
        unsigned __int128 m = cols[x] & ymask;
        if (!m) continue;
        int dx = x < target.min_x ? target.min_x - x : (x > target.max_x ? x - target.max_x : 0);
        int dx2 = dx * dx;
        if (dx2 > best) continue;
        while (m) {
            int y = osrs_route_ctz128(m);
            m &= m - 1;
            int dy = y < target.min_y ? target.min_y - y : (y > target.max_y ? y - target.max_y : 0);
            int d2 = dx2 + dy * dy;
            if (d2 > best) continue;
            if (d2 < best) best = d2, count = 0;
            tiles[count++] = (uint16_t)((x << OSRS_ROUTE_WINDOW_SHIFT) | y);
        }
    }
    return count;
}

/* World windows (input->components set with step_planes): bit-parallel 128-wide BFS + bit-parallel shortest-path DAG
   OSRS tie-breaker, with live component shortcut and nearest-first fallback. Bit-identical to exhaustive OSRS BFS. */
static inline int encounter_route_try_world_field(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch,
    EncounterRouteResult* result
) {
    const OsrsStepGrid* grid = encounter_route_grid(input);
    if (!input->components.of ||
            !input->components.step_planes ||
            input->cost_policy != ENCOUNTER_ROUTE_COST_OSRS ||
            input->blockers.is_blocked ||
            input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE ||
            scratch->pack_shift != OSRS_ROUTE_WINDOW_SHIFT ||
            grid->width != OSRS_ROUTE_WINDOW_MAX ||
            grid->height != OSRS_ROUTE_WINDOW_MAX)
        return 0;
    const uint8_t* legal_step_masks = grid->step_masks[0];
    const unsigned __int128* planes = input->components.step_planes;
    EncounterSourceRouteField* f0 = &scratch->source_fields[0];
    if (f0->valid) {
        memset(f0->visited, 0, 256 * sizeof(uint64_t));
        memset(f0->blocker_known, 0, 256 * sizeof(uint64_t));
        memset(f0->blocker_value, 0, 256 * sizeof(uint64_t));
        f0->valid = 0;
    }
    unsigned __int128* visited = (unsigned __int128*)f0->visited;
    unsigned __int128* target_cols = (unsigned __int128*)f0->blocker_known;
    unsigned __int128* r_vis = (unsigned __int128*)f0->blocker_value;
    int8_t* via = f0->via;
    uint16_t* q0 = f0->queue;
    uint16_t* q1 = f0->depth;
    uint16_t* target_list = scratch->queue;
    int src = ((input->source_x - grid->origin_x) << 7) | (input->source_y - grid->origin_y);
    uint32_t source_comp = encounter_route_component(input, input->source_x, input->source_y);
    int maybe = !source_comp;
    int target_n = 0, single_target = -1, src_is_target = 0;
    int tmin_x = 127, tmax_x = 0;

    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE) {
        int lx = input->target_x - grid->origin_x;
        int ly = input->target_y - grid->origin_y;
        if ((unsigned)lx < 128u && (unsigned)ly < 128u) {
            single_target = (lx << 7) | ly;
            target_n = 1;
            if (single_target == src) src_is_target = 1;
            else if (!maybe) maybe = encounter_route_component(input, input->target_x, input->target_y) == source_comp;
        }
    } else if (input->target_kind == ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY) {
        int tmax_wx = input->target_x + input->target_size - 1;
        int tmax_wy = input->target_y + input->target_size - 1;
        int x_edges[2] = {input->target_x - 1, tmax_wx + 1};
        int y_edges[2] = {input->target_y - 1, tmax_wy + 1};
        for (int edge = 0; edge < 2; edge++) {
            int x = x_edges[edge];
            for (int y = input->target_y; y <= tmax_wy; y++) {
                if (!encounter_route_destination_allowed(input, x, y) || !encounter_route_is_target(input, x, y)) continue;
                int lx = x - grid->origin_x, ly = y - grid->origin_y, p = (lx << 7) | ly;
                if (p == src) src_is_target = 1;
                if (lx < tmin_x) tmin_x = lx;
                if (lx > tmax_x) tmax_x = lx;
                target_cols[lx] |= (unsigned __int128)1 << ly;
                target_list[target_n++] = (uint16_t)p;
                if (!maybe) maybe = encounter_route_component(input, x, y) == source_comp;
            }
            int y = y_edges[edge];
            for (int xs = input->target_x; xs <= tmax_wx; xs++) {
                if (!encounter_route_destination_allowed(input, xs, y) || !encounter_route_is_target(input, xs, y)) continue;
                int lx = xs - grid->origin_x, ly = y - grid->origin_y, p = (lx << 7) | ly;
                if (p == src) src_is_target = 1;
                if (lx < tmin_x) tmin_x = lx;
                if (lx > tmax_x) tmax_x = lx;
                target_cols[lx] |= (unsigned __int128)1 << ly;
                target_list[target_n++] = (uint16_t)p;
                if (!maybe) maybe = encounter_route_component(input, xs, y) == source_comp;
            }
        }
    } else {
        int max_x = input->target_x + encounter_route_target_width(input);
        int max_y = input->target_y + encounter_route_target_length(input);
        for (int x = input->target_x - 1; x <= max_x; x++)
            for (int y = input->target_y - 1; y <= max_y; y++) {
                if (!osrs_step_grid_contains(grid, x, y) || !encounter_route_is_target(input, x, y)) continue;
                int lx = x - grid->origin_x, ly = y - grid->origin_y, p = (lx << 7) | ly;
                if (p == src) src_is_target = 1;
                if (lx < tmin_x) tmin_x = lx;
                if (lx > tmax_x) tmax_x = lx;
                target_cols[lx] |= (unsigned __int128)1 << ly;
                target_list[target_n++] = (uint16_t)p;
                if (!maybe) maybe = encounter_route_component(input, x, y) == source_comp;
            }
    }

    if (src_is_target) {
        if (single_target < 0)
            for (int i = 0; i < target_n; i++) target_cols[target_list[i] >> 7] = 0;
        result->outcome = ROUTE_REACHED_TARGET;
        result->destination_x = input->source_x;
        result->destination_y = input->source_y;
        result->distance = 0;
        return 1;
    }

    if (single_target < 0 && target_n == 1) {
        single_target = target_list[0];
        target_cols[single_target >> 7] = 0;
    }

    enum { HALF_POOL = OSRS_WORLD_BP_POOL_CAP / 2, HALF_LAYERS = OSRS_WORLD_BP_MAX_LAYERS / 2 };
    unsigned __int128* f_pool = scratch->bp_pool;
    unsigned __int128* r_pool = scratch->bp_pool + HALF_POOL;
    uint32_t* f_off = scratch->bp_layer_off;
    uint32_t* r_off = scratch->bp_layer_off + HALF_LAYERS;
    uint8_t* f_c0 = scratch->bp_layer_c0;
    uint8_t* r_c0 = scratch->bp_layer_c0 + HALF_LAYERS;
    uint8_t* f_c1 = scratch->bp_layer_c1;
    uint8_t* r_c1 = scratch->bp_layer_c1 + HALF_LAYERS;

    scratch->field_builds++;
    int exhausted = 0, max_d = 0, fv_min = 128, fv_max = -1;

    if (maybe && target_n > 0) {
        int fd = 0, rd = 0;
        int best_d = encounter_route_world_bp_bidir(
            planes, input->components.cover, input->components.ctx,
            src, single_target, target_cols, tmin_x, tmax_x, visited, r_vis,
            f_pool, f_off, f_c0, f_c1, r_pool, r_off, r_c0, r_c1,
            &fd, &rd, &fv_min, &fv_max, &scratch->field_nodes);
        if (single_target < 0)
            for (int i = 0; i < target_n; i++) target_cols[target_list[i] >> 7] = 0;
        if (best_d == -2) {
            if (input->components.cover) input->components.cover(input->components.ctx, 0, 127);
            return -1;
        }
        if (best_d >= 0) {
            int dest = encounter_route_world_bp_extract(
                legal_step_masks, planes, src, fd, rd, -1, NULL, 0,
                f_pool, f_off, f_c0, f_c1, r_pool, r_off, r_c0, r_c1,
                via, q0, q1);
            result->outcome = ROUTE_REACHED_TARGET;
            encounter_route_world_build_result(input, via, result, dest, (uint16_t)best_d);
            return 1;
        }
        if (best_d == -1) {
            exhausted = 1;
            max_d = fd;
        }
    } else if (single_target < 0) {
        for (int i = 0; i < target_n; i++) target_cols[target_list[i] >> 7] = 0;
    }

    EncounterRouteLocalBox box = encounter_route_fallback_box(input);
    int tx0 = input->target_x - grid->origin_x;
    int ty0 = input->target_y - grid->origin_y;
    int tx1 = tx0 + encounter_route_target_width(input) - 1;
    int ty1 = ty0 + encounter_route_target_length(input) - 1;
    EncounterRouteLocalBox target = {tx0, tx1, ty0, ty1};

    if (!exhausted && source_comp) {
        uint16_t* g0_tiles = scratch->queue;
        int g1 = 0;
        if (input->components.box_mask) {
            unsigned __int128 cmask[128];
            for (int lx = box.min_x; lx <= box.max_x; lx++) cmask[lx] = 0;
            input->components.box_mask(
                input->components.ctx,
                grid->origin_x + box.min_x, grid->origin_y + box.min_y,
                grid->origin_x + box.max_x, grid->origin_y + box.max_y,
                source_comp, grid->origin_x, grid->origin_y, cmask);
            g1 = encounter_route_world_nearest(cmask, box.min_x, box.max_x, ~(unsigned __int128)0, target, g0_tiles);
        } else {
            int best_d2 = INT_MAX;
            for (int lx = box.min_x; lx <= box.max_x; lx++) {
                int dx = lx < tx0 ? tx0 - lx : (lx > tx1 ? lx - tx1 : 0);
                int dx2 = dx * dx;
                if (dx2 > best_d2) continue;
                int x = grid->origin_x + lx;
                for (int ly = box.min_y; ly <= box.max_y; ly++) {
                    int dy = ly < ty0 ? ty0 - ly : (ly > ty1 ? ly - ty1 : 0);
                    int d2 = dx2 + dy * dy;
                    if (d2 > best_d2) continue;
                    if (encounter_route_component(input, x, grid->origin_y + ly) != source_comp) continue;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        g1 = 0;
                        g0_tiles[g1++] = (uint16_t)((lx << 7) | ly);
                    } else {
                        g0_tiles[g1++] = (uint16_t)((lx << 7) | ly);
                    }
                }
            }
        }
        if (!g1) {
            result->outcome = ROUTE_UNREACHABLE;
            return 1;
        }
        int src_in_g0 = 0, fmin_x = 127, fmax_x = 0;
        for (int i = 0; i < g1; i++) {
            int p = g0_tiles[i], lx = p >> 7;
            if (p == src) src_in_g0 = 1;
            if (lx < fmin_x) fmin_x = lx;
            if (lx > fmax_x) fmax_x = lx;
            if (g1 > 1) target_cols[lx] |= (unsigned __int128)1 << (p & 127);
        }
        if (src_in_g0) {
            if (g1 > 1)
                for (int i = 0; i < g1; i++) target_cols[g0_tiles[i] >> 7] = 0;
            result->outcome = ROUTE_REACHED_FALLBACK;
            result->destination_x = input->source_x;
            result->destination_y = input->source_y;
            result->distance = 0;
            return 1;
        }
        int fb_single = g1 == 1 ? (int)g0_tiles[0] : -1;
        int fd = 0, rd = 0;
        int best_d = encounter_route_world_bp_bidir(
            planes, input->components.cover, input->components.ctx,
            src, fb_single, target_cols, fmin_x, fmax_x, visited, r_vis,
            f_pool, f_off, f_c0, f_c1, r_pool, r_off, r_c0, r_c1,
            &fd, &rd, &fv_min, &fv_max, &scratch->field_nodes);
        if (fb_single < 0)
            for (int i = 0; i < g1; i++) target_cols[g0_tiles[i] >> 7] = 0;
        if (best_d == -2) {
            if (input->components.cover) input->components.cover(input->components.ctx, 0, 127);
            return -1;
        }
        if (best_d >= 0) {
            int best_dest = encounter_route_world_bp_extract(
                legal_step_masks, planes, src, fd, rd, -1, g0_tiles, g1,
                f_pool, f_off, f_c0, f_c1, r_pool, r_off, r_c0, r_c1,
                via, q0, q1);
            result->outcome = ROUTE_REACHED_FALLBACK;
            encounter_route_world_build_result(input, via, result, best_dest, (uint16_t)best_d);
            return 1;
        }
        if (best_d == -1) {
            exhausted = 1;
            max_d = fd;
        }
    }

    if (!exhausted) {
        int rc = encounter_route_world_bp_flood(
            planes, input->components.cover, input->components.ctx,
            src, visited,
            f_pool, f_off, f_c0, f_c1,
            &max_d, &fv_min, &fv_max, &scratch->field_nodes);
        if (rc == -2) {
            if (input->components.cover) input->components.cover(input->components.ctx, 0, 127);
            return -1;
        }
    }
    unsigned __int128 ymask =
        (box.max_y == 127 ? ~(unsigned __int128)0 : (((unsigned __int128)1 << (box.max_y + 1)) - 1)) &
        (~(unsigned __int128)0 << box.min_y);
    uint16_t* fb_cands = scratch->queue;
    int fb_n = encounter_route_world_nearest(visited, box.min_x, box.max_x, ymask, target, fb_cands);
    for (int x = fv_min; x <= fv_max; x++) visited[x] = 0;
    if (!fb_n) {
        result->outcome = ROUTE_UNREACHABLE;
        return 1;
    }
    int best_d = 0;
    int best_dest = encounter_route_world_bp_first_layer(
        f_pool, f_off, f_c0, f_c1, max_d, fb_cands, fb_n, &best_d);
    result->outcome = ROUTE_REACHED_FALLBACK;
    if (best_dest == src) {
        result->destination_x = input->source_x;
        result->destination_y = input->source_y;
        result->distance = 0;
        return 1;
    }
    encounter_route_world_bp_extract(
        legal_step_masks, planes, src, best_d, 0, best_dest, NULL, 0,
        f_pool, f_off, f_c0, f_c1, NULL, NULL, NULL, NULL,
        via, q0, q1);
    encounter_route_world_build_result(input, via, result, best_dest, (uint16_t)best_d);
    return 1;
}


#ifdef OSRS_ROUTE_PROBE
static uint64_t osrs_route_probe_calls[ENCOUNTER_ROUTE_TARGET_KIND_COUNT];
static uint64_t osrs_route_probe_direct;
static uint64_t osrs_route_probe_overlap;
static uint64_t osrs_route_probe_try_direct;
static uint64_t osrs_route_probe_source;
static uint64_t osrs_route_probe_reverse;
static uint64_t osrs_route_probe_bfs;
static uint64_t osrs_route_probe_nodes;
static uint64_t osrs_route_probe_cost_calls[6];
static uint64_t osrs_route_probe_cost_bfs[6];
#endif
typedef struct {
    uint16_t* generation;
    uint16_t* depth;
    int8_t* via;
    uint16_t* queue;
    int tile_count;
} EncounterRouteFrontier;

static inline void encounter_route_enqueue_unblocked(
    EncounterRouteFrontier frontier,
    uint16_t generation,
    int current_index,
    uint16_t next_depth,
    uint8_t legal_mask,
    uint8_t step_mask,
    int direction_delta,
    int8_t direction_via,
    int* tail
) {
    if ((legal_mask & step_mask) == 0) return;
    int next_index = current_index + direction_delta;
    if (frontier.generation[next_index] == generation) return;
    if (*tail >= frontier.tile_count) {
        fprintf(stderr, "OSRS route queue overflow: %d\n", *tail);
        abort();
    }
    frontier.generation[next_index] = generation;
    frontier.depth[next_index] = next_depth;
    frontier.via[next_index] = direction_via;
    frontier.queue[(*tail)++] = (uint16_t)next_index;
}
static OSRS_ROUTE_NOINLINE int encounter_route_expand_unblocked_south_first(
    const OsrsStepGrid* grid,
    EncounterRouteScratch* scratch,
    uint16_t generation,
    int target_index,
    const uint8_t* legal_step_masks
) {
    EncounterRouteFrontier frontier = {
        .generation = scratch->generation,
        .depth = scratch->depth,
        .via = scratch->via,
        .queue = scratch->queue,
        .tile_count = grid->tile_count,
    };
    const uint16_t* target_generation = scratch->target_generation;
    int head = 0;
    int tail = 1;
    int height = grid->height;
    while (head < tail) {
        int current_index = frontier.queue[head++];
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_nodes++;
#endif
        if (target_index >= 0
                ? current_index == target_index
                : target_generation[current_index] == generation)
            return current_index;
        uint16_t next_depth = (uint16_t)(frontier.depth[current_index] + 1);
        uint8_t legal_mask = legal_step_masks[current_index];
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 2, -1, VIA_S, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 8, -height, VIA_W, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 64, 1, VIA_N, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 16, height, VIA_E, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 1, -height - 1, VIA_SW, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 32, -height + 1, VIA_NW, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 4, height - 1, VIA_SE, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 128, height + 1, VIA_NE, &tail);
    }
    return -1;
}


static OSRS_ROUTE_NOINLINE int encounter_route_expand_unblocked_osrs(
    const OsrsStepGrid* grid,
    EncounterRouteScratch* scratch,
    uint16_t generation,
    int target_index,
    const uint8_t* legal_step_masks
) {
    EncounterRouteFrontier frontier = {
        .generation = scratch->generation,
        .depth = scratch->depth,
        .via = scratch->via,
        .queue = scratch->queue,
        .tile_count = grid->tile_count,
    };
    const uint16_t* target_generation = scratch->target_generation;
    int head = 0;
    int tail = 1;
    int height = grid->height;
    while (head < tail) {
        int current_index = frontier.queue[head++];
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_nodes++;
#endif
        if (target_index >= 0
                ? current_index == target_index
                : target_generation[current_index] == generation)
            return current_index;
        uint16_t next_depth = (uint16_t)(frontier.depth[current_index] + 1);
        uint8_t legal_mask = legal_step_masks[current_index];
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 8, -height, VIA_W, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 16, height, VIA_E, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 2, -1, VIA_S, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 64, 1, VIA_N, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 1, -height - 1, VIA_SW, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 4, height - 1, VIA_SE, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 32, -height + 1, VIA_NW, &tail);
        encounter_route_enqueue_unblocked(
            frontier, generation, current_index, next_depth,
            legal_mask, 128, height + 1, VIA_NE, &tail);
    }
    return -1;
}


/* The caller's scratch must cover the grid dimensions. */
static inline EncounterRouteResult osrs_route_solve(
    const EncounterRouteInput* input,
    EncounterRouteScratch* scratch
) {
    EncounterRouteResult result;
    memset(&result, 0, sizeof(result));
    result.outcome = ROUTE_INVALID_INPUT;
    if (!encounter_route_input_valid(input)) return result;
    const OsrsStepGrid* grid = encounter_route_grid(input);
    if (grid->width > scratch->dimension ||
            grid->height > scratch->dimension) {
        fprintf(stderr, "OSRS route grid %dx%d exceeds scratch %d\n",
            grid->width, grid->height, scratch->dimension);
        abort();
    }
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_OBJ) {
        EncounterRouteInput tile_input = *input;
        tile_input.target_kind = ENCOUNTER_ROUTE_TARGET_TILE;
        tile_input.target_size = 1;
        return osrs_route_solve(&tile_input, scratch);
    }
#ifdef OSRS_ROUTE_PROBE
    osrs_route_probe_calls[input->target_kind]++;
    osrs_route_probe_cost_calls[input->cost_policy]++;
#endif
    if (input->cost_policy == ENCOUNTER_ROUTE_COST_DIRECT) {
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_direct++;
#endif
        return encounter_route_greedy_direct(input);
    }
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE &&
            !osrs_step_grid_footprint_in_bounds(
                grid,
                input->target_x,
                input->target_y,
                input->actor_size)) {
        int min_x = grid->origin_x;
        int min_y = grid->origin_y;
        int max_x =
            min_x + grid->width - input->actor_size;
        int max_y =
            min_y + grid->height - input->actor_size;
        EncounterRouteInput fallback_input = *input;
        fallback_input.target_x =
            input->target_x < min_x ? min_x :
            input->target_x > max_x ? max_x :
            input->target_x;
        fallback_input.target_y =
            input->target_y < min_y ? min_y :
            input->target_y > max_y ? max_y :
            input->target_y;
        if (encounter_route_destination_allowed(
                &fallback_input,
                fallback_input.target_x,
                fallback_input.target_y)) {
            EncounterRouteResult fallback =
                osrs_route_solve(&fallback_input, scratch);
            if (fallback.outcome == ROUTE_REACHED_TARGET) {
                fallback.outcome = ROUTE_REACHED_FALLBACK;
                return fallback;
            }
        }
    }
    if ((input->target_kind == ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY ||
         input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE) &&
            encounter_entity_footprints_overlap(
                input->source_x, input->source_y, input->actor_size,
                input->target_x, input->target_y, input->target_size)) {
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_overlap++;
#endif
        return grid->los_topology
            ? encounter_route_escape_overlap(input, scratch)
            : osrs_route_escape_overlap(input, scratch);
    }

    if (!input->components.cover &&
            input->cost_policy != ENCOUNTER_ROUTE_COST_SOUTH_FIRST_BFS &&
            !(input->cost_policy == ENCOUNTER_ROUTE_COST_OSRS &&
              input->target_kind == ENCOUNTER_ROUTE_TARGET_ATTACK_RANGE) &&
            encounter_route_try_direct(input, &result)) {
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_try_direct++;
#endif
        return result;
    }
    int wf = encounter_route_try_world_field(input, scratch, &result);
    if (wf > 0)
        return result;
    if (wf == 0 && input->components.cover) {
        fprintf(stderr, "OSRS route: cover set but the world field refused the input, fallbacks read ungathered step masks\n");
        abort();
    }
    if (encounter_route_try_source_field(input, scratch, &result)) {
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_source++;
#endif
        return result;
    }
    if (osrs_route_try_reverse(input, scratch, &result)) {
#ifdef OSRS_ROUTE_PROBE
        osrs_route_probe_reverse++;
#endif
        return result;
    }
#ifdef OSRS_ROUTE_PROBE
    osrs_route_probe_bfs++;
    osrs_route_probe_cost_bfs[input->cost_policy]++;
#endif
    uint16_t generation = encounter_route_next_generation(scratch);
    int target_index = -1;
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE) {
        target_index =
            (input->target_x - grid->origin_x) * grid->height +
            input->target_y - grid->origin_y;
    } else {
        encounter_route_mark_targets(input, scratch, generation);
    }
    int blocked_tile_fallback =
        input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE &&
        input->target_size == 1 &&
        input->cost_policy == ENCOUNTER_ROUTE_COST_SOUTH_FIRST_BFS &&
        input->blockers.is_blocked &&
        encounter_route_dynamic_blocked(
            input, input->target_x, input->target_y);
    uint16_t blocked_tile_fallback_depth = UINT16_MAX;
    int blocked_tile_fallback_index = -1;
    int selected_blocked_tile_fallback = 0;
    int source_local_x = input->source_x - grid->origin_x;
    int source_local_y = input->source_y - grid->origin_y;
    int source_index = source_local_x * grid->height + source_local_y;
    scratch->generation[source_index] = generation;
    scratch->depth[source_index] = 0;
    scratch->via[source_index] = VIA_START;
    scratch->queue[0] = (uint16_t)source_index;
    if (blocked_tile_fallback) {
        scratch->blocker_generation[target_index] = generation;
        scratch->blocker_value[target_index] = 1;
        int source_target_distance =
            encounter_route_abs(input->source_x - input->target_x) +
            encounter_route_abs(input->source_y - input->target_y);
        if (source_target_distance == 1) {
            blocked_tile_fallback_depth = 0;
            blocked_tile_fallback_index = source_index;
            if (encounter_route_dynamic_blocked(
                    input, input->source_x, input->source_y)) {
                result.outcome = ROUTE_UNREACHABLE;
                return result;
            }
        }
    }
    int head = 0;
    int tail = 1;
    int selected_index = -1;
    int osrs_cost = encounter_route_cost_is_osrs(input->cost_policy);
    const int8_t* direction_dx = osrs_cost
        ? encounter_route_osrs_dx
        : encounter_route_south_dx;
    const int8_t* direction_dy = osrs_cost
        ? encounter_route_osrs_dy
        : encounter_route_south_dy;
    const int8_t* direction_via = osrs_cost
        ? encounter_route_osrs_via
        : encounter_route_south_via;
    const uint8_t* direction_step_mask = osrs_cost
        ? encounter_route_osrs_step_mask
        : encounter_route_south_step_mask;
    const uint8_t* legal_step_masks =
        grid->step_masks[input->actor_size - 1];
    if (!input->blockers.is_blocked) {
        selected_index = osrs_cost
            ? encounter_route_expand_unblocked_osrs(
                grid,
                scratch,
                generation,
                target_index,
                legal_step_masks)
            : encounter_route_expand_unblocked_south_first(
                grid,
                scratch,
                generation,
                target_index,
                legal_step_masks);
    } else {
        int pack_shift = scratch->pack_shift;
        int pack_mask = (1 << pack_shift) - 1;
        scratch->queue[0] =
            (uint16_t)((source_local_x << pack_shift) | source_local_y);
        while (head < tail) {
            int current_packed = scratch->queue[head++];
            int current_x = current_packed >> pack_shift;
            int current_y = current_packed & pack_mask;
            int current_index = current_x * grid->height + current_y;
            if (blocked_tile_fallback_index >= 0 &&
                    scratch->depth[current_index] >=
                        blocked_tile_fallback_depth) {
                selected_index = blocked_tile_fallback_index;
                selected_blocked_tile_fallback = 1;
                break;
            }
#ifdef OSRS_ROUTE_PROBE
            osrs_route_probe_nodes++;
#endif
            if (target_index >= 0
                    ? current_index == target_index
                    : scratch->target_generation[current_index] == generation) {
                selected_index = current_index;
                break;
            }
            uint16_t next_depth =
                (uint16_t)(scratch->depth[current_index] + 1);
            uint8_t legal_mask = legal_step_masks[current_index];
            int x = grid->origin_x + current_x;
            int y = grid->origin_y + current_y;
            for (int i = 0; i < 8; i++) {
                if ((legal_mask & direction_step_mask[i]) == 0) continue;
                int next_x = current_x + direction_dx[i];
                int next_y = current_y + direction_dy[i];
                int next_index = next_x * grid->height + next_y;
                if (scratch->generation[next_index] == generation) continue;
                int dx = direction_dx[i];
                int dy = direction_dy[i];
                if (encounter_route_dynamic_blocked_cached_at_index(
                        input,
                        scratch,
                        generation,
                        grid->origin_x + next_x,
                        grid->origin_y + next_y,
                        next_index))
                    continue;
                if (dx != 0 && dy != 0) {
                    int side_index =
                        current_x * grid->height + next_y;
                    if (encounter_route_dynamic_blocked_cached_at_index(
                            input,
                            scratch,
                            generation,
                            x,
                            grid->origin_y + next_y,
                            side_index))
                        continue;
                    side_index = next_x * grid->height + current_y;
                    if (encounter_route_dynamic_blocked_cached_at_index(
                            input,
                            scratch,
                            generation,
                            grid->origin_x + next_x,
                            y,
                            side_index))
                        continue;
                }
                if (tail >= grid->tile_count) {
                    fprintf(stderr, "OSRS route queue overflow: %d\n", tail);
                    abort();
                }
                scratch->generation[next_index] = generation;
                scratch->depth[next_index] = next_depth;
                scratch->via[next_index] = (int8_t)direction_via[i];
                scratch->queue[tail++] =
                    (uint16_t)((next_x << pack_shift) | next_y);
                if (blocked_tile_fallback) {
                    int target_distance =
                        encounter_route_abs(
                            grid->origin_x + next_x -
                            input->target_x) +
                        encounter_route_abs(
                            grid->origin_y + next_y -
                            input->target_y);
                    if (target_distance == 1 &&
                            (next_depth < blocked_tile_fallback_depth ||
                             (next_depth == blocked_tile_fallback_depth &&
                              next_index < blocked_tile_fallback_index))) {
                        blocked_tile_fallback_depth = next_depth;
                        blocked_tile_fallback_index = next_index;
                    }
                }
            }
        }
    }

    if (selected_index >= 0) {
        result.outcome = selected_blocked_tile_fallback
            ? ROUTE_REACHED_FALLBACK
            : ROUTE_REACHED_TARGET;
        encounter_route_build_result_path(
            input,
            scratch,
            &result,
            selected_index / grid->height,
            selected_index % grid->height,
            generation);
        return result;
    }
    int best_distance = INT_MAX;
    uint16_t best_depth = UINT16_MAX;
    EncounterRouteLocalBox box = {0, grid->width - 1, 0, grid->height - 1};
    if (encounter_route_cost_is_osrs(input->cost_policy))
        box = encounter_route_fallback_box(input);
    for (int local_x = box.min_x; local_x <= box.max_x; local_x++) {
        for (int local_y = box.min_y; local_y <= box.max_y; local_y++) {
            int index = local_x * grid->height + local_y;
            if (scratch->generation[index] != generation) continue;
            int x = grid->origin_x + local_x;
            int y = grid->origin_y + local_y;
            int target_distance;
            if (input->cost_policy == ENCOUNTER_ROUTE_COST_SOUTH_FIRST ||
                    input->cost_policy == ENCOUNTER_ROUTE_COST_SOUTH_FIRST_BFS) {
                target_distance =
                    encounter_route_abs(x - input->target_x) +
                    encounter_route_abs(y - input->target_y);
            } else {
                target_distance =
                    encounter_route_target_distance_squared(input, x, y);
            }
            uint16_t depth = scratch->depth[index];
            if (target_distance < best_distance ||
                    (target_distance == best_distance && depth < best_depth)) {
                selected_index = index;
                best_distance = target_distance;
                best_depth = depth;
            }
        }
    }
    if (selected_index < 0 ||
            (selected_index == source_index &&
             encounter_route_dynamic_blocked(
                input, input->source_x, input->source_y))) {
        result.outcome = ROUTE_UNREACHABLE;
        return result;
    }
    result.outcome = ROUTE_REACHED_FALLBACK;
    encounter_route_build_result_path(
        input,
        scratch,
        &result,
        selected_index / grid->height,
        selected_index % grid->height,
        generation);
    return result;
}

/* Encounter route solve on the calling thread's encounter scratch (64x64 grids). */
static inline EncounterRouteResult encounter_route_solve(
    const EncounterRouteInput* input
) {
    return osrs_route_solve(input, encounter_route_scratch_get());
}

#endif
