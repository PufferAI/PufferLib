#ifndef OSRS_ROUTE_WINDOW_FIXTURE_H
#define OSRS_ROUTE_WINDOW_FIXTURE_H

#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/osrs_pathfinding.h"

#define ROUTE_WINDOW_TILES (OSRS_ROUTE_WINDOW_MAX * OSRS_ROUTE_WINDOW_MAX)

typedef struct {
    OsrsStepGrid grid;
    uint32_t flags[ROUTE_WINDOW_TILES];
    uint8_t blocked[ROUTE_WINDOW_TILES];
    uint8_t step1[ROUTE_WINDOW_TILES];
} RouteWindowFixture;

static RouteWindowFixture* route_window_create(
    int origin_x,
    int origin_y,
    uint64_t revision
) {
    RouteWindowFixture* window =
        (RouteWindowFixture*)calloc(1, sizeof(RouteWindowFixture));
    if (!window) abort();
    window->grid = (OsrsStepGrid){
        .origin_x = origin_x,
        .origin_y = origin_y,
        .width = OSRS_ROUTE_WINDOW_MAX,
        .height = OSRS_ROUTE_WINDOW_MAX,
        .tile_count = ROUTE_WINDOW_TILES,
        .max_footprint_size = 1,
        .revision = revision,
        .flags = window->flags,
        .footprint_blocked = {window->blocked},
        .step_masks = {window->step1},
    };
    return window;
}

static uint32_t* route_window_flags_at(RouteWindowFixture* window, int x, int y) {
    return &window->flags[osrs_step_grid_index(&window->grid, x, y)];
}

static uint32_t route_window_flags_or_blocked(
    const RouteWindowFixture* window,
    int x,
    int y
) {
    if (!osrs_step_grid_contains(&window->grid, x, y)) return COLLISION_BLOCKED;
    return window->flags[osrs_step_grid_index(&window->grid, x, y)];
}

static void route_window_block(RouteWindowFixture* window, int x, int y) {
    *route_window_flags_at(window, x, y) |= COLLISION_BLOCKED;
}

/* Wall on the west edge of (x, y): WALL_WEST on (x, y), WALL_EAST on (x - 1, y). */
static void route_window_wall_west(RouteWindowFixture* window, int x, int y) {
    *route_window_flags_at(window, x, y) |= COLLISION_WALL_WEST;
    *route_window_flags_at(window, x - 1, y) |= COLLISION_WALL_EAST;
}

/* Wall on the south edge of (x, y): WALL_SOUTH on (x, y), WALL_NORTH on (x, y - 1). */
static void route_window_wall_south(RouteWindowFixture* window, int x, int y) {
    *route_window_flags_at(window, x, y) |= COLLISION_WALL_SOUTH;
    *route_window_flags_at(window, x, y - 1) |= COLLISION_WALL_NORTH;
}

/* Size-1 step masks with the encounter_arena_topology_build_step_allowed rules, applied after edits. */
static void route_window_finalize(RouteWindowFixture* window) {
    const OsrsStepGrid* grid = &window->grid;
    for (int index = 0; index < ROUTE_WINDOW_TILES; index++)
        window->blocked[index] =
            (uint8_t)((window->flags[index] & COLLISION_BLOCKED) != 0);
    for (int lx = 0; lx < grid->width; lx++) {
        for (int ly = 0; ly < grid->height; ly++) {
            int x = grid->origin_x + lx;
            int y = grid->origin_y + ly;
            int index = lx * grid->height + ly;
            uint8_t mask = 0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    if (window->blocked[index] ||
                            (route_window_flags_or_blocked(window, x + dx, y + dy) &
                                COLLISION_BLOCKED))
                        continue;
                    int ok = 1;
                    if (dx != 0)
                        ok &= collision_flags_traversable_step(
                            route_window_flags_or_blocked(window, x + dx, y),
                            0, route_window_flags_or_blocked(window, x, y), dx, 0);
                    if (dy != 0)
                        ok &= collision_flags_traversable_step(
                            route_window_flags_or_blocked(window, x, y + dy),
                            0, 0, 0, dy);
                    if (dx != 0 && dy != 0)
                        ok &= collision_flags_traversable_step(
                            route_window_flags_or_blocked(window, x + dx, y + dy),
                            route_window_flags_or_blocked(window, x + dx, y),
                            route_window_flags_or_blocked(window, x, y + dy),
                            dx, dy);
                    if (!ok) continue;
                    int bit = (dy + 1) * 3 + (dx + 1);
                    if (bit > 4) bit--;
                    mask |= (uint8_t)(1u << bit);
                }
            }
            window->step1[index] = mask;
        }
    }
    osrs_step_grid_require_clipped(grid);
}

static EncounterRouteInput route_window_input(
    const RouteWindowFixture* window,
    int source_x,
    int source_y,
    int target_x,
    int target_y
) {
    return (EncounterRouteInput){
        .grid = &window->grid,
        .source_x = source_x,
        .source_y = source_y,
        .actor_size = 1,
        .target_x = target_x,
        .target_y = target_y,
        .target_size = 1,
        .target_kind = ENCOUNTER_ROUTE_TARGET_TILE,
        .movement_mode = ENCOUNTER_ROUTE_MOVEMENT_RUN,
        .cost_policy = ENCOUNTER_ROUTE_COST_OSRS,
        .result_detail = ENCOUNTER_ROUTE_RESULT_FULL,
    };
}

#endif
