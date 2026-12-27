/* Loc/obj reach against rsmod ReachStrategy.kt and RectangularBounds.kt, and the route solver on a 128x128 world window. */

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ocean/osrs/tests/osrs_route_window_fixture.h"
#include "ocean/osrs/tests/osrs_test_check.h"

enum { TX = 50, TY = 50 };

static int reach(uint32_t src_flags, int sx, int sy, int shape, int angle) {
    OsrsLocReach loc = {
        .shape = (int8_t)shape, .angle = (uint8_t)angle, .width = 1, .length = 1,
    };
    return osrs_reach_size1(src_flags, sx, sy, TX, TY, &loc);
}

static int reach_side(uint32_t src_flags, int side, int shape, int angle) {
    static const int dx[4] = {-1, 0, 1, 0};
    static const int dy[4] = {0, 1, 0, -1};
    return reach(src_flags, TX + dx[side], TY + dy[side], shape, angle);
}

enum { W = 0, N = 1, E = 2, S = 3 };

static void test_straight_wall_door(void) {
    printf("test_straight_wall_door\n");
    CHECK("standing on the door tile reaches it", reach(0, TX, TY, 0, 0));
    CHECK("angle 0 door opens from the west", reach_side(0, W, 0, 0));
    CHECK("angle 0 door is closed from the east", !reach_side(0, E, 0, 0));
    CHECK("angle 0 door reaches from north on a clear tile", reach_side(0, N, 0, 0));
    CHECK("angle 0 door north side refuses a south wall on the source",
        !reach_side(COLLISION_WALL_SOUTH, N, 0, 0));
    CHECK("angle 0 door south side refuses a blocked source",
        !reach_side(COLLISION_BLOCKED, S, 0, 0));
    CHECK("angle 0 door south side refuses a loc on the source",
        !reach_side(OSRS_REACH_FLAG_LOC, S, 0, 0));
    CHECK("angle 1 door opens from the north", reach_side(0, N, 0, 1));
    CHECK("angle 1 door is closed from the south", !reach_side(0, S, 0, 1));
    CHECK("angle 1 door west side refuses an east wall on the source",
        !reach_side(COLLISION_WALL_EAST, W, 0, 1));
    CHECK("angle 2 door opens from the east", reach_side(0, E, 0, 2));
    CHECK("angle 2 door is closed from the west", !reach_side(0, W, 0, 2));
    CHECK("angle 3 door opens from the south", reach_side(0, S, 0, 3));
    CHECK("angle 3 door is closed from the north", !reach_side(0, N, 0, 3));
    CHECK("door does not reach diagonally", !reach(0, TX + 1, TY + 1, 0, 0));
    CHECK("door does not reach from two tiles away", !reach(0, TX - 2, TY, 0, 0));
}

static void test_wall_corner_and_diagonal(void) {
    printf("test_wall_corner_and_diagonal\n");
    CHECK("angle 0 corner is open from the west", reach_side(COLLISION_BLOCKED, W, 2, 0));
    CHECK("angle 0 corner is open from the north", reach_side(COLLISION_BLOCKED, N, 2, 0));
    CHECK("angle 0 corner east side needs a passable source",
        reach_side(0, E, 2, 0) && !reach_side(COLLISION_WALL_WEST, E, 2, 0));
    CHECK("angle 2 corner is open from the east and south",
        reach_side(COLLISION_BLOCKED, E, 2, 2) && reach_side(COLLISION_BLOCKED, S, 2, 2));
    CHECK("angle 2 corner west side needs a passable source",
        reach_side(0, W, 2, 2) && !reach_side(COLLISION_WALL_EAST, W, 2, 2));
    CHECK("shape 1 wall diagonal corner never reaches from a side", !reach_side(0, W, 1, 0));
    CHECK("shape 3 wall square corner never reaches from a side", !reach_side(0, N, 3, 2));
    for (int angle = 0; angle < 4; angle++) {
        CHECK("diagonal wall reaches from every clear side",
            reach_side(0, W, 9, angle) && reach_side(0, N, 9, angle) &&
            reach_side(0, E, 9, angle) && reach_side(0, S, 9, angle));
    }
    CHECK("diagonal wall west side refuses only a facing wall",
        !reach_side(COLLISION_WALL_EAST, W, 9, 0) && reach_side(COLLISION_BLOCKED, W, 9, 0));
}

static void test_wall_decor(void) {
    printf("test_wall_decor\n");
    CHECK("angle 0 diagonal decor reaches from east and south",
        reach_side(0, E, 6, 0) && reach_side(0, S, 6, 0));
    CHECK("angle 0 diagonal decor is closed from west and north",
        !reach_side(0, W, 6, 0) && !reach_side(0, N, 6, 0));
    CHECK("shape 7 is shape 6 turned by two",
        reach_side(0, E, 7, 2) && reach_side(0, S, 7, 2) &&
        !reach_side(0, W, 7, 2) && !reach_side(0, N, 7, 2));
    CHECK("angle 2 diagonal decor reaches from west and north",
        reach_side(0, W, 6, 2) && reach_side(0, N, 6, 2));
    CHECK("diagonal decor refuses a facing wall on the source",
        !reach_side(COLLISION_WALL_WEST, E, 6, 0) && reach_side(COLLISION_BLOCKED, E, 6, 0));
    CHECK("shape 8 decor reaches from every clear side",
        reach_side(0, W, 8, 0) && reach_side(0, N, 8, 1) &&
        reach_side(0, E, 8, 2) && reach_side(0, S, 8, 3));
    CHECK("straight decor only reaches its own tile",
        !reach_side(0, W, 4, 0) && !reach_side(0, E, 5, 0) && reach(0, TX, TY, 4, 0));
    CHECK("ground decor shapes 12..21 only reach their tile",
        !reach_side(0, W, 12, 0) && !reach_side(0, S, 21, 0) && reach(0, TX, TY, 15, 0));
}

static int centrepiece(uint32_t src_flags, int sx, int sy, int angle, int block_access) {
    OsrsLocReach loc = {
        .shape = 10, .angle = (uint8_t)angle, .width = 2, .length = 3,
        .block_access = (uint8_t)block_access,
    };
    return osrs_reach_size1(src_flags, sx, sy, TX, TY, &loc);
}

static void test_centrepiece(void) {
    printf("test_centrepiece\n");
    CHECK("2x3 angle 0 reaches along its west edge",
        centrepiece(0, TX - 1, TY, 0, 0) && centrepiece(0, TX - 1, TY + 2, 0, 0));
    CHECK("2x3 angle 0 reaches along its north edge",
        centrepiece(0, TX, TY + 3, 0, 0) && centrepiece(0, TX + 1, TY + 3, 0, 0));
    CHECK("2x3 angle 0 is not reached past its west edge", !centrepiece(0, TX - 1, TY + 3, 0, 0));
    CHECK("2x3 angle 0 is not reached diagonally", !centrepiece(0, TX + 2, TY - 1, 0, 0));
    CHECK("standing inside reaches a centrepiece", centrepiece(0, TX + 1, TY + 1, 0, 0));
    CHECK("angle 1 rotates the footprint to 3x2",
        centrepiece(0, TX + 2, TY + 2, 1, 0) && centrepiece(0, TX + 3, TY + 1, 1, 0) &&
        !centrepiece(0, TX + 1, TY + 3, 1, 0));
    CHECK("source wall facing the loc blocks the west approach",
        !centrepiece(COLLISION_WALL_EAST, TX - 1, TY + 1, 0, 0));
    CHECK("forceapproach north blocks only the north side at angle 0",
        !centrepiece(0, TX, TY + 3, 0, OSRS_BLOCK_ACCESS_NORTH) &&
        centrepiece(0, TX + 2, TY, 0, OSRS_BLOCK_ACCESS_NORTH));
    CHECK("forceapproach north at angle 1 blocks the east side",
        !centrepiece(0, TX + 3, TY, 1, OSRS_BLOCK_ACCESS_NORTH) &&
        centrepiece(0, TX, TY + 2, 1, OSRS_BLOCK_ACCESS_NORTH));
    CHECK("forceapproach west at angle 3 rotates to south",
        !centrepiece(0, TX, TY - 1, 3, OSRS_BLOCK_ACCESS_WEST) &&
        centrepiece(0, TX - 1, TY, 3, OSRS_BLOCK_ACCESS_WEST));
}

static void test_entity_and_obj(void) {
    printf("test_entity_and_obj\n");
    OsrsLocReach entity = {.shape = OSRS_REACH_SHAPE_ENTITY, .width = 2, .length = 2};
    CHECK("entity reach excludes the entity footprint",
        !osrs_reach_size1(0, TX, TY, TX, TY, &entity));
    CHECK("entity reach is cardinal adjacency",
        osrs_reach_size1(0, TX + 2, TY + 1, TX, TY, &entity) &&
        !osrs_reach_size1(0, TX + 2, TY + 2, TX, TY, &entity));
    CHECK("obj is reached standing on it", osrs_reach_obj(COLLISION_BLOCKED, TX, TY, TX, TY));
    CHECK("obj is reached from a cardinal neighbour", osrs_reach_obj(0, TX, TY - 1, TX, TY));
    CHECK("obj is not reached diagonally", !osrs_reach_obj(0, TX + 1, TY + 1, TX, TY));
    CHECK("obj is not reached through a wall",
        !osrs_reach_obj(COLLISION_WALL_NORTH, TX, TY - 1, TX, TY));
    CHECK("tile shape only reaches the tile itself",
        reach(0, TX, TY, OSRS_REACH_SHAPE_TILE, 0) &&
        !reach(0, TX - 1, TY, OSRS_REACH_SHAPE_TILE, 0));
}

static int route_path_legal(
    const RouteWindowFixture* window,
    const EncounterRouteInput* input,
    const EncounterRouteResult* result
) {
    int x = input->source_x;
    int y = input->source_y;
    int steps = 0;
    for (int i = 0; i < result->waypoint_count; i++) {
        while (x != result->waypoint_x[i] || y != result->waypoint_y[i]) {
            int dx = (result->waypoint_x[i] > x) - (result->waypoint_x[i] < x);
            int dy = (result->waypoint_y[i] > y) - (result->waypoint_y[i] < y);
            if (!osrs_step_grid_step_allowed(&window->grid, x, y, 1, dx, dy)) return 0;
            x += dx;
            y += dy;
            steps++;
        }
    }
    return x == result->destination_x && y == result->destination_y &&
        steps == result->distance;
}

static int route_true_distance(
    const RouteWindowFixture* window,
    int sx,
    int sy,
    int tx,
    int ty
) {
    static int16_t depth[ROUTE_WINDOW_TILES];
    static uint16_t queue[ROUTE_WINDOW_TILES];
    const OsrsStepGrid* grid = &window->grid;
    for (int i = 0; i < ROUTE_WINDOW_TILES; i++) depth[i] = -1;
    int head = 0, tail = 0;
    int start = osrs_step_grid_index(grid, sx, sy);
    depth[start] = 0;
    queue[tail++] = (uint16_t)start;
    while (head < tail) {
        int index = queue[head++];
        int x = grid->origin_x + index / grid->height;
        int y = grid->origin_y + index % grid->height;
        if (x == tx && y == ty) return depth[index];
        for (int dx = -1; dx <= 1; dx++) {
            for (int dy = -1; dy <= 1; dy++) {
                if ((dx | dy) == 0 || !osrs_step_grid_step_allowed(grid, x, y, 1, dx, dy))
                    continue;
                int next = osrs_step_grid_index(grid, x + dx, y + dy);
                if (depth[next] >= 0) continue;
                depth[next] = (int16_t)(depth[index] + 1);
                queue[tail++] = (uint16_t)next;
            }
        }
    }
    return -1;
}

enum { OX = 3136, OY = 3200 };

static void test_window_routes(EncounterRouteScratch* scratch) {
    printf("test_window_routes\n");
    RouteWindowFixture* window = route_window_create(OX, OY, 1);
    for (int y = OY; y < OY + 120; y++) route_window_block(window, OX + 70, y);
    for (int x = OX + 20; x < OX + 110; x++) route_window_block(window, x, OY + 60);
    route_window_finalize(window);

    EncounterRouteInput input = route_window_input(window, OX + 10, OY + 10, OX + 120, OY + 100);
    EncounterRouteResult result = osrs_route_solve(&input, scratch);
    CHECK("long window route reaches past local coordinate 64",
        result.outcome == ROUTE_REACHED_TARGET &&
        result.destination_x == OX + 120 && result.destination_y == OY + 100);
    CHECK("long window route is the shortest path",
        result.distance == route_true_distance(window, OX + 10, OY + 10, OX + 120, OY + 100));
    CHECK("long window route waypoints walk legal steps", route_path_legal(window, &input, &result));
    CHECK("long window route detours around the wall", result.distance > 110);

    EncounterRouteInput obj = route_window_input(window, OX + 10, OY + 10, OX + 70, OY + 20);
    obj.target_kind = ENCOUNTER_ROUTE_TARGET_OBJ;
    EncounterRouteResult obj_result = osrs_route_solve(&obj, scratch);
    CHECK("obj on a blocked tile routes to the nearest approach tile",
        obj_result.outcome == ROUTE_REACHED_FALLBACK &&
        obj_result.destination_x == OX + 69 && obj_result.destination_y == OY + 20);
    CHECK("obj approach tile reaches the obj",
        osrs_reach_obj(window->flags[osrs_step_grid_index(&window->grid, OX + 69, OY + 20)],
            OX + 69, OY + 20, OX + 70, OY + 20));

    RouteWindowFixture* enclosed = route_window_create(OX, OY, 2);
    for (int i = -2; i <= 2; i++) {
        route_window_block(enclosed, OX + 100 + i, OY + 98);
        route_window_block(enclosed, OX + 100 + i, OY + 102);
        route_window_block(enclosed, OX + 98, OY + 100 + i);
        route_window_block(enclosed, OX + 102, OY + 100 + i);
    }
    route_window_finalize(enclosed);
    EncounterRouteInput sealed = route_window_input(enclosed, OX + 10, OY + 10, OX + 100, OY + 100);
    EncounterRouteResult sealed_result = osrs_route_solve(&sealed, scratch);
    CHECK("sealed target falls back to the nearest tile outside its box",
        sealed_result.outcome == ROUTE_REACHED_FALLBACK &&
        sealed_result.destination_x == OX + 97 && sealed_result.destination_y == OY + 100);
    CHECK("sealed fallback path is legal", route_path_legal(enclosed, &sealed, &sealed_result));
    free(enclosed);
    free(window);
}

static void test_window_loc_route(EncounterRouteScratch* scratch) {
    printf("test_window_loc_route\n");
    RouteWindowFixture* window = route_window_create(OX, OY, 3);
    for (int y = OY + 30; y < OY + 50; y++) route_window_wall_west(window, OX + 80, y);
    route_window_finalize(window);

    OsrsLocReach door = {.shape = 0, .angle = 0, .width = 1, .length = 1};
    EncounterRouteInput input = route_window_input(window, OX + 100, OY + 40, OX + 80, OY + 40);
    input.target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH;
    input.loc = door;
    EncounterRouteResult from_east = osrs_route_solve(&input, scratch);
    CHECK("equal-length approaches prefer staying straight over turning at the last step",
        from_east.destination_y == OY + 40 && from_east.waypoint_count == 1 &&
        from_east.run_dx == -1 && from_east.run_dy == 0);
    CHECK("west-edge door is reached from the east side of its wall",
        from_east.outcome == ROUTE_REACHED_TARGET &&
        from_east.destination_x == OX + 80 &&
        from_east.destination_y >= OY + 39 && from_east.destination_y <= OY + 41 &&
        from_east.distance == 20 &&
        osrs_reach_size1(
            window->flags[osrs_step_grid_index(
                &window->grid, from_east.destination_x, from_east.destination_y)],
            from_east.destination_x, from_east.destination_y,
            OX + 80, OY + 40, &door));

    input.source_x = OX + 60;
    EncounterRouteResult from_west = osrs_route_solve(&input, scratch);
    CHECK("west-edge door is reached from the west at the wall",
        from_west.outcome == ROUTE_REACHED_TARGET &&
        from_west.destination_x == OX + 79 && from_west.destination_y == OY + 40 &&
        from_west.distance == 19);
    CHECK("loc route waypoints walk legal steps", route_path_legal(window, &input, &from_west));

    EncounterRouteInput npc = route_window_input(window, OX + 40, OY + 40, OX + 43, OY + 43);
    npc.target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY;
    EncounterRouteResult approach = osrs_route_solve(&npc, scratch);
    CHECK("south and west approaches tie: east then north-east reaches the south side",
        approach.outcome == ROUTE_REACHED_TARGET && approach.distance == 3 &&
        approach.first_dx == 1 && approach.first_dy == 0 && approach.run_dx == 1 && approach.run_dy == 1 &&
        approach.waypoint_count == 2 && approach.waypoint_x[0] == OX + 41 && approach.waypoint_y[0] == OY + 40 &&
        approach.destination_x == OX + 43 && approach.destination_y == OY + 42 && route_path_legal(window, &npc, &approach));

    RouteWindowFixture* rock = route_window_create(OX, OY, 4);
    route_window_block(rock, OX + 64, OY + 64);
    route_window_block(rock, OX + 65, OY + 64);
    route_window_finalize(rock);
    EncounterRouteInput mine = route_window_input(rock, OX + 64, OY + 80, OX + 64, OY + 64);
    mine.target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH;
    mine.loc = (OsrsLocReach){
        .shape = 10, .angle = 1, .width = 1, .length = 2,
        .block_access = OSRS_BLOCK_ACCESS_WEST,
    };
    EncounterRouteResult mined = osrs_route_solve(&mine, scratch);
    CHECK("rotated 2x1 rock with forceapproach skips its blocked north side",
        mined.outcome == ROUTE_REACHED_TARGET &&
        osrs_reach_size1(0, mined.destination_x, mined.destination_y,
            OX + 64, OY + 64, &mine.loc) &&
        mined.destination_y == OY + 64 && mined.distance == 16);
    free(rock);
    free(window);
}

static void test_window_source_cache_revision(EncounterRouteScratch* scratch) {
    printf("test_window_source_cache_revision\n");
    RouteWindowFixture* window = route_window_create(OX, OY, 10);
    for (int y = OY + 85; y <= OY + 95; y++) route_window_block(window, OX + 95, y);
    route_window_finalize(window);
    EncounterRouteInput input = route_window_input(window, OX + 90, OY + 90, OX + 100, OY + 90);
    input.target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY;
    EncounterRouteResult short_wall = osrs_route_solve(&input, scratch);
    CHECK("melee route detours around the short wall",
        short_wall.outcome == ROUTE_REACHED_TARGET && short_wall.distance > 9 &&
        route_path_legal(window, &input, &short_wall));

    for (int y = OY + 70; y <= OY + 110; y++) route_window_block(window, OX + 95, y);
    window->grid.revision = 11;
    route_window_finalize(window);
    EncounterRouteResult walled = osrs_route_solve(&input, scratch);
    CHECK("a new window revision rebuilds the source field around the longer wall",
        walled.outcome == ROUTE_REACHED_TARGET &&
        walled.distance > short_wall.distance &&
        route_path_legal(window, &input, &walled));
    EncounterRouteResult again = osrs_route_solve(&input, scratch);
    CHECK("a repeated query on the same revision returns the same route",
        again.distance == walled.distance &&
        again.destination_x == walled.destination_x &&
        again.destination_y == walled.destination_y);
    free(window);
}

static int unclipped_window_aborts(int lx, int ly, uint8_t mask) {
    RouteWindowFixture* window = route_window_create(OX, OY, 20);
    route_window_finalize(window);
    window->step1[lx * window->grid.height + ly] = mask;
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        osrs_step_grid_require_clipped(&window->grid);
        _exit(0);
    }
    int status = 0;
    int reaped = waitpid(pid, &status, 0) == pid;
    free(window);
    return reaped && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void test_window_edge_contract(void) {
    printf("test_window_edge_contract\n");
    CHECK("a west step off the west edge aborts", unclipped_window_aborts(0, 64, 1u << 3));
    CHECK("a north-east step off the north-east corner aborts",
        unclipped_window_aborts(OSRS_ROUTE_WINDOW_MAX - 1, OSRS_ROUTE_WINDOW_MAX - 1, 1u << 7));
    CHECK("an inward step on the west edge passes", !unclipped_window_aborts(0, 64, 1u << 4));
}

int main(void) {
    test_straight_wall_door();
    test_wall_corner_and_diagonal();
    test_wall_decor();
    test_centrepiece();
    test_entity_and_obj();
    test_window_edge_contract();
    EncounterRouteScratch* scratch = osrs_world_route_scratch_create();
    test_window_routes(scratch);
    test_window_loc_route(scratch);
    test_window_source_cache_revision(scratch);
    free(scratch);
    return osrs_test_summary();
}
