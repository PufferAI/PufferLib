/* Shared world.bin lookups and skill-only hooks for tests and benches.
   WSK_FIXTURE_CONTENT uses the trainer's dispatch for interactions shared with other modules. */
#ifndef OSRS_WORLD_SKILL_FIXTURE_H
#define OSRS_WORLD_SKILL_FIXTURE_H

#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/world/world_skill_other.h"

#ifdef WSK_FIXTURE_CONTENT
#include "ocean/osrs/world/world_content.h"

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    return world_content_bind(w, t, trigger);
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    world_content_run(w, agent, script, t, arg);
}
#else
#ifdef WSK_FIXTURE_TIMING
static double fx_skill_ns;
static double fx_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#define FX_TIME_BEGIN double fx_t0_ = fx_now_ns()
#define FX_TIME_END fx_skill_ns += fx_now_ns() - fx_t0_
#else
#define FX_TIME_BEGIN (void)0
#define FX_TIME_END (void)0
#endif

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    FX_TIME_BEGIN;
    uint16_t s = world_skill_target_script(w, t, trigger);
    if (!s) s = world_skill_other_target_script(w, t, trigger);
    FX_TIME_END;
    return s;
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    FX_TIME_BEGIN;
    if (world_skill_owns(script)) world_skill_script(w, agent, script, t, arg);
    else if (world_skill_other_owns(script)) world_skill_other_script(w, agent, script, t, arg);
    else world_abort("skill fixture: unhandled content script");
    FX_TIME_END;
}
#endif

static uint16_t fx_obj(const char* gameval) {
    for (uint32_t i = 0; i < OSRS_OBJ_COUNT; i++)
        if (OSRS_OBJ_FORM[i] != OSRS_OBJ_FORM_ABSENT && !strcmp(osrs_obj_gameval_name((uint16_t)i), gameval)) return (uint16_t)i;
    fprintf(stderr, "fixture: no obj %s\n", gameval);
    abort();
}

static uint16_t fx_normal_obj(const char* gameval) {
    uint16_t obj = fx_obj(gameval);
    if (osrs_obj_form(obj) != OSRS_OBJ_FORM_NORMAL) world_abort("fixture: expected an unnoted object");
    return obj;
}

/** First row of kind whose first output is obj (and whose first input is in, unless OSRS_OBJ_NONE). */
static int fx_row(SkillRowKind kind, uint16_t out, uint16_t in) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != kind || !row->out_count || SKILL_IO[row->io_first + row->in_count].obj != out) continue;
        if (in != OSRS_OBJ_NONE && (!row->in_count || SKILL_IO[row->io_first].obj != in)) continue;
        return r;
    }
    fprintf(stderr, "fixture: no row of kind %d making %u\n", kind, out);
    abort();
}

static WorldLoc fx_static_loc(const OsrsWorldStatic* s, uint32_t src) {
    const OsrsWorldLoc* l = &s->locs[src];
    return (WorldLoc){src, world_zone_tile_packed(s, world_static_loc_zone(s, src), l->tile), l->def, l->shape_angle};
}

static int fx_cheb(uint32_t tile, uint32_t x, uint32_t y) {
    int dx = (int)osrs_world_tile_x(tile) - (int)x, dy = (int)osrs_world_tile_y(tile) - (int)y;
    dx = dx < 0 ? -dx : dx, dy = dy < 0 ? -dy : dy;
    return dx > dy ? dx : dy;
}

static int fx_open(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return world_step_mask(w, x, y, plane) != 0 && !(world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED) && !world_occupied(w, x, y, plane);
}

static WorldTarget fx_loc_target(WorldLoc l, uint8_t op) {
    return (WorldTarget){.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l.shape_angle, .ap_range = WORLD_DEFAULT_AP_RANGE};
}

/** Places agent on an open tile from which it reaches loc l (skip k such tiles first). Returns 1 if found. */
static int fx_stand_by_loc(World* w, uint32_t agent, WorldLoc l, int skip) {
    const OsrsWorldLocDef* d = &w->s->loc_defs[l.def];
    int lx = (int)osrs_world_tile_x(l.tile), ly = (int)osrs_world_tile_y(l.tile), plane = (int)osrs_world_tile_plane(l.tile);
    int sw = (l.shape_angle & 1) ? d->size_y : d->size_x, sh = (l.shape_angle & 1) ? d->size_x : d->size_y;
    WorldTarget t = fx_loc_target(l, 1);
    for (int dx = -1; dx <= sw; dx++)
        for (int dy = -1; dy <= sh; dy++) {
            int x = lx + dx, y = ly + dy;
            if (dx >= 0 && dx < sw && dy >= 0 && dy < sh) continue;
            if (!fx_open(w, (uint32_t)x, (uint32_t)y, (uint32_t)plane)) continue;
            world_agent_place(w, agent, (uint32_t)x, (uint32_t)y, (uint32_t)plane);
            if (world_target_op_reach(w, &w->agents[agent], &t) && skip-- == 0) return 1;
        }
    return 0;
}

/** Nearest static placement of row r (plane 0) to (x, y) that some open tile reaches. */
static WorldLoc fx_nearest_node(World* w, uint32_t agent, int r, uint32_t x, uint32_t y) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        if (SKILL_NODES[i].row != r) continue;
        WorldLoc l = fx_static_loc(w->s, SKILL_NODES[i].placement);
        if (osrs_world_tile_plane(l.tile) || w->skill->ix->def_gather[l.def] != r) continue;
        int d = fx_cheb(l.tile, x, y);
        if (d >= best_d || !fx_stand_by_loc(w, agent, l, 0)) continue;
        best = l, best_d = d;
    }
    if (best.src == WORLD_NONE32) {
        fprintf(stderr, "fixture: no reachable node of row %d\n", r);
        abort();
    }
    fx_stand_by_loc(w, agent, best, 0);
    return best;
}

/** Nearest live loc (plane 0) within radius whose facility mask has a bit of want and none of avoid. */
static WorldLoc fx_nearest_facility(World* w, uint32_t agent, uint16_t want, uint16_t avoid, uint32_t x, uint32_t y, int radius) {
    WorldLoc best = {.src = WORLD_NONE32}, locs[512];
    int best_d = 1 << 30;
    for (int zx = -radius / 8; zx <= radius / 8; zx++)
        for (int zy = -radius / 8; zy <= radius / 8; zy++) {
            uint32_t zone = osrs_world_zone(w->s, x + (uint32_t)(zx * 8), y + (uint32_t)(zy * 8), 0);
            if (zone >> 8 == OSRS_WORLD_VOID_SLOT) continue;
            int n = world_zone_locs(w, zone, locs, 512);
            for (int i = 0; i < n; i++) {
                uint16_t f = w->skill->ix->def_facility[locs[i].def];
                int d = fx_cheb(locs[i].tile, x, y);
                if (!(f & want) || (f & avoid) || d >= best_d || !fx_stand_by_loc(w, agent, locs[i], 0)) continue;
                best = locs[i], best_d = d;
            }
        }
    if (best.src == WORLD_NONE32) {
        fprintf(stderr, "fixture: no facility 0x%x near %u,%u\n", want, x, y);
        abort();
    }
    fx_stand_by_loc(w, agent, best, 0);
    return best;
}

/** Nearest spawn (plane 0) of a fishing spot whose cascade starts at row r. */
static uint32_t fx_nearest_spot(const OsrsWorldStatic* s, int r, uint32_t x, uint32_t y) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < SKILL_SPOT_COUNT; i++) {
        if (SKILL_SPOTS[i].row != r) continue;
        uint32_t tile = s->npc_spawns[SKILL_SPOTS[i].placement].tile;
        if (osrs_world_tile_plane(tile) || fx_cheb(tile, x, y) >= best_d) continue;
        best = SKILL_SPOTS[i].placement, best_d = fx_cheb(tile, x, y);
    }
    return best;
}

/** Places agent cardinally next to npc spawn index n where the spot stands now. */
static int fx_stand_by_npc(World* w, uint32_t agent, uint32_t n) {
    static const int dirs[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    const WorldNpc* npc = &w->npcs[n];
    for (int k = 0; k < 4; k++) {
        uint32_t x = (uint32_t)(npc->x + dirs[k][0]), y = (uint32_t)(npc->y + dirs[k][1]);
        if (!fx_open(w, x, y, npc->plane)) continue;
        world_agent_place(w, agent, x, y, npc->plane);
        WorldTarget t = {.handle = n, .type = (uint16_t)world_npc_spawn(w, n)->npc, .kind = WORLD_TARGET_NPC, .op = 1, .ap_range = WORLD_DEFAULT_AP_RANGE};
        if (world_target_op_reach(w, &w->agents[agent], &t)) return 1;
    }
    return 0;
}

static uint8_t fx_npc_op(int r) {
    for (size_t i = 0; i < sizeof(SKILL_NPC_OPS) / sizeof(SKILL_NPC_OPS[0]); i++)
        if (SKILL_NPC_OPS[i].row == r) return SKILL_NPC_OPS[i].slot;
    abort();
}

static WorldInput fx_click_loc(WorldLoc l, uint8_t op) {
    return (WorldInput){.tile = l.tile, .type = l.def, .click = WORLD_CLICK_LOC, .op = op, .shape_angle = l.shape_angle};
}

static WorldInput fx_click_npc(const World* w, uint32_t n, uint8_t op) {
    return (WorldInput){.handle = n, .type = (uint16_t)world_npc_spawn(w, n)->npc, .click = WORLD_CLICK_NPC, .op = op};
}

static int fx_slot(const World* w, uint32_t agent, uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (w->agents[agent].inv.obj[i] == obj) return i;
    return -1;
}

#endif
