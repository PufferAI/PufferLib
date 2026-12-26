/* Construction: player-owned houses, furniture and rooms, and the sawmill's Buy-plank.

   A house belongs to the account (WcnHouse in WorldAccount: rooms on an 8x8 grid of zones, each with a template room, a rotation and the
   built option of every hotspot slot); owning one is the poh_house_location varbit the estate agent sets (tools/quests/estate_agent.qst).
   Agent slot a's house loads into house square a (world_static.h osrs_world_house_region) of its own world when the agent goes through
   the Rimmington portal (Home: furniture only, Build mode: hotspots and door hotspots too), and unloads when the agent leaves the square
   by any means (wcn_world_tick). Loading is the live game's instance copy: each room zone gets its template chunk's collision (the basic
   wood template square, world.bin) rotated, walls in doorways that lead nowhere (house option: doors off), the mirrored half of every wall
   on a zone edge, and the collision of its furniture; furniture, hotspots and door hotspots are loc deltas the owner composes
   (world_loc_put). Zones one around the rooms are the template's grass. Nothing of a house is in the world while its owner is outside.

   Rules: wiki Player-owned house, Building mode, Parlour, Kitchen, Dining room, Exit portal, Sawmill operator, Nails; rooms, hotspots,
   options, materials and levels from the cache dbtables (gen_world_construction.c); door, window and grass rules from Void
   (game/src/main/kotlin/content/skill/construction/HouseLoader.kt). Deviations: ARCHITECTURE.md DEVIATIONS (Construction).

   world_content.h owns attachment, account login, ticking and script dispatch. */
#ifndef OSRS_WORLD_CONSTRUCTION_H
#define OSRS_WORLD_CONSTRUCTION_H

#include "ocean/osrs/world/world_engine.h"

#define WCN_PLANE 1
#define WCN_GRID 8
#define WCN_SLOTS 8
#define WCN_ROOMS_MAX 38
#define WCN_GRID_LO 1
#define WCN_GRID_HI 7
/* 2-tick build cadence. */
#define WCN_BUILD_TICKS 2
#define WCN_RNG_NAIL 0x7400u
/* Void construction.tables.toml house_spaces.land: the grass chunk around the rooms, offset in the template square. */
#define WCN_LAND_SX 8
#define WCN_LAND_SY 0
#define WCN_START_X 3
#define WCN_START_Y 3
/* Void construction.tables.toml house_locations.rimmington.exit: where a player leaving a Rimmington house stands. */
#define WCN_EXIT_X 2953
#define WCN_EXIT_Y 3224

enum {
    WCN_SCRIPT_BASE = 0x1200,
    WCN_S_ENTER = WCN_SCRIPT_BASE,
    WCN_S_EXIT,
    WCN_S_BUILD,
    WCN_S_REMOVE,
    WCN_S_PLANKS,
    WCN_S_MODAL,
    WCN_SCRIPT_END,
};

typedef enum { WCN_ROLE_NONE, WCN_ROLE_HOTSPOT, WCN_ROLE_DOOR, WCN_ROLE_FURNITURE } WcnRole;
typedef enum { WCN_MENU_FURNITURE = 1, WCN_MENU_ROOM, WCN_MENU_PLACE, WCN_MENU_REMOVE, WCN_MENU_REMOVE_ROOM, WCN_MENU_PLANKS } WcnMenu;
typedef enum { WCN_PLACE_BUILD, WCN_PLACE_CW, WCN_PLACE_CCW, WCN_PLACE_CANCEL, WCN_PLACE_N } WcnPlaceButton;
typedef enum { WCN_CONFIRM_YES, WCN_CONFIRM_NO, WCN_CONFIRM_N } WcnConfirmButton;

/* A room of a house: template row (WCN_ROOMS), clockwise quarter turns, grid zone, built option (1 + index in its hotspot's options,
   0 none) of every slot. */
typedef struct {
    uint8_t type, rot, x, y;
    uint8_t furn[WCN_SLOTS];
} WcnRoom;

typedef struct {
    uint8_t n, pad[3];
    WcnRoom rooms[WCN_ROOMS_MAX];
} WcnHouse;

/* An interactive placement of a room template: zone tile, def, shape and angle, slot (or WCN_DOOR_SLOT). */
#define WCN_DOOR_SLOT 0xFF
typedef struct {
    uint8_t x, y, shape, angle, slot, size_x, size_y, pad;
    uint16_t def;
    uint32_t cache_id;
} WcnPiece;

typedef struct {
    uint32_t bare[WCN_ROOM_COUNT][4][64];
    uint32_t land[64];
    WcnPiece* pieces;
    uint16_t piece_first[WCN_ROOM_COUNT + 1];
    uint8_t doors[WCN_ROOM_COUNT][4];
    uint8_t* role;
    uint16_t built_def[WCN_BUILT_COUNT];
    uint16_t portal_def, exit_def;
    uint8_t garden, parlour, portal_slot, portal_opt;
} WcnIndex;

/* zones: loaded zones of the agent's house (bit gx << 3 | gy on WCN_PLANE), 0 when unloaded. menu: the open BUILD modal's kind; room,
   slot: the hotspot it builds on (room: index in the house), or the grid zone (x, y) and room type (pick) a room goes to with rot. */
typedef struct {
    uint64_t zones;
    uint8_t build, menu, room, slot, x, y, pick, rot;
} WcnAgent;

typedef struct WorldConstruction {
    const WcnIndex* ix;
    WcnHouse* houses;
    WcnAgent* agents;
} WorldConstruction;

/* ---- geometry ---- */

static const int8_t WCN_SIDE_DX[4] = {-1, 0, 1, 0}, WCN_SIDE_DY[4] = {0, 1, 0, -1};
static const uint32_t WCN_SIDE_WALL[4] = {OSRS_WORLD_WALL_WEST, OSRS_WORLD_WALL_NORTH, OSRS_WORLD_WALL_EAST, OSRS_WORLD_WALL_SOUTH};

/** Side (0 W, 1 N, 2 E, 3 S, clockwise) of an edge tile of a zone. */
static inline int wcn_side(int x, int y) { return x == 0 ? 0 : y == 7 ? 1 : x == 7 ? 2 : 3; }

/** Client chunk rotation of a loc (rotateObjectX/Y): its south-west tile after turns clockwise quarter turns. */
static inline void wcn_turn(int x, int y, int sx, int sy, int angle, int turns, int* ox, int* oy) {
    if (angle & 1) {
        int t = sx;
        sx = sy, sy = t;
    }
    switch (turns & 3) {
        case 0: *ox = x, *oy = y; return;
        case 1: *ox = y, *oy = 7 - x - (sx - 1); return;
        case 2: *ox = 7 - x - (sx - 1), *oy = 7 - y - (sy - 1); return;
        default: *ox = 7 - y - (sy - 1), *oy = x; return;
    }
}

static inline uint32_t wcn_origin_x(uint32_t agent) { return (osrs_world_house_region(agent) >> 8) * 64; }
static inline uint32_t wcn_origin_y(uint32_t agent) { return (osrs_world_house_region(agent) & 0xFF) * 64; }

static inline uint32_t wcn_zone(const World* w, uint32_t agent, int gx, int gy) {
    return osrs_world_zone(w->s, wcn_origin_x(agent) + (uint32_t)gx * 8, wcn_origin_y(agent) + (uint32_t)gy * 8, WCN_PLANE);
}

/** The house square (agent slot) a tile lies in, or -1. */
static inline int wcn_house_of(const OsrsWorldStatic* s, uint32_t x, uint32_t y) {
    uint32_t slot = s->region_slot[(x >> 6 & 0xFF) << 8 | (y >> 6 & 0xFF)];
    return slot >= s->house_slot ? (int)(slot - s->house_slot) : -1;
}

static inline int wcn_room_at(const WcnHouse* h, int x, int y) {
    for (int i = 0; i < h->n; i++)
        if (h->rooms[i].x == x && h->rooms[i].y == y) return i;
    return -1;
}

/** Sides of room r with a doorway, turned with it. */
static inline uint8_t wcn_doorways(const WcnIndex* ix, const WcnRoom* r) {
    uint8_t m = 0;
    for (int s = 0; s < 4; s++) m |= (uint8_t)(ix->doors[r->type][s] << ((s + r->rot) & 3));
    return m;
}

/* ---- index ---- */

static inline WcnIndex* wcn_index_create(const OsrsWorldStatic* s) {
    WcnIndex* ix = (WcnIndex*)calloc(1, sizeof(WcnIndex));
    if (!ix) world_abort("wcn: index allocation failed");
    ix->role = (uint8_t*)calloc(s->loc_def_count, 1);
    ix->pieces = (WcnPiece*)calloc(4096, sizeof(WcnPiece));
    if (!ix->role || !ix->pieces) world_abort("wcn: index allocation failed");
    uint32_t n = 0;
    for (int r = 0; r < WCN_ROOM_COUNT; r++) {
        const WcnRoomRow* row = &WCN_ROOMS[r];
        if (row->slot_n > WCN_SLOTS) world_abort("wcn: a room has more hotspot slots than WCN_SLOTS");
        uint32_t zone = osrs_world_zone(s, WCN_TEMPLATE_X + row->sx, WCN_TEMPLATE_Y + row->sy, WCN_TEMPLATE_PLANE), count;
        const OsrsWorldLoc* locs = osrs_world_zone_locs(s, zone, &count);
        uint32_t bare[64];
        memcpy(bare, s->flag_pool + ((size_t)s->zone_flag_ref[zone] << 6), sizeof(bare));
        ix->piece_first[r] = (uint16_t)n;
        for (uint32_t i = 0; i < count; i++) {
            const OsrsWorldLoc* l = &locs[i];
            const OsrsWorldLocDef* d = &s->loc_defs[l->def];
            uint32_t cache = s->loc_def_cache_id[l->def];
            OsrsWorldLocCollision c = osrs_world_loc_collision(osrs_world_loc_shape(l), osrs_world_loc_angle(l), d->size_x, d->size_y, d->blockwalk,
                                                               d->flags & OSRS_WORLD_LOC_BLOCK_RANGE, d->flags & OSRS_WORLD_LOC_BREAK_ROUTE);
            for (int k = 0; k < c.count + c.rect_w * c.rect_h; k++) {
                int rect = k >= c.count;
                int x = (l->tile >> 3) + (rect ? (k - c.count) / c.rect_h : c.dx[k]), y = (l->tile & 7) + (rect ? (k - c.count) % c.rect_h : c.dy[k]);
                if (x >= 0 && x < 8 && y >= 0 && y < 8) bare[x << 3 | y] &= ~(rect ? c.rect_bits : c.bits[k]);
            }
            uint8_t slot = WCN_DOOR_SLOT;
            if (cache == WCN_LOC_DOOR_L || cache == WCN_LOC_DOOR_R) {
                ix->doors[r][wcn_side(l->tile >> 3, l->tile & 7)] = 1;
                ix->role[l->def] = WCN_ROLE_DOOR;
            } else {
                int k = -1;
                for (int j = 0; j < WCN_HOT_LOC_COUNT; j++)
                    if (WCN_HOT_LOCS[j].loc == cache && WCN_HOT_LOCS[j].room == r) k = WCN_HOT_LOCS[j].slot;
                if (k < 0) world_abort("wcn: a room template placement is neither a hotspot nor a door hotspot");
                slot = (uint8_t)k;
                ix->role[l->def] = WCN_ROLE_HOTSPOT;
            }
            if (n == 4096) world_abort("wcn: more template pieces than the index holds");
            ix->pieces[n++] = (WcnPiece){(uint8_t)(l->tile >> 3), (uint8_t)(l->tile & 7), (uint8_t)osrs_world_loc_shape(l), (uint8_t)osrs_world_loc_angle(l),
                                         slot, d->size_x, d->size_y, 0, l->def, cache};
        }
        for (int t = 0; t < 4; t++) osrs_world_rotate_zone(bare, (uint32_t)t, ix->bare[r][t]);
    }
    ix->garden = WCN_ROOM_GARDEN, ix->parlour = WCN_ROOM_PARLOUR;
    ix->piece_first[WCN_ROOM_COUNT] = (uint16_t)n;
    uint32_t land = osrs_world_zone(s, WCN_TEMPLATE_X + WCN_LAND_SX, WCN_TEMPLATE_Y + WCN_LAND_SY, WCN_TEMPLATE_PLANE);
    memcpy(ix->land, s->flag_pool + ((size_t)s->zone_flag_ref[land] << 6), sizeof(ix->land));
    for (int i = 0; i < WCN_BUILT_COUNT; i++) {
        ix->built_def[i] = osrs_world_def_of_cache_id(s, WCN_BUILT[i].loc);
        if (ix->built_def[i] == OSRS_WORLD_NONE16) world_abort("wcn: a built loc has no def");
        ix->role[ix->built_def[i]] = WCN_ROLE_FURNITURE;
    }
    ix->portal_def = osrs_world_def_of_cache_id(s, WCN_LOC_PORTAL_RIMMINGTON);
    ix->exit_def = osrs_world_def_of_cache_id(s, WCN_LOC_EXIT_PORTAL);
    if (ix->portal_def == OSRS_WORLD_NONE16) world_abort("wcn: no Rimmington house portal def");
    const WcnRoomRow* g = &WCN_ROOMS[ix->garden];
    for (int k = 0; k < g->slot_n; k++) {
        const WcnHotspotRow* h = &WCN_HOTSPOTS[WCN_ROOM_SLOTS[g->slot_first + k]];
        for (int j = 0; j < h->opt_n; j++)
            if (WCN_OPTS[WCN_OPT_LIST[h->opt_first + j]].built_n && WCN_BUILT[WCN_OPTS[WCN_OPT_LIST[h->opt_first + j]].built_first].loc == WCN_LOC_EXIT_PORTAL)
                ix->portal_slot = (uint8_t)k, ix->portal_opt = (uint8_t)(j + 1);
    }
    if (!ix->portal_opt) world_abort("wcn: no garden slot builds the exit portal");
    if (osrs_world_flags(s, WCN_EXIT_X, WCN_EXIT_Y, 0) & OSRS_WORLD_FLOOR_BLOCKED) world_abort("wcn: the Rimmington exit tile is blocked");
    return ix;
}

static inline void wcn_index_destroy(WcnIndex* ix) {
    free(ix->role);
    free(ix->pieces);
    free(ix);
}

static inline uint64_t wcn_hash(const World* w, uint64_t h) {
    if (!w->con) return h;
    uint32_t an = w->agent_count ? w->agent_count : 1;
    h = osrs_world_fnv(h, w->con->houses, (size_t)an * sizeof(WcnHouse));
    h = osrs_world_fnv(h, w->con->agents, (size_t)an * sizeof(WcnAgent));
    return h;
}

static inline void wcn_world_attach(World* w, const WcnIndex* ix) {
    w->con = (WorldConstruction*)calloc(1, sizeof(WorldConstruction));
    if (!w->con) world_abort("wcn: world allocation failed");
    uint32_t an = w->agent_count ? w->agent_count : 1;
    w->con->ix = ix;
    w->con->houses = (WcnHouse*)calloc(an, sizeof(WcnHouse));
    w->con->agents = (WcnAgent*)calloc(an, sizeof(WcnAgent));
    if (!w->con->houses || !w->con->agents) world_abort("wcn: world allocation failed");
    w->con_hash = wcn_hash;
}

static inline void wcn_world_detach(World* w) {
    free(w->con->houses);
    free(w->con->agents);
    free(w->con);
    w->con = NULL;
    w->con_hash = NULL;
}

/* ---- options ---- */

static inline const WcnHotspotRow* wcn_hotspot(const WcnRoom* r, int slot) { return &WCN_HOTSPOTS[WCN_ROOM_SLOTS[WCN_ROOMS[r->type].slot_first + slot]]; }

static inline const WcnOptRow* wcn_opt(const WcnRoom* r, int slot, int k) { return &WCN_OPTS[WCN_OPT_LIST[wcn_hotspot(r, slot)->opt_first + k]]; }

/** Built def of option o on the hotspot piece p, OSRS_WORLD_NONE16 when it places nothing there. */
static inline uint16_t wcn_built_def(const WcnIndex* ix, const WcnOptRow* o, const WcnPiece* p) {
    for (int i = o->built_first; i < o->built_first + o->built_n; i++)
        if (WCN_BUILT[i].hotspot_loc == 0xFFFFFFFFu || WCN_BUILT[i].hotspot_loc == p->cache_id) return ix->built_def[i];
    return OSRS_WORLD_NONE16;
}

static inline uint32_t wcn_nails_held(const World* w, uint32_t agent) {
    uint32_t n = 0;
    for (int i = 0; i < WCN_NAIL_COUNT; i++) n += w_inv_count(w, agent, WCN_NAILS[i].obj);
    return n;
}

static inline int wcn_has_saw(const World* w, uint32_t agent, int* crystal_boost) {
    const WorldAgent* a = &w->agents[agent];
    int has_crystal = w_inv_count(w, agent, 9625u) > 0;
    *crystal_boost = has_crystal ? 3 : 0;
    if (has_crystal || w_inv_count(w, agent, WCN_OBJ_SAW) || w_inv_count(w, agent, 24880u)) return 1;
    return a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 24880u || a->worn.obj[OSRS_WEARPOS_LEFT_HAND] == 24880u;
}

/** wiki: a hammer and a saw (or Crystal saw +3 invisible / Amy's saw), the levels, every material (nails of any kind). */
static inline int wcn_buildable(const World* w, uint32_t agent, const WcnOptRow* o) {
    const WorldPlayer* p = &w->agents[agent].p;
    int crystal = 0;
    if (!o->supported || !w_inv_count(w, agent, WCN_OBJ_HAMMER) || !wcn_has_saw(w, agent, &crystal) ||
        p->current[OSRS_SKILL_CONSTRUCTION] + crystal < o->level || (o->skill2 != 0xFF && p->current[o->skill2] < o->level2))
        return 0;
    for (int i = o->mat_first; i < o->mat_first + o->mat_n; i++) {
        const WcnMat* m = &WCN_MATS[i];
        if ((m->obj == WCN_OBJ_ANY_NAILS ? wcn_nails_held(w, agent) : w_inv_count(w, agent, m->obj)) < m->qty) return 0;
    }
    return 1;
}

/** wiki Player-owned house, Maximum number of rooms and area: the side of the largest square the rooms fit in (capped at the grid). */
static inline int wcn_dims(int level) { return level >= 60 ? 7 : level >= 45 ? 6 : level >= 30 ? 5 : level >= 15 ? 4 : 3; }

/** wiki: 24 rooms to level 25, one more at 26 and every 6 levels to 92, one at 96 and one at 99. */
static inline int wcn_max_rooms(int level) {
    int lv = level > 92 ? 92 : level;
    return 24 + (lv >= 26 ? (lv - 26) / 6 + 1 : 0) + (level >= 96) + (level >= 99);
}

/** Room r may stand at grid (x, y): inside the grid and the square the level allows with every other room, and a doorway of it meets
    the door of from on side (from's side, 0..3). */
static inline int wcn_place_ok(const WcnIndex* ix, const WcnHouse* h, int level, const WcnRoom* r, int side) {
    if (r->x < WCN_GRID_LO || r->x > WCN_GRID_HI || r->y < WCN_GRID_LO || r->y > WCN_GRID_HI || wcn_room_at(h, r->x, r->y) >= 0) return 0;
    int x0 = r->x, x1 = r->x, y0 = r->y, y1 = r->y, dims = wcn_dims(level);
    for (int i = 0; i < h->n; i++) {
        x0 = h->rooms[i].x < x0 ? h->rooms[i].x : x0, x1 = h->rooms[i].x > x1 ? h->rooms[i].x : x1;
        y0 = h->rooms[i].y < y0 ? h->rooms[i].y : y0, y1 = h->rooms[i].y > y1 ? h->rooms[i].y : y1;
    }
    return x1 - x0 < dims && y1 - y0 < dims && (wcn_doorways(ix, r) >> ((side + 2) & 3) & 1);
}

/* ---- loading ---- */

/** Collision of room i alone: its template turned, a wall in each doorway that leads nowhere outside building mode (Void HouseLoader
    furnishRoom: an indoor room's doorway out of the house holds a door, shown open with doors off; a doorway into a room without one
    facing it is walled). */
static inline void wcn_room_own(const WcnIndex* ix, const WcnHouse* h, int i, int build, uint32_t out[64]) {
    const WcnRoom* r = &h->rooms[i];
    memcpy(out, ix->bare[r->type][r->rot], 64 * sizeof(uint32_t));
    if (build) return;
    for (int p = ix->piece_first[r->type]; p < ix->piece_first[r->type + 1]; p++) {
        const WcnPiece* pc = &ix->pieces[p];
        if (pc->slot != WCN_DOOR_SLOT) continue;
        int x, y;
        wcn_turn(pc->x, pc->y, 1, 1, pc->angle, r->rot, &x, &y);
        int side = wcn_side(x, y), n = wcn_room_at(h, r->x + WCN_SIDE_DX[side], r->y + WCN_SIDE_DY[side]);
        if (n < 0 || WCN_ROOMS[h->rooms[n].type].outdoor || (wcn_doorways(ix, &h->rooms[n]) >> ((side + 2) & 3) & 1)) continue;
        out[x << 3 | y] |= WCN_SIDE_WALL[side] | WCN_SIDE_WALL[side] << OSRS_WORLD_WALL_PROJ_SHIFT;
    }
}

/** Collision of grid zone (gx, gy) of a loaded house: its room's own collision or grass, the far half of every wall on the edge of a
    room beside it, and the collision of the deltas standing in it. */
static inline void wcn_compose(const World* w, uint32_t agent, int gx, int gy, uint32_t out[64]) {
    const WcnIndex* ix = w->con->ix;
    const WcnHouse* h = &w->con->houses[agent];
    int build = w->con->agents[agent].build, i = wcn_room_at(h, gx, gy);
    if (i >= 0) wcn_room_own(ix, h, i, build, out);
    else memcpy(out, ix->land, sizeof(ix->land));
    for (int side = 0; side < 4; side++) {
        int n = wcn_room_at(h, gx + WCN_SIDE_DX[side], gy + WCN_SIDE_DY[side]);
        if (n < 0) continue;
        uint32_t other[64];
        wcn_room_own(ix, h, n, build, other);
        int back = (side + 2) & 3;
        for (int k = 0; k < 8; k++) {
            int ox = side == 0 ? 7 : side == 2 ? 0 : k, oy = side == 1 ? 0 : side == 3 ? 7 : k;
            int mx = side == 0 ? 0 : side == 2 ? 7 : k, my = side == 1 ? 7 : side == 3 ? 0 : k;
            for (uint32_t shift = 0; shift <= OSRS_WORLD_WALL_PROJ_SHIFT; shift += OSRS_WORLD_WALL_PROJ_SHIFT)
                if (other[ox << 3 | oy] & WCN_SIDE_WALL[back] << shift) out[mx << 3 | my] |= WCN_SIDE_WALL[side] << shift;
        }
    }
    uint32_t zone = wcn_zone(w, agent, gx, gy), x0 = wcn_origin_x(agent) + (uint32_t)gx * 8, y0 = wcn_origin_y(agent) + (uint32_t)gy * 8;
    const WorldZone* z = world_zone_find(w, zone);
    for (uint16_t d = z ? z->loc_head : WORLD_NONE16; d != WORLD_NONE16; d = w->loc_deltas[d].next) {
        const WorldLocDelta* l = &w->loc_deltas[d];
        OsrsWorldLocCollision c = world_loc_def_collision(w->s, l->def, l->shape_angle);
        for (int k = 0; k < world_loc_collision_tiles(&c); k++) {
            uint32_t dx, dy, bits = world_loc_collision_tile(&c, k, &dx, &dy);
            uint32_t x = osrs_world_tile_x(l->tile) + dx - x0, y = osrs_world_tile_y(l->tile) + dy - y0;
            if (x < 8 && y < 8) out[x << 3 | y] |= bits;
        }
    }
}

/** Writes the composed collision of the zones in mask, then their step masks. */
static inline void wcn_write(World* w, uint32_t agent, uint64_t mask) {
    for (uint64_t m = mask; m; m &= m - 1) {
        int b = __builtin_ctzll(m), gx = b >> 3, gy = b & 7;
        uint32_t flags[64];
        wcn_compose(w, agent, gx, gy, flags);
        memcpy(world_overlay_get(w, wcn_zone(w, agent, gx, gy))->flags, flags, sizeof(flags));
        world_loc_log(w, osrs_world_pack_tile(wcn_origin_x(agent) + (uint32_t)gx * 8, wcn_origin_y(agent) + (uint32_t)gy * 8, WCN_PLANE), 8, 8, 1);
    }
    for (uint64_t m = mask; m; m &= m - 1) {
        int b = __builtin_ctzll(m);
        world_zone_restep(w, wcn_origin_x(agent) + (uint32_t)(b >> 3) * 8, wcn_origin_y(agent) + (uint32_t)(b & 7) * 8, WCN_PLANE);
    }
}

/** The placement of template piece p of room r, turned with it: tile and shape_angle. */
static inline uint32_t wcn_piece_tile(uint32_t agent, const WcnRoom* r, const WcnPiece* p, uint8_t* shape_angle) {
    int x, y;
    wcn_turn(p->x, p->y, p->size_x, p->size_y, p->angle, r->rot, &x, &y);
    *shape_angle = (uint8_t)(p->shape << 2 | ((p->angle + r->rot) & 3));
    return osrs_world_pack_tile(wcn_origin_x(agent) + (uint32_t)r->x * 8 + (uint32_t)x, wcn_origin_y(agent) + (uint32_t)r->y * 8 + (uint32_t)y, WCN_PLANE);
}

/** The def a piece shows: the built option's loc, else its hotspot in building mode, else nothing. */
static inline uint16_t wcn_piece_def(const WcnIndex* ix, const WcnRoom* r, const WcnPiece* p, int build) {
    if (p->slot == WCN_DOOR_SLOT) return build ? p->def : OSRS_WORLD_NONE16;
    if (r->furn[p->slot]) return wcn_built_def(ix, wcn_opt(r, p->slot, r->furn[p->slot] - 1), p);
    return build ? p->def : OSRS_WORLD_NONE16;
}

static inline void wcn_load(World* w, uint32_t agent, int build) {
    const WcnIndex* ix = w->con->ix;
    const WcnHouse* h = &w->con->houses[agent];
    WcnAgent* ca = &w->con->agents[agent];
    ca->build = (uint8_t)build;
    int x0 = WCN_GRID, x1 = 0, y0 = WCN_GRID, y1 = 0;
    for (int i = 0; i < h->n; i++) {
        const WcnRoom* r = &h->rooms[i];
        x0 = r->x < x0 ? r->x : x0, x1 = r->x > x1 ? r->x : x1, y0 = r->y < y0 ? r->y : y0, y1 = r->y > y1 ? r->y : y1;
        for (int p = ix->piece_first[r->type]; p < ix->piece_first[r->type + 1]; p++) {
            uint16_t def = wcn_piece_def(ix, r, &ix->pieces[p], build);
            uint8_t sa;
            uint32_t tile = wcn_piece_tile(agent, r, &ix->pieces[p], &sa);
            if (def != OSRS_WORLD_NONE16) world_loc_put(w, def, tile, sa);
        }
    }
    uint64_t mask = 0;
    for (int x = x0 - 1; x <= x1 + 1; x++)
        for (int y = y0 - 1; y <= y1 + 1; y++) mask |= 1ull << (x << 3 | y);
    ca->zones = mask;
    wcn_write(w, agent, mask);
}

static inline void wcn_unload(World* w, uint32_t agent) {
    WcnAgent* ca = &w->con->agents[agent];
    uint64_t mask = ca->zones;
    for (uint64_t m = mask; m; m &= m - 1) {
        int b = __builtin_ctzll(m);
        uint32_t zone = wcn_zone(w, agent, b >> 3, b & 7);
        for (const WorldZone* z = world_zone_find(w, zone); z && z->loc_head != WORLD_NONE16; z = world_zone_find(w, zone)) world_loc_drop(w, z->loc_head);
        WorldOverlay* o = world_overlay_get(w, zone);
        memcpy(o->flags, world_static_flag_line(w->s, zone), sizeof(o->flags));
        world_loc_log(w, osrs_world_pack_tile(wcn_origin_x(agent) + (uint32_t)(b >> 3) * 8, wcn_origin_y(agent) + (uint32_t)(b & 7) * 8, WCN_PLANE), 8, 8, 1);
    }
    for (uint64_t m = mask; m; m &= m - 1) {
        int b = __builtin_ctzll(m);
        world_zone_restep(w, wcn_origin_x(agent) + (uint32_t)(b >> 3) * 8, wcn_origin_y(agent) + (uint32_t)(b & 7) * 8, WCN_PLANE);
    }
    for (uint64_t m = mask; m; m &= m - 1) {
        int b = __builtin_ctzll(m);
        world_overlay_release_if_static(w, wcn_zone(w, agent, b >> 3, b & 7));
    }
    ca->zones = 0;
}

/** Slot of room i changed: its pieces swap defs in place, the room's zone and its neighbours recompose only when collision moved. */
static inline void wcn_refresh_slot(World* w, uint32_t agent, int i, int slot, const uint8_t before) {
    const WcnIndex* ix = w->con->ix;
    WcnRoom* r = &w->con->houses[agent].rooms[i];
    int build = w->con->agents[agent].build, moved = 0;
    uint8_t now = r->furn[slot];
    for (int p = ix->piece_first[r->type]; p < ix->piece_first[r->type + 1]; p++) {
        const WcnPiece* pc = &ix->pieces[p];
        if (pc->slot != slot) continue;
        uint8_t sa;
        uint32_t tile = wcn_piece_tile(agent, r, pc, &sa);
        r->furn[slot] = before;
        uint16_t old = wcn_piece_def(ix, r, pc, build);
        r->furn[slot] = now;
        uint16_t def = wcn_piece_def(ix, r, pc, build);
        if (old != OSRS_WORLD_NONE16) world_loc_drop(w, (uint16_t)(world_loc_find(w, tile, old, sa).src & ~WORLD_LOC_DELTA_BIT));
        if (def != OSRS_WORLD_NONE16) world_loc_put(w, def, tile, sa);
        moved |= !world_loc_same_collision(w->s, tile, old, sa, tile, def, sa);
    }
    if (!moved) return;
    uint64_t mask = 0;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) mask |= 1ull << ((r->x + dx) << 3 | (r->y + dy));
    wcn_write(w, agent, mask & w->con->agents[agent].zones);
}

/* ---- lifecycle ---- */

/** A new account in agent's slot: the slot's loaded house leaves, the account's house is the slot's. */
static inline void wcn_agent_login(World* w, uint32_t agent, const WcnHouse* house) {
    if (w->con->agents[agent].zones) wcn_unload(w, agent);
    w->con->houses[agent] = *house;
    w->con->agents[agent] = (WcnAgent){0};
}

/** After world_step: a house whose owner is no longer in its square unloads (portal, teleport, respawn). */
static inline void wcn_world_tick(World* w) {
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (!w->con->agents[a].zones) continue;
        const WorldAgent* ag = &w->agents[a];
        if (ag->plane != WCN_PLANE || wcn_house_of(w->s, (uint32_t)ag->p.x, (uint32_t)ag->p.y) != (int)a) wcn_unload(w, a);
    }
}

/* ---- scripts ---- */

static inline int wcn_owns_house(const World* w, uint32_t agent) { return world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_POH_OWNED); }

/** The live game's first house: a garden with its exit portal, a parlour north of it (Void HouseRooms.kt newHouse). */
static inline void wcn_new_house(const WcnIndex* ix, WcnHouse* h) {
    memset(h, 0, sizeof(*h));
    h->n = 2;
    h->rooms[0] = (WcnRoom){.type = ix->garden, .x = WCN_START_X, .y = WCN_START_Y};
    h->rooms[0].furn[ix->portal_slot] = ix->portal_opt;
    h->rooms[1] = (WcnRoom){.type = ix->parlour, .x = WCN_START_X, .y = WCN_START_Y + 1};
}

/** Rimmington portal Home (op 2) or Build mode (op 3): the house loads and the agent arrives in front of its exit portal. */
static inline void wcn_enter(World* w, uint32_t agent, const WorldTarget* t) {
    if (agent >= OSRS_WORLD_HOUSES) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    const WcnIndex* ix = w->con->ix;
    WcnHouse* h = &w->con->houses[agent];
    if (!wcn_owns_house(w, agent)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    if (!h->n) wcn_new_house(ix, h);
    wcn_load(w, agent, t->op == 3);
    int g = 0;
    while (h->rooms[g].type != ix->garden || h->rooms[g].furn[ix->portal_slot] != ix->portal_opt) g++;
    const WcnRoom* r = &h->rooms[g];
    int x, y;
    wcn_turn(3, 2, 1, 1, 0, r->rot, &x, &y);
    w_teleport(w, agent, osrs_world_pack_tile(wcn_origin_x(agent) + (uint32_t)r->x * 8 + (uint32_t)x, wcn_origin_y(agent) + (uint32_t)r->y * 8 + (uint32_t)y, WCN_PLANE));
    w->tally[agent].teleports++;
    w->agents[agent].ix.kind = WORLD_TARGET_NONE;
}

/** Exit portal Enter: the owner leaves for the portal outside. */
static inline void wcn_exit(World* w, uint32_t agent) {
    w_teleport(w, agent, osrs_world_pack_tile(WCN_EXIT_X, WCN_EXIT_Y, 0));
    w->tally[agent].teleports++;
    w->agents[agent].ix.kind = WORLD_TARGET_NONE;
    wcn_unload(w, agent);
}

/** Room index of the owner's house at the loc t clicked, -1 when t is not in the agent's own loaded house. */
static inline int wcn_target_room(const World* w, uint32_t agent, const WorldTarget* t) {
    uint32_t x = osrs_world_tile_x(t->tile), y = osrs_world_tile_y(t->tile);
    if (!w->con->agents[agent].zones || wcn_house_of(w->s, x, y) != (int)agent) return -1;
    return wcn_room_at(&w->con->houses[agent], (int)((x - wcn_origin_x(agent)) >> 3), (int)((y - wcn_origin_y(agent)) >> 3));
}

/** The template piece of room i a clicked loc stands for. */
static inline const WcnPiece* wcn_target_piece(const World* w, uint32_t agent, int i, const WorldTarget* t) {
    const WcnIndex* ix = w->con->ix;
    const WcnRoom* r = &w->con->houses[agent].rooms[i];
    for (int p = ix->piece_first[r->type]; p < ix->piece_first[r->type + 1]; p++) {
        uint8_t sa;
        if (wcn_piece_tile(agent, r, &ix->pieces[p], &sa) == t->tile && sa == t->shape_angle && wcn_piece_def(ix, r, &ix->pieces[p], 1) == t->type)
            return &ix->pieces[p];
    }
    return NULL;
}

/** Build on a hotspot (the furniture menu of its slot) or on a door hotspot (the room menu, or removal of the room beyond it). */
static inline void wcn_build(World* w, uint32_t agent, const WorldTarget* t) {
    WcnAgent* ca = &w->con->agents[agent];
    int i = wcn_target_room(w, agent, t);
    const WcnPiece* p = i < 0 || !ca->build ? NULL : wcn_target_piece(w, agent, i, t);
    if (!p) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    ca->room = (uint8_t)i;
    if (p->slot != WCN_DOOR_SLOT) {
        ca->slot = p->slot;
        ca->menu = WCN_MENU_FURNITURE;
        w_open_modal(w, agent, WORLD_MODAL_BUILD);
        return;
    }
    const WcnRoom* r = &w->con->houses[agent].rooms[i];
    int x, y;
    wcn_turn(p->x, p->y, 1, 1, p->angle, r->rot, &x, &y);
    int side = wcn_side(x, y);
    ca->slot = (uint8_t)side, ca->x = (uint8_t)(r->x + WCN_SIDE_DX[side]), ca->y = (uint8_t)(r->y + WCN_SIDE_DY[side]);
    int beyond = wcn_room_at(&w->con->houses[agent], ca->x, ca->y);
    if (beyond >= 0) ca->room = (uint8_t)beyond;
    ca->menu = beyond >= 0 ? WCN_MENU_REMOVE_ROOM : WCN_MENU_ROOM;
    w_open_modal(w, agent, WORLD_MODAL_BUILD);
}

/** Remove on built furniture: "Really remove it?" (building mode only). */
static inline void wcn_remove(World* w, uint32_t agent, const WorldTarget* t) {
    WcnAgent* ca = &w->con->agents[agent];
    int i = wcn_target_room(w, agent, t);
    const WcnPiece* p = i < 0 || !ca->build ? NULL : wcn_target_piece(w, agent, i, t);
    if (!p || p->slot == WCN_DOOR_SLOT) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    ca->room = (uint8_t)i, ca->slot = p->slot, ca->menu = WCN_MENU_REMOVE;
    w_open_modal(w, agent, WORLD_MODAL_BUILD);
}

static inline int wcn_exit_portals(const WcnIndex* ix, const WcnHouse* h) {
    int n = 0;
    for (int i = 0; i < h->n; i++) n += h->rooms[i].type == ix->garden && h->rooms[i].furn[ix->portal_slot] == ix->portal_opt;
    return n;
}

/** Furniture option k: nails one at a time from the best kind held, each bending with 1/bend and taking another (2009scape NailType); the
    rest of the materials, the pieces, xp and the build animation. */
static inline void wcn_build_option(World* w, uint32_t agent, int k) {
    WcnAgent* ca = &w->con->agents[agent];
    WcnRoom* r = &w->con->houses[agent].rooms[ca->room];
    const WcnOptRow* o = wcn_opt(r, ca->slot, k);
    w_close_modal(w, agent);
    if (r->furn[ca->slot] || !wcn_buildable(w, agent, o)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    uint32_t draws = 0;
    for (int i = o->mat_first; i < o->mat_first + o->mat_n; i++) {
        const WcnMat* m = &WCN_MATS[i];
        if (m->obj != WCN_OBJ_ANY_NAILS) continue;
        for (uint32_t used = 0; used < m->qty;) {
            int n = 0;
            while (n < WCN_NAIL_COUNT && !w_inv_count(w, agent, WCN_NAILS[n].obj)) n++;
            if (n == WCN_NAIL_COUNT) {
                w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
                return;
            }
            w_inv_del(w, agent, WCN_NAILS[n].obj, 1);
            used += w_random(w, agent, WCN_RNG_NAIL + draws++, WCN_NAILS[n].bend) != 0;
        }
    }
    for (int i = o->mat_first; i < o->mat_first + o->mat_n; i++)
        if (WCN_MATS[i].obj != WCN_OBJ_ANY_NAILS) w_inv_del(w, agent, WCN_MATS[i].obj, WCN_MATS[i].qty);
    r->furn[ca->slot] = (uint8_t)(k + 1);
    wcn_refresh_slot(w, agent, ca->room, ca->slot, 0);
    const WcnIndex* ix = w->con->ix;
    for (int p = ix->piece_first[r->type]; p < ix->piece_first[r->type + 1]; p++)
        if (ix->pieces[p].slot == ca->slot) {
            uint8_t shape = ix->pieces[p].shape;
            w_anim(w, agent, shape == 22 ? WCN_SEQ_BUILD_FLOOR : shape < 10 ? WCN_SEQ_BUILD_WALL : WCN_SEQ_BUILD);
            break;
        }
    w_stat_advance(w, agent, OSRS_SKILL_CONSTRUCTION, o->xp_tenths);
    w_delay(w, agent, WCN_BUILD_TICKS - 1, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
}

/** Neither removal menu may delete the last exit portal, or a room the player stands in. */
static inline int wcn_can_remove(const World* w, uint32_t agent) {
    const WcnIndex* ix = w->con->ix;
    const WcnAgent* ca = &w->con->agents[agent];
    const WcnHouse* h = &w->con->houses[agent];
    const WcnRoom* r = &h->rooms[ca->room];
    if (ca->menu == WCN_MENU_REMOVE_ROOM) {
        const WorldPlayer* p = &w->agents[agent].p;
        if (((uint32_t)p->x - wcn_origin_x(agent)) >> 3 == r->x && ((uint32_t)p->y - wcn_origin_y(agent)) >> 3 == r->y) return 0;
    } else {
        if (!r->furn[ca->slot]) return 0;
        if (ca->slot != ix->portal_slot) return 1;
    }
    return r->type != ix->garden || r->furn[ix->portal_slot] != ix->portal_opt || wcn_exit_portals(ix, h) > 1;
}

static inline void wcn_remove_confirmed(World* w, uint32_t agent) {
    WcnAgent* ca = &w->con->agents[agent];
    WcnRoom* r = &w->con->houses[agent].rooms[ca->room];
    w_close_modal(w, agent);
    uint8_t before = r->furn[ca->slot];
    r->furn[ca->slot] = 0;
    wcn_refresh_slot(w, agent, ca->room, ca->slot, before);
    w_anim(w, agent, 3685);
    w_delay(w, agent, 1, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
}

/** Room menu entry k: the placement preview opens on the first turn whose doorway meets the clicked door. */
static inline void wcn_room_pick(World* w, uint32_t agent, int k) {
    WcnAgent* ca = &w->con->agents[agent];
    const WcnHouse* h = &w->con->houses[agent];
    int level = w->agents[agent].p.current[OSRS_SKILL_CONSTRUCTION];
    for (int rot = 0; rot < 4; rot++) {
        WcnRoom r = {.type = (uint8_t)k, .rot = (uint8_t)rot, .x = ca->x, .y = ca->y};
        if (!wcn_place_ok(w->con->ix, h, level, &r, ca->slot)) continue;
        ca->pick = (uint8_t)k, ca->rot = (uint8_t)rot, ca->menu = WCN_MENU_PLACE;
        w_open_modal(w, agent, WORLD_MODAL_BUILD);
        return;
    }
    w_close_modal(w, agent);
    w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
}

/** Room placement buttons: build (coins, the house reloads in building mode), turn to the next fitting turn either way, cancel. */
static inline void wcn_place(World* w, uint32_t agent, int button) {
    WcnAgent* ca = &w->con->agents[agent];
    WcnHouse* h = &w->con->houses[agent];
    const WcnRoomRow* row = &WCN_ROOMS[ca->pick];
    int level = w->agents[agent].p.current[OSRS_SKILL_CONSTRUCTION];
    if (button == WCN_PLACE_CW || button == WCN_PLACE_CCW) {
        for (int step = 1; step < 4; step++) {
            WcnRoom r = {.type = ca->pick, .rot = (uint8_t)((ca->rot + (button == WCN_PLACE_CW ? step : 4 - step)) & 3), .x = ca->x, .y = ca->y};
            if (wcn_place_ok(w->con->ix, h, level, &r, ca->slot)) {
                ca->rot = r.rot;
                return;
            }
        }
        return;
    }
    w_close_modal(w, agent);
    if (button == WCN_PLACE_CANCEL) return;
    int base = w->agents[agent].p.base[OSRS_SKILL_CONSTRUCTION];
    WcnRoom r = {.type = ca->pick, .rot = ca->rot, .x = ca->x, .y = ca->y};
    if (level < row->level || h->n >= wcn_max_rooms(base) || h->n == WCN_ROOMS_MAX || w_inv_count(w, agent, WCN_OBJ_COINS) < row->cost ||
        !wcn_place_ok(w->con->ix, h, base, &r, ca->slot)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    w_inv_del(w, agent, WCN_OBJ_COINS, row->cost);
    wcn_unload(w, agent);
    h->rooms[h->n++] = r;
    wcn_load(w, agent, 1);
}

/** Removal of the room beyond the clicked door. */
static inline void wcn_remove_room(World* w, uint32_t agent) {
    int i = w->con->agents[agent].room;
    WcnHouse* h = &w->con->houses[agent];
    w_close_modal(w, agent);
    wcn_unload(w, agent);
    h->rooms[i] = h->rooms[--h->n];
    wcn_load(w, agent, 1);
}

/** Buy-plank count of plank row k the logs and coins cover. */
static inline uint32_t wcn_planks_affordable(const World* w, uint32_t agent, int k) {
    uint32_t logs = w_inv_count(w, agent, WCN_PLANKS[k].logs), coins = w_inv_count(w, agent, WCN_OBJ_COINS) / WCN_PLANKS[k].price;
    return logs < coins ? logs : coins;
}

/** OpenRune SawmillOperatorScript buy: the count asked, capped at the logs held (0 = all), all paid at once or none. */
static inline void wcn_buy_planks(World* w, uint32_t agent, int k, uint32_t count) {
    w_close_modal(w, agent);
    const WcnPlank* p = &WCN_PLANKS[k];
    uint32_t afford = wcn_planks_affordable(w, agent, k);
    uint32_t n = count && count < afford ? count : afford;
    if (!n) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    w_inv_del(w, agent, WCN_OBJ_COINS, n * p->price);
    w_inv_del(w, agent, p->logs, n);
    if (!w_inv_add(w, agent, p->plank, n)) world_abort("wcn: planks did not fit where the logs were");
}

/** Buy-plank (op 3): OpenRune serves it across the counter within ap range 2. */
static inline void wcn_planks(World* w, uint32_t agent, const WorldTarget* t) {
    if (w_ap_far(w, agent, t, 2)) return;
    w->con->agents[agent].menu = WCN_MENU_PLANKS;
    w_open_modal(w, agent, WORLD_MODAL_BUILD);
}

/** Entry k of the BUILD modal is clickable now (the obs window mask). */
static inline int wcn_entry_ok(const World* w, uint32_t agent, int k) {
    const WcnAgent* ca = &w->con->agents[agent];
    const WcnHouse* h = &w->con->houses[agent];
    switch ((WcnMenu)ca->menu) {
        case WCN_MENU_FURNITURE: return k < wcn_hotspot(&h->rooms[ca->room], ca->slot)->opt_n && wcn_buildable(w, agent, wcn_opt(&h->rooms[ca->room], ca->slot, k));
        case WCN_MENU_ROOM: {
            if (k >= WCN_ROOM_COUNT) return 0;
            int level = w->agents[agent].p.current[OSRS_SKILL_CONSTRUCTION];
            int base = w->agents[agent].p.base[OSRS_SKILL_CONSTRUCTION];
            if (level < WCN_ROOMS[k].level || w_inv_count(w, agent, WCN_OBJ_COINS) < WCN_ROOMS[k].cost || h->n >= wcn_max_rooms(base) || h->n == WCN_ROOMS_MAX) return 0;
            for (int rot = 0; rot < 4; rot++) {
                WcnRoom r = {.type = (uint8_t)k, .rot = (uint8_t)rot, .x = ca->x, .y = ca->y};
                if (wcn_place_ok(w->con->ix, h, base, &r, ca->slot)) return 1;
            }
            return 0;
        }
        case WCN_MENU_PLACE: return k < WCN_PLACE_N;
        case WCN_MENU_REMOVE:
        case WCN_MENU_REMOVE_ROOM: return k == WCN_CONFIRM_NO || (k == WCN_CONFIRM_YES && wcn_can_remove(w, agent));
        case WCN_MENU_PLANKS: return k < WCN_PLANK_COUNT && wcn_planks_affordable(w, agent, k);
    }
    return 0;
}

/** A BUILD modal button: handle = window slot, tile = COUNT amount (0 all). */
static inline void wcn_modal(World* w, uint32_t agent, const WorldTarget* t) {
    WcnAgent* ca = &w->con->agents[agent];
    int k = (int)t->handle;
    if (!wcn_entry_ok(w, agent, k)) {
        w_close_modal(w, agent);
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    switch ((WcnMenu)ca->menu) {
        case WCN_MENU_FURNITURE: wcn_build_option(w, agent, k); return;
        case WCN_MENU_ROOM: wcn_room_pick(w, agent, k); return;
        case WCN_MENU_PLACE: wcn_place(w, agent, k); return;
        case WCN_MENU_REMOVE:
            if (k == WCN_CONFIRM_YES) wcn_remove_confirmed(w, agent);
            else w_close_modal(w, agent);
            return;
        case WCN_MENU_REMOVE_ROOM:
            if (k == WCN_CONFIRM_YES) wcn_remove_room(w, agent);
            else w_close_modal(w, agent);
            return;
        case WCN_MENU_PLANKS: wcn_buy_planks(w, agent, k, t->tile); return;
    }
}

/* ---- content hooks ---- */

static inline int world_construction_owns(uint16_t script) { return script >= WCN_SCRIPT_BASE && script < WCN_SCRIPT_END; }

static inline uint16_t world_construction_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    const WcnIndex* ix = w->con->ix;
    if (t->kind == WORLD_TARGET_IF) return t->type == WORLD_MODAL_BUILD ? WCN_S_MODAL : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_NPC)
        return (t->type == WCN_NPC_SAWMILL || t->type == 9140 || t->type == 9141) && t->op == 3 ? WCN_S_PLANKS : WORLD_SCRIPT_NONE;
    if (t->kind != WORLD_TARGET_LOC || trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->type == ix->portal_def) return t->op == 2 || t->op == 3 ? WCN_S_ENTER : WORLD_SCRIPT_NONE;
    if (t->type == ix->exit_def && t->op == 1) return WCN_S_EXIT;
    if (t->op != 5) return WORLD_SCRIPT_NONE;
    switch ((WcnRole)ix->role[t->type]) {
        case WCN_ROLE_HOTSPOT:
        case WCN_ROLE_DOOR: return WCN_S_BUILD;
        case WCN_ROLE_FURNITURE: return WCN_S_REMOVE;
        default: return WORLD_SCRIPT_NONE;
    }
}

static inline void world_construction_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    (void)arg;
    switch (script) {
        case WCN_S_ENTER: wcn_enter(w, agent, t); return;
        case WCN_S_EXIT:
            if (wcn_house_of(w->s, (uint32_t)w->agents[agent].p.x, (uint32_t)w->agents[agent].p.y) == (int)agent) wcn_exit(w, agent);
            return;
        case WCN_S_BUILD: wcn_build(w, agent, t); return;
        case WCN_S_REMOVE: wcn_remove(w, agent, t); return;
        case WCN_S_PLANKS: wcn_planks(w, agent, t); return;
        case WCN_S_MODAL: wcn_modal(w, agent, t); return;
        default: world_abort("wcn: unknown script");
    }
}

#endif
