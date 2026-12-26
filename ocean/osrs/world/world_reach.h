/* Builds the static walk components of world.bin (types and lookups in world_state.h): a step from an enterable tile
   (one some step enters) joins both ends, so a walk from an enterable tile never leaves its component in any graph whose
   steps are a subset of the map's.
   baked: the map as baked. A route window without extra steps (world_route_window) walks a subgraph of it.
   stripped: the map with the collision of every interactive loc placement removed, the superset for windows with extra
   steps. Live collision is rebuilt as this map plus the bits of live locs (world_collision_rebuild), so no live step leaves it.
   Built once per process. */
#ifndef OSRS_WORLD_REACH_H
#define OSRS_WORLD_REACH_H

#include "ocean/osrs/world/world_state.h"

typedef enum { OSRS_WORLD_REACH_BAKED, OSRS_WORLD_REACH_STRIPPED } OsrsWorldReachMode;

typedef struct {
    const OsrsWorldStatic* s;
    uint32_t *flag_ref, *step_ref, *flags, *uf;
    uint8_t* steps;
    uint32_t n_flags, n_steps, cap_flags, cap_steps;
} OsrsWorldReachBuild;

static inline void* osrs_world_reach_grow(void* p, uint32_t* cap, size_t unit) {
    *cap = *cap ? *cap * 2 : 4096;
    p = realloc(p, (size_t)*cap * unit);
    if (!p) world_abort("world reach allocation failed");
    return p;
}

static inline const uint32_t* osrs_world_reach_flag_line(const OsrsWorldReachBuild* b, uint32_t zone) {
    return b->flag_ref[zone] != WORLD_NONE32 ? b->flags + ((size_t)b->flag_ref[zone] << 6) : world_static_flag_line(b->s, zone);
}

static inline const uint8_t* osrs_world_reach_steps(const OsrsWorldReachBuild* b, uint32_t zone) {
    return b->step_ref[zone] != WORLD_NONE32 ? b->steps + ((size_t)b->step_ref[zone] << 6) : osrs_world_zone_steps(b->s, zone);
}

static inline uint32_t osrs_world_reach_flags(const OsrsWorldReachBuild* b, uint32_t x, uint32_t y, uint32_t plane) {
    return osrs_world_reach_flag_line(b, osrs_world_zone(b->s, x, y, plane))[osrs_world_zone_tile(x, y)];
}

static inline uint32_t osrs_world_reach_find(uint32_t* uf, uint32_t i) {
    while (uf[i] != i) i = uf[i] = uf[uf[i]];
    return i;
}

static inline void osrs_world_reach_union(uint32_t* uf, uint32_t a, uint32_t b) {
    a = osrs_world_reach_find(uf, a), b = osrs_world_reach_find(uf, b);
    if (a != b) uf[a > b ? a : b] = a < b ? a : b;
}

/** Builds the components of s in mode (transient memory ~60 MB). */
static inline void osrs_world_reach_map_build(OsrsWorldReachMap* m, const OsrsWorldStatic* s, OsrsWorldReachMode mode) {
    uint32_t zones = s->slot_count << 8;
    OsrsWorldReachBuild b = {.s = s};
    b.flag_ref = (uint32_t*)malloc((size_t)zones * sizeof(uint32_t));
    b.step_ref = (uint32_t*)malloc((size_t)zones * sizeof(uint32_t));
    if (!b.flag_ref || !b.step_ref) world_abort("world reach allocation failed");
    memset(b.flag_ref, 0xFF, (size_t)zones * sizeof(uint32_t));
    memset(b.step_ref, 0xFF, (size_t)zones * sizeof(uint32_t));
    for (uint32_t zone = 256; zone < zones && mode == OSRS_WORLD_REACH_STRIPPED; zone++) {
        uint32_t count;
        const OsrsWorldLoc* locs = osrs_world_zone_locs(s, zone, &count);
        for (uint32_t i = 0; i < count; i++) {
            uint32_t tile = world_zone_tile_packed(s, zone, locs[i].tile);
            uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), plane = osrs_world_tile_plane(tile);
            OsrsWorldLocCollision c = world_loc_def_collision(s, locs[i].def, locs[i].shape_angle);
            for (int k = 0; k < world_loc_collision_tiles(&c); k++) {
                uint32_t dx, dy, bits = world_loc_collision_tile(&c, k, &dx, &dy);
                uint32_t tz = osrs_world_zone(s, x + dx, y + dy, plane);
                if (tz >> 8 == OSRS_WORLD_VOID_SLOT) continue;
                if (b.flag_ref[tz] == WORLD_NONE32) {
                    if (b.n_flags == b.cap_flags) b.flags = (uint32_t*)osrs_world_reach_grow(b.flags, &b.cap_flags, 64 * sizeof(uint32_t));
                    memcpy(b.flags + ((size_t)b.n_flags << 6), world_static_flag_line(s, tz), 64 * sizeof(uint32_t));
                    b.flag_ref[tz] = b.n_flags++;
                }
                b.flags[(size_t)b.flag_ref[tz] << 6 | osrs_world_zone_tile(x + dx, y + dy)] &= ~bits;
            }
        }
    }
    for (uint32_t zone = 256; zone < zones; zone++) {
        if (b.flag_ref[zone] == WORLD_NONE32) continue;
        uint32_t origin = world_zone_tile_packed(s, zone, 0);
        uint32_t ox = osrs_world_tile_x(origin), oy = osrs_world_tile_y(origin), plane = osrs_world_tile_plane(origin);
        for (int zx = -1; zx <= 1; zx++)
            for (int zy = -1; zy <= 1; zy++) {
                uint32_t x0 = ox + (uint32_t)(zx * 8), y0 = oy + (uint32_t)(zy * 8), nz = osrs_world_zone(s, x0, y0, plane);
                if (nz >> 8 == OSRS_WORLD_VOID_SLOT || b.step_ref[nz] != WORLD_NONE32) continue;
                uint32_t window[10][10];
                for (uint32_t i = 0; i < 10; i++)
                    for (uint32_t j = 0; j < 10; j++) window[i][j] = osrs_world_reach_flags(&b, x0 - 1 + i, y0 - 1 + j, plane);
                if (b.n_steps == b.cap_steps) b.steps = (uint8_t*)osrs_world_reach_grow(b.steps, &b.cap_steps, 64);
                uint8_t* line = b.steps + ((size_t)b.n_steps << 6);
                osrs_world_zone_step_masks((const uint32_t(*)[10])window, line);
                const uint8_t* stat = osrs_world_zone_steps(s, nz);
                for (int t = 0; t < 64; t++) line[t] |= stat[t];
                b.step_ref[nz] = b.n_steps++;
            }
    }
    free(b.flags), free(b.flag_ref);
    b.flags = b.flag_ref = NULL;
    /* Tiles joined by a step either way. Local union-find per zone gives each zone's labels, a global one over
       (zone, label) joins them across zone lines. touched: tiles a step enters. */
    uint64_t* touched = (uint64_t*)calloc(zones, sizeof(uint64_t));
    uint8_t* label = (uint8_t*)calloc((size_t)zones << 6, 1);
    uint32_t* first = (uint32_t*)malloc(((size_t)zones + 1) * sizeof(uint32_t));
    if (!touched || !label || !first) world_abort("world reach allocation failed");
    for (uint32_t zone = 256; zone < zones; zone++) {
        const uint8_t* st = osrs_world_reach_steps(&b, zone);
        uint32_t origin = world_zone_tile_packed(s, zone, 0);
        uint32_t ox = osrs_world_tile_x(origin), oy = osrs_world_tile_y(origin), plane = osrs_world_tile_plane(origin);
        for (uint32_t t = 0; t < 64; t++) {
            if (!st[t]) continue;
            for (int d = 0; d < 8; d++) {
                if (!(st[t] >> d & 1)) continue;
                uint32_t x = ox + (t >> 3) + (uint32_t)OSRS_WORLD_STEP_DX[d], y = oy + (t & 7) + (uint32_t)OSRS_WORLD_STEP_DY[d];
                uint32_t nz = osrs_world_zone(s, x, y, plane);
                if (nz >> 8 != OSRS_WORLD_VOID_SLOT) touched[nz] |= 1ull << osrs_world_zone_tile(x, y);
            }
        }
    }
    uint32_t total = 0;
    for (uint32_t zone = 0; zone < 256; zone++) first[zone] = 0;
    for (uint32_t zone = 256; zone < zones; zone++) {
        first[zone] = total;
        if (!touched[zone]) continue;
        const uint8_t* st = osrs_world_reach_steps(&b, zone);
        uint32_t uf[64];
        for (uint32_t t = 0; t < 64; t++) uf[t] = t;
        for (uint32_t t = 0; t < 64; t++)
            for (int d = 0; d < 8 && (touched[zone] >> t & 1); d++) {
                if (!(st[t] >> d & 1)) continue;
                int tx = (int)(t >> 3) + OSRS_WORLD_STEP_DX[d], ty = (int)(t & 7) + OSRS_WORLD_STEP_DY[d];
                if (tx >= 0 && tx < 8 && ty >= 0 && ty < 8) osrs_world_reach_union(uf, t, (uint32_t)(tx << 3 | ty));
            }
        uint8_t* lab = label + ((size_t)zone << 6);
        uint8_t next = 0;
        for (uint32_t t = 0; t < 64; t++) {
            if (!(touched[zone] >> t & 1)) continue;
            uint32_t root = osrs_world_reach_find(uf, t);
            if (!lab[root]) lab[root] = ++next;
            lab[t] = lab[root];
        }
        total += next;
    }
    first[zones] = total;
    b.uf = (uint32_t*)malloc(((size_t)total + 1) * sizeof(uint32_t));
    if (!b.uf) world_abort("world reach allocation failed");
    for (uint32_t i = 0; i < total; i++) b.uf[i] = i;
    for (uint32_t zone = 256; zone < zones; zone++) {
        if (!touched[zone]) continue;
        const uint8_t* st = osrs_world_reach_steps(&b, zone);
        uint32_t origin = world_zone_tile_packed(s, zone, 0);
        uint32_t ox = osrs_world_tile_x(origin), oy = osrs_world_tile_y(origin), plane = osrs_world_tile_plane(origin);
        for (uint32_t t = 0; t < 64; t++)
            for (int d = 0; d < 8 && (touched[zone] >> t & 1); d++) {
                if (!(st[t] >> d & 1)) continue;
                int tx = (int)(t >> 3) + OSRS_WORLD_STEP_DX[d], ty = (int)(t & 7) + OSRS_WORLD_STEP_DY[d];
                if (tx >= 0 && tx < 8 && ty >= 0 && ty < 8) continue;
                uint32_t x = ox + (uint32_t)tx, y = oy + (uint32_t)ty, nz = osrs_world_zone(s, x, y, plane);
                if (nz >> 8 == OSRS_WORLD_VOID_SLOT) continue;
                osrs_world_reach_union(b.uf, first[zone] + label[(size_t)zone << 6 | t] - 1u,
                                       first[nz] + label[(size_t)nz << 6 | osrs_world_zone_tile(x, y)] - 1u);
            }
    }
    free(b.steps), free(b.step_ref);
    *m = (OsrsWorldReachMap){.enterable = touched, .zone_count = zones};
    uint32_t* id = (uint32_t*)calloc((size_t)total + 1, sizeof(uint32_t));
    m->zone_ref = (uint32_t*)malloc((size_t)zones * sizeof(uint32_t));
    if (!id || !m->zone_ref) world_abort("world reach allocation failed");
    uint32_t cap = 0;
    for (uint32_t zone = 0; zone < zones; zone++) {
        uint32_t line[64], uniform = 1, first_comp = 0;
        for (uint32_t t = 0; t < 64; t++) {
            uint8_t l = zone < 256 ? 0 : label[(size_t)zone << 6 | t];
            line[t] = 0;
            if (!l) continue;
            uint32_t root = osrs_world_reach_find(b.uf, first[zone] + l - 1u);
            if (!id[root]) id[root] = ++m->comp_count;
            line[t] = id[root];
            if (!first_comp) first_comp = line[t];
            uniform &= line[t] == first_comp;
        }
        if (uniform) {
            m->zone_ref[zone] = OSRS_WORLD_REACH_UNIFORM | first_comp;
            continue;
        }
        if (m->line_count == cap) m->pool = (uint32_t*)osrs_world_reach_grow(m->pool, &cap, 64 * sizeof(uint32_t));
        memcpy(m->pool + ((size_t)m->line_count << 6), line, sizeof(line));
        m->zone_ref[zone] = m->line_count++;
    }
    if (m->comp_count >= OSRS_WORLD_REACH_UNIFORM) world_abort("world reach: too many components");
    free(id), free(b.uf), free(label), free(first);
}

static inline OsrsWorldReach* osrs_world_reach_create(const OsrsWorldStatic* s) {
    OsrsWorldReach* r = (OsrsWorldReach*)calloc(1, sizeof(OsrsWorldReach));
    if (!r) world_abort("world reach allocation failed");
    osrs_world_reach_map_build(&r->baked, s, OSRS_WORLD_REACH_BAKED);
    osrs_world_reach_map_build(&r->stripped, s, OSRS_WORLD_REACH_STRIPPED);
    return r;
}

static inline void osrs_world_reach_free(OsrsWorldReach* r) {
    OsrsWorldReachMap* maps[2] = {&r->baked, &r->stripped};
    for (int i = 0; i < 2; i++) free(maps[i]->enterable), free(maps[i]->zone_ref), free(maps[i]->pool);
    free(r);
}

#endif
