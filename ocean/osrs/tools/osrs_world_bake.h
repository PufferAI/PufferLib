/* world subcommand of osrs_export.c: bakes world.bin (layout in ocean/osrs/world/world_static.h).
   Inputs: the cache, OpenRune server data (spawns, npc configs, area polygons) and Skretzo/shortest-path transport TSVs. */
#include "ocean/osrs/osrs_pathfinding.h"

typedef struct {
    uint8_t* rows;
    uint32_t row_size, count, cap;
    uint32_t* table;
    uint32_t table_cap;
} WbPool;

enum { WB_KEEP_PLACEMENTS = 1, WB_KEEP_DEF = 2 };

static uint32_t wb_pool_add(WbPool* p, const void* row) {
    if (p->count * 2 >= p->table_cap) {
        uint32_t cap = p->table_cap ? p->table_cap * 2 : 1u << 16;
        uint32_t* table = calloc(cap, sizeof(uint32_t));
        for (uint32_t i = 0; i < p->count; i++) {
            uint64_t h = osrs_world_fnv(OSRS_WORLD_FNV_SEED, p->rows + (size_t)i * p->row_size, p->row_size);
            uint32_t s = (uint32_t)h & (cap - 1);
            while (table[s]) s = (s + 1) & (cap - 1);
            table[s] = i + 1;
        }
        free(p->table);
        p->table = table, p->table_cap = cap;
    }
    uint64_t h = osrs_world_fnv(OSRS_WORLD_FNV_SEED, row, p->row_size);
    uint32_t s = (uint32_t)h & (p->table_cap - 1);
    for (; p->table[s]; s = (s + 1) & (p->table_cap - 1))
        if (memcmp(p->rows + (size_t)(p->table[s] - 1) * p->row_size, row, p->row_size) == 0) return p->table[s] - 1;
    if (p->count == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 4096;
        p->rows = realloc(p->rows, (size_t)p->cap * p->row_size);
    }
    memcpy(p->rows + (size_t)p->count * p->row_size, row, p->row_size);
    p->table[s] = p->count + 1;
    return p->count++;
}

typedef struct {
    char* data;
    size_t size;
} WbText;

static WbText wb_read_text(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "world: cannot open %s\n", path);
        abort();
    }
    fseek(f, 0, SEEK_END);
    WbText t = {.size = (size_t)ftell(f)};
    fseek(f, 0, SEEK_SET);
    t.data = malloc(t.size + 1);
    if (fread(t.data, 1, t.size, f) != t.size) abort();
    t.data[t.size] = 0;
    fclose(f);
    return t;
}

static char* wb_next_line(char** cursor) {
    char* line = *cursor;
    if (!*line) return NULL;
    char* end = strchr(line, '\n');
    if (end) {
        *end = 0;
        *cursor = end + 1;
    } else {
        *cursor = line + strlen(line);
    }
    size_t n = strlen(line);
    if (n && line[n - 1] == '\r') line[n - 1] = 0;
    return line;
}

static char* wb_trim(char* s) {
    while (*s == ' ' || *s == '\t') s++;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = 0;
    return s;
}

static int wb_key(const char* line, const char* key, const char** value) {
    size_t n = strlen(key);
    if (strncmp(line, key, n)) return 0;
    const char* p = line + n;
    while (*p == ' ') p++;
    if (*p != '=') return 0;
    p++;
    while (*p == ' ') p++;
    *value = p;
    return 1;
}

static char* wb_quoted(const char* value) {
    if (value[0] != '"') {
        fprintf(stderr, "world: expected a quoted string, got %s\n", value);
        abort();
    }
    const char* end = strchr(value + 1, '"');
    assert(end);
    return strndup(value + 1, (size_t)(end - value - 1));
}

static int wb_cmp_str(const void* a, const void* b) { return strcmp(*(char* const*)a, *(char* const*)b); }

static int wb_dir_files(const char* dir, const char* suffix, char*** out) {
    DIR* d = opendir(dir);
    if (!d) {
        fprintf(stderr, "world: cannot open dir %s\n", dir);
        abort();
    }
    int n = 0, cap = 0;
    char** names = NULL;
    for (struct dirent* e; (e = readdir(d));) {
        size_t len = strlen(e->d_name), sl = strlen(suffix);
        if (len <= sl || strcmp(e->d_name + len - sl, suffix)) continue;
        if (n == cap) names = realloc(names, sizeof(char*) * (size_t)(cap = cap ? cap * 2 : 64));
        names[n++] = strdup(e->d_name);
    }
    closedir(d);
    qsort(names, (size_t)n, sizeof(char*), wb_cmp_str);
    *out = names;
    return n;
}

typedef struct {
    char* name;
    int id;
} WbName;

static int wb_cmp_name(const void* a, const void* b) { return strcmp(((const WbName*)a)->name, ((const WbName*)b)->name); }

typedef struct {
    WbName* names;
    int count;
} WbNameIndex;

static WbNameIndex wb_name_index(const GamevalTable* t) {
    WbNameIndex ix = {calloc((size_t)t->limit, sizeof(WbName)), 0};
    for (int i = 0; i < t->limit; i++)
        if (t->names[i]) ix.names[ix.count++] = (WbName){t->names[i], i};
    qsort(ix.names, (size_t)ix.count, sizeof(WbName), wb_cmp_name);
    for (int i = 1; i < ix.count; i++)
        if (!strcmp(ix.names[i].name, ix.names[i - 1].name)) {
            fprintf(stderr, "world: duplicate gameval name %s (%d, %d)\n", ix.names[i].name, ix.names[i - 1].id, ix.names[i].id);
            abort();
        }
    return ix;
}

static int wb_name_find(const WbNameIndex* ix, const char* name) {
    WbName key = {(char*)name, 0};
    const WbName* hit = bsearch(&key, ix->names, (size_t)ix->count, sizeof(WbName), wb_cmp_name);
    return hit ? hit->id : -1;
}

typedef struct {
    int x, y;
} WbVertex;

typedef struct {
    WbVertex* v;
    int count;
    int min_x, min_y, max_x, max_y;
} WbPolygon;

typedef struct {
    char* name;
    char* id;
    int levels;
    WbPolygon* polygons;
    int polygon_count;
    char* includes[16];
    int include_count;
    char* excludes[16];
    int exclude_count;
} WbArea;

typedef struct {
    WbArea* areas;
    int count, cap;
} WbAreas;

static void wb_parse_ints(char** cursor, const char* first, int* out, int* n, int cap) {
    int depth = 0;
    const char* p = first;
    char* line = NULL;
    for (;;) {
        for (; *p; p++) {
            if (*p == '[') depth++;
            else if (*p == ']') {
                if (--depth == 0) return;
            } else if ((*p >= '0' && *p <= '9') || *p == '-') {
                char* end;
                long v = strtol(p, &end, 10);
                assert(*n < cap);
                out[(*n)++] = (int)v;
                p = end - 1;
            }
        }
        line = wb_next_line(cursor);
        assert(line);
        p = line;
    }
}

static void wb_parse_strings(char** cursor, const char* first, char** out, int* n, int cap) {
    int depth = 0;
    const char* p = first;
    for (;;) {
        for (; *p; p++) {
            if (*p == '[') depth++;
            else if (*p == ']') {
                if (--depth == 0) return;
            } else if (*p == '"') {
                const char* end = strchr(p + 1, '"');
                assert(end && *n < cap);
                out[(*n)++] = strndup(p + 1, (size_t)(end - p - 1));
                p = end;
            }
        }
        char* line = wb_next_line(cursor);
        assert(line);
        p = line;
    }
}

static void wb_load_area_file(WbAreas* areas, const char* path) {
    WbText t = wb_read_text(path);
    char* cursor = t.data;
    WbArea* a = NULL;
    static int ints[1 << 16];
    for (char* raw; (raw = wb_next_line(&cursor));) {
        char* line = wb_trim(raw);
        const char* v;
        if (!*line || line[0] == '#') continue;
        if (!strcmp(line, "[[area]]")) {
            if (areas->count == areas->cap)
                areas->areas = realloc(areas->areas, sizeof(WbArea) * (size_t)(areas->cap = areas->cap ? areas->cap * 2 : 64));
            a = &areas->areas[areas->count++];
            *a = (WbArea){0};
        } else if (!strcmp(line, "[[area.polygons]]")) {
            assert(a);
            a->polygons = realloc(a->polygons, sizeof(WbPolygon) * (size_t)(a->polygon_count + 1));
            a->polygons[a->polygon_count++] = (WbPolygon){0};
        } else if (wb_key(line, "name", &v)) {
            a->name = wb_quoted(v);
        } else if (wb_key(line, "area_id", &v)) {
            a->id = wb_quoted(v);
        } else if (wb_key(line, "levels", &v)) {
            int n = 0;
            wb_parse_ints(&cursor, v, ints, &n, 4);
            for (int i = 0; i < n; i++) a->levels |= 1 << ints[i];
        } else if (wb_key(line, "includes", &v)) {
            wb_parse_strings(&cursor, v, a->includes, &a->include_count, 16);
        } else if (wb_key(line, "excludes", &v)) {
            wb_parse_strings(&cursor, v, a->excludes, &a->exclude_count, 16);
        } else if (wb_key(line, "vertices", &v)) {
            assert(a && a->polygon_count);
            int n = 0;
            wb_parse_ints(&cursor, v, ints, &n, 1 << 16);
            assert(n >= 2 && n % 2 == 0);
            WbPolygon* poly = &a->polygons[a->polygon_count - 1];
            poly->count = n / 2;
            poly->v = malloc(sizeof(WbVertex) * (size_t)poly->count);
            poly->min_x = poly->min_y = INT_MAX, poly->max_x = poly->max_y = INT_MIN;
            for (int i = 0; i < poly->count; i++) {
                WbVertex p = {ints[2 * i], ints[2 * i + 1]};
                poly->v[i] = p;
                poly->min_x = p.x < poly->min_x ? p.x : poly->min_x, poly->max_x = p.x > poly->max_x ? p.x : poly->max_x;
                poly->min_y = p.y < poly->min_y ? p.y : poly->min_y, poly->max_y = p.y > poly->max_y ? p.y : poly->max_y;
            }
        } else {
            fprintf(stderr, "world: %s: unknown area line '%s'\n", path, line);
            abort();
        }
    }
    free(t.data);
}

static void wb_mark(uint8_t* tiles, int ox, int oy, int x, int y) {
    if (x >= ox && y >= oy && x < ox + 64 && y < oy + 64) tiles[(x - ox) * 64 + (y - oy)] = 1;
}

static void wb_stroke(uint8_t* tiles, int ox, int oy, WbVertex a, WbVertex b) {
    int dx = abs(b.x - a.x), dy = abs(b.y - a.y);
    int sx = (b.x > a.x) - (b.x < a.x), sy = (b.y > a.y) - (b.y < a.y);
    int x = a.x, y = a.y, err = dx - dy;
    for (;;) {
        wb_mark(tiles, ox, oy, x, y);
        if (x == b.x && y == b.y) return;
        int e2 = err * 2;
        if (e2 > -dy) err -= dy, x += sx;
        if (e2 < dx) err += dx, y += sy;
    }
}

typedef struct {
    float x;
    float inv_slope;
    int y_min, y_max, winding;
} WbEdge;

static int wb_cmp_edge_x(const void* a, const void* b) {
    float x = ((const WbEdge*)a)->x, y = ((const WbEdge*)b)->x;
    return (x > y) - (x < y);
}

/* OpenRune PolygonMapSquareBuilder: non-zero winding scanline fill with ceil/floor spans, plus the stroked
   outline, so every vertex and edge tile is inside. Rasterised over the whole polygon instead of per clipped
   map square, which only differs where a diagonal edge crosses a square border (OpenRune rounds the clip). */
static void wb_polygon_tiles(const WbPolygon* poly, int ox, int oy, uint8_t* tiles) {
    if (poly->max_x < ox || poly->min_x >= ox + 64 || poly->max_y < oy || poly->min_y >= oy + 64) return;
    if (poly->count == 1) {
        wb_mark(tiles, ox, oy, poly->v[0].x, poly->v[0].y);
        return;
    }
    WbEdge* edges = malloc(sizeof(WbEdge) * (size_t)poly->count);
    WbEdge* active = malloc(sizeof(WbEdge) * (size_t)poly->count);
    int ne = 0;
    for (int i = 0; i < poly->count; i++) {
        WbVertex a = poly->v[i], b = poly->v[(i + 1) % poly->count];
        if (a.y == b.y) continue;
        WbEdge e = {.inv_slope = (float)(b.x - a.x) / (float)(b.y - a.y)};
        if (a.y < b.y) e.y_min = a.y, e.y_max = b.y - 1, e.x = (float)a.x, e.winding = 1;
        else e.y_min = b.y, e.y_max = a.y - 1, e.x = (float)b.x, e.winding = -1;
        edges[ne++] = e;
    }
    for (int y = oy; y < oy + 64; y++) {
        int na = 0;
        for (int i = 0; i < ne; i++)
            if (y >= edges[i].y_min && y <= edges[i].y_max) {
                active[na] = edges[i];
                active[na].x = edges[i].x + edges[i].inv_slope * (float)(y - edges[i].y_min);
                na++;
            }
        qsort(active, (size_t)na, sizeof(WbEdge), wb_cmp_edge_x);
        int winding = 0;
        float prev = 0;
        for (int i = 0; i < na; i++) {
            if (winding)
                for (int x = (int)ceilf(prev); x <= (int)floorf(active[i].x); x++) wb_mark(tiles, ox, oy, x, y);
            winding += active[i].winding;
            prev = active[i].x;
        }
    }
    for (int i = 0; i < poly->count; i++) wb_stroke(tiles, ox, oy, poly->v[i], poly->v[(i + 1) % poly->count]);
    free(edges);
    free(active);
}

static void wb_area_tiles(const WbArea* a, int ox, int oy, uint8_t* tiles) {
    for (int i = 0; i < a->polygon_count; i++) wb_polygon_tiles(&a->polygons[i], ox, oy, tiles);
}

static const WbArea* wb_area_by_id(const WbAreas* areas, const char* id) {
    for (int i = 0; i < areas->count; i++)
        if (!strcmp(areas->areas[i].id, id)) return &areas->areas[i];
    fprintf(stderr, "world: no area %s\n", id);
    abort();
}

static int wb_inzone(int x, int y, int mx0, int my0, int lx0, int ly0, int mx1, int my1, int lx1, int ly1) {
    return x >= mx0 * 64 + lx0 && x <= mx1 * 64 + lx1 && y >= my0 * 64 + ly0 && y <= my1 * 64 + ly1;
}

/* osrs-dumps script/[proc,wilderness_level].cs2 (client, every inzone spans levels 0..3); scale(a,b,c) = a*c/b. */
static int wb_wilderness_level(int x, int y) {
    if (wb_inzone(x, y, 52, 62, 0, 0, 54, 64, 63, 63) && !wb_inzone(x, y, 53, 63, 21, 21, 53, 63, 42, 42)) return 5;
    if (wb_inzone(x, y, 46, 55, 0, 0, 52, 67, 63, 63)) return (y - 55 * 64) / 8 + 1;
    if (wb_inzone(x, y, 47, 158, 0, 0, 47, 158, 63, 63)) return (y - 155 * 64) / 8 - 1;
    if (wb_inzone(x, y, 51, 159, 0, 0, 51, 159, 63, 63)) return 35;
    if (wb_inzone(x, y, 53, 159, 0, 0, 53, 159, 63, 63)) return 35;
    if (wb_inzone(x, y, 52, 161, 0, 0, 52, 161, 63, 63)) return 40;
    if (wb_inzone(x, y, 27, 180, 0, 0, 27, 180, 63, 63)) return 21;
    if (wb_inzone(x, y, 29, 180, 0, 0, 29, 180, 63, 63)) return 21;
    if (wb_inzone(x, y, 25, 180, 0, 0, 25, 180, 63, 63)) return 29;
    if (wb_inzone(x, y, 52, 160, 0, 0, 52, 160, 63, 63)) return 33 + (y % 64 - 6) * 7 / 50;
    if (wb_inzone(x, y, 46, 155, 0, 0, 53, 169, 63, 63)) return (y - 155 * 64) / 8 + 1;
    return 0;
}

typedef struct {
    const WbArea* wild[16];
    int wild_count;
    const WbArea* wild_excluded[16];
    int wild_excluded_count;
    const WbArea* multi[256];
    int multi_singles_plus[256];
    int multi_count;
} WbAreaSet;

static WbAreaSet wb_area_set(const WbAreas* areas) {
    WbAreaSet s = {0};
    const WbArea* wild = wb_area_by_id(areas, "area.wilderness");
    s.wild[s.wild_count++] = wild;
    s.wild[s.wild_count++] = wb_area_by_id(areas, "area.revenant_caves");
    for (int i = 0; i < wild->include_count; i++) s.wild[s.wild_count++] = wb_area_by_id(areas, wild->includes[i]);
    for (int i = 0; i < wild->exclude_count; i++) s.wild_excluded[s.wild_excluded_count++] = wb_area_by_id(areas, wild->excludes[i]);
    for (int i = 0; i < areas->count; i++) {
        const WbArea* a = &areas->areas[i];
        if (strcmp(a->id, "area.multiway")) continue;
        assert(s.multi_count < 256);
        s.multi_singles_plus[s.multi_count] = strstr(a->name, "singles-plus") != NULL;
        s.multi[s.multi_count++] = a;
    }
    return s;
}

/* Area value of every tile of one square-plane, [lx*64+ly]. */
static void wb_square_areas(const WbAreaSet* s, int ox, int oy, int plane, uint16_t* out) {
    static uint8_t wild[4096], excluded[4096], multi[4096], singles[4096], tmp[4096];
    memset(wild, 0, sizeof(wild)), memset(excluded, 0, sizeof(excluded));
    memset(multi, 0, sizeof(multi)), memset(singles, 0, sizeof(singles));
    for (int i = 0; i < s->wild_count; i++)
        if (s->wild[i]->levels >> plane & 1) wb_area_tiles(s->wild[i], ox, oy, wild);
    for (int i = 0; i < s->wild_excluded_count; i++)
        if (s->wild_excluded[i]->levels >> plane & 1) wb_area_tiles(s->wild_excluded[i], ox, oy, excluded);
    for (int i = 0; i < s->multi_count; i++) {
        if (!(s->multi[i]->levels >> plane & 1)) continue;
        memset(tmp, 0, sizeof(tmp));
        wb_area_tiles(s->multi[i], ox, oy, tmp);
        uint8_t* dst = s->multi_singles_plus[i] ? singles : multi;
        for (int t = 0; t < 4096; t++) dst[t] |= tmp[t];
    }
    for (int lx = 0; lx < 64; lx++)
        for (int ly = 0; ly < 64; ly++) {
            int t = lx * 64 + ly;
            uint16_t v = 0;
            if (wild[t] && !excluded[t]) {
                int level = wb_wilderness_level(ox + lx, oy + ly);
                assert(level >= 0 && level <= 255);
                v |= (uint16_t)(OSRS_WORLD_AREA_WILDERNESS | (uint32_t)level);
            }
            if (multi[t]) v |= OSRS_WORLD_AREA_MULTI;
            if (singles[t]) v |= OSRS_WORLD_AREA_SINGLES_PLUS;
            out[t] = v;
        }
}

typedef struct {
    uint32_t zone;
    uint32_t tile;
    uint32_t cache_id;
    uint32_t order;
    uint8_t zone_tile, shape_angle;
} WbLoc;

static int wb_cmp_loc(const void* a, const void* b) {
    const WbLoc *x = a, *y = b;
    if (x->zone != y->zone) return x->zone < y->zone ? -1 : 1;
    if (x->zone_tile != y->zone_tile) return x->zone_tile < y->zone_tile ? -1 : 1;
    return x->order < y->order ? -1 : x->order > y->order;
}

typedef struct {
    uint32_t zone;
    uint32_t tile;
    uint32_t npc;
    uint32_t order;
    uint16_t respawn;
    uint8_t wander, move;
} WbSpawn;

static int wb_cmp_spawn(const void* a, const void* b) {
    const WbSpawn *x = a, *y = b;
    if (x->zone != y->zone) return x->zone < y->zone ? -1 : 1;
    return x->order < y->order ? -1 : x->order > y->order;
}

typedef enum { WB_OWNER_LOC, WB_OWNER_SPAWN } WbOwnerKind;

typedef struct {
    WbOwnerKind kind;
    uint32_t owner;
    uint32_t order;
    OsrsWorldEdge edge;
} WbEdge2;

static int wb_cmp_edge(const void* a, const void* b) {
    const WbEdge2 *x = a, *y = b;
    if (x->kind != y->kind) return x->kind < y->kind ? -1 : 1;
    if (x->owner != y->owner) return x->owner < y->owner ? -1 : 1;
    return x->order < y->order ? -1 : x->order > y->order;
}

typedef struct {
    char** items;
    int count, cap;
} WbStrings;

static int wb_strings_add(WbStrings* s, const char* v) {
    if (s->count == s->cap) s->items = realloc(s->items, sizeof(char*) * (size_t)(s->cap = s->cap ? s->cap * 2 : 1024));
    s->items[s->count] = strdup(v);
    return s->count++;
}

typedef struct {
    int id, x, y, plane, hits;
} WbLocDrop;

typedef struct {
    OsrsCache* cache;
    Defs defs;
    CacheGroup npc_files;
    int slot_count;
    uint16_t region_slot[65536];
    uint16_t* slot_region;
    uint32_t *zone_step_ref, *zone_flag_ref;
    uint16_t* zone_area_ref;
    uint64_t* terrain;
    WbPool steps, flags, areas;
    WbLoc* locs;
    int loc_count, loc_cap, locs_dropped_below_bridge;
    WbSpawn* spawns;
    int spawn_count;
    WbEdge2* edges;
    int edge_count, edge_cap;
    WbStrings ops;
    WbStrings reqs;
    uint8_t* keep;
    int keep_limit;
    WbLocDrop* drops;
    int drop_count;
    OsrsWorldObjSpawn* objs;
    int obj_count;
} WorldBake;

static uint32_t wb_flags_at(const WorldBake* b, int x, int y, int plane) {
    if (x < 0 || y < 0 || x >= 16384 || y >= 16384) return OSRS_WORLD_UNALLOCATED;
    uint32_t slot = b->region_slot[(x >> 6) << 8 | (y >> 6)];
    uint32_t zone = slot << 8 | (uint32_t)plane << 6 | (uint32_t)(x >> 3 & 7) << 3 | (uint32_t)(y >> 3 & 7);
    return ((const uint32_t*)b->flags.rows)[(size_t)b->zone_flag_ref[zone] * 64 + osrs_world_zone_tile((uint32_t)x, (uint32_t)y)];
}

/* Tile has a floor: an underlay or overlay on the plane that renders there (a bridge tile shows the plane above). */
static int wb_terrain_at(const WorldBake* b, int x, int y, int plane) {
    if (x < 0 || y < 0 || x >= 16384 || y >= 16384 || plane < 0 || plane > 3) return 0;
    uint32_t slot = b->region_slot[(x >> 6) << 8 | (y >> 6)];
    return (int)(b->terrain[((size_t)slot * 4 + (size_t)plane) * 64 + (size_t)(x & 63)] >> (y & 63) & 1);
}

static uint8_t wb_step_at(const WorldBake* b, int x, int y, int plane) {
    if (x < 0 || y < 0 || x >= 16384 || y >= 16384 || plane < 0 || plane > 3) return 0;
    uint32_t slot = b->region_slot[(x >> 6) << 8 | (y >> 6)];
    uint32_t zone = slot << 8 | (uint32_t)plane << 6 | (uint32_t)(x >> 3 & 7) << 3 | (uint32_t)(y >> 3 & 7);
    return b->steps.rows[(size_t)b->zone_step_ref[zone] * 64 + osrs_world_zone_tile((uint32_t)x, (uint32_t)y)];
}

static const NpcDef* wb_npc_def(WorldBake* b, int id, NpcDef* out) {
    const CacheFile* f = cache_group_file(&b->npc_files, id);
    if (!f) return NULL;
    *out = npc_decode(f);
    return out;
}

static void wb_square(WorldBake* b, const WbAreaSet* areas, int rx, int ry, uint32_t slot) {
    MapGrid g = map_load(b->cache, rx - 1, ry - 1, rx + 1, ry + 1);
    int kept_locs = 0;
    for (int i = 0; i < g.loc_count; i++) {
        const MapLoc* l = &g.locs[i];
        int x = g.base_x + l->x, y = g.base_y + l->y, drop = 0;
        for (int d = 0; d < b->drop_count; d++) {
            WbLocDrop* r = &b->drops[d];
            if (r->id != l->id || r->x != x || r->y != y || r->plane != l->plane) continue;
            drop = 1;
            r->hits += l->x >= 64 && l->x < 128 && l->y >= 64 && l->y < 128;
        }
        if (!drop) g.locs[kept_locs++] = *l;
    }
    g.loc_count = kept_locs;
    int* flags = build_collision(&b->defs, &g);
    static uint32_t window[10][10];
    static uint32_t zone_flags[64];
    static uint8_t zone_steps[64];
    static uint16_t square_area[4096], zone_area[64];
    /* rsmod GameMapDecoder putMaps/putLocs: a zone's collision exists once a tile of it has map flags (floor, rule; a LINK_BELOW tile
       one level down) or loc collision; every tile of any other zone reads CollisionFlagMap.DEFAULT_COLLISION_FLAG, blocked. */
    static uint8_t allocated[MAP_PLANES][24][24];
    memset(allocated, 0, sizeof(allocated));
    for (int plane = 0; plane < MAP_PLANES; plane++)
        for (int x = 0; x < g.width; x++)
            for (int y = 0; y < g.height; y++) {
                int t = map_tile(&g, plane, x, y), level = g.settings[t] & 2 ? plane - 1 : plane;
                if ((g.settings[t] & 7 || g.underlays[t] || g.overlays[t]) && level >= 0) allocated[level][x >> 3][y >> 3] = 1;
                if (flags[t]) allocated[plane][x >> 3][y >> 3] = 1;
            }
    for (int plane = 0; plane < MAP_PLANES; plane++)
        for (int x = 0; x < g.width; x++)
            for (int y = 0; y < g.height; y++) {
                int t = map_tile(&g, plane, x, y);
                if (g.settings[t] & 4) flags[t] = (int)((uint32_t)flags[t] | OSRS_WORLD_ROOF);
            }
    for (int plane = 0; plane < MAP_PLANES; plane++) {
        wb_square_areas(areas, rx * 64, ry * 64, plane, square_area);
        for (int zx = 0; zx < 8; zx++)
            for (int zy = 0; zy < 8; zy++) {
                for (int wx = 0; wx < 10; wx++)
                    for (int wy = 0; wy < 10; wy++) {
                        int gx = 64 + zx * 8 + wx - 1, gy = 64 + zy * 8 + wy - 1;
                        int t = map_tile(&g, plane, gx, gy);
                        window[wx][wy] = g.present[map_tile(&g, 0, gx, gy)] && allocated[plane][gx >> 3][gy >> 3] ? (uint32_t)flags[t] : OSRS_WORLD_UNALLOCATED;
                    }
                for (int x = 0; x < 8; x++)
                    for (int y = 0; y < 8; y++) {
                        zone_flags[x << 3 | y] = window[x + 1][y + 1];
                        zone_area[x << 3 | y] = square_area[(zx * 8 + x) * 64 + zy * 8 + y];
                    }
                osrs_world_zone_step_masks((const uint32_t(*)[10])window, zone_steps);
                uint32_t zone = slot << 8 | (uint32_t)plane << 6 | (uint32_t)zx << 3 | (uint32_t)zy;
                b->zone_flag_ref[zone] = wb_pool_add(&b->flags, zone_flags);
                b->zone_step_ref[zone] = wb_pool_add(&b->steps, zone_steps);
                uint32_t area_ref = wb_pool_add(&b->areas, zone_area);
                assert(area_ref < 65536);
                b->zone_area_ref[zone] = (uint16_t)area_ref;
            }
    }
    for (int plane = 0; plane < MAP_PLANES; plane++)
        for (int x = 0; x < 64; x++)
            for (int y = 0; y < 64; y++) {
                int src = plane + (g.settings[map_tile(&g, 1, 64 + x, 64 + y)] & 2 ? 1 : 0);
                if (src >= MAP_PLANES) continue;
                int t = map_tile(&g, src, 64 + x, 64 + y);
                if (g.underlays[t] || g.overlays[t]) b->terrain[((size_t)slot * 4 + (size_t)plane) * 64 + (size_t)x] |= 1ull << y;
            }
    for (int i = 0; i < g.loc_count; i++) {
        const MapLoc* l = &g.locs[i];
        if (l->x < 64 || l->x >= 128 || l->y < 64 || l->y >= 128) continue;
        const LocDef* def = defs_loc(&b->defs, l->id);
        int has_op = 0;
        for (int k = 0; k < 5; k++) has_op |= def->ops[k] != NULL;
        if (!has_op && !def->multi_count && !(l->id < b->keep_limit && b->keep[l->id] == WB_KEEP_PLACEMENTS)) continue;
        int plane = map_loc_plane(&g, l);
        if (plane < 0) {
            b->locs_dropped_below_bridge++;
            continue;
        }
        uint32_t x = (uint32_t)(g.base_x + l->x), y = (uint32_t)(g.base_y + l->y);
        if (b->loc_count == b->loc_cap) b->locs = realloc(b->locs, sizeof(WbLoc) * (size_t)(b->loc_cap = b->loc_cap ? b->loc_cap * 2 : 65536));
        b->locs[b->loc_count] = (WbLoc){
            .zone = slot << 8 | (uint32_t)plane << 6 | (x >> 3 & 7) << 3 | (y >> 3 & 7),
            .tile = osrs_world_pack_tile(x, y, (uint32_t)plane),
            .cache_id = (uint32_t)l->id,
            .order = (uint32_t)b->loc_count,
            .zone_tile = (uint8_t)osrs_world_zone_tile(x, y),
            .shape_angle = (uint8_t)(l->type << 2 | l->rotation),
        };
        b->loc_count++;
    }
    free(flags);
    map_free(&g);
}

static int wb_split_tabs(char* line, char** cols, int cap) {
    int n = 0;
    for (char* p = line;;) {
        assert(n < cap);
        cols[n++] = p;
        char* tab = strchr(p, '\t');
        if (!tab) return n;
        *tab = 0;
        p = tab + 1;
    }
}

static void wb_set_once(int* values, int* set, int id, int v) {
    if (set[id] && values[id] != v) {
        fprintf(stderr, "world: npcs.toml gives npc %d conflicting values %d and %d\n", id, values[id], v);
        abort();
    }
    values[id] = v, set[id] = 1;
}

typedef enum { WB_SOURCE_DEFAULT, WB_SOURCE_OPENRUNE, WB_SOURCE_WIKI, WB_SOURCE_LOSTCITY, WB_SOURCE_WORLD, WB_SOURCE_COUNT } WbValueSource;

static const char* const WB_MOVE_NAMES[OSRS_WORLD_MOVE_COUNT][2] = {{"Normal", "normal"},     {"Blocked", "blocked"}, {"BlockedNormal", "blocked+normal"},
                                                                  {"Indoors", "indoors"},   {"Outdoors", "outdoors"}, {"NoMove", "nomove"},
                                                                  {"PassThru", "passthru"}};

/* The OsrsWorldMove of an OpenRune moveRestrict or a LostCity moverestrict value. */
static int wb_move_class(const char* v) {
    for (int k = 0; k < OSRS_WORLD_MOVE_COUNT; k++)
        if (!strcmp(v, WB_MOVE_NAMES[k][0]) || !strcmp(v, WB_MOVE_NAMES[k][1])) return k;
    fprintf(stderr, "world: unknown move restriction '%s'\n", v);
    abort();
}

/* One OpenRune npc config toml: wanderRange, moveRestrict (NoMove also wander 0) and respawnRate of every [[npc]] block. */
static void wb_load_npc_toml(const char* path, const WbNameIndex* ix, int* wander, int* wander_set, int* respawn, int* respawn_set, int* move,
    int* move_set) {
    WbText t = wb_read_text(path);
    char* cursor = t.data;
    int current = -1, in_sub = 1;
    for (char* raw; (raw = wb_next_line(&cursor));) {
        char* line = wb_trim(raw);
        const char* v;
        if (!strcmp(line, "[[npc]]")) current = -1, in_sub = 0;
        else if (line[0] == '[') in_sub = 1;
        else if (in_sub) continue;
        else if (wb_key(line, "id", &v)) {
            char* name = wb_quoted(v);
            assert(!strncmp(name, "npc.", 4));
            current = wb_name_find(ix, name + 4);
            if (current < 0) fprintf(stderr, "world: %s: config for unknown npc %s (ignored)\n", path, name);
            free(name);
        } else if (current >= 0 && wb_key(line, "wanderRange", &v)) {
            wb_set_once(wander, wander_set, current, atoi(v));
        } else if (current >= 0 && wb_key(line, "respawnRate", &v)) {
            wb_set_once(respawn, respawn_set, current, atoi(v));
        } else if (current >= 0 && wb_key(line, "moveRestrict", &v)) {
            char* m = wb_quoted(v);
            int k = wb_move_class(m);
            free(m);
            wb_set_once(move, move_set, current, k);
            if (k == OSRS_WORLD_MOVE_NOMOVE) wb_set_once(wander, wander_set, current, 0);
        }
    }
    free(t.data);
}

/* Match paths relative to the reference tree, not the contributor's checkout directory. */
static void wb_tree_files(const char* dir, size_t root_len, const char* suffix, const char* part, char*** paths, int* n, int* cap) {
    DIR* d = opendir(dir);
    if (!d) {
        fprintf(stderr, "world: cannot open dir %s\n", dir);
        abort();
    }
    int n_names = 0, cap_names = 0;
    char** names = NULL;
    for (struct dirent* e; (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        if (n_names == cap_names) names = realloc(names, sizeof(char*) * (size_t)(cap_names = cap_names ? cap_names * 2 : 64));
        names[n_names++] = strdup(e->d_name);
    }
    closedir(d);
    qsort(names, (size_t)n_names, sizeof(char*), wb_cmp_str);
    for (int i = 0; i < n_names; i++) {
        char path[4096];
        int written = snprintf(path, sizeof(path), "%s/%s", dir, names[i]);
        if (written < 0 || (size_t)written >= sizeof(path)) {
            fprintf(stderr, "world: cannot build config path %s/%s\n", dir, names[i]);
            abort();
        }
        struct stat st;
        if (stat(path, &st)) abort();
        size_t len = (size_t)written, sl = strlen(suffix);
        if (S_ISDIR(st.st_mode)) wb_tree_files(path, root_len, suffix, part, paths, n, cap);
        else if (S_ISREG(st.st_mode) && len > sl && !strcmp(path + len - sl, suffix) && strstr(path + root_len, part)) {
            if (*n == *cap) *paths = realloc(*paths, sizeof(char*) * (size_t)(*cap = *cap ? *cap * 2 : 64));
            (*paths)[(*n)++] = strdup(path);
        }
        free(names[i]);
    }
    free(names);
}

static int wb_config_files(const char* root, const char* suffix, const char* part, char*** paths) {
    int n = 0, cap = 0;
    *paths = NULL;
    wb_tree_files(root, strlen(root), suffix, part, paths, &n, &cap);
    if (!n) {
        fprintf(stderr, "world: no *%s files in %s directories under %s\n", suffix, part, root);
        abort();
    }
    return n;
}

/* LostCity npc config ([name] blocks): wanderrange (flags 1), moverestrict=nomove (flags 2) and any moverestrict (flags 4, its class in move). */
static void wb_load_lostcity_npc(const char* path, const WbNameIndex* ix, int* range, int* flags, int* move) {
    WbText t = wb_read_text(path);
    char* cursor = t.data;
    int current = -1;
    for (char* raw; (raw = wb_next_line(&cursor));) {
        char* line = wb_trim(raw);
        if (line[0] == '[') {
            char* end = strchr(line, ']');
            assert(end);
            *end = 0;
            current = wb_name_find(ix, line + 1);
        } else if (current >= 0 && !strncmp(line, "wanderrange=", 12)) {
            range[current] = atoi(line + 12), flags[current] |= 1;
        } else if (current >= 0 && !strncmp(line, "moverestrict=", 13)) {
            move[current] = wb_move_class(line + 13);
            flags[current] |= 4 | (move[current] == OSRS_WORLD_MOVE_NOMOVE ? 2 : 0);
        }
    }
    free(t.data);
}

/* Respawn truth order: wiki Infobox Monster `respawn` (fetch_wiki_npc_respawn.py), OpenRune npcs.toml and content pack configs
   `respawnRate`, rsmod NpcTypeBuilder.kt:235 default 100. Wander: OpenRune `wanderRange`/`moveRestrict` (npcs.toml and the content
   pack configs, e.g. generic-npcs bankers.toml: every banker NoMove), then LostCity's .npc configs (moverestrict=nomove as 0, else
   wanderrange: quest_upass upass.npc boulder_upass nomove), then every "Fishing spot" still unset as LostCity's moverestrict=nomove
   (skill_fishing/configs/fishing.npc: every fishing spot, the post-2004 spots LostCity lacks among them), rsmod :237 default 5. Move
   restriction: world_npc_moverestrict.tsv (gameval, LostCity class name, source), then OpenRune `moveRestrict`, then LostCity's moverestrict
   (ducks blocked: they swim), then NoMove for those fishing spots, else normal. A nomove row also zeroes the wander. */
static void wb_load_spawns(WorldBake* b, const char* openrune, const char* lostcity, const char* exclude_tsv, const char* respawn_tsv,
    const char* move_tsv, const char* restrict_tsv) {
    GamevalTable npc_names = gameval_load(b->cache, GAMEVAL_NPCS);
    WbNameIndex ix = wb_name_index(&npc_names);
    char path[4096];
    static int wander[65536], respawn[65536], wander_set[65536], respawn_set[65536], move[65536], move_set[65536];
    static uint8_t respawn_source[65536], wander_source[65536], move_source[65536];
    for (int i = 0; i < 65536; i++) wander[i] = 5, respawn[i] = 100;
    snprintf(path, sizeof(path), "%s/.data/raw-cache/server/npcs.toml", openrune);
    wb_load_npc_toml(path, &ix, wander, wander_set, respawn, respawn_set, move, move_set);
    char** packs;
    snprintf(path, sizeof(path), "%s/content", openrune);
    int n_packs = wb_config_files(path, ".toml", "/pack/src/main/resources/pack/configs/", &packs);
    for (int i = 0; i < n_packs; i++) wb_load_npc_toml(packs[i], &ix, wander, wander_set, respawn, respawn_set, move, move_set), free(packs[i]);
    free(packs);
    printf("world: npc configs from npcs.toml and %d content pack tomls\n", n_packs);
    for (int i = 0; i < 65536; i++)
        respawn_source[i] = respawn_set[i] ? WB_SOURCE_OPENRUNE : WB_SOURCE_DEFAULT, wander_source[i] = wander_set[i] ? WB_SOURCE_OPENRUNE : WB_SOURCE_DEFAULT,
        move_source[i] = move_set[i] ? WB_SOURCE_OPENRUNE : WB_SOURCE_DEFAULT;
    WbText wiki = wb_read_text(respawn_tsv);
    char* cursor = wiki.data;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        int id, ticks;
        if (sscanf(line, "%d\t%d", &id, &ticks) != 2 || id < 0 || id >= 65536 || ticks <= 0 || ticks >= 65536) {
            fprintf(stderr, "world: %s: bad respawn row '%s'\n", respawn_tsv, line);
            abort();
        }
        respawn[id] = ticks, respawn_source[id] = WB_SOURCE_WIKI;
    }
    free(wiki.data);
    static int lc_range[65536], lc_flags[65536], lc_move[65536];
    char** lc_files;
    int n_lc = wb_config_files(lostcity, ".npc", "/configs/", &lc_files);
    for (int i = 0; i < n_lc; i++) wb_load_lostcity_npc(lc_files[i], &ix, lc_range, lc_flags, lc_move), free(lc_files[i]);
    free(lc_files);
    for (int i = 0; i < 65536; i++) {
        NpcDef d;
        if (!move_set[i] && (lc_flags[i] & 4)) move[i] = lc_move[i], move_source[i] = WB_SOURCE_LOSTCITY;
        if (wander_set[i]) continue;
        if (lc_flags[i] & 3) wander[i] = lc_flags[i] & 2 ? 0 : lc_range[i], wander_source[i] = WB_SOURCE_LOSTCITY;
        else if (wb_npc_def(b, i, &d) && d.name && !strcmp(d.name, "Fishing spot")) {
            wander[i] = 0, wander_source[i] = WB_SOURCE_LOSTCITY;
            if (move_source[i] == WB_SOURCE_DEFAULT) move[i] = OSRS_WORLD_MOVE_NOMOVE, move_source[i] = WB_SOURCE_LOSTCITY;
        }
    }
    WbText rs = wb_read_text(restrict_tsv);
    cursor = rs.data;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[3];
        int id;
        if (wb_split_tabs(line, cols, 3) != 3 || (id = wb_name_find(&ix, cols[0])) < 0) {
            fprintf(stderr, "world: %s: bad move restriction row '%s'\n", restrict_tsv, line);
            abort();
        }
        move[id] = wb_move_class(cols[1]), move_source[id] = WB_SOURCE_WORLD;
        if (move[id] == OSRS_WORLD_MOVE_NOMOVE) wander[id] = 0, wander_source[id] = WB_SOURCE_WORLD;
    }
    free(rs.data);

    WbText ex = wb_read_text(exclude_tsv);
    char* excluded[1024];
    int excluded_mx[1024], excluded_my[1024], excluded_count = 0, excluded_used[1024] = {0};
    cursor = ex.data;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[3];
        if (wb_split_tabs(line, cols, 3) != 3 || excluded_count == 1024) {
            fprintf(stderr, "world: %s: bad exclusion row '%s'\n", exclude_tsv, line);
            abort();
        }
        excluded[excluded_count] = strdup(cols[0]);
        excluded_mx[excluded_count] = excluded_my[excluded_count] = -1;
        if (strcmp(cols[1], "*") && sscanf(cols[1], "%d_%d", &excluded_mx[excluded_count], &excluded_my[excluded_count]) != 2) abort();
        excluded_count++;
    }

    char** files;
    snprintf(path, sizeof(path), "%s/.data/raw-cache/map/npcs", openrune);
    int nfiles = wb_dir_files(path, ".toml", &files);
    int cap = 32768, unresolved = 0, excluded_spawns = 0, respawn_used[WB_SOURCE_COUNT] = {0}, wander_used[WB_SOURCE_COUNT] = {0};
    b->spawns = malloc(sizeof(WbSpawn) * (size_t)cap);
    for (int f = 0; f < nfiles; f++) {
        char file[4096];
        snprintf(file, sizeof(file), "%s/%s", path, files[f]);
        WbText st = wb_read_text(file);
        cursor = st.data;
        char* name = NULL;
        for (char* raw; (raw = wb_next_line(&cursor));) {
            char* line = wb_trim(raw);
            const char* v;
            if (!*line || line[0] == '#' || !strcmp(line, "[[spawn]]")) continue;
            if (wb_key(line, "npc", &v)) {
                free(name);
                name = wb_quoted(v);
                assert(!strncmp(name, "npc.", 4));
                continue;
            }
            if (!wb_key(line, "coords", &v)) {
                fprintf(stderr, "world: %s: unknown spawn line '%s'\n", file, line);
                abort();
            }
            assert(name);
            int level, mx, my, lx, ly;
            char* coords = wb_quoted(v);
            if (sscanf(coords, "%d_%d_%d_%d_%d", &level, &mx, &my, &lx, &ly) != 5) abort();
            free(coords);
            int skip = 0;
            for (int e = 0; e < excluded_count; e++)
                if (!strcmp(excluded[e], name + 4) && (excluded_mx[e] < 0 || (excluded_mx[e] == mx && excluded_my[e] == my)))
                    skip = 1, excluded_used[e] = 1;
            if (skip) {
                excluded_spawns++;
                continue;
            }
            int id = wb_name_find(&ix, name + 4);
            if (id < 0) {
                fprintf(stderr, "world: UNRESOLVED npc %s at %d_%d_%d_%d_%d (%s)\n", name, level, mx, my, lx, ly, files[f]);
                unresolved++;
                continue;
            }
            uint32_t x = (uint32_t)(mx * 64 + lx), y = (uint32_t)(my * 64 + ly);
            uint32_t slot = b->region_slot[mx << 8 | my];
            if (slot == OSRS_WORLD_VOID_SLOT) {
                fprintf(stderr, "world: UNRESOLVED npc %s spawns in absent square %d_%d (%s)\n", name, mx, my, files[f]);
                unresolved++;
                continue;
            }
            assert(id < 65536 && level >= 0 && level < 4 && b->spawn_count < cap);
            b->spawns[b->spawn_count] = (WbSpawn){
                .zone = slot << 8 | (uint32_t)level << 6 | (x >> 3 & 7) << 3 | (y >> 3 & 7),
                .tile = osrs_world_pack_tile(x, y, (uint32_t)level),
                .npc = (uint32_t)id,
                .order = (uint32_t)b->spawn_count,
                .respawn = (uint16_t)respawn[id],
                .wander = (uint8_t)wander[id],
                .move = (uint8_t)move[id],
            };
            b->spawn_count++;
            respawn_used[respawn_source[id]]++, wander_used[wander_source[id]]++;
        }
        free(name);
        free(st.data);
    }
    for (int e = 0; e < excluded_count; e++)
        if (!excluded_used[e]) {
            fprintf(stderr, "world: excluded npc %s matches no spawn\n", excluded[e]);
            unresolved++;
        }
    printf("world: npc spawns %d kept, %d excluded by world_npc_exclude.tsv, %d unresolved\n", b->spawn_count, excluded_spawns, unresolved);
    printf("world: npc spawn respawn from wiki %d, openrune %d, rsmod default %d; wander from wiki 0 (no infobox field), openrune %d, lostcity %d, rsmod default %d\n",
        respawn_used[WB_SOURCE_WIKI], respawn_used[WB_SOURCE_OPENRUNE], respawn_used[WB_SOURCE_DEFAULT], wander_used[WB_SOURCE_OPENRUNE],
        wander_used[WB_SOURCE_LOSTCITY], wander_used[WB_SOURCE_DEFAULT]);
    if (unresolved) {
        fprintf(stderr, "world: %d unresolved npc spawn names, failing\n", unresolved);
        exit(1);
    }
    static int type_spawns[65536];
    int move_types[OSRS_WORLD_MOVE_COUNT] = {0}, move_spawns[OSRS_WORLD_MOVE_COUNT] = {0};
    for (int i = 0; i < b->spawn_count; i++) type_spawns[b->spawns[i].npc]++, move_spawns[b->spawns[i].move]++;
    for (int i = 0; i < 65536; i++) {
        if (!type_spawns[i]) continue;
        move_types[move[i]]++;
        NpcDef d;
        if (move[i] != OSRS_WORLD_MOVE_NORMAL)
            fprintf(stderr, "world: MOVE %s npc %d '%s' %d spawns (%s)\n", WB_MOVE_NAMES[move[i]][1], i, wb_npc_def(b, i, &d) && d.name ? d.name : "?",
                type_spawns[i], move_source[i] == WB_SOURCE_OPENRUNE ? "openrune" : move_source[i] == WB_SOURCE_WORLD ? "world" : "lostcity");
    }
    printf("world: npc move restrictions, types/spawns:");
    for (int k = 0; k < OSRS_WORLD_MOVE_COUNT; k++) printf(" %s %d/%d", WB_MOVE_NAMES[k][1], move_types[k], move_spawns[k]);
    printf(" (non-normal types listed on stderr)\n");
    /* world_npc_move.tsv: a spawn OpenRune places where nothing can reach it, moved to a cited tile (gameval, from x_y_plane, to x_y_plane,
       source); every row must match a spawn. Its zone, so its place in the spawn order and its npc index, stays. */
    WbText mv = wb_read_text(move_tsv);
    cursor = mv.data;
    int moved = 0;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[4];
        int fx, fy, fp, tx, ty, tp;
        if (wb_split_tabs(line, cols, 4) != 4 || sscanf(cols[1], "%d_%d_%d", &fx, &fy, &fp) != 3 || sscanf(cols[2], "%d_%d_%d", &tx, &ty, &tp) != 3) {
            fprintf(stderr, "world: %s: bad move row '%s'\n", move_tsv, line);
            abort();
        }
        char* eq = strchr(cols[0], '=');
        if (eq) *eq = 0;
        int id = wb_name_find(&ix, cols[0]), to_id = eq ? wb_name_find(&ix, eq + 1) : id, hit = 0;
        uint32_t from = osrs_world_pack_tile((uint32_t)fx, (uint32_t)fy, (uint32_t)fp);
        for (int i = 0; i < b->spawn_count; i++)
            if ((int)b->spawns[i].npc == id && b->spawns[i].tile == from) {
                b->spawns[i].tile = osrs_world_pack_tile((uint32_t)tx, (uint32_t)ty, (uint32_t)tp);
                if (eq) b->spawns[i].npc = (uint32_t)to_id, b->spawns[i].respawn = (uint16_t)respawn[to_id],
                        b->spawns[i].wander = (uint8_t)wander[to_id], b->spawns[i].move = (uint8_t)move[to_id];
                hit++;
            }
        if (hit != 1) {
            fprintf(stderr, "world: %s: %s at %s matches %d spawns\n", move_tsv, cols[0], cols[1], hit);
            abort();
        }
        moved++;
    }
    free(mv.data);
    /* Audit: every wandering spawn still inside a solid loc with no free tile round its footprint (never steps out, never reached). */
    int enclosed = 0;
    for (int i = 0; i < b->spawn_count; i++) {
        WbSpawn* s = &b->spawns[i];
        int x = (int)osrs_world_tile_x(s->tile), y = (int)osrs_world_tile_y(s->tile), plane = (int)osrs_world_tile_plane(s->tile);
        if (!s->wander || !(wb_flags_at(b, x, y, plane) & OSRS_WORLD_LOC)) continue;
        NpcDef d;
        int size = wb_npc_def(b, (int)s->npc, &d) && d.size > 0 ? d.size : 1, open = 0;
        for (int dx = -1; dx <= size && !open; dx++)
            for (int dy = -1; dy <= size && !open; dy++)
                open = (dx < 0 || dx == size || dy < 0 || dy == size) && wb_terrain_at(b, x + dx, y + dy, plane) &&
                       !(wb_flags_at(b, x + dx, y + dy, plane) & OSRS_WORLD_FLOOR_BLOCKED);
        if (open) continue;
        fprintf(stderr, "world: ENCLOSED spawn npc %u '%s' at %d %d %d inside a loc, nothing free beside it\n", s->npc, d.name ? d.name : "?", x, y, plane);
        enclosed++;
    }
    printf("world: %d npc spawns moved by world_npc_move.tsv, %d wandering spawns enclosed in a loc (listed on stderr)\n", moved, enclosed);
    qsort(b->spawns, (size_t)b->spawn_count, sizeof(WbSpawn), wb_cmp_spawn);
}

/* Locs without ops that content binds through a use trigger (world_loc_keep.tsv: gameval name, source). */
/* world_loc_keep.tsv: name, source keeps the def and its op-less placements; name, def, source keeps only the def (content adds the loc). */
static void wb_load_keep(WorldBake* b, const char* keep_tsv) {
    GamevalTable names = gameval_load(b->cache, GAMEVAL_OBJECTS);
    WbNameIndex ix = wb_name_index(&names);
    defs_loc(&b->defs, 0);
    b->keep_limit = b->defs.loc_files.file_ids[b->defs.loc_files.file_count - 1] + 1;
    b->keep = calloc((size_t)b->keep_limit, 1);
    WbText t = wb_read_text(keep_tsv);
    char* cursor = t.data;
    int kept = 0, unresolved = 0;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[3];
        int n = wb_split_tabs(line, cols, 3);
        if (n < 2 || (n == 3 && strcmp(cols[1], "def"))) {
            fprintf(stderr, "world: %s: bad keep row '%s'\n", keep_tsv, line);
            abort();
        }
        int id = wb_name_find(&ix, cols[0]);
        if (id < 0 || id >= b->keep_limit) {
            fprintf(stderr, "world: UNRESOLVED keep loc %s\n", cols[0]);
            unresolved++;
            continue;
        }
        b->keep[id] = n == 3 ? WB_KEEP_DEF : WB_KEEP_PLACEMENTS, kept++;
    }
    free(t.data);
    if (unresolved) {
        fprintf(stderr, "world: %d unresolved keep locs, failing\n", unresolved);
        exit(1);
    }
    printf("world: %d loc defs kept by %s\n", kept, keep_tsv);
}

/* Map locs the bake deletes before collision (world_loc_drop.tsv: x, y, plane, loc gameval name, source). */
static void wb_load_drops(WorldBake* b, const char* drop_tsv) {
    GamevalTable names = gameval_load(b->cache, GAMEVAL_OBJECTS);
    WbNameIndex ix = wb_name_index(&names);
    WbText t = wb_read_text(drop_tsv);
    char* cursor = t.data;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[5];
        if (wb_split_tabs(line, cols, 5) != 5) {
            fprintf(stderr, "world: %s: bad drop row '%s'\n", drop_tsv, line);
            abort();
        }
        int id = wb_name_find(&ix, cols[3]);
        if (id < 0) {
            fprintf(stderr, "world: UNRESOLVED drop loc %s\n", cols[3]);
            exit(1);
        }
        b->drops = realloc(b->drops, sizeof(WbLocDrop) * (size_t)(b->drop_count + 1));
        b->drops[b->drop_count++] = (WbLocDrop){id, atoi(cols[0]), atoi(cols[1]), atoi(cols[2]), 0};
    }
    free(t.data);
}

static void wb_check_drops(const WorldBake* b) {
    int missing = 0;
    for (int d = 0; d < b->drop_count; d++)
        if (b->drops[d].hits != 1) {
            fprintf(stderr, "world: drop loc %d at %d,%d,%d matched %d map locs\n", b->drops[d].id, b->drops[d].x, b->drops[d].y, b->drops[d].plane, b->drops[d].hits);
            missing++;
        }
    if (missing) exit(1);
    printf("world: %d map locs dropped\n", b->drop_count);
}

typedef struct {
    uint32_t zone;
    OsrsWorldObjSpawn s;
} WbObjSpawn;

static int wb_cmp_obj_spawn(const void* a, const void* b) {
    const WbObjSpawn *x = a, *y = b;
    if (x->zone != y->zone) return x->zone < y->zone ? -1 : 1;
    if (x->s.tile != y->s.tile) return x->s.tile < y->s.tile ? -1 : 1;
    return x->s.obj < y->s.obj ? -1 : x->s.obj > y->s.obj;
}

/* Ground item spawns, sorted by zone then tile: OpenRune .data/raw-cache/map/objs (obj, coords level_mx_mz_lx_lz, count default 1), then the
   rows of fix_tsv (x, y, plane, obj gameval name, source) each replace the obj of the one spawn on their tile. Respawn: LostCity
   ObjType.respawnrate default 100 ticks (Engine-TS cache/config/ObjType.ts), the only server value for map objs. */
static void wb_load_obj_spawns(WorldBake* b, const char* openrune, const char* fix_tsv) {
    GamevalTable obj_names = gameval_load(b->cache, GAMEVAL_ITEMS);
    WbNameIndex ix = wb_name_index(&obj_names);
    char path[4096];
    snprintf(path, sizeof(path), "%s/.data/raw-cache/map/objs", openrune);
    char** files;
    int nfiles = wb_dir_files(path, ".toml", &files), cap = 0, unresolved = 0, absent = 0;
    for (int f = 0; f < nfiles; f++) {
        char file[4096];
        snprintf(file, sizeof(file), "%s/%s", path, files[f]);
        WbText st = wb_read_text(file);
        char* cursor = st.data;
        char* name = NULL;
        OsrsWorldObjSpawn* cur = NULL;
        for (char* raw; (raw = wb_next_line(&cursor));) {
            char* line = wb_trim(raw);
            const char* v;
            if (!*line || line[0] == '#') continue;
            if (!strcmp(line, "[[spawn]]")) {
                if (b->obj_count == cap) b->objs = realloc(b->objs, sizeof(OsrsWorldObjSpawn) * (size_t)(cap = cap ? cap * 2 : 4096));
                cur = &b->objs[b->obj_count++];
                *cur = (OsrsWorldObjSpawn){.tile = OSRS_WORLD_NO_TILE, .count = 1, .obj = OSRS_WORLD_NONE16, .respawn_ticks = 100};
                continue;
            }
            assert(cur);
            if (wb_key(line, "obj", &v)) {
                free(name);
                name = wb_quoted(v);
                assert(!strncmp(name, "obj.", 4));
                int id = wb_name_find(&ix, name + 4);
                if (id < 0) {
                    fprintf(stderr, "world: UNRESOLVED obj spawn %s (%s)\n", name, files[f]);
                    unresolved++;
                    continue;
                }
                cur->obj = (uint16_t)id;
            } else if (wb_key(line, "count", &v)) {
                cur->count = (uint32_t)atoi(v);
                assert(cur->count > 0);
            } else if (wb_key(line, "coords", &v)) {
                int level, mx, my, lx, ly;
                char* coords = wb_quoted(v);
                if (sscanf(coords, "%d_%d_%d_%d_%d", &level, &mx, &my, &lx, &ly) != 5) abort();
                free(coords);
                if (b->region_slot[mx << 8 | my] == OSRS_WORLD_VOID_SLOT) {
                    fprintf(stderr, "world: obj spawn %s in square %d_%d absent from the cache (%s), not baked\n", name, mx, my, files[f]);
                    absent++;
                    continue;
                }
                cur->tile = osrs_world_pack_tile((uint32_t)(mx * 64 + lx), (uint32_t)(my * 64 + ly), (uint32_t)level);
            } else {
                fprintf(stderr, "world: %s: unknown obj spawn line '%s'\n", file, line);
                abort();
            }
        }
        free(name);
        free(st.data);
    }
    int n = 0;
    for (int i = 0; i < b->obj_count; i++)
        if (b->objs[i].obj != OSRS_WORLD_NONE16 && b->objs[i].tile != OSRS_WORLD_NO_TILE) b->objs[n++] = b->objs[i];
    b->obj_count = n;
    WbText fix = wb_read_text(fix_tsv);
    char* fix_cursor = fix.data;
    for (char* line; (line = wb_next_line(&fix_cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[5];
        if (wb_split_tabs(line, cols, 5) != 5) {
            fprintf(stderr, "world: %s: bad obj fix row '%s'\n", fix_tsv, line);
            abort();
        }
        uint32_t tile = osrs_world_pack_tile((uint32_t)atoi(cols[0]), (uint32_t)atoi(cols[1]), (uint32_t)atoi(cols[2]));
        int drop = !strcmp(cols[3], "-"), id = drop ? (int)OSRS_WORLD_NONE16 : wb_name_find(&ix, cols[3]), hits = 0;
        for (int i = 0; i < b->obj_count; i++)
            if (b->objs[i].tile == tile) b->objs[i].obj = (uint16_t)id, hits++;
        if ((!drop && id < 0) || hits != 1) {
            fprintf(stderr, "world: obj fix %s at %s,%s,%s: obj %d, %d spawns on the tile\n", cols[3], cols[0], cols[1], cols[2], id, hits);
            unresolved++;
        }
    }
    free(fix.data);
    n = 0;
    for (int i = 0; i < b->obj_count; i++)
        if (b->objs[i].obj != OSRS_WORLD_NONE16) b->objs[n++] = b->objs[i];
    b->obj_count = n;
    if (unresolved) {
        fprintf(stderr, "world: %d unresolved obj spawns, failing\n", unresolved);
        exit(1);
    }
    WbObjSpawn* sorted = malloc(sizeof(WbObjSpawn) * (size_t)(b->obj_count + 1));
    for (int i = 0; i < b->obj_count; i++) {
        uint32_t t = b->objs[i].tile, x = osrs_world_tile_x(t), y = osrs_world_tile_y(t);
        sorted[i] = (WbObjSpawn){(uint32_t)b->region_slot[(x >> 6) << 8 | (y >> 6)] << 8 | osrs_world_tile_plane(t) << 6 | (x >> 3 & 7) << 3 | (y >> 3 & 7),
            b->objs[i]};
    }
    qsort(sorted, (size_t)b->obj_count, sizeof(WbObjSpawn), wb_cmp_obj_spawn);
    for (int i = 0; i < b->obj_count; i++) b->objs[i] = sorted[i].s;
    free(sorted);
    printf("world: %d obj spawns from %d files, %d in squares absent from the cache\n", b->obj_count, nfiles, absent);
}

static const struct {
    const char* file;
    OsrsWorldEdgeSource source;
} WB_EDGE_FILES[] = {
    {"transports.tsv", OSRS_WORLD_EDGE_TRANSPORTS},
    {"agility_shortcuts.tsv", OSRS_WORLD_EDGE_AGILITY_SHORTCUTS},
    {"teleportation_levers.tsv", OSRS_WORLD_EDGE_TELEPORTATION_LEVERS},
    {"teleportation_portals.tsv", OSRS_WORLD_EDGE_TELEPORTATION_PORTALS},
    {"canoes.tsv", OSRS_WORLD_EDGE_CANOES},
    {"minecarts.tsv", OSRS_WORLD_EDGE_MINECARTS},
    {"wilderness_obelisks.tsv", OSRS_WORLD_EDGE_WILDERNESS_OBELISKS},
    {"spirit_trees.tsv", OSRS_WORLD_EDGE_SPIRIT_TREES},
    {"fairy_rings.tsv", OSRS_WORLD_EDGE_FAIRY_RINGS},
    {"magic_mushtrees.tsv", OSRS_WORLD_EDGE_MAGIC_MUSHTREES},
    {"hot_air_balloons.tsv", OSRS_WORLD_EDGE_HOT_AIR_BALLOONS},
    {"gnome_gliders.tsv", OSRS_WORLD_EDGE_GNOME_GLIDERS},
    {"boats.tsv", OSRS_WORLD_EDGE_BOATS},
    {"ships.tsv", OSRS_WORLD_EDGE_SHIPS},
    {"charter_ships.tsv", OSRS_WORLD_EDGE_CHARTER_SHIPS},
    {"magic_carpets.tsv", OSRS_WORLD_EDGE_MAGIC_CARPETS},
    {"quetzals.tsv", OSRS_WORLD_EDGE_QUETZALS},
};

static int wb_parse_tile(const char* s, uint32_t* tile) {
    int x, y, z;
    if (sscanf(s, "%d %d %d", &x, &y, &z) != 3) return 0;
    assert(x >= 0 && x < 16384 && y >= 0 && y < 16384 && z >= 0 && z < 4);
    *tile = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)z);
    return 1;
}

static int wb_op_id(WorldBake* b, const char* op) {
    for (int i = 0; i < b->ops.count; i++)
        if (!strcmp(b->ops.items[i], op)) return i;
    return wb_strings_add(&b->ops, op);
}

/* Whether the first n chars of a and b spell the same op, case and '-' against ' ' aside (shortest-path's 'Climb-up Stairs 25429' on
   the cache's "Climb up", 'Jump-down Crevice 40386' on "Jump-Down"). */
static int wb_op_prefix(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        char x = a[i] == '-' ? ' ' : (char)tolower((unsigned char)a[i]), y = b[i] == '-' ? ' ' : (char)tolower((unsigned char)b[i]);
        if (x != y) return 0;
    }
    return 1;
}

/* Longest op of `ops` that is a whole-word prefix of the menu text "option target". */
static const char* wb_match_op(const char* const ops[5], const char* menu) {
    const char* best = NULL;
    for (int k = 0; k < 5; k++) {
        if (!ops[k]) continue;
        size_t n = strlen(ops[k]);
        if (wb_op_prefix(menu, ops[k], n) && (menu[n] == ' ' || !menu[n]) && (!best || n > strlen(best))) best = ops[k];
    }
    return best;
}

static int wb_chebyshev_rect(uint32_t tile, uint32_t x0, uint32_t y0, uint32_t sx, uint32_t sy) {
    int x = (int)osrs_world_tile_x(tile), y = (int)osrs_world_tile_y(tile);
    int dx = x < (int)x0 ? (int)x0 - x : x >= (int)(x0 + sx) ? x - (int)(x0 + sx) + 1 : 0;
    int dy = y < (int)y0 ? (int)y0 - y : y >= (int)(y0 + sy) ? y - (int)(y0 + sy) + 1 : 0;
    return dx > dy ? dx : dy;
}

static int wb_multi_fallback(const LocDef* def) {
    return def->multi_fallback ? (def->multi_fallback[0] << 8 | def->multi_fallback[1]) : 0xFFFF;
}

static int wb_family_has(const LocDef* def, int id, int target) {
    if (id == target) return 1;
    for (int k = 0; k < def->multi_count; k++)
        if (loc_multi_id(def, k) == target) return 1;
    return wb_multi_fallback(def) == target;
}

/* A transport row names the loc id the client showed; its menu op may sit on any state of the multiloc. */
static const char* wb_family_op(WorldBake* b, const LocDef* def, const char* menu) {
    const char* best = wb_match_op(def->ops, menu);
    for (int k = 0; k <= def->multi_count; k++) {
        int t = k < def->multi_count ? loc_multi_id(def, k) : wb_multi_fallback(def);
        if (t < 0 || t == 0xFFFF) continue;
        const char* op = wb_match_op(defs_loc(&b->defs, t)->ops, menu);
        if (op && (!best || strlen(op) > strlen(best))) best = op;
    }
    return best;
}

static const char* wb_npc_op(const NpcDef* d, const char* name_menu, const char* menu) {
    if (name_menu) {
        if (!d->name) return NULL;
        const char* op = wb_match_op(d->ops, menu);
        return op && menu[strlen(op)] && !strcmp(menu + strlen(op) + 1, d->name) ? op : NULL;
    }
    return wb_match_op(d->ops, menu);
}

/* Op on npc `id` or any of its multinpc states. With name_menu set, the state must also show the row's name. */
static const char* wb_npc_family_op(WorldBake* b, int id, const char* name_menu, const char* menu) {
    NpcDef d, t;
    if (!wb_npc_def(b, id, &d)) return NULL;
    const char* best = wb_npc_op(&d, name_menu, menu);
    for (int k = 0; !best && k <= d.multi_count; k++) {
        const uint8_t* p = k < d.multi_count ? d.multi_ids + 2 * k : d.multi_fallback;
        if (!p) continue;
        int tid = p[0] << 8 | p[1];
        if (tid != 0xFFFF && wb_npc_def(b, tid, &t)) best = wb_npc_op(&t, name_menu, menu);
    }
    return best;
}

/* The only op of a loc def, NULL when it has none or several. Agility rows whose menu text the live cache renamed
   ('Jump-up Gap 11631' on a loc whose one op is Jump, 'Squeeze-through' vs 'Squeeze-Through') take it when the row's own loc id
   stands within 1 of the origin. */
static const char* wb_single_op(const LocDef* def) {
    const char* op = NULL;
    for (int k = 0; k < 5; k++)
        if (def->ops[k]) {
            if (op) return NULL;
            op = def->ops[k];
        }
    return op;
}

/* Chebyshev distance from tile to loc l's footprint (its size turned by its rotation). */
static int wb_loc_dist(WorldBake* b, const WbLoc* l, uint32_t tile) {
    const LocDef* def = defs_loc(&b->defs, (int)l->cache_id);
    int rot = l->shape_angle & 3, swap = rot == 1 || rot == 3;
    uint32_t sx = (uint32_t)(swap ? def->size_y : def->size_x), sy = (uint32_t)(swap ? def->size_x : def->size_y);
    return wb_chebyshev_rect(tile, osrs_world_tile_x(l->tile), osrs_world_tile_y(l->tile), sx, sy);
}

static int wb_near(const WbLoc* l, uint32_t tile, int r) {
    return osrs_world_tile_plane(l->tile) == osrs_world_tile_plane(tile) &&
        abs((int)osrs_world_tile_x(l->tile) - (int)osrs_world_tile_x(tile)) <= r && abs((int)osrs_world_tile_y(l->tile) - (int)osrs_world_tile_y(tile)) <= r;
}

static void wb_push_edge(WorldBake* b, WbOwnerKind kind, uint32_t owner, OsrsWorldEdge e) {
    if (b->edge_count == b->edge_cap) b->edges = realloc(b->edges, sizeof(WbEdge2) * (size_t)(b->edge_cap = b->edge_cap ? b->edge_cap * 2 : 16384));
    b->edges[b->edge_count] = (WbEdge2){kind, owner, (uint32_t)b->edge_count, e};
    b->edge_count++;
}

enum { WB_LOC_EDGE_RADIUS = 3, WB_NPC_EDGE_RADIUS = 16 };

typedef struct {
    int loc, family_seen, family;
    const char* op;
} WbPick;

/* The loc a transport row binds. shortest-path records the loc the client clicked, so a placement of the row's loc family within
   WB_LOC_EDGE_RADIUS of the origin (nearest, then nearest the destination). A placement with the row's loc name within 1 of the origin
   instead when no family placement offers the op (the live cache gave Lumbridge Castle's spiralstairs 16671 a new id), or when the move
   is local (the destination on the origin's plane within 2 * WB_LOC_EDGE_RADIUS) and it lies strictly nearer origin plus destination
   (shortest-path files Falador rooftop ledge 3b's jump under 3a's 14922). family_seen: a family placement offers the op. */
static WbPick wb_pick_loc(WorldBake* b, uint32_t origin, uint32_t dest, int target_id, const char* name, const char* menu, int agility) {
    WbPick fam = {.loc = -1}, sib = {.loc = -1};
    int fam_rank = INT_MAX, fam_sum = INT_MAX, sib_sum = INT_MAX;
    int local = dest != OSRS_WORLD_NO_TILE && osrs_world_tile_plane(dest) == osrs_world_tile_plane(origin) &&
        wb_chebyshev_rect(origin, osrs_world_tile_x(dest), osrs_world_tile_y(dest), 1, 1) <= 2 * WB_LOC_EDGE_RADIUS;
    for (int i = 0; i < b->loc_count; i++) {
        const WbLoc* l = &b->locs[i];
        if (!wb_near(l, origin, 20)) continue;
        const LocDef* def = defs_loc(&b->defs, (int)l->cache_id);
        int is_fam = wb_family_has(def, (int)l->cache_id, target_id);
        if (!is_fam && !(name && def->name && !strcmp(def->name, name))) continue;
        int d = wb_loc_dist(b, l, origin);
        const char* op = wb_family_op(b, def, menu);
        if (!op && agility && (int)l->cache_id == target_id && d <= 1) op = wb_single_op(def);
        if (!op || d > (is_fam ? WB_LOC_EDGE_RADIUS : 1)) continue;
        int dd = local ? wb_loc_dist(b, l, dest) : 0;
        if (is_fam && d * 64 + dd < fam_rank) fam_rank = d * 64 + dd, fam_sum = d + dd, fam = (WbPick){i, 1, 1, op};
        if (!is_fam && d + dd < sib_sum) sib_sum = d + dd, sib = (WbPick){i, 0, 0, op};
    }
    if (fam.loc < 0) return sib;
    if (sib.loc >= 0 && local && sib_sum < fam_sum) sib.family_seen = 1, fam = sib;
    return fam;
}

typedef struct {
    char file[64];
    uint32_t origin, to_origin, dest;
    int target, hits;
} WbEdgeFix;

/* Shortest-path rows the bake moves (world_edge_fix.tsv: file, origin "x y plane", objectID, new origin, new destination, source; a new
   origin and destination of "-" drop the row). Each row must match exactly one transport row. */
static WbEdgeFix* wb_load_edge_fixes(const char* fix_tsv, int* count) {
    WbText t = wb_read_text(fix_tsv);
    char* cursor = t.data;
    WbEdgeFix* fixes = NULL;
    *count = 0;
    for (char* line; (line = wb_next_line(&cursor));) {
        if (!*line || line[0] == '#') continue;
        char* cols[6];
        WbEdgeFix x = {0};
        int drop = wb_split_tabs(line, cols, 6) == 6 && !strcmp(cols[3], "-") && !strcmp(cols[4], "-");
        if (drop) x.to_origin = x.dest = OSRS_WORLD_NO_TILE;
        if (!wb_parse_tile(cols[1], &x.origin) || (!drop && (!wb_parse_tile(cols[3], &x.to_origin) || !wb_parse_tile(cols[4], &x.dest)))) {
            fprintf(stderr, "world: %s: bad edge fix row '%s'\n", fix_tsv, line);
            abort();
        }
        snprintf(x.file, sizeof(x.file), "%s", cols[0]);
        x.target = atoi(cols[2]);
        fixes = realloc(fixes, sizeof(WbEdgeFix) * (size_t)(*count + 1));
        fixes[(*count)++] = x;
    }
    free(t.data);
    return fixes;
}

static void wb_load_edges(WorldBake* b, const char* shortest_path, const char* fix_tsv) {
    char path[4096];
    int fix_count;
    WbEdgeFix* fixes = wb_load_edge_fixes(fix_tsv, &fix_count);
    int unresolved = 0, matched_loc = 0, matched_npc = 0, matched_renamed = 0, matched_sibling = 0;
    int loc_limit = b->defs.loc_files.file_ids[b->defs.loc_files.file_count - 1] + 1;
    for (size_t f = 0; f < sizeof(WB_EDGE_FILES) / sizeof(WB_EDGE_FILES[0]); f++) {
        snprintf(path, sizeof(path), "%s/src/main/resources/transports/%s", shortest_path, WB_EDGE_FILES[f].file);
        WbText t = wb_read_text(path);
        char* cursor = t.data;
        char* header[16];
        int columns = 0;
        int c_origin = -1, c_dest = -1, c_menu = -1, c_duration = -1;
        int c_req[5] = {-1, -1, -1, -1, -1};
        static const char* const req_names[5] = {"Skills", "Items", "Quests", "Varbits", "VarPlayers"};
        int line_no = 0;
        for (char* line; (line = wb_next_line(&cursor));) {
            line_no++;
            if (line_no == 1) {
                assert(line[0] == '#');
                columns = wb_split_tabs(line + 1, header, 16);
                for (int c = 0; c < columns; c++) {
                    char* h = wb_trim(header[c]);
                    if (!strcmp(h, "Origin")) c_origin = c;
                    else if (!strcmp(h, "Destination")) c_dest = c;
                    else if (!strcmp(h, "menuOption menuTarget objectID")) c_menu = c;
                    else if (!strcmp(h, "Duration")) c_duration = c;
                    for (int r = 0; r < 5; r++)
                        if (!strcmp(h, req_names[r])) c_req[r] = c;
                }
                assert(c_origin >= 0 && c_dest >= 0 && c_menu >= 0);
                continue;
            }
            if (line[0] == '#' || !*wb_trim(line)) continue;
            char* cols[16] = {0};
            int n = wb_split_tabs(line, cols, 16);
            for (int c = n; c < 16; c++) cols[c] = "";
            uint32_t origin, dest = OSRS_WORLD_NO_TILE;
            if (!wb_parse_tile(cols[c_origin], &origin)) continue;
            if (*wb_trim(cols[c_dest]) && !wb_parse_tile(cols[c_dest], &dest)) {
                fprintf(stderr, "world: %s:%d bad destination '%s'\n", WB_EDGE_FILES[f].file, line_no, cols[c_dest]);
                abort();
            }
            char* menu = wb_trim(cols[c_menu]);
            char* last_space = strrchr(menu, ' ');
            if (!last_space) {
                fprintf(stderr, "world: UNMATCHED edge %s:%d has no 'option target id' ('%s')\n", WB_EDGE_FILES[f].file, line_no, menu);
                unresolved++;
                continue;
            }
            int target_id = atoi(last_space + 1);
            *last_space = 0;
            for (int k = 0; k < fix_count; k++)
                if (!strcmp(fixes[k].file, WB_EDGE_FILES[f].file) && fixes[k].origin == origin && fixes[k].target == target_id)
                    origin = fixes[k].to_origin, dest = fixes[k].dest, fixes[k].hits++;
            if (origin == OSRS_WORLD_NO_TILE) continue;
            char req[1024] = "";
            for (int r = 0; r < 5; r++) {
                if (c_req[r] < 0 || !*wb_trim(cols[c_req[r]])) continue;
                size_t len = strlen(req);
                snprintf(req + len, sizeof(req) - len, "%s%s=%s", len ? ";" : "", req_names[r], wb_trim(cols[c_req[r]]));
            }
            int duration = c_duration >= 0 ? atoi(cols[c_duration]) : 0;
            assert(duration >= 0 && duration < 65536);
            uint32_t plane = osrs_world_tile_plane(origin);
            const char* name = target_id < loc_limit && cache_group_file(&b->defs.loc_files, target_id) ? defs_loc(&b->defs, target_id)->name : NULL;
            WbPick pick = wb_pick_loc(b, origin, dest, target_id, name, menu, WB_EDGE_FILES[f].source == OSRS_WORLD_EDGE_AGILITY_SHORTCUTS);
            OsrsWorldEdge e = {.origin = origin, .dest = dest, .duration = (uint16_t)duration, .source = (uint8_t)WB_EDGE_FILES[f].source};
            e.req = *req ? (uint16_t)wb_strings_add(&b->reqs, req) : 0;
            if (pick.family_seen) {
                if (!pick.family)
                    fprintf(stderr, "world: SIBLING edge %s:%d '%s %d' at %u %u %u: loc %u '%s'\n", WB_EDGE_FILES[f].file, line_no, menu, target_id,
                        osrs_world_tile_x(origin), osrs_world_tile_y(origin), plane, b->locs[pick.loc].cache_id, pick.op);
                e.op = (uint16_t)wb_op_id(b, pick.op);
                wb_push_edge(b, WB_OWNER_LOC, (uint32_t)pick.loc, e);
                pick.family ? matched_loc++ : matched_sibling++;
                continue;
            }
            int best = -1, best_d = INT_MAX;
            const char* best_op = NULL;
            /* NPC rows: the row's id or any npc whose visible name matches and offers the op (charter crews are
               multinpcs and the row names one id for every port) */
            NpcDef nd;
            if (wb_npc_def(b, target_id, &nd)) {
                for (int i = 0; i < b->spawn_count; i++) {
                    const WbSpawn* s = &b->spawns[i];
                    if (osrs_world_tile_plane(s->tile) != plane) continue;
                    int d = wb_chebyshev_rect(origin, osrs_world_tile_x(s->tile), osrs_world_tile_y(s->tile), 1, 1);
                    if (d > WB_NPC_EDGE_RADIUS || d >= best_d) continue;
                    const char* op = wb_npc_family_op(b, (int)s->npc, (int)s->npc == target_id ? NULL : menu, menu);
                    if (op) best = i, best_d = d, best_op = op;
                }
                if (best >= 0) {
                    const char* op = best_op;
                    e.op = (uint16_t)wb_op_id(b, op);
                    wb_push_edge(b, WB_OWNER_SPAWN, (uint32_t)best, e);
                    matched_npc++;
                    continue;
                }
            }
            if (pick.loc >= 0) {
                fprintf(stderr, "world: RENAMED edge %s:%d '%s %d' at %u %u %u: loc %u '%s'\n", WB_EDGE_FILES[f].file, line_no, menu, target_id,
                    osrs_world_tile_x(origin), osrs_world_tile_y(origin), plane, b->locs[pick.loc].cache_id, pick.op);
                e.op = (uint16_t)wb_op_id(b, pick.op);
                wb_push_edge(b, WB_OWNER_LOC, (uint32_t)pick.loc, e);
                matched_renamed++;
                continue;
            }
            int near = -1, near_d = INT_MAX;
            for (int i = 0; i < b->loc_count; i++) {
                const WbLoc* l = &b->locs[i];
                if (!wb_family_has(defs_loc(&b->defs, (int)l->cache_id), (int)l->cache_id, target_id)) continue;
                int d = wb_chebyshev_rect(origin, osrs_world_tile_x(l->tile), osrs_world_tile_y(l->tile), 1, 1) +
                    1000 * abs((int)osrs_world_tile_plane(l->tile) - (int)plane);
                if (d < near_d) near = i, near_d = d;
            }
            char why[512];
            if (near >= 0) {
                const LocDef* shown = defs_loc(&b->defs, target_id);
                snprintf(why, sizeof(why), "nearest loc d=%d at %u %u %u ops [%s|%s|%s|%s|%s]", near_d, osrs_world_tile_x(b->locs[near].tile),
                    osrs_world_tile_y(b->locs[near].tile), osrs_world_tile_plane(b->locs[near].tile), shown->ops[0] ? shown->ops[0] : "",
                    shown->ops[1] ? shown->ops[1] : "", shown->ops[2] ? shown->ops[2] : "", shown->ops[3] ? shown->ops[3] : "",
                    shown->ops[4] ? shown->ops[4] : "");
            } else {
                int spawns = 0, nd = INT_MAX;
                for (int i = 0; i < b->spawn_count; i++)
                    if ((int)b->spawns[i].npc == target_id) {
                        spawns++;
                        int d = wb_chebyshev_rect(origin, osrs_world_tile_x(b->spawns[i].tile), osrs_world_tile_y(b->spawns[i].tile), 1, 1) +
                            1000 * abs((int)osrs_world_tile_plane(b->spawns[i].tile) - (int)plane);
                        nd = d < nd ? d : nd;
                    }
                snprintf(why, sizeof(why), "no interactive loc placement; npc %s, %d spawns, nearest d=%d", wb_npc_def(b, target_id, &(NpcDef){0}) ? "exists" : "absent",
                    spawns, nd);
            }
            fprintf(stderr, "world: UNMATCHED edge %s:%d '%s %d' at %u %u %u: %s\n", WB_EDGE_FILES[f].file, line_no, menu, target_id,
                osrs_world_tile_x(origin), osrs_world_tile_y(origin), plane, why);
            unresolved++;
        }
        free(t.data);
    }
    for (int k = 0; k < fix_count; k++)
        if (fixes[k].hits != 1) {
            fprintf(stderr, "world: edge fix %s %u %u %u objectID %d matched %d rows\n", fixes[k].file, osrs_world_tile_x(fixes[k].origin),
                osrs_world_tile_y(fixes[k].origin), osrs_world_tile_plane(fixes[k].origin), fixes[k].target, fixes[k].hits);
            exit(1);
        }
    printf("world: %d transport rows moved by %s\n", fix_count, fix_tsv);
    free(fixes);
    printf("world: transport rows matched to %d loc placements (%d to a same-name sibling of the row's loc, %d by name at a renamed id), %d npc "
           "spawns, %d unmatched (listed on stderr)\n", matched_loc + matched_sibling + matched_renamed, matched_sibling, matched_renamed, matched_npc,
        unresolved);
}

/* A climb lands on (x, y, plane) when a tile within one of it has a floor and is not floor-blocked. */
static int wb_landable(const WorldBake* b, uint32_t tile) {
    int x = (int)osrs_world_tile_x(tile), y = (int)osrs_world_tile_y(tile), plane = (int)osrs_world_tile_plane(tile);
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
            if (wb_terrain_at(b, x + dx, y + dy, plane) && !(wb_flags_at(b, x + dx, y + dy, plane) & OSRS_WORLD_FLOOR_BLOCKED)) return 1;
    return 0;
}

/* Lists on stderr every transport row landing where wb_landable finds no floor. */
static void wb_audit_landings(const WorldBake* b) {
    int bad = 0;
    for (int i = 0; i < b->edge_count; i++) {
        uint32_t d = b->edges[i].edge.dest;
        if (d == OSRS_WORLD_NO_TILE || wb_landable(b, d)) continue;
        uint32_t o = b->edges[i].edge.origin;
        fprintf(stderr, "world: VOID landing %u %u %u -> %u %u %u op '%s'\n", osrs_world_tile_x(o), osrs_world_tile_y(o), osrs_world_tile_plane(o),
            osrs_world_tile_x(d), osrs_world_tile_y(d), osrs_world_tile_plane(d), b->ops.items[b->edges[i].edge.op]);
        bad++;
    }
    printf("world: %d transport rows land on no floor (listed on stderr)\n", bad);
}

typedef enum { WB_CLIMB_UP, WB_CLIMB_DOWN, WB_CLIMB_EITHER, WB_CLIMB_NONE } WbClimb;

static OsrsLocReach wb_loc_reach(const WbLoc* l, const LocDef* d) {
    return (OsrsLocReach){(int8_t)(l->shape_angle >> 2), (uint8_t)(l->shape_angle & 3), (uint8_t)d->size_x, (uint8_t)d->size_y,
        (uint8_t)d->block_access};
}

static int wb_can_interact(const WorldBake* b, int ax, int ay, int lx, int ly, const OsrsLocReach* reach, int blockwalk, int plane) {
    if (!wb_step_at(b, ax, ay, plane)) return 0;
    uint32_t flags = wb_flags_at(b, ax, ay, plane);
    if ((flags & OSRS_WORLD_FLOOR_BLOCKED) || !osrs_reach_size1(flags, ax, ay, lx, ly, reach)) return 0;
    /* Even when world_loc_touch permits it, do not count a blocked footprint or a reach through a wall as a safe exit. */
    int rw = osrs_reach_rotated_width(reach), rh = osrs_reach_rotated_length(reach);
    if (ax >= lx && ax < lx + rw && ay >= ly && ay < ly + rh) return reach->shape < 9 || !blockwalk;
    return reach->shape >= 9 || osrs_reach_rectangle_1(flags, ax, ay, lx, ly, rw, rh, 0);
}

static uint32_t wb_zone_of(const WorldBake* b, int x, int y, int plane) {
    if (x < 0 || y < 0 || x >= 16384 || y >= 16384 || plane < 0 || plane > 3) return 0;
    uint32_t slot = b->region_slot[(x >> 6) << 8 | (y >> 6)];
    return slot << 8 | (uint32_t)plane << 6 | (uint32_t)(x >> 3 & 7) << 3 | (uint32_t)(y >> 3 & 7);
}

/* Prunes GENERIC_CLIMB_UP/DOWN edges [gen_first..edge_count) whose approach landing is blocked/terrainless/step_mask==0
   or lands in a finite component with no surviving exit edge, iterated to a fixed point. */
static void wb_prune_generic_climbs(WorldBake* b, int gen_first) {
    static const int sdx[8] = {-1, 0, 1, -1, 1, -1, 0, 1}, sdy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int8_t ang_dx[4] = {0, 1, 0, -1}, ang_dy[4] = {1, 0, -1, 0};
    static const int8_t wdx[4] = {-1, 0, 1, 0}, wdy[4] = {0, 1, 0, -1};
    size_t zones = (size_t)b->slot_count << 8;
    uint32_t* zbegin = calloc(zones + 1, sizeof(uint32_t));
    for (int i = 0; i < b->loc_count; i++) zbegin[b->locs[i].zone + 1]++;
    for (size_t z = 0; z < zones; z++) zbegin[z + 1] += zbegin[z];

    int* loc_head = malloc(sizeof(int) * (size_t)(b->loc_count + 1));
    int* edge_next = malloc(sizeof(int) * (size_t)(b->edge_count + 1));
    uint8_t* alive = calloc((size_t)(b->edge_count + 1), 1);
    uint8_t* open_door = calloc((size_t)(b->loc_count + 1), 1);
    for (int i = 0; i < b->loc_count; i++) {
        loc_head[i] = -1;
        uint8_t sh = b->locs[i].shape_angle >> 2;
        if (sh == 0 || sh == 9) {
            const LocDef* d = defs_loc(&b->defs, (int)b->locs[i].cache_id);
            if (d->ops[0] && !strcmp(d->ops[0], "Open")) open_door[i] = 1;
        }
    }
    for (int ei = 0; ei < b->edge_count; ei++) {
        alive[ei] = 1;
        if (b->edges[ei].kind != WB_OWNER_LOC) continue;
        uint32_t lo = b->edges[ei].owner;
        edge_next[ei] = loc_head[lo];
        loc_head[lo] = ei;
    }

    enum { BFS_CAP = 32768, HT_SIZE = 1 << 18 };
    uint32_t* qbuf = malloc(sizeof(uint32_t) * BFS_CAP);
    uint32_t* vis_k = malloc(sizeof(uint32_t) * HT_SIZE);
    uint32_t* vis_g = calloc(HT_SIZE, sizeof(uint32_t));
    uint32_t* zlist = malloc(sizeof(uint32_t) * 4096);
    uint32_t vgen = 0;
    int dropped_blocked = 0, dropped_no_exit = 0;

    for (;;) {
        int dropped = 0;
        for (int ei = gen_first; ei < b->edge_count; ei++) {
            if (!alive[ei]) continue;
            const WbEdge2* e = &b->edges[ei];
            const WbLoc* l = &b->locs[e->owner];
            const LocDef* def = defs_loc(&b->defs, (int)l->cache_id);
            OsrsLocReach reach = wb_loc_reach(l, def);
            int rw = osrs_reach_rotated_width(&reach), rh = osrs_reach_rotated_length(&reach);
            int lx = (int)osrs_world_tile_x(l->tile), ly = (int)osrs_world_tile_y(l->tile), op = (int)osrs_world_tile_plane(l->tile);
            int dx = (int)osrs_world_tile_x(e->edge.dest) - lx, dy = (int)osrs_world_tile_y(e->edge.dest) - ly;
            int dp = (int)osrs_world_tile_plane(e->edge.dest);

            uint32_t landings[64];
            int n_land = 0, any_app = 0, bad_block = 0;
            if ((l->cache_id == 245 || l->cache_id == 246) && !dx && !dy) {
                any_app = 1;
                int tx = lx + ang_dx[reach.angle], ty = ly + ang_dy[reach.angle];
                if (!wb_step_at(b, tx, ty, dp) || !wb_terrain_at(b, tx, ty, dp) || (wb_flags_at(b, tx, ty, dp) & OSRS_WORLD_FLOOR_BLOCKED))
                    bad_block = 1;
                else
                    landings[n_land++] = osrs_world_pack_tile((uint32_t)tx, (uint32_t)ty, (uint32_t)dp);
            } else {
                for (int ax = lx - 1; ax <= lx + rw && !bad_block; ax++)
                    for (int ay = ly - 1; ay <= ly + rh && !bad_block; ay++) {
                        if (!wb_can_interact(b, ax, ay, lx, ly, &reach, def->interact_type, op)) continue;
                        any_app = 1;
                        int tx = ax, ty = ay, best = wb_step_at(b, tx + dx, ty + dy, dp) ? 0 : 1 << 30;
                        for (int xx = lx - 1; xx <= lx + rw && best; xx++)
                            for (int yy = ly - 1; yy <= ly + rh; yy++) {
                                int dd = abs(xx - ax) > abs(yy - ay) ? abs(xx - ax) : abs(yy - ay);
                                if (dd < best && wb_step_at(b, xx + dx, yy + dy, dp)) best = dd, tx = xx, ty = yy;
                            }
                        if (best == (1 << 30) || !wb_terrain_at(b, tx + dx, ty + dy, dp) ||
                            (wb_flags_at(b, tx + dx, ty + dy, dp) & OSRS_WORLD_FLOOR_BLOCKED)) {
                            bad_block = 1;
                            break;
                        }
                        uint32_t lt = osrs_world_pack_tile((uint32_t)(tx + dx), (uint32_t)(ty + dy), (uint32_t)dp);
                        int dup = 0;
                        for (int u = 0; u < n_land; u++)
                            if (landings[u] == lt) dup = 1;
                        if (!dup && n_land < 64) landings[n_land++] = lt;
                    }
            }
            if (!any_app || bad_block) {
                alive[ei] = 0;
                dropped++;
                dropped_blocked++;
                continue;
            }
            int bad_exit = 0;
            for (int u = 0; u < n_land && !bad_exit; u++) {
                vgen++;
                int qh = 0, qt = 0, capped = 0;
                uint32_t h0 = (landings[u] * 2654435761u) & (HT_SIZE - 1);
                vis_g[h0] = vgen, vis_k[h0] = landings[u];
                qbuf[qt++] = landings[u];
                while (qh < qt) {
                    uint32_t cur = qbuf[qh++];
                    int cx = (int)osrs_world_tile_x(cur), cy = (int)osrs_world_tile_y(cur);
                    uint8_t sm = wb_step_at(b, cx, cy, dp);
                    for (int d = 0; d < 8; d++) {
                        if (!(sm & (1u << d))) continue;
                        int nx = cx + sdx[d], ny = cy + sdy[d];
                        if (dp > 0 && !wb_terrain_at(b, nx, ny, dp)) continue;
                        uint32_t nt = osrs_world_pack_tile((uint32_t)nx, (uint32_t)ny, (uint32_t)dp);
                        uint32_t h = (nt * 2654435761u) & (HT_SIZE - 1);
                        while (vis_g[h] == vgen && vis_k[h] != nt) h = (h + 1) & (HT_SIZE - 1);
                        if (vis_g[h] == vgen) continue;
                        vis_g[h] = vgen, vis_k[h] = nt;
                        if (qt < BFS_CAP) qbuf[qt++] = nt;
                        else {
                            capped = 1;
                            break;
                        }
                    }
                    if (capped) break;
                    uint32_t cz = wb_zone_of(b, cx, cy, dp);
                    uint8_t czt = (uint8_t)osrs_world_zone_tile((uint32_t)cx, (uint32_t)cy);
                    for (uint32_t li = zbegin[cz]; li < zbegin[cz + 1]; li++) {
                        if (!open_door[li] || b->locs[li].tile != cur) continue;
                        int dir = b->locs[li].shape_angle & 3;
                        int nx = cx + wdx[dir], ny = cy + wdy[dir];
                        if (!wb_step_at(b, nx, ny, dp) || (wb_flags_at(b, nx, ny, dp) & OSRS_WORLD_FLOOR_BLOCKED) || (dp > 0 && !wb_terrain_at(b, nx, ny, dp)))
                            continue;
                        uint32_t nt = osrs_world_pack_tile((uint32_t)nx, (uint32_t)ny, (uint32_t)dp);
                        uint32_t h = (nt * 2654435761u) & (HT_SIZE - 1);
                        while (vis_g[h] == vgen && vis_k[h] != nt) h = (h + 1) & (HT_SIZE - 1);
                        if (vis_g[h] != vgen && qt < BFS_CAP) vis_g[h] = vgen, vis_k[h] = nt, qbuf[qt++] = nt;
                    }
                    for (int dir = 0; dir < 4; dir++) {
                        int nx = cx - wdx[dir], ny = cy - wdy[dir];
                        uint32_t nz = wb_zone_of(b, nx, ny, dp);
                        uint32_t ntile = osrs_world_pack_tile((uint32_t)nx, (uint32_t)ny, (uint32_t)dp);
                        for (uint32_t li = zbegin[nz]; li < zbegin[nz + 1]; li++) {
                            if (!open_door[li] || b->locs[li].tile != ntile || (b->locs[li].shape_angle & 3) != dir) continue;
                            if (!wb_step_at(b, nx, ny, dp) || (wb_flags_at(b, nx, ny, dp) & OSRS_WORLD_FLOOR_BLOCKED) ||
                                (dp > 0 && !wb_terrain_at(b, nx, ny, dp)))
                                continue;
                            uint32_t h = (ntile * 2654435761u) & (HT_SIZE - 1);
                            while (vis_g[h] == vgen && vis_k[h] != ntile) h = (h + 1) & (HT_SIZE - 1);
                            if (vis_g[h] != vgen && qt < BFS_CAP) vis_g[h] = vgen, vis_k[h] = ntile, qbuf[qt++] = ntile;
                        }
                    }
                    (void)czt;
                }
                if (capped) continue;
                int nz = 0;
                for (int qi = 0; qi < qt; qi++) {
                    int cx = (int)osrs_world_tile_x(qbuf[qi]), cy = (int)osrs_world_tile_y(qbuf[qi]);
                    for (int zx = -1; zx <= 0; zx++)
                        for (int zy = -1; zy <= 0; zy++) {
                            uint32_t z = wb_zone_of(b, cx + zx * 8, cy + zy * 8, dp);
                            int dup = 0;
                            for (int j = 0; j < nz; j++)
                                if (zlist[j] == z) {
                                    dup = 1;
                                    break;
                                }
                            if (!dup && nz < 4096) zlist[nz++] = z;
                        }
                }
                int has_exit = 0;
                for (int zi = 0; zi < nz && !has_exit; zi++) {
                    for (uint32_t li = zbegin[zlist[zi]]; li < zbegin[zlist[zi] + 1] && !has_exit; li++) {
                        if (loc_head[li] < 0) continue;
                        const WbLoc* tl = &b->locs[li];
                        const LocDef* td = defs_loc(&b->defs, (int)tl->cache_id);
                        OsrsLocReach exit_reach = wb_loc_reach(tl, td);
                        int trw = osrs_reach_rotated_width(&exit_reach), trh = osrs_reach_rotated_length(&exit_reach);
                        int tlx = (int)osrs_world_tile_x(tl->tile), tly = (int)osrs_world_tile_y(tl->tile);
                        int near = 0;
                        for (int tx = tlx - 1; tx <= tlx + trw && !near; tx++)
                            for (int ty = tly - 1; ty <= tly + trh && !near; ty++) {
                                uint32_t tt = osrs_world_pack_tile((uint32_t)tx, (uint32_t)ty, (uint32_t)dp);
                                uint32_t h = (tt * 2654435761u) & (HT_SIZE - 1);
                                while (vis_g[h] == vgen && vis_k[h] != tt) h = (h + 1) & (HT_SIZE - 1);
                                if (vis_g[h] != vgen) continue;
                                if (wb_can_interact(b, tx, ty, tlx, tly, &exit_reach, td->interact_type, dp)) near = 1;
                            }
                        if (!near) continue;
                        for (int rei = loc_head[li]; rei >= 0 && !has_exit; rei = edge_next[rei]) {
                            if (!alive[rei] || b->edges[rei].edge.dest == OSRS_WORLD_NO_TILE) continue;
                            uint32_t rdest = b->edges[rei].edge.dest;
                            uint32_t h = (rdest * 2654435761u) & (HT_SIZE - 1);
                            while (vis_g[h] == vgen && vis_k[h] != rdest) h = (h + 1) & (HT_SIZE - 1);
                            if (vis_g[h] != vgen) has_exit = 1;
                        }
                    }
                }
                if (!has_exit) bad_exit = 1;
            }
            if (bad_exit) {
                alive[ei] = 0;
                dropped++;
                dropped_no_exit++;
            }
        }
        if (!dropped) break;
    }

    int kept = gen_first;
    for (int ei = gen_first; ei < b->edge_count; ei++) {
        if (!alive[ei]) {
            const WbLoc* l = &b->locs[b->edges[ei].owner];
            fprintf(stderr, "world: PRUNED GENERIC CLIMB loc %u '%s' at %u %u %u -> %u %u %u\n", l->cache_id,
                b->ops.items[b->edges[ei].edge.op], osrs_world_tile_x(l->tile), osrs_world_tile_y(l->tile), osrs_world_tile_plane(l->tile),
                osrs_world_tile_x(b->edges[ei].edge.dest), osrs_world_tile_y(b->edges[ei].edge.dest), osrs_world_tile_plane(b->edges[ei].edge.dest));
            continue;
        }
        b->edges[kept++] = b->edges[ei];
    }
    b->edge_count = kept;
    printf("world: generic climb prune kept %d, rejected %d blocked/step0/no-floor, %d one-way/no-exit\n",
        kept - gen_first, dropped_blocked, dropped_no_exit);
    free(zbegin), free(loc_head), free(edge_next), free(alive), free(open_door), free(qbuf), free(vis_k), free(vis_g), free(zlist);
}

/* Climb ops with no transport row. Candidates: LostCity ladders.rs2:154-161 and OpenRune LadderScript.kt:38-46 keep
   x,y and move one plane; OpenRune DungeonLadderScript.kt:19-21 keeps the plane and moves y by 6400, down from the
   surface and up from below it (y >= 6400) on plane 0. A plain "Climb" may go either way. An op emits an edge only
   when exactly one candidate is landable, else it is listed on stderr. A "Climb" on a def that also offers Climb-up
   and Climb-down is the "Climb up or down?" dialogue (LadderScript.kt:48-55) and is covered by those ops. */
static void wb_generic_climbs(WorldBake* b) {
    int gen_first = b->edge_count;
    int emitted[2] = {0}, none = 0, ambiguous = 0, dialogue = 0;
    int op_up = wb_op_id(b, "Climb-up"), op_down = wb_op_id(b, "Climb-down"), op_climb = wb_op_id(b, "Climb");
    uint8_t* has_edge_op = calloc((size_t)b->loc_count * 3, 1);
    for (int i = 0; i < b->edge_count; i++) {
        const WbEdge2* e = &b->edges[i];
        if (e->kind != WB_OWNER_LOC) continue;
        int k = e->edge.op == op_up ? WB_CLIMB_UP : e->edge.op == op_down ? WB_CLIMB_DOWN : e->edge.op == op_climb ? WB_CLIMB_EITHER : WB_CLIMB_NONE;
        if (k != WB_CLIMB_NONE) has_edge_op[(size_t)e->owner * 3 + (size_t)k] = 1;
    }
    for (int i = 0; i < b->loc_count; i++) {
        const WbLoc* l = &b->locs[i];
        const LocDef* def = defs_loc(&b->defs, (int)l->cache_id);
        int offers[3] = {0};
        for (int k = 0; k < 5; k++)
            if (def->ops[k]) {
                offers[WB_CLIMB_UP] |= !strcmp(def->ops[k], "Climb-up");
                offers[WB_CLIMB_DOWN] |= !strcmp(def->ops[k], "Climb-down");
                offers[WB_CLIMB_EITHER] |= !strcmp(def->ops[k], "Climb");
            }
        uint32_t x = osrs_world_tile_x(l->tile), y = osrs_world_tile_y(l->tile), plane = osrs_world_tile_plane(l->tile);
        for (WbClimb kind = WB_CLIMB_UP; kind <= WB_CLIMB_EITHER; kind++) {
            if (!offers[kind] || has_edge_op[(size_t)i * 3 + (size_t)kind]) continue;
            if (kind == WB_CLIMB_EITHER && offers[WB_CLIMB_UP] && offers[WB_CLIMB_DOWN]) {
                dialogue++;
                continue;
            }
            uint32_t cand[4];
            int up[4], n = 0;
            if (kind != WB_CLIMB_DOWN) {
                if (plane < 3) up[n] = 1, cand[n++] = osrs_world_pack_tile(x, y, plane + 1);
                if (plane == 0 && y >= 6400) up[n] = 1, cand[n++] = osrs_world_pack_tile(x, y - 6400, 0);
            }
            if (kind != WB_CLIMB_UP) {
                if (plane > 0) up[n] = 0, cand[n++] = osrs_world_pack_tile(x, y, plane - 1);
                if (plane == 0 && y < 6400) up[n] = 0, cand[n++] = osrs_world_pack_tile(x, y + 6400, 0);
            }
            int pick = -1, landable = 0;
            for (int c = 0; c < n; c++)
                if (wb_landable(b, cand[c])) pick = c, landable++;
            const char* op = kind == WB_CLIMB_UP ? "Climb-up" : kind == WB_CLIMB_DOWN ? "Climb-down" : "Climb";
            if (landable != 1) {
                fprintf(stderr, "world: %s GENERIC CLIMB loc %u '%s' at %u %u %u: %d of %d candidates landable\n", landable ? "AMBIGUOUS" : "NO",
                    l->cache_id, op, x, y, plane, landable, n);
                landable ? ambiguous++ : none++;
                continue;
            }
            OsrsWorldEdge e = {
                .origin = l->tile,
                .dest = cand[pick],
                .op = (uint16_t)wb_op_id(b, op),
                .source = (uint8_t)(up[pick] ? OSRS_WORLD_EDGE_GENERIC_CLIMB_UP : OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN),
            };
            wb_push_edge(b, WB_OWNER_LOC, (uint32_t)i, e);
            emitted[osrs_world_tile_plane(cand[pick]) == plane]++;
        }
    }
    free(has_edge_op);
    printf("world: generic climb edges %d plane +-1, %d dungeon y +-6400; dropped %d with no landable destination, %d ambiguous "
           "(listed on stderr); %d dialogue Climb ops covered by Climb-up/Climb-down\n",
        emitted[0], emitted[1], none, ambiguous, dialogue);
    wb_prune_generic_climbs(b, gen_first);
}

/* Climb op dir's edge (Climb-up 1, Climb-down -1) of the loc nearest landing within WB_LOC_EDGE_RADIUS on its plane, onto the next floor;
   -1 for none. */
static int wb_floor_step(WorldBake* b, uint32_t landing, int op, int dir) {
    int best = -1, best_d = INT_MAX;
    for (int i = 0; i < b->edge_count; i++) {
        const WbEdge2* e = &b->edges[i];
        if (e->kind != WB_OWNER_LOC || e->edge.op != op ||
            (int)osrs_world_tile_plane(e->edge.dest) != (int)osrs_world_tile_plane(landing) + dir || !wb_near(&b->locs[e->owner], landing, 8))
            continue;
        int d = wb_loc_dist(b, &b->locs[e->owner], landing);
        if (d <= WB_LOC_EDGE_RADIUS && d < best_d) best = i, best_d = d;
    }
    return best;
}

/* Top-floor and Bottom-floor (Lumbridge Castle, lighthouse and Fortis staircases, the Grand Tree ladders): the loc's own Climb-up
   (Climb-down) edge, then from each landing the next floor's, to the last floor. One edge per own edge, with its origin, source and
   requirement. */
static void wb_floor_jumps(WorldBake* b) {
    static const char* const jump[2] = {"Top-floor", "Bottom-floor"};
    int step_op[2] = {wb_op_id(b, "Climb-up"), wb_op_id(b, "Climb-down")}, emitted = 0, n = b->edge_count;
    for (int i = 0; i < n; i++) {
        const WbEdge2 first = b->edges[i];
        if (first.kind != WB_OWNER_LOC) continue;
        const LocDef* def = defs_loc(&b->defs, (int)b->locs[first.owner].cache_id);
        for (int k = 0; k < 2; k++) {
            const char* op = NULL;
            for (int o = 0; o < 5; o++)
                if (def->ops[o] && !strcasecmp(def->ops[o], jump[k])) op = def->ops[o];
            if (!op || first.edge.op != step_op[k]) continue;
            OsrsWorldEdge e = first.edge;
            int hops = 0;
            for (int s; (s = wb_floor_step(b, e.dest, step_op[k], k ? -1 : 1)) >= 0; hops++) e.dest = b->edges[s].edge.dest;
            if (!hops) {
                fprintf(stderr, "world: NO FLOOR JUMP loc %u '%s' at %u %u %u: no %s past the first floor\n", b->locs[first.owner].cache_id, op,
                    osrs_world_tile_x(first.edge.origin), osrs_world_tile_y(first.edge.origin), osrs_world_tile_plane(first.edge.origin),
                    b->ops.items[step_op[k]]);
                continue;
            }
            e.op = (uint16_t)wb_op_id(b, op);
            wb_push_edge(b, WB_OWNER_LOC, first.owner, e);
            emitted++;
        }
    }
    printf("world: %d Top-floor/Bottom-floor edges\n", emitted);
}

typedef struct {
    FILE* f;
    uint64_t offset, hash;
    OsrsWorldHeader header;
} WbWriter;

static void wb_section(WbWriter* w, OsrsWorldSectionId id, const void* data, uint64_t count, uint32_t stride) {
    static const uint8_t zero[64];
    uint64_t pad = (64 - (w->offset & 63)) & 63;
    fwrite(zero, 1, (size_t)pad, w->f);
    w->hash = osrs_world_fnv(w->hash, zero, (size_t)pad);
    w->offset += pad;
    w->header.sections[id] = (OsrsWorldSection){w->offset, count, stride, 0};
    if (count) fwrite(data, stride, (size_t)count, w->f);
    w->hash = osrs_world_fnv(w->hash, data, (size_t)(count * stride));
    w->offset += count * stride;
}

static void export_world(OsrsCache* cache, const char* out_dir, const char* openrune, const char* shortest_path, const char* exclude_tsv,
    const char* respawn_tsv, const char* keep_tsv, const char* obj_fix_tsv, const char* drop_tsv, const char* lostcity, const char* move_tsv,
    const char* restrict_tsv, const char* order_tsv, const char* edge_fix_tsv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    double t0 = osrs_now_ms();
    static WorldBake b;
    b.cache = cache;
    b.defs = (Defs){.cache = cache};
    b.npc_files = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    b.flags.row_size = 256, b.steps.row_size = 64, b.areas.row_size = 128;
    wb_strings_add(&b.ops, "");
    wb_strings_add(&b.reqs, "");

    int present[65536], present_count = 0;
    for (int id = 0; id < 65536; id++)
        if (map_square_present(cache, id >> 8, id & 255)) present[present_count++] = id;
    b.slot_count = present_count + 1;
    assert(b.slot_count < 65536);
    b.slot_region = calloc((size_t)b.slot_count, sizeof(uint16_t));
    b.slot_region[OSRS_WORLD_VOID_SLOT] = 0xFFFF;
    for (int i = 0; i < present_count; i++) {
        b.region_slot[present[i]] = (uint16_t)(i + 1);
        b.slot_region[i + 1] = (uint16_t)present[i];
    }
    size_t zones = (size_t)b.slot_count << 8;
    b.zone_step_ref = calloc(zones, sizeof(uint32_t));
    b.zone_flag_ref = calloc(zones, sizeof(uint32_t));
    b.zone_area_ref = calloc(zones, sizeof(uint16_t));
    b.terrain = calloc((size_t)b.slot_count * 4 * 64, sizeof(uint64_t));
    uint32_t void_flags[64];
    uint8_t void_steps[64] = {0};
    uint16_t void_area[64] = {0};
    for (int i = 0; i < 64; i++) void_flags[i] = OSRS_WORLD_UNALLOCATED;
    uint32_t void_refs = wb_pool_add(&b.flags, void_flags) | wb_pool_add(&b.steps, void_steps) | wb_pool_add(&b.areas, void_area);
    assert(void_refs == 0);

    WbAreas areas = {0};
    char path[4096];
    snprintf(path, sizeof(path), "%s/.data/raw-cache/map/area", openrune);
    char** area_files;
    int area_file_count = wb_dir_files(path, ".toml", &area_files);
    for (int i = 0; i < area_file_count; i++) {
        char file[4096];
        snprintf(file, sizeof(file), "%s/%s", path, area_files[i]);
        wb_load_area_file(&areas, file);
    }
    WbAreaSet area_set = wb_area_set(&areas);
    wb_load_keep(&b, keep_tsv);
    wb_load_drops(&b, drop_tsv);

    for (int i = 0; i < present_count; i++) wb_square(&b, &area_set, present[i] >> 8, present[i] & 255, (uint32_t)(i + 1));
    wb_check_drops(&b);
    double t_squares = osrs_now_ms();
    qsort(b.locs, (size_t)b.loc_count, sizeof(WbLoc), wb_cmp_loc);
    wb_load_spawns(&b, openrune, lostcity, exclude_tsv, respawn_tsv, move_tsv, restrict_tsv);
    wb_load_obj_spawns(&b, openrune, obj_fix_tsv);
    wb_load_edges(&b, shortest_path, edge_fix_tsv);
    wb_audit_landings(&b);
    wb_generic_climbs(&b);
    wb_floor_jumps(&b);
    qsort(b.edges, (size_t)b.edge_count, sizeof(WbEdge2), wb_cmp_edge);
    assert(b.edge_count < 65535);

    int loc_limit = b.defs.loc_files.file_ids[b.defs.loc_files.file_count - 1] + 1;
    uint16_t* def_index = malloc(sizeof(uint16_t) * (size_t)loc_limit);
    memset(def_index, 0xFF, sizeof(uint16_t) * (size_t)loc_limit);
    uint8_t* wanted = calloc((size_t)loc_limit, 1);
    for (int i = 0; i < b.loc_count; i++) wanted[b.locs[i].cache_id] = 1;
    for (int id = 0; id < b.keep_limit && id < loc_limit; id++) wanted[id] |= b.keep[id];
    /* world_def_order.tsv: the def table's cache ids in index order. Each listed def keeps its index (one nothing wants any more stays,
       dead), newly wanted defs append in cache order, and the whole order goes to <out_dir>/world_def_order.tsv for world_regen.sh: def
       indices reach the obs (a loc record carries its shown def index), so no addition renumbers a def. */
    WbText ord = wb_read_text(order_tsv);
    char* ord_cursor = ord.data;
    int listed = 0;
    for (char* line; (line = wb_next_line(&ord_cursor));) {
        if (!*line || line[0] == '#') continue;
        int id = atoi(line);
        if (id < 0 || id >= loc_limit || def_index[id] != 0xFFFF) {
            fprintf(stderr, "world: %s: bad or repeated def '%s'\n", order_tsv, line);
            abort();
        }
        def_index[id] = (uint16_t)listed++, wanted[id] = 1;
    }
    free(ord.data);
    for (int changed = 1; changed;) {
        changed = 0;
        for (int id = 0; id < loc_limit; id++) {
            if (!wanted[id]) continue;
            const LocDef* d = defs_loc(&b.defs, id);
            for (int k = 0; k < d->multi_count; k++) {
                int t = loc_multi_id(d, k);
                assert(t < loc_limit);
                if (t >= 0 && !wanted[t]) wanted[t] = 1, changed = 1;
            }
            if (d->multi_fallback) {
                int t = d->multi_fallback[0] << 8 | d->multi_fallback[1];
                assert(t == 0xFFFF || t < loc_limit);
                if (t != 0xFFFF && !wanted[t]) wanted[t] = 1, changed = 1;
            }
        }
    }
    int def_count = listed;
    for (int id = 0; id < loc_limit; id++)
        if (wanted[id] && def_index[id] == 0xFFFF) def_index[id] = (uint16_t)def_count++;
    assert(def_count < 0xFFFF);
    OsrsWorldLocDef* defs_out = calloc((size_t)def_count, sizeof(OsrsWorldLocDef));
    uint32_t* def_cache_id = calloc((size_t)def_count, sizeof(uint32_t));
    uint16_t* multi = NULL;
    int multi_count = 0;
    for (int id = 0; id < loc_limit; id++) {
        if (!wanted[id]) continue;
        const LocDef* d = defs_loc(&b.defs, id);
        OsrsWorldLocDef* o = &defs_out[def_index[id]];
        def_cache_id[def_index[id]] = (uint32_t)id;
        for (int k = 0; k < 5; k++) o->op[k] = d->ops[k] ? (uint16_t)wb_op_id(&b, d->ops[k]) : 0;
        assert(d->size_x > 0 && d->size_x < 256 && d->size_y > 0 && d->size_y < 256);
        o->size_x = (uint8_t)d->size_x, o->size_y = (uint8_t)d->size_y;
        o->blockwalk = (uint8_t)d->interact_type;
        o->block_access = (uint8_t)d->block_access;
        o->flags = (uint8_t)((d->blocks_projectile ? OSRS_WORLD_LOC_BLOCK_RANGE : 0) | (d->break_route ? OSRS_WORLD_LOC_BREAK_ROUTE : 0) |
            (d->multi_varp >= 0 ? OSRS_WORLD_LOC_MULTI_VARP : 0));
        o->multi_var = OSRS_WORLD_NONE16;
        if (!d->multi_count) continue;
        o->multi_var = (uint16_t)(d->multi_varbit >= 0 ? d->multi_varbit : d->multi_varp);
        assert(d->multi_varbit >= 0 || d->multi_varp >= 0);
        int n = d->multi_count + 1;
        o->multi_first = (uint32_t)multi_count;
        o->multi_count = (uint16_t)n;
        multi = realloc(multi, sizeof(uint16_t) * (size_t)(multi_count + n));
        for (int k = 0; k < d->multi_count; k++) {
            int t = loc_multi_id(d, k);
            multi[multi_count++] = t < 0 ? OSRS_WORLD_NONE16 : def_index[t];
        }
        int fallback = d->multi_fallback ? (d->multi_fallback[0] << 8 | d->multi_fallback[1]) : 0xFFFF;
        multi[multi_count++] = fallback == 0xFFFF ? OSRS_WORLD_NONE16 : def_index[fallback];
    }
    snprintf(path, sizeof(path), "%s/world_def_order.tsv", out_dir);
    FILE* order_out = fopen(path, "w");
    fprintf(order_out, "# world.bin loc def table, cache ids in def index order (the bake keeps each listed def at its index and appends new ones).\n");
    for (int i = 0; i < def_count; i++) fprintf(order_out, "%u\n", def_cache_id[i]);
    fclose(order_out);
    printf("world: %d loc defs, %d at their world_def_order.tsv index, %d appended\n", def_count, listed, def_count - listed);

    OsrsWorldLoc* locs_out = calloc((size_t)b.loc_count, sizeof(OsrsWorldLoc));
    uint32_t* zone_loc_begin = calloc(zones + 1, sizeof(uint32_t));
    for (int i = 0; i < b.loc_count; i++) {
        locs_out[i] = (OsrsWorldLoc){.def = def_index[b.locs[i].cache_id], .tile = b.locs[i].zone_tile, .shape_angle = b.locs[i].shape_angle,
            .edge_first = OSRS_WORLD_NONE16};
        zone_loc_begin[b.locs[i].zone + 1]++;
    }
    for (size_t z = 0; z < zones; z++) zone_loc_begin[z + 1] += zone_loc_begin[z];
    OsrsWorldNpcSpawn* spawns_out = calloc((size_t)b.spawn_count, sizeof(OsrsWorldNpcSpawn));
    uint32_t* spawn_begin = calloc((size_t)b.slot_count + 1, sizeof(uint32_t));
    for (int i = 0; i < b.spawn_count; i++) {
        const WbSpawn* s = &b.spawns[i];
        spawns_out[i] = (OsrsWorldNpcSpawn){.tile = s->tile, .npc = (uint16_t)s->npc, .respawn_ticks = s->respawn, .wander = s->wander,
            .edge_first = OSRS_WORLD_NONE16, .move = s->move};
        spawn_begin[(s->zone >> 8) + 1]++;
    }
    for (int s = 0; s < b.slot_count; s++) spawn_begin[s + 1] += spawn_begin[s];
    OsrsWorldEdge* edges_out = calloc((size_t)b.edge_count + 1, sizeof(OsrsWorldEdge));
    for (int i = 0; i < b.edge_count; i++) {
        const WbEdge2* e = &b.edges[i];
        edges_out[i] = e->edge;
        uint16_t* first = e->kind == WB_OWNER_LOC ? &locs_out[e->owner].edge_first : &spawns_out[e->owner].edge_first;
        uint8_t* count = e->kind == WB_OWNER_LOC ? &locs_out[e->owner].edge_count : &spawns_out[e->owner].edge_count;
        if (*first == OSRS_WORLD_NONE16) *first = (uint16_t)i;
        assert(*count < 255);
        (*count)++;
    }

    /* op strings sorted, so op ids do not depend on the order rows were matched */
    int op_count = b.ops.count;
    int* order = malloc(sizeof(int) * (size_t)op_count);
    for (int i = 0; i < op_count; i++) order[i] = i;
    for (int i = 1; i < op_count; i++)
        for (int j = i; j > 1 && strcmp(b.ops.items[order[j - 1]], b.ops.items[order[j]]) > 0; j--) {
            int t = order[j];
            order[j] = order[j - 1], order[j - 1] = t;
        }
    uint16_t* remap = malloc(sizeof(uint16_t) * (size_t)op_count);
    for (int i = 0; i < op_count; i++) remap[order[i]] = (uint16_t)i;
    for (int i = 0; i < def_count; i++)
        for (int k = 0; k < 5; k++) defs_out[i].op[k] = remap[defs_out[i].op[k]];
    for (int i = 0; i < b.edge_count; i++) edges_out[i].op = remap[edges_out[i].op];
    char* strings = NULL;
    size_t strings_size = 0;
    uint32_t* op_offsets = malloc(sizeof(uint32_t) * (size_t)op_count);
    uint32_t* req_offsets = malloc(sizeof(uint32_t) * (size_t)b.reqs.count);
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < (pass ? b.reqs.count : op_count); i++) {
            const char* s = pass ? b.reqs.items[i] : b.ops.items[order[i]];
            size_t n = strlen(s) + 1;
            (pass ? req_offsets : op_offsets)[i] = (uint32_t)strings_size;
            strings = realloc(strings, strings_size + n);
            memcpy(strings + strings_size, s, n);
            strings_size += n;
        }
    assert(b.reqs.count < 65536);

    snprintf(path, sizeof(path), "%s/world.bin", out_dir);
    WbWriter w = {.f = fopen(path, "wb"), .hash = OSRS_WORLD_FNV_SEED};
    assert(w.f);
    w.header = (OsrsWorldHeader){.magic = OSRS_WORLD_MAGIC, .version = OSRS_WORLD_VERSION, .slot_count = (uint32_t)b.slot_count,
        .section_count = OSRS_WORLD_SEC_COUNT, .cache_hash = osrs_world_cache_hash(cache)};
    fwrite(&w.header, sizeof(w.header), 1, w.f);
    w.offset = sizeof(w.header);
    wb_section(&w, OSRS_WORLD_SEC_REGION_SLOT, b.region_slot, 65536, 2);
    wb_section(&w, OSRS_WORLD_SEC_SLOT_REGION, b.slot_region, (uint64_t)b.slot_count, 2);
    wb_section(&w, OSRS_WORLD_SEC_ZONE_STEP_REF, b.zone_step_ref, zones, 4);
    wb_section(&w, OSRS_WORLD_SEC_ZONE_FLAG_REF, b.zone_flag_ref, zones, 4);
    wb_section(&w, OSRS_WORLD_SEC_ZONE_AREA_REF, b.zone_area_ref, zones, 2);
    wb_section(&w, OSRS_WORLD_SEC_STEP_POOL, b.steps.rows, b.steps.count, 64);
    wb_section(&w, OSRS_WORLD_SEC_FLAG_POOL, b.flags.rows, b.flags.count, 256);
    wb_section(&w, OSRS_WORLD_SEC_AREA_POOL, b.areas.rows, b.areas.count, 128);
    wb_section(&w, OSRS_WORLD_SEC_ZONE_LOC_BEGIN, zone_loc_begin, zones + 1, 4);
    wb_section(&w, OSRS_WORLD_SEC_LOCS, locs_out, (uint64_t)b.loc_count, sizeof(OsrsWorldLoc));
    wb_section(&w, OSRS_WORLD_SEC_LOC_DEFS, defs_out, (uint64_t)def_count, sizeof(OsrsWorldLocDef));
    wb_section(&w, OSRS_WORLD_SEC_LOC_DEF_CACHE_ID, def_cache_id, (uint64_t)def_count, 4);
    wb_section(&w, OSRS_WORLD_SEC_LOC_DEF_INDEX, def_index, (uint64_t)loc_limit, 2);
    wb_section(&w, OSRS_WORLD_SEC_MULTI_TARGETS, multi, (uint64_t)multi_count, 2);
    wb_section(&w, OSRS_WORLD_SEC_EDGES, edges_out, (uint64_t)b.edge_count, sizeof(OsrsWorldEdge));
    wb_section(&w, OSRS_WORLD_SEC_REQ_OFFSETS, req_offsets, (uint64_t)b.reqs.count, 4);
    wb_section(&w, OSRS_WORLD_SEC_OP_OFFSETS, op_offsets, (uint64_t)op_count, 4);
    wb_section(&w, OSRS_WORLD_SEC_STRINGS, strings, strings_size, 1);
    wb_section(&w, OSRS_WORLD_SEC_NPC_SPAWNS, spawns_out, (uint64_t)b.spawn_count, sizeof(OsrsWorldNpcSpawn));
    wb_section(&w, OSRS_WORLD_SEC_NPC_SPAWN_BEGIN, spawn_begin, (uint64_t)b.slot_count + 1, 4);
    wb_section(&w, OSRS_WORLD_SEC_OBJ_SPAWNS, b.objs, (uint64_t)b.obj_count, sizeof(OsrsWorldObjSpawn));
    uint64_t size = w.offset;
    w.header.content_hash = w.hash;
    fseek(w.f, 0, SEEK_SET);
    fwrite(&w.header, sizeof(w.header), 1, w.f);
    fclose(w.f);

    int with_ops = 0, multis = 0;
    for (int i = 0; i < b.loc_count; i++) {
        const OsrsWorldLocDef* d = &defs_out[locs_out[i].def];
        with_ops += (d->op[0] | d->op[1] | d->op[2] | d->op[3] | d->op[4]) != 0;
        multis += d->multi_count != 0;
    }
    printf("world: %d squares, %u flag zones, %u step zones, %u area zones unique of %zu\n", present_count, b.flags.count, b.steps.count,
        b.areas.count, zones);
    printf("world: %d interactive placements (%d with ops, %d multiloc), %d dropped below a bridge, %d defs, %d op strings\n", b.loc_count,
        with_ops, multis, b.locs_dropped_below_bridge, def_count, op_count);
    printf("world: %d edges, %d npc spawns, %d obj spawns, %llu bytes, content %016llx cache %016llx\n", b.edge_count, b.spawn_count,
        b.obj_count, (unsigned long long)size, (unsigned long long)w.header.content_hash, (unsigned long long)w.header.cache_hash);
    printf("world: squares %.0f ms, total %.0f ms\n", t_squares - t0, osrs_now_ms() - t0);
}
