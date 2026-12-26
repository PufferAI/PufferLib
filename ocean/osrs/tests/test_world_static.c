/* world.bin contract: content hash, step masks agree with the flags the reader returns everywhere, encounter
   collision matches the encounter exporter when cmaps are present, wiki and cs2 area values, spawn and placement counts.
   OSRS_WORLD_BIN, OSRS_WORLD_CMAP_DIR (default ocean/osrs/data). */
#include <signal.h>
#include <sys/wait.h>

#include "ocean/osrs/world/world_static.h"

static int failures;
#define CHECK(c) ((c) ? (void)0 : (void)(fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), failures++))

static const char* env_or(const char* name, const char* fallback) {
    const char* v = getenv(name);
    return v && v[0] ? v : fallback;
}

static void expect_rejected(const char* path, const OsrsWorldHeader* h, size_t size, const char* reason) {
    FILE* errors = tmpfile();
    if (!errors) abort();
    pid_t pid = fork();
    if (pid < 0) abort();
    if (!pid) {
        if (dup2(fileno(errors), STDERR_FILENO) < 0) _exit(1);
        if (h) osrs_world_bind(path, h, size);
        else osrs_world_open(path);
        _exit(0);
    }
    int status;
    if (waitpid(pid, &status, 0) != pid || fseek(errors, 0, SEEK_SET)) abort();
    char message[512];
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    CHECK(fgets(message, sizeof(message), errors) && strstr(message, path) && strstr(message, reason));
    if (fclose(errors)) abort();
}

static void test_loading(const OsrsWorldStatic* w) {
    expect_rejected("", NULL, 0, "empty world.bin path");
    expect_rejected(".", NULL, 0, "regular world.bin file");
    char empty[] = "/tmp/osrs-empty-XXXXXX";
    int tmp = mkstemp(empty);
    if (tmp < 0 || close(tmp)) abort();
    expect_rejected(empty, NULL, 0, "header");
    if (unlink(empty)) abort();
    expect_rejected(empty, NULL, 0, "cannot open");

    /* Mutate a private mapping: section metadata is not covered by the payload hash. */
    const char* path = "invalid.bin";
    int fd = open(osrs_world_bin_path(), O_RDONLY);
    if (fd < 0) abort();
    OsrsWorldHeader* h = mmap(NULL, w->size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (h == MAP_FAILED || close(fd)) abort();
    expect_rejected(path, h, w->size - 1, "obj_spawns");
    h->version++;
    expect_rejected(path, h, w->size, "version");
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_REGION_SLOT].offset = UINT64_MAX - 63;
    expect_rejected(path, h, w->size, "region_slot");
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_SLOT_REGION].offset = h->sections[OSRS_WORLD_SEC_REGION_SLOT].offset;
    expect_rejected(path, h, w->size, "slot_region");
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_FLAG_POOL].count = UINT64_C(1) << 56;
    expect_rejected(path, h, w->size, "flag_pool");
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_ZONE_LOC_BEGIN].count--;
    expect_rejected(path, h, w->size, "zone_loc_begin");
    *h = *w->header;
    h->content_hash ^= 1;
    expect_rejected(path, h, w->size, "content hash");
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_NPC_SPAWNS].count--;
    expect_rejected(path, h, w->size, "npc_spawn_begin");
    /* Hide a suffix or an aligned prefix of ground spawns without changing the payload or its hash. */
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_OBJ_SPAWNS].count--;
    expect_rejected(path, h, w->size, "obj_spawns");
    *h = *w->header;
    h->sections[OSRS_WORLD_SEC_OBJ_SPAWNS].offset += 16 * sizeof(OsrsWorldObjSpawn);
    h->sections[OSRS_WORLD_SEC_OBJ_SPAWNS].count -= 16;
    expect_rejected(path, h, w->size, "obj_spawns");
    *h = *w->header;
    uint32_t* steps = (uint32_t*)((uint8_t*)h + h->sections[OSRS_WORLD_SEC_ZONE_STEP_REF].offset);
    steps[0] = UINT32_MAX;
    h->content_hash = osrs_world_fnv(OSRS_WORLD_FNV_SEED, h + 1, w->size - sizeof(*h));
    expect_rejected(path, h, w->size, "zone pool");
    if (munmap(h, w->size)) abort();

    CHECK(w->zone_npc_begin[0] == 0 && w->zone_obj_begin[0] == 0);
    for (uint32_t z = 0; z < w->slot_count << 8; z++) {
        CHECK(w->zone_npc_begin[z] <= w->zone_npc_begin[z + 1]);
        CHECK(w->zone_obj_begin[z] <= w->zone_obj_begin[z + 1]);
        for (uint32_t i = w->zone_npc_begin[z]; i < w->zone_npc_begin[z + 1]; i++)
            CHECK(osrs_world_spawn_zone(w, w->npc_spawns[i].tile) == z);
        for (uint32_t i = w->zone_obj_begin[z]; i < w->zone_obj_begin[z + 1]; i++)
            CHECK(osrs_world_spawn_zone(w, w->obj_spawns[i].tile) == z);
    }
    CHECK(w->zone_npc_begin[w->slot_count << 8] == w->npc_spawn_count);
    CHECK(w->zone_obj_begin[w->slot_count << 8] == w->obj_spawn_count);
}

static void test_void(const OsrsWorldStatic* w) {
    CHECK(w->region_slot[255 << 8 | 255] == OSRS_WORLD_VOID_SLOT);
    for (uint32_t t = 0; t < 64; t++) {
        CHECK(osrs_world_flags(w, 255 * 64 + (t >> 3), 255 * 64 + (t & 7), 0) == OSRS_WORLD_UNALLOCATED);
        CHECK(osrs_world_step(w, 255 * 64 + (t >> 3), 255 * 64 + (t & 7), 0) == 0);
    }
    CHECK(osrs_world_step(w, (uint32_t)-1, 3200, 0) == 0);
}

/* Every tile of every present square: the baked step mask equals the mask derived from the flags the reader returns
   for the tile's neighbours, across zone and square borders and into void squares. */
static void test_step_masks_match_flags(const OsrsWorldStatic* w) {
    long tiles = 0, bad = 0;
    for (uint32_t slot = 1; slot < w->slot_count; slot++) {
        uint32_t region = w->slot_region[slot];
        uint32_t x0 = (region >> 8) * 64, y0 = (region & 255) * 64;
        for (uint32_t plane = 0; plane < 4; plane++)
            for (uint32_t x = x0; x < x0 + 64; x++)
                for (uint32_t y = y0; y < y0 + 64; y++) {
                    uint8_t mask = 0;
                    for (int k = 0; k < 9; k++) {
                        int dx = k % 3 - 1, dy = k / 3 - 1, bit = k - (k > 4);
                        if (k == 4) continue;
                        uint32_t dest = osrs_world_walk_flags(osrs_world_flags(w, x + dx, y + dy, plane));
                        uint32_t h = osrs_world_walk_flags(osrs_world_flags(w, x + dx, y, plane));
                        uint32_t v = osrs_world_walk_flags(osrs_world_flags(w, x, y + dy, plane));
                        if (collision_flags_traversable_step(dest, h, v, dx, dy)) mask |= (uint8_t)(1u << bit);
                    }
                    tiles++;
                    if (mask != osrs_world_step(w, x, y, plane) && bad++ < 5)
                        fprintf(stderr, "step mask %u %u %u: baked %02x flags say %02x\n", x, y, plane, osrs_world_step(w, x, y, plane), mask);
                }
    }
    printf("step masks checked on %ld tiles, %ld disagree\n", tiles, bad);
    CHECK(bad == 0);
}

typedef struct {
    const char* name;
    uint32_t plane;
} CmapScene;

/* ocean/osrs/tools/export_assets.sh: `x` rows come from the b238 cache, `l` rows from the live cache. */
static const CmapScene LIVE_SCENES[] = {
    {"tfa_guardian", 0}, {"tfa_ezekiel", 0}, {"tfa_dagonhai", 0}, {"tfa_moia", 0}, {"tfa_bork", 0},
    {"tfa_dreadnoth", 0}, {"tfa_xarth", 0}, {"tfa_ocellus", 1}, {"tfa_nexus", 2},
};
static const CmapScene B238_SCENES[] = {{"zulrah", 0}, {"inferno", 0}, {"colosseum", 0}, {"wilderness", 0}};

typedef enum { CMAP_SAME, CMAP_DIFFER, CMAP_NOT_CHECKED } CmapVerdict;

static int cmap_counts[3];

/* A zone every tile of which reads OSRS_WORLD_UNALLOCATED: one rsmod never allocates (no floor, rule or loc collision), blocked by the
   bake, which the encounter exporter leaves open. */
static int zone_unallocated(const OsrsWorldStatic* w, uint32_t x, uint32_t y, uint32_t plane) {
    for (uint32_t t = 0; t < 64; t++)
        if (osrs_world_flags(w, (x & ~7u) + (t >> 3), (y & ~7u) + (t & 7), plane) != OSRS_WORLD_UNALLOCATED) return 0;
    return 1;
}

/* A scene whose squares are all absent from this cache compares no tiles and is not checked, as is an ungated scene. Tiles the
   exporter leaves open in an unallocated zone are not compared. */
static CmapVerdict compare_cmap(const OsrsWorldStatic* w, const char* dir, const CmapScene* s, int gated) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s.cmap", dir, s->name);
    FILE* check = fopen(path, "rb");
    if (!check) {
        printf("%-14s %s: NOT CHECKED (missing %s)\n", s->name, dir, path);
        return CMAP_NOT_CHECKED;
    }
    fclose(check);
    setenv("OSRS_ASSET_ROOT", dir, 1);
    char rel[256];
    snprintf(rel, sizeof(rel), "%s.cmap", s->name);
    CollisionMap* map = collision_map_load(rel);
    if (!map) {
        CHECK(map != NULL);
        return CMAP_NOT_CHECKED;
    }
    long tiles = 0, bad = 0, absent = 0;
    for (int e = 0; e < REGION_MAP_CAPACITY; e++) {
        if (map->entries[e].key == -1) continue;
        int rx = map->entries[e].key >> 8, ry = map->entries[e].key & 255;
        if (w->region_slot[rx << 8 | ry] == OSRS_WORLD_VOID_SLOT) {
            absent++;
            continue;
        }
        const CollisionRegion* r = map->entries[e].region;
        for (uint32_t p = 0; p < 4; p++)
            for (int lx = 0; lx < 64; lx++)
                for (int ly = 0; ly < 64; ly++) {
                    uint32_t x = (uint32_t)(rx * 64 + lx), y = (uint32_t)(ry * 64 + ly), wp = p + s->plane;
                    uint32_t want = (uint32_t)r->flags[p][lx][ly];
                    uint32_t got = wp < 4 ? osrs_world_walk_flags(osrs_world_flags(w, x, y, wp)) : 0;
                    if (wp < 4 && !want && zone_unallocated(w, x, y, wp)) continue;
                    tiles++;
                    if (want != got && bad++ < 8)
                        fprintf(stderr, "  %s %u %u plane %u: cmap %06x world %06x (raw %08x)\n", s->name, x, y, wp, want, got,
                            wp < 4 ? osrs_world_flags(w, x, y, wp) : 0);
                }
    }
    collision_map_free(map);
    CmapVerdict v = !tiles || !gated ? CMAP_NOT_CHECKED : bad ? CMAP_DIFFER : CMAP_SAME;
    printf("%-14s %s: %ld tiles, %ld differ, %ld squares absent from this cache: %s\n", s->name, dir, tiles, bad, absent,
        v == CMAP_DIFFER ? "DIFFER" : v == CMAP_SAME ? "same" : tiles ? "NOT CHECKED (b238 cmap, ungated)" : "NOT CHECKED (no tiles)");
    return v;
}

/* Live-cache scenes always gate. b238 scenes gate only against a live re-export (OSRS_WORLD_CMAP_STRICT): the shipped
   b238 cmaps predate the live cache, so their diffs are printed and reported not checked. */
static void test_encounter_collision(const OsrsWorldStatic* w) {
    const char* dir = env_or("OSRS_WORLD_CMAP_DIR", "ocean/osrs/data");
    int strict = getenv("OSRS_WORLD_CMAP_STRICT") != NULL;
    for (size_t i = 0; i < sizeof(LIVE_SCENES) / sizeof(LIVE_SCENES[0]); i++) {
        CmapVerdict v = compare_cmap(w, dir, &LIVE_SCENES[i], 1);
        CHECK(v != CMAP_DIFFER);
        cmap_counts[v]++;
    }
    for (size_t i = 0; i < sizeof(B238_SCENES) / sizeof(B238_SCENES[0]); i++) {
        CmapVerdict v = compare_cmap(w, dir, &B238_SCENES[i], strict);
        CHECK(v != CMAP_DIFFER);
        cmap_counts[v]++;
    }
    printf("encounter cmaps: %d same, %d differ, %d NOT CHECKED\n", cmap_counts[CMAP_SAME], cmap_counts[CMAP_DIFFER],
        cmap_counts[CMAP_NOT_CHECKED]);
}

static void test_rotation_laws(void) {
    CHECK(osrs_world_rotate_flags(OSRS_WORLD_WALL_NORTH, 1) == OSRS_WORLD_WALL_EAST);
    CHECK(osrs_world_rotate_flags(OSRS_WORLD_WALL_WEST, 1) == OSRS_WORLD_WALL_NORTH);
    CHECK(osrs_world_rotate_flags(OSRS_WORLD_WALL_NORTH_WEST << OSRS_WORLD_WALL_PROJ_SHIFT, 2) ==
          OSRS_WORLD_WALL_SOUTH_EAST << OSRS_WORLD_WALL_PROJ_SHIFT);
    uint32_t zone[64], once[64], twice[64], back[64];
    for (uint32_t i = 0; i < 64; i++) zone[i] = i * 2654435761u;
    osrs_world_rotate_zone(zone, 1, once);
    osrs_world_rotate_zone(once, 1, twice);
    osrs_world_rotate_zone(twice, 2, back);
    for (int i = 0; i < 64; i++) CHECK(back[i] == zone[i]);
    osrs_world_rotate_zone(zone, 1, once);
    CHECK(once[0 << 3 | 7] == osrs_world_rotate_flags(zone[0], 1));
}

static void test_counts(const OsrsWorldStatic* w) {
    uint32_t with_ops = 0, multi = 0, edges = 0;
    for (uint32_t i = 0; i < w->loc_count; i++) {
        const OsrsWorldLocDef* d = &w->loc_defs[w->locs[i].def];
        with_ops += (d->op[0] | d->op[1] | d->op[2] | d->op[3] | d->op[4]) != 0;
        multi += d->multi_count != 0;
        edges += w->locs[i].edge_count;
    }
    for (uint32_t i = 0; i < w->npc_spawn_count; i++) edges += w->npc_spawns[i].edge_count;
    printf("placements %u (ops %u, multiloc %u), spawns %u, edges %u, slots %u\n", w->loc_count, with_ops, multi, w->npc_spawn_count,
        edges, w->slot_count);
    /* Census of the 2026-11-01 client cache (b241): 2949 squares, 76,271 placed locs
       with ops, 10,473 multilocs. Four multilocs sit below a bridge on plane 0 and are dropped, as rsmod GameMapDecoder
       drops visualLevel < 0. */
    CHECK(w->house_slot == 2949 + 1 && w->slot_count == w->house_slot + OSRS_WORLD_HOUSES);
    CHECK(with_ops == 76271);
    CHECK(multi == 10473 - 4);
    /* 25,864 OpenRune spawns minus the 215 the rows of ocean/osrs/tools/world_npc_exclude.tsv match */
    CHECK(w->npc_spawn_count == 25864 - 215);
    CHECK(edges == w->edge_count);
}

static void test_placement_index(const OsrsWorldStatic* w) {
    for (uint32_t i = 0; i < w->loc_count; i++) {
        const OsrsWorldLoc* l = &w->locs[i];
        CHECK(l->def < w->loc_def_count);
        if (!l->edge_count) continue;
        for (uint32_t e = l->edge_first; e < (uint32_t)l->edge_first + l->edge_count; e++) CHECK(w->edges[e].op != 0);
    }
    uint16_t climb = osrs_world_op_find(w, "Climb-up");
    CHECK(strcmp(osrs_world_op_name(w, climb), "Climb-up") == 0);
}

/* Lumbridge castle (wiki "Lumbridge Castle"): staircase loc 56230 at 3204,3229 climbs to plane 1. */
static void test_lumbridge_stairs(const OsrsWorldStatic* w) {
    uint32_t n;
    const OsrsWorldLoc* l = osrs_world_zone_locs(w, osrs_world_zone(w, 3204, 3229, 0), &n);
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (w->loc_def_cache_id[l[i].def] != 56230 || l[i].tile != osrs_world_zone_tile(3204, 3229)) continue;
        found = 1;
        CHECK(l[i].edge_count >= 1);
        const OsrsWorldEdge* e = &w->edges[l[i].edge_first];
        CHECK(osrs_world_tile_plane(e->dest) == 1);
        CHECK(strcmp(osrs_world_op_name(w, e->op), "Climb-up") == 0);
    }
    CHECK(found);
}

static void test_areas(const OsrsWorldStatic* w) {
    /* wiki "Multicombat area": Lumbridge is single-way, Barbarian Village and Falador are multicombat */
    CHECK(osrs_world_area(w, 3222, 3218, 0) == 0);
    CHECK(osrs_world_area(w, 3082, 3420, 0) & OSRS_WORLD_AREA_MULTI);
    CHECK(osrs_world_area(w, 2965, 3380, 0) & OSRS_WORLD_AREA_MULTI);
    /* cs2 proc wilderness_level: (y - 3520) / 8 + 1 on the surface */
    CHECK(osrs_world_area(w, 3093, 3600, 0) == (OSRS_WORLD_AREA_WILDERNESS | 11));
    CHECK((osrs_world_area(w, 3093, 3520, 0) & OSRS_WORLD_AREA_WILDERNESS) == 0);
    /* wiki "Ferox Enclave": a safe zone inside the Wilderness */
    CHECK((osrs_world_area(w, 3140, 3630, 0) & OSRS_WORLD_AREA_WILDERNESS) == 0);
    /* wiki "Revenant Caves": singles-plus, in the Wilderness */
    uint32_t rev = osrs_world_area(w, 3200, 10100, 0);
    CHECK(rev & OSRS_WORLD_AREA_SINGLES_PLUS);
    CHECK(rev & OSRS_WORLD_AREA_WILDERNESS);
    CHECK((rev & OSRS_WORLD_AREA_WILDY_LEVEL) == (10100 - 155 * 64) / 8 + 1);
}

int main(void) {
    OsrsWorldStatic w = osrs_world_open(osrs_world_bin_path());
    test_loading(&w);
    test_void(&w);
    test_rotation_laws();
    test_counts(&w);
    test_placement_index(&w);
    test_lumbridge_stairs(&w);
    test_areas(&w);
    test_encounter_collision(&w);
    test_step_masks_match_flags(&w);
    osrs_world_close(&w);
    printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
