#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_map.h"
#include "ocean/osrs/cache/osrs_scene_bake.h"
#include "ocean/osrs/osrs_asset_formats.h"
#include "ocean/osrs/osrs_collision.h"
#include "ocean/osrs/world/world_cache.h"

static void flag(int* flags, const MapGrid* g, int plane, int x, int y, int bits) {
    if (map_contains(g, x, y)) flags[map_tile(g, plane, x, y)] |= bits;
}

static void flag_loc(int* flags, const MapGrid* g, int plane, int x, int y, const LocDef* def, int shape, int angle) {
    OsrsWorldLocCollision c = osrs_world_loc_collision((uint32_t)shape, (uint32_t)angle, (uint32_t)def->size_x, (uint32_t)def->size_y,
        (uint32_t)def->interact_type, (uint32_t)def->blocks_projectile, (uint32_t)def->break_route);
    for (int i = 0; i < c.count; i++) flag(flags, g, plane, x + c.dx[i], y + c.dy[i], (int)c.bits[i]);
    for (int ox = 0; ox < c.rect_w; ox++)
        for (int oy = 0; oy < c.rect_h; oy++) flag(flags, g, plane, x + ox, y + oy, (int)c.rect_bits);
}

static int map_loc_plane(const MapGrid* g, const MapLoc* loc) {
    return g->settings[map_tile(g, 1, loc->x, loc->y)] & 2 ? loc->plane - 1 : loc->plane;
}

static int* build_collision(Defs* defs, const MapGrid* g) {
    int* flags = calloc((size_t)MAP_PLANES * g->width * g->height, sizeof(int));
    for (int plane = 0; plane < MAP_PLANES; plane++)
        for (int y = 0; y < g->height; y++)
            for (int x = 0; x < g->width; x++) {
                if (!(g->settings[map_tile(g, plane, x, y)] & 1)) continue;
                int target = g->settings[map_tile(g, 1, x, y)] & 2 ? plane - 1 : plane;
                if (target >= 0) flags[map_tile(g, target, x, y)] |= OSRS_WORLD_BLOCK_WALK;
            }
    for (int i = 0; i < g->loc_count; i++) {
        const MapLoc* loc = &g->locs[i];
        int plane = map_loc_plane(g, loc);
        const LocDef* def = defs_loc(defs, loc->id);
        if (plane < 0) continue;
        flag_loc(flags, g, plane, loc->x, loc->y, def, loc->type, loc->rotation);
    }
    return flags;
}

static void write_collision(const char* path, const MapGrid* g, const int* flags, RegionRect r) {
    FILE* f = fopen(path, "wb");
    assert(f);
    uint32_t header[3] = {COLLISION_MAP_MAGIC, COLLISION_MAP_VERSION, 0};
    for (int rx = r.x0; rx <= r.x1; rx++)
        for (int ry = r.y0; ry <= r.y1; ry++) header[2]++;
    fwrite(header, sizeof(header), 1, f);
    static CollisionRegion region;
    for (int rx = r.x0; rx <= r.x1; rx++)
        for (int ry = r.y0; ry <= r.y1; ry++) {
            int32_t key = rx << 8 | ry;
            int ox = rx * MAP_REGION - g->base_x, oy = ry * MAP_REGION - g->base_y;
            for (int plane = 0; plane < MAP_PLANES; plane++)
                for (int x = 0; x < MAP_REGION; x++)
                    for (int y = 0; y < MAP_REGION; y++)
                        region.flags[plane][x][y] = (int)osrs_world_walk_flags((uint32_t)flags[map_tile(g, plane, ox + x, oy + y)]);
            fwrite(&key, sizeof(key), 1, f);
            fwrite(&region, sizeof(region), 1, f);
        }
    fclose(f);
}

static void export_collision(OsrsCache* cache, const char* out_dir, const char* name, RegionRect r, int plane) {
    Defs defs = {.cache = cache};
    MapGrid g = map_load(cache, r.x0 - 1, r.y0 - 1, r.x1 + 1, r.y1 + 1);
    map_shift_planes(&g, plane);
    int* flags = build_collision(&defs, &g);
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s.cmap", out_dir, name);
    write_collision(path, &g, flags, r);
    free(flags);
    map_free(&g);
}

#include <ctype.h>
#include <dirent.h>
#include <sys/stat.h>

#include "ocean/osrs/tools/osrs_world_bake.h"

static void usage(void) {
    fprintf(stderr,
        "usage: osrs_export <cache_dir> <out_dir> collision <name> <rx0,ry0> [rx1,ry1] [plane=N]\n"
        "       osrs_export <cache_dir> <out_dir> world <openrune_dir> <shortest_path_dir> <npc_exclude_tsv> <npc_respawn_wiki_tsv> <loc_keep_tsv> <obj_fix_tsv> <loc_drop_tsv> <lostcity_content_dir> <npc_move_tsv> <npc_moverestrict_tsv> <def_order_tsv> <edge_fix_tsv>\n");
    exit(2);
}

int main(int argc, char** argv) {
    if (argc < 4) usage();
    OsrsCache* cache = osrs_cache_open(argv[1]);
    const char* out_dir = argv[2];
    if (strcmp(argv[3], "collision") == 0 && argc >= 6) {
        RegionRect r;
        if (sscanf(argv[5], "%d,%d", &r.x0, &r.y0) != 2) usage();
        r.x1 = r.x0, r.y1 = r.y0;
        int next = 6, plane = 0;
        if (argc > next && sscanf(argv[next], "%d,%d", &r.x1, &r.y1) == 2) next++;
        if (argc > next && sscanf(argv[next++], "plane=%d", &plane) != 1) usage();
        if (next != argc) usage();
        export_collision(cache, out_dir, argv[4], r, plane);
        return 0;
    }
    if (strcmp(argv[3], "world") == 0 && argc == 16) {
        export_world(cache, out_dir, argv[4], argv[5], argv[6], argv[7], argv[8], argv[9], argv[10], argv[11], argv[12], argv[13], argv[14], argv[15]);
        return 0;
    }
    usage();
}
