/* Dumps the cache and world.bin facts gen_skill_data.py joins against, as TSV into OUT_DIR:
 *   objs.tsv    id gameval name form(N normal, C cert, P placeholder) members stackable no_alchemy (param 295, OR params.no_alchemy)
 *   locs.tsv    id gameval name size_x size_y op1..op5 multiloc children (; separated)
 *   npcs.tsv    id gameval name size op1..op5
 *   placements.tsv  placement x y plane loc shape angle   (every interactive placement in world.bin, placement = its index)
 *   spawns.tsv  spawn x y plane npc respawn_ticks wander  (every npc spawn in world.bin, spawn = its index)
 *   anims.tsv   id gameval (animation gamevals)
 *   spotanims.tsv   id gameval (spotanim gamevals)
 *   world.tsv   content_hash cache_hash loc_count npc_spawn_count
 *
 *   cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. -o /tmp/skill_cache_dump ocean/osrs/tools/skill_cache_dump.c -lz -lbz2 -lm
 *   /tmp/skill_cache_dump "$OSRS_LIVE_CACHE" "$OSRS_WORLD_BIN" OUT_DIR */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/cache/osrs_cache_map.h"
#include "ocean/osrs/world/world_cache.h"

static FILE* open_out(const char* dir, const char* name) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE* f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "skill_cache_dump: cannot write %s\n", path);
        exit(1);
    }
    return f;
}

static const char* clean(const char* s) { return s ? s : ""; }

static void put_string(FILE* f, const char* s) {
    for (const char* c = clean(s); *c; c++) {
        assert(*c != '\t' && *c != '\n');
        fputc(*c, f);
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <cache_dir> <world.bin> <out_dir>\n", argv[0]);
        return 1;
    }
    OsrsWorldStatic w = osrs_world_open(argv[2]);
    OsrsCache* cache = osrs_world_open_cache(argv[1], w.header->cache_hash);
    const char* out = argv[3];

    GamevalTable obj_gv = gameval_load(cache, GAMEVAL_ITEMS);
    CacheGroup objs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    FILE* f = open_out(out, "objs.tsv");
    for (int i = 0; i < objs.file_count; i++) {
        int id = objs.file_ids[i];
        ItemDef d = item_decode(&objs.files[i]);
        char form = d.note_template != -1 ? 'C' : d.placeholder_template != -1 ? 'P' : 'N';
        fprintf(f, "%d\t", id);
        put_string(f, gameval_name(&obj_gv, id));
        fputc('\t', f);
        put_string(f, d.name);
        fprintf(f, "\t%c\t%d\t%d\t%d\n", form, d.members, d.stackable == OBJ_STACK_YES, item_param(&d, 295, 0) != 0);
    }
    fclose(f);

    GamevalTable loc_gv = gameval_load(cache, GAMEVAL_OBJECTS);
    CacheGroup locs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_LOC);
    f = open_out(out, "locs.tsv");
    for (int i = 0; i < locs.file_count; i++) {
        int id = locs.file_ids[i];
        LocDef d = loc_decode(&locs.files[i]);
        fprintf(f, "%d\t", id);
        put_string(f, gameval_name(&loc_gv, id));
        fputc('\t', f);
        put_string(f, d.name);
        fprintf(f, "\t%d\t%d", d.size_x, d.size_y);
        for (int o = 0; o < 5; o++) {
            fputc('\t', f);
            put_string(f, d.ops[o]);
        }
        fputc('\t', f);
        for (int m = 0, n = 0; m < d.multi_count; m++) {
            int child = loc_multi_id(&d, m);
            if (child >= 0) fprintf(f, "%s%d", n++ ? ";" : "", child);
        }
        fputc('\n', f);
    }
    fclose(f);

    GamevalTable npc_gv = gameval_load(cache, GAMEVAL_NPCS);
    CacheGroup npcs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    f = open_out(out, "npcs.tsv");
    for (int i = 0; i < npcs.file_count; i++) {
        int id = npcs.file_ids[i];
        NpcDef d = npc_decode(&npcs.files[i]);
        fprintf(f, "%d\t", id);
        put_string(f, gameval_name(&npc_gv, id));
        fputc('\t', f);
        put_string(f, d.name);
        fprintf(f, "\t%d", d.size);
        for (int o = 0; o < 5; o++) {
            fputc('\t', f);
            put_string(f, d.ops[o]);
        }
        fputc('\n', f);
    }
    fclose(f);

    GamevalTable seq_gv = gameval_load(cache, GAMEVAL_ANIMATIONS);
    f = open_out(out, "anims.tsv");
    for (int id = 0; id < seq_gv.limit; id++)
        if (seq_gv.names[id]) fprintf(f, "%d\t%s\n", id, seq_gv.names[id]);
    fclose(f);

    GamevalTable spot_gv = gameval_load(cache, GAMEVAL_SPOTANIMS);
    f = open_out(out, "spotanims.tsv");
    for (int id = 0; id < spot_gv.limit; id++)
        if (spot_gv.names[id]) fprintf(f, "%d\t%s\n", id, spot_gv.names[id]);
    fclose(f);

    f = open_out(out, "placements.tsv");
    for (uint32_t slot = 0; slot < w.slot_count; slot++) {
        uint32_t region = w.slot_region[slot];
        uint32_t base_x = (region >> 8) << 6, base_y = (region & 0xFF) << 6;
        for (uint32_t local = 0; local < 256; local++) {
            uint32_t zone = slot << 8 | local, n;
            const OsrsWorldLoc* l = osrs_world_zone_locs(&w, zone, &n);
            uint32_t plane = local >> 6, zx = local >> 3 & 7, zy = local & 7;
            for (uint32_t i = 0; i < n; i++) {
                uint32_t x = base_x + zx * 8 + (l[i].tile >> 3), y = base_y + zy * 8 + (l[i].tile & 7);
                fprintf(f, "%u\t%u\t%u\t%u\t%u\t%u\t%u\n", (uint32_t)(l + i - w.locs), x, y, plane, w.loc_def_cache_id[l[i].def],
                    osrs_world_loc_shape(&l[i]), osrs_world_loc_angle(&l[i]));
            }
        }
    }
    fclose(f);

    f = open_out(out, "spawns.tsv");
    for (uint32_t i = 0; i < w.npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* s = &w.npc_spawns[i];
        fprintf(f, "%u\t%u\t%u\t%u\t%u\t%u\t%u\n", i, osrs_world_tile_x(s->tile), osrs_world_tile_y(s->tile), osrs_world_tile_plane(s->tile), s->npc,
            s->respawn_ticks, s->wander);
    }
    fclose(f);

    f = open_out(out, "world.tsv");
    fprintf(f, "%016llx\t%016llx\t%u\t%u\n", (unsigned long long)osrs_world_content_hash(&w), (unsigned long long)w.header->cache_hash, w.loc_count,
        w.npc_spawn_count);
    fclose(f);
    fprintf(stderr, "skill_cache_dump: %d objs, %d locs, %d npcs, %u placements, %u spawns\n", objs.file_count, locs.file_count, npcs.file_count,
        w.loc_count, w.npc_spawn_count);
    return 0;
}
