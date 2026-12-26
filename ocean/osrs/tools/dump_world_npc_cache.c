/* Cache facts for gen_world_npcs.py: every npc type that spawns in world.bin, that quest content spawns (SPAWN_OWNED) or changes to (CHANGE_TYPE) or that a Slayer task kill
 * turns into (superiors.tsv, first column), every multinpc
 * form of one, and every obj's display name.
 *
 *   cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. -o /tmp/dump_world_npc_cache ocean/osrs/tools/dump_world_npc_cache.c -lz -lbz2 -lm
 *   /tmp/dump_world_npc_cache <cache_dir> <world.bin> <superiors.tsv> <npcs.tsv> <objs.tsv>
 *
 * Strings are the cache cp1252 bytes. npcs.tsv: id, spawns (0 for a form reached only through a multinpc), gameval, name, size, vislevel, attack, defence, strength, hitpoints,
 * ranged, magic, ops joined by '|', int params as key:value joined by ',', multinpc form ids joined by ','.
 * objs.tsv: id, form (normal, cert, placeholder), gameval, name, cert link (-1 none). */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/world/world_cache.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_content_generated.h"

enum { NPC_ID_LIMIT = 1 << 16 };

static FILE* open_or_die(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "dump_world_npc_cache: cannot write %s\n", path);
        exit(1);
    }
    return f;
}

static int multi_id(const uint8_t* p) {
    int v = p[0] << 8 | p[1];
    return v == 0xFFFF ? -1 : v;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <cache_dir> <world.bin> <superiors.tsv> <npcs.tsv> <objs.tsv>\n", argv[0]);
        return 1;
    }
    OsrsWorldStatic w = osrs_world_open(argv[2]);
    OsrsCache* cache = osrs_world_open_cache(argv[1], w.header->cache_hash);
    uint32_t* spawns = calloc(NPC_ID_LIMIT, sizeof(uint32_t));
    uint8_t* wanted = calloc(NPC_ID_LIMIT, 1);
    for (uint32_t i = 0; i < w.npc_spawn_count; i++) {
        spawns[w.npc_spawns[i].npc]++;
        wanted[w.npc_spawns[i].npc] = 1;
    }
    uint8_t* quest = calloc(NPC_ID_LIMIT, 1);
    for (int n = 0; n < OSRS_QUEST_NODE_COUNT; n++)
        if (OSRS_QUEST_NODES[n].kind == OSRS_QN_EFFECT &&
            (OSRS_QUEST_NODES[n].a == OSRS_QE_SPAWN_OWNED || OSRS_QUEST_NODES[n].a == OSRS_QE_SPAWN_FOR ||
             OSRS_QUEST_NODES[n].a == OSRS_QE_CHANGE_TYPE || OSRS_QUEST_NODES[n].a == OSRS_QE_DESPAWN_OWNED))
            quest[OSRS_QUEST_NODES[n].b] = wanted[OSRS_QUEST_NODES[n].b] = 1;
    for (int t = 0; t < OSRS_QUEST_TRIGGER_COUNT; t++)
        if (OSRS_QUEST_TRIGGERS[t].kind == OSRS_QT_HIT_NPC || OSRS_QUEST_TRIGGERS[t].kind == OSRS_QT_DEATH_NPC || OSRS_QUEST_TRIGGERS[t].kind == OSRS_QT_DEATH_AGENT)
            quest[OSRS_QUEST_TRIGGERS[t].type] = wanted[OSRS_QUEST_TRIGGERS[t].type] = 1;
    for (int k = 0; k < OSRS_QUEST_CYCLE_COUNT; k++) quest[OSRS_QUEST_CYCLES[k].npc] = wanted[OSRS_QUEST_CYCLES[k].npc] = 1;
    quest[965] = wanted[965] = 1;
    quest[320] = wanted[320] = quest[2252] = wanted[2252] = quest[2255] = wanted[2255] = quest[2258] = wanted[2258] = 1;
    quest[8059] = wanted[8059] = quest[8061] = wanted[8061] = quest[8063] = wanted[8063] = 1;
    GamevalTable npc_names = gameval_load(cache, GAMEVAL_NPCS);
    FILE* sf = fopen(argv[3], "r");
    if (!sf) {
        fprintf(stderr, "dump_world_npc_cache: cannot read %s\n", argv[3]);
        exit(1);
    }
    for (char line[4096]; fgets(line, sizeof(line), sf);) {
        if (line[0] == '#' || line[0] == '\n') continue;
        *strchr(line, '\t') = 0;
        int id = -1;
        for (int i = 0; i < npc_names.limit && id < 0; i++)
            if (npc_names.names[i] && !strcmp(npc_names.names[i], line)) id = i;
        if (id < 0) {
            fprintf(stderr, "dump_world_npc_cache: superiors.tsv names no npc %s\n", line);
            exit(1);
        }
        quest[id] = wanted[id] = 1;
    }
    fclose(sf);

    CacheGroup npcs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    for (int id = 0; id < NPC_ID_LIMIT; id++) {
        if (!spawns[id] && !quest[id]) continue;
        const CacheFile* f = cache_group_file(&npcs, id);
        assert(f);
        NpcDef d = npc_decode(f);
        for (int k = 0; k < d.multi_count; k++) {
            int m = multi_id(d.multi_ids + 2 * k);
            if (m >= 0) wanted[m] = 1;
        }
        if (d.multi_fallback && multi_id(d.multi_fallback) >= 0) wanted[multi_id(d.multi_fallback)] = 1;
    }

    FILE* out = open_or_die(argv[4]);
    fprintf(out, "id\tspawns\tgameval\tname\tsize\tvislevel\tattack\tdefence\tstrength\thitpoints\tranged\tmagic\tops\tparams\tforms\n");
    int rows = 0;
    for (int id = 0; id < NPC_ID_LIMIT; id++) {
        if (!wanted[id]) continue;
        const CacheFile* f = cache_group_file(&npcs, id);
        if (!f) {
            fprintf(stderr, "dump_world_npc_cache: multinpc form %d has no config\n", id);
            exit(1);
        }
        NpcDef d = npc_decode(f);
        fprintf(out, "%d\t%u\t%s\t%s\t%d\t%d", id, spawns[id], gameval_name(&npc_names, id), d.name ? d.name : "null", d.size, d.combat_level);
        for (int s = 0; s < 6; s++) fprintf(out, "\t%d", d.levels[s]);
        fputc('\t', out);
        for (int k = 0, first = 1; k < 5; k++) {
            if (!d.ops[k]) continue;
            fprintf(out, "%s%d:%s", first ? "" : "|", k + 1, d.ops[k]);
            first = 0;
        }
        fputc('\t', out);
        for (int k = 0; k < d.param_count; k++) fprintf(out, "%s%d:%d", k ? "," : "", d.param_key[k], d.param_value[k]);
        fputc('\t', out);
        for (int k = 0, first = 1; k < d.multi_count; k++) {
            if (multi_id(d.multi_ids + 2 * k) < 0) continue;
            fprintf(out, "%s%d", first ? "" : ",", multi_id(d.multi_ids + 2 * k));
            first = 0;
        }
        fputc('\n', out);
        rows++;
    }
    fclose(out);

    CacheGroup objs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    GamevalTable obj_names = gameval_load(cache, GAMEVAL_ITEMS);
    out = open_or_die(argv[5]);
    fprintf(out, "id\tform\tgameval\tname\tcert\n");
    for (int i = 0; i < objs.file_count; i++) {
        int id = objs.file_ids[i];
        ItemDef d = item_decode(&objs.files[i]);
        const char* form = d.note_template != -1 ? "cert" : d.placeholder_template != -1 ? "placeholder" : "normal";
        const char* name = d.name;
        if (d.note_template != -1) {
            const CacheFile* base = cache_group_file(&objs, d.note);
            assert(base);
            ItemDef b = item_decode(base);
            name = b.name;
        }
        fprintf(out, "%d\t%s\t%s\t%s\t%d\n", id, form, gameval_name(&obj_names, id), name, d.note);
    }
    fclose(out);
    fprintf(stderr, "dump_world_npc_cache: %u spawns, %d npc types, %d objs\n", w.npc_spawn_count, rows, objs.file_count);
    return 0;
}
