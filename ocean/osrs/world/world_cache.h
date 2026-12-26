#ifndef OSRS_WORLD_CACHE_H
#define OSRS_WORLD_CACHE_H

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "world_static.h"

/* The bake identifies the definitions, map and gameval indexes it used, not a local cache path. */
static inline uint64_t osrs_world_cache_hash(const OsrsCache* cache) {
    uint64_t hash = OSRS_WORLD_FNV_SEED;
    static const int indices[] = {CACHE_INDEX_CONFIGS, CACHE_INDEX_MAPS, CACHE_INDEX_GAMEVAL};
    for (size_t i = 0; i < sizeof(indices) / sizeof(*indices); i++) {
        CacheFile raw = cache_read_raw(cache, CACHE_INDEX_REFERENCE, indices[i]);
        if (!raw.data) {
            fprintf(stderr, "world cache: missing reference index %d\n", indices[i]);
            exit(1);
        }
        hash = osrs_world_fnv(hash, raw.data, (size_t)raw.size);
        free(raw.data);
    }
    return hash;
}

static inline OsrsCache* osrs_world_open_cache(const char* dir, uint64_t expected) {
    OsrsCache* cache = osrs_cache_open(dir);
    uint64_t actual = osrs_world_cache_hash(cache);
    if (actual != expected) {
        fprintf(stderr, "world cache: %s: world.bin requires %016llx, got %016llx\n", dir,
                (unsigned long long)expected, (unsigned long long)actual);
        exit(1);
    }
    return cache;
}

#endif
