#ifndef OSRS_CACHE_GAMEVAL_H
#define OSRS_CACHE_GAMEVAL_H

#include "osrs_cache.h"

enum {
    CACHE_INDEX_GAMEVAL = 24,
    GAMEVAL_ITEMS = 0,
    GAMEVAL_NPCS = 1,
    GAMEVAL_VARPS = 3,
    GAMEVAL_VARBITS = 4,
    GAMEVAL_OBJECTS = 6,
    GAMEVAL_ANIMATIONS = 7,
    GAMEVAL_SPOTANIMS = 8,
    GAMEVAL_DBROWS = 9,
    GAMEVAL_DBTABLES = 10,
};

typedef struct {
    char** names;
    int limit;
} GamevalTable;

static char* gameval_read_name(CacheBuf* b) {
    int n = cache_buf_left(b);
    assert(n > 0);
    char* name = malloc((size_t)n + 1);
    for (int i = 0; i < n; i++) name[i] = (char)cache_u8(b);
    name[n] = 0;
    assert(b->p == b->end);
    return name;
}

static GamevalTable gameval_load_tsv(const char* path, int archive) {
    static const char* const kinds[] = {[GAMEVAL_ITEMS] = "ItemID", [GAMEVAL_NPCS] = "NpcID",
        [GAMEVAL_VARPS] = "VarPlayerID", [GAMEVAL_VARBITS] = "VarbitID", [GAMEVAL_OBJECTS] = "ObjectID",
        [GAMEVAL_ANIMATIONS] = "AnimationID", [GAMEVAL_SPOTANIMS] = "SpotanimID", [GAMEVAL_DBROWS] = "DBRowID"};
    FILE* f = fopen(path, "r");
    assert(f);
    GamevalTable t = {calloc(1 << 17, sizeof(char*)), 1 << 17};
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char* kind = strtok(line, "\t");
        char* id = strtok(NULL, "\t");
        char* constant = strtok(NULL, "\t\n");
        assert(kind && id && constant);
        if (strncmp(kind, kinds[archive], strlen(kinds[archive])) != 0) continue;
        int n = atoi(id);
        assert(n >= 0 && n < t.limit);
        t.names[n] = strdup(constant);
    }
    fclose(f);
    return t;
}

/* OSRS_GAMEVAL_TSV replaces index 24 for caches that lack it: rows kind, id, constant, name */
static GamevalTable gameval_load(OsrsCache* cache, int archive) {
    assert(archive == GAMEVAL_ITEMS || archive == GAMEVAL_NPCS || archive == GAMEVAL_VARPS ||
        archive == GAMEVAL_VARBITS || archive == GAMEVAL_OBJECTS || archive == GAMEVAL_ANIMATIONS ||
        archive == GAMEVAL_SPOTANIMS || archive == GAMEVAL_DBROWS);
    const char* tsv = getenv("OSRS_GAMEVAL_TSV");
    if (tsv) return gameval_load_tsv(tsv, archive);
    CacheGroup g = cache_read_group(cache, CACHE_INDEX_GAMEVAL, archive);
    int limit = 0;
    for (int i = 0; i < g.file_count; i++)
        if (g.file_ids[i] >= limit) limit = g.file_ids[i] + 1;
    GamevalTable t = {calloc((size_t)limit, sizeof(char*)), limit};
    for (int i = 0; i < g.file_count; i++) {
        CacheBuf b = {g.files[i].data, g.files[i].data + g.files[i].size};
        t.names[g.file_ids[i]] = gameval_read_name(&b);
    }
    cache_group_free(&g);
    return t;
}

typedef struct {
    char* name;
    int column_count;
    char** columns;
} GamevalDbTable;

static char* gameval_dbtable_string(CacheBuf* b, int id) {
    const uint8_t* end = memchr(b->p, 0, (size_t)cache_buf_left(b));
    if (!end) osrs_cache_error("gameval dbtable %d: unterminated name", id);
    size_t size = (size_t)(end - b->p) + 1;
    char* name = malloc(size);
    if (!name) osrs_cache_error("gameval dbtable %d: allocating name: %s", id, strerror(errno));
    memcpy(name, b->p, size);
    b->p = end + 1;
    return name;
}

/* Archive 10 file layout: u8 1, table name, then per column a nonzero u8 and the column name, 0 ends. */
static inline GamevalDbTable* gameval_load_dbtables(OsrsCache* cache, int* limit) {
    CacheGroup g = cache_read_group(cache, CACHE_INDEX_GAMEVAL, GAMEVAL_DBTABLES);
    if (!g.file_count) osrs_cache_error("missing gameval dbtables archive");
    *limit = 0;
    for (int i = 0; i < g.file_count; i++)
        if (g.file_ids[i] >= *limit) *limit = g.file_ids[i] + 1;
    GamevalDbTable* t = calloc((size_t)*limit, sizeof(GamevalDbTable));
    if (!t) osrs_cache_error("allocating gameval dbtables: %s", strerror(errno));
    for (int i = 0; i < g.file_count; i++) {
        int id = g.file_ids[i];
        CacheBuf b = {g.files[i].data, g.files[i].data + g.files[i].size};
        if (b.p == b.end || cache_u8(&b) != 1) osrs_cache_error("gameval dbtable %d: expected tag 1", id);
        GamevalDbTable* d = &t[id];
        d->name = gameval_dbtable_string(&b, id);
        d->columns = calloc(256, sizeof(char*));
        if (!d->columns) osrs_cache_error("gameval dbtable %d: allocating columns: %s", id, strerror(errno));
        while (b.p < b.end && cache_u8(&b)) {
            if (d->column_count == 256) osrs_cache_error("gameval dbtable %d: too many columns", id);
            d->columns[d->column_count++] = gameval_dbtable_string(&b, id);
        }
        if (b.p != b.end) osrs_cache_error("gameval dbtable %d: trailing data", id);
    }
    cache_group_free(&g);
    return t;
}

static const char* gameval_name(const GamevalTable* t, int id) {
    if (id < 0 || id >= t->limit || !t->names[id]) {
        fprintf(stderr, "gameval_name: no name for id %d\n", id);
        abort();
    }
    return t->names[id];
}

static inline void gameval_ident(const char* name, char* out, size_t out_size) {
    size_t n = strlen(name);
    assert(n > 0 && n + 2 <= out_size);
    size_t o = 0;
    if (name[0] >= '0' && name[0] <= '9') out[o++] = '_';
    for (size_t i = 0; i < n; i++) {
        char c = name[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        out[o++] = (char)(ok ? (c >= 'a' && c <= 'z' ? c - 32 : c) : '_');
    }
    out[o] = 0;
}

static inline void gameval_table_free(GamevalTable* t) {
    for (int i = 0; i < t->limit; i++) free(t->names[i]);
    free(t->names);
    *t = (GamevalTable){0};
}

#endif
