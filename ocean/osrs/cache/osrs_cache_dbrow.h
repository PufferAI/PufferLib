/* Cache dbrow and dbtable configs (config group 38 rows, 39 tables): per column a type list and its fields, the row's table id. */
#ifndef OSRS_CACHE_DBROW_H
#define OSRS_CACHE_DBROW_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/cache/osrs_cache.h"

enum { CACHE_CONFIG_DBROW = 38, CACHE_CONFIG_DBTABLE = 39, DB_VT_STRING = 36, DB_MAX_COLUMNS = 128 };

typedef struct {
    int type_count;
    int types[8];
    int field_count;
    int64_t* ints;
    char** strings;
} DbColumn;

typedef struct {
    int table;
    DbColumn columns[DB_MAX_COLUMNS];
} DbRow;

static void db_die(const char* what, int value) {
    fprintf(stderr, "osrs_cache_dbrow: %s %d\n", what, value);
    abort();
}

static void db_fields(CacheBuf* b, DbColumn* c) {
    c->field_count = cache_smart(b);
    int n = c->field_count * c->type_count;
    c->ints = calloc((size_t)n + 1, sizeof(int64_t));
    c->strings = calloc((size_t)n + 1, sizeof(char*));
    for (int i = 0; i < n; i++) {
        if (c->types[i % c->type_count] == DB_VT_STRING) {
            c->strings[i] = strdup((const char*)b->p);
            cache_skip_string(b);
        } else {
            c->ints[i] = (int32_t)cache_u32(b);
        }
    }
}

static int db_varint(CacheBuf* b) {
    int v = 0, shift = 0, byte;
    do {
        byte = cache_u8(b);
        v |= (byte & 0x7F) << shift;
        shift += 7;
    } while (byte > 127);
    return v;
}

static DbRow db_row_decode(const CacheFile* f) {
    DbRow r = {.table = -1};
    CacheBuf b = {f->data, f->data + f->size};
    for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
        if (op == 3) {
            int n = cache_u8(&b);
            if (n > DB_MAX_COLUMNS) db_die("dbrow columns", n);
            for (int col = cache_u8(&b); col != 255; col = cache_u8(&b)) {
                DbColumn* c = &r.columns[col];
                c->type_count = cache_u8(&b);
                if (c->type_count > 8) db_die("dbrow column types", c->type_count);
                for (int t = 0; t < c->type_count; t++) c->types[t] = cache_smart(&b);
                db_fields(&b, c);
            }
        } else if (op == 4) {
            r.table = db_varint(&b);
        } else {
            db_die("dbrow opcode", op);
        }
    }
    if (b.p != b.end) db_die("dbrow bytes left", (int)(b.end - b.p));
    return r;
}

static DbRow db_table_decode(const CacheFile* f) {
    DbRow r = {0};
    CacheBuf b = {f->data, f->data + f->size};
    for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
        if (op != 1) db_die("dbtable opcode", op);
        cache_u8(&b);
        for (int setting = cache_u8(&b); setting != 255; setting = cache_u8(&b)) {
            DbColumn* c = &r.columns[setting & 0x7F];
            c->type_count = cache_u8(&b);
            if (c->type_count > 8) db_die("dbtable column types", c->type_count);
            for (int t = 0; t < c->type_count; t++) c->types[t] = cache_smart(&b);
            if (setting & 0x80) db_fields(&b, c);
        }
    }
    if (b.p != b.end) db_die("dbtable bytes left", (int)(b.end - b.p));
    return r;
}

/** Column col of row, or the table's default when the row leaves it out. */
static const DbColumn* db_column(const DbRow* row, const DbRow* table, int col) {
    return row->columns[col].type_count ? &row->columns[col] : &table->columns[col];
}

static int64_t db_column_int(const DbRow* row, const DbRow* table, int col, int64_t absent) {
    const DbColumn* c = db_column(row, table, col);
    return c->field_count ? c->ints[0] : absent;
}

#endif
