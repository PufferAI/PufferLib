/* Quest data compiler. Reads every quest row from the live cache and the hand-written quest sources, validates them, and emits the
 * tables the sim reads.
 *
 *   cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. -o /tmp/gen_osrs_quests ocean/osrs/tools/gen_osrs_quests.c -lz -lbz2 -lm
 *   /tmp/gen_osrs_quests "$OSRS_LIVE_CACHE" <out_dir> ocean/osrs/tools/quests/<each>.qst
 *
 * Cache sources: dbtable `quest` (column names from gameval archive 10) and its dbrows (config group 38, table id from opcode 4), varbit
 * configs (group 14: base varp, lsb, msb), and clientscript [proc,quest_progress_get], whose one switch maps every quest dbrow to the var
 * that holds its progress (each case is get_varp (1) or get_varbit (25) then return (21); the script trailer is instruction count u32, six u16
 * local and argument counts (int, string, long), the switch tables, then their u16 length). Status rule ported from [proc,quest_status_get]:
 * progress >= endstate is done, progress <= unstartedstate or endstate <= unstartedstate is not started. Rows with release_type != 2 are
 * unreleased and never start, so they are left out. stat_xp_awarded is in tenths (cooking,3000 = wiki 300 Cooking XP). Names in the
 * quest sources resolve against the cache gamevals (obj 0, npc 1, varp 3, varbit 4, loc 6, dbrow 9). */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/cache/osrs_cache_dbrow.h"
#include "ocean/osrs/cache/osrs_cache_map.h"
#include "ocean/osrs/world/world_quest_types.h"

enum { CACHE_INDEX_SCRIPTS = 12, CACHE_CONFIG_VARBIT = 14 };
enum { OP_GET_VARP = 1, OP_SCONST = 3, OP_RETURN = 21, OP_GET_VARBIT = 25, OP_POP_INT = 38, OP_POP_STRING = 39,
    OP_SWITCH = 60, OP_PUSH_NULL = 63 };
enum { SKILL_COUNT = 24 };

static const char* const SKILL_NAMES[SKILL_COUNT] = {"attack", "defence", "strength", "hitpoints", "ranged", "prayer", "magic", "cooking",
    "woodcutting", "fletching", "fishing", "firemaking", "crafting", "smithing", "mining", "herblore", "agility", "thieving", "slayer",
    "farming", "runecraft", "hunter", "construction", "sailing"};

static void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("gen_osrs_quests: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

#define GROW(arr, count, cap) do { if ((count) == (cap)) { (cap) = (cap) ? (cap) * 2 : 64; \
    (arr) = realloc((arr), sizeof(*(arr)) * (size_t)(cap)); if (!(arr)) die("allocating " #arr); } } while (0)

static uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ULL;
    return h;
}

static void close_file(FILE* f, const char* path) {
    int error = ferror(f);
    if (fclose(f) != 0) die("cannot close %s: %s", path, strerror(errno));
    if (error) die("I/O error on %s", path);
}

/* ---------- stable ids ----------
 * osrs_quest_ids.tsv beside the generated tables, "n<TAB>id<TAB>key" per dialogue node, "t<TAB>id<TAB>text" per string (\\, \t, \n
 * escaped) and "s<TAB>slot<TAB>quest" per content quest (its byte in the obs quest block, below OSRS_QUEST_OBS_SLOTS): a key keeps its id, a
 * new key takes the next free id, a key no longer compiled leaves its id a hole. The table is checked in and must exist: the obs carries
 * node and option text ids and quest slots, so content edits must not renumber them. */

typedef struct {
    char* key;
    int id, used;
} IdEntry;

typedef struct {
    IdEntry* e;
    int count, cap, next, loaded;
} IdTable;

enum { ID_NODE, ID_TEXT, ID_SLOT, ID_COUNT };
static IdTable g_ids[ID_COUNT];
static const char ID_KINDS[] = "nts";

static int id_key_cmp(const void* a, const void* b) { return strcmp(((const IdEntry*)a)->key, ((const IdEntry*)b)->key); }

static int id_cmp(const void* a, const void* b) { return ((const IdEntry*)a)->id - ((const IdEntry*)b)->id; }

static int ids_add(IdTable* t, const char* key, int id, int used) {
    GROW(t->e, t->count, t->cap);
    char* copy = strdup(key);
    if (!copy) die("allocating stable id key");
    t->e[t->count++] = (IdEntry){copy, id, used};
    if (id >= t->next) t->next = id + 1;
    return id;
}

static void ids_load(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f && errno == ENOENT) die("%s is missing: the stable id table is checked in beside the generated tables, restore it before regenerating", path);
    if (!f) die("cannot open %s: %s", path, strerror(errno));
    char* line = NULL;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&line, &cap, f)) >= 0) {
        const char* kind = strchr(ID_KINDS, line[0]);
        if (n < 5 || memchr(line, 0, n) || !kind || line[1] != '\t' || !isdigit((unsigned char)line[2]))
            die("%s: bad line %s", path, line);
        char* end;
        long id = strtol(line + 2, &end, 10);
        if (*end != '\t' || id >= (*kind == 's' ? OSRS_QUEST_OBS_SLOTS : 0xFFFF)) die("%s: bad line %s", path, line);
        char *key = end + 1, *o = key;
        if (line[n - 1] == '\n') line[n - 1] = 0;
        for (char* p = key; *p; p++) {
            if (*p == '\\') {
                p++;
                if (*p != 't' && *p != 'n' && *p != '\\') die("%s: bad escape in stable id %ld", path, id);
                *o++ = *p == 't' ? '\t' : *p == 'n' ? '\n' : '\\';
            } else *o++ = *p;
        }
        *o = 0;
        ids_add(&g_ids[kind - ID_KINDS], key, (int)id, 0);
    }
    if (!feof(f)) die("cannot read %s: %s", path, strerror(errno));
    free(line);
    close_file(f, path);
    if (!g_ids[ID_NODE].count) die("%s: missing stable node ids", path);
    for (int k = 0; k < ID_COUNT; k++) {
        IdTable* t = &g_ids[k];
        qsort(t->e, (size_t)t->count, sizeof(IdEntry), id_key_cmp);
        for (int i = 1; i < t->count; i++)
            if (!strcmp(t->e[i - 1].key, t->e[i].key)) die("%s: duplicate stable key %s", path, t->e[i].key);
        t->loaded = t->count;
    }
}

/** Nodes and slots have unique keys. Text is interned here, including new strings beyond the sorted prefix. */
static int ids_get(int kind, const char* key) {
    IdTable* t = &g_ids[kind];
    IdEntry probe = {(char*)key, 0, 0}, *hit = t->loaded ? bsearch(&probe, t->e, (size_t)t->loaded, sizeof(IdEntry), id_key_cmp) : NULL;
    if (hit && hit->used && kind != ID_TEXT) die("stable id key asked twice: %s", key);
    if (hit) return hit->used = 1, hit->id;
    if (kind == ID_TEXT)
        for (int i = t->loaded; i < t->count; i++)
            if (!strcmp(t->e[i].key, key)) return t->e[i].id;
    return ids_add(t, key, t->next, 1);
}

static void ids_write(FILE* f) {
    for (int k = 0; k < ID_COUNT; k++) {
        qsort(g_ids[k].e, (size_t)g_ids[k].count, sizeof(IdEntry), id_cmp);
        for (int i = 0; i < g_ids[k].count; i++) {
            if (i && g_ids[k].e[i - 1].id == g_ids[k].e[i].id) die("duplicate stable id %c %d", ID_KINDS[k], g_ids[k].e[i].id);
            fprintf(f, "%c\t%d\t", ID_KINDS[k], g_ids[k].e[i].id);
            for (const char* p = g_ids[k].e[i].key; *p; p++)
                if (*p == '\\' || *p == '\t' || *p == '\n') fprintf(f, "\\%c", *p == '\t' ? 't' : *p == '\n' ? 'n' : '\\');
                else fputc(*p, f);
            fputc('\n', f);
        }
    }
}

/* ---------- name index ---------- */

typedef struct {
    const char* name;
    int id;
} NameId;

typedef struct {
    NameId* rows;
    int count;
    const GamevalTable* table;
} NameIndex;

static int name_cmp(const void* a, const void* b) { return strcmp(((const NameId*)a)->name, ((const NameId*)b)->name); }

static NameIndex name_index(const GamevalTable* t) {
    NameIndex ix = {malloc(sizeof(NameId) * (size_t)t->limit), 0, t};
    for (int id = 0; id < t->limit; id++)
        if (t->names[id]) ix.rows[ix.count++] = (NameId){t->names[id], id};
    qsort(ix.rows, (size_t)ix.count, sizeof(NameId), name_cmp);
    for (int i = 1; i < ix.count; i++)
        if (!strcmp(ix.rows[i].name, ix.rows[i - 1].name)) die("gameval %s names ids %d and %d", ix.rows[i].name, ix.rows[i - 1].id, ix.rows[i].id);
    return ix;
}

static int name_find(const NameIndex* ix, const char* name) {
    NameId key = {name, 0};
    const NameId* r = bsearch(&key, ix->rows, (size_t)ix->count, sizeof(NameId), name_cmp);
    return r ? r->id : -1;
}

/* ---------- db rows ---------- */

/* ---------- cache model ---------- */

typedef struct {
    int base_varp, lsb, msb;
} Varbit;

typedef enum { VAR_VARP, VAR_VARBIT, VAR_SERVER } VarKind;

typedef struct {
    VarKind kind;
    int id;
} VarSym;

typedef struct {
    int row;
    const char* name;
    char* display;
    int members, qp, unstarted, endstate, parent_row, req_qp, req_combat, check_on_start, boostable;
    VarSym var;
    int req_stat_count, req_stat[16][2];
    int req_quest_count, req_quest_row[32];
    int xp_count, xp[SKILL_COUNT][2];
} QuestRow;

typedef struct {
    OsrsCache* cache;
    GamevalTable gv_obj, gv_npc, gv_loc, gv_varp, gv_varbit, gv_row;
    NameIndex obj, npc, loc, varp, varbit, row;
    CacheGroup obj_files, npc_files, loc_files;
    Varbit* varbits;
    int varbit_limit;
    QuestRow* quests;
    int quest_count;
    int* quest_of_row;
    int row_limit;
    int qp_varp;
    uint64_t source_hash;
} Cache;

static void load_quest_vars(Cache* c) {
    int group = cache_find_group(c->cache, CACHE_INDEX_SCRIPTS, "[proc,quest_progress_get]");
    if (group < 0) die("no clientscript [proc,quest_progress_get] in the cache");
    CacheFile f = cache_read_file(c->cache, CACHE_INDEX_SCRIPTS, group, 0);
    c->source_hash = fnv1a(c->source_hash, f.data, (size_t)f.size);
    const uint8_t* end = f.data + f.size;
    int switch_len = end[-2] << 8 | end[-1];
    const uint8_t* trailer = end - 2 - switch_len - 16;
    CacheBuf t = {trailer, end - 2};
    int count = (int)cache_u32(&t);
    cache_skip(&t, 12);
    int switches = cache_u8(&t);
    if (switches != 1) die("quest_progress_get has %d switches, expected 1", switches);
    int cases = cache_u16(&t);
    int* keys = malloc(sizeof(int) * (size_t)cases);
    int* jumps = malloc(sizeof(int) * (size_t)cases);
    for (int i = 0; i < cases; i++) keys[i] = (int)cache_u32(&t), jumps[i] = (int)cache_u32(&t);
    int* ops = malloc(sizeof(int) * (size_t)count);
    int* operands = malloc(sizeof(int) * (size_t)count);
    CacheBuf b = {f.data, trailer};
    cache_skip_string(&b);
    int n = 0, switch_at = -1;
    while (b.p < trailer) {
        if (n >= count) die("quest_progress_get decodes past %d instructions", count);
        int op = cache_u16(&b);
        int operand = 0;
        if (op == OP_SCONST) cache_skip_string(&b);
        else if (op == OP_RETURN || op == OP_POP_INT || op == OP_POP_STRING || op == OP_PUSH_NULL || op >= 100) operand = cache_u8(&b);
        else operand = (int)cache_u32(&b);
        if (op == OP_SWITCH) switch_at = n;
        ops[n] = op, operands[n++] = operand;
    }
    if (n != count || switch_at < 0) die("quest_progress_get decoded %d of %d instructions, switch at %d", n, count, switch_at);
    for (int i = 0; i < cases; i++) {
        int pc = switch_at + 1 + jumps[i];
        if (pc < 0 || pc + 1 >= n || ops[pc + 1] != OP_RETURN || (ops[pc] != OP_GET_VARP && ops[pc] != OP_GET_VARBIT))
            die("quest_progress_get case %d does not return one var", keys[i]);
        if (keys[i] < 0 || keys[i] >= c->row_limit || c->quest_of_row[keys[i]] < 0) continue;
        QuestRow* q = &c->quests[c->quest_of_row[keys[i]]];
        q->var = (VarSym){ops[pc] == OP_GET_VARP ? VAR_VARP : VAR_VARBIT, operands[pc]};
        if (q->var.kind == VAR_VARBIT && (q->var.id >= c->varbit_limit || c->varbits[q->var.id].base_varp < 0))
            die("quest %s reads absent varbit %d", q->name, q->var.id);
    }
    int missing = 0;
    for (int i = 0; i < c->quest_count; i++)
        if (c->quests[i].var.id < 0) fprintf(stderr, "gen_osrs_quests: quest %s has no progress var\n", c->quests[i].name), missing++;
    if (missing) die("%d released quests without a progress var", missing);
    free(keys), free(jumps), free(ops), free(operands), free(f.data);
}

static int find_column(const GamevalDbTable* t, const char* name) {
    for (int i = 0; i < t->column_count; i++)
        if (!strcmp(t->columns[i], name)) return i;
    die("dbtable %s has no column %s", t->name, name);
    return -1;
}

static void load_quests(Cache* c) {
    int table_limit;
    GamevalDbTable* tables = gameval_load_dbtables(c->cache, &table_limit);
    int table = -1;
    for (int i = 0; i < table_limit; i++)
        if (tables[i].name && !strcmp(tables[i].name, "quest")) table = i;
    if (table < 0) die("no dbtable named quest");
    const GamevalDbTable* gt = &tables[table];
    CacheGroup table_files = cache_read_group(c->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_DBTABLE);
    const CacheFile* tf = cache_group_file(&table_files, table);
    if (!tf) die("dbtable %d absent", table);
    DbRow tdef = db_table_decode(tf);
    c->source_hash = fnv1a(c->source_hash, tf->data, (size_t)tf->size);

    int col_display = find_column(gt, "displayname"), col_release = find_column(gt, "release_type"),
        col_members = find_column(gt, "members"), col_qp = find_column(gt, "questpoints"),
        col_unstarted = find_column(gt, "unstartedstate"), col_end = find_column(gt, "endstate"),
        col_parent = find_column(gt, "parent_quest"), col_req_stats = find_column(gt, "requirement_stats"),
        col_req_quests = find_column(gt, "requirement_quests"), col_req_qp = find_column(gt, "requirement_questpoints"),
        col_req_combat = find_column(gt, "requirement_combat"),
        col_check = find_column(gt, "requirement_check_skills_on_start"),
        col_boost = find_column(gt, "requirements_boostable"), col_xp = find_column(gt, "stat_xp_awarded");

    CacheGroup rows = cache_read_group(c->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_DBROW);
    c->row_limit = 0;
    for (int i = 0; i < rows.file_count; i++)
        if (rows.file_ids[i] >= c->row_limit) c->row_limit = rows.file_ids[i] + 1;
    c->quest_of_row = malloc(sizeof(int) * (size_t)c->row_limit);
    for (int i = 0; i < c->row_limit; i++) c->quest_of_row[i] = -1;
    c->quests = calloc((size_t)rows.file_count, sizeof(QuestRow));
    for (int i = 0; i < rows.file_count; i++) {
        DbRow r = db_row_decode(&rows.files[i]);
        if (r.table != table) continue;
        int id = rows.file_ids[i];
        int32_t header[2] = {id, rows.files[i].size};
        c->source_hash = fnv1a(c->source_hash, header, sizeof(header));
        c->source_hash = fnv1a(c->source_hash, rows.files[i].data, (size_t)rows.files[i].size);
        if (db_column_int(&r, &tdef, col_release, 2) != 2) continue;
        QuestRow* q = &c->quests[c->quest_count];
        *q = (QuestRow){.row = id, .name = gameval_name(&c->gv_row, id), .var = {VAR_VARP, -1}};
        const DbColumn* d = db_column(&r, &tdef, col_display);
        if (!d->field_count || d->types[0] != DB_VT_STRING) die("quest row %d has no displayname", id);
        q->display = d->strings[0];
        q->members = (int)db_column_int(&r, &tdef, col_members, -1);
        q->qp = (int)db_column_int(&r, &tdef, col_qp, -1);
        q->unstarted = (int)db_column_int(&r, &tdef, col_unstarted, -1);
        q->endstate = (int)db_column_int(&r, &tdef, col_end, -1);
        q->parent_row = (int)db_column_int(&r, &tdef, col_parent, -1);
        q->req_qp = (int)db_column_int(&r, &tdef, col_req_qp, -1);
        q->req_combat = (int)db_column_int(&r, &tdef, col_req_combat, -1);
        q->check_on_start = (int)db_column_int(&r, &tdef, col_check, -1);
        q->boostable = (int)db_column_int(&r, &tdef, col_boost, -1);
        if (q->members < 0 || q->qp < 0 || q->unstarted < 0 || q->endstate < 0 || q->req_qp < 0 || q->req_combat < 0 ||
            q->check_on_start < 0 || q->boostable < 0)
            die("quest %s misses a required column", q->name);
        if (q->endstate > 0xFFFF || q->qp > 255 || q->req_qp > 255 || q->req_combat > 255) die("quest %s overflows its row", q->name);
        const DbColumn* s = db_column(&r, &tdef, col_req_stats);
        q->req_stat_count = s->field_count;
        if (s->field_count > 16) die("quest %s has %d stat requirements", q->name, s->field_count);
        for (int k = 0; k < s->field_count; k++) q->req_stat[k][0] = (int)s->ints[2 * k], q->req_stat[k][1] = (int)s->ints[2 * k + 1];
        const DbColumn* rq = db_column(&r, &tdef, col_req_quests);
        q->req_quest_count = rq->field_count;
        if (rq->field_count > 32) die("quest %s has %d quest requirements", q->name, rq->field_count);
        for (int k = 0; k < rq->field_count; k++) q->req_quest_row[k] = (int)rq->ints[k];
        const DbColumn* x = db_column(&r, &tdef, col_xp);
        q->xp_count = x->field_count;
        if (x->field_count > SKILL_COUNT) die("quest %s has %d xp rows", q->name, x->field_count);
        for (int k = 0; k < x->field_count; k++) q->xp[k][0] = (int)x->ints[2 * k], q->xp[k][1] = (int)x->ints[2 * k + 1];
        c->quest_of_row[id] = c->quest_count++;
    }
    for (int i = 0; i < c->quest_count; i++) {
        QuestRow* q = &c->quests[i];
        for (int k = 0; k < q->req_stat_count; k++)
            if (q->req_stat[k][0] < 0 || q->req_stat[k][0] >= SKILL_COUNT) die("quest %s requires stat %d", q->name, q->req_stat[k][0]);
        for (int k = 0; k < q->xp_count; k++)
            if (q->xp[k][0] < 0 || q->xp[k][0] >= SKILL_COUNT) die("quest %s awards stat %d", q->name, q->xp[k][0]);
        for (int k = 0; k < q->req_quest_count; k++) {
            int row = q->req_quest_row[k];
            if (row < 0 || row >= c->row_limit || c->quest_of_row[row] < 0) die("quest %s requires dbrow %d, not a released quest", q->name, row);
        }
        if (q->parent_row >= 0 && (q->parent_row >= c->row_limit || c->quest_of_row[q->parent_row] < 0))
            die("quest %s has parent dbrow %d, not a released quest", q->name, q->parent_row);
    }
    cache_group_free(&rows);
    cache_group_free(&table_files);
}

static void load_varbits(Cache* c) {
    CacheGroup g = cache_read_group(c->cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_VARBIT);
    c->varbit_limit = 0;
    for (int i = 0; i < g.file_count; i++)
        if (g.file_ids[i] >= c->varbit_limit) c->varbit_limit = g.file_ids[i] + 1;
    c->varbits = malloc(sizeof(Varbit) * (size_t)c->varbit_limit);
    for (int i = 0; i < c->varbit_limit; i++) c->varbits[i] = (Varbit){-1, 0, 0};
    for (int i = 0; i < g.file_count; i++) {
        CacheBuf b = {g.files[i].data, g.files[i].data + g.files[i].size};
        Varbit v = {-1, 0, 0};
        for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
            if (op != 1) die("varbit opcode %d", op);
            v.base_varp = cache_u16(&b), v.lsb = cache_u8(&b), v.msb = cache_u8(&b);
        }
        if (v.lsb > v.msb || v.msb > 31) die("varbit %d bits %d..%d", g.file_ids[i], v.lsb, v.msb);
        c->varbits[g.file_ids[i]] = v;
    }
    cache_group_free(&g);
}

static Cache cache_load(const char* dir) {
    Cache c = {.cache = osrs_cache_open(dir), .source_hash = 0xcbf29ce484222325ULL};
    c.gv_obj = gameval_load(c.cache, GAMEVAL_ITEMS);
    c.gv_npc = gameval_load(c.cache, GAMEVAL_NPCS);
    c.gv_loc = gameval_load(c.cache, GAMEVAL_OBJECTS);
    c.gv_varp = gameval_load(c.cache, GAMEVAL_VARPS);
    c.gv_varbit = gameval_load(c.cache, GAMEVAL_VARBITS);
    c.gv_row = gameval_load(c.cache, GAMEVAL_DBROWS);
    c.obj = name_index(&c.gv_obj);
    c.npc = name_index(&c.gv_npc);
    c.loc = name_index(&c.gv_loc);
    c.varp = name_index(&c.gv_varp);
    c.varbit = name_index(&c.gv_varbit);
    c.row = name_index(&c.gv_row);
    c.obj_files = cache_read_group(c.cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    c.npc_files = cache_read_group(c.cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    c.loc_files = cache_read_group(c.cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_LOC);
    load_varbits(&c);
    load_quests(&c);
    load_quest_vars(&c);
    c.qp_varp = name_find(&c.varp, "qp");
    if (c.qp_varp < 0) die("no varp named qp");
    return c;
}

/* ---------- quest sources ---------- */

typedef struct {
    const char* file;
    int line;
} Where;

static Where g_at;

static void fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "gen_osrs_quests: %s:%d: ", g_at.file, g_at.line);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

typedef int Ref; /* >= 0 node, < 0 label -ref-1 */

enum { QN_GOTO = 100, REF_UNSET = -1000000 };

typedef struct {
    int kind, a, b;
    int64_t c;
    Ref next, alt;
    int text;
    int file_quest;
    Where at;
    const char* label;
} CNode;

typedef struct {
    Ref target;
    int text;
} COption;

typedef struct {
    char* name;
    Ref node;
    Where at;
    int defined;
} Label;

typedef struct {
    int kind, op, type, obj;
    uint32_t tile;
    Ref entry;
    Where at;
} CTrigger;

typedef struct {
    char* name;
    int x0, y0, x1, y1, plane;
} CArea;

typedef struct {
    char* name;
    int width, word, lo;
} ServerVar;

typedef struct {
    VarSym sym;
    int lo, hi;
} VarRef;

typedef struct {
    char* name;
    int var_ref;
    uint32_t min;
} CUnlock;

typedef struct {
    int quest;
    int obj, qty;
} CReward;

typedef struct {
    char* name;
    int* members;
    int size, cap;
} CObjset;

typedef struct {
    Cache* c;
    CNode* nodes;
    int node_count, node_cap;
    const char* cur_label;
    COption* options;
    int option_count, option_cap;
    Label* labels;
    int label_count, label_cap;
    CTrigger* triggers;
    int trigger_count, trigger_cap;
    CArea* areas;
    int area_count, area_cap;
    ServerVar* server_vars;
    int server_var_count, server_var_cap, server_words, server_word_bits;
    const char* server_word_file;
    VarRef* var_refs;
    int var_ref_count, var_ref_cap;
    CUnlock* unlocks;
    int unlock_count, unlock_cap;
    CUnlock* exports;
    int export_count, export_cap;
    int* engine_refs;
    int engine_ref_count, engine_ref_cap;
    int (*wears)[2];
    int wear_count, wear_cap;
    OsrsQuestWornVar* worn_vars;
    int worn_var_count, worn_var_cap;
    OsrsQuestInit* inits;
    int init_count, init_cap;
    int (*harms)[2];
    int harm_count, harm_cap;
    CReward* rewards;
    int reward_count, reward_cap;
    int* world_objs;
    int world_obj_count, world_obj_cap;
    int* content_quests;
    int content_quest_count, content_quest_cap;
    int* quest_stage;
    OsrsQuestMulti* multis;
    int multi_count, multi_cap;
    int* multi_types;
    int multi_type_count, multi_type_cap;
    CObjset* objsets;
    int objset_count, objset_cap;
    OsrsQuestCycle* cycles;
    int cycle_count, cycle_cap;
} Compiler;

/* An edge slot that the next statement fills: a node's next or alt, or a label's entry. Indices, because the arrays grow. */
typedef enum { SLOT_NONE, SLOT_NEXT, SLOT_ALT, SLOT_LABEL } SlotKind;

typedef struct {
    SlotKind kind;
    int index;
} Slot;

static void slot_set(Compiler* k, Slot s, Ref r) {
    if (s.kind == SLOT_NEXT) k->nodes[s.index].next = r;
    else if (s.kind == SLOT_ALT) k->nodes[s.index].alt = r;
    else if (s.kind == SLOT_LABEL) k->labels[s.index].node = r;
    else fail("statement with nothing to attach to");
}

static int label_ref(Compiler* k, const char* name) {
    for (int i = 0; i < k->label_count; i++)
        if (!strcmp(k->labels[i].name, name)) return i;
    GROW(k->labels, k->label_count, k->label_cap);
    k->labels[k->label_count] = (Label){strdup(name), REF_UNSET, g_at, 0};
    if (!k->labels[k->label_count].name) die("allocating quest label");
    return k->label_count++;
}

static Ref target_ref(Compiler* k, const char* name) {
    if (!strcmp(name, "end")) return OSRS_QUEST_NODE_END;
    return -label_ref(k, name) - 1;
}

static int add_node(Compiler* k, int kind, int file_quest) {
    GROW(k->nodes, k->node_count, k->node_cap);
    k->nodes[k->node_count] = (CNode){.kind = kind, .next = REF_UNSET, .alt = REF_UNSET, .text = -1, .file_quest = file_quest, .at = g_at, .label = k->cur_label};
    return k->node_count++;
}

/* tokens: bare words, "quoted text" with \" escapes, # starts a comment */
typedef struct {
    char* tok[50];
    int quoted[50];
    int n;
    int indent;
} Line;

static Line tokenize(char* s) {
    Line l = {0};
    while (*s == ' ') s++, l.indent++;
    if (*s == '\t') fail("tabs are not indentation here");
    while (*s) {
        while (*s == ' ') s++;
        if (!*s || *s == '#' || *s == '\n' || *s == '\r') break;
        if (l.n == 50) fail("too many tokens");
        if (*s == '"') {
            char* out = ++s;
            l.tok[l.n] = out, l.quoted[l.n++] = 1;
            while (*s && *s != '"') {
                if (*s == '\\' && s[1] == '"') s++;
                *out++ = *s++;
            }
            if (*s != '"') fail("unterminated string");
            s++;
            *out = 0;
            if (*s && *s != ' ' && *s != '\n' && *s != '\r') fail("text after a closing quote");
        } else {
            l.tok[l.n] = s, l.quoted[l.n++] = 0;
            while (*s && *s != ' ' && *s != '\n' && *s != '\r') s++;
            if (*s) *s++ = 0;
        }
    }
    return l;
}

static int parse_int(const char* s) {
    char* end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (*end || end == s) fail("expected an integer, got %s", s);
    if (errno == ERANGE || v < INT32_MIN || v > INT32_MAX) fail("integer %s does not fit i32", s);
    return (int)v;
}

static int parse_tenths(const char* s) {
    const char* dot = strchr(s, '.');
    if (!dot) return parse_int(s) * 10;
    if (strlen(dot) != 2 || !isdigit((unsigned char)dot[1])) fail("xp %s has more than one decimal", s);
    char whole[32];
    snprintf(whole, sizeof(whole), "%.*s", (int)(dot - s), s);
    return parse_int(whole) * 10 + dot[1] - '0';
}

static int skill_id(const char* s) {
    for (int i = 0; i < SKILL_COUNT; i++)
        if (!strcmp(SKILL_NAMES[i], s)) return i;
    fail("unknown skill %s", s);
    return -1;
}

static int obj_id(Compiler* k, const char* s) {
    int id = name_find(&k->c->obj, s);
    if (id < 0) fail("no obj named %s in the cache", s);
    if (id >= 0xFFFF) fail("obj %s id %d does not fit u16", s, id);
    return id;
}

static int npc_id(Compiler* k, const char* s) {
    int id = name_find(&k->c->npc, s);
    if (id < 0) fail("no npc named %s in the cache", s);
    return id;
}

static int loc_id(Compiler* k, const char* s) {
    int id = name_find(&k->c->loc, s);
    if (id < 0) fail("no loc named %s in the cache", s);
    return id;
}

static int quest_of_name(Compiler* k, const char* s) {
    int row = name_find(&k->c->row, s);
    if (row < 0 || k->c->quest_of_row[row] < 0) fail("no released quest dbrow named %s", s);
    return k->c->quest_of_row[row];
}

static int op_index(const char* const ops[5], const char* op, const char* what, const char* name) {
    for (int i = 0; i < 5; i++)
        if (ops[i] && !strcmp(ops[i], op)) return i + 1;
    fail("%s %s has no op \"%s\" (ops: %s|%s|%s|%s|%s)", what, name, op, ops[0] ? ops[0] : "-", ops[1] ? ops[1] : "-",
        ops[2] ? ops[2] : "-", ops[3] ? ops[3] : "-", ops[4] ? ops[4] : "-");
    return -1;
}

static int var_ref_add(Compiler* k, VarSym sym, int lo, int hi) {
    for (int i = 0; i < k->var_ref_count; i++)
        if (k->var_refs[i].sym.kind == sym.kind && k->var_refs[i].sym.id == sym.id && k->var_refs[i].lo == lo && k->var_refs[i].hi == hi) return i;
    GROW(k->var_refs, k->var_ref_count, k->var_ref_cap);
    k->var_refs[k->var_ref_count] = (VarRef){sym, lo, hi};
    return k->var_ref_count++;
}

static VarRef var_of(const Cache* c, VarSym v) {
    if (v.kind != VAR_VARBIT) return (VarRef){v, 0, 31};
    const Varbit* b = &c->varbits[v.id];
    return (VarRef){(VarSym){VAR_VARP, b->base_varp}, b->lsb, b->msb};
}

static int var_ref(Compiler* k, const char* name, int file_quest);

static int var_ref32(Compiler* k, const char* name, int file_quest) {
    int ref = var_ref(k, name, file_quest);
    if (k->var_refs[ref].hi - k->var_refs[ref].lo != 31) fail("%s is not a 32-bit var", name);
    return ref;
}

static int quest_var_ref(Compiler* k, int quest) {
    VarRef r = var_of(k->c, k->c->quests[quest].var);
    return var_ref_add(k, r.sym, r.lo, r.hi);
}

static int var_ref(Compiler* k, const char* name, int file_quest) {
    if (!strcmp(name, "progress")) {
        if (file_quest < 0) fail("progress outside a quest file");
        return quest_var_ref(k, file_quest);
    }
    for (int i = 0; i < k->server_var_count; i++) {
        const ServerVar* s = &k->server_vars[i];
        if (!strcmp(s->name, name)) return var_ref_add(k, (VarSym){VAR_SERVER, s->word}, s->lo, s->lo + s->width - 1);
    }
    int p = name_find(&k->c->varp, name), b = name_find(&k->c->varbit, name);
    if (p >= 0 && b >= 0) fail("%s names both a varp and a varbit", name);
    if (p < 0 && b < 0) fail("no var named %s (cache varp, varbit, or a server var declared above)", name);
    VarRef r = var_of(k->c, p >= 0 ? (VarSym){VAR_VARP, p} : (VarSym){VAR_VARBIT, b});
    return var_ref_add(k, r.sym, r.lo, r.hi);
}

typedef struct {
    int kind, b;
    int64_t c;
    int negate;
} Cond;

enum { OBJSET_GLARIAL, OBJSET_COUNT };

static int pack_tile(int x, int y, int plane) {
    if (x < 0 || x >= 16384 || y < 0 || y >= 16384 || plane < 0 || plane > 3) fail("tile %d %d %d out of the world", x, y, plane);
    return plane << 28 | x << 14 | y;
}

/* var <name> ==|!=|>=|<=|>|< n, has <obj> [n], worn <obj>, stat <skill> >= n, qp >= n, slots >= n, weight <= grams, status <quest> done|started|unstarted,
 * in <area>, loc_in <area> (the trigger loc, or where the trigger npc stands), obj_at <obj> here|<x> <y> <plane>, since <32-bit var> < n, wields_only <objset>, armed <objset>, armoured, gloved, near <tiles>,
 * loc_near <loc> <tiles>, npc_near <npc> <tiles> [walk] (walk: in line of walk from the agent), hitspell <element>[_<tier>] and hitstyle melee|ranged|magic (a hitnpc trigger's attack),
 * afford <obj> <n> (carried and banked together), killedby player (a died trigger's killer) */
static int parse_cond(Compiler* k, Line* l, int i, int end, int file_quest, Cond* out) {
    const char* w = l->tok[i];
    if (!strcmp(w, "has")) {
        if (i + 1 >= end) fail("has wants an obj");
        int qty = 1, used = 2;
        if (i + 2 < end && isdigit((unsigned char)l->tok[i + 2][0])) qty = parse_int(l->tok[i + 2]), used = 3;
        *out = (Cond){OSRS_QC_HAS, obj_id(k, l->tok[i + 1]), qty, 0};
        return used;
    }
    if (!strcmp(w, "owns")) {
        if (i + 1 >= end) fail("owns wants an obj");
        *out = (Cond){OSRS_QC_OWNS, obj_id(k, l->tok[i + 1]), 1, 0};
        return 2;
    }
    if (!strcmp(w, "worn")) {
        if (i + 1 >= end) fail("worn wants an obj");
        *out = (Cond){OSRS_QC_WORN, obj_id(k, l->tok[i + 1]), 1, 0};
        return 2;
    }
    if (!strcmp(w, "in") || !strcmp(w, "loc_in")) {
        if (i + 1 >= end) fail("%s wants an area", w);
        int a = -1;
        for (int j = 0; j < k->area_count; j++)
            if (!strcmp(k->areas[j].name, l->tok[i + 1])) a = j;
        if (a < 0) fail("no area named %s (declare it above)", l->tok[i + 1]);
        *out = (Cond){w[0] == 'i' ? OSRS_QC_IN_AREA : OSRS_QC_LOC_IN_AREA, a, 0, 0};
        return 2;
    }
    if (!strcmp(w, "obj_at")) {
        if (i + 2 < end && !strcmp(l->tok[i + 2], "here")) {
            *out = (Cond){OSRS_QC_OBJ_AT, obj_id(k, l->tok[i + 1]), (int32_t)OSRS_QUEST_ANY_TILE, 0};
            return 3;
        }
        if (i + 4 >= end) fail("obj_at wants: obj_at <obj> here | obj_at <obj> <x> <y> <plane>");
        *out = (Cond){OSRS_QC_OBJ_AT, obj_id(k, l->tok[i + 1]), pack_tile(parse_int(l->tok[i + 2]), parse_int(l->tok[i + 3]), parse_int(l->tok[i + 4])), 0};
        return 5;
    }
    if (!strcmp(w, "agent_at")) {
        if (i + 3 >= end) fail("agent_at wants: agent_at <x> <y> <plane>");
        *out = (Cond){OSRS_QC_AGENT_AT, 0, pack_tile(parse_int(l->tok[i + 1]), parse_int(l->tok[i + 2]), parse_int(l->tok[i + 3])), 0};
        return 4;
    }
    if (!strcmp(w, "castable")) {
        *out = (Cond){OSRS_QC_SPELL_READY, 0, 0, 0};
        return 1;
    }
    if (!strcmp(w, "axis")) {
        *out = (Cond){OSRS_QC_LOC_AXIS, 0, 0, 0};
        return 1;
    }
    if (!strcmp(w, "side") || !strcmp(w, "facing")) {
        static const char* const sides[] = {"south", "north", "west", "east"};
        if (i + 1 >= end) fail("%s wants south, north, west or east", w);
        for (int d = 0; d < 4; d++)
            if (!strcmp(l->tok[i + 1], sides[d])) {
                *out = (Cond){w[0] == 's' ? OSRS_QC_LOC_SIDE : OSRS_QC_FACING, d, 0, 0};
                return 2;
            }
        fail("%s wants south, north, west or east", w);
    }
    if (!strcmp(w, "since")) {
        if (i + 3 >= end || strcmp(l->tok[i + 2], "<")) fail("since wants: since <var> < <ticks>");
        *out = (Cond){OSRS_QC_SINCE_LT, var_ref32(k, l->tok[i + 1], file_quest), parse_int(l->tok[i + 3]), 0};
        return 4;
    }
    if (!strcmp(w, "chance")) {
        if (i + 3 >= end) fail("chance wants: chance <skill> <low> <high>");
        int low = parse_int(l->tok[i + 2]), high = parse_int(l->tok[i + 3]);
        if (low < 0 || low > 0xFFFF || high < 0 || high > 0x7FFF) fail("chance %d %d", low, high);
        *out = (Cond){OSRS_QC_STAT_RANDOM, skill_id(l->tok[i + 1]), (int64_t)high << 16 | low, 0};
        return 4;
    }
    if (!strcmp(w, "carries_none") || !strcmp(w, "carries")) {
        if (i + 1 >= end) fail("%s wants an obj set", w);
        int set = -1;
        if (!strcmp(l->tok[i + 1], "glarial")) set = OBJSET_GLARIAL;
        for (int j = 0; j < k->objset_count; j++)
            if (!strcmp(k->objsets[j].name, l->tok[i + 1])) set = OBJSET_COUNT + j;
        if (set < 0) fail("no obj set named %s (glarial, or objset declared above)", l->tok[i + 1]);
        *out = (Cond){OSRS_QC_CARRIES_NONE, set, 0, w[7] != '_'};
        return 2;
    }
    if (!strcmp(w, "loc_near")) {
        if (i + 2 >= end) fail("loc_near wants: loc_near <loc> <range>");
        *out = (Cond){OSRS_QC_LOC_NEAR, loc_id(k, l->tok[i + 1]), parse_int(l->tok[i + 2]), 0};
        return 3;
    }
    if (!strcmp(w, "hitspell")) {
        static const char* const elements[] = {"wind", "water", "earth", "fire"};
        static const char* const tiers[] = {"strike", "bolt", "blast", "wave", "surge"};
        if (i + 1 >= end) fail("hitspell wants an element, or element_tier (wind_blast)");
        char e[32];
        snprintf(e, sizeof(e), "%s", l->tok[i + 1]);
        char* us = strchr(e, '_');
        int tier = -1, el = -1;
        if (us) {
            *us = 0;
            for (int t = 0; t < 5; t++)
                if (!strcmp(us + 1, tiers[t])) tier = t;
            if (tier < 0) fail("hitspell tier %s", us + 1);
        }
        for (int t = 0; t < 4; t++)
            if (!strcmp(e, elements[t])) el = t;
        if (el < 0) fail("hitspell element %s", e);
        *out = (Cond){OSRS_QC_HIT_SPELL, el, tier, 0};
        return 2;
    }
    if (!strcmp(w, "hitstyle")) {
        static const char* const styles[] = {"melee", "ranged", "magic"};
        if (i + 1 >= end) fail("hitstyle wants melee, ranged or magic");
        for (int t = 0; t < 3; t++)
            if (!strcmp(l->tok[i + 1], styles[t])) {
                *out = (Cond){OSRS_QC_HIT_STYLE, OSRS_QUEST_HIT_MELEE + t, 0, 0};
                return 2;
            }
        fail("hitstyle wants melee, ranged or magic");
    }
    if (!strcmp(w, "npc_near")) {
        if (i + 2 >= end) fail("npc_near wants: npc_near <npc> <range> [walk]");
        int walk = i + 3 < end && !strcmp(l->tok[i + 3], "walk");
        *out = (Cond){OSRS_QC_NPC_NEAR, npc_id(k, l->tok[i + 1]), parse_int(l->tok[i + 2]) | walk << 8, 0};
        return 3 + walk;
    }
    if (!strcmp(w, "afford")) {
        if (i + 2 >= end) fail("afford wants: afford <obj> <n> (carried and banked together)");
        *out = (Cond){OSRS_QC_AFFORD, obj_id(k, l->tok[i + 1]), parse_int(l->tok[i + 2]), 0};
        return 3;
    }
    if (!strcmp(w, "killedby")) {
        if (i + 1 >= end || strcmp(l->tok[i + 1], "player")) fail("killedby wants: killedby player");
        *out = (Cond){OSRS_QC_KILLED_BY_PLAYER, 0, 0, 0};
        return 2;
    }
    if (!strcmp(w, "near")) {
        if (i + 1 >= end) fail("near wants a range in tiles");
        *out = (Cond){OSRS_QC_NEAR, 0, parse_int(l->tok[i + 1]), 0};
        return 2;
    }
    if (!strcmp(w, "used")) {
        if (i + 1 >= end) fail("used wants an obj");
        *out = (Cond){OSRS_QC_USED, obj_id(k, l->tok[i + 1]), 0, 0};
        return 2;
    }
    if (!strcmp(w, "empty")) {
        *out = (Cond){OSRS_QC_EMPTY, 0, 0, 0};
        return 1;
    }
    if (!strcmp(w, "armoured") || !strcmp(w, "gloved")) {
        *out = (Cond){w[0] == 'a' ? OSRS_QC_ARMOURED : OSRS_QC_GLOVED, 0, 0, 0};
        return 1;
    }
    if (!strcmp(w, "wields_only") || !strcmp(w, "armed")) {
        if (i + 1 >= end) fail("%s wants an obj set", w);
        int set = -1;
        for (int j = 0; j < k->objset_count; j++)
            if (!strcmp(k->objsets[j].name, l->tok[i + 1])) set = OBJSET_COUNT + j;
        if (set < 0) fail("no obj set named %s (objset declared above)", l->tok[i + 1]);
        *out = (Cond){w[0] == 'a' ? OSRS_QC_ARMED : OSRS_QC_WIELDS_ONLY, set, 0, 0};
        return 2;
    }
    if (!strcmp(w, "worn_count")) {
        if (i + 3 >= end || strcmp(l->tok[i + 2], ">=")) fail("worn_count wants: worn_count <objset> >= <n>");
        int set = -1;
        for (int j = 0; j < k->objset_count; j++)
            if (!strcmp(k->objsets[j].name, l->tok[i + 1])) set = OBJSET_COUNT + j;
        if (set < 0) fail("no obj set named %s (objset declared above)", l->tok[i + 1]);
        *out = (Cond){OSRS_QC_WORN_COUNT_GE, set, parse_int(l->tok[i + 3]), 0};
        return 4;
    }
    if (!strcmp(w, "status")) {
        if (i + 2 >= end) fail("status wants <quest> done|started|unstarted");
        int qi = quest_of_name(k, l->tok[i + 1]);
        const QuestRow* q = &k->c->quests[qi];
        int ref = quest_var_ref(k, qi);
        const char* s = l->tok[i + 2];
        if (!strcmp(s, "done")) *out = (Cond){OSRS_QC_VAR_GE, ref, q->endstate, 0};
        else if (!strcmp(s, "started")) *out = (Cond){OSRS_QC_VAR_GE, ref, q->unstarted + 1, 0};
        else if (!strcmp(s, "unstarted")) *out = (Cond){OSRS_QC_VAR_GE, ref, q->unstarted + 1, 1};
        else fail("status wants done, started or unstarted");
        return 3;
    }
    int kind, b = 0, used;
    const char *op, *value;
    if (!strcmp(w, "statsum")) {
        if (i + 4 >= end) fail("statsum wants: statsum <skill> <skill> >= <level>");
        if (strcmp(l->tok[i + 3], ">=")) fail("statsum takes >= only");
        *out = (Cond){OSRS_QC_STAT_SUM_GE, skill_id(l->tok[i + 1]) | skill_id(l->tok[i + 2]) << 8, parse_int(l->tok[i + 4]), 0};
        return 5;
    }
    if (!strcmp(w, "var") || !strcmp(w, "stat") || !strcmp(w, "boosted")) {
        if (i + 3 >= end) fail("%s condition is incomplete", w);
        kind = w[0] == 'v'                                                       ? OSRS_QC_VAR_GE
               : w[0] == 'b' || (file_quest >= 0 && k->c->quests[file_quest].boostable) ? OSRS_QC_STAT_CURRENT_GE
                                                                                : OSRS_QC_STAT_GE;
        b = kind == OSRS_QC_VAR_GE ? var_ref(k, l->tok[i + 1], file_quest) : skill_id(l->tok[i + 1]);
        op = l->tok[i + 2], value = l->tok[i + 3], used = 4;
    } else if (!strcmp(w, "qp") || !strcmp(w, "slots") || !strcmp(w, "combat") || !strcmp(w, "weight")) {
        if (i + 2 >= end) fail("%s condition is incomplete", w);
        kind = w[0] == 'q' ? OSRS_QC_QP_GE : w[0] == 's' ? OSRS_QC_SLOTS_GE : w[0] == 'c' ? OSRS_QC_COMBAT_GE : OSRS_QC_WEIGHT_GE;
        op = l->tok[i + 1], value = l->tok[i + 2], used = 3;
    } else {
        fail("unknown condition %s", w);
        return 0;
    }
    if (kind == OSRS_QC_VAR_GE && isalpha((unsigned char)value[0])) {
        int c = var_ref(k, value, file_quest);
        if (!strcmp(op, "==") || !strcmp(op, "!=")) *out = (Cond){OSRS_QC_VAR_EQ_VAR, b, c, op[0] == '!'};
        else if (!strcmp(op, ">=")) *out = (Cond){OSRS_QC_VAR_GE_VAR, b, c, 0};
        else if (!strcmp(op, "<")) *out = (Cond){OSRS_QC_VAR_GE_VAR, b, c, 1};
        else if (!strcmp(op, "<=")) *out = (Cond){OSRS_QC_VAR_GE_VAR, c, b, 0};
        else if (!strcmp(op, ">")) *out = (Cond){OSRS_QC_VAR_GE_VAR, c, b, 1};
        else fail("operator %s is not allowed between vars", op);
        return used;
    }
    int64_t v = parse_int(value);
    if (!strcmp(op, ">=")) *out = (Cond){kind, b, v, 0};
    else if (!strcmp(op, ">")) *out = (Cond){kind, b, v + 1, 0};
    else if (!strcmp(op, "<")) *out = (Cond){kind, b, v, 1};
    else if (!strcmp(op, "<=")) *out = (Cond){kind, b, v + 1, 1};
    else if (kind == OSRS_QC_VAR_GE && !strcmp(op, "==")) *out = (Cond){OSRS_QC_VAR_EQ, b, v, 0};
    else if (kind == OSRS_QC_VAR_GE && !strcmp(op, "!=")) *out = (Cond){OSRS_QC_VAR_EQ, b, v, 1};
    else fail("operator %s is not allowed on %s", op, w);
    return used;
}

typedef struct {
    Compiler* k;
    int file_quest;
    Slot pending;
    int menu;
} Block;

static int block_node(Block* bk, int kind) {
    if (bk->pending.kind == SLOT_NONE) fail("statement after the block already ended (end, goto or menu); start a label");
    int n = add_node(bk->k, kind, bk->file_quest);
    slot_set(bk->k, bk->pending, n);
    bk->pending = (Slot){SLOT_NEXT, n};
    return n;
}

static void block_jump(Block* bk, Ref target) {
    int n = block_node(bk, QN_GOTO);
    bk->k->nodes[n].alt = target;
    bk->pending = (Slot){SLOT_NONE, 0};
}

/* if A & B -> L: a BRANCH per condition, all true reaches L, the first false falls through. ifnot: the first false reaches L. */
static void compile_if(Block* bk, Line* l, int negate_all) {
    Compiler* k = bk->k;
    if (bk->pending.kind == SLOT_NONE) fail("statement after the block already ended (end, goto or menu); start a label");
    int arrow = l->n - 2;
    if (arrow < 1 || l->quoted[arrow] || strcmp(l->tok[arrow], "->"))
        fail("%s wants: %s <cond> [& <cond>...] -> <label>", l->tok[0], l->tok[0]);
    if (arrow == 1 || !strcmp(l->tok[arrow - 1], "&")) fail("%s needs a condition before ->", l->tok[0]);
    Ref target = target_ref(k, l->tok[arrow + 1]);
    Slot falls[8];
    int fall_count = 0;
    Slot pass = bk->pending;
    for (int i = 1, j = 0; i < arrow; j++) {
        if (j == 8) fail("too many conjuncts");
        Cond cond;
        i += parse_cond(k, l, i, arrow, bk->file_quest, &cond);
        if (i < arrow) {
            if (strcmp(l->tok[i], "&")) fail("conditions join with &");
            i++;
        }
        int node = add_node(k, OSRS_QN_BRANCH, bk->file_quest);
        k->nodes[node].a = cond.kind, k->nodes[node].b = cond.b, k->nodes[node].c = cond.c;
        slot_set(k, pass, node);
        Slot on_true = {cond.negate ? SLOT_NEXT : SLOT_ALT, node}, on_false = {cond.negate ? SLOT_ALT : SLOT_NEXT, node};
        if (negate_all) slot_set(k, on_false, target);
        else falls[fall_count++] = on_false;
        pass = on_true;
    }
    if (negate_all) {
        bk->pending = pass;
        return;
    }
    slot_set(k, pass, target);
    if (fall_count == 1) {
        bk->pending = falls[0];
        return;
    }
    int join = add_node(k, QN_GOTO, bk->file_quest);
    for (int j = 0; j < fall_count; j++) slot_set(k, falls[j], join);
    bk->pending = (Slot){SLOT_ALT, join};
}

static int effect_node(Block* bk, int effect, int b, int64_t c) {
    int n = block_node(bk, OSRS_QN_EFFECT);
    bk->k->nodes[n].a = effect, bk->k->nodes[n].b = b, bk->k->nodes[n].c = c;
    return n;
}


static void close_menu(Block* bk) {
    if (bk->menu >= 0 && bk->k->nodes[bk->menu].a < 2) fail("menu has fewer than 2 options");
    bk->menu = -1;
}

static void compile_statement(Block* bk, Line* l) {
    Compiler* k = bk->k;
    const char* w = l->tok[0];
    int fq = bk->file_quest;
    if (bk->menu >= 0 && l->quoted[0]) {
        if (l->n != 3 || strcmp(l->tok[1], "->")) fail("menu option wants: \"text\" -> <label>|end");
        CNode* m = &k->nodes[bk->menu];
        if (m->a == 5) fail("menu has more than 5 options");
        if (m->a && m->b + m->a != k->option_count) fail("menu options are not contiguous");
        if (!m->a) m->b = k->option_count;
        GROW(k->options, k->option_count, k->option_cap);
        k->options[k->option_count++] = (COption){target_ref(k, l->tok[2]), ids_get(ID_TEXT, l->tok[0])};
        m->a++;
        return;
    }
    close_menu(bk);
    if (!strcmp(w, "npc")) {
        int t = 1, speaker = OSRS_QUEST_NONE;
        if (l->n == 3 && l->quoted[2]) speaker = npc_id(k, l->tok[1]), t = 2;
        else if (l->n != 2 || !l->quoted[1]) fail("npc wants: npc [<npc>] \"text\"");
        int n = block_node(bk, OSRS_QN_PAGE_NPC);
        k->nodes[n].b = speaker, k->nodes[n].text = ids_get(ID_TEXT, l->tok[t]);
    } else if (!strcmp(w, "player") || !strcmp(w, "mesbox")) {
        if (l->n != 2 || !l->quoted[1]) fail("%s wants one \"text\"", w);
        int n = block_node(bk, w[0] == 'p' ? OSRS_QN_PAGE_PLAYER : OSRS_QN_PAGE_MESBOX);
        k->nodes[n].text = ids_get(ID_TEXT, l->tok[1]);
    } else if (!strcmp(w, "objbox")) {
        if (l->n != 3 || !l->quoted[2]) fail("objbox wants: objbox <obj> \"text\"");
        int n = block_node(bk, OSRS_QN_PAGE_OBJBOX);
        k->nodes[n].b = obj_id(k, l->tok[1]), k->nodes[n].text = ids_get(ID_TEXT, l->tok[2]);
    } else if (!strcmp(w, "mes")) {
        if (l->n != 2 || !l->quoted[1]) fail("mes wants one \"text\"");
        int n = effect_node(bk, OSRS_QE_MES, 0, 0);
        k->nodes[n].text = ids_get(ID_TEXT, l->tok[1]);
    } else if (!strcmp(w, "menu")) {
        int n = block_node(bk, OSRS_QN_MENU);
        if (l->n == 2 && l->quoted[1]) k->nodes[n].text = ids_get(ID_TEXT, l->tok[1]);
        else if (l->n != 1) fail("menu wants an optional \"title\"");
        k->nodes[n].next = OSRS_QUEST_NODE_END;
        bk->pending = (Slot){SLOT_NONE, 0};
        bk->menu = n;
    } else if (!strcmp(w, "if") || !strcmp(w, "ifnot")) {
        compile_if(bk, l, w[2] == 'n');
    } else if (!strcmp(w, "set") || !strcmp(w, "add")) {
        if (l->n != 3) fail("%s wants: %s <var> <value>", w, w);
        effect_node(bk, w[0] == 's' ? OSRS_QE_SET_VAR : OSRS_QE_ADD_VAR, var_ref(k, l->tok[1], fq), parse_int(l->tok[2]));
    } else if (!strcmp(w, "deliver")) {
        if (l->n != 4) fail("deliver wants: deliver <obj> <var> <cap>");
        int ref = var_ref(k, l->tok[2], fq), cap = parse_int(l->tok[3]);
        if (cap <= 0 || cap > 0x7FFF || ref > 0xFFFF) fail("deliver cap %d", cap);
        effect_node(bk, OSRS_QE_DELIVER, obj_id(k, l->tok[1]), (int64_t)cap << 16 | ref);
    } else if (!strcmp(w, "take") || !strcmp(w, "give")) {
        if (l->n != 3) fail("%s wants: %s <obj> <count>", w, w);
        int qty = w[0] == 't' && !strcmp(l->tok[2], "all") ? 0 : parse_int(l->tok[2]);
        if (qty <= 0 && (w[0] != 't' || strcmp(l->tok[2], "all"))) fail("count %d", qty);
        int used = w[0] == 't' && !strcmp(l->tok[1], "used");
        effect_node(bk, w[0] == 't' ? OSRS_QE_INV_DEL : OSRS_QE_INV_ADD, used ? (int)OSRS_QUEST_NONE : obj_id(k, l->tok[1]), qty);
    } else if (!strcmp(w, "pickup")) {
        if (l->n != 1) fail("pickup takes nothing");
        effect_node(bk, OSRS_QE_PICKUP, 0, 0);
    } else if (!strcmp(w, "take_worn")) {
        if (l->n != 2) fail("take_worn wants: take_worn <obj>");
        effect_node(bk, OSRS_QE_WORN_DEL, obj_id(k, l->tok[1]), 0);
    } else if (!strcmp(w, "xp")) {
        if (l->n != 3) fail("xp wants: xp <skill> <xp>");
        effect_node(bk, OSRS_QE_XP, skill_id(l->tok[1]), parse_tenths(l->tok[2]));
    } else if (!strcmp(w, "complete")) {
        if (fq < 0 || l->n != 1) fail("complete takes nothing and needs a quest file");
        effect_node(bk, OSRS_QE_COMPLETE, fq, 0);
    } else if (!strcmp(w, "spawn")) {
        if (l->n == 3 && !strcmp(l->tok[2], "here")) effect_node(bk, OSRS_QE_SPAWN_OWNED, npc_id(k, l->tok[1]), (int32_t)OSRS_QUEST_ANY_TILE);
        else if (l->n == 3 && !strcmp(l->tok[2], "there")) effect_node(bk, OSRS_QE_SPAWN_OWNED, npc_id(k, l->tok[1]), (int32_t)OSRS_QUEST_TRIGGER_NPC_TILE);
        else if (l->n == 5) effect_node(bk, OSRS_QE_SPAWN_OWNED, npc_id(k, l->tok[1]), pack_tile(parse_int(l->tok[2]), parse_int(l->tok[3]), parse_int(l->tok[4])));
        else fail("spawn wants: spawn <npc> here | there (the trigger npc's tile) | <x> <y> <plane>");
    } else if (!strcmp(w, "spawnfor")) {
        if (l->n != 3) fail("spawnfor wants: spawnfor <npc> <ticks>");
        int ticks = parse_int(l->tok[2]);
        if (ticks < 1) fail("spawnfor ticks %d", ticks);
        effect_node(bk, OSRS_QE_SPAWN_FOR, npc_id(k, l->tok[1]), ticks);
    } else if (!strcmp(w, "despawn")) {
        if (l->n != 2) fail("despawn wants: despawn <npc>");
        effect_node(bk, OSRS_QE_DESPAWN_OWNED, npc_id(k, l->tok[1]), 0);
    } else if (!strcmp(w, "roll")) {
        if (l->n != 3) fail("roll wants: roll <var> <n>");
        int n = parse_int(l->tok[2]);
        if (n < 2) fail("roll %d", n);
        effect_node(bk, OSRS_QE_ROLL, var_ref(k, l->tok[1], fq), n);
    } else if (!strcmp(w, "drain")) {
        if (l->n < 2 || l->n > 4) fail("drain wants: drain <skill> [levels [percent of the base level]]");
        int levels = l->n >= 3 ? parse_int(l->tok[2]) : 0, pct = l->n == 4 ? parse_int(l->tok[3]) : 0;
        if (levels < 0 || levels > 0xFFFF || pct < 0 || pct > 100) fail("drain %d %d", levels, pct);
        effect_node(bk, OSRS_QE_DRAIN, skill_id(l->tok[1]), (int64_t)pct << 16 | levels);
    } else if (!strcmp(w, "stamp")) {
        if (l->n != 2) fail("stamp wants: stamp <32-bit var>");
        effect_node(bk, OSRS_QE_STAMP, var_ref32(k, l->tok[1], fq), 0);
    } else if (!strcmp(w, "swap")) {
        if (l->n != 3) fail("swap wants: swap <obj> <obj>");
        effect_node(bk, OSRS_QE_SWAP, obj_id(k, l->tok[1]), obj_id(k, l->tok[2]));
    } else if (!strcmp(w, "locadd")) {
        if (l->n != 6) fail("locadd wants: locadd <loc> <x> <y> <plane> <angle>");
        int angle = parse_int(l->tok[5]);
        if (angle < 0 || angle > 3) fail("angle %d", angle);
        effect_node(bk, OSRS_QE_LOC_ADD, loc_id(k, l->tok[1]), (int32_t)((uint32_t)pack_tile(parse_int(l->tok[2]), parse_int(l->tok[3]), parse_int(l->tok[4])) | (uint32_t)angle << 30));
    } else if (!strcmp(w, "locchange")) {
        if (l->n != 5) fail("locchange wants: locchange <loc> <to loc> <range> <ticks>");
        int range = parse_int(l->tok[3]), ticks = parse_int(l->tok[4]), to = loc_id(k, l->tok[2]);
        if (range < 0 || range > 15 || ticks < 1 || ticks > 2047 || to > 0xFFFF) fail("locchange %s range %d ticks %d", l->tok[2], range, ticks);
        effect_node(bk, OSRS_QE_LOC_CHANGE, loc_id(k, l->tok[1]), (int32_t)((uint32_t)ticks << 20 | (uint32_t)range << 16 | (uint32_t)to));
    } else if (!strcmp(w, "discard")) {
        if (l->n != 1) fail("discard takes nothing");
        effect_node(bk, OSRS_QE_DISCARD, 0, 0);
    } else if (!strcmp(w, "tele")) {
        if (l->n != 4) fail("tele wants: tele <x> <y> <plane>");
        effect_node(bk, OSRS_QE_TELEPORT, 0, pack_tile(parse_int(l->tok[1]), parse_int(l->tok[2]), parse_int(l->tok[3])));
    } else if (!strcmp(w, "delay")) {
        if (l->n != 2) fail("delay wants: delay <ticks>");
        effect_node(bk, OSRS_QE_DELAY, 0, parse_int(l->tok[1]));
    } else if (!strcmp(w, "queue")) {
        if (l->n != 3) fail("queue wants: queue <ticks> <label>");
        bk->k->nodes[effect_node(bk, OSRS_QE_QUEUE, 0, parse_int(l->tok[1]))].alt = target_ref(k, l->tok[2]);
    } else if (!strcmp(w, "pass")) {
        if (l->n != 1) fail("pass takes nothing");
        effect_node(bk, OSRS_QE_PASS_LOC, 0, 0);
    } else if (!strcmp(w, "traverse")) {
        if (l->n != 1) fail("traverse takes nothing");
        effect_node(bk, OSRS_QE_TRAVERSE, 0, 0);
    } else if (!strcmp(w, "aprange")) {
        if (l->n != 2) fail("aprange wants a range in tiles");
        int range = parse_int(l->tok[1]);
        if (range < -1 || range > 127) fail("aprange %d", range);
        effect_node(bk, OSRS_QE_APRANGE, 0, range);
    } else if (!strcmp(w, "tele_rel")) {
        if (l->n != 3 && l->n != 4) fail("tele_rel wants: tele_rel <dx> <dy> [<dplane>]");
        int dx = parse_int(l->tok[1]), dy = parse_int(l->tok[2]), dp = l->n == 4 ? parse_int(l->tok[3]) : 0;
        if (dx < -32768 || dx > 32767 || dy < -32768 || dy > 32767 || dp < -3 || dp > 3) fail("tele_rel out of range");
        effect_node(bk, OSRS_QE_TELEPORT_REL, (uint16_t)dp, (int64_t)(int32_t)((uint32_t)(uint16_t)dy << 16 | (uint16_t)dx));
    } else if (!strcmp(w, "drop")) {
        if (l->n != 3) fail("drop wants: drop <obj> <count>");
        int qty = parse_int(l->tok[2]);
        if (qty <= 0) fail("count %d", qty);
        effect_node(bk, OSRS_QE_DROP, obj_id(k, l->tok[1]), qty);
    } else if (!strcmp(w, "dropall")) {
        if (l->n != 3) fail("dropall wants: dropall <obj> <count>");
        int qty = parse_int(l->tok[2]);
        if (qty <= 0) fail("count %d", qty);
        effect_node(bk, OSRS_QE_DROP_ALL, obj_id(k, l->tok[1]), qty);
    } else if (!strcmp(w, "npcwalk")) {
        if (l->n != 5) fail("npcwalk wants: npcwalk <npc> <x> <y> <plane>");
        effect_node(bk, OSRS_QE_NPC_WALK, npc_id(k, l->tok[1]), pack_tile(parse_int(l->tok[2]), parse_int(l->tok[3]), parse_int(l->tok[4])));
    } else if (!strcmp(w, "pay") || !strcmp(w, "deathdrop")) {
        if (l->n != 3) fail("%s wants: %s <obj> <n>", w, w);
        effect_node(bk, w[0] == 'p' ? OSRS_QE_PAY : OSRS_QE_DEATH_DROP, obj_id(k, l->tok[1]), parse_int(l->tok[2]));
    } else if (!strcmp(w, "npcpush")) {
        int n = l->n == 2 ? parse_int(l->tok[1]) : 0;
        if (n < 1 || n > 8) fail("npcpush wants: npcpush <tiles 1..8>");
        effect_node(bk, OSRS_QE_NPC_PUSH, 0, n);
    } else if (!strcmp(w, "npcdel")) {
        if (l->n != 1) fail("npcdel takes nothing");
        effect_node(bk, OSRS_QE_NPC_DEL, 0, 0);
    } else if (!strcmp(w, "drop_at")) {
        if (l->n == 3 && !strcmp(l->tok[2], "here")) effect_node(bk, OSRS_QE_DROP_AT, obj_id(k, l->tok[1]), (int32_t)OSRS_QUEST_ANY_TILE);
        else if (l->n == 5) effect_node(bk, OSRS_QE_DROP_AT, obj_id(k, l->tok[1]), pack_tile(parse_int(l->tok[2]), parse_int(l->tok[3]), parse_int(l->tok[4])));
        else fail("drop_at wants: drop_at <obj> here | drop_at <obj> <x> <y> <plane>");
    } else if (!strcmp(w, "damage_roll")) {
        if (l->n != 2 || parse_int(l->tok[1]) < 1) fail("damage_roll wants: damage_roll <max hitpoints>");
        effect_node(bk, OSRS_QE_DAMAGE_ROLL, 0, parse_int(l->tok[1]));
    } else if (!strcmp(w, "damage")) {
        if (l->n != 2 && l->n != 3) fail("damage wants: damage <hitpoints> [<percent of current hitpoints>]");
        effect_node(bk, OSRS_QE_DAMAGE, l->n == 3 ? parse_int(l->tok[2]) : 0, parse_int(l->tok[1]));
    } else if (!strcmp(w, "cast")) {
        if (l->n != 1) fail("cast takes nothing");
        effect_node(bk, OSRS_QE_CAST, 0, 0);
    } else if (!strcmp(w, "nohit")) {
        if (l->n != 1) fail("nohit takes nothing");
        effect_node(bk, OSRS_QE_NOHIT, 0, 0);
    } else if (!strcmp(w, "npcheal")) {
        if (l->n > 2) fail("npcheal wants: npcheal [<hp>]");
        int hp = l->n == 2 ? parse_int(l->tok[1]) : 0;
        if (l->n == 2 && hp < 1) fail("npcheal hp %d", hp);
        effect_node(bk, OSRS_QE_NPC_HEAL, 0, hp);
    } else if (!strcmp(w, "changetype")) {
        if (l->n != 2 && l->n != 3) fail("changetype wants: changetype <npc> [<ticks>, for a static spawn]");
        int ticks = l->n == 3 ? parse_int(l->tok[2]) : 0;
        if (l->n == 3 && ticks < 1) fail("changetype ticks %d", ticks);
        effect_node(bk, OSRS_QE_CHANGE_TYPE, npc_id(k, l->tok[1]), ticks);
    } else if (!strcmp(w, "openshop")) {
        if (l->n > 2) fail("openshop wants: openshop [<npc op 1..15>]");
        int op = l->n == 2 ? parse_int(l->tok[1]) : 0;
        if (l->n == 2 && (op < 1 || op > 15)) fail("openshop op %d", op);
        effect_node(bk, OSRS_QE_OPEN_SHOP, 0, op);
    } else if (!strcmp(w, "openbank")) {
        if (l->n != 1) fail("openbank takes nothing");
        effect_node(bk, OSRS_QE_OPEN_BANK, 0, 0);
    } else if (!strcmp(w, "opencollect")) {
        if (l->n != 1) fail("opencollect takes nothing");
        effect_node(bk, OSRS_QE_OPEN_COLLECT, 0, 0);
    } else if (!strcmp(w, "temple")) {
        static const char* const actions[] = {"sync", "repair", "kill", "chest"};
        int action = -1;
        for (int i = 0; i < 4; i++)
            if (l->n == 2 && !strcmp(l->tok[1], actions[i])) action = i;
        if (action < 0) fail("temple wants: temple sync|repair|kill|chest");
        effect_node(bk, OSRS_QE_TEMPLE, 0, action);
    } else if (!strcmp(w, "barrows")) {
        static const char* const actions[] = {"kill", "door", "chest", "reset", "layout", "ladder", "chestopen"};
        int action = -1;
        for (int i = 0; i < 7; i++)
            if (l->n == 2 && !strcmp(l->tok[1], actions[i])) action = i;
        if (action < 0) fail("barrows wants: barrows kill|door|chest|reset|layout|ladder|chestopen");
        effect_node(bk, OSRS_QE_BARROWS, 0, action);
    } else if (!strcmp(w, "tog")) {
        static const char* const actions[] = {"check", "start", "collect"};
        int action = -1;
        for (int i = 0; i < 3; i++)
            if (l->n == 2 && !strcmp(l->tok[1], actions[i])) action = i;
        if (action < 0) fail("tog wants: tog check|start|collect");
        effect_node(bk, OSRS_QE_TOG, 0, action);
    } else if (!strcmp(w, "abyss")) {
        static const char* const actions[] = {"teleport", "mine", "chop", "burn", "eyes", "gap", "pass", "repair", "fill", "check", "empty"};
        int action = -1;
        for (int i = 0; i < 11; i++)
            if (l->n == 2 && !strcmp(l->tok[1], actions[i])) action = i;
        if (action < 0) fail("abyss wants: abyss teleport|mine|chop|burn|eyes|gap|pass|repair|fill|check|empty");
        effect_node(bk, OSRS_QE_ABYSS, 0, action);
    } else if (!strcmp(w, "wyson_trade")) {
        if (l->n != 1) fail("wyson_trade takes nothing");
        effect_node(bk, OSRS_QE_WYSON, 0, 0);
    } else if (!strcmp(w, "mage_arena_duel")) {
        if (l->n != 1) fail("mage_arena_duel takes nothing");
        effect_node(bk, OSRS_QE_MAGE_ARENA_DUEL, 0, 0);
    } else if (!strcmp(w, "wbsupport")) {
        if (l->n != 1) fail("wbsupport takes nothing");
        effect_node(bk, OSRS_QE_WB_SUPPORT, 0, 0);
    } else if (!strcmp(w, "feel_orb")) {
        if (l->n != 2) fail("feel_orb wants: feel_orb <area>");
        int area = 0;
        while (area < k->area_count && strcmp(k->areas[area].name, l->tok[1])) area++;
        if (area == k->area_count) fail("no area named %s (declare it above)", l->tok[1]);
        effect_node(bk, OSRS_QE_FEEL_ORB, area, 0);
    } else if (!strcmp(w, "fallthrough")) {
        if (l->n != 1) fail("fallthrough takes nothing");
        effect_node(bk, OSRS_QE_FALLTHROUGH, 0, 0);
    } else if (!strcmp(w, "bankall")) {
        if (l->n != 1) fail("bankall takes nothing");
        effect_node(bk, OSRS_QE_BANK_ALL, 0, 0);
    } else if (!strcmp(w, "restore")) {
        if (l->n != 2) fail("restore wants: restore <skill>");
        effect_node(bk, OSRS_QE_RESTORE, skill_id(l->tok[1]), 0);
    } else if (!strcmp(w, "engage")) {
        if (l->n != 1) fail("engage takes nothing");
        effect_node(bk, OSRS_QE_ENGAGE, 0, 0);
    } else if (!strcmp(w, "give_var")) {
        if (l->n != 3) fail("give_var wants: give_var <obj> <var>");
        effect_node(bk, OSRS_QE_INV_ADD_VAR, obj_id(k, l->tok[1]), var_ref(k, l->tok[2], fq));
    } else if (!strcmp(w, "lock")) {
        int len = l->n == 4 && !strcmp(l->tok[2], "->") ? (int)strlen(l->tok[1]) : 0;
        if (len < 1 || len > 4) fail("lock wants: lock <WORD of 1..4 letters A..Z> -> <label>");
        int32_t word = 0;
        for (int i = 0; i < len; i++) {
            if (l->tok[1][i] < 'A' || l->tok[1][i] > 'Z') fail("lock word letters are A..Z");
            word |= (int32_t)(l->tok[1][i] - 'A') << 5 * i;
        }
        int n = block_node(bk, OSRS_QN_LOCK);
        k->nodes[n].a = len, k->nodes[n].c = word;
        slot_set(k, (Slot){SLOT_ALT, n}, target_ref(k, l->tok[3]));
    } else if (!strcmp(w, "goto")) {
        if (l->n != 2) fail("goto wants a label");
        block_jump(bk, target_ref(k, l->tok[1]));
    } else if (!strcmp(w, "end")) {
        if (l->n != 1) fail("end takes nothing");
        block_jump(bk, OSRS_QUEST_NODE_END);
    } else {
        fail("unknown statement %s", w);
    }
}

static uint32_t g_trigger_tile;
static int g_trigger_ap;

static void add_trigger(Compiler* k, int kind, int op, int type, int obj, const char* label) {
    for (int ap = 0; ap <= g_trigger_ap; ap++) {
        GROW(k->triggers, k->trigger_count, k->trigger_cap);
        k->triggers[k->trigger_count++] = (CTrigger){kind, op | (ap ? OSRS_QUEST_OP_AP : 0), type, obj, g_trigger_tile, target_ref(k, label), g_at};
    }
}

/* on talk <npc> | opnpc <npc> "Op" | oploc <loc> "Op" | opheld <obj> "Op" | opobj <obj> "Op" | usenpc <obj> <npc> | useloc <obj | category_N> <loc>
 * | useheld <obj> <obj> | useobj <obj> <ground obj> | kill <npc> | hitnpc <npc> | dienpc <npc> | dieagent <npc> (its hit would take the agent to 0) | obtain <obj> | enter <area>, then an optional `at <x> <y> <plane>` for loc kinds, then an optional `ap` for npc and loc
 * kinds (the entry also fires on the approach trigger, in ap range with line of sight), then -> <label>. useloc category_N: one trigger per obj
 * of cache category N (lostcity oc_category). */
static void compile_on(Compiler* k, Line* l) {
    if (l->n < 4 || strcmp(l->tok[l->n - 2], "->")) fail("on wants: on <kind> <args> -> <label>");
    g_trigger_ap = l->n > 4 && !l->quoted[l->n - 3] && !strcmp(l->tok[l->n - 3], "ap");
    if (g_trigger_ap) {
        if (strcmp(l->tok[1], "talk") && strcmp(l->tok[1], "opnpc") && strcmp(l->tok[1], "oploc") && strcmp(l->tok[1], "usenpc") &&
            strcmp(l->tok[1], "useloc"))
            fail("ap only qualifies npc and loc kinds");
        l->tok[l->n - 3] = l->tok[l->n - 2], l->tok[l->n - 2] = l->tok[l->n - 1], l->n--;
    }
    const char* kind = l->tok[1];
    const char* label = l->tok[l->n - 1];
    int args = l->n - 4;
    g_trigger_tile = OSRS_QUEST_ANY_TILE;
    if (args > 4 && !l->quoted[l->n - 6] && !strcmp(l->tok[l->n - 6], "at")) {
        if (strcmp(kind, "oploc") && strcmp(kind, "useloc") && strcmp(kind, "spellloc")) fail("at only qualifies oploc, useloc and spellloc");
        g_trigger_tile = (uint32_t)pack_tile(parse_int(l->tok[l->n - 5]), parse_int(l->tok[l->n - 4]), parse_int(l->tok[l->n - 3]));
        args -= 4;
    }
    Cache* c = k->c;
    if (!strcmp(kind, "talk") || !strcmp(kind, "opnpc")) {
        int talk = kind[0] == 't';
        if (args != (talk ? 1 : 2)) fail("%s has the wrong argument count", kind);
        int id = npc_id(k, l->tok[2]);
        NpcDef d = npc_decode(cache_group_file(&c->npc_files, id));
        add_trigger(k, OSRS_QT_OPNPC, op_index(d.ops, talk ? "Talk-to" : l->tok[3], "npc", l->tok[2]), id, OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "spellloc")) {
        if (args != 1) fail("spellloc wants <loc>");
        add_trigger(k, OSRS_QT_OPLOC, (int)OSRS_QUEST_OP_SPELL, loc_id(k, l->tok[2]), OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "oploc")) {
        if (args != 2) fail("oploc wants <loc> \"Op\"");
        int id = loc_id(k, l->tok[2]);
        LocDef d = loc_decode(cache_group_file(&c->loc_files, id));
        add_trigger(k, OSRS_QT_OPLOC, op_index(d.ops, l->tok[3], "loc", l->tok[2]), id, OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "opheld")) {
        if (args != 2) fail("opheld wants <obj> \"Op\"");
        int id = obj_id(k, l->tok[2]);
        ItemDef d = item_decode(cache_group_file(&c->obj_files, id));
        const char* iops[5] = {d.iops[0], d.iops[1], d.iops[2], d.iops[3], d.iops[4] ? d.iops[4] : "Drop"};
        add_trigger(k, OSRS_QT_OPHELD, op_index(iops, l->tok[3], "obj", l->tok[2]), id, OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "opobj")) {
        if (args != 2) fail("opobj wants <obj> \"Op\"");
        int id = obj_id(k, l->tok[2]);
        ItemDef d = item_decode(cache_group_file(&c->obj_files, id));
        const char* ops[5] = {d.ops[0], d.ops[1], d.ops[2] ? d.ops[2] : "Take", d.ops[3], d.ops[4]};
        add_trigger(k, OSRS_QT_OPOBJ, op_index(ops, l->tok[3], "obj", l->tok[2]), id, OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "useobj")) {
        if (args != 2) fail("useobj wants <held obj> <ground obj>");
        add_trigger(k, OSRS_QT_USE_ON_OBJ, 0, obj_id(k, l->tok[3]), obj_id(k, l->tok[2]), label);
    } else if (!strcmp(kind, "usenpc")) {
        if (args != 2) fail("usenpc wants <obj> <npc>");
        add_trigger(k, OSRS_QT_USE_ON_NPC, 0, npc_id(k, l->tok[3]), obj_id(k, l->tok[2]), label);
    } else if (!strcmp(kind, "useloc")) {
        if (args != 2) fail("useloc wants <obj> <loc>");
        int loc = loc_id(k, l->tok[3]), n = 0;
        if (strncmp(l->tok[2], "category_", 9)) {
            add_trigger(k, OSRS_QT_USE_ON_LOC, 0, loc, obj_id(k, l->tok[2]), label);
            return;
        }
        for (int i = 0; i < c->obj_files.file_count; i++)
            if (item_decode(&c->obj_files.files[i]).category == parse_int(l->tok[2] + 9))
                add_trigger(k, OSRS_QT_USE_ON_LOC, 0, loc, c->obj_files.file_ids[i], label), n++;
        if (!n) fail("no obj in %s", l->tok[2]);
    } else if (!strcmp(kind, "useheld")) {
        if (args != 2) fail("useheld wants <obj> <obj>");
        int a = obj_id(k, l->tok[2]), b = obj_id(k, l->tok[3]);
        add_trigger(k, OSRS_QT_USE_ON_HELD, 0, a < b ? b : a, a < b ? a : b, label);
    } else if (!strcmp(kind, "kill")) {
        if (args != 1) fail("kill wants <npc>");
        add_trigger(k, OSRS_QT_KILL, 0, npc_id(k, l->tok[2]), OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "hitnpc") || !strcmp(kind, "dienpc") || !strcmp(kind, "dieagent")) {
        if (args != 1) fail("%s wants <npc>", kind);
        add_trigger(k, kind[0] == 'h' ? OSRS_QT_HIT_NPC : kind[3] == 'n' ? OSRS_QT_DEATH_NPC : OSRS_QT_DEATH_AGENT, 0, npc_id(k, l->tok[2]), OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "died")) {
        if (args != 0) fail("died takes nothing");
        add_trigger(k, OSRS_QT_AGENT_DIED, 0, 0, OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "obtain")) {
        if (args != 1) fail("obtain wants <obj>");
        add_trigger(k, OSRS_QT_OBTAIN, 0, obj_id(k, l->tok[2]), OSRS_QUEST_NONE, label);
    } else if (!strcmp(kind, "enter")) {
        if (args != 1) fail("enter wants <area>");
        int a = -1;
        for (int i = 0; i < k->area_count; i++)
            if (!strcmp(k->areas[i].name, l->tok[2])) a = i;
        if (a < 0) fail("no area named %s (declare it before the trigger)", l->tok[2]);
        add_trigger(k, OSRS_QT_AREA_ENTER, 0, a, OSRS_QUEST_NONE, label);
    } else {
        fail("unknown trigger kind %s", kind);
    }
}

static int compile_header(Compiler* k, Line* l, int* file_quest) {
    const char* w = l->tok[0];
    if (!strcmp(w, "quest")) {
        if (l->n != 2 || *file_quest >= 0) fail("quest wants one dbrow, once per file");
        *file_quest = quest_of_name(k, l->tok[1]);
        for (int i = 0; i < k->content_quest_count; i++)
            if (k->content_quests[i] == *file_quest) fail("quest %s has two source files", l->tok[1]);
        GROW(k->content_quests, k->content_quest_count, k->content_quest_cap);
        k->content_quests[k->content_quest_count++] = *file_quest;
        quest_var_ref(k, *file_quest);
    } else if (!strcmp(w, "on")) {
        compile_on(k, l);
    } else if (!strcmp(w, "var")) {
        if (l->n != 3) fail("var wants: var <name> <bits>");
        int width = parse_int(l->tok[2]);
        if (width < 1 || width > 32) fail("var width %d", width);
        if (name_find(&k->c->varp, l->tok[1]) >= 0 || name_find(&k->c->varbit, l->tok[1]) >= 0) fail("server var %s shadows a cache var", l->tok[1]);
        for (int i = 0; i < k->server_var_count; i++)
            if (!strcmp(k->server_vars[i].name, l->tok[1])) fail("server var %s declared twice", l->tok[1]);
        /* each file packs its own words: the completability search tracks whole words, so a shared word drags another quest's vars in */
        if (!k->server_words || k->server_word_bits + width > 32 || k->server_word_file != g_at.file) k->server_words++, k->server_word_bits = 0;
        k->server_word_file = g_at.file;
        GROW(k->server_vars, k->server_var_count, k->server_var_cap);
        k->server_vars[k->server_var_count++] = (ServerVar){strdup(l->tok[1]), width, k->server_words - 1, k->server_word_bits};
        k->server_word_bits += width;
    } else if (!strcmp(w, "reward")) {
        if (l->n != 3 || *file_quest < 0) fail("reward wants: reward <obj> <count>, in a quest file");
        GROW(k->rewards, k->reward_count, k->reward_cap);
        k->rewards[k->reward_count++] = (CReward){*file_quest, obj_id(k, l->tok[1]), parse_int(l->tok[2])};
    } else if (!strcmp(w, "unlock")) {
        if (l->n < 3) fail("unlock wants a name");
        for (int i = 0; i < k->unlock_count; i++)
            if (!strcmp(k->unlocks[i].name, l->tok[1])) fail("unlock %s declared twice", l->tok[1]);
        CUnlock u = {strdup(l->tok[1]), 0, 0};
        if (l->n == 3) {
            int q = quest_of_name(k, l->tok[2]);
            u.var_ref = quest_var_ref(k, q), u.min = (uint32_t)k->c->quests[q].endstate;
        } else if (l->n == 6 && !strcmp(l->tok[2], "var") && !strcmp(l->tok[4], ">=")) {
            u.var_ref = var_ref(k, l->tok[3], *file_quest), u.min = (uint32_t)parse_int(l->tok[5]);
        } else {
            fail("unlock wants: unlock <name> <quest dbrow> | unlock <name> var <var> >= <n>");
        }
        GROW(k->unlocks, k->unlock_count, k->unlock_cap);
        k->unlocks[k->unlock_count++] = u;
    } else if (!strcmp(w, "engine")) {
        if (l->n < 2 || *file_quest < 0) fail("engine wants: engine <var>..., in a quest file");
        for (int i = 1; i < l->n; i++) {
            GROW(k->engine_refs, k->engine_ref_count, k->engine_ref_cap);
            k->engine_refs[k->engine_ref_count++] = var_ref(k, l->tok[i], *file_quest);
        }
    } else if (!strcmp(w, "export")) {
        if (l->n != 3) fail("export wants: export <name> <var>");
        for (int i = 0; i < k->export_count; i++)
            if (!strcmp(k->exports[i].name, l->tok[1])) fail("export %s declared twice", l->tok[1]);
        GROW(k->exports, k->export_count, k->export_cap);
        k->exports[k->export_count++] = (CUnlock){strdup(l->tok[1]), var_ref(k, l->tok[2], *file_quest), 0};
    } else if (!strcmp(w, "wear")) {
        if (l->n < 3) fail("wear wants: wear <unlock> <obj>...");
        int u = -1;
        for (int i = 0; i < k->unlock_count; i++)
            if (!strcmp(k->unlocks[i].name, l->tok[1])) u = i;
        if (u < 0) fail("wear names unlock %s before it is declared", l->tok[1]);
        for (int i = 2; i < l->n; i++) {
            GROW(k->wears, k->wear_count, k->wear_cap);
            k->wears[k->wear_count][0] = obj_id(k, l->tok[i]);
            k->wears[k->wear_count++][1] = u;
        }
    } else if (!strcmp(w, "wornvar")) {
        if (l->n < 4) fail("wornvar wants: wornvar <var> <value> <obj>...");
        int ref = var_ref(k, l->tok[1], *file_quest), value = parse_int(l->tok[2]);
        if (value <= 0 || (k->var_refs[ref].hi - k->var_refs[ref].lo < 31 && value >= 1 << (k->var_refs[ref].hi - k->var_refs[ref].lo + 1)))
            fail("wornvar value %d does not fit %s", value, l->tok[1]);
        for (int i = 3; i < l->n; i++) {
            int obj = obj_id(k, l->tok[i]);
            if (item_decode(cache_group_file(&k->c->obj_files, obj)).wearpos1 < 0) fail("wornvar obj %s is not wearable", l->tok[i]);
            GROW(k->worn_vars, k->worn_var_count, k->worn_var_cap);
            k->worn_vars[k->worn_var_count++] = (OsrsQuestWornVar){(uint16_t)ref, (uint16_t)obj, (uint32_t)value};
        }
    } else if (!strcmp(w, "init")) {
        if (l->n != 3) fail("init wants: init <var> <value>");
        int ref = var_ref(k, l->tok[1], *file_quest), value = parse_int(l->tok[2]);
        GROW(k->inits, k->init_count, k->init_cap);
        k->inits[k->init_count++] = (OsrsQuestInit){(uint16_t)ref, (uint32_t)value};
    } else if (!strcmp(w, "harm")) {
        if (l->n != 3) fail("harm wants: harm <npc> <obj>");
        GROW(k->harms, k->harm_count, k->harm_cap);
        k->harms[k->harm_count][0] = npc_id(k, l->tok[1]);
        k->harms[k->harm_count++][1] = obj_id(k, l->tok[2]);
    } else if (!strcmp(w, "stage")) {
        if (l->n != 2 || *file_quest < 0) fail("stage wants one progress value, after quest");
        if (!k->quest_stage) k->quest_stage = calloc((size_t)k->c->quest_count, sizeof(int));
        k->quest_stage[*file_quest] = parse_int(l->tok[1]);
    } else if (!strcmp(w, "world")) {
        for (int i = 1; i < l->n; i++) {
            GROW(k->world_objs, k->world_obj_count, k->world_obj_cap);
            k->world_objs[k->world_obj_count++] = obj_id(k, l->tok[i]) | (*file_quest + 1) << 16;
        }
    } else if (!strcmp(w, "cycle")) {
        if (l->n < 4) fail("cycle wants: cycle <ticks> <npc> <npc>...");
        int ticks = parse_int(l->tok[1]);
        if (ticks <= 0 || ticks > 0xFFFF) fail("cycle ticks %d", ticks);
        for (int i = 2; i < l->n; i++) {
            int npc = npc_id(k, l->tok[i]), next = npc_id(k, l->tok[i + 1 < l->n ? i + 1 : 2]);
            for (int j = 0; j < k->cycle_count; j++)
                if (k->cycles[j].npc == npc) fail("npc %s is in two cycles", l->tok[i]);
            GROW(k->cycles, k->cycle_count, k->cycle_cap);
            k->cycles[k->cycle_count++] = (OsrsQuestCycle){(uint16_t)npc, (uint16_t)next, (uint16_t)ticks};
        }
    } else if (!strcmp(w, "objset")) {
        if (l->n < 3) fail("objset wants: objset <name> <obj>...");
        CObjset* o = NULL;
        for (int i = 0; i < k->objset_count; i++)
            if (!strcmp(k->objsets[i].name, l->tok[1])) o = &k->objsets[i];
        if (!o) {
            GROW(k->objsets, k->objset_count, k->objset_cap);
            o = &k->objsets[k->objset_count++];
            *o = (CObjset){strdup(l->tok[1]), NULL, 0, 0};
        }
        for (int i = 2; i < l->n; i++) {
            GROW(o->members, o->size, o->cap);
            o->members[o->size++] = obj_id(k, l->tok[i]);
        }
    } else if (!strcmp(w, "area")) {
        if (l->n != 7) fail("area wants: area <name> <x0> <y0> <x1> <y1> <plane>");
        for (int i = 0; i < k->area_count; i++)
            if (!strcmp(k->areas[i].name, l->tok[1])) fail("area %s declared twice", l->tok[1]);
        CArea a = {strdup(l->tok[1]), parse_int(l->tok[2]), parse_int(l->tok[3]), parse_int(l->tok[4]), parse_int(l->tok[5]), parse_int(l->tok[6])};
        pack_tile(a.x0, a.y0, a.plane), pack_tile(a.x1, a.y1, a.plane);
        if (a.x0 > a.x1 || a.y0 > a.y1) fail("area %s is inverted", a.name);
        GROW(k->areas, k->area_count, k->area_cap);
        k->areas[k->area_count++] = a;
    } else {
        return 0;
    }
    return 1;
}

static void compile_file(Compiler* k, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) die("cannot open %s: %s", path, strerror(errno));
    g_at = (Where){path, 0};
    char* buf = NULL;
    size_t cap = 0;
    ssize_t n;
    int file_quest = -1;
    Block bk = {k, -1, {SLOT_NONE, 0}, -1};
    while ((n = getline(&buf, &cap, f)) >= 0) {
        g_at.line++;
        if (n >= 4095) fail("line too long");
        if (memchr(buf, 0, n)) fail("NUL in quest source");
        k->c->source_hash = fnv1a(k->c->source_hash, buf, (size_t)n);
        Line l = tokenize(buf);
        if (!l.n) continue;
        const char* w = l.tok[0];
        size_t wl = strlen(w);
        if (l.indent == 0 && !l.quoted[0] && l.n == 1 && wl > 1 && w[wl - 1] == ':') {
            close_menu(&bk);
            if (bk.pending.kind != SLOT_NONE) fail("block before label %s does not end (end, goto or menu)", w);
            char name[256];
            snprintf(name, sizeof(name), "%.*s", (int)wl - 1, w);
            int lab = label_ref(k, name);
            if (k->labels[lab].defined) fail("label %s already defined at %s:%d", name, k->labels[lab].at.file, k->labels[lab].at.line);
            k->labels[lab].defined = 1, k->labels[lab].at = g_at;
            k->cur_label = k->labels[lab].name;
            bk.pending = (Slot){SLOT_LABEL, lab};
            bk.file_quest = file_quest;
            continue;
        }
        if (l.indent == 0 && !l.quoted[0]) {
            close_menu(&bk);
            if (bk.pending.kind != SLOT_NONE) fail("block does not end (end, goto or menu) before %s", w);
            if (compile_header(k, &l, &file_quest)) continue;
            fail("unknown header %s (statements are indented under a label)", w);
        }
        compile_statement(&bk, &l);
    }
    if (!feof(f)) die("cannot read %s: %s", path, strerror(errno));
    free(buf);
    close_file(f, path);
    close_menu(&bk);
    if (bk.pending.kind != SLOT_NONE) fail("last block does not end (end, goto or menu)");
}

/* ---------- link ---------- */

typedef struct {
    OsrsQuestNode* nodes;
    int node_count;
    int* node_text;
    const char** strings;
    int* node_quest;
    Where* node_at;
    OsrsQuestOption* options;
    OsrsQuestTrigger* triggers;
    int menu_count;
} Linked;

static Ref resolve(Compiler* k, Ref r, Where at) {
    for (int hops = 0;; hops++) {
        if (hops > 10000) {
            g_at = at;
            fail("goto cycle");
        }
        if (r == REF_UNSET) {
            g_at = at;
            fail("edge left unset");
        }
        if (r < 0) {
            Label* lab = &k->labels[-r - 1];
            if (!lab->defined) {
                g_at = lab->at;
                fail("label %s is never defined", lab->name);
            }
            lab->defined = 2;
            r = lab->node;
            continue;
        }
        if (k->nodes[r].kind != QN_GOTO) return r;
        r = k->nodes[r].alt;
    }
}

static int trigger_cmp(const void* a, const void* b) {
    const OsrsQuestTrigger *x = a, *y = b;
    if (x->kind != y->kind) return x->kind - y->kind;
    if (x->type != y->type) return x->type - y->type;
    if (x->obj != y->obj) return x->obj - y->obj;
    if (x->op != y->op) return x->op - y->op;
    return x->tile < y->tile ? -1 : x->tile > y->tile;
}

static int pausing(int kind) { return (kind >= OSRS_QN_PAGE_NPC && kind <= OSRS_QN_MENU) || kind == OSRS_QN_LOCK; }

static int has_alt(const OsrsQuestNode* x) { return x->kind == OSRS_QN_BRANCH || x->kind == OSRS_QN_LOCK || (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_QUEUE); }

/* Mark on enqueue: reach is both the work queue and the result, with at most one entry per node. */
static int reachable(const Linked* L, int entry, uint32_t* seen, uint32_t gen, int* reach) {
    int count = 1;
    seen[entry] = gen;
    reach[0] = entry;
    for (int i = 0; i < count; i++) {
        const OsrsQuestNode* x = &L->nodes[reach[i]];
        if (x->kind == OSRS_QN_END) continue;
        int edges = x->kind == OSRS_QN_MENU ? x->a : 1 + has_alt(x);
        for (int j = 0; j < edges; j++) {
            int to = x->kind == OSRS_QN_MENU ? L->options[x->b + j].target : j ? x->alt : x->next;
            if (seen[to] != gen) seen[to] = gen, reach[count++] = to;
        }
    }
    return count;
}

/** Fails on a loop of nodes that runs within one tick (a page, menu, lock or delay breaks it: a delay resumes the script ticks later). */
static void cycle_check(const Linked* L, int n, uint8_t* color) {
    color[n] = 1;
    const OsrsQuestNode* x = &L->nodes[n];
    int out[2] = {x->next, x->kind == OSRS_QN_BRANCH ? x->alt : 0};
    for (int i = 0; i < 2; i++) {
        int m = out[i];
        if (!m || pausing(L->nodes[m].kind) || (L->nodes[m].kind == OSRS_QN_EFFECT && L->nodes[m].a == OSRS_QE_DELAY)) continue;
        if (color[m] == 1) {
            g_at = L->node_at[m];
            fail("loop of non-pausing nodes (the dialogue would hang in one tick)");
        }
        if (!color[m]) cycle_check(L, m, color);
    }
    color[n] = 2;
}

static const char* node_title(const Linked* L, const CNode* x) { return x->text < 0 ? "" : L->strings[x->text]; }

/** Node ids from g_ids by key: label, kind, a page or menu's text (else the op), and the count of like keys earlier in the label.
    Ids no node or text takes stay holes (END nodes, empty strings). */
static Linked link_content(Compiler* k) {
    Linked L = {0};
    const IdTable* text = &g_ids[ID_TEXT];
    if (text->next > 0xFFFF || k->option_count > 0xFFFF) die("graph overflows u16 indices");
    L.strings = malloc(sizeof(*L.strings) * (size_t)(text->next + 1));
    if (!L.strings) die("allocating quest text table");
    for (int i = 0; i < text->next; i++) L.strings[i] = "";
    for (int i = 0; i < text->count; i++)
        if (text->e[i].used) L.strings[text->e[i].id] = text->e[i].key;
    int* map = malloc(sizeof(int) * (size_t)k->node_count);
    if (!map) die("allocating quest node map");
    char key[16384];
    for (int i = 0, first = 0; i < k->node_count; i++) {
        const CNode* x = &k->nodes[i];
        map[i] = -1;
        if (i && x->label != k->nodes[i - 1].label) first = i;
        if (x->kind == QN_GOTO) continue;
        const char* title = pausing(x->kind) ? node_title(&L, x) : NULL;
        int occ = 0;
        for (int j = first; j < i; j++) {
            const CNode* prev = &k->nodes[j];
            if (prev->kind == x->kind) occ += title ? !strcmp(node_title(&L, prev), title) : prev->a == x->a;
        }
        if (title) snprintf(key, sizeof(key), "%s|%d|%s#%d", x->label, x->kind, title, occ);
        else snprintf(key, sizeof(key), "%s|%d|%d#%d", x->label, x->kind, x->a, occ);
        map[i] = ids_get(ID_NODE, key);
    }
    L.node_count = g_ids[ID_NODE].next;
    if (L.node_count > 0xFFFF) die("graph overflows u16 indices");
    L.nodes = calloc((size_t)L.node_count, sizeof(OsrsQuestNode));
    L.node_text = malloc(sizeof(int) * (size_t)L.node_count);
    L.node_at = calloc((size_t)L.node_count, sizeof(Where));
    L.node_quest = malloc(sizeof(int) * (size_t)L.node_count);
    for (int n = 0; n < L.node_count; n++) L.node_text[n] = -1, L.node_quest[n] = -1;
    for (int i = 0; i < k->node_count; i++) {
        const CNode* x = &k->nodes[i];
        if (map[i] < 0) continue;
        OsrsQuestNode* o = &L.nodes[map[i]];
        o->kind = (uint8_t)x->kind, o->a = (uint8_t)x->a, o->b = (uint16_t)x->b, o->c = (int32_t)x->c;
        if (x->c != (int32_t)x->c) {
            g_at = x->at;
            fail("operand overflows i32");
        }
        L.node_text[map[i]] = x->text, L.node_at[map[i]] = x->at, L.node_quest[map[i]] = x->file_quest;
        if (x->kind == OSRS_QN_END || x->kind == OSRS_QN_MENU) continue;
        o->next = (uint16_t)map[resolve(k, x->next, x->at)];
        if (has_alt(o)) o->alt = (uint16_t)map[resolve(k, x->alt, x->at)];
    }
    L.options = malloc(sizeof(OsrsQuestOption) * (size_t)(k->option_count + 1));
    for (int i = 0; i < k->option_count; i++) {
        Where at = {"option", i};
        L.options[i] = (OsrsQuestOption){(uint16_t)map[resolve(k, k->options[i].target, at)], (uint16_t)k->options[i].text};
    }
    for (int n = 0; n < L.node_count; n++)
        if (L.nodes[n].kind == OSRS_QN_MENU) L.nodes[n].c = L.menu_count++;
    L.triggers = malloc(sizeof(OsrsQuestTrigger) * (size_t)(k->trigger_count + 1));
    for (int i = 0; i < k->trigger_count; i++) {
        const CTrigger* t = &k->triggers[i];
        L.triggers[i] = (OsrsQuestTrigger){(uint8_t)t->kind, (uint8_t)t->op, (uint16_t)t->type, (uint16_t)t->obj,
            (uint16_t)map[resolve(k, t->entry, t->at)], t->tile};
        if (t->type > 0xFFFF) {
            g_at = t->at;
            fail("trigger type %d does not fit u16", t->type);
        }
    }
    for (int i = 0; i < k->label_count; i++)
        if (k->labels[i].defined == 1) {
            g_at = k->labels[i].at;
            fail("label %s is never used", k->labels[i].name);
        }
    qsort(L.triggers, (size_t)k->trigger_count, sizeof(OsrsQuestTrigger), trigger_cmp);
    for (int i = 1; i < k->trigger_count; i++)
        if (!trigger_cmp(&L.triggers[i], &L.triggers[i - 1]))
            die("two sources register trigger kind %d type %d obj %d op %d tile %u: one handler per entity op", L.triggers[i].kind,
                L.triggers[i].type, L.triggers[i].obj, L.triggers[i].op, L.triggers[i].tile);

    uint32_t* seen = calloc((size_t)L.node_count, sizeof(*seen));
    int* reach = malloc(sizeof(*reach) * (size_t)L.node_count);
    if (!seen || !reach) die("allocating quest reachability");
    seen[0] = 1;
    for (int i = 0; i < k->trigger_count; i++)
        if (!seen[L.triggers[i].entry]) reachable(&L, L.triggers[i].entry, seen, 1, reach);
    int unreached = 0;
    for (int n = 0; n < L.node_count; n++)
        if (!seen[n] && L.node_at[n].file) fprintf(stderr, "gen_osrs_quests: %s:%d: unreachable from every trigger\n", L.node_at[n].file, L.node_at[n].line), unreached++;
    if (unreached) die("%d unreachable dialogue nodes", unreached);
    uint8_t* color = calloc((size_t)L.node_count, 1);
    for (int n = 1; n < L.node_count; n++)
        if (!color[n] && !pausing(L.nodes[n].kind)) cycle_check(&L, n, color);
    free(color), free(seen), free(reach), free(map);
    return L;
}

/* ---------- completability ----------
 * One search per quest. Abstract state: the words behind the var refs that quest's own source reads or writes, but for the vars an
 * `engine` line names (an engine module writes them), plus counts (saturating at 8) of the non-`world` objs it names. Objs outside that set are always obtainable, conditions on vars outside it and on untracked facts
 * (stats, qp, slots, position, combat, carried sets) take both branches, writes to them are dropped. Seed other quests done except
 * those that require this one, directly or transitively: they cannot already have replaced its dialogue.
 * Every trigger can fire from any state, except that an op on a held obj or a use of one needs the obj held; a queued label runs from the
 * state that queued it. A walk-away is legal at every pausing node, so each pausing node's state is reachable. A later stage can be a
 * dead end if an earlier item was missed. Prefer new inventory and flag combinations, without pruning any states. */

enum { ITEM_SAT = 8, MAX_STATES = 1 << 20 };

typedef struct {
    uint64_t key, run;
} RunVisit;

typedef struct {
    Compiler* k;
    const Linked* L;
    int words;
    int* word_of_ref;
    int* quest_of_ref;
    uint8_t* dependent;
    int items;
    int* item_obj;
    uint8_t* item_sat;
    int16_t* item_slot_of;
    struct RunFrame* run_stack;
    RunVisit* run_visited;
    uint64_t run;
    int state_size;
    uint8_t (*seen_values)[256];
    uint8_t (*seen_pairs)[256 * 256 / 8];
    uint8_t* arena;
    int count, cap;
    uint32_t* table;
    int table_cap;
    uint64_t* heap;
    int heap_n;
} Search;

static int is_world(const Search* s, int obj) { return s->item_slot_of[obj] < 0; }

static int tracked(const Search* s, int ref) { return s->word_of_ref[ref] >= 0; }

static uint32_t var_get(const Search* s, const uint8_t* st, int ref) {
    const VarRef* r = &s->k->var_refs[ref];
    uint32_t w = ((const uint32_t*)st)[s->word_of_ref[ref]];
    int width = r->hi - r->lo + 1;
    return width == 32 ? w : w >> r->lo & ((1u << width) - 1);
}

static void var_put(const Search* s, uint8_t* st, int ref, int64_t v, Where at) {
    const VarRef* r = &s->k->var_refs[ref];
    int width = r->hi - r->lo + 1;
    if (v < 0 || (width < 32 && v >= (int64_t)1 << width)) {
        g_at = at;
        fail("value %lld does not fit the %d-bit var", (long long)v, width);
    }
    if (!tracked(s, ref)) return;
    uint32_t* w = &((uint32_t*)st)[s->word_of_ref[ref]];
    uint32_t mask = width == 32 ? 0xFFFFFFFFu : ((1u << width) - 1) << r->lo;
    *w = (*w & ~mask) | ((uint32_t)v << r->lo & mask);
}

static uint8_t* item_count(const Search* s, uint8_t* st, int obj) { return st + 4 * s->words + s->item_slot_of[obj]; }

static void heap_push(Search* s, uint64_t key) {
    int i = s->heap_n++;
    s->heap[i] = key;
    while (i && s->heap[(i - 1) / 2] < s->heap[i]) {
        uint64_t t = s->heap[i];
        s->heap[i] = s->heap[(i - 1) / 2], s->heap[(i - 1) / 2] = t;
        i = (i - 1) / 2;
    }
}

static uint64_t heap_pop(Search* s) {
    uint64_t top = s->heap[0];
    s->heap[0] = s->heap[--s->heap_n];
    for (int i = 0;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < s->heap_n && s->heap[l] > s->heap[m]) m = l;
        if (r < s->heap_n && s->heap[r] > s->heap[m]) m = r;
        if (m == i) break;
        uint64_t t = s->heap[i];
        s->heap[i] = s->heap[m], s->heap[m] = t;
        i = m;
    }
    return top;
}

static int u32_cmp(const void* a, const void* b) { uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b; return x < y ? -1 : x > y; }

/** Before a search over its state budget dies: every tracked var and obj with its count of distinct values over the states seen. */
static void search_diagnose(const Search* s) {
    const Compiler* k = s->k;
    uint32_t* v = malloc(sizeof(uint32_t) * (size_t)s->count);
    for (int i = 0; i < k->var_ref_count; i++) {
        const VarRef* r = &k->var_refs[i];
        int dup = !tracked(s, i);
        for (int j = 0; j < i && !dup; j++) dup = tracked(s, j) && !memcmp(&k->var_refs[j], r, sizeof(VarRef));
        if (dup) continue;
        for (int n = 0; n < s->count; n++) v[n] = var_get(s, s->arena + (size_t)n * (size_t)s->state_size, i);
        qsort(v, (size_t)s->count, sizeof(uint32_t), u32_cmp);
        int distinct = s->count > 0;
        for (int n = 1; n < s->count; n++) distinct += v[n] != v[n - 1];
        const char* name = "server";
        for (int j = 0; r->sym.kind == VAR_SERVER && j < k->server_var_count; j++)
            if (k->server_vars[j].word == r->sym.id && k->server_vars[j].lo == r->lo) name = k->server_vars[j].name;
        if (r->sym.kind != VAR_SERVER) name = gameval_name(r->sym.kind == VAR_VARP ? &k->c->gv_varp : &k->c->gv_varbit, r->sym.id);
        if (distinct > 1) fprintf(stderr, "  var %s bits %d..%d: %d values\n", name, r->lo, r->hi, distinct);
    }
    for (int o = 0; o < s->items; o++) {
        int seen[256] = {0}, distinct = 0;
        for (int n = 0; n < s->count; n++) distinct += !seen[s->arena[(size_t)n * (size_t)s->state_size + 4 * (size_t)s->words + (size_t)o]]++;
        if (distinct > 1) fprintf(stderr, "  obj %s: %d counts\n", gameval_name(&k->c->gv_obj, s->item_obj[o]), distinct);
    }
    free(v);
}

static void state_insert(Search* s, const uint8_t* st, uint32_t progress) {
    uint64_t h = fnv1a(0xcbf29ce484222325ULL, st, (size_t)s->state_size);
    uint32_t i = (uint32_t)h & (uint32_t)(s->table_cap - 1);
    for (;; i = (i + 1) & (uint32_t)(s->table_cap - 1)) {
        uint32_t e = s->table[i];
        if (!e) break;
        if (!memcmp(s->arena + (size_t)(e - 1) * (size_t)s->state_size, st, (size_t)s->state_size)) return;
    }
    if (s->count == MAX_STATES) {
        search_diagnose(s);
        die("completability search passed %d states: bound a counter in the quest sources", MAX_STATES);
    }
    if (s->count == s->cap) {
        s->cap = s->cap ? s->cap * 2 : 1024;
        s->arena = realloc(s->arena, (size_t)s->cap * (size_t)s->state_size);
        if (!s->arena) die("allocating quest proof states");
    }
    memcpy(s->arena + (size_t)s->count * (size_t)s->state_size, st, (size_t)s->state_size);
    s->table[i] = (uint32_t)++s->count;
    uint32_t bits = 0;
    for (int w = 0; w < s->words; w++) bits += (uint32_t)__builtin_popcount(((const uint32_t*)st)[w]);
    for (int j = 4 * s->words; j < s->state_size; j++) bits += st[j] != 0;
    /* Try a new byte value first, then a new pair (e.g. the right item at the right stage).
       Only the full-state table above decides whether to discard a state. */
    unsigned single = 0, pair = 0;
    size_t row = 0;
    for (int j = 0; j < s->state_size; j++) {
        single |= !s->seen_values[j][st[j]];
        s->seen_values[j][st[j]] = 1;
        for (int k = 0; k < j; k++) {
            unsigned key = st[k] * 256u + st[j];
            uint8_t* b = &s->seen_pairs[row++][key >> 3];
            unsigned mask = 1u << (key & 7);
            pair |= !(*b & mask);
            *b |= mask;
        }
    }
    uint64_t rank = (uint64_t)(single ? 2 : pair) << 62 | (uint64_t)(progress > UINT16_MAX ? UINT16_MAX : progress) << 46;
    heap_push(s, rank | (uint64_t)(bits > 0x3FFF ? 0x3FFF : bits) << 32 | (uint32_t)(s->count - 1));
}

/* 1 true, 0 false, -1 untracked: the search takes both branches. A held obj is worn or not at the agent's choice. */
static int cond_holds(const Search* s, const uint8_t* st, const OsrsQuestNode* x) {
    switch (x->a) {
    case OSRS_QC_HAS:
    case OSRS_QC_OWNS: return is_world(s, x->b) || item_count(s, (uint8_t*)st, x->b)[0] >= x->c;
    case OSRS_QC_WORN: return is_world(s, x->b) || item_count(s, (uint8_t*)st, x->b)[0] ? -1 : 0;
    case OSRS_QC_VAR_EQ:
    case OSRS_QC_VAR_GE: {
        uint32_t value, want = (uint32_t)x->c;
        if (tracked(s, x->b)) value = var_get(s, st, x->b);
        else {
            int q = s->quest_of_ref[x->b];
            if (q < 0) return -1;
            const QuestRow* row = &s->k->c->quests[q];
            if (s->dependent[q]) value = (uint32_t)row->unstarted;
            else {
                /* Completion is known, but post-quest dialogue can advance beyond endstate. */
                value = (uint32_t)row->endstate;
                if (want > value || (want == value && x->a == OSRS_QC_VAR_EQ)) return -1;
            }
        }
        return x->a == OSRS_QC_VAR_EQ ? value == want : value >= want;
    }
    case OSRS_QC_VAR_EQ_VAR: return tracked(s, x->b) && tracked(s, x->c) ? var_get(s, st, x->b) == var_get(s, st, x->c) : -1;
    case OSRS_QC_VAR_GE_VAR: return tracked(s, x->b) && tracked(s, x->c) ? var_get(s, st, x->b) >= var_get(s, st, x->c) : -1;
    default: return -1;
    }
}

static void apply_effect(Search* s, uint8_t* st, const OsrsQuestNode* x, Where at) {
    switch (x->a) {
    case OSRS_QE_SET_VAR: var_put(s, st, x->b, x->c, at); break;
    case OSRS_QE_ADD_VAR:
        if (tracked(s, x->b)) var_put(s, st, x->b, (int64_t)var_get(s, st, x->b) + x->c, at);
        else var_put(s, st, x->b, x->c < 0 ? -(int64_t)x->c : x->c, at);
        break;
    case OSRS_QE_DELIVER: {
        int ref = x->c & 0xFFFF, cap = x->c >> 16;
        if (!tracked(s, ref)) break;
        int64_t have = var_get(s, st, ref), want = cap - have;
        if (want <= 0) break;
        if (!is_world(s, x->b)) {
            uint8_t* n = item_count(s, st, x->b);
            if (*n < want) want = *n;
            *n = (uint8_t)(*n - want);
        }
        var_put(s, st, ref, have + want, at);
        break;
    }
    case OSRS_QE_PAY:
        if (!is_world(s, x->b)) {
            g_at = at;
            fail("pay takes a world obj (declare it world)");
        }
        break;
    case OSRS_QE_INV_DEL:
        if (x->b == OSRS_QUEST_NONE || is_world(s, x->b)) break;
        if (!x->c) {
            item_count(s, st, x->b)[0] = 0;
            break;
        }
        if (item_count(s, st, x->b)[0] < x->c) {
            g_at = at;
            fail("deletes an obj that some path reaches without holding it");
        }
        item_count(s, st, x->b)[0] -= (uint8_t)x->c;
        break;
    case OSRS_QE_INV_ADD:
    case OSRS_QE_DROP:
    case OSRS_QE_DROP_ALL:
    case OSRS_QE_DROP_AT:
    case OSRS_QE_INV_ADD_VAR:
        if (!is_world(s, x->b)) {
            uint8_t* n = item_count(s, st, x->b);
            int add = x->a == OSRS_QE_INV_ADD || x->a == OSRS_QE_DROP || x->a == OSRS_QE_DROP_ALL ? (int)x->c : 1;
            int sat = s->item_sat[s->item_slot_of[x->b]];
            *n = (uint8_t)(*n + add > sat ? sat : *n + add);
        }
        break;
    case OSRS_QE_WORN_DEL:
    case OSRS_QE_SWAP:
        if (!is_world(s, x->b)) {
            uint8_t* n = item_count(s, st, x->b);
            if (!*n) {
                g_at = at;
                fail("swaps or takes off an obj that some path reaches without holding it");
            }
            (*n)--;
        }
        if (x->a == OSRS_QE_WORN_DEL) break;
        if (!is_world(s, (int)x->c)) {
            uint8_t* n = item_count(s, st, (int)x->c);
            int sat = s->item_sat[s->item_slot_of[(int)x->c]];
            *n = (uint8_t)(*n + 1 > sat ? sat : *n + 1);
        }
        break;
    case OSRS_QE_COMPLETE: var_put(s, st, quest_var_ref(s->k, x->b), s->k->c->quests[x->b].endstate, at); break;
    case OSRS_QE_ROLL: var_put(s, st, x->b, 1, at); break;
    default: break;
    }
}

typedef struct RunFrame {
    int node;
    uint8_t* st;
} RunFrame;

enum { RUN_CAP = 1 << 14, RUN_TABLE = 2 * RUN_CAP };

static void push_frame(Search* s, int* sp, int node, const uint8_t* st) {
    if (*sp == RUN_CAP) die("trigger run stack overflow");
    uint8_t* copy = malloc((size_t)s->state_size);
    if (!copy) die("allocating quest trigger state");
    memcpy(copy, st, (size_t)s->state_size);
    s->run_stack[(*sp)++] = (RunFrame){node, copy};
}

/* The caller's start and the run frames are independent of the growing state arena.
   Insert in visit order, but finish validating every path even after reaching the goal. */
static int run_trigger(Search* s, const uint8_t* start, int entry, int progress_ref, uint32_t endstate) {
    int sp = 0, visited_n = 0, done = 0;
    RunVisit* visited = s->run_visited;
    uint64_t run = ++s->run;
    push_frame(s, &sp, entry, start);
    while (sp) {
        RunFrame f = s->run_stack[--sp];
        for (;;) {
            const OsrsQuestNode* x = &s->L->nodes[f.node];
            uint64_t key = fnv1a(fnv1a(0xcbf29ce484222325ULL, &f.node, sizeof(int)), f.st, (size_t)s->state_size);
            /* Same fingerprint and visit order; entries from earlier triggers are empty slots. */
            unsigned slot = (unsigned)key & (RUN_TABLE - 1);
            while (visited[slot].run == run && visited[slot].key != key) slot = (slot + 1) & (RUN_TABLE - 1);
            if (visited[slot].run == run) break;
            if (visited_n == RUN_CAP) die("one trigger run passed %d (node, state) pairs", RUN_CAP);
            visited[slot] = (RunVisit){key, run};
            visited_n++;
            if ((pausing(x->kind) || x->kind == OSRS_QN_END) && memcmp(f.st, start, (size_t)s->state_size)) {
                uint32_t p = var_get(s, f.st, progress_ref);
                done |= p >= endstate;
                state_insert(s, f.st, p);
            }
            if (x->kind == OSRS_QN_END) break;
            if (x->kind == OSRS_QN_MENU) {
                for (int j = 1; j < x->a; j++) push_frame(s, &sp, s->L->options[x->b + j].target, f.st);
                f.node = s->L->options[x->b].target;
                continue;
            }
            if (x->kind == OSRS_QN_BRANCH) {
                int holds = cond_holds(s, f.st, x);
                if (holds < 0) push_frame(s, &sp, x->next, f.st);
                f.node = holds ? x->alt : x->next;
                continue;
            }
            if (has_alt(x)) push_frame(s, &sp, x->alt, f.st);
            if (x->kind == OSRS_QN_EFFECT) apply_effect(s, f.st, x, s->L->node_at[f.node]);
            f.node = x->next;
        }
        free(f.st);
    }
    return done;
}

static int node_ref(const OsrsQuestNode* x) {
    if (x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_VAR_EQ || x->a == OSRS_QC_VAR_GE)) return x->b;
    if (x->kind == OSRS_QN_EFFECT && (x->a == OSRS_QE_SET_VAR || x->a == OSRS_QE_ADD_VAR)) return x->b;
    if (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_DELIVER) return x->c & 0xFFFF;
    return -1;
}

static int node_obj(const OsrsQuestNode* x) {
    if (x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_HAS || x->a == OSRS_QC_WORN || x->a == OSRS_QC_OWNS)) return x->b;
    if (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_INV_DEL && x->b == OSRS_QUEST_NONE) return -1;
    if (x->kind == OSRS_QN_EFFECT && (x->a == OSRS_QE_INV_ADD || x->a == OSRS_QE_INV_DEL || x->a == OSRS_QE_DELIVER || x->a == OSRS_QE_DROP ||
            x->a == OSRS_QE_DROP_ALL || x->a == OSRS_QE_DROP_AT || x->a == OSRS_QE_INV_ADD_VAR || x->a == OSRS_QE_WORN_DEL))
        return x->b;
    return -1;
}

/** Marks ref (and every ref sharing its sym with overlapping bits) in rel; whether that changed anything. */
static int slice_ref(const Compiler* k, int ref, uint8_t* rel) {
    /* 1: marked by overlap, 2: already scanned this ref's own bit range. */
    if (rel[ref] == 2) return 0;
    const VarRef* r = &k->var_refs[ref];
    int changed = 0;
    for (int i = 0; i < k->var_ref_count; i++) {
        const VarRef* v = &k->var_refs[i];
        if (!rel[i] && v->sym.kind == r->sym.kind && v->sym.id == r->sym.id && v->lo <= r->hi && r->lo <= v->hi) rel[i] = 1, changed = 1;
    }
    rel[ref] = 2;
    return changed;
}

/** The ref a node writes (-1 for none): a var effect, a deliver, a roll, or a completion's quest var. */
static int node_write_ref(const Compiler* k, const OsrsQuestNode* x) {
    if (x->kind != OSRS_QN_EFFECT) return -1;
    if (x->a == OSRS_QE_COMPLETE) return quest_var_ref((Compiler*)k, x->b);
    if (x->a == OSRS_QE_ROLL) return x->b;
    return node_ref(x);
}

static int trigger_held_obj(const OsrsQuestTrigger* tr) {
    if (tr->kind == OSRS_QT_OPHELD) return tr->type;
    if ((tr->kind >= OSRS_QT_USE_ON_NPC && tr->kind <= OSRS_QT_USE_ON_HELD) || tr->kind == OSRS_QT_USE_ON_OBJ) return tr->obj;
    return -1;
}

/** The goal slice: rel_ref and rel_obj start from the progress ref; a trigger reaching a node that writes a marked ref or a marked obj
    marks every ref and obj its reachable nodes touch, and the obj it is held or used with, until nothing changes. A ref or obj outside
    the slice can never change whether the progress ref reaches its endstate. */
static void goal_slice(const Compiler* k, const Linked* L, int progress_ref, uint8_t* rel_ref, uint8_t* rel_obj, uint32_t* seen, uint32_t* gen,
                       int* reach) {
    memset(rel_ref, 0, (size_t)k->var_ref_count + 1);
    memset(rel_obj, 0, 0x10000);
    slice_ref(k, progress_ref, rel_ref);
    for (int changed = 1; changed;) {
        changed = 0;
        for (int t = 0; t < k->trigger_count; t++) {
            const OsrsQuestTrigger* tr = &L->triggers[t];
            int m = reachable(L, tr->entry, seen, ++*gen, reach);
            int writes = 0;
            for (int i = 0; i < m && !writes; i++) {
                const OsrsQuestNode* x = &L->nodes[reach[i]];
                int ref = node_write_ref(k, x), obj = x->kind == OSRS_QN_EFFECT ? node_obj(x) : -1;
                writes = (ref >= 0 && rel_ref[ref]) || (obj >= 0 && rel_obj[obj]) ||
                         (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_SWAP && (rel_obj[x->b] || rel_obj[x->c]));
            }
            if (!writes) continue;
            int held = trigger_held_obj(tr);
            if (held >= 0 && !rel_obj[held]) rel_obj[held] = 1, changed = 1;
            if (tr->kind == OSRS_QT_USE_ON_HELD && !rel_obj[tr->type]) rel_obj[tr->type] = 1, changed = 1;
            for (int i = 0; i < m; i++) {
                const OsrsQuestNode* x = &L->nodes[reach[i]];
                int ref = x->kind == OSRS_QN_EFFECT ? node_write_ref(k, x) : node_ref(x), obj = node_obj(x);
                if (ref >= 0) changed |= slice_ref(k, ref, rel_ref);
                if (obj >= 0 && !rel_obj[obj]) rel_obj[obj] = 1, changed = 1;
                if (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_SWAP) {
                    if (!rel_obj[x->b]) rel_obj[x->b] = 1, changed = 1;
                    if (!rel_obj[x->c]) rel_obj[x->c] = 1, changed = 1;
                }
            }
        }
    }
}

/** Whether the node reads or writes this proof's state, including shared progress vars. */
static int node_tracked(const Search* s, const OsrsQuestNode* x) {
    if (x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_VAR_EQ_VAR || x->a == OSRS_QC_VAR_GE_VAR))
        return tracked(s, x->b) && tracked(s, x->c);
    int ref = x->kind == OSRS_QN_EFFECT ? node_write_ref(s->k, x) : node_ref(x);
    if (ref >= 0 && tracked(s, ref)) return 1;
    int obj = node_obj(x);
    if (obj >= 0 && s->item_slot_of[obj] >= 0) return 1;
    return x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_SWAP && (s->item_slot_of[x->b] >= 0 || s->item_slot_of[x->c] >= 0);
}

/* Still validate unrelated completion scripts once when their held-item requirements are met. */
enum { TRIGGER_UNUSED, TRIGGER_ONCE, TRIGGER_LIVE };

static int trigger_tracked(const Search* s, const int* reach, int count) {
    int mode = TRIGGER_UNUSED;
    for (int i = 0; i < count; i++) {
        const OsrsQuestNode* x = &s->L->nodes[reach[i]];
        if (node_tracked(s, x)) return TRIGGER_LIVE;
        if (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_COMPLETE) mode = TRIGGER_ONCE;
    }
    return mode;
}

static void check_completable(Compiler* k, const Linked* L) {
    Search s = {.k = k, .L = L};
    s.word_of_ref = malloc(sizeof(int) * (size_t)(k->var_ref_count + 1));
    s.quest_of_ref = malloc(((size_t)k->var_ref_count + 1) * sizeof(*s.quest_of_ref));
    s.dependent = malloc((size_t)k->c->quest_count + 1);
    if (!s.word_of_ref || !s.quest_of_ref || !s.dependent) die("allocating quest proof references");
    for (int i = 0; i < k->var_ref_count; i++) s.quest_of_ref[i] = -1;
    for (int q = 0; q < k->c->quest_count; q++) {
        VarRef r = var_of(k->c, k->c->quests[q].var);
        for (int i = 0; i < k->var_ref_count; i++) {
            const VarRef* v = &k->var_refs[i];
            if (v->sym.kind == r.sym.kind && v->sym.id == r.sym.id && v->lo == r.lo && v->hi == r.hi)
                s.quest_of_ref[i] = q;
        }
    }
    s.item_obj = malloc(sizeof(int) * (size_t)(L->node_count + 1));
    s.item_sat = malloc((size_t)(L->node_count + 1));
    s.item_slot_of = malloc(sizeof(int16_t) * 0x10000);
    s.table_cap = MAX_STATES * 2;
    s.table = calloc((size_t)s.table_cap, sizeof(uint32_t));
    s.heap = malloc(sizeof(uint64_t) * MAX_STATES);
    s.run_stack = malloc(sizeof(RunFrame) * RUN_CAP);
    s.run_visited = calloc(RUN_TABLE, sizeof(RunVisit));
    if (!s.run_stack || !s.run_visited) die("allocating trigger run storage");
    uint32_t* seen = calloc((size_t)L->node_count, sizeof(*seen));
    struct ProofTrigger { int index, mode; };
    struct ProofTrigger* live = malloc(sizeof(*live) * ((size_t)k->trigger_count + 1));
    if (!live) die("allocating quest trigger list");
    uint8_t* rel_ref = malloc((size_t)k->var_ref_count + 1);
    uint8_t* rel_obj = malloc(0x10000);
    int* reach = malloc(sizeof(*reach) * (size_t)L->node_count);
    if (!seen || !reach || !rel_ref || !rel_obj) die("allocating quest proof slice");
    uint32_t gen = 0;
    int bad = 0;
    for (int target = 0; target < k->content_quest_count; target++) {
        int tq = k->content_quests[target];
        int progress_ref = quest_var_ref(k, tq);
        memset(s.dependent, 0, (size_t)k->c->quest_count);
        s.dependent[tq] = 1;
        for (int changed = 1; changed;) {
            changed = 0;
            for (int q = 0; q < k->c->quest_count; q++) {
                if (s.dependent[q]) continue;
                const QuestRow* row = &k->c->quests[q];
                for (int i = 0; i < row->req_quest_count; i++)
                    if (s.dependent[k->c->quest_of_row[row->req_quest_row[i]]]) {
                        s.dependent[q] = 1;
                        changed = 1;
                        break;
                    }
            }
        }
        s.words = 0, s.items = 0;
        goal_slice(k, L, progress_ref, rel_ref, rel_obj, seen, &gen, reach);
        for (int i = 0; i < k->engine_ref_count; i++) rel_ref[k->engine_refs[i]] = 0;
        for (int i = 0; i < k->world_obj_count; i++)
            if ((k->world_objs[i] >> 16) - 1 < 0 || (k->world_objs[i] >> 16) - 1 == tq) rel_obj[k->world_objs[i] & 0xFFFF] = 0;
        for (int i = 0; i < k->var_ref_count; i++) s.word_of_ref[i] = -1;
        for (int i = 0; i < 0x10000; i++) s.item_slot_of[i] = -1;
        for (int n = -1; n < L->node_count; n++) {
            if (n >= 0 && L->node_quest[n] != tq) continue;
            int ref = n < 0 ? progress_ref : node_ref(&L->nodes[n]);
            if (ref >= 0 && rel_ref[ref] && !tracked(&s, ref)) {
                const VarRef* r = &k->var_refs[ref];
                int w = s.words++;
                for (int i = 0; i < k->var_ref_count; i++)
                    if (rel_ref[i] && k->var_refs[i].sym.kind == r->sym.kind && k->var_refs[i].sym.id == r->sym.id) s.word_of_ref[i] = w;
            }
            int obj = n < 0 ? -1 : node_obj(&L->nodes[n]);
            if (obj >= 0 && rel_obj[obj]) {
                if (s.item_slot_of[obj] < 0) s.item_slot_of[obj] = (int16_t)s.items, s.item_sat[s.items] = ITEM_SAT, s.item_obj[s.items++] = obj;
                const OsrsQuestNode* x = &L->nodes[n];
                int need = (x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_HAS || x->a == OSRS_QC_OWNS)) ||
                                   (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_INV_DEL)
                               ? x->c
                               : 0;
                if (need > s.item_sat[s.item_slot_of[obj]]) s.item_sat[s.item_slot_of[obj]] = (uint8_t)(need > 255 ? 255 : need);
            }
        }
        s.state_size = 4 * s.words + s.items;
        s.seen_values = calloc((size_t)s.state_size, sizeof(*s.seen_values));
        s.seen_pairs = calloc((size_t)s.state_size * (s.state_size - 1) / 2, sizeof(*s.seen_pairs));
        if (!s.seen_values || !s.seen_pairs) die("allocating quest proof priorities");
        int live_n = 0;
        for (int t = 0; t < k->trigger_count; t++) {
            int count = reachable(L, L->triggers[t].entry, seen, ++gen, reach);
            int mode = trigger_tracked(&s, reach, count);
            if (mode != TRIGGER_UNUSED) live[live_n++] = (struct ProofTrigger){t, mode};
        }
        s.count = 0, s.cap = 0, s.heap_n = 0;
        free(s.arena), s.arena = NULL;
        memset(s.table, 0, sizeof(uint32_t) * (size_t)s.table_cap);
        uint8_t* start = calloc(1, (size_t)s.state_size);
        if (!start) die("allocating quest proof initial state");
        for (int i = 0; i < k->var_ref_count; i++) {
            int q = s.quest_of_ref[i];
            if (q < 0 || i == progress_ref) continue;
            const QuestRow* row = &k->c->quests[q];
            var_put(&s, start, i, s.dependent[q] ? row->unstarted : row->endstate, (Where){"seed", q});
        }
        var_put(&s, start, progress_ref, k->c->quests[tq].unstarted, (Where){"seed", tq});
        int stage = k->quest_stage ? k->quest_stage[tq] : 0;
        uint32_t endstate = stage ? (uint32_t)stage : (uint32_t)k->c->quests[tq].endstate;
        state_insert(&s, start, var_get(&s, start, progress_ref));
        free(start);
        int done = 0, expanded = 0;
        uint8_t* cur = malloc((size_t)s.state_size);
        while (s.heap_n && !done) {
            uint32_t idx = (uint32_t)heap_pop(&s);
            memcpy(cur, s.arena + (size_t)idx * (size_t)s.state_size, (size_t)s.state_size);
            expanded++;
            int keep = 0;
            for (int j = 0; j < live_n && !done; j++) {
                const OsrsQuestTrigger* tr = &L->triggers[live[j].index];
                live[keep++] = live[j];
                int held = trigger_held_obj(tr);
                if (held >= 0 && !is_world(&s, held) && !item_count(&s, cur, held)[0]) continue;
                if (tr->kind == OSRS_QT_USE_ON_HELD && !is_world(&s, tr->type) && !item_count(&s, cur, tr->type)[0]) continue;
                done = run_trigger(&s, cur, tr->entry, progress_ref, endstate);
                if (live[j].mode == TRIGGER_ONCE) keep--;
            }
            live_n = keep;
        }
        free(cur);
        free(s.seen_values);
        free(s.seen_pairs);
        if (!done) {
            int best = 0;
            for (int n = 1; n < s.count; n++)
                if (var_get(&s, s.arena + (size_t)n * (size_t)s.state_size, progress_ref) > var_get(&s, s.arena + (size_t)best * (size_t)s.state_size, progress_ref)) best = n;
            const uint8_t* b = s.arena + (size_t)best * (size_t)s.state_size;
            fprintf(stderr, "  furthest state: progress %u\n", var_get(&s, b, progress_ref));
            for (int i = 0; i < k->var_ref_count; i++)
                for (int j = 0; tracked(&s, i) && k->var_refs[i].sym.kind == VAR_SERVER && j < k->server_var_count; j++)
                    if (k->server_vars[j].word == k->var_refs[i].sym.id && k->server_vars[j].lo == k->var_refs[i].lo && var_get(&s, b, i))
                        fprintf(stderr, "    var %s = %u\n", k->server_vars[j].name, var_get(&s, b, i));
            for (int o = 0; o < s.items; o++)
                if (b[4 * s.words + o]) fprintf(stderr, "    obj %s x%u\n", gameval_name(&k->c->gv_obj, s.item_obj[o]), b[4 * s.words + o]);
        }
        printf("completable %-28s %s%s (%d states seen, %d expanded, %d words, %d objs tracked)\n", k->c->quests[tq].name, done ? "yes" : "NO",
            stage ? " to its stage" : "", s.count, expanded, s.words, s.items);
        bad += !done;
        if (stage) fprintf(stderr, "STAGED: %s is checked only to progress %d, not its endstate %d (unfinished quest content)\n", k->c->quests[tq].name, stage,
                           k->c->quests[tq].endstate);
    }
    if (bad) die("%d quests never reach their endstate", bad);
    free(s.dependent), free(s.quest_of_ref);
    free(s.run_stack), free(s.run_visited), free(seen), free(live), free(rel_ref), free(rel_obj), free(reach);
    free(s.table), free(s.arena), free(s.item_obj), free(s.item_sat), free(s.item_slot_of), free(s.word_of_ref), free(s.heap);
}

/* ---------- obj sets ----------
 * glarial: what Glarial's tombstone refuses (wiki Glarial's Tomb, Restricted items), as openrune-server db69cb0c1e89
 * WaterfallSupport.kt isUnpeaceful + pack/GlarialRestrictionsTable.kt: an allowed name part clears the obj; else forbidden when worn in the
 * weapon (3) or ammo (13) slot, worn in head 0, cape 1, body 4, shield 5, legs 7, hands 9 or feet 10 with any bonus param 0-10 or 12
 * nonzero, in the rune category (the category of obj airrune), named with " rune" but not "pouch", or matching the name lists. A cert
 * takes the verdict of the obj it notes. Where openrune and the wiki disagree the wiki wins: every " nails" obj refused, ice gloves and the
 * (empty) rune pouch allowed. */

static const char* const GLARIAL_NAMES[] = {"logs", "knife", "fletching knife", "needle", "thread", "ball of wool", "leather", "hard leather",
    "snakeskin", "nails", "feather", "bow string", "arrow shaft", "headless arrow", "looting bag", "magic secateurs", "mythical cape",
    "fancy boots", "fighting boots", "fancier boots", "spotted cape", "spottier cape"};
static const char* const GLARIAL_PARTS[] = {" logs", "arrowtips", "clue scroll", "(u)", "dragon leather", "cannon base", "cannon stand",
    "cannon barrels", "cannon furnace", "dwarf cannon set", "rune pack", "feather pack", "initiate harness", "proselyte harness",
    "ardougne cloak", " cape(t)", " camo top", " camo legs", " nails"};
static const char* const GLARIAL_ALLOWED[] = {"tome of ", "imcando hammer (off-hand)", "chronicle", "goblin paint cannon", "ice gloves", "rune pouch"};

static int glarial_forbidden(const ItemDef* d, int rune_category) {
    char lower[256];
    if (!strcmp(d->name, "null")) return 0;
    size_t n = strlen(d->name);
    if (n >= sizeof(lower)) die("obj name %s too long", d->name);
    for (size_t i = 0; i <= n; i++) lower[i] = (char)tolower((unsigned char)d->name[i]);
    for (size_t i = 0; i < sizeof(GLARIAL_ALLOWED) / sizeof(*GLARIAL_ALLOWED); i++)
        if (strstr(lower, GLARIAL_ALLOWED[i])) return 0;
    if (d->wearpos1 == 3 || d->wearpos1 == 13) return 1;
    int armour = d->wearpos1 == 0 || d->wearpos1 == 1 || d->wearpos1 == 4 || d->wearpos1 == 5 || d->wearpos1 == 7 || d->wearpos1 == 9 ||
        d->wearpos1 == 10;
    for (int p = 0; armour && p <= 12; p++)
        if (p != 11 && item_param(d, p, 0)) return 1;
    if (d->category == rune_category) return 1;
    if (strstr(lower, " rune") && !strstr(lower, "pouch")) return 1;
    for (size_t i = 0; i < sizeof(GLARIAL_NAMES) / sizeof(*GLARIAL_NAMES); i++)
        if (!strcmp(lower, GLARIAL_NAMES[i])) return 1;
    for (size_t i = 0; i < sizeof(GLARIAL_PARTS) / sizeof(*GLARIAL_PARTS); i++)
        if (strstr(lower, GLARIAL_PARTS[i])) return 1;
    return 0;
}

static uint64_t* build_glarial_set(Cache* c, int* words) {
    int limit = 0;
    for (int i = 0; i < c->obj_files.file_count; i++)
        if (c->obj_files.file_ids[i] >= limit) limit = c->obj_files.file_ids[i] + 1;
    *words = (limit + 63) / 64;
    uint64_t* set = calloc((size_t)*words, sizeof(uint64_t));
    ItemDef* defs = calloc((size_t)limit, sizeof(ItemDef));
    uint8_t* present = calloc((size_t)limit, 1);
    for (int i = 0; i < c->obj_files.file_count; i++) defs[c->obj_files.file_ids[i]] = item_decode(&c->obj_files.files[i]), present[c->obj_files.file_ids[i]] = 1;
    int airrune = name_find(&c->obj, "airrune");
    if (airrune < 0 || defs[airrune].category < 0) die("obj airrune has no category to define the rune category");
    int count = 0;
    for (int id = 0; id < limit; id++) {
        if (!present[id]) continue;
        const ItemDef* d = &defs[id];
        if (d->note_template >= 0) {
            if (d->note < 0 || d->note >= limit || !present[d->note]) die("cert obj %d notes absent obj %d", id, d->note);
            d = &defs[d->note];
        }
        if (glarial_forbidden(d, defs[airrune].category)) set[id >> 6] |= 1ull << (id & 63), count++;
    }
    printf("obj set glarial: %d of %d objs forbidden\n", count, limit);
    free(defs), free(present);
    return set;
}

/* ---------- per-agent views ----------
 * Every multinpc and multiloc whose base or any view is a trigger type (triggers name the view, world spawns and placements name the base),
 * or whose var content writes (a set or add, a content quest's progress), so the agent sees the view its content reaches.
 * Var: the varbit, else the varp, of npc opcode 106/118 and loc opcode 77/92. Views as in the client getImpostor: the read ids, then the
 * default (the 118/92 fallback, else none). */

static void add_multi(Compiler* k, int kind, int base, int varbit, int varp, const uint8_t* ids, int n, int fallback) {
    if (base > 0xFFFF) die("multi base %d does not fit u16", base);
    if (varbit == 0xFFFF && varp == 0xFFFF) die("multi base %d has no var", base);
    VarRef r = var_of(k->c, varbit != 0xFFFF ? (VarSym){VAR_VARBIT, varbit} : (VarSym){VAR_VARP, varp});
    if (r.sym.id < 0) die("multi base %d reads an absent varbit %d", base, varbit);
    GROW(k->multis, k->multi_count, k->multi_cap);
    k->multis[k->multi_count++] = (OsrsQuestMulti){(uint8_t)kind, 0, (uint16_t)base, (uint16_t)var_ref_add(k, r.sym, r.lo, r.hi),
        (uint16_t)(n + 1), (uint32_t)k->multi_type_count};
    for (int i = 0; i <= n; i++) {
        GROW(k->multi_types, k->multi_type_count, k->multi_type_cap);
        k->multi_types[k->multi_type_count++] = i < n ? ids[2 * i] << 8 | ids[2 * i + 1] : fallback;
    }
}

/* Whether var r shares a bit with one of the n written refs w. */
static int var_written(const VarRef* w, int n, VarRef r) {
    for (int i = 0; i < n; i++)
        if (w[i].sym.kind == r.sym.kind && w[i].sym.id == r.sym.id && w[i].lo <= r.hi && r.lo <= w[i].hi) return 1;
    return 0;
}

static void collect_multis(Compiler* k, const Linked* L) {
    Cache* c = k->c;
    uint8_t* npc = calloc(0x10000, 1);
    uint8_t* loc = calloc(0x10000, 1);
    VarRef* written = malloc(sizeof(VarRef) * (size_t)(L->node_count + k->content_quest_count));
    int nw = 0;
    for (int n = 0; n < L->node_count; n++)
        if (L->nodes[n].kind == OSRS_QN_EFFECT && (L->nodes[n].a == OSRS_QE_SET_VAR || L->nodes[n].a == OSRS_QE_ADD_VAR))
            written[nw++] = k->var_refs[L->nodes[n].b];
    for (int i = 0; i < k->content_quest_count; i++) written[nw++] = var_of(c, c->quests[k->content_quests[i]].var);
    for (int i = 0; i < k->trigger_count; i++) {
        const OsrsQuestTrigger* t = &L->triggers[i];
        if (t->kind == OSRS_QT_OPNPC || t->kind == OSRS_QT_USE_ON_NPC || t->kind == OSRS_QT_KILL || t->kind == OSRS_QT_HIT_NPC || t->kind == OSRS_QT_DEATH_NPC ||
            t->kind == OSRS_QT_DEATH_AGENT)
            npc[t->type] = 1;
        if (t->kind == OSRS_QT_OPLOC || t->kind == OSRS_QT_USE_ON_LOC) loc[t->type] = 1;
    }
    for (int f = 0; f < c->npc_files.file_count; f++) {
        NpcDef d = npc_decode(&c->npc_files.files[f]);
        int id = c->npc_files.file_ids[f], hit = id < 0x10000 && npc[id];
        for (int i = 0; i < d.multi_count; i++) hit |= npc[d.multi_ids[2 * i] << 8 | d.multi_ids[2 * i + 1]];
        if (!d.multi_count) continue;
        const uint8_t* v = d.multi_ids - (d.multi_fallback ? 7 : 5);
        int vb = v[0] << 8 | v[1], vp = v[2] << 8 | v[3];
        hit |= var_written(written, nw, var_of(c, vb != 0xFFFF ? (VarSym){VAR_VARBIT, vb} : (VarSym){VAR_VARP, vp}));
        if (!hit) continue;
        add_multi(k, OSRS_QUEST_MULTI_NPC, id, v[0] << 8 | v[1], v[2] << 8 | v[3], d.multi_ids, d.multi_count,
            d.multi_fallback ? d.multi_fallback[0] << 8 | d.multi_fallback[1] : 0xFFFF);
    }
    for (int f = 0; f < c->loc_files.file_count; f++) {
        LocDef d = loc_decode(&c->loc_files.files[f]);
        int id = c->loc_files.file_ids[f], hit = id < 0x10000 && loc[id];
        for (int i = 0; i < d.multi_count; i++) hit |= loc[d.multi_ids[2 * i] << 8 | d.multi_ids[2 * i + 1]];
        if (!d.multi_count) continue;
        hit |= var_written(written, nw, var_of(c, d.multi_varbit >= 0 ? (VarSym){VAR_VARBIT, d.multi_varbit} : (VarSym){VAR_VARP, d.multi_varp}));
        if (!hit) continue;
        add_multi(k, OSRS_QUEST_MULTI_LOC, id, d.multi_varbit < 0 ? 0xFFFF : d.multi_varbit, d.multi_varp < 0 ? 0xFFFF : d.multi_varp,
            d.multi_ids, d.multi_count, d.multi_fallback ? d.multi_fallback[0] << 8 | d.multi_fallback[1] : 0xFFFF);
    }
    for (int i = 1; i < k->multi_count; i++)
        if (k->multis[i].kind == k->multis[i - 1].kind && k->multis[i].base <= k->multis[i - 1].base) die("multis not sorted by base");
    free(npc), free(loc), free(written);
}

/* ---------- emit ---------- */

typedef struct {
    int count;
    int* cache_varp; /* -1 for server words */
} VarpSet;

static int varp_dense(const VarpSet* v, VarSym sym) {
    if (sym.kind == VAR_SERVER) die("server word %d has no cache varp", sym.id);
    for (int i = 0; i < v->count; i++)
        if (v->cache_varp[i] == sym.id) return i;
    die("varp %d not in the dense set", sym.id);
    return -1;
}

static int int_cmp(const void* a, const void* b) { return *(const int*)a - *(const int*)b; }

static void emit_string(FILE* f, const char* s) {
    fputc('"', f);
    for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
        if (*p == '"' || *p == '\\') fprintf(f, "\\%c", *p);
        else if (*p < 32 || *p > 126) fprintf(f, "\\%03o", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

static void ident(const char* name, char* out) {
    const char* s = strncmp(name, "quest_", 6) ? name : name + 6;
    size_t n = 0;
    for (; *s; s++) out[n++] = (char)(isalnum((unsigned char)*s) ? toupper((unsigned char)*s) : '_');
    out[n] = 0;
}

/* Only publish after every table, including the stable IDs, has closed successfully. */
enum { OUT_TABLE, OUT_CONTENT, OUT_TEXT, OUT_QUESTS, OUT_IDS, OUT_COUNT };
static struct {
    const char* name;
    char path[PATH_MAX], staged[PATH_MAX];
} outputs[OUT_COUNT] = {
    [OUT_TABLE] = {.name = "osrs_quest_table_generated.h"},
    [OUT_CONTENT] = {.name = "osrs_quest_content_generated.h"},
    [OUT_TEXT] = {.name = "osrs_quest_text_generated.h"},
    [OUT_QUESTS] = {.name = "quests.tsv"},
    [OUT_IDS] = {.name = "osrs_quest_ids.tsv"},
};
static char stage[PATH_MAX];

static void output_path(char* path, const char* dir, const char* name) {
    int n = snprintf(path, PATH_MAX, "%s/%s", dir, name);
    if (n < 0 || n >= PATH_MAX) die("output path too long: %s/%s", dir, name);
}

static void cleanup_outputs(void) {
    for (int i = 0; i < OUT_COUNT; i++)
        if (outputs[i].staged[0]) unlink(outputs[i].staged);
    rmdir(stage);
}

static void stage_outputs(const char* dir) {
    for (int i = 0; i < OUT_COUNT; i++) {
        char* path = outputs[i].path;
        output_path(path, dir, outputs[i].name);
        struct stat st;
        if (lstat(path, &st) == 0) {
            if (!S_ISREG(st.st_mode)) die("not a regular output file: %s", path);
        } else if (errno != ENOENT) die("cannot inspect %s: %s", path, strerror(errno));
    }
    ids_load(outputs[OUT_IDS].path);
    output_path(stage, dir, ".quests.XXXXXX");
    if (!mkdtemp(stage)) die("cannot create temporary directory in %s: %s", dir, strerror(errno));
    if (atexit(cleanup_outputs) != 0) die("cannot register output cleanup");
    for (int i = 0; i < OUT_COUNT; i++) output_path(outputs[i].staged, stage, outputs[i].name);
}

static FILE* open_out(int i) {
    FILE* f = fopen(outputs[i].staged, "w");
    if (!f) die("cannot write %s: %s", outputs[i].path, strerror(errno));
    return f;
}

static void publish_outputs(void) {
    for (int i = 0; i < OUT_COUNT; i++)
        if (rename(outputs[i].staged, outputs[i].path) != 0) die("cannot replace %s: %s", outputs[i].path, strerror(errno));
}

static const char* var_name(const Cache* c, VarSym v) {
    return v.kind == VAR_VARP ? gameval_name(&c->gv_varp, v.id) : gameval_name(&c->gv_varbit, v.id);
}

static void emit(Compiler* k, const Linked* L) {
    Cache* c = k->c;
    int* ids = malloc(sizeof(int) * (size_t)(c->quest_count + k->var_ref_count + 2));
    int n_ids = 0;
    for (int q = 0; q < c->quest_count; q++) ids[n_ids++] = var_of(c, c->quests[q].var).sym.id;
    ids[n_ids++] = c->qp_varp;
    for (int i = 0; i < k->var_ref_count; i++)
        if (k->var_refs[i].sym.kind == VAR_VARP) ids[n_ids++] = k->var_refs[i].sym.id;
    qsort(ids, (size_t)n_ids, sizeof(int), int_cmp);
    VarpSet vs = {0, malloc(sizeof(int) * (size_t)(n_ids + k->server_words))};
    for (int i = 0; i < n_ids; i++)
        if (!vs.count || vs.cache_varp[vs.count - 1] != ids[i]) vs.cache_varp[vs.count++] = ids[i];
    int server_first = vs.count;
    if (vs.count + k->server_words > 0xFFFF) die("too many varps");

    FILE* f = open_out(OUT_TABLE);
    fprintf(f, "/* Generated by ocean/osrs/tools/gen_osrs_quests.c from the live cache quest dbtable and ocean/osrs/tools/quests. Do not edit. */\n"
               "#ifndef OSRS_QUEST_TABLE_GENERATED_H\n#define OSRS_QUEST_TABLE_GENERATED_H\n\n#include \"ocean/osrs/world/world_quest_types.h\"\n\n");
    int qp_max = 0;
    for (int q = 0; q < c->quest_count; q++) qp_max += c->quests[q].qp;
    fprintf(f, "#define OSRS_QUEST_SOURCE_HASH 0x%016llxULL\n#define OSRS_QUEST_COUNT %d\n#define OSRS_QUEST_QP_MAX %d\n", (unsigned long long)c->source_hash,
        c->quest_count, qp_max);
    fprintf(f, "#define OSRS_QUEST_VARP_COUNT %d\n#define OSRS_QUEST_VARP_QP %d\n#define OSRS_QUEST_SERVER_VARP_FIRST %d\n\n",
        server_first + k->server_words, varp_dense(&vs, (VarSym){VAR_VARP, c->qp_varp}), server_first);
    fprintf(f, "enum {\n");
    for (int q = 0; q < c->quest_count; q++) {
        char id[256];
        ident(c->quests[q].name, id);
        fprintf(f, "    OSRS_QUEST_%s = %d,\n", id, q);
    }
    fprintf(f, "};\n\n/* cache varp id per dense slot, 0xFFFF for server-only words */\nstatic const uint16_t OSRS_QUEST_VARP_CACHE_ID[%d] = {", server_first + k->server_words);
    for (int i = 0; i < server_first + k->server_words; i++)
        fprintf(f, "%s%d,", i % 16 ? "" : "\n    ", i < server_first ? vs.cache_varp[i] : 0xFFFF);
    fprintf(f, "\n};\n\n");

    int req_n = 0, xp_n = 0, reward_n = 0;
    fprintf(f, "static const OsrsQuestDef OSRS_QUEST_DEFS[%d] = {\n", c->quest_count);
    for (int q = 0; q < c->quest_count; q++) {
        const QuestRow* r = &c->quests[q];
        VarRef v = var_of(c, r->var);
        int rewards = 0;
        for (int i = 0; i < k->reward_count; i++) rewards += k->rewards[i].quest == q;
        int reward_first = reward_n;
        reward_n += rewards;
        int flags = (r->members ? OSRS_QUEST_MEMBERS : 0) | (r->check_on_start ? OSRS_QUEST_CHECK_SKILLS_ON_START : 0) |
            (r->boostable ? OSRS_QUEST_BOOSTABLE : 0);
        int parent = r->parent_row >= 0 ? c->quest_of_row[r->parent_row] : (int)OSRS_QUEST_NONE;
        fprintf(f, "    {{%d, %d, %d}, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, 0}, /* %s */\n", varp_dense(&vs, v.sym), v.lo, v.hi,
            r->endstate, r->unstarted, req_n, xp_n, reward_first, parent, r->req_stat_count + r->req_quest_count, r->xp_count, rewards, r->qp,
            r->req_qp, r->req_combat, flags, r->name);
        req_n += r->req_stat_count + r->req_quest_count;
        xp_n += r->xp_count;
    }
    fprintf(f, "};\n\nstatic const OsrsQuestReq OSRS_QUEST_REQS[%d] = {\n", req_n ? req_n : 1);
    for (int q = 0; q < c->quest_count; q++) {
        const QuestRow* r = &c->quests[q];
        for (int i = 0; i < r->req_stat_count; i++) fprintf(f, "    {OSRS_QUEST_REQ_STAT, %d, %d},\n", r->req_stat[i][0], r->req_stat[i][1]);
        for (int i = 0; i < r->req_quest_count; i++) fprintf(f, "    {OSRS_QUEST_REQ_QUEST, 0, %d},\n", c->quest_of_row[r->req_quest_row[i]]);
    }
    if (!req_n) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\nstatic const OsrsQuestXp OSRS_QUEST_XPS[%d] = {\n", xp_n ? xp_n : 1);
    for (int q = 0; q < c->quest_count; q++)
        for (int i = 0; i < c->quests[q].xp_count; i++) fprintf(f, "    {%d, %d},\n", c->quests[q].xp[i][0], c->quests[q].xp[i][1]);
    if (!xp_n) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\nstatic const OsrsQuestItem OSRS_QUEST_REWARDS[%d] = {\n", reward_n ? reward_n : 1);
    for (int q = 0; q < c->quest_count; q++)
        for (int i = 0; i < k->reward_count; i++)
            if (k->rewards[i].quest == q) fprintf(f, "    {%d, %d},\n", k->rewards[i].obj, k->rewards[i].qty);
    if (!reward_n) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\n#endif\n");
    close_file(f, outputs[OUT_TABLE].path);

    f = open_out(OUT_CONTENT);
    fprintf(f, "/* Generated by ocean/osrs/tools/gen_osrs_quests.c from ocean/osrs/tools/quests. Do not edit. */\n"
               "#ifndef OSRS_QUEST_CONTENT_GENERATED_H\n#define OSRS_QUEST_CONTENT_GENERATED_H\n\n#include \"osrs_quest_table_generated.h\"\n\n");
    fprintf(f, "#define OSRS_QUEST_NODE_COUNT %d\n#define OSRS_QUEST_OPTION_COUNT %d\n#define OSRS_QUEST_TRIGGER_COUNT %d\n"
               "#define OSRS_QUEST_VAR_REF_COUNT %d\n#define OSRS_QUEST_AREA_COUNT %d\n#define OSRS_QUEST_MENU_COUNT %d\n"
               "#define OSRS_QUEST_UNLOCK_COUNT %d\n#define OSRS_QUEST_CONTENT_COUNT %d\n\n",
        L->node_count, k->option_count, k->trigger_count, k->var_ref_count, k->area_count, L->menu_count, k->unlock_count, k->content_quest_count);
    fprintf(f, "static const OsrsQuestVarRef OSRS_QUEST_VAR_REFS[%d] = {\n", k->var_ref_count ? k->var_ref_count : 1);
    for (int i = 0; i < k->var_ref_count; i++) {
        const VarRef* v = &k->var_refs[i];
        int dense = v->sym.kind == VAR_SERVER ? server_first + v->sym.id : varp_dense(&vs, v->sym);
        fprintf(f, "    {%d, %d, %d}, /* %s */\n", dense, v->lo, v->hi, v->sym.kind == VAR_SERVER ? "server" : gameval_name(&c->gv_varp, v->sym.id));
    }
    if (!k->var_ref_count) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\n/* Exact progress refs of scripted quests, excluding auxiliary flags. */\n"
               "static const uint8_t OSRS_QUEST_PROGRESS_REF[OSRS_QUEST_VAR_REF_COUNT] = {");
    uint8_t* progress = calloc((size_t)k->var_ref_count, 1);
    if (!progress) die("cannot allocate progress ref table");
    for (int i = 0; i < k->content_quest_count; i++) progress[quest_var_ref(k, k->content_quests[i])] = 1;
    for (int i = 0; i < k->var_ref_count; i++) fprintf(f, "%s%d,", i % 32 ? " " : "\n    ", progress[i]);
    free(progress);
    fprintf(f, "\n};\n\nstatic const OsrsQuestNode OSRS_QUEST_NODES[%d] = {\n", L->node_count);
    for (int n = 0; n < L->node_count; n++) {
        const OsrsQuestNode* x = &L->nodes[n];
        const char* file = L->node_at[n].file ? L->node_at[n].file : "hole";
        fprintf(f, "    {%d, %d, %d, %d, %d, %d}, /* %d %s:%d */\n", x->kind, x->a, x->b, x->c, x->next, x->alt, n,
            strrchr(file, '/') ? strrchr(file, '/') + 1 : file, L->node_at[n].line);
    }
    fprintf(f, "};\n\nstatic const OsrsQuestOption OSRS_QUEST_OPTIONS[%d] = {", k->option_count ? k->option_count : 1);
    for (int i = 0; i < k->option_count; i++) fprintf(f, "%s{%d, %d},", i % 8 ? " " : "\n    ", L->options[i].target, L->options[i].text);
    if (!k->option_count) fprintf(f, "\n    {0},");
    fprintf(f, "\n};\n\nstatic const OsrsQuestTrigger OSRS_QUEST_TRIGGERS[%d] = {\n", k->trigger_count ? k->trigger_count : 1);
    for (int i = 0; i < k->trigger_count; i++) {
        const OsrsQuestTrigger* t = &L->triggers[i];
        fprintf(f, "    {%d, %d, %d, %d, %d, 0x%08xu},\n", t->kind, t->op, t->type, t->obj, t->entry, t->tile);
    }
    if (!k->trigger_count) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\nstatic const OsrsQuestArea OSRS_QUEST_AREAS[%d] = {\n", k->area_count ? k->area_count : 1);
    for (int i = 0; i < k->area_count; i++) {
        const CArea* a = &k->areas[i];
        int trig = -1;
        for (int t = 0; t < k->trigger_count; t++)
            if (L->triggers[t].kind == OSRS_QT_AREA_ENTER && L->triggers[t].type == i) trig = t;
        fprintf(f, "    {%d, %d, %d, %d, %d, 0, %d}, /* %s */\n", a->x0, a->y0, a->x1, a->y1, a->plane, trig < 0 ? 0xFFFF : trig, a->name);
    }
    if (!k->area_count) fprintf(f, "    {0},\n");
    int enters = 0;
    for (int t = 0; t < k->trigger_count; t++) enters += L->triggers[t].kind == OSRS_QT_AREA_ENTER;
    fprintf(f, "};\n\n/* AREA_ENTER trigger indices */\n#define OSRS_QUEST_ENTER_COUNT %d\nstatic const uint16_t OSRS_QUEST_ENTERS[%d] = {", enters,
        enters ? enters : 1);
    for (int t = 0; t < k->trigger_count; t++)
        if (L->triggers[t].kind == OSRS_QT_AREA_ENTER) fprintf(f, " %d,", t);
    if (!enters) fprintf(f, " 0,");
    fprintf(f, " };\n\nenum {\n");
    for (int i = 0; i < k->unlock_count; i++) {
        char id[256];
        ident(k->unlocks[i].name, id);
        fprintf(f, "    OSRS_QUEST_UNLOCK_%s = %d,\n", id, i);
    }
    fprintf(f, "};\n\nstatic const OsrsQuestGate OSRS_QUEST_UNLOCK_GATES[%d] = {\n", k->unlock_count ? k->unlock_count : 1);
    for (int i = 0; i < k->unlock_count; i++) {
        const VarRef* v = &k->var_refs[k->unlocks[i].var_ref];
        int dense = v->sym.kind == VAR_SERVER ? server_first + v->sym.id : varp_dense(&vs, v->sym);
        fprintf(f, "    {{%d, %d, %d}, %u}, /* %s */\n", dense, v->lo, v->hi, k->unlocks[i].min, k->unlocks[i].name);
    }
    if (!k->unlock_count) fprintf(f, "    {{0, 0, 0}, 0},\n");
    fprintf(f, "};\n\n/* vars other modules read */\n");
    for (int i = 0; i < k->export_count; i++) {
        const VarRef* v = &k->var_refs[k->exports[i].var_ref];
        int dense = v->sym.kind == VAR_SERVER ? server_first + v->sym.id : varp_dense(&vs, v->sym);
        char id[256];
        ident(k->exports[i].name, id);
        fprintf(f, "static const OsrsQuestVarRef OSRS_QUEST_VAR_%s = {%d, %d, %d};\n", id, dense, v->lo, v->hi);
    }
    fprintf(f, "\n#define OSRS_QUEST_INIT_COUNT %d\nstatic const OsrsQuestInit OSRS_QUEST_INITS[%d] = {\n", k->init_count, k->init_count ? k->init_count : 1);
    for (int i = 0; i < k->init_count; i++) fprintf(f, "    {%d, %u},\n", k->inits[i].ref, k->inits[i].value);
    if (!k->init_count) fprintf(f, "    {0, 0},\n");
    fprintf(f, "};\n");
    fprintf(f, "\n#define OSRS_QUEST_WORN_VAR_COUNT %d\nstatic const OsrsQuestWornVar OSRS_QUEST_WORN_VARS[%d] = {\n", k->worn_var_count,
        k->worn_var_count ? k->worn_var_count : 1);
    for (int i = 0; i < k->worn_var_count; i++)
        fprintf(f, "    {%d, %d, %u}, /* %s */\n", k->worn_vars[i].ref, k->worn_vars[i].obj, k->worn_vars[i].value, gameval_name(&c->gv_obj, k->worn_vars[i].obj));
    if (!k->worn_var_count) fprintf(f, "    {0, 0, 0},\n");
    fprintf(f, "};\n\n/* objs worn only behind an unlock: {obj, OSRS_QUEST_UNLOCK_*} */\n#define OSRS_QUEST_WEAR_COUNT %d\nstatic const uint16_t OSRS_QUEST_WEAR[%d][2] = {\n",
        k->wear_count, k->wear_count ? k->wear_count : 1);
    for (int i = 0; i < k->wear_count; i++)
        fprintf(f, "    {%d, %d}, /* %s: %s */\n", k->wears[i][0], k->wears[i][1], gameval_name(&k->c->gv_obj, k->wears[i][0]), k->unlocks[k->wears[i][1]].name);
    if (!k->wear_count) fprintf(f, "    {0, 0},\n");
    fprintf(f, "};\n\n/* npcs only an attacker wearing obj can attack: {npc, obj} */\n#define OSRS_QUEST_HARM_COUNT %d\nstatic const uint16_t OSRS_QUEST_HARM[%d][2] = {\n",
        k->harm_count, k->harm_count ? k->harm_count : 1);
    for (int i = 0; i < k->harm_count; i++)
        fprintf(f, "    {%d, %d}, /* %s: %s */\n", k->harms[i][0], k->harms[i][1], gameval_name(&k->c->gv_npc, k->harms[i][0]), gameval_name(&k->c->gv_obj, k->harms[i][1]));
    if (!k->harm_count) fprintf(f, "    {0, 0},\n");
    int set_words;
    uint64_t* glarial = build_glarial_set(c, &set_words);
    fprintf(f, "};\n\n/* obj sets for OSRS_QC_CARRIES_NONE, bit (id & 63) of word id >> 6 */\n#define OSRS_QUEST_OBJSET_COUNT %d\n#define OSRS_QUEST_OBJSET_WORDS %d\n"
               "enum { OSRS_QUEST_OBJSET_GLARIAL = %d };\nstatic const uint64_t OSRS_QUEST_OBJSETS[OSRS_QUEST_OBJSET_COUNT][OSRS_QUEST_OBJSET_WORDS] = {{",
        OBJSET_COUNT + k->objset_count, set_words, OBJSET_GLARIAL);
    for (int i = 0; i < set_words; i++) fprintf(f, "%s0x%llxull,", i % 6 ? " " : "\n    ", (unsigned long long)glarial[i]);
    for (int j = 0; j < k->objset_count; j++) {
        memset(glarial, 0, sizeof(uint64_t) * (size_t)set_words);
        for (int m = 0; m < k->objsets[j].size; m++) glarial[k->objsets[j].members[m] >> 6] |= 1ull << (k->objsets[j].members[m] & 63);
        fprintf(f, "\n}, /* %s */ {", k->objsets[j].name);
        for (int i = 0; i < set_words; i++) fprintf(f, "%s0x%llxull,", i % 6 ? " " : "\n    ", (unsigned long long)glarial[i]);
    }
    free(glarial);
    fprintf(f, "\n}};\n\n#define OSRS_QUEST_MULTI_COUNT %d\nstatic const OsrsQuestMulti OSRS_QUEST_MULTIS[%d] = {\n", k->multi_count,
        k->multi_count ? k->multi_count : 1);
    for (int i = 0; i < k->multi_count; i++) {
        const OsrsQuestMulti* m = &k->multis[i];
        fprintf(f, "    {%d, 0, %d, %d, %d, %u}, /* %s */\n", m->kind, m->base, m->var, m->count, m->first,
            gameval_name(m->kind == OSRS_QUEST_MULTI_NPC ? &c->gv_npc : &c->gv_loc, m->base));
    }
    if (!k->multi_count) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\nstatic const uint16_t OSRS_QUEST_MULTI_TYPES[%d] = {", k->multi_type_count ? k->multi_type_count : 1);
    for (int i = 0; i < k->multi_type_count; i++) fprintf(f, "%s%d,", i % 16 ? "" : "\n    ", k->multi_types[i] & 0xFFFF);
    if (!k->multi_type_count) fprintf(f, "0,");
    fprintf(f, "\n};\n\nstatic const uint16_t OSRS_QUEST_CONTENT_QUESTS[%d] = {", k->content_quest_count ? k->content_quest_count : 1);
    for (int i = 0; i < k->content_quest_count; i++) fprintf(f, "%d,", k->content_quests[i]);
    fprintf(f, "};\n\nstatic const uint8_t OSRS_QUEST_CONTENT_SLOTS[%d] = {", k->content_quest_count ? k->content_quest_count : 1);
    for (int i = 0; i < k->content_quest_count; i++) {
        int slot = ids_get(ID_SLOT, c->quests[k->content_quests[i]].name);
        if (slot >= OSRS_QUEST_OBS_SLOTS) die("quest %s takes obs slot %d of %d", c->quests[k->content_quests[i]].name, slot, OSRS_QUEST_OBS_SLOTS);
        fprintf(f, "%d,", slot);
    }
    fprintf(f, "};\n\n#define OSRS_QUEST_CYCLE_COUNT %d\nstatic const OsrsQuestCycle OSRS_QUEST_CYCLES[%d] = {\n", k->cycle_count,
        k->cycle_count ? k->cycle_count : 1);
    for (int i = 0; i < k->cycle_count; i++) fprintf(f, "    {%d, %d, %d},\n", k->cycles[i].npc, k->cycles[i].next, k->cycles[i].ticks);
    if (!k->cycle_count) fprintf(f, "    {0},\n");
    fprintf(f, "};\n\n#endif\n");
    close_file(f, outputs[OUT_CONTENT].path);

    f = open_out(OUT_TEXT);
    fprintf(f, "/* Generated by ocean/osrs/tools/gen_osrs_quests.c. Viewer and tools only: the sim never reads text. Do not edit. */\n"
               "#ifndef OSRS_QUEST_TEXT_GENERATED_H\n#define OSRS_QUEST_TEXT_GENERATED_H\n\n#include \"osrs_quest_content_generated.h\"\n\n");
    int string_count = g_ids[ID_TEXT].next;
    fprintf(f, "static const char* const OSRS_QUEST_STRINGS[%d] = {\n", string_count ? string_count : 1);
    for (int i = 0; i < string_count; i++) fprintf(f, "    "), emit_string(f, L->strings[i]), fprintf(f, ",\n");
    if (!string_count) fprintf(f, "    \"\",\n");
    fprintf(f, "};\n\n/* string per node, 0xFFFF for none */\nstatic const uint16_t OSRS_QUEST_NODE_TEXT[%d] = {", L->node_count);
    for (int n = 0; n < L->node_count; n++) fprintf(f, "%s%d,", n % 16 ? "" : "\n    ", L->node_text[n] < 0 ? 0xFFFF : L->node_text[n]);
    fprintf(f, "\n};\n\nstatic const char* const OSRS_QUEST_DISPLAY_NAMES[%d] = {\n", c->quest_count);
    for (int q = 0; q < c->quest_count; q++) fprintf(f, "    "), emit_string(f, c->quests[q].display), fprintf(f, ",\n");
    fprintf(f, "};\n\n#endif\n");
    close_file(f, outputs[OUT_TEXT].path);

    f = open_out(OUT_QUESTS);
    fprintf(f, "dbrow\tdisplayname\tmembers\tqp\tvar\tbits\tunstarted\tendstate\treq_qp\treq_combat\tcheck_on_start\tboostable\tparent\treq_stats\treq_quests\txp_tenths\n");
    for (int q = 0; q < c->quest_count; q++) {
        const QuestRow* r = &c->quests[q];
        VarRef v = var_of(c, r->var);
        fprintf(f, "%s\t%s\t%d\t%d\t%s\t%d-%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t", r->name, r->display, r->members, r->qp, var_name(c, r->var), v.lo, v.hi,
            r->unstarted, r->endstate, r->req_qp, r->req_combat, r->check_on_start, r->boostable,
            r->parent_row >= 0 ? gameval_name(&c->gv_row, r->parent_row) : "-");
        for (int i = 0; i < r->req_stat_count; i++) fprintf(f, "%s%s:%d", i ? "," : "", SKILL_NAMES[r->req_stat[i][0]], r->req_stat[i][1]);
        fprintf(f, "%s\t", r->req_stat_count ? "" : "-");
        for (int i = 0; i < r->req_quest_count; i++) fprintf(f, "%s%s", i ? "," : "", gameval_name(&c->gv_row, r->req_quest_row[i]));
        fprintf(f, "%s\t", r->req_quest_count ? "" : "-");
        for (int i = 0; i < r->xp_count; i++) fprintf(f, "%s%s:%d", i ? "," : "", SKILL_NAMES[r->xp[i][0]], r->xp[i][1]);
        fprintf(f, "%s\n", r->xp_count ? "" : "-");
    }
    close_file(f, outputs[OUT_QUESTS].path);
    free(ids), free(vs.cache_varp);

    f = open_out(OUT_IDS);
    ids_write(f);
    close_file(f, outputs[OUT_IDS].path);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <cache_dir> <out_dir> [quest.qst...]\n", argv[0]);
        return 1;
    }
    Cache c = cache_load(argv[1]);
    Compiler k = {.c = &c, .cur_label = "end"};
    stage_outputs(argv[2]);
    g_at = (Where){"end", 0};
    add_node(&k, OSRS_QN_END, -1);
    for (int i = 3; i < argc; i++) compile_file(&k, argv[i]);
    Linked L = link_content(&k);
    for (int n = 0; n < L.node_count; n++)
        if (L.nodes[n].kind == OSRS_QN_BRANCH && L.nodes[n].a == OSRS_QC_STAT_GE && L.node_quest[n] >= 0 && c.quests[L.node_quest[n]].boostable) {
            g_at = L.node_at[n];
            fail("stat condition in a boostable quest: the runtime reads base levels");
        }
    check_completable(&k, &L);
    collect_multis(&k, &L);
    emit(&k, &L);
    if (fflush(stdout) != 0 || ferror(stdout)) die("cannot write compiler report");
    publish_outputs();
    printf("quests %d, content quests %d, nodes %d, menus %d, triggers %d, var refs %d, server words %d\n", c.quest_count,
        k.content_quest_count, L.node_count, L.menu_count, k.trigger_count, k.var_ref_count, k.server_words);
    close_file(stdout, "stdout");
    return 0;
}
