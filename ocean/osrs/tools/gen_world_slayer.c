/* Slayer tables for ocean/osrs/world/world_slayer.h from the live cache, world.bin and the tracked inputs in ocean/osrs/tools/slayer.
 *
 *   cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. -o /tmp/gen_slayer ocean/osrs/tools/gen_world_slayer.c -lz -lbz2 -lm
 *   /tmp/gen_slayer <cache_dir> <world.bin> ocean/osrs/tools/slayer <out.h>
 *
 * Masters: slayer/masters.tsv, npcs by the gameval of their world.bin spawn; a multinpc base takes the ops of its first view. Tasks and
 * weights: cache dbtables slayer_task and slayer_master_task (the rows of the listed masters); a row behind a task unlock needs it, a row
 * whose task is not a slayer_task (boss tasks) is dropped. Task membership of an npc: cache npc param 50 (the slayer_task_id OpenRune reads)
 * plus every wiki slayer category of its id (slayer/wiki_monsters.tsv), a category matching a task's name_uppercase (case and a plural s
 * ignored) or an alias in slayer/category_alias.tsv ('-' drops it). Unmatched categories fail the tool. A task none of whose members has a
 * world.bin spawn with a monster def is dropped from every master (listed on stderr). Representative npc of a task: its member with the most
 * spawns. Slayer level to wound a def: wiki slayer level, else the largest slayer stat requirement of its tasks. Slayer xp: wiki slayer xp,
 * else wiki hitpoints, else the def's hitpoints. Gear rules: slayer/gear.tsv per task, applied to every member def.
 * Rewards: cache dbtable slayer_unlock rows an in-world effect uses (a kept task row, a kept task's extension, weighting or block, a finisher
 * of slayer/finishers.tsv with a spawned member, an effect of slayer/rewards.tsv), in interface order; unlocks hidden from the interface
 * (list_position -1) are unreachable and so are the rows they gate. Item rewards: cache enums 840-842 with slayer/rewards.tsv requirements.
 * Superiors: slayer/superiors.tsv, a normal npc's superior needs a monster def. Konar's areas: a master task row's slayer_area rows resolved
 * through slayer/konar_areas.tsv (OpenRune polygons' bounding rectangles); a row whose areas all lack rectangles is dropped.
 * Brimstone chest: rewards.tsv chest names the placed multiloc (world.bin must place it) whose closed view has Unlock and Check;
 * slayer/brimstone_chest.tsv its loot. Check objs: rewards.tsv check, their Check iop from the cache.
 * Obj groups by gameval: helm (sw_|pvpa_)?slayer_helm*, mirror slayer_mirror_shield and the V's shields, mask
 * (harmless|nzone|sw|pvpa)_black_mask*, imbued the nzone_/sw_/pvpa_ masks and the slayer_helm_i* helms. */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/cache/osrs_cache_dbrow.h"
#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/cache/osrs_cache_map.h"
#include "ocean/osrs/world/gen/npc_data.h"
#include "ocean/osrs/world/world_cache.h"

enum { NPC_LIMIT = 1 << 16, ROW_LIMIT = 1 << 16, MAX_MASTERS = 16, MAX_TASKS = 255, MAX_DEF_TASKS = 2, MAX_REQ = 2, MAX_LINE = 8192,
       PARAM_SLAYER_TASK = 50, STAT_SLAYER = 18, DRAINS = 7, MAX_UNLOCKS = 64, NONE8 = 0xFF, NONE16 = 0xFFFF, CACHE_CONFIG_ENUM = 8,
       ENUM_SHOP_OBJ = 840, ENUM_SHOP_QTY = 841, ENUM_SHOP_COST = 842, MAX_FINISH = 8, MAX_FINISH_OBJS = 32, BLOCK_SLOTS = 6, MAX_AREAS = 64,
       MAX_RECTS = 128, MAX_ROW_AREAS = 8, AREA_ID_LIMIT = 256 };

static const char* const STAT_NAMES[] = {"attack", "defence", "strength", "hitpoints", "ranged", "prayer", "magic", "cooking",
                                         "woodcutting", "fletching", "fishing", "firemaking", "crafting", "smithing", "mining", "herblore",
                                         "agility", "thieving", "slayer", "farming", "runecraft", "hunter", "construction", "sailing"};

static void die(const char* what, const char* arg) {
    fprintf(stderr, "gen_world_slayer: %s %s\n", what, arg ? arg : "");
    exit(1);
}

/* Tab-separated fields of the non-comment lines of path. */
typedef struct {
    char* f[16];
    int n;
} Line;

static int read_tsv(const char* dir, const char* name, Line** out) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE* f = fopen(path, "r");
    if (!f) die("cannot read", path);
    char buf[MAX_LINE];
    int n = 0, cap = 0;
    *out = NULL;
    while (fgets(buf, sizeof(buf), f)) {
        if (buf[0] == '#' || buf[0] == '\n') continue;
        buf[strcspn(buf, "\n")] = 0;
        if (n == cap) *out = realloc(*out, sizeof(Line) * (size_t)(cap = cap ? cap * 2 : 256));
        Line* l = &(*out)[n++];
        l->n = 0;
        for (char *p = strdup(buf), *t; (t = strsep(&p, "\t"));) {
            if (l->n == 16) die("too many fields in", path);
            l->f[l->n++] = t;
        }
    }
    fclose(f);
    return n;
}

static void norm(const char* s, char* out) {
    int o = 0;
    for (; *s && !(s[0] == '\'' && s[1] == '"'); s++)
        if (isalnum((unsigned char)*s)) out[o++] = (char)tolower((unsigned char)*s);
    if (o && out[o - 1] == 's') o--;
    out[o] = 0;
}

static int gv_find(const GamevalTable* t, const char* name) {
    for (int i = 0; i < t->limit; i++)
        if (t->names[i] && !strcmp(t->names[i], name)) return i;
    die("no gameval", name);
    return -1;
}

static int stat_of(const char* name) {
    for (int s = 0; s < (int)(sizeof(STAT_NAMES) / sizeof(STAT_NAMES[0])); s++)
        if (!strcmp(STAT_NAMES[s], name)) return s;
    die("unknown stat", name);
    return -1;
}

static int starts(const char* s, const char* p) { return !strncmp(s, p, strlen(p)); }

/* Int-valued map of cache enum id: keys and values into k and v, returns the count. */
static int enum_ints(const CacheGroup* enums, int id, int* k, int* v, int cap) {
    const CacheFile* f = cache_group_file(enums, id);
    if (!f) die("no enum", NULL);
    CacheBuf b = {f->data, f->data + f->size};
    int n = 0;
    for (int op; (op = cache_u8(&b));) {
        if (op == 1 || op == 2) cache_u8(&b);
        else if (op == 3) cache_skip_string(&b);
        else if (op == 4) cache_u32(&b);
        else if (op == 5) {
            for (int c = cache_u16(&b); c; c--) cache_u32(&b), cache_skip_string(&b);
        } else if (op == 6) {
            n = cache_u16(&b);
            if (n > cap) die("enum past capacity", NULL);
            for (int i = 0; i < n; i++) k[i] = (int)cache_u32(&b), v[i] = (int)cache_u32(&b);
        } else die("enum opcode", NULL);
    }
    return n;
}

typedef struct {
    int cache_id, row, min_combat, all_n, all_stat[MAX_REQ], all_level[MAX_REQ], any_n, any_stat[MAX_REQ], any_level[MAX_REQ], dense, rep,
        rep_spawns, slayer_level, ext_row, ext_add, ext_min, ext_max, weight_row, weight, block_row, quest_started;
    char key[128];
    const char *name, *quest;
} Task;

typedef struct {
    int id, npc[2], slayer_level, combat_level, points, kind, op, rewards_op, ap_range;
    const char* name;
} Master;

typedef struct {
    int master, task, weight, min, max, row, unlock_row, n_areas, areas[MAX_ROW_AREAS];
} Assign;

typedef struct {
    int bit, cost, icon, tab, pos, listed, dense;
    const char* name;
} Unlock;

static int assign_cmp(const void* a, const void* b) {
    const Assign *x = a, *y = b;
    return x->master != y->master ? x->master - y->master : x->row - y->row;
}

static Unlock* unlock_list;
static int unlock_cmp(const void* a, const void* b) {
    const Unlock *x = &unlock_list[*(const int*)a], *y = &unlock_list[*(const int*)b];
    return x->tab != y->tab ? x->tab - y->tab : x->pos - y->pos;
}

/** Op index 1..5 named op of npc id, through its first view when it is a multinpc base; 0 when it has none. */
static int npc_op(const CacheGroup* npcs, int id, const char* op) {
    NpcDef d = npc_decode(cache_group_file(npcs, id));
    for (int k = 0; k < d.multi_count; k++) {
        int v = d.multi_ids[2 * k] << 8 | d.multi_ids[2 * k + 1];
        if (v != 0xFFFF) return npc_op(npcs, v, op);
    }
    for (int j = 0; j < 5; j++)
        if (d.ops[j] && !strcmp(d.ops[j], op)) return j + 1;
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <cache_dir> <world.bin> <slayer dir> <out.h>\n", argv[0]);
        return 1;
    }
    OsrsWorldStatic world = osrs_world_open(argv[2]);
    OsrsCache* cache = osrs_world_open_cache(argv[1], world.header->cache_hash);
    const char* dir = argv[3];
    GamevalTable gv_npc = gameval_load(cache, GAMEVAL_NPCS), gv_obj = gameval_load(cache, GAMEVAL_ITEMS), gv_row = gameval_load(cache, GAMEVAL_DBROWS),
                 gv_loc = gameval_load(cache, GAMEVAL_OBJECTS), gv_seq = gameval_load(cache, GAMEVAL_ANIMATIONS);
    CacheGroup npcs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    CacheGroup objs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    CacheGroup locs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_LOC);

    int* spawns = calloc(NPC_LIMIT, sizeof(int));
    for (uint32_t i = 0; i < world.npc_spawn_count; i++) spawns[world.npc_spawns[i].npc]++;

    Line* ml;
    int n_masters = read_tsv(dir, "masters.tsv", &ml);
    Master masters[MAX_MASTERS];
    if (n_masters > MAX_MASTERS) die("too many masters", NULL);
    for (int m = 0; m < n_masters; m++) {
        Line* l = &ml[m];
        if (l->n != 8) die("masters.tsv wants 8 fields", l->f[0]);
        Master* s = &masters[m];
        s->id = atoi(l->f[0]);
        s->name = l->f[1];
        char* ids = strdup(l->f[2]);
        s->npc[0] = s->npc[1] = NONE16;
        int k = 0;
        for (char* t; (t = strsep(&ids, ","));) {
            if (k == 2) die("more than 2 npcs for master", s->name);
            s->npc[k] = gv_find(&gv_npc, t);
            if (!spawns[s->npc[k]]) die("master npc has no world.bin spawn", t);
            int op = npc_op(&npcs, s->npc[k], "Assignment"), rop = npc_op(&npcs, s->npc[k], "Rewards");
            if (!op || !rop || (k && (op != s->op || rop != s->rewards_op))) die("master npc without one Assignment and one Rewards op", t);
            s->op = op, s->rewards_op = rop, k++;
        }
        s->slayer_level = atoi(l->f[3]), s->combat_level = atoi(l->f[4]), s->points = atoi(l->f[5]);
        s->kind = !strcmp(l->f[6], "standard") ? 0 : !strcmp(l->f[6], "turael") ? 1 : !strcmp(l->f[6], "wilderness") ? 2 : !strcmp(l->f[6], "konar") ? 3 : -1;
        if (s->kind < 0) die("unknown master kind", l->f[6]);
        s->ap_range = atoi(l->f[7]);
    }

    int table_limit;
    GamevalDbTable* tables = gameval_load_dbtables(cache, &table_limit);
    int t_task = -1, t_assign = -1, t_unlock = -1, t_area = -1;
    for (int i = 0; i < table_limit; i++) {
        if (tables[i].name && !strcmp(tables[i].name, "slayer_task")) t_task = i;
        if (tables[i].name && !strcmp(tables[i].name, "slayer_master_task")) t_assign = i;
        if (tables[i].name && !strcmp(tables[i].name, "slayer_unlock")) t_unlock = i;
        if (tables[i].name && !strcmp(tables[i].name, "slayer_area")) t_area = i;
    }
    if (t_task < 0 || t_assign < 0 || t_unlock < 0 || t_area < 0) die("no slayer dbtables", NULL);
#define COL(t, var, name)                                    \
    int var = -1;                                            \
    for (int c = 0; c < tables[t].column_count; c++)         \
        if (!strcmp(tables[t].columns[c], name)) var = c;    \
    if (var < 0) die("slayer dbtable column missing", name);
    COL(t_task, col_id, "id")
    COL(t_task, col_comlevel, "min_comlevel")
    COL(t_task, col_all, "min_stat_requirement_all")
    COL(t_task, col_any, "min_stat_requirement_any")
    COL(t_task, col_upper, "name_uppercase")
    COL(t_task, col_ext, "extension_min_max")
    COL(t_task, col_ext_add, "extension_additive")
    COL(t_task, col_weighting, "unlock_weighting")
    COL(t_task, col_block, "block_unlock")
    COL(t_assign, col_master, "master_id")
    COL(t_assign, col_task, "task")
    COL(t_assign, col_weight, "weight")
    COL(t_assign, col_min, "min_amount")
    COL(t_assign, col_max, "max_amount")
    COL(t_assign, col_unlock, "task_unlock")
    COL(t_assign, col_areas, "areas")
    COL(t_area, col_area_id, "area_id")
    COL(t_unlock, col_bit, "bit")
    COL(t_unlock, col_cost, "cost")
    COL(t_unlock, col_icon, "icon")
    COL(t_unlock, col_uname, "name")
    COL(t_unlock, col_pos, "list_position")
#undef COL
    CacheGroup tfiles = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_DBTABLE);
    DbRow tdef_task = db_table_decode(cache_group_file(&tfiles, t_task)), tdef_assign = db_table_decode(cache_group_file(&tfiles, t_assign)),
          tdef_unlock = db_table_decode(cache_group_file(&tfiles, t_unlock)), tdef_area = db_table_decode(cache_group_file(&tfiles, t_area));

    CacheGroup rows = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_DBROW);
    Task* task_of_row = calloc(ROW_LIMIT, sizeof(Task));
    int* is_task_row = calloc(ROW_LIMIT, sizeof(int));
    int* unlock_of_row = malloc(ROW_LIMIT * sizeof(int));
    for (int i = 0; i < ROW_LIMIT; i++) unlock_of_row[i] = -1;
    unlock_list = calloc(ROW_LIMIT, sizeof(Unlock));
    int n_unlock = 0;
    int* area_of_row = calloc(ROW_LIMIT, sizeof(int));
    int task_of_id[1024];
    for (int i = 0; i < 1024; i++) task_of_id[i] = -1;
    Assign* assigns = calloc((size_t)rows.file_count, sizeof(Assign));
    int n_assigns = 0;
    for (int i = 0; i < rows.file_count; i++) {
        DbRow r = db_row_decode(&rows.files[i]);
        int id = rows.file_ids[i];
        if (id >= ROW_LIMIT) die("dbrow id past ROW_LIMIT", NULL);
        if (r.table == t_task) {
            Task* t = &task_of_row[id];
            t->row = id;
            t->cache_id = (int)db_column_int(&r, &tdef_task, col_id, -1);
            t->min_combat = (int)db_column_int(&r, &tdef_task, col_comlevel, 0);
            const DbColumn* all = db_column(&r, &tdef_task, col_all);
            const DbColumn* any = db_column(&r, &tdef_task, col_any);
            if (all->field_count > MAX_REQ || any->field_count > MAX_REQ) die("task with more than 2 stat requirements", gameval_name(&gv_row, id));
            t->all_n = all->field_count, t->any_n = any->field_count;
            t->slayer_level = 1;
            for (int k = 0; k < all->field_count; k++) {
                t->all_level[k] = (int)all->ints[2 * k], t->all_stat[k] = (int)all->ints[2 * k + 1];
                if (t->all_stat[k] == STAT_SLAYER) t->slayer_level = t->all_level[k];
            }
            for (int k = 0; k < any->field_count; k++) t->any_level[k] = (int)any->ints[2 * k], t->any_stat[k] = (int)any->ints[2 * k + 1];
            const DbColumn* up = db_column(&r, &tdef_task, col_upper);
            if (!up->field_count) die("task without name_uppercase", gameval_name(&gv_row, id));
            t->name = up->strings[0];
            norm(t->name, t->key);
            t->dense = -1;
            t->ext_row = t->weight_row = t->block_row = -1;
            const DbColumn* ext = db_column(&r, &tdef_task, col_ext);
            const DbColumn* add = db_column(&r, &tdef_task, col_ext_add);
            if (ext->field_count && add->field_count) die("task with both extension kinds", t->name);
            const DbColumn* e = ext->field_count ? ext : add->field_count ? add : NULL;
            if (e) t->ext_row = (int)e->ints[0], t->ext_min = (int)e->ints[1], t->ext_max = (int)e->ints[2], t->ext_add = e == add;
            const DbColumn* wt = db_column(&r, &tdef_task, col_weighting);
            if (wt->field_count) t->weight_row = (int)wt->ints[0], t->weight = (int)wt->ints[1];
            const DbColumn* bl = db_column(&r, &tdef_task, col_block);
            if (bl->field_count) t->block_row = (int)bl->ints[0];
            is_task_row[id] = 1;
            if (t->cache_id > 0) {
                if (t->cache_id >= 1024) die("task id past 1024", t->name);
                task_of_id[t->cache_id] = id;
            }
        } else if (r.table == t_area) {
            area_of_row[id] = (int)db_column_int(&r, &tdef_area, col_area_id, 0);
        } else if (r.table == t_unlock) {
            Unlock* u = &unlock_list[n_unlock];
            u->bit = (int)db_column_int(&r, &tdef_unlock, col_bit, -1);
            u->cost = (int)db_column_int(&r, &tdef_unlock, col_cost, -1);
            u->icon = (int)db_column_int(&r, &tdef_unlock, col_icon, -1);
            u->name = db_column(&r, &tdef_unlock, col_uname)->strings[0];
            const DbColumn* pos = db_column(&r, &tdef_unlock, col_pos);
            u->tab = (int)pos->ints[0], u->pos = (int)pos->ints[1];
            u->dense = -1;
            unlock_of_row[id] = n_unlock++;
        } else if (r.table == t_assign) {
            int master = (int)db_column_int(&r, &tdef_assign, col_master, -1);
            int m = -1;
            for (int k = 0; k < n_masters; k++)
                if (masters[k].id == master) m = k;
            if (m < 0) continue;
            const DbColumn* ul = db_column(&r, &tdef_assign, col_unlock);
            const DbColumn* ar = db_column(&r, &tdef_assign, col_areas);
            if (ar->field_count > MAX_ROW_AREAS) die("master task row with more than 8 areas", gameval_name(&gv_row, id));
            Assign* a = &assigns[n_assigns++];
            *a = (Assign){m,
                          (int)db_column_int(&r, &tdef_assign, col_task, -1),
                          (int)db_column_int(&r, &tdef_assign, col_weight, -1),
                          (int)db_column_int(&r, &tdef_assign, col_min, -1),
                          (int)db_column_int(&r, &tdef_assign, col_max, -1),
                          id,
                          ul->field_count ? (int)ul->ints[0] : -1,
                          ar->field_count,
                          {0}};
            for (int k = 0; k < ar->field_count; k++) a->areas[k] = (int)ar->ints[k];
        }
    }
    int* unlock_of_bit = malloc(256 * sizeof(int));
    for (int b = 0; b < 256; b++) unlock_of_bit[b] = -1;
    for (int u = 0; u < n_unlock; u++) {
        if (unlock_list[u].bit < 0 || unlock_list[u].bit >= 256 || unlock_of_bit[unlock_list[u].bit] >= 0) die("slayer_unlock bit out of range or twice", NULL);
        unlock_of_bit[unlock_list[u].bit] = u;
    }

    Line* alias;
    int n_alias = read_tsv(dir, "category_alias.tsv", &alias);
    Line* wiki;
    int n_wiki = read_tsv(dir, "wiki_monsters.tsv", &wiki);
    int* wiki_level = calloc(NPC_LIMIT, sizeof(int));
    int* wiki_xp = calloc(NPC_LIMIT, sizeof(int));
    int* wiki_hp = calloc(NPC_LIMIT, sizeof(int));
    int (*wiki_tasks)[4] = calloc(NPC_LIMIT, sizeof(int[4]));
    int unmatched = 0;
    for (int i = 1; i < n_wiki; i++) {
        Line* l = &wiki[i];
        if (l->n != 6) die("wiki_monsters.tsv wants 6 fields", l->f[0]);
        int id = atoi(l->f[0]);
        if (id >= NPC_LIMIT) die("wiki npc id past NPC_LIMIT", l->f[0]);
        int lvl = atoi(l->f[2]), xp = *l->f[3] ? (int)(atof(l->f[3]) * 10.0 + 0.5) : 0, hp = *l->f[4] ? atoi(l->f[4]) : 0;
        if (lvl > wiki_level[id]) wiki_level[id] = lvl;
        if (xp > wiki_xp[id]) wiki_xp[id] = xp;
        if (hp > wiki_hp[id]) wiki_hp[id] = hp;
        char* cats = strdup(l->f[5]);
        for (char* c; (c = strsep(&cats, ";"));) {
            if (!*c) continue;
            char key[128];
            norm(c, key);
            const char* target = key;
            int dropped = 0;
            for (int a = 0; a < n_alias; a++) {
                char ak[128];
                norm(alias[a].f[0], ak);
                if (strcmp(ak, key)) continue;
                if (!strcmp(alias[a].f[1], "-")) dropped = 1;
                else target = alias[a].f[1];
            }
            if (dropped) continue;
            int found = -1;
            for (int r = 0; r < ROW_LIMIT && found < 0; r++)
                if (is_task_row[r] && task_of_row[r].cache_id > 0 && !strcmp(task_of_row[r].key, target)) found = r;
            if (found < 0) {
                fprintf(stderr, "gen_world_slayer: wiki category '%s' (npc %d, %s) matches no task\n", c, id, l->f[1]);
                unmatched++;
                continue;
            }
            int k = 0;
            while (k < 4 && wiki_tasks[id][k] && wiki_tasks[id][k] != found + 1) k++;
            if (k == 4) die("npc in more than 4 wiki categories", l->f[0]);
            wiki_tasks[id][k] = found + 1;
        }
    }
    if (unmatched) die("unmatched wiki categories, add aliases", NULL);

    /* member task rows of each npc id, cache param first */
    int (*member)[5] = calloc(NPC_LIMIT, sizeof(int[5]));
    for (int i = 0; i < npcs.file_count; i++) {
        int id = npcs.file_ids[i];
        NpcDef d = npc_decode(&npcs.files[i]);
        int k = 0;
        for (int p = 0; p < d.param_count; p++)
            if (d.param_key[p] == PARAM_SLAYER_TASK && d.param_value[p] > 0) {
                if (d.param_value[p] < 1024 && task_of_id[d.param_value[p]] >= 0) member[id][k++] = task_of_id[d.param_value[p]] + 1;
                else fprintf(stderr, "gen_world_slayer: npc %s param 50 = %d names no task row\n", gameval_name(&gv_npc, id), d.param_value[p]);
            }
        for (int w = 0; w < 4 && wiki_tasks[id][w]; w++) {
            int dup = 0;
            for (int j = 0; j < k; j++) dup |= member[id][j] == wiki_tasks[id][w];
            if (!dup) member[id][k++] = wiki_tasks[id][w];
        }
    }

    /* tasks with a spawned member that has a monster def, their representative */
    for (uint32_t id = 0; id < NPC_LIMIT; id++) {
        if (!spawns[id] || !osrs_npc_has_def(id)) continue;
        for (int k = 0; k < 5 && member[id][k]; k++) {
            Task* t = &task_of_row[member[id][k] - 1];
            if (spawns[id] > t->rep_spawns) t->rep_spawns = spawns[id], t->rep = (int)id;
        }
    }

    /* Konar's areas: dense rows over the area ids some kept row names, row 0 none */
    Line* kl;
    int n_kl = read_tsv(dir, "konar_areas.tsv", &kl);
    int rect_first[AREA_ID_LIMIT], rect_n[AREA_ID_LIMIT] = {0}, rects[MAX_RECTS][6], n_rects = 0;
    char access[AREA_ID_LIMIT][160];
    for (int i = 0; i < n_kl; i++) {
        int aid = atoi(kl[i].f[0]);
        if (aid <= 0 || aid >= AREA_ID_LIMIT || kl[i].n != 4) die("konar_areas.tsv wants: area id, name, rects, access", kl[i].f[0]);
        char quest[2][64] = {"255, 0", "255, 0"};
        int n_quest = 0, stat = 0, level = 0;
        char* q = strdup(kl[i].f[3]);
        for (char* t; strcmp(kl[i].f[3], "-") && (t = strsep(&q, ","));) {
            char* c = strchr(t, ':');
            if (c && islower((unsigned char)t[0])) {
                *c = 0, stat = stat_of(t), level = atoi(c + 1);
                continue;
            }
            if (n_quest == 2) die("konar_areas.tsv access with more than 2 quests", kl[i].f[0]);
            if (c) *c = 0;
            if (c && strcmp(c + 1, "started")) die("konar_areas.tsv access status", c + 1);
            snprintf(quest[n_quest++], 64, "OSRS_QUEST_%s, OSRS_QUEST_%s", t, c ? "IN_PROGRESS" : "DONE");
        }
        snprintf(access[aid], sizeof(access[aid]), "{{%s}, {%s}}, %d, %d", quest[0], quest[1], stat, level);
        rect_first[aid] = n_rects;
        char* p = strdup(kl[i].f[2]);
        for (char* t; (t = strsep(&p, ","));) {
            if (n_rects == MAX_RECTS) die("too many konar rects", NULL);
            if (sscanf(t, "%d:%d:%d:%d:%d:%d", &rects[n_rects][0], &rects[n_rects][1], &rects[n_rects][2], &rects[n_rects][3], &rects[n_rects][4],
                       &rects[n_rects][5]) != 6)
                die("konar_areas.tsv rect", t);
            n_rects++, rect_n[aid]++;
        }
    }
    int dense_area[AREA_ID_LIMIT] = {0}, area_ids[MAX_AREAS], n_areas = 1, areas_dropped = 0, rows_arealess = 0;

    /* unlocks some in-world effect uses: a reachable unlock is listed (shown in the interface, list_position >= 0) */
#define VISIBLE(row) ((row) >= 0 && unlock_of_row[row] >= 0 && unlock_list[unlock_of_row[row]].tab >= 0)
#define LIST(row) (unlock_list[unlock_of_row[row]].listed = 1)
    qsort(assigns, (size_t)n_assigns, sizeof(Assign), assign_cmp);
    int dense_rows[MAX_TASKS + 1], n_dense = 0, kept = 0, boss_rows = 0, hidden_rows = 0;
    for (int i = 0; i < n_assigns; i++) {
        Assign* a = &assigns[i];
        if (a->task < 0 || a->task >= ROW_LIMIT || !is_task_row[a->task]) {
            boss_rows++;
            continue;
        }
        Task* t = &task_of_row[a->task];
        if (t->cache_id <= 0) continue;
        if (!t->rep_spawns) {
            fprintf(stderr, "gen_world_slayer: %s drops %s (no spawned member)\n", masters[a->master].name, t->name);
            continue;
        }
        if (a->unlock_row >= 0 && !VISIBLE(a->unlock_row)) {
            hidden_rows++;
            continue;
        }
        if (a->weight <= 0 || a->min <= 0 || a->max < a->min || a->max > 0xFFFF) die("bad weight or amounts", t->name);
        int had = a->n_areas, n = 0;
        for (int k = 0; k < a->n_areas; k++) {
            int aid = area_of_row[a->areas[k]];
            if (aid <= 0 || aid >= AREA_ID_LIMIT || !rect_n[aid]) {
                areas_dropped++;
                continue;
            }
            if (!dense_area[aid]) {
                if (n_areas == MAX_AREAS) die("more than 63 slayer areas", NULL);
                area_ids[n_areas] = aid, dense_area[aid] = n_areas++;
            }
            a->areas[n++] = dense_area[aid];
        }
        a->n_areas = n;
        if (had && !n) {
            rows_arealess++;
            continue;
        }
        if (a->unlock_row >= 0) LIST(a->unlock_row);
        if (t->dense < 0) {
            if (n_dense == MAX_TASKS) die("more than 255 tasks", NULL);
            t->dense = n_dense + 1;
            dense_rows[n_dense++] = a->task;
            if (VISIBLE(t->ext_row)) LIST(t->ext_row);
            if (VISIBLE(t->weight_row)) LIST(t->weight_row);
            if (VISIBLE(t->block_row)) LIST(t->block_row);
        }
        assigns[kept++] = *a;
    }
    n_assigns = kept;
    fprintf(stderr, "gen_world_slayer: %d boss task rows dropped, %d rows behind a hidden unlock dropped, %d task areas without rectangles, %d rows "
                    "left without an area dropped\n",
            boss_rows, hidden_rows, areas_dropped, rows_arealess);

    /* finishers */
    Line* fl;
    int n_fin = read_tsv(dir, "finishers.tsv", &fl);
    if (n_fin > MAX_FINISH) die("too many finishers", NULL);
    int* fin_of_npc = calloc(NPC_LIMIT, sizeof(int));
    int fin_kept[MAX_FINISH] = {0};
    int fin_obj[MAX_FINISH_OBJS], fin_after[MAX_FINISH_OBJS], fin_first[MAX_FINISH], fin_count[MAX_FINISH], n_fin_obj = 0;
    for (int f = 0; f < n_fin; f++) {
        Line* l = &fl[f];
        if (l->n != 8) die("finishers.tsv wants 8 fields", l->f[0]);
        char* p = strdup(l->f[7]);
        for (char* t; (t = strsep(&p, ","));) {
            int id = gv_find(&gv_npc, t);
            fin_of_npc[id] = f + 1;
            fin_kept[f] |= spawns[id] > 0;
        }
        fin_first[f] = n_fin_obj, fin_count[f] = 0;
        p = strdup(l->f[3]);
        for (char* t; (t = strsep(&p, ","));) {
            char* after = strchr(t, ':');
            if (!after) die("finishers.tsv item wants obj:after", t);
            *after++ = 0;
            if (n_fin_obj == MAX_FINISH_OBJS) die("too many finisher objs", NULL);
            fin_obj[n_fin_obj] = gv_find(&gv_obj, t);
            fin_after[n_fin_obj] = !strcmp(after, "=") ? fin_obj[n_fin_obj] : !strcmp(after, "-") ? NONE16 : gv_find(&gv_obj, after);
            n_fin_obj++, fin_count[f]++;
        }
        if (fin_kept[f]) {
            int u = unlock_of_bit[atoi(l->f[2])];
            if (u < 0 || unlock_list[u].tab < 0) die("finisher unlock bit names no listed unlock", l->f[2]);
            unlock_list[u].listed = 1;
        }
    }

    /* rewards.tsv: helm recipe, fixed-effect unlocks, shop requirements, costs */
    Line* rl;
    int n_rl = read_tsv(dir, "rewards.tsv", &rl);
    int helm_obj = -1, helm_parts[8], n_helm_parts = 0, helm_level = 0, unlock_helm = -1, unlock_superior = -1, unlock_broader = -1, cancel_cost = -1, block_cost = -1;
    int block_qp[BLOCK_SLOTS], n_block_qp = 0, key_obj = -1, chest_loc = -1, chest_pre = 0, check_obj[16], check_op[16], check_worn[16], n_check = 0;
    typedef struct {
        int obj, stat[MAX_REQ], level[MAX_REQ], n, unique;
    } ItemReq;
    ItemReq reqs[16];
    int n_reqs = 0;
    for (int i = 0; i < n_rl; i++) {
        Line* l = &rl[i];
        if (!strcmp(l->f[0], "helm")) {
            helm_obj = gv_find(&gv_obj, l->f[1]);
            char* p = strdup(l->f[2]);
            for (char* t; (t = strsep(&p, ","));) helm_parts[n_helm_parts++] = gv_find(&gv_obj, t);
            helm_level = atoi(l->f[3]);
        } else if (!strcmp(l->f[0], "unlock")) {
            int u = unlock_of_bit[atoi(l->f[1])];
            if (u < 0 || unlock_list[u].tab < 0) die("rewards.tsv unlock names no listed unlock", l->f[1]);
            unlock_list[u].listed = 1;
            if (!strcmp(l->f[2], "helm")) unlock_helm = u;
            else if (!strcmp(l->f[2], "superior")) unlock_superior = u;
            else if (!strcmp(l->f[2], "broader")) unlock_broader = u;
            else die("rewards.tsv unknown unlock effect", l->f[2]);
        } else if (!strcmp(l->f[0], "item")) {
            ItemReq* q = &reqs[n_reqs++];
            q->obj = gv_find(&gv_obj, l->f[1]), q->n = 0, q->unique = atoi(l->f[3]);
            char* p = strdup(l->f[2]);
            for (char* t; (t = strsep(&p, ","));) {
                char* lv = strchr(t, ':');
                *lv++ = 0;
                q->stat[q->n] = stat_of(t), q->level[q->n++] = atoi(lv);
            }
        } else if (!strcmp(l->f[0], "key")) {
            key_obj = gv_find(&gv_obj, l->f[1]);
        } else if (!strcmp(l->f[0], "chest")) {
            chest_loc = gv_find(&gv_loc, l->f[1]), chest_pre = atoi(l->f[2]);
        } else if (!strcmp(l->f[0], "check")) {
            char* p = strdup(l->f[1]);
            for (char* t; (t = strsep(&p, ","));) {
                if (n_check == 16) die("more than 16 check objs", t);
                ItemDef d = item_decode(cache_group_file(&objs, check_obj[n_check] = gv_find(&gv_obj, t)));
                check_op[n_check] = 0;
                for (int k = 0; k < 5; k++)
                    if (d.iops[k] && !strcmp(d.iops[k], "Check")) check_op[n_check] = k + 1;
                check_worn[n_check] = d.wearpos1 >= 0 ? atoi(l->f[2]) : 0;
                if (!check_op[n_check++]) die("check obj without a Check iop", t);
            }
        } else if (!strcmp(l->f[0], "cost")) {
            if (!strcmp(l->f[1], "cancel")) cancel_cost = atoi(l->f[2]);
            else if (!strcmp(l->f[1], "block")) block_cost = atoi(l->f[2]);
            else {
                char* p = strdup(l->f[2]);
                for (char* t; (t = strsep(&p, ","));) block_qp[n_block_qp++] = atoi(t);
            }
        } else die("rewards.tsv unknown row", l->f[0]);
    }
    if (helm_obj < 0 || n_helm_parts != 6 || unlock_helm < 0 || unlock_superior < 0 || unlock_broader < 0 || cancel_cost < 0 || block_cost < 0 || n_block_qp != BLOCK_SLOTS ||
        key_obj < 0 || chest_loc < 0 || !n_check)
        die("rewards.tsv incomplete", NULL);
    LocDef chest_def = loc_decode(cache_group_file(&locs, chest_loc));
    if (!chest_def.multi_count) die("brimstone chest is no multiloc", NULL);
    LocDef chest_closed = loc_decode(cache_group_file(&locs, loc_multi_id(&chest_def, 0)));
    int chest_unlock = 0, chest_check = 0, chest_placed = 0;
    for (int k = 0; k < 5; k++) {
        if (chest_closed.ops[k] && !strcmp(chest_closed.ops[k], "Unlock")) chest_unlock = k + 1;
        if (chest_closed.ops[k] && !strcmp(chest_closed.ops[k], "Check")) chest_check = k + 1;
    }
    for (uint32_t i = 0; i < world.loc_count; i++) chest_placed |= world.loc_def_cache_id[world.locs[i].def] == (uint32_t)chest_loc;
    if (!chest_unlock || !chest_check || !chest_placed) die("brimstone chest: closed view without Unlock and Check, or not placed in world.bin", NULL);
    ItemDef helm_def = item_decode(cache_group_file(&objs, helm_obj));
    int helm_disassemble = 0;
    for (int k = 0; k < 5; k++)
        if (helm_def.iops[k] && !strcmp(helm_def.iops[k], "Disassemble")) helm_disassemble = k + 1;
    if (!helm_disassemble) die("slayer helm without Disassemble", NULL);

    /* listed unlocks in interface order */
    int order[MAX_UNLOCKS], n_listed = 0;
    for (int u = 0; u < n_unlock; u++)
        if (unlock_list[u].listed) {
            if (n_listed == MAX_UNLOCKS) die("more than 64 listed unlocks", NULL);
            order[n_listed++] = u;
        }
    qsort(order, (size_t)n_listed, sizeof(int), unlock_cmp);
    for (int k = 0; k < n_listed; k++) unlock_list[order[k]].dense = k;
#define DENSE(row) (VISIBLE(row) ? unlock_list[unlock_of_row[row]].dense : NONE8)

    /* item rewards */
    CacheGroup enums = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_ENUM);
    int shop_k[16], shop_obj[16], qty_k[16], qty_v[16], cost_k[16], cost_v[16];
    int n_shop = enum_ints(&enums, ENUM_SHOP_OBJ, shop_k, shop_obj, 16), n_qty = enum_ints(&enums, ENUM_SHOP_QTY, qty_k, qty_v, 16),
        n_cost = enum_ints(&enums, ENUM_SHOP_COST, cost_k, cost_v, 16);

    /* superiors */
    Line* sl;
    int n_sup = read_tsv(dir, "superiors.tsv", &sl);
    int* sup_of_npc = malloc(NPC_LIMIT * sizeof(int));
    uint8_t* sup_wild = calloc(NPC_LIMIT, 1);
    for (int i = 0; i < NPC_LIMIT; i++) sup_of_npc[i] = NONE16;
    int sup_missing = 0;
    for (int s = 0; s < n_sup; s++) {
        Line* l = &sl[s];
        if (l->n != 3) die("superiors.tsv wants 3 fields", l->f[0]);
        int sup = gv_find(&gv_npc, l->f[0]), used = 0;
        char* p = strdup(l->f[1]);
        for (char* t; (t = strsep(&p, ","));) {
            int id = gv_find(&gv_npc, t);
            if (!spawns[id] || !osrs_npc_has_def((uint32_t)id)) continue;
            used = 1;
            sup_of_npc[id] = sup, sup_wild[id] = (uint8_t)atoi(l->f[2]);
        }
        if (used && !osrs_npc_has_def((uint32_t)sup)) {
            fprintf(stderr, "gen_world_slayer: superior %s has no monster def\n", l->f[0]);
            sup_missing++;
        }
    }
    if (sup_missing) die("superiors without a monster def: add them to the npc defs (dump_world_npc_cache)", NULL);

    Line* gl;
    int n_gear = read_tsv(dir, "gear.tsv", &gl);
    int gear_of_task[1024] = {0};

    FILE* out = fopen(argv[4], "w");
    if (!out) die("cannot write", argv[4]);
    fprintf(out, "/* Generated by ocean/osrs/tools/gen_world_slayer.c from the live cache, world.bin and ocean/osrs/tools/slayer. Do not edit. */\n");
    fprintf(out, "#ifndef OSRS_WORLD_SLAYER_GENERATED_H\n#define OSRS_WORLD_SLAYER_GENERATED_H\n\n");
    fprintf(out, "#define WORLD_SLAYER_TASK_COUNT %d\n#define WORLD_SLAYER_MASTER_COUNT %d\n#define WORLD_SLAYER_ASSIGN_COUNT %d\n", n_dense + 1, n_masters, n_assigns);
    fprintf(out, "#define WORLD_SLAYER_GEAR_COUNT %d\n#define WORLD_SLAYER_NPC_DEF_COUNT %d\n#define WORLD_SLAYER_UNLOCK_COUNT %d\n", n_gear + 1,
            OSRS_NPC_DEF_COUNT, n_listed);
    fprintf(out, "#define WORLD_SLAYER_ITEM_COUNT %d\n#define WORLD_SLAYER_FINISH_COUNT %d\n", n_shop, n_fin + 1);
    fprintf(out, "#define WORLD_SLAYER_UNLOCK_HELM %d\n#define WORLD_SLAYER_UNLOCK_SUPERIOR %d\n#define WORLD_SLAYER_UNLOCK_BROADER %d\n",
            unlock_list[unlock_helm].dense, unlock_list[unlock_superior].dense, unlock_list[unlock_broader].dense);
    fprintf(out, "#define WORLD_SLAYER_CANCEL_COST %d\n#define WORLD_SLAYER_BLOCK_COST %d\n#define WORLD_SLAYER_KEY_OBJ %d\n", cancel_cost, block_cost, key_obj);
    fprintf(out, "#define WORLD_SLAYER_HELM_OBJ %d\n#define WORLD_SLAYER_HELM_LEVEL %d\n#define WORLD_SLAYER_HELM_DISASSEMBLE %d\n", helm_obj, helm_level,
            helm_disassemble);
    fprintf(out, "static const uint16_t WORLD_SLAYER_HELM_PARTS[%d] = {", n_helm_parts);
    for (int k = 0; k < n_helm_parts; k++) fprintf(out, "%s%d", k ? ", " : "", helm_parts[k]);
    fprintf(out, "};\nstatic const uint16_t WORLD_SLAYER_BLOCK_QP[%d] = {", BLOCK_SLOTS);
    for (int k = 0; k < BLOCK_SLOTS; k++) fprintf(out, "%s%d", k ? ", " : "", block_qp[k]);
    fprintf(out, "};\n\n");

    Line* quests;
    int n_quests = read_tsv(dir, "quests.tsv", &quests);
    for (int i = 0; i < n_quests; i++) {
        Line* l = &quests[i];
        if (l->n != 3 || (strcmp(l->f[2], "done") && strcmp(l->f[2], "started"))) die("quests.tsv wants: task, quest, done|started", l->f[0]);
        int d = 0;
        while (d < n_dense && strcmp(task_of_row[dense_rows[d]].name, l->f[0])) d++;
        if (d == n_dense) die("quests.tsv names no kept task", l->f[0]);
        task_of_row[dense_rows[d]].quest = l->f[1], task_of_row[dense_rows[d]].quest_started = l->f[2][0] == 's';
    }
    fprintf(out, "/* cache task id, representative npc, min combat, all (stat, level) x2, any (stat, level) x2, extension unlock, additive, min, max,\n"
                 "   weighting unlock, weight, block unlock (unlocks: WORLD_SLAYER_UNLOCKS rows, 255 none), quest needed (255 none), its least status */\n");
    fprintf(out, "static const WorldSlayerTask WORLD_SLAYER_TASKS[%d] = {\n    {0, 0, 0, 0, {0, 0}, {0, 0}, 0, {0, 0}, {0, 0}, 255, 0, 0, 0, 255, 0, 255, 255, 0},\n",
            n_dense + 1);
    for (int d = 0; d < n_dense; d++) {
        Task* t = &task_of_row[dense_rows[d]];
        char quest[96] = "255, 0";
        if (t->quest) snprintf(quest, sizeof(quest), "OSRS_QUEST_%s, %s", t->quest, t->quest_started ? "OSRS_QUEST_IN_PROGRESS" : "OSRS_QUEST_DONE");
        fprintf(out, "    {%d, %d, %d, %d, {%d, %d}, {%d, %d}, %d, {%d, %d}, {%d, %d}, %d, %d, %d, %d, %d, %d, %d, %s}, /* %s */\n", t->cache_id, t->rep, t->min_combat,
                t->all_n, t->all_stat[0], t->all_stat[1], t->all_level[0], t->all_level[1], t->any_n, t->any_stat[0], t->any_stat[1], t->any_level[0],
                t->any_level[1], DENSE(t->ext_row), t->ext_add, VISIBLE(t->ext_row) ? t->ext_min : 0, VISIBLE(t->ext_row) ? t->ext_max : 0,
                DENSE(t->weight_row), VISIBLE(t->weight_row) ? t->weight : 0, DENSE(t->block_row), quest, t->name);
    }
    fprintf(out, "};\n\n/* npcs (world.bin spawn types), Assignment op, Rewards op, slayer level, combat level, points per task, kind, first assign, assign count */\n");
    fprintf(out, "static const WorldSlayerMaster WORLD_SLAYER_MASTERS[%d] = {\n", n_masters);
    for (int m = 0; m < n_masters; m++) {
        int first = -1, count = 0;
        for (int i = 0; i < n_assigns; i++)
            if (assigns[i].master == m) first = first < 0 ? i : first, count++;
        if (!count) die("master assigns nothing", masters[m].name);
        static const char* const KIND[] = {"WORLD_SLAYER_STANDARD", "WORLD_SLAYER_TURAEL", "WORLD_SLAYER_WILDERNESS", "WORLD_SLAYER_KONAR"};
        fprintf(out, "    {{%d, %d}, %d, %d, %d, %d, %d, %s, %d, %d, %d}, /* %s */\n", masters[m].npc[0], masters[m].npc[1], masters[m].op,
                masters[m].rewards_op, masters[m].slayer_level, masters[m].combat_level, masters[m].points, KIND[masters[m].kind], masters[m].ap_range, first,
                count, masters[m].name);
    }
    fprintf(out, "};\n\n/* task, weight, min amount, max amount, unlock it needs (WORLD_SLAYER_UNLOCKS row, 255 none), first and count of its areas in\n"
                 "   WORLD_SLAYER_ASSIGN_AREAS (count 0: anywhere) */\n");
    fprintf(out, "static const WorldSlayerAssign WORLD_SLAYER_ASSIGNS[%d] = {\n", n_assigns);
    int area_list[4096], n_area_list = 0;
    for (int i = 0; i < n_assigns; i++) {
        Task* t = &task_of_row[assigns[i].task];
        fprintf(out, "    {%d, %d, %d, %d, %d, %d, %d}, /* %s: %s */\n", t->dense, assigns[i].weight, assigns[i].min, assigns[i].max, DENSE(assigns[i].unlock_row),
                n_area_list, assigns[i].n_areas, masters[assigns[i].master].name, t->name);
        for (int k = 0; k < assigns[i].n_areas; k++) area_list[n_area_list++] = assigns[i].areas[k];
    }
    fprintf(out, "};\n\n/* WORLD_SLAYER_AREAS rows of each assign row's areas */\nstatic const uint8_t WORLD_SLAYER_ASSIGN_AREAS[%d] = {", n_area_list ? n_area_list : 1);
    for (int k = 0; k < n_area_list; k++) fprintf(out, "%s%s%d", k ? "," : "", k % 24 ? " " : "\n    ", area_list[k]);
    if (!n_area_list) fprintf(out, "0");
    fprintf(out, "\n};\n\n/* Konar's task areas: cache slayer_area id, first rect, rect count, the access its location roll needs: (quest, least status) x2 (255\n"
                 "   none), stat and base level; row 0 none */\n");
    fprintf(out, "#define WORLD_SLAYER_AREA_COUNT %d\nstatic const WorldSlayerArea WORLD_SLAYER_AREAS[%d] = {\n    {0, 0, 0, {{255, 0}, {255, 0}}, 0, 0},\n",
            n_areas, n_areas);
    int area_rect[MAX_RECTS][6], n_area_rect = 0;
    for (int d = 1; d < n_areas; d++) {
        fprintf(out, "    {%d, %d, %d, %s},\n", area_ids[d], n_area_rect, rect_n[area_ids[d]], access[area_ids[d]]);
        for (int k = 0; k < rect_n[area_ids[d]]; k++) memcpy(area_rect[n_area_rect++], rects[rect_first[area_ids[d]] + k], sizeof(area_rect[0]));
    }
    fprintf(out, "};\n\n/* x0, y0, x1, y1, plane0, plane1 */\nstatic const WorldSlayerRect WORLD_SLAYER_RECTS[%d] = {\n", n_area_rect ? n_area_rect : 1);
    for (int k = 0; k < n_area_rect; k++)
        fprintf(out, "    {%d, %d, %d, %d, %d, %d},\n", area_rect[k][0], area_rect[k][1], area_rect[k][2], area_rect[k][3], area_rect[k][4], area_rect[k][5]);
    if (!n_area_rect) fprintf(out, "    {0, 0, 0, 0, 0, 0},\n");

    fprintf(out, "};\n\n/* Rewards interface unlocks in interface order: cache bit, point cost, icon obj */\n");
    fprintf(out, "static const WorldSlayerUnlock WORLD_SLAYER_UNLOCKS[%d] = {\n", n_listed);
    for (int k = 0; k < n_listed; k++) {
        const Unlock* u = &unlock_list[order[k]];
        fprintf(out, "    {%d, %d, %d}, /* %s */\n", u->bit, u->cost, u->icon, u->name);
    }
    fprintf(out, "};\n\n/* Rewards interface items (cache enums 840-842): obj, quantity, point cost, requirements (stat, level) x2, one owned at a time */\n");
    fprintf(out, "static const WorldSlayerItem WORLD_SLAYER_ITEMS[%d] = {\n", n_shop);
    for (int s = 0; s < n_shop; s++) {
        if (shop_k[s] != s) die("enum 840 keys are not 0..n-1", NULL);
        int obj = shop_obj[s], qty = 1, cost = -1;
        for (int k = 0; k < n_qty; k++)
            if (qty_k[k] == obj) qty = qty_v[k];
        for (int k = 0; k < n_cost; k++)
            if (cost_k[k] == obj) cost = cost_v[k];
        if (cost <= 0) die("item reward without a cost", gameval_name(&gv_obj, obj));
        ItemReq q = {obj, {0, 0}, {0, 0}, 0, 0};
        for (int k = 0; k < n_reqs; k++)
            if (reqs[k].obj == obj) q = reqs[k];
        fprintf(out, "    {%d, %d, %d, {%d, %d}, {%d, %d}, %d}, /* %s */\n", obj, qty, cost, q.stat[0], q.stat[1], q.level[0], q.level[1], q.unique,
                gameval_name(&gv_obj, obj));
    }
    fprintf(out, "};\n\n/* Finishers: hitpoints threshold, unlock (WORLD_SLAYER_UNLOCKS row, 255 none), wasted early, first finishing obj, obj count, auto worn obj,\n"
                 "   bypass worn obj (65535 none) */\n");
    fprintf(out, "static const WorldSlayerFinisher WORLD_SLAYER_FINISHERS[%d] = {\n    {0, 255, 0, 0, 0, 65535, 65535},\n", n_fin + 1);
    for (int f = 0; f < n_fin; f++) {
        Line* l = &fl[f];
        int u = unlock_of_bit[atoi(l->f[2])];
        fprintf(out, "    {%s, %d, %s, %d, %d, %d, %d}, /* task %s */\n", l->f[1], fin_kept[f] ? unlock_list[u].dense : NONE8, l->f[6], fin_first[f], fin_count[f],
                strcmp(l->f[4], "-") ? gv_find(&gv_obj, l->f[4]) : NONE16, strcmp(l->f[5], "-") ? gv_find(&gv_obj, l->f[5]) : NONE16, l->f[0]);
    }
    fprintf(out, "};\n\n/* finishing obj, the obj it leaves (itself kept, 65535 spent) */\nstatic const WorldSlayerFinishObj WORLD_SLAYER_FINISH_OBJS[%d] = {\n",
            n_fin_obj);
    for (int k = 0; k < n_fin_obj; k++) fprintf(out, "    {%d, %d}, /* %s */\n", fin_obj[k], fin_after[k], gameval_name(&gv_obj, fin_obj[k]));

    fprintf(out, "};\n\n/* protect obj, protect groups, fixed hit, max hit, hitpoints percent, flags, drains in percent (WORLD_SLAYER_DRAIN_SKILLS) */\n");
    fprintf(out, "static const WorldSlayerGear WORLD_SLAYER_GEAR[%d] = {\n    {0, 0, 0, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0}},\n", n_gear + 1);
    for (int g = 0; g < n_gear; g++) {
        Line* l = &gl[g];
        if (l->n != 6 + DRAINS) die("gear.tsv wants 13 fields", l->f[0]);
        int id = atoi(l->f[0]);
        if (id <= 0 || id >= 1024 || task_of_id[id] < 0) die("gear.tsv task id names no task", l->f[0]);
        gear_of_task[id] = g + 1;
        int obj = NONE16, groups = 0;
        char* p = strdup(l->f[1]);
        for (char* t; (t = strsep(&p, ","));) {
            if (!strcmp(t, "helm")) groups |= 1;
            else if (!strcmp(t, "mirror")) groups |= 2;
            else if (obj != NONE16) die("gear.tsv: one protect obj per task", l->f[0]);
            else obj = gv_find(&gv_obj, t);
        }
        int flags = 0;
        p = strdup(l->f[5]);
        for (char* t; (t = strsep(&p, ","));) {
            if (!strcmp(t, "pierce")) flags |= 1;
            else if (!strcmp(t, "guaranteed")) flags |= 2;
            else if (!strcmp(t, "first")) flags |= 4;
            else if (strcmp(t, "-")) die("gear.tsv flag", t);
        }
        fprintf(out, "    {%d, %d, %s, %s, %s, %d, {", obj, groups, l->f[2], l->f[3], l->f[4], flags);
        for (int k = 0; k < DRAINS; k++) fprintf(out, "%s%s", k ? ", " : "", l->f[6 + k]);
        fprintf(out, "}}, /* %s */\n", task_of_row[task_of_id[id]].name);
    }

    fprintf(out, "};\n\n/* Per OSRS_NPC_DEFS row: dense tasks it counts for (0 none), slayer level to wound it, slayer xp in tenths, gear rule (0 none),\n"
                 "   finisher (0 none), superior npc (65535 none) and whether it appears on a Wilderness task. */\n");
    fprintf(out, "static const uint8_t WORLD_SLAYER_DEF_TASK[%d][%d] = {\n", OSRS_NPC_DEF_COUNT, MAX_DEF_TASKS);
    int* def_level = calloc(OSRS_NPC_DEF_COUNT, sizeof(int));
    int* def_gear = calloc(OSRS_NPC_DEF_COUNT, sizeof(int));
    int members = 0, gated = 0, finishing = 0, superiors = 0;
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++) {
        int id = OSRS_NPC_DEFS[d].npc_id, dense[MAX_DEF_TASKS] = {0, 0}, n = 0;
        def_level[d] = wiki_level[id];
        for (int k = 0; k < 5 && member[id][k]; k++) {
            Task* t = &task_of_row[member[id][k] - 1];
            if (!wiki_level[id] && t->slayer_level > def_level[d]) def_level[d] = t->slayer_level;
            if (gear_of_task[t->cache_id]) def_gear[d] = gear_of_task[t->cache_id];
            if (t->dense < 0) continue;
            if (n == MAX_DEF_TASKS) die("npc counts for more than 2 assigned tasks", gameval_name(&gv_npc, id));
            dense[n++] = t->dense;
        }
        if (!def_level[d]) def_level[d] = 1;
        members += n > 0, gated += def_level[d] > 1, finishing += fin_of_npc[id] > 0, superiors += sup_of_npc[id] != NONE16;
        fprintf(out, "%s{%d, %d},%s", d % 12 ? "" : "    ", dense[0], dense[1], d % 12 == 11 || d == OSRS_NPC_DEF_COUNT - 1 ? "\n" : " ");
    }
    fprintf(out, "};\n\nstatic const uint8_t WORLD_SLAYER_DEF_LEVEL[%d] = {\n", OSRS_NPC_DEF_COUNT);
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++) {
        if (def_level[d] > 255) die("slayer level past 255", NULL);
        fprintf(out, "%s%d,%s", d % 24 ? "" : "    ", def_level[d], d % 24 == 23 || d == OSRS_NPC_DEF_COUNT - 1 ? "\n" : " ");
    }
    fprintf(out, "};\n\nstatic const uint32_t WORLD_SLAYER_DEF_XP[%d] = {\n", OSRS_NPC_DEF_COUNT);
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++) {
        int id = OSRS_NPC_DEFS[d].npc_id;
        int xp = wiki_xp[id] ? wiki_xp[id] : wiki_hp[id] ? wiki_hp[id] * 10 : OSRS_NPC_DEFS[d].hp * 10;
        fprintf(out, "%s%d,%s", d % 16 ? "" : "    ", xp, d % 16 == 15 || d == OSRS_NPC_DEF_COUNT - 1 ? "\n" : " ");
    }
    fprintf(out, "};\n\nstatic const uint8_t WORLD_SLAYER_DEF_GEAR[%d] = {\n", OSRS_NPC_DEF_COUNT);
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++)
        fprintf(out, "%s%d,%s", d % 32 ? "" : "    ", def_gear[d], d % 32 == 31 || d == OSRS_NPC_DEF_COUNT - 1 ? "\n" : " ");
    fprintf(out, "};\n\nstatic const uint8_t WORLD_SLAYER_DEF_FINISH[%d] = {\n", OSRS_NPC_DEF_COUNT);
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++)
        fprintf(out, "%s%d,%s", d % 32 ? "" : "    ", fin_of_npc[OSRS_NPC_DEFS[d].npc_id], d % 32 == 31 || d == OSRS_NPC_DEF_COUNT - 1 ? "\n" : " ");
    fprintf(out, "};\n\nstatic const WorldSlayerSuperior WORLD_SLAYER_DEF_SUPERIOR[%d] = {\n", OSRS_NPC_DEF_COUNT);
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++) {
        int id = OSRS_NPC_DEFS[d].npc_id;
        fprintf(out, "%s{%d, %d},%s", d % 12 ? "" : "    ", sup_of_npc[id], sup_wild[id], d % 12 == 11 || d == OSRS_NPC_DEF_COUNT - 1 ? "\n" : " ");
    }
    fprintf(out, "};\n\n");

    /* obj groups */
    const char* group_name[] = {"WORLD_SLAYER_HELM_OBJS", "WORLD_SLAYER_MIRROR_OBJS", "WORLD_SLAYER_MASK_OBJS", "WORLD_SLAYER_IMBUED_OBJS"};
    for (int g = 0; g < 4; g++) {
        int ids[256], n = 0;
        for (int i = 0; i < gv_obj.limit; i++) {
            const char* s = gv_obj.names[i];
            if (!s) continue;
            int helm = starts(s, "slayer_helm") || starts(s, "sw_slayer_helm") || starts(s, "pvpa_slayer_helm");
            int mask = starts(s, "harmless_black_mask") || starts(s, "nzone_black_mask") || starts(s, "sw_black_mask") || starts(s, "pvpa_black_mask");
            int in = g == 0 ? helm
                   : g == 1 ? !strcmp(s, "slayer_mirror_shield") || !strcmp(s, "v_shield") || !strcmp(s, "vikingexile_v_shield")
                   : g == 2 ? helm || mask
                            : (mask && !starts(s, "harmless_")) || (helm && strstr(s, "slayer_helm_i") != NULL);
            if (!in) continue;
            if (n == 256) die("obj group past 256", group_name[g]);
            ids[n++] = i;
        }
        fprintf(out, "#define %s_COUNT %d\nstatic const uint16_t %s[%d] = {", group_name[g], n, group_name[g], n);
        for (int k = 0; k < n; k++) fprintf(out, "%s%s%d", k ? "," : "", k % 16 ? " " : "\n    ", ids[k]);
        fprintf(out, "\n};\n\n");
    }
    fprintf(out, "#define WORLD_SLAYER_CHEST_LOC %d\n#define WORLD_SLAYER_CHEST_UNLOCK %d\n#define WORLD_SLAYER_CHEST_CHECK %d\n#define WORLD_SLAYER_CHEST_PRE %d\n"
                 "#define WORLD_SLAYER_CHEST_SEQ %d\n",
            chest_loc, chest_unlock, chest_check, chest_pre, gv_find(&gv_seq, "human_openchest"));
    fprintf(out, "#define WORLD_SLAYER_CHECK_COUNT %d\n/* obj, its Check iop, its Check worn op (0 none) */\nstatic const uint16_t WORLD_SLAYER_CHECKS[%d][3] = {",
            n_check, n_check);
    for (int k = 0; k < n_check; k++) fprintf(out, "%s{%d, %d, %d}", k ? ", " : "", check_obj[k], check_op[k], check_worn[k]);
    fprintf(out, "};\n\n");

    /* brimstone_chest.tsv: pre, main, fish rows and the lure row */
    Line* bl;
    int n_bl = read_tsv(dir, "brimstone_chest.tsv", &bl), totals[2] = {0, 0}, counts[3] = {0, 0, 0}, lure = -1;
    const char* kinds[3] = {"pre", "main", "fish"};
    const char* loot_tables[3] = {"WORLD_SLAYER_CHEST_PRE_ROWS", "WORLD_SLAYER_CHEST_MAIN", "WORLD_SLAYER_CHEST_FISH"};
    for (int i = 0; i < n_bl; i++) lure = !strcmp(bl[i].f[0], "lure") ? i : lure;
    if (lure < 0) die("brimstone_chest.tsv without a lure row", NULL);
    fprintf(out, "/* obj (0xFFFF: the fish roll), weight (fish: the roll's denominator; lure: the step), min, max, Fishing level, lure */\n");
    for (int t = 0; t < 3; t++) {
        for (int i = 0; i < n_bl; i++) counts[t] += !strcmp(bl[i].f[0], kinds[t]);
        fprintf(out, "#define %s_COUNT %d\nstatic const WorldSlayerLoot %s[%d] = {\n", loot_tables[t], counts[t], loot_tables[t], counts[t]);
        for (int i = 0; i < n_bl; i++) {
            Line* l = &bl[i];
            if (strcmp(l->f[0], kinds[t])) continue;
            if (l->n != (t == 2 ? 7 : 5)) die("brimstone_chest.tsv row has the wrong field count", l->f[1]);
            int fish_roll = t == 1 && !strcmp(l->f[1], "fish");
            if (t < 2) totals[t] += atoi(l->f[2]);
            fprintf(out, "    {%d, %s, %s, %s, %s, %d}, /* %s */\n", fish_roll ? NONE16 : gv_find(&gv_obj, l->f[1]), l->f[2], l->f[3], l->f[4],
                    t == 2 ? l->f[5] : "0", t == 2 && !strcmp(l->f[6], "lure"), l->f[1]);
        }
        fprintf(out, "};\n");
    }
    fprintf(out, "#define WORLD_SLAYER_CHEST_PRE_TOTAL %d\n#define WORLD_SLAYER_CHEST_MAIN_TOTAL %d\n", totals[0], totals[1]);
    fprintf(out, "static const WorldSlayerLoot WORLD_SLAYER_CHEST_LURE = {%d, %s, %s, %s, 0, 0};\n\n", gv_find(&gv_obj, bl[lure].f[1]), bl[lure].f[2],
            bl[lure].f[3], bl[lure].f[4]);
    fprintf(out, "#endif\n");
    fclose(out);
    fprintf(stderr, "gen_world_slayer: %d tasks, %d masters, %d assigns, %d unlocks, %d items, %d gear rules, %d member defs, %d level-gated defs, "
                    "%d finishing defs, %d defs with a superior\n",
            n_dense, n_masters, n_assigns, n_listed, n_shop, n_gear, members, gated, finishing, superiors);
    return 0;
}
