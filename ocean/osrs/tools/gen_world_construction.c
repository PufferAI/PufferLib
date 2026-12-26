/* Construction tables of the open world: rooms (dbtable poh_room), their hotspot slots (poh_hotspot) and build options (furniture),
 * the hotspot locs of each room template (basic wood style, region 29,110 plane 0 of the live cache, room chunk at source_offset),
 * built locs and experience from ocean/osrs/tools/construction/furniture.tsv, sawmill planks and nails from planks.tsv and nails.tsv,
 * and the loc defs of every built loc for the world.bin loader (world.bin bakes only placed locs).
 *
 * A template loc with a Build op is a door hotspot (gameval poh_hotspot_door*) or hotspot slot k of its room, k the last number of its gameval
 * (poh_parlour_4_side is slot 4 of the parlour, the room's 4th poh_room hotspot). Rooms restricted to the dungeon (floor_restriction 1) are left
 * out, so are rooms whose template is off the basic wood squares (29,110 and 29,111) or that hold a Build loc naming no slot (printed). Options hidden in the build menu are left out. An option without a furniture.tsv row is listed but never buildable. */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/cache/osrs_cache_dbrow.h"
#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_scene_bake.h"

enum { STAT_CONSTRUCTION = 22, TEMPLATE_RX = 29, TEMPLATE_RY = 110, TEMPLATE_PLANE = 0, MAX = 1024 };

static void fail(const char* what, const char* detail) {
    fprintf(stderr, "gen_world_construction: %s %s\n", what, detail);
    exit(1);
}

static int gv_find(const GamevalTable* t, const char* name) {
    for (int i = 0; i < t->limit; i++)
        if (t->names[i] && !strcmp(t->names[i], name)) return i;
    fail("no gameval", name);
    return -1;
}

static int col(const GamevalDbTable* t, const char* name) {
    for (int i = 0; i < t->column_count; i++)
        if (!strcmp(t->columns[i], name)) return i;
    fail("no column", name);
    return -1;
}

typedef struct {
    char* cols[8];
    int n;
} Row;

static int read_tsv(const char* dir, const char* name, Row* rows, int cap) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE* f = fopen(path, "r");
    if (!f) fail("cannot open", path);
    char line[8192];
    int n = 0, header = 1;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        if (line[0] == '#' || !line[0]) continue;
        if (header) {
            header = 0;
            continue;
        }
        if (n == cap) fail("too many rows in", name);
        Row* r = &rows[n++];
        r->n = 0;
        for (char* p = strdup(line);;) {
            r->cols[r->n++] = p;
            char* tab = strchr(p, '\t');
            if (!tab) break;
            *tab = 0;
            p = tab + 1;
        }
    }
    fclose(f);
    return n;
}

typedef struct {
    int row, obj, level, skill2, level2, xp, mat_first, mat_n, built_first, built_n, supported;
} Opt;

typedef struct {
    int obj, qty;
} Mat;

typedef struct {
    int hotspot_loc, loc;
} Built;

typedef struct {
    int row, cost, obj, level, sx, sy, outdoor, slot_first, slot_n;
} Room;

typedef struct {
    int row, opt_first, opt_n;
} Hotspot;

static Opt opts[MAX];
static int opt_n;
static Mat mats[MAX];
static int mat_n;
static Built built[MAX];
static int built_n;
static Room rooms[64];
static int room_n;
static Hotspot hotspots[MAX];
static int hotspot_n;
static int room_slots[MAX];
static int room_slot_n;
static int opt_list[MAX];
static int opt_list_n;
static int ext_locs[MAX];
static int ext_n;

static DbRow* rows_of;
static int* row_table;
static int row_limit;

static const DbRow* dbrow(int id) {
    if (id < 0 || id >= row_limit || row_table[id] < 0) {
        fprintf(stderr, "gen_world_construction: no dbrow %d\n", id);
        exit(1);
    }
    return &rows_of[id];
}

static int last_number(const char* name) {
    int k = -1;
    for (const char* p = name; *p; p++)
        if (*p == '_' && isdigit((unsigned char)p[1])) {
            const char* q = p + 1;
            while (isdigit((unsigned char)*q)) q++;
            if (!*q || *q == '_') k = atoi(p + 1);
        }
    return k;
}

static int has_build(const LocDef* d) {
    for (int k = 0; k < 5; k++)
        if (d->ops[k] && !strcmp(d->ops[k], "Build")) return 1;
    return 0;
}

static void ext_add(int loc) {
    for (int i = 0; i < ext_n; i++)
        if (ext_locs[i] == loc) return;
    ext_locs[ext_n++] = loc;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <cache_dir> <construction_dir> <out.h>\n", argv[0]);
        return 1;
    }
    OsrsCache* cache = osrs_cache_open(argv[1]);
    GamevalTable gv_obj = gameval_load(cache, GAMEVAL_ITEMS), gv_loc = gameval_load(cache, GAMEVAL_OBJECTS);
    GamevalTable gv_npc = gameval_load(cache, GAMEVAL_NPCS), gv_row = gameval_load(cache, GAMEVAL_DBROWS);
    Defs defs = {.cache = cache};

    int table_limit;
    GamevalDbTable* tables = gameval_load_dbtables(cache, &table_limit);
    int t_room = -1, t_hotspot = -1, t_furn = -1;
    for (int i = 0; i < table_limit; i++) {
        if (!tables[i].name) continue;
        if (!strcmp(tables[i].name, "poh_room")) t_room = i;
        if (!strcmp(tables[i].name, "poh_hotspot")) t_hotspot = i;
        if (!strcmp(tables[i].name, "furniture")) t_furn = i;
    }
    if (t_room < 0 || t_hotspot < 0 || t_furn < 0) fail("missing dbtable", "poh_room, poh_hotspot or furniture");
    CacheGroup table_files = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_DBTABLE);
    DbRow tdef_room = db_table_decode(cache_group_file(&table_files, t_room));
    DbRow tdef_furn = db_table_decode(cache_group_file(&table_files, t_furn));
    DbRow tdef_hot = db_table_decode(cache_group_file(&table_files, t_hotspot));
    const GamevalDbTable *gr = &tables[t_room], *gh = &tables[t_hotspot], *gf = &tables[t_furn];
    int c_cost = col(gr, "cost"), c_rlevel = col(gr, "level_requirement"), c_offset = col(gr, "source_offset"), c_hot = col(gr, "hotspot"),
        c_floor = col(gr, "floor_restriction"), c_roof = col(gr, "has_roof"), c_robj = col(gr, "room_obj"), c_rtype = col(gr, "room_type");
    int c_build = col(gh, "builddata");
    int c_model = col(gf, "model_obj"), c_mat = col(gf, "material_cost"), c_flevel = col(gf, "level_requirement"),
        c_hidden = col(gf, "hidden_in_build_menu");

    CacheGroup rows = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_DBROW);
    row_limit = rows.file_ids[rows.file_count - 1] + 1;
    rows_of = calloc((size_t)row_limit, sizeof(DbRow));
    row_table = malloc(sizeof(int) * (size_t)row_limit);
    for (int i = 0; i < row_limit; i++) row_table[i] = -1;
    for (int i = 0; i < rows.file_count; i++) {
        DbRow r = db_row_decode(&rows.files[i]);
        if (r.table != t_room && r.table != t_hotspot && r.table != t_furn) continue;
        rows_of[rows.file_ids[i]] = r;
        row_table[rows.file_ids[i]] = r.table;
    }

    static Row tsv[MAX];
    int n = read_tsv(argv[2], "furniture.tsv", tsv, MAX);
    MapGrid g = map_load(cache, TEMPLATE_RX, TEMPLATE_RY, TEMPLATE_RX, TEMPLATE_RY + 1);
    int door_locs[2] = {gv_find(&gv_loc, "poh_hotspot_doorl_rimmington"), gv_find(&gv_loc, "poh_hotspot_doorr_rimmington")};
    int any_nails = gv_find(&gv_obj, "any_nails");

    for (int id = 0; id < row_limit; id++) {
        if (row_table[id] != t_room) continue;
        const DbRow* r = &rows_of[id];
        int type = (int)db_column_int(r, &tdef_room, c_rtype, -1);
        int floor = (int)db_column_int(r, &tdef_room, c_floor, 0);
        if (type < 1 || floor == 1) continue;
        const DbColumn* off = db_column(r, &tdef_room, c_offset);
        if (off->ints[0] < 0 || off->ints[0] + 8 > 64 || off->ints[1] < 0 || off->ints[1] + 8 > 128 || (off->ints[0] & 7) || (off->ints[1] & 7)) {
            printf("gen_world_construction: room %s template offset %lld,%lld is off the basic wood squares, left out\n", gameval_name(&gv_row, id),
                   (long long)off->ints[0], (long long)off->ints[1]);
            continue;
        }
        const char* odd = NULL;
        for (int i = 0; i < g.loc_count && !odd; i++) {
            const MapLoc* l = &g.locs[i];
            if (l->plane != TEMPLATE_PLANE || l->x < off->ints[0] || l->x >= off->ints[0] + 8 || l->y < off->ints[1] || l->y >= off->ints[1] + 8) continue;
            int k = last_number(gameval_name(&gv_loc, l->id));
            if (has_build(defs_loc(&defs, l->id)) && l->id != door_locs[0] && l->id != door_locs[1] && (k < 1 || k > db_column(r, &tdef_room, c_hot)->field_count))
                odd = gameval_name(&gv_loc, l->id);
        }
        if (odd) {
            printf("gen_world_construction: room %s has template hotspot %s that names no slot, left out\n", gameval_name(&gv_row, id), odd);
            continue;
        }
        const DbColumn* lv = db_column(r, &tdef_room, c_rlevel);
        if (lv->ints[0] != STAT_CONSTRUCTION) fail("room level is not Construction", gameval_name(&gv_row, id));
        Room* m = &rooms[room_n++];
        *m = (Room){id, (int)db_column_int(r, &tdef_room, c_cost, -1), (int)db_column_int(r, &tdef_room, c_robj, -1), (int)lv->ints[1],
                    (int)off->ints[0], (int)off->ints[1], !db_column_int(r, &tdef_room, c_roof, 1), room_slot_n, 0};
        const DbColumn* hs = db_column(r, &tdef_room, c_hot);
        for (int k = 0; k < hs->field_count; k++) {
            int h = -1;
            for (int j = 0; j < hotspot_n; j++)
                if (hotspots[j].row == hs->ints[k]) h = j;
            if (h < 0) {
                h = hotspot_n++;
                hotspots[h] = (Hotspot){(int)hs->ints[k], opt_list_n, 0};
                const DbColumn* bd = db_column(dbrow((int)hs->ints[k]), &tdef_hot, c_build);
                for (int b = 0; b < bd->field_count; b++) {
                    int fr = (int)bd->ints[b];
                    const DbRow* f = dbrow(fr);
                    if (db_column_int(f, &tdef_furn, c_hidden, 0)) continue;
                    int o = -1;
                    for (int j = 0; j < opt_n; j++)
                        if (opts[j].row == fr) o = j;
                    if (o < 0) {
                        o = opt_n++;
                        Opt* p = &opts[o];
                        *p = (Opt){fr, (int)db_column_int(f, &tdef_furn, c_model, -1), 0, -1, 0, 0, mat_n, 0, built_n, 0, 0};
                        const DbColumn* fl = db_column(f, &tdef_furn, c_flevel);
                        for (int j = 0; j < fl->field_count; j++) {
                            if (fl->ints[2 * j] == STAT_CONSTRUCTION) p->level = (int)fl->ints[2 * j + 1];
                            else p->skill2 = (int)fl->ints[2 * j], p->level2 = (int)fl->ints[2 * j + 1];
                        }
                        const DbColumn* fm = db_column(f, &tdef_furn, c_mat);
                        for (int j = 0; j < fm->field_count; j++) mats[mat_n++] = (Mat){(int)fm->ints[2 * j], (int)fm->ints[2 * j + 1]};
                        p->mat_n = mat_n - p->mat_first;
                        const char* fname = gameval_name(&gv_row, fr);
                        for (int t = 0; t < n; t++) {
                            if (strcmp(tsv[t].cols[0], fname)) continue;
                            p->supported = 1;
                            p->xp = atoi(tsv[t].cols[1]);
                            for (char* pair = strtok(strdup(tsv[t].cols[2]), ","); pair; pair = strtok(NULL, ",")) {
                                char* eq = strchr(pair, '=');
                                if (!eq) fail("built pair without =", pair);
                                *eq = 0;
                                int loc = gv_find(&gv_loc, eq + 1);
                                built[built_n++] = (Built){strcmp(pair, "*") ? gv_find(&gv_loc, pair) : -1, loc};
                                ext_add(loc);
                            }
                        }
                        p->built_n = built_n - p->built_first;
                    }
                    opt_list[opt_list_n++] = o;
                }
                hotspots[h].opt_n = opt_list_n - hotspots[h].opt_first;
            }
            room_slots[room_slot_n++] = h;
        }
        m->slot_n = room_slot_n - m->slot_first;
    }
    for (int t = 0; t < n; t++) {
        int found = 0;
        for (int j = 0; j < opt_n; j++) found |= opts[j].supported && !strcmp(gameval_name(&gv_row, opts[j].row), tsv[t].cols[0]);
        if (!found) fail("furniture.tsv row matches no build option", tsv[t].cols[0]);
    }

    static int hot_loc[MAX][3];
    int hot_n = 0;
    for (int i = 0; i < g.loc_count; i++) {
        const MapLoc* l = &g.locs[i];
        const LocDef* d = defs_loc(&defs, l->id);
        if (l->plane != TEMPLATE_PLANE || !has_build(d) || l->id == door_locs[0] || l->id == door_locs[1]) continue;
        for (int r = 0; r < room_n; r++) {
            if (l->x < rooms[r].sx || l->x >= rooms[r].sx + 8 || l->y < rooms[r].sy || l->y >= rooms[r].sy + 8) continue;
            const char* name = gameval_name(&gv_loc, l->id);
            int k = last_number(name);
            if (k < 1 || k > rooms[r].slot_n) fail("template hotspot loc names no slot of its room", name);
            int seen = 0;
            for (int j = 0; j < hot_n; j++) {
                if (hot_loc[j][0] != l->id || hot_loc[j][1] != r) continue;
                if (hot_loc[j][2] != k - 1) fail("hotspot loc in two slots of a room", name);
                seen = 1;
            }
            if (!seen) hot_loc[hot_n][0] = l->id, hot_loc[hot_n][1] = r, hot_loc[hot_n][2] = k - 1, hot_n++;
        }
    }

    static Row planks[16], nails[16];
    int plank_n = read_tsv(argv[2], "planks.tsv", planks, 16), nail_n = read_tsv(argv[2], "nails.tsv", nails, 16);

    FILE* out = fopen(argv[3], "w");
    if (!out) fail("cannot write", argv[3]);
    fprintf(out, "/* Generated by ocean/osrs/tools/gen_world_construction.c. Do not edit. */\n#ifndef WORLD_CONSTRUCTION_GENERATED_H\n"
                 "#define WORLD_CONSTRUCTION_GENERATED_H\n\n#include <stdint.h>\n\n");
    fprintf(out, "#define WCN_TEMPLATE_X %d\n#define WCN_TEMPLATE_Y %d\n#define WCN_TEMPLATE_PLANE %d\n", TEMPLATE_RX * 64, TEMPLATE_RY * 64, TEMPLATE_PLANE);
    fprintf(out, "#define WCN_ROOM_COUNT %d\n#define WCN_SLOT_COUNT %d\n#define WCN_HOTSPOT_COUNT %d\n#define WCN_OPT_LIST_COUNT %d\n", room_n, room_slot_n,
            hotspot_n, opt_list_n);
    fprintf(out, "#define WCN_OPT_COUNT %d\n#define WCN_MAT_COUNT %d\n#define WCN_BUILT_COUNT %d\n#define WCN_HOT_LOC_COUNT %d\n#define WCN_EXT_DEF_COUNT %d\n",
            opt_n, mat_n, built_n, hot_n, ext_n);
    fprintf(out, "#define WCN_PLANK_COUNT %d\n#define WCN_NAIL_COUNT %d\n", plank_n, nail_n);
    int parlour = -1, garden = -1;
    for (int r = 0; r < room_n; r++) {
        if (!strcmp(gameval_name(&gv_row, rooms[r].row), "poh_dummy_parlour")) parlour = r;
        if (!strcmp(gameval_name(&gv_row, rooms[r].row), "poh_dummy_garden")) garden = r;
    }
    if (parlour < 0 || garden < 0) fail("no parlour or garden room", "");
    fprintf(out, "#define WCN_ROOM_PARLOUR %d\n#define WCN_ROOM_GARDEN %d\n", parlour, garden);
    fprintf(out, "#define WCN_OBJ_ANY_NAILS %d\n#define WCN_OBJ_HAMMER %d\n#define WCN_OBJ_SAW %d\n#define WCN_OBJ_COINS %d\n#define WCN_OBJ_GUIDE %d\n", any_nails,
            gv_find(&gv_obj, "hammer"), gv_find(&gv_obj, "poh_saw"), gv_find(&gv_obj, "coins"), gv_find(&gv_obj, "poh_guide_book"));
    fprintf(out, "#define WCN_NPC_ESTATE_AGENT %d\n", gv_find(&gv_npc, "poh_estate_agent"));
    fprintf(out, "#define WCN_NPC_SAWMILL %d\n#define WCN_LOC_PORTAL_RIMMINGTON %d\n#define WCN_LOC_EXIT_PORTAL %d\n", gv_find(&gv_npc, "poh_sawmill_opp"),
            gv_find(&gv_loc, "poh_rimmington_portal"), gv_find(&gv_loc, "poh_exit_portal"));
    fprintf(out, "#define WCN_LOC_DOOR_L %d\n#define WCN_LOC_DOOR_R %d\n", door_locs[0], door_locs[1]);
    GamevalTable gv_seq = gameval_load(cache, GAMEVAL_ANIMATIONS);
    fprintf(out, "#define WCN_SEQ_BUILD %d\n#define WCN_SEQ_BUILD_WALL %d\n#define WCN_SEQ_BUILD_FLOOR %d\n\n", gv_find(&gv_seq, "human_poh_build"),
            gv_find(&gv_seq, "human_poh_build_wall"), gv_find(&gv_seq, "human_poh_build_floor"));

    fprintf(out, "/* obj: room_obj, cost: coins, sx, sy: template chunk offset from (WCN_TEMPLATE_X, WCN_TEMPLATE_Y), slots: WCN_ROOM_SLOTS range. */\n");
    fprintf(out, "typedef struct {\n    uint32_t cost;\n    uint16_t obj, row;\n    uint8_t level, sx, sy, outdoor, slot_first, slot_n;\n} WcnRoomRow;\n\n");
    fprintf(out, "static const WcnRoomRow WCN_ROOMS[%d] = {\n", room_n);
    for (int r = 0; r < room_n; r++) {
        const Room* m = &rooms[r];
        fprintf(out, "    {%d, %d, %d, %d, %d, %d, %d, %d, %d}, /* %s */\n", m->cost, m->obj, m->row, m->level, m->sx, m->sy, m->outdoor, m->slot_first, m->slot_n,
                gameval_name(&gv_row, m->row));
    }
    fprintf(out, "};\n\n/* Hotspot of each room slot (a WCN_HOTSPOTS index). */\nstatic const uint8_t WCN_ROOM_SLOTS[%d] = {", room_slot_n);
    for (int i = 0; i < room_slot_n; i++) fprintf(out, "%s%d", i ? ", " : "", room_slots[i]);
    fprintf(out, "};\n\n/* Build options of a hotspot in menu order: WCN_OPT_LIST range. */\ntypedef struct {\n    uint16_t row, opt_first;\n    uint8_t opt_n, pad;\n} WcnHotspotRow;\n\n");
    fprintf(out, "static const WcnHotspotRow WCN_HOTSPOTS[%d] = {\n", hotspot_n);
    for (int h = 0; h < hotspot_n; h++)
        fprintf(out, "    {%d, %d, %d, 0}, /* %s */\n", hotspots[h].row, hotspots[h].opt_first, hotspots[h].opt_n, gameval_name(&gv_row, hotspots[h].row));
    fprintf(out, "};\n\nstatic const uint16_t WCN_OPT_LIST[%d] = {", opt_list_n);
    for (int i = 0; i < opt_list_n; i++) fprintf(out, "%s%d", i ? ", " : "", opt_list[i]);
    fprintf(out, "};\n\n/* A build option: obj the menu shows, Construction level, other stat (OsrsSkill, 0xFF none) and its level, xp in tenths (0 when not\n"
                 "   buildable), WCN_MATS and WCN_BUILT ranges. */\n");
    fprintf(out, "typedef struct {\n    uint16_t obj, row, xp_tenths, mat_first, built_first;\n    uint8_t level, skill2, level2, mat_n, built_n, supported;\n"
                 "} WcnOptRow;\n\n");
    fprintf(out, "static const WcnOptRow WCN_OPTS[%d] = {\n", opt_n);
    for (int o = 0; o < opt_n; o++) {
        const Opt* p = &opts[o];
        fprintf(out, "    {%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d}, /* %s */\n", p->obj, p->row, p->xp * 10, p->mat_first, p->built_first, p->level,
                p->skill2 < 0 ? 255 : p->skill2, p->level2, p->mat_n, p->built_n, p->supported, gameval_name(&gv_row, p->row));
    }
    fprintf(out, "};\n\n/* Materials, obj WCN_OBJ_ANY_NAILS for nails of any kind (WCN_NAILS). */\ntypedef struct {\n    uint16_t obj, qty;\n} WcnMat;\n\n");
    fprintf(out, "static const WcnMat WCN_MATS[%d] = {", mat_n);
    for (int i = 0; i < mat_n; i++) fprintf(out, "%s{%d, %d}", i ? ", " : "", mats[i].obj, mats[i].qty);
    fprintf(out, "};\n\n/* Built loc of an option on a hotspot loc (cache ids), hotspot_loc 0xFFFFFFFF on every hotspot loc of the slot. */\n");
    fprintf(out, "typedef struct {\n    uint32_t hotspot_loc, loc;\n} WcnBuilt;\n\nstatic const WcnBuilt WCN_BUILT[%d] = {", built_n);
    for (int i = 0; i < built_n; i++) fprintf(out, "%s{%uu, %d}", i ? ", " : "", (uint32_t)built[i].hotspot_loc, built[i].loc);
    fprintf(out, "};\n\n/* Template hotspot loc (cache id) of a room: its slot. */\ntypedef struct {\n    uint32_t loc;\n    uint8_t room, slot;\n} WcnHotLoc;\n\n");
    fprintf(out, "static const WcnHotLoc WCN_HOT_LOCS[%d] = {", hot_n);
    for (int i = 0; i < hot_n; i++) fprintf(out, "%s{%d, %d, %d}", i ? ", " : "", hot_loc[i][0], hot_loc[i][1], hot_loc[i][2]);
    fprintf(out, "};\n\n/* Loc defs the world.bin loader adds when world.bin lacks them: every built loc. */\n");
    fprintf(out, "typedef struct {\n    uint32_t cache_id;\n    uint8_t size_x, size_y, blockwalk, block_access, block_range, break_route;\n    const char* ops[5];\n} WcnExtDef;\n\n");
    fprintf(out, "static const WcnExtDef WCN_EXT_DEFS[%d] = {\n", ext_n);
    for (int i = 0; i < ext_n; i++) {
        const LocDef* d = defs_loc(&defs, ext_locs[i]);
        if (d->multi_count) fail("built loc is a multiloc", gameval_name(&gv_loc, ext_locs[i]));
        fprintf(out, "    {%d, %d, %d, %d, %d, %d, %d, {", ext_locs[i], d->size_x, d->size_y, d->interact_type, d->block_access, d->blocks_projectile ? 1 : 0,
                d->break_route ? 1 : 0);
        for (int k = 0; k < 5; k++) {
            if (d->ops[k] && strchr(d->ops[k], '"')) fail("op with a quote", d->ops[k]);
            fprintf(out, "%s%s%s%s", k ? ", " : "", d->ops[k] ? "\"" : "", d->ops[k] ? d->ops[k] : "0", d->ops[k] ? "\"" : "");
        }
        fprintf(out, "}}, /* %s */\n", gameval_name(&gv_loc, ext_locs[i]));
    }
    fprintf(out, "};\n\ntypedef struct {\n    uint16_t logs, plank;\n    uint32_t price;\n} WcnPlank;\n\nstatic const WcnPlank WCN_PLANKS[%d] = {", plank_n);
    for (int i = 0; i < plank_n; i++)
        fprintf(out, "%s{%d, %d, %d}", i ? ", " : "", gv_find(&gv_obj, planks[i].cols[0]), gv_find(&gv_obj, planks[i].cols[1]), atoi(planks[i].cols[2]));
    fprintf(out, "};\n\ntypedef struct {\n    uint16_t obj, bend;\n} WcnNail;\n\nstatic const WcnNail WCN_NAILS[%d] = {", nail_n);
    for (int i = 0; i < nail_n; i++) fprintf(out, "%s{%d, %d}", i ? ", " : "", gv_find(&gv_obj, nails[i].cols[0]), atoi(nails[i].cols[1]));
    fprintf(out, "};\n\n#endif\n");
    fclose(out);
    printf("gen_world_construction: %d rooms, %d hotspots, %d options (%d buildable), %d template hotspot locs, %d ext defs\n", room_n, hotspot_n, opt_n,
           n, hot_n, ext_n);
    return 0;
}
