/* Emits the full obj table from the cache obj configs and item gamevals.
 *
 *   cc -std=c11 -O2 -D_DEFAULT_SOURCE -I. -o /tmp/gen_osrs_obj_table ocean/osrs/tools/gen_osrs_obj_table.c -lz -lbz2 -lm
 *   /tmp/gen_osrs_obj_table "$OSRS_LIVE_CACHE" ocean/osrs/osrs_obj_table_generated.h ocean/osrs/osrs_obj_names_generated.h \
 *       ocean/osrs/tools/combat_data/ranged_statreq.tsv
 *
 * A stat requirement absent from the cache takes the statreq tsv's (OpenRune server param statreq1 of ranged weapons, gen_world_combat_data
 * extract-ranged: oak to yew bows, wiki Oak shortbow 5 Ranged; and its WIKI_STATREQ: Excalibur 20 Attack).
 * Sources: value, stackable, members, untradeable (op 15), GE (op 65), weight (op 75), wearpos, cert and placeholder links from the obj
 * configs, resolved as the client's ItemComposition.genCert / genPlaceholder / genBought do. Param names from rsmod .data/symbols/param.sym,
 * an absent param takes its cache param config default (attackrate 14 defaults to 4: kodai wand, wiki speed 4). Equip params 0-11, ranged
 * strength = 12 ranged_strength + 189 additive_ranged_strength (masori body (f) 189 = 4 = wiki +4), 14 attackrate, 299 magic_damage in tenths
 * of a percent (occult necklace 50 = wiki +5%), 434/436 and 435/437 stat requirements, 59 no_bank. Alchemy: wiki Value, high = floor(0.6 value), low = floor(0.4 value). Held weight: wiki Weight, stackables
 * weigh 0. Worn weight: the server swaps a worn obj to its `<gameval>_worn` (or `<gameval>worn`) variant, which carries the weight-reducing
 * weight (graceful_top 900g, graceful_top_worn -5kg = wiki Weight-reducing clothing).
 * Stackability is one client field: op 11 sets it to 1, op 160 to 2, the last opcode wins (gamepack 1.13.4 obj decoder case 11 / case 160 into one local,
 * RuneLite cache ItemLoader `def.stackable = 2` since rev 239, commit 72e04f9400). Every client read tests `stackable == 1` (ItemComposition.isStackable
 * and all inventory/ground draws), so 2 never stacks, and genCert overwrites it with 1. rsmod's decoder predates op 160.
 * genPlaceholder and genBought copy the value from the template and the base, and the placeholder template carries op 160, so every placeholder
 * has it. The 662 objs whose own config has it are charged or degrading gear, ore and gem bags and minigame carry items. No source we hold gives a
 * server meaning beyond that, so OSRS_OBJ_STACK_NEVER is carried as data and the sim treats it as non-stackable. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"

enum { NONE16 = 0xFFFF, NONE8 = 0xFF };
enum { FORM_ABSENT, FORM_NORMAL, FORM_CERT, FORM_PLACEHOLDER };
enum { F_STACKABLE = 1, F_MEMBERS = 2, F_TRADEABLE = 4, F_GE = 8, F_NO_BANK = 16, F_STACK_NEVER = 32 };
enum { PARAM_NO_BANK = 59, PARAM_RANGED_STRENGTH = 12, PARAM_SPEED = 14, PARAM_ADDITIVE_RANGED_STRENGTH = 189, PARAM_MAGIC_DAMAGE = 299,
    BONUS_COUNT = 14, CACHE_CONFIG_PARAM = 11 };

typedef struct {
    int16_t bonus[BONUS_COUNT];
    int16_t worn_weight_g;
    uint8_t wearpos[3];
    uint8_t attack_speed;
    uint8_t req_skill[2];
    uint8_t req_level[2];
} Equip;

typedef struct {
    const char* name;
    int id;
} NameId;

static int name_id_cmp(const void* a, const void* b) {
    return strcmp(((const NameId*)a)->name, ((const NameId*)b)->name);
}

static int id_of_name(const NameId* sorted, int n, const char* name) {
    NameId key = {name, 0};
    const NameId* hit = bsearch(&key, sorted, (size_t)n, sizeof(NameId), name_id_cmp);
    return hit ? hit->id : -1;
}

static uint64_t fnv1a(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ULL;
    return h;
}

static uint8_t u8_or_none(int v) {
    if (v < 0) return NONE8;
    assert(v < NONE8);
    return (uint8_t)v;
}

static int16_t i16_checked(int v) {
    assert(v >= INT16_MIN && v <= INT16_MAX);
    return (int16_t)v;
}

static int param_default(OsrsCache* cache, int param) {
    CacheFile f = cache_read_file(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_PARAM, param);
    assert(f.data);
    CacheBuf b = {f.data, f.data + f.size};
    int value = 0;
    for (int op = cache_u8(&b); op; op = cache_u8(&b)) {
        if (op == 1) assert(cache_u8(&b) == 'i');
        else if (op == 2) value = (int)cache_u32(&b);
        else if (op == 4) {}
        else if (op == 8) cache_u8(&b);
        else {
            fprintf(stderr, "gen_osrs_obj_table: param %d opcode %d, config bytes:", param, op);
            for (int i = 0; i < f.size; i++) fprintf(stderr, " %02x", f.data[i]);
            fprintf(stderr, "\n");
            abort();
        }
    }
    assert(b.p == b.end);
    free(f.data);
    return value;
}

static FILE* open_or_die(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "gen_osrs_obj_table: cannot write %s\n", path);
        exit(1);
    }
    return f;
}

#define EMIT_ARRAY(out, type, name, count, fmt, expr) do { \
    fprintf(out, "static const " type " " name "[%d] = {", count); \
    for (int i = 0; i < (count); i++) fprintf(out, "%s" fmt ",", i % 16 ? "" : "\n    ", expr); \
    fprintf(out, "\n};\n\n"); \
} while (0)

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <cache_dir> <table.h> <names.h> <statreq.tsv>\n", argv[0]);
        return 1;
    }
    OsrsCache* cache = osrs_cache_open(argv[1]);
    CacheGroup objs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    assert(objs.file_count > 0);
    int n = 0;
    for (int i = 0; i < objs.file_count; i++)
        if (objs.file_ids[i] + 1 > n) n = objs.file_ids[i] + 1;
    assert(n < NONE16);
    int* server_stat = malloc(sizeof(int) * (size_t)n);
    int* server_level = malloc(sizeof(int) * (size_t)n);
    for (int id = 0; id < n; id++) server_stat[id] = server_level[id] = -1;
    FILE* statreq = fopen(argv[4], "r");
    assert(statreq);
    char line[256];
    while (fgets(line, sizeof(line), statreq)) {
        int id, stat, level;
        if (line[0] == '#') continue;
        if (sscanf(line, "%d\t%*s\t%d\t%d", &id, &stat, &level) != 3 || id < 0 || id >= n) {
            fprintf(stderr, "statreq: bad line %s", line);
            return 1;
        }
        server_stat[id] = stat, server_level[id] = level;
    }
    fclose(statreq);

    ItemDef* defs = calloc((size_t)n, sizeof(ItemDef));
    uint8_t* present = calloc((size_t)n, 1);
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (int i = 0; i < objs.file_count; i++) {
        int id = objs.file_ids[i];
        defs[id] = item_decode(&objs.files[i]);
        present[id] = 1;
        int32_t header[2] = {id, objs.files[i].size};
        hash = fnv1a(hash, (const uint8_t*)header, sizeof(header));
        hash = fnv1a(hash, objs.files[i].data, (size_t)objs.files[i].size);
    }

    GamevalTable gv = gameval_load(cache, GAMEVAL_ITEMS);
    NameId* by_name = malloc(sizeof(NameId) * (size_t)n);
    int named = 0;
    for (int id = 0; id < n; id++) {
        if (!present[id]) continue;
        const char* name = gameval_name(&gv, id);
        hash = fnv1a(hash, (const uint8_t*)name, strlen(name) + 1);
        by_name[named++] = (NameId){name, id};
    }
    qsort(by_name, (size_t)named, sizeof(NameId), name_id_cmp);
    for (int i = 1; i < named; i++)
        if (strcmp(by_name[i - 1].name, by_name[i].name) == 0) {
            fprintf(stderr, "gen_osrs_obj_table: gameval %s names objs %d and %d\n", by_name[i].name, by_name[i - 1].id, by_name[i].id);
            return 1;
        }

    int param_defaults[PARAM_MAGIC_DAMAGE + 1];
    int param_keys[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, PARAM_RANGED_STRENGTH, PARAM_SPEED, PARAM_NO_BANK, PARAM_ADDITIVE_RANGED_STRENGTH,
        PARAM_MAGIC_DAMAGE};
    for (size_t k = 0; k < sizeof(param_keys) / sizeof(param_keys[0]); k++) {
        param_defaults[param_keys[k]] = param_default(cache, param_keys[k]);
        hash = fnv1a(hash, (const uint8_t*)&param_defaults[param_keys[k]], sizeof(int));
    }
#define PARAM(d, key) item_param((d), (key), param_defaults[(key)])

    uint8_t* form = calloc((size_t)n, 1);
    uint8_t* flags = calloc((size_t)n, 1);
    int32_t* value = calloc((size_t)n, sizeof(int32_t));
    int16_t* held = calloc((size_t)n, sizeof(int16_t));
    uint16_t* cert = malloc(sizeof(uint16_t) * (size_t)n);
    uint16_t* placeholder = malloc(sizeof(uint16_t) * (size_t)n);
    uint16_t* equip_row = malloc(sizeof(uint16_t) * (size_t)n);
    Equip* equip = calloc((size_t)n, sizeof(Equip));
    int equips = 0, worn_variants = 0;
    int count_flag[6] = {0}, count_form[4] = {0};

    for (int id = 0; id < n; id++) {
        cert[id] = placeholder[id] = equip_row[id] = NONE16;
        if (!present[id]) continue;
        const ItemDef* d = &defs[id];
        ObjStack stackable = d->stackable;
        int members = d->members, untradeable = d->untradeable, ge = d->ge_tradeable, cost = d->cost;
        form[id] = FORM_NORMAL;
        if (d->note_template != -1) {
            const ItemDef* base = &defs[d->note];
            assert(d->note >= 0 && d->note < n && present[d->note] && base->note == id && base->note_template == -1);
            form[id] = FORM_CERT;
            stackable = OBJ_STACK_YES, members = base->members, cost = base->cost, untradeable = base->untradeable, ge = base->ge_tradeable;
        } else if (d->placeholder_template != -1) {
            const ItemDef* base = &defs[d->placeholder];
            assert(d->placeholder >= 0 && d->placeholder < n && present[d->placeholder] && base->placeholder == id);
            assert(present[d->placeholder_template]);
            form[id] = FORM_PLACEHOLDER;
            stackable = defs[d->placeholder_template].stackable, members = 0, cost = 0, untradeable = 1, ge = 0;
        } else if (d->bought_template != -1) {
            const ItemDef* base = &defs[d->bought];
            assert(d->bought >= 0 && d->bought < n && present[d->bought]);
            stackable = base->stackable, members = base->members;
        }
        if (d->note != -1) {
            assert(d->note < n && present[d->note]);
            cert[id] = (uint16_t)d->note;
        }
        if (d->placeholder != -1) {
            assert(d->placeholder < n && present[d->placeholder]);
            placeholder[id] = (uint16_t)d->placeholder;
        }
        flags[id] = (uint8_t)((stackable == OBJ_STACK_YES ? F_STACKABLE : 0) | (members ? F_MEMBERS : 0) | (untradeable ? 0 : F_TRADEABLE) | (ge ? F_GE : 0) |
            (PARAM(d, PARAM_NO_BANK) ? F_NO_BANK : 0) | (stackable == OBJ_STACK_NEVER ? F_STACK_NEVER : 0));
        value[id] = cost;
        held[id] = stackable == OBJ_STACK_YES ? 0 : i16_checked(d->weight);
        count_form[form[id]]++;
        for (int b = 0; b < 6; b++) count_flag[b] += (flags[id] >> b) & 1;

        if (d->wearpos1 < 0) continue;
        assert(form[id] == FORM_NORMAL);
        Equip* e = &equip[equips];
        for (int b = 0; b < 12; b++) e->bonus[b] = i16_checked(PARAM(d, b));
        e->bonus[12] = i16_checked(PARAM(d, PARAM_RANGED_STRENGTH) + PARAM(d, PARAM_ADDITIVE_RANGED_STRENGTH));
        e->bonus[13] = i16_checked(PARAM(d, PARAM_MAGIC_DAMAGE));
        e->worn_weight_g = held[id];
        if (stackable != OBJ_STACK_YES) {
            char worn[512];
            const char* name = gameval_name(&gv, id);
            snprintf(worn, sizeof(worn), "%s_worn", name);
            int worn_id = id_of_name(by_name, named, worn);
            if (worn_id < 0) {
                snprintf(worn, sizeof(worn), "%sworn", name);
                worn_id = id_of_name(by_name, named, worn);
            }
            if (worn_id >= 0 && defs[worn_id].weight != d->weight) {
                e->worn_weight_g = i16_checked(defs[worn_id].weight);
                worn_variants++;
                fprintf(stderr, "worn weight %d %s %dg -> %s %dg\n", id, name, d->weight, worn, defs[worn_id].weight);
            }
        }
        e->wearpos[0] = u8_or_none(d->wearpos1);
        e->wearpos[1] = u8_or_none(d->wearpos2);
        e->wearpos[2] = u8_or_none(d->wearpos3);
        int speed = PARAM(d, PARAM_SPEED);
        assert(speed >= 0 && speed < 16);
        e->attack_speed = (uint8_t)speed;
        int req_skill[2] = {item_param(d, 434, -1), item_param(d, 435, -1)};
        int req_level[2] = {item_param(d, 436, -1), item_param(d, 437, -1)};
        if (req_skill[0] < 0 && req_skill[1] < 0 && server_stat[id] >= 0) req_skill[0] = server_stat[id], req_level[0] = server_level[id];
        for (int r = 0; r < 2; r++) {
            if ((req_skill[r] < 0) != (req_level[r] < 0))
                fprintf(stderr, "half requirement %d %s pair %d: stat %d level %d\n", id, gameval_name(&gv, id), r, req_skill[r], req_level[r]);
            e->req_skill[r] = u8_or_none(req_skill[r]);
            e->req_level[r] = u8_or_none(req_level[r]);
        }
        equip_row[id] = (uint16_t)equips++;
    }
    for (int id = 0; id < n; id++) {
        if (cert[id] != NONE16) assert(cert[cert[id]] == id);
        if (placeholder[id] != NONE16) assert(placeholder[placeholder[id]] == id);
    }

    fprintf(stderr,
        "gen_osrs_obj_table: %d ids, %d objs (normal %d, cert %d, placeholder %d), %d wearable, %d worn-weight variants\n"
        "  stackable %d members %d tradeable %d ge %d no_bank %d stack_never %d, source hash %016llx\n",
        n, objs.file_count, count_form[FORM_NORMAL], count_form[FORM_CERT], count_form[FORM_PLACEHOLDER], equips, worn_variants,
        count_flag[0], count_flag[1], count_flag[2], count_flag[3], count_flag[4], count_flag[5], (unsigned long long)hash);

    FILE* out = open_or_die(argv[2]);
    fprintf(out,
        "/* Generated by ocean/osrs/tools/gen_osrs_obj_table.c. Do not edit. Types in ocean/osrs/osrs_obj_table.h. */\n"
        "#ifndef OSRS_OBJ_TABLE_GENERATED_H\n#define OSRS_OBJ_TABLE_GENERATED_H\n\n"
        "#define OSRS_OBJ_COUNT %d\n#define OSRS_OBJ_EQUIP_COUNT %d\n#define OSRS_OBJ_SOURCE_HASH 0x%016llxULL\n\n",
        n, equips, (unsigned long long)hash);
    EMIT_ARRAY(out, "uint8_t", "OSRS_OBJ_FORM", n, "%u", form[i]);
    EMIT_ARRAY(out, "uint8_t", "OSRS_OBJ_FLAGS", n, "%u", flags[i]);
    EMIT_ARRAY(out, "int32_t", "OSRS_OBJ_VALUE", n, "%d", value[i]);
    EMIT_ARRAY(out, "int32_t", "OSRS_OBJ_HIGH_ALCH", n, "%d", (int)(value[i] * 6LL / 10));
    EMIT_ARRAY(out, "int32_t", "OSRS_OBJ_LOW_ALCH", n, "%d", (int)(value[i] * 4LL / 10));
    EMIT_ARRAY(out, "int16_t", "OSRS_OBJ_HELD_WEIGHT_G", n, "%d", held[i]);
    EMIT_ARRAY(out, "uint16_t", "OSRS_OBJ_CERT_LINK", n, "%u", cert[i]);
    EMIT_ARRAY(out, "uint16_t", "OSRS_OBJ_PLACEHOLDER_LINK", n, "%u", placeholder[i]);
    EMIT_ARRAY(out, "uint16_t", "OSRS_OBJ_EQUIP_ROW", n, "%u", equip_row[i]);
    fprintf(out, "static const OsrsObjEquip OSRS_OBJ_EQUIP[%d] = {\n", equips);
    for (int r = 0; r < equips; r++) {
        const Equip* e = &equip[r];
        fprintf(out, "    {{");
        for (int b = 0; b < BONUS_COUNT; b++) fprintf(out, "%s%d", b ? "," : "", e->bonus[b]);
        fprintf(out, "},%d,{%u,%u,%u},%u,{%u,%u},{%u,%u}},\n", e->worn_weight_g, e->wearpos[0], e->wearpos[1], e->wearpos[2],
            e->attack_speed, e->req_skill[0], e->req_skill[1], e->req_level[0], e->req_level[1]);
    }
    fprintf(out, "};\n\n#endif\n");
    fclose(out);

    out = open_or_die(argv[3]);
    fprintf(out,
        "/* Generated by ocean/osrs/tools/gen_osrs_obj_table.c. Do not edit. Gameval name of every obj id, \"\" for absent ids. */\n"
        "#ifndef OSRS_OBJ_NAMES_GENERATED_H\n#define OSRS_OBJ_NAMES_GENERATED_H\n\n#include <stdint.h>\n\n"
        "static const char OSRS_OBJ_GAMEVAL_NAMES[] =\n    \"\"");
    uint32_t* offset = malloc(sizeof(uint32_t) * (size_t)n);
    uint32_t at = 0;
    for (int id = 0; id < n; id++) {
        if (!present[id]) {
            offset[id] = 0;
            continue;
        }
        const char* name = gameval_name(&gv, id);
        for (const char* c = name; *c; c++) assert(*c != '"' && *c != '\\' && *c >= ' ' && *c < 127);
        offset[id] = at + 1;
        at += (uint32_t)strlen(name) + 1;
        fprintf(out, "\n    \"\\0\" \"%s\"", name);
    }
    fprintf(out, ";\n\n");
    EMIT_ARRAY(out, "uint32_t", "OSRS_OBJ_GAMEVAL_NAME_OFFSET", n, "%u", offset[i]);
    fprintf(out, "static inline const char* osrs_obj_gameval_name(uint16_t id) { return OSRS_OBJ_GAMEVAL_NAMES + OSRS_OBJ_GAMEVAL_NAME_OFFSET[id]; }\n\n#endif\n");
    fclose(out);
    return 0;
}
