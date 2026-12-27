/* Economy content bindings for ocean/osrs/world/world_econ.h: which loc and npc ops open the bank, the GE collection box, the GE
 * and which shop, from the live cache, world.bin, the shop table and the pinned wiki owner/npc buckets.
 *
 * ocean/osrs/tools/world_regen.sh builds and runs this generator after baking world.bin.
 *
 * Rules (cache op strings, multis at value 0 as the engine resolves them):
 *   loc op "Bank", or op "Use" on a loc named "Bank chest": bank. op "Collect" on a bank loc: GE collection box. op "Enter" on a loc
 *   named "Death's Domain" (any case, wiki Death's Domain (scenery)): Death's Office reclaim.
 *   npc op "Bank": bank. op "Collect" on a banker: GE collection box. op "Exchange" on an npc that also has "History" and "Sets"
 *   (the GE clerk op set): Grand Exchange.
 *   npc op "Trade": the shop whose wiki owner links name the npc's wiki page (infobox_shop owner), or whose page is the npc's own page.
 *   Ap range: npc bank, collect and exchange bindings serve across their counter within 2 (LostCity banker.rs2 [apnpc3,_bank_teller]
 *   p_aprange(2), OpenRune Banker.kt isWithinApRange(npc, distance = 2)), shop bindings only for the traders in
 *   world_econ/trade_across.tsv (listed npcs must exist; spawned ones without a shop binding are reported).
 *   world_econ/shop_ops.tsv pins npc op to shop for a trader whose shop op is not a lone "Trade" or who only appears by quest changetype
 *   (Razmire Keelgan's Trade-General-Store and Trade-Builders-Store, lostcity razmire_keelgan.rs2 ~openshop).
 *   The wiki npc id must name an npc whose cache name equals the wiki name. Shops left without a spawned trader must be listed in
 *   world_econ/shop_unowned.tsv with the reason this tool computes; the tool fails when the computed set differs. */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "ocean/osrs/cache/osrs_cache_anim.h"
#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_map.h"
#include "ocean/osrs/world/world_shop.h"
#include "ocean/osrs/world/world_cache.h"

enum { ROLE_BANK = 1, ROLE_COLLECT, ROLE_EXCHANGE, ROLE_SHOP, ROLE_DEATH_OFFICE, ROLE_COUNT };
enum { NPC_LIMIT = 1 << 16, MAX_BIND = 1 << 14, MAX_ROWS = 16384 };

typedef struct {
    uint32_t key;
    int op, role, shop, ap_range;
} Bind;

static Bind locb[MAX_BIND], npcb[MAX_BIND];
static int n_locb, n_npcb;

static void die(const char* what, const char* arg) {
    fprintf(stderr, "gen_world_econ: %s %s\n", what, arg ? arg : "");
    exit(1);
}

static void add(Bind* b, int* n, uint32_t key, int op, int role, int shop, int ap_range) {
    if (*n == MAX_BIND) die("too many bindings", NULL);
    b[(*n)++] = (Bind){key, op, role, shop, ap_range};
}

static int find_op(const char* const ops[5], const char* name) {
    for (int k = 0; k < 5; k++)
        if (ops[k] && !strcmp(ops[k], name)) return k + 1;
    return 0;
}

static int bind_cmp(const void* a, const void* b) {
    const Bind *x = a, *y = b;
    return x->key != y->key ? (x->key < y->key ? -1 : 1) : x->op - y->op;
}

typedef struct {
    char* a;
    char* b;
    char* c;
} Row;

static int read_rows(const char* path, Row* rows, int cols) {
    FILE* f = fopen(path, "r");
    if (!f) die("cannot read", path);
    char line[8192];
    int n = 0;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        line[strcspn(line, "\n")] = 0;
        if (n == MAX_ROWS) die("too many rows in", path);
        char* t1 = strchr(line, '\t');
        if (!t1) die("malformed row in", path);
        *t1 = 0;
        Row r = {strdup(line), NULL, NULL};
        char* t2 = cols > 2 ? strchr(t1 + 1, '\t') : NULL;
        if (cols > 2 && !t2) die("malformed row in", path);
        if (t2) *t2 = 0, r.c = strdup(t2 + 1);
        r.b = strdup(t1 + 1);
        rows[n++] = r;
    }
    fclose(f);
    return n;
}

static Row owners[MAX_ROWS], npc_pages[MAX_ROWS], constants[64], unowned_pin[MAX_ROWS], across[256], shop_ops[64];
static int n_owners, n_npc_pages, n_constants, n_unowned_pin, n_across, n_shop_ops;

/** Whether wiki npc page sub is page or one of its #sections, letters matched without case and _ as a space (an owner link's
    redirect: Sigmund the Merchant to Sigmund The Merchant). */
static int page_matches(const char* sub, const char* page) {
    for (; *page; sub++, page++)
        if (*sub != *page && !(tolower((unsigned char)*sub) == tolower((unsigned char)*page)) && !((*sub == '_' || *sub == ' ') && (*page == '_' || *page == ' ')))
            return 0;
    return *sub == 0 || *sub == '#';
}

/* Wiki link targets of an owner cell: [[Page]] or [[Page|text]]. */
static int owner_pages(const char* cell, char pages[][256], int cap) {
    int n = 0;
    for (const char* p = strstr(cell, "[["); p; p = strstr(p, "[[")) {
        p += 2;
        size_t len = strcspn(p, "|]");
        if (n == cap) die("too many owner links in", cell);
        if (len >= 256) die("owner link too long", cell);
        memcpy(pages[n], p, len);
        pages[n][len] = 0;
        n++;
    }
    return n;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <cache_dir> <world.bin> <world_econ dir> <wiki_npc_ids.tsv> <out.h>\n", argv[0]);
        return 1;
    }
    OsrsWorldStatic w = osrs_world_open(argv[2]);
    OsrsCache* cache = osrs_world_open_cache(argv[1], w.header->cache_hash);
    char path[1024];
    snprintf(path, sizeof(path), "%s/shop_owners.tsv", argv[3]);
    n_owners = read_rows(path, owners, 2);
    snprintf(path, sizeof(path), "%s/constants.tsv", argv[3]);
    n_constants = read_rows(path, constants, 3);
    n_npc_pages = read_rows(argv[4], npc_pages, 3);
    snprintf(path, sizeof(path), "%s/trade_across.tsv", argv[3]);
    n_across = read_rows(path, across, 2);
    snprintf(path, sizeof(path), "%s/shop_ops.tsv", argv[3]);
    n_shop_ops = read_rows(path, shop_ops, 3);

    CacheGroup locs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_LOC);
    for (uint32_t d = 0; d < w.loc_def_count; d++) {
        const OsrsWorldLocDef* def = &w.loc_defs[d];
        uint32_t form = d;
        if (def->multi_count) {
            uint16_t f = osrs_world_multiloc(&w, def, 0);
            if (f == OSRS_WORLD_NONE16) continue;
            form = f;
        }
        const CacheFile* cf = cache_group_file(&locs, (int)w.loc_def_cache_id[form]);
        if (!cf) die("loc def without config", NULL);
        LocDef ld = loc_decode(cf);
        if (ld.name && !strcasecmp(ld.name, "Death's Domain")) {
            int enter = find_op(ld.ops, "Enter");
            if (!enter) die("Death's Domain loc without Enter", ld.name);
            add(locb, &n_locb, d, enter, ROLE_DEATH_OFFICE, 0, 0);
            continue;
        }
        int bank = find_op(ld.ops, "Bank");
        if (!bank && ld.name && !strcmp(ld.name, "Bank chest")) bank = find_op(ld.ops, "Use");
        if (!bank) continue;
        add(locb, &n_locb, d, bank, ROLE_BANK, 0, 0);
        int collect = find_op(ld.ops, "Collect");
        if (collect) add(locb, &n_locb, d, collect, ROLE_COLLECT, 0, 0);
    }

    uint8_t* spawned = calloc(NPC_LIMIT, 1);
    for (uint32_t i = 0; i < w.npc_spawn_count; i++) spawned[w.npc_spawns[i].npc] = 1;
    CacheGroup npcs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    NpcDef* nd = calloc(NPC_LIMIT, sizeof(NpcDef));
    uint8_t* has = calloc(NPC_LIMIT, 1);
    for (int id = 0; id < NPC_LIMIT; id++) {
        const CacheFile* f = cache_group_file(&npcs, id);
        if (!f) continue;
        nd[id] = npc_decode(f);
        has[id] = 1;
    }
    const char** ops = calloc(NPC_LIMIT * 5, sizeof(char*));
    const char** names = calloc(NPC_LIMIT, sizeof(char*));
    int* multi_id = malloc(sizeof(int) * NPC_LIMIT);
    int* multi_form = malloc(sizeof(int) * NPC_LIMIT);
    int n_multi = 0;
    for (int id = 0; id < NPC_LIMIT; id++) {
        if (!spawned[id]) continue;
        if (!has[id]) die("spawned npc without config", NULL);
        const NpcDef* d = &nd[id];
        if (d->multi_count) {
            int m = d->multi_ids[0] << 8 | d->multi_ids[1];
            if (m != 0xFFFF && has[m]) d = &nd[m], multi_id[n_multi] = id, multi_form[n_multi++] = m;
        }
        names[id] = d->name;
        for (int k = 0; k < 5; k++) ops[id * 5 + k] = d->ops[k];
        const char* const* o = &ops[id * 5];
        int bank = find_op(o, "Bank");
        if (bank) {
            add(npcb, &n_npcb, (uint32_t)id, bank, ROLE_BANK, 0, 2);
            int collect = find_op(o, "Collect");
            if (collect) add(npcb, &n_npcb, (uint32_t)id, collect, ROLE_COLLECT, 0, 2);
        }
        int exchange = find_op(o, "Exchange");
        if (exchange && find_op(o, "History") && find_op(o, "Sets")) add(npcb, &n_npcb, (uint32_t)id, exchange, ROLE_EXCHANGE, 0, 2);
    }

    int* npc_shop = malloc(sizeof(int) * NPC_LIMIT);
    int* npc_trade = calloc(NPC_LIMIT, sizeof(int));
    uint8_t* npc_pass = calloc(NPC_LIMIT, 1);
    for (int i = 0; i < NPC_LIMIT; i++) npc_shop[i] = -1;
    const char** reason = calloc(WS_SHOP_COUNT, sizeof(char*));
    uint8_t* traders_seen = calloc(WS_SHOP_COUNT, 1);
    int name_mismatch = 0, bound_shops = 0, ambiguous = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < WS_SHOP_COUNT; s++) {
            const char* shop = WS_SHOP_NAMES[s];
            char pages[64][256];
            int n_pages = 0, has_infobox = 0;
            for (int r = 0; r < n_owners; r++) {
                if (strcmp(owners[r].a, shop)) continue;
                has_infobox = 1;
                n_pages += owner_pages(owners[r].b, pages + n_pages, 64 - n_pages);
            }
            if (has_infobox != !pass) continue;
            if (!has_infobox) {
                snprintf(pages[0], sizeof(pages[0]), "%s", shop);
                n_pages = 1;
            }
            int ids_seen = 0;
            for (int p = 0; p < n_pages; p++)
                for (int r = 0; r < n_npc_pages; r++) {
                    if (!page_matches(npc_pages[r].a, pages[p])) continue;
                    for (char* tok = npc_pages[r].c; *tok;) {
                        int wid = atoi(tok);
                        tok += strcspn(tok, ",");
                        if (*tok) tok++;
                        if (wid < 0 || wid >= NPC_LIMIT) continue;
                        int cands[64], nc = 0;
                        if (spawned[wid]) cands[nc++] = wid;
                        for (int j = 0; j < n_multi; j++)
                            if (multi_form[j] == wid && multi_id[j] != wid && nc < 64) cands[nc++] = multi_id[j];
                        for (int ci = 0; ci < nc; ci++) {
                            int id = cands[ci];
                            ids_seen = 1;
                            if (!names[id] || strcmp(names[id], npc_pages[r].b)) {
                                fprintf(stderr, "name mismatch: shop '%s' wiki npc %d '%s' cache '%s'\n", shop, id, npc_pages[r].b, names[id] ? names[id] : "null");
                                name_mismatch++;
                                continue;
                            }
                            int trade = find_op(&ops[id * 5], "Trade");
                            if (!trade) {
                                fprintf(stderr, "no trade op: shop '%s' npc %d ops", shop, id);
                                for (int k = 0; k < 5; k++) fprintf(stderr, " [%s]", ops[id * 5 + k] ? ops[id * 5 + k] : "");
                                fputc('\n', stderr);
                                continue;
                            }
                            traders_seen[s] = 1;
                            if (npc_shop[id] == s || npc_shop[id] == -2) continue;
                            if (npc_shop[id] >= 0) {
                                if (npc_pass[id] < pass) continue;
                                fprintf(stderr, "ambiguous: npc %d '%s' trades for '%s' and '%s'\n", id, names[id], WS_SHOP_NAMES[npc_shop[id]], shop);
                                npc_shop[id] = -2;
                                ambiguous++;
                                continue;
                            }
                            npc_shop[id] = s, npc_trade[id] = trade, npc_pass[id] = (uint8_t)pass;
                        }
                    }
                }
            if (!n_pages) reason[s] = "no owner link";
            else if (!ids_seen) reason[s] = "no spawned owner npc";
            else if (!traders_seen[s]) reason[s] = "owner has no Trade op";
        }
    GamevalTable npc_names = gameval_load(cache, GAMEVAL_NPCS);
    uint8_t* across_id = calloc(NPC_LIMIT, 1);
    for (int r = 0; r < n_across; r++) {
        int found = 0;
        for (int i = 0; i < npc_names.limit && i < NPC_LIMIT; i++) {
            if (!npc_names.names[i] || strcmp(npc_names.names[i], across[r].a)) continue;
            found = 1;
            if (spawned[i] && npc_shop[i] < 0) fprintf(stderr, "gen_world_econ: trade_across.tsv npc %s (%d) is spawned but has no shop binding\n", across[r].a, i);
            across_id[i] = 1;
        }
        if (!found) die("trade_across.tsv: unknown npc gameval", across[r].a);
    }
    for (int id = 0; id < NPC_LIMIT; id++)
        if (npc_shop[id] >= 0) add(npcb, &n_npcb, (uint32_t)id, npc_trade[id], ROLE_SHOP, npc_shop[id], across_id[id] ? 2 : 0);
    uint8_t* bound = calloc(WS_SHOP_COUNT, 1);
    for (int id = 0; id < NPC_LIMIT; id++)
        if (npc_shop[id] >= 0) bound[npc_shop[id]] = 1;
    for (int r = 0; r < n_shop_ops; r++) {
        int id = -1, shop = -1;
        shop_ops[r].c[strcspn(shop_ops[r].c, "\t")] = 0;
        for (int i = 0; i < npc_names.limit && i < NPC_LIMIT; i++)
            if (npc_names.names[i] && !strcmp(npc_names.names[i], shop_ops[r].a)) id = i;
        for (int k = 0; k < WS_SHOP_COUNT; k++)
            if (!strcmp(WS_SHOP_NAMES[k], shop_ops[r].c)) shop = k;
        if (id < 0 || !has[id]) die("shop_ops.tsv: unknown npc gameval", shop_ops[r].a);
        if (shop < 0) die("shop_ops.tsv: unknown shop", shop_ops[r].c);
        int op = isdigit((unsigned char)shop_ops[r].b[0]) ? atoi(shop_ops[r].b) : find_op(nd[id].ops, shop_ops[r].b);
        if (op < 1 || op > 15 || (isdigit((unsigned char)shop_ops[r].b[0]) && op < 6)) die("shop_ops.tsv: invalid op", shop_ops[r].b);
        add(npcb, &n_npcb, (uint32_t)id, op, ROLE_SHOP, shop, across_id[id] ? 2 : 0);
        bound[shop] = 1;
    }
    for (int s = 0; s < WS_SHOP_COUNT; s++) {
        bound_shops += bound[s];
        if (!bound[s] && !reason[s]) reason[s] = "owner trades for another shop or ambiguously";
        if (bound[s]) reason[s] = NULL;
    }

    snprintf(path, sizeof(path), "%s/shop_unowned.tsv", argv[3]);
    FILE* pin = fopen(path, "r");
    int mismatch = 0;
    if (pin) {
        fclose(pin);
        n_unowned_pin = read_rows(path, unowned_pin, 2);
    }
    for (int s = 0; s < WS_SHOP_COUNT; s++) {
        int pinned = -1;
        for (int r = 0; r < n_unowned_pin; r++)
            if (!strcmp(unowned_pin[r].a, WS_SHOP_NAMES[s])) pinned = r;
        if (!reason[s] && pinned < 0) continue;
        if (reason[s] && pinned >= 0 && !strcmp(unowned_pin[pinned].b, reason[s])) continue;
        fprintf(stderr, "unowned shop drift: '%s' computed '%s' pinned '%s'\n", WS_SHOP_NAMES[s], reason[s] ? reason[s] : "bound",
                pinned >= 0 ? unowned_pin[pinned].b : "absent");
        mismatch++;
    }
    if (mismatch) {
        snprintf(path, sizeof(path), "%s/shop_unowned.candidate.tsv", argv[3]);
        FILE* c = fopen(path, "w");
        fprintf(c, "# shop\treason  (computed by gen_world_econ.c: shops no spawned npc opens with Trade)\n");
        for (int s = 0; s < WS_SHOP_COUNT; s++)
            if (reason[s]) fprintf(c, "%s\t%s\n", WS_SHOP_NAMES[s], reason[s]);
        fclose(c);
        fprintf(stderr, "gen_world_econ: %d shops differ from shop_unowned.tsv, review %s\n", mismatch, path);
    }
    fprintf(stderr, "gen_world_econ: %d ambiguous traders left unbound\n", ambiguous);
    if (name_mismatch || mismatch) {
        fprintf(stderr, "gen_world_econ: %d name mismatches, %d unowned drifts\n", name_mismatch, mismatch);
        return 1;
    }

    qsort(locb, (size_t)n_locb, sizeof(Bind), bind_cmp);
    qsort(npcb, (size_t)n_npcb, sizeof(Bind), bind_cmp);
    GamevalTable obj_names = gameval_load(cache, GAMEVAL_ITEMS);
    int coins = -1, platinum = -1;
    for (int i = 0; i < obj_names.limit; i++) {
        if (!obj_names.names[i]) continue;
        if (!strcmp(obj_names.names[i], "coins")) coins = i;
        if (!strcmp(obj_names.names[i], "platinum")) platinum = i;
    }
    if (coins < 0 || platinum < 0) die("no coins or platinum gameval", NULL);

    FILE* out = fopen(argv[5], "w");
    if (!out) die("cannot write", argv[5]);
    fprintf(out, "/* Generated by ocean/osrs/tools/gen_world_econ.c from the live cache, world.bin, world_shop_generated.h,\n"
                 " * ocean/osrs/tools/world_econ/ and skill_data/wiki_npc_ids.tsv. Do not edit. Types in ocean/osrs/world/world_econ.h. */\n");
    fprintf(out, "#ifndef WORLD_ECON_GENERATED_H\n#define WORLD_ECON_GENERATED_H\n\n");
    fprintf(out, "#define WE_WORLD_CONTENT_HASH 0x%016llxULL\n", (unsigned long long)osrs_world_content_hash(&w));
    fprintf(out, "#define WE_OBJ_COINS %d\n#define WE_OBJ_PLATINUM %d\n", coins, platinum);
    for (int i = 0; i < n_constants; i++) fprintf(out, "#define WE_%s %s\n", constants[i].a, constants[i].b);
    fprintf(out, "#define WE_LOC_BINDING_COUNT %d\n#define WE_NPC_BINDING_COUNT %d\n\n", n_locb, n_npcb);
    fprintf(out, "/* key (loc def / npc id), op, role, shop, ap range */\nstatic const WeBinding WE_LOC_BINDINGS[%d] = {\n", n_locb);
    for (int i = 0; i < n_locb; i++) fprintf(out, "    {%u, %d, %d, %d, %d},\n", locb[i].key, locb[i].op, locb[i].role, locb[i].shop, locb[i].ap_range);
    fprintf(out, "};\n\nstatic const WeBinding WE_NPC_BINDINGS[%d] = {\n", n_npcb);
    for (int i = 0; i < n_npcb; i++) fprintf(out, "    {%u, %d, %d, %d, %d},\n", npcb[i].key, npcb[i].op, npcb[i].role, npcb[i].shop, npcb[i].ap_range);
    fprintf(out, "};\n\n#endif\n");
    fclose(out);
    int roles[ROLE_COUNT] = {0};
    for (int i = 0; i < n_locb; i++) roles[locb[i].role]++;
    fprintf(stderr, "gen_world_econ: loc bindings %d (bank %d collect %d death office %d)\n", n_locb, roles[ROLE_BANK], roles[ROLE_COLLECT],
            roles[ROLE_DEATH_OFFICE]);
    memset(roles, 0, sizeof(roles));
    for (int i = 0; i < n_npcb; i++) roles[npcb[i].role]++;
    int across_bound = 0;
    for (int i = 0; i < n_npcb; i++) across_bound += npcb[i].role == ROLE_SHOP && npcb[i].ap_range;
    fprintf(stderr, "gen_world_econ: npc bindings %d (bank %d collect %d exchange %d shop %d, %d of them across a counter), shops with a trader %d of %d\n",
            n_npcb, roles[ROLE_BANK], roles[ROLE_COLLECT], roles[ROLE_EXCHANGE], roles[ROLE_SHOP], across_bound, bound_shops, WS_SHOP_COUNT);
    return 0;
}
