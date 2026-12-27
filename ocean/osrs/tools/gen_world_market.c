/* Emits the GE anchor, the liquidation value table and the shop tables from the pinned inputs in ocean/osrs/tools/world_market/.
 *
 * Joins: a prices.tsv row (wiki mapping) must name a GE-tradeable normal obj whose cache name equals the wiki name. A storeline row resolves
 * its wiki page (and #version) through items.tsv to the ids whose cache name equals the infobox item name, or through name_pins.tsv by
 * gameval name. An ambiguous name resolves only to its single GE-listed candidate. Rows that resolve nowhere and are not in
 * storeline_exclude.tsv fail the build with the full list, as do listed sell prices the formula misses outside storeline_price_allow.tsv.
 * Reference ask = max(high, low), bid = min(high, low). Snapshot volume only qualifies reference prices for flags and liquidation.
 * A qualified price above WM_MAX_PRICE fails the build unless over_cap.tsv excludes it. Missing limits take the snapshot's most common
 * known limit (ties to the smaller). Connected limits (limit_links.tsv) point a member's limit_key at its key item.
 * Liquidation value V = bid - tax(bid) for liquid items with a bid, 0 otherwise, noted objs take their item's V, coins 1, platinum 1000. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#define WORLD_ECONOMY_TYPES_ONLY
#include "ocean/osrs/world/world_market.h"
#include "ocean/osrs/world/world_shop.h"

typedef struct {
    char** f;
    int n;
} Row;

typedef struct {
    Row* rows;
    int n;
} Tsv;

static Tsv tsv_read(const char* dir, const char* name, int cols) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "gen_world_market: cannot open %s\n", path);
        exit(1);
    }
    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char* text = malloc((size_t)size + 1);
    assert(fread(text, 1, (size_t)size, fp) == (size_t)size);
    text[size] = 0;
    fclose(fp);
    Tsv t = {malloc(sizeof(Row) * 65536), 0};
    for (char* line = strtok(text, "\n"); line; line = strtok(NULL, "\n")) {
        if (line[0] == '#') continue;
        assert(t.n < 65536);
        Row r = {malloc(sizeof(char*) * (size_t)cols), 0};
        for (char* p = line;; ) {
            char* tab = strchr(p, '\t');
            assert(r.n < cols);
            r.f[r.n++] = p;
            if (!tab) break;
            *tab = 0;
            p = tab + 1;
        }
        if (r.n != cols) {
            fprintf(stderr, "gen_world_market: %s row with %d fields, want %d: %s\n", name, r.n, cols, r.f[0]);
            exit(1);
        }
        t.rows[t.n++] = r;
    }
    return t;
}

static int is_absent(const char* s) { return strcmp(s, "-") == 0; }

static int64_t parse_int(const char* s) {
    char* end;
    long long v = strtoll(s, &end, 10);
    if (*s == 0 || *end != 0) {
        fprintf(stderr, "gen_world_market: not an integer: '%s'\n", s);
        exit(1);
    }
    return v;
}

static uint32_t parse_u32(const char* s) {
    int64_t v = parse_int(s);
    if (v < 0 || v > UINT32_MAX) {
        fprintf(stderr, "gen_world_market: '%s' does not fit u32\n", s);
        exit(1);
    }
    return (uint32_t)v;
}

static int is_int(const char* s) {
    if (*s == '-') s++;
    if (!*s) return 0;
    for (; *s; s++)
        if (*s < '0' || *s > '9') return 0;
    return 1;
}

/* Per-mille multiplier text ("1300", "33.3") in 1/10000. */
static uint32_t parse_mul(const char* s) {
    char* end;
    double v = strtod(s, &end);
    if (*s == 0 || *end != 0 || v < 0) {
        fprintf(stderr, "gen_world_market: bad multiplier '%s'\n", s);
        exit(1);
    }
    long q = lround(v * 10.0);
    assert(fabs(v * 10.0 - (double)q) < 1e-6);
    return (uint32_t)q;
}

static void cp1252_to_utf8(const char* in, char* out, size_t cap) {
    size_t n = 0;
    for (const unsigned char* c = (const unsigned char*)in; *c; c++) {
        assert(n + 3 < cap);
        if (*c < 0x80) out[n++] = (char)*c;
        else {
            if (*c < 0xA0) {
                fprintf(stderr, "gen_world_market: cp1252 byte 0x%02x in cache name '%s'\n", *c, in);
                exit(1);
            }
            out[n++] = (char)(0xC0 | (*c >> 6));
            out[n++] = (char)(0x80 | (*c & 0x3F));
        }
    }
    out[n] = 0;
}

static int gameval_obj(const char* name) {
    for (int id = 0; id < OSRS_OBJ_COUNT; id++)
        if (strcmp(osrs_obj_gameval_name((uint16_t)id), name) == 0) return id;
    fprintf(stderr, "gen_world_market: no obj with gameval name %s\n", name);
    exit(1);
}

/* Inventory-item shop currencies in storeline.tsv -> gameval name; returns -1 for virtual point currencies. */
static int currency_obj_of(const char* currency) {
    static const struct { const char *name, *gameval; } MAP[] = {
        {"Coins", "coins"},
        {"Tokkul", "tzhaar_token"},
        {"Trading sticks", "village_trade_sticks"},
        {"Mark of Grace", "grace"},
        {"Golden nugget", "motherlode_nugget"},
        {"Abyssal pearls", "abyssal_pearl"},
        {"Anima-infused bark", "forestry_currency"},
        {"Hallowed mark", "hallowed_mark"},
        {"Stardust", "star_dust"},
        {"Castle wars ticket", "castlewars_ticket"},
        {"Pieces of eight", "brew_piece_of_eight"},
        {"pieces of eight", "brew_piece_of_eight"},
        {"Molch pearl", "aerial_fishing_pearl"},
        {"death runes", "deathrune"},
        {"blood runes", "bloodrune"},
        {"Mermaid's tear", "fossil_mermaid_tear"},
        {"Archery ticket", "archery_ticket"},
        {"Brimhaven voucher", "agilityarena_voucher"},
        {"Agility arena ticket", "agilityarena_ticket"},
        {"Unidentified minerals", "mguild_minerals"},
        {"Frog token", "macro_frog_token"},
        {"Termites", "varlamore_wyrm_agility_termite"},
        {"Blood money", "deadman_coins"},
        {"Spirit flakes", "spirit_flakes"},
        {"minnow", "minnow"},
        {"ecto-tokens", "ectotoken"},
    };
    for (size_t i = 0; i < sizeof(MAP) / sizeof(MAP[0]); i++)
        if (strcmp(currency, MAP[i].name) == 0) return gameval_obj(MAP[i].gameval);
    return -1;
}

static FILE* open_out(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "gen_world_market: cannot write %s\n", path);
        exit(1);
    }
    return f;
}

static char g_names[OSRS_OBJ_COUNT][128];

/* A wiki title names a normal obj when it equals the cache name up to case, or does after dropping one trailing " (disambiguator)". */
static int name_like(int id, const char* wiki) {
    if (id < 0 || id >= OSRS_OBJ_COUNT || OSRS_OBJ_FORM[id] != OSRS_OBJ_FORM_NORMAL) return 0;
    if (strcasecmp(g_names[id], wiki) == 0) return 1;
    size_t n = strlen(wiki);
    if (n < 4 || wiki[n - 1] != ')') return 0;
    const char* open = strrchr(wiki, '(');
    if (!open || open == wiki || open[-1] != ' ') return 0;
    size_t base = (size_t)(open - 1 - wiki);
    return strlen(g_names[id]) == base && strncasecmp(g_names[id], wiki, base) == 0;
}

static int64_t param(const Tsv* p, const char* name) {
    for (int i = 0; i < p->n; i++)
        if (strcmp(p->rows[i].f[0], name) == 0) return parse_int(p->rows[i].f[1]);
    fprintf(stderr, "gen_world_market: params.tsv has no %s\n", name);
    exit(1);
}

typedef struct {
    int shop;
    int obj;
    int currency;
    int stock;
    int infinite;
    int no_buy;
    uint32_t restock, sell_mul, buy_mul, delta;
    int64_t listed;
    const char* item;
} Line;

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <cache_dir> <inputs_dir> <market.h> <shop.h>\n", argv[0]);
        return 1;
    }
    const char* in = argv[2];
    OsrsCache* cache = osrs_cache_open(argv[1]);
    CacheGroup objs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    int cache_count = 0;
    for (int i = 0; i < objs.file_count; i++) {
        int id = objs.file_ids[i];
        if (id + 1 > cache_count) cache_count = id + 1;
        assert(id < OSRS_OBJ_COUNT);
        ItemDef d = item_decode(&objs.files[i]);
        cp1252_to_utf8(d.name, g_names[id], sizeof(g_names[id]));
    }
    if (cache_count != OSRS_OBJ_COUNT) {
        fprintf(stderr, "gen_world_market: cache has %d objs, osrs_obj_table %d: regenerate the obj table first\n", cache_count, OSRS_OBJ_COUNT);
        return 1;
    }

    Tsv params = tsv_read(in, "params.tsv", 3);
    int64_t volume_floor = param(&params, "volume_floor_per_day");
    Tsv prices = tsv_read(in, "prices.tsv", 12);
    Tsv exempt = tsv_read(in, "tax_exempt.tsv", 1);
    Tsv overrides = tsv_read(in, "name_pins.tsv", 2);
    for (int i = 0; i < overrides.n; i++)
        for (int j = 0; j < i; j++)
            if (!strcmp(overrides.rows[i].f[0], overrides.rows[j].f[0])) {
                fprintf(stderr, "name_pins.tsv: duplicate title '%s' pinned to '%s' and '%s'\n",
                    overrides.rows[i].f[0], overrides.rows[j].f[1], overrides.rows[i].f[1]);
                return 1;
            }
    Tsv over_cap = tsv_read(in, "over_cap.tsv", 1);
    int* over_cap_hits = calloc((size_t)over_cap.n + 1, sizeof(int));

    int errors = 0;
    WmItem* items = calloc((size_t)prices.n + OSRS_OBJ_COUNT, sizeof(WmItem));
    const char** wiki_name = calloc((size_t)prices.n + OSRS_OBJ_COUNT, sizeof(char*));
    uint16_t* obj_item = malloc(sizeof(uint16_t) * OSRS_OBJ_COUNT);
    for (int i = 0; i < OSRS_OBJ_COUNT; i++) obj_item[i] = WM_NO_ITEM;
    int n_items = 0, n_drift = 0, n_unpriced = 0, n_inverted = 0, n_floor = 0, n_over_cap = 0, n_unknown_limit = 0, n_no_ask = 0, n_no_bid = 0;
    for (int r = 0; r < prices.n; r++) {
        char** f = prices.rows[r].f;
        int id = (int)parse_int(f[0]);
        if (id >= OSRS_OBJ_COUNT || OSRS_OBJ_FORM[id] != OSRS_OBJ_FORM_NORMAL || !(OSRS_OBJ_FLAGS[id] & OSRS_OBJ_GE_TRADEABLE)) {
            fprintf(stderr, "prices drift: wiki id %d '%s' is not a GE-tradeable obj in the pinned cache\n", id, f[1]);
            n_drift++;
            continue;
        }
        int pinned = 0;
        for (int o = 0; o < overrides.n; o++)
            pinned |= strcmp(overrides.rows[o].f[0], f[1]) == 0 && strcmp(overrides.rows[o].f[1], osrs_obj_gameval_name((uint16_t)id)) == 0;
        if (!pinned && !name_like(id, f[1])) {
            fprintf(stderr, "prices join: wiki id %d '%s' -> cache '%s' (%s)\n", id, f[1], g_names[id], osrs_obj_gameval_name((uint16_t)id));
            errors++;
            continue;
        }
        WmItem it = {.obj = (uint16_t)id};
        if ((int)parse_int(f[2])) it.flags |= WM_ITEM_MEMBERS;
        if (is_absent(f[4])) it.flags |= WM_ITEM_NO_ALCH;
        else it.high_alch = parse_u32(f[4]);
        if (is_absent(f[5])) it.flags |= WM_ITEM_LIMIT_UNKNOWN, n_unknown_limit++;
        else it.limit = parse_u32(f[5]);
        int has_high = !is_absent(f[6]), has_low = !is_absent(f[8]);
        int64_t high = has_high ? parse_int(f[6]) : 0, low = has_low ? parse_int(f[8]) : 0;
        int64_t vol_high = is_absent(f[10]) ? 0 : parse_int(f[10]), vol_low = is_absent(f[11]) ? 0 : parse_int(f[11]);
        if (!has_high) high = low;
        if (!has_low) low = high;
        if (has_high && has_low && high < low) n_inverted++;
        int liquid = vol_high + vol_low >= volume_floor;
        n_floor += !liquid;
        if (!has_high || vol_high == 0 || !liquid) it.flags |= WM_ITEM_NO_ASK;
        if (!has_low || vol_low == 0 || !liquid) it.flags |= WM_ITEM_NO_BID;
        int64_t ask = high > low ? high : low, bid = high > low ? low : high;
        if (ask > WM_MAX_PRICE) {
            for (int o = 0; o < over_cap.n; o++)
                if (strcmp(over_cap.rows[o].f[0], f[1]) == 0) it.flags |= WM_ITEM_NO_ASK | WM_ITEM_NO_BID, over_cap_hits[o]++;
            if (!(it.flags & WM_ITEM_NO_ASK) || !(it.flags & WM_ITEM_NO_BID)) {
                fprintf(stderr, "prices: %d '%s' reference price %lld above WM_MAX_PRICE\n", id, f[1], (long long)ask);
                errors++;
                continue;
            }
            n_over_cap++;
            ask = bid = 0;
        }
        it.ask = (uint32_t)ask;
        it.bid = (uint32_t)bid;
        n_no_ask += !!(it.flags & WM_ITEM_NO_ASK);
        n_no_bid += !!(it.flags & WM_ITEM_NO_BID);
        assert(obj_item[id] == WM_NO_ITEM);
        obj_item[id] = (uint16_t)n_items;
        wiki_name[n_items] = f[1];
        items[n_items++] = it;
    }
    for (int id = 0; id < OSRS_OBJ_COUNT; id++) {
        if (OSRS_OBJ_FORM[id] != OSRS_OBJ_FORM_NORMAL || !(OSRS_OBJ_FLAGS[id] & OSRS_OBJ_GE_TRADEABLE) || obj_item[id] != WM_NO_ITEM) continue;
        obj_item[id] = (uint16_t)n_items;
        items[n_items++] = (WmItem){.obj = (uint16_t)id,
            .flags = (uint16_t)(WM_ITEM_NO_ASK | WM_ITEM_NO_BID | WM_ITEM_LIMIT_UNKNOWN | ((OSRS_OBJ_FLAGS[id] & OSRS_OBJ_MEMBERS) ? WM_ITEM_MEMBERS : 0)),
            .high_alch = (uint32_t)OSRS_OBJ_HIGH_ALCH[id]};
        n_unpriced++;
    }
    uint32_t unknown_limit = 0, unknown_count = 0;
    for (int i = 0; i < n_items; i++) {
        if (items[i].flags & WM_ITEM_LIMIT_UNKNOWN) continue;
        uint32_t c = 0;
        for (int j = 0; j < n_items; j++) c += !(items[j].flags & WM_ITEM_LIMIT_UNKNOWN) && items[j].limit == items[i].limit;
        if (c > unknown_count || (c == unknown_count && items[i].limit < unknown_limit)) unknown_limit = items[i].limit, unknown_count = c;
    }
    for (int i = 0; i < n_items; i++) {
        items[i].limit_key = (uint16_t)i;
        if (items[i].flags & WM_ITEM_LIMIT_UNKNOWN) items[i].limit = unknown_limit;
    }
    Tsv links = tsv_read(in, "limit_links.tsv", 2);
    for (int r = 0; r < links.n; r++) {
        int member = -1, key = -1, hits = 0;
        for (int i = 0; i < n_items; i++) {
            if (!wiki_name[i]) continue;
            if (strcmp(wiki_name[i], links.rows[r].f[0]) == 0) member = i, hits++;
            if (strcmp(wiki_name[i], links.rows[r].f[1]) == 0) key = i, hits++;
        }
        if (hits != 2 || member < 0 || key < 0 || (items[member].flags & WM_ITEM_LIMIT_UNKNOWN) || (items[key].flags & WM_ITEM_LIMIT_UNKNOWN) ||
            items[member].limit != items[key].limit || items[key].limit_key != key) {
            fprintf(stderr, "limit_links: '%s' -> '%s' does not name two priced items sharing one known limit with a root key\n", links.rows[r].f[0],
                links.rows[r].f[1]);
            errors++;
            continue;
        }
        items[member].limit_key = (uint16_t)key;
    }
    for (int o = 0; o < over_cap.n; o++)
        if (over_cap_hits[o] != 1) {
            fprintf(stderr, "over_cap: '%s' names %d over-cap priced items\n", over_cap.rows[o].f[0], over_cap_hits[o]);
            errors++;
        }
    for (int r = 0; r < exempt.n; r++) {
        int hits = 0;
        for (int i = 0; i < n_items; i++)
            if (wiki_name[i] && strcmp(wiki_name[i], exempt.rows[r].f[0]) == 0) items[i].flags |= WM_ITEM_TAX_EXEMPT, hits++;
        if (hits != 1) {
            fprintf(stderr, "tax_exempt: '%s' names %d market items\n", exempt.rows[r].f[0], hits);
            errors++;
        }
    }
    for (int i = 0; i < n_items; i++) {
        WmItem* it = &items[i];
        it->liquidation = (it->flags & WM_ITEM_NO_BID) ? 0 : it->bid - wm_tax(it->bid, it->flags);
        assert(it->ask >= it->bid);
    }
    uint32_t* value = calloc(OSRS_OBJ_COUNT, sizeof(uint32_t));
    for (int id = 0; id < OSRS_OBJ_COUNT; id++) {
        if (OSRS_OBJ_FORM[id] == OSRS_OBJ_FORM_CERT) {
            uint16_t base = OSRS_OBJ_CERT_LINK[id];
            obj_item[id] = obj_item[base];
        }
    }
    for (int id = 0; id < OSRS_OBJ_COUNT; id++)
        if (obj_item[id] != WM_NO_ITEM) value[id] = items[obj_item[id]].liquidation;
    value[gameval_obj("coins")] = 1;
    value[gameval_obj("platinum")] = 1000;

    /* Shops. */
    Tsv lines = tsv_read(in, "storeline.tsv", 10);
    Tsv shops_in = tsv_read(in, "shops.tsv", 2);
    Tsv pages = tsv_read(in, "items.tsv", 5);
    Tsv exclude = tsv_read(in, "storeline_exclude.tsv", 3);
    Tsv price_allow = tsv_read(in, "storeline_price_allow.tsv", 3);
    int* price_allow_used = calloc((size_t)price_allow.n + 1, sizeof(int));
    int64_t unknown_restock = param(&params, "unknown_restock_ticks");
    int64_t inv_size = param(&params, "shop_inv_size");

    int coins_obj = gameval_obj("coins");
    Line* out = calloc((size_t)lines.n, sizeof(Line));
    const char** shop_names = calloc((size_t)lines.n, sizeof(char*));
    uint16_t* shop_currency = calloc((size_t)lines.n, sizeof(uint16_t));
    int n_out = 0, n_shops = 0, n_dup = 0, n_drift_rows = 0, n_not_coins = 0, n_noncoin_unjoined = 0, n_npc_buyers = 0, n_excluded = 0;
    int* exclude_used = calloc((size_t)exclude.n + 1, sizeof(int));
    for (int r = 0; r < lines.n; r++) {
        char** f = lines.rows[r].f;
        const char *shop = f[0], *item = f[1], *currency = f[2], *stock = f[3];
        int curr_obj = currency_obj_of(currency);
        if (curr_obj < 0) {
            n_not_coins++;
            continue;
        }
        if (strcmp(stock, "N/A") == 0) {
            n_npc_buyers++;
            continue;
        }
        int ex = -1;
        for (int e = 0; e < exclude.n; e++)
            if (strcmp(exclude.rows[e].f[0], shop) == 0 && (strcmp(exclude.rows[e].f[1], "*") == 0 || strcmp(exclude.rows[e].f[1], item) == 0)) ex = e;
        if (ex >= 0) {
            exclude_used[ex]++;
            n_excluded++;
            continue;
        }
        int obj = -1;
        for (int o = 0; o < overrides.n; o++)
            if (strcmp(overrides.rows[o].f[0], item) == 0) obj = gameval_obj(overrides.rows[o].f[1]);
        if (obj < 0) {
            char page[512];
            snprintf(page, sizeof(page), "%s", item);
            char* hash = strchr(page, '#');
            const char* version = NULL;
            if (hash) *hash = 0, version = hash + 1;
            int page_rows = 0;
            for (int p = 0; p < pages.n; p++) page_rows += strcmp(pages.rows[p].f[0], page) == 0;
            int cand[256], n_cand = 0, newer = 0;
            for (int p = 0; p < pages.n; p++) {
                char** pf = pages.rows[p].f;
                int by_name = !version && strcmp(pf[3], item) == 0;
                int by_page = strcmp(pf[0], page) == 0 &&
                    (version ? strcmp(pf[1], version) == 0 : (strcmp(pf[2], "1") == 0 || page_rows == 1));
                if (!by_name && !by_page) continue;
                char ids[1024];
                snprintf(ids, sizeof(ids), "%s", pf[4]);
                for (char* tok = strtok(ids, ","); tok; tok = strtok(NULL, ",")) {
                    newer |= is_int(tok) && parse_int(tok) >= OSRS_OBJ_COUNT;
                    if (!is_int(tok) || !name_like((int)parse_int(tok), pf[3])) continue;
                    int id = (int)parse_int(tok), seen = 0;
                    for (int c = 0; c < n_cand; c++) seen |= cand[c] == id;
                    if (!seen) assert(n_cand < 256), cand[n_cand++] = id;
                }
            }
            int n_market = 0;
            for (int c = 0; c < n_cand; c++)
                if (obj_item[cand[c]] != WM_NO_ITEM) n_market++, obj = cand[c];
            if (n_cand == 1) obj = cand[0];
            else if (n_market != 1) obj = -1;
            if (obj < 0 && n_cand == 0 && newer) {
                fprintf(stderr, "shop drift: %s\t%s has only ids newer than the pinned cache\n", shop, item);
                n_drift_rows++;
                continue;
            }
            if (obj < 0 && curr_obj != coins_obj) {
                n_noncoin_unjoined++;
                continue;
            }
            if (obj < 0) {
                fprintf(stderr, "shop join: %s\t%s\t%s", shop, item, n_cand ? "ambiguous ids" : "no infobox row with a cache-named id");
                for (int c = 0; c < n_cand; c++) fprintf(stderr, " %d:%s", cand[c], osrs_obj_gameval_name((uint16_t)cand[c]));
                fprintf(stderr, "\n");
                errors++;
                continue;
            }
        }
        int64_t listed = is_int(f[8]) ? parse_int(f[8]) : -1;
        if (curr_obj != coins_obj && listed > UINT32_MAX) {
            n_noncoin_unjoined++;
            continue;
        }
        int s = -1;
        for (int i = 0; i < n_shops; i++)
            if (strcmp(shop_names[i], shop) == 0) s = i;
        if (s < 0) s = n_shops, shop_names[n_shops] = shop, shop_currency[n_shops++] = (uint16_t)curr_obj;
        else if (shop_currency[s] != (uint16_t)curr_obj) {
            n_noncoin_unjoined++;
            continue;
        }
        Line l = {.shop = s, .obj = obj, .currency = curr_obj, .item = item};
        if (strcmp(stock, "\xe2\x88\x9e") == 0) l.infinite = 1;
        else l.stock = (int)parse_int(stock);
        const char* restock = f[7];
        l.restock = is_int(restock) && parse_int(restock) > 0 ? parse_u32(restock) : (uint32_t)unknown_restock;
        l.sell_mul = parse_mul(f[4]);
        l.buy_mul = parse_mul(f[5]);
        l.delta = parse_mul(f[6]);
        l.no_buy = !is_int(f[9]);
        l.listed = is_int(f[8]) ? parse_int(f[8]) : -1;
        int dup = 0;
        for (int i = 0; i < n_out; i++) dup |= out[i].shop == s && out[i].obj == obj;
        if (dup) {
            n_dup++;
            continue;
        }
        out[n_out++] = l;
    }
    for (int e = 0; e < exclude.n; e++)
        if (!exclude_used[e]) {
            fprintf(stderr, "storeline_exclude: %s\t%s matches no row\n", exclude.rows[e].f[0], exclude.rows[e].f[1]);
            errors++;
        }
    if (errors) {
        fprintf(stderr, "gen_world_market: %d errors\n", errors);
        return 1;
    }

    /* Rows grouped by shop in shop order, stable within a shop. */
    WsShop* shops = calloc((size_t)n_shops, sizeof(WsShop));
    WsStockRow* rows = calloc((size_t)n_out, sizeof(WsStockRow));
    int n_rows = 0, n_price_mismatch = 0, n_buy_mismatch = 0, n_fixed = 0, n_mixed = 0, n_general = 0, max_rows = 0;
    for (int s = 0; s < n_shops; s++) {
        WsShop* sh = &shops[s];
        sh->first_row = (uint32_t)n_rows;
        sh->currency_obj = shop_currency[s];
        for (int i = 0; i < shops_in.n; i++)
            if (strcmp(shops_in.rows[i].f[0], shop_names[s]) == 0 && strstr(shops_in.rows[i].f[1], "General store")) sh->flags |= WS_SHOP_GENERAL;
        n_general += !!(sh->flags & WS_SHOP_GENERAL);
        for (int i = 0; i < n_out; i++) {
            Line* l = &out[i];
            if (l->shop != s) continue;
            uint32_t val = (l->currency != coins_obj && l->delta == 0 && l->listed >= 0 && l->listed <= UINT32_MAX)
                ? (uint32_t)l->listed : (uint32_t)OSRS_OBJ_VALUE[l->obj];
            WsStockRow row = {.obj = (uint16_t)l->obj, .restock_ticks = l->restock, .stock = l->stock,
                .value = val, .sell_mul = l->sell_mul, .buy_mul = l->buy_mul, .delta = l->delta};
            if (l->infinite) row.flags |= WS_ROW_INFINITE;
            if (l->no_buy || !(OSRS_OBJ_FLAGS[l->obj] & OSRS_OBJ_TRADEABLE)) row.flags |= WS_ROW_NO_BUY;
            if (l->delta == 0 && l->listed >= 0 && l->listed != ws_price_player_buys(row.value, row.sell_mul, 0, row.stock, row.stock))
                row.flags |= WS_ROW_FIXED_PRICE, row.fixed_price = (uint32_t)l->listed, n_fixed++,
                fprintf(stderr, "fixed price: %s\t%s\twiki sells %lld\tformula %u\n", shop_names[s], l->item, (long long)l->listed,
                    ws_price_player_buys(row.value, row.sell_mul, 0, row.stock, row.stock));
            rows[n_rows++] = row;
            sh->n_rows++;
        }
        if (sh->n_rows > max_rows) max_rows = sh->n_rows;
        int best = 0;
        for (uint32_t a = sh->first_row; a < sh->first_row + sh->n_rows; a++) {
            int votes = 0;
            for (uint32_t b = sh->first_row; b < sh->first_row + sh->n_rows; b++)
                votes += rows[a].sell_mul == rows[b].sell_mul && rows[a].buy_mul == rows[b].buy_mul && rows[a].delta == rows[b].delta;
            if (votes > best) best = votes, sh->sell_mul = rows[a].sell_mul, sh->buy_mul = rows[a].buy_mul, sh->delta = rows[a].delta;
        }
        if ((sh->flags & WS_SHOP_GENERAL) && best != sh->n_rows) {
            fprintf(stderr, "general store %s: %d of %u rows share the multipliers %u/%u/%u used for sold-in items\n", shop_names[s], best, sh->n_rows,
                sh->sell_mul, sh->buy_mul, sh->delta);
            n_mixed++;
        }
    }
    for (int r = 0; r < lines.n; r++) {
        char** f = lines.rows[r].f;
        if (currency_obj_of(f[2]) < 0) continue;
        for (int i = 0; i < n_out; i++) {
            Line* l = &out[i];
            if (l->item != f[1] || strcmp(shop_names[l->shop], f[0]) != 0) continue;
            uint32_t v = (uint32_t)OSRS_OBJ_VALUE[l->obj];
            if (l->delta > 0 && is_int(f[8]) && parse_int(f[8]) != ws_price_player_buys(v, l->sell_mul, l->delta, l->stock, l->stock)) {
                int allowed = -1;
                for (int a = 0; a < price_allow.n; a++)
                    if (strcmp(price_allow.rows[a].f[0], f[0]) == 0 && strcmp(price_allow.rows[a].f[1], f[1]) == 0) allowed = a;
                fprintf(stderr, "listed price%s: %s\t%s\twiki sells %s\tformula %u (value %u, mul %u, delta %u)\n", allowed < 0 ? "" : " (allowed)", f[0], f[1],
                    f[8], ws_price_player_buys(v, l->sell_mul, l->delta, l->stock, l->stock), v, l->sell_mul, l->delta);
                if (allowed < 0) errors++;
                else price_allow_used[allowed]++;
                n_price_mismatch++;
            }
            if (is_int(f[9]) && parse_int(f[9]) != ws_price_player_sells(v, l->buy_mul, l->delta, l->stock, l->stock)) {
                fprintf(stderr, "listed buy: %s\t%s\twiki buys %s\tformula %u\n", f[0], f[1], f[9], ws_price_player_sells(v, l->buy_mul, l->delta,
                    l->stock, l->stock));
                n_buy_mismatch++;
            }
        }
    }
    for (int a = 0; a < price_allow.n; a++)
        if (!price_allow_used[a]) {
            fprintf(stderr, "storeline_price_allow: %s\t%s matches no mismatched row\n", price_allow.rows[a].f[0], price_allow.rows[a].f[1]);
            errors++;
        }
    if (errors) {
        fprintf(stderr, "gen_world_market: %d errors\n", errors);
        return 1;
    }

    FILE* mf = open_out(argv[3]);
    fprintf(mf, "/* Generated by ocean/osrs/tools/gen_world_market.c from ocean/osrs/tools/world_market/. Do not edit. Types in ocean/osrs/world/world_market.h. */\n");
    char stamp[1024];
    snprintf(stamp, sizeof(stamp), "%s/prices.tsv", in);
    FILE* pf = fopen(stamp, "r");
    assert(pf && fgets(stamp, sizeof(stamp), pf));
    fclose(pf);
    stamp[strcspn(stamp, "\n")] = 0;
    for (char* c = stamp; *c; c++)
        if (*c == '*') *c = '.';
    fprintf(mf, "/* Snapshot: %s */\n", stamp + 2);
    fprintf(mf, "#ifndef WORLD_MARKET_GENERATED_H\n#define WORLD_MARKET_GENERATED_H\n\n");
    fprintf(mf, "#define WM_ITEM_COUNT %d\n#define WM_OBJ_COUNT %d\n#define WM_OBJ_SOURCE_HASH 0x%016llxULL\n", n_items, OSRS_OBJ_COUNT,
        (unsigned long long)OSRS_OBJ_SOURCE_HASH);
    fprintf(mf, "#define WM_VOLUME_FLOOR_PER_DAY %lld\n#define WM_UNKNOWN_LIMIT %u\n\n", (long long)volume_floor, unknown_limit);
    fprintf(mf, "/* obj, flags, limit_key, pad, ask, bid, limit, high_alch, liquidation */\n");
    fprintf(mf, "static const WmItem WM_ITEMS[%d] = {\n", n_items);
    for (int i = 0; i < n_items; i++) {
        WmItem* it = &items[i];
        fprintf(mf, "    {%u, %u, %u, 0, %u, %u, %u, %u, %u},\n", it->obj, it->flags, it->limit_key, it->ask, it->bid, it->limit, it->high_alch,
            it->liquidation);
    }
    fprintf(mf, "};\n\nstatic const uint16_t WM_OBJ_ITEM[%d] = {", OSRS_OBJ_COUNT);
    for (int i = 0; i < OSRS_OBJ_COUNT; i++) fprintf(mf, "%s%u,", i % 24 ? "" : "\n    ", obj_item[i]);
    fprintf(mf, "\n};\n\nstatic const uint32_t WM_LIQUIDATION_VALUE[%d] = {", OSRS_OBJ_COUNT);
    for (int i = 0; i < OSRS_OBJ_COUNT; i++) fprintf(mf, "%s%u,", i % 16 ? "" : "\n    ", value[i]);
    fprintf(mf, "\n};\n\n#endif\n");
    fclose(mf);

    FILE* sf = open_out(argv[4]);
    fprintf(sf, "/* Generated by ocean/osrs/tools/gen_world_market.c from ocean/osrs/tools/world_market/. Do not edit. Types in ocean/osrs/world/world_shop.h. */\n");
    fprintf(sf, "#ifndef WORLD_SHOP_GENERATED_H\n#define WORLD_SHOP_GENERATED_H\n\n");
    fprintf(sf, "#define WS_SHOP_COUNT %d\n#define WS_ROW_COUNT %d\n#define WS_MAX_SHOP_ROWS %d\n", n_shops, n_rows, max_rows);
    fprintf(sf, "#define WS_UNKNOWN_RESTOCK_TICKS %lld\n#define WS_NON_STOCK_DECAY_TICKS %lld\n#define WS_INV_SIZE %lld\n#define WS_INFINITE_PURCHASE_CAP %lld\n\n",
        (long long)unknown_restock, (long long)param(&params, "non_stock_decay_ticks"), (long long)inv_size,
        (long long)param(&params, "infinite_stock_purchase_cap"));
    fprintf(sf, "/* first_row, n_rows, flags, sell_mul, buy_mul, delta (1/10000), currency_obj */\nstatic const WsShop WS_SHOPS[%d] = {\n", n_shops);
    for (int s = 0; s < n_shops; s++)
        fprintf(sf, "    {%u, %u, %u, 0, %u, %u, %u, %u, 0},\n", shops[s].first_row, shops[s].n_rows, shops[s].flags, shops[s].sell_mul, shops[s].buy_mul,
            shops[s].delta, shops[s].currency_obj);
    fprintf(sf, "};\n\n/* obj, restock_ticks, stock, value, sell_mul, buy_mul, delta, fixed_price, flags */\nstatic const WsStockRow WS_ROWS[%d] = {\n", n_rows);
    for (int r = 0; r < n_rows; r++)
        fprintf(sf, "    {%u, %u, %d, %u, %u, %u, %u, %u, %u},\n", rows[r].obj, rows[r].restock_ticks, rows[r].stock, rows[r].value, rows[r].sell_mul,
            rows[r].buy_mul, rows[r].delta, rows[r].fixed_price, rows[r].flags);
    fprintf(sf, "};\n\nstatic const char* const WS_SHOP_NAMES[%d] = {\n", n_shops);
    for (int s = 0; s < n_shops; s++) {
        fprintf(sf, "    \"");
        for (const char* c = shop_names[s]; *c; c++) {
            if (*c == '"' || *c == '\\') fputc('\\', sf);
            fputc(*c, sf);
        }
        fprintf(sf, "\",\n");
    }
    fprintf(sf, "};\n\n#endif\n");
    fclose(sf);

    printf("market: %d wiki rows not GE-tradeable objs in the pinned cache (newer content), %d cache GE objs with no wiki row (no reference, limit unknown)\n",
        n_drift, n_unpriced);
    printf("market: %d items, %d inverted high<low (ask/bid swapped), %d under the volume floor %lld/day, %d no reference ask, %d no reference bid, "
           "%d unknown limits take %u (the limit of %u known-limit items), %d illiquid items priced above WM_MAX_PRICE have ask = bid = 0\n", n_items, n_inverted,
           n_floor, (long long)volume_floor, n_no_ask, n_no_bid, n_unknown_limit, unknown_limit, unknown_count, n_over_cap);
    printf("shops: %d shops (%d general), %d rows (max %d per shop), skipped %d non-item-currency rows, %d unjoined non-coin rows, %d fixed-price NPC buyer rows, %d excluded rows, "
           "%d duplicate (shop, obj) rows of wiki shop versions keep the first, %d rows of content newer than the cache, %d delta-0 lines take the wiki listed price, %d listed shop sell prices and %d listed shop buy prices disagree with the wiki formula at default stock, "
           "%d general stores with mixed row multipliers\n", n_shops, n_general, n_rows,
        max_rows, n_not_coins, n_noncoin_unjoined, n_npc_buyers, n_excluded, n_dup, n_drift_rows, n_fixed, n_price_mismatch, n_buy_mismatch, n_mixed);

    return 0;
}
