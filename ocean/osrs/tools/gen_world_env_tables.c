/* Static tables of the open-world env wrapper: menu verbs per obj, spawned npc and loc def, the far-walk ring, the post-tutorial template,
 * the requirements of the edges a loc op traverses (item names from world_env/item_variations.tsv).
 *
 * ocean/osrs/tools/world_regen.sh builds and runs this generator with world_npc_row_order.tsv.
 *
 * Menus are the client's: obj iops from opcodes 35-39 with iop5 defaulting to "Drop" (ItemComposition inventoryActions), ground ops from
 * opcodes 30-34 with op3 defaulting to "Take" and "Hidden" removed (groundActions), npc ops with "Hidden" removed (npc_decode), a multinpc's empty op
 * slots filled from its views in order (the per-agent view decides at the click). Npc rows: every type that spawns in world.bin, that a sheep turns
 * into when sheared (shear.tsv), that quest content spawns as an owned npc (SPAWN_OWNED) or changes an npc into (CHANGE_TYPE), or that a Slayer task kill can turn into (superiors.tsv). Loc ops come from world.bin, which bakes them from the cache. Verb kinds come from world_env/verbs.tsv, the template
 * from world_env/template.tsv. */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "ocean/osrs/cache/osrs_cache_gameval.h"
#include "ocean/osrs/cache/osrs_cache_item.h"
#include "ocean/osrs/world/world_cache.h"
#include "ocean/osrs/world/gen/npc_data.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_content_generated.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_text_generated.h"

enum { TARGET_OBJ, TARGET_NPC, TARGET_LOC, TARGET_COUNT, KIND_MAX = 8, VERB_MAX = 128, NPC_ID_LIMIT = 1 << 16, TEMPLATE_MAX = 28 };
static const char* const TARGET_NAMES[TARGET_COUNT] = {"obj", "npc", "loc"};

typedef struct {
    char op[64];
    int target, kind;
} Verb;

static Verb verbs[VERB_MAX];
static int verb_count;
static char kind_names[TARGET_COUNT][KIND_MAX][32];
static int kind_count[TARGET_COUNT];

static void fail(const char* what, const char* detail) {
    fprintf(stderr, "gen_world_env_tables: %s %s\n", what, detail);
    exit(1);
}

static FILE* open_or_die(const char* dir, const char* name, const char* mode) {
    char path[4096];
    snprintf(path, sizeof(path), "%s%s%s", dir, name ? "/" : "", name ? name : "");
    FILE* f = fopen(path, mode);
    if (!f) fail("cannot open", path);
    return f;
}

static int split_tabs(char* line, char** cols, int max) {
    int n = 0;
    line[strcspn(line, "\r\n")] = 0;
    for (char* p = line; n < max;) {
        cols[n++] = p;
        char* tab = strchr(p, '\t');
        if (!tab) break;
        *tab = 0;
        p = tab + 1;
    }
    return n;
}

static void load_verbs(const char* dir) {
    FILE* f = open_or_die(dir, "verbs.tsv", "r");
    char line[512];
    for (int t = 0; t < TARGET_COUNT; t++) kind_count[t] = 2;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char* c[3];
        if (split_tabs(line, c, 3) != 3) fail("verbs.tsv: bad row", line);
        int target = -1;
        for (int t = 0; t < TARGET_COUNT; t++)
            if (!strcmp(c[0], TARGET_NAMES[t])) target = t;
        if (target < 0) fail("verbs.tsv: unknown target", c[0]);
        int kind = -1;
        for (int k = 2; k < kind_count[target]; k++)
            if (!strcmp(kind_names[target][k], c[2])) kind = k;
        if (kind < 0) {
            if (kind_count[target] == KIND_MAX) fail("verbs.tsv: more than 6 kinds for", c[0]);
            kind = kind_count[target]++;
            snprintf(kind_names[target][kind], sizeof(kind_names[0][0]), "%s", c[2]);
        }
        if (verb_count == VERB_MAX) fail("verbs.tsv:", "too many rows");
        Verb* v = &verbs[verb_count++];
        snprintf(v->op, sizeof(v->op), "%s", c[1]);
        v->target = target, v->kind = kind;
    }
    fclose(f);
}

static int verb_kind(int target, const char* op) {
    if (!op) return 0;
    for (int i = 0; i < verb_count; i++)
        if (verbs[i].target == target && !strcasecmp(verbs[i].op, op)) return verbs[i].kind;
    return 1;
}

static uint32_t pack_kinds(int target, const char* const ops[5]) {
    uint32_t bits = 0;
    for (int k = 0; k < 5; k++) bits |= (uint32_t)verb_kind(target, ops[k]) << (3 * k);
    return bits;
}

static int gv_obj(const GamevalTable* gv, const char* name) {
    for (int i = 0; i < gv->limit; i++)
        if (gv->names[i] && !strcmp(gv->names[i], name)) return i;
    fail("desert_heat.tsv: unknown obj gameval", name);
    return -1;
}

/* world_env/desert_heat.tsv: per worn obj interval ticks (armour categories, protective gear), waterskins by doses, evaporating containers,
   and the hot and cool boxes with the hot boxes' bounding box. */
static void emit_desert_heat(FILE* out, const char* dir, const GamevalTable* gv, const int* category, int n_obj) {
    enum { BOX_MAX = 32, ROW_MAX = 64 };
    int armour[ROW_MAX][2], gear[ROW_MAX][2], skin[5] = {-1, -1, -1, -1, -1}, evap[ROW_MAX][2], box[2][BOX_MAX][4];
    int na = 0, ng = 0, ne = 0, nb[2] = {0, 0};
    FILE* f = open_or_die(dir, "desert_heat.tsv", "r");
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char* c[4];
        if (split_tabs(line, c, 4) != 4) fail("desert_heat.tsv: bad row", line);
        if (!strcmp(c[0], "armour")) armour[na][0] = atoi(c[1]), armour[na++][1] = atoi(c[2]);
        else if (!strcmp(c[0], "gear")) gear[ng][0] = gv_obj(gv, c[1]), gear[ng++][1] = atoi(c[2]);
        else if (!strcmp(c[0], "skin")) skin[atoi(c[2])] = gv_obj(gv, c[1]);
        else if (!strcmp(c[0], "evaporate")) evap[ne][0] = gv_obj(gv, c[1]), evap[ne++][1] = gv_obj(gv, c[2]);
        else if (!strcmp(c[0], "hot") || !strcmp(c[0], "cool")) {
            int k = c[0][0] == 'c', *b = box[k][nb[k]++];
            if (sscanf(c[1], "%d %d %d %d", &b[0], &b[1], &b[2], &b[3]) != 4 || b[0] > b[2] || b[1] > b[3]) fail("desert_heat.tsv: bad box", c[1]);
        } else fail("desert_heat.tsv: unknown kind", c[0]);
    }
    fclose(f);
    for (int d = 0; d < 5; d++)
        if (skin[d] < 0) fail("desert_heat.tsv:", "a waterskin dose has no row");
    int n = 0;
    fprintf(out, "/* Desert heat (world_env/desert_heat.tsv): interval ticks a worn obj adds, sorted by obj; waterskins by doses; evaporating water\n"
                 "   containers and what is left; hot and cool plane-0 boxes (x0 y0 x1 y1) and the hot boxes' bounding box. */\n");
    fprintf(out, "#define WORLD_ENV_HEAT_BASE 150\nstatic const struct {\n    uint16_t obj;\n    int16_t ticks;\n} WORLD_ENV_HEAT[] = {");
    for (int o = 0; o < n_obj; o++) {
        int ticks = 0, hit = 0;
        for (int i = 0; i < ng; i++)
            if (gear[i][0] == o) ticks = gear[i][1], hit = 1;
        for (int i = 0; i < na && !hit; i++)
            if (armour[i][0] == category[o]) ticks = armour[i][1], hit = 1;
        if (hit) fprintf(out, "%s{%d, %d},", n++ % 8 ? " " : "\n    ", o, ticks);
    }
    fprintf(out, "\n};\n#define WORLD_ENV_HEAT_COUNT %d\nstatic const uint16_t WORLD_ENV_WATERSKIN[5] = {%d, %d, %d, %d, %d};\n", n, skin[0], skin[1], skin[2],
            skin[3], skin[4]);
    fprintf(out, "#define WORLD_ENV_EVAPORATE_COUNT %d\nstatic const uint16_t WORLD_ENV_EVAPORATE[%d][2] = {", ne, ne);
    for (int i = 0; i < ne; i++) fprintf(out, "{%d, %d},", evap[i][0], evap[i][1]);
    int bb[4] = {1 << 30, 1 << 30, 0, 0};
    for (int k = 0; k < 2; k++) {
        fprintf(out, "};\n#define WORLD_ENV_%s_COUNT %d\nstatic const uint16_t WORLD_ENV_%s[%d][4] = {", k ? "COOL" : "HOT", nb[k], k ? "COOL" : "HOT", nb[k]);
        for (int i = 0; i < nb[k]; i++) {
            const int* b = box[k][i];
            fprintf(out, "{%d, %d, %d, %d},", b[0], b[1], b[2], b[3]);
            for (int j = 0; j < 2 && !k; j++) bb[j] = b[j] < bb[j] ? b[j] : bb[j], bb[j + 2] = b[j + 2] > bb[j + 2] ? b[j + 2] : bb[j + 2];
        }
    }
    fprintf(out, "};\n#define WORLD_ENV_HOT_X0 %d\n#define WORLD_ENV_HOT_Y0 %d\n#define WORLD_ENV_HOT_X1 %d\n#define WORLD_ENV_HOT_Y1 %d\n\n", bb[0], bb[1], bb[2], bb[3]);
}

/* Edge requirements (shortest-path Transport-TSV-format.md, the parser's ItemRequirementParser and TransportItems.hasQuantity) of every
   OSRS_WORLD_EDGE_TRAVERSED edge a loc op takes and every npc-owned edge, compiled to OsrsWorldReqTerm runs; any other requirement compiles
   to NEVER. */
enum { REQ_TERMS_MAX = 65535, VARIATIONS_MAX = 128, VARIATION_IDS_MAX = 512, OPTS_MAX = 8192 };
static const char* const SKILL_NAMES[] = {
    "Attack", "Defence", "Strength", "Hitpoints", "Ranged", "Prayer", "Magic", "Cooking", "Woodcutting", "Fletching", "Fishing", "Firemaking",
    "Crafting", "Smithing", "Mining", "Herblore", "Agility", "Thieving", "Slayer", "Farming", "Runecraft", "Hunter", "Construction", "Sailing"};
static char variation_name[VARIATIONS_MAX][64];
static int variation_ids[VARIATIONS_MAX][VARIATION_IDS_MAX], variation_n[VARIATIONS_MAX], variation_count;
static OsrsWorldReqTerm req_terms[REQ_TERMS_MAX];
static int req_term_count;
static uint32_t opt_edge[OPTS_MAX];

static void load_variations(const char* dir) {
    FILE* f = open_or_die(dir, "item_variations.tsv", "r");
    static char line[16384];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char* c[4];
        if (split_tabs(line, c, 4) < 2 || variation_count == VARIATIONS_MAX) fail("item_variations.tsv: bad row", line);
        snprintf(variation_name[variation_count], 64, "%s", c[0]);
        for (char* p = c[1]; *p; p += *p == ',') variation_ids[variation_count][variation_n[variation_count]++] = (int)strtol(p, &p, 10);
        variation_count++;
    }
    fclose(f);
}

/* Slot of cache varp v in the quest var store, -1 when the store does not track it. */
static int quest_slot(int v) {
    for (int i = 0; i < OSRS_QUEST_VARP_COUNT; i++)
        if (OSRS_QUEST_VARP_CACHE_ID[i] == v) return i;
    return -1;
}

static int quest_has_content(int q) {
    for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++)
        if (OSRS_QUEST_CONTENT_QUESTS[i] == q) return 1;
    return 0;
}

/* A quest script node writes var slot bits lo..hi (a content file may write a quest's progress varp, mage_arena.qst its magearena). */
static int script_writes(int slot, int lo, int hi) {
    for (size_t n = 0; n < sizeof(OSRS_QUEST_NODES) / sizeof(OSRS_QUEST_NODES[0]); n++) {
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
        if (x->kind != OSRS_QN_EFFECT) continue;
        OsrsQuestVarRef r;
        if (x->a == OSRS_QE_SET_VAR || x->a == OSRS_QE_ADD_VAR) r = OSRS_QUEST_VAR_REFS[x->b];
        else if (x->a == OSRS_QE_DELIVER) r = OSRS_QUEST_VAR_REFS[x->c & 0xFFFF];
        else if (x->a == OSRS_QE_COMPLETE) r = OSRS_QUEST_DEFS[x->b].progress;
        else continue;
        if (r.varp == slot && r.lo <= hi && lo <= r.hi) return 1;
    }
    return 0;
}

/* Some content writes var slot bits lo..hi: the slot is not a quest's progress varp, or it is one of a quest with content there, or a
   script writes it. A var nothing writes holds 0 for good. */
static int var_live(int slot, int lo, int hi) {
    int progress = 0;
    for (int q = 0; q < OSRS_QUEST_COUNT; q++) {
        OsrsQuestVarRef r = OSRS_QUEST_DEFS[q].progress;
        if (r.varp != slot || r.lo > hi || lo > r.hi) continue;
        if (quest_has_content(q)) return 1;
        progress = 1;
    }
    return !progress || script_writes(slot, lo, hi);
}

static int push_term(OsrsWorldReqTerm t) {
    if (req_term_count == REQ_TERMS_MAX) fail("edge requirements:", "more terms than REQ_TERMS_MAX");
    req_terms[req_term_count++] = t;
    return t.kind != OSRS_WORLD_REQ_NEVER;
}

/* One ID<op>VALUE clause of the Varbits or VarPlayers column. */
static int compile_var(const CacheGroup* varbits, char* clause, int varbit) {
    char* p;
    int id = (int)strtol(clause, &p, 10), lo = 0, hi = 31;
    uint8_t kind = *p == '=' ? OSRS_WORLD_REQ_VAR_EQ : *p == '>' ? OSRS_WORLD_REQ_VAR_GT : *p == '<' ? OSRS_WORLD_REQ_VAR_LT : 0;
    if (!kind || p == clause) fail("edge requirement: bad var clause", clause);
    uint32_t value = (uint32_t)strtoul(p + 1, NULL, 10);
    if (varbit) {
        int found = 0;
        for (int i = 0; i < varbits->file_count && !found; i++) {
            if (varbits->file_ids[i] != id) continue;
            CacheBuf b = {varbits->files[i].data, varbits->files[i].data + varbits->files[i].size};
            for (int op = cache_u8(&b); op; op = cache_u8(&b)) id = cache_u16(&b), lo = cache_u8(&b), hi = cache_u8(&b), found = op == 1;
        }
        if (!found) fail("edge requirement: no varbit", clause);
    }
    int slot = quest_slot(id);
    if (slot >= 0 && var_live(slot, lo, hi)) return push_term((OsrsWorldReqTerm){value, (uint16_t)slot, kind, (uint8_t)lo, (uint8_t)hi, 0});
    if (kind == OSRS_WORLD_REQ_VAR_EQ ? value == 0 : kind == OSRS_WORLD_REQ_VAR_LT && value > 0) return 1;
    return push_term((OsrsWorldReqTerm){.kind = OSRS_WORLD_REQ_NEVER});
}

/* The Items column: AND of OR groups of NAME=qty; an UNLOCK_ alternative is NEVER, kept only when its group has nothing else. */
static int compile_items(char* items, int n_obj) {
    int ok = 1;
    for (char* and = strtok(items, "&"); and; and = strtok(NULL, "&")) {
        int first = req_term_count, open = 0;
        for (char *or = and, *next; or; or = next) {
            next = strchr(or, '|');
            if (next) *next++ = 0;
            if (!*or) continue;
            char* eq = strchr(or, '=');
            if (!eq) fail("edge requirement: bad item", or);
            *eq = 0;
            uint32_t qty = (uint32_t)atoi(eq + 1);
            if (!strncmp(or, "UNLOCK_", 7)) continue;
            int v = -1, single = (int)strtol(or, NULL, 10);
            for (int i = 0; i < variation_count && *or > '9'; i++)
                if (!strcmp(variation_name[i], or)) v = i;
            if (*or > '9' && v < 0) fail("edge requirement: unknown item name", or);
            for (int i = 0; i < (v < 0 ? 1 : variation_n[v]); i++) {
                int obj = v < 0 ? single : variation_ids[v][i];
                if (obj < n_obj) open |= push_term((OsrsWorldReqTerm){qty, (uint16_t)obj, OSRS_WORLD_REQ_ITEM, 0, 0, 1});
            }
        }
        if (req_term_count == first) push_term((OsrsWorldReqTerm){.kind = OSRS_WORLD_REQ_NEVER});
        req_terms[req_term_count - 1].or_next = 0;
        ok &= open;
    }
    return ok;
}

/* Skills=..;Items=..;Quests=..;Varbits=..;VarPlayers=.. (osrs_world_bake.h wb_load_edges); the whole requirement is one NEVER term when
   some AND part can never hold. */
static void compile_req(const CacheGroup* varbits, const char* text, int n_obj) {
    char buf[1024], *section = "";
    snprintf(buf, sizeof(buf), "%s", text);
    int first = req_term_count, ok = 1;
    for (char *clause = buf, *next; clause; clause = next) {
        next = strchr(clause, ';');
        if (next) *next++ = 0;
        char* eq = strchr(clause, '=');
        static const char* const SECTIONS[5] = {"Skills", "Items", "Quests", "Varbits", "VarPlayers"};
        for (int k = 0; k < 5 && eq; k++)
            if ((size_t)(eq - clause) == strlen(SECTIONS[k]) && !strncmp(clause, SECTIONS[k], strlen(SECTIONS[k]))) section = (char*)SECTIONS[k], clause = eq + 1;
        if (!*clause) continue;
        if (!strcmp(section, "Skills")) {
            char* name = strchr(clause, ' ');
            int s = -1;
            for (int k = 0; name && k < (int)(sizeof(SKILL_NAMES) / sizeof(SKILL_NAMES[0])); k++)
                if (!strcmp(SKILL_NAMES[k], name + 1)) s = k;
            if (s < 0) fail("edge requirement: unknown skill", clause);
            push_term((OsrsWorldReqTerm){(uint32_t)atoi(clause), (uint16_t)s, OSRS_WORLD_REQ_SKILL, 0, 0, 0});
        } else if (!strcmp(section, "Quests")) {
            int q = -1;
            for (int k = 0; k < OSRS_QUEST_COUNT; k++)
                if (!strcmp(OSRS_QUEST_DISPLAY_NAMES[k], clause)) q = k;
            if (q < 0) fail("edge requirement: unknown quest", clause);
            ok &= push_term(quest_has_content(q) ? (OsrsWorldReqTerm){0, (uint16_t)q, OSRS_WORLD_REQ_QUEST, 0, 0, 0}
                                                 : (OsrsWorldReqTerm){.kind = OSRS_WORLD_REQ_NEVER});
        } else if (!strcmp(section, "Items")) {
            ok &= compile_items(clause, n_obj);
        } else if (!strcmp(section, "Varbits") || !strcmp(section, "VarPlayers")) {
            ok &= compile_var(varbits, clause, section[3] == 'b');
        } else {
            fail("edge requirement: no section", text);
        }
    }
    if (!ok) req_term_count = first, push_term((OsrsWorldReqTerm){.kind = OSRS_WORLD_REQ_NEVER});
}

/* Npc def d's client ops, a multinpc's empty slots filled from its views in order. */
static void npc_ops(const CacheGroup* npcs, const NpcDef* d, const char* ops[5]) {
    for (int k = 0; k < 5; k++) ops[k] = d->ops[k];
    for (int v = 0; v <= d->multi_count; v++) {
        int view = v < d->multi_count ? d->multi_ids[2 * v] << 8 | d->multi_ids[2 * v + 1] : d->multi_fallback ? d->multi_fallback[0] << 8 | d->multi_fallback[1] : 0xFFFF;
        const CacheFile* vf = view == 0xFFFF ? NULL : cache_group_file(npcs, view);
        if (!vf) continue;
        NpcDef vd = npc_decode(vf);
        for (int k = 0; k < 5; k++)
            if (!ops[k]) ops[k] = vd.ops[k];
    }
}

/* Npc travel: per (npc spawn, op), sorted, the spawn's world.bin edges whose op string is that client op (Talk-to left to dialogue
   content), one option per landing, NEVER requirements dropped; an option's fare is its COINS requirement. The client ops are the ones the
   agent can see: of a quest multinpc (OSRS_QUEST_MULTIS) each view's, one row per view carrying the op (rows of one key in view order); of
   any other multinpc its fresh (var 0) view's; else the npc's own. */
static void emit_npc_travel(FILE* out, const OsrsWorldStatic* w, const CacheGroup* npcs, const uint16_t* first) {
    int coins = -1;
    for (int i = 0; i < variation_count; i++)
        if (!strcmp(variation_name[i], "COINS")) coins = variation_ids[i][0];
    if (coins < 0) fail("item_variations.tsv:", "no COINS row");
    fprintf(out, "/* Npc travel options (gen_world_env_tables emit_npc_travel): per (spawn, op) sorted, options [first, first + n) of\n"
                 "   WORLD_ENV_NPC_TRAVEL_OPT, each a world.bin edge and its coin fare. */\n#define WORLD_ENV_FARE_OBJ %d\n", coins);
    fprintf(out, "typedef struct {\n    uint32_t spawn;\n    uint16_t first, view;\n    uint8_t op, n;\n} WorldEnvNpcTravel;\n");
    fprintf(out, "typedef struct {\n    uint32_t edge, fare;\n} WorldEnvNpcTravelOpt;\n");
    static char rows[1 << 20], opts[1 << 22];
    size_t rl = 0, ol = 0;
    int n_rows = 0, n_opts = 0, unbound = 0;
    uint8_t* hit = calloc(w->edge_count, 1);
    for (uint32_t i = 0; i < w->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &w->npc_spawns[i];
        if (!sp->edge_count) continue;
        NpcDef d = npc_decode(cache_group_file(npcs, sp->npc));
        const OsrsQuestMulti* qm = NULL;
        for (int m = 0; m < OSRS_QUEST_MULTI_COUNT; m++)
            if (OSRS_QUEST_MULTIS[m].kind == OSRS_QUEST_MULTI_NPC && OSRS_QUEST_MULTIS[m].base == sp->npc) qm = &OSRS_QUEST_MULTIS[m];
        int nv = 0;
        uint16_t views[64];
        NpcDef vds[64];
        if (!d.multi_count) views[nv] = 0xFFFF, vds[nv++] = d;
        for (int v = 0; d.multi_count && v < (qm ? qm->count : 1); v++) {
            int view = qm ? OSRS_QUEST_MULTI_TYPES[qm->first + v] : d.multi_ids[0] << 8 | d.multi_ids[1];
            const CacheFile* vf = view == 0xFFFF ? NULL : cache_group_file(npcs, view);
            int seen = 0;
            for (int j = 0; j < nv; j++) seen |= views[j] == (qm ? view : 0xFFFF);
            if (!vf || seen) continue;
            if (nv == 64) fail("npc travel:", "a multinpc with more than 64 views");
            views[nv] = qm ? (uint16_t)view : 0xFFFF, vds[nv++] = npc_decode(vf);
        }
        for (int k = 0; k < 5; k++)
            for (int v = 0; v < nv; v++) {
                const char* op = vds[v].ops[k];
                if (!op || !strcmp(op, "Talk-to")) continue;
                int at = n_opts, n = 0;
                for (uint32_t e = sp->edge_first; e < (uint32_t)sp->edge_first + sp->edge_count; e++) {
                    const OsrsWorldEdge* g = &w->edges[e];
                    if (g->dest == OSRS_WORLD_NO_TILE || strcmp(osrs_world_op_name(w, g->op), op)) continue;
                    hit[e] = 1;
                    if (req_terms[first[g->req]].kind == OSRS_WORLD_REQ_NEVER && first[g->req] != first[g->req + 1]) continue;
                    int dup = 0;
                    for (int j = at; j < n_opts; j++) dup |= w->edges[opt_edge[j]].dest == g->dest;
                    if (dup) continue;
                    uint32_t fare = 0;
                    for (int t = first[g->req]; t < first[g->req + 1]; t++)
                        if (req_terms[t].kind == OSRS_WORLD_REQ_ITEM && req_terms[t].id == coins) fare = req_terms[t].value;
                    if (n_opts == OPTS_MAX) fail("npc travel:", "more options than OPTS_MAX");
                    opt_edge[n_opts++] = e, n++;
                    ol += (size_t)snprintf(opts + ol, sizeof(opts) - ol, "%s{%u, %u},", (n_opts - 1) % 8 ? " " : "\n    ", e, fare);
                }
                if (!n) continue;
                if (n > 48) fail("npc travel:", "more options than the 48 window rows");
                rl += (size_t)snprintf(rows + rl, sizeof(rows) - rl, "%s{%u, %d, %u, %d, %d},", n_rows % 6 ? " " : "\n    ", i, at, views[v], k + 1, n);
                n_rows++;
            }
        for (uint32_t e = sp->edge_first; e < (uint32_t)sp->edge_first + sp->edge_count; e++) unbound += w->edges[e].dest != OSRS_WORLD_NO_TILE && !hit[e];
    }
    fprintf(out, "#define WORLD_ENV_NPC_TRAVELS %d\nstatic const WorldEnvNpcTravel WORLD_ENV_NPC_TRAVEL[%d] = {%s\n};\n", n_rows, n_rows, rows);
    fprintf(out, "static const WorldEnvNpcTravelOpt WORLD_ENV_NPC_TRAVEL_OPT[%d] = {%s\n};\n\n", n_opts, opts);
    fprintf(stderr, "gen_world_env_tables: %d npc travel ops, %d options, %d npc edges on no client op or Talk-to\n", n_rows, n_opts, unbound);
    free(hit);
}

static uint16_t* emit_edge_reqs(FILE* out, OsrsCache* cache, const OsrsWorldStatic* w, const char* dir, int n_obj) {
    load_variations(dir);
    CacheGroup varbits = cache_read_group(cache, CACHE_INDEX_CONFIGS, 14);
    uint32_t n_req = 1;
    for (uint32_t e = 0; e < w->edge_count; e++)
        if (w->edges[e].req >= n_req) n_req = w->edges[e].req + 1u;
    uint8_t* taken = calloc(n_req, 1);
    for (uint32_t i = 0; i < w->loc_count; i++)
        for (uint32_t e = w->locs[i].edge_first; e < (uint32_t)w->locs[i].edge_first + w->locs[i].edge_count; e++) {
            const OsrsWorldEdge* g = &w->edges[e];
            taken[g->req] |= g->dest != OSRS_WORLD_NO_TILE && (OSRS_WORLD_EDGE_TRAVERSED >> g->source & 1);
        }
    for (uint32_t i = 0; i < w->npc_spawn_count; i++)
        for (uint32_t e = w->npc_spawns[i].edge_first; e < (uint32_t)w->npc_spawns[i].edge_first + w->npc_spawns[i].edge_count; e++)
            taken[w->edges[e].req] |= w->edges[e].dest != OSRS_WORLD_NO_TILE;
    uint16_t* first = malloc(sizeof(uint16_t) * (n_req + 1));
    int compiled = 0, never = 0;
    for (uint32_t r = 0; r < n_req; r++) {
        first[r] = (uint16_t)req_term_count;
        if (!r) continue;
        if (taken[r]) compile_req(&varbits, osrs_world_edge_req(w, &(OsrsWorldEdge){.req = (uint16_t)r}), n_obj), compiled++;
        else push_term((OsrsWorldReqTerm){.kind = OSRS_WORLD_REQ_NEVER});
        never += taken[r] && req_terms[first[r]].kind == OSRS_WORLD_REQ_NEVER;
    }
    first[n_req] = (uint16_t)req_term_count;
    fprintf(out, "/* Per edge requirement id: its OsrsWorldReqTerm run [FIRST[r], FIRST[r + 1]), id 0 none. Compiled for the edges a loc op\n"
                 "   traverses and the npc-owned edges, NEVER for every other id. */\n#define WORLD_ENV_REQS %u\n", n_req);
    fprintf(out, "static const uint16_t WORLD_ENV_REQ_FIRST[%u] = {", n_req + 1);
    for (uint32_t r = 0; r <= n_req; r++) fprintf(out, "%s%u,", r % 16 ? "" : "\n    ", first[r]);
    fprintf(out, "\n};\nstatic const OsrsWorldReqTerm WORLD_ENV_REQ_TERM[%d] = {", req_term_count);
    for (int i = 0; i < req_term_count; i++) {
        const OsrsWorldReqTerm* t = &req_terms[i];
        fprintf(out, "%s{%u, %u, %u, %u, %u, %u},", i % 6 ? " " : "\n    ", t->value, t->id, t->kind, t->lo, t->hi, t->or_next);
    }
    fprintf(out, "\n};\n\n");
    fprintf(stderr, "gen_world_env_tables: %d traversal requirements compiled, %d of them NEVER, %d terms\n", compiled, never, req_term_count);
    return first;
    cache_group_free(&varbits);
    free(taken), free(first);
}

int main(int argc, char** argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: %s <cache_dir> <world.bin> <world_env dir> <shear.tsv> <superiors.tsv> <out.h> <npc_row_order.tsv>\n", argv[0]);
        return 1;
    }
    load_verbs(argv[3]);
    OsrsWorldStatic w = osrs_world_open(argv[2]);
    OsrsCache* cache = osrs_world_open_cache(argv[1], w.header->cache_hash);
    FILE* out = open_or_die(argv[6], NULL, "w");
    fprintf(out, "/* Generated by ocean/osrs/tools/gen_world_env_tables.c. Do not edit. */\n#ifndef WORLD_ENV_TABLES_GENERATED_H\n#define WORLD_ENV_TABLES_GENERATED_H\n\n#include <stdint.h>\n\n#include \"ocean/osrs/world/world_static.h\"\n\n");
    fprintf(out, "#define WORLD_ENV_WORLD_HASH 0x%016llxULL\n\n", (unsigned long long)osrs_world_content_hash(&w));
    for (int t = 0; t < TARGET_COUNT; t++) {
        char upper[16];
        for (int i = 0; TARGET_NAMES[t][i] || (upper[i] = 0); i++) upper[i] = (char)(TARGET_NAMES[t][i] - 32);
        fprintf(out, "#define WORLD_ENV_%s_VERB_OTHER 1\n", upper);
        for (int k = 2; k < kind_count[t]; k++) {
            char kind[32];
            for (int i = 0; kind_names[t][k][i] || (kind[i] = 0); i++) kind[i] = (char)(kind_names[t][k][i] - 32);
            fprintf(out, "#define WORLD_ENV_%s_VERB_%s %d\n", upper, kind, k);
        }
        fprintf(out, "#define WORLD_ENV_%s_VERB_COUNT %d\n\n", upper, kind_count[t]);
    }

    CacheGroup objs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_OBJ);
    int n_obj = 0;
    for (int i = 0; i < objs.file_count; i++)
        if (objs.file_ids[i] + 1 > n_obj) n_obj = objs.file_ids[i] + 1;
    uint32_t* obj_ops = calloc((size_t)n_obj, sizeof(uint32_t));
    int* obj_category = malloc(sizeof(int) * (size_t)n_obj);
    for (int i = 0; i < n_obj; i++) obj_category[i] = -1;
    for (int i = 0; i < objs.file_count; i++) {
        ItemDef d = item_decode(&objs.files[i]);
        obj_category[objs.file_ids[i]] = d.category;
        const char* iops[5];
        for (int k = 0; k < 5; k++) iops[k] = d.iops[k];
        if (!iops[4]) iops[4] = "Drop";
        if (d.placeholder_template != -1)
            for (int k = 0; k < 5; k++) iops[k] = NULL;
        uint32_t gmask = 1u << 2;
        for (int k = 0; k < 5; k++)
            if (d.ops[k]) gmask = strcasecmp(d.ops[k], "Hidden") ? gmask | 1u << k : gmask & ~(1u << k);
        obj_ops[objs.file_ids[i]] = pack_kinds(TARGET_OBJ, iops) | gmask << 15;
    }
    fprintf(out, "/* Per obj id: bits 3k..3k+2 the verb kind of iop k+1 (0 none), bits 15+k ground op k+1 present. */\n#define WORLD_ENV_OBJ_COUNT %d\n", n_obj);
    fprintf(out, "static const uint32_t WORLD_ENV_OBJ_OPS[%d] = {", n_obj);
    for (int i = 0; i < n_obj; i++) fprintf(out, "%s%u,", i % 12 ? "" : "\n    ", obj_ops[i]);
    fprintf(out, "\n};\n\n");

    CacheGroup npcs = cache_read_group(cache, CACHE_INDEX_CONFIGS, CACHE_CONFIG_NPC);
    uint16_t* row_of = calloc(NPC_ID_LIMIT, sizeof(uint16_t));
    int id_limit = 0;
    for (uint32_t i = 0; i < w.npc_spawn_count; i++) {
        row_of[w.npc_spawns[i].npc] = 1;
        if (w.npc_spawns[i].npc + 1 > id_limit) id_limit = w.npc_spawns[i].npc + 1;
    }
    GamevalTable npc_gv = gameval_load(cache, GAMEVAL_NPCS);
    FILE* sf = open_or_die(argv[4], NULL, "r");
    char sline[512];
    while (fgets(sline, sizeof(sline), sf)) {
        if (sline[0] == '#' || sline[0] == '\n') continue;
        char* c[5];
        if (split_tabs(sline, c, 5) != 5) fail("shear.tsv: bad row", sline);
        int id = -1;
        for (int i = 0; i < npc_gv.limit && id < 0; i++)
            if (npc_gv.names[i] && !strcmp(npc_gv.names[i], c[1])) id = i;
        if (id < 0) fail("shear.tsv: unknown npc gameval", c[1]);
        row_of[id] = 1;
        if (id + 1 > id_limit) id_limit = id + 1;
    }
    fclose(sf);
    sf = open_or_die(argv[5], NULL, "r");
    while (fgets(sline, sizeof(sline), sf)) {
        if (sline[0] == '#' || sline[0] == '\n') continue;
        *strchr(sline, '\t') = 0;
        int id = -1;
        for (int i = 0; i < npc_gv.limit && id < 0; i++)
            if (npc_gv.names[i] && !strcmp(npc_gv.names[i], sline)) id = i;
        if (id < 0) fail("superiors.tsv: unknown npc gameval", sline);
        row_of[id] = 1;
        if (id + 1 > id_limit) id_limit = id + 1;
    }
    fclose(sf);
    for (int n = 0; n < OSRS_QUEST_NODE_COUNT; n++)
        if (OSRS_QUEST_NODES[n].kind == OSRS_QN_EFFECT && (OSRS_QUEST_NODES[n].a == OSRS_QE_SPAWN_OWNED || OSRS_QUEST_NODES[n].a == OSRS_QE_SPAWN_FOR || OSRS_QUEST_NODES[n].a == OSRS_QE_CHANGE_TYPE)) {
            /* A quest-only npc has no static spawn for the wiki snapshot to pin: a fighter among them must be pinned by name
               (fetch_wiki_monsters.py --pages), or it is a cache-only def with max hit 0 and no attack style. */
            uint16_t id = OSRS_QUEST_NODES[n].b;
            if (osrs_npc_has_def(id) && OSRS_NPC_DEFS[osrs_npc_def_index(id)].combat_level &&
                (OSRS_NPC_DEFS[osrs_npc_def_index(id)].flags & OSRS_NPC_CACHE_ONLY))
                fail("a quest spawns a fighting npc with no pinned wiki page (fetch_wiki_monsters.py --pages)", npc_gv.names[id]);
            row_of[OSRS_QUEST_NODES[n].b] = 1;
            if (OSRS_QUEST_NODES[n].b + 1 > id_limit) id_limit = OSRS_QUEST_NODES[n].b + 1;
        }
    for (int t = 0; t < OSRS_QUEST_TRIGGER_COUNT; t++)
        if (OSRS_QUEST_TRIGGERS[t].kind == OSRS_QT_HIT_NPC || OSRS_QUEST_TRIGGERS[t].kind == OSRS_QT_DEATH_NPC) {
            row_of[OSRS_QUEST_TRIGGERS[t].type] = 1;
            if (OSRS_QUEST_TRIGGERS[t].type + 1 > id_limit) id_limit = OSRS_QUEST_TRIGGERS[t].type + 1;
        }
    for (int k = 0; k < OSRS_QUEST_CYCLE_COUNT; k++) {
        row_of[OSRS_QUEST_CYCLES[k].npc] = 1;
        if (OSRS_QUEST_CYCLES[k].npc + 1 > id_limit) id_limit = OSRS_QUEST_CYCLES[k].npc + 1;
    }
    row_of[965] = 1;
    row_of[8059] = row_of[8061] = row_of[8063] = 1;
    if (8064 > id_limit) id_limit = 8064;
    /* world_npc_row_order.tsv: npc ids in row order from row 1. Each listed id keeps its row (one nothing wants any more stays), newly
       wanted ids append in id order, and the order is written back: the obs carries npc rows, so no addition renumbers one. */
    uint16_t* assigned = calloc(NPC_ID_LIMIT, sizeof(uint16_t));
    uint16_t* id_of_row = calloc(NPC_ID_LIMIT + 1, sizeof(uint16_t));
    int rows = 1;
    sf = open_or_die(argv[7], NULL, "r");
    while (fgets(sline, sizeof(sline), sf)) {
        if (sline[0] == '#' || sline[0] == '\n') continue;
        int id = atoi(sline);
        if (id < 0 || id >= NPC_ID_LIMIT || assigned[id]) fail("world_npc_row_order.tsv: bad or repeated npc", sline);
        id_of_row[rows] = (uint16_t)id, assigned[id] = (uint16_t)rows++;
        if (id + 1 > id_limit) id_limit = id + 1;
    }
    fclose(sf);
    for (int id = 0; id < id_limit; id++)
        if (row_of[id] && !assigned[id]) id_of_row[rows] = (uint16_t)id, assigned[id] = (uint16_t)rows++;
    for (int id = 0; id < id_limit; id++) row_of[id] = assigned[id];
    sf = open_or_die(argv[7], NULL, "w");
    fprintf(sf, "# osrs_world npc obs rows: npc ids in row order from row 1 (gen_world_env_tables keeps each listed id at its row and appends new ones).\n");
    for (int r = 1; r < rows; r++) fprintf(sf, "%u\n", id_of_row[r]);
    fclose(sf);
    fprintf(out, "/* Npc rows (world_npc_row_order.tsv, append-only) over every npc type that spawns in world.bin, as a quest's owned npc or by a quest changetype, row 0 empty. WORLD_ENV_NPC_ROW_OF_ID 0 = not spawned. */\n");
    fprintf(out, "#define WORLD_ENV_NPC_ROWS %d\n#define WORLD_ENV_NPC_ID_LIMIT %d\n", rows, id_limit);
    fprintf(out, "static const uint16_t WORLD_ENV_NPC_ROW_OF_ID[%d] = {", id_limit);
    for (int id = 0; id < id_limit; id++) fprintf(out, "%s%u,", id % 16 ? "" : "\n    ", row_of[id]);
    fprintf(out, "\n};\n\n");
    fprintf(out, "/* Per row: npc id, cache combat level (-1 none), size, packed op verb kinds (3 bits per op). */\n");
    fprintf(out, "typedef struct {\n    uint16_t npc;\n    int16_t combat_level;\n    uint8_t size, pad;\n    uint16_t ops;\n} WorldEnvNpcRow;\n\n");
    fprintf(out, "static const WorldEnvNpcRow WORLD_ENV_NPC[%d] = {\n    {0, 0, 0, 0, 0},", rows);
    for (int r = 1; r < rows; r++) {
        int id = id_of_row[r];
        const CacheFile* f = cache_group_file(&npcs, id);
        if (!f) {
            char num[16];
            snprintf(num, sizeof(num), "%d", id);
            fail("spawned npc has no config:", num);
        }
        NpcDef d = npc_decode(f);
        if (d.size < 1 || d.size > 255) fail("npc size out of range:", d.name ? d.name : "null");
        const char* ops[5];
        npc_ops(&npcs, &d, ops);
        fprintf(out, "%s{%d, %d, %d, 0, %u},", r % 4 ? "" : "\n    ", id, d.combat_level, d.size, pack_kinds(TARGET_NPC, ops));
    }
    fprintf(out, "\n};\n\n");

    fprintf(out, "/* Per world.bin loc def: bits 0..14 op verb kinds, 15 blockwalk, 16..23 size_x, 24..31 size_y. */\n#define WORLD_ENV_LOC_DEFS %u\n", w.loc_def_count);
    fprintf(out, "static const uint32_t WORLD_ENV_LOC[%u] = {", w.loc_def_count);
    for (uint32_t i = 0; i < w.loc_def_count; i++) {
        const OsrsWorldLocDef* d = &w.loc_defs[i];
        const char* ops[5];
        for (int k = 0; k < 5; k++) ops[k] = d->op[k] ? osrs_world_op_name(&w, d->op[k]) : NULL;
        uint32_t v = pack_kinds(TARGET_LOC, ops) | (uint32_t)(d->blockwalk != 0) << 15 | (uint32_t)d->size_x << 16 | (uint32_t)d->size_y << 24;
        fprintf(out, "%s%u,", i % 12 ? "" : "\n    ", v);
    }
    fprintf(out, "\n};\n\n");
    fprintf(out, "static const uint16_t WORLD_ENV_LOC_CACHE_ID[%u] = {", w.loc_def_count);
    for (uint32_t i = 0; i < w.loc_def_count; i++) fprintf(out, "%s%u,", i % 16 ? "" : "\n    ", w.loc_def_cache_id[i]);
    fprintf(out, "\n};\n\n");

    fprintf(out, "/* Far walk: 32 bearings clockwise from north at radius 11, then at radius 18 (inside the 19-tile minimap reach, obs-action 2.2). */\n");
    fprintf(out, "static const int8_t WORLD_ENV_FAR[64][2] = {");
    for (int r = 0; r < 2; r++)
        for (int k = 0; k < 32; k++) {
            double radius = r ? 18.0 : 11.0, a = 2.0 * M_PI * k / 32.0;
            fprintf(out, "%s{%ld, %ld},", k % 8 ? " " : "\n    ", lround(radius * sin(a)), lround(radius * cos(a)));
        }
    fprintf(out, "\n};\n\n");

    GamevalTable gv = gameval_load(cache, GAMEVAL_ITEMS);
    FILE* f = open_or_die(argv[3], "template.tsv", "r");
    char line[512];
    int tobj[TEMPLATE_MAX], tqty[TEMPLATE_MAX], tn = 0, bobj[TEMPLATE_MAX], bqty[TEMPLATE_MAX], bn = 0, coins = -1, spawn = -1, plane = 0, sx = 0, sy = 0;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char* c[4];
        if (split_tabs(line, c, 4) != 4) fail("template.tsv: bad row", line);
        if (!strcmp(c[0], "spawn")) {
            int mx, my, lx, ly;
            if (sscanf(c[1], "%d_%d_%d_%d_%d", &plane, &mx, &my, &lx, &ly) != 5) fail("template.tsv: bad coord", c[1]);
            sx = mx * 64 + lx, sy = my * 64 + ly, spawn = 1;
            continue;
        }
        int id = -1;
        for (int i = 0; i < gv.limit && id < 0; i++)
            if (gv.names[i] && !strcmp(gv.names[i], c[1])) id = i;
        if (id < 0) fail("template.tsv: unknown gameval", c[1]);
        if (!strcmp(c[0], "coins")) {
            coins = id;
            continue;
        }
        if (!strcmp(c[0], "bank")) {
            if (bn == TEMPLATE_MAX) fail("template.tsv:", "more than 28 bank objs");
            bobj[bn] = id, bqty[bn++] = atoi(c[2]);
            continue;
        }
        if (strcmp(c[0], "obj")) fail("template.tsv: unknown kind", c[0]);
        if (tn == TEMPLATE_MAX) fail("template.tsv:", "more than 28 objs");
        tobj[tn] = id, tqty[tn++] = atoi(c[2]);
    }
    fclose(f);
    if (spawn < 0 || coins < 0) fail("template.tsv:", "needs a spawn and a coins row");
    fprintf(out, "/* The post-tutorial template (world_env/template.tsv): inventory objs and counts, bank objs and counts, spawn tile. */\n#define WORLD_ENV_TEMPLATE_OBJS %d\n", tn);
    fprintf(out, "static const uint16_t WORLD_ENV_TEMPLATE_OBJ[%d] = {", tn);
    for (int i = 0; i < tn; i++) fprintf(out, "%d,", tobj[i]);
    fprintf(out, "};\nstatic const uint32_t WORLD_ENV_TEMPLATE_QTY[%d] = {", tn);
    for (int i = 0; i < tn; i++) fprintf(out, "%d,", tqty[i]);
    fprintf(out, "};\n#define WORLD_ENV_TEMPLATE_BANK_OBJS %d\nstatic const uint16_t WORLD_ENV_TEMPLATE_BANK_OBJ[%d] = {", bn, bn);
    for (int i = 0; i < bn; i++) fprintf(out, "%d,", bobj[i]);
    fprintf(out, "};\nstatic const uint32_t WORLD_ENV_TEMPLATE_BANK_QTY[%d] = {", bn);
    for (int i = 0; i < bn; i++) fprintf(out, "%d,", bqty[i]);
    fprintf(out, "};\n#define WORLD_ENV_COINS %d\n#define WORLD_ENV_SPAWN_X %d\n#define WORLD_ENV_SPAWN_Y %d\n#define WORLD_ENV_SPAWN_PLANE %d\n\n", coins, sx, sy, plane);
    emit_desert_heat(out, argv[3], &gv, obj_category, n_obj);
    emit_npc_travel(out, &w, &npcs, emit_edge_reqs(out, cache, &w, argv[3], n_obj));
    fprintf(out, "#endif\n");
    fclose(out);
    fprintf(stderr, "gen_world_env_tables: %d objs, %d npc rows, %u loc defs, %d template objs\n", n_obj, rows - 1, w.loc_def_count, tn);
    return 0;
}
