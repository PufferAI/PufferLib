/* The one skill-action interpreter: generated SKILL_ROWS run as engine scripts on the shared action_delay clock.
   Covers GATHER_LOC (trees, rocks), GATHER_NPC (fishing cascades), PRODUCE (cooking, smithing, fletching, crafting,
   herblore through the make-X modal) and FIREMAKING. Row semantics: world_skill_rows.h.

   world_content.h owns attachment, ticking and script dispatch.
   Quest gates read WorldAgent.quest (world_quest_unlock_open), tools count held or worn (WorldAgent.worn). */
#ifndef OSRS_WORLD_SKILL_H
#define OSRS_WORLD_SKILL_H

#include "ocean/osrs/world/gen/skill_nodes_generated.h"
#include "ocean/osrs/world/gen/skill_tables_generated.h"
#include "ocean/osrs/world/gen/skill_anims_generated.h"
#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/world_quest.h"

enum {
    WSK_SCRIPT_BASE = 0x1000,
    WSK_S_GATHER_LOC = WSK_SCRIPT_BASE,
    WSK_S_GATHER_NPC,
    WSK_S_HELD,
    WSK_S_FACILITY,
    WSK_S_MAKE,
    WSK_S_JOB,
    WSK_S_LIGHT,
    WSK_S_TAN,
    WSK_SCRIPT_END,
};

/* Reop op of a running gather (rsmod op3 after op1): the cascade or tree the first op chose carries on. */
#define WSK_OP_CONTINUE 7
#define WSK_OBJ_OP_LIGHT 4
#define WSK_MENU_MAX 48
#define WSK_MAKE_ALL 0
/* rsmod skillAnimDelay: a gathering seq replays every 4 ticks. */
#define WSK_ANIM_REFRESH 4
/* Loc shapes below centrepiece straight are walls and wall decorations. */
#define WSK_SHAPE_CENTREPIECE 10

enum {
    WSK_RNG_ROLL = 0x100,
    WSK_RNG_GEM = 0x120,
    WSK_RNG_GEM_TABLE,
    WSK_RNG_FAST,
    WSK_RNG_RESPAWN,
    WSK_RNG_YIELD,
    WSK_RNG_QTY,
    WSK_RNG_FIRE,
    WSK_RNG_NEST,
    WSK_RNG_NEST_PICK,
    WSK_RNG_NEST_TILE,
    WSK_RNG_SPOT = 0x180,
};

typedef struct {
    const OsrsWorldStatic* s;
    uint16_t* def_gather;
    uint8_t* def_gather_op;
    uint16_t* def_depleted;
    uint16_t* def_facility;
    uint16_t* node_tree;
    uint32_t tree_count;
    uint16_t fire_def;
    uint8_t fire_shape_angle;
    uint32_t fire_standin;
    uint16_t fm_obj[32], fm_row[32];
    uint32_t fm_n;
    uint64_t* pairs;
    uint32_t pair_n;
    uint64_t* uses;
    uint32_t use_n;
    uint32_t* spot_spawn;
    uint16_t* spot_area;
    uint32_t area_member_off[sizeof(SKILL_SPOT_AREA_OFF) / sizeof(SKILL_SPOT_AREA_OFF[0])];
    uint32_t* area_members;
    uint32_t spot_n, moving_n;
    uint32_t standin_n, unmapped_n;
    uint16_t disabled_rows[64];
    uint32_t disabled_n;
} WskIndex;

/* Per-placement node state. Timed tree: the Forestry controller (rsmod woodcutting_tree_duration, lazily advanced) and
   the double-buffered chopper count of the group boost (gathering review B4). Counted rock: yield, the ores left before
   it depletes, 0 for unrolled (OR Mining.kt deplete_mechanic 2 is a property of the rock). */
typedef struct {
    int32_t active;
    uint32_t last_cut, live, cur_tick;
    uint8_t prev, cur, yield, pad;
} WskTree;

typedef struct {
    uint32_t due, spot;
} WskSpotDue;

typedef struct {
    uint16_t menu[WSK_MENU_MAX];
    uint8_t menu_n, menu_held;
    uint16_t gather_row;
    uint8_t gather_count;
    WorldTarget fac;
    uint32_t last_op_tick, last_roll_tick, node_src, node_tree, anim_delay;
} WskAgent;

typedef struct WorldSkill {
    const WskIndex* ix;
    WskTree* trees;
    WskSpotDue* heap;
    uint32_t heap_n;
    WskAgent* agents;
    struct WorldSkillOther* other;
    void (*other_tick)(World* w);
} WorldSkill;

/* ---- pure rules ---- */

/** A gold bar row (smelted, or Superheat Item's) made with goldsmith gauntlets worn: wiki Goldsmith gauntlets' 56.2 xp. */
static inline int wsk_goldsmith(const WorldAgent* a, const SkillRow* row) {
    return a->worn.obj[OSRS_WEARPOS_HANDS] == SKILL_GOLDSMITH_GAUNTLETS_OBJ && row->out_count && SKILL_IO[row->io_first + row->in_count].obj == SKILL_GOLD_BAR_OBJ;
}

/** SKILL_AREA_* flags of the SKILL_AREAS polygons holding tile (x, y, plane), even-odd rule. */
static inline uint32_t wsk_area_flags(int x, int y, int plane) {
    uint32_t flags = 0;
    for (size_t i = 0; i < sizeof(SKILL_AREAS) / sizeof(SKILL_AREAS[0]); i++) {
        const SkillArea* ar = &SKILL_AREAS[i];
        if (!(ar->plane_mask >> plane & 1) || x < ar->x0 || x > ar->x1 || y < ar->y0 || y > ar->y1) continue;
        int in = 0;
        for (int k = 0, j = ar->vert_count - 1; k < ar->vert_count; j = k++) {
            const SkillVertex* a = &SKILL_AREA_VERTS[ar->vert_first + k];
            const SkillVertex* b = &SKILL_AREA_VERTS[ar->vert_first + j];
            if ((a->y > y) == (b->y > y)) continue;
            int dy = b->y - a->y, lhs = (x - a->x) * dy, rhs = (b->x - a->x) * (y - a->y);
            in ^= dy > 0 ? lhs < rhs : lhs > rhs;
        }
        if (in) flags |= ar->flags;
    }
    return flags;
}

/** rsmod Woodcutting.kt treeDespawnTick replayed lazily: the swing tick credits +1 the next tick, every idle tick -1, the
    controller dies at 0. Advances t to now and returns the active count the despawn check reads (before crediting now). */
static inline int32_t wsk_tree_advance(WskTree* t, uint32_t now) {
    if (!t->live) {
        *t = (WskTree){.active = 0, .last_cut = now, .live = 1, .cur_tick = t->cur_tick, .prev = t->prev, .cur = t->cur};
        return 0;
    }
    if (t->last_cut == now) return t->active;
    int32_t credited = t->active + 1, idle = (int32_t)(now - t->last_cut - 1);
    if (idle >= credited) {
        t->active = 0;
        t->last_cut = now;
        return 0;
    }
    t->active = credited - idle;
    t->last_cut = now;
    return t->active;
}

/** Forestry chopper bonus from the previous tick: solo player gets +0, >=2 choppers grants count - 1 (capped at 10). */
static inline int wsk_tree_choppers(WskTree* t, uint32_t now) {
    if (t->cur_tick != now) {
        t->prev = t->cur_tick + 1 == now ? t->cur : 0;
        t->cur = 0;
        t->cur_tick = now;
    }
    if (t->cur < 255) t->cur++;
    return t->prev >= 2 ? t->prev - 1 : 0;
}

static inline int wsk_charged_glory(const WorldAgent* a) {
    uint16_t neck = a->worn.obj[OSRS_WEARPOS_FRONT];
    return neck == 1712 || neck == 1710 || neck == 1708 || neck == 1706 || neck == 11976 || neck == 11978 || (neck >= 10354 && neck <= 10360);
}

/* ---- index ---- */

static int wsk_u64_cmp(const void* a, const void* b) {
    uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return x < y ? -1 : x > y;
}

static inline uint32_t wsk_lower_bound(const uint64_t* v, uint32_t n, uint64_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (v[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline uint32_t wsk_pair_key(uint16_t a, uint16_t b) { return a < b ? (uint32_t)a << 16 | b : (uint32_t)b << 16 | a; }

static inline uint32_t wsk_depleted_cache_id(uint32_t loc) {
    int lo = 0, hi = (int)(sizeof(SKILL_DEPLETED) / sizeof(SKILL_DEPLETED[0]));
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (SKILL_DEPLETED[mid].loc < loc) lo = mid + 1;
        else hi = mid;
    }
    return lo < (int)(sizeof(SKILL_DEPLETED) / sizeof(SKILL_DEPLETED[0])) && SKILL_DEPLETED[lo].loc == loc ? SKILL_DEPLETED[lo].depleted : WORLD_NONE32;
}

static inline void wsk_row_objs(int r, uint16_t* out, int* n, int cap) {
    const SkillRow* row = &SKILL_ROWS[r];
    *n = 0;
    for (int i = 0; i < row->in_count; i++) out[(*n)++] = SKILL_IO[row->io_first + i].obj;
    for (int q = 0; q < row->req_count; q++) {
        uint16_t g = SKILL_REQS[row->req_first + q];
        for (int k = SKILL_GROUP_OFF[g]; k < SKILL_GROUP_OFF[g + 1]; k++) {
            if (*n == cap) world_abort("wsk: recipe obj list over cap");
            out[(*n)++] = SKILL_GROUP_OBJS[k];
        }
    }
}

/** A world.bin def that collides like def `like` and has no ops or quest use-loc binding: the stand-in for a depleted loc world.bin carries no def
    for (its defs are the placed locs only). */
static inline uint16_t wsk_standin_def(const OsrsWorldStatic* s, uint16_t like) {
    const OsrsWorldLocDef* l = &s->loc_defs[like];
    for (uint32_t d = 0; d < s->loc_def_count; d++) {
        const OsrsWorldLocDef* c = &s->loc_defs[d];
        if (c->size_x != l->size_x || c->size_y != l->size_y || c->blockwalk != l->blockwalk || c->block_access != l->block_access ||
            c->flags != (l->flags & ~OSRS_WORLD_LOC_MULTI_VARP) || c->multi_count)
            continue;
        if (c->op[0] || c->op[1] || c->op[2] || c->op[3] || c->op[4]) continue;
        uint32_t cid = s->loc_def_cache_id[d];
        int quest_used = 0;
        for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT && !quest_used; i++)
            quest_used = OSRS_QUEST_TRIGGERS[i].kind == OSRS_QT_USE_ON_LOC && OSRS_QUEST_TRIGGERS[i].type == cid;
        if (!quest_used) return (uint16_t)d;
    }
    return OSRS_WORLD_NONE16;
}

static inline void wsk_check_static(const OsrsWorldStatic* s) {
    osrs_world_require_hash(s, SKILL_WORLD_CONTENT_HASH, "skill_nodes_generated.h");
}

static inline WskIndex* wsk_index_create(const OsrsWorldStatic* s) {
    wsk_check_static(s);
    WskIndex* ix = (WskIndex*)calloc(1, sizeof(WskIndex));
    if (!ix) world_abort("wsk: index allocation failed");
    ix->s = s;
    uint32_t nd = s->loc_def_count;
    ix->def_gather = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->def_gather_op = (uint8_t*)calloc(nd, 1);
    ix->def_depleted = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->def_facility = (uint16_t*)calloc(nd, sizeof(uint16_t));
    ix->node_tree = (uint16_t*)malloc(SKILL_NODE_COUNT * sizeof(uint16_t));
    if (!ix->def_gather || !ix->def_gather_op || !ix->def_depleted || !ix->def_facility || !ix->node_tree) world_abort("wsk: index allocation failed");
    for (uint32_t d = 0; d < nd; d++) ix->def_gather[d] = ix->def_depleted[d] = WORLD_NONE16;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_GATHER_LOC) continue;
        const SkillGather* g = &SKILL_GATHER[row->aux];
        int enabled = 0;
        for (uint32_t i = SKILL_TARGET_OFF[row->target]; i < SKILL_TARGET_OFF[row->target + 1]; i++) {
            uint16_t def = osrs_world_def_of_cache_id(s, SKILL_TARGET_IDS[i]);
            if (def == OSRS_WORLD_NONE16) continue;
            uint32_t dep = wsk_depleted_cache_id(SKILL_TARGET_IDS[i]);
            uint16_t dep_def = dep == WORLD_NONE32 ? WORLD_NONE16 : osrs_world_def_of_cache_id(s, dep);
            if (g->deplete != SKILL_DEPLETE_NEVER && dep_def == WORLD_NONE16) {
                dep_def = wsk_standin_def(s, def);
                ix->standin_n += dep != WORLD_NONE32 && dep_def != WORLD_NONE16;
                ix->unmapped_n += dep == WORLD_NONE32 && dep_def != WORLD_NONE16;
            }
            if (g->deplete != SKILL_DEPLETE_NEVER && dep_def == WORLD_NONE16) continue;
            int op = 0;
            for (int k = 0; k < 5 && !op; k++)
                if (s->loc_defs[def].op[k] && !strcmp(osrs_world_op_name(s, s->loc_defs[def].op[k]), SKILL_OP_NAMES[row->op])) op = k + 1;
            if (!op) continue;
            ix->def_gather[def] = (uint16_t)r;
            ix->def_gather_op[def] = (uint8_t)op;
            ix->def_depleted[def] = dep_def;
            enabled++;
        }
        if (!enabled) {
            if (ix->disabled_n == 64) world_abort("wsk: disabled row list over cap");
            ix->disabled_rows[ix->disabled_n++] = (uint16_t)r;
        }
    }
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        const SkillRow* row = &SKILL_ROWS[SKILL_NODES[i].row];
        int slotted = row->kind == SKILL_ROW_GATHER_LOC &&
                      (SKILL_GATHER[row->aux].deplete == SKILL_DEPLETE_TIMER || SKILL_GATHER[row->aux].deplete == SKILL_DEPLETE_COUNT);
        ix->node_tree[i] = slotted ? (uint16_t)ix->tree_count++ : WORLD_NONE16;
    }
    for (size_t i = 0; i < sizeof(SKILL_FACILITY_LOCS) / sizeof(SKILL_FACILITY_LOCS[0]); i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_FACILITY_LOCS[i].loc);
        if (def != OSRS_WORLD_NONE16) ix->def_facility[def] = SKILL_FACILITY_LOCS[i].facility_mask;
    }
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_FIREMAKING) continue;
        if (ix->fm_n == 32) world_abort("wsk: firemaking row list over cap");
        ix->fm_obj[ix->fm_n] = SKILL_IO[SKILL_ROWS[r].io_first].obj, ix->fm_row[ix->fm_n++] = (uint16_t)r;
    }
    ix->fire_def = osrs_world_def_of_cache_id(s, SKILL_FIRE[0].fire_loc);
    for (size_t i = 0; i < sizeof(SKILL_FACILITY_LOCS) / sizeof(SKILL_FACILITY_LOCS[0]) && ix->fire_def == OSRS_WORLD_NONE16; i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_FACILITY_LOCS[i].loc);
        if (def == OSRS_WORLD_NONE16 || !(SKILL_FACILITY_LOCS[i].facility_mask & SKILL_FACILITY_FIRE)) continue;
        const OsrsWorldLocDef* d = &s->loc_defs[def];
        if (d->size_x == 1 && d->size_y == 1 && d->blockwalk && !d->multi_count) ix->fire_def = def, ix->fire_standin = SKILL_FACILITY_LOCS[i].loc;
    }
    if (ix->fire_def == OSRS_WORLD_NONE16) world_abort("wsk: no world.bin def for a lit fire");
    ix->fire_shape_angle = 10 << 2 | 1;

    uint32_t pair_cap = 0, use_cap = 0;
    uint16_t objs[64];
    int n;
    for (int pass = 0; pass < 2; pass++) {
        for (int r = 0; r < SKILL_ROW_COUNT; r++) {
            const SkillRow* row = &SKILL_ROWS[r];
            int held = (row->kind == SKILL_ROW_PRODUCE && !row->facility_mask) || row->kind == SKILL_ROW_FIREMAKING;
            int fac = row->kind == SKILL_ROW_PRODUCE && row->facility_mask;
            if (!held && !fac) continue;
            if (fac) {
                for (int i = 0; i < row->in_count; i++) {
                    if (pass) ix->uses[ix->use_n++] = (uint64_t)SKILL_IO[row->io_first + i].obj << 32 | (uint32_t)r;
                    else use_cap++;
                }
                continue;
            }
            wsk_row_objs(r, objs, &n, 64);
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++) {
                    if (objs[i] == objs[j]) continue;
                    if (pass) ix->pairs[ix->pair_n++] = (uint64_t)wsk_pair_key(objs[i], objs[j]) << 32 | (uint32_t)r;
                    else pair_cap++;
                }
            if (row->in_count == 1 && !row->req_count && row->kind == SKILL_ROW_PRODUCE) {
                if (pass) ix->pairs[ix->pair_n++] = (uint64_t)wsk_pair_key(SKILL_IO[row->io_first].obj, SKILL_NONE16) << 32 | (uint32_t)r;
                else pair_cap++;
            }
        }
        if (!pass) {
            ix->pairs = (uint64_t*)malloc((pair_cap + 1) * sizeof(uint64_t));
            ix->uses = (uint64_t*)malloc((use_cap + 1) * sizeof(uint64_t));
            if (!ix->pairs || !ix->uses) world_abort("wsk: index allocation failed");
        }
    }
    qsort(ix->pairs, ix->pair_n, sizeof(uint64_t), wsk_u64_cmp);
    qsort(ix->uses, ix->use_n, sizeof(uint64_t), wsk_u64_cmp);

    ix->spot_spawn = (uint32_t*)malloc(SKILL_SPOT_COUNT * sizeof(uint32_t));
    if (!ix->spot_spawn) world_abort("wsk: index allocation failed");
    for (uint32_t i = 0; i < SKILL_SPOT_COUNT; i++) {
        if (SKILL_ROWS[SKILL_SPOTS[i].row].kind != SKILL_ROW_GATHER_NPC) continue;
        if (ix->spot_n && ix->spot_spawn[ix->spot_n - 1] == SKILL_SPOTS[i].placement) continue;
        ix->spot_spawn[ix->spot_n++] = SKILL_SPOTS[i].placement;
    }
    const uint32_t areas = sizeof(SKILL_SPOT_AREA_OFF) / sizeof(SKILL_SPOT_AREA_OFF[0]) - 1;
    ix->spot_area = (uint16_t*)malloc((ix->spot_n + 1) * sizeof(uint16_t));
    ix->area_members = (uint32_t*)malloc((ix->spot_n + 1) * sizeof(uint32_t));
    if (!ix->spot_area || !ix->area_members) world_abort("wsk: index allocation failed");
    for (uint32_t i = 0; i < ix->spot_n; i++) {
        ix->spot_area[i] = WORLD_NONE16;
        for (uint32_t a = 0; a < areas && ix->spot_area[i] == WORLD_NONE16; a++)
            for (uint32_t k = SKILL_SPOT_AREA_OFF[a]; k < SKILL_SPOT_AREA_OFF[a + 1]; k++)
                if (SKILL_SPOT_TILES[k] == s->npc_spawns[ix->spot_spawn[i]].tile) ix->spot_area[i] = (uint16_t)a;
    }
    for (uint32_t a = 0; a < areas; a++) {
        ix->area_member_off[a] = ix->moving_n;
        for (uint32_t i = 0; i < ix->spot_n; i++)
            if (ix->spot_area[i] == a) ix->area_members[ix->moving_n++] = i;
    }
    ix->area_member_off[areas] = ix->moving_n;
    return ix;
}

/** Marks bit 1 << WorldTargetKind of every obj some row takes by use: both objs of an item-on-item pair (held), the obj used on a
    facility (loc). */
static inline void wsk_use_objs(const WskIndex* ix, uint8_t* bits) {
    for (uint32_t i = 0; i < ix->pair_n; i++) {
        uint32_t key = (uint32_t)(ix->pairs[i] >> 32);
        if ((key & 0xFFFFu) == 0xFFFFu) continue;
        bits[key >> 16] |= 1u << WORLD_TARGET_HELD;
        bits[key & 0xFFFFu] |= 1u << WORLD_TARGET_HELD;
    }
    for (uint32_t i = 0; i < ix->use_n; i++) bits[ix->uses[i] >> 32] |= 1u << WORLD_TARGET_LOC;
}

/** Marks every loc def some row takes an item used on: the facilities. */
static inline void wsk_use_locs(const WskIndex* ix, uint8_t* defs) {
    for (uint32_t d = 0; d < ix->s->loc_def_count; d++) defs[d] |= ix->def_facility[d] != 0;
}

static inline void wsk_index_destroy(WskIndex* ix) {
    free(ix->def_gather), free(ix->def_gather_op), free(ix->def_depleted), free(ix->def_facility), free(ix->node_tree);
    free(ix->pairs), free(ix->uses), free(ix->spot_spawn), free(ix->spot_area), free(ix->area_members);
    free(ix);
}

/* ---- per world ---- */

static inline void wsk_heap_push(WorldSkill* ws, WskSpotDue e) {
    uint32_t i = ws->heap_n++;
    while (i) {
        uint32_t p = (i - 1) / 2;
        if (ws->heap[p].due < e.due || (ws->heap[p].due == e.due && ws->heap[p].spot < e.spot)) break;
        ws->heap[i] = ws->heap[p];
        i = p;
    }
    ws->heap[i] = e;
}

static inline WskSpotDue wsk_heap_pop(WorldSkill* ws) {
    WskSpotDue top = ws->heap[0], last = ws->heap[--ws->heap_n];
    uint32_t i = 0;
    for (;;) {
        uint32_t c = 2 * i + 1;
        if (c >= ws->heap_n) break;
        if (c + 1 < ws->heap_n && (ws->heap[c + 1].due < ws->heap[c].due || (ws->heap[c + 1].due == ws->heap[c].due && ws->heap[c + 1].spot < ws->heap[c].spot))) c++;
        if (last.due < ws->heap[c].due || (last.due == ws->heap[c].due && last.spot < ws->heap[c].spot)) break;
        ws->heap[i] = ws->heap[c];
        i = c;
    }
    ws->heap[i] = last;
    return top;
}

static inline uint32_t wsk_spot_gap(const World* w, uint32_t spot, uint32_t salt) {
    uint32_t span = SKILL_FISHING_SPOT_MOVE_HI - SKILL_FISHING_SPOT_MOVE_LO + 1;
    return SKILL_FISHING_SPOT_MOVE_LO + world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | spot, WORLD_RNG_CONTENT + WSK_RNG_SPOT + salt), span);
}

/** A new account in agent's slot: clears make-X menu, gather state and timers. */
static inline void wsk_agent_login(World* w, uint32_t agent) {
    WskAgent* sa = &w->skill->agents[agent];
    memset(sa, 0, sizeof(*sa));
    sa->fac.kind = WORLD_TARGET_NONE;
    sa->node_src = sa->node_tree = WORLD_NONE32;
}

/** Gives w its skill state (empty: no timed tree touched, every moving spot due one move gap from now). Fishing spots
    never walk (wiki Fishing spots: they move by teleporting), so their NPC turn is the skill module's. */
static inline void wsk_world_attach(World* w, const WskIndex* ix) {
    WorldSkill* ws = (WorldSkill*)calloc(1, sizeof(WorldSkill));
    if (!ws) world_abort("wsk: world allocation failed");
    ws->ix = ix;
    uint32_t an = w->agent_count ? w->agent_count : 1;
    ws->trees = (WskTree*)calloc(ix->tree_count + 1, sizeof(WskTree));
    ws->heap = (WskSpotDue*)malloc((ix->spot_n + 1) * sizeof(WskSpotDue));
    ws->agents = (WskAgent*)calloc(an, sizeof(WskAgent));
    if (!ws->trees || !ws->heap || !ws->agents) world_abort("wsk: world allocation failed");
    for (uint32_t i = 0; i < ix->spot_n; i++) w->npcs[ix->spot_spawn[i]].flags |= WORLD_NPC_SCRIPTED;
    for (uint32_t i = 0; i < ix->spot_n; i++)
        if (ix->spot_area[i] != WORLD_NONE16) wsk_heap_push(ws, (WskSpotDue){w->tick + wsk_spot_gap(w, ix->spot_spawn[i], 0), i});
    w->skill = ws;
    w->skill_login = wsk_agent_login;
    for (uint32_t a = 0; a < w->agent_count; a++) wsk_agent_login(w, a);
}

static inline void wsk_world_detach(World* w) {
    free(w->skill->trees), free(w->skill->heap), free(w->skill->agents), free(w->skill);
    w->skill = NULL;
    w->skill_login = NULL;
}

static inline uint64_t wsk_hash(const World* w) {
    const WorldSkill* ws = w->skill;
    uint64_t h = osrs_world_fnv(OSRS_WORLD_FNV_SEED, ws->trees, ws->ix->tree_count * sizeof(WskTree));
    h = osrs_world_fnv(h, ws->heap, ws->heap_n * sizeof(WskSpotDue));
    return osrs_world_fnv(h, ws->agents, w->agent_count * sizeof(WskAgent));
}

/* ---- skilling timer verbs for other owners (consumables, flinch) ---- */

/** Sets the skilling timer to n if it is not positive, or on the tick immediately following a gather roll that pre-armed
    the next pickaxe cooldown (wiki Tick manipulation: herb tar, knife on teak). */
static inline void wsk_timer_set(World* w, uint32_t agent, uint32_t n) {
    WorldAgent* a = &w->agents[agent];
    const WskAgent* sa = &w->skill->agents[agent];
    uint32_t target = w->tick + n - 1;
    if (a->action_delay < w->tick || (sa->last_roll_tick && sa->last_roll_tick + 1 == w->tick && target < a->action_delay))
        a->action_delay = target;
}

/* ---- checks ---- */

static inline int wsk_tools_held(const World* w, uint32_t agent, const SkillRow* row) {
    for (int q = 0; q < row->req_count; q++)
        if (w_group_tool(&w->agents[agent], SKILL_REQS[row->req_first + q]) == SKILL_NONE16) return 0;
    return 1;
}

/** Best usable tier (all cond bits in conds, tool held or worn, level met): highest threshold at L, ties to the shorter
    interval. -1 when none. */
static inline int wsk_best_tier(const World* w, uint32_t agent, const SkillRow* row, uint32_t conds, int level, int L) {
    int best = -1, best_thr = -1, best_iv = 256;
    for (int i = 0; i < row->tier_count; i++) {
        const SkillTier* t = &SKILL_TIERS[row->tier_first + i];
        if ((t->cond & ~SKILL_TIER_TOOL & ~conds) || level < t->level) continue;
        if ((t->cond & SKILL_TIER_TOOL) && w_group_tool(&w->agents[agent], t->group) == SKILL_NONE16) continue;
        int thr = wsk_threshold(t->low, t->high, L);
        if (thr > best_thr || (thr == best_thr && t->interval <= best_iv)) best = i, best_thr = thr, best_iv = t->interval;
    }
    return best;
}

/** A row's tools are held at any level: its plain tool groups and, with tiers, some tier's tool (OR Woodcutting.kt and Mining.kt: no tool
    at all is "You need an axe to chop down this tree." / "You need a pickaxe to mine this rock.", a held tool above the level is "You do
    not have an axe which you have the woodcutting level to use."). */
static inline int wsk_tool_any(const World* w, uint32_t agent, const SkillRow* row) {
    return wsk_tools_held(w, agent, row) && (!row->tier_count || wsk_best_tier(w, agent, row, 0, OSRS_MAX_SKILL_LEVEL, OSRS_MAX_SKILL_LEVEL) >= 0);
}

static inline const SkillToolAnim* wsk_tool_anim(uint16_t obj) {
    int lo = 0, hi = SKILL_TOOL_ANIM_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (SKILL_TOOL_ANIMS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    if (lo == SKILL_TOOL_ANIM_COUNT || SKILL_TOOL_ANIMS[lo].obj != obj) world_abort("wsk: tool without seqs");
    return &SKILL_TOOL_ANIMS[lo];
}

/** Seqs of the first held or worn obj of tool group g. */
static inline const SkillToolAnim* wsk_group_anim(const World* w, uint32_t agent, uint16_t g) {
    uint16_t obj = w_group_tool(&w->agents[agent], g);
    if (obj == SKILL_NONE16) world_abort("wsk: no held obj of the tool group");
    return wsk_tool_anim(obj);
}
/** Swing seq of gather tier st on t: the tool's, its wall seq on a wall-shaped rock (OR Mining.kt miningAnim). */
static inline uint16_t wsk_gather_seq(const World* w, uint32_t agent, const SkillTier* st, const WorldTarget* t) {
    const SkillToolAnim* ta = wsk_group_anim(w, agent, st->group);
    return (t->shape_angle >> 2) < WSK_SHAPE_CENTREPIECE ? ta->alt : ta->seq;
}

/** Seq and spotanim of production row at live facility mask fac (0 in hand): the facility's, else the held recipe's or item spell's by
    its first output; NULL for none. */
static inline const SkillProductAnim* wsk_produce_anim(const SkillRow* row, uint16_t fac) {
    for (size_t i = 0; i < sizeof(SKILL_FACILITY_ANIMS) / sizeof(SKILL_FACILITY_ANIMS[0]); i++)
        if (row->facility_mask & fac & SKILL_FACILITY_ANIMS[i].obj) return &SKILL_FACILITY_ANIMS[i];
    if (!row->out_count) return NULL;
    uint16_t obj = SKILL_IO[row->io_first + row->in_count].obj;
    int lo = 0, hi = SKILL_PRODUCT_ANIM_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (SKILL_PRODUCT_ANIMS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < SKILL_PRODUCT_ANIM_COUNT && SKILL_PRODUCT_ANIMS[lo].obj == obj ? &SKILL_PRODUCT_ANIMS[lo] : NULL;
}

/** Plays a production seq and its spotanim (OR CraftingWorker beginCycle, LC enchant.rs2 / superheat.rs2). */
static inline void wsk_play(World* w, uint32_t agent, const SkillProductAnim* pa) {
    w_anim(w, agent, pa->seq);
    if (pa->spot != SKILL_NONE16) w_spotanim(w, agent, 0, pa->spot, pa->height, 0);
}

static inline uint32_t wsk_cook_conds(const World* w, uint32_t agent, uint16_t fac) {
    uint32_t c = w->agents[agent].worn.obj[OSRS_WEARPOS_HANDS] == SKILL_GAUNTLETS_OF_COOKING_OBJ ? SKILL_TIER_GAUNTLETS : 0;
    if (fac & SKILL_FACILITY_FIRE) c |= SKILL_TIER_FIRE;
    if (fac & (SKILL_FACILITY_RANGE | SKILL_FACILITY_RANGE_LUMBRIDGE | SKILL_FACILITY_RANGE_HOSIDIUS)) c |= SKILL_TIER_RANGE;
    if (fac & SKILL_FACILITY_RANGE_LUMBRIDGE) c |= SKILL_TIER_LUMBRIDGE;
    if (fac & SKILL_FACILITY_RANGE_HOSIDIUS) c |= SKILL_TIER_HOSIDIUS5;
    return c;
}

/** How many actions the held inputs cover (0: missing an input). */
static inline uint32_t wsk_makeable(const World* w, uint32_t agent, const SkillRow* row) {
    uint32_t best = WORLD_NONE32;
    for (int i = 0; i < row->in_count; i++) {
        const SkillIo* io = &SKILL_IO[row->io_first + i];
        uint32_t held = osrs_obj_inv_count(&w->agents[agent].inv, io->obj);
        uint32_t k = io->flags & SKILL_IO_FRACTION ? (held ? held * io->qty_max - w->agents[agent].cold->thread_used : 0) / io->qty_min : held / io->qty_min;
        if (!k) return 0;
        if (k < best) best = k;
    }
    return best == WORLD_NONE32 ? 1 : best;
}

/** Facility mask of the loc a job runs on, 0 for none, WORLD_NONE16 when the loc is gone (a fire burnt out). */
static inline uint16_t wsk_fac_live(const World* w, const WorldTarget* f) {
    if (f->kind != WORLD_TARGET_LOC) return 0;
    if (world_loc_find(w, f->tile, f->type, f->shape_angle).src == WORLD_NONE32) return WORLD_NONE16;
    return w->skill->ix->def_facility[f->type];
}

/** Whether row r's SKILL_ROW_GATES unlock, if it has one, is open for agent. */
static inline int wsk_gate_open(const World* w, uint32_t agent, int r) {
    for (int k = 0; k < SKILL_ROW_GATE_COUNT; k++) {
        const SkillRowGate* g = &SKILL_ROW_GATES[k];
        if (g->row == r && !(g->kind == SKILL_GATE_QUEST ? world_quest_unlock_open(w, agent, g->unlock)
                                                         : g->kind == SKILL_GATE_BROADER && world_slayer_has(&w->agents[agent].slayer, WORLD_SLAYER_UNLOCK_BROADER)))
            return 0;
    }
    return 1;
}

/** Every start and completion check of a production row, WORLD_MSG_NONE when it may run: level (LEVEL_TOO_LOW, OR AnvilSmithingScript "You
    need a Smithing level of N"), Druidic Ritual for Herblore and Cook's Assistant for the Lumbridge range (QUEST_REQUIRED), the row's
    SKILL_ROW_GATES unlock (NOTHING_INTERESTING before it: the steak sandwich recipe, Broader Fletching), the Ectofuntus with
    SKILL_ECTO_TOKEN_CAP tokens owed (CANT_NOW, wiki Ectofuntus "There isn't room to put any more in."), tools
    (TOOL_REQUIRED, OR "You need a hammer to work the metal with."), facility, inputs, a cooking tier that applies at this facility. */
static inline WorldMessage wsk_check_recipe(const World* w, uint32_t agent, int r, uint16_t fac, const SkillTier** tier, uint32_t* cover) {
    const SkillRow* row = &SKILL_ROWS[r];
    const WorldPlayer* p = &w->agents[agent].p;
    if (p->current[row->skill] < row->level) return WORLD_MSG_LEVEL_TOO_LOW;
    if (row->skill == OSRS_SKILL_HERBLORE && !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_HERBLORE)) return WORLD_MSG_QUEST_REQUIRED;
    if ((fac & SKILL_FACILITY_RANGE_LUMBRIDGE) && !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_COOKS_RANGE)) return WORLD_MSG_QUEST_REQUIRED;
    if (!wsk_gate_open(w, agent, r)) return WORLD_MSG_NOTHING_INTERESTING;
    if (row->facility_mask && !(row->facility_mask & fac)) return WORLD_MSG_NOTHING_INTERESTING;
    *cover = wsk_makeable(w, agent, row);
    if (!*cover) return WORLD_MSG_NOTHING_INTERESTING;
    if ((row->facility_mask & SKILL_FACILITY_ECTOFUNTUS) && osrs_quest_var_get(w->agents[agent].quest, OSRS_QUEST_VAR_ECTO_OWED) >= SKILL_ECTO_TOKEN_CAP)
        return WORLD_MSG_CANT_NOW;
    if (!wsk_tools_held(w, agent, row)) return WORLD_MSG_TOOL_REQUIRED;
    *tier = NULL;
    if (row->tier_count) {
        int i = wsk_best_tier(w, agent, row, wsk_cook_conds(w, agent, fac), p->current[row->skill], wsk_roll_level(p, row->skill, 0));
        if (i < 0) return WORLD_MSG_NOTHING_INTERESTING;
        *tier = &SKILL_TIERS[row->tier_first + i];
    }
    return WORLD_MSG_NONE;
}

static inline WorldMessage wsk_refusal(const World* w, uint32_t agent, int r, uint16_t fac) {
    const SkillTier* tier;
    uint32_t cover;
    return wsk_check_recipe(w, agent, r, fac, &tier, &cover);
}

static inline int wsk_startable(const World* w, uint32_t agent, int r, uint16_t fac) { return wsk_refusal(w, agent, r, fac) == WORLD_MSG_NONE; }

/* ---- gathering ---- */

/** An output's count for one action at the skill's level: qty_min..qty_max, plus level / step for a level-stepped output. */
static inline uint32_t wsk_qty(const World* w, uint32_t agent, const SkillIo* io, int level) {
    uint32_t step = io->flags >> SKILL_IO_LEVEL_STEP_SHIFT;
    return io->qty_min + (step ? (uint32_t)level / step : 0) +
           (io->qty_max > io->qty_min ? w_random(w, agent, WSK_RNG_QTY, io->qty_max - io->qty_min + 1) : 0);
}

/** Node slot of the placement src (cached per agent), WORLD_NONE32 for a placement with no timed or counted node. */
static inline uint32_t wsk_tree_slot(WorldSkill* ws, WskAgent* sa, uint32_t src, uint16_t row) {
    if (sa->node_src == src) return sa->node_tree;
    uint32_t lo = 0, hi = SKILL_NODE_COUNT;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (SKILL_NODES[mid].placement < src) lo = mid + 1;
        else hi = mid;
    }
    sa->node_src = src;
    sa->node_tree = WORLD_NONE32;
    for (; lo < SKILL_NODE_COUNT && SKILL_NODES[lo].placement == src; lo++)
        if (SKILL_NODES[lo].row == row && ws->ix->node_tree[lo] != WORLD_NONE16) sa->node_tree = ws->ix->node_tree[lo];
    return sa->node_tree;
}

static inline int wsk_nest_excluded(uint16_t log) {
    for (size_t i = 0; i < sizeof(SKILL_NEST_EXCLUDED_LOGS) / sizeof(SKILL_NEST_EXCLUDED_LOGS[0]); i++)
        if (SKILL_NEST_EXCLUDED_LOGS[i] == log) return 1;
    return 0;
}

/** A bird nest of SKILL_NEST_TABLE on a random walkable tile next to the agent (its own tile when none), private to it
    (OR WoodcuttingSideDropsScript.kt rollNest; wiki Bird nest: a random adjacent tile). */
static inline void wsk_nest_drop(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    uint32_t total = 0;
    for (size_t i = 0; i < sizeof(SKILL_NEST_TABLE) / sizeof(SKILL_NEST_TABLE[0]); i++) total += SKILL_NEST_TABLE[i].weight;
    uint32_t pick = w_random(w, agent, WSK_RNG_NEST_PICK, total);
    size_t i = 0;
    while (pick >= SKILL_NEST_TABLE[i].weight) pick -= SKILL_NEST_TABLE[i++].weight;
    uint16_t nest = SKILL_NEST_TABLE[i].obj;
    uint32_t cand[8], n = 0;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) {
            uint32_t x = (uint32_t)(a->p.x + dx), y = (uint32_t)(a->p.y + dy);
            if ((dx || dy) && !(osrs_world_walk_flags(world_flags(w, x, y, a->plane)) & COLLISION_BLOCKED)) cand[n++] = osrs_world_pack_tile(x, y, a->plane);
        }
    uint32_t tile = n ? cand[w_random(w, agent, WSK_RNG_NEST_TILE, n)] : osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    w_obj_add(w, nest, 1, tile, agent, osrs_obj_has(nest, OSRS_OBJ_TRADEABLE) ? SKILL_NEST_REVEAL_TICKS : WORLD_NONE32, SKILL_NEST_DESPAWN_TICKS);
}

static inline void wsk_gather_loc(World* w, uint32_t agent, const WorldTarget* t) {
    WorldSkill* ws = w->skill;
    WorldAgent* a = &w->agents[agent];
    WskAgent* sa = &ws->agents[agent];
    uint16_t r = ws->ix->def_gather[t->type];
    const SkillRow* row = &SKILL_ROWS[r];
    const SkillGather* g = &SKILL_GATHER[row->aux];
    int level = a->p.current[row->skill];
    if (level < row->level) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
    if (!osrs_obj_inv_free_slots(&a->inv)) {
        if (row->skill == OSRS_SKILL_MINING && t->op == WSK_OP_CONTINUE) w_anim(w, agent, WORLD_ANIM_RESET);
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    uint32_t now = w->tick;
    WorldActionClock c = w_action_clock(w, agent);
    int tier = -1;
    if (t->op != WSK_OP_CONTINUE || sa->anim_delay <= now)
        tier = wsk_best_tier(w, agent, row, 0, level, wsk_roll_level(&a->p, row->skill, 0));
    if (t->op != WSK_OP_CONTINUE && c == WORLD_ACTION_EXPIRED) {
        if (tier < 0) {
            w_message(w, agent, wsk_tool_any(w, agent, row) ? WORLD_MSG_LEVEL_TOO_LOW : WORLD_MSG_TOOL_REQUIRED);
            return;
        }
        uint32_t delay = row->ticks ? row->first_ticks : (row->skill == OSRS_SKILL_MINING ? 3u : (uint32_t)(SKILL_TIERS[row->tier_first + tier].interval - 1u));
        w_set_action_delay(w, agent, delay);
        sa->anim_delay = now + delay;
        sa->last_op_tick = now;
        w_reop(w, agent, t, t->op);
        return;
    }
    if (tier >= 0) {
        if (sa->anim_delay <= now) sa->anim_delay = now + WSK_ANIM_REFRESH;
        w_anim(w, agent, wsk_gather_seq(w, agent, &SKILL_TIERS[row->tier_first + tier], t));
    }
    sa->last_op_tick = now;
    uint32_t tree = WORLD_NONE32;
    int32_t active = 0;
    int boost = 0;
    if (g->deplete == SKILL_DEPLETE_TIMER) {
        uint32_t src = world_loc_find(w, t->tile, t->type, t->shape_angle).src;
        tree = wsk_tree_slot(ws, sa, src, r);
        if (tree == WORLD_NONE32) world_abort("wsk: timed tree placement without a node");
        WskTree* tr = &ws->trees[tree];
        active = wsk_tree_advance(tr, now);
        boost = wsk_tree_choppers(tr, now);
        if (boost > SKILL_FORESTRY_BOOST_CAP) boost = SKILL_FORESTRY_BOOST_CAP;
    } else {
        sa->node_tree = WORLD_NONE32, sa->node_src = WORLD_NONE32;
    }
    if (c == WORLD_ACTION_PENDING) { w_reop(w, agent, t, WSK_OP_CONTINUE); return; }
    uint32_t area = row->skill == OSRS_SKILL_MINING ? wsk_area_flags(a->p.x, a->p.y, a->plane) : 0;
    int guild_boost = (area & SKILL_AREA_MINING_GUILD) ? SKILL_MINING_GUILD_BOOST : 0;
    if (row->skill == OSRS_SKILL_WOODCUTTING && a->plane == 0 && a->p.x >= 1563 && a->p.x <= 1657 && a->p.y >= 3470 && a->p.y <= 3518)
        guild_boost += 7;
    else if (row->skill == OSRS_SKILL_FISHING && a->plane == 0 && a->p.x >= 2580 && a->p.x <= 2615 && a->p.y >= 3390 && a->p.y <= 3445)
        guild_boost += 7;
    int L = wsk_roll_level(&a->p, row->skill, boost + guild_boost);
    if (tier < 0 || boost || guild_boost) tier = wsk_best_tier(w, agent, row, 0, level, L);
    if (tier < 0) { w_message(w, agent, wsk_tool_any(w, agent, row) ? WORLD_MSG_LEVEL_TOO_LOW : WORLD_MSG_TOOL_REQUIRED); return; }
    const SkillTier* st = &SKILL_TIERS[row->tier_first + tier];
    if (c == WORLD_ACTION_EXPIRED || row->skill == OSRS_SKILL_MINING) {
        uint32_t delay = row->ticks ? row->ticks : st->interval;
        if (st->fast_den && !w_random(w, agent, WSK_RNG_FAST, st->fast_den)) delay--;
        w_set_action_delay(w, agent, delay - (c == WORLD_ACTION_EXPIRED));
        if (c == WORLD_ACTION_EXPIRED) { w_reop(w, agent, t, WSK_OP_CONTINUE); return; }
    }
    sa->last_roll_tick = now;
    uint32_t gem_den = wsk_charged_glory(a) ? 86u : SKILL_GEM_PREROLL_DEN;
    if (g->gem_preroll && !w_random(w, agent, WSK_RNG_GEM, gem_den)) {
        uint32_t pick = w_random(w, agent, WSK_RNG_GEM_TABLE, 128);
        for (size_t i = 0; i < sizeof(SKILL_GEM_TABLE) / sizeof(SKILL_GEM_TABLE[0]); i++) {
            if (pick >= SKILL_GEM_TABLE[i].weight) {
                pick -= SKILL_GEM_TABLE[i].weight;
                continue;
            }
            if (SKILL_GEM_TABLE[i].obj != SKILL_NONE16) w_inv_add(w, agent, SKILL_GEM_TABLE[i].obj, 1);
            break;
        }
        w_reop(w, agent, t, WSK_OP_CONTINUE);
        return;
    }
    if ((int)w_random(w, agent, WSK_RNG_ROLL, 256) >= wsk_threshold(st->low, st->high, L)) { w_reop(w, agent, t, WSK_OP_CONTINUE); return; }
    const SkillIo* out = &SKILL_IO[row->io_first + row->in_count + (g->alt_level && level >= g->alt_level)];
    w_inv_add(w, agent, area & SKILL_AREA_PERFECT_GOLD && out->obj == SKILL_GOLD_ORE_OBJ ? SKILL_PERFECT_GOLD_ORE_OBJ : out->obj, wsk_qty(w, agent, out, L));
    w_stat_advance(w, agent, (OsrsSkill)row->skill, row->xp_tenths);
    if (row->skill == OSRS_SKILL_WOODCUTTING && !wsk_nest_excluded(out->obj) && !w_random(w, agent, WSK_RNG_NEST, SKILL_BIRD_NEST_DEN)) wsk_nest_drop(w, agent);
    int deplete = g->deplete == SKILL_DEPLETE_ONE || (g->deplete == SKILL_DEPLETE_TIMER && active >= g->despawn_ticks);
    if (g->deplete == SKILL_DEPLETE_COUNT) {
        uint32_t slot = wsk_tree_slot(ws, sa, world_loc_find(w, t->tile, t->type, t->shape_angle).src, r);
        if (slot == WORLD_NONE32) world_abort("wsk: counted rock placement without a node");
        WskTree* rock = &ws->trees[slot];
        if (!rock->yield) rock->yield = (uint8_t)(g->count_min + w_random(w, agent, WSK_RNG_YIELD, (uint32_t)g->count_max - g->count_min + 1));
        deplete = !--rock->yield;
    }
    if (!deplete) {
        w_reop(w, agent, t, WSK_OP_CONTINUE);
        return;
    }
    if (tree != WORLD_NONE32) ws->trees[tree].live = 0;
    w_anim(w, agent, WORLD_ANIM_RESET);
    uint32_t respawn = g->respawn_lo + w_random(w, agent, WSK_RNG_RESPAWN, (uint32_t)g->respawn_hi - g->respawn_lo + 1);
    w_loc_change(w, t, ws->ix->def_depleted[t->type], t->tile, t->shape_angle, area & SKILL_AREA_MINING_GUILD ? respawn / SKILL_MINING_GUILD_RESPAWN_DIV : respawn);
}

static inline const SkillNpcOp* wsk_npc_op(uint32_t npc, uint8_t slot) {
    const int count = (int)(sizeof(SKILL_NPC_OPS) / sizeof(SKILL_NPC_OPS[0]));
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        const SkillNpcOp* e = &SKILL_NPC_OPS[mid];
        if (e->npc < npc || (e->npc == npc && e->slot < slot)) lo = mid + 1;
        else hi = mid;
    }
    if (lo == count) return NULL;
    const SkillNpcOp* e = &SKILL_NPC_OPS[lo];
    return e->npc == npc && e->slot == slot ? e : NULL;
}

/** Next fishable row in [row, end), with its tool tier (NULL for a plain tool group). */
static inline const SkillRow* wsk_fish_next(const World* w, uint32_t agent, const SkillRow* row, const SkillRow* end, int L, const SkillTier** tier) {
    int level = w->agents[agent].p.current[OSRS_SKILL_FISHING];
    for (; row != end; row++) {
        if (level < row->level || !wsk_makeable(w, agent, row) || !wsk_tools_held(w, agent, row)) continue;
        *tier = NULL;
        if (row->tier_count) {
            int i = wsk_best_tier(w, agent, row, 0, level, L);
            if (i < 0) continue;
            *tier = &SKILL_TIERS[row->tier_first + i];
        }
        return row;
    }
    return NULL;
}

static inline int wsk_fish_op_usable(const World* w, uint32_t agent, const SkillNpcOp* op, int L) {
    const SkillRow* first = &SKILL_ROWS[op->row];
    const SkillTier* tier;
    return wsk_fish_next(w, agent, first, first + op->count, L, &tier) != NULL;
}

/** Fishing: rolls each usable cascade row highest level first, the first success catches (wiki Skilling success rate,
    Cascading chances). A roll needs the spot op'd on the tick before too (wiki Tick manipulation, 2-tick Fishing). Seqs (LC
    fishing spot scripts): the tool's cast seq on the tick after a fresh start, its roll seq on every roll, reset when the
    agent can no longer fish. */
static inline void wsk_gather_npc(World* w, uint32_t agent, const WorldTarget* t) {
    WorldSkill* ws = w->skill;
    WorldAgent* a = &w->agents[agent];
    WskAgent* sa = &ws->agents[agent];
    uint32_t now = w->tick;
    if (t->op != WSK_OP_CONTINUE) {
        const SkillNpcOp* e = wsk_npc_op(t->type, t->op);
        sa->gather_row = e->row, sa->gather_count = e->count;
    }
    int L = wsk_roll_level(&a->p, OSRS_SKILL_FISHING, 0);
    const SkillRow* first = &SKILL_ROWS[sa->gather_row];
    const SkillRow* end = first + sa->gather_count;
    const SkillTier* tier;
    const SkillRow* row = wsk_fish_next(w, agent, first, end, L, &tier);
    if (!row) {
        int tool = 0, bait = 0;
        for (const SkillRow* r = first; r != end && !(tool && bait); r++) {
            tool = tool || wsk_tool_any(w, agent, r);
            bait = bait || wsk_makeable(w, agent, r);
        }
        w_anim(w, agent, WORLD_ANIM_RESET);
        w_message(w, agent, tool && bait ? WORLD_MSG_LEVEL_TOO_LOW : WORLD_MSG_TOOL_REQUIRED);
        return;
    }
    if (!osrs_obj_inv_free_slots(&a->inv)) {
        w_anim(w, agent, WORLD_ANIM_RESET);
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    WorldActionClock c = w_action_clock(w, agent);
    int consecutive = sa->last_op_tick + 1 == now;
    sa->last_op_tick = now;
    if (c == WORLD_ACTION_EXPIRED) {
        if (t->op != WSK_OP_CONTINUE) sa->anim_delay = now + 1;
        w_set_action_delay(w, agent, t->op != WSK_OP_CONTINUE ? first->first_ticks : first->ticks - 1u);
        w_reop(w, agent, t, WSK_OP_CONTINUE);
        return;
    }
    int roll = consecutive && c != WORLD_ACTION_PENDING;
    if (roll || (consecutive && sa->anim_delay == now)) {
        const SkillToolAnim* anim = wsk_group_anim(w, agent, tier ? tier->group : SKILL_REQS[row->req_first]);
        if (sa->anim_delay == now) w_anim(w, agent, anim->seq);
        if (roll) w_anim(w, agent, anim->alt);
    }
    if (!roll) { w_reop(w, agent, t, WSK_OP_CONTINUE); return; }
    sa->last_roll_tick = now;
    for (; row; row = wsk_fish_next(w, agent, row + 1, end, L, &tier)) {
        int low = tier ? tier->low : row->low, high = tier ? tier->high : row->high;
        if ((int)w_random(w, agent, WSK_RNG_ROLL + (uint32_t)(row - first), 256) >= wsk_threshold(low, high, L)) continue;
        for (int i = 0; i < row->in_count; i++) w_inv_del(w, agent, SKILL_IO[row->io_first + i].obj, SKILL_IO[row->io_first + i].qty_min);
        const SkillIo* out = &SKILL_IO[row->io_first + row->in_count];
        w_inv_add(w, agent, out->obj, wsk_qty(w, agent, out, L));
        w_stat_advance(w, agent, OSRS_SKILL_FISHING, row->xp_tenths);
        break;
    }
    w_reop(w, agent, t, WSK_OP_CONTINUE);
}

/** Moves due fishing spots (wiki Fishing spots: every 250-530 ticks; LC fishing_movement.rs2: a random tile of the
    spot's area no fishing spot stands on, 50 tries, else it stays) and stops whoever was fishing them (OR Fishing.kt
    attemptCatch). Spots whose spawn tile is in no LC area never move. Call once per tick after world_step. */
static inline void wsk_world_tick(World* w) {
    WorldSkill* ws = w->skill;
    const WskIndex* ix = ws->ix;
    while (ws->heap_n && ws->heap[0].due <= w->tick) {
        WskSpotDue e = wsk_heap_pop(ws);
        uint32_t spawn = ix->spot_spawn[e.spot];
        WorldNpc* n = &w->npcs[spawn];
        uint32_t area = ix->spot_area[e.spot], first = SKILL_SPOT_AREA_OFF[area], count = SKILL_SPOT_AREA_OFF[area + 1] - first;
        if (world_npc_active(w, spawn) && n->mode != WORLD_NPC_DEAD)
            for (uint32_t k = 0; k < SKILL_FISHING_SPOT_MOVE_TRIES; k++) {
                uint32_t tile = SKILL_SPOT_TILES[first + world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | spawn, WORLD_RNG_CONTENT + WSK_RNG_SPOT + 1 + k), count)];
                uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), plane = osrs_world_tile_plane(tile);
                int taken = 0;
                for (uint32_t m = ix->area_member_off[area]; m < ix->area_member_off[area + 1] && !taken; m++) {
                    const WorldNpc* o = &w->npcs[ix->spot_spawn[ix->area_members[m]]];
                    taken = o->x == x && o->y == y && o->plane == plane;
                }
                if (taken) continue;
                world_npc_move_to(w, n, x, y, plane);
                n->dest_x = (uint16_t)x, n->dest_y = (uint16_t)y;
                n->last_move = w->tick;
                for (uint32_t i = 0; i < w->agent_count; i++) {
                    WorldAgent* a = &w->agents[i];
                    if (a->ix.kind == WORLD_TARGET_NPC && a->ix.handle == spawn) a->ix.kind = WORLD_TARGET_NONE, a->route_n = a->route_i = 0;
                }
                break;
            }
        wsk_heap_push(ws, (WskSpotDue){w->tick + wsk_spot_gap(w, spawn, 0x40), e.spot});
    }
    if (ws->other_tick) ws->other_tick(w);
}

/* ---- production ---- */

/** Adds row r to the make-X menu once, unless its gate is closed: a locked recipe is not offered (lostcity cooking.rs2 offers the thorough
    karambwan cook only after Tinsay's lesson, the poor one before). */
static inline uint32_t wsk_menu_add(World* w, uint32_t agent, int r) {
    WskAgent* sa = &w->skill->agents[agent];
    if (!wsk_gate_open(w, agent, r)) return 0;
    for (int i = 0; i < sa->menu_n; i++)
        if (sa->menu[i] == r) return 0;
    if (sa->menu_n == WSK_MENU_MAX) world_abort("wsk: make-X menu over WSK_MENU_MAX");
    sa->menu[sa->menu_n++] = (uint16_t)r;
    return 1;
}

/** FIREMAKING row lighting log obj, -1 for none. */
static inline int wsk_fire_row(const WskIndex* ix, uint16_t obj) {
    for (uint32_t i = 0; i < ix->fm_n; i++)
        if (ix->fm_obj[i] == obj) return ix->fm_row[i];
    return -1;
}

static inline int wsk_inputs_held(const World* w, uint32_t agent, const SkillRow* row) { return wsk_makeable(w, agent, row) > 0; }

static inline void wsk_job(World* w, uint32_t agent, int32_t arg);

/* Production seqs (OR CookingEvents, AnvilSmithingScript, SmeltingScript, CraftingWorker; LC fletching): the row's seq when an
   action starts (herblore: when it completes, OR UnfinishedPotionsEvents); reset when the job stops short, and after the last
   herblore action; cooking never resets. */
static inline void wsk_job_anim(World* w, uint32_t agent, const SkillRow* row, uint16_t fac) {
    const SkillProductAnim* pa = wsk_produce_anim(row, fac);
    if (pa) wsk_play(w, agent, pa);
}

static inline void wsk_job_stop(World* w, uint32_t agent, const SkillRow* row, uint16_t fac) {
    if (row->skill != OSRS_SKILL_COOKING && wsk_produce_anim(row, fac)) w_anim(w, agent, WORLD_ANIM_RESET);
}

static inline uint32_t wsk_batch_ticks(const SkillRow* row, uint32_t ticks) {
    if (row->skill == OSRS_SKILL_COOKING && ticks < 4u &&
        (row->facility_mask & (SKILL_FACILITY_FIRE | SKILL_FACILITY_RANGE | SKILL_FACILITY_RANGE_LUMBRIDGE | SKILL_FACILITY_RANGE_HOSIDIUS))) return 4u;
    if (row->skill == OSRS_SKILL_FLETCHING && row->ticks < 2u && ticks < 2u) return 2u;
    return ticks;
}

static inline uint32_t wsk_job_cycle(const SkillRow* row) {
    return wsk_batch_ticks(row, row->ticks ? row->ticks : 1u);
}

static inline int wsk_in_combat(const World* w, const WorldAgent* a, uint32_t tick) {
    return a->c.in_n != 0 || (w->combat.pvp_hits && a->c.pvp_in_count) ||
           (a->c.pvn_last && tick - a->c.pvn_last <= 4u) ||
           (a->c.pvp_last && tick - a->c.pvp_last <= 4u);
}

/** Starts row r as a weak-queue job of count actions, capped at the actions the held inputs cover (WSK_MAKE_ALL: until
    inputs run out). The first lands after first_ticks, or single_ticks for a lone action without make-X, which a
    SKILL_ROW_SINGLE_IN_OP row completes in the op. A start from a held item sets the skilling timer to that delay (wiki
    Tick manipulation: herb tar 3, knife on teak 3). */
static inline void wsk_job_start(World* w, uint32_t agent, int r, uint32_t count, const WorldTarget* fac, int from_held, int single) {
    const SkillRow* row = &SKILL_ROWS[r];
    WskAgent* sa = &w->skill->agents[agent];
    uint16_t live = wsk_fac_live(w, fac);
    const SkillTier* tier;
    uint32_t cover;
    WorldMessage no = live == WORLD_NONE16 ? WORLD_MSG_NOTHING_INTERESTING : wsk_check_recipe(w, agent, r, live, &tier, &cover);
    if (no != WORLD_MSG_NONE) { w_message(w, agent, no); return; }
    if (count > cover) count = cover;
    if (count > 0xFFFFu) count = 0xFFFFu;
    sa->menu_n = 0;
    w_close_modal(w, agent);
    sa->fac = *fac;
    if (row->kind == SKILL_ROW_TAN) {
        OsrsObjInventory* inv = &w->agents[agent].inv;
        uint32_t n = count == WSK_MAKE_ALL ? cover : count;
        for (int i = 0; i < row->in_count; i++) osrs_obj_inv_del(inv, SKILL_IO[row->io_first + i].obj, SKILL_IO[row->io_first + i].qty_min * n);
        if (!osrs_obj_inv_add(inv, SKILL_IO[row->io_first + row->in_count].obj, n)) world_abort("wsk: tanned leather does not fit");
        return;
    }
    uint32_t first = single ? row->single_ticks - 1u : wsk_batch_ticks(row, row->first_ticks);
    if (from_held) wsk_timer_set(w, agent, first);
    if (row->skill != OSRS_SKILL_HERBLORE) wsk_job_anim(w, agent, row, live);
    if (single && (row->flags & SKILL_ROW_SINGLE_IN_OP)) { wsk_job(w, agent, (int32_t)((uint32_t)r | 1u << 16)); return; }
    w_queue(w, agent, WORLD_QUEUE_WEAK, WSK_S_JOB, first, (int32_t)((uint32_t)r | count << 16));
}

/** A lone recipe skips make-X for Clean and grind, or when the inputs cover exactly one action (wiki Tick manipulation). */
static inline int wsk_direct_recipe(const World* w, uint32_t agent, const SkillRow* row) {
    return (row->flags & SKILL_ROW_HELD_ALL) || wsk_makeable(w, agent, row) == 1;
}

static inline void wsk_menu_finish(World* w, uint32_t agent, const WorldTarget* fac, int from_held) {
    WskAgent* sa = &w->skill->agents[agent];
    if (!sa->menu_n) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
    if (sa->menu_n == 1 && SKILL_ROWS[sa->menu[0]].kind != SKILL_ROW_TAN && wsk_direct_recipe(w, agent, &SKILL_ROWS[sa->menu[0]])) {
        int r = sa->menu[0];
        int all = (SKILL_ROWS[r].flags & SKILL_ROW_HELD_ALL) != 0;
        sa->menu_n = 0;
        wsk_job_start(w, agent, r, all ? WSK_MAKE_ALL : 1, fac, from_held, !all);
        return;
    }
    const WorldAgent* a = &w->agents[agent];
    if (wsk_in_combat(w, a, w->tick)) { sa->menu_n = 0; return; }
    sa->fac = *fac;
    sa->menu_held = (uint8_t)from_held;
    w_open_modal(w, agent, WORLD_MODAL_MAKE);
}

/** A tanner's Trade op (wiki Tanner): the make-X modal over the tanner's rows whose hide is held, even for one hide (the Tan window
    opens on Trade; in game it is its own window). A make tans the whole count at once (wsk_job_start). */
static inline void wsk_tan(World* w, uint32_t agent, const WorldTarget* t) {
    const SkillNpcOp* e = wsk_npc_op(t->type, t->op);
    w->skill->agents[agent].menu_n = 0;
    for (int k = 0; k < e->count; k++)
        if (w_inv_count(w, agent, SKILL_IO[SKILL_ROWS[e->row + k].io_first].obj)) wsk_menu_add(w, agent, e->row + k);
    wsk_menu_finish(w, agent, t, 0);
}

/** Adds every row of facility fac that takes obj and has its inputs held, up to the WSK_MENU_MAX make-X slots. */
static inline void wsk_menu_facility(World* w, uint32_t agent, uint16_t obj, uint16_t fac) {
    const WskIndex* ix = w->skill->ix;
    for (uint32_t i = wsk_lower_bound(ix->uses, ix->use_n, (uint64_t)obj << 32); i < ix->use_n && ix->uses[i] >> 32 == obj; i++) {
        int r = (int)(uint32_t)ix->uses[i];
        if ((SKILL_ROWS[r].facility_mask & fac) && wsk_inputs_held(w, agent, &SKILL_ROWS[r]) && w->skill->agents[agent].menu_n < WSK_MENU_MAX)
            wsk_menu_add(w, agent, r);
    }
}

/** Item used on a facility loc: the rows of that obj. A facility op: the rows of every held obj, in inventory order (Void
    Furnace.kt smeltingOptions lists every bar, not the rows of the first ore). */
static inline void wsk_facility(World* w, uint32_t agent, const WorldTarget* t) {
    WskAgent* sa = &w->skill->agents[agent];
    const OsrsObjInventory* inv = &w->agents[agent].inv;
    uint16_t view = world_loc_view(w, &w->agents[agent], t->type);
    uint16_t fac = view == OSRS_WORLD_NONE16 ? 0 : w->skill->ix->def_facility[view];
    if (!fac || ((fac & SKILL_FACILITY_RANGE_LUMBRIDGE) && !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_COOKS_RANGE))) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    if (t->op == WORLD_OP_USE && inv->obj[t->use_slot] != t->use_obj) return;
    sa->menu_n = 0;
    if (t->op == WORLD_OP_USE) wsk_menu_facility(w, agent, t->use_obj, fac);
    else
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (inv->obj[s] != OSRS_OBJ_NONE) wsk_menu_facility(w, agent, inv->obj[s], fac);
    wsk_menu_finish(w, agent, t, 0);
}

static inline int wsk_fire_blocked(const World* w, uint32_t tile) {
    uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), plane = osrs_world_tile_plane(tile);
    return (world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED) || world_tile_has_centrepiece(w, tile) ||
           (wsk_area_flags((int)x, (int)y, (int)plane) & SKILL_AREA_NO_FIRE);
}

/** Firemaking from the ground log t (LC firemaking.rs2 light_logs_ground, the clock part as written there: first roll
    3 ticks after the first attempt, every roll re-arms the next 4 on; human_createfire on the attempt and every failed roll,
    reset on the light). Success: fire loc for 100-199 ticks, ashes 2 ticks
    before it goes out for 100, the player steps W, else E, S, N. */
static inline void wsk_light(World* w, uint32_t agent, const WorldTarget* t) {
    WorldSkill* ws = w->skill;
    WorldAgent* a = &w->agents[agent];
    const SkillRow* row = &SKILL_ROWS[wsk_fire_row(ws->ix, t->type)];
    uint32_t x = osrs_world_tile_x(t->tile), y = osrs_world_tile_y(t->tile), plane = osrs_world_tile_plane(t->tile);
    if (a->p.current[OSRS_SKILL_FIREMAKING] < row->level || !wsk_tools_held(w, agent, row) || wsk_fire_blocked(w, t->tile)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    WorldActionClock c = w_action_clock(w, agent);
    if (c == WORLD_ACTION_EXPIRED) {
        w_anim(w, agent, SKILL_SEQ_HUMAN_CREATEFIRE);
        w_set_action_delay(w, agent, row->first_ticks);
        w_reop(w, agent, t, WSK_OBJ_OP_LIGHT);
        return;
    }
    if (c == WORLD_ACTION_PENDING) { w_reop(w, agent, t, WSK_OBJ_OP_LIGHT); return; }
    ws->agents[agent].last_roll_tick = w->tick;
    w_set_action_delay(w, agent, row->ticks);
    if ((int)w_random(w, agent, WSK_RNG_ROLL, 256) >= wsk_threshold(row->low, row->high, wsk_roll_level(&a->p, OSRS_SKILL_FIREMAKING, 0))) {
        w_anim(w, agent, SKILL_SEQ_HUMAN_CREATEFIRE);
        w_reop(w, agent, t, WSK_OBJ_OP_LIGHT);
        return;
    }
    w_anim(w, agent, WORLD_ANIM_RESET);
    const SkillFire* f = &SKILL_FIRE[row->aux];
    world_obj_remove(w, (uint16_t)t->handle);
    uint32_t life = f->lifetime_lo + w_random(w, agent, WSK_RNG_FIRE, (uint32_t)f->lifetime_hi - f->lifetime_lo + 1);
    if (a->p.x == (int)x && a->p.y == (int)y) {
        static const int8_t push[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        uint8_t mask = world_step_mask(w, x, y, plane);
        for (int k = 0; k < 4; k++)
            if (mask & world_step_bit(push[k][0], push[k][1])) {
                world_agent_place(w, agent, x + (uint32_t)push[k][0], y + (uint32_t)push[k][1], plane);
                w_delay(w, agent, 0, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
                break;
            }
    }
    w_loc_add(w, ws->ix->fire_def, t->tile, ws->ix->fire_shape_angle, life);
    w_obj_add(w, f->ashes_obj, 1, t->tile, WORLD_NO_OWNER, life - 2, life - 2 + f->ashes_ticks);
    w_stat_advance(w, agent, OSRS_SKILL_FIREMAKING, row->xp_tenths);
}

/** Inventory op or item on item: firemaking (tinderbox on logs: drop the log, light it), else the make-X menu of the
    held pair (Clean on a grimy herb: the single-input row). */
static inline void wsk_held(World* w, uint32_t agent, const WorldTarget* t) {
    WorldSkill* ws = w->skill;
    const WskIndex* ix = ws->ix;
    WorldAgent* a = &w->agents[agent];
    WskAgent* sa = &ws->agents[agent];
    uint32_t key = wsk_pair_key(t->type, t->op == WORLD_OP_USE ? t->use_obj : SKILL_NONE16);
    uint32_t first = wsk_lower_bound(ix->pairs, ix->pair_n, (uint64_t)key << 32);
    sa->menu_n = 0;
    for (uint32_t i = first; i < ix->pair_n && ix->pairs[i] >> 32 == key; i++) {
        int r = (int)(uint32_t)ix->pairs[i];
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind == SKILL_ROW_FIREMAKING) {
            uint16_t log = SKILL_IO[row->io_first].obj;
            uint8_t slot = log == t->type ? (uint8_t)t->handle : t->use_slot;
            uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
            if (a->p.current[OSRS_SKILL_FIREMAKING] < row->level) {
                w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
                return;
            }
            if (wsk_fire_blocked(w, tile)) {
                w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
                return;
            }
            w_obj_drop(w, agent, slot);
            uint16_t o = world_obj_find(w, tile, log, agent);
            WorldTarget g = {.tile = tile, .handle = o, .type = log, .kind = WORLD_TARGET_OBJ, .op = WSK_OBJ_OP_LIGHT, .ap_range = WORLD_DEFAULT_AP_RANGE, .gen = w->objs[o].gen};
            w_face_target(w, a, &g);
            a->ix = g;
            wsk_light(w, agent, &g);
            return;
        }
        if (wsk_inputs_held(w, agent, row)) wsk_menu_add(w, agent, r);
    }
    wsk_menu_finish(w, agent, &WORLD_NO_TARGET, 1);
}

/** Make-X button (modal_op 1): handle = modal_slot menu index, tile = modal_value count (WSK_MAKE_ALL for all). */
static inline void wsk_make(World* w, uint32_t agent, const WorldTarget* t) {
    WskAgent* sa = &w->skill->agents[agent];
    if (t->handle >= sa->menu_n) return;
    wsk_job_start(w, agent, sa->menu[t->handle], t->tile, &sa->fac, sa->menu_held, 0);
}

/** One completion of a production job: re-check, roll (cooking tier of the facility, or the row curve: iron ore 50%),
    swap inputs for outputs or the fail obj, xp on success, re-queue every `ticks`. */
static inline void wsk_job(World* w, uint32_t agent, int32_t arg) {
    WskAgent* sa = &w->skill->agents[agent];
    int r = arg & 0xFFFF;
    uint32_t left = (uint32_t)arg >> 16;
    const SkillRow* row = &SKILL_ROWS[r];
    WorldAgent* a = &w->agents[agent];
    uint16_t fac = wsk_fac_live(w, &sa->fac);
    const SkillTier* tier;
    uint32_t cover;
    if (fac == WORLD_NONE16 || wsk_check_recipe(w, agent, r, fac, &tier, &cover) != WORLD_MSG_NONE) {
        wsk_job_stop(w, agent, row, fac);
        return;
    }
    if (row->skill == OSRS_SKILL_HERBLORE) wsk_job_anim(w, agent, row, fac);
    int L = wsk_roll_level(&a->p, row->skill, 0);
    int low = tier ? tier->low : row->low, high = tier ? tier->high : row->high;
    int ring_of_forging = row->skill == OSRS_SKILL_SMITHING && row->in_count == 1 && row->out_count == 1 &&
                          SKILL_IO[row->io_first].obj == 440 && SKILL_IO[row->io_first + 1].obj == 2351 &&
                          a->worn.obj[OSRS_WEARPOS_RING] == 2568;
    int success = ring_of_forging || (!low && !high) || (int)w_random(w, agent, WSK_RNG_ROLL, 256) < wsk_threshold(low, high, L);
    OsrsObjInventory before = a->inv;
    for (int i = 0; i < row->in_count; i++) {
        const SkillIo* io = &SKILL_IO[row->io_first + i];
        if (!(io->flags & SKILL_IO_FRACTION)) {
            w_inv_del(w, agent, io->obj, io->qty_min);
            continue;
        }
        a->cold->thread_used = (uint8_t)(a->cold->thread_used + io->qty_min);
        if (a->cold->thread_used >= io->qty_max) a->cold->thread_used = (uint8_t)(a->cold->thread_used - io->qty_max), w_inv_del(w, agent, io->obj, 1);
    }
    int added = 1;
    if (success)
        for (int i = 0; i < row->out_count && added; i++) {
            const SkillIo* io = &SKILL_IO[row->io_first + row->in_count + i];
            added = w_inv_add(w, agent, io->obj, wsk_qty(w, agent, io, w->agents[agent].p.current[row->skill]));
        }
    else if (row->fail_obj != SKILL_NONE16)
        added = w_inv_add(w, agent, row->fail_obj, 1);
    if (!added) {
        a->inv = before;
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        wsk_job_stop(w, agent, row, fac);
        return;
    }
    if (success) w_stat_advance(w, agent, (OsrsSkill)row->skill, wsk_goldsmith(a, row) ? SKILL_GOLDSMITH_GOLD_BAR_XP : row->xp_tenths);
    if (row->facility_mask & SKILL_FACILITY_ECTOFUNTUS)
        osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_ECTO_OWED, osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_ECTO_OWED) + SKILL_ECTO_TOKENS);
    for (int i = 0; success && i < row->out_count; i++) world_quest_obtain(w, agent, SKILL_IO[row->io_first + row->in_count + i].obj);
    sa->last_roll_tick = w->tick;
    if (left == 1) {
        if (row->skill == OSRS_SKILL_HERBLORE) wsk_job_stop(w, agent, row, fac);
        return;
    }
    if (!wsk_startable(w, agent, r, fac)) {
        wsk_job_stop(w, agent, row, fac);
        return;
    }
    if (row->skill != OSRS_SKILL_HERBLORE) wsk_job_anim(w, agent, row, fac);
    uint32_t cycle = wsk_job_cycle(row);
    w_queue(w, agent, WORLD_QUEUE_WEAK, WSK_S_JOB, cycle - 1, (int32_t)((uint32_t)r | (left ? left - 1 : 0) << 16));
}

/* ---- content hooks ---- */

static inline int world_skill_owns(uint16_t script) { return script >= WSK_SCRIPT_BASE && script < WSK_SCRIPT_END; }

static inline int wsk_facility_takes(const WskIndex* ix, uint16_t obj, uint16_t fac) {
    for (uint32_t i = wsk_lower_bound(ix->uses, ix->use_n, (uint64_t)obj << 32); i < ix->use_n && ix->uses[i] >> 32 == obj; i++)
        if (SKILL_ROWS[(uint32_t)ix->uses[i]].facility_mask & fac) return 1;
    return 0;
}

/** Script bound to a target (op trigger only), WORLD_SCRIPT_NONE when no skill row handles it. */
static inline uint16_t world_skill_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP || !w->skill) return WORLD_SCRIPT_NONE;
    const WskIndex* ix = w->skill->ix;
    switch (t->kind) {
        case WORLD_TARGET_LOC: {
            if (ix->def_gather[t->type] != WORLD_NONE16 && (t->op == ix->def_gather_op[t->type] || t->op == WSK_OP_CONTINUE)) return WSK_S_GATHER_LOC;
            uint16_t fac = ix->def_facility[t->type];
            if (fac && ((t->op >= 1 && t->op < WORLD_OP_USE) || (t->op == WORLD_OP_USE && wsk_facility_takes(ix, t->use_obj, fac))))
                return WSK_S_FACILITY;
            return WORLD_SCRIPT_NONE;
        }
        case WORLD_TARGET_NPC: {
            const SkillNpcOp* e = t->op == WSK_OP_CONTINUE ? NULL : wsk_npc_op(t->type, t->op);
            if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_TAN) return WSK_S_TAN;
            return t->op == WSK_OP_CONTINUE || (e && SKILL_ROWS[e->row].kind == SKILL_ROW_GATHER_NPC) ? WSK_S_GATHER_NPC : WORLD_SCRIPT_NONE;
        }
        case WORLD_TARGET_HELD: {
            if (t->op != WORLD_OP_USE && t->op != 1) return WORLD_SCRIPT_NONE;
            uint32_t key = wsk_pair_key(t->type, t->op == WORLD_OP_USE ? t->use_obj : SKILL_NONE16);
            uint32_t i = wsk_lower_bound(ix->pairs, ix->pair_n, (uint64_t)key << 32);
            return key && i < ix->pair_n && ix->pairs[i] >> 32 == key ? WSK_S_HELD : WORLD_SCRIPT_NONE;
        }
        case WORLD_TARGET_IF: return t->type == WORLD_MODAL_MAKE ? WSK_S_MAKE : WORLD_SCRIPT_NONE;
        case WORLD_TARGET_OBJ: {
            return t->op == WSK_OBJ_OP_LIGHT && wsk_fire_row(ix, t->type) >= 0 ? WSK_S_LIGHT : WORLD_SCRIPT_NONE;
        }
        default: return WORLD_SCRIPT_NONE;
    }
}

static inline void world_skill_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    switch (script) {
        case WSK_S_GATHER_LOC: wsk_gather_loc(w, agent, t); return;
        case WSK_S_GATHER_NPC: wsk_gather_npc(w, agent, t); return;
        case WSK_S_HELD: wsk_held(w, agent, t); return;
        case WSK_S_FACILITY: wsk_facility(w, agent, t); return;
        case WSK_S_MAKE: wsk_make(w, agent, t); return;
        case WSK_S_JOB: wsk_job(w, agent, arg); return;
        case WSK_S_LIGHT: wsk_light(w, agent, t); return;
        case WSK_S_TAN: wsk_tan(w, agent, t); return;
        default: world_abort("wsk: unknown script");
    }
}

#endif
