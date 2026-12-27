/* Farming on the SKILL_ROWS PLANT rows: per-agent patches resolved lazily from the world clock (100 ticks per minute,
   growth clocks of each crop's cycle_minutes shifted by the agent's 0..31 minute offset), disease rolls hashed per
   (agent, patch, boundary), watering, compost, gardener protection, flower guards, harvest lives, regrowing produce,
   curing, clearing and leprechaun noting. Rules and sources: farming_yield.tsv, farming_disease.tsv, farming_compost.tsv,
   farming_flower_protect.tsv (ocean/osrs/tools/skill_data), Deviations from the live game: ARCHITECTURE.md DEVIATIONS (farming, hunter).

   A patch is a cluster of PLANT placements of one loc def (allotments and hops are many 1x1 locs). Patches never change
   world locs: each agent sees its own state, op 1 runs the action its own view would offer.
   Wired by world_skill_other.h (index, attach, hooks, login). */
#ifndef OSRS_WORLD_FARMING_H
#define OSRS_WORLD_FARMING_H

#include "ocean/osrs/world/world_skill.h"

#define WFM_TICKS_PER_MINUTE 100u
#define WFM_WEED_MINUTES 5u
#define WFM_WEEDS_FULL 3u
#define WFM_OFFSET_MINUTES 32u
#define WFM_BASE_LIVES 3u
#define WFM_CLUSTER_RADIUS 8
#define WFM_GARDENER_RADIUS 16
#define WFM_GUARD_RADIUS 16
#define WFM_RAKE_XP_TENTHS 40u
#define WFM_RAKE_LOW 180
#define WFM_RAKE_HIGH 255

typedef enum { WFM_WEEDS, WFM_GROWING, WFM_DISEASED, WFM_DEAD, WFM_GROWN } WfmState;

enum { WFM_F_PROTECTED = 1, WFM_F_WATERED = 2, WFM_F_CHECKED = 4 };

enum {
    WFM_RNG_DISEASE = 0x300,
    WFM_RNG_RAKE = 0x2A0,
    WFM_RNG_SAVE,
    WFM_RNG_YIELD,
    WFM_RNG_OFFSET,
    WFM_RNG_PRUNE,
};

typedef struct {
    uint32_t tile;
    uint16_t def;
    uint8_t type, plane;
    uint16_t x0, y0, x1, y1;
    uint16_t guard;
    uint16_t pad;
} WfmPatchDef;

typedef struct {
    uint32_t src;
    uint16_t patch, pad;
} WfmPlace;

typedef struct {
    uint32_t spawn;
    uint16_t patch;
    uint8_t slot, pad;
} WfmPay;

typedef struct {
    WfmPatchDef* patches;
    uint32_t patch_n;
    WfmPlace* places;
    uint32_t place_n;
    WfmPay* pays;
    uint32_t pay_n;
    uint8_t* def_type;
    uint16_t* obj_crop;
    uint8_t protectable[sizeof(SKILL_PATCH_NAMES) / sizeof(SKILL_PATCH_NAMES[0])];
} WfmIndex;

typedef struct {
    uint32_t cycle, since;
    uint8_t crop, state, stage, weeds, compost, flags, count, pad;
} WfmPatch;

typedef struct {
    uint64_t salt;
    uint8_t offset, pad[7];
} WfmAgent;

typedef struct {
    const WfmIndex* ix;
    WfmPatch* patches;
    WfmAgent* agents;
} WfmWorld;

/* ---- index ---- */

static int wfm_place_cmp(const void* a, const void* b) {
    uint32_t x = ((const WfmPlace*)a)->src, y = ((const WfmPlace*)b)->src;
    return x < y ? -1 : x > y;
}

static int wfm_pay_cmp(const void* a, const void* b) {
    const WfmPay *x = (const WfmPay*)a, *y = (const WfmPay*)b;
    if (x->spawn != y->spawn) return x->spawn < y->spawn ? -1 : 1;
    return x->slot < y->slot ? -1 : x->slot > y->slot;
}

static inline int wfm_dist(const WfmPatchDef* p, int x, int y) {
    int dx = x < p->x0 ? p->x0 - x : x > p->x1 ? x - p->x1 : 0, dy = y < p->y0 ? p->y0 - y : y > p->y1 ? y - p->y1 : 0;
    return dx > dy ? dx : dy;
}

static inline int wfm_dir_ok(SkillDir dir, int dx, int dy) {
    switch (dir) {
        case SKILL_DIR_ANY: return 1;
        case SKILL_DIR_N: return dy > 0;
        case SKILL_DIR_S: return dy < 0;
        case SKILL_DIR_E: return dx > 0;
        case SKILL_DIR_W: return dx < 0;
        case SKILL_DIR_NE: return dx > 0 && dy > 0;
        case SKILL_DIR_NW: return dx < 0 && dy > 0;
        case SKILL_DIR_SE: return dx > 0 && dy < 0;
        case SKILL_DIR_SW: return dx < 0 && dy < 0;
    }
    return 0;
}

/** Nearest patch of a type whose flags pass want(type), its box centre in dir from (x, y), within radius. */
static inline uint16_t wfm_nearest(const WfmIndex* ix, uint32_t plane, int x, int y, int radius, SkillDir dir, const uint8_t* want) {
    uint16_t best = WORLD_NONE16;
    int best_d = radius + 1;
    for (uint32_t i = 0; i < ix->patch_n; i++) {
        const WfmPatchDef* p = &ix->patches[i];
        int d = wfm_dist(p, x, y);
        if (p->plane != plane || !want[p->type] || d >= best_d || !wfm_dir_ok(dir, (p->x0 + p->x1) - 2 * x, (p->y0 + p->y1) - 2 * y)) continue;
        best = (uint16_t)i, best_d = d;
    }
    return best;
}

static inline WfmIndex* wfm_index_create(const OsrsWorldStatic* s) {
    WfmIndex* ix = (WfmIndex*)calloc(1, sizeof(WfmIndex));
    if (!ix) world_abort("wfm: index allocation failed");
    ix->def_type = (uint8_t*)malloc(s->loc_def_count);
    ix->obj_crop = (uint16_t*)malloc(OSRS_OBJ_COUNT * sizeof(uint16_t));
    ix->patches = (WfmPatchDef*)malloc(SKILL_NODE_COUNT * sizeof(WfmPatchDef));
    ix->places = (WfmPlace*)malloc(SKILL_NODE_COUNT * sizeof(WfmPlace));
    ix->pays = (WfmPay*)malloc((sizeof(SKILL_GARDENERS) / sizeof(SKILL_GARDENERS[0])) * 4 * sizeof(WfmPay));
    if (!ix->def_type || !ix->obj_crop || !ix->patches || !ix->places || !ix->pays) world_abort("wfm: index allocation failed");
    memset(ix->def_type, 0xFF, s->loc_def_count);
    for (uint32_t i = 0; i < OSRS_OBJ_COUNT; i++) ix->obj_crop[i] = WORLD_NONE16;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_PLANT) continue;
        const SkillCrop* c = &SKILL_CROP[row->aux];
        for (uint32_t i = SKILL_TARGET_OFF[row->target]; i < SKILL_TARGET_OFF[row->target + 1]; i++) {
            uint16_t def = osrs_world_def_of_cache_id(s, SKILL_TARGET_IDS[i]);
            if (def != OSRS_WORLD_NONE16) ix->def_type[def] = c->patch;
        }
        if (c->crop_obj != SKILL_NONE16 && c->yield != SKILL_YIELD_CHECK) ix->obj_crop[c->crop_obj] = row->aux;
        ix->protectable[c->patch] |= c->pay_obj != SKILL_NONE16;
    }
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_PRODUCE || row->skill != OSRS_SKILL_HERBLORE || row->in_count != 1 || row->out_count != 1) continue;
        uint16_t in_obj = SKILL_IO[row->io_first].obj;
        uint16_t out_obj = SKILL_IO[row->io_first + 1].obj;
        if (ix->obj_crop[in_obj] != WORLD_NONE16 && ix->obj_crop[out_obj] == WORLD_NONE16) ix->obj_crop[out_obj] = ix->obj_crop[in_obj];
    }
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        uint32_t src = SKILL_NODES[i].placement;
        if (SKILL_ROWS[SKILL_NODES[i].row].kind != SKILL_ROW_PLANT || (ix->place_n && ix->places[ix->place_n - 1].src == src)) continue;
        const OsrsWorldLoc* l = &s->locs[src];
        if (ix->def_type[l->def] == 0xFF) continue;
        uint32_t tile = world_zone_tile_packed(s, world_static_loc_zone(s, src), l->tile);
        int x = (int)osrs_world_tile_x(tile), y = (int)osrs_world_tile_y(tile), plane = (int)osrs_world_tile_plane(tile);
        const OsrsWorldLocDef* d = &s->loc_defs[l->def];
        int w = (l->shape_angle & 1) ? d->size_y : d->size_x, h = (l->shape_angle & 1) ? d->size_x : d->size_y;
        uint32_t p = 0;
        while (p < ix->patch_n && !(ix->patches[p].def == l->def && ix->patches[p].plane == plane &&
                                     wfm_dist(&ix->patches[p], x, y) <= WFM_CLUSTER_RADIUS))
            p++;
        if (p == ix->patch_n)
            ix->patches[ix->patch_n++] = (WfmPatchDef){tile, l->def, ix->def_type[l->def], (uint8_t)plane, (uint16_t)x, (uint16_t)y,
                                                        (uint16_t)(x + w - 1), (uint16_t)(y + h - 1), WORLD_NONE16, 0};
        WfmPatchDef* pd = &ix->patches[p];
        if (x < pd->x0) pd->x0 = (uint16_t)x;
        if (y < pd->y0) pd->y0 = (uint16_t)y;
        if (x + w - 1 > pd->x1) pd->x1 = (uint16_t)(x + w - 1);
        if (y + h - 1 > pd->y1) pd->y1 = (uint16_t)(y + h - 1);
        ix->places[ix->place_n++] = (WfmPlace){src, (uint16_t)p, 0};
    }
    qsort(ix->places, ix->place_n, sizeof(WfmPlace), wfm_place_cmp);
    uint8_t flower[sizeof(ix->protectable)] = {0};
    flower[SKILL_PATCH_FLOWER] = 1;
    for (uint32_t i = 0; i < ix->patch_n; i++) {
        WfmPatchDef* p = &ix->patches[i];
        if (p->type == SKILL_PATCH_ALLOTMENT)
            p->guard = wfm_nearest(ix, p->plane, (p->x0 + p->x1) / 2, (p->y0 + p->y1) / 2, WFM_GUARD_RADIUS, SKILL_DIR_ANY, flower);
    }
    for (uint32_t sp = 0; sp < s->npc_spawn_count; sp++) {
        uint32_t npc = s->npc_spawns[sp].npc, tile = s->npc_spawns[sp].tile;
        for (size_t g = 0; g < sizeof(SKILL_GARDENERS) / sizeof(SKILL_GARDENERS[0]); g++) {
            if (SKILL_GARDENERS[g].npc != npc) continue;
            uint16_t p = wfm_nearest(ix, osrs_world_tile_plane(tile), (int)osrs_world_tile_x(tile), (int)osrs_world_tile_y(tile),
                                     WFM_GARDENER_RADIUS, (SkillDir)SKILL_GARDENERS[g].dir, ix->protectable);
            if (p == WORLD_NONE16) continue;
            if (ix->pay_n == (sizeof(SKILL_GARDENERS) / sizeof(SKILL_GARDENERS[0])) * 4) world_abort("wfm: gardener spawns over cap");
            ix->pays[ix->pay_n++] = (WfmPay){sp, p, SKILL_GARDENERS[g].slot, 0};
        }
    }
    qsort(ix->pays, ix->pay_n, sizeof(WfmPay), wfm_pay_cmp);
    return ix;
}

static inline void wfm_index_destroy(WfmIndex* ix) {
    free(ix->def_type), free(ix->obj_crop), free(ix->patches), free(ix->places), free(ix->pays);
    free(ix);
}

/* ---- per world ---- */

static inline WfmWorld* wfm_world_create(const WfmIndex* ix, uint32_t agents) {
    WfmWorld* f = (WfmWorld*)calloc(1, sizeof(WfmWorld));
    if (!f) world_abort("wfm: world allocation failed");
    f->ix = ix;
    uint32_t an = agents ? agents : 1;
    f->patches = (WfmPatch*)calloc((size_t)agents * ix->patch_n + 1, sizeof(WfmPatch));
    f->agents = (WfmAgent*)calloc(an, sizeof(WfmAgent));
    if (!f->patches || !f->agents) world_abort("wfm: world allocation failed");
    return f;
}

static inline void wfm_world_destroy(WfmWorld* f) {
    free(f->patches);
    free(f->agents);
    free(f);
}

static inline uint32_t wfm_clock(uint32_t tick, uint32_t offset, uint32_t minutes) {
    return (tick + offset * WFM_TICKS_PER_MINUTE) / (minutes * WFM_TICKS_PER_MINUTE);
}

static inline uint32_t wfm_boundary_tick(uint32_t k, uint32_t offset, uint32_t minutes) {
    return k * minutes * WFM_TICKS_PER_MINUTE - offset * WFM_TICKS_PER_MINUTE;
}

static inline WfmPatch* wfm_patch(WfmWorld* f, uint32_t agent, uint32_t p) { return &f->patches[(size_t)agent * f->ix->patch_n + p]; }

static inline void wfm_clear(WfmPatch* pt, uint32_t now, uint32_t offset) {
    *pt = (WfmPatch){wfm_clock(now, offset, WFM_WEED_MINUTES), now, 0, WFM_WEEDS, 0, 0, 0, 0, 0, 0};
}

/** A fresh account's patches: fully weeded, a new growth offset (wiki Farming Growth timing, Mod Ash 16 Nov 2022: 0..31). */
static inline void wfm_agent_login(World* w, WfmWorld* f, uint32_t agent) {
    WfmAgent* fa = &f->agents[agent];
    fa->salt = world_rng(w->seed, w->tick, agent, WORLD_RNG_CONTENT + WFM_RNG_OFFSET);
    fa->offset = (uint8_t)world_rng_below(fa->salt, WFM_OFFSET_MINUTES);
    for (uint32_t p = 0; p < f->ix->patch_n; p++) {
        WfmPatch* pt = wfm_patch(f, agent, p);
        wfm_clear(pt, w->tick, fa->offset);
        pt->weeds = WFM_WEEDS_FULL;
    }
}

static inline uint32_t wfm_lives(const SkillCrop* c, uint8_t compost) {
    int composted = c->patch == SKILL_PATCH_HERB || c->patch == SKILL_PATCH_ALLOTMENT || c->patch == SKILL_PATCH_HOPS || c->patch == SKILL_PATCH_CELASTRUS ||
                    c->patch == SKILL_PATCH_CACTUS;
    return WFM_BASE_LIVES + (composted && compost ? SKILL_COMPOSTS[compost - 1].lives : 0);
}

static inline int wfm_disease_free_patch(const WfmPatchDef* pd) {
    if (pd->type != SKILL_PATCH_HERB) return 0;
    /* Troll Stronghold (2826,3694), Weiss (2848,3934), Hosidius (1738,3550). */
    return (pd->x0 >= 2820 && pd->x1 <= 2835 && pd->y0 >= 3688 && pd->y1 <= 3702) ||
           (pd->x0 >= 2840 && pd->x1 <= 2856 && pd->y0 >= 3926 && pd->y1 <= 3942) ||
           (pd->x0 >= 1730 && pd->x1 <= 1746 && pd->y0 >= 3544 && pd->y1 <= 3558);
}

static inline void wfm_grow(WfmPatch* pt, const SkillCrop* c, uint32_t b, uint32_t offset) {
    pt->state = WFM_GROWN, pt->since = b, pt->flags &= (uint8_t)~WFM_F_PROTECTED;
    pt->count = (uint8_t)(c->yield == SKILL_YIELD_LIVES ? wfm_lives(c, pt->compost) : c->produce);
    if (c->yield == SKILL_YIELD_REGROW) pt->cycle = wfm_clock(b, offset, c->regrow_minutes);
}

static inline int wfm_guarded_by(const WfmPatch* fl, uint16_t crop, uint32_t b) {
    if (!fl || fl->state != WFM_GROWN || fl->since > b) return 0;
    for (size_t i = 0; i < sizeof(SKILL_FLOWER_GUARDS) / sizeof(SKILL_FLOWER_GUARDS[0]); i++)
        if (SKILL_FLOWER_GUARDS[i].flower == fl->crop - 1 && (SKILL_FLOWER_GUARDS[i].crop == crop || SKILL_FLOWER_GUARDS[i].crop == SKILL_NONE16)) return 1;
    return 0;
}

/** Disease chance /128 per cycle (wiki Disease (Farming): numerators are the max roll + 1, compost keeps kept_10/10 of the
    max roll, at least 1/128). */
static inline uint32_t wfm_disease_128(uint32_t base, uint8_t compost) {
    if (!compost || !base) return base;
    return (base - 1) * SKILL_COMPOSTS[compost - 1].disease_kept_10 / 10 + 1;
}

/** Stages whose growth cycle never rolls disease: the first, and a fruit tree's last (wiki: 4 of its 6 cycles). */
static inline int wfm_disease_free_stage(const SkillCrop* c, uint32_t stage) {
    return stage == 0 || (c->patch == SKILL_PATCH_FRUIT_TREE && stage + 1 == c->stages);
}

static inline void wfm_advance(const World* w, const WfmWorld* f, uint32_t agent, uint32_t p, const WfmPatch* guard_pt, WfmPatch* pt) {
    uint32_t off = f->agents[agent].offset, now = w->tick;
    if (pt->state == WFM_WEEDS) {
        uint32_t k = wfm_clock(now, off, WFM_WEED_MINUTES);
        if (k > pt->cycle) pt->weeds = (uint8_t)(pt->weeds + (k - pt->cycle) > WFM_WEEDS_FULL ? WFM_WEEDS_FULL : pt->weeds + (k - pt->cycle));
        pt->cycle = k;
        return;
    }
    const SkillCrop* c = &SKILL_CROP[pt->crop - 1];
    if (pt->state == WFM_GROWN) {
        if (c->yield != SKILL_YIELD_REGROW || pt->count >= c->produce) return;
        uint32_t k = wfm_clock(now, off, c->regrow_minutes);
        pt->count = (uint8_t)(pt->count + (k - pt->cycle) > c->produce ? c->produce : pt->count + (k - pt->cycle));
        pt->cycle = k;
        return;
    }
    if (pt->state == WFM_DEAD) return;
    uint32_t chance = wfm_disease_free_patch(&f->ix->patches[p]) ? 0u : wfm_disease_128(c->disease_128, pt->compost);
    uint32_t k = wfm_clock(now, off, c->cycle_minutes);
    uint64_t seed = w->seed ^ f->agents[agent].salt;
    while (pt->state == WFM_GROWING && pt->cycle < k) {
        pt->cycle++;
        uint32_t b = wfm_boundary_tick(pt->cycle, off, c->cycle_minutes);
        int safe = wfm_disease_free_stage(c, pt->stage) || (pt->flags & (WFM_F_PROTECTED | WFM_F_WATERED)) ||
                   wfm_guarded_by(guard_pt, (uint16_t)(pt->crop - 1), b);
        pt->flags &= (uint8_t)~WFM_F_WATERED;
        if (!safe && world_rng_below(world_rng(seed, pt->cycle * c->cycle_minutes, agent, WORLD_RNG_CONTENT + WFM_RNG_DISEASE + p), 128) < chance) {
            pt->state = WFM_DISEASED, pt->since = b;
            break;
        }
        if (++pt->stage == c->stages) wfm_grow(pt, c, b, off);
    }
    if (pt->state != WFM_DISEASED) return;
    uint32_t death = wfm_boundary_tick(wfm_clock(pt->since, off, c->cycle_minutes) + 1, off, c->cycle_minutes);
    if (now >= death) pt->state = WFM_DEAD, pt->since = death;
}

/** Advances patch p of agent to tick now. */
static inline void wfm_resolve(World* w, WfmWorld* f, uint32_t agent, uint32_t p) {
    WfmPatch* pt = wfm_patch(f, agent, p);
    const WfmPatch* gp = NULL;
    if (pt->state == WFM_GROWING || pt->state == WFM_DISEASED) {
        uint16_t g = f->ix->patches[p].guard;
        if (g != WORLD_NONE16) {
            wfm_resolve(w, f, agent, g);
            gp = wfm_patch(f, agent, g);
        }
    }
    wfm_advance(w, f, agent, p, gp, pt);
}

/** Read-only resolved view of patch p at tick now. */
static inline WfmPatch wfm_peek(const World* w, const WfmWorld* f, uint32_t agent, uint32_t p) {
    WfmPatch pt = f->patches[(size_t)agent * f->ix->patch_n + p];
    WfmPatch gp;
    const WfmPatch* gptr = NULL;
    if (pt.state == WFM_GROWING || pt.state == WFM_DISEASED) {
        uint16_t g = f->ix->patches[p].guard;
        if (g != WORLD_NONE16) {
            gp = f->patches[(size_t)agent * f->ix->patch_n + g];
            wfm_advance(w, f, agent, g, NULL, &gp);
            gptr = &gp;
        }
    }
    wfm_advance(w, f, agent, p, gptr, &pt);
    return pt;
}

/** Resolves patch p, and first the allotments its flower guards (a flower about to change must not rewrite their past). */
static inline WfmPatch* wfm_touch(World* w, WfmWorld* f, uint32_t agent, uint32_t p) {
    if (f->ix->patches[p].type == SKILL_PATCH_FLOWER)
        for (uint32_t i = 0; i < f->ix->patch_n; i++)
            if (f->ix->patches[i].guard == p) wfm_resolve(w, f, agent, i);
    wfm_resolve(w, f, agent, p);
    return wfm_patch(f, agent, p);
}

static inline uint32_t wfm_patch_of_src(const WfmIndex* ix, uint32_t src) {
    uint32_t lo = 0, hi = ix->place_n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (ix->places[mid].src < src) lo = mid + 1;
        else hi = mid;
    }
    return lo < ix->place_n && ix->places[lo].src == src ? ix->places[lo].patch : WORLD_NONE32;
}

static inline uint32_t wfm_patch_of(const World* w, const WfmIndex* ix, const WorldTarget* t) {
    uint32_t p = wfm_patch_of_src(ix, world_loc_find(w, t->tile, t->type, t->shape_angle).src);
    if (p == WORLD_NONE32) world_abort("wfm: patch loc placement without a patch");
    return p;
}

static inline const WfmPay* wfm_pay_of(const WfmIndex* ix, uint32_t spawn, uint8_t slot) {
    for (uint32_t i = 0; i < ix->pay_n; i++)
        if (ix->pays[i].spawn == spawn && ix->pays[i].slot == slot) return &ix->pays[i];
    return NULL;
}

static inline int wfm_is_leprechaun(uint32_t npc) {
    for (size_t i = 0; i < sizeof(SKILL_LEPRECHAUNS) / sizeof(SKILL_LEPRECHAUNS[0]); i++)
        if (SKILL_LEPRECHAUNS[i] == npc) return 1;
    return 0;
}

static inline int wfm_tree_like(uint8_t type) {
    return type == SKILL_PATCH_TREE || type == SKILL_PATCH_FRUIT_TREE || type == SKILL_PATCH_BUSH || type == SKILL_PATCH_CALQUAT ||
           type == SKILL_PATCH_CELASTRUS;
}

/** Seq of picking a grown crop of patch type (RuneLite FARMING_HARVEST_*: herb, bush, fruit tree, flower, allotment; the other
    patches by the nearest of those). */
static inline uint16_t wfm_harvest_seq(uint8_t type) {
    switch (type) {
        case SKILL_PATCH_ALLOTMENT:
        case SKILL_PATCH_HOPS: return SKILL_SEQ_HUMAN_DIG;
        case SKILL_PATCH_FLOWER:
        case SKILL_PATCH_MUSHROOM: return SKILL_SEQ_FARMING_PICK_MUSHROOM;
        case SKILL_PATCH_BUSH:
        case SKILL_PATCH_CACTUS: return SKILL_SEQ_PICKING_MID;
        case SKILL_PATCH_FRUIT_TREE:
        case SKILL_PATCH_CALQUAT:
        case SKILL_PATCH_CELASTRUS: return SKILL_SEQ_PICKING_HIGH;
        default: return SKILL_SEQ_PICKING_LOW;
    }
}

/** Seq of a cure (plant cure) or a prune (secateurs: bushes mid height, trees high). */
static inline uint16_t wfm_treat_seq(uint8_t type, int prune) {
    return !prune ? SKILL_SEQ_FARMING_PLANT_CURE : type == SKILL_PATCH_BUSH ? SKILL_SEQ_PRUNING_MID : SKILL_SEQ_PRUNING_HIGH;
}

static inline int wfm_waterable(uint8_t type) { return type == SKILL_PATCH_ALLOTMENT || type == SKILL_PATCH_FLOWER || type == SKILL_PATCH_HOPS; }

static inline int wfm_compost_of(uint16_t obj) {
    for (int i = 0; i < (int)(sizeof(SKILL_COMPOSTS) / sizeof(SKILL_COMPOSTS[0])); i++)
        if (SKILL_COMPOSTS[i].obj == obj) return i;
    return -1;
}

/** Patches store tier 0 for none, then the SKILL_COMPOSTS index + 1. */
static inline int wfm_compost_ok(const WfmPatch* pt, int compost) {
    return compost + 1 > pt->compost &&
           ((pt->state == WFM_WEEDS && !pt->weeds) || (pt->state == WFM_GROWING && !pt->stage));
}

/** The PLANT row whose input obj is planted in a patch of type, -1 when none. */
static inline int wfm_plant_row(uint8_t type, uint16_t obj) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind == SKILL_ROW_PLANT && SKILL_CROP[row->aux].patch == type && SKILL_IO[row->io_first].obj == obj &&
            SKILL_CROP[row->aux].yield != SKILL_YIELD_NONE)
            return r;
    }
    return -1;
}

/* ---- actions (world_skill_other.h scripts; timings Void FarmingPatch*.kt: rake every 3 ticks rolling 180/255,
   harvest and dig every 2 ticks, plant 3 ticks, compost/cure/water 2, prune 4) ---- */

typedef enum { WFM_TREAT_COMPOST, WFM_TREAT_CURE, WFM_TREAT_PRUNE, WFM_TREAT_WATER } WfmTreat;


static inline void wfm_queue(World* w, uint32_t agent, uint16_t script, uint32_t delay, uint32_t p) {
    w_queue(w, agent, WORLD_QUEUE_WEAK, script, delay, (int32_t)p);
}

/** Op 1: the action the agent's own view of the patch offers. */
static inline void wfm_op(World* w, WfmWorld* f, uint32_t agent, const WorldTarget* t) {
    uint32_t p = wfm_patch_of(w, f->ix, t);
    WfmPatch* pt = wfm_touch(w, f, agent, p);
    switch ((WfmState)pt->state) {
        case WFM_WEEDS:
            if (!pt->weeds || !w_has_obj(&w->agents[agent], SKILL_FARM_RAKE)) break;
            w_anim(w, agent, SKILL_SEQ_FARMING_RAKING);
            wfm_queue(w, agent, WSO_S_FARM_RAKE, 2, p);
            return;
        case WFM_DEAD:
            if (!w_has_obj(&w->agents[agent], SKILL_FARM_SPADE)) break;
            w_anim(w, agent, SKILL_SEQ_HUMAN_DIG);
            wfm_queue(w, agent, WSO_S_FARM_DIG, 1, p);
            return;
        case WFM_DISEASED: {
            int prune = wfm_tree_like(f->ix->patches[p].type);
            if (prune ? (!w_has_obj(&w->agents[agent], SKILL_FARM_SECATEURS) && !w_has_obj(&w->agents[agent], SKILL_FARM_MAGIC_SECATEURS))
                      : !w_has_obj(&w->agents[agent], SKILL_FARM_PLANT_CURE)) break;
            w_anim(w, agent, wfm_treat_seq(f->ix->patches[p].type, prune));
            w_delay(w, agent, prune ? 3 : 1, WSO_S_FARM_TREAT, t, (prune ? WFM_TREAT_PRUNE : WFM_TREAT_CURE) << 8);
            return;
        }
        case WFM_GROWN: {
            const SkillCrop* c = &SKILL_CROP[pt->crop - 1];
            if (c->check_xp_tenths && !(pt->flags & WFM_F_CHECKED)) {
                pt->flags |= WFM_F_CHECKED;
                w_stat_advance(w, agent, OSRS_SKILL_FARMING, c->check_xp_tenths);
                return;
            }
            if (c->yield == SKILL_YIELD_CHECK || (c->yield == SKILL_YIELD_REGROW && !pt->count)) break;
            if ((c->patch == SKILL_PATCH_ALLOTMENT || c->patch == SKILL_PATCH_HOPS) && !w_has_obj(&w->agents[agent], SKILL_FARM_SPADE)) break;
            w_anim(w, agent, wfm_harvest_seq(f->ix->patches[p].type));
            wfm_queue(w, agent, WSO_S_FARM_HARVEST, 1, p);
            return;
        }
        case WFM_GROWING: break;
    }
    w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
}

/** Item used on a patch: seed or sapling, compost (clear patch or just planted), plant cure,
    secateurs (a prune leaves diseased leaves 1 time in 4, wiki Disease (Farming), Mod Lenny 4 Jun 2021), watering can, rake or spade. */
static inline void wfm_use(World* w, WfmWorld* f, uint32_t agent, const WorldTarget* t) {
    uint32_t p = wfm_patch_of(w, f->ix, t);
    uint8_t type = f->ix->patches[p].type;
    WfmPatch* pt = wfm_touch(w, f, agent, p);
    uint16_t obj = t->use_obj;
    int compost = wfm_compost_of(obj), r = wfm_plant_row(type, obj);
    int empty = pt->state == WFM_WEEDS && !pt->weeds;
    if (r >= 0) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (!empty || w->agents[agent].p.current[OSRS_SKILL_FARMING] < row->level || !wsk_tools_held(w, agent, row) ||
            w_inv_count(w, agent, obj) < SKILL_IO[row->io_first].qty_min)
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        else {
            w_anim(w, agent, wfm_tree_like(type) && type != SKILL_PATCH_BUSH ? SKILL_SEQ_HUMAN_DIG : SKILL_SEQ_FARMING_SEED_DIBBING);
            w_delay(w, agent, 2, WSO_S_FARM_PLANT, t, r);
        }
        return;
    }
    if (compost >= 0) {
        if (!wfm_compost_ok(pt, compost)) {
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
            return;
        }
        w_anim(w, agent, SKILL_SEQ_FARMING_POUR_WATER);
        w_delay(w, agent, 1, WSO_S_FARM_TREAT, t, WFM_TREAT_COMPOST << 8 | compost);
        return;
    }
    if (obj == SKILL_FARM_PLANT_CURE || obj == SKILL_FARM_SECATEURS || obj == SKILL_FARM_MAGIC_SECATEURS) {
        int prune = obj != SKILL_FARM_PLANT_CURE;
        if (pt->state != WFM_DISEASED || prune != wfm_tree_like(type)) {
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
            return;
        }
        w_anim(w, agent, wfm_treat_seq(type, prune));
        w_delay(w, agent, prune ? 3 : 1, WSO_S_FARM_TREAT, t, (prune ? WFM_TREAT_PRUNE : WFM_TREAT_CURE) << 8);
        return;
    }
    if (obj >= SKILL_FARM_WATERING_CAN_1 && obj <= SKILL_FARM_WATERING_CAN_8) {
        if (!wfm_waterable(type) || pt->state != WFM_GROWING || (pt->flags & WFM_F_WATERED)) {
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
            return;
        }
        w_anim(w, agent, SKILL_SEQ_FARMING_WATERING);
        w_delay(w, agent, 1, WSO_S_FARM_TREAT, t, WFM_TREAT_WATER << 8);
        return;
    }
    if (obj == SKILL_FARM_RAKE && pt->state == WFM_WEEDS && pt->weeds) {
        w_anim(w, agent, SKILL_SEQ_FARMING_RAKING);
        wfm_queue(w, agent, WSO_S_FARM_RAKE, 2, p);
        return;
    }
    if (obj == SKILL_FARM_SPADE && !empty && pt->state != WFM_WEEDS) {
        if (pt->state == WFM_GROWN && (type == SKILL_PATCH_ALLOTMENT || type == SKILL_PATCH_HERB || type == SKILL_PATCH_FLOWER || type == SKILL_PATCH_HOPS)) {
            w_anim(w, agent, wfm_harvest_seq(type));
            wfm_queue(w, agent, WSO_S_FARM_HARVEST, 1, p);
            return;
        }
        w_anim(w, agent, SKILL_SEQ_HUMAN_DIG);
        wfm_queue(w, agent, WSO_S_FARM_DIG, 1, p);
        return;
    }
    w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
}

static inline void wfm_plant(World* w, WfmWorld* f, uint32_t agent, const WorldTarget* t, int32_t r) {
    uint32_t p = wfm_patch_of(w, f->ix, t);
    WfmPatch* pt = wfm_touch(w, f, agent, p);
    const SkillRow* row = &SKILL_ROWS[r];
    uint16_t obj = SKILL_IO[row->io_first].obj;
    if (pt->state != WFM_WEEDS || pt->weeds || w_inv_count(w, agent, obj) < SKILL_IO[row->io_first].qty_min) return;
    w_inv_del(w, agent, obj, SKILL_IO[row->io_first].qty_min);
    const SkillCrop* c = &SKILL_CROP[row->aux];
    if (wfm_tree_like(c->patch) && c->patch != SKILL_PATCH_BUSH) w_give(w, agent, 5350u, 1);
    uint8_t compost = pt->compost;
    *pt = (WfmPatch){wfm_clock(w->tick, f->agents[agent].offset, c->cycle_minutes), w->tick, (uint8_t)(row->aux + 1), WFM_GROWING, 0, 0, compost, 0, 0, 0};
    w_stat_advance(w, agent, OSRS_SKILL_FARMING, row->xp_tenths);
}

/** A cured crop grows again from the current healthy cycle: the cycles it spent diseased are not grown. */
static inline void wfm_heal(WfmPatch* pt, uint32_t now, uint32_t offset) {
    pt->state = WFM_GROWING, pt->since = now, pt->cycle = wfm_clock(now, offset, SKILL_CROP[pt->crop - 1].cycle_minutes);
}

/** Once the action's delay ends: arg = WfmTreat << 8 | SKILL_COMPOSTS index. */
static inline void wfm_treat(World* w, WfmWorld* f, uint32_t agent, const WorldTarget* t, int32_t arg) {
    WfmPatch* pt = wfm_touch(w, f, agent, wfm_patch_of(w, f->ix, t));
    switch ((WfmTreat)(arg >> 8)) {
        case WFM_TREAT_COMPOST: {
            int compost = arg & 0xFF;
            const SkillCompost* c = &SKILL_COMPOSTS[compost];
            if (!wfm_compost_ok(pt, compost) || !w_inv_del(w, agent, c->obj, 1)) return;
            pt->compost = (uint8_t)(compost + 1);
            w_give(w, agent, SKILL_FARM_BUCKET, 1);
            w_stat_advance(w, agent, OSRS_SKILL_FARMING, c->xp_tenths);
            return;
        }
        case WFM_TREAT_WATER: {
            OsrsObjInventory* inv = &w->agents[agent].inv;
            uint16_t can = t->use_obj;
            if (pt->state != WFM_GROWING || inv->obj[t->use_slot] != can) return;
            w_inv_consume(inv, t->use_slot, can == SKILL_FARM_WATERING_CAN_1 ? SKILL_FARM_WATERING_CAN_0 : can - 1);
            pt->flags |= WFM_F_WATERED;
            return;
        }
        case WFM_TREAT_CURE:
            if (pt->state != WFM_DISEASED || !w_inv_del(w, agent, SKILL_FARM_PLANT_CURE, 1)) return;
            w_give(w, agent, SKILL_FARM_VIAL, 1);
            wfm_heal(pt, w->tick, f->agents[agent].offset);
            return;
        case WFM_TREAT_PRUNE:
            if (pt->state != WFM_DISEASED ||
                (!w_has_obj(&w->agents[agent], SKILL_FARM_SECATEURS) && !w_has_obj(&w->agents[agent], SKILL_FARM_MAGIC_SECATEURS)) ||
                w_random(w, agent, WFM_RNG_PRUNE, 100) % 4 == 0) return;
            wfm_heal(pt, w->tick, f->agents[agent].offset);
            return;
    }
}

/** One rake attempt: on success one weed is gone, the weeds land in the inventory (or at the feet), 4 xp (wiki Weeds). */
static inline void wfm_rake(World* w, WfmWorld* f, uint32_t agent, uint32_t p) {
    WfmPatch* pt = wfm_touch(w, f, agent, p);
    if (pt->state != WFM_WEEDS || !pt->weeds || !w_has_obj(&w->agents[agent], SKILL_FARM_RAKE)) return;
    int L = wsk_roll_level(&w->agents[agent].p, OSRS_SKILL_FARMING, 0);
    if ((int)w_random(w, agent, WFM_RNG_RAKE, 256) < wsk_threshold(WFM_RAKE_LOW, WFM_RAKE_HIGH, L)) {
        if (--pt->weeds == 0) pt->cycle = wfm_clock(w->tick, f->agents[agent].offset, WFM_WEED_MINUTES);
        w_give(w, agent, SKILL_FARM_WEEDS, 1);
        w_stat_advance(w, agent, OSRS_SKILL_FARMING, WFM_RAKE_XP_TENTHS);
    }
    if (!pt->weeds) return;
    w_anim(w, agent, SKILL_SEQ_FARMING_RAKING);
    wfm_queue(w, agent, WSO_S_FARM_RAKE, 2, p);
}

/** Dig the patch clear (dead crop, a crop to remove, a checked tree): no xp (wiki Farming Disease). */
static inline void wfm_dig(World* w, WfmWorld* f, uint32_t agent, uint32_t p) {
    WfmPatch* pt = wfm_touch(w, f, agent, p);
    if (pt->state == WFM_WEEDS || !w_has_obj(&w->agents[agent], SKILL_FARM_SPADE)) return;
    wfm_clear(pt, w->tick, f->agents[agent].offset);
}

/** One harvest: LIVES one crop and a chance-to-save roll (wiki Variable crop yield; magic secateurs x1.1), FIXED / LEVEL
    the whole yield at once, REGROW one produce (kept on a chance-to-save roll when the row has one). Allotments and hops
    need a spade. */
static inline void wfm_harvest(World* w, WfmWorld* f, uint32_t agent, uint32_t p) {
    WfmPatch* pt = wfm_touch(w, f, agent, p);
    if (pt->state != WFM_GROWN) return;
    const SkillCrop* c = &SKILL_CROP[pt->crop - 1];
    WorldAgent* a = &w->agents[agent];
    if ((c->patch == SKILL_PATCH_ALLOTMENT || c->patch == SKILL_PATCH_HOPS) && !w_has_obj(&w->agents[agent], SKILL_FARM_SPADE)) return;
    if (!osrs_obj_inv_free_slots(&a->inv) && !(osrs_obj_has(c->crop_obj, OSRS_OBJ_STACKABLE) && w_inv_count(w, agent, c->crop_obj))) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    int L = wsk_roll_level(&a->p, OSRS_SKILL_FARMING, 0);
    uint32_t n;
    switch ((SkillYield)c->yield) {
        case SKILL_YIELD_LIVES: {
            int lo = c->cts_low, hi = c->cts_high;
            if (w_has_obj(&w->agents[agent], SKILL_FARM_MAGIC_SECATEURS)) lo = lo * 11 / 10, hi = hi * 11 / 10;
            uint16_t cape = a->worn.obj[OSRS_WEARPOS_BACK];
            if (c->patch == SKILL_PATCH_HERB && (cape == 9810 || cape == 9811 || cape == 13280)) lo = lo * 21 / 20, hi = hi * 21 / 20;
            w_give(w, agent, c->crop_obj, 1);
            w_stat_advance(w, agent, OSRS_SKILL_FARMING, c->harvest_xp_tenths);
            if ((int)w_random(w, agent, WFM_RNG_SAVE, 256) >= wsk_threshold(lo, hi, L) && --pt->count == 0) {
                wfm_clear(pt, w->tick, f->agents[agent].offset);
                return;
            }
            w_anim(w, agent, wfm_harvest_seq(c->patch));
            wfm_queue(w, agent, WSO_S_FARM_HARVEST, 1, p);
            return;
        }
        case SKILL_YIELD_REGROW:
            if (!pt->count) return;
            w_give(w, agent, c->crop_obj, 1);
            w_stat_advance(w, agent, OSRS_SKILL_FARMING, c->harvest_xp_tenths);
            if (!c->cts_high || (int)w_random(w, agent, WFM_RNG_SAVE, 256) >= wsk_threshold(c->cts_low, c->cts_high, L)) {
                if (pt->count == c->produce) pt->cycle = wfm_clock(w->tick, f->agents[agent].offset, c->regrow_minutes);
                pt->count--;
            }
            if (!pt->count) return;
            w_anim(w, agent, wfm_harvest_seq(c->patch));
            wfm_queue(w, agent, WSO_S_FARM_HARVEST, 1, p);
            return;
        case SKILL_YIELD_FIXED: n = c->produce; break;
        case SKILL_YIELD_LEVEL: n = c->produce + w_random(w, agent, WFM_RNG_YIELD, (uint32_t)a->p.current[OSRS_SKILL_FARMING]) / (uint32_t)c->cts_high; break;
        default: return;
    }
    w_give(w, agent, c->crop_obj, n);
    w_stat_advance(w, agent, OSRS_SKILL_FARMING, c->harvest_xp_tenths);
    wfm_clear(pt, w->tick, f->agents[agent].offset);
}

/** Gardener "Pay": the fee (noted counts, wiki Farming) protects the growing crop until it is grown. */
static inline void wfm_pay(World* w, WfmWorld* f, uint32_t agent, const WorldTarget* t) {
    const WfmPay* pay = wfm_pay_of(f->ix, t->handle, t->op);
    WfmPatch* pt = wfm_touch(w, f, agent, pay->patch);
    const SkillCrop* c = pt->crop ? &SKILL_CROP[pt->crop - 1] : NULL;
    if (!c || pt->state != WFM_GROWING || (pt->flags & WFM_F_PROTECTED) || c->pay_obj == SKILL_NONE16) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    uint16_t note = osrs_obj_cert_link(c->pay_obj);
    uint32_t have = w_inv_count(w, agent, c->pay_obj), noted = note != OSRS_OBJ_NONE ? w_inv_count(w, agent, note) : 0;
    if (have + noted < c->pay_qty) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    uint32_t from_items = have < c->pay_qty ? have : c->pay_qty;
    w_inv_del(w, agent, c->pay_obj, from_items);
    if (c->pay_qty > from_items) w_inv_del(w, agent, note, c->pay_qty - from_items);
    pt->flags |= WFM_F_PROTECTED;
}

/** Produce used on a tool leprechaun comes back as notes (wiki Tool Leprechaun Noting items). */
static inline void wfm_note(World* w, uint32_t agent, const WorldTarget* t) {
    uint16_t obj = t->use_obj, note = osrs_obj_cert_link(obj);
    uint32_t n = w_inv_count(w, agent, obj);
    uint32_t held = w_inv_count(w, agent, note);
    if (!n || n > OSRS_OBJ_STACK_LIMIT - held) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    w_inv_del(w, agent, obj, n);
    if (!w_inv_add(w, agent, note, n)) world_abort("wfm: notes did not fit after the produce left");
}

#endif
