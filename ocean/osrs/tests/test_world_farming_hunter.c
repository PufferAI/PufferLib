/* Farming and Hunter on the real world.bin (OSRS_WORLD_BIN).
   Sources: wiki Farming Growth timing (growth ticks every cycle_minutes of the GMT clock, an offset of 0..31 minutes per
   account, a seed planted mid-cycle grows at the next tick), wiki Disease (Farming) (the chance table 27/14/6/3, 18/9/4/2,
   13/7/3/2, 9/5/2/1 over 128 by compost tier, herbs roll 3 of 4 cycles, fruit trees 4 of 6, maple 7 of 8, magic 11 of 12; a
   diseased crop dies at the next tick of the next slower growth clock; protected crops never), news Game Integrity 12 Jul
   2018 (cactus: 75% to use a life at 55, 30% at 99, at least 3 spines), wiki Variable crop yield (3 lives, +1/+2/+3 with compost, chance to save 1 + floor(low*(99-F)/98 +
   high*(F-1)/98 + 0.5) over 256), Void produce.items.toml (ranarr 39/80), wiki Weeds (4 xp each, three per patch), wiki
   Ranarr weed (plant) (32, 26.5 plant xp, 30.5 per herb, 4 x 20 min), wiki Apple tree (6 fruit, 1199.5 check xp, one
   more every 40 minutes), wiki Tool Leprechaun (noting), wiki Potato plant (gardener fee 2 buckets of compost); Void
   FarmingPatchTreat.kt (rake every 3 ticks, 180/255), FarmingPatchPick.kt (one harvest every 2 ticks); wiki Bird snare
   (crimson swift 1, 34 xp, 100/420, 2 traps below 40), Void BirdSnare.kt / Traps.kt (lay 3 ticks, step away, collapse
   after 100 ticks), wiki Baby impling (17, 18 xp), wiki Box trap (27). */
#include <math.h>

#include "ocean/osrs/tests/world_skill_fixture.h"

static int failures;
#define CHECK(c) ((c) ? (void)0 : (void)(fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), failures++))

static const OsrsWorldStatic* S;
static WskIndex* IX;
static WsoIndex* OX;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

static World* mk(uint64_t seed, uint32_t agents) {
    World* w = world_create(S, seed, agents);
    wsk_world_attach(w, IX);
    wso_world_attach(w, OX);
    return w;
}

static void drop(World* w) {
    wso_world_detach(w);
    wsk_world_detach(w);
    world_destroy(w);
}

static void step(World* w) {
    world_step(w, SC, IN);
    wsk_world_tick(w);
    memset(IN, 0, sizeof(IN));
}

static WfmWorld* farm(World* w) { return w->skill->other->farm; }
static WhtWorld* hunt(World* w) { return w->skill->other->hunt; }
static void give(World* w, uint32_t a, const char* name, uint32_t n) { CHECK(w_inv_add(w, a, fx_obj(name), n)); }
static void lvl(World* w, uint32_t a, OsrsSkill s, int l) { world_skill_set_level(&w->agents[a].p, s, l); }
static uint32_t held(const World* w, uint32_t a, const char* name) { return w_inv_count(w, a, fx_obj(name)); }
static uint32_t xp(const World* w, uint32_t a, OsrsSkill s) { return w->agents[a].p.xp_tenths[s]; }

static uint32_t near_patch(uint8_t type, uint32_t x, uint32_t y) {
    const WfmIndex* fx = OX->farm;
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t p = 0; p < fx->patch_n; p++) {
        int d = wfm_dist(&fx->patches[p], (int)x, (int)y);
        if (fx->patches[p].type == type && fx->patches[p].plane == 0 && d < best_d) best = p, best_d = d;
    }
    if (best == WORLD_NONE32) abort();
    return best;
}

static WorldLoc patch_loc(World* w, uint32_t p) {
    for (uint32_t i = 0; i < OX->farm->place_n; i++)
        if (OX->farm->places[i].patch == p && fx_stand_by_loc(w, 0, fx_static_loc(S, OX->farm->places[i].src), 0))
            return fx_static_loc(S, OX->farm->places[i].src);
    abort();
}

static int crop_of(const char* seed) {
    uint16_t obj = fx_obj(seed);
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_PLANT && SKILL_IO[SKILL_ROWS[r].io_first].obj == obj) return SKILL_ROWS[r].aux;
    abort();
}

static int crop_at(uint8_t patch, int level) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_PLANT && SKILL_CROP[SKILL_ROWS[r].aux].patch == patch && SKILL_ROWS[r].level == level) return SKILL_ROWS[r].aux;
    abort();
}

static void use_on_loc(World* w, WorldLoc l, const char* obj) {
    IN[0] = fx_click_loc(l, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj(obj));
}

/* ---- farming ---- */

static void test_index(void) {
    const WfmIndex* fx = OX->farm;
    uint32_t per[16] = {0};
    for (uint32_t p = 0; p < fx->patch_n; p++) per[fx->patches[p].type]++;
    printf("farming: %u patches (", fx->patch_n);
    for (size_t t = 0; t < sizeof(SKILL_PATCH_NAMES) / sizeof(SKILL_PATCH_NAMES[0]); t++) printf("%s%s %u", t ? ", " : "", SKILL_PATCH_NAMES[t], per[t]);
    printf("), %u gardener ops bound\n", fx->pay_n);
    CHECK(per[SKILL_PATCH_HERB] >= 8 && per[SKILL_PATCH_ALLOTMENT] >= 12 && per[SKILL_PATCH_FLOWER] >= 6 && per[SKILL_PATCH_HOPS] >= 4);
    CHECK(per[SKILL_PATCH_TREE] >= 5 && per[SKILL_PATCH_FRUIT_TREE] >= 5 && per[SKILL_PATCH_BUSH] >= 4);
    uint32_t falador = near_patch(SKILL_PATCH_ALLOTMENT, 3055, 3307);
    CHECK(fx->patches[falador].guard != WORLD_NONE16 && fx->patches[fx->patches[falador].guard].type == SKILL_PATCH_FLOWER);
    CHECK(OX->disabled[SKILL_ROW_PLANT] == 0);
    CHECK(OX->disabled[SKILL_ROW_TRAP] == 0);
}

/** Rake, plant and grow a ranarr at Falador with offset 7: every stage lands on a 20-minute boundary minus 7 minutes. */
static void test_herb_run(void) {
    World* w = mk(11, 1);
    WfmWorld* f = farm(w);
    uint32_t p = near_patch(SKILL_PATCH_HERB, 3058, 3311);
    WorldLoc l = patch_loc(w, p);
    lvl(w, 0, OSRS_SKILL_FARMING, 99);
    give(w, 0, "rake", 1);
    give(w, 0, "dibber", 1);
    give(w, 0, "ranarr_seed", 1);
    f->agents[0].offset = 7;
    uint32_t xp_start = xp(w, 0, OSRS_SKILL_FARMING);
    IN[0] = fx_click_loc(l, 1);
    step(w);
    uint32_t t0 = w->tick, last = t0, rakes = 0;
    for (int k = 0; k < 40 && wfm_patch(f, 0, p)->weeds; k++) {
        uint32_t before = xp(w, 0, OSRS_SKILL_FARMING);
        step(w);
        if (xp(w, 0, OSRS_SKILL_FARMING) == before) continue;
        CHECK(xp(w, 0, OSRS_SKILL_FARMING) - before == 40 && w->tick == last + 3);
        last = w->tick, rakes++;
    }
    CHECK(rakes == 3 && held(w, 0, "weeds") == 3);
    use_on_loc(w, l, "ranarr_seed");
    step(w);
    for (int k = 0; k < 6 && !wfm_patch(f, 0, p)->crop; k++) step(w);
    WfmPatch* pt = wfm_patch(f, 0, p);
    CHECK(pt->crop == crop_of("ranarr_seed") + 1 && pt->state == WFM_GROWING && !held(w, 0, "ranarr_seed"));
    CHECK(xp(w, 0, OSRS_SKILL_FARMING) - xp_start == 120 + 265);
    pt->flags |= WFM_F_PROTECTED;
    uint32_t planted = w->tick, off = 7, next = (planted + off * 100) / 2000 + 1, stage = 0, exact = 1;
    while (pt->state != WFM_GROWN && w->tick < planted + 9000) {
        step(w);
        wfm_resolve(w, f, 0, p);
        if (pt->stage == stage) continue;
        exact &= w->tick == next * 2000 - off * 100;
        stage = pt->stage, next++;
    }
    CHECK(exact && pt->state == WFM_GROWN && pt->count == 3);
    CHECK(w->tick - planted <= 80 * 100 && w->tick - planted > 60 * 100);
    printf("herb: rake 3 weeds every 3 ticks; ranarr planted at %u grew at the offset-7 boundaries, grown after %.1f min\n", planted,
           (w->tick - planted) / 100.0);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_FARMING);
    IN[0] = fx_click_loc(l, 1);
    step(w);
    for (int k = 0; k < 200 && pt->state == WFM_GROWN; k++) step(w);
    uint32_t herbs = held(w, 0, "unidentified_ranarr");
    CHECK(herbs >= 3 && xp(w, 0, OSRS_SKILL_FARMING) - xp0 == herbs * 305 && pt->state == WFM_WEEDS && !pt->weeds);
    printf("herb: harvested %u grimy ranarr (3 lives, no compost)\n", herbs);
    drop(w);
}

/** The disease chance per compost tier and the cycles that roll, against the wiki Disease (Farming) table. */
static void test_disease_table(void) {
    struct {
        int crop;
        uint32_t want[4], cycles;
    } t[] = {{crop_of("guam_seed"), {27, 14, 6, 3}, 3},
             {crop_at(SKILL_PATCH_FRUIT_TREE, 27), {18, 9, 4, 2}, 4},
             {crop_at(SKILL_PATCH_TREE, 45), {13, 7, 3, 2}, 7},
             {crop_at(SKILL_PATCH_TREE, 75), {9, 5, 2, 1}, 11}};
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        const SkillCrop* c = &SKILL_CROP[t[i].crop];
        uint32_t cycles = 0;
        for (uint32_t s = 0; s < c->stages; s++) cycles += !wfm_disease_free_stage(c, s);
        for (uint8_t k = 0; k < 4; k++) CHECK(wfm_disease_128(c->disease_128, k) == t[i].want[k]);
        CHECK(cycles == t[i].cycles);
        printf("disease table: crop %d %u/%u/%u/%u over 128, %u of %u cycles roll\n", t[i].crop, wfm_disease_128(c->disease_128, 0),
               wfm_disease_128(c->disease_128, 1), wfm_disease_128(c->disease_128, 2), wfm_disease_128(c->disease_128, 3), cycles, c->stages);
    }
}

/** Pure lazy resolution over many boundaries: disease rates with and without compost, death on the slower clock, protection,
    flower guards. */
static void test_disease(void) {
    World* w = mk(3, 1);
    WfmWorld* f = farm(w);
    uint32_t herb = near_patch(SKILL_PATCH_HERB, 3058, 3311), allot = near_patch(SKILL_PATCH_ALLOTMENT, 3055, 3307);
    uint32_t saved = w->tick, off = f->agents[0].offset;
    const int N = 100000;
    struct {
        uint8_t compost;
        double want;
    } cases[] = {{0, 27.0 / 128}, {1, 14.0 / 128}, {2, 6.0 / 128}, {3, 3.0 / 128}};
    for (int c = 0; c < 4; c++) {
        int diseased = 0;
        for (int i = 0; i < N; i++) {
            WfmPatch* pt = wfm_patch(f, 0, herb);
            *pt = (WfmPatch){.cycle = (uint32_t)(100 + i), .crop = (uint8_t)(crop_of("guam_seed") + 1), .state = WFM_GROWING, .stage = 1, .compost = cases[c].compost};
            w->tick = wfm_boundary_tick((uint32_t)(101 + i), off, 20);
            wfm_resolve(w, f, 0, herb);
            diseased += pt->state == WFM_DISEASED;
            if (pt->state == WFM_DISEASED) {
                uint32_t death = ((pt->since + off * 100) / 2000 + 1) * 2000 - off * 100;
                w->tick = death - 1;
                wfm_resolve(w, f, 0, herb);
                CHECK(pt->state == WFM_DISEASED);
                w->tick = death;
                wfm_resolve(w, f, 0, herb);
                CHECK(pt->state == WFM_DEAD && pt->since == death);
            }
        }
        printf("disease: guam compost tier %u: %.4f per cycle (wiki %.4f)\n", cases[c].compost, (double)diseased / N, cases[c].want);
        CHECK(fabs((double)diseased / N - cases[c].want) < 0.4 / 128);
    }
    int stage0 = 0, prot = 0, guarded = 0;
    WfmPatch* fl = wfm_patch(f, 0, OX->farm->patches[allot].guard);
    for (int i = 0; i < 2000; i++) {
        WfmPatch* pt = wfm_patch(f, 0, herb);
        *pt = (WfmPatch){.cycle = (uint32_t)(100 + i), .crop = (uint8_t)(crop_of("guam_seed") + 1), .state = WFM_GROWING, .stage = 0};
        w->tick = wfm_boundary_tick((uint32_t)(101 + i), off, 20);
        wfm_resolve(w, f, 0, herb);
        stage0 += pt->state == WFM_DISEASED;
        *pt = (WfmPatch){.cycle = (uint32_t)(100 + i), .crop = (uint8_t)(crop_of("guam_seed") + 1), .state = WFM_GROWING, .stage = 1, .flags = WFM_F_PROTECTED};
        wfm_resolve(w, f, 0, herb);
        prot += pt->state == WFM_DISEASED;
        WfmPatch* ap = wfm_patch(f, 0, allot);
        *fl = (WfmPatch){.crop = (uint8_t)(crop_of("marigold_seed") + 1), .state = WFM_GROWN, .since = 0, .count = 1};
        *ap = (WfmPatch){.cycle = (uint32_t)(200 + i), .crop = (uint8_t)(crop_of("potato_seed") + 1), .state = WFM_GROWING, .stage = 1};
        w->tick = wfm_boundary_tick((uint32_t)(201 + i), off, 10);
        wfm_resolve(w, f, 0, allot);
        guarded += ap->state == WFM_DISEASED;
    }
    CHECK(!stage0 && !prot && !guarded);
    w->tick = saved;
    drop(w);
}

/** Harvest lives at Farming 99 with ultracompost and magic secateurs: mean yield = 6 / (1 - p), p from ranarr 39/80 x1.1. */
static void test_yield(void) {
    World* w = mk(17, 1);
    WfmWorld* f = farm(w);
    uint32_t p = near_patch(SKILL_PATCH_HERB, 3058, 3311);
    WorldLoc l = patch_loc(w, p);
    lvl(w, 0, OSRS_SKILL_FARMING, 99);
    give(w, 0, "fairy_enchanted_secateurs", 1);
    double sum = 0;
    const int N = 300;
    for (int i = 0; i < N; i++) {
        WfmPatch* pt = wfm_patch(f, 0, p);
        *pt = (WfmPatch){.crop = (uint8_t)(crop_of("ranarr_seed") + 1), .state = WFM_GROWN, .compost = 3, .count = 6};
        IN[0] = fx_click_loc(l, 1);
        step(w);
        for (int k = 0; k < 400 && pt->state == WFM_GROWN; k++) step(w);
        sum += held(w, 0, "unidentified_ranarr");
        w_inv_del(w, 0, fx_obj("unidentified_ranarr"), 28);
    }
    double ps = wsk_threshold(39 * 11 / 10, 80 * 11 / 10, 99) / 256.0, want = 6.0 / (1.0 - ps);
    printf("yield: ranarr at 99 + ultracompost + magic secateurs: %.2f herbs per patch (6/(1-p) = %.2f; wiki ~9.5 with the cape too)\n", sum / N, want);
    CHECK(fabs(sum / N - want) < 0.45);
    drop(w);
}

/** Cactus spines kept on the news chance-to-save (mean 3 / (1 - p)); belladonna 6 + floor(rand(0..L-1)/8), 6..18 at 99. */
static void test_cactus_belladonna(void) {
    World* w = mk(23, 1);
    WfmWorld* f = farm(w);
    uint32_t cp = near_patch(SKILL_PATCH_CACTUS, 3315, 3202), bp = near_patch(SKILL_PATCH_BELLADONNA, 3086, 3354);
    int cactus = crop_at(SKILL_PATCH_CACTUS, 55), bella = crop_at(SKILL_PATCH_BELLADONNA, 63);
    uint16_t spine = SKILL_CROP[cactus].crop_obj, shade = SKILL_CROP[bella].crop_obj;
    const int N = 2000;
    int levels[2] = {55, 99};
    WorldLoc cl = patch_loc(w, cp);
    for (int li = 0; li < 2; li++) {
        double sum = 0;
        for (int i = 0; i < N; i++) {
            lvl(w, 0, OSRS_SKILL_FARMING, levels[li]);
            WfmPatch* pt = wfm_patch(f, 0, cp);
            *pt = (WfmPatch){.cycle = wfm_clock(w->tick, f->agents[0].offset, 80), .crop = (uint8_t)(cactus + 1), .state = WFM_GROWN,
                             .count = 3, .flags = WFM_F_CHECKED};
            IN[0] = fx_click_loc(cl, 1);
            for (int k = 0; k < 400 && pt->count; k++) {
                step(w);
                sum += w_inv_count(w, 0, spine);
                w_inv_del(w, 0, spine, w_inv_count(w, 0, spine));
            }
        }
        double want = 3.0 / (1.0 - wsk_threshold(SKILL_CROP[cactus].cts_low, SKILL_CROP[cactus].cts_high, levels[li]) / 256.0);
        printf("cactus: level %d %.2f spines per cactus (3/(1-p) = %.2f; news: use a life 75%% at 55, 30%% at 99)\n", levels[li], sum / N, want);
        CHECK(fabs(sum / N - want) < 0.25);
    }
    CHECK(wsk_threshold(SKILL_CROP[cactus].cts_low, SKILL_CROP[cactus].cts_high, 55) == 64 &&
          wsk_threshold(SKILL_CROP[cactus].cts_low, SKILL_CROP[cactus].cts_high, 99) == 179);
    uint32_t lo = 99, hi = 0;
    double sum = 0;
    WorldLoc bl = patch_loc(w, bp);
    for (int i = 0; i < N; i++) {
        WfmPatch* pt = wfm_patch(f, 0, bp);
        *pt = (WfmPatch){.crop = (uint8_t)(bella + 1), .state = WFM_GROWN, .count = 1};
        IN[0] = fx_click_loc(bl, 1);
        for (int k = 0; k < 20 && pt->state == WFM_GROWN; k++) step(w);
        uint32_t n = w_inv_count(w, 0, shade);
        w_inv_del(w, 0, shade, n);
        sum += n, lo = n < lo ? n : lo, hi = n > hi ? n : hi;
    }
    printf("belladonna: level 99 %u..%u nightshade, mean %.2f (6 + floor(rand(0..98)/8) = 11.70)\n", lo, hi, sum / N);
    CHECK(lo == 6 && hi == 18 && fabs(sum / N - (6.0 + 564.0 / 99.0)) < 0.2);
    drop(w);
}

static void test_fruit_tree(void) {
    World* w = mk(19, 1);
    WfmWorld* f = farm(w);
    uint32_t p = near_patch(SKILL_PATCH_FRUIT_TREE, 2860, 3433);
    WorldLoc l = patch_loc(w, p);
    lvl(w, 0, OSRS_SKILL_FARMING, 99);
    WfmPatch* pt = wfm_patch(f, 0, p);
    *pt = (WfmPatch){.crop = (uint8_t)(crop_of("plantpot_apple_sapling") + 1), .state = WFM_GROWN, .count = 6};
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_FARMING);
    IN[0] = fx_click_loc(l, 1);
    step(w);
    step(w);
    CHECK(xp(w, 0, OSRS_SKILL_FARMING) - xp0 == 11995 && (pt->flags & WFM_F_CHECKED));
    IN[0] = fx_click_loc(l, 1);
    step(w);
    for (int k = 0; k < 40 && pt->count; k++) step(w);
    CHECK(!pt->count && held(w, 0, "cooking_apple") == 6);
    uint32_t emptied = w->tick, off = f->agents[0].offset;
    uint32_t next = wfm_boundary_tick(wfm_clock(emptied, off, 40) + 1, off, 40);
    while (w->tick < next - 1) step(w);
    wfm_resolve(w, f, 0, p);
    CHECK(pt->count == 0);
    step(w);
    wfm_resolve(w, f, 0, p);
    CHECK(pt->count == 1 && pt->state == WFM_GROWN);
    printf("fruit tree: check-health 1199.5 xp, 6 apples, one back at the next 40-minute boundary (tick %u)\n", next);
    drop(w);
}

/** Falador allotment: gardener fee (2 compost, noted accepted) protects; potatoes harvested with a spade; leprechaun notes. */
static void test_gardener_leprechaun(void) {
    World* w = mk(29, 1);
    WfmWorld* f = farm(w);
    const WfmPay* pay = NULL;
    for (uint32_t i = 0; i < OX->farm->pay_n && !pay; i++)
        if (world_npc_spawn(w, OX->farm->pays[i].spawn)->npc == 2663) pay = &OX->farm->pays[i];
    CHECK(pay != NULL);
    uint32_t p = pay->patch;
    WorldLoc l = patch_loc(w, p);
    lvl(w, 0, OSRS_SKILL_FARMING, 99);
    give(w, 0, "dibber", 1);
    give(w, 0, "spade", 1);
    give(w, 0, "potato_seed", 3);
    give(w, 0, "cert_bucket_compost", 2);
    WfmPatch* pt = wfm_patch(f, 0, p);
    pt->weeds = 0;
    use_on_loc(w, l, "potato_seed");
    step(w);
    for (int k = 0; k < 6 && !pt->crop; k++) step(w);
    CHECK(pt->state == WFM_GROWING);
    world_agent_place(w, 0, osrs_world_tile_x(world_npc_spawn(w, pay->spawn)->tile) + 1, osrs_world_tile_y(world_npc_spawn(w, pay->spawn)->tile), 0);
    CHECK(fx_stand_by_npc(w, 0, pay->spawn));
    IN[0] = fx_click_npc(w, pay->spawn, pay->slot);
    for (int k = 0; k < 10 && !(pt->flags & WFM_F_PROTECTED); k++) step(w);
    CHECK((pt->flags & WFM_F_PROTECTED) && !held(w, 0, "cert_bucket_compost"));
    uint32_t start = w->tick;
    while (pt->state == WFM_GROWING && w->tick < start + 6000) {
        step(w);
        wfm_resolve(w, f, 0, p);
    }
    CHECK(pt->state == WFM_GROWN);
    fx_stand_by_loc(w, 0, l, 0);
    IN[0] = fx_click_loc(l, 1);
    step(w);
    for (int k = 0; k < 300 && pt->state == WFM_GROWN; k++) step(w);
    uint32_t potatoes = held(w, 0, "potato");
    CHECK(potatoes >= 3);
    uint32_t lep = WORLD_NONE32;
    int best = 1 << 30;
    for (uint32_t sp = 0; sp < S->npc_spawn_count; sp++) {
        if (!wfm_is_leprechaun(S->npc_spawns[sp].npc) || osrs_world_tile_plane(S->npc_spawns[sp].tile)) continue;
        int d = fx_cheb(S->npc_spawns[sp].tile, (uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y);
        if (d < best) best = d, lep = sp;
    }
    CHECK(lep != WORLD_NONE32 && fx_stand_by_npc(w, 0, lep));
    IN[0] = fx_click_npc(w, lep, WORLD_OP_USE);
    IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj("potato"));
    for (int k = 0; k < 6 && held(w, 0, "potato"); k++) step(w);
    CHECK(!held(w, 0, "potato") && w_inv_count(w, 0, osrs_obj_cert_link(fx_obj("potato"))) == potatoes);
    printf("allotment: Elstan protected potatoes for 2 noted compost, %u potatoes harvested and noted by the leprechaun\n", potatoes);
    drop(w);
}

/* ---- hunter ---- */

static int trap_row(const char* page_npc_obj_name) {
    uint16_t loot = fx_obj(page_npc_obj_name);
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_TRAP) continue;
        const SkillHunt* h = &SKILL_HUNT[row->aux];
        if (h->catch_obj == loot) return r;
        for (int i = 0; i < h->loot_count; i++)
            if (SKILL_LOOT[h->loot_first + i].obj == loot && SKILL_LOOT[h->loot_first + i].num == SKILL_LOOT[h->loot_first + i].den) return r;
    }
    abort();
}

static uint32_t first_spawn(int r) {
    for (uint32_t i = 0; i < SKILL_SPOT_COUNT; i++)
        if (SKILL_SPOTS[i].row == r && !osrs_world_tile_plane(S->npc_spawns[SKILL_SPOTS[i].placement].tile)) return SKILL_SPOTS[i].placement;
    abort();
}

static void lay(World* w, const char* trap) {
    IN[0].inv_op = WORLD_INV_OP, IN[0].inv_iop = 1, IN[0].inv_slot = (uint8_t)fx_slot(w, 0, fx_obj(trap));
}

static WorldLoc trap_loc(World* w, uint32_t i) {
    const WhtTrap* t = &hunt(w)->traps[i];
    WhtLocKind k = t->state == WHT_CAUGHT ? WHT_LOC_CAUGHT : t->state == WHT_FAILED ? WHT_LOC_FAILED : WHT_LOC_SET;
    return (WorldLoc){t->src, t->tile, OX->hunt->def[t->kind][k], WHT_SHAPE_ANGLE};
}

/** One snare at a crimson swift spawn for an hour of play: lay, wait, check or dismantle, lay again. */
static void test_bird_snare(void) {
    World* w = mk(41, 1);
    WhtWorld* h = hunt(w);
    int r = trap_row("hunting_jungle_feather");
    uint32_t sp = first_spawn(r), st = S->npc_spawns[sp].tile;
    world_agent_place(w, 0, osrs_world_tile_x(st) + 1, osrs_world_tile_y(st), 0);
    give(w, 0, "hunting_ojibway_bird_snare", 1);
    lvl(w, 0, OSRS_SKILL_HUNTER, 1);
    lay(w, "hunting_ojibway_bird_snare");
    step(w);
    uint32_t t0 = w->tick;
    for (int k = 0; k < 8 && !h->n; k++) step(w);
    CHECK(h->n == 1 && w->tick - t0 <= 4 && !held(w, 0, "hunting_ojibway_bird_snare"));
    step(w);
    CHECK(osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y, 0) != h->traps[0].tile);
    uint32_t start = w->tick, catches = 0, fails = 0, collapses = 0, stuck = 0, bones = 0, meat = 0;
    double expect = 0, var = 0;
    while (w->tick < start + 6000) {
        if (!h->n) {
            if (!held(w, 0, "hunting_ojibway_bird_snare")) {
                collapses++;
                uint16_t o = world_obj_find(w, osrs_world_pack_tile(osrs_world_tile_x(st) + 1, osrs_world_tile_y(st), 0), fx_obj("hunting_ojibway_bird_snare"), 0);
                if (o != WORLD_NONE16) world_obj_remove(w, o);
                give(w, 0, "hunting_ojibway_bird_snare", 1);
            }
            world_agent_place(w, 0, osrs_world_tile_x(st) + 1, osrs_world_tile_y(st), 0);
            lay(w, "hunting_ojibway_bird_snare");
            step(w);
            for (int k = 0; k < 8 && !h->n; k++) step(w);
            continue;
        }
        if (h->traps[0].state == WHT_CAUGHT || h->traps[0].state == WHT_FAILED) {
            int caught = h->traps[0].state == WHT_CAUGHT;
            catches += caught, fails += !caught;
            double pr = wsk_threshold(100, 420, w->agents[0].p.current[OSRS_SKILL_HUNTER]) / 256.0;
            expect += pr, var += pr * (1 - pr);
            bones += held(w, 0, "bones"), meat += held(w, 0, "spit_raw_bird_meat");
            w_inv_del(w, 0, fx_obj("bones"), 28), w_inv_del(w, 0, fx_obj("spit_raw_bird_meat"), 28);
            IN[0] = fx_click_loc(trap_loc(w, 0), 1);
            for (int k = 0; k < 20 && h->n; k++) step(w);
            stuck += h->n != 0;
            continue;
        }
        step(w);
    }
    bones += held(w, 0, "bones"), meat += held(w, 0, "spit_raw_bird_meat");
    uint32_t gained = xp(w, 0, OSRS_SKILL_HUNTER);
    printf("bird snare: crimson swift at level 1, one snare: %u caught, %u failed, %u collapsed in an hour, %.0f xp/h, %u feathers\n",
           catches, fails, collapses, gained / 10.0, held(w, 0, "hunting_jungle_feather"));
    CHECK(catches > 5 && !stuck && gained == catches * 340 && bones == catches && meat == catches && held(w, 0, "hunting_jungle_feather") >= catches);
    printf("bird snare: %u catches against %.1f expected from the 100/420 chart at the level of each roll\n", catches, expect);
    CHECK(fabs(catches - expect) < 4 * sqrt(var));
    drop(w);
}

static void test_trap_rules(void) {
    World* w = mk(43, 1);
    WhtWorld* h = hunt(w);
    world_agent_place(w, 0, 3222, 3218, 0);
    give(w, 0, "hunting_ojibway_bird_snare", 3);
    lvl(w, 0, OSRS_SKILL_HUNTER, 1);
    for (int i = 0; i < 2; i++) {
        lay(w, "hunting_ojibway_bird_snare");
        for (int k = 0; k < 8; k++) step(w);
    }
    CHECK(h->n == 1 && held(w, 0, "hunting_ojibway_bird_snare") == 2);
    lvl(w, 0, OSRS_SKILL_HUNTER, 20);
    for (int i = 0; i < 2; i++) {
        lay(w, "hunting_ojibway_bird_snare");
        for (int k = 0; k < 8; k++) step(w);
    }
    CHECK(h->n == 2 && held(w, 0, "hunting_ojibway_bird_snare") == 1);
    uint32_t tile = h->traps[0].tile, laid = w->tick;
    while (h->n && w->tick < laid + WHT_LIFE_TICKS + 20) step(w);
    CHECK(!h->n && w->tick - laid > 200 && world_obj_find(w, tile, fx_obj("hunting_ojibway_bird_snare"), 0) != WORLD_NONE16);
    give(w, 0, "hunting_box_trap", 1);
    lvl(w, 0, OSRS_SKILL_HUNTER, 26);
    lay(w, "hunting_box_trap");
    for (int k = 0; k < 8; k++) step(w);
    CHECK(!h->n);
    lvl(w, 0, OSRS_SKILL_HUNTER, 27);
    lay(w, "hunting_box_trap");
    for (int k = 0; k < 8; k++) step(w);
    CHECK(!h->n);
    osrs_quest_var_set(w->agents[0].quest, OSRS_QUEST_DEFS[OSRS_QUEST_EAGLESPEAK].progress, 40);
    lay(w, "hunting_box_trap");
    for (int k = 0; k < 8; k++) step(w);
    CHECK(h->n == 1);
    printf("traps: 1 snare at level 1, 2 at level 20, both collapse after 300 ticks and drop, box trap needs 27 and Eagles' Peak\n");
    drop(w);
}

static void test_impling(void) {
    World* w = mk(47, 1);
    int r = trap_row("ii_captured_impling_1");
    uint32_t sp = first_spawn(r);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = fx_obj("hunting_butterfly_net");
    w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    w->agents[0].worn.rev = osrs_rev_next(w->agents[0].worn.rev);
    give(w, 0, "ii_impling_jar", 1);
    lvl(w, 0, OSRS_SKILL_HUNTER, 17);
    uint32_t xp0 = xp(w, 0, OSRS_SKILL_HUNTER);
    uint32_t tries = 0;
    for (; tries < 200 && !held(w, 0, "ii_captured_impling_1"); tries++) {
        for (int k = 0; k < 400 && !world_npc_active(w, sp); k++) step(w);
        if (!fx_stand_by_npc(w, 0, sp)) {
            step(w);
            continue;
        }
        IN[0] = fx_click_npc(w, sp, fx_npc_op(r));
        for (int k = 0; k < 4; k++) step(w);
    }
    CHECK(held(w, 0, "ii_captured_impling_1") == 1 && !held(w, 0, "ii_impling_jar") && xp(w, 0, OSRS_SKILL_HUNTER) - xp0 == 180);
    CHECK(w->npcs[sp].mode == WORLD_NPC_DEAD);
    printf("impling: baby impling netted after %u tries at level 17, 18 xp, the impling gone until respawn\n", tries);
    drop(w);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    OsrsWorldStatic s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    IX = wsk_index_create(S);
    OX = wso_index_create(S);
    SC = world_scratch_create();
    test_index();
    test_herb_run();
    test_disease_table();
    test_disease();
    test_yield();
    test_cactus_belladonna();
    test_fruit_tree();
    test_gardener_leprechaun();
    test_bird_snare();
    test_trap_rules();
    test_impling();
    printf("test_world_farming_hunter: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
