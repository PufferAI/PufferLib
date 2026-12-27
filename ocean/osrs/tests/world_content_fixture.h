#ifndef OSRS_WORLD_CONTENT_FIXTURE_H
#define OSRS_WORLD_CONTENT_FIXTURE_H

#define WSK_FIXTURE_CONTENT
#include "ocean/osrs/tests/world_skill_fixture.h"

static OsrsWorldStatic S;
static WorldScratch* SC;
static WorldContentIndex sim_content;

typedef struct {
    WorldMarket* m;
    World* w;
    WorldEcon e;
} Sim;

static void sim_open(const char* path) {
    S = osrs_world_open(path);
    SC = world_scratch_create();
    sim_content = world_content_index_create(&S);
}

static void sim_close(void) {
    world_content_index_destroy(&sim_content);
    world_scratch_destroy(SC);
    osrs_world_close(&S);
}

static Sim* sim_new(uint32_t agents, uint64_t seed) {
    Sim* s = (Sim*)calloc(1, sizeof(Sim));
    if (!s) world_abort("content fixture: allocation failed");
    s->m = wm_market_create(1, agents, seed);
    s->w = world_create(&S, seed, agents);
    world_content_attach(s->w, &sim_content);
    world_econ_init(&s->e, s->w, s->m, 0, 512);
    s->w->econ = &s->e;
    return s;
}

static void sim_free(Sim* s) {
    world_content_detach(s->w);
    world_econ_free(&s->e);
    world_destroy(s->w);
    wm_market_free(s->m);
    free(s);
}

static void sim_step(Sim* s, const WorldInput* in) {
    world_econ_tick_begin(&s->e);
    world_step(s->w, SC, in);
    world_content_tick(s->w);
    world_econ_tick_end(&s->e, s->w);
}

#endif
