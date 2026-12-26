#ifndef OSRS_TESTS_WORLD_ENGINE_ONLY_H
#define OSRS_TESTS_WORLD_ENGINE_ONLY_H

#include "ocean/osrs/world/world_engine.h"

/* Engine-only tests bind no external content. A dispatch here needs a content fixture. */
static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    (void)w, (void)t, (void)trigger;
    return WORLD_SCRIPT_NONE;
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    (void)w, (void)agent, (void)t, (void)arg;
    fprintf(stderr, "engine-only test: unbound content script %u\n", (unsigned)script);
    abort();
}

#endif
