/* Every player can open the same coffin and talk to their own ghost. Travel is staged. */
#include "ocean/osrs/tests/world_heads_fixture.h"

enum { CROWD = 65, COFFIN = 2145, GHOST = 922 };

static WorldLoc coffin(void) {
    for (uint32_t i = 0; i < W->s->loc_count; i++)
        if (W->s->loc_def_cache_id[W->s->locs[i].def] == COFFIN) return static_loc(i);
    fprintf(stderr, "missing Restless Ghost coffin\n");
    abort();
}

static int ghost_slot(void) {
    int slot = -1;
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs() + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        if (r[0] + 256u * r[1] != wobs_npc_row(GHOST)) continue;
        CHECK(slot < 0, "player %d sees more than one ghost", AI);
        slot = k;
    }
    return slot;
}

int main(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, CROWD + 1, 1, over, 2);
    E = v.envs;
    W = E->world;
    drive(0);
    WorldLoc loc = coffin();
    CHECK(place_by_loc(loc, 2), "no tile in reach of the coffin");
    for (int i = 1; i <= CROWD; i++) world_agent_place(W, i, AG->p.x, AG->p.y, AG->plane);
    tick();
    for (int i = 0; i < CROWD; i++) {
        drive(i);
        int c = loc_class(loc, 1);
        CHECK(c, "Open masked for player %d", i);
        E->agents[i].actions[WHEAD_PRIMARY] = (float)c;
    }
    puf_step(E);
    memset(v.act, 0, sizeof(float) * (CROWD + 1) * WHEAD_N);
    tick();
    drive(CROWD);
    CHECK(ghost_slot() == -1 && !OA->npc_overflow && !world_quest_npc_near(W, CROWD, GHOST, 10, 0), "bystander sees another player's ghost");
    for (int i = 0; i < CROWD; i++) {
        drive(i);
        int k = ghost_slot();
        CHECK(k >= 0 && !OA->npc_overflow && world_quest_npc_near(W, i, GHOST, 10, 0), "player %d: missing ghost or false overflow", i);
        if (k < 0) continue;
        int talk_to = WACT_NPC + k * WOBS_OPS;
        CHECK(mask()[WMASK_PRIMARY + talk_to] && OA->npc[k].idx == world_quest_owned(W, i, GHOST), "player %d cannot address own ghost", i);
        E->agents[i].actions[WHEAD_PRIMARY] = (float)talk_to;
    }
    puf_step(E);
    memset(v.act, 0, sizeof(float) * (CROWD + 1) * WHEAD_N);
    for (int i = 0; i < CROWD; i++) {
        drive(i);
        const uint8_t* h = obs() + WOBS_MH_AT + WOBS_MH_A;
        unsigned id = h[3] + 256u * h[4];
        CHECK(AG->modal == WORLD_MODAL_DIALOG && h[1] == 128 && id && id <= sizeof(OSRS_QUEST_STRINGS) / sizeof(OSRS_QUEST_STRINGS[0]) &&
              !strcmp(OSRS_QUEST_STRINGS[id - 1], "Hello ghost, how are you?"), "player %d: no ghost dialogue", i);
    }
    CHECK(!illegal, "%d masked actions", illegal);
    printf("test_world_quest_visibility: %d/%d checks passed\n", checks - fails, checks);
    wenv_free(&v);
    return fails != 0;
}
