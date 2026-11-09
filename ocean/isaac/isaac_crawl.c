// The room crawl (ocean/isaac/PORTING.md): what a stage's floors hold that the sim cannot
// play yet, without a policy that reaches them. Floors of one stage and stage type are
// generated from random seeds on the first base state (isaac_env.h isaac_new_floor's steps,
// at that stage), and every room of each is visited on its own copy of the floor, entered
// through a door as a walk enters it (Game::ChangeRoom from the start room or from a
// neighbour the start room's teleport reaches; the teleport itself when no door leads in),
// then FRAMES frames with the player standing still and kept from damage (its i-frames
// refilled). A failed isaac.h assert ends the visit, and so does an entity whose position or
// velocity turns non-finite. One line per room:
//   ROOM stage <s> type <t> floor <n> cell <grid index> rtype <eRoomType> cfg <variant>
//       fault <isaac.h line, 0 none> frames <played> entry <door|teleport>
//       nan <type.variant of that entity, -1.-1 none> ents <type.variant of each NPC kind>
// and one per floor whose generation (Level::Init and the start room's settling) faults:
//   GEN stage <s> type <t> floor <n> fault <line>
//
// clang -O2 -ffp-contract=off -Iocean/isaac -Ibuild/isaac ocean/isaac/isaac_crawl.c -lm \
//     -o build/isaac/isaac_crawl
// build/isaac/isaac_crawl build/isaac/floor_states.bin STAGE STAGE_TYPE FLOORS SEED FRAMES
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static jmp_buf* crawl_jmp;
static int crawl_line;

static void crawl_assert(int ok, int line) {
    if (ok) {
        return;
    }
    crawl_line = line;
    if (crawl_jmp == NULL) {
        fprintf(stderr, "isaac.h:%d: assertion failed outside a visit\n", line);
        abort();
    }
    longjmp(*crawl_jmp, 1);
}

#undef assert
#define assert(c) crawl_assert((c) ? 1 : 0, __LINE__)
#define IS_OWN_ASSERT
#include "isaac.h"
#undef assert
#include <assert.h>

static IsGame base, floor_state, g;

// The NPC kinds (type.variant, 10 <= type < 1000) the room holds now, each once
static void crawl_ents(const IsGame* s) {
    int seen[IS_MAX_ENT][2], n = 0;
    for (int k = 0; k < IS_MAX_ENT; k++) {
        const IsEnt* e = &s->ent[k];
        if (!e->exists || e->type < 10 || e->type >= 1000) {
            continue;
        }
        int dup = 0;
        for (int j = 0; j < n && !dup; j++) {
            dup = seen[j][0] == e->type && seen[j][1] == e->variant;
        }
        if (!dup) {
            seen[n][0] = e->type;
            seen[n][1] = e->variant;
            n++;
            printf(" %d.%d", e->type, e->variant);
        }
    }
    printf("\n");
}

// The door slot of the room loaded in `g` whose door leads into the room at `cell` (any of
// its cells), -1 if none
static int crawl_door_to(int cell) {
    int want = g.lev.grid[cell];
    for (int k = 0; k < 8; k++) {
        int c = g.room.door_cell[k];
        if (c < 0 || g.room.grid[c].type != IS_GRID_DOOR) {
            continue;
        }
        int t = is_door_state(&g.room, c)->target_index;
        if (t >= 0 && t < IS_LEVEL_CELLS && g.lev.grid[t] == want) {
            return k;
        }
    }
    return -1;
}

// `g` in a room one of whose doors leads into the room at `cell`: the start room, else a
// neighbour of it the start room's teleport reaches (Game::ChangeRoom through slot 4, which
// a 1x1 start room has no door in, so the target stands). 0 when there is none (or reaching
// every one faulted): `g` is the floor's start again
static int crawl_approach(int cell, int start) {
    jmp_buf jb;
    g = floor_state;
    if (crawl_door_to(cell) >= 0) {
        return 1;
    }
    const IsDesc* t = &floor_state.lev.desc[floor_state.lev.grid[cell]];
    for (volatile int k = 0; k < 8; k++) {
        int nb = t->neighbor[k];
        int ni = nb >= 0 ? floor_state.lev.grid[nb] : -1;
        if (ni < 0 || floor_state.lev.desc[ni].data < 0
                || floor_state.lev.desc[ni].grid_index == start) {
            continue;
        }
        g = floor_state;
        if (setjmp(jb)) {
            crawl_jmp = NULL;
            continue;
        }
        crawl_jmp = &jb;
        g.enter_slot = 4;
        is_change_room(&g, floor_state.lev.desc[ni].grid_index, 0);
        crawl_jmp = NULL;
        if (crawl_door_to(cell) >= 0) {
            return 1;
        }
    }
    g = floor_state;
    return 0;
}

// The first entity whose position or velocity is no longer finite (as type * 1000 +
// variant), -1 if none: such a value reaches the observation (isaac_cpu.h zeroes it there)
static int crawl_nan(void) {
    for (int k = 0; k < IS_MAX_ENT; k++) {
        const IsEnt* e = &g.ent[k];
        if (e->exists && !(isfinite(e->pos.x) && isfinite(e->pos.y) && isfinite(e->vel.x)
                && isfinite(e->vel.y))) {
            return e->type * 1000 + e->variant;
        }
    }
    return -1;
}

// One room's visit on a copy of the floor, entered through a door when a neighbour's door
// leads in (*door 1), else by the start room's teleport; the line it faulted on, 0 if none.
// An entity whose position or velocity turns non-finite ends the visit too (*nan its kind)
static int crawl_room(int cell, int start, int frames, int* played, int* door, int* nan) {
    jmp_buf jb;
    *played = 0;
    *nan = -1;
    g = floor_state;
    *door = cell == start || crawl_approach(cell, start);
    if (setjmp(jb)) {
        crawl_jmp = NULL;
        return crawl_line;
    }
    crawl_jmp = &jb;
    if (cell != start) {
        int d = *door ? crawl_door_to(cell) : -1;
        g.enter_slot = d >= 0 ? d : 4;
        is_change_room(&g, d >= 0 ? is_door_state(&g.room, g.room.door_cell[d])->target_index
            : cell, 0);
    }
    for (int f = 0; f < frames && *nan < 0; f++) {
        g.player.damage_cooldown = 60;
        is_game_update(&g, 0);
        (*played)++;
        *nan = crawl_nan();
    }
    crawl_jmp = NULL;
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: isaac_crawl STATES STAGE STAGE_TYPE FLOORS SEED FRAMES\n");
        return 1;
    }
    int stage = atoi(argv[2]), type = atoi(argv[3]), floors = atoi(argv[4]);
    uint32_t seed = (uint32_t)strtoul(argv[5], NULL, 10);
    int frames = atoi(argv[6]);
    FILE* f = fopen(argv[1], "rb");
    uint32_t hdr[3];
    if (f == NULL || fread(hdr, 4, 3, f) != 3 || hdr[1] != sizeof(IsGame)) {
        fprintf(stderr, "%s: not this build's states file (build.sh writes it)\n", argv[1]);
        return 1;
    }
    fseek(f, 12 + 4, SEEK_SET);
    if (fread(&base, sizeof(IsGame), 1, f) != 1) {
        fprintf(stderr, "%s: truncated\n", argv[1]);
        return 1;
    }
    fclose(f);
    is_init_units();
    for (int n = 0; n < floors; n++) {
        uint32_t s = 0x9e3779b9u * (seed * 1000u + (uint32_t)n + 1u);
        jmp_buf jb;
        g = base;
        if (setjmp(jb)) {
            crawl_jmp = NULL;
            printf("GEN stage %d type %d floor %d fault %d\n", stage, type, n, crawl_line);
            continue;
        }
        crawl_jmp = &jb;
        is_mt_seed(&g.mt, s ^ 0x5bd1e995u);
        is_level_start(&g, s ? s : 1u);
        is_item_pool_init(&g);
        g.stage = stage;
        g.stage_type = type;
        is_update_zodiac(&g);
        is_level_init_next(&g);
        for (int k = 0; k < 29; k++) {
            is_game_update(&g, 0);
        }
        crawl_jmp = NULL;
        floor_state = g;
        int start = floor_state.lev.start_room;
        for (int cell = 0; cell < IS_LEVEL_CELLS; cell++) {
            int i = floor_state.lev.grid[cell];
            if (i < 0 || floor_state.lev.desc[i].grid_index != cell
                    || floor_state.lev.desc[i].data < 0) {
                continue;
            }
            const IsRoomCfg* cfg = &IS_TAB(IS_ROOMCFG)[floor_state.lev.desc[i].data];
            int played, door, nan;
            int fault = crawl_room(cell, start, frames, &played, &door, &nan);
            printf("ROOM stage %d type %d floor %d cell %d rtype %d cfg %d fault %d frames %d "
                "entry %s nan %d.%d ents", stage, type, n, cell, cfg->type, cfg->variant, fault,
                played, door ? "door" : "teleport", nan < 0 ? -1 : nan / 1000,
                nan < 0 ? -1 : nan % 1000);
            crawl_ents(&g);
        }
    }
    return 0;
}
