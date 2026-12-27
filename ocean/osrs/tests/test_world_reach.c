/* Graph connectivity from Lumbridge, assuming all unlocks. test_world_achieve exercises routes from a fresh account.
   For disconnected targets, show the extra world.bin edges needed by a data path. */
#include "ocean/osrs/tests/world_env_fixture.h"

static int fails, checks;
#define CHECK(cond, ...)                                        \
    do {                                                        \
        checks++;                                               \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        }                                                       \
    } while (0)

static World* W;
static WorldAgent* AG;
#include "ocean/osrs/tests/world_reach_graph.h"

/* No Desert Treasure I location needs the Wilderness. Only the diagnostic data path may cross the ditch. */
#define LOC_WILDERNESS_DITCH 23271u

static uint32_t dt_engine_cost(const REdge* e) {
    return e->kind == RE_TRAVERSE && e->ref == LOC_WILDERNESS_DITCH ? 0 : rg_engine_cost(e);
}

static void print_edge(const REdge* e) {
    printf("      %-10s %u,%u,%u -> %u,%u,%u", RE_NAME[e->kind], osrs_world_tile_x(e->at), osrs_world_tile_y(e->at), osrs_world_tile_plane(e->at),
           osrs_world_tile_x(e->dest), osrs_world_tile_y(e->dest), osrs_world_tile_plane(e->dest));
    if (e->kind == RE_DATA) {
        const OsrsWorldEdge* g = &W->s->edges[e->ref];
        printf(" %s '%s' req '%s'", SOURCE_NAME[g->source], osrs_world_op_name(W->s, g->op), g->req ? osrs_world_edge_req(W->s, g) : "");
    } else if (e->kind == RE_QUEST_AREA) {
        printf(" area %u", e->ref);
    } else {
        printf(" %s %u", e->kind == RE_QUEST_NPC ? "npc" : "loc", e->ref);
    }
    if (e->req) printf(" req '%s'", W->s->strings + W->s->req_offsets[e->req]);
    if (e->has != OSRS_OBJ_NONE) printf(" holding %s", osrs_obj_gameval_name(e->has));
    if (e->lacks != OSRS_OBJ_NONE) printf(" without %s", osrs_obj_gameval_name(e->lacks));
    printf("\n");
}

/** The non-door edges from the start to c. */
static void print_path(const uint32_t* parent, uint32_t c, int data_only) {
    const REdge* path[512];
    int n = 0;
    for (; parent[c] != c && n < 512; c = rg_parent_edge(parent, c)->from) path[n++] = rg_parent_edge(parent, c);
    for (int i = n - 1; i >= 0; i--)
        if (data_only ? path[i]->kind == RE_DATA : path[i]->kind != RE_DOOR) print_edge(path[i]);
}

/* ---- targets ---- */

typedef enum { TG_TILE, TG_NPC, TG_LOC } TargetKind;

typedef struct {
    const char* name;
    TargetKind kind;
    uint32_t id;
    int x, y, plane;
} Target;

/* Tiles: wiki maps and the quest sources (desert_treasure_i.qst header, tourist_trap.qst, death_plateau.qst, temple_of_ikov.qst, waterfall.qst).
   NPC and loc ids: osrs-dumps symbols; the placement or spawn nearest the hint is the target. */
static const Target TARGETS[] = {
    {"Varrock square", TG_TILE, 0, 3212, 3428, 0},
    {"Ice Mountain (Oracle)", TG_NPC, 821, 3013, 3501, 0},
    {"Draynor sewers (DT trapdoor)", TG_TILE, 0, 3118, 9643, 0},
    {"Dig Site (examiner)", TG_NPC, 3635, 3361, 3341, 0},
    {"Ardougne, Flying Horse Inn (Ikov)", TG_TILE, 0, 2571, 3321, 0},
    {"Temple of Ikov dungeon", TG_TILE, 0, 2641, 9764, 0},
    {"Shantay (Al Kharid side)", TG_NPC, 4642, 3304, 3124, 0},
    {"Desert past the Shantay Pass", TG_TILE, 0, 3304, 3110, 0},
    {"Shantay Pass rug merchant", TG_NPC, 17, 3311, 3109, 0},
    {"Bedabin Camp (rug merchant)", TG_NPC, 18, 3182, 3043, 0},
    {"North Pollnivneach rug merchant", TG_NPC, 20, 3350, 3001, 0},
    {"South Pollnivneach rug merchant", TG_NPC, 19, 3348, 2942, 0},
    {"Nardah rug merchant", TG_NPC, 22, 3401, 2918, 0},
    {"DT archaeologist", TG_NPC, 12162, 3177, 3043, 0},
    {"Bandit Camp (bartender)", TG_NPC, 687, 3171, 2980, 0},
    {"Bandit Camp (Eblis)", TG_NPC, 688, 3171, 2980, 0},
    {"Pollnivneach", TG_TILE, 0, 3359, 2971, 0},
    {"Smoke Dungeon (Smokey well)", TG_LOC, 6279, 3310, 2962, 0},
    {"Smoke Dungeon (inside)", TG_TILE, 0, 3206, 9379, 0},
    {"Smoke Dungeon (Fareed's room)", TG_TILE, 0, 3315, 9376, 0},
    {"Jaldraocht pyramid door", TG_LOC, 6545, 3233, 2887, 0},
    {"Jaldraocht obelisk", TG_LOC, 6483, 3233, 2910, 0},
    {"Baxtorian Falls ledge (Waterfall)", TG_TILE, 0, 2511, 3463, 0},
    {"Waterfall dungeon", TG_TILE, 0, 2575, 9861, 0},
    {"Rasolo", TG_NPC, 679, 2530, 3420, 0},
    {"Shadow Dungeon ladder", TG_LOC, 6561, 2547, 3421, 0},
    {"Shadow Dungeon (Damis)", TG_TILE, 0, 2739, 5088, 0},
    {"Paterdomus holy barrier", TG_LOC, 3443, 3423, 9890, 0},
    {"Morytania past Paterdomus", TG_TILE, 0, 3423, 3485, 0},
    {"Canifis (Malak)", TG_NPC, 686, 3500, 3480, 0},
    {"Canifis graveyard (Dessous)", TG_LOC, 6437, 3570, 3405, 0},
    {"Death Plateau (scout zone)", TG_TILE, 0, 2867, 3611, 0},
    {"Trollheim ice path (troll child)", TG_NPC, 697, 2835, 3740, 0},
    {"Ice path gate", TG_LOC, 5043, 2838, 3745, 0},
    {"Kamil's area", TG_TILE, 0, 2860, 3760, 0},
    {"Port Sarim (Monk of Entrana)", TG_NPC, 1165, 3047, 3235, 0},
    {"Entrana (High Priest)", TG_NPC, 4062, 2851, 3349, 0},
    {"Entrana monk (return)", TG_NPC, 1168, 2834, 3335, 0},
};
#define N_TARGETS (int)(sizeof(TARGETS) / sizeof(TARGETS[0]))

/** id is base or one of its quest views. */
static int shows(int multi, uint32_t base, uint32_t id) {
    const OsrsQuestMulti* m = world_quest_multi(multi, (int)base);
    int hit = base == id;
    for (int j = 0; m && j < m->count; j++) hit |= OSRS_QUEST_MULTI_TYPES[m->first + j] == id;
    return hit;
}

/** Components of target g (the tiles an op reaches it from, or the tile's own): count written, where it resolved in *at. */
static int target_comps(const Target* g, uint32_t* comps, uint32_t* at) {
    uint32_t hint = osrs_world_pack_tile((uint32_t)g->x, (uint32_t)g->y, (uint32_t)g->plane), tiles[512];
    *at = hint;
    if (g->kind == TG_TILE) {
        comps[0] = comp_near(hint, 4);
        return comps[0] != 0;
    }
    WorldTarget t = {0};
    int best_d = 1 << 30;
    if (g->kind == TG_NPC)
        for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
            uint32_t tile = W->s->npc_spawns[i].tile;
            int dx = abs((int)osrs_world_tile_x(tile) - g->x), dy = abs((int)osrs_world_tile_y(tile) - g->y);
            int d = (dx > dy ? dx : dy) + 1000 * (osrs_world_tile_plane(tile) != (uint32_t)g->plane);
            if (shows(OSRS_QUEST_MULTI_NPC, W->s->npc_spawns[i].npc, g->id) && d < best_d)
                best_d = d, *at = tile, t = (WorldTarget){.handle = i, .type = W->s->npc_spawns[i].npc, .kind = WORLD_TARGET_NPC};
        }
    for (uint32_t i = 0; g->kind == TG_LOC && i < W->s->loc_count; i++) {
        if (!shows(OSRS_QUEST_MULTI_LOC, W->s->loc_def_cache_id[W->s->locs[i].def], g->id)) continue;
        uint32_t tile = world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile);
        int dx = abs((int)osrs_world_tile_x(tile) - g->x), dy = abs((int)osrs_world_tile_y(tile) - g->y);
        int d = (dx > dy ? dx : dy) + 1000 * (osrs_world_tile_plane(tile) != (uint32_t)g->plane);
        if (d < best_d)
            best_d = d, *at = tile, t = (WorldTarget){.tile = tile, .type = W->s->locs[i].def, .kind = WORLD_TARGET_LOC, .op = 1,
                                                       .shape_angle = W->s->locs[i].shape_angle};
    }
    if (best_d == 1 << 30) return 0;
    int n = reach_tiles(&t, 0, tiles);
    for (int i = 0; i < n; i++) comps[i] = comp(tiles[i]);
    return n;
}

/** Placements standing between a reached and an unreached component, the largest unreached first: the ops their def offers and
    whether the engine binds each (+) or not (-). */
static void frontier(const uint32_t* reached) {
    uint32_t n = rg_components() + 1, *size = (uint32_t*)calloc(n, sizeof(uint32_t));
    const OsrsWorldStatic* s = W->s;
    for (uint32_t zone = 256; zone < s->slot_count << 8; zone++)
        for (uint32_t t = 0; t < 64; t++)
            if (M->enterable[zone] >> t & 1) size[comp(world_zone_tile_packed(s, zone, t))]++;
    typedef struct {
        uint32_t size, src, tile;
    } Gate;
    Gate* gates = NULL;
    uint32_t n_gates = 0, cap = 0, at[512];
    for (uint32_t zone = 256; zone < s->slot_count << 8; zone++) {
        uint32_t count;
        const OsrsWorldLoc* locs = osrs_world_zone_locs(s, zone, &count);
        uint32_t base = (uint32_t)(locs - s->locs);
        for (uint32_t i = 0; i < count; i++) {
            uint32_t tile = world_zone_tile_packed(s, zone, locs[i].tile), best = 0;
            WorldTarget t = {.tile = tile, .type = locs[i].def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = locs[i].shape_angle};
            int k = reach_tiles(&t, 0, at), in = 0;
            for (int j = 0; j < k; j++) in |= reached[comp(at[j])] != WORLD_NONE32;
            for (int j = 0; j < k && in; j++)
                if (reached[comp(at[j])] == WORLD_NONE32 && size[comp(at[j])] > best) best = size[comp(at[j])];
            if (!best) continue;
            if (n_gates == cap) gates = (Gate*)realloc(gates, sizeof(Gate) * (cap = cap ? cap * 2 : 1024));
            gates[n_gates++] = (Gate){best, base + i, tile};
        }
    }
    for (uint32_t i = 0; i < n_gates; i++)
        for (uint32_t j = i + 1; j < n_gates; j++)
            if (gates[j].size > gates[i].size) {
                Gate g = gates[i];
                gates[i] = gates[j], gates[j] = g;
            }
    printf("\nfrontier placements (largest unreached side first):\n");
    for (uint32_t i = 0; i < n_gates && i < 60; i++) {
        const OsrsWorldLoc* l = &s->locs[gates[i].src];
        printf("  %6u tiles  loc %5u at %u,%u,%u shape %u:", gates[i].size, s->loc_def_cache_id[l->def], osrs_world_tile_x(gates[i].tile),
               osrs_world_tile_y(gates[i].tile), osrs_world_tile_plane(gates[i].tile), l->shape_angle >> 2);
        for (uint8_t op = 1; op <= 5; op++) {
            uint16_t name = s->loc_defs[l->def].op[op - 1];
            WorldTarget t = {.tile = gates[i].tile, .type = l->def, .kind = WORLD_TARGET_LOC, .op = op, .shape_angle = l->shape_angle};
            if (name) printf(" %s%s", world_target_script(W, &t, WORLD_TRIGGER_OP) ? "+" : "-", osrs_world_op_name(s, name));
        }
        printf("\n");
    }
    free(gates), free(size);
}

/** A direct graph edge must name the actual op tile and landing, not just a neighbouring component. */
static int crossing(uint32_t from, uint32_t to, uint8_t op) {
    uint32_t c = comp(from);
    for (uint32_t k = rg_first[c]; k < rg_first[c + 1]; k++) {
        const REdge* e = &edges[rg_order[k]];
        if (e->kind == RE_TRAVERSE && e->at == from && e->dest == to && e->t.op == op) return 1;
    }
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    rg_build_indexed(v.envs[0].world);
    uint32_t counts[RE_KINDS] = {0};
    for (uint32_t i = 0; i < n_edges; i++) counts[edges[i].kind]++;
    printf("%u components, %u edges:", rg_components(), n_edges);
    for (int k = 0; k < RE_KINDS; k++) printf(" %s %u", RE_NAME[k], counts[k]);
    printf("\n");
    uint32_t n = rg_components() + 1;
    uint32_t start = comp(osrs_world_pack_tile(3222, 3218, 0));
    CHECK(start, "Lumbridge spawn tile has no component");
    uint32_t a = osrs_world_pack_tile(3184, 4564, 1), b = osrs_world_pack_tile(3184, 4562, 1);
    CHECK(crossing(a, b, 5) && crossing(b, a, 5), "log jumps must work both ways from their remote origins");
    uint32_t bank = osrs_world_pack_tile(3423, 3476, 0), stop = osrs_world_pack_tile(3424, 3476, 0), far = osrs_world_pack_tile(3427, 3477, 0);
    CHECK(comp(bank) != comp(stop) && comp(stop) != comp(far) && crossing(bank, stop, 1) && crossing(stop, far, 1),
          "the climb requires squeezing through first, not walking onto the intermediate tile");
    CHECK(crossing(osrs_world_pack_tile(1826, 3679, 1), osrs_world_pack_tile(1826, 3681, 2), 1), "ladder must land across the hatch");
    uint32_t* engine = rg_paths(start, dt_engine_cost);
    uint32_t* data = NULL;
    uint32_t reached = 0;
    for (uint32_t c = 0; c < n; c++) reached += engine[c] != WORLD_NONE32;
    printf("graph components connected to Lumbridge (unlocks assumed): %u of %u\n\n", reached, rg_components());
    int unreached = 0;
    for (int g = 0; g < N_TARGETS; g++) {
        uint32_t comps[512], at;
        int k = target_comps(&TARGETS[g], comps, &at), hit = -1;
        for (int i = 0; i < k && hit < 0; i++)
            if (comps[i] && engine[comps[i]] != WORLD_NONE32) hit = i;
        printf("%-36s %5u,%u,%u  %s\n", TARGETS[g].name, osrs_world_tile_x(at), osrs_world_tile_y(at), osrs_world_tile_plane(at),
               !k ? "NOT PLACED" : hit >= 0 ? "connected" : "DISCONNECTED");
        if (hit >= 0) {
            print_path(engine, comps[hit], 0);
            continue;
        }
        unreached++;
        if (!data) data = rg_paths(start, rg_data_cost);
        int via = -1;
        for (int i = 0; i < k && via < 0; i++)
            if (comps[i] && data[comps[i]] != WORLD_NONE32) via = i;
        if (via < 0) {
            printf("      no data path either; placements within 8 with ops:\n");
            for (uint32_t i = 0; i < W->s->loc_count; i++) {
                uint32_t tile = world_zone_tile_packed(W->s, world_static_loc_zone(W->s, i), W->s->locs[i].tile);
                const OsrsWorldLocDef* d = &W->s->loc_defs[W->s->locs[i].def];
                int dx = abs((int)osrs_world_tile_x(tile) - (int)osrs_world_tile_x(at)), dy = abs((int)osrs_world_tile_y(tile) - (int)osrs_world_tile_y(at));
                if (dx > 8 || dy > 8 || osrs_world_tile_plane(tile) != osrs_world_tile_plane(at) || !d->op[0]) continue;
                WorldTarget t = {.tile = tile, .type = W->s->locs[i].def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = W->s->locs[i].shape_angle};
                printf("        loc %u at %u,%u shape %u %s%s\n", W->s->loc_def_cache_id[W->s->locs[i].def], osrs_world_tile_x(tile), osrs_world_tile_y(tile),
                       W->s->locs[i].shape_angle >> 2, world_target_script(W, &t, WORLD_TRIGGER_OP) ? "+" : "-", osrs_world_op_name(W->s, d->op[0]));
            }
        }
        else print_path(data, comps[via], 1);
    }
    printf("\n%d of %d targets disconnected (unlocks assumed)\n", unreached, N_TARGETS);
    if (unreached) frontier(engine);
    CHECK(!unreached, "%d Desert Treasure I locations unreachable from Lumbridge", unreached);
    free(data);
    free(engine);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
