/* Achievability from a fresh account: every goal runs in its own world from the Learning the Ropes template at the Lumbridge spawn (25
   coins banked), driven through the action heads only (world_drive.h: mask-legal classes, no placement, no seeding, no state writes),
   one forked process per goal, THREADS at a time, largest budget first. GE trades require another player's offer.
   Prints goal, achieved, ticks used, deaths and why a goal stopped; exits 1 when a goal without a gap
   (Goal.gap) fails or a goal with one is achieved (the gap must go with it).
   test_world_achieve [THREADS] [NAME_SUBSTRING]; ACHIEVE_TRACE=1 narrates routes and failures, ACHIEVE_SEED=n runs the worlds on env.seed n. Debug instead of goals:
   ACHIEVE_LOCS="x,y,plane;..." the locs and spawns around a tile with their bound ops and travel edges, ACHIEVE_DOORS placed wall locs whose
   Open has no owner, ACHIEVE_FIELD=x0,y0,x1,y1,plane the walk field around x0,y0 toward x1,y1, ACHIEVE_REACH=spawn the tiles that reach an npc. */
#include <errno.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "ocean/osrs/tests/world_drive.h"

#include "ocean/osrs/tests/achieve_econ.h"
#include "ocean/osrs/tests/achieve_travel.h"
#include "ocean/osrs/tests/achieve_skills.h"
#include "ocean/osrs/tests/achieve_quests_f2p.h"
#include "ocean/osrs/tests/achieve_quests_members.h"
#include "ocean/osrs/tests/achieve_desert.h"
#include "ocean/osrs/tests/achieve_wild.h"
#include "ocean/osrs/tests/achieve_west.h"

typedef struct {
    const Goal* goals;
    int n;
} GoalTable;

#define TABLE(t) {t, (int)(sizeof(t) / sizeof(t[0]))}
static const GoalTable TABLES[] = {TABLE(ACHIEVE_ECON),        TABLE(ACHIEVE_TRAVEL),          TABLE(ACHIEVE_SKILLS),
                                   TABLE(ACHIEVE_QUESTS_F2P), TABLE(ACHIEVE_QUESTS_MEMBERS), TABLE(ACHIEVE_DESERT),
                                   TABLE(ACHIEVE_WILD), TABLE(ACHIEVE_WEST)};

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    char* end;
    long threads = argc > 1 ? strtol(argv[1], &end, 10) : sysconf(_SC_NPROCESSORS_ONLN);
    if (argc > 3 || threads < 1 || threads > INT_MAX || (argc > 1 && *end)) {
        fprintf(stderr, "usage: %s [positive job count] [goal substring]\n", argv[0]);
        return 2;
    }
    const char* only = argc > 2 ? argv[2] : NULL;
    dv_trace = getenv("ACHIEVE_TRACE") != NULL;
    int total = 0;
    for (size_t t = 0; t < sizeof(TABLES) / sizeof(TABLES[0]); t++) total += TABLES[t].n;
    const Goal* goals[total];
    int n = 0;
    for (size_t t = 0; t < sizeof(TABLES) / sizeof(TABLES[0]); t++)
        for (int i = 0; i < TABLES[t].n; i++)
            if (!only || strstr(TABLES[t].goals[i].name, only)) goals[n++] = &TABLES[t].goals[i];
    if (!n) {
        fprintf(stderr, "No achievement goal matches '%s'\n", only);
        return 2;
    }
    uint64_t t0 = (uint64_t)time(NULL);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec base = wenv_make(1, 1, threads, over, 2);
    drive_setup(base.envs[0].world);
    if (getenv("ACHIEVE_LOCS")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        for (char* p = getenv("ACHIEVE_LOCS"); *p;) {
            int x = (int)strtol(p, &p, 10), y = (int)strtol(p + 1, &p, 10), plane = (int)strtol(p + 1, &p, 10);
            printf("%d,%d,%d:\n", x, y, plane);
            print_locs(x, y, plane);
            if (*p) p++;
        }
        return 0;
    }
    if (getenv("ACHIEVE_DOORS")) {
        E = &base.envs[0], W = E->world;
        uint32_t* placed = (uint32_t*)calloc(W->s->loc_def_count, sizeof(uint32_t));
        for (uint32_t i = 0; i < W->s->loc_count; i++) {
            const OsrsWorldLocDef* d = &W->s->loc_defs[W->s->locs[i].def];
            WorldTarget g = {.tile = loc_tile(i), .type = W->s->locs[i].def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = W->s->locs[i].shape_angle};
            if (d->op[0] && !strcmp(osrs_world_op_name(W->s, d->op[0]), "Open") && !world_target_script(W, &g, WORLD_TRIGGER_OP) &&
                !world_target_script(W, &g, WORLD_TRIGGER_AP) && (W->s->locs[i].shape_angle >> 2) <= 3)
                placed[W->s->locs[i].def]++;
        }
        for (uint32_t d = 0; d < W->s->loc_def_count; d++)
            if (placed[d]) printf("unbound_open\t%u\t%u\n", W->s->loc_def_cache_id[d], placed[d]);
        return 0;
    }
    if (getenv("ACHIEVE_FIELD")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        int x0, y0, x1, y1, plane;
        sscanf(getenv("ACHIEVE_FIELD"), "%d,%d,%d,%d,%d", &x0, &y0, &x1, &y1, &plane);
        place_at(x0, y0, plane);
        tick();
        walk_field(x1, y1, plane, 0, 40);
        for (int y = y0 + 4; y >= y0 - 4; y--) {
            for (int x = x0 - 6; x <= x0 + 6; x++) {
                uint32_t d = dv_d(x, y);
                printf(" %c%02x/%02x/%-5u%-4d", x == x0 && y == y0 ? '*' : x == x1 && y == y1 ? 'G' : ' ', osrs_world_step(W->s, (uint32_t)x, (uint32_t)y, (uint32_t)plane),
                       world_step_mask(W, (uint32_t)x, (uint32_t)y, (uint32_t)plane), comp(tile_of(x, y, plane)) % 100000, d == WBOT_INF ? -1 : (int)d);
            }
            printf("\n");
        }
        return 0;
    }
    if (getenv("ACHIEVE_WHERE")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        char buf[4096];
        snprintf(buf, sizeof(buf), "%s", getenv("ACHIEVE_WHERE"));
        for (char* tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
            uint32_t id = (uint32_t)atoi(tok + 1);
            printf("%s:", tok);
            for (uint32_t i = 0, k = 0; tok[0] == 'l' && i < W->s->loc_count && k < 6; i++)
                if (W->s->loc_def_cache_id[W->s->locs[i].def] == id) k++, printf(" [%d,%d,%d]", tx(loc_tile(i)), ty(loc_tile(i)), tp(loc_tile(i)));
            for (uint32_t i = 0, k = 0; tok[0] == 'n' && i < W->s->npc_spawn_count && k < 6; i++)
                if (W->s->npc_spawns[i].npc == id) k++, printf(" [%d,%d,%d]", tx(W->s->npc_spawns[i].tile), ty(W->s->npc_spawns[i].tile), tp(W->s->npc_spawns[i].tile));
            printf("\n");
        }
        return 0;
    }
    if (getenv("ACHIEVE_COMPS")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        int x0, y0, x1, y1, plane;
        sscanf(getenv("ACHIEVE_COMPS"), "%d,%d,%d,%d,%d", &x0, &y0, &x1, &y1, &plane);
        for (int y = y1; y >= y0; y--) {
            printf("%5d", y);
            for (int x = x0; x <= x1; x++) printf(" %2u", comp(tile_of(x, y, plane)) % 100);
            printf("\n");
        }
        return 0;
    }
    if (getenv("ACHIEVE_PRICES")) {
        char buf[4096];
        snprintf(buf, sizeof(buf), "%s", getenv("ACHIEVE_PRICES"));
        for (char* name = strtok(buf, ","); name; name = strtok(NULL, ",")) {
            uint16_t o = obj_named(name), item = wm_item_of_obj(o);
            printf("%s (obj %u): shop %u", name, o, shop_price(o));
            if (item != WM_NO_ITEM) printf(", GE reference ask %u bid %u", WM_ITEMS[item].ask, WM_ITEMS[item].bid);
            printf("\n");
        }
        return 0;
    }
    if (getenv("ACHIEVE_GATHER")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        uint16_t out = obj_named(getenv("ACHIEVE_GATHER"));
        for (uint32_t i = 0; i < W->s->loc_count; i++) {
            uint16_t def = W->s->locs[i].def, r = W->skill->ix->def_gather[def];
            if (r == WORLD_NONE16 || SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj != out) continue;
            uint32_t t = loc_tile(i);
            printf("loc %u at %d,%d,%d row %u level %u\n", W->s->loc_def_cache_id[def], tx(t), ty(t), tp(t), r, SKILL_ROWS[r].level);
        }
        return 0;
    }
    if (getenv("ACHIEVE_SUPER")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        int x, y, plane;
        sscanf(getenv("ACHIEVE_SUPER"), "%d,%d,%d", &x, &y, &plane);
        uint32_t s = nv_super[comp(tile_of(x, y, plane))];
        printf("comp %u super %u\n", comp(tile_of(x, y, plane)), s);
        for (uint32_t k = 0; k < n_edges; k++)
            if (edges[k].kind == RE_DOOR && nv_super[edges[k].from] == s)
                printf("  door loc %u at %d,%d,%d -> %d,%d,%d comps %u->%u\n", edges[k].ref, tx(edges[k].at), ty(edges[k].at), tp(edges[k].at), tx(edges[k].dest),
                       ty(edges[k].dest), tp(edges[k].dest), edges[k].from, edges[k].to);
        return 0;
    }
    if (getenv("ACHIEVE_REACH")) {
        E = &base.envs[0], W = E->world;
        drive(0);
        uint32_t spawn = (uint32_t)atoi(getenv("ACHIEVE_REACH"));
        const WorldNpc* n = &W->npcs[spawn];
        WorldTarget t = {.handle = spawn, .type = world_npc_type(W, spawn), .kind = WORLD_TARGET_NPC, .op = 1};
        printf("npc spawn %u (npc %u) at %d,%d,%d size %u\n", spawn, world_npc_type(W, spawn), n->x, n->y, n->plane, n->size);
        for (int dy = 3; dy >= -3; dy--) {
            for (int dx = -3; dx <= 3; dx++) {
                WorldAgent probe = *AG;
                probe.p.x = n->x + dx, probe.p.y = n->y + dy, probe.plane = n->plane;
                printf(" %08x/%02x%c%c", world_flags(W, (uint32_t)probe.p.x, (uint32_t)probe.p.y, n->plane),
                       world_step_mask(W, (uint32_t)probe.p.x, (uint32_t)probe.p.y, n->plane), world_target_op_reach(W, &probe, &t) ? 'R' : '.',
                       world_line_of_sight(W, n->plane, probe.p.x, probe.p.y, n->x, n->y, n->size, n->size) ? 'L' : '.');
            }
            printf("\n");
        }
        return 0;
    }
    GoalResult* res = (GoalResult*)mmap(NULL, sizeof(GoalResult) * (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (res == MAP_FAILED) {
        perror("mmap achievement results");
        return 1;
    }
    pid_t pid[n];
    int order[n];
    for (int i = 0; i < n; i++) {
        int j = i;
        for (; j > 0 && goals[order[j - 1]]->budget < goals[i]->budget; j--) order[j] = order[j - 1];
        order[j] = i;
    }
    int failed = 0;
    for (int i = 0, running = 0; (!failed && i < n) || running;) {
        if (!failed && i < n && running < threads) {
            int g = order[i++];
            pid[g] = fork();
            if (pid[g] < 0) {
                perror("fork achievement worker");
                failed = 1;
                continue;
            }
            if (!pid[g]) {
                res[g] = goal_run(goals[g]);
                if (illegal || fails) _exit(1);
                printf("done %-44s %s %u ticks\n", goals[g]->name, res[g].achieved ? "yes" : "NO ", res[g].ticks);
                _exit(0);
            }
            running++;
            continue;
        }
        int st;
        pid_t done = wait(&st);
        if (done < 0) {
            if (errno == EINTR) continue;
            perror("wait for achievement worker");
            return 1;
        }
        running--;
        if (WIFEXITED(st) && !WEXITSTATUS(st)) continue;
        for (int j = 0; j < i; j++) {
            int k = order[j];
            if (pid[k] == done)
                fprintf(stderr, "%s: worker %s %d\n", goals[k]->name, WIFSIGNALED(st) ? "signal" : "exit",
                        WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st));
        }
        failed = 1;
    }
    if (failed) return 1;
    int bad = 0, achieved = 0;
    printf("\n%-44s %-8s %9s %6s  %s\n", "goal", "achieved", "ticks", "deaths", "why it stopped");
    for (int i = 0; i < n; i++) {
        int gap = goals[i]->gap != NULL;
        achieved += res[i].achieved;
        bad += res[i].achieved == gap;
        printf("%-44s %-8s %9u %6u  %s%s\n", goals[i]->name, res[i].achieved ? "yes" : gap ? "gap" : "NO", res[i].ticks, res[i].deaths,
               res[i].achieved && gap ? "ACHIEVED BUT LISTED AS A GAP " : "", res[i].achieved ? "" : res[i].why);
        if (gap && !res[i].achieved) printf("%-44s %-8s %9s %6s  gap: %s\n", "", "", "", "", goals[i]->gap);
    }
    printf("\n%d of %d fresh-account goals achieved, %d unexpected, %llu s wall\n", achieved, n, bad, (unsigned long long)((uint64_t)time(NULL) - t0));
    return bad != 0;
}
