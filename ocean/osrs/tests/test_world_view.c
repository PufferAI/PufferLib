/* Viewer reads of a World on the real world.bin (OSRS_WORLD_BIN): the ground pile rule
   (client class348.updateItemPile2), loc delta rows, observer visibility, and the multiloc/varbit transforms (client LocType.transform). */
#include <signal.h>
#include <sys/wait.h>

#include "ocean/osrs/osrs_projectile.h"
#include "ocean/osrs/world/world_view.h"
#include "ocean/osrs/world/gen/skill_tables_generated.h"
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/tests/world_engine_only.h"

static OsrsWorldStatic S;

static void expect_incompatible(const OsrsWorldStatic* s, const char* expected, const char* actual) {
    FILE* errors = tmpfile();
    if (!errors) abort();
    pid_t pid = fork();
    if (pid < 0) abort();
    if (!pid) {
        if (dup2(fileno(errors), STDERR_FILENO) < 0) _exit(1);
        world_create(s, 1, 1);
        _exit(0);
    }
    int status;
    if (waitpid(pid, &status, 0) != pid || fseek(errors, 0, SEEK_SET)) abort();
    char message[512];
    CHECK("world creation rejects incompatible data", WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    CHECK("diagnostic identifies world.bin, the table and both values",
          fgets(message, sizeof(message), errors) && strstr(message, "world.bin") && strstr(message, "world_env_tables_generated.h") &&
              strstr(message, expected) && strstr(message, actual));
    if (fclose(errors)) abort();
}

static void test_world_compatibility(void) {
    /* A different, internally consistent bake: change only a ground item's respawn time in a private mapping. */
    int fd = open(osrs_world_bin_path(), O_RDONLY);
    if (fd < 0) abort();
    OsrsWorldHeader* h = mmap(NULL, S.size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (h == MAP_FAILED || close(fd)) abort();
    OsrsWorldObjSpawn* objs = (OsrsWorldObjSpawn*)((uint8_t*)h + h->sections[OSRS_WORLD_SEC_OBJ_SPAWNS].offset);
    objs[0].respawn_ticks ^= 1;
    h->content_hash = osrs_world_fnv(OSRS_WORLD_FNV_SEED, h + 1, S.size - sizeof(*h));
    OsrsWorldStatic other = osrs_world_bind("other.bin", h, S.size);
    char expected[32], actual[32];
    snprintf(expected, sizeof(expected), "%016llx", (unsigned long long)WORLD_ENV_WORLD_HASH);
    snprintf(actual, sizeof(actual), "%016llx", (unsigned long long)h->content_hash);
    expect_incompatible(&other, expected, actual);
    osrs_world_close(&other);

    /* A cached template with the same hash must not hide an incompatible extended definition table. */
    OsrsWorldStatic stale = S;
    stale.loc_def_count--;
    snprintf(expected, sizeof(expected), "%u", (unsigned)WORLD_ENV_LOC_DEFS);
    snprintf(actual, sizeof(actual), "%u", stale.loc_def_count);
    expect_incompatible(&stale, expected, actual);
}

static void test_pile(void) {
    printf("pile: most valuable (stackables by count + 1, oldest on ties) first, then the two oldest other ids, private objs only for their owner\n");
    World* w = world_create(&S, 1, 2);
    world_agent_place(w, 0, 3222, 3218, 0);
    uint32_t tile = osrs_world_pack_tile(3223, 3218, 0);
    uint16_t bones = 526, feather = 314, coins = 995, dagger = 1215, logs = 1511;
    world_obj_add(w, dagger, 1, tile, WORLD_NO_OWNER, 0, 200);
    world_obj_add(w, bones, 1, tile, WORLD_NO_OWNER, 0, 200);
    world_obj_add(w, feather, 5, tile, WORLD_NO_OWNER, 0, 200);
    world_obj_add(w, coins, 1000000, tile, WORLD_NO_OWNER, 0, 200);
    WorldViewEntity out[64];
    int n = world_view_objs(w, 0, 3222, 3218, 0, 8, out, 0, 64);
    ASSERT_INT_EQ("three models on the tile", n, 3);
    ASSERT_INT_EQ("most valuable first", out[0].obj, coins);
    ASSERT_INT_EQ("then the oldest other id", out[1].obj, dagger);
    ASSERT_INT_EQ("then the next oldest other id", out[2].obj, bones);
    uint32_t tie_tile = osrs_world_pack_tile(3224, 3218, 0);
    uint16_t oldest = world_obj_add(w, bones, 1, tie_tile, WORLD_NO_OWNER, 0, 200);
    world_obj_add(w, bones, 1, tie_tile, WORLD_NO_OWNER, 0, 200);
    n = world_view_objs(w, 0, 3224, 3218, 0, 0, out, 0, 64);
    CHECK("the oldest of equal values is shown, once per id", n == 1 && out[0].id == (WORLD_VIEW_ID_OBJ | oldest));
    uint32_t private_tile = osrs_world_pack_tile(3222, 3219, 0);
    world_obj_add(w, logs, 1, private_tile, 1, WORLD_NONE32, 200);
    ASSERT_INT_EQ("another agent's private obj is not shown", world_view_objs(w, 0, 3222, 3219, 0, 0, out, 0, 64), 0);
    n = world_view_objs(w, 1, 3222, 3219, 0, 0, out, 0, 64);
    CHECK("the owner sees its private obj", n == 1 && out[0].obj == logs);
    world_destroy(w);
}

static void test_loc_rows(void) {
    printf("loc rows: a delta replacing a static placement gives HIDE (old) + ADD (new) rows, reverting gives none\n");
    World* w = world_create(&S, 1, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    WorldLoc locs[256];
    int n = 0;
    for (uint32_t z = 0; z < 25 && !n; z++) n = world_zone_locs(w, osrs_world_zone(&S, 3206 + z % 5 * 8, 3202 + z / 5 * 8, 0), locs, 256);
    CHECK("a static placement near Lumbridge castle", n > 0);
    WorldLoc l = locs[0];
    WorldViewLoc rows[2];
    ASSERT_INT_EQ("no rows at start", world_view_locs(w, rows, 0), 0);
    uint32_t v0 = world_view_loc_version(w);
    uint8_t turned = (uint8_t)((l.shape_angle & ~3u) | ((l.shape_angle + 1) & 3u));
    world_loc_change(w, l.src, l.def, l.tile, turned, 0);
    CHECK("version moves", world_view_loc_version(w) != v0);
    n = world_view_locs(w, rows, 2);
    ASSERT_INT_EQ("two rows", n, 2);
    CHECK("HIDE names the static placement by cache id", rows[0].kind == WORLD_VIEW_LOC_HIDE && rows[0].loc_id == S.loc_def_cache_id[l.def] &&
          rows[0].x == osrs_world_tile_x(l.tile) && rows[0].shape_angle == l.shape_angle);
    CHECK("ADD names the new placement", rows[1].kind == WORLD_VIEW_LOC_ADD && rows[1].shape_angle == turned);
    WorldLoc d = world_loc_find(w, l.tile, l.def, turned);
    world_loc_change(w, d.src, l.def, l.tile, l.shape_angle, 0);
    ASSERT_INT_EQ("revert leaves no rows", world_view_locs(w, rows, 0), 0);
    world_loc_change(w, l.src, WORLD_NONE16, l.tile, l.shape_angle, 0);
    CHECK("a deletion fits one row", world_view_locs(w, rows, 1) == 1 && rows[0].kind == WORLD_VIEW_LOC_HIDE);
    world_loc_add(w, l.def, l.tile, turned, 0);
    CHECK("an independent addition fits the remaining row", world_view_locs(w, rows, 2) == 2 &&
          rows[0].kind == WORLD_VIEW_LOC_HIDE && rows[1].kind == WORLD_VIEW_LOC_ADD && rows[1].shape_angle == turned);
    world_destroy(w);
}

static void test_transforms(void) {
    printf("transforms: in-range var picks its variant, anything else the default (last); varbit reads its bit range\n");
    ASSERT_INT_EQ("var 0", world_multi_variant(0, 4), 0);
    ASSERT_INT_EQ("var 2 of 4", world_multi_variant(2, 4), 2);
    ASSERT_INT_EQ("var 3 of 4 is the default slot", world_multi_variant(3, 4), 3);
    ASSERT_INT_EQ("var 9 falls back to the default", world_multi_variant(9, 4), 3);
    ASSERT_INT_EQ("negative falls back to the default", world_multi_variant(-1, 4), 3);
    ASSERT_INT_EQ("bits 4..7", world_varbit_value((WorldVarbit){0, 4, 7}, 0x0000AB50), 5);
    ASSERT_INT_EQ("whole word", world_varbit_value((WorldVarbit){0, 0, 31}, -1), -1);
}

/* Seq requests keep the newest WORLD_VIEW_SEQS in cycle order: a newer request pushes the oldest out, an older one than all of a full
   list is the one dropped, a request between others lands in place after the same cycle's. */
static void test_seq_requests(void) {
    printf("seq requests: cycle order, the newest four kept\n");
    WorldViewActor v;
    memset(&v, 0, sizeof(v));
    for (uint32_t t = 10; t < 14; t++) world_view_seq(&v, (int32_t)t, t);
    world_view_seq(&v, 14, 14);
    CHECK("a newer request pushes the oldest out", v.seq_n == 4 && v.seq_cycle[0] == 11 && v.seq[3] == 14 && v.seq_cycle[3] == 14);
    world_view_seq(&v, -1, 5);
    CHECK("a request older than a full list is dropped, the newest stays", v.seq_n == 4 && v.seq_cycle[0] == 11 && v.seq[3] == 14);
    world_view_seq(&v, 99, 12);
    CHECK("a request between lands after the same cycle's", v.seq_cycle[0] == 12 && v.seq[0] == 12 && v.seq[1] == 99 && v.seq[2] == 13 && v.seq[3] == 14);
}

/* The client's projectile, stepped every client cycle, reaches the target exactly at its last cycle, from a launch offset and slope. */
static void test_projectile_lands(void) {
    printf("projectile: lands on the target at cycle_end\n");
    OsrsProjectile p = {0};
    for (int cycle = 100; cycle <= 160; cycle++) osrs_projectile_step(&p, 64, 64, -172, 64 + 5 * 128, 64 - 3 * 128, -124, 64, 16, 160, cycle, 1);
    CHECK("lands on x, y and z", fabs(p.x - (64 + 5 * 128)) < 1e-6 && fabs(p.y - (64 - 3 * 128)) < 1e-6 && fabs(p.z + 124) < 1e-6);
}

/* A spell that missed: the cast seq, a projectile ending delay + length + step * distance cycles after the cast, the splash on the
   target when it lands, and no hitsplat or health bar for its 0 hit. */
static void test_spell_splash(void) {
    printf("spell splash: cast seq, projectile timing, splash spotanim, no hitsplat\n");
    int rows_ok = 1;
    for (uint32_t r = 0; r < SKILL_ROW_COUNT; r++)
        rows_ok &= (SKILL_ROWS[r].kind == SKILL_ROW_SPELL && SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_COMBAT) == (osrs_spell_gfx(r) != NULL);
    CHECK("graphics for exactly the combat spell rows", rows_ok);
    World* w = world_create(&S, 1, 1);
    WorldScratch* sc = world_scratch_create();
    WorldInput in[1] = {0};
    world_agent_place(w, 0, 3258, 3275, 0);
    for (int t = 0; t < 2; t++) world_step(w, sc, in);
    uint32_t i = 0;
    while (!world_npc_active(w, i) || w->npcs[i].plane || w->npcs[i].size != 1 || w->npcs[i].mode == WORLD_NPC_DEAD) i++;
    const WorldNpc* n = &w->npcs[i];
    world_agent_place(w, 0, n->x - 4, n->y, 0);
    WorldViewMemory* m = malloc(sizeof(WorldViewMemory));
    world_view_memory_init(m, w);
    const OsrsSpellGfx* g = &OSRS_SPELL_GFX[0];
    w->tick = 10, w->combat_event_n = 0;
    world_combat_event_landing(w, 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPLASH, g->row, 0, w->tick + 3);
    world_view_tick_end(m, w);
    uint32_t end = (uint32_t)(g->proj.delay + g->proj.length + g->proj.step * 4);
    CHECK("one projectile from the caster's tile at the npc", m->proj_n == 1 && m->proj[0].src == WORLD_VIEW_NO_ID && m->proj[0].dst == (WORLD_ENTITY_NPC | i));
    CHECK("launch after the projanim delay, land at its end", m->proj[0].start == 300 + (uint32_t)g->proj.delay && m->proj[0].end == 300 + end);
    CHECK("the cast seq at the cast", m->agent[0].seq_n == 1 && m->agent[0].seq[0] == g->seq && m->agent[0].seq_cycle[0] == 300);
    CHECK("the launch spotanim on the caster", m->agent[0].spot[0].spot == g->launch + 1 && m->agent[0].spot[0].height == g->launch_height);
    CHECK("the splash on the npc when it lands", m->npc[i].spot[0].spot == OSRS_SPOT_SPLASH + 1 && m->npc[i].spot[0].delay == end);
    w->tick = 13, w->combat_event_n = 0;
    world_combat_event(w, WORLD_EVENT_HIT, 0, WORLD_ENTITY_NPC | i, 0, WORLD_SWING_WEAPON, 0, 0);
    world_view_tick_end(m, w);
    CHECK("no hitsplat, no health bar", !m->npc[i].splat[0].cycle && !m->npc[i].bar_cycle && !m->splash_n);
    w->tick = 30, w->combat_event_n = 0;
    world_view_tick_end(m, w);
    ASSERT_INT_EQ("the landed projectile is gone", m->proj_n, 0);
    world_view_memory_free(m);
    free(m);
    world_scratch_destroy(sc);
    world_destroy(w);
}

static void test_worn(const void* ctx, uint32_t a, uint16_t out[WORLD_WORN_SLOTS]) {
    memcpy(out, ((const World*)ctx)->agents[a].worn.obj, sizeof(uint16_t) * WORLD_WORN_SLOTS);
}

static void test_switch_observer(void) {
    printf("private NPCs: switching observer on the same tick shows only that player's ghost\n");
    World* w = world_create(&S, 1, 3);
    for (uint32_t i = 0; i < 3; i++) world_agent_place(w, i, 3222, 3218, 0);
    uint32_t tile = osrs_world_pack_tile(3223, 3218, 0);
    uint32_t ghosts[2];
    for (uint32_t i = 0; i < 2; i++) ghosts[i] = world_npc_spawn_owned(w, i, 922, tile);
    WorldViewMemory m;
    world_view_memory_init(&m, w);
    WorldViewWorn worn = {test_worn, w};
    WorldViewEntity out[16];
    for (uint32_t observer = 0; observer < 3; observer++) {
        int n = world_view_fill_at(w, &m, &worn, observer, 3223, 3218, 0, 0, out, 16);
        int seen = 0;
        for (int k = 0; k < n; k++) {
            if (out[k].kind != WORLD_VIEW_NPC || out[k].npc != 922) continue;
            CHECK("only the owner's copy is visible", observer < 2 && out[k].id == (WORLD_VIEW_ID_NPC | ghosts[observer]));
            seen++;
        }
        ASSERT_INT_EQ("owners see one ghost, bystanders none", seen, observer < 2);
    }
    world_view_memory_free(&m);
    world_destroy(w);
}

static void test_combat_visuals(void) {
    printf("combat visuals: spec launch/travel/impact, no-travel spell, shield/weapon defend, boss npc gfx\n");
    World* w = world_create(&S, 1, 1);
    WorldScratch* sc = world_scratch_create();
    WorldInput in[1] = {0};
    world_agent_place(w, 0, 3258, 3275, 0);
    for (int t = 0; t < 2; t++) world_step(w, sc, in);
    uint32_t i = 0;
    while (!world_npc_active(w, i) || w->npcs[i].plane || w->npcs[i].size != 1 || w->npcs[i].mode == WORLD_NPC_DEAD) i++;
    const WorldNpc* n = &w->npcs[i];
    world_agent_place(w, 0, n->x - 4, n->y, 0);
    WorldViewMemory* m = malloc(sizeof(WorldViewMemory));
    world_view_memory_init(m, w);

    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 27690;
    w->tick = 10, w->combat_event_n = 0;
    world_combat_event_landing(w, 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPEC, 0, 0, w->tick + 1);
    world_view_tick_end(m, w);
    CHECK("voidwaker spec emits seq 11275, launch 2834, impact 2363, no projectile",
          m->agent[0].seq[0] == 11275 && m->agent[0].spot[1].spot == 2834 + 1 && m->npc[i].spot[0].spot == 2363 + 1 && !m->proj_n);

    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 19481;
    w->tick = 20, w->combat_event_n = 0;
    world_combat_event_landing(w, 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPEC, 0, 0, w->tick + 2);
    world_view_tick_end(m, w);
    const OsrsSpecGfx* bal = osrs_spec_gfx(19481);
    uint32_t bal_end = (uint32_t)(bal->proj.delay + bal->proj.length + bal->proj.step * 4);
    CHECK("heavy ballista spec emits launch 344, projectile 182, impact 183 at landing",
          m->agent[0].spot[1].spot == 344 + 1 && m->proj_n == 1 && m->proj[0].spot == 182 && m->npc[i].spot[0].spot == 183 + 1 &&
              m->npc[i].spot[0].delay == bal_end);

    m->proj_n = 0;
    uint16_t barrage = 0;
    for (int k = 0; k < OSRS_SPELL_GFX_COUNT; k++)
        if (OSRS_SPELL_GFX[k].impact == 369) barrage = OSRS_SPELL_GFX[k].row;
    w->tick = 30, w->combat_event_n = 0;
    world_combat_event_landing(w, 0, WORLD_ENTITY_NPC | i, WORLD_SWING_SPELL, barrage, 0, w->tick + 3);
    world_view_tick_end(m, w);
    CHECK("ice barrage skips OSRS_SPOT_NONE projectile and still schedules impact 369",
          !m->proj_n && m->npc[i].spot[0].spot == 369 + 1 && m->npc[i].spot[0].delay > 0);

    w->agents[0].worn.obj[OSRS_WEARPOS_LEFT_HAND] = 1185;
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 4587;
    CHECK("shield defend seq beats weapon defend seq", world_view_defend_seq(w, 0) == 1156);
    w->agents[0].worn.obj[OSRS_WEARPOS_LEFT_HAND] = OSRS_OBJ_NONE;
    CHECK("dragon scimitar defend seq filled from block_anims", world_view_defend_seq(w, 0) == 388);

    const OsrsNpcAttackGfx* ce = osrs_npc_attack_gfx(2054);
    const OsrsNpcAttackGfx* sw = osrs_npc_attack_gfx(2217);
    const OsrsNpcAttackGfx* gr = osrs_npc_attack_gfx(2215);
    CHECK("boss and enriched minion npc gfx present",
          ce && ce->launch == 556 && ce->travel == 557 && ce->impact == 558 && sw && sw->launch == 1216 && sw->impact == 1218 && gr &&
              gr->launch == 1203 && gr->travel == 1202);

    w->agents[0].c.prayers = 1u << OSRS_PRAYER_PROTECT_FROM_MELEE;
    w->agents[0].c.skull_until = w->tick + 100;
    w->agents[0].c.toxin = WORLD_TOXIN_POISON;
    world_view_tick_begin(m, w);
    w->tick = 40, w->combat_event_n = 0;
    world_combat_event(w, WORLD_EVENT_HIT, 0, 0, 4, WORLD_SWING_NPC, 0, 0);
    world_view_tick_end(m, w);
    w->agents[0].c.toxin = WORLD_TOXIN_VENOM;
    world_view_tick_begin(m, w);
    w->tick = 41, w->combat_event_n = 0;
    world_combat_event(w, WORLD_EVENT_HIT, 0, 0, 6, WORLD_SWING_NPC, 0, 0);
    world_view_tick_end(m, w);
    WorldViewEntity ents[64];
    WorldViewWorn worn = {test_worn, w};
    int ne = world_view_fill(w, m, &worn, 0, 8, ents, 64);
    const WorldViewEntity* self = NULL;
    for (int k = 0; k < ne; k++)
        if (ents[k].kind == WORLD_VIEW_PLAYER && ents[k].id == 0) self = &ents[k];
    CHECK("overhead prayer, skull, poison and venom splats populate on player view",
          self && self->overhead_prayer == 0 && self->skulled == 1 &&
              self->splat[0].kind == WORLD_SPLAT_POISON && self->splat[1].kind == WORLD_SPLAT_VENOM);

    world_view_tick_begin(m, w);
    w->tick = 50, w->combat_event_n = 0;
    w->combat.npc[i].hp = 50;
    world_out_hit(w, 0, WORLD_HIT_NPC, i, w->tick, 2);
    world_out_hit_mark_max(w, 0, 1);
    world_out_hit(w, 0, WORLD_HIT_NPC, i, w->tick, 1);
    world_out_hit_mark_max(w, 0, 0);
    world_combat_npc_phase(w);
    world_view_tick_end(m, w);
    CHECK("max hit emits WORLD_SPLAT_MAX and non-max emits WORLD_SPLAT_NORMAL through hit queue",
          w->combat_event_n == 2 && w->combat_events[0].is_max == 1 && w->combat_events[1].is_max == 0 &&
              m->npc[i].splat[0].kind == WORLD_SPLAT_MAX && m->npc[i].splat[0].value == 2 &&
              m->npc[i].splat[1].kind == WORLD_SPLAT_NORMAL && m->npc[i].splat[1].value == 1);

    world_view_tick_begin(m, w);
    w->tick = 51, w->combat_event_n = 0;
    world_combat_event_hit(w, 0, WORLD_ENTITY_NPC | i, 0, WORLD_SWING_WEAPON, 1);
    world_view_tick_end(m, w);
    CHECK("zero damage never emits WORLD_SPLAT_MAX",
          w->combat_event_n == 1 && w->combat_events[0].is_max == 0 && m->npc[i].splat[2].kind == WORLD_SPLAT_NORMAL);

    world_view_memory_free(m);
    free(m);
    world_scratch_destroy(sc);
    world_destroy(w);
}

int main(void) {
    test_seq_requests();
    test_projectile_lands();
    S = osrs_world_open(osrs_world_bin_path());
    test_pile();
    test_world_compatibility();
    test_loc_rows();
    test_transforms();
    test_spell_splash();
    test_switch_observer();
    test_combat_visuals();
    return osrs_test_summary();
}
