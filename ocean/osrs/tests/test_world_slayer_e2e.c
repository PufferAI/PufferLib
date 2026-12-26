/* Slayer end to end through the osrs_world env's action heads (every class checked against the mask). One fresh account with Attack,
   Strength, Defence, Hitpoints and Prayer at 99 and a rune scimitar, Slayer 1. Setup only places the agent next to the next master or
   task monster; every assignment and attack is a PRIMARY class chosen from the observation:
   - a crawling hand (Slayer 5) refuses an attack at Slayer 1: "You need a higher Slayer level" and no damage
   - Turael's Assignment gives a weighted task of his table within its amount range; the obs shows the task's npc row and kills left and
     marks the task monsters in the NPC records; each task kill gives the def's Slayer xp, a non-task kill none
   - Turael tasks until Slayer 10, each completion advancing the streak with 0 points (wiki Slayer reward point)
   - Mazchna (combat 20) at a streak of 5+ pays his 6 points (x5 on a 10th task)
   - a crawling hand takes damage at Slayer 10
   - Turael replaces a Vannaka task he would not give and resets the streak, or refuses one he would give */
#include "ocean/osrs/tests/world_heads_fixture.h"

static int task_rule_ok(void) {
    const WorldSlayer* s = &AG->slayer;
    if (!s->task) return 0;
    const WorldSlayerMaster* m = &WORLD_SLAYER_MASTERS[s->master - 1];
    for (int k = m->first; k < m->first + m->count; k++)
        if (WORLD_SLAYER_ASSIGNS[k].task == s->task) return s->count >= WORLD_SLAYER_ASSIGNS[k].min && s->count <= WORLD_SLAYER_ASSIGNS[k].max;
    return 0;
}

static int obs_task_ok(void) {
    const uint8_t* r = obs() + WOBS_SLAYER_AT;
    const WorldSlayer* s = &AG->slayer;
    if (!s->task) return !r[0] && !r[1] && !r[2] && !r[3];
    return r[0] + 256 * r[1] == WORLD_ENV_NPC_ROW_OF_ID[WORLD_SLAYER_TASKS[s->task].rep_npc] && r[2] == wobs_qty8(s->count);
}

/** Assignment op at master npc id: places the agent by its spawn and clicks the class; 1 when the class was legal. */
static int assignment(uint16_t npc) {
    uint32_t i = spawn_of(npc);
    place_by_npc(i);
    int m = world_slayer_master_of(npc);
    int c = npc_class(i, WORLD_SLAYER_MASTERS[m].op);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 20);
    tick();
    return 1;
}

static uint32_t bad[256];
static int n_bad;

/** The nearest targetable static spawn whose kill counts for the task, not yet found unkillable. */
static uint32_t task_spawn(void) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint16_t def = W->combat.npc[i].def;
        const WorldNpc* n = &W->npcs[i];
        if (def == WORLD_NONE16 || !OSRS_NPC_DEFS[def].attack_op || !world_npc_targetable(n) || !world_slayer_member(AG->slayer.task, def)) continue;
        int skip = 0;
        for (int b = 0; b < n_bad; b++) skip |= bad[b] == i;
        int d = cheb(n->x, n->y, AG->p.x, AG->p.y) + (n->plane != AG->plane) * 64;
        if (!skip && d < best_d) best = i, best_d = d;
    }
    return best;
}

static int marked(uint32_t i) {
    for (int k = 0; k < OA->n_npc; k++)
        if (OA->npc[k].idx == i) return obs()[WOBS_NPC_AT + k * WOBS_NPC_BYTES + 6] == 255;
    return -1;
}

static int kills_done, xp_exact, marks_ok, unmarked_ok;

/** Kills task monsters until the task ends; 0 when no killable member is left. */
static int do_task(void) {
    while (AG->slayer.task) {
        uint32_t i = task_spawn();
        if (i == WORLD_NONE32) return 0;
        AG->p.current[OSRS_SKILL_HITPOINTS] = 250;
        AG->c.toxin = 0;
        place_by_npc(i);
        int mark = marked(i) == 1;
        uint32_t def = W->combat.npc[i].def, x0 = xp(OSRS_SKILL_SLAYER);
        uint16_t c0 = AG->slayer.count;
        if (!kill_npc(i, 400)) {
            if (n_bad == 256) return 0;
            bad[n_bad++] = i;
            continue;
        }
        tick();
        kills_done++;
        marks_ok += mark;
        uint16_t c1 = AG->slayer.task ? AG->slayer.count : 0;
        xp_exact += c0 - c1 == 1 && xp(OSRS_SKILL_SLAYER) - x0 == WORLD_SLAYER_DEF_XP[def];
        if (!obs_task_ok()) return 0;
    }
    return 1;
}

static uint32_t crawling_hand(void) {
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint16_t def = W->combat.npc[i].def;
        if (def != WORLD_NONE16 && WORLD_SLAYER_DEF_LEVEL[def] == 5 && !strcmp(OSRS_NPC_DEF_NAMES[def][0], "Crawling Hand")) return i;
    }
    world_abort("slayer e2e: no crawling hand spawn");
    return WORLD_NONE32;
}

/** An attack class on spawn i, n ticks: 1 when it took damage; *refused set when "You need a higher Slayer level" printed. */
static int attack_lands(uint32_t i, int n, int* refused) {
    place_by_npc(i);
    uint16_t hp = world_npc_hp(W, i);
    *refused = 0;
    int c = npc_class(i, OSRS_NPC_DEFS[W->combat.npc[i].def].attack_op);
    if (c) act[WHEAD_PRIMARY] = c;
    for (int t = 0; t < n; t++) {
        tick();
        *refused |= AG->message == WORLD_MSG_LEVEL_TOO_LOW;
        if (world_npc_hp(W, i) < hp || !world_npc_targetable(&W->npcs[i])) return 1;
    }
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    const OsrsSkill combat[] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_HITPOINTS, OSRS_SKILL_PRAYER};
    for (int k = 0; k < 5; k++) world_skill_set_level(&AG->p, combat[k], 99);
    tick();
    uint16_t scimitar = obj_named("rune_scimitar");
    CHECK(osrs_obj_inv_add(&AG->inv, scimitar, 1), "scimitar fits");
    CHECK(equip(scimitar), "rune scimitar wielded");
    CHECK(AG->p.base[OSRS_SKILL_SLAYER] == 1 && !AG->slayer.task && obs_task_ok(), "fresh account: Slayer 1, no task, a zero slayer record");

    uint32_t hand = crawling_hand();
    place_by_npc(hand);
    uint8_t hand_op = OSRS_NPC_DEFS[W->combat.npc[hand].def].attack_op;
    int masked = !npc_class(hand, hand_op);
    uint16_t hand_hp = world_npc_hp(W, hand);
    WorldInput direct = {.click = WORLD_CLICK_NPC, .handle = hand, .op = hand_op};
    int refused = 0, landed = 0;
    for (int t = 0; t < 12; t++) {
        world_step(W, E->scratch[0], &direct);
        direct = (WorldInput){0};
        refused |= AG->message == WORLD_MSG_LEVEL_TOO_LOW;
        landed |= world_npc_hp(W, hand) < hand_hp || !world_npc_targetable(&W->npcs[hand]);
    }
    wobs_index(W, E->obs);
    wobs_invalidate(E->obs, 0);
    tick();
    report("level gate", masked && !landed && refused && AG->ix.kind == WORLD_TARGET_NONE,
           "a crawling hand (Slayer 5) at Slayer 1: masked in obs, direct click refused with the Slayer message, no damage, the interaction ended");

    uint16_t turael = WORLD_SLAYER_MASTERS[0].npc[0];
    int tasks = 0, rules = 0, obs_ok = 0, streak_ok = 0;
    while (AG->p.base[OSRS_SKILL_SLAYER] < 10 && tasks < 40) {
        if (!assignment(turael)) break;
        tasks++;
        rules += task_rule_ok() && AG->slayer.master == 1;
        obs_ok += obs_task_ok();
        uint16_t streak = AG->slayer.streak;
        printf("  task %d: %u x %s (cache task %u)\n", tasks, AG->slayer.count, OSRS_NPC_DEF_NAMES[osrs_npc_def_index(WORLD_SLAYER_TASKS[AG->slayer.task].rep_npc)][0],
               WORLD_SLAYER_TASKS[AG->slayer.task].cache_id);
        if (!do_task()) {
            printf("  no killable member left (%d unkillable spawns)\n", n_bad);
            break;
        }
        streak_ok += AG->slayer.streak == streak + 1 && AG->slayer.points == 0 && !AG->slayer.task;
    }
    report("Turael tasks", AG->p.base[OSRS_SKILL_SLAYER] >= 10 && rules == tasks && obs_ok == tasks && streak_ok == tasks,
           "%d tasks, %d kills (%d with exact def xp, %d marked in the NPC records), Slayer %d (%.1f xp), streak %u, points %u", tasks, kills_done,
           xp_exact, marks_ok, AG->p.base[OSRS_SKILL_SLAYER], xp(OSRS_SKILL_SLAYER) / 10.0, AG->slayer.streak, AG->slayer.points);
    CHECK(xp_exact == kills_done && marks_ok == kills_done, "every task kill gives exactly its def's slayer xp and was marked in the obs");

    uint32_t x0 = xp(OSRS_SKILL_SLAYER);
    uint32_t man = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && man == WORLD_NONE32; i++) {
        uint16_t def = W->combat.npc[i].def;
        if (def != WORLD_NONE16 && !strcmp(OSRS_NPC_DEF_NAMES[def][0], "Man") && world_npc_targetable(&W->npcs[i])) man = i;
    }
    place_by_npc(man);
    unmarked_ok = marked(man) == 0;
    report("off task", kill_npc(man, 200) && xp(OSRS_SKILL_SLAYER) == x0 && unmarked_ok, "a man killed without a task: no Slayer xp, not marked");

    int hand_hit = attack_lands(hand, 40, &refused);
    report("level reached", hand_hit && !refused, "the crawling hand takes damage at Slayer %d", AG->p.base[OSRS_SKILL_SLAYER]);
    UNTIL(!world_npc_targetable(&W->npcs[hand]) || AG->ix.kind == WORLD_TARGET_NONE, 200);

    uint16_t mazchna = WORLD_SLAYER_MASTERS[1].npc[0];
    while (AG->slayer.streak < 4) {
        assignment(turael);
        if (!do_task()) break;
    }
    uint16_t streak = AG->slayer.streak;
    int got = assignment(mazchna) && task_rule_ok() && AG->slayer.master == 2;
    int done = got && do_task();
    uint32_t want = world_slayer_points(6, streak + 1u);
    report("Mazchna points", done && AG->slayer.streak == streak + 1 && AG->slayer.points == want && want >= 6,
           "streak %u -> %u, points %u (want %u)", streak, AG->slayer.streak, AG->slayer.points, want);

    uint16_t vannaka = WORLD_SLAYER_MASTERS[2].npc[0];
    got = assignment(vannaka) && task_rule_ok() && AG->slayer.master == 3;
    uint8_t vtask = AG->slayer.task;
    int own = 0;
    for (int k = WORLD_SLAYER_MASTERS[0].first; k < WORLD_SLAYER_MASTERS[0].first + WORLD_SLAYER_MASTERS[0].count; k++) own |= WORLD_SLAYER_ASSIGNS[k].task == vtask;
    uint16_t before = AG->slayer.streak;
    assignment(turael);
    int swap_ok = own ? AG->slayer.task == vtask && AG->slayer.master == 3 && AG->slayer.streak == before
                      : AG->slayer.master == 1 && task_rule_ok() && AG->slayer.streak == 0;
    report("Turael swap", got && swap_ok && before > 0, "Vannaka task %u (%s Turael's list): %s, streak %u -> %u", WORLD_SLAYER_TASKS[vtask].cache_id,
           own ? "in" : "not in", own ? "kept" : "replaced", before, AG->slayer.streak);

    uint16_t nosepeg = obj_named("slayer_nosepeg"), helm = obj_named("slayer_helm"), mirror = obj_named("slayer_mirror_shield");
    int spectre = -1, gazer = -1;
    for (int d = 0; d < OSRS_NPC_DEF_COUNT; d++) {
        const WorldSlayerGear* g = &WORLD_SLAYER_GEAR[WORLD_SLAYER_DEF_GEAR[d]];
        if (spectre < 0 && WORLD_SLAYER_DEF_GEAR[d] && g->obj == nosepeg) spectre = d;
        if (gazer < 0 && WORLD_SLAYER_DEF_GEAR[d] && (g->groups & WORLD_SLAYER_MIRROR)) gazer = d;
    }
    WorldAgent bare = *AG;
    osrs_obj_worn_clear(&bare.worn);
    bare.c.aggr_npc = 0, bare.c.pvn_last = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) bare.p.current[s] = 99;
    WorldAgent p = bare;
    WorldSlayerRule r = world_slayer_npc_rule(&p, 1, (uint32_t)spectre, W->tick);
    int open_ok = r.fixed == 14 && r.pierce && p.p.current[OSRS_SKILL_ATTACK] == 20 && p.p.current[OSRS_SKILL_DEFENCE] == 60;
    p = bare, p.worn.obj[OSRS_WEARPOS_HAT] = nosepeg;
    r = world_slayer_npc_rule(&p, 1, (uint32_t)spectre, W->tick);
    int peg_ok = r.fixed < 0 && !r.pierce && p.p.current[OSRS_SKILL_ATTACK] == 99;
    p = bare, p.worn.obj[OSRS_WEARPOS_HAT] = helm;
    r = world_slayer_npc_rule(&p, 1, (uint32_t)spectre, W->tick);
    int helm_ok = r.fixed < 0 && p.p.current[OSRS_SKILL_ATTACK] == 99;
    p = bare;
    world_slayer_npc_rule(&p, 1, (uint32_t)gazer, W->tick);
    int gaze_ok = p.p.current[OSRS_SKILL_ATTACK] < 99;
    p = bare, p.worn.obj[OSRS_WEARPOS_LEFT_HAND] = mirror;
    world_slayer_npc_rule(&p, 1, (uint32_t)gazer, W->tick);
    gaze_ok = gaze_ok && p.p.current[OSRS_SKILL_ATTACK] == 99;
    report("gear rules", spectre >= 0 && gazer >= 0 && open_ok && peg_ok && helm_ok && gaze_ok,
           "aberrant spectre (%s) unprotected: 14 piercing, Attack 99 -> 20, Defence -> 60; a nose peg or a slayer helmet stops it; %s drains"
           " without a mirror shield, not with one", OSRS_NPC_DEF_NAMES[spectre][0], OSRS_NPC_DEF_NAMES[gazer][0]);

    p = bare;
    p.slayer.task = WORLD_SLAYER_DEF_TASK[spectre][0];
    p.worn.obj[OSRS_WEARPOS_HAT] = obj_named("harmless_black_mask");
    int b_mask = world_slayer_boost(&p, (uint32_t)spectre);
    p.worn.obj[OSRS_WEARPOS_HAT] = obj_named("slayer_helm_i");
    int b_imbued = world_slayer_boost(&p, (uint32_t)spectre);
    p.slayer.task = 0;
    int b_off = world_slayer_boost(&p, (uint32_t)spectre);
    report("head boost", b_mask == 1 && b_imbued == 2 && b_off == 0, "on task: black mask melee only, slayer helmet (i) all styles; off task none");

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-16s %-5s evidence\n", "step", "works");
    for (int i = 0; i < n_rows; i++) printf("%-16s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
