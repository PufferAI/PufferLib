/* Achievability goals: every skill to its first milestone from a fresh account, through train(skill, level), which reaches any level of
   any skill through world_drive.h primitives only (tools and inputs from shops, the GE, ground spawns and drops; coins earned in-game).
   Also the quest playthroughs skills need: q_rune_mysteries (Runecraft), q_druidic_ritual (Herblore). */

static int sk_base(OsrsSkill s) { return AG->p.base[s]; }

static int sk_full(void) { return osrs_obj_inv_free_slots(&AG->inv) == 0; }

static uint16_t sk_row_out(const SkillRow* r) { return SKILL_IO[r->io_first + r->in_count].obj; }

/** Drops every held obj junk accepts (INV Drop classes, one per tick). */
static int drop_all(int (*junk)(uint16_t obj)) {
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        uint16_t o = AG->inv.obj[s];
        if (o == OSRS_OBJ_NONE || !junk(o)) continue;
        int iop = obj_verb_iop(o, WORLD_ENV_OBJ_VERB_DROP), c = 1 + s * WOBS_OPS + iop - 1;
        if (!iop || !mask()[WMASK_INV + c]) continue;
        act[WHEAD_INV] = c;
        tick();
    }
    return 1;
}

/* Objs a skill keeps when it banks the rest (sk_keep_listed). */
static OSRS_THREAD_LOCAL uint16_t sk_keep_only[8];
static OSRS_THREAD_LOCAL int sk_n_keep_only;

static int sk_keep_listed(uint16_t o) {
    for (int k = 0; k < sk_n_keep_only; k++)
        if (sk_keep_only[k] == o) return 1;
    return 0;
}

static int sk_ball(uint16_t o) { return o == obj_named("ball_of_wool"); }

/* ---- tools ---- */

/** The tool obj of row r's tool tiers the agent holds or wears, OSRS_OBJ_NONE for none. */
static uint16_t sk_tool_held(const SkillRow* r) {
    for (int i = 0; i < r->tier_count; i++) {
        const SkillTier* t = &SKILL_TIERS[r->tier_first + i];
        if (!(t->cond & SKILL_TIER_TOOL)) continue;
        for (int k = SKILL_GROUP_OFF[t->group]; k < SKILL_GROUP_OFF[t->group + 1]; k++) {
            uint16_t o = SKILL_GROUP_OBJS[k];
            if (held(o)) return o;
            for (int w = 0; w < OSRS_WORN_SLOTS; w++)
                if (AG->worn.obj[w] == o) return o;
        }
    }
    return OSRS_OBJ_NONE;
}

/** Holds a tool for row r: the shop-cheapest tool of a tier the skill level allows when none is held. */
static int sk_tool(const SkillRow* r) {
    if (sk_tool_held(r) != OSRS_OBJ_NONE || !r->tier_count) return 1;
    uint16_t best = OSRS_OBJ_NONE;
    uint32_t best_p = UINT32_MAX;
    for (int i = 0; i < r->tier_count; i++) {
        const SkillTier* t = &SKILL_TIERS[r->tier_first + i];
        if (!(t->cond & SKILL_TIER_TOOL) || t->level > AG->p.current[r->skill]) continue;
        for (int k = SKILL_GROUP_OFF[t->group]; k < SKILL_GROUP_OFF[t->group + 1]; k++)
            if (shop_price(SKILL_GROUP_OBJS[k]) < best_p) best_p = shop_price(SKILL_GROUP_OBJS[k]), best = SKILL_GROUP_OBJS[k];
    }
    if (best == OSRS_OBJ_NONE) return dv_fail("no shop sells a tool for row level %u", r->level);
    return get(best, 1);
}

/* ---- gathering from locs (trees, rocks) ---- */

/** Live static placement of gather row r nearest the agent on its plane, among placements with a route; src WORLD_NONE32 for none. */
/* Gather placements that gave nothing to a click this goal. */
static OSRS_THREAD_LOCAL uint32_t sk_bad_site[64], sk_n_bad_site;

static int sk_site_bad(uint32_t tile) {
    for (uint32_t k = 0; k < sk_n_bad_site && k < 64; k++)
        if (sk_bad_site[k] == tile) return 1;
    return 0;
}

/** The live placement of gather row r outside the desert heat that travel reaches cheapest among the 24 nearest within max_d of the agent
    (its nav cost in *cost); src WORLD_NONE32 for none. */
static WorldLoc sk_site(int r, int max_d, uint32_t* cost) {
    WorldLoc cand[24], best = {.src = WORLD_NONE32};
    int nc = 0, dist[24];
    *cost = UINT32_MAX;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        uint16_t def = W->s->locs[i].def;
        if (W->skill->ix->def_gather[def] != r) continue;
        uint32_t t = loc_tile(i);
        int d = cheb(tx(t), ty(t), AG->p.x, AG->p.y) + (tp(t) != AG->plane) * 64, at = nc < 24 ? nc++ : -1;
        if (d > max_d || world_loc_find(W, t, def, W->s->locs[i].shape_angle).src == WORLD_NONE32 || sk_site_bad(t) || world_desert_hot(tx(t), ty(t), tp(t))) {
            if (at >= 0) nc--;
            continue;
        }
        for (int k = 0; at < 0 && k < 24; k++)
            if (dist[k] > d) at = k;
        if (at >= 0) cand[at] = static_loc(i), dist[at] = d;
    }
    uint32_t goals[24], costs[24];
    for (int k = 0; k < nc; k++) goals[k] = cand[k].tile;
    nav_costs(goals, nc, costs);
    for (int k = 0; k < nc; k++)
        if (costs[k] < *cost) *cost = costs[k], best = cand[k];
    return best;
}

/* The objs held when a gathering session started: everything else it collects is junk once the inventory fills. */
static OSRS_THREAD_LOCAL uint16_t sk_kept[OSRS_INVENTORY_SIZE];

static void sk_keep_now(void) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) sk_kept[i] = AG->inv.obj[i];
}

static int sk_junk(uint16_t o) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (sk_kept[i] == o) return 0;
    return 1;
}

/* Static placements per gather row (built once per process). */
static uint32_t* SK_ROW_SITES;

static void sk_tables(void) {
#pragma omp critical(achieve_skills_tables)
    if (!SK_ROW_SITES) {
        uint32_t* n = (uint32_t*)calloc(SKILL_ROW_COUNT, sizeof(uint32_t));
        for (uint32_t i = 0; i < W->s->loc_count; i++) {
            uint16_t r = W->skill->ix->def_gather[W->s->locs[i].def];
            if (r != WORLD_NONE16) n[r]++;
        }
        SK_ROW_SITES = n;
    }
}

/** The gather loc row of skill s at the highest level <= max_level with at least 8 placements, -1 for none. */
static int sk_best_loc_row(OsrsSkill s, int max_level) {
    sk_tables();
    int best = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind == SKILL_ROW_GATHER_LOC && row->skill == s && row->level <= max_level && SK_ROW_SITES[r] >= 8 &&
            (best < 0 || row->level > SKILL_ROWS[best].level))
            best = r;
    }
    return best;
}

/** Gathers row r at its nearest live placements until done() or the inventory fills (then the outputs are dropped unless keep). */
static int sk_gather_loc(int r, int (*done)(void), int keep) {
    const SkillRow* row = &SKILL_ROWS[r];
    DV_TRY(sk_tool(row));
    sk_keep_now();
    int misses = 0;
    WorldLoc l = {.src = WORLD_NONE32};
    while (!done()) {
        if (sk_full()) {
            if (keep) return 1;
            drop_all(sk_junk);
            if (sk_full()) return dv_fail("inventory full of kept objs");
        }
        rest();
        DV_TRY(sk_tool(row));
        uint32_t cost;
        if (l.src == WORLD_NONE32 || world_loc_find(W, l.tile, l.def, l.shape_angle).src == WORLD_NONE32 || sk_site_bad(l.tile)) l = sk_site(r, 400, &cost);
        if (l.src == WORLD_NONE32) l = sk_site(r, 3200, &cost);
        if (l.src == WORLD_NONE32) return dv_fail("no live placement of %s row level %u", WTEL_SKILL_NAME[row->skill], row->level);
        if ((!loc_class(l, W->skill->ix->def_gather_op[l.def]) || AG->message == WORLD_MSG_CANT_REACH) && !go_loc(l, W->skill->ix->def_gather_op[l.def])) {
            if (++misses > 20) return 0;
            sk_bad_site[sk_n_bad_site++ % 64] = l.tile;
            l.src = WORLD_NONE32;
            continue;
        }
        int c = loc_class(l, W->skill->ix->def_gather_op[l.def]);
        if (!c) {
            if (++misses > 20) return dv_fail("gather loc at %d,%d,%d never in a slot", tx(l.tile), ty(l.tile), tp(l.tile));
            sk_bad_site[sk_n_bad_site++ % 64] = l.tile;
            l.src = WORLD_NONE32;
            tick();
            continue;
        }
        misses = 0;
        click(c);
        uint32_t t0 = W->tick, xp0 = AG->p.xp_tenths[row->skill];
        for (int t = 0; t < 400 && !done() && !sk_full(); t++) {
            if (world_loc_find(W, l.tile, l.def, l.shape_angle).src == WORLD_NONE32) break;
            if (!busy() && W->tick - t0 > 3) break;
            upkeep();
            tick();
        }
        if (AG->p.xp_tenths[row->skill] == xp0 && world_loc_find(W, l.tile, l.def, l.shape_angle).src != WORLD_NONE32 && !sk_full()) {
            sk_site_bad(l.tile);
            sk_bad_site[sk_n_bad_site++ % 64] = l.tile;
        }
    }
    return 1;
}

static OSRS_THREAD_LOCAL OsrsSkill sk_goal_skill;
static OSRS_THREAD_LOCAL int sk_goal_level;
static int sk_reached(void) { return sk_base(sk_goal_skill) >= sk_goal_level; }

static int train_gather_loc(OsrsSkill s, int level) {
    sk_goal_skill = s, sk_goal_level = level;
    while (!sk_reached()) {
        int r = sk_best_loc_row(s, AG->p.current[s]);
        if (r < 0) return dv_fail("no %s row at level %d", WTEL_SKILL_NAME[s], AG->p.current[s]);
        DV_TRY(sk_gather_loc(r, sk_reached, 0));
    }
    return 1;
}

/* ---- fishing ---- */

/** The live fishing spot spawn outside the Wilderness with a cascade row of skill level <= lv catching out nearest the agent among those a
    route reaches, *op its slot. */
static uint32_t sk_spot(uint16_t out, uint8_t* op) {
    const WskIndex* ix = W->skill->ix;
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t s = 0; s < ix->spot_n; s++) {
        uint32_t i = ix->spot_spawn[s];
        const WorldNpc* n = &W->npcs[i];
        int d = cheb(n->x, n->y, AG->p.x, AG->p.y) + (n->plane != AG->plane) * 4096;
        if (d >= best_d || (osrs_world_area(W->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDY_LEVEL)) continue;
        for (uint8_t k = 1; k <= 5; k++) {
            const SkillNpcOp* e = wsk_npc_op(world_npc_type(W, i), k);
            for (int j = 0; e && j < e->count; j++)
                if (SKILL_ROWS[e->row + j].level <= AG->p.current[OSRS_SKILL_FISHING] &&
                    sk_row_out(&SKILL_ROWS[e->row + j]) == out && npc_reach_tile(i) != WORLD_NONE32)
                    best = i, best_d = d, *op = k;
        }
    }
    return best;
}

/** Net fishing at the nearest spot catching out (shrimps, then anchovies; the Holy Lake's karambwanji) until done(), dropping the catch
    when full unless keep. */
static int sk_fish(uint16_t out, int (*done)(void), int keep) {
    DV_TRY(get(obj_named("net"), 1));
    sk_keep_now();
    int moved = 0;
    uint8_t op = 0;
    uint32_t spot = WORLD_NONE32;
    while (!done()) {
        if (sk_full()) {
            if (keep) return 1;
            drop_all(sk_junk);
        }
        rest();
        DV_TRY(get(obj_named("net"), 1));
        int c = spot != WORLD_NONE32 ? npc_class(spot, op) : 0;
        if (!c) {
            spot = sk_spot(out, &op);
            if (spot == WORLD_NONE32) return dv_fail("no %s spot", osrs_obj_gameval_name(out));
            c = npc_class(spot, op);
            if (!c) {
                DV_TRY(go_npc(spot));
                c = npc_class(spot, op);
                for (int k = 0; k < 6 && !c; k++) tick(), c = npc_class(spot, op);
                if (!c && ++moved > 8) return dv_fail("fishing spot %u op %u not in a slot", spot, op);
                if (!c) continue;
            }
        }
        uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_FISHING];
        click(c);
        uint32_t t0 = W->tick;
        for (int t = 0; t < 300 && !done() && !sk_full() && (busy() || W->tick - t0 < 3); t++) {
            upkeep();
            tick();
        }
        if (AG->p.xp_tenths[OSRS_SKILL_FISHING] == xp0 && !done() && !sk_full()) spot = WORLD_NONE32;
    }
    return 1;
}

/* ---- melee, ranged, magic on prey ---- */

/* Prey spawns a fight could not reach this goal. */
static OSRS_THREAD_LOCAL uint32_t sk_unreachable[256], sk_n_unreachable;
/* Spawn tiles of prey the agent died fighting: every spawn within 24 tiles of one is left out for the goal. */
static OSRS_THREAD_LOCAL uint32_t sk_deadly[32], sk_n_deadly;
static OSRS_THREAD_LOCAL int (*sk_prey_ok)(uint32_t);

/* Spawns that would hunt the agent and hit too hard for it (sk_danger_scan), by spawn tile, and the 8x8 cells within 16 tiles of one
   (a bit per plane), so sk_prey checks distances only for prey in such a cell. Rebuilt when the goal, combat level or Hitpoints change. */
static OSRS_THREAD_LOCAL uint32_t *sk_danger, sk_n_danger, sk_danger_cap;
static OSRS_THREAD_LOCAL uint8_t* sk_danger_cell;
static OSRS_THREAD_LOCAL int sk_danger_me, sk_danger_hp;
#define SK_CELL(x, y) ((size_t)((y) >> 3) * 1024 + ((x) >> 3))

static int sk_too_hard(uint32_t i) {
    return OSRS_NPC_DEFS[W->combat.npc[i].def].max_hit * 5 > (AG->p.base[OSRS_SKILL_HITPOINTS] > 5 ? AG->p.base[OSRS_SKILL_HITPOINTS] : 5);
}

/** Collects the spawns that hunt the agent at its combat level (aggressive, inside the level gate) and hit too hard for it. */
static void sk_danger_scan(void) {
    int me = world_combat_level(&AG->p);
    if (sk_danger_me == me && sk_danger_hp == AG->p.base[OSRS_SKILL_HITPOINTS]) return;
    sk_danger_me = me, sk_danger_hp = AG->p.base[OSRS_SKILL_HITPOINTS], sk_n_danger = 0;
    if (!sk_danger_cell) sk_danger_cell = (uint8_t*)malloc(SK_CELL(0, 16384));
    memset(sk_danger_cell, 0, SK_CELL(0, 16384));
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const WorldNpcCombat* c = &W->combat.npc[i];
        if (c->def == WORLD_NONE16 || !(c->flags & WORLD_NPC_HUNTS) || !sk_too_hard(i)) continue;
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
        if (d->hunt_mode != OSRS_NPC_HUNT_ALWAYS && d->combat_level < OSRS_NPC_AGGRESSION_ALWAYS_COMBAT && me > OSRS_NPC_AGGRESSION_LEVEL_MULTIPLIER * d->combat_level) continue;
        if (sk_n_danger == sk_danger_cap) sk_danger = (uint32_t*)realloc(sk_danger, sizeof(uint32_t) * (sk_danger_cap = sk_danger_cap ? sk_danger_cap * 2 : 1024));
        sk_danger[sk_n_danger++] = W->s->npc_spawns[i].tile;
        int x = tx(W->s->npc_spawns[i].tile), y = ty(W->s->npc_spawns[i].tile);
        for (int cx = (x - 16) >> 3; cx <= (x + 16) >> 3; cx++)
            for (int cy = (y - 16) >> 3; cy <= (y + 16) >> 3; cy++) sk_danger_cell[(size_t)cy * 1024 + cx] |= (uint8_t)(1 << tp(W->s->npc_spawns[i].tile));
    }
}

static int sk_prey(uint32_t i) {
    if (sk_too_hard(i) && !sk_prey_ok) return 0;
    sk_danger_scan();
    for (uint32_t k = 0; k < sk_n_unreachable && k < 256; k++)
        if (sk_unreachable[k] == i) return 0;
    const WorldNpc* n = &W->npcs[i];
    for (uint32_t k = 0; k < sk_n_deadly && k < 32; k++)
        if (tp(sk_deadly[k]) == n->plane && cheb(tx(sk_deadly[k]), ty(sk_deadly[k]), n->x, n->y) <= 24) return 0;
    if (sk_danger_cell[SK_CELL(n->x, n->y)] >> n->plane & 1)
        for (uint32_t k = 0; k < sk_n_danger; k++)
            if (tp(sk_danger[k]) == n->plane && cheb(tx(sk_danger[k]), ty(sk_danger[k]), n->x, n->y) <= 16) return 0;
    return !sk_prey_ok || sk_prey_ok(i);
}

/** After a failed fight on prey begun at death tally d0: a death since leaves out the prey's surroundings (sk_deadly), else the prey alone. */
static void sk_ban(uint32_t prey, uint32_t d0) {
    if (W->tally[AI].deaths != d0) {
        dv_note("died fighting npc spawn %u: spawns within 24 tiles of %d,%d left out", prey, tx(W->s->npc_spawns[prey].tile),
                ty(W->s->npc_spawns[prey].tile));
        sk_deadly[sk_n_deadly++ % 32] = W->s->npc_spawns[prey].tile;
    } else
        sk_unreachable[sk_n_unreachable++ % 256] = prey;
    dv_why[0] = 0;
}

/** The combat level the agent fights prey at: its defensive base with the goal skill's offence (Ranged when training Ranged, else melee). */
static int sk_fight_level(void) {
    const WorldPlayer* p = &AG->p;
    int off = sk_goal_skill == OSRS_SKILL_RANGED ? p->base[OSRS_SKILL_RANGED] * 3 / 2 : p->base[OSRS_SKILL_ATTACK] + p->base[OSRS_SKILL_STRENGTH];
    return (10 * (p->base[OSRS_SKILL_DEFENCE] + p->base[OSRS_SKILL_HITPOINTS] + p->base[OSRS_SKILL_PRAYER] / 2) + 13 * off) / 40;
}

/** Kills prey (pick_prey, ok) of combat levels from a ninth to a third of sk_fight_level (at least 1 to 2), nearest first, until done(); loot
    (when loot is not OSRS_OBJ_NONE) taken after each kill when the inventory has room. */
static int sk_hunt_prey(int (*done)(void), int (*ok)(uint32_t), uint16_t loot) {
    while (!done()) {
        rest();
        int me = sk_fight_level(), hi = me / 3 > 2 ? me / 3 : 2;
        sk_prey_ok = ok;
        dv_prey_r = 0;
        uint32_t prey = pick_prey(hi / 3 > 1 ? hi / 3 : 1, hi, sk_prey);
        if (prey == WORLD_NONE32) prey = pick_prey(1, hi * 2, sk_prey);
        dv_prey_r = 3;
        if (prey == WORLD_NONE32) return dv_fail("no prey in combat levels ..%d", hi * 2);
        uint32_t d0 = W->tally[AI].deaths;
        if (!fight(prey, 400)) {
            sk_ban(prey, d0);
            continue;
        }
        if (loot != OSRS_OBJ_NONE && !sk_full()) take(loot, 8), dv_why[0] = 0;
    }
    return 1;
}

static int sk_melee_skill(OsrsSkill s) {
    uint16_t sword = obj_named("bronze_sword"), shield = obj_named("wooden_shield");
    if (held(sword) && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) DV_TRY(wear(sword));
    uint16_t right = AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (held(shield) && AG->worn.obj[OSRS_WEARPOS_LEFT_HAND] == OSRS_OBJ_NONE && (right == OSRS_OBJ_NONE || !osrs_obj_equip_two_handed(osrs_obj_equip(right))))
        DV_TRY(wear(shield));
    int st = s == OSRS_SKILL_ATTACK ? 0 : s == OSRS_SKILL_STRENGTH ? 1 : 3;
    for (int t = 0; t < 20; t++) {
        if (stance(st) || (t >= 10 && stance(2))) return 1;
        tick();
    }
    return dv_fail("no stance for %s in 20 ticks", WTEL_SKILL_NAME[s]);
}

static OSRS_THREAD_LOCAL OsrsSkill sk_melee_now;
static OSRS_THREAD_LOCAL int sk_melee_from;
static int sk_melee_step(void) { return sk_reached() || sk_base(sk_melee_now) != sk_melee_from; }

/** sk_melee_step, or the stance stopped training the melee skill (a death or a new weapon brings another category's saved stance). */
static int sk_melee_style_step(void) {
    FightStyle want = sk_melee_now == OSRS_SKILL_ATTACK ? FIGHT_STYLE_ACCURATE : sk_melee_now == OSRS_SKILL_STRENGTH ? FIGHT_STYLE_AGGRESSIVE : FIGHT_STYLE_DEFENSIVE;
    FightStyle now = world_style(AG).stance;
    return sk_melee_step() || (now != want && now != FIGHT_STYLE_CONTROLLED);
}

/** Attack, Strength or Defence to level, or Hitpoints through the lowest of the three. */
static int train_melee(OsrsSkill s, int level) {
    static const OsrsSkill sk[3] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE};
    sk_goal_skill = s, sk_goal_level = level;
    while (!sk_reached()) {
        OsrsSkill t = s;
        if (s == OSRS_SKILL_ATTACK && sk_base(OSRS_SKILL_STRENGTH) + 5 < sk_base(OSRS_SKILL_ATTACK)) t = OSRS_SKILL_STRENGTH;
        if (s == OSRS_SKILL_HITPOINTS) {
            t = sk[0];
            for (int k = 1; k < 3; k++)
                if (AG->p.base[sk[k]] < AG->p.base[t]) t = sk[k];
        }
        DV_TRY(sk_melee_skill(t));
        sk_melee_now = t, sk_melee_from = sk_base(t);
        DV_TRY(sk_hunt_prey(sk_melee_style_step, NULL, OSRS_OBJ_NONE));
    }
    return 1;
}

/** The produce row of skill with an input of obj at the highest level the skill allows, -1 for none. */
static int sk_produce(OsrsSkill s, uint16_t in, uint16_t fac) {
    int best = -1;
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_PRODUCE || row->skill != s || row->level > AG->p.current[s] || (fac && !(row->facility_mask & fac))) continue;
        int has = 0;
        for (int k = 0; k < row->in_count; k++) has |= SKILL_IO[row->io_first + k].obj == in;
        if (has && (best < 0 || row->level > SKILL_ROWS[best].level)) best = r;
    }
    return best;
}

static int train(OsrsSkill s, int level);

/* ---- facilities ---- */

/** Static placement of a loc whose facility mask shares bits with fac (and not excl), nearest by travel among the 8 nearest that have an op
    tile a route reaches (a range behind a door nothing opens has none). */
static WorldLoc sk_facility(uint16_t fac, uint16_t excl) {
    WorldLoc cand[8], best = {.src = WORLD_NONE32};
    int nc = 0, dist[8];
    uint32_t best_c = UINT32_MAX;
    for (uint32_t i = 0; i < W->s->loc_count; i++) {
        uint16_t f = W->skill->ix->def_facility[W->s->locs[i].def];
        if (!(f & fac) || (f & excl) || sk_site_bad(loc_tile(i))) continue;
        uint32_t t = loc_tile(i);
        int d = cheb(tx(t), ty(t), AG->p.x, AG->p.y) + (tp(t) != AG->plane) * 64, at = nc < 8 ? nc++ : -1;
        for (int j = 0; at < 0 && j < 8; j++)
            if (dist[j] > d) at = j;
        if (at >= 0) cand[at] = static_loc(i), dist[at] = d;
    }
    uint32_t goals[8], costs[8];
    for (int j = 0; j < nc; j++) goals[j] = cand[j].tile;
    nav_costs(goals, nc, costs);
    for (int j = 0; j < nc; j++)
        if (costs[j] < best_c && loc_op_tile(cand[j], 1, SKILL_SIDE_ANY) != WORLD_NONE32) best_c = costs[j], best = cand[j];
    return best;
}

static uint64_t sk_xp_total(void) {
    uint64_t t = 0;
    for (int k = 0; k < OSRS_SKILL_COUNT; k++) t += AG->p.xp_tenths[k];
    return t;
}

/** Waits until neither the inventory nor any xp changes for 12 ticks (a make-All or an automatic make running out). */
static void sk_until_still(void) {
    for (uint64_t last = W->tick, n = (uint64_t)osrs_obj_inv_free_slots(&AG->inv) + sk_xp_total(); W->tick - last < 12;) {
        upkeep();
        tick();
        uint64_t now = (uint64_t)osrs_obj_inv_free_slots(&AG->inv) + sk_xp_total();
        if (now != n) n = now, last = W->tick;
    }
}

/** Makes All of product in the open make-X and waits until it stops. */
static int sk_make_all(uint16_t product) {
    if (!make(product, WE_AMT_ALL)) {
        uint32_t ids[4];
        for (int k = 0; k < 4; k++) ids[k] = wbot_rec_id(obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES);
        return dv_fail("make-X offers no %s (modal %u, records %u %u %u %u)", osrs_obj_gameval_name(product), AG->modal, ids[0], ids[1], ids[2], ids[3]);
    }
    ticks(3);
    sk_until_still();
    return 1;
}

/** Uses obj on the held obj on and makes All of product: through the make-X, or by the recipe's own repeat when it opens none. */
static int sk_use_make(uint16_t obj, uint16_t on, uint16_t product) {
    for (int attempt = 0; attempt < 4; attempt++) {
        if (AG->ix.kind == WORLD_TARGET_NPC && !fight(AG->ix.handle, 400)) dv_why[0] = 0;
        wait_idle(5);
        uint64_t xp0 = sk_xp_total();
        uint32_t made0 = held(product);
        if (!use_on_item(obj, on)) return dv_fail("%s on %s masked", osrs_obj_gameval_name(obj), osrs_obj_gameval_name(on));
        UNTIL(AG->modal == WORLD_MODAL_MAKE || sk_xp_total() != xp0 || held(product) > made0, 8);
        if (AG->modal == WORLD_MODAL_MAKE) return sk_make_all(product);
        if (sk_xp_total() != xp0 || held(product) > made0) {
            sk_until_still();
            return 1;
        }
    }
    return dv_fail("%s on %s made nothing (message %u, ix %u)", osrs_obj_gameval_name(obj), osrs_obj_gameval_name(on), AG->message, AG->ix.kind);
}

/** Travels to facility l, opens it (op 1, or obj use used on it) and makes All of product: through its make-X, or by the facility's
    own repeat when it makes without one. */
static int sk_make_at(WorldLoc l, uint16_t use, uint16_t product) {
    DV_TRY(go_loc(l, use != OSRS_OBJ_NONE ? WORLD_OP_USE : 1));
    wait_idle(10);
    uint64_t xp0 = sk_xp_total();
    uint32_t use0 = use != OSRS_OBJ_NONE ? held(use) : 0, prod0 = held(product);
    for (int k = 0; k < 6 && AG->modal != WORLD_MODAL_MAKE && sk_xp_total() == xp0 && held(product) == prod0 && (use == OSRS_OBJ_NONE || held(use) == use0); k++) {
        if (use != OSRS_OBJ_NONE) {
            if (!use_on_loc(use, l)) tick();
        } else if (!click(loc_any_class(l)))
            tick();
        dv_settle();
        UNTIL(AG->modal == WORLD_MODAL_MAKE || sk_xp_total() != xp0 || held(product) != prod0 || (use != OSRS_OBJ_NONE && held(use) != use0), 8);
    }
    if (AG->modal == WORLD_MODAL_MAKE) return sk_make_all(product);
    if (sk_xp_total() == xp0 && held(product) == prod0 && (use == OSRS_OBJ_NONE || held(use) == use0))
        return dv_fail("facility at %d,%d,%d made nothing (message %u, any class %d, agent at %d,%d,%d)", tx(l.tile), ty(l.tile), tp(l.tile), AG->message,
                       loc_any_class(l), AG->p.x, AG->p.y, AG->plane);
    sk_until_still();
    return 1;
}

/* ---- thieving, firemaking, cooking ---- */

static int train_thieving(int level) {
    sk_goal_skill = OSRS_SKILL_THIEVING, sk_goal_level = level;
    return pickpocket_until(sk_reached);
}

/** The gather loc row yielding out at a level its skill allows whose live placement travel reaches cheapest (within reach tiles), -1 for
    none; sk_row_for looks 400 tiles out, then 3200. */
static int sk_row_for_within(uint16_t out, int reach) {
    int best = -1;
    uint32_t best_c = UINT32_MAX, cost;
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_GATHER_LOC && sk_row_out(&SKILL_ROWS[r]) == out && SKILL_ROWS[r].level <= AG->p.current[SKILL_ROWS[r].skill] &&
            sk_site(r, reach, &cost).src != WORLD_NONE32 && cost < best_c)
            best = r, best_c = cost;
    return best;
}

static int sk_row_for(uint16_t out) {
    int r = sk_row_for_within(out, 400);
    return r >= 0 ? r : sk_row_for_within(out, 3200);
}

/** The log the Firemaking level burns with the highest level whose tree the Woodcutting level chops, its tree row in *tree. */
static uint16_t sk_fm_log_within(int* tree, int reach) {
    const WskIndex* ix = W->skill->ix;
    uint16_t best = OSRS_OBJ_NONE;
    int best_lv = -1;
    sk_tables();
    for (uint32_t i = 0; i < ix->fm_n; i++) {
        const SkillRow* fr = &SKILL_ROWS[ix->fm_row[i]];
        if (fr->level > AG->p.current[OSRS_SKILL_FIREMAKING] || fr->level <= best_lv) continue;
        int r = sk_row_for_within(ix->fm_obj[i], reach);
        if (r >= 0) best = ix->fm_obj[i], best_lv = fr->level, *tree = r;
    }
    return best != OSRS_OBJ_NONE || reach > 400 ? best : sk_fm_log_within(tree, 3200);
}

/** Lights every held log of kind: tinderbox on the logs, a step aside when the tile refuses a fire. */
/** Walks to the nearest open tile outside every SKILL_AREA_NO_FIRE polygon when the agent stands in one. */
static int sk_no_fire_near(int x, int y, int plane) {
    for (int dx = -2; dx <= 2; dx++)
        for (int dy = -2; dy <= 2; dy++)
            if (wsk_area_flags(x + dx, y + dy, plane) & SKILL_AREA_NO_FIRE) return 1;
    return 0;
}

static int sk_leave_no_fire(void) {
    if (!(wsk_area_flags(AG->p.x, AG->p.y, AG->plane) & SKILL_AREA_NO_FIRE)) return 1;
    uint32_t path[256], cost;
    int tries = 0;
    for (int r = 3; r < 120 && tries < 6; r++)
        for (int dx = -r; dx <= r && tries < 6; dx++)
            for (int dy = -r; dy <= r && tries < 6; dy += (dx == -r || dx == r) ? 1 : 2 * r) {
                int x = AG->p.x + dx, y = AG->p.y + dy;
                if (!osrs_world_step(W->s, (uint32_t)x, (uint32_t)y, (uint32_t)AG->plane) || !comp(tile_of(x, y, AG->plane)) || sk_no_fire_near(x, y, AG->plane) ||
                    nav_route(tile_of(x, y, AG->plane), path, 256, &cost) < 0)
                    continue;
                dv_note("leaving a no-fire area for %d,%d", x, y);
                tries++;
                if (go(x, y, AG->plane, 0)) return 1;
                dv_why[0] = 0;
            }
    return dv_fail("no tile 2 clear of the no-fire area reached within 120");
}

/** Walks to the nearest open tile at least 2 away holding no fire or other centrepiece, the ring growing with the refusals so far. */
static int sk_fire_tile(int refused) {
    uint32_t c0 = comp(tile_of(AG->p.x, AG->p.y, AG->plane));
    for (int r = 2 + refused / 3; r < 40; r++)
        for (int dx = -r; dx <= r; dx++)
            for (int dy = -r; dy <= r; dy += (dx == -r || dx == r) ? 1 : 2 * r) {
                int x = AG->p.x + dx, y = AG->p.y + dy;
                uint32_t t = tile_of(x, y, AG->plane);
                if (!osrs_world_step(W->s, (uint32_t)x, (uint32_t)y, (uint32_t)AG->plane) || (c0 && comp(t) != c0) || world_tile_has_centrepiece(W, t) ||
                    (world_flags(W, (uint32_t)x, (uint32_t)y, AG->plane) & OSRS_WORLD_FLOOR_BLOCKED))
                    continue;
                return walk_to(x, y, AG->plane, 0);
            }
    return dv_fail("no open tile to light a fire on within 40");
}

static int sk_burn(uint16_t log) {
    uint16_t tinderbox = obj_named("tinderbox");
    DV_TRY(get(tinderbox, 1));
    int refused = 0;
    while (held(log)) {
        DV_TRY(sk_leave_no_fire());
        uint32_t n = held(log), xp0 = AG->p.xp_tenths[OSRS_SKILL_FIREMAKING];
        wait_idle(10);
        if (!use_on_item(tinderbox, log)) {
            if (++refused > 30) return dv_fail("tinderbox on %s masked (tinderbox held %u)", osrs_obj_gameval_name(log), held(tinderbox));
            if (!sk_fire_tile(refused)) dv_why[0] = 0;
            continue;
        }
        UNTIL(held(log) < n || AG->message == WORLD_MSG_CANT_NOW || AG->message == WORLD_MSG_NOTHING_INTERESTING, 40);
        if (held(log) < n && AG->p.xp_tenths[OSRS_SKILL_FIREMAKING] > xp0) {
            refused = 0;
            continue;
        }
        if (held(log) < n) continue;
        if (++refused > 30) return dv_fail("no fire lit (message %u)", AG->message);
        if (!sk_fire_tile(refused)) dv_why[0] = 0;
    }
    return 1;
}

static int sk_full_or_done(void) { return sk_full() || sk_reached(); }

/** The best burnable log the agent can afford in batches of 60 from the scripted seller, OSRS_OBJ_NONE for none. */
static uint16_t sk_fm_bought_log(void) {
    static const char* const logs[] = {"logs", "oak_logs", "willow_logs", "maple_logs", "yew_logs"};
    static const int at[] = {1, 15, 30, 45, 60};
    for (int k = 4; k >= 0; k--) {
        uint16_t o = obj_named(logs[k]), item = wm_item_of_obj(o);
        if (at[k] <= AG->p.base[OSRS_SKILL_FIREMAKING] && item != WM_NO_ITEM &&
            coins() + banked(COINS) >= dv_ge_price(item, 0) * 60)
            return o;
    }
    return OSRS_OBJ_NONE;
}

static int sk_fm_keep(uint16_t o) { return o == COINS || o == obj_named("tinderbox"); }

/** Firemaking to level: GE logs when the agent can pay for them (wiki Firemaking training), else logs cut from the nearest tree. */
static int train_firemaking(int level) {
    sk_goal_skill = OSRS_SKILL_FIREMAKING, sk_goal_level = level;
    while (!sk_reached()) {
        uint16_t bought = sk_fm_bought_log();
        if (bought != OSRS_OBJ_NONE) {
            DV_TRY(get(obj_named("tinderbox"), 1));
            if (!held(bought)) {
                if (osrs_obj_inv_free_slots(&AG->inv) < 20) {
                    DV_TRY(bank_all_but(sk_fm_keep));
                    close_modal();
                }
                DV_TRY(get(bought, (uint32_t)osrs_obj_inv_free_slots(&AG->inv)));
            }
            uint32_t deaths = W->tally[AI].deaths;
            if (!sk_burn(bought)) {
                if (W->tally[AI].deaths == deaths) return 0;
                UNTIL(AG->c.life == WORLD_LIFE_ALIVE, 20);
            }
            dv_why[0] = 0;
            continue;
        }
        int tree = -1;
        uint16_t log = sk_fm_log_within(&tree, 400);
        if (log == OSRS_OBJ_NONE) return dv_fail("no log to burn");
        DV_TRY(get(obj_named("tinderbox"), 1));
        if (!held(log)) {
            OsrsSkill g = sk_goal_skill;
            int gl = sk_goal_level;
            sk_goal_skill = OSRS_SKILL_FIREMAKING, sk_goal_level = 1000;
            DV_TRY(sk_gather_loc(tree, sk_full_or_done, 1));
            sk_goal_skill = g, sk_goal_level = gl;
        }
        uint32_t deaths = W->tally[AI].deaths;
        if (!sk_burn(log)) {
            if (W->tally[AI].deaths == deaths) return 0;
            UNTIL(AG->c.life == WORLD_LIFE_ALIVE, 20);
        }
        dv_why[0] = 0;
    }
    return 1;
}

static uint16_t sk_raw_fish(void) {
    static const char* const raw[] = {"raw_shrimp", "raw_anchovies"};
    for (int i = 0; i < 2; i++)
        if (held(obj_named(raw[i]))) return obj_named(raw[i]);
    return OSRS_OBJ_NONE;
}

/** Cooks every held raw shrimp and anchovy on a range (a fire of the held logs when no range is near). */
static int sk_cook_all(void) {
    for (uint16_t raw; (raw = sk_raw_fish()) != OSRS_OBJ_NONE;) {
        WorldLoc range = sk_facility(SKILL_FACILITY_RANGE | SKILL_FACILITY_FIRE, SKILL_FACILITY_RANGE_LUMBRIDGE);
        if (range.src == WORLD_NONE32) return dv_fail("no range or fire");
        uint32_t n = held(raw);
        int r = sk_produce(OSRS_SKILL_COOKING, raw, SKILL_FACILITY_RANGE | SKILL_FACILITY_FIRE);
        if (r < 0) return dv_fail("no cooking row for %s", osrs_obj_gameval_name(raw));
        DV_TRY(sk_make_at(range, raw, sk_row_out(&SKILL_ROWS[r])));
        dv_note("cooked %u of %u %s: cooking xp %u", n - held(raw), n, osrs_obj_gameval_name(raw), AG->p.xp_tenths[OSRS_SKILL_COOKING]);
        if (held(raw) == n) return dv_fail("cooked nothing");
    }
    return 1;
}

/** A cooked or burnt output of a cooking row. */
static int sk_cooked(uint16_t o) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_PRODUCE && SKILL_ROWS[r].skill == OSRS_SKILL_COOKING && (sk_row_out(&SKILL_ROWS[r]) == o || SKILL_ROWS[r].fail_obj == o)) return 1;
    return 0;
}

static int train_cooking(int level) {
    sk_goal_skill = OSRS_SKILL_COOKING, sk_goal_level = level;
    while (!sk_reached()) {
        if (sk_raw_fish() == OSRS_OBJ_NONE) DV_TRY(sk_fish(obj_named("raw_shrimp"), sk_full, 1));
        DV_TRY(sk_cook_all());
        drop_all(sk_cooked);
    }
    return 1;
}

/* ---- ranged, magic, prayer ---- */

static int sk_ranged_step(void) {
    return sk_melee_step() || AG->worn.count[OSRS_WEARPOS_QUIVER] < 50 || AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != obj_named("shortbow");
}

static int train_ranged(int level) {
    uint16_t bow = obj_named("shortbow"), arrow = obj_named("bronze_arrow");
    sk_goal_skill = OSRS_SKILL_RANGED, sk_goal_level = level;
    while (!sk_reached()) {
        if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != bow) {
            DV_TRY(get(bow, 1));
            DV_TRY(wear(bow));
        }
        if (AG->worn.obj[OSRS_WEARPOS_QUIVER] != arrow || AG->worn.count[OSRS_WEARPOS_QUIVER] < 50) {
            if (held(arrow) < 100) DV_TRY(get(arrow, 150));
            DV_TRY(wear(arrow));
        }
        stance(0);
        sk_melee_now = OSRS_SKILL_RANGED, sk_melee_from = sk_base(OSRS_SKILL_RANGED);
        DV_TRY(sk_hunt_prey(sk_ranged_step, NULL, arrow));
    }
    return 1;
}

/** The standard combat spell of the highest level the Magic level casts. */
/** The elemental combat spell the agent can cast with the least ticks per xp when its runes are bought with pickpocketed coins (5 ticks a
    cast, a coin a tick, half the max hit landing as 2 xp a point). */
static int sk_strike(void) {
    int best = -1;
    double best_score = 1e30;
    for (int b = 0; b < WOBS_SPELLS; b++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][b];
        if (r == SKILL_NONE16) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->type != SKILL_SPELL_COMBAT || sp->element == SKILL_NONE8 || SKILL_ROWS[r].level > AG->p.current[OSRS_SKILL_MAGIC]) continue;
        double cost = 5;
        for (int k = 0; k < SKILL_ROWS[r].in_count; k++) cost += (double)SKILL_IO[SKILL_ROWS[r].io_first + k].qty_min * shop_price(SKILL_IO[SKILL_ROWS[r].io_first + k].obj);
        double score = cost / (SKILL_ROWS[r].xp_tenths / 10.0 + sp->max_hit);
        if (score < best_score) best = b, best_score = score;
    }
    return best;
}

static OSRS_THREAD_LOCAL int sk_spell;

/** Casts book class sk_spell on prey (walked to by go_npc past its gates when out of range) until it dies (seen dying: the kill counts once the death ends) or the step ends (SPELL select, then
    the NPC class casts). */
static int sk_cast_kill(uint32_t i) {
    uint32_t kills = W->tally[AI].kills;
    for (int t = 0, quiet = 0, walked = 0; t < 300 && W->tally[AI].kills == kills; t++) {
        if (!world_npc_targetable(&W->npcs[i])) return W->tally[AI].kills != kills || W->npcs[i].mode == WORLD_NPC_DYING;
        quiet++;
        for (int e = 0; e < W->combat_event_n; e++)
            if (W->combat_events[e].src == (uint32_t)AI && W->combat_events[e].kind == WORLD_EVENT_ATTACK) quiet = 0;
        if (quiet > 40) {
            return dv_fail("can't reach npc spawn %u: no cast in 40 ticks (message %u, sel %u, spell mask %u, npc class %d, busy %d, delay %u, dist %d, ix %u/%u)", i,
                           AG->message, obs()[WOBS_SEL_AT], mask()[WMASK_SPELL + sk_spell + 1], npc_class(i, 1), busy(), AG->delay_state,
                           cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y), AG->ix.kind, AG->ix.handle);
        }
        if (cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y) > 7) DV_TRY(go_npc(i));
        if (obs()[WOBS_SEL_AT] != 255 && !mask()[WMASK_SPELL + sk_spell + 1] && !busy() && AG->delay_state == WORLD_DELAY_NONE) return dv_fail("out of runes");
        if (!busy() && AG->delay_state == WORLD_DELAY_NONE) {
            if (obs()[WOBS_SEL_AT] != 255 && mask()[WMASK_SPELL + sk_spell + 1]) act[WHEAD_SPELL] = sk_spell + 1;
            else if (obs()[WOBS_SEL_AT] == 255 && npc_class(i, 1)) act[WHEAD_PRIMARY] = npc_class(i, 1);
        }
        upkeep();
        tick();
        if (AG->message == WORLD_MSG_TOOL_REQUIRED) return dv_fail("out of runes");
        if (AG->message == WORLD_MSG_CANT_REACH && !walked++) DV_TRY(go_npc(i));
    }
    return W->tally[AI].kills != kills;
}

static int train_magic(int level) {
    if (level > 10) DV_TRY(train(OSRS_SKILL_THIEVING, 25));
    sk_goal_skill = OSRS_SKILL_MAGIC, sk_goal_level = level;
    while (!sk_reached()) {
        sk_spell = sk_strike();
        const SkillRow* r = &SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][sk_spell]];
        for (int k = 0; k < r->in_count; k++) {
            const SkillIo* io = &SKILL_IO[r->io_first + k];
            if (held(io->obj) < io->qty_min * 5 && !get(io->obj, io->qty_min * 300) && !get(io->obj, io->qty_min * 20))
                return dv_why[0] ? 0 : dv_fail("no %s for a strike spell", osrs_obj_gameval_name(io->obj));
        }
        int edible = 0;
        for (int k = 0; k < OSRS_INVENTORY_SIZE; k++) edible += mask()[WMASK_EAT + 1 + k] && !dv_eat_never(AG->inv.obj[k]);
        if (world_combat_level(&AG->p) < 30 && !edible) DV_TRY(get(obj_named("trout"), 5));
        rest();
        int me = world_combat_level(&AG->p), hi = me / 3 > 2 ? me / 3 : 2;
        sk_prey_ok = NULL;
        uint32_t prey = pick_prey(1, hi, sk_prey);
        if (prey == WORLD_NONE32) prey = pick_prey(1, hi * 2, sk_prey);
        if (prey == WORLD_NONE32) return dv_fail("no prey to cast on");
        uint32_t d0 = W->tally[AI].deaths;
        if (!sk_cast_kill(prey)) {
            if (!strncmp(dv_why, "out of runes", 12)) {
                dv_why[0] = 0;
                continue;
            }
            sk_ban(prey, d0);
        }
    }
    return 1;
}

static int train_prayer(int level) {
    uint16_t bones = obj_named("bones");
    sk_goal_skill = OSRS_SKILL_PRAYER, sk_goal_level = level;
    while (!sk_reached()) {
        if (held(bones)) {
            int c = inv_class(bones, 1);
            if (!c) return dv_fail("Bury masked");
            act[WHEAD_INV] = c;
            tick();
            ticks(2);
            continue;
        }
        DV_TRY(sk_melee_skill(OSRS_SKILL_STRENGTH));
        uint32_t kills = W->tally[AI].kills;
        while (W->tally[AI].kills == kills) {
            int me = world_combat_level(&AG->p), hi = me / 3 > 2 ? me / 3 : 2;
            rest();
            sk_prey_ok = NULL;
            uint32_t prey = pick_prey(1, hi, sk_prey);
            if (prey == WORLD_NONE32) return dv_fail("no prey");
            uint32_t d0 = W->tally[AI].deaths;
            if (!fight(prey, 400)) sk_ban(prey, d0);
        }
        take(bones, 8);
        dv_why[0] = 0;
    }
    return 1;
}

static int bank_except(const uint16_t* keep);

/** Prayer to level on bones bought on the GE (the fewest coins per xp, wiki Prayer training) and buried, a bank load at a time. */
static int dt_prayer(int level) {
    uint16_t bones = obj_named("bones");
    while (AG->p.base[OSRS_SKILL_PRAYER] < level) {
        if (!held(bones)) {
            DV_TRY(bank_except(NULL));
            if (!banked(bones)) DV_TRY(get(bones, 2000));
            if (!held(bones)) DV_TRY(bank_withdraw(bones, WE_AMT_ALL));
            close_modal();
        }
        int c = inv_class(bones, 1);
        if (!c) return dv_fail("Bury masked");
        act[WHEAD_INV] = c;
        tick();
        ticks(2);
    }
    return 1;
}

/* ---- fletching, smithing, crafting ---- */

static int train_fletching(int level) {
    uint16_t knife = obj_named("knife"), logs = obj_named("logs");
    sk_goal_skill = OSRS_SKILL_FLETCHING, sk_goal_level = level;
    while (!sk_reached()) {
        DV_TRY(get(knife, 1));
        if (!held(logs)) {
            int r = sk_row_for(logs);
            OsrsSkill g = sk_goal_skill;
            int gl = sk_goal_level;
            sk_goal_level = 1000;
            DV_TRY(sk_gather_loc(r, sk_full_or_done, 1));
            sk_goal_skill = g, sk_goal_level = gl;
        }
        int r = sk_produce(OSRS_SKILL_FLETCHING, logs, 0);
        if (r < 0) return dv_fail("no fletching row on logs");
        if (!held(knife) && sk_full()) drop(logs);
        DV_TRY(get(knife, 1));
        DV_TRY(sk_use_make(knife, logs, sk_row_out(&SKILL_ROWS[r])));
        drop_all(sk_junk);
    }
    return 1;
}

/* ---- smithing, crafting ---- */

/** An anvil product of a bronze bar. */
static int sk_anvil_product(uint16_t o) {
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_PRODUCE && SKILL_ROWS[r].skill == OSRS_SKILL_SMITHING && (SKILL_ROWS[r].facility_mask & SKILL_FACILITY_ANVIL) &&
            sk_row_out(&SKILL_ROWS[r]) == o && o != obj_named("bronze_bar"))
            return 1;
    return 0;
}

static OSRS_THREAD_LOCAL int sk_ores_n;
static OSRS_THREAD_LOCAL uint16_t sk_ore;
static int sk_ores_done(void) { return sk_full() || held(sk_ore) >= (uint32_t)sk_ores_n; }

static int sk_smith_keep(uint16_t o) {
    return o == COINS || o == obj_named("hammer") || o == obj_named("copper_ore") || o == obj_named("tin_ore");
}

/** Mines copper and tin in pairs until the inventory fills (banking all but the hammer and ores first when it is near full), smelts bronze bars at a furnace, smiths the highest-level bronze item the bars
    pay for at an anvil (hammer from a shop). */
static int train_smithing(int level) {
    uint16_t copper = obj_named("copper_ore"), tin = obj_named("tin_ore"), bar = obj_named("bronze_bar"), hammer = obj_named("hammer");
    sk_goal_skill = OSRS_SKILL_SMITHING, sk_goal_level = level;
    while (!sk_reached()) {
        if (!held(bar)) {
            if (osrs_obj_inv_free_slots(&AG->inv) < 20) {
                DV_TRY(bank_all_but(sk_smith_keep));
                close_modal();
            }
            int free = osrs_obj_inv_free_slots(&AG->inv) + (int)held(copper) + (int)held(tin);
            sk_ores_n = free / 2;
            for (int pass = 0; pass < 40 && !sk_full() && (held(copper) < (uint32_t)sk_ores_n || held(tin) < (uint32_t)sk_ores_n); pass++) {
                uint16_t want = held(copper) <= held(tin) ? copper : tin;
                int r = sk_row_for(want);
                if (r < 0) return dv_fail("no rock of %s", osrs_obj_gameval_name(want));
                uint32_t before = held(want);
                OsrsSkill g = sk_goal_skill;
                int gl = sk_goal_level;
                sk_goal_skill = OSRS_SKILL_MINING, sk_goal_level = sk_base(OSRS_SKILL_MINING) + 100;
                sk_ores_n = free / 2, sk_ore = want;
                DV_TRY(sk_gather_loc(r, sk_ores_done, 1));
                sk_goal_skill = g, sk_goal_level = gl;
                if (held(want) == before) break;
            }
            if (!held(copper) || !held(tin)) return dv_fail("mined %u copper and %u tin, no pair to smelt", held(copper), held(tin));
            dv_note("smelting %u copper, %u tin", held(copper), held(tin));
            WorldLoc furnace = sk_facility(SKILL_FACILITY_FURNACE, 0);
            if (furnace.src == WORLD_NONE32) return dv_fail("no furnace");
            DV_TRY(sk_make_at(furnace, OSRS_OBJ_NONE, bar));
            if (!held(bar)) return dv_fail("smelted no bronze");
        }
        DV_TRY(get(hammer, 1));
        WorldLoc anvil = sk_facility(SKILL_FACILITY_ANVIL, 0);
        if (anvil.src == WORLD_NONE32) return dv_fail("no anvil");
        int best = -1;
        for (int r = 0; r < SKILL_ROW_COUNT; r++) {
            const SkillRow* row = &SKILL_ROWS[r];
            if (row->kind != SKILL_ROW_PRODUCE || row->skill != OSRS_SKILL_SMITHING || !(row->facility_mask & SKILL_FACILITY_ANVIL) || row->level > AG->p.current[OSRS_SKILL_SMITHING] ||
                SKILL_IO[row->io_first].obj != bar || SKILL_IO[row->io_first].qty_min > held(bar) || osrs_obj_has(sk_row_out(row), OSRS_OBJ_STACKABLE))
                continue;
            if (best < 0 || row->xp_tenths * SKILL_IO[SKILL_ROWS[best].io_first].qty_min > SKILL_ROWS[best].xp_tenths * SKILL_IO[row->io_first].qty_min) best = r;
        }
        if (best < 0) return dv_fail("no bronze item to smith");
        uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_SMITHING], bars = held(bar);
        if (!sk_make_at(anvil, bar, sk_row_out(&SKILL_ROWS[best])) || AG->p.xp_tenths[OSRS_SKILL_SMITHING] == xp0) {
            dv_note("anvil at %d,%d smithed no %s (level %u) from %u bars at Smithing %d: %s", tx(anvil.tile), ty(anvil.tile), osrs_obj_gameval_name(sk_row_out(&SKILL_ROWS[best])), SKILL_ROWS[best].level, bars, AG->p.current[OSRS_SKILL_SMITHING], dv_why);
            sk_site_bad(anvil.tile);
            sk_bad_site[sk_n_bad_site++ % 64] = anvil.tile;
            dv_why[0] = 0;
        }
        drop_all(sk_anvil_product);
    }
    return 1;
}

/** Shears sheep (shears from a shop) until the inventory is full of wool, spins it on the nearest spinning wheel, drops the balls. */
static int sk_sheep(uint32_t i) { return wso_shear_row(world_npc_type(W, i)) >= 0 && cheb(W->npcs[i].x, W->npcs[i].y, 3200, 3266) <= 40; }

/** Shears sheep (shears from a shop, everything else banked) until the inventory is full of wool, spins it on the nearest spinning
    wheel, banks the balls. */
static int train_crafting(int level) {
    uint16_t shears = obj_named("shears"), wool = obj_named("wool"), ball = obj_named("ball_of_wool");
    sk_goal_skill = OSRS_SKILL_CRAFTING, sk_goal_level = level;
    sk_keep_only[0] = shears, sk_keep_only[1] = COINS, sk_n_keep_only = 2;
    DV_TRY(bank_all_but(sk_keep_listed));
    close_modal();
    int misses = 0;
    while (!sk_reached()) {
        DV_TRY(get(shears, 1));
        while (!sk_full()) {
            rest();
            sk_prey_ok = sk_sheep;
            uint32_t best = WORLD_NONE32;
            int best_d = 1 << 30;
            for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
                int d = cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y);
                if (d < best_d && sk_sheep(i) && sk_prey(i)) best = i, best_d = d;
            }
            if (best == WORLD_NONE32) {
                ticks(10);
                continue;
            }
            int c = go_npc(best) ? npc_class(best, 1) : 0;
            uint32_t w0 = held(wool);
            if (c) click(c), dv_settle();
            misses = held(wool) == w0 ? misses + 1 : 0;
            if (!c || misses >= 3) sk_unreachable[sk_n_unreachable++ % 256] = best, dv_why[0] = 0, misses = 0;
        }
        WorldLoc wheel = sk_facility(SKILL_FACILITY_SPINNING_WHEEL, 0);
        if (wheel.src == WORLD_NONE32) return dv_fail("no spinning wheel");
        DV_TRY(sk_make_at(wheel, OSRS_OBJ_NONE, ball));
        if (held(wool)) return dv_fail("spun no wool");
        drop_all(sk_ball);
    }
    return 1;
}

/* ---- quests skills need ---- */

#define Q_NPC(npc, x, y, plane, ...)                                                   \
    do {                                                                               \
        DV_TRY(NPC_OP(spawn_near(npc, x, y, plane), 1, ##__VA_ARGS__));                \
        dv_note("talked to npc %u: rune mysteries %u", npc, osrs_quest_var_get(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RUNEMYSTERIES].progress)); \
    } while (0)

/** Rune Mysteries: Duke Horacio, Sedridor, Aubury (again for the notes when the package hand-in ends the talk), Sedridor (dialogue of
    test_world_quest.c rune_mysteries). */
static int q_rune_mysteries(void) {
    if (osrs_quest_status(AG->quest, OSRS_QUEST_RUNEMYSTERIES) == OSRS_QUEST_DONE) return 1;
    Q_NPC(815, 3210, 3222, 1, "Have you any quests for me?", "Yes.");
    Q_NPC(5034, 3104, 9571, 0, "Okay, here you are.", "Go ahead.", "Yes, certainly.");
    Q_NPC(2886, 3253, 3401, 0, "I've been sent here with a package for you.", "No, thank you.");
    if (!held(obj_named("research_notes"))) Q_NPC(2886, 3253, 3401, 0, "Anything useful in that package I gave you?", "No, thank you.");
    Q_NPC(5034, 3104, 9571, 0);
    return osrs_quest_status(AG->quest, OSRS_QUEST_RUNEMYSTERIES) == OSRS_QUEST_DONE ? 1 : dv_fail("Rune Mysteries not done");
}

static OSRS_THREAD_LOCAL const char* sk_kill_name;
static int sk_named(uint32_t i) {
    uint16_t def = W->combat.npc[i].def;
    return def != WORLD_NONE16 && !strcmp(OSRS_NPC_DEF_NAMES[def][0], sk_kill_name);
}

/** Kills the nearest NPC named name until obj (its drop) is held. */
static int kill_for(const char* name, uint16_t obj) {
    for (int k = 0; k < 20 && !held(obj); k++) {
        rest();
        sk_kill_name = name, sk_prey_ok = sk_named;
        uint32_t prey = pick_prey(1, 255, sk_prey);
        if (prey == WORLD_NONE32) return dv_fail("no %s to kill", name);
        uint32_t d0 = W->tally[AI].deaths;
        if (!fight(prey, 600)) {
            sk_ban(prey, d0);
            continue;
        }
        if (!take(obj, 10)) dv_why[0] = 0;
    }
    return held(obj) ? 1 : dv_fail("no %s from %s", osrs_obj_gameval_name(obj), name);
}

/** A cowhide tanned from a fresh account (wiki Tanner): a cow killed for its hide, a coin, Ellis's Trade in Al Kharid, one leather from
    the tanning menu. */
static int goal_tan_cowhide(void) {
    uint16_t hide = obj_named("cow_hide"), leather = obj_named("leather");
    DV_TRY(kill_for("Cow", hide));
    DV_TRY(get(COINS, 1));
    int op = 1;
    while (op <= WOBS_OPS && !(wsk_npc_op(3231, (uint8_t)op) && SKILL_ROWS[wsk_npc_op(3231, (uint8_t)op)->row].kind == SKILL_ROW_TAN)) op++;
    DV_TRY(NPC_OP(spawn_near(3231, 3274, 3192, 0), op));
    if (AG->modal != WORLD_MODAL_MAKE) return dv_fail("Ellis's Trade opened no tanning menu (modal %u, message %u)", AG->modal, AG->message);
    if (!make(leather, WE_AMT_1)) return dv_fail("the tanning menu offers no leather");
    UNTIL(held(leather), 4);
    return held(leather) ? 1 : dv_fail("no leather from Ellis");
}

/** Druidic Ritual: Kaqemeex, Sanfew, the four raw meats killed for and dipped in the Cauldron of Thunder, Sanfew, Kaqemeex. A bear is
    level 19 or more: melee is trained to 20 first and 10 trout carried. */
static int q_druidic_ritual(void) {
    if (osrs_quest_status(AG->quest, OSRS_QUEST_DRUIDICRITUAL) == OSRS_QUEST_DONE) return 1;
    static const char* const meat[4] = {"raw_rat_meat", "raw_beef", "raw_bear_meat", "raw_chicken"};
    static const char* const prey[4] = {"Giant rat", "Cow", "Black bear", "Chicken"};
    uint16_t trout = obj_named("trout");
    DV_TRY(train(OSRS_SKILL_ATTACK, 20) && train(OSRS_SKILL_STRENGTH, 20) && train(OSRS_SKILL_DEFENCE, 20) && bank_all_but(NULL));
    DV_TRY(banked(trout) >= 10 ? bank_withdraw_n(trout, 10) : get(trout, 10));
    close_modal();
    Q_NPC(5045, 2925, 3486, 0, "I'm in search of a quest.", "Yes.");
    Q_NPC(5044, 2899, 3429, 1, "I've been sent to help purify the Varrock stone circle.", "Ok, I'll go do that then.");
    static const char* const dipped[4] = {"enchanted_rat_meat", "enchanted_beef", "enchanted_bear_meat", "enchanted_chicken"};
    WorldLoc cauldron = loc_near(2142, 2893, 9831, 0);
    for (int round = 0; round < 6; round++) {
        int left = 0;
        for (int i = 0; i < 4; i++)
            if (!held(obj_named(dipped[i]))) {
                left++;
                DV_TRY(held(obj_named(meat[i])) || kill_for(prey[i], obj_named(meat[i])));
            }
        if (!left) break;
        DV_TRY(go_loc(cauldron, WORLD_OP_USE));
        for (int i = 0; i < 4; i++) {
            if (held(obj_named(dipped[i])) || !held(obj_named(meat[i]))) continue;
            wait_idle(10);
            if (!use_on_loc(obj_named(meat[i]), cauldron)) return dv_fail("%s on the cauldron masked at %d,%d,%d", meat[i], AG->p.x, AG->p.y, AG->plane);
            wait_idle(20);
        }
    }
    Q_NPC(5044, 2899, 3429, 1);
    Q_NPC(5045, 2925, 3486, 0);
    return osrs_quest_status(AG->quest, OSRS_QUEST_DRUIDICRITUAL) == OSRS_QUEST_DONE ? 1 : dv_fail("Druidic Ritual not done");
}

/* ---- herblore, runecraft ---- */

/** Druidic Ritual, then attack potions in batches of up to 9 (as many as the slots dv_make_room can free hold): grimy guams cleaned, guam
    on vial of water, eye of newt on the unfinished potion. */
static int train_herblore(int level) {
    uint16_t vial = obj_named("vial_water");
    if (level > 5) DV_TRY(train(OSRS_SKILL_THIEVING, 25));
    sk_goal_skill = OSRS_SKILL_HERBLORE, sk_goal_level = level;
    DV_TRY(q_druidic_ritual());
    while (!sk_reached()) {
        int cur = AG->p.current[OSRS_SKILL_HERBLORE];
        uint16_t grimy, clean, unf, sec, out;
        int sell = 0;
        if (cur >= 45) {
            grimy = obj_named("unidentified_irit"), clean = obj_named("irit_leaf"), unf = obj_named("iritvial"),
            sec = obj_named("eye_of_newt"), out = obj_named("3dose2attack"), sell = 1;
        } else if (cur >= 26) {
            grimy = obj_named("unidentified_harralander"), clean = obj_named("harralander"), unf = obj_named("harralandervial"),
            sec = obj_named("chocolate_dust"), out = obj_named("3dose1energy"), sell = 1;
        } else {
            grimy = obj_named("unidentified_guam"), clean = obj_named("guam_leaf"), unf = obj_named("guamvial"),
            sec = obj_named("eye_of_newt"), out = obj_named("3dose1attack");
        }
        uint32_t batch = dv_roomy_slots() / 3 < 9 ? dv_roomy_slots() / 3 : 9;
        if (!batch) return dv_fail("no room for a batch of potions");
        DV_TRY(get(grimy, batch) && get(vial, batch) && get(sec, batch));
        while (held(grimy)) {
            int c = inv_class(grimy, 1);
            if (!c) return dv_fail("Clean masked");
            act[WHEAD_INV] = c;
            tick();
            ticks(1);
        }
        if (held(clean) && held(vial)) DV_TRY(sk_use_make(clean, vial, unf));
        if (held(unf) && held(sec) && AG->p.current[OSRS_SKILL_HERBLORE] >= 3) DV_TRY(sk_use_make(sec, unf, out));
        if (sell && held(out)) {
            DV_TRY(ge_offer(out, 0, 1, 0));
            close_modal();
        } else
            drop_all(sk_junk);
    }
    return 1;
}

/** Rune Mysteries, then essence from Aubury's mine (or GE pure essence banked at Falador East for level > 5) crafted at the air altar. */
static int train_runecraft(int level) {
    uint16_t tali = obj_named("air_talisman"), ess = obj_named(level > 5 ? "blankrune_high" : "blankrune");
    sk_goal_skill = OSRS_SKILL_RUNECRAFT, sk_goal_level = level;
    DV_TRY(q_rune_mysteries());
    const SkillRuins* ru = NULL;
    for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++)
        if (SKILL_RUINS[i].talisman == tali) ru = &SKILL_RUINS[i];
    const WsoIndex* ox = W->skill->other->ix;
    if (level > 5) {
        uint32_t need_xp = OSRS_XP_TENTHS_FOR_LEVEL[level] > AG->p.xp_tenths[OSRS_SKILL_RUNECRAFT]
                               ? OSRS_XP_TENTHS_FOR_LEVEL[level] - AG->p.xp_tenths[OSRS_SKILL_RUNECRAFT]
                               : 0;
        uint32_t need_ess = need_xp / 50u + 27u;
        DV_TRY(bank_all_but(NULL));
        close_modal();
        DV_TRY(get(tali, 1) && get(ess, need_ess));
        while (!sk_reached()) {
            if (!held(ess)) {
                DV_TRY(go(3013, 3355, 0, 2));
                DV_TRY(bank_withdraw(ess, WE_AMT_ALL));
                close_modal();
            }
            WorldLoc ruins = loc_near(ru->ruins_loc, 2985, 3292, 0);
            DV_TRY(go(tx(ruins.tile), ty(ruins.tile), 0, 3));
            wait_idle(10);
            if (!use_on_loc(tali, ruins)) return dv_fail("talisman on the ruins masked");
            UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->enter), ty(ru->enter)) <= 3, 20);
            WorldLoc altar = {.src = WORLD_NONE32}, portal = {.src = WORLD_NONE32};
            for (int k = 0; k < OA->n_loc; k++) {
                WorldLoc l = {OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
                if (ox->def_rc[l.def * WSO_RC_ROWS] != WORLD_NONE16) altar = l;
                if (ox->def_portal[l.def] != 0xFF) portal = l;
            }
            if (altar.src == WORLD_NONE32) return dv_fail("no air altar in view at %d,%d", AG->p.x, AG->p.y);
            click(loc_class(altar, ox->def_rc_op[altar.def]));
            UNTIL(!held(ess), 30);
            click(loc_class(portal, ox->def_portal_op[portal.def]));
            UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->exit), ty(ru->exit)) <= 3, 20);
        }
        return 1;
    }
    sk_keep_now();
    while (!sk_reached()) {
        DV_TRY(get(tali, 1));
        if (!held(ess)) {
            uint32_t aub = spawn_near(2886, 3253, 3401, 0);
            int tp = wso_teleporter(2886);
            DV_TRY(go_npc(aub));
            DV_TRY(click(npc_class(aub, (int)SKILL_ESS_TELEPORTERS[tp].op)) || dv_fail("Aubury's Teleport masked"));
            UNTIL(cheb(AG->p.x, AG->p.y, SKILL_ESSENCE_MINE_X, SKILL_ESSENCE_MINE_Y) <= SKILL_ESSENCE_MINE_RADIUS, 20);
            int r = W->skill->ix->def_gather[osrs_world_def_of_cache_id(W->s, 34773)];
            DV_TRY(sk_gather_loc(r, sk_full, 1));
            WorldLoc portal = {.src = WORLD_NONE32};
            for (int k = 0; k < OA->n_loc; k++)
                if (wso_ess_portal(W->s->loc_def_cache_id[OA->loc[k].def])) portal = (WorldLoc){OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
            if (portal.src == WORLD_NONE32) return dv_fail("no essence mine portal in view");
            click(loc_class(portal, 1));
            UNTIL(cheb(AG->p.x, AG->p.y, 3253, 3401) < 30, 40);
        }
        WorldLoc ruins = loc_near(ru->ruins_loc, 2985, 3292, 0);
        DV_TRY(go(tx(ruins.tile), ty(ruins.tile), 0, 3));
        wait_idle(10);
        if (!use_on_loc(tali, ruins)) return dv_fail("talisman on the ruins masked");
        UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->enter), ty(ru->enter)) <= 3, 20);
        WorldLoc altar = {.src = WORLD_NONE32}, portal = {.src = WORLD_NONE32};
        for (int k = 0; k < OA->n_loc; k++) {
            WorldLoc l = {OA->loc[k].src, OA->loc[k].tile, OA->loc[k].def, OA->loc[k].shape_angle};
            if (ox->def_rc[l.def * WSO_RC_ROWS] != WORLD_NONE16) altar = l;
            if (ox->def_portal[l.def] != 0xFF) portal = l;
        }
        if (altar.src == WORLD_NONE32) return dv_fail("no air altar in view at %d,%d", AG->p.x, AG->p.y);
        click(loc_class(altar, ox->def_rc_op[altar.def]));
        UNTIL(!held(ess), 30);
        click(loc_class(portal, ox->def_portal_op[portal.def]));
        UNTIL(cheb(AG->p.x, AG->p.y, tx(ru->exit), ty(ru->exit)) <= 3, 20);
        drop_all(sk_junk);
    }
    return 1;
}

/* ---- agility ---- */

/** Static placement of obstacle row r nearest the agent (other planes far, and one the agent stands on the wrong side of: the Barbarian
    course's three walls share one loc id), for an EDGE move one that owns a shortcut edge (a copy-region placement owns none). */
static WorldLoc sk_obstacle(int r) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30, edge = SKILL_OBSTACLE[SKILL_ROWS[r].aux].move == SKILL_MOVE_EDGE;
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        if (SKILL_NODES[i].row != r || (edge && !wso_agility_edge_count(W->s, SKILL_NODES[i].placement))) continue;
        WorldLoc l = static_loc(SKILL_NODES[i].placement);
        int d = cheb(tx(l.tile), ty(l.tile), AG->p.x, AG->p.y) + (tp(l.tile) != AG->plane) * 1000 +
                !wso_side_ok(SKILL_OBSTACLE[SKILL_ROWS[r].aux].side, AG->p.x, AG->p.y, tx(l.tile), ty(l.tile)) * 500;
        if (d < best_d) best = l, best_d = d;
    }
    return best;
}

/** Op tile of obstacle row r's placement l on its side, over engine edges, else quest edges too (the Barbarian outpost gate), WORLD_NONE32 for
    none. */
static uint32_t sk_obstacle_tile(int r, WorldLoc l) {
    int op = W->skill->other->ix->def_obstacle_op[l.def];
    uint8_t side = SKILL_OBSTACLE[SKILL_ROWS[r].aux].side;
    uint32_t at = loc_op_tile(l, op, side);
    if (at == WORLD_NONE32) nv_explain = 2, at = loc_op_tile(l, op, side), nv_explain = 0;
    return at;
}

/** Clicks obstacle row r after walking onto its op tile on its side (walk) or within 4 of it when it is not in a slot, then waits for the course
    step to move (at most 80 ticks). */
static int sk_obstacle_click(int r, int walk) {
    const WsoAgent* oa = &W->skill->other->agents[AI];
    WorldLoc l = sk_obstacle(r);
    int op = W->skill->other->ix->def_obstacle_op[l.def];
    uint8_t before = oa->course_step;
    if (walk) {
        uint32_t at = sk_obstacle_tile(r, l);
        if (at == WORLD_NONE32) return dv_fail("obstacle row %d: no op tile on its side", r);
        DV_TRY(go(tx(at), ty(at), tp(at), 0));
    } else if (!loc_class(l, op)) DV_TRY(go(tx(l.tile), ty(l.tile), tp(l.tile), 4));
    int c = loc_class(l, op);
    for (int k = 0; k < 6 && !c; k++) tick(), c = loc_class(l, op);
    if (!c) return walk ? dv_fail("obstacle row %d at %d,%d,%d not in a slot", r, tx(l.tile), ty(l.tile), tp(l.tile)) : 1;
    click(c);
    UNTIL(oa->course_step != before && AG->delay_state != WORLD_DELAY_ACTIVE, 80);
    return 1;
}

/** One lap of course: each obstacle from where the agent stands, then from its op tile on its side while the course step did not move (a click
    across the course fence, a failed roll), up to four times; when a fall left no op tile in reach (the Barbarian ledge drops to the ground)
    the obstacle before it is passed again first. */
static int sk_lap(const SkillCourse* course) {
    const WsoAgent* oa = &W->skill->other->agents[AI];
    for (int r = course->row_first; r < course->row_first + course->row_count; r++) {
        rest();
        uint8_t before = oa->course_step;
        for (int attempt = 0; attempt < 4 && oa->course_step == before; attempt++) {
            if (attempt && r > course->row_first && sk_obstacle_tile(r, sk_obstacle(r)) == WORLD_NONE32) DV_TRY(sk_obstacle_click(r - 1, 1));
            DV_TRY(sk_obstacle_click(r, attempt));
        }
        if (oa->course_step == before) return dv_fail("obstacle row %d was not passed", r);
        ticks(1);
    }
    return 1;
}

/** The course of the given Agility level. */
static const SkillCourse* sk_course_at(int level) {
    const SkillCourse* c = SKILL_COURSES;
    while (c->level != level) c++;
    return c;
}

/** One lap of course c paying at least every obstacle's xp and the lap bonus, and exactly a second-skill bonus where the course has one
    (paid only with the lap bonus; an obstacle passed again after a fall pays its xp again). */
static int sk_lap_paid(const SkillCourse* c) {
    uint32_t step_xp = 0, agility = AG->p.xp_tenths[OSRS_SKILL_AGILITY], other = AG->p.xp_tenths[c->bonus2_skill];
    for (int r = c->row_first; r < c->row_first + c->row_count; r++) step_xp += SKILL_ROWS[r].xp_tenths;
    DV_TRY(sk_lap(c));
    uint32_t got = AG->p.xp_tenths[OSRS_SKILL_AGILITY] - agility, got2 = AG->p.xp_tenths[c->bonus2_skill] - other;
    if (got < step_xp + c->bonus_xp_tenths || (c->bonus2_xp_tenths && got2 != c->bonus2_xp_tenths))
        return dv_fail("the lap paid %u Agility and %u %s xp tenths, the course %u and %u", got, got2, WTEL_SKILL_NAME[c->bonus2_skill],
                       step_xp + c->bonus_xp_tenths, c->bonus2_xp_tenths);
    return 1;
}

/** One Gnome Stronghold Agility Course lap from fresh. */
static int goal_gnome_lap(void) { return sk_lap_paid(sk_course_at(1)); }

/** Laps of the highest-level course the Agility level allows (the Gnome Stronghold course from level 1). */
static int train_agility(int level) {
    const WsoIndex* ox = W->skill->other->ix;
    sk_goal_skill = OSRS_SKILL_AGILITY, sk_goal_level = level;
    while (!sk_reached()) {
        const SkillCourse* course = NULL;
        for (size_t c = 0; c < sizeof(SKILL_COURSES) / sizeof(SKILL_COURSES[0]); c++) {
            int on = 1;
            for (int r = SKILL_COURSES[c].row_first; r < SKILL_COURSES[c].row_first + SKILL_COURSES[c].row_count; r++) on &= ox->row_on[r];
            WorldLoc first = sk_obstacle(SKILL_COURSES[c].row_first);
            on = on && loc_op_tile(first, ox->def_obstacle_op[first.def], SKILL_OBSTACLE[SKILL_ROWS[SKILL_COURSES[c].row_first].aux].side) != WORLD_NONE32;
            if (on && SKILL_COURSES[c].level <= AG->p.current[OSRS_SKILL_AGILITY] && (!course || SKILL_COURSES[c].level > course->level))
                course = &SKILL_COURSES[c];
        }
        if (!course) return dv_fail("no agility course");
        DV_TRY(sk_lap(course));
    }
    return 1;
}

/* ---- slayer ---- */

static int sk_on_task(uint32_t i) { return world_slayer_member(AG->slayer.task, W->combat.npc[i].def) && world_slayer_in_area(W, &AG->slayer, i); }

static int gear_up(void);

static int prepare(int level, const char* food, uint32_t n);

static int slayer_entry(int e);

static int food(uint32_t n);

/** Master row of kind with the given combat gate. */
static int sk_master(WorldSlayerKind kind, int combat) {
    int m = 0;
    while (WORLD_SLAYER_MASTERS[m].kind != kind || WORLD_SLAYER_MASTERS[m].combat_level != combat) m++;
    return m;
}

/** Tasks from master m (its Assignment op on its spawn near hx, hy, hp) until done(), each killed out on its nearest reachable members
    (inside a Konar task's area), Home Teleport first when no route leads back to the master (a member past a one-way way); a task whose
    members all stand among spawns that hit too hard or past routes it failed is skipped as a player would: Turael reassigns it (the streak
    back to 0, his easy task done, then back to m), one of his own is cancelled for 30 points, and only without the points is melee
    trained 10 levels on (up to cap) and the routes tried again; a task whose members need a finisher carries up to 10 of it; from Defence
    30 on it carries 8 trout. */
static int slayer_tasks(int m, int hx, int hy, int hp, int cap, int (*done)(void)) {
    OsrsSkill goal_skill = sk_goal_skill;
    int goal_level = sk_goal_level;
    DV_TRY(sk_melee_skill(OSRS_SKILL_STRENGTH));
    while (!done()) {
        if (!AG->slayer.task) {
            uint32_t path[256], cost;
            if (nav_any(tile_of(hx, hy, hp), path, 256, &cost) < 0) DV_TRY(home_teleport());
            DV_TRY(NPC_OP(spawn_near(WORLD_SLAYER_MASTERS[m].npc[0], hx, hy, hp), WORLD_SLAYER_MASTERS[m].op));
            if (!AG->slayer.task) return dv_fail("master %d assigned nothing (message %u)", m, AG->message);
            dv_note("task %u x%u, streak %u, points %u", AG->slayer.task, AG->slayer.count, AG->slayer.streak, AG->slayer.points);
        }
        rest();
        if (AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) {
            DV_TRY(gear_up());
            DV_TRY(sk_melee_skill(OSRS_SKILL_STRENGTH));
        }
        if (AG->p.base[OSRS_SKILL_DEFENCE] >= 30 && !held(obj_named("trout"))) DV_TRY(food(8));
        if (!AG->slayer.task) continue;
        uint8_t fin = WORLD_SLAYER_DEF_FINISH[osrs_npc_def_index(WORLD_SLAYER_TASKS[AG->slayer.task].rep_npc)];
        uint16_t fobj = fin ? WORLD_SLAYER_FINISH_OBJS[WORLD_SLAYER_FINISHERS[fin].first].obj : OSRS_OBJ_NONE;
        if (fin && !held(fobj)) DV_TRY(get(fobj, AG->slayer.count < 10 ? AG->slayer.count : 10));
        if (AG->slayer.task == 8 || AG->slayer.task == 18) {
            if (!held(obj_named("lit_candle"))) {
                DV_TRY(get(obj_named("unlit_candle"), 1) && get(obj_named("tinderbox"), 1));
                DV_TRY(use_on_item(obj_named("tinderbox"), obj_named("unlit_candle")));
                UNTIL(held(obj_named("lit_candle")), 6);
            }
            if (!osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SWAMP_CAVES_ROPED)) {
                WorldLoc hole = loc_near(5947, 3169, 3172, 0);
                DV_TRY(get(obj_named("rope"), 1) && go_loc(hole, WORLD_OP_USE));
                wait_idle(10);
                DV_TRY(use_on_loc(obj_named("rope"), hole));
                UNTIL(osrs_quest_var_get(AG->quest, OSRS_QUEST_VAR_SWAMP_CAVES_ROPED), 8);
            }
        }
        sk_prey_ok = sk_on_task;
        nv_quest_costs = 1;
        uint32_t prey = pick_prey(1, 255, sk_prey);
        nv_quest_costs = 0;
        if (prey == WORLD_NONE32 && coins() < 60) {
            DV_TRY(earn(60));
            if (!AG->slayer.task) continue;
            nv_quest_costs = 1, prey = pick_prey(1, 255, sk_prey), nv_quest_costs = 0;
        }
        int melee = AG->p.base[OSRS_SKILL_DEFENCE], t = sk_master(WORLD_SLAYER_TURAEL, 1), own = 0;
        for (int k = WORLD_SLAYER_MASTERS[t].first; k < WORLD_SLAYER_MASTERS[t].first + WORLD_SLAYER_MASTERS[t].count; k++)
            own |= WORLD_SLAYER_ASSIGNS[k].task == AG->slayer.task;
        if (prey == WORLD_NONE32 && AG->slayer.points >= WORLD_SLAYER_CANCEL_COST) {
            dv_note("task %u has no safe prey at melee %d: cancelled for %d points", AG->slayer.task, melee, WORLD_SLAYER_CANCEL_COST);
            DV_TRY(NPC_OP(spawn_near(WORLD_SLAYER_MASTERS[m].npc[0], hx, hy, hp), WORLD_SLAYER_MASTERS[m].rewards_op));
            if (AG->modal != WORLD_MODAL_SLAYER) return dv_fail("master %d's Rewards opened no interface", m);
            DV_TRY(slayer_entry(WORLD_SLAYER_E_CANCEL));
            close_modal();
            continue;
        }
        if (prey == WORLD_NONE32 && !own) {
            dv_note("task %u has no safe prey at melee %d: Turael reassigns it", AG->slayer.task, melee);
            uint32_t path[256], cost;
            if (nav_any(tile_of(2931, 3536, 0), path, 256, &cost) < 0) DV_TRY(home_teleport());
            DV_TRY(NPC_OP(spawn_near(WORLD_SLAYER_MASTERS[t].npc[0], 2931, 3536, 0), WORLD_SLAYER_MASTERS[t].op));
            continue;
        }
        if (prey == WORLD_NONE32 && melee < cap) {
            dv_note("task %u has no safe prey at melee %d: training on", AG->slayer.task, melee);
            DV_TRY(prepare(melee + 10, NULL, 0));
            nv_n_banned = 0;
            sk_n_deadly = 0, sk_n_unreachable = 0;
            sk_goal_skill = goal_skill, sk_goal_level = goal_level;
            DV_TRY(sk_melee_skill(OSRS_SKILL_STRENGTH));
            continue;
        }
        if (prey == WORLD_NONE32) return dv_fail("no reachable npc of task %u (%s)", AG->slayer.task, OSRS_NPC_DEF_NAMES[osrs_npc_def_index(WORLD_SLAYER_TASKS[AG->slayer.task].rep_npc)][0]);
        uint32_t d0 = W->tally[AI].deaths;
        if (!fight(prey, 600)) sk_ban(prey, d0);
    }
    return 1;
}

/** Turael's tasks (Burthorpe) with melee 20 to the Slayer level. */
static int train_slayer(int level) {
    DV_TRY(train(OSRS_SKILL_ATTACK, 20) && train(OSRS_SKILL_STRENGTH, 20) && train(OSRS_SKILL_DEFENCE, 20));
    sk_goal_skill = OSRS_SKILL_SLAYER, sk_goal_level = level;
    return slayer_tasks(sk_master(WORLD_SLAYER_TURAEL, 1), 2931, 3536, 0, 70, sk_reached);
}

/* ---- farming ---- */

static OSRS_THREAD_LOCAL uint8_t sk_patch_type;
static int sk_patch(uint32_t i, uint16_t def) {
    (void)i;
    return W->skill->other->ix->farm->def_type[def] == sk_patch_type;
}

static const WfmPatch* sk_patch_state(WorldLoc l) {
    WorldTarget t = {.tile = l.tile, .type = l.def, .kind = WORLD_TARGET_LOC, .shape_angle = l.shape_angle};
    WfmWorld* f = W->skill->other->farm;
    return wfm_touch(W, f, (uint32_t)AI, wfm_patch_of(W, f->ix, &t));
}

static int sk_farm_junk(uint16_t o) {
    return o == obj_named("weeds") || o == obj_named("potato") || o == obj_named("plantpot_empty");
}

/** Potatoes on the allotment nearest Falador's patches (rake, seed dibber, spade and seeds from the farming shops): rakes it, plants 3
    seeds, waits the growth out and harvests, op 1 also clearing a dead crop. */
static int train_farming(int level) {
    sk_goal_skill = OSRS_SKILL_FARMING, sk_goal_level = level;
    if (level >= 15 && AG->p.base[OSRS_SKILL_FARMING] >= 15) {
        static const int TP[4][2] = {{3193, 3231}, {3229, 3459}, {3004, 3373}, {2936, 3438}};
        sk_patch_type = SKILL_PATCH_TREE;
        WorldLoc patches[4];
        for (int k = 0; k < 4; k++) {
            patches[k] = nearest_loc(TP[k][0], TP[k][1], 0, sk_patch);
            if (patches[k].src == WORLD_NONE32) return dv_fail("no tree patch %d", k);
        }
        DV_TRY(get(SKILL_FARM_RAKE, 1) && get(SKILL_FARM_SPADE, 1) && get(SKILL_FARM_SECATEURS, 1));
        uint16_t oak = obj_named("plantpot_oak_sapling"), willow = obj_named("plantpot_willow_sapling"),
                 maple = obj_named("plantpot_maple_sapling"), pot = obj_named("plantpot_empty");
        while (!sk_reached()) {
            uint16_t sap = AG->p.base[OSRS_SKILL_FARMING] >= 45 ? maple : AG->p.base[OSRS_SKILL_FARMING] >= 30 ? willow : oak;
            int all_growing = 1;
            for (int k = 0; k < 4 && !sk_reached(); k++) {
                WorldLoc patch = patches[k];
                for (int iter = 0; iter < 16 && !sk_reached(); iter++) {
                    const WfmPatch* pt = sk_patch_state(patch);
                    if (pt->state == WFM_GROWING) break;
                    all_growing = 0;
                    if (pt->state == WFM_WEEDS && pt->weeds == 0) {
                        if (!held(sap)) {
                            drop_all(sk_farm_junk);
                            if (sap != oak) while (held(oak)) drop(oak);
                            if (sap != willow) while (held(willow)) drop(willow);
                            DV_TRY(get(sap, 4));
                            DV_TRY(get(SKILL_FARM_RAKE, 1) && get(SKILL_FARM_SPADE, 1) && get(SKILL_FARM_SECATEURS, 1));
                            continue;
                        }
                        DV_TRY(go_loc(patch, WORLD_OP_USE));
                        if (sk_patch_state(patch)->weeds) continue;
                        wait_idle(10);
                        if (!use_on_loc(sap, patch)) return dv_fail("sapling on tree patch masked");
                        UNTIL(sk_patch_state(patch)->state == WFM_GROWING, 20);
                        if (held(pot)) drop_all(sk_farm_junk);
                        break;
                    }
                    if (pt->state == WFM_GROWN && (pt->flags & WFM_F_CHECKED)) {
                        if (!held(SKILL_FARM_SPADE)) DV_TRY(get(SKILL_FARM_SPADE, 1));
                        DV_TRY(go_loc(patch, WORLD_OP_USE));
                        wait_idle(10);
                        if (!use_on_loc(SKILL_FARM_SPADE, patch)) return dv_fail("spade on checked tree masked");
                        UNTIL(sk_patch_state(patch)->state == WFM_WEEDS, 20);
                        continue;
                    }
                    if (pt->state == WFM_WEEDS && !held(SKILL_FARM_RAKE)) DV_TRY(get(SKILL_FARM_RAKE, 1));
                    if (pt->state == WFM_DEAD && !held(SKILL_FARM_SPADE)) DV_TRY(get(SKILL_FARM_SPADE, 1));
                    if (pt->state == WFM_DISEASED && !held(SKILL_FARM_SECATEURS)) DV_TRY(get(SKILL_FARM_SECATEURS, 1));
                    DV_TRY(go_loc(patch, 1));
                    int c = loc_class(patch, 1);
                    if (!c) return dv_fail("tree patch op 1 masked (state %u)", pt->state);
                    uint8_t st = pt->state, weeds = pt->weeds, fl = pt->flags;
                    click(c);
                    for (int t = 0, idle = 0;
                         t < 200 && sk_patch_state(patch)->state == st && sk_patch_state(patch)->weeds == weeds &&
                         sk_patch_state(patch)->flags == fl && idle < 6;
                         t++) {
                        idle = busy() || AG->delay_state != WORLD_DELAY_NONE ? 0 : idle + 1;
                        tick();
                    }
                    if (sk_full()) drop_all(sk_farm_junk);
                }
            }
            if (all_growing) {
                for (int t = 0; t < 40000; t++) {
                    int ready = 0;
                    for (int k = 0; k < 4; k++) ready |= sk_patch_state(patches[k])->state != WFM_GROWING;
                    if (ready) break;
                    tick();
                }
            }
        }
        return 1;
    }
    uint16_t seed = obj_named("potato_seed");
    DV_TRY(get(SKILL_FARM_RAKE, 1) && get(SKILL_FARM_DIBBER, 1) && get(SKILL_FARM_SPADE, 1) && get(seed, 3));
    sk_patch_type = SKILL_PATCH_ALLOTMENT;
    WorldLoc patch = nearest_loc(3055, 3307, 0, sk_patch);
    if (patch.src == WORLD_NONE32) return dv_fail("no allotment");
    while (!sk_reached()) {
        const WfmPatch* pt = sk_patch_state(patch);
        dv_note("patch state %u weeds %u stage %u, farming xp %u", pt->state, pt->weeds, pt->stage, AG->p.xp_tenths[OSRS_SKILL_FARMING]);
        if (pt->state == WFM_GROWING) {
            UNTIL(sk_patch_state(patch)->state != WFM_GROWING, 6000);
            continue;
        }
        if (pt->state == WFM_WEEDS && pt->weeds == 0) {
            if (!held(seed)) {
                DV_TRY(get(seed, 15));
                continue;
            }
            DV_TRY(go_loc(patch, WORLD_OP_USE));
            if (sk_patch_state(patch)->weeds) continue;
            wait_idle(10);
            if (!use_on_loc(seed, patch)) return dv_fail("seed on the allotment masked");
            UNTIL(sk_patch_state(patch)->state == WFM_GROWING, 20);
            if (sk_patch_state(patch)->state != WFM_GROWING && !sk_patch_state(patch)->weeds)
                return dv_fail("potatoes not planted on a raked allotment (message %u)", AG->message);
            continue;
        }
        DV_TRY(go_loc(patch, 1));
        int c = loc_class(patch, 1);
        if (!c) return dv_fail("allotment op 1 masked (state %u)", pt->state);
        uint8_t st = pt->state, weeds = pt->weeds;
        click(c);
        for (int t = 0, idle = 0; t < 200 && sk_patch_state(patch)->state == st && sk_patch_state(patch)->weeds == weeds && idle < 6; t++) {
            idle = busy() || AG->delay_state != WORLD_DELAY_NONE ? 0 : idle + 1;
            tick();
        }
        if (sk_full()) drop_all(sk_farm_junk);
    }
    return 1;
}

/* ---- hunter ---- */

/** Bird snares (from a shop) laid beside the level-1 birds nearest where the first snare was bought, caught birds checked, failed snares
    picked up and relaid. */
static int train_hunter(int level) {
    const WhtIndex* hx = W->skill->other->ix->hunt;
    sk_goal_skill = OSRS_SKILL_HUNTER, sk_goal_level = level;
    int k = -1, row = -1;
    for (int r = 0; r < SKILL_ROW_COUNT && row < 0; r++)
        if (SKILL_ROWS[r].kind == SKILL_ROW_TRAP && SKILL_ROWS[r].level == 1 && W->skill->other->ix->row_on[r]) row = r, k = wht_trap_kind(SKILL_HUNT[SKILL_ROWS[r].aux].trap_obj);
    if (k < 0) return dv_fail("no level-1 trap row");
    uint16_t snare = SKILL_TRAPS[k].obj;
    if (!held(snare)) DV_TRY(get(snare, 1));
    uint32_t best = WORLD_NONE32, path[256], cost, best_c = UINT32_MAX;
    for (uint32_t c = 0; c < hx->creature_n[k]; c++)
        if (hx->creatures[k][c].row == row && nav_route(W->s->npc_spawns[hx->creatures[k][c].spawn].tile, path, 256, &cost) >= 0 && cost < best_c)
            best = hx->creatures[k][c].spawn, best_c = cost;
    if (best == WORLD_NONE32) return dv_fail("no reachable level-1 hunter creature");
    WhtWorld* h = W->skill->other->hunt;
    uint32_t st = W->s->npc_spawns[best].tile, tile = WORLD_NONE32, lay = WORLD_NONE32;
    while (!sk_reached()) {
        int i = tile == WORLD_NONE32 ? -1 : wht_find(h, tile);
        if (i >= 0 && (h->traps[i].state == WHT_CAUGHT || h->traps[i].state == WHT_FAILED)) {
            int c = loc_class((WorldLoc){h->traps[i].src, tile, hx->def[k][h->traps[i].state == WHT_CAUGHT ? WHT_LOC_CAUGHT : WHT_LOC_FAILED], WHT_SHAPE_ANGLE}, 1);
            if (!c) return dv_fail("trap at %d,%d not in a slot", tx(tile), ty(tile));
            click(c);
            UNTIL(wht_find(h, tile) < 0, 20);
            tile = WORLD_NONE32;
            drop_all(sk_junk);
            continue;
        }
        if (i >= 0) {
            upkeep();
            tick();
            continue;
        }
        if (!held(snare)) {
            if (obj_take_class(snare)) {
                take(snare, 10);
                continue;
            }
            uint8_t op;
            if (shop_with(snare, &op, 0, 1) == WORLD_NONE32) DV_TRY(get(snare, 1));
            for (int k = 0; k < 4 && !held(snare); k++)
                if (earn(shop_price(snare) + 20)) shop_buy(snare, 1);
            if (!held(snare)) return dv_fail("no snare bought in 4 tries");
        }
        if (lay == WORLD_NONE32) {
            uint32_t here = nv_comp_here(), path2[256], cost2;
            for (int d = 1; d <= 6 && lay == WORLD_NONE32; d++)
                for (int dx = -d; dx <= d && lay == WORLD_NONE32; dx++)
                    for (int dy = -d; dy <= d && lay == WORLD_NONE32; dy++) {
                        uint32_t t = tile_of(tx(st) + dx, ty(st) + dy, tp(st)), c = comp(t);
                        int n2 = c && !world_tile_has_loc(W, t) ? nav_route(t, path2, 256, &cost2) : -1;
                        if (n2 >= 0 && nv_super[c] == (n2 ? nv_super[edges[path2[n2 - 1]].to] : nv_super[here])) lay = t;
                    }
            if (lay == WORLD_NONE32) return dv_fail("no tile to lay a snare near the creature at %d,%d", tx(st), ty(st));
        }
        DV_TRY(go(tx(lay), ty(lay), tp(lay), 0));
        wait_idle(10);
        if (!held(snare)) continue;
        sk_keep_now();
        tile = tile_of(AG->p.x, AG->p.y, AG->plane);
        DV_TRY(inv_op(snare, 1));
        UNTIL(!held(snare), 10);
        if (held(snare)) {
            tile = WORLD_NONE32;
            for (int c = WACT_WALK + (int)(W->tick % 200); c < WACT_FAR; c++)
                if (mask()[WMASK_PRIMARY + c]) {
                    click(c);
                    break;
                }
            wait_idle(10);
        }
    }
    return 1;
}

/* ---- construction ---- */

/** The house loc (a loc delta in the agent's house) of cache id. */
static int sk_house_loc(uint32_t cache, WorldLoc* out) {
    for (uint32_t d = 0; d < W->loc_delta_used; d++)
        if (W->loc_deltas[d].tile != WORLD_NONE32 && wcn_house_of(W->s, osrs_world_tile_x(W->loc_deltas[d].tile), osrs_world_tile_y(W->loc_deltas[d].tile)) == (uint32_t)AI &&
            W->s->loc_def_cache_id[W->loc_deltas[d].def] == cache) {
            *out = (WorldLoc){d | WORLD_LOC_DELTA_BIT, W->loc_deltas[d].tile, W->loc_deltas[d].def, W->loc_deltas[d].shape_angle};
            return 1;
        }
    return 0;
}

static int sk_exit_house(void) {
    WorldLoc ex;
    if (!sk_house_loc(WCN_LOC_EXIT_PORTAL, &ex)) return 1;
    if (!loc_class(ex, 1)) DV_TRY(walk_to(tx(ex.tile), ty(ex.tile), tp(ex.tile), 1));
    click(loc_class(ex, 1));
    UNTIL(!sk_house_loc(WCN_LOC_EXIT_PORTAL, &ex), 40);
    return !sk_house_loc(WCN_LOC_EXIT_PORTAL, &ex) ? 1 : dv_fail("exit portal did not leave house");
}

/** The starter house from an estate agent (coins pickpocketed), planks from the sawmill (logs chopped, Buy-plank), a saw and nails from
    its shop, a hammer, then crude wooden chairs built on the parlour's chair space through the Rimmington portal's Build mode,
    removed and built again. */
static int train_construction(int level) {
    uint16_t logs = WCN_PLANKS[0].logs, plank = WCN_PLANKS[0].plank;
    DV_TRY(train(OSRS_SKILL_THIEVING, 25));
    sk_goal_skill = OSRS_SKILL_CONSTRUCTION, sk_goal_level = level;
    if (!wcn_owns_house(W, (uint32_t)AI)) {
        DV_TRY(earn(1100));
        DV_TRY(NPC_OP(spawn_near(WCN_NPC_ESTATE_AGENT, 3240, 3475, 0), 1, "How can I get a house?", "Yes please!"));
        if (!wcn_owns_house(W, (uint32_t)AI)) return dv_fail("no house bought (coins %u)", coins());
    }
    DV_TRY(get(WCN_OBJ_HAMMER, 1) && get(WCN_OBJ_SAW, 1) && get(WCN_NAILS[3].obj, 30));
    while (!sk_reached()) {
        if (!held(WCN_OBJ_HAMMER) || !held(WCN_OBJ_SAW) || held(plank) < 2 || held(WCN_NAILS[3].obj) < 4) {
            DV_TRY(sk_exit_house());
            if (!held(WCN_OBJ_HAMMER)) DV_TRY(get(WCN_OBJ_HAMMER, 1));
            if (!held(WCN_OBJ_SAW)) DV_TRY(get(WCN_OBJ_SAW, 1));
            if (held(WCN_NAILS[3].obj) < 4) DV_TRY(get(WCN_NAILS[3].obj, 60));
            if (held(plank) < 2) {
                DV_TRY(earn(WCN_PLANKS[0].price * 24 + 10));
                if (held(logs) < 6) {
                    int r = sk_row_for(logs);
                    OsrsSkill g = sk_goal_skill;
                    int gl = sk_goal_level;
                    sk_goal_skill = OSRS_SKILL_CONSTRUCTION, sk_goal_level = 1000;
                    DV_TRY(sk_gather_loc(r, sk_full_or_done, 1));
                    sk_goal_skill = g, sk_goal_level = gl;
                }
                uint32_t mill = spawn_near(WCN_NPC_SAWMILL, 3302, 3491, 0);
                DV_TRY(go_npc(mill));
                for (int k = 0; k < 4 && AG->modal != WORLD_MODAL_BUILD; k++) click(npc_class(mill, 3)), dv_settle();
                if (AG->modal != WORLD_MODAL_BUILD || !mask()[WMASK_IFACE + WIF_WIN]) return dv_fail("Buy-plank opened no menu");
                act[WHEAD_IFACE] = WIF_WIN, act[WHEAD_COUNT] = WE_AMT_ALL + 1;
                tick();
                close_modal();
                if (held(plank) < 2) return dv_fail("no planks bought (logs %u, coins %u)", held(logs), coins());
            }
            continue;
        }
        WorldLoc portal = static_loc(0);
        for (uint32_t i = 0; i < W->s->loc_count; i++)
            if (W->s->locs[i].def == W->con->ix->portal_def) portal = static_loc(i);
        WorldLoc space;
        if (!sk_house_loc(4515, &space) && !sk_house_loc(6752, &space)) {
            DV_TRY(go_loc(portal, 3));
            click(loc_class(portal, 3));
            UNTIL(sk_house_loc(4515, &space) || sk_house_loc(6752, &space), 40);
        }
        if (sk_house_loc(6752, &space)) {
            if (!loc_class(space, 5)) DV_TRY(walk_to(tx(space.tile), ty(space.tile), tp(space.tile), 1));
            for (int k = 0; k < 4 && AG->modal != WORLD_MODAL_BUILD; k++) {
                wait_idle(10);
                click(loc_class(space, 5));
                UNTIL(AG->modal == WORLD_MODAL_BUILD, 10);
            }
            if (AG->modal != WORLD_MODAL_BUILD || !mask()[WMASK_IFACE + WIF_WIN + WCN_CONFIRM_YES]) return dv_fail("Remove on the chair asked no confirmation");
            act[WHEAD_IFACE] = WIF_WIN + WCN_CONFIRM_YES;
            UNTIL(sk_house_loc(4515, &space), 20);
        }
        if (!sk_house_loc(4515, &space)) return dv_fail("no chair space in the house");
        if (!loc_class(space, 5)) DV_TRY(walk_to(tx(space.tile), ty(space.tile), tp(space.tile), 1));
        uint32_t xp0 = AG->p.xp_tenths[OSRS_SKILL_CONSTRUCTION];
        for (int k = 0; k < 4 && AG->modal != WORLD_MODAL_BUILD; k++) {
            wait_idle(10);
            click(loc_class(space, 5));
            UNTIL(AG->modal == WORLD_MODAL_BUILD, 15);
        }
        if (AG->modal != WORLD_MODAL_BUILD || !mask()[WMASK_IFACE + WIF_WIN])
            return dv_fail("chair space opened no furniture menu (modal %u win0 %u msg %u ham %u saw %u pl %u nl %u)", AG->modal,
                           mask()[WMASK_IFACE + WIF_WIN], AG->message, held(WCN_OBJ_HAMMER), held(WCN_OBJ_SAW), held(plank), held(WCN_NAILS[3].obj));
        act[WHEAD_IFACE] = WIF_WIN;
        tick();
        UNTIL(AG->p.xp_tenths[OSRS_SKILL_CONSTRUCTION] != xp0, 12);
        if (AG->p.xp_tenths[OSRS_SKILL_CONSTRUCTION] == xp0) return dv_fail("no chair built (planks %u)", held(plank));
    }
    return sk_exit_house();
}

/* ---- dispatch ---- */

static int train_skill(OsrsSkill s, int level);

/** Trains skill s to level (base) from wherever the account stands; nested calls (a quest a skill needs) keep the caller's goal. */
static int train(OsrsSkill s, int level) {
    if (sk_base(s) >= level) return 1;
    OsrsSkill gs = sk_goal_skill;
    int gl = sk_goal_level;
    dv_note("train %s to %d", WTEL_SKILL_NAME[s], level);
    int ok = train_skill(s, level);
    sk_goal_skill = gs, sk_goal_level = gl;
    return ok;
}

static int train_skill(OsrsSkill s, int level) {
    switch (s) {
        case OSRS_SKILL_ATTACK:
        case OSRS_SKILL_STRENGTH:
        case OSRS_SKILL_DEFENCE:
        case OSRS_SKILL_HITPOINTS: return train_melee(s, level);
        case OSRS_SKILL_WOODCUTTING:
        case OSRS_SKILL_MINING: return train_gather_loc(s, level);
        case OSRS_SKILL_THIEVING: return train_thieving(level);
        case OSRS_SKILL_FIREMAKING: return train_firemaking(level);
        case OSRS_SKILL_COOKING: return train_cooking(level);
        case OSRS_SKILL_RANGED: return train_ranged(level);
        case OSRS_SKILL_MAGIC: return train_magic(level);
        case OSRS_SKILL_PRAYER: return train_prayer(level);
        case OSRS_SKILL_FLETCHING: return train_fletching(level);
        case OSRS_SKILL_SMITHING: return train_smithing(level);
        case OSRS_SKILL_CRAFTING: return train_crafting(level);
        case OSRS_SKILL_HERBLORE: return train_herblore(level);
        case OSRS_SKILL_RUNECRAFT: return train_runecraft(level);
        case OSRS_SKILL_AGILITY: return train_agility(level);
        case OSRS_SKILL_SLAYER: return train_slayer(level);
        case OSRS_SKILL_FARMING: return train_farming(level);
        case OSRS_SKILL_HUNTER: return train_hunter(level);
        case OSRS_SKILL_CONSTRUCTION: return train_construction(level);
        case OSRS_SKILL_FISHING:
            sk_goal_skill = s, sk_goal_level = level;
            return sk_fish(obj_named("raw_shrimp"), sk_reached, 0);
        default: return dv_fail("train: %s not built", WTEL_SKILL_NAME[s]);
    }
}

#define SKILL_GOAL(fn, skill, lv) \
    static int fn(void) { return train(skill, lv); }

SKILL_GOAL(goal_attack, OSRS_SKILL_ATTACK, 5)
SKILL_GOAL(goal_strength, OSRS_SKILL_STRENGTH, 5)
SKILL_GOAL(goal_defence, OSRS_SKILL_DEFENCE, 5)
SKILL_GOAL(goal_hitpoints, OSRS_SKILL_HITPOINTS, 12)
SKILL_GOAL(goal_woodcutting, OSRS_SKILL_WOODCUTTING, 5)
SKILL_GOAL(goal_mining, OSRS_SKILL_MINING, 5)
SKILL_GOAL(goal_fishing, OSRS_SKILL_FISHING, 5)
SKILL_GOAL(goal_thieving, OSRS_SKILL_THIEVING, 5)
SKILL_GOAL(goal_firemaking, OSRS_SKILL_FIREMAKING, 5)
SKILL_GOAL(goal_cooking, OSRS_SKILL_COOKING, 5)
SKILL_GOAL(goal_ranged, OSRS_SKILL_RANGED, 5)
SKILL_GOAL(goal_magic, OSRS_SKILL_MAGIC, 5)
SKILL_GOAL(goal_prayer, OSRS_SKILL_PRAYER, 5)
SKILL_GOAL(goal_fletching, OSRS_SKILL_FLETCHING, 5)
SKILL_GOAL(goal_smithing, OSRS_SKILL_SMITHING, 5)
SKILL_GOAL(goal_crafting, OSRS_SKILL_CRAFTING, 5)
SKILL_GOAL(goal_herblore, OSRS_SKILL_HERBLORE, 3)
SKILL_GOAL(goal_runecraft, OSRS_SKILL_RUNECRAFT, 5)
SKILL_GOAL(goal_agility, OSRS_SKILL_AGILITY, 5)
SKILL_GOAL(goal_slayer, OSRS_SKILL_SLAYER, 2)
SKILL_GOAL(goal_farming, OSRS_SKILL_FARMING, 5)
SKILL_GOAL(goal_hunter, OSRS_SKILL_HUNTER, 5)
SKILL_GOAL(goal_construction, OSRS_SKILL_CONSTRUCTION, 2)
SKILL_GOAL(goal_magic_25, OSRS_SKILL_MAGIC, 25)
SKILL_GOAL(goal_magic_50, OSRS_SKILL_MAGIC, 50)
SKILL_GOAL(goal_thieving_53, OSRS_SKILL_THIEVING, 53)
SKILL_GOAL(goal_firemaking_50, OSRS_SKILL_FIREMAKING, 50)
SKILL_GOAL(goal_slayer_10, OSRS_SKILL_SLAYER, 10)
SKILL_GOAL(goal_agility_15, OSRS_SKILL_AGILITY, 15)
SKILL_GOAL(goal_ranged_40, OSRS_SKILL_RANGED, 40)
SKILL_GOAL(goal_herblore_25, OSRS_SKILL_HERBLORE, 25)
SKILL_GOAL(goal_crafting_31, OSRS_SKILL_CRAFTING, 31)
SKILL_GOAL(goal_fletching_10, OSRS_SKILL_FLETCHING, 10)
SKILL_GOAL(goal_smithing_20, OSRS_SKILL_SMITHING, 20)
SKILL_GOAL(goal_attack_30, OSRS_SKILL_ATTACK, 30)
SKILL_GOAL(goal_woodcutting_36, OSRS_SKILL_WOODCUTTING, 36)
SKILL_GOAL(goal_mining_30, OSRS_SKILL_MINING, 30)
SKILL_GOAL(goal_fishing_10, OSRS_SKILL_FISHING, 10)

/* ---- fighting fit ---- */

static const char* const MELEE_TIER[7] = {"bronze", "iron", "steel", "steel", "mithril", "adamant", "rune"};
static const int MELEE_TIER_LEVEL[7] = {1, 1, 5, 10, 20, 30, 40};

/** Wears the best tier of each melee piece the Attack and Defence levels allow (bought through get()) when it beats what is worn; a rune
    platebody only after Dragon Slayer I (wiki). */
static int gear_up(void) {
    static const char* const piece[5] = {"scimitar", "full_helm", "platebody", "platelegs", "kiteshield"};
    for (int p = 0; p < 5; p++) {
        int lv = AG->p.base[p ? OSRS_SKILL_DEFENCE : OSRS_SKILL_ATTACK], best = 0, worn = -1;
        for (int t = 0; t < 7; t++)
            if (MELEE_TIER_LEVEL[t] <= lv && (t < 6 || p != 2 || qdone(OSRS_QUEST_DRAGONSLAYER1))) best = t;
        for (int t = 0; t < 7; t++) {
            char name[48];
            snprintf(name, sizeof(name), "%s_%s", MELEE_TIER[t], piece[p]);
            uint16_t o = obj_named(name);
            for (int k = 0; k < OSRS_WORN_SLOTS; k++)
                if (AG->worn.obj[k] == o) worn = t;
        }
        if (worn >= best) continue;
        char name[48];
        snprintf(name, sizeof(name), "%s_%s", MELEE_TIER[best], piece[p]);
        uint16_t o = obj_named(name);
        if (!get(o, 1) || !wear(o)) dv_note("no %s: %s", name, dv_why), dv_why[0] = 0;
    }
    static const char* const spent[] = {"bronze_sword", "wooden_shield", "iron_scimitar", "steel_scimitar", "black_scimitar", "mithril_scimitar",
                                        "adamant_scimitar"};
    for (size_t k = 0; k < sizeof(spent) / sizeof(spent[0]); k++)
        while (held(obj_named(spent[k]))) {
            DV_TRY(drop(obj_named(spent[k])));
            tick();
        }
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
        for (int t = 0; t < 6; t++) {
            const char* n = osrs_obj_gameval_name(AG->inv.obj[s]);
            if (AG->inv.obj[s] != OSRS_OBJ_NONE && !strncmp(n, MELEE_TIER[t], strlen(MELEE_TIER[t])) && n[strlen(MELEE_TIER[t])] == '_' &&
                (strstr(n, "_full_helm") || strstr(n, "_platebody") || strstr(n, "_platelegs") || strstr(n, "_kiteshield"))) {
                DV_TRY(drop(AG->inv.obj[s]));
                tick();
                break;
            }
        }
    return 1;
}

/** Attack, Strength and Defence to level, re-geared every 5 levels, then n of food held. */
static int prepare(int level, const char* food, uint32_t n) {
    static const OsrsSkill sk[3] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE};
    for (int step = 5; step < level + 5; step += 5)
        for (int k = 0; k < 3; k++) {
            DV_TRY(train(sk[k], step < level ? step : level));
            DV_TRY(gear_up());
        }
    return n ? get(obj_named(food), n) : 1;
}

/** A Turael task, an enchanted gem from a Slayer Equipment shop, the gem's Check. */
static int goal_gem_check(void) {
    int m = 0, op = 0;
    uint16_t gem = obj_named("slayer_gem");
    while (WORLD_SLAYER_MASTERS[m].kind != WORLD_SLAYER_TURAEL) m++;
    for (int k = 0; k < WORLD_SLAYER_CHECK_COUNT; k++) op = WORLD_SLAYER_CHECKS[k][0] == gem ? WORLD_SLAYER_CHECKS[k][1] : op;
    DV_TRY(NPC_OP(spawn_near(WORLD_SLAYER_MASTERS[m].npc[0], 2931, 3536, 0), WORLD_SLAYER_MASTERS[m].op));
    if (!AG->slayer.task) return dv_fail("Turael assigned nothing (message %u)", AG->message);
    DV_TRY(get(gem, 1));
    return inv_op(gem, op);
}

/** Thick Skin on until Prayer drains to 0, then Pray-at the Lumbridge church altar: Prayer back to its level (wiki Altar). */
static int goal_pray_at(void) {
    int c = WACT_SIDE_PRAYER + OSRS_PRAYER_THICK_SKIN;
    UNTIL(mask()[WMASK_SIDE + c], 5);
    act[WHEAD_SIDE] = c;
    tick();
    UNTIL(!AG->p.current[OSRS_SKILL_PRAYER], 200);
    if (AG->p.current[OSRS_SKILL_PRAYER]) return dv_fail("Thick Skin left Prayer at %d", AG->p.current[OSRS_SKILL_PRAYER]);
    DV_TRY(LOC_OP(loc_near(409, 3243, 3207, 0), 1));
    UNTIL(AG->p.current[OSRS_SKILL_PRAYER] == AG->p.base[OSRS_SKILL_PRAYER], 5);
    return AG->p.current[OSRS_SKILL_PRAYER] == AG->p.base[OSRS_SKILL_PRAYER] ? 1 : dv_fail("Pray-at left Prayer at %d", AG->p.current[OSRS_SKILL_PRAYER]);
}

static OSRS_THREAD_LOCAL uint32_t sk_points_goal;
static int sk_points(void) { return AG->slayer.points >= sk_points_goal; }
static int sk_ninth(void) { return !AG->slayer.task && AG->slayer.streak % 10 == 9; }
static int sk_past_ninth(void) { return !AG->slayer.task && AG->slayer.streak % 10 != 9; }

/** Until done: Turael's tasks (no points, the streak kept) to one short of a multiple of 10, then master m's for its x5 points (wiki Slayer
    reward point, Turael boosting); m's task cancelled when it has points for it, else Turael's reassign resets the streak. */
static int slayer_boost(int m, int hx, int hy, int hp, int cap, int (*done)(void)) {
    int t = sk_master(WORLD_SLAYER_TURAEL, 1);
    while (!done()) {
        DV_TRY(slayer_tasks(t, 2931, 3536, 0, cap, sk_ninth));
        DV_TRY(slayer_tasks(m, hx, hy, hp, cap, sk_past_ninth));
    }
    return 1;
}

/** Rewards entry e clicked on the open Slayer interface (paged by WOBS_WIN) with COUNT 1. */
static int slayer_entry(int e) {
    for (int t = 0; t < 4 && OA->page != e / WOBS_WIN; t++) {
        act[WHEAD_IFACE] = WIF_BTN + (OA->page < e / WOBS_WIN ? WOBS_BTN_PAGE_DOWN : WOBS_BTN_PAGE_UP);
        tick();
    }
    if (OA->page != e / WOBS_WIN || !mask()[WMASK_IFACE + WIF_WIN + e % WOBS_WIN]) return dv_fail("rewards entry %d masked (points %u)", e, AG->slayer.points);
    act[WHEAD_IFACE] = WIF_WIN + e % WOBS_WIN;
    act[WHEAD_COUNT] = 1;
    tick();
    return 1;
}

/** The slayer ring from a fresh account: melee to 60 (most of Vannaka's tasks safe), Turael boosting with Vannaka's every 10th task (40
    points) up to the ring's price, the ring bought on his Rewards interface, its Teleport menu to the Stronghold Slayer Cave (wiki Slayer
    reward point, Slayer ring). */
static int goal_slayer_ring(void) {
    int vannaka = sk_master(WORLD_SLAYER_STANDARD, 40), e = 0;
    uint16_t ring = obj_named("slayer_ring_8");
    while (WORLD_SLAYER_ITEMS[e].obj != ring) e++;
    DV_TRY(prepare(60, NULL, 0));
    sk_goal_skill = OSRS_SKILL_SLAYER, sk_goal_level = 99, sk_points_goal = WORLD_SLAYER_ITEMS[e].cost;
    DV_TRY(slayer_boost(vannaka, 3147, 9914, 0, 70, sk_points));
    DV_TRY(NPC_OP(spawn_near(WORLD_SLAYER_MASTERS[vannaka].npc[0], 3147, 9914, 0), WORLD_SLAYER_MASTERS[vannaka].rewards_op));
    if (AG->modal != WORLD_MODAL_SLAYER) return dv_fail("Vannaka's Rewards opened no interface");
    DV_TRY(slayer_entry(WORLD_SLAYER_E_ITEM + e));
    close_modal();
    if (!held(ring)) return dv_fail("no ring bought (points %u)", AG->slayer.points);
    DV_TRY(inv_op(ring, WORLD_JEWEL_FAMILIES[wso_jewel(ring)->family].op));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 5);
    if (!mask()[WMASK_IFACE + WIF_WIN]) return dv_fail("the ring's destination menu did not open");
    act[WHEAD_IFACE] = WIF_WIN;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, 2431, 3422) <= 1, 20);
    return cheb(AG->p.x, AG->p.y, 2431, 3422) <= 1 ? 1 : dv_fail("the ring's Teleport left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

/** A brimstone key on the ground taken; whether one is held. */
static int sk_key_taken(void) {
    for (int k = 0; k < OA->n_obj && !held(WORLD_SLAYER_KEY_OBJ); k++)
        if (OA->obj[k].obj == WORLD_SLAYER_KEY_OBJ) DV_TRY(take(WORLD_SLAYER_KEY_OBJ, 30));
    return held(WORLD_SLAYER_KEY_OBJ) > 0;
}

static int sk_key_or_short(void) { return sk_key_taken() || (!AG->slayer.task && AG->slayer.points < WORLD_SLAYER_CANCEL_COST); }

/** The brimstone chest from a fresh account: X Marks the Spot (Veos's voyages to Great Kourend), melee to Konar's combat 75, her tasks
    killed inside their areas until a brimstone key drops (wiki Brimstone key), Turael boosting with Vannaka's every 10th task (40
    points: Konar's own 10th is rarely safe at melee 70) whenever a task would start short of a cancel's 30, the key taken and the chest
    beside her unlocked. */
static int goal_brimstone_chest(void) {
    int konar = sk_master(WORLD_SLAYER_KONAR, 75), vannaka = sk_master(WORLD_SLAYER_STANDARD, 40);
    DV_TRY(q_x_marks_the_spot());
    for (int level = 30; world_combat_level(&AG->p) < WORLD_SLAYER_MASTERS[konar].combat_level; level += 5) DV_TRY(prepare(level, NULL, 0));
    sk_goal_skill = OSRS_SKILL_SLAYER, sk_goal_level = 99, sk_points_goal = WORLD_SLAYER_CANCEL_COST;
    while (!sk_key_taken()) {
        DV_TRY(slayer_boost(vannaka, 3147, 9914, 0, 70, sk_points));
        DV_TRY(slayer_tasks(konar, 1308, 3784, 0, 99, sk_key_or_short));
    }
    DV_TRY(LOC_OP(loc_near(WORLD_SLAYER_CHEST_LOC, 1309, 3785, 0), WORLD_SLAYER_CHEST_UNLOCK));
    UNTIL(!held(WORLD_SLAYER_KEY_OBJ), 10);
    return held(WORLD_SLAYER_KEY_OBJ) ? dv_fail("the brimstone chest kept the key") : 1;
}

static const Goal ACHIEVE_SKILLS[] = {
    {"skill: Attack 5", goal_attack, 20000, 1, NULL},
    {"skill: Strength 5", goal_strength, 20000, 1, NULL},
    {"skill: Defence 5", goal_defence, 20000, 1, NULL},
    {"skill: Hitpoints 12", goal_hitpoints, 40000, 1, NULL},
    {"skill: Woodcutting 5", goal_woodcutting, 20000, 1, NULL},
    {"skill: Mining 5", goal_mining, 20000, 1, NULL},
    {"skill: Fishing 5", goal_fishing, 20000, 1, NULL},
    {"skill: Thieving 5", goal_thieving, 20000, 1, NULL},
    {"skill: Firemaking 5", goal_firemaking, 20000, 1, NULL},
    {"skill: Cooking 5", goal_cooking, 20000, 1, NULL},
    {"skill: Ranged 5", goal_ranged, 20000, 1, NULL},
    {"skill: Magic 5", goal_magic, 30000, 1, NULL},
    {"skill: Prayer 5", goal_prayer, 60000, 1, NULL},
    {"prayer: Pray-at the Lumbridge church altar after a drain", goal_pray_at, 2000, 1, NULL},
    {"skill: Fletching 5", goal_fletching, 20000, 1, NULL},
    {"skill: Smithing 5", goal_smithing, 30000, 1, NULL},
    {"skill: Crafting 5", goal_crafting, 30000, 1, NULL},
    {"skill: Crafting, a cowhide tanned by Ellis", goal_tan_cowhide, 20000, 1, NULL},
    {"skill: Herblore 3 (Druidic Ritual)", goal_herblore, 200000, 1, NULL},
    {"skill: Runecraft 5 (Rune Mysteries)", goal_runecraft, 30000, 1, NULL},
    {"skill: Agility 5", goal_agility, 30000, 1, NULL},
    {"skill: Slayer 2 (Turael task)", goal_slayer, 4000000, 1, NULL},
    {"skill: Farming 5", goal_farming, 200000, 1, NULL},
    {"skill: Hunter 5", goal_hunter, 60000, 1, NULL},
    {"skill: Construction 2 (house bought, chairs built)", goal_construction, 400000, 1, NULL},
    {"train: Magic 25", goal_magic_25, 600000, 1, NULL},
    {"train: Magic 50", goal_magic_50, 3000000, 1, NULL},
    {"train: Thieving 53", goal_thieving_53, 2000000, 1, NULL},
    {"train: Firemaking 50", goal_firemaking_50, 2000000, 1, NULL},
    {"train: Slayer 10", goal_slayer_10, 6000000, 1, NULL},
    {"slayer: enchanted gem task check", goal_gem_check, 200000, 1, NULL},
    {"slayer: brimstone chest opened", goal_brimstone_chest, 6000000, 1,
     "a driver limit, the chest stays achievable in the env (opened at 0.8M to 5.2M ticks on some bins and seeds): the slayer driver dies with no "
     "food 70 to 260 times (a fled fight walks 14 tiles, still among the dungeon's aggressive npcs, then walks to the GE for trout at low "
     "Hitpoints), so whether it finishes inside the budget turns on the trajectory. Fix: leave the area (teleport) when out of food"},
    {"slayer: slayer ring teleport", goal_slayer_ring, 3000000, 1, NULL},
    {"train: Agility 15", goal_agility_15, 400000, 1, NULL},
    {"agility: Gnome Stronghold lap", goal_gnome_lap, 30000, 1, NULL},
    {"train: Ranged 40", goal_ranged_40, 2000000, 1, NULL},
    {"train: Herblore 25", goal_herblore_25, 1000000, 1, NULL},
    {"train: Crafting 31", goal_crafting_31, 2000000, 1, NULL},
    {"train: Fletching 10", goal_fletching_10, 200000, 1, NULL},
    {"train: Smithing 20", goal_smithing_20, 1000000, 1, NULL},
    {"train: Attack 30", goal_attack_30, 400000, 1, NULL},
    {"train: Woodcutting 36", goal_woodcutting_36, 400000, 1, NULL},
    {"train: Mining 30", goal_mining_30, 400000, 1, NULL},
    {"train: Fishing 10", goal_fishing_10, 100000, 1, NULL},
};
