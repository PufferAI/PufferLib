/* Achievability goals in the Wilderness: every route may cross the Edgeville ditch (nv_wilderness). */

static int in_wild(void) { return (osrs_world_area(W->s, (uint32_t)AG->p.x, (uint32_t)AG->p.y, AG->plane) & OSRS_WORLD_AREA_WILDERNESS) != 0; }

/** Bones carried across the ditch to the level 38 Chaos Temple and offered at its altar (wiki Chaos Temple (Wilderness): 350% xp). */
static int goal_chaos_altar(void) {
    uint16_t bones = obj_named("bones");
    DV_TRY(get(bones, 5));
    nv_wilderness = 1;
    uint32_t xp = AG->p.xp_tenths[OSRS_SKILL_PRAYER];
    DV_TRY(sk_make_at(loc_near(411, 2947, 3820, 0), bones, OSRS_OBJ_NONE));
    return AG->p.xp_tenths[OSRS_SKILL_PRAYER] > xp && in_wild() ? 1 : dv_fail("no Prayer xp at %d,%d", AG->p.x, AG->p.y);
}

/** The Lava Maze ladder climbed down to the King Black Dragon lever room (cache transports: 3069,10255). */
static int goal_lava_maze_ladder(void) {
    nv_wilderness = 1;
    DV_TRY(LOC_OP(loc_near(18987, 3017, 3849, 0), 1));
    UNTIL(AG->p.y > 9000, 10);
    return cheb(AG->p.x, AG->p.y, 3069, 10255) <= 2 && !AG->plane ? 1 : dv_fail("the ladder left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

static int wild_iron_held(void) { return held(obj_named("iron_ore")) > 0; }

/** Mining trained to 15, an iron ore mined at the level 7 rocks north of the ditch. */
static int goal_wild_iron(void) {
    DV_TRY(train_gather_loc(OSRS_SKILL_MINING, 15));
    nv_wilderness = 1;
    DV_TRY(go(3105, 3567, 0, 3));
    DV_TRY(sk_gather_loc(W->skill->ix->def_gather[osrs_world_def_of_cache_id(W->s, 11365)], wild_iron_held, 1));
    return in_wild() ? 1 : dv_fail("mined at %d,%d, outside the Wilderness", AG->p.x, AG->p.y);
}

/** 7,500 coins earned and paid at the Resource Area gate (wiki Resource Area: the fee on every entry), the agent by its gold rocks. */
static int goal_resource_area(void) {
    DV_TRY(earn(7500));
    nv_wilderness = 1;
    uint32_t c0 = coins();
    DV_TRY(go(3182, 3939, 0, 1));
    return coins() + 7500 == c0 ? 1 : dv_fail("the gate took %u of %u coins", c0 - coins(), c0);
}

/** Into the Revenant Caves by an entrance, its 100,000 coin fee paid (revenant_caves.qst). */
static int goal_revenant_caves(void) {
    DV_TRY(earn(100000));
    nv_wilderness = 1;
    return go(3197, 10056, 0, 2);
}

/** Into the Wilderness God Wars Dungeon's entry cave and out by its exit crevice (wilderness_gwd.qst). */
static int goal_wild_gwd(void) {
    nv_wilderness = 1;
    DV_TRY(LOC_OP(loc_near(26766, 3016, 3738, 0), 1));
    UNTIL(AG->plane == 3, 10);
    if (AG->plane != 3) return dv_fail("the cave left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
    DV_TRY(LOC_OP(loc_near(26767, 3065, 10160, 3), 1));
    UNTIL(!AG->plane, 10);
    return !AG->plane && cheb(AG->p.x, AG->p.y, 3017, 3740) <= 1 ? 1 : dv_fail("the crevice left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

/** The Edgeville lever to the Deserted Keep and the Keep's lever out of the Wilderness (wiki Lever (Edgeville), Lever (Deserted Keep):
    East Ardougne without the easy Wilderness Diary). */
static int goal_lever_ride(void) {
    nv_wilderness = 1;
    DV_TRY(LOC_OP(loc_near(26761, 3090, 3475, 0), 1));
    UNTIL(AG->p.y > 3900, 10);
    if (cheb(AG->p.x, AG->p.y, 3154, 3924) > 1) return dv_fail("the Edgeville lever left the agent at %d,%d", AG->p.x, AG->p.y);
    DV_TRY(LOC_OP(loc_near(1815, 3153, 3923, 0), 1));
    UNTIL(!in_wild(), 10);
    return !in_wild() ? 1 : dv_fail("the Deserted Keep lever left the agent at %d,%d", AG->p.x, AG->p.y);
}

static const Goal ACHIEVE_WILD[] = {
    {"wilderness: bones offered at the level 38 Chaos Temple altar", goal_chaos_altar, 60000, 1, NULL},
    {"wilderness: the Lava Maze ladder down to the King Black Dragon lever", goal_lava_maze_ladder, 20000, 1, NULL},
    {"wilderness: iron ore mined at the level 7 rocks", goal_wild_iron, 400000, 1, NULL},
    {"wilderness: inside the Resource Area (7,500 coins)", goal_resource_area, 1000000, 1, NULL},
    {"wilderness: the Revenant Caves, the fee paid", goal_revenant_caves, 2000000, 1, NULL},
    {"wilderness: into the Wilderness God Wars Dungeon and out", goal_wild_gwd, 20000, 1, NULL},
    {"wilderness: the Edgeville lever to the Deserted Keep and its lever out", goal_lever_ride, 20000, 1, NULL},
};
