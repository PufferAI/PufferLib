/* Content gaps on the real world.bin (OSRS_WORLD_BIN): equip and Remove (rsmod HeldEquipOp/WornUnequipOp), follow
   (LostCity followX = the leader's last step), map obj spawns (LostCity ObjType.respawnrate 100), forage rows (LostCity
   pickables.rs2 p_delay(0) then the obj, wiki Wheat respawn 20, wiki Flax 3/16; water_sources.rs2; Void MilkCow.kt delay(5);
   windmills.rs2), agility (LostCity gnome_course.rs2 ~agility_force_move: one tile per tick, xp the tick after the last step;
   shortest-path edges for rooftops; wiki Mark of Grace), ladders (LostCity ~climb_ladder: p_delay(0), p_telejump) and the
   size-aware aggression range (wiki Aggressiveness), doors and gates (OpenRune DoorScript.kt, DoubleDoorScript.kt, PicketGate.kt:
   op 1 opens a closed half and closes an opened one for DoorConstants.DURATION / GateConstants.DURATION = 500 map cycles, closing
   puts back the original pending respawn at the closed tile, a diagonal door steps a player off its new tile first and swings after
   delay(2)). */
#define WSK_FIXTURE_CONTENT
#include "ocean/osrs/tests/world_skill_fixture.h"

static int failures;
#define CHECK(c) ((c) ? (void)0 : (void)(fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c), failures++))

static const OsrsWorldStatic* S;
static WorldContentIndex content;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

static World* mk(uint64_t seed, uint32_t agents) {
    World* w = world_create(S, seed, agents);
    world_content_attach(w, &content);
    return w;
}

static void drop(World* w) {
    world_content_detach(w);
    world_destroy(w);
}

static void step(World* w) {
    world_step(w, SC, IN);
    world_content_tick(w);
    memset(IN, 0, sizeof(IN));
}

static uint8_t equip_iop(uint16_t o) {
    for (uint8_t k = 1; k <= 5; k++)
        if (world_iop_equips(o, k)) return k;
    return 0;
}

/** Static placement of cache loc id nearest (x, y, plane), plane mismatch counted as far. */
static WorldLoc nearest_loc(uint32_t cache_id, uint32_t x, uint32_t y, uint32_t plane) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < S->loc_count; i++) {
        if (S->loc_def_cache_id[S->locs[i].def] != cache_id) continue;
        WorldLoc l = fx_static_loc(S, i);
        int d = fx_cheb(l.tile, x, y) + (osrs_world_tile_plane(l.tile) != plane) * 100000;
        if (d < best_d) best = l, best_d = d;
    }
    if (best.src == WORLD_NONE32) {
        fprintf(stderr, "no placement of loc %u\n", cache_id);
        abort();
    }
    return best;
}

/** Placement of any SKILL_FORAGE row of kind nearest (x, y, plane); its row's op in *op (the first non-use row). */
static WorldLoc nearest_forage(SkillForageKind kind, uint32_t x, uint32_t y, uint32_t plane, uint8_t* op) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < S->loc_count; i++) {
        uint32_t id = S->loc_def_cache_id[S->locs[i].def];
        for (uint32_t r = 0; r < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); r++) {
            if (SKILL_FORAGE[r].loc != id || SKILL_FORAGE[r].kind != kind || SKILL_FORAGE[r].op == SKILL_FORAGE_USE) continue;
            WorldLoc l = fx_static_loc(S, i);
            int d = fx_cheb(l.tile, x, y) + (osrs_world_tile_plane(l.tile) != plane) * 100000;
            if (d < best_d) best = l, best_d = d, *op = SKILL_FORAGE[r].op;
        }
    }
    if (best.src == WORLD_NONE32) abort();
    return best;
}

static void click_loc(uint32_t a, WorldLoc l, uint8_t op, int use_slot) {
    IN[a] = fx_click_loc(l, op);
    if (use_slot >= 0) IN[a].op = WORLD_OP_USE, IN[a].inv_slot = (uint8_t)use_slot;
}

/* ---- doors and gates ---- */

/** Live delta that hides static placement src, src WORLD_NONE32 when none. */
static WorldLoc delta_hiding(const World* w, uint32_t src) {
    for (uint16_t d = 0; d < w->loc_delta_used; d++)
        if (w->loc_deltas[d].tile != WORLD_NONE32 && w->loc_deltas[d].hidden == src)
            return (WorldLoc){WORLD_LOC_DELTA_BIT | d, w->loc_deltas[d].tile, w->loc_deltas[d].def, w->loc_deltas[d].shape_angle};
    return (WorldLoc){.src = WORLD_NONE32};
}

static uint32_t live_deltas(const World* w) {
    uint32_t n = 0;
    for (uint16_t d = 0; d < w->loc_delta_used; d++) n += w->loc_deltas[d].tile != WORLD_NONE32;
    return n;
}

static uint32_t overlays(const World* w) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < S->slot_count * 4; i++) n += w->region_overlays[i];
    return n;
}

/** Tiles within r of tile whose live collision or step mask differs from world.bin. */
static int off_static(const World* w, uint32_t tile, int r) {
    int n = 0;
    uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), plane = osrs_world_tile_plane(tile);
    for (int dx = -r; dx <= r; dx++)
        for (int dy = -r; dy <= r; dy++) {
            uint32_t tx = x + (uint32_t)dx, ty = y + (uint32_t)dy, zone = osrs_world_zone(S, tx, ty, plane);
            n += world_flags(w, tx, ty, plane) != world_static_flag_line(S, zone)[osrs_world_zone_tile(tx, ty)] ||
                 world_step_mask(w, tx, ty, plane) != osrs_world_zone_steps(S, zone)[osrs_world_zone_tile(tx, ty)];
        }
    return n;
}

static void door_op(World* w, WorldLoc l) {
    WorldTarget t = fx_loc_target(l, 1);
    uint16_t script = world_skill_other_target_script(w, &t, WORLD_TRIGGER_OP);
    if (script != WSO_S_DOOR) {
        fprintf(stderr, "door def %u (cache %u) at %u,%u,%u: op 1 runs script %u\n", l.def, S->loc_def_cache_id[l.def], osrs_world_tile_x(l.tile),
                osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile), script);
        abort();
    }
    world_skill_other_script(w, 0, script, &t, 0);
}

/** Every static placement of every door and gate def, closed or opened: op 1 changes it, op 1 on the half it became changes it
    back (its revert when that half has no op), and the collision within 4 tiles is world.bin's exactly. hole: placements whose new half lands on bits the static map
    already holds there (a removal that clears them, rsmod/client semantics, left a hole before the rebuild). */
static void test_door_round_trip(void) {
    World* w = mk(11, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    uint32_t done[4][2] = {{0}}, holes = 0, bad = 0, one_way = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint32_t i = 0; i < S->loc_count; i++) {
        uint16_t e = content.other->def_door[S->locs[i].def];
        if (e == WORLD_NONE16) continue;
        WorldLoc l = fx_static_loc(S, i);
        if (world_loc_hidden(w, i)) continue;
        door_op(w, l);
        WorldLoc moved = delta_hiding(w, i);
        if (moved.src == WORLD_NONE32) {
            bad++;
            continue;
        }
        OsrsWorldLocCollision c = world_loc_def_collision(S, moved.def, moved.shape_angle);
        for (int k = 0; k < world_loc_collision_tiles(&c); k++) {
            uint32_t dx, dy, bits = world_loc_collision_tile(&c, k, &dx, &dy);
            uint32_t tx = osrs_world_tile_x(moved.tile) + dx, ty = osrs_world_tile_y(moved.tile) + dy;
            holes += (world_static_flag_line(S, osrs_world_zone(S, tx, ty, osrs_world_tile_plane(moved.tile)))[osrs_world_zone_tile(tx, ty)] & bits) != 0;
        }
        if (content.other->def_door[moved.def] == WORLD_NONE16) {
            world_loc_revert(w, (uint16_t)(moved.src & ~WORLD_LOC_DELTA_BIT));
            one_way++;
        } else {
            door_op(w, moved);
        }
        int off = off_static(w, l.tile, 4);
        if (off || live_deltas(w) || world_loc_hidden(w, i)) {
            if (bad++ < 8)
                fprintf(stderr, "door %u def %u at %u,%u,%u sa %u: %d tiles off static, %u deltas left\n", i, l.def, osrs_world_tile_x(l.tile),
                        osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile), l.shape_angle, off, live_deltas(w));
            for (uint16_t d = 0; d < w->loc_delta_used; d++)
                if (w->loc_deltas[d].tile != WORLD_NONE32) world_loc_revert(w, d);
        }
        done[SKILL_DOORS[e].kind][SKILL_DOORS[e].state]++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    uint32_t toggles = 2 * (done[0][0] + done[0][1] + done[1][0] + done[1][1] + done[2][0] + done[2][1] + done[3][0] + done[3][1]);
    printf("door op incl. collision rebuild: %.0f ns per op over %u ops (test loop, shared box)\n",
           ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / toggles, toggles);
    printf("doors round-tripped: single %u+%u, double %u+%u, gate %u+%u, member %u+%u (closed+opened placements), %u landing on shared bits, %u one-way "
           "(reverted by the timer path), %u bad\n",
           done[0][0], done[0][1], done[1][0], done[1][1], done[2][0], done[2][1], done[3][0], done[3][1], holes, one_way, bad);
    CHECK(done[SKILL_DOOR_SINGLE][0] && done[SKILL_DOOR_DOUBLE][0] && done[SKILL_DOOR_GATE][0] && done[SKILL_DOOR_MEMBER][0]);
    CHECK(holes > 0);
    CHECK(bad == 0);
    CHECK(overlays(w) == 0 && live_deltas(w) == 0);
    drop(w);
}

/** Closed door: opened by its op on the click tick, back at +500. Its opened half closes by op at once. A statically opened door
    closes by op for 500 ticks. */
static void test_door_ticks(void) {
    World* w = mk(12, 1);
    WorldLoc closed = {.src = WORLD_NONE32}, opened = {.src = WORLD_NONE32};
    for (uint32_t i = 0; i < S->loc_count && (closed.src == WORLD_NONE32 || opened.src == WORLD_NONE32); i++) {
        uint16_t e = content.other->def_door[S->locs[i].def];
        if (e == WORLD_NONE16 || SKILL_DOORS[e].kind != SKILL_DOOR_SINGLE || (S->locs[i].shape_angle >> 2) != 0) continue;
        WorldLoc l = fx_static_loc(S, i);
        if (osrs_world_tile_plane(l.tile) || fx_cheb(l.tile, 3222, 3218) > 200) continue;
        if (SKILL_DOORS[e].state == SKILL_DOOR_OPENED) opened = opened.src == WORLD_NONE32 ? l : opened;
        else closed = closed.src == WORLD_NONE32 ? l : closed;
    }
    CHECK(closed.src != WORLD_NONE32);
    CHECK(fx_stand_by_loc(w, 0, closed, 0));
    step(w);
    click_loc(0, closed, 1, -1);
    uint32_t t0 = w->tick + 1;
    step(w);
    WorldLoc o = delta_hiding(w, closed.src);
    CHECK(o.src != WORLD_NONE32 && o.tile == world_door_tile(closed.tile, closed.shape_angle, WORLD_DOOR_OPEN) &&
          o.shape_angle == world_door_shape_angle(closed.shape_angle, WORLD_DOOR_OPEN));
    CHECK(off_static(w, closed.tile, 1) > 0);
    while (w->tick < t0 + 499) step(w);
    CHECK(delta_hiding(w, closed.src).src != WORLD_NONE32);
    step(w);
    CHECK(w->tick == t0 + 500 && delta_hiding(w, closed.src).src == WORLD_NONE32 && !off_static(w, closed.tile, 4));

    click_loc(0, closed, 1, -1);
    step(w);
    o = delta_hiding(w, closed.src);
    CHECK(o.src != WORLD_NONE32);
    click_loc(0, o, 1, -1);
    for (int t = 0; t < 10 && delta_hiding(w, closed.src).src != WORLD_NONE32; t++) step(w);
    CHECK(delta_hiding(w, closed.src).src == WORLD_NONE32 && !off_static(w, closed.tile, 4) && live_deltas(w) == 0);

    printf("statically opened single door: %s\n", opened.src == WORLD_NONE32 ? "none near Lumbridge" : "found");
    if (opened.src != WORLD_NONE32) {
        CHECK(fx_stand_by_loc(w, 0, opened, 0));
        step(w);
        click_loc(0, opened, 1, -1);
        for (int t = 0; t < 10 && delta_hiding(w, opened.src).src == WORLD_NONE32; t++) step(w);
        WorldLoc c = delta_hiding(w, opened.src);
        uint32_t t1 = w->tick;
        CHECK(c.src != WORLD_NONE32 && c.tile == world_door_tile(opened.tile, opened.shape_angle, WORLD_DOOR_CLOSE) &&
              c.shape_angle == world_door_shape_angle(opened.shape_angle, WORLD_DOOR_CLOSE));
        while (w->tick < t1 + 500) step(w);
        CHECK(delta_hiding(w, opened.src).src == WORLD_NONE32 && !off_static(w, opened.tile, 4));
    }
    drop(w);
}

/** A diagonal door whose new tile holds the agent: the agent steps to DoorScript openStepAway at once, the door swings after
    delay(2) (two ticks later). */
static void test_door_diagonal(void) {
    World* w = mk(13, 1);
    WorldLoc d = {.src = WORLD_NONE32};
    for (uint32_t i = 0; i < S->loc_count && d.src == WORLD_NONE32; i++) {
        uint16_t e = content.other->def_door[S->locs[i].def];
        if (e != WORLD_NONE16 && SKILL_DOORS[e].state == SKILL_DOOR_CLOSED && SKILL_DOORS[e].kind == SKILL_DOOR_SINGLE && (S->locs[i].shape_angle >> 2) == 9)
            d = fx_static_loc(S, i);
    }
    printf("diagonal single door: %s\n", d.src == WORLD_NONE32 ? "none in the data" : "found");
    if (d.src == WORLD_NONE32) {
        drop(w);
        return;
    }
    static const int away[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    uint32_t dest = world_door_tile(d.tile, d.shape_angle, WORLD_DOOR_OPEN);
    world_agent_place(w, 0, osrs_world_tile_x(dest), osrs_world_tile_y(dest), osrs_world_tile_plane(dest));
    step(w);
    uint32_t t0 = w->tick + 1;
    door_op(w, d);
    CHECK(w->agents[0].p.x == (int)osrs_world_tile_x(dest) + away[d.shape_angle & 3][0] &&
          w->agents[0].p.y == (int)osrs_world_tile_y(dest) + away[d.shape_angle & 3][1]);
    CHECK(delta_hiding(w, d.src).src == WORLD_NONE32);
    while (delta_hiding(w, d.src).src == WORLD_NONE32 && w->tick < t0 + 5) step(w);
    CHECK(w->tick == t0 + 1);
    drop(w);
}

/* ---- equipment ---- */

static void test_equip_rules(void) {
    uint16_t sword = fx_obj("bronze_sword"), two = fx_obj("bronze_2h_sword"), shield = fx_obj("bronze_sq_shield"), arrow = fx_obj("bronze_arrow");
    uint16_t plate = fx_obj("rune_platebody");
    OsrsObjInventory inv;
    OsrsObjWorn worn;
    int16_t base[OSRS_SKILL_COUNT];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) base[s] = 1;
    osrs_obj_inv_clear(&inv), osrs_obj_worn_clear(&worn);
    osrs_obj_inv_add(&inv, sword, 1), osrs_obj_inv_add(&inv, shield, 1), osrs_obj_inv_add(&inv, two, 1);
    CHECK(osrs_obj_equip_slot(&inv, &worn, 0, base) == OSRS_EQUIP_DONE && worn.obj[OSRS_WEARPOS_RIGHT_HAND] == sword && inv.obj[0] == OSRS_OBJ_NONE);
    CHECK(osrs_obj_equip_slot(&inv, &worn, 1, base) == OSRS_EQUIP_DONE && worn.obj[OSRS_WEARPOS_LEFT_HAND] == shield);
    CHECK(osrs_obj_equip_slot(&inv, &worn, 2, base) == OSRS_EQUIP_DONE);
    CHECK(worn.obj[OSRS_WEARPOS_RIGHT_HAND] == two && worn.obj[OSRS_WEARPOS_LEFT_HAND] == OSRS_OBJ_NONE);
    CHECK(inv.obj[2] == sword && osrs_obj_inv_count(&inv, shield) == 1);
    int s = inv.obj[0] == shield ? 0 : 1;
    CHECK(osrs_obj_equip_slot(&inv, &worn, s, base) == OSRS_EQUIP_DONE);
    CHECK(worn.obj[OSRS_WEARPOS_LEFT_HAND] == shield && worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && inv.obj[s] == two);

    osrs_obj_inv_clear(&inv), osrs_obj_worn_clear(&worn);
    worn.obj[OSRS_WEARPOS_RIGHT_HAND] = sword, worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    worn.obj[OSRS_WEARPOS_LEFT_HAND] = shield, worn.count[OSRS_WEARPOS_LEFT_HAND] = 1;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) inv.obj[i] = i ? fx_obj("logs") : two, inv.count[i] = 1;
    OsrsObjInventory inv0 = inv;
    OsrsObjWorn worn0 = worn;
    CHECK(osrs_obj_equip_slot(&inv, &worn, 0, base) == OSRS_EQUIP_INV_FULL);
    CHECK(!memcmp(&inv, &inv0, sizeof(inv)) && !memcmp(&worn, &worn0, sizeof(worn)));

    osrs_obj_inv_clear(&inv), osrs_obj_worn_clear(&worn);
    osrs_obj_inv_add(&inv, plate, 1);
    CHECK(osrs_obj_equip_slot(&inv, &worn, 0, base) == OSRS_EQUIP_LEVEL && inv.obj[0] == plate);
    base[OSRS_SKILL_DEFENCE] = 40;
    CHECK(osrs_obj_equip_slot(&inv, &worn, 0, base) == OSRS_EQUIP_DONE && worn.obj[OSRS_WEARPOS_TORSO] == plate);

    osrs_obj_inv_clear(&inv), osrs_obj_worn_clear(&worn);
    worn.obj[OSRS_WEARPOS_QUIVER] = arrow, worn.count[OSRS_WEARPOS_QUIVER] = 10;
    osrs_obj_inv_add(&inv, arrow, 5);
    CHECK(osrs_obj_equip_slot(&inv, &worn, 0, base) == OSRS_EQUIP_DONE && worn.count[OSRS_WEARPOS_QUIVER] == 15 && inv.obj[0] == OSRS_OBJ_NONE);
}

static void test_equip_engine(void) {
    World* w = mk(3, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    WorldAgent* a = &w->agents[0];
    uint16_t sword = fx_obj("bronze_sword");
    w_inv_add(w, 0, fx_obj("logs"), 1);
    w_inv_add(w, 0, sword, 1);
    int g0 = world_carried_weight_g(a);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 1, .inv_iop = equip_iop(sword)};
    step(w);
    CHECK(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == sword && a->inv.obj[1] == OSRS_OBJ_NONE);
    CHECK(world_carried_weight_g(a) == g0 - osrs_obj_held_weight_g(sword) + osrs_obj_equip(sword)->worn_weight_g);
    IN[0] = (WorldInput){.worn = 1 + OSRS_WEARPOS_RIGHT_HAND};
    step(w);
    CHECK(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && fx_slot(w, 0, sword) == 1);
    drop(w);
}

/** wiki Dragon scimitar: wielding it requires Monkey Madness I; wiki Rune platebody: Dragon Slayer I. Refused with the quest
    message until the gate opens, at any level. */
static void test_equip_quest_gate(void) {
    World* w = mk(4, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    WorldAgent* a = &w->agents[0];
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&a->p, (OsrsSkill)s, 99);
    uint16_t scim = fx_obj("dragon_scimitar"), plate = fx_obj("rune_platebody");
    w_inv_add(w, 0, scim, 1);
    w_inv_add(w, 0, plate, 1);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = equip_iop(scim)};
    step(w);
    CHECK(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && a->inv.obj[0] == scim && a->message == WORLD_MSG_QUEST_REQUIRED);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 1, .inv_iop = equip_iop(plate)};
    step(w);
    CHECK(a->worn.obj[OSRS_WEARPOS_TORSO] == OSRS_OBJ_NONE && a->message == WORLD_MSG_QUEST_REQUIRED);
    const OsrsQuestGate g = OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_DRAGON_SCIMITAR];
    osrs_quest_var_set(a->quest, g.var, g.min);
    IN[0] = (WorldInput){.inv_op = WORLD_INV_OP, .inv_slot = 0, .inv_iop = equip_iop(scim)};
    step(w);
    CHECK(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == scim);
    drop(w);
}

/* Pirate Pete takes knife on bread only at stages 10..79. Outside that window the
   same click makes a steak sandwich if the Blue Moon cook has taught the recipe. */
static void test_quest_fallthrough(void) {
    World* w = mk(6, 4);
    const uint16_t knife = fx_obj("knife"), bread = fx_obj("bread"), meat = fx_obj("cooked_meat");
    const uint16_t crumbs = fx_obj("hundred_pirate_breadcrumbs"), sandwich = fx_obj("bim_steak_sandwich");
    const OsrsQuestGate recipe = OSRS_QUEST_UNLOCK_GATES[OSRS_QUEST_UNLOCK_STEAK_SANDWICH];
    const OsrsQuestVarRef pirate = OSRS_QUEST_DEFS[OSRS_QUEST_SUBQUEST_RFD_PIRATE].progress;
    for (uint32_t a = 0; a < 4; a++) {
        world_agent_place(w, a, 3222 + a, 3218, 0);
        CHECK(w_inv_add(w, a, knife, 1));
        CHECK(w_inv_add(w, a, bread, 1));
        CHECK(w_inv_add(w, a, meat, 1));
        if (a != 3) osrs_quest_var_set(w->agents[a].quest, recipe.var, recipe.min);
        IN[a] = (WorldInput){.inv_op = WORLD_INV_USE, .inv_slot = 0, .inv_target = 1};
    }
    osrs_quest_var_set(w->agents[1].quest, pirate, 10);
    osrs_quest_var_set(w->agents[2].quest, pirate, 80);
    step(w);
    CHECK(w_inv_count(w, 1, crumbs) == 1 && !w_inv_count(w, 1, bread));
    CHECK(w->agents[3].message == WORLD_MSG_NOTHING_INTERESTING);
    int row = fx_row(SKILL_ROW_PRODUCE, sandwich, OSRS_OBJ_NONE);
    for (int i = 0; i < SKILL_ROWS[row].single_ticks; i++) step(w);
    for (uint32_t a = 0; a < 4; a++) {
        CHECK(w_inv_count(w, a, knife) == 1);
        CHECK(w_inv_count(w, a, crumbs) == (a == 1));
        CHECK(w_inv_count(w, a, sandwich) == (a == 0 || a == 2));
        CHECK(w_inv_count(w, a, meat) == (a == 1 || a == 3));
        CHECK(w_inv_count(w, a, bread) == (a == 3));
    }
    drop(w);
}

/* ---- follow ---- */

static void test_follow(void) {
    World* w = mk(5, 2);
    uint32_t x = 0, y = 0;
    for (uint32_t cx = 3200; cx < 3300 && !x; cx++)
        for (uint32_t cy = 3200; cy < 3300 && !x; cy++) {
            int ok = 1;
            for (int i = -3; i < 12 && ok; i++) ok = fx_open(w, cx + (uint32_t)i, cy, 0) && (world_step_mask(w, cx + (uint32_t)i, cy, 0) & world_step_bit(1, 0));
            if (ok) x = cx, y = cy;
        }
    CHECK(x != 0);
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x - 3, y, 0);
    IN[1] = (WorldInput){.handle = 0, .click = WORLD_CLICK_PLAYER, .op = WORLD_PLAYER_FOLLOW_OP};
    step(w);
    IN[0] = (WorldInput){.tile = osrs_world_pack_tile(x + 8, y, 0), .click = WORLD_CLICK_WALK};
    for (int t = 0; t < 14; t++) step(w);
    const WorldAgent *a = &w->agents[0], *b = &w->agents[1];
    CHECK(a->p.x == (int)x + 8 && a->p.y == (int)y);
    CHECK(b->p.x == a->p.x - 1 && b->p.y == a->p.y);
    CHECK(b->ix.kind == WORLD_TARGET_PLAYER && b->ix.op == WORLD_PLAYER_FOLLOW_OP);
    /* Unreachable follow target (Wizard's Tower bridge/Tutorial Island water gap on plane 0) cancels cleanly instead of pinning forever. */
    world_agent_place(w, 1, 3109, 3162, 0);
    world_agent_place(w, 0, 3094, 3107, 0);
    IN[1] = (WorldInput){.handle = 0, .click = WORLD_CLICK_PLAYER, .op = WORLD_PLAYER_FOLLOW_OP};
    for (int t = 0; t < 120 && b->ix.kind == WORLD_TARGET_PLAYER; t++) step(w);
    CHECK(b->ix.kind == WORLD_TARGET_NONE && b->message == WORLD_MSG_CANT_REACH);
    /* Simultaneous A->B and B->A Follow from idle resolves deterministically by PID order: at most one Follow sticks. */
    world_agent_place(w, 0, x, y, 0);
    world_agent_place(w, 1, x + 2, y, 0);
    w->agents[0].ix.kind = WORLD_TARGET_NONE;
    w->agents[1].ix.kind = WORLD_TARGET_NONE;
    IN[0] = (WorldInput){.handle = 1, .click = WORLD_CLICK_PLAYER, .op = WORLD_PLAYER_FOLLOW_OP};
    IN[1] = (WorldInput){.handle = 0, .click = WORLD_CLICK_PLAYER, .op = WORLD_PLAYER_FOLLOW_OP};
    step(w);
    CHECK((a->ix.kind == WORLD_TARGET_PLAYER && a->ix.op == WORLD_PLAYER_FOLLOW_OP) +
          (b->ix.kind == WORLD_TARGET_PLAYER && b->ix.op == WORLD_PLAYER_FOLLOW_OP) == 1);
    drop(w);
}

/* ---- map obj spawns ---- */

static void test_obj_spawns(void) {
    World* w = mk(7, 1);
    uint16_t egg = fx_obj("egg");
    uint32_t sp = WORLD_NONE32;
    for (uint32_t i = 0; i < S->obj_spawn_count && sp == WORLD_NONE32; i++)
        if (S->obj_spawns[i].obj == egg && fx_cheb(S->obj_spawns[i].tile, 3229, 3299) < 100 && !osrs_world_tile_plane(S->obj_spawns[i].tile)) sp = i;
    CHECK(sp != WORLD_NONE32);
    uint32_t tile = S->obj_spawns[sp].tile;
    CHECK(world_obj_find(w, tile, egg, 0) == WORLD_NONE16);
    world_agent_place(w, 0, osrs_world_tile_x(tile), osrs_world_tile_y(tile), 0);
    CHECK(world_obj_find(w, tile, egg, 0) != WORLD_NONE16);
    IN[0] = (WorldInput){.tile = tile, .type = egg, .click = WORLD_CLICK_OBJ, .op = 3};
    step(w);
    uint32_t taken = w->tick;
    CHECK(fx_slot(w, 0, egg) >= 0 && world_obj_find(w, tile, egg, 0) == WORLD_NONE16);
    while (w->tick < taken + 99) step(w);
    CHECK(world_obj_find(w, tile, egg, 0) == WORLD_NONE16);
    step(w);
    CHECK(world_obj_find(w, tile, egg, 0) != WORLD_NONE16);
    drop(w);
}

/* ---- forage ---- */

static const SkillForage* forage_of(uint32_t loc) {
    for (uint32_t i = 0; i < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); i++)
        if (SKILL_FORAGE[i].loc == loc && SKILL_FORAGE[i].op != SKILL_FORAGE_USE) return &SKILL_FORAGE[i];
    abort();
}

static void test_crops(void) {
    World* w = mk(9, 1);
    WorldLoc wheat = nearest_loc(313, 3160, 3295, 0);
    CHECK(fx_stand_by_loc(w, 0, wheat, 0));
    click_loc(0, wheat, forage_of(313)->op, -1);
    step(w);
    uint32_t t0 = w->tick;
    CHECK(w->agents[0].p.x == (int)osrs_world_tile_x(wheat.tile) && w->agents[0].p.y == (int)osrs_world_tile_y(wheat.tile));
    CHECK(!w_inv_count(w, 0, fx_obj("grain")));
    step(w);
    CHECK(w_inv_count(w, 0, fx_obj("grain")) == 1 && world_loc_find(w, wheat.tile, wheat.def, wheat.shape_angle).src == WORLD_NONE32);
    while (w->tick < t0 + 20) step(w);
    CHECK(world_loc_find(w, wheat.tile, wheat.def, wheat.shape_angle).src == WORLD_NONE32);
    step(w);
    CHECK(world_loc_find(w, wheat.tile, wheat.def, wheat.shape_angle).src != WORLD_NONE32);

    int picks = 0, gone = 0;
    WorldLoc flax = nearest_loc(14896, 2742, 3446, 0);
    while (picks < 400) {
        if (world_loc_find(w, flax.tile, flax.def, flax.shape_angle).src == WORLD_NONE32) {
            for (int t = 0; t < 11; t++) step(w);
            continue;
        }
        if (!fx_stand_by_loc(w, 0, flax, 0)) abort();
        osrs_obj_inv_clear(&w->agents[0].inv);
        click_loc(0, flax, forage_of(14896)->op, -1);
        step(w);
        step(w);
        picks++;
        gone += world_loc_find(w, flax.tile, flax.def, flax.shape_angle).src == WORLD_NONE32;
    }
    printf("flax: %d of %d picks deplete (wiki 3/16 = %.0f)\n", gone, picks, picks * 3.0 / 16);
    CHECK(gone > 45 && gone < 105);
    drop(w);
}

static void test_fill_milk(void) {
    World* w = mk(11, 1);
    WorldLoc fountain = nearest_loc(879, 3212, 3428, 0);
    CHECK(fx_stand_by_loc(w, 0, fountain, 0));
    w_inv_add(w, 0, fx_obj("bucket_empty"), 1);
    click_loc(0, fountain, 0, 0);
    step(w);
    CHECK(w_inv_count(w, 0, fx_obj("bucket_water")) == 1 && !w_inv_count(w, 0, fx_obj("bucket_empty")));
    w_inv_add(w, 0, fx_obj("jug_empty"), 1);
    step(w);
    click_loc(0, fountain, 0, fx_slot(w, 0, fx_obj("jug_empty")));
    step(w);
    CHECK(w_inv_count(w, 0, fx_obj("jug_water")) == 1);

    WorldLoc cow = nearest_loc(8689, 3254, 3271, 0);
    CHECK(fx_stand_by_loc(w, 0, cow, 0));
    for (int t = 0; t < 2; t++) step(w);
    w_inv_add(w, 0, fx_obj("bucket_empty"), 1);
    click_loc(0, cow, forage_of(8689)->op, -1);
    step(w);
    for (int t = 0; t < 4; t++) step(w);
    CHECK(!w_inv_count(w, 0, fx_obj("bucket_milk")));
    step(w);
    CHECK(w_inv_count(w, 0, fx_obj("bucket_milk")) == 1);
    drop(w);
}

static void wait_free(World* w, uint32_t a) {
    for (int t = 0; t < 40 && (w->agents[a].delay_state == WORLD_DELAY_ACTIVE || w->agents[a].ix.kind != WORLD_TARGET_NONE); t++) step(w);
}

static void test_windmill(void) {
    World* w = mk(13, 1);
    WorldAgent* a = &w->agents[0];
    uint8_t fill, operate, empty;
    WorldLoc hopper = nearest_forage(SKILL_FORAGE_HOPPER, 3166, 3306, 2, &fill);
    uint32_t hx = osrs_world_tile_x(hopper.tile), hy = osrs_world_tile_y(hopper.tile);
    WorldLoc lever = nearest_forage(SKILL_FORAGE_LEVER, hx, hy, osrs_world_tile_plane(hopper.tile), &operate);
    WorldLoc bin = nearest_forage(SKILL_FORAGE_BIN, hx, hy, 0, &empty);
    printf("mill: hopper %u,%u,%u lever %u,%u,%u bin %u,%u,%u\n", hx, hy, osrs_world_tile_plane(hopper.tile), osrs_world_tile_x(lever.tile),
           osrs_world_tile_y(lever.tile), osrs_world_tile_plane(lever.tile), osrs_world_tile_x(bin.tile), osrs_world_tile_y(bin.tile),
           osrs_world_tile_plane(bin.tile));
    w_inv_add(w, 0, fx_obj("grain"), 2);
    w_inv_add(w, 0, fx_obj("pot_empty"), 1);
    CHECK(fx_stand_by_loc(w, 0, hopper, 0));
    click_loc(0, hopper, 0, fx_slot(w, 0, fx_obj("grain")));
    step(w);
    wait_free(w, 0);
    CHECK(a->cold->mill_hopper == 1 && w_inv_count(w, 0, fx_obj("grain")) == 1);
    click_loc(0, hopper, fill, -1);
    step(w);
    CHECK(w_inv_count(w, 0, fx_obj("grain")) == 1);
    CHECK(fx_stand_by_loc(w, 0, lever, 0));
    click_loc(0, lever, operate, -1);
    step(w);
    wait_free(w, 0);
    CHECK(a->cold->mill_hopper == 0 && a->cold->mill_flour == 1);
    CHECK(fx_stand_by_loc(w, 0, bin, 0));
    click_loc(0, bin, empty, -1);
    step(w);
    wait_free(w, 0);
    CHECK(w_inv_count(w, 0, fx_obj("pot_flour")) == 1 && a->cold->mill_flour == 0);
    drop(w);
}

/* ---- ladders ---- */

static void test_ladder(void) {
    World* w = mk(15, 1);
    WorldAgent* a = &w->agents[0];
    uint8_t fill;
    WorldLoc hopper = nearest_forage(SKILL_FORAGE_HOPPER, 3166, 3306, 2, &fill);
    uint32_t hx = osrs_world_tile_x(hopper.tile), hy = osrs_world_tile_y(hopper.tile);
    WorldLoc best = {.src = WORLD_NONE32};
    uint8_t op = 0;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < S->loc_count; i++) {
        WorldLoc l = fx_static_loc(S, i);
        int d = fx_cheb(l.tile, hx, hy);
        if (osrs_world_tile_plane(l.tile) || d >= best_d) continue;
        for (uint8_t k = 1; k <= 5; k++) {
            WorldTarget u = fx_loc_target(l, k);
            const OsrsWorldEdge* e = world_traverse_edge(w, &u, world_loc_view(w, &w->agents[0], u.type), (int)hx, (int)hy, 0);
            if (e && e->source == OSRS_WORLD_EDGE_GENERIC_CLIMB_UP && osrs_world_tile_plane(e->dest) == 1) best = l, best_d = d, op = k;
        }
    }
    CHECK(best.src != WORLD_NONE32 && fx_stand_by_loc(w, 0, best, 0));
    int x = a->p.x, y = a->p.y;
    click_loc(0, best, op, -1);
    step(w);
    CHECK(a->plane == 0 && a->delay_state == WORLD_DELAY_ACTIVE);
    step(w);
    CHECK(a->plane == 1 && a->p.x == x && a->p.y == y);
    drop(w);
}

/** Every generic climb, from every tile that reaches its loc, lands on a tile with a step on the far plane (2-tile staircases and
    hatches whose op tile is off the far floor stranded the agent). */
static void test_climbs_land(void) {
    World* w = mk(16, 1);
    WorldAgent* a = &w->agents[0];
    int climbs = 0;
    for (uint32_t i = 0; i < S->loc_count; i++) {
        WorldLoc l = fx_static_loc(S, i);
        for (uint8_t k = 1; k <= 5; k++)
            for (int skip = 0; fx_stand_by_loc(w, 0, l, skip); skip++) {
                WorldTarget u = fx_loc_target(l, k);
                const OsrsWorldEdge* e = world_traverse_edge(w, &u, world_loc_view(w, a, u.type), a->p.x, a->p.y, a->plane);
                if (!e || (e->source != OSRS_WORLD_EDGE_GENERIC_CLIMB_UP && e->source != OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN)) break;
                world_script_traverse(w, 0, &u);
                CHECK(osrs_world_step(S, osrs_world_tile_x(a->cold->force_dest), osrs_world_tile_y(a->cold->force_dest), osrs_world_tile_plane(a->cold->force_dest)));
                a->delay_state = WORLD_DELAY_NONE;
                climbs++;
            }
    }
    printf("  %d generic climbs from their reaching tiles land on a step\n", climbs);
    CHECK(climbs > 1500);
    drop(w);
}

/* ---- transport requirements ---- */

/** Agent 0 placed at (x, y, plane) with skill at level ops the placement of cache loc id nearest it by the op named op, then 4 ticks.
    Returns the last message of those ticks. */
static int transport(World* w, uint32_t cache_id, const char* op, int x, int y, int plane, OsrsSkill skill, int level) {
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, (uint32_t)x, (uint32_t)y, (uint32_t)plane);
    world_skill_set_level(&a->p, skill, level);
    WorldLoc l = nearest_loc(cache_id, (uint32_t)x, (uint32_t)y, (uint32_t)plane);
    uint8_t k = 1;
    while (k <= 5 && (!S->loc_defs[l.def].op[k - 1] || strcmp(osrs_world_op_name(S, S->loc_defs[l.def].op[k - 1]), op))) k++;
    CHECK(k <= 5);
    click_loc(0, l, k, -1);
    int msg = WORLD_MSG_NONE;
    for (int i = 0; i < 4; i++) {
        step(w);
        if (a->message) msg = a->message;
    }
    return msg;
}

/** shortest-path transports.tsv rows a loc op takes, their requirement honoured from the side clicked and never swapped for the other
    side's free row. wiki Magic Guild: 66 Magic to enter, leaving is free. wiki Edgeville Monastery: only 31 Prayer goes upstairs.
    wiki Dusty key: opens the Taverley Dungeon gate to the blue dragons, leaving needs none. The Carnillean basement ladders land where
    world_edge_fix.tsv moves them, on a floor. */
static void test_transport_reqs(void) {
    World* w = mk(17, 1);
    WorldAgent* a = &w->agents[0];
    CHECK(transport(w, 1733, "Open", 2584, 3087, 0, OSRS_SKILL_MAGIC, 65) == WORLD_MSG_LEVEL_TOO_LOW && a->p.x == 2584 && a->p.y == 3087);
    CHECK(transport(w, 1733, "Open", 2584, 3087, 0, OSRS_SKILL_MAGIC, 66) == WORLD_MSG_NONE && a->p.x == 2585 && a->p.y == 3087);
    CHECK(transport(w, 1733, "Open", 2585, 3087, 0, OSRS_SKILL_MAGIC, 1) == WORLD_MSG_NONE && a->p.x == 2584 && a->p.y == 3087);
    CHECK(transport(w, 2641, "Climb-up", 3046, 3482, 0, OSRS_SKILL_PRAYER, 30) == WORLD_MSG_LEVEL_TOO_LOW && a->plane == 0);
    CHECK(transport(w, 2641, "Climb-up", 3046, 3482, 0, OSRS_SKILL_PRAYER, 31) == WORLD_MSG_NONE && a->plane == 1);
    CHECK(transport(w, 2623, "Open", 2924, 9803, 0, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_TOOL_REQUIRED && a->p.x == 2924);
    w_inv_add(w, 0, fx_obj("dusty_key"), 1);
    CHECK(transport(w, 2623, "Open", 2924, 9803, 0, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_NONE && a->p.x == 2923 && a->p.y == 9803);
    osrs_obj_inv_clear(&a->inv);
    CHECK(transport(w, 2623, "Open", 2923, 9803, 0, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_NONE && a->p.x == 2924 && a->p.y == 9803);
    CHECK(transport(w, 46717, "Climb-down", 2570, 3268, 0, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_NONE && a->p.x == 2544 && a->p.y == 9695);
    CHECK(transport(w, 46717, "Climb-down", 2571, 3267, 0, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_NONE && a->p.x == 2544 && a->p.y == 9695);
    CHECK(transport(w, 46716, "Climb-up", 2544, 9695, 0, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_NONE && a->p.x == 2570 && a->p.y == 3268);
    /* Only the north approach is allowed. Blocked landings west and south must not suppress the descent. */
    CHECK(transport(w, 16673, "Climb-down", 2543, 3326, 1, OSRS_SKILL_ATTACK, 1) == WORLD_MSG_NONE &&
          a->p.x == 2543 && a->p.y == 3326 && a->plane == 0);
    drop(w);
}

/* ---- agility ---- */

static int course_row(int course, int step) { return SKILL_COURSES[course].row_first + step - 1; }

/** Static placement of row r nearest the agent (its plane first). */
static WorldLoc row_loc(const World* w, uint32_t a, int r) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        if (SKILL_NODES[i].row != r) continue;
        WorldLoc l = fx_static_loc(S, SKILL_NODES[i].placement);
        int d = fx_cheb(l.tile, (uint32_t)w->agents[a].p.x, (uint32_t)w->agents[a].p.y) + (osrs_world_tile_plane(l.tile) != w->agents[a].plane) * 1000;
        if (d < best_d) best = l, best_d = d;
    }
    return best;
}

/** Clicks every obstacle of the course in order from where the agent stands. Returns the ticks the lap took, -1 on a stall. */
static int run_lap(World* w, uint32_t a, int course) {
    const SkillCourse* c = &SKILL_COURSES[course];
    uint32_t t0 = w->tick;
    for (int s = 1; s <= c->row_count; s++) {
        int r = course_row(course, s);
        uint32_t before = w->agents[a].p.xp_tenths[OSRS_SKILL_AGILITY];
        click_loc(a, row_loc(w, a, r), 1, -1);
        int t = 0;
        for (step(w); t < 200 && w->agents[a].p.xp_tenths[OSRS_SKILL_AGILITY] < before + SKILL_ROWS[r].xp_tenths; t++) step(w);
        if (t == 200) {
            WorldLoc l = row_loc(w, a, r);
            const OsrsWorldLocDef* d = &S->loc_defs[l.def];
            printf("  course %d step %d stalled at %d,%d,%d: loc %u at %u,%u,%u shape %u size %ux%u op1 %s edges %u message %u\n", course, s,
                   w->agents[a].p.x, w->agents[a].p.y, w->agents[a].plane, S->loc_def_cache_id[l.def], osrs_world_tile_x(l.tile),
                   osrs_world_tile_y(l.tile), osrs_world_tile_plane(l.tile), l.shape_angle >> 2, d->size_x, d->size_y,
                   d->op[0] ? osrs_world_op_name(S, d->op[0]) : "-", S->locs[l.src].edge_count, w->agents[a].message);
            return -1;
        }
    }
    return (int)(w->tick - t0);
}

static void test_gnome(void) {
    World* w = mk(17, 1);
    WorldAgent* a = &w->agents[0];
    int r = course_row(0, 1);
    WorldLoc log = row_loc(w, 0, r);
    world_agent_place(w, 0, 2474, 3436, 0);
    click_loc(0, log, 1, -1);
    step(w);
    uint32_t t0 = w->tick;
    CHECK(a->p.y == 3435 && a->delay_state == WORLD_DELAY_ACTIVE);
    while (w->tick < t0 + 6) step(w);
    CHECK(a->p.x == 2474 && a->p.y == 3429 && a->p.xp_tenths[OSRS_SKILL_AGILITY] == 0);
    step(w);
    CHECK(a->p.xp_tenths[OSRS_SKILL_AGILITY] == SKILL_ROWS[r].xp_tenths);

    World* v = mk(19, 1);
    world_agent_place(v, 0, 2474, 3437, 0);
    int ticks = run_lap(v, 0, 0);
    uint32_t want = SKILL_COURSES[0].bonus_xp_tenths;
    for (int s = 1; s <= SKILL_COURSES[0].row_count; s++) want += SKILL_ROWS[course_row(0, s)].xp_tenths;
    printf("gnome lap: %d ticks, %.1f xp (wiki %.1f)\n", ticks, v->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY] / 10.0, want / 10.0);
    CHECK(ticks > 0 && v->agents[0].p.xp_tenths[OSRS_SKILL_AGILITY] == want);
    drop(v);
    drop(w);
}

static void test_rooftop_marks(void) {
    World* w = mk(21, 2);
    WorldAgent* a = &w->agents[0];
    world_agent_place(w, 0, 3103, 3279, 0);
    world_agent_place(w, 1, 3103, 3280, 0);
    int laps = 0, marks = 0;
    uint32_t first_mark = 0;
    uint16_t mark = SKILL_MARK_OF_GRACE_OBJ;
    while (laps < 40) {
        int t = run_lap(w, 0, 1);
        CHECK(t > 0);
        if (t <= 0) break;
        if (!laps) printf("draynor lap: %d ticks (wiki 72)\n", t);
        laps++;
        for (uint16_t i = 0; i < w->obj_used; i++) {
            const WorldObj* o = &w->objs[i];
            if (o->obj != mark) continue;
            if (!marks++) first_mark = w->tick;
            CHECK(o->owner == 0 && !world_obj_visible(w, o, 1));
            int listed = 0;
            for (int k = 0; k < SKILL_COURSES[1].mark_count; k++) listed |= SKILL_DEST[SKILL_COURSES[1].mark_first + k] == o->tile;
            CHECK(listed);
        }
        if (marks) break;
        world_agent_place(w, 0, 3103, 3279, 0);
    }
    printf("draynor marks: first after %d laps at tick %u\n", laps, first_mark);
    CHECK(marks == 1 && w->skill->other->agents[0].mark_minute == first_mark / WSO_TICKS_PER_MINUTE + WSO_MARK_COOLDOWN_MINUTES);
    CHECK(a->p.xp_tenths[OSRS_SKILL_AGILITY] > 0);
    drop(w);
}

/* ---- aggression range ---- */

static void test_aggression_range(void) {
    OsrsNpcDef d;
    memset(&d, 0, sizeof(d));
    d.max_range = 7, d.attack_range = 1, d.styles = OSRS_NPC_STYLE_CRUSH;
    OsrsWorldNpcSpawn s = {.tile = osrs_world_pack_tile(3000, 3000, 0)};
    CHECK(world_npc_in_aggression(&d, &s, 2, 3009, 3005));
    CHECK(!world_npc_in_aggression(&d, &s, 2, 3009, 3009));
    CHECK(world_npc_in_aggression(&d, &s, 2, 3008, 3008));
    CHECK(!world_npc_in_aggression(&d, &s, 1, 3009, 3005));
    CHECK(world_npc_in_aggression(&d, &s, 1, 2992, 3000) && !world_npc_in_aggression(&d, &s, 1, 2991, 3000));
    d.styles = OSRS_NPC_STYLE_RANGED, d.attack_range = 5;
    CHECK(world_npc_in_aggression(&d, &s, 2, 3013, 3013) && !world_npc_in_aggression(&d, &s, 2, 3014, 3010));
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    OsrsWorldStatic s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    content = world_content_index_create(S);
    SC = world_scratch_create();
    printf("obj spawns %u, disabled obstacle rows %u\n", S->obj_spawn_count, content.other->disabled[SKILL_ROW_OBSTACLE]);
    test_equip_rules();
    test_equip_engine();
    test_equip_quest_gate();
    test_quest_fallthrough();
    test_follow();
    test_obj_spawns();
    test_crops();
    test_fill_milk();
    test_windmill();
    test_ladder();
    test_climbs_land();
    test_transport_reqs();
    test_gnome();
    test_rooftop_marks();
    test_aggression_range();
    test_door_round_trip();
    test_door_ticks();
    test_door_diagonal();
    world_scratch_destroy(SC);
    world_content_index_destroy(&content);
    osrs_world_close(&s);
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures != 0;
}
