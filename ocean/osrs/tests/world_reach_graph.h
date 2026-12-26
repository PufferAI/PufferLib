/* Candidate routes, including mutually exclusive quest states. Nodes are the baked walk components and isolated shortcut
   landings. An op can leave from a tile touching the target or from its own remote origin:
   - every static loc placement and op, by what world_target_script binds: TRAVERSE lands where world_traverse_edge's edge does (unless
     every term of one of its ORed runs is NEVER), WSO_S_DOOR joins the tiles on both sides, WSO_S_OBSTACLE lands on the agility shortcut
     edge, WSO_S_PORTAL and WSO_S_ESS_PORTAL on wso_portal_exit, a quest handler lands on every TELEPORT, TELEPORT_REL, PASS_LOC and TRAVERSE of every branch of its graph (position conditions
     evaluated);
   - npc travel ops (world_npc_travel) as TRAVERSE edges, one per option (entry: the option index), and quest handlers of npc spawns (op and
     approach), of objs used on locs and npcs, and of areas entered;
   - world.bin edges the engine may not execute (RE_DATA).
   Each edge keeps the target its op clicks (t). The includer declares World* W and WorldAgent* AG: build() places AG on every op tile. */
#ifndef OSRS_WORLD_REACH_GRAPH_H
#define OSRS_WORLD_REACH_GRAPH_H

typedef enum { RE_TRAVERSE, RE_DOOR, RE_SHORTCUT, RE_QUEST_LOC, RE_QUEST_NPC, RE_QUEST_USE, RE_QUEST_AREA, RE_DATA, RE_KINDS } ReKind;
static const char* const RE_NAME[RE_KINDS] = {"traverse", "door", "shortcut", "quest loc", "quest npc", "quest use", "quest area", "data"};
static const char* const SOURCE_NAME[OSRS_WORLD_EDGE_SOURCE_COUNT] = {
    "transports", "agility_shortcuts", "teleportation_levers", "teleportation_portals", "canoes", "minecarts", "wilderness_obelisks",
    "spirit_trees", "fairy_rings", "magic_mushtrees", "hot_air_balloons", "gnome_gliders", "boats", "ships", "charter_ships", "magic_carpets",
    "quetzals", "generic_climb_up", "generic_climb_down"};

/* ref: loc or npc cache id (quest kinds, door, traverse), area index, or world.bin edge index (data). has: obj a quest branch holds,
   lacks: obj a quest branch does not hold (the edge is open only without it).
   req: the traversal requirement of a TRAVERSE edge. entry: the quest graph entry node of a quest edge, an npc TRAVERSE edge's option. plain: a quest edge whose walk
   from the entry passed only effects and position branches (evaluated at at), so one click from at takes it. view: the multiloc or multinpc
   view a quest loc or npc edge's handler or a quest multiloc's TRAVERSE edge belongs to, the multinpc view carrying an npc TRAVERSE edge's op
   (OSRS_QUEST_NONE otherwise); the edge is open only while the agent sees that view. move: the effect node of a quest edge's move.
   transport: world.bin edge index plus one for a traversal of a specific data row, zero otherwise. */
typedef struct {
    uint32_t from, to, at, dest, ref;
    uint16_t has, lacks, req, entry;
    uint8_t kind, plain;
    WorldTarget t;
    uint16_t view, move;
    uint32_t transport;
} REdge;

static uint16_t rg_entry = OSRS_QUEST_NODE_END, rg_view = OSRS_QUEST_NONE, rg_lacks = OSRS_OBJ_NONE, rg_move = OSRS_QUEST_NODE_END;
static int rg_plain;

static const OsrsWorldReachMap* M;
static REdge* edges;
static uint32_t n_edges, cap_edges;

/* A shortcut can land where no walk step enters. Keep that tile distinct from both banks so a second click is still required. */
static uint32_t *rg_stops, rg_n_stops;

static uint32_t rg_components(void) { return M->comp_count + rg_n_stops; }

static uint32_t comp(uint32_t tile) {
    uint32_t c = osrs_world_reach_comp(M, W->s, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile));
    if (c) return c;
    for (uint32_t i = 0; i < rg_n_stops; i++)
        if (rg_stops[i] == tile) return M->comp_count + i + 1;
    return 0;
}

/** Component of tile, else of the first enterable tile within r of it. */
static uint32_t comp_near(uint32_t tile, int r) {
    int x = (int)osrs_world_tile_x(tile), y = (int)osrs_world_tile_y(tile), plane = (int)osrs_world_tile_plane(tile);
    for (int d = 0; d <= r; d++)
        for (int dx = -d; dx <= d; dx++)
            for (int dy = -d; dy <= d; dy++) {
                uint32_t c = comp(osrs_world_pack_tile((uint32_t)(x + dx), (uint32_t)(y + dy), (uint32_t)plane));
                if (c && (!d || c <= M->comp_count)) return c;
            }
    return 0;
}

static int add(ReKind kind, uint32_t at, uint32_t dest, uint32_t ref, uint16_t has, const WorldTarget* t) {
    uint32_t a = kind == RE_DATA ? comp_near(at, 1) : comp(at), b = comp_near(dest, 1);
    if (!a || !b || a == b) return 0;
    if (n_edges == cap_edges) {
        cap_edges = cap_edges ? cap_edges * 2 : 65536;
        edges = (REdge*)realloc(edges, sizeof(REdge) * cap_edges);
        if (!edges) world_abort("reach graph edge allocation failed");
    }
    int quest = kind == RE_QUEST_LOC || kind == RE_QUEST_NPC || kind == RE_QUEST_USE || kind == RE_QUEST_AREA;
    edges[n_edges++] = (REdge){a, b, at, dest, ref, has, quest ? rg_lacks : OSRS_OBJ_NONE, 0, quest ? rg_entry : OSRS_QUEST_NODE_END,
                               (uint8_t)kind, (uint8_t)rg_plain, *t, kind == RE_QUEST_LOC || kind == RE_QUEST_NPC ? rg_view : OSRS_QUEST_NONE,
                               quest ? rg_move : OSRS_QUEST_NODE_END, 0};
    return 1;
}

static void place(uint32_t tile) {
    AG->p.x = (int)osrs_world_tile_x(tile), AG->p.y = (int)osrs_world_tile_y(tile), AG->plane = (uint8_t)osrs_world_tile_plane(tile);
}

/** Enterable tiles from which t's op (ap 0) or its approach at WORLD_DEFAULT_AP_RANGE (ap 1) reaches it. */
static int reach_tiles(const WorldTarget* t, int ap, uint32_t* out) {
    WorldTarget a = *t;
    a.ap_range = WORLD_DEFAULT_AP_RANGE;
    WorldRect r = world_target_rect(W, &a);
    uint32_t plane = t->kind == WORLD_TARGET_NPC ? W->npcs[t->handle].plane : osrs_world_tile_plane(t->tile);
    int m = ap ? WORLD_DEFAULT_AP_RANGE : 1, n = 0;
    for (int x = r.x - m; x < r.x + r.w + m; x++)
        for (int y = r.y - m; y < r.y + r.h + m; y++) {
            uint32_t tile = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, plane);
            if (!comp(tile)) continue;
            place(tile);
            if (ap ? world_target_ap_reach(W, AG, &a) : world_target_op_reach(W, AG, &a)) out[n++] = tile;
        }
    return n;
}

/* compile_req emits a single NEVER for an impossible conjunction. */
static int req_never(uint16_t r) {
    return !world_traverse_req_possible(WORLD_ENV_REQ_FIRST[r], WORLD_ENV_REQ_FIRST[r + 1]);
}

/** A same-origin alternative cannot win if it requires a value that already admits the earlier row. Multi-term gates
    remain candidates; the driver checks the selected edge against the actual account before routing. */
static int req_preempts(uint16_t earlier, uint16_t later) {
    uint16_t i = WORLD_ENV_REQ_FIRST[earlier], j = WORLD_ENV_REQ_FIRST[later];
    if (earlier == later || i == WORLD_ENV_REQ_FIRST[earlier + 1]) return 1;
    if (i + 1 != WORLD_ENV_REQ_FIRST[earlier + 1] || j + 1 != WORLD_ENV_REQ_FIRST[later + 1]) return 0;
    const OsrsWorldReqTerm *a = &WORLD_ENV_REQ_TERM[i], *b = &WORLD_ENV_REQ_TERM[j];
    return a->kind >= OSRS_WORLD_REQ_VAR_EQ && b->kind == OSRS_WORLD_REQ_VAR_EQ && a->id == b->id && a->lo == b->lo && a->hi == b->hi &&
           world_req_var_met(a, b->value);
}

static uint32_t traverse_landing(const WorldTarget* t, const OsrsWorldEdge* e) {
    if (world_generic_climb(e)) {
        uint32_t dest;
        return world_climb_landing(W, AG, t, e, &dest) == WORLD_MSG_NONE ? dest : OSRS_WORLD_NO_TILE;
    }
    if (e->source == OSRS_WORLD_EDGE_AGILITY_SHORTCUTS || world_shortcut((uint16_t)W->s->loc_def_cache_id[t->type])) return e->dest;
    return world_resolve_landing(W->s, e->dest);
}

static uint32_t visit_gen, visited[65536];

/** Every branch of the quest graph from node with the agent at at (position conditions evaluated, false branches first): its moves become
    edges, labelled with the first obj a true branch holds and the first obj a false branch does not. */
static void quest_walk(uint16_t node, const WorldTarget* t, uint32_t at, ReKind kind, uint32_t ref, uint16_t has, uint16_t lacks, int plain) {
    for (;;) {
        if (node == OSRS_QUEST_NODE_END || visited[node] == visit_gen) return;
        visited[node] = visit_gen;
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[node];
        if (x->kind == OSRS_QN_MENU) {
            for (int k = 0; k < x->a; k++) quest_walk(OSRS_QUEST_OPTIONS[x->b + k].target, t, at, kind, ref, has, lacks, 0);
            return;
        }
        if (x->kind == OSRS_QN_LOCK) {
            quest_walk(x->alt, t, at, kind, ref, has, lacks, 0);
            node = x->next, plain = 0;
            continue;
        }
        if (x->kind == OSRS_QN_BRANCH) {
            place(at);
            if (x->a == OSRS_QC_LOC_SIDE || x->a == OSRS_QC_LOC_AXIS || x->a == OSRS_QC_IN_AREA || x->a == OSRS_QC_LOC_IN_AREA) {
                node = world_quest_cond(W, 0, x, t) ? x->alt : x->next;
                continue;
            }
            quest_walk(x->next, t, at, kind, ref, has, x->a == OSRS_QC_HAS && x->c <= 1 && lacks == OSRS_OBJ_NONE ? (uint16_t)x->b : lacks, 0);
            has = x->a == OSRS_QC_HAS && has == OSRS_OBJ_NONE ? x->b : has;
            node = x->alt, plain = 0;
            continue;
        }
        if (x->kind == OSRS_QN_EFFECT) {
            place(at);
            rg_plain = plain, rg_lacks = lacks, rg_move = node;
            uint32_t shape = (uint32_t)t->shape_angle >> 2;
            if (x->a == OSRS_QE_TELEPORT) add(kind, at, (uint32_t)x->c, ref, has, t);
            if (x->a == OSRS_QE_TELEPORT_REL)
                add(kind, at, osrs_world_pack_tile((uint32_t)(AG->p.x + (int16_t)(x->c & 0xFFFF)), (uint32_t)(AG->p.y + (int16_t)((uint32_t)x->c >> 16)),
                                         (uint32_t)(AG->plane + (int16_t)x->b)),
                    ref, has, t);
            if (x->a == OSRS_QE_PASS_LOC && t->kind == WORLD_TARGET_LOC && (shape == 0 || shape == 10 || shape == 11))
                add(kind, at, world_quest_pass_tile(W, AG, t), ref, has, t);
            const OsrsWorldEdge* e = x->a == OSRS_QE_TRAVERSE && t->kind == WORLD_TARGET_LOC
                                         ? world_traverse_edge(W, t, world_loc_view(W, AG, t->type), AG->p.x, AG->p.y, AG->plane)
                                         : NULL;
            if (e && !req_never(e->req)) {
                uint32_t dest = traverse_landing(t, e);
                if (dest != OSRS_WORLD_NO_TILE) add(kind, at, dest, ref, has, t);
            }
        }
        node = x->next;
    }
}

/** Walks the entry of (kind, type or one of its quest views, obj, op, tile) from every tile in at, or for an approach op from every tile
    in t's ap reach. */
static void quest_entries(int qkind, int multi, uint16_t type, int obj, int op, uint32_t tile, const WorldTarget* t, const uint32_t* at, int n,
                          ReKind kind, uint32_t ref) {
    const OsrsQuestMulti* m = world_quest_multi(multi, type);
    int views = m ? m->count : 1;
    WorldTarget op_t = *t;
    if (t->kind == WORLD_TARGET_NPC) op_t.op = (uint8_t)(op & ~OSRS_QUEST_OP_AP);
    t = &op_t;
    static uint32_t ap_at[4096];
    for (int j = 0; j < views; j++) {
        uint16_t view = m ? OSRS_QUEST_MULTI_TYPES[m->first + j] : type;
        rg_view = m ? view : OSRS_QUEST_NONE;
        uint16_t entry = view == OSRS_QUEST_NONE ? OSRS_QUEST_NODE_END : osrs_quest_trigger_entry(qkind, view, obj, op, tile);
        if (entry != OSRS_QUEST_NODE_END && (op & OSRS_QUEST_OP_AP) && at != ap_at) at = ap_at, n = reach_tiles(t, 1, ap_at);
        for (int i = 0; i < n && entry != OSRS_QUEST_NODE_END; i++) {
            visit_gen++;
            rg_entry = entry;
            quest_walk(entry, t, at[i], kind, ref, OSRS_OBJ_NONE, OSRS_OBJ_NONE, 1);
        }
    }
}

/** Touch tiles are shared by all ops. A remote start belongs only to the op and view that select its origin. */
static void traverse_edges(const OsrsWorldLoc* l, const WorldTarget* t, uint16_t view, int quest, const uint32_t* at, int n) {
    if (view == WORLD_NONE16) return;
    const OsrsWorldEdge* first = W->s->edges + l->edge_first;
    for (int i = 0; i < n + l->edge_count; i++) {
        const OsrsWorldEdge* remote = i < n ? NULL : &first[i - n];
        uint32_t here = remote ? remote->origin : at[i];
        place(here);
        if (remote && (AG->plane != osrs_world_tile_plane(t->tile) || !comp(here) || world_loc_touch(W, t, AG->p.x, AG->p.y))) continue;
        const OsrsWorldEdge* pick = world_traverse_edge(W, t, view, AG->p.x, AG->p.y, AG->plane);
        if (!pick || (remote && remote != pick)) continue;
        for (const OsrsWorldEdge* e = pick; e < first + l->edge_count; e++) {
            if (e != pick && (e->origin != pick->origin || !world_traverse_matches(W, t->type, pick->op, e) || req_preempts(pick->req, e->req))) continue;
            if (req_never(e->req)) continue;
            uint32_t dest = traverse_landing(t, e);
            if (dest == OSRS_WORLD_NO_TILE || !add(RE_TRAVERSE, here, dest, W->s->loc_def_cache_id[t->type], OSRS_OBJ_NONE, t)) continue;
            REdge* r = &edges[n_edges - 1];
            r->req = e->req;
            r->view = quest ? (uint16_t)W->s->loc_def_cache_id[view] : OSRS_QUEST_NONE;
            r->transport = (uint32_t)(e - W->s->edges) + 1;
        }
    }
}

static void loc_edges(uint32_t src, uint32_t tile) {
    const OsrsWorldLoc* l = &W->s->locs[src];
    const OsrsWorldLocDef* d = &W->s->loc_defs[l->def];
    uint32_t cache = W->s->loc_def_cache_id[l->def];
    int quest = d->multi_count && world_quest_multi(OSRS_QUEST_MULTI_LOC, (int)cache);
    const WorldTarget placement = {.tile = tile, .type = l->def, .kind = WORLD_TARGET_LOC, .shape_angle = l->shape_angle};
    WorldTarget t = placement;
    uint32_t at[512];
    int n = -1;
    for (uint8_t op = 1; op <= 5; op++) {
        t.op = op;
        uint16_t s = world_target_script(W, &t, WORLD_TRIGGER_OP), ap = world_target_script(W, &t, WORLD_TRIGGER_AP);
        if (!s && !ap) continue;
        if (n < 0) n = reach_tiles(&placement, 0, at);
        if (world_quest_owns(s) || world_quest_owns(ap)) {
            quest_entries(OSRS_QT_OPLOC, OSRS_QUEST_MULTI_LOC, (uint16_t)cache, OSRS_QUEST_NONE, op, tile, &t, at, n, RE_QUEST_LOC, cache);
            quest_entries(OSRS_QT_OPLOC, OSRS_QUEST_MULTI_LOC, (uint16_t)cache, OSRS_QUEST_NONE, op | OSRS_QUEST_OP_AP, tile, &t, at, n, RE_QUEST_LOC, cache);
            continue;
        }
        if (s == WORLD_SCRIPT_TRAVERSE) {
            for (int v = 0; v < (quest ? d->multi_count : 1); v++) {
                uint16_t view = quest ? W->s->multi_targets[d->multi_first + v] : osrs_world_loc_shown(W->s, l->def);
                traverse_edges(l, &t, view, quest, at, n);
            }
            continue;
        }
        for (int i = 0; i < n; i++) {
            place(at[i]);
            if (s == WSO_S_PORTAL || s == WSO_S_ESS_PORTAL)
                add(RE_TRAVERSE, at[i], wso_portal_exit(W->s, W->skill->other->ix, l->def, op, AG->cold->ess_teleporter), cache, OSRS_OBJ_NONE, &t);
            if (s == WSO_S_DOOR)
                for (int j = 0; j < n; j++) add(RE_DOOR, at[i], at[j], cache, OSRS_OBJ_NONE, &t);
            if (s == WSO_S_OBSTACLE) {
                int shortcut = 0;
                for (uint32_t e = l->edge_first; e < (uint32_t)l->edge_first + l->edge_count; e++)
                    shortcut |= W->s->edges[e].source == OSRS_WORLD_EDGE_AGILITY_SHORTCUTS;
                const SkillObstacle* ob = &SKILL_OBSTACLE[SKILL_ROWS[W->skill->other->ix->def_obstacle[l->def]].aux];
                uint32_t ticks;
                if (shortcut && wso_side_ok(ob->side, AG->p.x, AG->p.y, (int)osrs_world_tile_x(t.tile), (int)osrs_world_tile_y(t.tile)))
                    add(RE_SHORTCUT, at[i], wso_edge_dest(W, AG, &t, &ticks), cache, OSRS_OBJ_NONE, &t);
            }
        }
    }
    for (uint32_t e = l->edge_first; e < (uint32_t)l->edge_first + l->edge_count; e++)
        if (W->s->edges[e].dest != OSRS_WORLD_NO_TILE) add(RE_DATA, W->s->edges[e].origin, W->s->edges[e].dest, e, OSRS_OBJ_NONE, &placement);
}

static void build(void) {
    const OsrsWorldStatic* s = W->s;
    uint32_t cap = 0;
    for (uint32_t i = 0; i < s->edge_count; i++) {
        const OsrsWorldEdge* e = &s->edges[i];
        if (e->source != OSRS_WORLD_EDGE_AGILITY_SHORTCUTS || e->dest == OSRS_WORLD_NO_TILE || comp(e->dest)) continue;
        if (rg_n_stops == cap) {
            cap = cap ? cap * 2 : 16;
            rg_stops = (uint32_t*)realloc(rg_stops, cap * sizeof(uint32_t));
            if (!rg_stops) world_abort("reach graph landing allocation failed");
        }
        rg_stops[rg_n_stops++] = e->dest;
    }
    for (uint32_t zone = 256; zone < s->slot_count << 8; zone++) {
        uint32_t count;
        const OsrsWorldLoc* locs = osrs_world_zone_locs(s, zone, &count);
        uint32_t base = (uint32_t)(locs - s->locs);
        for (uint32_t i = 0; i < count; i++)
            if (!world_loc_hidden(W, base + i)) loc_edges(base + i, world_zone_tile_packed(s, zone, locs[i].tile));
    }
    uint32_t at[4096];
    for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
        WorldTarget t = {.handle = i, .type = world_npc_type(W, i), .kind = WORLD_TARGET_NPC};
        int n = reach_tiles(&t, 0, at);
        for (int op = 1; op <= 5; op++) {
            t.op = (uint8_t)op;
            int travels = world_target_script(W, &t, WORLD_TRIGGER_OP) == WORLD_SCRIPT_NPC_TRAVEL;
            for (const WorldEnvNpcTravel* r = world_npc_travel(i, (uint8_t)op);
                 travels && r && r < WORLD_ENV_NPC_TRAVEL + WORLD_ENV_NPC_TRAVELS && r->spawn == i && r->op == op; r++)
                for (int k = 0; k < r->n; k++) {
                    const OsrsWorldEdge* g = &s->edges[WORLD_ENV_NPC_TRAVEL_OPT[r->first + k].edge];
                    for (int j = 0; j < n; j++)
                        if (add(RE_TRAVERSE, at[j], g->dest, t.type, OSRS_OBJ_NONE, &t)) {
                            REdge* edge = &edges[n_edges - 1];
                            edge->req = g->req, edge->entry = (uint16_t)k, edge->view = r->view;
                            edge->transport = WORLD_ENV_NPC_TRAVEL_OPT[r->first + k].edge + 1;
                        }
                }
            quest_entries(OSRS_QT_OPNPC, OSRS_QUEST_MULTI_NPC, t.type, OSRS_QUEST_NONE, op, OSRS_QUEST_ANY_TILE, &t, at, n, RE_QUEST_NPC, t.type);
            quest_entries(OSRS_QT_OPNPC, OSRS_QUEST_MULTI_NPC, t.type, OSRS_QUEST_NONE, op | OSRS_QUEST_OP_AP, OSRS_QUEST_ANY_TILE, &t, at, n, RE_QUEST_NPC,
                          t.type);
        }
        for (int q = 0; q < OSRS_QUEST_TRIGGER_COUNT; q++)
            if (OSRS_QUEST_TRIGGERS[q].kind == OSRS_QT_USE_ON_NPC) {
                t.op = WORLD_OP_USE, t.use_obj = OSRS_QUEST_TRIGGERS[q].obj;
                quest_entries(OSRS_QT_USE_ON_NPC, OSRS_QUEST_MULTI_NPC, world_npc_type(W, i), OSRS_QUEST_TRIGGERS[q].obj, OSRS_QUEST_TRIGGERS[q].op,
                              OSRS_QUEST_ANY_TILE, &t, at, n, RE_QUEST_USE, t.type);
            }
        for (uint32_t e = sp->edge_first; e < (uint32_t)sp->edge_first + sp->edge_count; e++)
            if (s->edges[e].dest != OSRS_WORLD_NO_TILE) add(RE_DATA, s->edges[e].origin, s->edges[e].dest, e, OSRS_OBJ_NONE, &t);
    }
    for (int q = 0; q < OSRS_QUEST_TRIGGER_COUNT; q++) {
        const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[q];
        if (tr->kind != OSRS_QT_USE_ON_LOC) continue;
        for (uint32_t zone = 256; zone < s->slot_count << 8; zone++) {
            uint32_t count;
            const OsrsWorldLoc* locs = osrs_world_zone_locs(s, zone, &count);
            for (uint32_t i = 0; i < count; i++) {
                uint32_t cache = s->loc_def_cache_id[locs[i].def], tile = world_zone_tile_packed(s, zone, locs[i].tile);
                const OsrsQuestMulti* m = world_quest_multi(OSRS_QUEST_MULTI_LOC, (int)cache);
                int match = cache == tr->type;
                for (int j = 0; m && j < m->count; j++) match |= OSRS_QUEST_MULTI_TYPES[m->first + j] == tr->type;
                if (!match || (tr->tile != OSRS_QUEST_ANY_TILE && tr->tile != tile)) continue;
                WorldTarget t = {.tile = tile, .type = locs[i].def, .kind = WORLD_TARGET_LOC, .op = WORLD_OP_USE, .shape_angle = locs[i].shape_angle,
                                 .use_obj = tr->obj};
                int n = reach_tiles(&t, (tr->op & OSRS_QUEST_OP_AP) != 0, at);
                for (int k = 0; k < n; k++) {
                    visit_gen++;
                    rg_entry = tr->entry;
                    quest_walk(tr->entry, &t, at[k], RE_QUEST_USE, cache, tr->obj, OSRS_OBJ_NONE, 0);
                }
            }
        }
    }
    for (int q = 0; q < OSRS_QUEST_ENTER_COUNT; q++) {
        const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[OSRS_QUEST_ENTERS[q]];
        const OsrsQuestArea* r = &OSRS_QUEST_AREAS[tr->type];
        for (uint32_t x = r->x0; x <= r->x1; x++)
            for (uint32_t y = r->y0; y <= r->y1; y++) {
                uint32_t tile = osrs_world_pack_tile(x, y, r->plane);
                if (!comp(tile)) continue;
                visit_gen++;
                rg_entry = tr->entry;
                quest_walk(tr->entry, &WORLD_NO_TARGET, tile, RE_QUEST_AREA, tr->type, OSRS_OBJ_NONE, OSRS_OBJ_NONE, 0);
            }
    }
}

/* Shortest paths over the original components. world_drive.h builds its own index over door-connected components instead. */
typedef struct {
    uint32_t d, c;
} RgHeapItem;

static uint32_t *rg_first, *rg_order, *rg_dist;
static RgHeapItem* rg_heap;
static uint32_t rg_heap_n;

static int rg_cmp_from(const void* a, const void* b) {
    const REdge *x = &edges[*(const uint32_t*)a], *y = &edges[*(const uint32_t*)b];
    return x->from < y->from ? -1 : x->from > y->from;
}

static inline void rg_build_indexed(World* w) {
    W = w, AG = &w->agents[0], M = &w->reach->baked;
    WorldAgent saved = *AG;
    build();
    *AG = saved;
    uint32_t n = rg_components() + 1;
    rg_first = (uint32_t*)calloc((size_t)n + 1, sizeof(uint32_t));
    rg_order = (uint32_t*)malloc(sizeof(uint32_t) * n_edges);
    rg_dist = (uint32_t*)malloc(sizeof(uint32_t) * n);
    rg_heap = (RgHeapItem*)malloc(sizeof(RgHeapItem) * ((size_t)n_edges + 1));
    if (!rg_first || !rg_order || !rg_dist || !rg_heap) world_abort("reach graph index allocation failed");
    for (uint32_t i = 0; i < n_edges; i++) rg_order[i] = i, rg_first[edges[i].from + 1]++;
    qsort(rg_order, n_edges, sizeof(uint32_t), rg_cmp_from);
    for (uint32_t c = 0; c < n; c++) rg_first[c + 1] += rg_first[c];
}

static void rg_heap_push(uint32_t d, uint32_t c) {
    uint32_t i = rg_heap_n++;
    for (; i && rg_heap[(i - 1) / 2].d > d; i = (i - 1) / 2) rg_heap[i] = rg_heap[(i - 1) / 2];
    rg_heap[i] = (RgHeapItem){d, c};
}

static RgHeapItem rg_heap_pop(void) {
    RgHeapItem top = rg_heap[0], last = rg_heap[--rg_heap_n];
    uint32_t i = 0;
    for (uint32_t k; (k = 2 * i + 1) < rg_heap_n; i = k) {
        if (k + 1 < rg_heap_n && rg_heap[k + 1].d < rg_heap[k].d) k++;
        if (rg_heap[k].d >= last.d) break;
        rg_heap[i] = rg_heap[k];
    }
    rg_heap[i] = last;
    return top;
}

static inline uint32_t rg_engine_cost(const REdge* e) { return e->kind == RE_DATA ? 0 : e->kind == RE_DOOR ? 1 : 20; }

static inline uint32_t rg_data_cost(const REdge* e) { return e->kind == RE_DATA ? 1000 : rg_engine_cost(e); }

/** A zero cost excludes the edge. Each search returns its own parents: WORLD_NONE32 if unreached, start for the root,
    otherwise the incoming edge encoded for rg_parent_edge. Keep the first path on equal cost. */
static inline uint32_t* rg_paths(uint32_t start, uint32_t (*cost)(const REdge*)) {
    uint32_t n = rg_components() + 1;
    uint32_t* parent = (uint32_t*)malloc(sizeof(uint32_t) * n);
    if (!parent) world_abort("reach graph parent allocation failed");
    for (uint32_t c = 0; c < n; c++) parent[c] = WORLD_NONE32, rg_dist[c] = UINT32_MAX;
    parent[start] = start, rg_dist[start] = 0;
    rg_heap_push(0, start);
    while (rg_heap_n) {
        RgHeapItem h = rg_heap_pop();
        if (h.d != rg_dist[h.c]) continue;
        for (uint32_t k = rg_first[h.c]; k < rg_first[h.c + 1]; k++) {
            const REdge* e = &edges[rg_order[k]];
            uint32_t step = cost(e);
            if (!step) continue;
            uint32_t d = h.d + step;
            if (d >= rg_dist[e->to]) continue;
            rg_dist[e->to] = d, parent[e->to] = WORLD_NONE32 - 1 - rg_order[k];
            rg_heap_push(d, e->to);
        }
    }
    return parent;
}

static inline const REdge* rg_parent_edge(const uint32_t* parent, uint32_t c) { return &edges[WORLD_NONE32 - 1 - parent[c]]; }

#endif
