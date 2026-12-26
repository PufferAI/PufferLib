/* The bot walk across planes and regions on the engine's own transports (world_bot.h: wbot_walk down wbot_field_build fields), from the
   Lumbridge spawn: up Lumbridge Castle's stairs to its top-floor bank, back down to the courtyard, down the Wizards' Tower ladder to
   Sedridor in its basement, back up and through the Al Kharid gate to Ellis, paying its toll. Each leg within a tick budget. Then from
   every known area off the surface (wbot_fields_create) and every exit portal (the rune essence mine, the altars) but the GAPS a walk
   to a fight site whose field misses many of them: the exit field takes the bot out with no blind tick. Then every agility shortcut
   edge the bot may take runs in the engine (shortcuts). */
#include "ocean/osrs/tests/world_bot_fixture.h"

static int failures;

/* Known areas and portals no walk leaves (the gap: why): a listed one that walks out fails the test until it is dropped from the list. */
static const struct {
    int x, y, plane;
    const char* gap;
} GAPS[] = {
    {2830, 9521, 1, "Karamja Volcano dungeon: its way up lands on Karamja, left only by a ship (an npc travel op, no edge)"},
    {2121, 4833, 0, "cosmic altar: its portals land in Zanaris (2405,4381), left only through a fairy ring or the shed door"},
    {2142, 4812, 0, "cosmic altar: its portals land in Zanaris (2405,4381), left only through a fairy ring or the shed door"},
    {2142, 4854, 0, "cosmic altar: its portals land in Zanaris (2405,4381), left only through a fairy ring or the shed door"},
    {2163, 4833, 0, "cosmic altar: its portals land in Zanaris (2405,4381), left only through a fairy ring or the shed door"},
    {2208, 4829, 0, "death altar: its portal lands at 1863,4639, off the exit field"},
    {2335, 4825, 0, "wrath altar: its portal lands at 2447,2822, off the exit field"},
    {2400, 4834, 0, "nature altar: its portal lands on Karamja (2865,3022), left only by a ship"},
    {2464, 4817, 0, "law altar: its portal lands on Entrana (2858,3378), left only by a ship"},
    {2852, 10060, 1, "Trollheim Stronghold: exits at y>=3646, off the Lumbridge exit field"},
    {2852, 10109, 1, "Trollheim Stronghold: exits at y>=3646, off the Lumbridge exit field"},
    {2845, 10051, 2, "Trollheim Stronghold: exits at y>=3646, off the Lumbridge exit field"},
    {2845, 10108, 2, "Trollheim Stronghold: exits at y>=3646, off the Lumbridge exit field"},
    {2830, 10077, 2, "Trollheim Stronghold: exits at 2831,3676, off the Lumbridge exit field"},
    {2837, 10196, 1, "Keldagrim: exits at y>=3646 or boatman NPC, off the Lumbridge exit field"},
    {2896, 10188, 1, "Keldagrim: exits at y>=3646 or boatman NPC, off the Lumbridge exit field"},
    {2930, 10179, 1, "Keldagrim: exits at y>=3646 or boatman NPC, off the Lumbridge exit field"},
    {2865, 10198, 2, "Keldagrim: exits at y>=3646 or boatman NPC, off the Lumbridge exit field"},
    {3091, 3104, 1, "Tutorial Island upper floor: off the mainland"},
};

/* From the tile nearest (cx, cy, plane) the exit field reaches (within WBOT_AREA_R), the bot's walk to the fight site, skipping delayed
   ticks as wbot_act does: out onto the fight field's surface within 1500 ticks with no blind tick, unless (cx, cy, plane) is a GAP. */
static void leave(WenvVec* v, WbotStatic* bs, const WbotField* fight, const Wsite* site, int cx, int cy, int plane, const char* what) {
    int px = -1, py = -1, gap = 0;
    for (int rr = 0; rr <= WBOT_AREA_R && px < 0; rr++)
        for (int dx = -rr; dx <= rr && px < 0; dx++)
            for (int dy = -rr; dy <= rr && px < 0; dy++)
                if (osrs_world_step(bs->s, (uint32_t)(cx + dx), (uint32_t)(cy + dy), (uint32_t)plane) && wbot_field_dist(&bs->exit, cx + dx, cy + dy, plane) != WBOT_INF)
                    px = cx + dx, py = cy + dy;
    for (size_t g = 0; g < sizeof(GAPS) / sizeof(GAPS[0]); g++) gap |= GAPS[g].x == cx && GAPS[g].y == cy && GAPS[g].plane == plane;
    if (px < 0) {
        printf("%s: %s %d,%d,%d: no tile the exit field reaches\n", gap ? "known gap" : "FAIL", what, cx, cy, plane);
        failures += !gap;
        return;
    }
    World* w = v->envs[0].world;
    Agent* ag = &v->envs[0].agents[0];
    world_agent_place(w, 0, (uint32_t)px, (uint32_t)py, (uint32_t)plane);
    for (int h = 0; h < WHEAD_N; h++) ag->actions[h] = 0;
    wenv_step(v);
    WbotState b;
    memset(&b, 0, sizeof(b));
    uint32_t t = 0, blind = 0;
    for (; t < 1500; t++) {
        WbotView view;
        wbot_view(&view, ag->observations);
        int act[WHEAD_N] = {0};
        b.t++, b.blind = 0;
        if (view.plane == 0 && view.y < 4500 && wbot_layer_at(fight, view.x, view.y, 0) >= 0) break;
        if (!view.delayed && wbot_walk(bs, &b, &view, ag->observations, ag->action_mask, site->x, site->y, 0, 1, fight, act) == WBOT_THERE) break;
        blind += b.blind;
        if (!view.run_on && ag->action_mask[WMASK_SIDE + WACT_SIDE_RUN]) act[WHEAD_SIDE] = WACT_SIDE_RUN;
        for (int h = 0; h < WHEAD_N; h++) ag->actions[h] = (float)act[h];
        wenv_step(v);
    }
    int out = blind == 0 && t < 1500;
    printf("%s%s %d,%d,%d from %d,%d: %s after %u ticks, %u blind\n", out == gap ? "FAIL: " : "", what, cx, cy, plane, px, py,
           t < 1500 ? "on the fight field's surface" : "NOT OUT", t, blind);
    failures += out == gap;
}

/* Every agility shortcut edge every agent may take (wbot_req_free) from its origin, not delayed and kept at 250 Hitpoints (no npc where it
   lands kills it first): its op clicked, the engine lands the agent across it (on its dest's plane, nearer its dest than its origin) or
   rolls the fail within 40 ticks. */
static void shortcuts(WenvVec* v) {
    const OsrsWorldStatic* s = &world_env_static;
    World* w = v->envs[0].world;
    Agent* ag = &v->envs[0].agents[0];
    WorldAgent* a = &w->agents[0];
    int run = 0, refused = 0;
    for (uint32_t i = 0; i < s->loc_count; i++) {
        uint32_t t = world_zone_tile_packed(s, world_static_loc_zone(s, i), s->locs[i].tile);
        uint16_t d = s->locs[i].def, shown = osrs_world_loc_shown(s, d);
        for (uint32_t e = s->locs[i].edge_first; e < (uint32_t)s->locs[i].edge_first + s->locs[i].edge_count; e++) {
            const OsrsWorldEdge* g = &s->edges[e];
            if (g->source != OSRS_WORLD_EDGE_AGILITY_SHORTCUTS || g->dest == OSRS_WORLD_NO_TILE || !wbot_req_free(g->req) || shown == WORLD_NONE16) continue;
            uint8_t op = 1;
            while (op <= WOBS_OPS && s->loc_defs[shown].op[op - 1] != g->op) op++;
            for (int h = 0; h < WHEAD_N; h++) ag->actions[h] = 0;
            for (int k = 0; k < 40 && (a->delay_state == WORLD_DELAY_ACTIVE || a->frozen_until > w->tick); k++) wenv_step(v);
            a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS];
            world_agent_place(w, 0, osrs_world_tile_x(g->origin), osrs_world_tile_y(g->origin), osrs_world_tile_plane(g->origin));
            wenv_step(v), wenv_step(v);
            int c = 0, runs = 0;
            for (int k = 0; k < WOBS_LOCS && !c; k++) {
                const uint8_t* r = ag->observations + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
                uint32_t id = wbot_rec_id(r);
                if (!id) break;
                int cc = WACT_LOC + k * WOBS_OPS + op - 1;
                if (id - 1 == shown && osrs_world_pack_tile((uint32_t)(a->p.x + wobs_off_decode(r[2])), (uint32_t)(a->p.y + wobs_off_decode(r[3])), a->plane) == t && ag->action_mask[WMASK_PRIMARY + cc]) c = cc;
            }
            ag->actions[WHEAD_PRIMARY] = (float)c;
            for (int k = 0; c && k < 40 && !runs; k++) {
                a->p.current[OSRS_SKILL_HITPOINTS] = 250;
                wenv_step(v);
                ag->actions[WHEAD_PRIMARY] = 0;
                uint32_t dp = osrs_world_tile_plane(g->dest);
                runs = (a->plane == dp && (dp != osrs_world_tile_plane(g->origin) ||
                                           wbot_cheb(a->p.x, a->p.y, (int)osrs_world_tile_x(g->dest), (int)osrs_world_tile_y(g->dest)) <
                                               wbot_cheb(a->p.x, a->p.y, (int)osrs_world_tile_x(g->origin), (int)osrs_world_tile_y(g->origin)))) ||
                       (a->delay_state == WORLD_DELAY_ACTIVE && a->cold->resume_script == WORLD_SCRIPT_TRAVERSE_LAND && a->cold->resume_arg < 0);
            }
            run += runs, refused += !runs;
            if (!runs)
                printf("FAIL: shortcut loc %u %s at %u,%u,%u (%u,%u,%u -> %u,%u,%u) %s\n", s->loc_def_cache_id[d], osrs_world_op_name(s, g->op), osrs_world_tile_x(t), osrs_world_tile_y(t),
                       osrs_world_tile_plane(t), osrs_world_tile_x(g->origin), osrs_world_tile_y(g->origin), osrs_world_tile_plane(g->origin), osrs_world_tile_x(g->dest),
                       osrs_world_tile_y(g->dest), osrs_world_tile_plane(g->dest), "is refused"),
                    failures++;
        }
    }
    printf("agility shortcut edges every agent may take: %d run, %d refused\n", run, refused);
}

static void walk(WenvVec* v, WbotStatic* bs, WbotState* b, int x, int y, int plane, int r, uint32_t budget, const char* what) {
    WbotField f;
    wbot_field_build(bs, &f, osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane), r);
    Agent* ag = &v->envs[0].agents[0];
    const WorldAgent* a = &v->envs[0].world->agents[0];
    uint32_t t = 0;
    for (; t < budget; t++) {
        WbotView view;
        wbot_view(&view, ag->observations);
        int act[WHEAD_N] = {0};
        b->t++;
        if (wbot_walk(bs, b, &view, ag->observations, ag->action_mask, x, y, plane, r, &f, act) == WBOT_THERE) break;
        if (!view.run_on && ag->action_mask[WMASK_SIDE + WACT_SIDE_RUN]) act[WHEAD_SIDE] = WACT_SIDE_RUN;
        for (int h = 0; h < WHEAD_N; h++) ag->actions[h] = (float)act[h];
        wenv_step(v);
    }
    printf("%s: %s after %u ticks at %d,%d,%u (%u layers)\n", what, t < budget ? "there" : "NOT THERE", t, a->p.x, a->p.y, a->plane, f.n);
    failures += t == budget;
    for (uint32_t k = 0; k < f.n; k++) free(f.l[k].dist), free(f.l[k].dir);
}

/* A quest drop route must lead to a spawn the starting agent can actually wound. */
static void quest_kill_sites(const WbotStatic* bs, const WorldAgent* a) {
    const OsrsWorldStatic* s = bs->s;
    for (int k = 0; k < bs->n_ksrc; k++) {
        const WbotKillSrc* src = &bs->ksrc[k];
        for (int t = 0; t < src->n; t++) {
            uint32_t tile = src->tile[t], zone = osrs_world_spawn_zone(s, tile);
            int found = 0;
            for (uint32_t i = s->zone_npc_begin[zone]; i < s->zone_npc_begin[zone + 1]; i++) {
                const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
                if (sp->tile != tile || wbot_kill_p(sp->npc, src->obj) <= 0) continue;
                if (world_slayer_wounds(a, osrs_npc_def_index(sp->npc))) found = 1;
            }
            if (!found)
                printf("FAIL: no woundable source of %u at %u,%u,%u\n", src->obj, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile)), failures++;
        }
    }
}

/* A selected crafting item masks both equipping and removing a bow. A fleeing bot must still walk immediately. */
static void selected_item_equipment(WenvVec* v, const WbotStatic* bs) {
    Env* env = &v->envs[0];
    puf_reset(env);
    Agent* ag = &env->agents[0];
    WorldAgent* a = &env->world->agents[0];
    osrs_obj_inv_clear(&a->inv);
    if (!osrs_obj_inv_add(&a->inv, wbot_obj_named("knife"), 1) || !osrs_obj_inv_add(&a->inv, bs->tree_out[2], 1) ||
        !osrs_obj_inv_add(&a->inv, bs->shortbow, 1)) world_abort("bot equipment test: missing kit");
    wobs_invalidate(env->obs, 0);
    world_env_observe(env, 0);
    for (int slot = 0; slot < 2; slot++) {
        /* Select the knife before equipping, then the log before removing. */
        memset(ag->actions, 0, WHEAD_N * sizeof(float));
        ag->actions[WHEAD_INV] = WACT_INV_USE + slot;
        wenv_step(v);
        if (ag->observations[WOBS_SEL_AT] != 128) world_abort("bot equipment test: item not selected");
        WbotState b;
        int act[WHEAD_N];
        if (slot == 1) {
            wbot_init(bs, &b, WBOT_COMBAT);
            b.fleeing = 1;
            b.fx = a->p.x - 1, b.fy = a->p.y;
            wbot_act(bs, &b, env->world, 0, ag->observations, ag->action_mask, act);
            if (act[WHEAD_PRIMARY] < WACT_WALK || act[WHEAD_PRIMARY] >= WACT_NPC || act[WHEAD_EQUIP] || act[WHEAD_INV])
                printf("FAIL: bow removal interrupted flight\n"), failures++;
        }
        wbot_init(bs, &b, slot == 0 ? WBOT_RANGED : WBOT_COMBAT);
        uint16_t want = slot == 0 ? bs->shortbow : OSRS_OBJ_NONE;
        for (int t = 0; t < WOBS_UNEQUIP_CD + 3 && world_agent_worn_obj(a, GEAR_SLOT_WEAPON) != want; t++) {
            wbot_act(bs, &b, env->world, 0, ag->observations, ag->action_mask, act);
            for (int h = 0; h < WHEAD_N; h++) ag->actions[h] = (float)act[h];
            wenv_step(v);
        }
        if (world_agent_worn_obj(a, GEAR_SLOT_WEAPON) != want) {
            printf("FAIL: selected item blocked %s\n", slot == 0 ? "equipping bow" : "removing bow");
            failures++;
            return;
        }
    }
}

static void first_loss(WenvVec* v, const WbotStatic* bs) {
    Env* e = v->envs;
    puf_reset(e);
    memset(v->act, 0, sizeof(float) * WHEAD_N);
    World* w = e->world;
    WorldAgent* a = &w->agents[0];
    osrs_obj_inv_clear(&a->inv);
    if (!osrs_obj_inv_add(&a->inv, bs->bar, 6)) world_abort("bot first loss: missing bronze bars");
    a->c.q->in[a->c.in_n++] = (WorldHitIn){w->tick + 1, 0, a->p.current[OSRS_SKILL_HITPOINTS], ATTACK_STYLE_MELEE, 0};
    for (int t = 0; t < 12 && !world_death_intro_active(a); t++) wenv_step(v);
    if (!world_death_intro_active(a)) world_abort("bot first loss: no introduction");
    WbotState b;
    wbot_init(bs, &b, WBOT_MINE_SMELT);
    for (int t = 0; t < 4; t++) {
        wenv_bot_act(e, 0, bs, &b);
        wenv_step(v);
    }
    const WorldGrave* g = &w->combat.graves[0];
    if (a->modal != WORLD_MODAL_NONE || !g->n || g->expire_tick != w->tick + WORLD_GRAVE_TICKS ||
        !v->mask[WMASK_PRIMARY + WACT_GRAVE]) {
        printf("FAIL: scripted player did not finish first loss with a full grave clock and Loot available\n");
        failures++;
    }
}

int main(void) {
    const char* over[] = {"env.life_ticks=100000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    WbotStatic* bs = wenv_bot_static();
    quest_kill_sites(bs, &v.envs[0].world->agents[0]);
    WbotState b;
    memset(&b, 0, sizeof(b));
    walk(&v, bs, &b, 3208, 3221, 2, 3, 300, "Lumbridge Castle top-floor bank");
    walk(&v, bs, &b, 3222, 3218, 0, 1, 300, "down to the Lumbridge spawn");
    walk(&v, bs, &b, 3104, 9571, 0, 2, 900, "Sedridor, Wizards' Tower basement");
    osrs_obj_inv_add(&v.envs[0].world->agents[0].inv, WORLD_ENV_COINS, 10);
    walk(&v, bs, &b, 3276, 3193, 0, 3, 1200, "Ellis, Al Kharid, the gate's 10 gp toll paid");
    if (osrs_obj_inv_count(&v.envs[0].world->agents[0].inv, WORLD_ENV_COINS)) printf("FAIL: the toll was not paid\n"), failures++;
    size_t bytes = 0;
    for (uint32_t k = 0; k < bs->exit.n; k++) bytes += sizeof(uint32_t) * (size_t)bs->exit.l[k].w * bs->exit.l[k].h;
    printf("exit field: %u layers, %zu KB of distances, %u known areas, %u exit portals\n", bs->exit.n, bytes / 1024, bs->n_areas, bs->n_portals);
    const WbotField* fight = bs->work_field[WBOT_COMBAT][0];
    const Wsite* site = &bs->work[WBOT_COMBAT][0];
    for (uint32_t k = 0; k < bs->n_areas; k++)
        leave(&v, bs, fight, site, bs->areas[k].x + bs->areas[k].w / 2, bs->areas[k].y + bs->areas[k].h / 2, (int)bs->areas[k].plane, "area");
    for (uint32_t k = 0; k < bs->n_portals; k++)
        leave(&v, bs, fight, site, (int)osrs_world_tile_x(bs->portals[k]), (int)osrs_world_tile_y(bs->portals[k]), (int)osrs_world_tile_plane(bs->portals[k]), "portal");
    shortcuts(&v);
    selected_item_equipment(&v, bs);
    first_loss(&v, bs);
    Env* e = v.envs;
    puf_reset(e);
    Agent* ag = e->agents;
    OsrsObjInventory* inv = &e->world->agents[0].inv;
    osrs_obj_inv_clear(inv);
    if (!osrs_obj_inv_add(inv, 22521, 28)) world_abort("bot thieving test: missing pouches");
    wobs_invalidate(e->obs, 0);
    world_env_observe(e, 0);
    WbotView view;
    wbot_view(&view, ag->observations);
    wbot_init(bs, &b, WBOT_THIEVE);
    int act[WHEAD_N] = {0};
    wbot_pickpocket(bs, &b, &view, ag->observations, ag->action_mask, act);
    for (int h = 0; h < WHEAD_N; h++) ag->actions[h] = (float)act[h];
    wenv_step(&v);
    if (osrs_obj_inv_count(inv, WORLD_ENV_COINS) != 84) printf("FAIL: bot did not open a full stack of pouches\n"), failures++;
    wbot_static_free(bs);
    wenv_free(&v);
    if (failures) printf("FAIL: %d bot checks\n", failures);
    return failures != 0;
}
