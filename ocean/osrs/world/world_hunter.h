/* Hunter on the SKILL_ROWS TRAP rows: bird snares and box traps as world locs (w_loc_add, state changes re-add the loc so
   the loc log and region_rev move), creatures as their own NPC spawns that walk onto a set trap within 2 tiles, and butterfly or
   impling nets as an NPC Catch op. Timings Void Traps.kt / BirdSnare.kt / BoxTrap.kt / Butterfly.kt / Impling.kt (lay
   3 ticks after the arrive delay then step away, collapse 100 ticks after laying or resolving, catch 2 ticks after the
   creature lands, check or dismantle 2 ticks, net 2 ticks); trap counts wiki Bird snare (2, 3 at 40, 4 at 60, 5 at 80)
   plus one in the Wilderness (wiki Hunter training). Deviations from the live game: ARCHITECTURE.md DEVIATIONS (farming, hunter).
   Included by world_skill_other.h (scripts, wso_loot). */
#ifndef OSRS_WORLD_HUNTER_H
#define OSRS_WORLD_HUNTER_H

#include "ocean/osrs/world/world_skill.h"

#define WHT_TRAP_KINDS (sizeof(SKILL_TRAPS) / sizeof(SKILL_TRAPS[0]))
#define WHT_TRAPS_PER_AGENT 6
#define WHT_CANDS 32
#define WHT_SEEK_RANGE 2
#define WHT_CAND_RANGE 12
#define WHT_LIFE_TICKS 300
#define WHT_LAND_TICKS 2
#define WHT_LURE_TICKS 3
#define WHT_SHAPE_ANGLE (10 << 2)

typedef enum { WHT_SET, WHT_CATCHING, WHT_CAUGHT, WHT_FAILED } WhtState;
typedef enum { WHT_LOC_SET, WHT_LOC_FAILED, WHT_LOC_CAUGHT, WHT_LOC_KINDS } WhtLocKind;

enum { WHT_RNG_CATCH = 0x2B0, WHT_RNG_NET, WHT_RNG_JAR };

static const int WHT_AWAY[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

typedef struct {
    uint32_t spawn;
    uint16_t row, pad;
} WhtCreature;

typedef struct {
    uint16_t def[WHT_TRAP_KINDS][WHT_LOC_KINDS];
    uint16_t trap_defs[WHT_TRAP_KINDS * WHT_LOC_KINDS];
    WhtCreature* creatures[WHT_TRAP_KINDS];
    uint32_t creature_n[WHT_TRAP_KINDS];
} WhtIndex;

typedef struct {
    uint32_t src, tile, due, npc;
    uint32_t cand[WHT_CANDS];
    uint16_t row, cand_row[WHT_CANDS];
    uint16_t owner;
    uint8_t kind, state, cand_n, pad;
} WhtTrap;

typedef struct {
    const WhtIndex* ix;
    uint32_t n, cap;
    WhtTrap* traps;
} WhtWorld;

/* ---- index ---- */

static inline int wht_trap_kind(uint16_t obj) {
    for (int k = 0; k < (int)WHT_TRAP_KINDS; k++)
        if (SKILL_TRAPS[k].obj == obj) return k;
    return -1;
}

/** The cache loc's world.bin def (world_loc_keep.tsv keeps every trap loc in the bake). */
static inline uint16_t wht_def(const OsrsWorldStatic* s, uint32_t loc) {
    uint16_t def = osrs_world_def_of_cache_id(s, loc);
    if (def == OSRS_WORLD_NONE16) world_abort("wht: hunter trap loc missing from world.bin (world_loc_keep.tsv)");
    return def;
}

static inline WhtIndex* wht_index_create(const OsrsWorldStatic* s, const uint8_t* row_on) {
    WhtIndex* ix = (WhtIndex*)calloc(1, sizeof(WhtIndex));
    if (!ix) world_abort("wht: index allocation failed");
    for (uint32_t k = 0; k < WHT_TRAP_KINDS; k++) {
        uint32_t caught = WORLD_NONE32;
        for (int r = 0; r < SKILL_ROW_COUNT && caught == WORLD_NONE32; r++)
            if (SKILL_ROWS[r].kind == SKILL_ROW_TRAP && SKILL_HUNT[SKILL_ROWS[r].aux].trap_obj == SKILL_TRAPS[k].obj) caught = SKILL_HUNT[SKILL_ROWS[r].aux].caught_loc;
        ix->def[k][WHT_LOC_SET] = wht_def(s, SKILL_TRAPS[k].set_loc);
        ix->def[k][WHT_LOC_FAILED] = wht_def(s, SKILL_TRAPS[k].failed_loc);
        ix->def[k][WHT_LOC_CAUGHT] = wht_def(s, caught);
        for (int j = 0; j < WHT_LOC_KINDS; j++) ix->trap_defs[k * WHT_LOC_KINDS + j] = ix->def[k][j];
        ix->creatures[k] = (WhtCreature*)malloc((SKILL_SPOT_COUNT + 1) * sizeof(WhtCreature));
        if (!ix->creatures[k]) world_abort("wht: index allocation failed");
        for (uint32_t i = 0; i < SKILL_SPOT_COUNT; i++) {
            const SkillRow* row = &SKILL_ROWS[SKILL_SPOTS[i].row];
            if (row->kind == SKILL_ROW_TRAP && row_on[SKILL_SPOTS[i].row] && SKILL_HUNT[row->aux].trap_obj == SKILL_TRAPS[k].obj)
                ix->creatures[k][ix->creature_n[k]++] = (WhtCreature){SKILL_SPOTS[i].placement, SKILL_SPOTS[i].row, 0};
        }
    }
    return ix;
}

static inline void wht_index_destroy(WhtIndex* ix) {
    for (uint32_t k = 0; k < WHT_TRAP_KINDS; k++) free(ix->creatures[k]);
    free(ix);
}

static inline int wht_is_trap_def(const WhtIndex* ix, uint16_t def) {
    for (int i = 0; i < (int)(WHT_TRAP_KINDS * WHT_LOC_KINDS); i++)
        if (ix->trap_defs[i] == def) return 1;
    return 0;
}

/* ---- per world ---- */

static inline WhtWorld* wht_world_create(const WhtIndex* ix, uint32_t agents) {
    WhtWorld* h = (WhtWorld*)calloc(1, sizeof(WhtWorld));
    if (!h) world_abort("wht: world allocation failed");
    h->ix = ix;
    h->cap = (agents ? agents : 1) * WHT_TRAPS_PER_AGENT;
    h->traps = (WhtTrap*)calloc(h->cap, sizeof(WhtTrap));
    if (!h->traps) world_abort("wht: world allocation failed");
    return h;
}

static inline void wht_world_destroy(WhtWorld* h) {
    free(h->traps);
    free(h);
}

/** Traps an agent may have laid at once: wiki Bird snare (1, 2 at 20, 3 at 40, 4 at 60, 5 at 80), one more in the Wilderness. */
static inline uint32_t wht_trap_max(const World* w, const WorldAgent* a) {
    int level = a->p.current[OSRS_SKILL_HUNTER];
    uint32_t n = level >= 80 ? 5 : level >= 60 ? 4 : level >= 40 ? 3 : level >= 20 ? 2 : 1;
    return n + ((osrs_world_area(w->s, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) & OSRS_WORLD_AREA_WILDERNESS) != 0);
}

static inline uint32_t wht_owned(const WhtWorld* h, uint32_t agent) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < h->n; i++) n += h->traps[i].owner == agent;
    return n;
}

static inline void wht_set_loc(World* w, const WhtIndex* ix, WhtTrap* t, WhtLocKind kind) {
    world_loc_revert(w, (uint16_t)(t->src & ~WORLD_LOC_DELTA_BIT));
    t->src = world_loc_add(w, ix->def[t->kind][kind], t->tile, WHT_SHAPE_ANGLE, 0);
}

static inline void wht_remove(World* w, WhtWorld* h, uint32_t i) {
    world_loc_revert(w, (uint16_t)(h->traps[i].src & ~WORLD_LOC_DELTA_BIT));
    h->traps[i] = h->traps[--h->n];
}

/** The trap falls over: its loc goes, the trap obj lands on its tile as the owner's drop (Void Traps.despawn). */
static inline void wht_collapse(World* w, WhtWorld* h, uint32_t i) {
    const WhtTrap* t = &h->traps[i];
    world_obj_drop_at(w, SKILL_TRAPS[t->kind].obj, 1, t->tile, t->owner);
    wht_remove(w, h, i);
}

/** Per tick after world_step: collapses, creatures within WHT_SEEK_RANGE of a set trap landing on it (trap index order,
    candidate order) every WHT_LURE_TICKS from the lay (wiki Box trap, Mod Ash: a trap looks for prey about every 3 ticks), catch
    rolls WHT_LAND_TICKS later. */
static inline void wht_world_tick(World* w, WhtWorld* h) {
    for (uint32_t i = 0; i < h->n;) {
        WhtTrap* t = &h->traps[i];
        if (t->state != WHT_SET && t->state != WHT_CATCHING && w->tick >= t->due) {
            wht_collapse(w, h, i);
            continue;
        }
        if (t->state == WHT_CATCHING && w->tick >= t->due) {
            WorldNpc* n = &w->npcs[t->npc];
            n->flags &= (uint8_t)~WORLD_NPC_SCRIPTED;
            const SkillRow* row = &SKILL_ROWS[t->row];
            int L = wsk_roll_level(&w->agents[t->owner].p, OSRS_SKILL_HUNTER, 0);
            uint64_t r = world_rng(w->seed ^ t->tile, w->tick, t->owner, WORLD_RNG_CONTENT + WHT_RNG_CATCH);
            if (n->mode != WORLD_NPC_DEAD && (int)world_rng_below(r, 256) < wsk_threshold(row->low, row->high, L)) {
                world_npc_despawn(w, t->npc);
                t->state = WHT_CAUGHT;
                wht_set_loc(w, h->ix, t, WHT_LOC_CAUGHT);
            } else {
                t->state = WHT_FAILED;
                wht_set_loc(w, h->ix, t, WHT_LOC_FAILED);
            }
            t->due = w->tick + WHT_LIFE_TICKS;
        }
        if (t->state == WHT_SET && w->tick >= t->due) {
            wht_collapse(w, h, i);
            continue;
        }
        if (t->state == WHT_SET && (t->due - w->tick) % WHT_LURE_TICKS == 0) {
            int tx = (int)osrs_world_tile_x(t->tile), ty = (int)osrs_world_tile_y(t->tile);
            uint32_t plane = osrs_world_tile_plane(t->tile);
            const WorldAgent* owner = &w->agents[t->owner];
            for (uint32_t c = 0; c < t->cand_n; c++) {
                WorldNpc* n = &w->npcs[t->cand[c]];
                int dx = n->x - tx, dy = n->y - ty;
                dx = dx < 0 ? -dx : dx, dy = dy < 0 ? -dy : dy;
                if (!world_npc_active(w, t->cand[c]) || n->mode != WORLD_NPC_WANDER || (n->flags & WORLD_NPC_SCRIPTED) || n->plane != plane ||
                    (dx > dy ? dx : dy) > WHT_SEEK_RANGE || owner->p.current[OSRS_SKILL_HUNTER] < SKILL_ROWS[t->cand_row[c]].level ||
                    (owner->p.x == tx && owner->p.y == ty && owner->plane == plane))
                    continue;
                n->flags |= WORLD_NPC_SCRIPTED;
                world_npc_move_to(w, n, (uint32_t)tx, (uint32_t)ty, plane);
                n->dest_x = (uint16_t)tx, n->dest_y = (uint16_t)ty, n->last_move = w->tick;
                t->state = WHT_CATCHING, t->npc = t->cand[c], t->row = t->cand_row[c], t->due = w->tick + WHT_LAND_TICKS;
                break;
            }
        }
        i++;
    }
}

/** Collapses every trap of agent without dropping it (the account left the world). */
static inline void wht_agent_logout(World* w, WhtWorld* h, uint32_t agent) {
    for (uint32_t i = 0; i < h->n;) {
        if (h->traps[i].owner != agent) {
            i++;
            continue;
        }
        if (h->traps[i].state == WHT_CATCHING) w->npcs[h->traps[i].npc].flags &= (uint8_t)~WORLD_NPC_SCRIPTED;
        wht_remove(w, h, i);
    }
}

/* ---- actions ---- */

/** Hunter traps cannot be laid inside player-owned houses or void instances (wcn_unload drops POH loc deltas). */
static inline int wht_tile_forbids_trap(const World* w, uint32_t tile) {
    uint32_t slot = world_tile_zone(w->s, tile) >> 8;
    return slot == OSRS_WORLD_VOID_SLOT || slot >= w->s->house_slot;
}

/** Canonical refusal check shared by wht_lay and world_obs.h: quest unlock, level, trap cap, POH/void tile, and loc collision. */
static inline WorldMessage wht_lay_refusal(const World* w, const WhtWorld* h, uint32_t agent, int k, uint32_t tile) {
    if (k < 0) return WORLD_MSG_NOTHING_INTERESTING;
    const WorldAgent* a = &w->agents[agent];
    if (SKILL_TRAPS[k].obj == 10008 && !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_BOX_TRAPS))
        return WORLD_MSG_QUEST_REQUIRED;
    if (a->p.current[OSRS_SKILL_HUNTER] < SKILL_TRAPS[k].level || wht_owned(h, agent) >= wht_trap_max(w, a) ||
        wht_tile_forbids_trap(w, tile) || world_tile_has_loc(w, tile))
        return WORLD_MSG_NOTHING_INTERESTING;
    return WORLD_MSG_NONE;
}

/** Lay (held op 1): level, trap count, a tile without a loc, the arrive delay, human_laytrap, then WSO_S_HUNT_LAID 3 ticks later. */
static inline void wht_lay(World* w, WhtWorld* h, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    int k = wht_trap_kind(t->type);
    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    WorldMessage no = wht_lay_refusal(w, h, agent, k, tile);
    if (no != WORLD_MSG_NONE) {
        w_message(w, agent, no);
        return;
    }
    if (w_arrive_delay(w, agent, WSO_S_HUNT_LAY, t, 0)) return;
    w_anim(w, agent, SKILL_SEQ_HUMAN_LAYTRAP);
    w_delay(w, agent, 2, WSO_S_HUNT_LAID, t, k);
}

static inline void wht_laid(World* w, WhtWorld* h, uint32_t agent, int32_t k) {
    WorldAgent* a = &w->agents[agent];
    uint32_t x = (uint32_t)a->p.x, y = (uint32_t)a->p.y, tile = osrs_world_pack_tile(x, y, a->plane);
    if (wht_owned(h, agent) >= wht_trap_max(w, a) || wht_tile_forbids_trap(w, tile) || world_tile_has_loc(w, tile) ||
        !w_inv_del(w, agent, SKILL_TRAPS[k].obj, 1))
        return;
    if (h->n == h->cap) world_abort("wht: trap table full");
    WhtTrap* t = &h->traps[h->n++];
    *t = (WhtTrap){.tile = tile, .due = w->tick + WHT_LIFE_TICKS, .owner = (uint16_t)agent, .kind = (uint8_t)k, .state = WHT_SET};
    t->src = world_loc_add(w, h->ix->def[k][WHT_LOC_SET], tile, WHT_SHAPE_ANGLE, 0);
    for (uint32_t c = 0; c < h->ix->creature_n[k]; c++) {
        const WhtCreature* cr = &h->ix->creatures[k][c];
        uint32_t st = w->s->npc_spawns[cr->spawn].tile;
        int dx = (int)osrs_world_tile_x(st) - (int)x, dy = (int)osrs_world_tile_y(st) - (int)y;
        dx = dx < 0 ? -dx : dx, dy = dy < 0 ? -dy : dy;
        if (osrs_world_tile_plane(st) != a->plane || (dx > dy ? dx : dy) > WHT_CAND_RANGE) continue;
        if (t->cand_n == WHT_CANDS) world_abort("wht: more creature spawns near a trap than WHT_CANDS");
        t->cand[t->cand_n] = cr->spawn, t->cand_row[t->cand_n++] = cr->row;
    }
    uint8_t mask = world_step_mask(w, x, y, a->plane);
    for (int d = 0; d < 4; d++) {
        if (!(mask & world_step_bit(WHT_AWAY[d][0], WHT_AWAY[d][1]))) continue;
        a->route_xy[0][0] = (uint16_t)(x + WHT_AWAY[d][0]), a->route_xy[0][1] = (uint16_t)(y + WHT_AWAY[d][1]);
        a->route_n = 1, a->route_i = 0;
        break;
    }
}

static inline int wht_find(const WhtWorld* h, uint32_t tile) {
    for (uint32_t i = 0; i < h->n; i++)
        if (h->traps[i].tile == tile) return (int)i;
    return -1;
}

/** Check or Dismantle (op 1 on the agent's own trap): free slots for the trap (none when a stackable trap joins its held stack, wiki Box trap
    stackable since 20 Aug 2025) and the loot, then 2 ticks. */
static inline void wht_take(World* w, WhtWorld* h, uint32_t agent, const WorldTarget* t) {
    int i = wht_find(h, t->tile);
    if (i < 0 || h->traps[i].owner != agent || h->traps[i].state == WHT_CATCHING) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    const WhtTrap* tr = &h->traps[i];
    uint16_t trap = SKILL_TRAPS[tr->kind].obj;
    int joins = osrs_obj_has(trap, OSRS_OBJ_STACKABLE) && w_inv_count(w, agent, trap);
    int need = !joins + (tr->state == WHT_CAUGHT ? SKILL_HUNT[SKILL_ROWS[tr->row].aux].loot_count : 0);
    if (osrs_obj_inv_free_slots(&w->agents[agent].inv) < need) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    w_anim(w, agent, SKILL_SEQ_HUMAN_HUNTING_DISMANTLE_NET);
    w_delay(w, agent, 1, WSO_S_HUNT_TAKEN, t, 0);
}

static inline void wht_taken(World* w, WhtWorld* h, uint32_t agent, const WorldTarget* t) {
    int i = wht_find(h, t->tile);
    if (i < 0 || h->traps[i].owner != agent || h->traps[i].state == WHT_CATCHING) return;
    WhtTrap tr = h->traps[i];
    wht_remove(w, h, (uint32_t)i);
    w_give(w, agent, SKILL_TRAPS[tr.kind].obj, 1);
    if (tr.state != WHT_CAUGHT) return;
    const SkillRow* row = &SKILL_ROWS[tr.row];
    wso_loot(w, agent, SKILL_HUNT[row->aux].loot_first, SKILL_HUNT[row->aux].loot_count);
    w_stat_advance(w, agent, OSRS_SKILL_HUNTER, row->xp_tenths);
}

/** Reset (op 2 on a failed/collapsed trap owned by the agent). */
static inline void wht_reset(World* w, WhtWorld* h, uint32_t agent, const WorldTarget* t) {
    int i = wht_find(h, t->tile);
    if (i < 0 || h->traps[i].owner != agent || h->traps[i].state != WHT_FAILED) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    WhtTrap* tr = &h->traps[i];
    tr->state = WHT_SET;
    tr->due = w->tick + WHT_LIFE_TICKS;
    wht_set_loc(w, h->ix, tr, WHT_LOC_SET);
    w_anim(w, agent, SKILL_SEQ_HUMAN_LAYTRAP);
}

static inline int wht_is_impling_jar(uint16_t obj) {
    return (obj >= 11238 && obj <= 11256 && ((obj - 11238) & 1) == 0) || obj == 19732 || obj == 23768;
}

static inline uint32_t wht_impling_xp_tenths(uint16_t catch_obj, uint32_t fallback) {
    switch (catch_obj) {
        case 11238: return 180;
        case 11240: return 200;
        case 11242: return 220;
        case 11244: return 250;
        case 11246: return 220;
        case 11248: return 320;
        case 11250: return 430;
        case 11252: return 2160;
        case 11254: return 2400;
        case 11256: return 3000;
        case 19732: return 3800;
        default: return fallback;
    }
}

/** Loot (op 1 on a filled impling jar): rolls SKILL_HUNT loot and returns an empty impling jar (11260) 90% of the time. */
static inline void wht_impling_loot(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    uint8_t slot = (uint8_t)t->handle;
    if (slot >= OSRS_INVENTORY_SIZE || a->inv.obj[slot] != t->type || !a->inv.count[slot] || !wht_is_impling_jar(t->type)) return;
    int hi = -1;
    for (size_t i = 0; i < sizeof(SKILL_HUNT) / sizeof(SKILL_HUNT[0]); i++)
        if (SKILL_HUNT[i].catch_obj == t->type) { hi = (int)i; break; }
    if (hi < 0) return;
    if (!--a->inv.count[slot]) a->inv.obj[slot] = OSRS_OBJ_NONE, a->inv.vars[slot] = 0;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    if (SKILL_HUNT[hi].loot_count) wso_loot(w, agent, SKILL_HUNT[hi].loot_first, SKILL_HUNT[hi].loot_count);
    if (w_random(w, agent, WHT_RNG_JAR, 10) != 0) w_give(w, agent, 11260u, 1);
}

static inline int wht_has_net_or_barehand(const WorldAgent* a, const SkillRow* row, int level) {
    uint16_t rh = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (rh == 10010 || rh == 11259) return 1;
    if (rh == OSRS_OBJ_NONE && a->worn.obj[OSRS_WEARPOS_LEFT_HAND] == OSRS_OBJ_NONE && level >= row->level + 10) return 2;
    return 0;
}

/** Net Catch op: level, butterfly net equipped in right hand (or barehanded at +10 Hunter with empty hands), empty jar if using net. */
static inline void wht_catch(World* w, uint32_t agent, const WorldTarget* t) {
    int r = wsk_npc_op(t->type, t->op)->row;
    const SkillRow* row = &SKILL_ROWS[r];
    WorldAgent* a = &w->agents[agent];
    int level = a->p.current[OSRS_SKILL_HUNTER];
    int mode = wht_has_net_or_barehand(a, row, level);
    if (level < row->level || !mode || (mode == 1 && !w_inv_count(w, agent, SKILL_IO[row->io_first].obj))) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    a->route_n = a->route_i = 0;
    w_anim(w, agent, SKILL_SEQ_HUMAN_BUTTERFLYNET_SWING);
    w_delay(w, agent, 1, WSO_S_HUNT_NETTED, t, r);
}

static inline void wht_netted(World* w, uint32_t agent, const WorldTarget* t, int32_t r) {
    if (!world_target_valid(w, agent, t)) return;
    const SkillRow* row = &SKILL_ROWS[r];
    WorldAgent* a = &w->agents[agent];
    int level = a->p.current[OSRS_SKILL_HUNTER], L = wsk_roll_level(&a->p, OSRS_SKILL_HUNTER, 0);
    int mode = wht_has_net_or_barehand(a, row, level);
    uint16_t jar = SKILL_IO[row->io_first].obj;
    if (!mode || (mode == 1 && !w_inv_count(w, agent, jar))) return;
    int tier = mode == 1 ? wsk_best_tier(w, agent, row, 0, level, L) : 0;
    if (tier < 0) tier = 0;
    const SkillTier* ti = &SKILL_TIERS[row->tier_first + tier];
    if ((int)w_random(w, agent, WHT_RNG_NET, 256) >= wsk_threshold(ti->low, ti->high, L)) return;
    const SkillHunt* hu = &SKILL_HUNT[row->aux];
    if (mode == 1) {
        w_inv_del(w, agent, jar, 1);
        w_give(w, agent, hu->catch_obj, 1);
    } else if (hu->loot_count) {
        wso_loot(w, agent, hu->loot_first, hu->loot_count);
    }
    w_stat_advance(w, agent, OSRS_SKILL_HUNTER, wht_impling_xp_tenths(hu->catch_obj, row->xp_tenths));
    world_npc_despawn(w, t->handle);
}

#endif
