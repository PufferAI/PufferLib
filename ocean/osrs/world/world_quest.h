/* Quest runtime: the generated quest graph run as engine content scripts. Pages and menus park on WORLD_MODAL_DIALOG
   (w_pause), pages auto-continue one tick later, menus take modal_op 1 + choice (a WORLD_TARGET_IF on the dialog), DELAY
   resumes through w_delay.
   Content hooks:
     target_script: s = world_quest_target_script(w, t, trigger); if (s) return s;
     content_script: if (world_quest_owns(script)) { world_quest_script(w, agent, script, t, arg); return; }
   The death owner calls world_quest_kill(w, killer, npc). */
#include "ocean/osrs/world/world_engine.h"

#ifndef OSRS_WORLD_QUEST_H
#define OSRS_WORLD_QUEST_H

#include <pthread.h>

#define WORLD_QUEST_RNG_STAT 0x7100u
#define WORLD_QUEST_RNG_ROLL 0x7200u

#include "ocean/osrs/world/world_mortton.h"
#include "ocean/osrs/world/world_barrows.h"
#include "ocean/osrs/world/world_tog.h"
#include "ocean/osrs/world/world_abyss.h"

typedef char world_quest_op_spell_is_world_op_spell[OSRS_QUEST_OP_SPELL == WORLD_OP_SPELL ? 1 : -1];
static inline int world_runes_held(const World* w, uint32_t agent, const SkillRow* row);
static inline void world_runes_del(World* w, uint32_t agent, const SkillRow* row);
static inline void world_wb_support(World* w, uint32_t agent, const WorldTarget* t);
static inline uint32_t world_ma1_start(World* w, uint32_t agent);

enum {
    WORLD_SCRIPT_QUEST = 0x200,
    WORLD_SCRIPT_QUEST_AP,
    WORLD_SCRIPT_QUEST_CHOICE,
    WORLD_SCRIPT_QUEST_CONTINUE,
    WORLD_SCRIPT_QUEST_RESUME,
    WORLD_SCRIPT_QUEST_LOCK,
};

/** Marks bit 1 << WorldTargetKind of every obj a quest step takes by use on that kind of target (NPC, loc, held item: both objs of a pair). */
static inline void world_quest_use_objs(uint8_t* bits) {
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
        const OsrsQuestTrigger* q = &OSRS_QUEST_TRIGGERS[i];
        if (q->kind == OSRS_QT_USE_ON_NPC) bits[q->obj] |= 1u << WORLD_TARGET_NPC;
        if (q->kind == OSRS_QT_USE_ON_LOC) bits[q->obj] |= 1u << WORLD_TARGET_LOC;
        if (q->kind == OSRS_QT_USE_ON_HELD) bits[q->obj] |= 1u << WORLD_TARGET_HELD, bits[q->type] |= 1u << WORLD_TARGET_HELD;
        if (q->kind == OSRS_QT_USE_ON_OBJ) bits[q->obj] |= 1u << WORLD_TARGET_OBJ;
    }
}

/** Marks every loc def a quest takes an item used on, by its own cache id or one of its multiloc views. */
static inline void world_quest_use_locs(const OsrsWorldStatic* s, uint8_t* defs) {
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
        const OsrsQuestTrigger* q = &OSRS_QUEST_TRIGGERS[i];
        uint16_t d = q->kind == OSRS_QT_USE_ON_LOC ? osrs_world_def_of_cache_id(s, q->type) : OSRS_WORLD_NONE16;
        if (d != OSRS_WORLD_NONE16) defs[d] = 1;
    }
    for (int m = 0; m < OSRS_QUEST_MULTI_COUNT; m++) {
        const OsrsQuestMulti* x = &OSRS_QUEST_MULTIS[m];
        uint16_t d = x->kind == OSRS_QUEST_MULTI_LOC ? osrs_world_def_of_cache_id(s, x->base) : OSRS_WORLD_NONE16;
        for (uint32_t j = x->first; d != OSRS_WORLD_NONE16 && j < x->first + x->count; j++)
            for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++)
                if (OSRS_QUEST_TRIGGERS[i].kind == OSRS_QT_USE_ON_LOC && OSRS_QUEST_TRIGGERS[i].type == OSRS_QUEST_MULTI_TYPES[j]) defs[d] = 1;
    }
}

static inline int world_quest_owns(uint16_t script) {
    return (script >= WORLD_SCRIPT_QUEST && script <= WORLD_SCRIPT_QUEST_LOCK) || script == WAB_S_OBS_ROLL || script == WAB_S_OBS_LAND;
}

/** Gate every module reads (OSRS_QUEST_UNLOCK_*): one load, mask and compare. */
static inline int world_quest_unlock_open(const World* w, uint32_t agent, int unlock) {
    return osrs_quest_gate_open(w->agents[agent].quest, OSRS_QUEST_UNLOCK_GATES[unlock]);
}

/** OSRS_QUEST_HARM: npc i's type takes attacks only from an agent wearing its obj. */
static inline int world_quest_harms(const World* w, uint32_t agent, uint32_t i) {
    uint16_t type = world_npc_type(w, i);
    for (int k = 0; k < OSRS_QUEST_HARM_COUNT; k++)
        if (OSRS_QUEST_HARM[k][0] == type) {
            const OsrsObjEquip* e = osrs_obj_equip(OSRS_QUEST_HARM[k][1]);
            return w->agents[agent].worn.obj[e->wearpos[0]] == OSRS_QUEST_HARM[k][1];
        }
    return 1;
}

static inline const OsrsQuestMulti* world_quest_multi(int kind, int base) {
    int lo = 0, hi = OSRS_QUEST_MULTI_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        const OsrsQuestMulti* m = &OSRS_QUEST_MULTIS[mid];
        if (m->kind < kind || (m->kind == kind && m->base < base)) lo = mid + 1;
        else hi = mid;
    }
    return lo < OSRS_QUEST_MULTI_COUNT && OSRS_QUEST_MULTIS[lo].kind == kind && OSRS_QUEST_MULTIS[lo].base == base ? &OSRS_QUEST_MULTIS[lo] : NULL;
}

/** Var ref `ref` as the agent's quest content reads it: OSRS_QUEST_WORN_VARS override the stored value while their obj is worn. */
static inline uint32_t world_quest_var(const WorldAgent* a, uint16_t ref) {
    for (int i = 0; i < OSRS_QUEST_WORN_VAR_COUNT; i++) {
        const OsrsQuestWornVar* v = &OSRS_QUEST_WORN_VARS[i];
        if (v->ref == ref && a->worn.obj[osrs_obj_equip(v->obj)->wearpos[0]] == v->obj) return v->value;
    }
    return osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_REFS[ref]);
}

static inline uint32_t world_quest_view_slot(const WorldAgent* a, const OsrsQuestMulti* m) {
    uint32_t value = world_quest_var(a, m->var);
    return m->first + (value < (uint32_t)m->count - 1 ? value : (uint32_t)m->count - 1);
}

/** The type this agent sees for a multinpc or multiloc base (cache ids), the base itself when it has no views, OSRS_QUEST_NONE when hidden. */
static inline uint16_t world_quest_view(const WorldAgent* a, int kind, uint16_t base) {
    const OsrsQuestMulti* m = world_quest_multi(kind, base);
    return m ? OSRS_QUEST_MULTI_TYPES[world_quest_view_slot(a, m)] : base;
}

static uint16_t world_loc_view(const World* w, const WorldAgent* a, uint16_t def) {
    const OsrsWorldLocDef* d = &w->s->loc_defs[def];
    const OsrsQuestMulti* m = d->multi_count ? world_quest_multi(OSRS_QUEST_MULTI_LOC, (int)w->s->loc_def_cache_id[def]) : NULL;
    return m ? osrs_world_multiloc(w->s, d, (int32_t)world_quest_var(a, m->var)) : osrs_world_loc_shown(w->s, def);
}

/* A quest multiloc's placement may show any view (its traversal is owned when one view traverses the op), any other its fresh view. */
static int world_loc_traversed(const World* w, const WorldTarget* t) {
    const OsrsWorldLocDef* d = &w->s->loc_defs[t->type];
    int x = (int)osrs_world_tile_x(t->tile), y = (int)osrs_world_tile_y(t->tile);
    uint32_t plane = osrs_world_tile_plane(t->tile);
    if (!d->multi_count || !world_quest_multi(OSRS_QUEST_MULTI_LOC, (int)w->s->loc_def_cache_id[t->type]))
        return world_traverse_edge(w, t, osrs_world_loc_shown(w->s, t->type), x, y, plane) != NULL;
    for (int k = 0; k < d->multi_count; k++)
        if (world_traverse_edge(w, t, w->s->multi_targets[d->multi_first + k], x, y, plane)) return 1;
    return 0;
}

typedef struct {
    int kind, multi, type, obj, op;
    uint32_t tile;
} WorldQuestKey;

/** Trigger key of a clicked target before view resolution (op or approach trigger); kind -1 when quests never handle it. */
static inline WorldQuestKey world_quest_key(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    int use = t->op == WORLD_OP_USE;
    WorldQuestKey k = {-1, -1, t->type, use ? t->use_obj : (int)OSRS_QUEST_NONE, (use ? 0 : t->op) | (trigger == WORLD_TRIGGER_AP ? (int)OSRS_QUEST_OP_AP : 0),
                       OSRS_QUEST_ANY_TILE};
    switch (t->kind) {
        case WORLD_TARGET_NPC: k.kind = use ? OSRS_QT_USE_ON_NPC : OSRS_QT_OPNPC, k.multi = OSRS_QUEST_MULTI_NPC; break;
        case WORLD_TARGET_LOC:
            k.kind = use ? OSRS_QT_USE_ON_LOC : OSRS_QT_OPLOC, k.multi = OSRS_QUEST_MULTI_LOC;
            k.type = (int)w->s->loc_def_cache_id[t->type], k.tile = t->tile;
            break;
        case WORLD_TARGET_HELD: k.kind = use ? OSRS_QT_USE_ON_HELD : OSRS_QT_OPHELD; break;
        case WORLD_TARGET_OBJ: k.kind = use ? OSRS_QT_USE_ON_OBJ : OSRS_QT_OPOBJ; break;
        default: break;
    }
    return k;
}

/** Trigger lookup independent of the agent: any view of the target may carry a quest entry. */
static inline uint16_t world_quest_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_IF) return t->type == WORLD_MODAL_DIALOG ? WORLD_SCRIPT_QUEST_CHOICE : WORLD_SCRIPT_NONE;
    WorldQuestKey k = world_quest_key(w, t, trigger);
    uint16_t script = trigger == WORLD_TRIGGER_AP ? WORLD_SCRIPT_QUEST_AP : WORLD_SCRIPT_QUEST;
    if (k.kind < 0) return WORLD_SCRIPT_NONE;
    if (osrs_quest_trigger_entry(k.kind, k.type, k.obj, k.op, k.tile) != OSRS_QUEST_NODE_END) return script;
    const OsrsQuestMulti* m = k.multi < 0 ? NULL : world_quest_multi(k.multi, k.type);
    for (int j = 0; m && j < m->count; j++)
        if ((!j || OSRS_QUEST_MULTI_TYPES[m->first + j] != OSRS_QUEST_MULTI_TYPES[m->first + j - 1]) &&
            osrs_quest_trigger_entry(k.kind, OSRS_QUEST_MULTI_TYPES[m->first + j], k.obj, k.op, k.tile) != OSRS_QUEST_NODE_END)
            return script;
    return WORLD_SCRIPT_NONE;
}

static inline int world_quest_in_area(const OsrsQuestArea* r, int x, int y, int plane) {
    return plane == r->plane && x >= r->x0 && x <= r->x1 && y >= r->y0 && y <= r->y1;
}

static inline int world_quest_loc_better(int d, int dy, int dx, uint8_t sa, int bd, int bdy, int bdx, uint8_t bsa) {
    if (d != bd) return d < bd;
    if (dy != bdy) return dy < bdy;
    if (dx != bdx) return dx < bdx;
    return sa < bsa;
}

/** Conditions stop at the first live placement. Effects need the nearest one, including ties across zones. */
static inline int world_quest_find_loc(const World* w, const WorldAgent* a, uint32_t loc, uint32_t range, WorldLoc* best) {
    uint16_t def = osrs_world_def_of_cache_id(w->s, loc);
    int r = (int)range;
    if (def == OSRS_WORLD_NONE16 || r < 0) return 0;
    int px = a->p.x, py = a->p.y;
    int x0 = px - r, x1 = px + r, y0 = py - r, y1 = py + r;
    if (x0 < 0) x0 = 0;
    if (x1 > 16383) x1 = 16383;
    if (y0 < 0) y0 = 0;
    if (y1 > 16383) y1 = 16383;
    if (x1 < x0 || y1 < y0) return 0;
    int zx0 = x0 >> 3, zx1 = x1 >> 3, zy0 = y0 >> 3, zy1 = y1 >> 3;
    int lim = r, best_dy = 0, best_dx = 0, found = 0;
    for (int zy = zy0; zy <= zy1; zy++) {
        int zy_base = zy << 3;
        int zdy = py < zy_base ? zy_base - py : py > zy_base + 7 ? py - (zy_base + 7) : 0;
        if (found && zdy > lim) continue;
        for (int zx = zx0; zx <= zx1; zx++) {
            int zx_base = zx << 3;
            int zdx = px < zx_base ? zx_base - px : px > zx_base + 7 ? px - (zx_base + 7) : 0;
            if (found && zdx > lim) continue;
            uint32_t zone = osrs_world_zone(w->s, (uint32_t)zx_base, (uint32_t)zy_base, a->plane);
            if (zone >> 8 == OSRS_WORLD_VOID_SLOT) continue;
            uint32_t count;
            const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &count);
            uint32_t base = (uint32_t)(locs - w->s->locs);
            for (uint32_t i = 0; i < count; i++) {
                if (locs[i].def != def || locs[i].shape_angle >= (23 << 2)) continue;
                int lx = zx_base + (locs[i].tile >> 3), ly = zy_base + (locs[i].tile & 7);
                int dx = lx - px, dy = ly - py;
                int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
                int d = adx > ady ? adx : ady;
                if (d > lim || (found && !world_quest_loc_better(d, dy, dx, locs[i].shape_angle, lim, best_dy, best_dx, best->shape_angle))) continue;
                if (world_loc_hidden(w, base + i)) continue;
                if (!best) return 1;
                best->src = base + i;
                best->tile = osrs_world_pack_tile((uint32_t)lx, (uint32_t)ly, a->plane);
                best->def = def;
                best->shape_angle = locs[i].shape_angle;
                found = 1, lim = d, best_dy = dy, best_dx = dx;
            }
            const WorldZone* z = world_zone_find(w, zone);
            for (uint16_t di = z ? z->loc_head : WORLD_NONE16; di != WORLD_NONE16; di = w->loc_deltas[di].next) {
                const WorldLocDelta* l = &w->loc_deltas[di];
                if (l->def != def || l->shape_angle >= (23 << 2)) continue;
                int lx = (int)osrs_world_tile_x(l->tile), ly = (int)osrs_world_tile_y(l->tile);
                int dx = lx - px, dy = ly - py;
                int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
                int d = adx > ady ? adx : ady;
                if (d > lim || (found && !world_quest_loc_better(d, dy, dx, l->shape_angle, lim, best_dy, best_dx, best->shape_angle))) continue;
                if (!best) return 1;
                best->src = WORLD_LOC_DELTA_BIT | di;
                best->tile = l->tile;
                best->def = def;
                best->shape_angle = l->shape_angle;
                found = 1, lim = d, best_dy = dy, best_dx = dx;
            }
        }
    }
    return found;
}

/** The live placement of loc cache id loc (any shape) nearest the agent within range tiles, src WORLD_NONE32 for none. */
static inline WorldLoc world_quest_loc_near(const World* w, const WorldAgent* a, uint32_t loc, uint32_t range) {
    WorldLoc best = {WORLD_NONE32, 0, 0, 0};
    world_quest_find_loc(w, a, loc, range, &best);
    return best;
}

/** Whether any live placement of loc cache id loc (any shape) stands within range tiles of the agent. */
static inline int world_quest_has_loc_near(const World* w, const WorldAgent* a, uint32_t loc, uint32_t range) {
    return world_quest_find_loc(w, a, loc, range, NULL);
}

static inline int world_quest_npc_in_range(const World* w, const WorldAgent* a, const WorldNpc* n, int range, int walk) {
    return world_npc_targetable(n) && n->plane == a->plane && abs((int)n->x - a->p.x) <= range && abs((int)n->y - a->p.y) <= range &&
           (!walk || world_line_ray(w, a->plane, a->p.x, a->p.y, n->x, n->y, n->size, n->size, WORLD_RAY_WALK));
}

/** The static type index excludes private quest spawns. Only the player's own encounter can satisfy its spawn guard. */
static inline int world_quest_npc_near(const World* w, uint32_t agent, uint32_t npc, int range, int walk) {
    const WorldAgent* a = &w->agents[agent];
    if (npc < w->s->npc_type_cap)
        for (uint32_t k = w->s->npc_type_begin[npc], end = w->s->npc_type_begin[npc + 1]; k < end; k++)
            if (world_quest_npc_in_range(w, a, &w->npcs[w->s->npc_type_spawns[k]], range, walk)) return 1;
    for (uint32_t k = 0; k < w->owned_cap; k++)
        if (w->owned_by[k] == agent && w->owned[k].npc == npc &&
            world_quest_npc_in_range(w, a, &w->npcs[w->s->npc_spawn_count + k], range, walk)) return 1;
    return 0;
}

static inline int world_quest_cond(const World* w, uint32_t agent, const OsrsQuestNode* x, const WorldTarget* t) {
    const WorldAgent* a = &w->agents[agent];
    switch (x->a) {
        case OSRS_QC_HAS: return osrs_obj_inv_count(&a->inv, x->b) >= (uint32_t)x->c;
        case OSRS_QC_WORN: {
            const OsrsObjEquip* e = osrs_obj_equip(x->b);
            return e && a->worn.obj[e->wearpos[0]] == x->b;
        }
        case OSRS_QC_VAR_EQ: return world_quest_var(a, x->b) == (uint32_t)x->c;
        case OSRS_QC_VAR_EQ_VAR: return world_quest_var(a, x->b) == world_quest_var(a, (uint16_t)x->c);
        case OSRS_QC_VAR_GE_VAR: return world_quest_var(a, x->b) >= world_quest_var(a, (uint16_t)x->c);
        case OSRS_QC_VAR_GE: return world_quest_var(a, x->b) >= (uint32_t)x->c;
        case OSRS_QC_SINCE_LT: {
            uint32_t stamp = world_quest_var(a, x->b);
            return stamp && w->tick + 1 - stamp < (uint32_t)x->c;
        }
        case OSRS_QC_STAT_GE: return a->p.base[x->b] >= x->c;
        case OSRS_QC_STAT_CURRENT_GE: return a->p.current[x->b] >= x->c;
        case OSRS_QC_STAT_RANDOM: {
            int level = a->p.current[x->b] < 99 ? a->p.current[x->b] : 99, low = x->c & 0xFFFF, high = x->c >> 16;
            return (int)w_random(w, agent, WORLD_QUEST_RNG_STAT + x->b, 256) < low * (99 - level) / 98 + high * (level - 1) / 98 + 1;
        }
        case OSRS_QC_WEIGHT_GE: return world_carried_weight_g(a) >= x->c;
        case OSRS_QC_QP_GE: return osrs_quest_points(a->quest) >= (uint32_t)x->c;
        case OSRS_QC_SLOTS_GE: return osrs_obj_inv_free_slots(&a->inv) >= x->c;
        case OSRS_QC_COMBAT_GE: return world_combat_level(&a->p) >= x->c;
        case OSRS_QC_STAT_SUM_GE: return a->p.base[x->b & 0xFF] + a->p.base[x->b >> 8] >= x->c;
        case OSRS_QC_IN_AREA: return world_quest_in_area(&OSRS_QUEST_AREAS[x->b], a->p.x, a->p.y, a->plane);
        case OSRS_QC_CARRIES_NONE:
            for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
                if (a->inv.obj[i] != OSRS_OBJ_NONE && osrs_quest_objset_has(x->b, a->inv.obj[i])) return 0;
            for (int i = 0; i < OSRS_WORN_SLOTS; i++)
                if (a->worn.obj[i] != OSRS_OBJ_NONE && osrs_quest_objset_has(x->b, a->worn.obj[i])) return 0;
            return 1;
        case OSRS_QC_OBJ_AT: {
            uint32_t tile = (uint32_t)x->c == OSRS_QUEST_ANY_TILE ? t->tile : (uint32_t)x->c;
            return world_obj_find(w, tile, x->b, agent) != WORLD_NONE16;
        }
        case OSRS_QC_LOC_IN_AREA: {
            if (t->kind == WORLD_TARGET_NPC) {
                const WorldNpc* n = &w->npcs[t->handle];
                return world_quest_in_area(&OSRS_QUEST_AREAS[x->b], n->x, n->y, n->plane);
            }
            return world_quest_in_area(&OSRS_QUEST_AREAS[x->b], (int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile),
                (int)osrs_world_tile_plane(t->tile));
        }
        case OSRS_QC_ARMOURED:
            for (int i = 0; i < OSRS_WORN_SLOTS; i++)
                if (a->worn.obj[i] != OSRS_OBJ_NONE && world_heat_obj(a->worn.obj[i]) < 0) return 1;
            return 0;
        case OSRS_QC_GLOVED: return a->worn.obj[OSRS_WEARPOS_HANDS] != OSRS_OBJ_NONE;
        case OSRS_QC_USED: return t->use_obj == x->b;
        case OSRS_QC_OWNS: {
            const OsrsObjEquip* e = osrs_obj_equip(x->b);
            return osrs_obj_inv_count(&a->inv, x->b) || (e && a->worn.obj[e->wearpos[0]] == x->b) || wb_count(&w->banks[agent], x->b);
        }
        case OSRS_QC_AFFORD: return osrs_obj_inv_count(&a->inv, x->b) + wb_count(&w->banks[agent], x->b) >= (uint32_t)x->c;
        case OSRS_QC_KILLED_BY_PLAYER: return t->kind == WORLD_TARGET_PLAYER;
        case OSRS_QC_EMPTY:
            for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
                if (a->inv.obj[i] != OSRS_OBJ_NONE) return 0;
            for (int i = 0; i < OSRS_WORN_SLOTS; i++)
                if (a->worn.obj[i] != OSRS_OBJ_NONE) return 0;
            return 1;
        case OSRS_QC_NEAR: return world_target_range(w, a, t) <= x->c;
        case OSRS_QC_LOC_NEAR: return world_quest_has_loc_near(w, a, x->b, (uint32_t)x->c);
        case OSRS_QC_NPC_NEAR: return world_quest_npc_near(w, agent, (uint32_t)x->b, x->c & 0xFF, x->c >> 8);
        case OSRS_QC_HIT_SPELL: return w->quest_hit->spell && (w->quest_hit->spell - 1) >> 3 == x->b && (x->c < 0 || ((w->quest_hit->spell - 1) & 7) == x->c);
        case OSRS_QC_HIT_STYLE: return w->quest_hit->style == x->b;
        case OSRS_QC_ARMED:
            for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
                if (world_armed_obj(a->inv.obj[i]) && !osrs_quest_objset_has(x->b, a->inv.obj[i])) return 1;
            for (int i = 0; i < OSRS_WORN_SLOTS; i++)
                if (world_armed_obj(a->worn.obj[i]) && !osrs_quest_objset_has(x->b, a->worn.obj[i])) return 1;
            return 0;
        case OSRS_QC_WIELDS_ONLY: {
            uint16_t weapon = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
            return weapon == OSRS_OBJ_NONE || osrs_quest_objset_has(x->b, weapon);
        }
        case OSRS_QC_SPELL_READY: {
            if (t->op != WORLD_OP_SPELL) world_abort("quest castable outside a spell trigger");
            const SkillRow* row = &SKILL_ROWS[t->use_obj];
            return SKILL_SPELL[row->aux].type == SKILL_SPELL_LOC && a->p.current[OSRS_SKILL_MAGIC] >= row->level && world_runes_held(w, agent, row);
        }
        case OSRS_QC_LOC_AXIS:
            return t->shape_angle & 1 ? a->p.y == (int)osrs_world_tile_y(t->tile) : a->p.x == (int)osrs_world_tile_x(t->tile);
        case OSRS_QC_LOC_SIDE: {
            int lx = (int)osrs_world_tile_x(t->tile), ly = (int)osrs_world_tile_y(t->tile);
            switch (x->b) {
                case OSRS_QUEST_SIDE_SOUTH: return a->p.y <= ly;
                case OSRS_QUEST_SIDE_NORTH: return a->p.y > ly;
                case OSRS_QUEST_SIDE_WEST: return a->p.x <= lx;
                default: return a->p.x > lx;
            }
        }
        case OSRS_QC_FACING: {
            int dx = a->p.x - (int)a->last_step_x, dy = a->p.y - (int)a->last_step_y;
            switch (x->b) {
                case OSRS_QUEST_SIDE_SOUTH: return dx == 0 && dy < 0;
                case OSRS_QUEST_SIDE_NORTH: return dx == 0 && dy > 0;
                case OSRS_QUEST_SIDE_WEST: return dx < 0 && dy == 0;
                default: return dx > 0 && dy == 0;
            }
        }
        case OSRS_QC_WORN_COUNT_GE: {
            int n = 0;
            for (int i = 0; i < OSRS_WORN_SLOTS; i++)
                if (a->worn.obj[i] != OSRS_OBJ_NONE && osrs_quest_objset_has(x->b, a->worn.obj[i])) n++;
            return n >= x->c;
        }
        case OSRS_QC_AGENT_AT: {
            uint32_t tile = (uint32_t)x->c;
            int tx = (int)osrs_world_tile_x(tile), ty = (int)osrs_world_tile_y(tile);
            uint8_t tp = (uint8_t)osrs_world_tile_plane(tile);
            for (uint32_t k = 0; k < w->agent_count; k++) {
                const WorldAgent* b = &w->agents[k];
                if (b->placed && b->c.life == WORLD_LIFE_ALIVE && b->plane == tp && b->p.x == tx && b->p.y == ty) return 1;
            }
            return 0;
        }
        default: world_abort("unknown quest condition");
    }
    return 0;
}

/** The live owned slot of npc type npc that agent owns at tile (OSRS_QUEST_ANY_TILE: any), WORLD_NONE32 when none. */
static inline uint32_t world_quest_owned_at(const World* w, uint32_t agent, uint16_t npc, uint32_t tile) {
    for (uint32_t k = 0; k < w->owned_cap; k++)
        if (w->owned_by[k] == agent && w->owned[k].npc == npc && (tile == OSRS_QUEST_ANY_TILE || w->owned[k].tile == tile))
            return w->s->npc_spawn_count + k;
    return WORLD_NONE32;
}

static inline uint32_t world_quest_owned(const World* w, uint32_t agent, uint16_t npc) {
    return world_quest_owned_at(w, agent, npc, OSRS_QUEST_ANY_TILE);
}

static const int8_t WORLD_QUEST_ACROSS[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};

/** The tile across the interacted loc from the agent. Straight wall (shape 0, LostCity door_open): from the wall's loc-tile side
    (west wall: x >= loc x, north: y <= loc y, east: x <= loc x, south: y >= loc y) through the wall to the tile across, else onto the
    loc tile. Centrepiece (shape 10, 11) or ground decor (22): the tile beyond the footprint opposite the agent. */
static inline uint32_t world_quest_pass_tile(const World* w, const WorldAgent* a, const WorldTarget* t) {
    uint32_t shape = (uint32_t)t->shape_angle >> 2;
    if (t->kind != WORLD_TARGET_LOC || (shape != 0 && shape != 10 && shape != 11 && shape != 22)) world_abort("quest pass through a loc that is no door shape");
    WorldRect r = world_target_rect(w, t);
    int x = a->p.x, y = a->p.y;
    if (shape == 0) {
        int angle = t->shape_angle & 3;
        int loc_side = angle == 0 ? x >= r.x : angle == 1 ? y <= r.y : angle == 2 ? x <= r.x : y >= r.y;
        x = r.x, y = r.y;
        if (loc_side) x += WORLD_QUEST_ACROSS[angle][0], y += WORLD_QUEST_ACROSS[angle][1];
    } else if (x < r.x) x = r.x + r.w;
    else if (x >= r.x + r.w) x = r.x - 1;
    else if (y < r.y) y = r.y + r.h;
    else y = r.y - 1;
    return osrs_world_pack_tile((uint32_t)x, (uint32_t)y, a->plane);
}

static inline void world_wyson_trade(World* w, uint32_t agent) {
    enum { CLAW = 7416, CCLAW = 7417, SKIN = 7418, CSKIN = 7419, SEED_NEST = 22800, RING_NEST = 5074, EMPTY_NEST = 5075 };
    static const uint16_t PARTS[4] = {CLAW, SKIN, CCLAW, CSKIN};
    WorldAgent* a = &w->agents[agent];
    uint32_t seq = 0;
    for (int p = 0; p < 4; p++) {
        uint16_t obj = PARTS[p];
        uint32_t have = w_inv_count(w, agent, obj);
        if (!have) continue;
        uint32_t free_s = (uint32_t)osrs_obj_inv_free_slots(&a->inv);
        uint32_t n = p < 2 ? have : have <= free_s + 1 ? have : free_s;
        if (!n) continue;
        w_inv_del(w, agent, obj, n);
        for (uint32_t k = 0; k < n; k++) {
            uint32_t r = w_random(w, agent, WORLD_QUEST_RNG_ROLL + 0x7416u + seq++, 100);
            w_give(w, agent, r < 72 ? SEED_NEST : r < 92 ? RING_NEST : EMPTY_NEST, 1);
        }
    }
}

static inline uint32_t world_quest_deliver(WorldAgent* a, const OsrsQuestNode* x) {
    OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[x->c & 0xFFFF];
    uint32_t have = osrs_quest_var_get(a->quest, r), cap = (uint32_t)x->c >> 16;
    uint32_t n = osrs_obj_inv_del(&a->inv, x->b, cap - have);
    osrs_quest_var_set(a->quest, r, have + n);
    return n;
}

/** Returns zero when the item is neither held nor worn. */
static inline int world_quest_swap(WorldAgent* a, uint16_t src, uint16_t dst) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (a->inv.obj[i] == src) {
            if (osrs_obj_has(dst, OSRS_OBJ_STACKABLE)) {
                for (int j = 0; j < OSRS_INVENTORY_SIZE; j++)
                    if (j != i && a->inv.obj[j] == dst) {
                        if (a->inv.count[i] > OSRS_OBJ_STACK_LIMIT - a->inv.count[j])
                            world_abort("quest swap stack overflow");
                        a->inv.count[j] += a->inv.count[i];
                        a->inv.obj[i] = OSRS_OBJ_NONE;
                        a->inv.count[i] = 0;
                        a->inv.vars[i] = 0;
                        a->inv.rev = osrs_rev_next(a->inv.rev);
                        return 1;
                    }
                a->inv.vars[i] = 0;
            }
            a->inv.obj[i] = dst;
            a->inv.rev = osrs_rev_next(a->inv.rev);
            return 1;
        }
    for (int i = 0; i < OSRS_WORN_SLOTS; i++)
        if (a->worn.obj[i] == src) {
            a->worn.obj[i] = dst;
            a->worn.rev = osrs_rev_next(a->worn.rev);
            world_spec_bar_check(a);
            return 1;
        }
    return 0;
}

/* SET, ADD and DELIVER rises outside an actual stage range are auxiliary. Shared
   progress words can have gaps (RFD intro ends at 2; finale starts above 3). */
static inline void world_quest_tally_rise(WorldTally* tally, uint16_t ref, uint32_t value) {
    if (OSRS_QUEST_PROGRESS_REF[ref]) {
        OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[ref];
        for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++) {
            const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[i]];
            if (d->progress.varp == r.varp && d->progress.lo == r.lo && d->progress.hi == r.hi &&
                value > d->unstartedstate && value <= d->endstate) {
                tally->quest_steps++;
                return;
            }
        }
    }
    tally->quest_aux++;
}

/* XMarksTheSpotQuest.kt CLUE_ITEMS and CASKET, in cache gameval order. */
enum { WORLD_XM_BOB = 23067, WORLD_XM_MAP = 23068, WORLD_XM_ORB = 23069, WORLD_XM_CIPHER = 23070, WORLD_XM_CASKET = 23071 };

static inline uint16_t world_quest_xm_item(uint32_t stage) {
    return stage >= 2 && stage <= 6 ? (uint16_t)(WORLD_XM_BOB + stage - 2) : OSRS_QUEST_NONE;
}

/* OpenRune XMarksTheSpotQuest.feelOrb: Chebyshev bands and a comparison with the previous sample, not the last tile.
   The cache varbit stores distance + 1 (zero means no previous sample), saturating at its 13-bit maximum. */
static inline void world_quest_feel_orb(WorldAgent* a, const OsrsQuestArea* area) {
    int dx = abs(a->p.x - (area->x0 + area->x1) / 2), dy = abs(a->p.y - (area->y0 + area->y1) / 2);
    int d = a->plane != area->plane ? 500 : dx > dy ? dx : dy;
    int previous = (int)osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_XM_PREV_DISTANCE) - 1;
    int shaking = world_quest_in_area(area, a->p.x, a->p.y, a->plane);
    int heat = shaking ? 8 : d >= 500 ? 1 : d >= 200 ? 2 : d >= 150 ? 3 : d >= 100 ? 4 : d >= 70 ? 5 : d >= 30 ? 6 : 7;
    int trend = shaking || previous < 0 ? 0 : d < previous ? 1 : d > previous ? 2 : 3;
    osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_XM_PREV_DISTANCE, (uint32_t)(d < 8191 ? d + 1 : 8191));
    osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_XM_HEAT, (uint32_t)heat);
    osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_XM_TREND, (uint32_t)trend);
}

static inline void world_quest_effect(World* w, uint32_t agent, const OsrsQuestNode* x, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    switch (x->a) {
        case OSRS_QE_SET_VAR: {
            OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[x->b];
            if ((uint32_t)x->c > osrs_quest_var_get(a->quest, r)) world_quest_tally_rise(&w->tally[agent], x->b, (uint32_t)x->c);
            osrs_quest_var_set(a->quest, r, (uint32_t)x->c);
            return;
        }
        case OSRS_QE_ADD_VAR: {
            OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[x->b];
            uint32_t value = (uint32_t)((int64_t)osrs_quest_var_get(a->quest, r) + x->c);
            if (x->c > 0) world_quest_tally_rise(&w->tally[agent], x->b, value);
            osrs_quest_var_set(a->quest, r, value);
            return;
        }
        case OSRS_QE_DELIVER: {
            if (world_quest_deliver(a, x)) {
                uint16_t ref = (uint16_t)x->c;
                world_quest_tally_rise(&w->tally[agent], ref, osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_REFS[ref]));
            }
            return;
        }
        case OSRS_QE_INV_DEL: {
            uint16_t obj = x->b == OSRS_QUEST_NONE ? t->use_obj : x->b;
            uint32_t n = x->c ? (uint32_t)x->c : w_inv_count(w, agent, obj);
            if (w_inv_del(w, agent, obj, n) != n) world_abort("quest takes an obj the agent does not hold");
            return;
        }
        case OSRS_QE_INV_ADD: w_give(w, agent, x->b, (uint32_t)x->c); return;
        case OSRS_QE_NOHIT:
            if (!w->quest_hit) world_abort("quest nohit after a pause: a HIT_NPC trigger's nohit must come before its first dialogue page");
            w->quest_hit->nohit = 1;
            return;
        case OSRS_QE_NPC_HEAL: w->combat.npc[t->handle].hp = x->c ? (uint16_t)x->c : OSRS_NPC_DEFS[w->combat.npc[t->handle].def].hp; return;
        case OSRS_QE_RESTORE: a->p.current[x->b] = a->p.base[x->b]; return;
        case OSRS_QE_CHANGE_TYPE: {
            if (t->kind != WORLD_TARGET_NPC) world_abort("quest changetype with no npc target");
            if (t->handle < w->s->npc_spawn_count) {
                if (!x->c) world_abort("quest changetype on a static spawn takes ticks");
                uint16_t def = world_npc_spawn_def((uint16_t)x->b);
                if (def != WORLD_NONE16 && def != w->combat.npc[t->handle].def && OSRS_NPC_DEFS[def].combat_level > 0)
                    world_abort("changetype of a static spawn into a fighter keeps the base combat def: npcdel + spawn instead");
                world_npc_change_type(w, t->handle, (uint16_t)x->b, (uint32_t)x->c);
                return;
            }
            WorldNpcCombat* c = &w->combat.npc[t->handle];
            WorldNpc* n = &w->npcs[t->handle];
            w->owned[t->handle - w->s->npc_spawn_count].npc = (uint16_t)x->b;
            world_npc_show(w, t->handle, (uint16_t)x->b);
            c->def = world_npc_spawn_def((uint16_t)x->b);
            c->hp = OSRS_NPC_DEFS[c->def].hp;
            c->flags = (uint8_t)(world_npc_combat_flags(&OSRS_NPC_DEFS[c->def]) & ~WORLD_NPC_HUNTS);
            uint8_t new_size = OSRS_NPC_DEFS[c->def].size;
            if (new_size != n->size) {
                world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
                n->size = new_size;
                world_occupy(w, n->x, n->y, n->plane, n->size, 1, 1);
            }
            return;
        }
        case OSRS_QE_LOC_CHANGE: {
            WorldLoc l = world_quest_loc_near(w, a, (uint32_t)x->b, (uint32_t)x->c >> 16 & 15u);
            uint16_t to = osrs_world_def_of_cache_id(w->s, (uint32_t)x->c & 0xFFFFu);
            if (l.src == WORLD_NONE32) world_abort("quest loc change with no such loc near the agent");
            if (to == OSRS_WORLD_NONE16) world_abort("quest loc change to a loc with no world def (world_loc_keep.tsv: name def source)");
            world_loc_change(w, l.src, to, l.tile, l.shape_angle, (uint32_t)x->c >> 20);
            return;
        }
        case OSRS_QE_WORN_DEL: {
            const OsrsObjEquip* e = osrs_obj_equip(x->b);
            if (!e || a->worn.obj[e->wearpos[0]] != x->b) world_abort("quest takes a worn obj the agent does not wear");
            a->worn.obj[e->wearpos[0]] = OSRS_OBJ_NONE, a->worn.count[e->wearpos[0]] = 0, a->worn.vars[e->wearpos[0]] = 0;
            a->worn.rev = osrs_rev_next(a->worn.rev);
            world_spec_bar_check(a);
            return;
        }
        case OSRS_QE_XP: w_stat_advance(w, agent, (OsrsSkill)x->b, (uint32_t)x->c); return;
        case OSRS_QE_COMPLETE: {
            const OsrsQuestDef* d = &OSRS_QUEST_DEFS[x->b];
            w->tally[agent].quests_done++;
            w->tally[agent].quest_steps += osrs_quest_var_get(a->quest, d->progress) < d->endstate;
            osrs_quest_var_set(a->quest, d->progress, d->endstate);
            a->quest->v[OSRS_QUEST_VARP_QP] += d->qp;
            for (int i = d->xp_first; i < d->xp_first + d->xp_count; i++)
                w_stat_advance(w, agent, (OsrsSkill)OSRS_QUEST_XPS[i].stat, OSRS_QUEST_XPS[i].xp_tenths);
            for (int i = d->reward_first; i < d->reward_first + d->reward_count; i++)
                w_give(w, agent, OSRS_QUEST_REWARDS[i].obj, OSRS_QUEST_REWARDS[i].qty);
            a->p.run_energy = OSRS_RUN_ENERGY_FULL;
            if (x->b == OSRS_QUEST_RUMDEAL) a->c.disease_level = 0, a->c.q->disease_tick = 0;
            if (x->b == OSRS_QUEST_WANTED) {
                uint32_t k = osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_WANTED_KILLS) + 100;
                osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_WANTED_KILLS, k > 65535 ? 65535 : k);
            }
            return;
        }
        case OSRS_QE_TELEPORT: world_agent_place(w, agent, osrs_world_tile_x((uint32_t)x->c), osrs_world_tile_y((uint32_t)x->c), osrs_world_tile_plane((uint32_t)x->c)); return;
        case OSRS_QE_TELEPORT_REL:
            world_agent_place(w, agent, (uint32_t)(a->p.x + (int16_t)(x->c & 0xFFFF)), (uint32_t)(a->p.y + (int16_t)((uint32_t)x->c >> 16)),
                (uint32_t)(a->plane + (int16_t)x->b));
            return;
        case OSRS_QE_TRAVERSE: world_script_traverse(w, agent, t); return;
        case OSRS_QE_APRANGE: w_aprange(w, agent, (int8_t)x->c); return;
        case OSRS_QE_PASS_LOC: {
            uint32_t to = world_quest_pass_tile(w, a, t);
            world_agent_place(w, agent, osrs_world_tile_x(to), osrs_world_tile_y(to), a->plane);
            return;
        }
        case OSRS_QE_DROP: {
            if (t->kind != WORLD_TARGET_NPC) world_abort("quest drop without an npc target");
            const WorldNpc* n = &w->npcs[t->handle];
            world_obj_drop_at(w, x->b, (uint32_t)x->c, osrs_world_pack_tile(n->x, n->y, n->plane), agent);
            return;
        }
        case OSRS_QE_DROP_ALL: {
            if (t->kind != WORLD_TARGET_NPC) world_abort("quest dropall without an npc target");
            const WorldNpc* n = &w->npcs[t->handle];
            world_obj_add(w, x->b, (uint32_t)x->c, osrs_world_pack_tile(n->x, n->y, n->plane), agent, 0, WORLD_LOOT_DESPAWN_TICKS);
            return;
        }
        case OSRS_QE_NPC_WALK: {
            uint32_t best = WORLD_NONE32, best_d = WORLD_NONE32;
            if ((uint32_t)x->b < w->s->npc_type_cap) {
                for (uint32_t k = w->s->npc_type_begin[x->b], end = w->s->npc_type_begin[x->b + 1]; k < end; k++) {
                    uint32_t i = w->s->npc_type_spawns[k];
                    const WorldNpc* n = &w->npcs[i];
                    if (!world_npc_targetable(n) || n->plane != a->plane) continue;
                    uint32_t d = (uint32_t)(abs((int)n->x - a->p.x) > abs((int)n->y - a->p.y) ? abs((int)n->x - a->p.x) : abs((int)n->y - a->p.y));
                    if (d < best_d) best = i, best_d = d;
                }
            }
            if (best == WORLD_NONE32) world_abort("quest npcwalk with no live spawn of the npc on the agent's plane");
            WorldNpc* n = &w->npcs[best];
            n->dest_x = (uint16_t)osrs_world_tile_x((uint32_t)x->c), n->dest_y = (uint16_t)osrs_world_tile_y((uint32_t)x->c);
            n->walled_rev = 0;
            n->next_roll = w->tick + 6 + world_npc_roll_gap(w->seed, w->tick, best);
            world_npc_turn_wake(w, best);
            return;
        }
        case OSRS_QE_NPC_PUSH: {
            if (t->kind != WORLD_TARGET_NPC) world_abort("quest npcpush without an npc target");
            WorldNpc* n = &w->npcs[t->handle];
            n->dest_x = (uint16_t)(n->x + ((n->x > a->p.x) - (n->x < a->p.x)) * x->c);
            n->dest_y = (uint16_t)(n->y + ((n->y > a->p.y) - (n->y < a->p.y)) * x->c);
            n->walled_rev = 0;
            n->next_roll = w->tick + 6 + world_npc_roll_gap(w->seed, w->tick, t->handle);
            world_npc_turn_wake(w, t->handle);
            return;
        }
        case OSRS_QE_PAY: {
            uint32_t held = w_inv_count(w, agent, x->b), from_inv = held < (uint32_t)x->c ? held : (uint32_t)x->c;
            WorldBank* b = &w->banks[agent];
            if (held + wb_count(b, x->b) < (uint32_t)x->c) world_abort("quest pay of more than the agent carries and banks: branch on afford first");
            if (from_inv) w_inv_del(w, agent, x->b, from_inv);
            if ((uint32_t)x->c > from_inv) wb_take(b, wb_find(b, x->b), (uint32_t)x->c - from_inv, b->always_placeholder);
            return;
        }
        case OSRS_QE_DEATH_DROP: {
            WorldQuestDeath* d = w->quest_death;
            if (!d) world_abort("quest deathdrop outside a died trigger");
            if (d->n == WORLD_QUEST_DEATH_DROPS) world_abort("quest deathdrop past WORLD_QUEST_DEATH_DROPS");
            d->obj[d->n] = (uint16_t)x->b, d->count[d->n++] = (uint32_t)x->c;
            return;
        }
        case OSRS_QE_NPC_DEL:
            if (t->kind != WORLD_TARGET_NPC) world_abort("quest npcdel without an npc target");
            world_npc_despawn(w, t->handle);
            return;
        case OSRS_QE_DROP_AT: world_obj_drop_at(w, x->b, 1, (uint32_t)x->c == OSRS_QUEST_ANY_TILE ? t->tile : (uint32_t)x->c, agent); return;
        case OSRS_QE_CAST: {
            if (t->op != WORLD_OP_SPELL) world_abort("quest cast outside a spell trigger");
            world_runes_del(w, agent, &SKILL_ROWS[t->use_obj]);
            w_stat_advance(w, agent, OSRS_SKILL_MAGIC, SKILL_ROWS[t->use_obj].xp_tenths);
            w->tally[agent].casts++;
            return;
        }
        case OSRS_QE_DAMAGE:
        case OSRS_QE_DAMAGE_ROLL: {
            int16_t* hp = &a->p.current[OSRS_SKILL_HITPOINTS];
            int d = x->a == OSRS_QE_DAMAGE ? x->c + *hp * x->b / 100 : (int)w_random(w, agent, WORLD_QUEST_RNG_ROLL, (uint32_t)x->c + 1);
            *hp = (int16_t)(*hp - (d < *hp - 1 ? d : *hp - 1));
            return;
        }
        case OSRS_QE_ENGAGE: {
            if (t->kind != WORLD_TARGET_NPC) world_abort("quest engage without an npc target");
            world_npc_engaged(w, agent, t->handle, world_npc_regen_idle(&w->combat.npc[t->handle]), w->tick + 1);
            return;
        }
        case OSRS_QE_INV_ADD_VAR: w_give(w, agent, x->b, osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_REFS[x->c])); return;
        case OSRS_QE_SPAWN_OWNED: {
            uint32_t tile = (uint32_t)x->c;
            if (tile == OSRS_QUEST_ANY_TILE) {
                if (world_quest_owned(w, agent, x->b) != WORLD_NONE32) return;
                tile = osrs_world_pack_tile(a->p.x, a->p.y, a->plane);
            } else if (tile == OSRS_QUEST_TRIGGER_NPC_TILE) {
                if (t->kind != WORLD_TARGET_NPC) world_abort("quest spawn there without an npc target");
                const WorldNpc* n = &w->npcs[t->handle];
                tile = osrs_world_pack_tile(n->x, n->y, n->plane);
                if (world_quest_owned_at(w, agent, x->b, tile) != WORLD_NONE32) return;
            } else if (world_quest_owned_at(w, agent, x->b, tile) != WORLD_NONE32) {
                return;
            }
            world_npc_spawn_owned(w, agent, x->b, tile);
            return;
        }
        case OSRS_QE_SPAWN_FOR:
            if (world_quest_owned(w, agent, x->b) == WORLD_NONE32) {
                uint32_t i = world_npc_spawn_owned(w, agent, x->b, osrs_world_pack_tile(a->p.x, a->p.y, a->plane));
                w->owned_until[i - w->s->npc_spawn_count] = w->tick + (uint32_t)x->c;
            }
            return;
        case OSRS_QE_DESPAWN_OWNED: {
            for (uint32_t i; (i = world_quest_owned(w, agent, x->b)) != WORLD_NONE32;) world_npc_owned_leave(w, i);
            return;
        }
        case OSRS_QE_DISCARD:
            if (t->kind != WORLD_TARGET_HELD) world_abort("quest discard without a held target");
            world_obj_drop_slot(w, agent, (uint8_t)t->handle, 1);
            return;
        case OSRS_QE_ROLL:
            osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_REFS[x->b],
                1 + w_random(w, agent, WORLD_QUEST_RNG_ROLL + ((uint32_t)x->b << 16), (uint32_t)x->c));
            return;
        case OSRS_QE_DRAIN: {
            int n = (x->c & 0xFFFF) + a->p.base[x->b] * (x->c >> 16) / 100;
            a->p.current[x->b] = (int16_t)(x->c && a->p.current[x->b] > n ? a->p.current[x->b] - n : 0);
            return;
        }
        case OSRS_QE_STAMP: osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_REFS[x->b], w->tick + 1); return;
        case OSRS_QE_QUEUE: w_queue(w, agent, WORLD_QUEUE_SOFT, WORLD_SCRIPT_QUEST_RESUME, (uint32_t)x->c, x->alt); return;
        case OSRS_QE_LOC_ADD: {
            uint16_t def = osrs_world_def_of_cache_id(w->s, x->b);
            uint32_t tile = (uint32_t)x->c & 0x3FFFFFFFu;
            uint8_t shape_angle = (uint8_t)(10 << 2 | (uint32_t)x->c >> 30);
            if (world_loc_find(w, tile, def, shape_angle).src == WORLD_NONE32) world_loc_add(w, def, tile, shape_angle, OSRS_QUEST_LOC_ADD_TICKS);
            return;
        }
        case OSRS_QE_SWAP:
            if (!world_quest_swap(a, x->b, (uint16_t)x->c)) world_abort("quest swaps an obj the agent neither holds nor wears");
            return;
        case OSRS_QE_BANK_ALL: world_content_script(w, agent, WORLD_SCRIPT_BANK_ALL, t, 0); return;
        case OSRS_QE_OPEN_SHOP: {
            WorldTarget s = *t;
            if (x->c) s.op = (uint8_t)x->c;
            if (s.kind == WORLD_TARGET_NPC) s.type = world_npc_type(w, s.handle);
            world_content_script(w, agent, WORLD_SCRIPT_OPEN_SHOP, &s, 0);
            return;
        }
        case OSRS_QE_OPEN_BANK: world_content_script(w, agent, WORLD_SCRIPT_OPEN_BANK, t, 0); return;
        case OSRS_QE_OPEN_COLLECT: world_content_script(w, agent, WORLD_SCRIPT_OPEN_COLLECT, t, 0); return;
        case OSRS_QE_TEMPLE: world_mortton_temple(w, agent, t, x->c); return;
        case OSRS_QE_BARROWS: world_barrows(w, agent, t, x->c); return;
        case OSRS_QE_TOG: world_tog(w, agent, t, x->c); return;
        case OSRS_QE_ABYSS: world_abyss(w, agent, t, x->c); return;
        case OSRS_QE_WYSON: world_wyson_trade(w, agent); return;
        case OSRS_QE_WB_SUPPORT: world_wb_support(w, agent, t); return;
        case OSRS_QE_FEEL_ORB: world_quest_feel_orb(a, &OSRS_QUEST_AREAS[x->b]); return;
        case OSRS_QE_MES: return;
        default: world_abort("unknown quest effect");
    }
}

/** A SET_VAR that would start a content quest whose cache requirements the agent misses (osrs_quest_can_start). */
static inline int world_quest_start_refused(const WorldAgent* a, const OsrsQuestNode* x) {
    if (x->a != OSRS_QE_SET_VAR || !OSRS_QUEST_PROGRESS_REF[x->b]) return 0;
    OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[x->b];
    for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++) {
        int q = OSRS_QUEST_CONTENT_QUESTS[i];
        const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
        if (d->progress.varp != r.varp || d->progress.lo != r.lo || d->progress.hi != r.hi) continue;
        if (osrs_quest_status(a->quest, q) != OSRS_QUEST_NOT_STARTED || (uint32_t)x->c <= d->unstartedstate) continue;
        if (osrs_quest_can_start(q, a->p.base, a->p.current, world_combat_level(&a->p), a->quest) != OSRS_QUEST_START_OK) return 1;
    }
    return 0;
}

/** Runs the graph from node until it pauses, delays or ends. Returns 0 on OSRS_QE_FALLTHROUGH (caller delegates to skills), 1 otherwise. */
static inline int world_quest_run(World* w, uint32_t agent, uint16_t node, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    for (;;) {
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[node];
        switch (x->kind) {
            case OSRS_QN_END:
                if (a->modal == WORLD_MODAL_DIALOG) w_close_modal(w, agent);
                return 1;
            case OSRS_QN_PAGE_NPC:
            case OSRS_QN_PAGE_PLAYER:
            case OSRS_QN_PAGE_MESBOX:
            case OSRS_QN_PAGE_OBJBOX:
            case OSRS_QN_MENU:
                w->tally[agent].dialog_pages++;
                w_pause(w, agent, WORLD_MODAL_DIALOG, WORLD_SCRIPT_QUEST_CHOICE, t, node);
                if (x->kind != OSRS_QN_MENU) w_queue_at(w, agent, WORLD_QUEUE_SOFT, WORLD_SCRIPT_QUEST_CONTINUE, w->tick + 1, node);
                return 1;
            case OSRS_QN_BRANCH: node = world_quest_cond(w, agent, x, t) ? x->alt : x->next; break;
            case OSRS_QN_LOCK:
                a->cold->lock = 0;
                w_pause(w, agent, WORLD_MODAL_LOCK, WORLD_SCRIPT_QUEST_LOCK, t, node);
                return 1;
            case OSRS_QN_EFFECT:
                if (x->a == OSRS_QE_MAGE_ARENA_DUEL) {
                    node = world_ma1_start(w, agent) != WORLD_NONE32 ? x->next : OSRS_QUEST_NODE_END;
                    break;
                }
                if (x->a == OSRS_QE_PICKUP) {
                    node = world_script_obj_take(w, agent, t) ? x->next : OSRS_QUEST_NODE_END;
                    break;
                }
                if (x->a == OSRS_QE_FALLTHROUGH || x->a == OSRS_QE_DELAY || world_quest_start_refused(a, x)) {
                    if (a->modal == WORLD_MODAL_DIALOG) w_close_modal(w, agent);
                    if (x->a == OSRS_QE_DELAY) w_delay(w, agent, (uint32_t)x->c, WORLD_SCRIPT_QUEST_RESUME, t, x->next);
                    return x->a != OSRS_QE_FALLTHROUGH;
                }
                world_quest_effect(w, agent, x, t);
                node = x->next;
                break;
            default: world_abort("unknown quest node");
        }
    }
}

/* A trigger can bind the NPC itself (e.g. feeding the crocodile) or a specific
   form (the crying troll child). Neither kind applies when the NPC is hidden. */
static inline uint16_t world_quest_npc_entry(int kind, uint16_t base, uint16_t view, uint16_t obj, uint8_t op) {
    if (view == OSRS_QUEST_NONE) return OSRS_QUEST_NODE_END;
    uint16_t entry = osrs_quest_trigger_entry(kind, view, obj, op, OSRS_QUEST_ANY_TILE);
    if (entry != OSRS_QUEST_NODE_END || view == base) return entry;
    return osrs_quest_trigger_entry(kind, base, obj, op, OSRS_QUEST_ANY_TILE);
}

/** Entry node of the agent's view of t, OSRS_QUEST_NODE_END when none. */
static inline uint16_t world_quest_entry(const World* w, uint32_t agent, const WorldTarget* t, WorldTrigger trigger) {
    WorldQuestKey k = world_quest_key(w, t, trigger);
    int type = k.multi < 0 ? k.type : world_quest_view(&w->agents[agent], k.multi, (uint16_t)k.type);
    if (k.multi == OSRS_QUEST_MULTI_NPC) return world_quest_npc_entry(k.kind, k.type, type, k.obj, k.op);
    return osrs_quest_trigger_entry(k.kind, type, k.obj, k.op, k.tile);
}

static inline int world_quest_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    switch (script) {
        case WORLD_SCRIPT_QUEST:
        case WORLD_SCRIPT_QUEST_AP: {
            uint16_t entry = world_quest_entry(w, agent, t, script == WORLD_SCRIPT_QUEST_AP ? WORLD_TRIGGER_AP : WORLD_TRIGGER_OP);
            if (entry == OSRS_QUEST_NODE_END || (t->op == WORLD_OP_USE && !w_inv_count(w, agent, t->use_obj))) {
                w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
                return 1;
            }
            return world_quest_run(w, agent, entry, t);
        }
        case WORLD_SCRIPT_QUEST_CHOICE: {
            const OsrsQuestNode* x = &OSRS_QUEST_NODES[a->cold->modal_arg];
            int choice = t->op - 1;
            const WorldTarget mt = a->cold->modal_target;
            if (a->cold->modal_script == WORLD_SCRIPT_QUEST_CHOICE && x->kind == OSRS_QN_MENU && choice >= 0 && choice < x->a)
                world_quest_run(w, agent, OSRS_QUEST_OPTIONS[x->b + choice].target, &mt);
            return 1;
        }
        case WORLD_SCRIPT_QUEST_CONTINUE: {
            if (a->modal != WORLD_MODAL_DIALOG || a->cold->modal_script != WORLD_SCRIPT_QUEST_CHOICE || a->cold->modal_arg != arg) return 1;
            const WorldTarget mt = a->cold->modal_target;
            world_quest_run(w, agent, OSRS_QUEST_NODES[arg].next, &mt);
            return 1;
        }
        case WORLD_SCRIPT_QUEST_RESUME: world_quest_run(w, agent, (uint16_t)arg, t); return 1;
        case WORLD_SCRIPT_QUEST_LOCK: {
            const OsrsQuestNode* x = &OSRS_QUEST_NODES[a->cold->modal_arg];
            int b = t->op - 1;
            if (b < 2 * x->a) {
                int at = 5 * (b >> 1), v = ((int)(a->cold->lock >> at & 31u) + (b & 1 ? 1 : 25)) % 26;
                a->cold->lock = (a->cold->lock & ~(31u << at)) | (uint32_t)v << at;
                return 1;
            }
            const WorldTarget mt = a->cold->modal_target;
            w_close_modal(w, agent);
            world_quest_run(w, agent, a->cold->lock == (uint32_t)x->c ? x->alt : x->next, &mt);
            return 1;
        }
        case WAB_S_OBS_ROLL: wab_obstacle_roll(w, agent, t, arg); return 1;
        case WAB_S_OBS_LAND: wab_obstacle_land(w, agent, arg); return 1;
        default: world_abort("not a quest script"); return 1;
    }
}

/* A hash collision only widens the range of triggers checked. Keep generated order:
   a script can move the player before the next trigger. */
typedef struct {
    uint16_t begin, end;
} WorldQuestEnterRange;

static WorldQuestEnterRange world_quest_enters[4096];

static inline uint32_t world_quest_enter_bucket(uint32_t x, uint32_t y, uint32_t plane) {
    return ((plane << 18 | x << 9 | y) * 0x9E3779B1u) >> 20;
}

static void world_quest_index_enters(void) {
    for (int i = 0; i < OSRS_QUEST_ENTER_COUNT; i++) {
        const OsrsQuestArea* r = &OSRS_QUEST_AREAS[OSRS_QUEST_TRIGGERS[OSRS_QUEST_ENTERS[i]].type];
        for (int x = r->x0 >> 5; x <= r->x1 >> 5; x++)
            for (int y = r->y0 >> 5; y <= r->y1 >> 5; y++) {
                WorldQuestEnterRange* range = &world_quest_enters[world_quest_enter_bucket(x, y, r->plane)];
                if (!range->end) range->begin = (uint16_t)i;
                range->end = (uint16_t)(i + 1);
            }
    }
}

static inline int world_quest_next_enter(const WorldAgent* a, int x0, int y0, int from) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, world_quest_index_enters);
    WorldQuestEnterRange range = world_quest_enters[world_quest_enter_bucket(a->p.x >> 5, a->p.y >> 5, a->plane)];
    for (int i = from > range.begin ? from : range.begin; i < range.end; i++) {
        const OsrsQuestArea* r = &OSRS_QUEST_AREAS[OSRS_QUEST_TRIGGERS[OSRS_QUEST_ENTERS[i]].type];
        if (world_quest_in_area(r, a->p.x, a->p.y, a->plane) && !world_quest_in_area(r, x0, y0, a->plane)) return i;
    }
    return -1;
}

static inline void world_quest_moved(World* w, uint32_t agent, int x0, int y0) {
    const WorldAgent* a = &w->agents[agent];
    int i = 0;
    while ((i = world_quest_next_enter(a, x0, y0, i)) >= 0) {
        world_quest_run(w, agent, OSRS_QUEST_TRIGGERS[OSRS_QUEST_ENTERS[i]].entry, &WORLD_NO_TARGET);
        i++;
    }
}

/** White Knight reputation score tracked once deputised in Wanted! (+1 Black Knight, -1 White Knight). */
static inline void world_wanted_kill_score(WorldAgent* a, uint16_t type) {
    if (osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_WANTED_MAIN) < 5) return;
    int delta = (type == 516 || type == 517 || type == 4331 || type == 11952 || type == 11953) ? 1
              : (type == 1798 || type == 1799 || type == 1800 || type == 1829 ||
                 type == 11948 || type == 11949 || type == 11950 || type == 11951) ? -1 : 0;
    if (!delta) return;
    int k = (int)osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_WANTED_KILLS) + delta;
    osrs_quest_var_set(a->quest, OSRS_QUEST_VAR_WANTED_KILLS, (uint32_t)(k < 0 ? 0 : k > 65535 ? 65535 : k));
}

/** The death owner's hook: agent killed npc spawn index i. */
static inline void world_quest_kill(World* w, uint32_t agent, uint32_t i) {
    const WorldTarget t = {.handle = i, .type = world_npc_type(w, i), .kind = WORLD_TARGET_NPC};
    world_wanted_kill_score(&w->agents[agent], t.type);
    uint16_t entry = osrs_quest_trigger_entry(OSRS_QT_KILL, world_quest_view(&w->agents[agent], OSRS_QUEST_MULTI_NPC, t.type), OSRS_QUEST_NONE, 0,
        OSRS_QUEST_ANY_TILE);
    if (entry != OSRS_QUEST_NODE_END) world_quest_run(w, agent, entry, &t);
}

/** The skill owner's hook as a skill action's product obj enters agent's inventory: its OBTAIN trigger runs (lostcity herblore.rs2 mix). */
static inline void world_quest_obtain(World* w, uint32_t agent, uint16_t obj) {
    uint16_t entry = osrs_quest_trigger_entry(OSRS_QT_OBTAIN, obj, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE);
    if (entry != OSRS_QUEST_NODE_END) world_quest_run(w, agent, entry, &WORLD_NO_TARGET);
}

/** The combat owner's hook as agent rolls an attack of style (and elemental spell, WorldQuestHit) on npc i flagged WORLD_NPC_QUEST_HIT: its
    HIT_NPC trigger runs; 1 when it NOHITs, which rolls the hit at 0 (lostcity npc_max_dealt 0). */
static inline int world_quest_hit(World* w, uint32_t agent, uint32_t i, int style, int spell) {
    const WorldTarget t = {.handle = i, .type = world_npc_type(w, i), .kind = WORLD_TARGET_NPC};
    WorldQuestHit hit = {(uint8_t)style, (uint8_t)spell, 0};
    w->quest_hit = &hit;
    world_quest_run(w, agent, osrs_quest_trigger_entry(OSRS_QT_HIT_NPC, t.type, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE), &t);
    w->quest_hit = NULL;
    return hit.nohit;
}

/** The combat owner's hook as agent's hit takes npc i flagged WORLD_NPC_QUEST_DEATH to 0: its DEATH_NPC trigger runs first (NPC_HEAL keeps it
    alive). */
static inline void world_quest_npc_death(World* w, uint32_t agent, uint32_t i) {
    const WorldTarget t = {.handle = i, .type = world_npc_type(w, i), .kind = WORLD_TARGET_NPC};
    world_quest_run(w, agent, osrs_quest_trigger_entry(OSRS_QT_DEATH_NPC, t.type, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE), &t);
}

/** The combat owner's hook as npc i's hit, flagged WORLD_NPC_QUEST_KILLS, would take agent to 0: its DEATH_AGENT trigger runs first; whether
    it cancels the hit (nohit: lostcity viking_honour_death leaves combat_viking_damage_player before ~damage_self). */
static inline int world_quest_agent_death(World* w, uint32_t agent, uint32_t i) {
    const WorldTarget t = {.handle = i, .type = world_npc_type(w, i), .kind = WORLD_TARGET_NPC};
    WorldQuestHit hit = {0, 0, 0};
    w->quest_hit = &hit;
    world_quest_run(w, agent, osrs_quest_trigger_entry(OSRS_QT_DEATH_AGENT, t.type, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE), &t);
    w->quest_hit = NULL;
    return hit.nohit;
}

/** Dialogue head for obs and masks: the open page or menu node, OSRS_QUEST_NODE_END when no quest dialogue is open. */
static inline uint16_t world_quest_dialog_node(const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    return a->modal == WORLD_MODAL_DIALOG && a->cold->modal_script == WORLD_SCRIPT_QUEST_CHOICE ? (uint16_t)a->cold->modal_arg : OSRS_QUEST_NODE_END;
}

#endif
