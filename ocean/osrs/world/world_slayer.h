/* Slayer (wiki Slayer, Slayer task, Slayer reward point, Slayer Master, Slayer Rewards). A master's Assignment op rolls a weighted task of
   its cache slayer_master_task rows; kills of the task family count down and give Slayer xp; the last kill advances the streak and pays
   the master's points. The Rewards op opens WORLD_MODAL_SLAYER: unlocks, item rewards, task cancel, block and unblock, all paid in points.
   Tables: gen/slayer_generated.h (gen_world_slayer.c). The combat owner calls world_slayer_kill on a kill, world_slayer_wounds before an
   attack, world_slayer_npc_rule on an NPC attack, world_slayer_boost on a player roll and world_slayer_land / world_slayer_auto_finish
   as a hit lands. Konar's keys open the brimstone chest; the enchanted gem's and slayer ring's Check show the task the obs already holds. */
#ifndef OSRS_WORLD_SLAYER_H
#define OSRS_WORLD_SLAYER_H

#include "ocean/osrs/world/world_engine.h"

typedef enum { WORLD_SLAYER_STANDARD, WORLD_SLAYER_TURAEL, WORLD_SLAYER_WILDERNESS, WORLD_SLAYER_KONAR } WorldSlayerKind;
enum { WORLD_SLAYER_HELM = 1, WORLD_SLAYER_MIRROR = 2 };
enum { WORLD_SLAYER_PIERCE = 1, WORLD_SLAYER_GUARANTEED = 2, WORLD_SLAYER_FIRST = 4 };
enum { WORLD_SLAYER_DRAINS = 7, WORLD_SLAYER_REQS = 2, WORLD_SLAYER_NO_UNLOCK = 0xFF };
enum { WORLD_SLAYER_SUP_WILD = 1 };

typedef struct {
    uint16_t cache_id, rep_npc;
    uint8_t min_combat, all_n, all_stat[WORLD_SLAYER_REQS], all_level[WORLD_SLAYER_REQS], any_n, any_stat[WORLD_SLAYER_REQS], any_level[WORLD_SLAYER_REQS];
    uint8_t ext_unlock, ext_add;
    uint16_t ext_min, ext_max;
    uint8_t weight_unlock, weight, block_unlock, quest, quest_status;
} WorldSlayerTask;

typedef struct {
    uint16_t npc[2];
    uint8_t op, rewards_op, slayer_level, combat_level, points, kind, ap_range;
    uint16_t first, count;
} WorldSlayerMaster;

typedef struct {
    uint8_t task, weight;
    uint16_t min, max;
    uint8_t unlock;
    uint16_t area_first;
    uint8_t area_n;
} WorldSlayerAssign;

typedef struct {
    uint8_t quest, status;
} WorldSlayerQuestReq;

typedef struct {
    uint8_t area_id, first, n;
    WorldSlayerQuestReq quest[2];
    uint8_t stat, level;
} WorldSlayerArea;

typedef struct {
    uint16_t x0, y0, x1, y1;
    uint8_t p0, p1;
} WorldSlayerRect;

typedef struct {
    uint16_t obj;
    uint8_t groups, fixed, max, hp_pct, flags;
    uint8_t drain[WORLD_SLAYER_DRAINS];
} WorldSlayerGear;

typedef struct {
    uint8_t bit;
    uint16_t cost, icon;
} WorldSlayerUnlock;

typedef struct {
    uint16_t obj, qty, cost;
    uint8_t req_stat[WORLD_SLAYER_REQS], req_level[WORLD_SLAYER_REQS], unique;
} WorldSlayerItem;

typedef struct {
    uint8_t threshold, unlock, wasted, first, count;
    uint16_t auto_worn, bypass_worn;
} WorldSlayerFinisher;

typedef struct {
    uint16_t obj, after;
} WorldSlayerFinishObj;

typedef struct {
    uint16_t npc;
    uint8_t flags;
} WorldSlayerSuperior;

typedef struct {
    uint16_t obj;
    uint8_t weight;
    uint32_t min, max;
    uint8_t level, lure;
} WorldSlayerLoot;

#include "ocean/osrs/world/gen/slayer_generated.h"

static const uint8_t WORLD_SLAYER_DRAIN_SKILLS[WORLD_SLAYER_DRAINS] = {OSRS_SKILL_ATTACK,  OSRS_SKILL_STRENGTH, OSRS_SKILL_MAGIC, OSRS_SKILL_RANGED,
                                                                      OSRS_SKILL_DEFENCE, OSRS_SKILL_PRAYER,   OSRS_SKILL_AGILITY};

enum {
    WORLD_SCRIPT_SLAYER_ASSIGN = 0x300,
    WORLD_SCRIPT_SLAYER_REWARDS,
    WORLD_SCRIPT_SLAYER_BUTTON,
    WORLD_SCRIPT_SLAYER_FINISH,
    WORLD_SCRIPT_SLAYER_HELM,
    WORLD_SCRIPT_SLAYER_DISASSEMBLE,
    WORLD_SCRIPT_SLAYER_CHECK,
    WORLD_SCRIPT_SLAYER_CHEST,
    WORLD_SCRIPT_SLAYER_END
};
enum { WORLD_RNG_SLAYER_TASK = 0x10300, WORLD_RNG_SLAYER_AMOUNT, WORLD_RNG_SLAYER_SUPERIOR, WORLD_RNG_SLAYER_AREA, WORLD_RNG_SLAYER_KEY, WORLD_RNG_SLAYER_CHEST };

/* Rewards interface entries, window order: the unlocks, the item rewards, cancel, block, then unblock of each block slot. */
enum {
    WORLD_SLAYER_E_ITEM = WORLD_SLAYER_UNLOCK_COUNT,
    WORLD_SLAYER_E_CANCEL = WORLD_SLAYER_E_ITEM + WORLD_SLAYER_ITEM_COUNT,
    WORLD_SLAYER_E_BLOCK,
    WORLD_SLAYER_E_UNBLOCK,
    WORLD_SLAYER_ENTRIES = WORLD_SLAYER_E_UNBLOCK + WORLD_SLAYER_BLOCK_SLOTS
};

/* OpenRune SlayerTaskRewards: points start on the 5th task of a streak, the varbit holds 131071; SlayerGear.ENGAGEMENT_RESET_TICKS.
   Superiors (wiki Superior slayer monster: 1/200, gone after 2 minutes unattacked; OpenRune SlayerSuperiorManager: 1/180 on a
   Wilderness task). */
#define WORLD_SLAYER_FIRST_PAID_STREAK 5
#define WORLD_SLAYER_MAX_POINTS 131071u
#define WORLD_SLAYER_ENGAGEMENT_TICKS 20
#define WORLD_SLAYER_SUPERIOR_CHANCE 200
#define WORLD_SLAYER_SUPERIOR_CHANCE_WILD 180
#define WORLD_SLAYER_SUPERIOR_IDLE_TICKS 200
#define WORLD_SLAYER_TASK_CAVE_KRAKEN WORLD_SLAYER_TASK_COUNT

static inline int world_slayer_has(const WorldSlayer* s, uint8_t unlock) { return unlock != WORLD_SLAYER_NO_UNLOCK && (s->unlocks >> unlock & 1); }

/** WORLD_SLAYER_MASTERS row of master npc id npc, -1 for none. */
static inline int world_slayer_master_of(uint16_t npc) {
    for (int m = 0; m < WORLD_SLAYER_MASTER_COUNT; m++)
        if (WORLD_SLAYER_MASTERS[m].npc[0] == npc || WORLD_SLAYER_MASTERS[m].npc[1] == npc) return m;
    return -1;
}

/** Whether a kill of OSRS_NPC_DEFS row def counts for task (dense row, 0 none never counts). */
static inline int world_slayer_member(uint8_t task, uint32_t def) {
    return task && (WORLD_SLAYER_DEF_TASK[def][0] == task || WORLD_SLAYER_DEF_TASK[def][1] == task);
}

static inline int world_slayer_in(const uint16_t* objs, int n, uint16_t obj) {
    for (int k = 0; k < n; k++)
        if (objs[k] == obj) return 1;
    return 0;
}

static inline int world_slayer_wears(const WorldAgent* a, uint16_t obj) {
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] == obj) return 1;
    return 0;
}

/** The WORLD_SLAYER_FINISH_OBJS row of obj among finisher f's objs, -1 for none. */
static inline int world_slayer_finish_obj(uint8_t f, uint16_t obj) {
    const WorldSlayerFinisher* x = &WORLD_SLAYER_FINISHERS[f];
    for (int k = x->first; k < x->first + x->count; k++)
        if (WORLD_SLAYER_FINISH_OBJS[k].obj == obj) return k;
    return -1;
}

static inline uint16_t world_slayer_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP && (t->kind != WORLD_TARGET_NPC || (t->op == WORLD_OP_USE && t->use_obj != 21754))) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_IF) return t->type == WORLD_MODAL_SLAYER ? WORLD_SCRIPT_SLAYER_BUTTON : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC)
        return w->s->loc_def_cache_id[t->type] != WORLD_SLAYER_CHEST_LOC ? WORLD_SCRIPT_NONE
               : t->op == WORLD_SLAYER_CHEST_UNLOCK                    ? WORLD_SCRIPT_SLAYER_CHEST
               : t->op == WORLD_SLAYER_CHEST_CHECK                     ? WORLD_SCRIPT_SLAYER_CHECK
                                                                       : WORLD_SCRIPT_NONE;
    for (int k = 0; k < WORLD_SLAYER_CHECK_COUNT; k++)
        if (t->type == WORLD_SLAYER_CHECKS[k][0] && t->op == WORLD_SLAYER_CHECKS[k][t->kind == WORLD_TARGET_WORN ? 2 : 1] &&
            (t->kind == WORLD_TARGET_HELD || t->kind == WORLD_TARGET_WORN))
            return WORLD_SCRIPT_SLAYER_CHECK;
    if (t->kind == WORLD_TARGET_HELD) {
        if (t->type == WORLD_SLAYER_HELM_OBJ && t->op == WORLD_SLAYER_HELM_DISASSEMBLE) return WORLD_SCRIPT_SLAYER_DISASSEMBLE;
        int m_a = (t->type >= 8901 && t->type <= 8921 && ((t->type - 8901) & 1) == 0) || (t->type >= 11774 && t->type <= 11784);
        int m_b = (t->use_obj >= 8901 && t->use_obj <= 8921 && ((t->use_obj - 8901) & 1) == 0) || (t->use_obj >= 11774 && t->use_obj <= 11784);
        int p_a = m_a || world_slayer_in(WORLD_SLAYER_HELM_PARTS + 1, 5, t->type);
        int p_b = m_b || world_slayer_in(WORLD_SLAYER_HELM_PARTS + 1, 5, t->use_obj);
        int parts = t->op == WORLD_OP_USE && t->type != t->use_obj && p_a && p_b && !(m_a && m_b);
        return parts ? WORLD_SCRIPT_SLAYER_HELM : WORLD_SCRIPT_NONE;
    }
    if (t->kind != WORLD_TARGET_NPC) return WORLD_SCRIPT_NONE;
    if (t->op == WORLD_OP_USE) {
        uint16_t def = w->combat.npc[t->handle].def;
        return def != WORLD_NONE16 && WORLD_SLAYER_DEF_FINISH[def] && world_slayer_finish_obj(WORLD_SLAYER_DEF_FINISH[def], t->use_obj) >= 0
                   ? WORLD_SCRIPT_SLAYER_FINISH
                   : WORLD_SCRIPT_NONE;
    }
    int m = world_slayer_master_of(t->type);
    if (m < 0 || (trigger != WORLD_TRIGGER_OP && !WORLD_SLAYER_MASTERS[m].ap_range)) return WORLD_SCRIPT_NONE;
    return t->op == WORLD_SLAYER_MASTERS[m].op ? WORLD_SCRIPT_SLAYER_ASSIGN : t->op == WORLD_SLAYER_MASTERS[m].rewards_op ? WORLD_SCRIPT_SLAYER_REWARDS : WORLD_SCRIPT_NONE;
}

static inline int world_slayer_owns(uint16_t script) { return script >= WORLD_SCRIPT_SLAYER_ASSIGN && script < WORLD_SCRIPT_SLAYER_END; }

/** Objs some slayer owner takes by use: the helmet parts on each other, the finishing items on npcs. */
static inline void world_slayer_use_objs(uint8_t* use_src) {
    for (int k = 0; k < 6; k++) use_src[WORLD_SLAYER_HELM_PARTS[k]] |= 1u << WORLD_TARGET_HELD;
    for (uint16_t o = 8901; o <= 8921; o += 2) use_src[o] |= 1u << WORLD_TARGET_HELD;
    for (uint16_t o = 11774; o <= 11784; o++) use_src[o] |= 1u << WORLD_TARGET_HELD;
    for (int k = 0; k < (int)(sizeof(WORLD_SLAYER_FINISH_OBJS) / sizeof(WORLD_SLAYER_FINISH_OBJS[0])); k++)
        use_src[WORLD_SLAYER_FINISH_OBJS[k].obj] |= 1u << WORLD_TARGET_NPC;
    use_src[6664] |= 1u << WORLD_TARGET_NPC;
    use_src[13273] |= 1u << WORLD_TARGET_LOC;
}

/** Konar's location roll may send the agent to area d (wiki Konar quo Maten, Tasks: only places the player can enter): its quests at their
    least status and its stat on the base level. */
static inline int world_slayer_area_open(const WorldAgent* a, uint8_t d) {
    const WorldSlayerArea* r = &WORLD_SLAYER_AREAS[d];
    for (int k = 0; k < 2; k++)
        if (r->quest[k].quest != 255 && osrs_quest_status(a->quest, r->quest[k].quest) < (OsrsQuestStatus)r->quest[k].status) return 0;
    return a->p.base[r->stat] >= r->level;
}

/** The areas of assign row as the agent may be sent to, into open; their count. */
static inline int world_slayer_open_areas(const WorldAgent* a, const WorldSlayerAssign* as, uint8_t* open) {
    int n = 0;
    for (int k = as->area_first; k < as->area_first + as->area_n; k++)
        if (world_slayer_area_open(a, WORLD_SLAYER_ASSIGN_AREAS[k])) open[n++] = WORLD_SLAYER_ASSIGN_AREAS[k];
    return n;
}

/** OpenRune SlayerTaskManager.isEligibleTask: not blocked, its task unlock owned, its block unlock not owned, its quest at least started or
    done (wiki Slayer training, Access to Slayer tasks), combat level (skipped for the Wilderness master), every "all" stat, one "any" stat,
    on base levels; a Konar row with an area the agent may be sent to. */
static inline int world_slayer_eligible(const WorldAgent* a, const WorldSlayerAssign* as, int combat, int wilderness) {
    const WorldSlayer* s = &a->slayer;
    const WorldSlayerTask* t = &WORLD_SLAYER_TASKS[as->task];
    uint8_t open[8];
    if ((as->unlock != WORLD_SLAYER_NO_UNLOCK && !world_slayer_has(s, as->unlock)) || world_slayer_has(s, t->block_unlock)) return 0;
    if (as->area_n && !world_slayer_open_areas(a, as, open)) return 0;
    if (t->quest != 255 && osrs_quest_status(a->quest, t->quest) < (OsrsQuestStatus)t->quest_status) return 0;
    for (int k = 0; k < WORLD_SLAYER_BLOCK_SLOTS; k++)
        if (s->blocked[k] == as->task) return 0;
    if (!wilderness && combat < t->min_combat) return 0;
    for (int k = 0; k < t->all_n; k++)
        if (a->p.base[t->all_stat[k]] < t->all_level[k]) return 0;
    int any = !t->any_n;
    for (int k = 0; k < t->any_n; k++) any |= a->p.base[t->any_stat[k]] >= t->any_level[k];
    return any;
}

/** Roll weight of an eligible row: the task's unlock weighting when owned (Chance of Heavy Frost). */
static inline uint32_t world_slayer_weight(const WorldSlayer* s, const WorldSlayerAssign* as) {
    const WorldSlayerTask* t = &WORLD_SLAYER_TASKS[as->task];
    return world_slayer_has(s, t->weight_unlock) ? t->weight : as->weight;
}

/** Assignment at master m (OpenRune SlayerTaskManager.rollAssignment, wiki Slayer reward point): refused below the master's Slayer and
    combat levels; with a task, Turael replaces a task he would not give with one of his own and resets that task's streak, every
    other master refuses ("You're still hunting ..."), as does a master with no eligible task; else a task drawn by weight over the
    eligible rows, its amount uniform over [min, max], or the extension's range (extension_min_max) or the range plus the extension's
    (extension_additive) when that unlock is owned (OpenRune resolveTaskAmounts); a Konar task's area uniform over the ones the agent may be
    sent to (Mod Ash: an equal chance for each eligible area). */
static inline void world_slayer_assign(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    WorldSlayer* s = &a->slayer;
    int m = world_slayer_master_of(t->type);
    const WorldSlayerMaster* master = &WORLD_SLAYER_MASTERS[m];
    int combat = world_combat_level(&a->p);
    if (a->p.base[OSRS_SKILL_SLAYER] < master->slayer_level || combat < master->combat_level) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return;
    }
    int wild = master->kind == WORLD_SLAYER_WILDERNESS, own = 0;
    uint32_t total = 0, total_all = 0;
    for (int k = master->first; k < master->first + master->count; k++) {
        own |= WORLD_SLAYER_ASSIGNS[k].task == s->task;
        uint32_t wt = world_slayer_eligible(a, &WORLD_SLAYER_ASSIGNS[k], combat, wild) * world_slayer_weight(s, &WORLD_SLAYER_ASSIGNS[k]);
        total_all += wt;
        if (WORLD_SLAYER_ASSIGNS[k].task != s->last_task) total += wt;
    }
    int excl_last = total > 0;
    if (!excl_last) total = total_all;
    if (!total || (s->task && (master->kind != WORLD_SLAYER_TURAEL || own))) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (s->task) *(WORLD_SLAYER_MASTERS[s->master - 1].kind == WORLD_SLAYER_WILDERNESS ? &s->wild_streak : &s->streak) = 0;
    uint32_t r = w_random(w, agent, WORLD_RNG_SLAYER_TASK, total);
    int k = master->first;
    for (;; k++) {
        uint32_t wt = (excl_last && WORLD_SLAYER_ASSIGNS[k].task == s->last_task)
                          ? 0u
                          : world_slayer_eligible(a, &WORLD_SLAYER_ASSIGNS[k], combat, wild) * world_slayer_weight(s, &WORLD_SLAYER_ASSIGNS[k]);
        if (r < wt) break;
        r -= wt;
    }
    const WorldSlayerAssign* as = &WORLD_SLAYER_ASSIGNS[k];
    const WorldSlayerTask* task = &WORLD_SLAYER_TASKS[as->task];
    uint32_t lo = as->min, hi = as->max;
    if (world_slayer_has(s, task->ext_unlock)) lo = task->ext_add ? lo + task->ext_min : task->ext_min, hi = task->ext_add ? hi + task->ext_max : task->ext_max;
    s->task = as->task;
    s->last_task = as->task;
    s->master = (uint8_t)(m + 1);
    s->count = (uint16_t)(lo + w_random(w, agent, WORLD_RNG_SLAYER_AMOUNT, hi - lo + 1));
    uint8_t open[8];
    int n_open = world_slayer_open_areas(a, as, open);
    s->area = n_open ? open[w_random(w, agent, WORLD_RNG_SLAYER_AREA, (uint32_t)n_open)] : 0;
}

/** NPC i stands in the agent's Konar task area (wiki Konar quo Maten: kills elsewhere do not count); always without one. */
static inline int world_slayer_in_area(const World* w, const WorldSlayer* s, uint32_t i) {
    if (!s->area) return 1;
    const WorldNpc* n = &w->npcs[i];
    const WorldSlayerArea* a = &WORLD_SLAYER_AREAS[s->area];
    for (int k = a->first; k < a->first + a->n; k++) {
        const WorldSlayerRect* r = &WORLD_SLAYER_RECTS[k];
        if (n->x >= r->x0 && n->x <= r->x1 && n->y >= r->y0 && n->y <= r->y1 && n->plane >= r->p0 && n->plane <= r->p1) return 1;
    }
    return 0;
}

/** wiki Brimstone key: a Konar task kill of a monster of combat level L drops one with chance 1/(100 + floor((100 - L)^2 / 5)) below level 100,
    1/(120 - floor(min(L, 350) / 5)) from it, 20% likelier when the monster needs a Slayer level; always from a superior. */
static inline int world_slayer_key_drops(const World* w, uint32_t agent, uint32_t def, int raised) {
    int L = OSRS_NPC_DEFS[def].combat_level;
    uint32_t denom = L < 100 ? (uint32_t)(100 + (100 - L) * (100 - L) / 5) : (uint32_t)(120 - (L < 350 ? L : 350) / 5);
    return raised || w_random(w, agent, WORLD_RNG_SLAYER_KEY, denom * (WORLD_SLAYER_DEF_LEVEL[def] > 1 ? 5 : 1)) < (WORLD_SLAYER_DEF_LEVEL[def] > 1 ? 6u : 1u);
}

/** Points of the streak-th task at base points per task (wiki Slayer reward point: none before the 5th, x5 every 10th, x15 every 50th,
    x25 every 100th, x35 every 250th, x50 every 1000th). */
static inline uint32_t world_slayer_points(uint32_t base, uint32_t streak) {
    if (streak < WORLD_SLAYER_FIRST_PAID_STREAK) return 0;
    uint32_t mult = !(streak % 1000) ? 50 : !(streak % 250) ? 35 : !(streak % 100) ? 25 : !(streak % 50) ? 15 : !(streak % 10) ? 5 : 1;
    return base * mult;
}

/** The superior a task kill of NPC i (def) spawns for agent (wiki Superior slayer monster, OpenRune SlayerSuperiorManager.trySpawnSuperior):
    Bigger and Badder owned, the def has a superior (one available on a Wilderness task when on one), no superior of the agent already out,
    then 1 in 200 (180 on a Wilderness task). It appears on the killed NPC's tile, owned by the agent, passive, and leaves after
    WORLD_SLAYER_SUPERIOR_IDLE_TICKS unattacked. */
static inline void world_slayer_superior(World* w, uint32_t agent, uint32_t i, uint32_t def, int wild) {
    const WorldSlayerSuperior* sup = &WORLD_SLAYER_DEF_SUPERIOR[def];
    if (sup->npc == WORLD_NONE16 || !world_slayer_has(&w->agents[agent].slayer, WORLD_SLAYER_UNLOCK_SUPERIOR) || (wild && !(sup->flags & WORLD_SLAYER_SUP_WILD)))
        return;
    for (uint32_t k = 0; k < w->owned_cap; k++)
        if (w->owned_by[k] == agent && w->owned_superior[k]) return;
    if (w_random(w, agent, WORLD_RNG_SLAYER_SUPERIOR, wild ? WORLD_SLAYER_SUPERIOR_CHANCE_WILD : WORLD_SLAYER_SUPERIOR_CHANCE)) return;
    const WorldNpc* n = &w->npcs[i];
    uint32_t s = world_npc_spawn_owned(w, agent, sup->npc, osrs_world_pack_tile(n->x, n->y, n->plane));
    w->owned_until[s - w->s->npc_spawn_count] = w->tick + WORLD_SLAYER_SUPERIOR_IDLE_TICKS;
    w->owned_superior[s - w->s->npc_spawn_count] = 1;
    w->combat.npc[s].target = WORLD_NO_AGENT;
    w->npcs[s].mode = WORLD_NPC_WANDER;
}

/** A kill credited to agent of NPC i (OpenRune SlayerTaskManager.decreaseTask): on task (a Wilderness master's task only inside the
    Wilderness) the def's Slayer xp, one off the count and the superior roll; the last kill advances the master kind's streak, pays its
    points and ends the task. A Konar task counts only in its area and its kills may drop a brimstone key (untradeable: private for good, as any
    untradeable loot). A superior the agent raised gives its Slayer xp off task too (wiki Superior slayer monster). */
static inline void world_slayer_kill(World* w, uint32_t agent, uint32_t i, uint32_t def) {
    WorldSlayer* s = &w->agents[agent].slayer;
    int raised = i >= w->s->npc_spawn_count && w->owned_superior[i - w->s->npc_spawn_count];
    if (!world_slayer_member(s->task, def)) {
        if (raised) w_stat_advance(w, agent, OSRS_SKILL_SLAYER, WORLD_SLAYER_DEF_XP[def]);
        return;
    }
    const WorldSlayerMaster* master = &WORLD_SLAYER_MASTERS[s->master - 1];
    const WorldNpc* n = &w->npcs[i];
    int wild = master->kind == WORLD_SLAYER_WILDERNESS;
    if ((wild && !(osrs_world_area(w->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS)) || !world_slayer_in_area(w, s, i)) return;
    w_stat_advance(w, agent, OSRS_SKILL_SLAYER, WORLD_SLAYER_DEF_XP[def]);
    if (master->kind == WORLD_SLAYER_KONAR && world_slayer_key_drops(w, agent, def, raised))
        world_obj_add(w, WORLD_SLAYER_KEY_OBJ, 1, osrs_world_pack_tile(n->x, n->y, n->plane), agent, WORLD_NONE32, WORLD_LOOT_DESPAWN_TICKS);
    if (wild) {
        int L = OSRS_NPC_DEFS[def].combat_level;
        uint32_t denom = L < 80 ? (uint32_t)(100 + 3 * (80 - L) * (80 - L) / 8) : (uint32_t)(122 - (L < 350 ? L : 350) / 5);
        if (denom < 50) denom = 50;
        if (raised || !w_random(w, agent, WORLD_RNG_SLAYER_KEY, denom))
            world_obj_add(w, 23490u, 1, osrs_world_pack_tile(n->x, n->y, n->plane), agent, WORLD_NONE32, WORLD_LOOT_DESPAWN_TICKS);
    }
    if (!raised) world_slayer_superior(w, agent, i, def, wild);
    if (--s->count) return;
    uint16_t* streak = wild ? &s->wild_streak : &s->streak;
    (*streak)++;
    uint32_t points = s->points + world_slayer_points(master->points, *streak);
    s->points = points < WORLD_SLAYER_MAX_POINTS ? points : WORLD_SLAYER_MAX_POINTS;
    s->task = s->master = s->area = 0;
}

/** wiki Slayer: wounding a monster needs its Slayer level (boosts count). */
static inline int world_slayer_wounds(const WorldAgent* a, uint32_t def) {
    if (def == 464 && a->worn.obj[OSRS_WEARPOS_LEFT_HAND] != 7053) return 0;
    return def == WORLD_NONE16 || a->p.current[OSRS_SKILL_SLAYER] >= WORLD_SLAYER_DEF_LEVEL[def];
}

/** On-task boost of the worn head (wiki Black mask, Slayer helmet): 0 none, 1 melee only, 2 imbued (also ranged and magic). */
static inline int world_slayer_boost(const WorldAgent* a, uint32_t def) {
    uint16_t head = a->worn.obj[OSRS_WEARPOS_HAT];
    if (!world_slayer_member(a->slayer.task, def) || !world_slayer_in(WORLD_SLAYER_MASK_OBJS, WORLD_SLAYER_MASK_OBJS_COUNT, head)) return 0;
    return 1 + world_slayer_in(WORLD_SLAYER_IMBUED_OBJS, WORLD_SLAYER_IMBUED_OBJS_COUNT, head);
}

/** On-task boost for NPC i, enforcing Konar area and Krystilia Wilderness location rules. */
static inline int world_slayer_boost_npc(const World* w, const WorldAgent* a, uint32_t i, uint32_t def) {
    int b = world_slayer_boost(a, def);
    if (!b) return 0;
    const WorldSlayer* s = &a->slayer;
    if (s->master) {
        const WorldSlayerMaster* master = &WORLD_SLAYER_MASTERS[s->master - 1];
        const WorldNpc* n = &w->npcs[i];
        if (master->kind == WORLD_SLAYER_WILDERNESS && !(osrs_world_area(w->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS)) return 0;
    }
    if (!world_slayer_in_area(w, s, i)) return 0;
    return b;
}

/* ---- finishing items (OpenRune SlayerFinishers, wiki Rock hammer, Bag of salt, Ice cooler, Fungicide spray) ---- */

static inline WorldHitOut* world_out_hit(World* w, uint32_t agent, WorldHitTarget kind, uint32_t target, uint32_t tick, int damage);

/** Hitpoints of def's NPC after damage from hp: 0 for a finishing blow; a finisher's never below 1 otherwise, unless the agent
    (WORLD_NO_AGENT for none) wears the bypass obj (brine sabre on rockslugs). */
static inline uint16_t world_slayer_land(const World* w, uint32_t agent, uint32_t def, uint16_t hp, int damage, int finish) {
    uint16_t left = (uint16_t)(damage < hp && !finish ? hp - damage : 0);
    uint8_t f = WORLD_SLAYER_DEF_FINISH[def];
    if (left || !f || finish) return left;
    uint16_t bypass = WORLD_SLAYER_FINISHERS[f].bypass_worn;
    return bypass != WORLD_NONE16 && agent != WORLD_NO_AGENT && world_slayer_wears(&w->agents[agent], bypass) ? 0 : 1;
}

/** agent's finishing blow already on its way to NPC i. */
static inline int world_slayer_finishing(const World* w, uint32_t agent, uint32_t i) {
    const WorldCombatAgent* c = &w->agents[agent].c;
    for (int h = 0; h < c->out_n; h++)
        if (c->q->out[h].kind == WORLD_HIT_NPC && c->q->out[h].target == i && c->q->out[h].finish) return 1;
    return 0;
}

/** Spends finishing obj row k from inventory slot (the obj it leaves: kept, gone or the next charge) and queues the blow that kills NPC i a
    tick later (OpenRune FINISHING_HIT_DELAY). */
static inline void world_slayer_finish(World* w, uint32_t agent, uint32_t i, int k, int slot) {
    WorldAgent* a = &w->agents[agent];
    uint16_t after = WORLD_SLAYER_FINISH_OBJS[k].after;
    if (slot >= 0) {
        if (slot >= OSRS_INVENTORY_SIZE || a->inv.obj[slot] != WORLD_SLAYER_FINISH_OBJS[k].obj || !a->inv.count[slot]) return;
        if (after == WORLD_NONE16) osrs_obj_inv_del(&a->inv, a->inv.obj[slot], 1);
        else a->inv.obj[slot] = after, a->inv.rev = osrs_rev_next(a->inv.rev);
    }
    world_out_hit(w, agent, WORLD_HIT_NPC, i, w->tick + 1, w->combat.npc[i].hp)->finish = 1;
}

/** OpenRune SlayerFinisherScript.autoFinish: a hit of agent leaving finisher NPC i at hp 1..threshold finishes it when the agent wears the
    auto obj (granite hammer) or owns the unlock and holds a finishing obj (the ones that stay first). */
static inline void world_slayer_auto_finish(World* w, uint32_t agent, uint32_t i, uint32_t def, uint16_t hp) {
    uint8_t f = WORLD_SLAYER_DEF_FINISH[def];
    const WorldSlayerFinisher* x = &WORLD_SLAYER_FINISHERS[f];
    if (!f || hp > x->threshold || world_slayer_finishing(w, agent, i)) return;
    const WorldAgent* a = &w->agents[agent];
    if (x->auto_worn != WORLD_NONE16 && world_slayer_wears(a, x->auto_worn)) {
        world_slayer_finish(w, agent, i, world_slayer_finish_obj(f, x->auto_worn), -1);
        return;
    }
    if (!world_slayer_has(&a->slayer, x->unlock)) return;
    for (int pass = 0; pass < 2; pass++)
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
            int k = a->inv.obj[s] == OSRS_OBJ_NONE ? -1 : world_slayer_finish_obj(f, a->inv.obj[s]);
            if (k >= 0 && (WORLD_SLAYER_FINISH_OBJS[k].after == WORLD_NONE16) == pass) {
                world_slayer_finish(w, agent, i, k, s);
                return;
            }
        }
}

/** Use of a finishing obj on NPC i (OpenRune SlayerFinisherScript.use): at hp 1..threshold it finishes; earlier a wasted-early item (salt,
    ice cooler) is spent for nothing, any other does nothing. */
static inline void world_slayer_use_finisher(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (t->use_slot >= OSRS_INVENTORY_SIZE || a->inv.obj[t->use_slot] != t->use_obj || !a->inv.count[t->use_slot]) return;
    uint32_t i = t->handle;
    uint8_t f = WORLD_SLAYER_DEF_FINISH[w->combat.npc[i].def];
    int k = world_slayer_finish_obj(f, t->use_obj);
    uint16_t hp = w->combat.npc[i].hp;
    if (world_slayer_finishing(w, agent, i)) return;
    if (hp && hp <= WORLD_SLAYER_FINISHERS[f].threshold) world_slayer_finish(w, agent, i, k, t->use_slot);
    else if (WORLD_SLAYER_FINISHERS[f].wasted) osrs_obj_inv_del(&a->inv, t->use_obj, 1);
    else w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
}

/* ---- brimstone chest (wiki Brimstone chest, OpenRune BrimstoneChestScript; tables: slayer/brimstone_chest.tsv) ---- */

/** One opening's loot: the pre-roll 1 in WORLD_SLAYER_CHEST_PRE replaces the main roll, the main roll's fish row runs the fish roll (rows in
    order, each met by base Fishing and random(weight) < 1 + Fishing / 33, the last always; a lure row's success is shark lures half the time),
    the quantity uniform over min..max (lures in steps), to the inventory or the agent's tile. */
static inline void world_slayer_chest_loot(World* w, uint32_t agent) {
    uint32_t k = WORLD_RNG_SLAYER_CHEST;
    int pre = !w_random(w, agent, k++, WORLD_SLAYER_CHEST_PRE);
    uint32_t r = w_random(w, agent, k++, pre ? WORLD_SLAYER_CHEST_PRE_TOTAL : WORLD_SLAYER_CHEST_MAIN_TOTAL);
    const WorldSlayerLoot* x = pre ? WORLD_SLAYER_CHEST_PRE_ROWS : WORLD_SLAYER_CHEST_MAIN;
    for (; r >= x->weight; x++) r -= x->weight;
    uint32_t step = 1;
    if (x->obj == WORLD_NONE16) {
        int fishing = w->agents[agent].p.base[OSRS_SKILL_FISHING];
        x = WORLD_SLAYER_CHEST_FISH;
        while (x < WORLD_SLAYER_CHEST_FISH + WORLD_SLAYER_CHEST_FISH_COUNT - 1 &&
               !(fishing >= x->level && w_random(w, agent, k++, x->weight) < (uint32_t)(1 + fishing / 33)))
            x++;
        if (x->lure && w_random(w, agent, k++, 2)) x = &WORLD_SLAYER_CHEST_LURE, step = WORLD_SLAYER_CHEST_LURE.weight;
    }
    w_give(w, agent, x->obj, x->min + step * w_random(w, agent, k, (x->max - x->min) / step + 1));
}

/** Unlock (OpenRune openChest): after the arrive delay, without a brimstone key nothing ("The chest is locked."), else the key is spent and
    the chest opened with human_openchest. */
static inline void world_slayer_chest(World* w, uint32_t agent, const WorldTarget* t) {
    if (w_arrive_delay(w, agent, WORLD_SCRIPT_SLAYER_CHEST, t, 0)) return;
    if (!w_inv_del(w, agent, WORLD_SLAYER_KEY_OBJ, 1)) {
        w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
        return;
    }
    w_anim(w, agent, WORLD_SLAYER_CHEST_SEQ);
    world_slayer_chest_loot(w, agent);
}

/* ---- Slayer helmet (OpenRune Crafting.kt crafting_slayer_helm, wiki Slayer helmet) ---- */

/** Use of one helmet part on another: with Malevolent masquerade, current Crafting 55 and all six parts held they become a Slayer helmet
    (no xp). */
static inline int world_slayer_is_normal_mask(uint16_t o) { return o >= 8901 && o <= 8921 && ((o - 8901) & 1) == 0; }
static inline int world_slayer_is_imbued_mask(uint16_t o) { return o >= 11774 && o <= 11784; }

static inline void world_slayer_helm(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (!world_slayer_has(&a->slayer, WORLD_SLAYER_UNLOCK_HELM)) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    if (a->p.current[OSRS_SKILL_CRAFTING] < WORLD_SLAYER_HELM_LEVEL) {
        w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
        return;
    }
    uint16_t mask = OSRS_OBJ_NONE;
    if ((world_slayer_is_normal_mask(t->type) || world_slayer_is_imbued_mask(t->type)) && osrs_obj_inv_count(&a->inv, t->type)) mask = t->type;
    else if ((world_slayer_is_normal_mask(t->use_obj) || world_slayer_is_imbued_mask(t->use_obj)) && osrs_obj_inv_count(&a->inv, t->use_obj)) mask = t->use_obj;
    else {
        for (int s = 0; s < OSRS_INVENTORY_SIZE && mask == OSRS_OBJ_NONE; s++) {
            uint16_t o = a->inv.obj[s];
            if (world_slayer_is_normal_mask(o) || world_slayer_is_imbued_mask(o)) mask = o;
        }
    }
    if (mask == OSRS_OBJ_NONE) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    for (int k = 1; k < 6; k++)
        if (!osrs_obj_inv_count(&a->inv, WORLD_SLAYER_HELM_PARTS[k])) {
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
            return;
        }
    osrs_obj_inv_del(&a->inv, mask, 1);
    for (int k = 1; k < 6; k++) osrs_obj_inv_del(&a->inv, WORLD_SLAYER_HELM_PARTS[k], 1);
    osrs_obj_inv_add(&a->inv, world_slayer_is_imbued_mask(mask) ? 11865u : WORLD_SLAYER_HELM_OBJ, 1);
}

/** Disassemble: the helmet back into its six parts, refused without room for them. */
static inline void world_slayer_disassemble(World* w, uint32_t agent, uint8_t slot) {
    WorldAgent* a = &w->agents[agent];
    if (osrs_obj_inv_free_slots(&a->inv) < 5) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    a->inv.obj[slot] = OSRS_OBJ_NONE, a->inv.count[slot] = 0, a->inv.vars[slot] = 0, a->inv.rev = osrs_rev_next(a->inv.rev);
    for (int k = 0; k < 6; k++) osrs_obj_inv_add(&a->inv, WORLD_SLAYER_HELM_PARTS[k], 1);
}

/* ---- Rewards interface (OpenRune SlayerRewardsHandler, SlayerRewardUnlocks, SlayerRewardShop, SlayerRewardTasks, SlayerBlockSlots) ---- */

/** The first block slot the agent's quest points open that holds no task, -1 for none. */
static inline int world_slayer_block_slot(const WorldAgent* a) {
    uint32_t qp = osrs_quest_points(a->quest);
    for (int k = 0; k < WORLD_SLAYER_BLOCK_SLOTS; k++)
        if (qp >= WORLD_SLAYER_BLOCK_QP[k] && !a->slayer.blocked[k]) return k;
    return -1;
}

static inline int world_slayer_item_ok_bank(const World* w, uint32_t agent, const WorldAgent* a, const WorldSlayerItem* it) {
    for (int k = 0; k < WORLD_SLAYER_REQS; k++)
        if (it->req_level[k] && a->p.base[it->req_stat[k]] < it->req_level[k]) return 0;
    if (a->slayer.points < it->cost) return 0;
    if (it->unique && (osrs_obj_inv_count(&a->inv, it->obj) || (w && w->banks && wb_count(&w->banks[agent], it->obj)))) return 0;
    return 1;
}

static inline int world_slayer_item_ok(const WorldAgent* a, const WorldSlayerItem* it) {
    return world_slayer_item_ok_bank(NULL, 0, a, it);
}

/** Rewards entry e does something for the agent: an unlock it lacks and affords (cost 0 included: I Wildy More Slayer is free), an item it
    affords and meets the requirements of, cancel (30) or block (100, into a free slot its quest points open) of its current task, unblock of
    a slot holding a task. The IFACE mask and the button share it. */
static inline int world_slayer_entry_ok(const WorldAgent* a, int e) {
    const WorldSlayer* s = &a->slayer;
    if (e < WORLD_SLAYER_E_ITEM) return !world_slayer_has(s, (uint8_t)e) && s->points >= WORLD_SLAYER_UNLOCKS[e].cost;
    if (e < WORLD_SLAYER_E_CANCEL) return world_slayer_item_ok(a, &WORLD_SLAYER_ITEMS[e - WORLD_SLAYER_E_ITEM]);
    if (e == WORLD_SLAYER_E_CANCEL) return s->task && s->points >= WORLD_SLAYER_CANCEL_COST;
    if (e == WORLD_SLAYER_E_BLOCK) return s->task && s->points >= WORLD_SLAYER_BLOCK_COST && world_slayer_block_slot(a) >= 0;
    return s->blocked[e - WORLD_SLAYER_E_UNBLOCK] != 0;
}

/** Button on entry t->handle with amount t->tile (item sets): an unlock is bought, items are added a set at a time while the points
    and the inventory last, cancel ends the task, block files it into the first open slot and ends it, unblock frees the slot. */
static inline void world_slayer_button(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    WorldSlayer* s = &a->slayer;
    int e = (int)t->handle;
    if (e >= WORLD_SLAYER_ENTRIES || !world_slayer_entry_ok(a, e)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (e < WORLD_SLAYER_E_ITEM) {
        s->points -= WORLD_SLAYER_UNLOCKS[e].cost;
        s->unlocks |= 1ull << e;
    } else if (e < WORLD_SLAYER_E_CANCEL) {
        const WorldSlayerItem* it = &WORLD_SLAYER_ITEMS[e - WORLD_SLAYER_E_ITEM];
        for (uint32_t n = 0; n < t->tile && world_slayer_item_ok_bank(w, agent, a, it); n++) {
            if (!osrs_obj_inv_add(&a->inv, it->obj, it->qty)) {
                w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
                return;
            }
            s->points -= it->cost;
        }
    } else if (e == WORLD_SLAYER_E_CANCEL) {
        s->points -= WORLD_SLAYER_CANCEL_COST;
        s->task = s->master = s->area = 0;
        s->count = 0;
    } else if (e == WORLD_SLAYER_E_BLOCK) {
        s->points -= WORLD_SLAYER_BLOCK_COST;
        s->blocked[world_slayer_block_slot(a)] = s->task;
        s->task = s->master = s->area = 0;
        s->count = 0;
    } else {
        s->blocked[e - WORLD_SLAYER_E_UNBLOCK] = 0;
    }
}

static inline void world_slayer_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t) {
    switch (script) {
        case WORLD_SCRIPT_SLAYER_ASSIGN:
            if (!w_ap_far(w, agent, t, WORLD_SLAYER_MASTERS[world_slayer_master_of(t->type)].ap_range)) world_slayer_assign(w, agent, t);
            return;
        case WORLD_SCRIPT_SLAYER_REWARDS:
            if (!w_ap_far(w, agent, t, WORLD_SLAYER_MASTERS[world_slayer_master_of(t->type)].ap_range)) w_open_modal(w, agent, WORLD_MODAL_SLAYER);
            return;
        case WORLD_SCRIPT_SLAYER_BUTTON: world_slayer_button(w, agent, t); return;
        case WORLD_SCRIPT_SLAYER_FINISH:
            if (t->use_obj == 21754 && w_ap_far(w, agent, t, 7)) return;
            world_slayer_use_finisher(w, agent, t);
            return;
        case WORLD_SCRIPT_SLAYER_HELM: world_slayer_helm(w, agent, t); return;
        case WORLD_SCRIPT_SLAYER_DISASSEMBLE: world_slayer_disassemble(w, agent, (uint8_t)t->handle); return;
        case WORLD_SCRIPT_SLAYER_CHECK: return;
        case WORLD_SCRIPT_SLAYER_CHEST: world_slayer_chest(w, agent, t); return;
    }
    world_abort("slayer: unknown script");
}

/* An NPC attack under its task's gear rule: fixed damage (-1: none), the max hit it rolls up to (0: the def's), no accuracy roll,
   protection prayers ignored. */
typedef struct {
    int fixed, max_hit, guaranteed, pierce;
} WorldSlayerRule;

/** The gear rule of def's task on NPC i's attack on agent a (OpenRune SlayerGearAttackHook): a first-hit rule acts only on the first attack
    of an engagement (a new target or 20 ticks since its last attack), protected it hits 0 then; unprotected the drains (percent of the
    current level) land now and the rule's hit replaces the attack's. Protection: the rule's obj worn, or a worn obj of its groups. */
static inline WorldSlayerRule world_slayer_npc_rule(WorldAgent* a, uint32_t i, uint32_t def, uint32_t tick) {
    WorldSlayerRule r = {-1, 0, 0, 0};
    if (def == 464 && a->worn.obj[OSRS_WEARPOS_LEFT_HAND] != 7053) {
        r.guaranteed = 1;
        r.max_hit = 10;
        return r;
    }
    const WorldSlayerGear* g = &WORLD_SLAYER_GEAR[WORLD_SLAYER_DEF_GEAR[def]];
    if (!WORLD_SLAYER_DEF_GEAR[def]) return r;
    if ((g->flags & WORLD_SLAYER_FIRST) && a->c.aggr_npc == i && tick - a->c.pvn_last <= WORLD_SLAYER_ENGAGEMENT_TICKS) return r;
    int safe = g->obj != OSRS_OBJ_NONE && world_slayer_wears(a, g->obj);
    if (g->groups & WORLD_SLAYER_HELM) safe |= world_slayer_in(WORLD_SLAYER_HELM_OBJS, WORLD_SLAYER_HELM_OBJS_COUNT, a->worn.obj[OSRS_WEARPOS_HAT]);
    if (g->groups & WORLD_SLAYER_MIRROR)
        safe |= world_slayer_in(WORLD_SLAYER_MIRROR_OBJS, WORLD_SLAYER_MIRROR_OBJS_COUNT, a->worn.obj[OSRS_WEARPOS_LEFT_HAND]);
    if (safe) {
        if (g->flags & WORLD_SLAYER_FIRST) r.fixed = 0;
        return r;
    }
    for (int k = 0; k < WORLD_SLAYER_DRAINS; k++) {
        int16_t* cur = &a->p.current[WORLD_SLAYER_DRAIN_SKILLS[k]];
        *cur = (int16_t)(*cur - *cur * g->drain[k] / 100);
    }
    r.fixed = g->fixed ? g->fixed : g->hp_pct ? a->p.base[OSRS_SKILL_HITPOINTS] * g->hp_pct / 100 : -1;
    r.max_hit = g->max;
    r.guaranteed = (g->flags & WORLD_SLAYER_GUARANTEED) != 0;
    r.pierce = (g->flags & WORLD_SLAYER_PIERCE) != 0;
    return r;
}

#endif
