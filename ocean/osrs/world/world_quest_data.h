#ifndef OSRS_WORLD_QUEST_DATA_H
#define OSRS_WORLD_QUEST_DATA_H

#include <assert.h>
#include <stdint.h>

#include "ocean/osrs/world/gen/quests/osrs_quest_content_generated.h"

/* Per-agent quest var store: every quest progress varp, qp, the varps quest sources read, then server-only words; rev counts
   osrs_quest_var_set writes. memcpy to reset. */
typedef struct {
    uint32_t v[OSRS_QUEST_VARP_COUNT];
    uint32_t rev;
} OsrsQuestVars;

typedef enum { OSRS_QUEST_NOT_STARTED, OSRS_QUEST_IN_PROGRESS, OSRS_QUEST_DONE } OsrsQuestStatus;

typedef enum {
    OSRS_QUEST_START_OK,
    OSRS_QUEST_START_MISSING_STAT,
    OSRS_QUEST_START_MISSING_QUEST,
    OSRS_QUEST_START_MISSING_QP,
    OSRS_QUEST_START_MISSING_COMBAT,
} OsrsQuestStartCheck;

static inline uint32_t osrs_quest_var_get(const OsrsQuestVars* s, OsrsQuestVarRef r) {
    uint32_t w = s->v[r.varp];
    int width = r.hi - r.lo + 1;
    return width == 32 ? w : w >> r.lo & ((1u << width) - 1);
}

static inline void osrs_quest_var_set(OsrsQuestVars* s, OsrsQuestVarRef r, uint32_t value) {
    int width = r.hi - r.lo + 1;
    assert(width == 32 || value < 1u << width);
    uint32_t mask = width == 32 ? 0xFFFFFFFFu : ((1u << width) - 1) << r.lo;
    s->v[r.varp] = (s->v[r.varp] & ~mask) | (value << r.lo & mask);
    s->rev++;
}

/* [proc,quest_status_get]: endstate <= unstartedstate never starts. */
static inline OsrsQuestStatus osrs_quest_status(const OsrsQuestVars* s, int quest) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[quest];
    uint32_t p = osrs_quest_var_get(s, d->progress);
    if (d->endstate <= d->unstartedstate || p <= d->unstartedstate) return OSRS_QUEST_NOT_STARTED;
    return p >= d->endstate ? OSRS_QUEST_DONE : OSRS_QUEST_IN_PROGRESS;
}

static inline uint32_t osrs_quest_points(const OsrsQuestVars* s) { return s->v[OSRS_QUEST_VARP_QP]; }

static inline int osrs_quest_gate_open(const OsrsQuestVars* s, OsrsQuestGate g) { return osrs_quest_var_get(s, g.var) >= g.min; }

/* base and current are OsrsSkill-indexed levels. Skills are checked at start unless the quest says otherwise; boostable quests read current. */
static inline OsrsQuestStartCheck osrs_quest_can_start(int quest, const int16_t* base, const int16_t* current, int combat_level,
    const OsrsQuestVars* s) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[quest];
    for (int i = d->req_first; i < d->req_first + d->req_count; i++) {
        const OsrsQuestReq* r = &OSRS_QUEST_REQS[i];
        if (r->kind == OSRS_QUEST_REQ_QUEST && osrs_quest_status(s, r->value) != OSRS_QUEST_DONE) return OSRS_QUEST_START_MISSING_QUEST;
        if (r->kind == OSRS_QUEST_REQ_STAT && (d->flags & OSRS_QUEST_CHECK_SKILLS_ON_START) &&
            ((d->flags & OSRS_QUEST_BOOSTABLE) ? current : base)[r->stat] < r->value)
            return OSRS_QUEST_START_MISSING_STAT;
    }
    if (osrs_quest_points(s) < d->req_qp) return OSRS_QUEST_START_MISSING_QP;
    return combat_level < d->req_combat ? OSRS_QUEST_START_MISSING_COMBAT : OSRS_QUEST_START_OK;
}

/* Entry node for an op, or OSRS_QUEST_NODE_END when no quest handles it (the op keeps its default). tile is the packed tile of the loc
 * placement for loc kinds, OSRS_QUEST_ANY_TILE otherwise. An exact-tile entry wins over the any-tile entry of the same key. USE_ON_HELD
 * takes the two objs in either order. */
static inline uint16_t osrs_quest_trigger_entry(int kind, int type, int obj, int op, uint32_t tile) {
    if (kind == OSRS_QT_USE_ON_HELD && type < obj) {
        int t = type;
        type = obj, obj = t;
    }
    int lo = 0, hi = OSRS_QUEST_TRIGGER_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        const OsrsQuestTrigger* t = &OSRS_QUEST_TRIGGERS[mid];
        int less = t->kind != kind ? t->kind < kind : t->type != type ? t->type < type : t->obj != obj ? t->obj < obj : t->op < op;
        if (less) lo = mid + 1;
        else hi = mid;
    }
    for (int i = lo; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
        const OsrsQuestTrigger* t = &OSRS_QUEST_TRIGGERS[i];
        if (t->kind != kind || t->type != type || t->obj != obj || t->op != op) break;
        if (t->tile == tile || t->tile == OSRS_QUEST_ANY_TILE) return t->entry;
    }
    return OSRS_QUEST_NODE_END;
}

static inline int osrs_quest_objset_has(int set, int obj) { return (int)(OSRS_QUEST_OBJSETS[set][obj >> 6] >> (obj & 63) & 1); }

#endif
