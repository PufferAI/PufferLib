#ifndef OSRS_WORLD_DROPS_H
#define OSRS_WORLD_DROPS_H

#include <stdint.h>

#include "ocean/osrs/world/gen/npc_data.h"
#include "ocean/osrs/world/world_state.h"

#define WORLD_DROP_DEPTH 4

/** Where the kill happened and who made it, for OsrsDropCond. legends: the killer completed Legends' Quest; tbwt: the killer started
    Tai Bwo Wannai Trio (wiki Monkey (monster) drops: "Monkey corpses are dropped during and after Tai Bwo Wannai Trio", bones before it;
    lostcity monkey.rs2 drops the corpse only while the quest runs). */
typedef struct {
    uint8_t wilderness, catacombs, chaos_talisman_area, legends, tbwt, row;
} WorldDropWhere;

typedef struct {
    uint16_t obj;
    uint32_t count;
} WorldDrop;

/* Counter-based draws: draw k of one kill is world_rng(seed, tick, entity, purpose + k). */
typedef struct {
    uint64_t seed;
    uint32_t tick, entity, purpose, k;
} WorldDropRng;

static inline uint64_t world_drop_below(WorldDropRng* r, uint64_t bound) {
    uint64_t x = world_rng(r->seed, r->tick, r->entity, r->purpose + r->k++);
    return (uint64_t)(((unsigned __int128)x * bound) >> 64);
}

/** Catacombs of Kourend: OpenRune area catacombs_of_kourend (x 1585..1750, y 9975..10949, every level). */
static inline int world_in_catacombs(uint32_t x, uint32_t y) { return x >= 1585 && x <= 1750 && y >= 9975 && y <= 10949; }

/** Chaos talisman region of the Gem drop table map: (1920, 9474)..(3903, 11263). */
static inline int world_in_chaos_talisman_area(uint32_t x, uint32_t y) { return x >= 1920 && x <= 3903 && y >= 9474 && y <= 11263; }

static inline int world_drop_cond(uint8_t cond, WorldDropWhere where) {
    switch (cond) {
        case OSRS_DROP_COND_NONE: return 1;
        case OSRS_DROP_COND_WILDERNESS: return where.wilderness;
        case OSRS_DROP_COND_NOT_WILDERNESS: return !where.wilderness;
        case OSRS_DROP_COND_CATACOMBS: return where.catacombs;
        case OSRS_DROP_COND_CHAOS_TALISMAN_AREA: return where.chaos_talisman_area;
        case OSRS_DROP_COND_LEGENDS_QUEST: return where.legends;
        case OSRS_DROP_COND_TBWT: return where.tbwt;
    }
    world_abort("drop row with an unknown condition");
    return 0;
}

static inline int world_drop_table(uint32_t table, WorldDropWhere where, WorldDropRng* r, WorldDrop* out, int n, int cap, int depth);

static inline int world_drop_row(const OsrsDropRow* row, WorldDropWhere where, WorldDropRng* r, WorldDrop* out, int n, int cap, int depth) {
    int ok = world_drop_cond(row->cond, where);
    uint8_t kind = ok ? row->kind : row->alt_kind;
    uint16_t ref = ok ? row->ref : row->alt_ref;
    if (kind == OSRS_DROP_TABLE) return world_drop_table(ref, where, r, out, n, cap, depth + 1);
    if (kind == OSRS_DROP_NOTHING) return n;
    uint32_t count = ok ? row->qty_min + (uint32_t)world_drop_below(r, (uint64_t)row->qty_max - row->qty_min + 1) : 1;
    if (n == cap) world_abort("drop roll produced more items than the output holds");
    out[n++] = (WorldDrop){ref, count};
    return n;
}

static inline int world_drop_chance(const OsrsDropRow* row, WorldDropRng* r) { return world_drop_below(r, row->den) < row->num; }

/** Always rows; pre-roll rows until the first success, which skips main; main_rolls weighted draws over main_total; each
    tertiary row on its own chance. A failed row condition yields the row's alternative. Returns the new count in out. */
static inline int world_drop_table(uint32_t table, WorldDropWhere where, WorldDropRng* r, WorldDrop* out, int n, int cap, int depth) {
    if (depth > WORLD_DROP_DEPTH) world_abort("drop sub-tables nest deeper than 4");
    const OsrsDropTable* t = &OSRS_DROP_TABLES[table];
    for (uint32_t i = 0; i < t->always_n; i++) n = world_drop_row(&OSRS_DROP_ROWS[t->always_first + i], where, r, out, n, cap, depth);
    int skip_main = 0;
    for (uint32_t i = 0; i < t->preroll_n && !skip_main; i++) {
        const OsrsDropRow* row = &OSRS_DROP_ROWS[t->preroll_first + i];
        if (!world_drop_chance(row, r)) continue;
        n = world_drop_row(row, where, r, out, n, cap, depth);
        skip_main = 1;
    }
    int skip_nothing = where.row && (table == OSRS_DROP_TABLE_GEM_DROP_TABLE || table == OSRS_DROP_TABLE_MEGA_RARE_DROP_TABLE);
    uint64_t total = t->main_total;
    if (skip_nothing) {
        for (uint32_t i = 0; i < t->main_n; i++) {
            const OsrsDropRow* row = &OSRS_DROP_ROWS[t->main_first + i];
            if (row->kind == OSRS_DROP_NOTHING) total -= row->num;
        }
    }
    for (uint32_t roll = 0; roll < t->main_rolls && !skip_main && t->main_n && total; roll++) {
        uint64_t x = world_drop_below(r, total);
        for (uint32_t i = 0; i < t->main_n; i++) {
            const OsrsDropRow* row = &OSRS_DROP_ROWS[t->main_first + i];
            if (skip_nothing && row->kind == OSRS_DROP_NOTHING) continue;
            if (x >= row->num) {
                x -= row->num;
                continue;
            }
            n = world_drop_row(row, where, r, out, n, cap, depth);
            break;
        }
    }
    for (uint32_t i = 0; i < t->tert_n; i++) {
        const OsrsDropRow* row = &OSRS_DROP_ROWS[t->tert_first + i];
        if (world_drop_chance(row, r)) n = world_drop_row(row, where, r, out, n, cap, depth);
    }
    return n;
}

#endif
