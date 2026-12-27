/* Fresh post-tutorial accounts live for a fixed or geometric number of ticks.
   Sum event rewards in double precision before clipping the tick once. */
#ifndef OSRS_WORLD_LIFE_H
#define OSRS_WORLD_LIFE_H

#include <math.h>

#include "ocean/osrs/world/world_construction.h"
#include "ocean/osrs/world/world_econ.h"
#include "ocean/osrs/world/gen/world_env_tables_generated.h"

#define WORLD_LIFE_SALT 0x4C49464500000000ull

typedef struct {
    double life_mean_ticks, life_ticks, w_level, qp_levels, wealth_levels, wealth_w0, explore_levels;
    double quest_step_levels, breadth_levels, ge_levels, trade_levels, cooperation_levels;
    double death_penalty, death_streak_mult;
    uint32_t score_world_every, score_ticks, exclude_grave_wealth;
} WorldLifeConfig;

/** What an account keeps across lives: base xp, inventory, worn objs, quest vars, bank, GE claims, house, the tile it retired on (outside its house
    portal when it retired inside, as a logout there), account vars, partial thread, dodgy necklace and recoil uses, and first-loss progress. */
typedef struct {
    uint32_t xp_tenths[OSRS_SKILL_COUNT];
    OsrsObjInventory inv;
    OsrsObjWorn worn;
    OsrsQuestVars quest;
    WorldBank bank;
    WeGeClaims ge_claims;
    WcnHouse house;
    uint32_t tile, home_landed;
    uint8_t ess_teleporter, recoil_used, thread_used, dodgy_used, death_intro;
    WorldSlayer slayer;
} WorldAccount;

_Static_assert(OSRS_SKILL_COUNT <= 32, "levelled_skills needs one bit per skill");

typedef struct {
    uint32_t xp_tenths[OSRS_SKILL_COUNT];
    uint32_t qp, levelled_skills;
    uint64_t wealth;
} WorldLifeMarks;

#define WORLD_SEEN_CAP 512
#define WORLD_EXPLORE_CHUNKS 384 /* The spawn chunk counts but pays nothing. */
#define WORLD_DEATH_WINDOW 600
#define WORLD_DEATH_WORDS ((WORLD_DEATH_WINDOW + 63) / 64)

typedef struct {
    uint64_t retire_tick;
    uint32_t spawn_tick, last_chunk, obs_chunk, xp_rev_seen, quest_steps_seen;
    uint32_t deaths_seen, last_death_tick;
    uint8_t has_ge_fill, has_trade, has_gift;
    WorldLifeMarks marks;
    double ret, start_log_wealth;
    int start_total_level;
    uint32_t start_qp;
    uint32_t n_seen, seen_cap;
    uint32_t* seen;
    uint8_t seen_neighbors[4];
    uint32_t quest_advances;
    struct { uint16_t initial, high; } quests[OSRS_QUEST_CONTENT_COUNT]; /* In OSRS_QUEST_CONTENT_QUESTS order. */
    uint64_t death_ages[WORLD_DEATH_WORDS];
} WorldLife;

static inline void world_life_free_slots(WorldLife* life, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) free(life[i].seen);
    free(life);
}

/** Key of the 16x16 chunk holding a tile, never 0 (the empty seen entry). */
static inline uint32_t world_chunk_key(int x, int y, int plane) { return ((uint32_t)plane << 20 | (uint32_t)(x >> 4) << 10 | (uint32_t)(y >> 4)) + 1; }

static inline uint32_t world_chunk_hash(uint32_t key) {
    key ^= key >> 16;
    key *= 0x85EBCA6Bu;
    key ^= key >> 13;
    return key;
}

static inline uint32_t world_seen_slot(const uint32_t* seen, uint32_t cap, uint32_t key) {
    uint32_t i = world_chunk_hash(key) & (cap - 1);
    while (seen[i] && seen[i] != key) i = (i + 1) & (cap - 1);
    return i;
}

static inline int world_seen_has(const WorldLife* l, uint32_t key) {
    return l->n_seen && l->seen[world_seen_slot(l->seen, l->seen_cap, key)] == key;
}

/** The life owns its chunk table. Grow at 3/4 load; the reward budget never limits memory. */
static inline int world_seen_add(WorldLife* l, uint32_t key) {
    uint32_t i = l->seen_cap ? world_seen_slot(l->seen, l->seen_cap, key) : 0;
    if (l->seen_cap && l->seen[i]) return 0;
    if (l->n_seen == l->seen_cap * 3 / 4) {
        uint32_t cap = l->seen_cap ? 2 * l->seen_cap : WORLD_SEEN_CAP;
        uint32_t* seen = (uint32_t*)calloc(cap, sizeof(*seen));
        if (!seen) world_abort("world_seen_add: chunk table allocation failed");
        for (uint32_t j = 0; j < l->seen_cap; j++) {
            uint32_t old = l->seen[j];
            if (old) seen[world_seen_slot(seen, cap, old)] = old;
        }
        free(l->seen);
        l->seen = seen;
        l->seen_cap = cap;
        i = world_seen_slot(seen, cap, key);
    }
    l->seen[i] = key;
    l->n_seen++;
    l->obs_chunk = 0;
    return 1;
}

static inline int world_life_visit(WorldLife* l, const WorldAgent* a) {
    uint32_t key = world_chunk_key(a->p.x, a->p.y, a->plane);
    if (key == l->last_chunk) return 0;
    l->last_chunk = key;
    return world_seen_add(l, key);
}

/** North, east, south, west. Cache probes, not the contents of the caller's obs buffer. */
static inline void world_seen_neighbors(WorldLife* l, const WorldAgent* a, uint8_t out[4]) {
    uint32_t key = world_chunk_key(a->p.x, a->p.y, a->plane);
    if (key != l->obs_chunk) {
        static const int8_t D[4][2] = {{0, 16}, {16, 0}, {0, -16}, {-16, 0}};
        for (int k = 0; k < 4; k++) {
            int x = a->p.x + D[k][0], y = a->p.y + D[k][1];
            l->seen_neighbors[k] = (uint32_t)x < 16384 && (uint32_t)y < 16384 && world_seen_has(l, world_chunk_key(x, y, a->plane)) ? 255 : 0;
        }
        l->obs_chunk = key;
    }
    memcpy(out, l->seen_neighbors, sizeof(l->seen_neighbors));
}

/** Return prior deaths with age < 600 ticks, then record this death. An agent can die at most once per tick. */
static inline uint32_t world_life_record_death(WorldLife* l, uint32_t tick) {
    uint32_t elapsed = tick - l->last_death_tick;
    l->last_death_tick = tick;
    uint64_t* ages = l->death_ages;
    uint32_t prior = 0;
    /* Equal ticks mean an empty history or a full clock cycle, never two deaths in one tick. */
    if (!elapsed || elapsed >= WORLD_DEATH_WINDOW) {
        memset(ages, 0, sizeof(l->death_ages));
    } else {
        /* Bit n is a death n ticks ago. Shift oldest first so the source words survive. */
        int words = elapsed / 64, shift = elapsed % 64;
        for (int i = WORLD_DEATH_WORDS - 1; i >= 0; i--) {
            uint64_t bits = i >= words ? ages[i - words] << shift : 0;
            if (shift && i > words) bits |= ages[i - words - 1] >> (64 - shift);
            if (i == WORLD_DEATH_WORDS - 1) bits &= UINT64_MAX >> (64 * WORLD_DEATH_WORDS - WORLD_DEATH_WINDOW);
            ages[i] = bits;
            prior += __builtin_popcountll(bits);
        }
    }
    ages[0] |= 1;
    return prior;
}

/** Level 1..99 plus the fraction of the way to the next, 99 flat past it. */
static inline double world_life_fine_level(uint32_t xp_tenths) {
    int level = osrs_level_for_xp_tenths(xp_tenths);
    if (level == OSRS_MAX_SKILL_LEVEL) return OSRS_MAX_SKILL_LEVEL;
    uint32_t lo = OSRS_XP_TENTHS_FOR_LEVEL[level], hi = OSRS_XP_TENTHS_FOR_LEVEL[level + 1];
    return level + (double)(xp_tenths - lo) / (double)(hi - lo);
}

static inline double world_life_wealth_term(uint64_t wealth, double w0) {
    if (wealth > w0) return log2((double)wealth + w0) - log2(w0);
    return log1p((double)wealth / w0) / log(2.0);
}

/** Fractional level, quest point and log-wealth deltas since the last reward. Only the first
    upward level crossing in each skill also earns breadth, even for a multi-level XP drop. */
static inline double world_life_reward_checked(const WorldLifeConfig* c, WorldLifeMarks* m, const uint32_t xp_tenths[OSRS_SKILL_COUNT], int xp_changed,
                                               uint32_t qp, uint64_t wealth) {
    double levels = 0.0;
    if (xp_changed)
        for (int s = 0; s < OSRS_SKILL_COUNT; s++) {
            if (xp_tenths[s] == m->xp_tenths[s]) continue;
            double before = world_life_fine_level(m->xp_tenths[s]), after = world_life_fine_level(xp_tenths[s]);
            levels += after - before;
            if ((int)after > (int)before && !(m->levelled_skills & (1u << s))) {
                m->levelled_skills |= 1u << s;
                levels += c->breadth_levels;
            }
            m->xp_tenths[s] = xp_tenths[s];
        }
    if (qp != m->qp) {
        levels += c->qp_levels * ((double)qp - m->qp);
        m->qp = qp;
    }
    if (wealth != m->wealth) {
        if (c->wealth_levels != 0.0) {
            /* Difference in integer GP first: subtracting two rounded logs can erase a small transfer. */
            if (wealth > m->wealth) levels += c->wealth_levels * world_life_wealth_term(wealth - m->wealth, c->wealth_w0 + m->wealth);
            else levels -= c->wealth_levels * world_life_wealth_term(m->wealth - wealth, c->wealth_w0 + wealth);
        }
        m->wealth = wealth;
    }
    return c->w_level * levels;
}

static inline double world_life_reward(const WorldLifeConfig* c, WorldLifeMarks* m, const uint32_t xp_tenths[OSRS_SKILL_COUNT], uint32_t qp,
                                       uint64_t wealth) {
    return world_life_reward_checked(c, m, xp_tenths, memcmp(xp_tenths, m->xp_tenths, sizeof(m->xp_tenths)) != 0, qp, wealth);
}

/* Only playable quests: a parent like Recipe for Disaster shares its subquests' word
   but is not another milestone stream. Later subquests cannot advance a finished one. */
static inline uint16_t world_life_quest_stage(const OsrsQuestVars* qv, const OsrsQuestDef* d) {
    uint32_t v = osrs_quest_var_get(qv, d->progress);
    return v >= d->endstate ? d->endstate : (uint16_t)v;
}

static inline void world_life_quest_init(WorldLife* l, const OsrsQuestVars* qv) {
    l->quest_advances = 0;
    for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++) {
        int q = OSRS_QUEST_CONTENT_QUESTS[i];
        l->quests[i].initial = l->quests[i].high = world_life_quest_stage(qv, &OSRS_QUEST_DEFS[q]);
    }
}

static inline double world_life_quest_milestones(const WorldLifeConfig* c, WorldLife* l, const OsrsQuestVars* qv) {
    int milestones = 0;
    for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++) {
        int q = OSRS_QUEST_CONTENT_QUESTS[i];
        const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
        uint16_t v = world_life_quest_stage(qv, d), prev = l->quests[i].high;
        if (v <= prev || v <= d->unstartedstate) continue;
        l->quests[i].high = v;
        l->quest_advances++;
        /* One observed advance, not the numerical gap between stage IDs. QP pays completion. */
        milestones += prev > d->unstartedstate && v < d->endstate;
    }
    return c->w_level * c->quest_step_levels * milestones;
}

/** Both participants count a net transfer: one-way is a gift, two-way an exchange.
    Empty and unchanged offers count toward neither. GE units accrue at fill, not collection. */
static inline double world_life_social_reward(const WorldLifeConfig* c, WorldLife* l, const WorldTally* y) {
    double levels = 0.0;
    if (!l->has_ge_fill && (y->ge_units_bought || y->ge_units_sold)) {
        l->has_ge_fill = 1;
        levels += c->ge_levels;
    }
    if (!l->has_trade && y->trades > y->trade_gifts) {
        l->has_trade = 1;
        levels += c->trade_levels;
    }
    if (!l->has_gift && y->trade_gifts) {
        l->has_gift = 1;
        levels += c->cooperation_levels;
    }
    return c->w_level * levels;
}

static inline float world_life_clip(double raw) {
    if (!isfinite(raw)) world_abort("nonfinite world reward");
    return raw > 1.0 ? 1.0f : raw < -1.0 ? -1.0f : (float)raw;
}

/** Geometric life: P(retire on any later tick) = 1 / mean, at least one tick. */
static inline uint64_t world_life_retire_tick(uint64_t seed, uint32_t agent, uint32_t spawn_tick, double mean) {
    if (mean == 1.0) return (uint64_t)spawn_tick + 1;
    double u = (double)((world_rng(seed ^ WORLD_LIFE_SALT, spawn_tick, agent, 0) >> 11) + 1) * 0x1.0p-53;
    double extra = floor(log(u) / log1p(-1.0 / mean));
    /* Long geometric tails can exceed the world's 32-bit clock. Never wrap them into short lives. */
    if (!(extra >= 0.0 && extra < 0x1.0p64 && (uint64_t)extra < UINT64_MAX - spawn_tick)) world_abort("life retirement tick overflows");
    return (uint64_t)extra + spawn_tick + 1;
}

static inline WorldAccount world_account_fresh(void) {
    WorldAccount acct;
    memset(&acct, 0, sizeof(acct));
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) acct.xp_tenths[s] = OSRS_XP_TENTHS_FOR_LEVEL[s == OSRS_SKILL_HITPOINTS ? 10 : 1];
    osrs_obj_inv_clear(&acct.inv);
    for (int i = 0; i < WORLD_ENV_TEMPLATE_OBJS; i++)
        if (!osrs_obj_inv_add(&acct.inv, WORLD_ENV_TEMPLATE_OBJ[i], WORLD_ENV_TEMPLATE_QTY[i])) world_abort("template does not fit");
    osrs_obj_worn_clear(&acct.worn);
    wb_clear(&acct.bank);
    for (int i = 0; i < WORLD_ENV_TEMPLATE_BANK_OBJS; i++)
        if (wb_put(&acct.bank, WORLD_ENV_TEMPLATE_BANK_OBJ[i], WORLD_ENV_TEMPLATE_BANK_QTY[i]) != WB_OK) world_abort("template bank does not fit");
    const OsrsQuestDef* ropes = &OSRS_QUEST_DEFS[OSRS_QUEST_LEARNINGTHEROPES];
    osrs_quest_var_set(&acct.quest, ropes->progress, ropes->endstate);
    acct.quest.v[OSRS_QUEST_VARP_QP] = ropes->qp;
    for (int i = 0; i < OSRS_QUEST_INIT_COUNT; i++) osrs_quest_var_set(&acct.quest, OSRS_QUEST_VAR_REFS[OSRS_QUEST_INITS[i].ref], OSRS_QUEST_INITS[i].value);
    acct.tile = osrs_world_pack_tile(WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y, WORLD_ENV_SPAWN_PLANE);
    acct.home_landed = WORLD_NONE32;
    acct.death_intro = WORLD_DEATH_INTRO_PENDING;
    return acct;
}

/* Wearpos of each GEAR_SLOT_* (the worn obs layout). */
static const uint8_t WORLD_GEAR_WEARPOS[NUM_GEAR_SLOTS] = {
    OSRS_WEARPOS_HAT,       OSRS_WEARPOS_BACK, OSRS_WEARPOS_FRONT, OSRS_WEARPOS_QUIVER, OSRS_WEARPOS_RIGHT_HAND, OSRS_WEARPOS_LEFT_HAND,
    OSRS_WEARPOS_TORSO,     OSRS_WEARPOS_LEGS, OSRS_WEARPOS_HANDS, OSRS_WEARPOS_FEET,   OSRS_WEARPOS_RING,
};

/** Worn obj of GEAR_SLOT_* slot. */
static inline uint16_t world_agent_worn_obj(const WorldAgent* a, int slot) { return a->worn.obj[WORLD_GEAR_WEARPOS[slot]]; }

/** The account an agent holds now with its bank. Runs pre-snapshot boss/raid/minigame logout cleanup first. */
static inline WorldAccount world_account_snapshot(World* w, uint32_t agent, const WorldBank* bank) {
    world_content_agent_logout(w, agent);
    const WorldAgent* a = &w->agents[agent];
    WorldAccount acct;
    memset(&acct, 0, sizeof(acct));
    memcpy(acct.xp_tenths, a->p.xp_tenths, sizeof(acct.xp_tenths));
    acct.inv = a->inv;
    acct.worn = a->worn;
    acct.quest = *a->quest;
    acct.bank = *bank;
    if (w->con) acct.house = w->con->houses[agent];
    acct.home_landed = a->home_landed, acct.ess_teleporter = a->cold->ess_teleporter, acct.slayer = a->slayer, acct.recoil_used = a->c.recoil_used;
    acct.thread_used = a->cold->thread_used;
    acct.dodgy_used = a->cold->dodgy_used;
    acct.death_intro = a->cold->death_intro;
    if (a->c.life == WORLD_LIFE_DYING) {
        uint32_t kept_inv[OSRS_INVENTORY_SIZE], kept_worn[OSRS_WORN_SLOTS];
        world_death_kept(a, world_death_keep_count(w, agent), world_death_mode(a, world_pvp_killer(w, agent)), kept_inv, kept_worn);
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
            acct.inv.count[i] = kept_inv[i];
            if (!kept_inv[i]) acct.inv.obj[i] = OSRS_OBJ_NONE, acct.inv.vars[i] = 0;
        }
        for (int i = 0; i < OSRS_WORN_SLOTS; i++) {
            acct.worn.count[i] = kept_worn[i];
            if (!kept_worn[i]) acct.worn.obj[i] = OSRS_OBJ_NONE, acct.worn.vars[i] = 0;
        }
        acct.tile = osrs_world_pack_tile(WORLD_RESPAWN_X, WORLD_RESPAWN_Y, 0);
    } else {
        acct.tile = wcn_house_of(w->s, (uint32_t)a->p.x, (uint32_t)a->p.y) >= 0 ? osrs_world_pack_tile(WCN_EXIT_X, WCN_EXIT_Y, 0)
                                                                              : osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    }
    return acct;
}

/** Remove the previous life and references to its slot before another account logs in. */
static inline void world_account_vacate(World* w, uint32_t agent) {
    world_content_agent_logout(w, agent);
    /* Encounter exits preserve learning progress. A new account starts at zero. */
    if (w->combat.zulrah) w->combat.zulrah[agent].kc = 0;
    if (w->gauntlet_colo) w->gauntlet_colo->inst[agent].colo_waves = 0;
    if (w->dt2_nm)
        for (int b = DT2_BOSS_VARDORVIS; b <= DT2_BOSS_WHISPERER; b++) w->dt2_nm->dt2_kc[b][agent] = 0;
    for (uint32_t k = 0; k < w->owned_cap; k++)
        if (w->owned_by[k] == agent) world_npc_owned_leave(w, w->s->npc_spawn_count + k);
    world_death_clear_combat(w, agent);
    world_hero_scrub_agent(w, agent);
    world_retrieval_clear(w, agent);
    /* A vacated slot can have fee credit even if no items ever reached the Office. */
    memset(&w->combat.graves[agent], 0, sizeof(WorldGrave));
    memset(&w->combat.offices[agent], 0, sizeof(WorldOffice));
    w->tally[agent].recovered_slots = 0;
    for (uint16_t i = 0; i < w->obj_used; i++) {
        WorldObj* o = &w->objs[i];
        if (o->drop_by) o->drop_by[agent] = 0;
        if (o->obj == OSRS_OBJ_NONE || o->owner != agent) continue;
        if (w->tick < o->public_tick) world_obj_remove(w, i);
        else o->owner = WORLD_NO_OWNER;
    }
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (k == agent) continue;
        WorldAgent* oa = &w->agents[k];
        WorldCombatAgent* o = &oa->c;
        if (oa->ix.kind == WORLD_TARGET_PLAYER && oa->ix.handle == agent) oa->ix.kind = WORLD_TARGET_NONE, oa->route_n = oa->route_i = 0;
        if (o->retal_tick && o->retal_kind == WORLD_HIT_PLAYER && o->retal_source == agent) o->retal_tick = 0, o->retal_source = WORLD_NO_AGENT;
        if (o->pvp_with == agent) o->pvp_with = WORLD_NO_AGENT;
        if (o->pvp_hitter == agent) o->pvp_hitter = WORLD_NO_AGENT;
        if (o->q->teleblocker == 1 + agent) o->teleblock_end = o->q->teleblocker = 0;
        if (o->q->freezer == 1 + agent) world_freeze_release(w, oa);
        world_aset_del(&o->q->pvp_from, agent);
    }
    /* Unwatched NPCs retain combat state while asleep. Clear their slot references too,
       but never interrupt a death animation and cancel the surviving hero's loot. */
    for (uint32_t base = 0; base < w->npc_count; base += 64) {
        for (uint64_t bits = w->npc_combat_active[base >> 6]; bits; bits &= bits - 1) {
            uint32_t i = base + (uint32_t)__builtin_ctzll(bits);
            WorldNpcCombat* nc = &w->combat.npc[i];
            if (nc->target == agent) {
                if (w->npcs[i].mode == WORLD_NPC_COMBAT) world_npc_disengage(w, i, WORLD_NPC_WANDER);
                else nc->target = WORLD_NO_AGENT;
            }
            if (nc->aggr_agent == agent) nc->aggr_agent = WORLD_NO_AGENT, nc->retal_tick = 0;
        }
    }
}

/** Enter an empty slot at the account's tile with base levels, bank and no outstanding actions or grave. */
static inline void world_account_enter(World* w, uint32_t agent, const WorldAccount* acct, WorldBank* bank) {
    WorldAgent* a = &w->agents[agent];
    world_agent_place(w, agent, osrs_world_tile_x(acct->tile), osrs_world_tile_y(acct->tile), osrs_world_tile_plane(acct->tile));
    int x = a->p.x, y = a->p.y;
    uint16_t last_x = a->last_step_x, last_y = a->last_step_y;
    uint8_t plane = a->plane, watch_plane = a->watch_plane;
    uint16_t watch_box[4];
    memcpy(watch_box, a->watch_box, sizeof(watch_box));
    uint32_t inv_rev = a->inv.rev, worn_rev = a->worn.rev;
    uint16_t xp_rev = a->p.xp_rev;
    world_agent_init(a);
    a->c.aggr_npc = WORLD_NONE32;
    w->combat.hit_max_mask[agent] = 0;
    a->p.x = x, a->p.y = y, a->plane = plane, a->placed = 1, a->watch_plane = watch_plane;
    a->follow_x = a->last_step_x = last_x, a->follow_y = a->last_step_y = last_y;
    memcpy(a->watch_box, watch_box, sizeof(watch_box));
    world_agent_hunt_sync(w, agent);
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) {
        int level = osrs_level_for_xp_tenths(acct->xp_tenths[s]);
        a->p.base[s] = a->p.current[s] = (int16_t)level;
        a->p.xp_tenths[s] = acct->xp_tenths[s];
    }
    a->inv = acct->inv;
    a->worn = acct->worn;
    a->inv.rev = osrs_rev_next(inv_rev);
    a->worn.rev = osrs_rev_next(worn_rev);
    a->p.xp_rev = osrs_rev16_next(xp_rev);
    if (acct->quest.rev || a->quest->rev) *a->quest = acct->quest;
    a->home_landed = acct->home_landed, a->cold->ess_teleporter = acct->ess_teleporter, a->slayer = acct->slayer, a->c.recoil_used = acct->recoil_used;
    a->cold->thread_used = acct->thread_used;
    a->cold->dodgy_used = acct->dodgy_used;
    a->cold->death_intro = acct->death_intro;
    if (acct->bank.used || acct->bank.value || acct->bank.view_tab || acct->bank.withdraw_note || acct->bank.always_placeholder ||
        bank->used || bank->value || bank->view_tab || bank->withdraw_note || bank->always_placeholder)
        *bank = acct->bank;
    world_econ_restore_claims(w->econ, agent, &acct->ge_claims);
    a->c.input_tick = w->tick;
    a->move_speed = WORLD_MOVE_RUN;
    if (w->skill_login) w->skill_login(w, agent);
    if (world_death_intro_in_progress(acct->death_intro)) w_open_modal(w, agent, WORLD_MODAL_OFFICE);
}

static inline void world_account_login(World* w, uint32_t agent, const WorldAccount* acct, WorldBank* bank) {
    world_account_vacate(w, agent);
    world_account_enter(w, agent, acct, bank);
}

static inline int world_account_total_level(const WorldAccount* a) {
    int total = 0;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) total += osrs_level_for_xp_tenths(a->xp_tenths[s]);
    return total;
}

#endif
