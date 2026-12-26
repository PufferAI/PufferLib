/* Open-world OSRS env: one Env is one world of agents_per_world fixed slots over the shared world.bin. Fresh lives and reward
   follow world_life.h, obs/mask/decode world_obs.h, content is quests, skills and the economy (world_econ.h owns banks, shops,
   trade, the world's GE side and wealth), the GE book is one per trainer buffer cleared by the last world of a tick. */
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef unsigned char obs_t;
#define MY_VEC_INIT
#define MY_VEC_CLOSE
#include "pufferenv.h"

#define Log OsrsSharedLog
#include "../osrs/world/world_obs.h"
#include "../osrs/world/world_content.h"
#undef Log

#define OBS_SIZE WOBS_SIZE
#define NUM_ATNS WHEAD_N
#define ACT_SIZES WORLD_ACT_SIZES

/* Telemetry action classes: the chosen class of each head, PRIMARY split by target kind, INV split into drops and other iops, IDLE a tick
   with every head at noop. Selection: SELECT an INV Use class that selects or deselects, USE an item used on a target (INV Use or a
   PRIMARY class under an item selection, instead of its INV or entity class), SPELL a SPELL head class, CAST a spell cast submitted
   (a teleport, a spell on an inventory slot or on an NPC). */
typedef enum {
    WTEL_WALK, WTEL_FAR, WTEL_NPC, WTEL_PLAYER, WTEL_LOC, WTEL_OBJ, WTEL_GRAVE, WTEL_INV, WTEL_DROP, WTEL_EQUIP, WTEL_EAT, WTEL_DRINK,
    WTEL_SIDE, WTEL_IFACE, WTEL_COUNT, WTEL_SPELL, WTEL_SELECT, WTEL_USE, WTEL_CAST, WTEL_IDLE, WTEL_N
} WtelAct;

static const char* const WTEL_ACT_NAME[WTEL_N] = {"walk", "far", "npc", "player", "loc", "obj", "grave", "inv", "drop", "equip", "eat", "drink",
                                                  "side", "iface", "count", "spell", "select", "use", "cast", "idle"};

/* Skills with content: every skill through Construction (Sailing is absent). */
#define WTEL_SKILLS (OSRS_SKILL_CONSTRUCTION + 1)

static const char* const WTEL_SKILL_NAME[WTEL_SKILLS] = {"attack", "defence", "strength", "hitpoints", "ranged", "prayer", "magic", "cooking",
                                                         "woodcutting", "fletching", "fishing", "firemaking", "crafting", "smithing", "mining",
                                                         "herblore", "agility", "thieving", "slayer", "farming", "runecraft", "hunter", "construction"};

/* Boyer-Moore majority vote over a stream of keys: key is the majority when one exists, votes its lead. */
typedef struct {
    uint32_t key, votes;
} WtelVote;

static inline void wtel_vote(WtelVote* v, uint32_t key) {
    uint32_t empty = v->votes == 0;
    v->key = empty ? key : v->key;
    v->votes += v->key == key ? 1u : (uint32_t)-1;
}

/* Target votes cover decoded clicks only. The operation includes WORLD_OP_SPELL (8). */
static inline void wtel_target(WtelVote* v, uint32_t id, uint8_t op) { wtel_vote(v, id << 4 | op); }
static inline uint32_t wtel_id(WtelVote v) { return v.key >> 4; }
static inline uint32_t wtel_op(WtelVote v) { return v.key & 15; }

/* Telemetry of one life: action class counts, target candidates and starting wealth.
   EQUIP records the object wielded or 0x10000 | (class - WACT_SLOT) for worn ops. */
typedef struct {
    uint32_t act[WTEL_N], truly_idle, clipped_ticks;
    WtelVote loc, npc, inv, side, equip, use, spell;
    uint64_t start_wealth;
    double abs_raw_reward;
} WorldTel;

/* A training life can retire in the same rollout as a score life. Track score events separately. */
#define WTEL_EVAL_COUNTERS(X) \
    WORLD_LIFE_COUNTERS(X) \
    X(uint32_t, deaths) X(uint32_t, kills) X(uint32_t, drops) X(uint32_t, takes) X(uint64_t, dropped_gp) \
    X(uint32_t, quest_steps) X(uint32_t, quests_done) X(uint32_t, trades) X(uint32_t, bank_moves) \
    X(uint32_t, shop_buys) X(uint32_t, shop_sells) X(uint64_t, coins_shop) X(uint32_t, ge_offers) X(uint64_t, coins_ge)

/* Tally fields in native metric order. Modal opens live in an indexed array. */
#define WTEL_EVENTS(X) \
    X(drops, drops) X(takes, takes) X(deaths, deaths) X(kills, kills) X(pks, pks) \
    X(bank_opens, opens[WORLD_MODAL_BANK]) X(shop_opens, opens[WORLD_MODAL_SHOP]) X(ge_opens, opens[WORLD_MODAL_GE]) \
    X(trade_opens, opens[WORLD_MODAL_TRADE]) X(dialog_opens, opens[WORLD_MODAL_DIALOG]) X(make_opens, opens[WORLD_MODAL_MAKE]) \
    X(bank_moves, bank_moves) X(shop_buys, shop_buys) X(shop_sells, shop_sells) X(ge_offers, ge_offers) \
    X(ge_collects, ge_collects) X(trades, trades) X(uses, uses) X(casts, casts) X(coins_shop, coins_shop) X(coins_ge, coins_ge) \
    X(dialog_pages, dialog_pages) X(quest_steps, quest_steps) X(quests_done, quests_done) X(dropped_gp, dropped_gp) \
    X(walked, walked) X(teleports, teleports)

/* Per-life means over retired lives. Score uses fixed-length score lives only, or
   online level gains when no score worlds were requested. dom: share
   of lives whose largest xp gain is that skill, dom_none: no xp. Event counts from World.tally. top_region_share: share of the life's
   ticks in its most visited region. */
struct Log {
    float quest_starts, quest_advances, quest_stall_missing, quest_stall_interact, quest_stall_space, quest_stall_unknown;
    float perf, score, scored, online, episode_return, episode_length, abs_raw_reward, clipped_ticks;
    float d_total_level, d_qp, d_log_wealth, start_total_level, fresh, chunks;
    float skills, xp_lives, dom_xp_share;
    float xp[WTEL_SKILLS], dom[WTEL_SKILLS], dom_none, act[WTEL_N], truly_idle, idle_share;
#define WTEL_EVENT_FIELD(name, source) float name;
    WTEL_EVENTS(WTEL_EVENT_FIELD)
#undef WTEL_EVENT_FIELD
    float regions, top_region_share, wealth_start, wealth_end, reclaims, stale_buttons;
#define WTEL_FIELD(type, name) float name;
    WORLD_LIFE_COUNTERS(WTEL_FIELD)
    struct {
        WTEL_EVAL_COUNTERS(WTEL_FIELD)
        float xp[WTEL_SKILLS];
    } eval;
#undef WTEL_FIELD
    float n;
};

/* puf_step phases on the world's own thread, timed under WORLD_PROFILE. */
enum { WENV_PROF_DECODE, WENV_PROF_STEP, WENV_PROF_SKILL, WENV_PROF_LIFE, WENV_PROF_INDEX, WENV_PROF_OBS, WENV_PROF_COUNT };
#ifdef WORLD_PROFILE
#define WENV_PROF_MARK(env, ph, t0) do { uint64_t t1_ = world_now_ns(); (env)->prof_ns[ph] += t1_ - (t0); (t0) = t1_; } while (0)
#else
#define WENV_PROF_MARK(env, ph, t0) (void)(t0)
#endif

/* The vec is cut into chunks of agents_per_world agents. Chunk k with score_world_every && (k + 1) % score_world_every == 0 becomes
   agents_per_world / score_agents score worlds of score_agents fresh lives of exactly score_ticks, so the score's world population
   is independent of agents_per_world; every other chunk is one training world. */
typedef enum { WENV_TRAIN, WENV_SCORE } WorldEnvKind;

static int world_env_score_chunk(uint32_t every, int chunk) {
    return every && (uint32_t)(chunk + 1) % every == 0;
}

/* When a buffer has fewer worlds than workers, spare workers can help with routes and observations. */
#define WENV_DENSE_AGENTS 64
typedef enum { WENV_SERIAL, WENV_TASKS } WorldEnvStepping;

struct Env {
    Log log;
    WorldEnvKind kind;
    WorldEnvStepping stepping;
    int num_agents;
    Agent* agents;
    int tag, boundary_reached;
    World* world;
    WobsWorld* obs;
    WorldScratch** scratch;
    WorldMarket* market;
    WorldEcon econ;
    WorldLifeConfig cfg;
    uint64_t seed;
    int vec_size, index_in_buffer;
    uint16_t shop_live_lines;
    uint8_t owns_market, started, reward_with_obs;
    int life_report;
    WorldLife* life;
    WorldTel* tel;
    WorldInput* in;
#ifdef WORLD_PROFILE
    uint64_t prof_ns[WENV_PROF_COUNT];
#endif
};

static OsrsWorldStatic world_env_static;
static int world_env_static_open;
static WobsStatic* world_env_obs_static;
static WorldContentIndex world_env_content;
static OsrsWorldReach* world_env_reach;
static WorldAccount world_env_fresh;

/* ---- engine hooks; world_content.h owns binding order and script dispatch ---- */

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    /* Ordinary NPC content bindings depend on immutable indices, spawn (farmer payments), type and op.
       Item and spell targets have extra inputs. Boss and combat dispatch run before this hook. */
    typedef struct {
        uint64_t uid;
        uint32_t spawn;
        uint16_t type, script;
        uint8_t op, trigger;
    } Binding;
    static OSRS_THREAD_LOCAL Binding cache[64];
    Binding* b = NULL;
    if (t->kind == WORLD_TARGET_NPC && t->op >= 1 && t->op < WORLD_OP_USE) {
        b = &cache[(t->handle + 17u * t->op + 29u * trigger) & 63u];
        if (b->uid == w->uid && b->spawn == t->handle && b->type == t->type && b->op == t->op && b->trigger == trigger)
            return b->script;
    }
    uint16_t s = world_content_bind(w, t, trigger);
    if (b) *b = (Binding){w->uid, t->handle, t->type, s, t->op, (uint8_t)trigger};
    return s;
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    world_content_run(w, agent, script, t, arg);
}

/* ---- lifecycle ---- */

static uint32_t world_env_qp(const Env* env, uint32_t agent) { return osrs_quest_points(env->world->agents[agent].quest); }

static uint64_t world_env_wealth(Env* env, uint32_t agent) {
    if (env->cfg.exclude_grave_wealth) return world_econ_available_wealth(&env->econ, env->world, agent);
    return world_econ_wealth(&env->econ, env->world, agent);
}

/* ---- telemetry ---- */

static void world_env_tel_spawn(Env* env, uint32_t agent) {
    World* w = env->world;
    WorldTel* t = &env->tel[agent];
    memset(t, 0, sizeof(*t));
    WorldTally* y = &w->tally[agent];
    const WorldAgent* a = &w->agents[agent];
    memset(y, 0, sizeof(*y));
    world_region_log_clear(&w->region_logs[agent]);
    t->start_wealth = env->life[agent].marks.wealth;
    y->xp_tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    y->slot = w->s->region_slot[((uint32_t)a->p.x >> 6 & 0xFF) << 8 | ((uint32_t)a->p.y >> 6 & 0xFF)];
    y->slot_since = w->tick;
}

/** The classes of one agent's heads this tick, before the world step (in: its decoded input, the inventory
    still holding the obj an INV class names). */
static inline void world_env_tel_act(Env* env, uint32_t agent, const int act[WHEAD_N], const WorldInput* in) {
    WorldTel* t = &env->tel[agent];
    int c = act[WHEAD_PRIMARY], inv = act[WHEAD_INV];
    int k = in->op == WORLD_OP_USE ? WTEL_USE
                                   : (c >= WACT_FAR) + (c >= WACT_NPC) + (c >= WACT_PLAYER) + (c >= WACT_LOC) + (c >= WACT_OBJ) + (c >= WACT_GRAVE);
    t->act[k] += c != 0;
    if (inv && inv < WACT_INV_USE) {
        /* Only Drop is suppressed by an equip/eat/drink of the same slot. Count the choice, not a target. */
        t->act[in->inv_op == WORLD_INV_DROP || !in->inv_iop ? WTEL_DROP : WTEL_INV]++;
    } else if (inv && !in->spell) {
        t->act[in->inv_op == WORLD_INV_USE ? WTEL_USE : WTEL_SELECT]++;
    }
    for (int h = WHEAD_EQUIP; h <= WHEAD_SPELL; h++) t->act[WTEL_EQUIP + h - WHEAD_EQUIP] += act[h] != 0;
    t->act[WTEL_CAST] += in->spell != 0;
    if (!env->life_report) return;

    /* Vote on the NPC that was clicked. Owned spawn slots can be reused before retirement. */
    const WorldAgent* a = &env->world->agents[agent];
    if (k == WTEL_LOC && in->click == WORLD_CLICK_LOC) wtel_target(&t->loc, in->type, in->op);
    if (k == WTEL_NPC && in->click == WORLD_CLICK_NPC) wtel_target(&t->npc, world_npc_type(env->world, in->handle), in->op);
    if (in->inv_iop) wtel_target(&t->inv, a->inv.obj[in->inv_slot], in->inv_iop);
    if (in->op == WORLD_OP_USE || in->inv_op == WORLD_INV_USE) wtel_vote(&t->use, a->inv.obj[in->inv_slot]);
    if (act[WHEAD_SPELL]) wtel_vote(&t->spell, (uint32_t)act[WHEAD_SPELL]);
    if (act[WHEAD_SIDE]) wtel_vote(&t->side, (uint32_t)act[WHEAD_SIDE]);
    if (act[WHEAD_EQUIP])
        wtel_vote(&t->equip, act[WHEAD_EQUIP] < WACT_SLOT ? a->inv.obj[act[WHEAD_EQUIP] - 1]
                                                          : 0x10000u | (uint32_t)(act[WHEAD_EQUIP] - WACT_SLOT));
}

/* Report progress during a long score life without retiring accounts or resetting recurrent state. */
static void world_env_progress(const Env* env, FILE* out) {
    const World* w = env->world;
    for (int a = 0; a < env->num_agents; a++) {
        const WorldAgent* agent = &w->agents[a];
        int skills = 0;
        for (int s = 0; s < WTEL_SKILLS; s++)
            skills += agent->p.xp_tenths[s] > world_env_fresh.xp_tenths[s];
        if (fprintf(out, "PROGRESS world %llu agent %d ticks %u policy %d gained %d skills %d quests %u deaths %u\n",
                    (unsigned long long)w->uid, a, w->tick - env->life[a].spawn_tick, env->agents[a].policy,
                    world_total_level(&agent->p) - env->life[a].start_total_level, skills, w->tally[a].quests_done,
                    w->tally[a].deaths) < 0)
            world_abort("cannot write PROGRESS record");
    }
}

/** Folds a retiring life into the log and, with life_report, prints its LIFE line to stderr. */
static void world_env_tel_retire(Env* env, uint32_t agent, float ticks, int levels, int scored) {
    World* w = env->world;
    const WorldTel* t = &env->tel[agent];
    const WorldTally* y = &w->tally[agent];
    world_region_log_add(&w->region_logs[agent], y->slot, w->tick - y->slot_since);
    const WorldAgent* a = &w->agents[agent];
    const WorldLife* l = &env->life[agent];
    Log* g = &env->log;
    uint32_t gain[WTEL_SKILLS];
    uint64_t xp = 0;
    int dom = -1, skills = 0;
    for (int s = 0; s < WTEL_SKILLS; s++) {
        gain[s] = a->p.xp_tenths[s] - world_env_fresh.xp_tenths[s];
        if (!gain[s]) continue;
        xp += gain[s];
        skills++;
        g->xp[s] += (float)gain[s] * 0.1f;
        if (scored) g->eval.xp[s] += (float)gain[s] * 0.1f;
        if (dom < 0 || gain[s] > gain[dom]) dom = s;
    }
    if (dom < 0) g->dom_none += 1.0f;
    else {
        g->dom[dom]++;
        g->skills += (float)skills;
        g->xp_lives++;
        g->dom_xp_share += (float)((double)gain[dom] / (double)xp);
    }
    for (int k = 0; k < WTEL_N; k++) g->act[k] += (float)t->act[k];
    g->truly_idle += (float)t->truly_idle;
    g->idle_share += (float)t->truly_idle / ticks;
#define WTEL_ADD_EVENT(name, source) g->name += (float)y->source;
    WTEL_EVENTS(WTEL_ADD_EVENT)
#undef WTEL_ADD_EVENT
    /* Native metric histories require dense keys. Emit sparse, per-quest records
       separately even with life_report off. A stall describes the last observed
       requirement, not proof the agent attempted the interaction. */
    g->quest_advances += (float)l->quest_advances;
    for (int i = 0; i < OSRS_QUEST_CONTENT_COUNT; i++) {
        int q = OSRS_QUEST_CONTENT_QUESTS[i];
        const OsrsQuestDef* d = &OSRS_QUEST_DEFS[q];
        uint16_t initial = l->quests[i].initial, high = l->quests[i].high;
        if (high <= d->unstartedstate || initial >= d->endstate) continue;
        int started = initial <= d->unstartedstate, done = high == d->endstate;
        g->quest_starts += (float)started;
        const char* stall = "none";
        if (!done) {
            switch (wobs_quest_requirement(a, q)) {
                case WOBS_REQ_MISSING: stall = "missing"; g->quest_stall_missing++; break;
                case WOBS_REQ_INTERACT: stall = "interact"; g->quest_stall_interact++; break;
                case WOBS_REQ_SPACE: stall = "space"; g->quest_stall_space++; break;
                case WOBS_REQ_UNKNOWN: stall = "unknown"; g->quest_stall_unknown++; break;
                default: world_abort("unknown quest requirement");
            }
        }
        if (fprintf(stderr, "QUEST pid=%ld world=%llu agent=%u tick=%u score=%d q=%d initial=%u start=%d high=%u stage=%u done=%d stall=%s\n",
                    (long)getpid(), (unsigned long long)w->uid, agent, w->tick, env->kind == WENV_SCORE, q, (unsigned)initial, started,
                    (unsigned)high, (unsigned)world_life_quest_stage(a->quest, d), done, stall) < 0)
            world_abort("cannot write QUEST record");
    }
    uint32_t regions = 0, top = 0, top_ticks = 0;
    world_region_log_summary(&w->region_logs[agent], &regions, &top, &top_ticks);
    g->regions += (float)regions;
    g->top_region_share += (float)top_ticks / ticks;
    g->wealth_start += (float)t->start_wealth, g->wealth_end += (float)l->marks.wealth, g->reclaims += (float)y->reclaims;
    g->stale_buttons += (float)y->stale_buttons;
#define WTEL_SUM(type, name) g->name += (float)y->name;
    WORLD_LIFE_COUNTERS(WTEL_SUM)
#undef WTEL_SUM
    if (!env->life_report) return;
    char line[4096];
    size_t n = 0;
#define WTEL_PRINT(...) do { \
    int written = snprintf(line + n, sizeof(line) - n, __VA_ARGS__); \
    if (written < 0 || (size_t)written >= sizeof(line) - n) world_abort("cannot format LIFE record"); \
    n += (size_t)written; \
} while (0)
    WTEL_PRINT("LIFE world %llu agent %u tick %u ticks %.0f policy %d level %d->%d qp %u->%u gp %llu->%llu dom %s xp", (unsigned long long)w->uid,
               agent, w->tick, ticks, env->agents[agent].policy, l->start_total_level, l->start_total_level + levels, l->start_qp,
               l->marks.qp, (unsigned long long)t->start_wealth, (unsigned long long)l->marks.wealth, dom < 0 ? "none" : WTEL_SKILL_NAME[dom]);
    for (int s = 0; s < WTEL_SKILLS; s++) WTEL_PRINT("%c%u", s ? ',' : ' ', gain[s] / 10);
    WTEL_PRINT(" act");
    for (int k = 0; k < WTEL_N; k++) WTEL_PRINT(" %s=%u", WTEL_ACT_NAME[k], t->act[k]);
    WTEL_PRINT(" truly_idle=%u stale_buttons=%u quest_advances=%u", t->truly_idle, y->stale_buttons, l->quest_advances);
    WTEL_PRINT(" drops=%u takes=%u deaths=%u kills=%u pks=%u opens=%u,%u,%u,%u,%u,%u bank_moves=%u shop_buys=%u shop_sells=%u ge_offers=%u",
               y->drops, y->takes, y->deaths, y->kills, y->pks, y->opens[WORLD_MODAL_BANK], y->opens[WORLD_MODAL_SHOP], y->opens[WORLD_MODAL_GE],
               y->opens[WORLD_MODAL_TRADE], y->opens[WORLD_MODAL_DIALOG], y->opens[WORLD_MODAL_MAKE], y->bank_moves, y->shop_buys, y->shop_sells,
               y->ge_offers);
    WTEL_PRINT(" ge_collects=%u trades=%u uses=%u casts=%u pages=%u quest_steps=%u quests=%u coins_shop=%llu coins_ge=%llu dropped_gp=%llu", y->ge_collects,
               y->trades, y->uses, y->casts, y->dialog_pages, y->quest_steps, y->quests_done, (unsigned long long)y->coins_shop, (unsigned long long)y->coins_ge,
               (unsigned long long)y->dropped_gp);
    /* Keep integer event totals per player. Native dashboard averages round rare events to zero. */
#define WTEL_PRINT_uint32_t PRIu32
#define WTEL_PRINT_uint64_t PRIu64
#define WTEL_PRINT_int64_t PRId64
#define WTEL_COUNTER(type, name) WTEL_PRINT(" " #name "=%" WTEL_PRINT_##type, y->name);
    WORLD_LIFE_COUNTERS(WTEL_COUNTER)
#undef WTEL_COUNTER
#undef WTEL_PRINT_int64_t
#undef WTEL_PRINT_uint64_t
#undef WTEL_PRINT_uint32_t
    uint32_t region = w->s->slot_region[top];
    WTEL_PRINT(" reclaims=%u walked=%u teleports=%u regions=%u top_region=%u_%u:%u end=%u,%u,%u xp_at=%u,%u,%u", y->reclaims, y->walked, y->teleports, regions, region >> 8,
               region & 0xFF, top_ticks, (uint32_t)a->p.x, (uint32_t)a->p.y, (uint32_t)a->plane,
               osrs_world_tile_x(y->xp_tile), osrs_world_tile_y(y->xp_tile), osrs_world_tile_plane(y->xp_tile));
    WTEL_PRINT(" top_loc=%u:%u:%u top_npc=%u:%u:%u top_inv=%u:%u:%u",
               t->loc.votes ? w->s->loc_def_cache_id[wtel_id(t->loc)] : 0, wtel_op(t->loc), t->loc.votes,
               t->npc.votes ? wtel_id(t->npc) : 0, wtel_op(t->npc), t->npc.votes,
               wtel_id(t->inv), wtel_op(t->inv), t->inv.votes);
    WTEL_PRINT(" top_side=%u:%u top_equip=%u:%u top_use=%u:%u top_spell=%u:%u held", t->side.key, t->side.votes, t->equip.key, t->equip.votes,
               t->use.key, t->use.votes, t->spell.key, t->spell.votes);
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (a->inv.obj[i] != OSRS_OBJ_NONE) WTEL_PRINT(" %ux%u", a->inv.obj[i], a->inv.count[i]);
    WTEL_PRINT(" worn");
    for (int i = 0; i < OSRS_WORN_SLOTS; i++)
        if (a->worn.obj[i] != OSRS_OBJ_NONE) WTEL_PRINT(" %ux%u", a->worn.obj[i], a->worn.count[i]);
    WTEL_PRINT(" bank %u %llu\n", env->econ.banks[agent].used, (unsigned long long)env->econ.banks[agent].value);
#undef WTEL_PRINT
    if (fputs(line, stderr) == EOF) world_abort("cannot write LIFE record");
}

/** Both training and score worlds log in the same post-tutorial account in Lumbridge. */
static void world_env_spawn(Env* env, uint32_t agent) {
    World* w = env->world;
    WorldLife* l = &env->life[agent];
    world_content_login(w, agent, &world_env_fresh);
    wobs_invalidate(env->obs, agent);
    free(l->seen);
    memset(l, 0, sizeof(*l));
    l->spawn_tick = w->tick;
    uint32_t duration = env->kind == WENV_SCORE ? env->cfg.score_ticks : (uint32_t)env->cfg.life_ticks;
    l->retire_tick = duration ? (uint64_t)w->tick + duration : world_life_retire_tick(env->seed, agent, w->tick, env->cfg.life_mean_ticks);
    l->xp_rev_seen = w->agents[agent].p.xp_rev;
    memcpy(l->marks.xp_tenths, w->agents[agent].p.xp_tenths, sizeof(l->marks.xp_tenths));
    l->marks.qp = world_env_qp(env, agent);
    l->marks.wealth = world_env_wealth(env, agent);
    l->start_total_level = world_total_level(&w->agents[agent].p);
    l->start_qp = l->marks.qp;
    l->start_log_wealth = world_life_wealth_term(l->marks.wealth, env->cfg.wealth_w0);
    const WorldAgent* a = &w->agents[agent];
    world_life_quest_init(l, a->quest);
    world_life_visit(l, a);
    world_env_tel_spawn(env, agent);
    l->quest_steps_seen = w->tally[agent].quest_steps;
}

static void world_env_retire(Env* env, uint32_t agent) {
    World* w = env->world;
    WorldLife* l = &env->life[agent];
    float ticks = (float)(w->tick - l->spawn_tick);
    int levels = world_total_level(&w->agents[agent].p) - l->start_total_level;
    env->log.online = env->cfg.score_world_every == 0;
    env->log.n += 1.0f;
    env->log.episode_return += (float)l->ret;
    env->log.episode_length += ticks;
    env->log.abs_raw_reward += (float)env->tel[agent].abs_raw_reward;
    env->log.clipped_ticks += (float)env->tel[agent].clipped_ticks;
    int scored = env->kind == WENV_SCORE && w->tick - l->spawn_tick == env->cfg.score_ticks;
    if (scored) {
        env->log.score += (float)levels;
        env->log.scored += 1.0f;
#define WTEL_EVAL_SUM(type, name) env->log.eval.name += (float)w->tally[agent].name;
        WTEL_EVAL_COUNTERS(WTEL_EVAL_SUM)
#undef WTEL_EVAL_SUM
    }
    env->log.perf += levels > 0;
    env->log.d_total_level += (float)levels;
    env->log.d_qp += (float)(l->marks.qp - l->start_qp);
    env->log.d_log_wealth += (float)(world_life_wealth_term(l->marks.wealth, env->cfg.wealth_w0) - l->start_log_wealth);
    env->log.start_total_level += (float)l->start_total_level;
    env->log.fresh++;
    env->log.chunks += (float)l->n_seen;
    world_env_tel_retire(env, agent, ticks, levels, scored);
    /* Decline trades and withdraw all offers. No uncollected claims transfer to the next life. */
    world_econ_agent_retire(&env->econ, w, agent);
}

static void world_env_observe(Env* env, uint32_t agent) {
    WorldLife* l = &env->life[agent];
    const WorldAgent* a = &env->world->agents[agent];
    uint8_t* obs = env->agents[agent].observations;
    uint8_t* mask = env->agents[agent].action_mask;
    wobs_write(env->world, env->obs, agent, l->marks.wealth, obs, mask);
    world_seen_neighbors(l, a, obs + WOBS_SELF_SEEN);
}

/* ---- puffer API ---- */

static void world_env_alloc_slots(Env* env) {
    size_t n = (size_t)env->num_agents;
    env->agents = (Agent*)calloc(n, sizeof(Agent));
    env->life = (WorldLife*)calloc(n, sizeof(WorldLife));
    env->tel = (WorldTel*)calloc(n, sizeof(WorldTel));
    env->in = (WorldInput*)calloc(n, sizeof(WorldInput));
    if (!env->agents || !env->life || !env->tel || !env->in) world_abort("world_env_alloc_slots: slot allocation failed");
}

static double world_env_number(Dict* kwargs, const char* key) {
    DictItem* item = dict_find(kwargs, key);
    double value;
    if (!item || (item->str && !puf_ini_parse_val(item->str, &value)) || !isfinite(item->value) || item->value < 0.0) {
        fprintf(stderr, "osrs_world: %s must be a finite nonnegative number\n", key);
        abort();
    }
    return item->value;
}

static uint32_t world_env_uint(Dict* kwargs, const char* key, uint32_t lo, uint32_t hi) {
    double value = world_env_number(kwargs, key);
    if (value < lo || value > hi || value != floor(value)) {
        fprintf(stderr, "osrs_world: %s must be an integer in [%u, %u], got %g\n", key, lo, hi, value);
        abort();
    }
    return (uint32_t)value;
}

static void world_env_configure(Env* env, Dict* kwargs) {
    env->num_agents = (int)world_env_uint(kwargs, "agents_per_world", 1, WORLD_MEGA_MAX_AGENTS);
    env->shop_live_lines = (uint16_t)world_env_uint(kwargs, "shop_live_lines", 1, WS_NIL - 1);
    env->life_report = (int)world_env_uint(kwargs, "life_report", 0, 1);
    WorldLifeConfig* c = &env->cfg;
    c->life_mean_ticks = world_env_number(kwargs, "life_mean_ticks");
    c->life_ticks = world_env_uint(kwargs, "life_ticks", 0, UINT32_MAX);
    c->score_world_every = world_env_uint(kwargs, "score_world_every", 0, UINT32_MAX);
    c->score_ticks = world_env_uint(kwargs, "score_ticks", 1, UINT32_MAX);
    c->exclude_grave_wealth = world_env_uint(kwargs, "exclude_grave_wealth", 0, 1);
    c->w_level = world_env_number(kwargs, "w_level");
    c->qp_levels = world_env_number(kwargs, "qp_levels");
    c->quest_step_levels = world_env_number(kwargs, "quest_step_levels");
    c->breadth_levels = world_env_number(kwargs, "breadth_levels");
    c->wealth_levels = world_env_number(kwargs, "wealth_levels");
    c->wealth_w0 = world_env_number(kwargs, "wealth_w0");
    c->ge_levels = world_env_number(kwargs, "ge_levels");
    c->trade_levels = world_env_number(kwargs, "trade_levels");
    c->cooperation_levels = world_env_number(kwargs, "cooperation_levels");
    c->explore_levels = world_env_number(kwargs, "explore_levels");
    c->death_penalty = world_env_number(kwargs, "death_penalty");
    c->death_streak_mult = world_env_number(kwargs, "death_streak_mult");
    if (c->life_mean_ticks < 1.0 || c->life_mean_ticks > UINT32_MAX) world_abort("life_mean_ticks must be in [1, UINT32_MAX]");
    if (c->wealth_w0 == 0.0) world_abort("wealth_w0 must be positive");
}

void puf_init(Env* env, Dict* kwargs) {
    world_env_configure(env, kwargs);
    world_env_alloc_slots(env);
}

/** A new world over the static map with the skill content attached and its economy bound. */
static void world_env_world_create(Env* env) {
    env->world = world_create(&world_env_static, env->seed, (uint32_t)env->num_agents);
    env->world->reach = world_env_reach;
    world_content_attach(env->world, &world_env_content);
    env->world->econ = &env->econ;
    world_econ_bind(&env->econ, env->world);
}

static void world_env_world_destroy(Env* env) {
    world_content_detach(env->world);
    world_destroy(env->world);
}

/** Eval restart: new world state, fresh economy and accounts, the buffer market reset by its owner. */
void puf_reset(Env* env) {
    /* my_vec_init already built pristine worlds and markets for the first reset. */
    if (env->started) {
        world_env_world_destroy(env);
        world_env_world_create(env);
        world_econ_reset(&env->econ);
        if (env->owns_market) wm_market_reset(env->market);
    }
    env->started = 1;
    for (int a = 0; a < env->num_agents; a++) world_env_spawn(env, (uint32_t)a);
    wobs_index(env->world, env->obs);
    for (int a = 0; a < env->num_agents; a++) {
        env->agents[a].rewards[0] = 0.0f;
        env->agents[a].terminals[0] = 0.0f;
        world_env_observe(env, (uint32_t)a);
    }
}

/** The route scratch of the thread running this (a world's tick or one of its tasks). */
static WorldScratch* world_env_scratch(const Env* env) {
#ifdef _OPENMP
    return env->scratch[omp_get_thread_num()];
#else
    return env->scratch[0];
#endif
}

/** Sample the decision state once, even on idle ticks. Inventory possession is independent of action cooldowns. */
static inline void world_env_tel_combat(Env* env, uint32_t agent) {
    World* w = env->world;
    const WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE || !a->placed) return;
    WorldTally* tally = &w->tally[agent];
    const WobsAgent* oa = &env->obs->agents[agent];
    const unsigned char* mask = env->agents[agent].action_mask;
    tally->armored_ticks += oa->gear_armor == 255;
    tally->armed_ticks += oa->gear_weapon != 0;
    if (!oa->gear_weapon && oa->gear_held_slot != WOBS_INV && mask[WMASK_EQUIP + 1 + oa->gear_held_slot])
        tally->unarmed_weapon_ready_ticks++;
    if (!world_low_hp(a)) return;
    tally->low_hp_ticks++;
    int food = 0;
    for (uint32_t bits = oa->inv_consume_bits; bits; bits &= bits - 1) {
        int i = __builtin_ctz(bits);
        const OsrsConsumable* c = world_consumable(a->inv.obj[i]);
        if (!c || !world_is_food(c)) continue;
        food = 1;
        if (!mask[WMASK_EAT + 1 + i]) continue;
        tally->low_hp_eat_ready_ticks++;
        break;
    }
    tally->low_hp_food_ticks += food;
}

static int world_env_decode(Env* env, uint32_t agent) {
    world_env_tel_combat(env, agent);
    const float* actions = env->agents[agent].actions;
    int act[WHEAD_N], any = 0;
    for (int h = 0; h < WHEAD_N; h++) any |= (act[h] = (int)actions[h]);
    if (!any) {
        memset(&env->in[agent], 0, sizeof(env->in[agent]));
        env->tel[agent].act[WTEL_IDLE]++;
        const WorldAgent* a = &env->world->agents[agent];
        uint32_t next_tick = env->world->tick + 1u;
        env->tel[agent].truly_idle += a->c.life == WORLD_LIFE_ALIVE && a->delay_state != WORLD_DELAY_ACTIVE &&
                                      a->queue_n == 0 && a->action_delay <= next_tick && a->frozen_until <= next_tick &&
                                      a->route_i >= a->route_n && a->ix.kind == WORLD_TARGET_NONE && a->modal == WORLD_MODAL_NONE;
        return 0;
    }
    wobs_decode(env->world, env->obs, agent, act, env->agents[agent].action_mask, &env->in[agent]);
    world_env_tel_act(env, agent, act, &env->in[agent]);
    return 1;
}

/** This tick's reward and terminal of agent into its puffer slots; 1 when its life retires now. Reads the agent's own state only. */
static int world_env_reward(Env* env, uint32_t agent) {
    World* w = env->world;
    WorldLife* l = &env->life[agent];
    const WorldAgent* wa = &w->agents[agent];
    int explored = world_life_visit(l, wa);
    uint32_t qp = world_env_qp(env, agent);
    uint64_t wealth = world_env_wealth(env, agent);
    int xp_chg = wa->p.xp_rev != l->xp_rev_seen;
    const WorldTally* tally = &w->tally[agent];
    double raw = 0.0;
    if (xp_chg || qp != l->marks.qp || wealth != l->marks.wealth) {
        l->xp_rev_seen = wa->p.xp_rev;
        raw = world_life_reward_checked(&env->cfg, &l->marks, wa->p.xp_tenths, xp_chg, qp, wealth);
    }
    if (explored && l->n_seen <= WORLD_EXPLORE_CHUNKS) raw += env->cfg.w_level * env->cfg.explore_levels;
    if (tally->quest_steps != l->quest_steps_seen) {
        l->quest_steps_seen = tally->quest_steps;
        raw += world_life_quest_milestones(&env->cfg, l, wa->quest);
    }
    raw += world_life_social_reward(&env->cfg, l, tally);
    uint32_t deaths = tally->deaths;
    if (deaths != l->deaths_seen) {
        uint32_t n_died = deaths - l->deaths_seen;
        l->deaths_seen = deaths;
        if (env->cfg.death_penalty > 0.0) {
            uint32_t recent = world_life_record_death(l, w->tick);
            raw -= env->cfg.w_level * (double)n_died * env->cfg.death_penalty * (1.0 + env->cfg.death_streak_mult * (double)recent);
        }
    }
    float reward = 0.0f;
    if (raw != 0.0) {
        env->tel[agent].abs_raw_reward += fabs(raw);
        env->tel[agent].clipped_ticks += fabs(raw) > 1.0;
        reward = world_life_clip(raw);
        l->ret += reward;
    }
    int retire = w->tick >= l->retire_tick;
    env->agents[agent].rewards[0] = reward;
    env->agents[agent].terminals[0] = (float)retire;
    return retire;
}

static inline int world_env_dense(const Env* env) {
    return env->stepping == WENV_TASKS && env->num_agents > WENV_DENSE_AGENTS;
}

static inline void world_env_decode_route(Env* env, uint32_t agent) {
    if (world_env_decode(env, agent)) world_route_presolve(env->world, world_env_scratch(env), agent, &env->in[agent]);
}

static void world_env_sim(Env* env) {
    World* w = env->world;
    WorldScratch* sc = world_env_scratch(env);
    uint64_t t0 = WORLD_PROF_NOW();
    world_econ_tick_begin(&env->econ);
    WENV_PROF_MARK(env, WENV_PROF_LIFE, t0);
    world_step(w, sc, env->in);
    WENV_PROF_MARK(env, WENV_PROF_STEP, t0);
    world_content_tick(w);
    WENV_PROF_MARK(env, WENV_PROF_SKILL, t0);
    /* Shop settlement and indexing don't change reward inputs. On ordinary ticks the observation worker can update its
       own life immediately before reading it. A retirement can close another slot's trade, so keep that whole pass ordered. */
    uint16_t retired[WORLD_MEGA_MAX_AGENTS];
    int n_retired = 0;
    for (int a = 0; a < env->num_agents; a++)
        if (w->tick >= env->life[a].retire_tick) retired[n_retired++] = (uint16_t)a;
    if (n_retired) {
        /* Settle every terminal death before sampling progress, reward or kill credit.
           Retribution can kill an earlier retiree; each respawn consumes its prayer. */
        int retribution;
        do {
            retribution = 0;
            for (int i = 0; i < n_retired; i++) {
                uint32_t a = retired[i];
                if (w->agents[a].c.life != WORLD_LIFE_DYING) continue;
                retribution |= w->agents[a].c.q->retribution;
                world_death_respawn(w, a);
            }
        } while (retribution);
    }
    if (env->life_report && env->kind == WENV_SCORE && env->cfg.score_ticks > 500000 &&
        (w->tick - env->life[0].spawn_tick) % 500000 == 0)
        world_env_progress(env, stderr);
    env->reward_with_obs = !n_retired && world_env_dense(env);
    if (!env->reward_with_obs) {
        for (int a = 0; a < env->num_agents; a++) world_env_reward(env, (uint32_t)a);
        for (int i = 0; i < n_retired; i++) world_env_retire(env, retired[i]);
        if (n_retired && env->kind == WENV_SCORE) {
            for (uint16_t i = 0; i < w->obj_used; i++)
                if (w->objs[i].obj != OSRS_OBJ_NONE && w->objs[i].spawn == WORLD_NONE16) world_obj_unlink(w, i);
            if (n_retired == env->num_agents) {
                w->combat.has_grave = 0;
                w->combat.has_office = 0;
                memset(w->combat.graves, 0, sizeof(*w->combat.graves) * (size_t)env->num_agents);
                memset(w->combat.offices, 0, sizeof(*w->combat.offices) * (size_t)env->num_agents);
                ws_world_reset(&env->econ.shops);
                wm_market_reset(env->market);
                wm_world_reset(&env->econ.ge);
            }
        }
        for (int i = 0; i < n_retired; i++) world_env_spawn(env, retired[i]);
    }
    world_econ_settle_shops(&env->econ, w);
    WENV_PROF_MARK(env, WENV_PROF_LIFE, t0);
    wobs_index(w, env->obs);
    WENV_PROF_MARK(env, WENV_PROF_INDEX, t0);
}

static inline void world_env_output(Env* env, uint32_t agent) {
    if (env->reward_with_obs) world_env_reward(env, agent);
    world_env_observe(env, agent);
}

/** One world tick: every agent's heads into its WorldInput, GE inbox, world step, skill tick, rewards and lifecycle, obs and masks,
    then GE clearing. */
void puf_step(Env* env) {
    uint64_t t0 = WORLD_PROF_NOW();
    if (world_env_dense(env)) {
#pragma omp taskloop grainsize(16)
        for (int a = 0; a < env->num_agents; a++) world_env_decode_route(env, (uint32_t)a);
    } else {
        for (int a = 0; a < env->num_agents; a++) world_env_decode(env, (uint32_t)a);
    }
    WENV_PROF_MARK(env, WENV_PROF_DECODE, t0);
    world_env_sim(env);
    t0 = WORLD_PROF_NOW();
    if (env->stepping == WENV_TASKS) {
#pragma omp taskloop grainsize(8)
        for (int a = 0; a < env->num_agents; a++) world_env_output(env, (uint32_t)a);
    } else {
        for (int a = 0; a < env->num_agents; a++) world_env_observe(env, (uint32_t)a);
    }
    WENV_PROF_MARK(env, WENV_PROF_OBS, t0);
    /* Both taskloops join before the last world clears its buffer's market. */
    wm_world_done(env->market, env->world->tick);
}

void puf_render(Env* env) {
    (void)env;
    world_abort("osrs_world: use ./puffer eval --headless --base.eval_episodes=256 --env.life_ticks=128");
}

void puf_close(Env* env) {
    free(env->agents);
    world_life_free_slots(env->life, (uint32_t)env->num_agents);
    free(env->tel);
    free(env->in);
    env->agents = NULL;
    env->life = NULL;
    env->tel = NULL;
    env->in = NULL;
}

void puf_log(Log* log, Dict* out) {
    float n = log->n;
    dict_set(out, "n", n);
    if (!n) return;
    dict_set(out, "perf", log->perf / n);
    if (log->scored > 0.0f) {
        dict_set(out, "score", log->score / log->scored);
#define WTEL_EVAL_MEAN(type, name) dict_set(out, "eval_" #name, log->eval.name / log->scored);
        WTEL_EVAL_COUNTERS(WTEL_EVAL_MEAN)
#undef WTEL_EVAL_MEAN
        for (int s = 0; s < WTEL_SKILLS; s++) {
            char skill_key[64];
            snprintf(skill_key, sizeof(skill_key), "eval_xp_%s", WTEL_SKILL_NAME[s]);
            dict_set(out, skill_key, log->eval.xp[s] / log->scored);
        }
    } else if (log->online) {
        dict_set(out, "score", log->d_total_level / n);
    }
    dict_set(out, "scored", log->scored / n);
    dict_set(out, "episode_return", log->episode_return / n);
    dict_set(out, "mean_abs_raw_reward", log->abs_raw_reward / log->episode_length);
    dict_set(out, "reward_clip_fraction", log->clipped_ticks / log->episode_length);
    dict_set(out, "episode_length", log->episode_length / n);
    dict_set(out, "d_total_level", log->d_total_level / n);
    dict_set(out, "d_qp", log->d_qp / n);
    dict_set(out, "chunks", log->chunks / n);
    dict_set(out, "d_log_wealth", log->d_log_wealth / n);
    dict_set(out, "start_total_level", log->start_total_level / n);
    dict_set(out, "fresh_share", log->fresh / n);
    dict_set(out, "quest_starts", log->quest_starts / n);
    dict_set(out, "quest_advances", log->quest_advances / n);
    dict_set(out, "quest_stall_missing", log->quest_stall_missing / n);
    dict_set(out, "quest_stall_interact", log->quest_stall_interact / n);
    dict_set(out, "quest_stall_space", log->quest_stall_space / n);
    dict_set(out, "quest_stall_unknown", log->quest_stall_unknown / n);
    char key[64];
    dict_set(out, "skills", log->skills / n);
    dict_set(out, "dom_xp_share", log->xp_lives ? log->dom_xp_share / log->xp_lives : 0.0);
    /* Probability that two independently sampled XP-earning lives have
       different dominant skills. Pairs exclude lives without XP. */
    double active = 0.0, different = 0.0;
    for (int s = 0; s < WTEL_SKILLS; s++) {
        different += 2.0 * active * log->dom[s];
        active += log->dom[s];
        snprintf(key, sizeof(key), "xp_%s", WTEL_SKILL_NAME[s]);
        dict_set(out, key, log->xp[s] / n);
        snprintf(key, sizeof(key), "dom_%s", WTEL_SKILL_NAME[s]);
        dict_set(out, key, log->dom[s] / n);
    }
    dict_set(out, "dom_diversity", active ? different / (active * active) : 0.0);
    dict_set(out, "dom_none", log->dom_none / n);
    for (int k = 0; k < WTEL_N; k++) {
        snprintf(key, sizeof(key), "act_%s", WTEL_ACT_NAME[k]);
        dict_set(out, key, log->act[k] / n);
    }
    dict_set(out, "truly_idle", log->truly_idle / n);
    dict_set(out, "idle_share", log->idle_share / n);
#define WTEL_EVENT_MEAN(name, source) dict_set(out, #name, log->name / n);
    WTEL_EVENTS(WTEL_EVENT_MEAN)
#undef WTEL_EVENT_MEAN
    dict_set(out, "regions", log->regions / n);
    dict_set(out, "top_region_share", log->top_region_share / n);
    dict_set(out, "wealth_start", log->wealth_start / n);
    dict_set(out, "wealth_end", log->wealth_end / n);
    dict_set(out, "reclaims", log->reclaims / n);
    dict_set(out, "stale_buttons", log->stale_buttons / n);
#define WTEL_MEAN(type, name) dict_set(out, #name, log->name / n);
    WORLD_LIFE_COUNTERS(WTEL_MEAN)
#undef WTEL_MEAN
}

/* Each buffer runs a separate OpenMP team. Thread IDs are local to the team,
   so even workers with the same ID in different buffers need distinct scratch. */
Env* my_vec_init(int* num_envs_out, int* env_starts, int* env_counts, Dict* vec_kwargs, Dict* env_kwargs) {
    int total_agents = (int)world_env_uint(vec_kwargs, "total_agents", 1, INT_MAX);
    int num_buffers = (int)world_env_uint(vec_kwargs, "num_buffers", 1, (uint32_t)total_agents);
    int workers = (int)world_env_uint(vec_kwargs, "num_threads", 1, INT_MAX) / num_buffers;
    if (workers < 1) workers = 1; /* Match env_setup in pufferl.cu. */
    world_env_uint(vec_kwargs, "num_policies", 1, 1);
    Env proto = {0};
    world_env_configure(&proto, env_kwargs);
    int per_world = proto.num_agents;
    int score_agents = (int)world_env_uint(env_kwargs, "score_agents", 1, WORLD_MEGA_MAX_AGENTS);
    double seed_value = world_env_number(env_kwargs, "seed");
    if (seed_value >= 0x1p64 || seed_value != floor(seed_value)) world_abort("seed must be an unsigned 64-bit integer");
    uint64_t seed = (uint64_t)seed_value;
    uint32_t every = proto.cfg.score_world_every;
    if (total_agents % num_buffers || (total_agents / num_buffers) % per_world)
        world_abort("total_agents must be num_buffers * agents_per_world * worlds");
    if (every && per_world % score_agents) world_abort("agents_per_world must be a multiple of score_agents");
    int chunks = total_agents / num_buffers / per_world, split = every ? per_world / score_agents : 1;
    if (every > (uint32_t)(chunks * num_buffers)) world_abort("fewer worlds than score_world_every: no score world");
    if (!world_env_static_open) {
        world_env_static = osrs_world_open(dict_get_str(env_kwargs, "world_bin"));
        world_env_content = world_content_index_create(&world_env_static);
        world_env_fresh = world_account_fresh();
        world_env_reach = osrs_world_reach_create(&world_env_static);
        world_env_static_open = 1;
    }
    int total_chunks = total_agents / per_world;
    int num_envs = total_chunks + (every ? total_chunks / (int)every * (split - 1) : 0);
    Env* envs = (Env*)calloc((size_t)num_envs, sizeof(Env));
    if (!envs) world_abort("world vector allocation failed");
    for (int b = 0, e = 0; b < num_buffers; b++) {
        env_starts[b] = e;
        int n_train = 0;
        env_counts[b] = 0;
        for (int c = 0; c < chunks; c++) {
            int score = world_env_score_chunk(every, b * chunks + c);
            env_counts[b] += score ? split : 1;
            n_train += !score;
        }
        WorldMarket* train_market = n_train ? wm_market_create((uint32_t)n_train, (uint32_t)per_world, world_mix64(seed + 0x4745ull * (uint64_t)(b + 1)))
                                            : NULL;
        WorldScratch** scratch = (WorldScratch**)calloc((size_t)workers + 1, sizeof(WorldScratch*));
        if (!scratch) world_abort("world scratch array allocation failed");
        for (int t = 0; t < workers; t++) scratch[t] = world_scratch_create();
        for (int c = 0, i = 0, ti = 0; c < chunks; c++) {
            int score = world_env_score_chunk(every, b * chunks + c);
            for (int s = 0; s < (score ? split : 1); s++, i++, e++) {
                Env* env = &envs[e];
                *env = proto;
                env->num_agents = score ? score_agents : per_world;
                world_env_alloc_slots(env);
                env->seed = world_mix64(seed * 0x9E3779B97F4A7C15ull + (uint64_t)e);

                env->index_in_buffer = i;
                env->stepping = workers > env_counts[b] ? WENV_TASKS : WENV_SERIAL;
                env->kind = score ? WENV_SCORE : WENV_TRAIN;
                WorldMarket* m = score ? wm_market_create(1, (uint32_t)score_agents, world_mix64(seed + 0x5C0Eull * (uint64_t)(e + 1)))
                                       : train_market;
                uint32_t mi = score ? 0u : (uint32_t)ti++;
                env->market = m;
                env->owns_market = (uint8_t)(score || mi == 0);
                env->scratch = scratch;
                world_env_world_create(env);
                if (!world_env_obs_static) world_env_obs_static = wobs_static_create(env->world);
                env->obs = (WobsWorld*)calloc(1, sizeof(WobsWorld));
                if (!env->obs) world_abort("world observation allocation failed");
                wobs_world_init(env->obs, &world_env_static, world_env_obs_static, (uint32_t)env->num_agents);
                world_econ_init(&env->econ, env->world, m, mi, env->shop_live_lines);
            }
        }
    }
    envs[0].vec_size = num_envs;
    *num_envs_out = num_envs;
    return envs;
}

void my_vec_close(Env* envs) {
    for (int i = 0; i < envs[0].vec_size; i++) {
        Env* env = &envs[i];
        world_env_world_destroy(env);
        wobs_world_free(env->obs);
        free(env->obs);
        world_econ_free(&env->econ);
        if (env->owns_market) wm_market_free(env->market);
        if (!env->index_in_buffer) {
            for (int t = 0; env->scratch[t]; t++) world_scratch_destroy(env->scratch[t]);
            free(env->scratch);
        }
    }
    free(envs);
}
