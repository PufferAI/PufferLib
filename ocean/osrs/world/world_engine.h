#ifndef OSRS_WORLD_ENGINE_H
#define OSRS_WORLD_ENGINE_H

#include <time.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "ocean/osrs/world/world_reach.h"
#include "ocean/osrs/world/world_charges.h"
#include "ocean/osrs/world/gen/world_env_tables_generated.h"
#include "ocean/osrs/world/gen/skill_tables_generated.h"

typedef enum { WORLD_TRIGGER_OP, WORLD_TRIGGER_AP } WorldTrigger;

enum {
    WORLD_SCRIPT_NONE = 0,
    WORLD_SCRIPT_OBJ_TAKE,
    WORLD_SCRIPT_ATTACK_OP,
    WORLD_SCRIPT_ATTACK_AP,
    WORLD_SCRIPT_DEATH_FALL,
    WORLD_SCRIPT_DEATH_RESPAWN,
    WORLD_SCRIPT_EQUIP,
    WORLD_SCRIPT_FOLLOW,
    WORLD_SCRIPT_FORCE_WALK,
    WORLD_SCRIPT_TRAVERSE,
    WORLD_SCRIPT_TRAVERSE_LAND,
    WORLD_SCRIPT_SIDE_BUTTON,
    WORLD_SCRIPT_CONSUME,
    WORLD_SCRIPT_GRAVE_LOOT,
    WORLD_SCRIPT_CHARGE,
    WORLD_SCRIPT_NPC_TRAVEL,
    WORLD_SCRIPT_GWD_ALTAR,
    WORLD_SCRIPT_VORKATH_BOAT,
    WORLD_SCRIPT_VORKATH_ICE,
    WORLD_SCRIPT_VORKATH_POKE,
    WORLD_SCRIPT_CONTENT_FIRST = 20
};

#define WORLD_PLAYER_FOLLOW_OP 3

/* The econ layer's deposit of every inventory and worn obj into the agent's bank, a content script other layers run. */
#define WORLD_SCRIPT_BANK_ALL 0x4FFu
/* The econ layer's opening of the shop bound to the target npc (its Trade), a content script other layers run. */
#define WORLD_SCRIPT_OPEN_SHOP 0x4FEu
#define WORLD_SCRIPT_OPEN_BANK 0x4FDu
#define WORLD_SCRIPT_OPEN_COLLECT 0x4FCu
#define WORLD_SCRIPT_COX 0x4FBu
#define WORLD_SCRIPT_TOA 0x4FAu
#define WORLD_SCRIPT_ZULRAH 0x4F9u
#define WORLD_SCRIPT_TZHAAR 0x4F8u
#define WORLD_SCRIPT_SLAYER_BOSS 0x4F7u
#define WORLD_SCRIPT_NEX_MOONS 0x4F6u
#define WORLD_SCRIPT_TOB 0x4F5u
#define WORLD_SCRIPT_GAUNTLET_COLO 0x4F4u
#define WORLD_SCRIPT_SKILLING_BOSS 0x4F3u
#define WORLD_SCRIPT_DT2_NIGHTMARE 0x4F2u
#define WORLD_SCRIPT_MINIGAMES_BIS 0x4F1u
#define WORLD_SCRIPT_MIDGAME_BOSS 0x4F0u

/* Content hooks: the translation unit that includes this header defines both (script tables and script bodies).
   target_script returns the script bound to a target's op or ap trigger, WORLD_SCRIPT_NONE for none. */
static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg);

/* Loc views, defined in world_quest.h (included at the end of this header): the def an agent sees at a placement of def, and whether
   some view a placement of t's def can show traverses t's op. */
static uint16_t world_loc_view(const World* w, const WorldAgent* a, uint16_t def);
static int world_loc_traversed(const World* w, const WorldTarget* t);
static inline uint32_t world_far_origin(const World* w, const WorldAgent* a, const WorldTarget* t);
static inline uint16_t world_quest_view(const WorldAgent* a, int kind, uint16_t base);
static inline void world_toxin_poison_agent(World* w, uint32_t agent, int severity);
static inline void world_tog_tick(World* w);
static inline int world_obj_is_combo_food(uint16_t obj);
static inline int world_cox_owns_npc(const World* w, uint32_t i);
static inline int world_cox_has_agent(const World* w, uint32_t agent);
static inline uint16_t world_cox_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_cox_script(World* w, uint32_t agent, const WorldTarget* t);
static inline void world_cox_tick(World* w);
static inline uint64_t world_cox_hash(const World* w, uint64_t h);
static inline int world_toa_owns_npc(const World* w, uint32_t i);
static inline int world_toa_has_agent(const World* w, uint32_t agent);
static inline uint16_t world_toa_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_toa_script(World* w, uint32_t agent, const WorldTarget* t);
static inline void world_toa_moved(World* w, uint32_t agent, int x0, int y0);
static inline void world_toa_tick(World* w);
static inline uint64_t world_toa_hash(const World* w, uint64_t h);
static inline int world_tzhaar_owns_npc(const World* w, uint32_t i);
static inline int world_tzhaar_tile_blocked(const World* w, uint32_t agent, int x, int y);
static inline int world_tzhaar_player_los(const World* w, const WorldAgent* a, uint32_t i);
static inline uint16_t world_tzhaar_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_tzhaar_script(World* w, uint32_t agent, const WorldTarget* t);
static inline void world_tzhaar_tick(World* w);
static inline uint64_t world_tzhaar_hash(const World* w, uint64_t h);
static inline int world_nex_moons_owns_npc(const World* w, uint32_t i);
static inline int world_nex_moons_has_agent(const World* w, uint32_t agent);
static inline uint16_t world_nex_moons_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
__attribute__((cold, noinline)) static void world_nex_moons_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_nex_moons_tick(World* w);
__attribute__((cold, noinline)) static uint64_t world_nex_moons_hash(const World* w, uint64_t h);
static inline int world_tob_owns_npc(const World* w, uint32_t i);
static inline int world_tob_has_agent(const World* w, uint32_t agent);
static inline uint16_t world_tob_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_tob_script(World* w, uint32_t agent, const WorldTarget* t);
static inline void world_tob_moved(World* w, uint32_t agent, int x0, int y0);
static inline void world_tob_tick(World* w);
static inline uint64_t world_tob_hash(const World* w, uint64_t h);
static inline int world_gc_owns_npc(const World* w, uint32_t i);
static inline int world_gc_has_agent(const World* w, uint32_t agent);
static inline int world_gc_player_los(const World* w, const WorldAgent* a, uint32_t i);
static inline uint16_t world_gc_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_gc_script(World* w, uint32_t agent, const WorldTarget* t);
static inline void world_gc_tick(World* w);
static inline uint64_t world_gc_hash(const World* w, uint64_t h);
static inline int world_skilling_boss_owns_npc(const World* w, uint32_t i);
static inline int world_skilling_boss_has_agent(const World* w, uint32_t agent);
static inline uint16_t world_skilling_boss_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
__attribute__((cold, noinline)) static void world_skilling_boss_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_skilling_boss_tick(World* w);
__attribute__((cold, noinline)) static uint64_t world_skilling_boss_hash(const World* w, uint64_t h);
static inline int world_dt2_nm_owns_npc(const World* w, uint32_t i);
static inline int world_dt2_nm_can_target(const World* w, uint32_t agent, uint32_t i);
static inline uint16_t world_dt2_nm_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
__attribute__((cold, noinline)) static void world_dt2_nm_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_dt2_nm_tick(World* w);
__attribute__((cold, noinline)) static uint64_t world_dt2_nm_hash(const World* w, uint64_t h);
static inline int world_minigames_bis_owns_npc(const World* w, uint32_t i);
static inline int world_minigames_bis_can_target(const World* w, uint32_t agent, uint32_t i);
static inline uint16_t world_minigames_bis_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
__attribute__((cold, noinline)) static void world_minigames_bis_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_minigames_bis_tick(World* w);
__attribute__((cold, noinline)) static uint64_t world_minigames_bis_hash(const World* w, uint64_t h);
static inline int world_midgame_owns_npc(const World* w, uint32_t i);
static inline int world_midgame_can_target(const World* w, uint32_t agent, uint32_t i);
static inline uint16_t world_midgame_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
__attribute__((cold, noinline)) static void world_midgame_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_midgame_tick(World* w);
__attribute__((cold, noinline)) static uint64_t world_midgame_hash(const World* w, uint64_t h);

/* Combat owner hooks, defined in world_combat.h (included at the end of this header). */
static inline uint16_t world_combat_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_combat_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t);
static inline void world_prayers_sync_start(World* w);
static inline void world_combat_npc_phase(World* w);
static inline int world_combat_npc_turn(World* w, uint32_t npc);
static inline void world_combat_agent_turn(World* w, uint32_t agent);
static inline int world_agent_turn_fast(World* w, uint32_t agent);
static inline void world_combat_moved(World* w, uint32_t agent);
static inline void world_autocast_pick(World* w, uint32_t agent, uint16_t row);
static inline int world_combat_take_locked(const World* w, uint32_t agent, uint16_t obj);
static inline void world_npc_owned_leave(World* w, uint32_t i);
static inline void world_phoenix(World* w, uint32_t agent);
static inline void world_redemption(WorldAgent* a);
static inline void world_worn_low_hp(World* w, uint32_t agent);
static inline void world_combat_event_hit(World* w, uint32_t src, uint32_t dst, int damage, WorldSwing swing, int is_max);
typedef enum { WORLD_DEATH_OTHER, WORLD_DEATH_NPC, WORLD_DEATH_PVP, WORLD_DEATH_PICKPOCKET } WorldDeathCause;
static inline void world_death_begin_from(World* w, uint32_t agent, WorldDeathCause cause);
static inline void world_npc_engaged(World* w, uint32_t agent, uint32_t i, int idle, uint32_t hit_tick);
static inline int world_npc_regen_idle(const WorldNpcCombat* c);
static inline uint16_t world_quest_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
static inline void world_quest_moved(World* w, uint32_t agent, int x0, int y0);
static inline void world_script_force_walk(World* w, uint32_t agent, const WorldTarget* t, int32_t arg);
__attribute__((cold, noinline)) static uint64_t world_vorkath_hash(const World* w, uint64_t h);
__attribute__((cold, noinline)) static void world_zulrah_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static uint64_t world_zulrah_hash(const World* w, uint64_t h);
__attribute__((cold, noinline)) static void world_slayer_boss_script(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static uint64_t world_slayer_boss_hash(const World* w, uint64_t h);

typedef enum {
    WORLD_PROF_EVENTS,
    WORLD_PROF_INPUT,
    WORLD_PROF_NPCS,
    WORLD_PROF_AGENTS,
    WORLD_PROF_GATHER,
    WORLD_PROF_SOLVE,
    WORLD_PROF_COUNT,
} WorldProfPhase;

#define WORLD_WINDOW_TILES (OSRS_ROUTE_WINDOW_MAX * OSRS_ROUTE_WINDOW_MAX)
#define WORLD_WINDOW_SLOTS 4
#define WORLD_STRIP_SLOTS 64
#define WORLD_BRIDGE_SLOTS 256
#define WORLD_BRIDGE_CAP 64
#define WORLD_REGION_BRIDGE_SLOTS 256
#define WORLD_REGION_BRIDGE_EDGES 32

typedef struct {
    uint64_t uid;
    uint32_t r, rev;
    uint8_t n, overflow;
    uint32_t u[WORLD_REGION_BRIDGE_EDGES];
    uint32_t v[WORLD_REGION_BRIDGE_EDGES];
} WorldRegionBridge;

typedef struct {
    uint64_t uid, key;
    uint32_t extra_r[9], extra_rev[9];
    uint8_t extra_n, overflow, n, zero_n;
    uint32_t id[WORLD_BRIDGE_CAP];
    uint32_t root[WORLD_BRIDGE_CAP];
} WorldReachBridge;

typedef struct {
    uint64_t origin, uid, revs, gathered;
    uint64_t planes[64 * 8];
} WorldStripCache;

/* Per worker thread route scratch: step masks of the last WORLD_WINDOW_SLOTS 128x128 windows (source at local (64, 64))
   with their gathered columns, flags and floor blocks around the last solve's source and target. */
typedef struct {
    EncounterRouteScratch* route;
    OsrsStepGrid grid;
    uint64_t window_keys[WORLD_WINDOW_SLOTS], window_cols[WORLD_WINDOW_SLOTS][2], window_plane_cols[WORLD_WINDOW_SLOTS][2], solves, gather_cols;
    uint32_t window_next;
    uint64_t prof_ns[WORLD_PROF_COUNT];
    uint32_t phase;
    uint32_t flags[WORLD_WINDOW_TILES];
    uint8_t blocked[WORLD_WINDOW_TILES];
    uint8_t step1[WORLD_WINDOW_SLOTS][WORLD_WINDOW_TILES];
    unsigned __int128 step_planes[WORLD_WINDOW_SLOTS][OSRS_ROUTE_WINDOW_MAX * 8];
    WorldStripCache strips[WORLD_STRIP_SLOTS];
    WorldRegionBridge region_bridges[WORLD_REGION_BRIDGE_SLOTS];
    WorldReachBridge bridges[WORLD_BRIDGE_SLOTS];
} WorldScratch;

static inline WorldScratch* world_scratch_create(void) {
    WorldScratch* sc = (WorldScratch*)calloc(1, sizeof(WorldScratch));
    if (!sc) world_abort("scratch allocation failed");
    sc->route = osrs_world_route_scratch_create();
    return sc;
}

static inline void world_scratch_destroy(WorldScratch* sc) {
    free(sc->route);
    free(sc);
}

#ifdef WORLD_PROFILE
static inline uint64_t world_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#define WORLD_PROF_BEGIN(sc, ph) uint64_t world_prof_##ph = world_now_ns(); (sc)->phase = (ph)
#define WORLD_PROF_END(sc, ph) (sc)->prof_ns[ph] += world_now_ns() - world_prof_##ph
#define WORLD_PROF_SPLIT(sc, ph, t0) do { uint64_t dt_ = world_now_ns() - (t0); (sc)->prof_ns[ph] += dt_; (sc)->prof_ns[(sc)->phase] -= dt_; } while (0)
#define WORLD_PROF_NOW() world_now_ns()
#else
#define WORLD_PROF_BEGIN(sc, ph) (void)0
#define WORLD_PROF_END(sc, ph) (void)0
#define WORLD_PROF_SPLIT(sc, ph, t0) (void)(t0)
#define WORLD_PROF_NOW() 0ull
#endif

/* ---- route window ---- */

/* Source, plane and the summed collision revisions of the regions the route window covers. Revisions only
   grow, so the sum moves on any edit; an unedited window is the same in every world over that static map. */
static inline uint64_t world_route_window(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    const uint32_t half = OSRS_ROUTE_WINDOW_MAX / 2;
    uint64_t revs = 0;
    for (uint32_t rx = (x - half) >> 6; rx <= (x + half - 1) >> 6; rx++)
        for (uint32_t ry = (y - half) >> 6; ry <= (y + half - 1) >> 6; ry++) {
            uint32_t r = (uint32_t)w->s->region_slot[(rx & 0xFF) << 8 | (ry & 0xFF)] << 2 | plane;
            revs += w->region_rev[r];
        }
    uint64_t ch = w->s->header ? w->s->header->content_hash : 0;
    uint64_t scope = (revs || !ch) ? (w->uid << 32) : ch;
    return world_mix64(world_mix64((uint64_t)osrs_world_pack_tile(x, y, plane) + scope) ^ revs) | 1;
}

#if defined(__AVX2__)
static inline void world_transpose_col128(const uint8_t* dst, unsigned __int128* planes) {
    __m256i v0 = _mm256_loadu_si256((const __m256i*)dst);
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(dst + 32));
    __m256i v2 = _mm256_loadu_si256((const __m256i*)(dst + 64));
    __m256i v3 = _mm256_loadu_si256((const __m256i*)(dst + 96));
    for (int b = 7; b >= 0; b--) {
        uint64_t lo = (uint64_t)(uint32_t)_mm256_movemask_epi8(v0) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(v1) << 32);
        uint64_t hi = (uint64_t)(uint32_t)_mm256_movemask_epi8(v2) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(v3) << 32);
        planes[b] = (unsigned __int128)lo | ((unsigned __int128)hi << 64);
        v0 = _mm256_add_epi8(v0, v0);
        v1 = _mm256_add_epi8(v1, v1);
        v2 = _mm256_add_epi8(v2, v2);
        v3 = _mm256_add_epi8(v3, v3);
    }
}

static inline void world_transpose_col64(const uint8_t* dst, uint64_t* planes) {
    __m256i v0 = _mm256_loadu_si256((const __m256i*)dst);
    __m256i v1 = _mm256_loadu_si256((const __m256i*)(dst + 32));
    for (int b = 7; b >= 0; b--) {
        planes[b] = (uint64_t)(uint32_t)_mm256_movemask_epi8(v0) | ((uint64_t)(uint32_t)_mm256_movemask_epi8(v1) << 32);
        v0 = _mm256_add_epi8(v0, v0);
        v1 = _mm256_add_epi8(v1, v1);
    }
}
#elif defined(__SSE2__)
static inline void world_transpose_col128(const uint8_t* dst, unsigned __int128* planes) {
    uint64_t lo[8] = {0}, hi[8] = {0};
    for (int k = 0; k < 4; k++) {
        __m128i v = _mm_loadu_si128((const __m128i*)(dst + k * 16));
        int sh = k * 16;
        for (int b = 7; b >= 0; b--) {
            lo[b] |= (uint64_t)(uint32_t)_mm_movemask_epi8(v) << sh;
            v = _mm_add_epi8(v, v);
        }
    }
    for (int k = 0; k < 4; k++) {
        __m128i v = _mm_loadu_si128((const __m128i*)(dst + 64 + k * 16));
        int sh = k * 16;
        for (int b = 7; b >= 0; b--) {
            hi[b] |= (uint64_t)(uint32_t)_mm_movemask_epi8(v) << sh;
            v = _mm_add_epi8(v, v);
        }
    }
    for (int b = 0; b < 8; b++) planes[b] = (unsigned __int128)lo[b] | ((unsigned __int128)hi[b] << 64);
}

static inline void world_transpose_col64(const uint8_t* dst, uint64_t* planes) {
    uint64_t lo[8] = {0};
    for (int k = 0; k < 4; k++) {
        __m128i v = _mm_loadu_si128((const __m128i*)(dst + k * 16));
        int sh = k * 16;
        for (int b = 7; b >= 0; b--) {
            lo[b] |= (uint64_t)(uint32_t)_mm_movemask_epi8(v) << sh;
            v = _mm_add_epi8(v, v);
        }
    }
    for (int b = 0; b < 8; b++) planes[b] = lo[b];
}
#elif defined(__aarch64__)
static inline uint64x2_t world_neon_t8x8(uint64x2_t x) {
    const uint64x2_t m1 = vdupq_n_u64(UINT64_C(0x00AA00AA00AA00AA));
    const uint64x2_t m2 = vdupq_n_u64(UINT64_C(0x0000CCCC0000CCCC));
    const uint64x2_t m3 = vdupq_n_u64(UINT64_C(0x00000000F0F0F0F0));
    uint64x2_t t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 7)), m1);
    x = veorq_u64(veorq_u64(x, t), vshlq_n_u64(t, 7));
    t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 14)), m2);
    x = veorq_u64(veorq_u64(x, t), vshlq_n_u64(t, 14));
    t = vandq_u64(veorq_u64(x, vshrq_n_u64(x, 28)), m3);
    return veorq_u64(veorq_u64(x, t), vshlq_n_u64(t, 28));
}

static inline void world_transpose_col128(const uint8_t* dst, unsigned __int128* planes) {
    uint8x16_t r[8];
    for (int k = 0; k < 8; k++) {
        uint64x1_t lo = vld1_u64((const uint64_t*)(dst + k * 8));
        uint64x1_t hi = vld1_u64((const uint64_t*)(dst + 64 + k * 8));
        r[k] = vreinterpretq_u8_u64(world_neon_t8x8(vcombine_u64(lo, hi)));
    }
    uint8x16_t a0 = vtrn1q_u8(r[0], r[1]), a1 = vtrn2q_u8(r[0], r[1]);
    uint8x16_t a2 = vtrn1q_u8(r[2], r[3]), a3 = vtrn2q_u8(r[2], r[3]);
    uint8x16_t a4 = vtrn1q_u8(r[4], r[5]), a5 = vtrn2q_u8(r[4], r[5]);
    uint8x16_t a6 = vtrn1q_u8(r[6], r[7]), a7 = vtrn2q_u8(r[6], r[7]);
    uint16x8_t b0 = vtrn1q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2));
    uint16x8_t b2 = vtrn2q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2));
    uint16x8_t b1 = vtrn1q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3));
    uint16x8_t b3 = vtrn2q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3));
    uint16x8_t b4 = vtrn1q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6));
    uint16x8_t b6 = vtrn2q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6));
    uint16x8_t b5 = vtrn1q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7));
    uint16x8_t b7 = vtrn2q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7));
    vst1q_u32((uint32_t*)&planes[0], vtrn1q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b4)));
    vst1q_u32((uint32_t*)&planes[4], vtrn2q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b4)));
    vst1q_u32((uint32_t*)&planes[1], vtrn1q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b5)));
    vst1q_u32((uint32_t*)&planes[5], vtrn2q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b5)));
    vst1q_u32((uint32_t*)&planes[2], vtrn1q_u32(vreinterpretq_u32_u16(b2), vreinterpretq_u32_u16(b6)));
    vst1q_u32((uint32_t*)&planes[6], vtrn2q_u32(vreinterpretq_u32_u16(b2), vreinterpretq_u32_u16(b6)));
    vst1q_u32((uint32_t*)&planes[3], vtrn1q_u32(vreinterpretq_u32_u16(b3), vreinterpretq_u32_u16(b7)));
    vst1q_u32((uint32_t*)&planes[7], vtrn2q_u32(vreinterpretq_u32_u16(b3), vreinterpretq_u32_u16(b7)));
}

static inline void world_transpose_col64(const uint8_t* dst, uint64_t* planes) {
    uint8x16_t r0 = vreinterpretq_u8_u64(world_neon_t8x8(vld1q_u64((const uint64_t*)(dst + 0))));
    uint8x16_t r1 = vreinterpretq_u8_u64(world_neon_t8x8(vld1q_u64((const uint64_t*)(dst + 16))));
    uint8x16_t r2 = vreinterpretq_u8_u64(world_neon_t8x8(vld1q_u64((const uint64_t*)(dst + 32))));
    uint8x16_t r3 = vreinterpretq_u8_u64(world_neon_t8x8(vld1q_u64((const uint64_t*)(dst + 48))));
    uint8x8_t c0 = vget_low_u8(r0), c1 = vget_high_u8(r0);
    uint8x8_t c2 = vget_low_u8(r1), c3 = vget_high_u8(r1);
    uint8x8_t c4 = vget_low_u8(r2), c5 = vget_high_u8(r2);
    uint8x8_t c6 = vget_low_u8(r3), c7 = vget_high_u8(r3);
    uint16x4_t a0 = vreinterpret_u16_u8(vzip1_u8(c0, c1)), a4 = vreinterpret_u16_u8(vzip2_u8(c0, c1));
    uint16x4_t a1 = vreinterpret_u16_u8(vzip1_u8(c2, c3)), a5 = vreinterpret_u16_u8(vzip2_u8(c2, c3));
    uint16x4_t a2 = vreinterpret_u16_u8(vzip1_u8(c4, c5)), a6 = vreinterpret_u16_u8(vzip2_u8(c4, c5));
    uint16x4_t a3 = vreinterpret_u16_u8(vzip1_u8(c6, c7)), a7 = vreinterpret_u16_u8(vzip2_u8(c6, c7));
    uint32x2_t b0 = vreinterpret_u32_u16(vzip1_u16(a0, a1)), b1 = vreinterpret_u32_u16(vzip2_u16(a0, a1));
    uint32x2_t b2 = vreinterpret_u32_u16(vzip1_u16(a2, a3)), b3 = vreinterpret_u32_u16(vzip2_u16(a2, a3));
    uint32x2_t b4 = vreinterpret_u32_u16(vzip1_u16(a4, a5)), b5 = vreinterpret_u32_u16(vzip2_u16(a4, a5));
    uint32x2_t b6 = vreinterpret_u32_u16(vzip1_u16(a6, a7)), b7 = vreinterpret_u32_u16(vzip2_u16(a6, a7));
    vst1q_u32((uint32_t*)&planes[0], vcombine_u32(vzip1_u32(b0, b2), vzip2_u32(b0, b2)));
    vst1q_u32((uint32_t*)&planes[2], vcombine_u32(vzip1_u32(b1, b3), vzip2_u32(b1, b3)));
    vst1q_u32((uint32_t*)&planes[4], vcombine_u32(vzip1_u32(b4, b6), vzip2_u32(b4, b6)));
    vst1q_u32((uint32_t*)&planes[6], vcombine_u32(vzip1_u32(b5, b7), vzip2_u32(b5, b7)));
}
#else
static inline uint64_t world_transpose8x8(uint64_t x) {
    uint64_t t = (x ^ (x >> 7)) & UINT64_C(0x00AA00AA00AA00AA);
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & UINT64_C(0x0000CCCC0000CCCC);
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & UINT64_C(0x00000000F0F0F0F0);
    x ^= t ^ (t << 28);
    return x;
}

static inline void world_transpose_col128(const uint8_t* dst, unsigned __int128* planes) {
    uint64_t lo[8] = {0}, hi[8] = {0};
    for (int k = 0; k < 8; k++) {
        uint64_t v;
        memcpy(&v, dst + k * 8, 8);
        uint64_t tr = world_transpose8x8(v);
        int sh = k * 8;
        lo[0] |= (tr & 0xFFu) << sh;
        lo[1] |= ((tr >> 8) & 0xFFu) << sh;
        lo[2] |= ((tr >> 16) & 0xFFu) << sh;
        lo[3] |= ((tr >> 24) & 0xFFu) << sh;
        lo[4] |= ((tr >> 32) & 0xFFu) << sh;
        lo[5] |= ((tr >> 40) & 0xFFu) << sh;
        lo[6] |= ((tr >> 48) & 0xFFu) << sh;
        lo[7] |= (tr >> 56) << sh;
    }
    for (int k = 0; k < 8; k++) {
        uint64_t v;
        memcpy(&v, dst + 64 + k * 8, 8);
        uint64_t tr = world_transpose8x8(v);
        int sh = k * 8;
        hi[0] |= (tr & 0xFFu) << sh;
        hi[1] |= ((tr >> 8) & 0xFFu) << sh;
        hi[2] |= ((tr >> 16) & 0xFFu) << sh;
        hi[3] |= ((tr >> 24) & 0xFFu) << sh;
        hi[4] |= ((tr >> 32) & 0xFFu) << sh;
        hi[5] |= ((tr >> 40) & 0xFFu) << sh;
        hi[6] |= ((tr >> 48) & 0xFFu) << sh;
        hi[7] |= (tr >> 56) << sh;
    }
    for (int b = 0; b < 8; b++) planes[b] = (unsigned __int128)lo[b] | ((unsigned __int128)hi[b] << 64);
}

static inline void world_transpose_col64(const uint8_t* dst, uint64_t* planes) {
    uint64_t lo[8] = {0};
    for (int k = 0; k < 8; k++) {
        uint64_t v;
        memcpy(&v, dst + k * 8, 8);
        uint64_t tr = world_transpose8x8(v);
        int sh = k * 8;
        lo[0] |= (tr & 0xFFu) << sh;
        lo[1] |= ((tr >> 8) & 0xFFu) << sh;
        lo[2] |= ((tr >> 16) & 0xFFu) << sh;
        lo[3] |= ((tr >> 24) & 0xFFu) << sh;
        lo[4] |= ((tr >> 32) & 0xFFu) << sh;
        lo[5] |= ((tr >> 40) & 0xFFu) << sh;
        lo[6] |= ((tr >> 48) & 0xFFu) << sh;
        lo[7] |= (tr >> 56) << sh;
    }
    for (int b = 0; b < 8; b++) planes[b] = lo[b];
}
#endif

/** Gathers the edge-clipped step masks of local columns [c0, c1] missing from cols into step. If planes != NULL,
    also transposes columns missing from plane_cols into planes. Returns the count of step columns gathered. */
static inline int world_window_columns(const World* w, uint8_t* step, unsigned __int128* planes, uint64_t cols[2], uint64_t plane_cols[2],
                                       uint32_t x, uint32_t y, uint32_t plane, int c0, int c1) {
    enum { SIZE = OSRS_ROUTE_WINDOW_MAX, ZONES = OSRS_ROUTE_WINDOW_MAX / 8 + 1 };
    uint32_t ox = x - SIZE / 2, oy = y - SIZE / 2, zy0 = oy >> 3, off = oy & 7, zone_x = WORLD_NONE32;
    const uint8_t* steps[ZONES];
    int n = 0, sh_r = (int)(off * 8), sh_l = 64 - sh_r;
    for (int lx = c0; lx <= c1; lx++) {
        uint64_t bit = 1ull << (lx & 63);
        int wi = lx >> 6;
        int need_step = (cols[wi] & bit) == 0;
        int need_plane = planes && (plane_cols[wi] & bit) == 0;
        if (!need_step && !need_plane) continue;
        uint8_t* dst = step + (size_t)lx * SIZE;
        if (need_step) {
            cols[wi] |= bit;
            n++;
            uint32_t tx = ox + (uint32_t)lx, col = (tx & 7) << 3;
            if (tx >> 3 != zone_x) {
                zone_x = tx >> 3;
                uint32_t rx = zone_x >> 3, cur_ry = WORLD_NONE32, r_base = 0;
                uint16_t r_ov = 0;
                for (int j = 0; j < ZONES; j++) {
                    uint32_t zy = zy0 + (uint32_t)j, ry = zy >> 3;
                    if (ry != cur_ry) {
                        cur_ry = ry;
                        uint32_t r = (uint32_t)w->s->region_slot[(rx & 0xFF) << 8 | (ry & 0xFF)] << 2 | plane;
                        r_base = r << 6 | ((zone_x & 7) << 3);
                        r_ov = w->region_overlays[r];
                    }
                    uint32_t z = r_base | (zy & 7);
                    if (r_ov) {
                        const WorldZone* wz = world_zone_find(w, z);
                        steps[j] = wz && wz->overlay != WORLD_NONE16 ? w->overlays[wz->overlay].step : osrs_world_zone_steps(w->s, z);
                    } else {
                        steps[j] = osrs_world_zone_steps(w->s, z);
                    }
                }
            }
            uint64_t edge64 = (uint64_t)(uint8_t)~((lx == 0 ? 0x29u : 0u) | (lx == SIZE - 1 ? 0x94u : 0u)) * UINT64_C(0x0101010101010101);
            uint64_t col_w[16];
            if (off) {
                uint64_t v0;
                memcpy(&v0, steps[0] + col, 8);
                for (int k = 0; k < 16; k++) {
                    uint64_t v1;
                    memcpy(&v1, steps[k + 1] + col, 8);
                    col_w[k] = ((v0 >> sh_r) | (v1 << sh_l)) & edge64;
                    v0 = v1;
                }
            } else {
                for (int k = 0; k < 16; k++) {
                    uint64_t v;
                    memcpy(&v, steps[k] + col, 8);
                    col_w[k] = v & edge64;
                }
            }
            col_w[0] &= ~UINT64_C(0x07);
            col_w[15] &= ~(UINT64_C(0xE0) << 56);
            memcpy(dst, col_w, 128);
            if (need_plane) {
                plane_cols[wi] |= bit;
                world_transpose_col128((const uint8_t*)col_w, planes + (size_t)lx * 8);
            }
        } else if (need_plane) {
            plane_cols[wi] |= bit;
            world_transpose_col128(dst, planes + (size_t)lx * 8);
        }
    }
    return n;
}

/** Points the scratch grid at the slot of key, claiming the oldest slot on a miss. Returns the slot. */
static inline int world_window_select(WorldScratch* sc, uint32_t x, uint32_t y, uint64_t key) {
    int slot = 0;
    while (slot < WORLD_WINDOW_SLOTS && sc->window_keys[slot] != key) slot++;
    if (slot == WORLD_WINDOW_SLOTS) {
        slot = (int)(sc->window_next++ % WORLD_WINDOW_SLOTS);
        sc->window_keys[slot] = key;
        sc->window_cols[slot][0] = sc->window_cols[slot][1] = 0;
        sc->window_plane_cols[slot][0] = sc->window_plane_cols[slot][1] = 0;
    }
    sc->grid = (OsrsStepGrid){
        .origin_x = (int)(x - OSRS_ROUTE_WINDOW_MAX / 2), .origin_y = (int)(y - OSRS_ROUTE_WINDOW_MAX / 2), .width = OSRS_ROUTE_WINDOW_MAX,
        .height = OSRS_ROUTE_WINDOW_MAX, .tile_count = WORLD_WINDOW_TILES, .max_footprint_size = 1, .revision = key, .flags = sc->flags,
        .footprint_blocked = {sc->blocked}, .step_masks = {sc->step1[slot]}, .los_topology = NULL,
    };
    return slot;
}

/** Flags and floor blocks of the window tiles in [x0, x1] x [y0, y1]. */
static inline void world_window_patch(const World* w, WorldScratch* sc, int x0, int y0, int x1, int y1, uint32_t plane) {
    const OsrsStepGrid* g = &sc->grid;
    if (x0 < g->origin_x) x0 = g->origin_x;
    if (y0 < g->origin_y) y0 = g->origin_y;
    if (x1 >= g->origin_x + g->width) x1 = g->origin_x + g->width - 1;
    if (y1 >= g->origin_y + g->height) y1 = g->origin_y + g->height - 1;
    for (int x = x0; x <= x1; x++)
        for (int y = y0, i = osrs_step_grid_index(g, x, y0); y <= y1;) {
            const uint32_t* line = world_zone_flag_line(w, osrs_world_zone(w->s, (uint32_t)x, (uint32_t)y, plane)) +
                                   osrs_world_zone_tile((uint32_t)x, (uint32_t)y);
            int run = 8 - (y & 7) < y1 - y + 1 ? 8 - (y & 7) : y1 - y + 1;
            for (int k = 0; k < run; k++, i++) {
                sc->flags[i] = line[k];
                sc->blocked[i] = (line[k] & OSRS_WORLD_FLOOR_BLOCKED) != 0;
            }
            y += run;
        }
}

static inline int world_bridge_node(WorldReachBridge* b, uint8_t* parent, uint32_t id, int* added) {
    for (uint32_t i = 0; i < b->n; i++)
        if (b->id[i] == id) {
            *added = 0;
            return (int)i;
        }
    if (b->n == WORLD_BRIDGE_CAP) {
        b->overflow = 1;
        return -1;
    }
    uint8_t idx = b->n++;
    b->id[idx] = id;
    parent[idx] = idx;
    if (id & 0x80000000u) b->zero_n++;
    *added = 1;
    return (int)idx;
}

static inline uint8_t world_bridge_find(uint8_t* parent, uint8_t i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

static inline void world_bridge_union(uint8_t* parent, int a, int c) {
    uint8_t ra = world_bridge_find(parent, (uint8_t)a), rc = world_bridge_find(parent, (uint8_t)c);
    if (ra != rc) parent[ra > rc ? ra : rc] = ra < rc ? ra : rc;
}

static inline const WorldRegionBridge* world_region_bridge_get(const World* w, WorldScratch* sc, uint32_t r, uint32_t rev, uint32_t plane) {
    uint64_t h = world_mix64(w->uid ^ ((uint64_t)r | ((uint64_t)rev << 32)));
    WorldRegionBridge* rb = &sc->region_bridges[h & (WORLD_REGION_BRIDGE_SLOTS - 1)];
    if (rb->uid == w->uid && rb->r == r && rb->rev == rev) return rb;
    rb->uid = w->uid, rb->r = r, rb->rev = rev, rb->n = 0, rb->overflow = 0;
    const OsrsWorldReachMap* baked = &w->reach->baked;
    uint32_t rem = w->region_extra[r];
    for (uint32_t k = 0; k < 64 && rem && !rb->overflow; k++) {
        uint32_t z = r << 6 | k;
        const WorldOverlay* o = world_overlay_find(w, z);
        if (!o || !o->extra) continue;
        rem--;
        const uint8_t* baked_st = osrs_world_zone_steps(w->s, z);
        uint32_t origin = world_zone_tile_packed(w->s, z, 0);
        uint32_t ox = osrs_world_tile_x(origin), oy = osrs_world_tile_y(origin);
        for (uint32_t w8 = 0; w8 < 8 && !rb->overflow; w8++) {
            uint64_t o64, b64;
            memcpy(&o64, o->step + w8 * 8, 8);
            memcpy(&b64, baked_st + w8 * 8, 8);
            uint64_t diff = o64 & ~b64;
            if (!diff) continue;
            uint32_t ux = ox + w8;
            for (uint32_t ty = 0; ty < 8 && !rb->overflow; ty++) {
                uint8_t added_bits = (uint8_t)(diff >> (ty * 8));
                if (!added_bits) continue;
                uint32_t uy = oy + ty;
                uint32_t cu = osrs_world_reach_comp(baked, w->s, ux, uy, plane);
                uint32_t uid_u = cu ? cu : (0x80000000u | osrs_world_pack_tile(ux, uy, plane));
                for (uint32_t m = added_bits; m; m &= m - 1) {
                    int d = __builtin_ctz(m);
                    uint32_t vx = ux + (uint32_t)OSRS_WORLD_STEP_DX[d], vy = uy + (uint32_t)OSRS_WORLD_STEP_DY[d];
                    uint32_t cv = osrs_world_reach_comp(baked, w->s, vx, vy, plane);
                    uint32_t uid_v = cv ? cv : (0x80000000u | osrs_world_pack_tile(vx, vy, plane));
                    if (uid_u == uid_v) continue;
                    uint32_t a = uid_u < uid_v ? uid_u : uid_v, c = uid_u < uid_v ? uid_v : uid_u;
                    int dup = 0;
                    for (uint32_t j = 0; j < rb->n; j++)
                        if (rb->u[j] == a && rb->v[j] == c) {
                            dup = 1;
                            break;
                        }
                    if (dup) continue;
                    if (rb->n == WORLD_REGION_BRIDGE_EDGES) {
                        rb->overflow = 1;
                        break;
                    }
                    rb->u[rb->n] = a;
                    rb->v[rb->n] = c;
                    rb->n++;
                }
            }
        }
    }
    return rb;
}

static inline const WorldReachBridge* world_bridge_get(const World* w, WorldScratch* sc, const uint32_t extra_r[9], const uint32_t extra_rev[9],
                                                       int extra_n, uint32_t plane) {
    uint64_t h = world_mix64(w->uid ^ ((uint64_t)plane << 32) ^ (uint64_t)extra_n);
    for (int i = 0; i < extra_n; i++) h = world_mix64(h ^ ((uint64_t)extra_r[i] | (uint64_t)extra_rev[i] << 32));
    h |= 1;
    WorldReachBridge* b = &sc->bridges[h & (WORLD_BRIDGE_SLOTS - 1)];
    if (b->key == h && b->uid == w->uid && b->extra_n == (uint8_t)extra_n) {
        int match = 1;
        for (int i = 0; i < extra_n && match; i++) match = b->extra_r[i] == extra_r[i] && b->extra_rev[i] == extra_rev[i];
        if (match) return b->overflow ? NULL : b;
    }
    b->uid = w->uid, b->key = h, b->extra_n = (uint8_t)extra_n;
    for (int i = 0; i < extra_n; i++) b->extra_r[i] = extra_r[i], b->extra_rev[i] = extra_rev[i];
    b->overflow = 0, b->n = 0, b->zero_n = 0;
    uint8_t parent[WORLD_BRIDGE_CAP];
    uint32_t zq[WORLD_BRIDGE_CAP];
    int zhead = 0, ztail = 0;
    const OsrsWorldReachMap* baked = &w->reach->baked;
    for (int ei = 0; ei < extra_n && !b->overflow; ei++) {
        const WorldRegionBridge* rb = world_region_bridge_get(w, sc, extra_r[ei], extra_rev[ei], plane);
        if (rb->overflow) {
            b->overflow = 1;
            break;
        }
        for (uint32_t j = 0; j < rb->n && !b->overflow; j++) {
            uint32_t uid_u = rb->u[j], uid_v = rb->v[j];
            int unew = 0, ia = world_bridge_node(b, parent, uid_u, &unew);
            if (ia < 0) break;
            if ((uid_u & 0x80000000u) && unew) zq[ztail++] = uid_u & ~0x80000000u;
            int vnew = 0, ib = world_bridge_node(b, parent, uid_v, &vnew);
            if (ib < 0) break;
            world_bridge_union(parent, ia, ib);
            if ((uid_v & 0x80000000u) && vnew) zq[ztail++] = uid_v & ~0x80000000u;
        }
    }
    while (zhead < ztail && !b->overflow) {
        uint32_t p = zq[zhead++];
        uint32_t px = osrs_world_tile_x(p), py = osrs_world_tile_y(p);
        int tmp = 0, ia = world_bridge_node(b, parent, 0x80000000u | p, &tmp);
        if (ia < 0) break;
        uint8_t st = world_step_mask(w, px, py, plane);
        for (uint32_t m = st; m; m &= m - 1) {
            int d = __builtin_ctz(m);
            uint32_t qx = px + (uint32_t)OSRS_WORLD_STEP_DX[d], qy = py + (uint32_t)OSRS_WORLD_STEP_DY[d];
            uint32_t cq = osrs_world_reach_comp(baked, w->s, qx, qy, plane);
            uint32_t qp = osrs_world_pack_tile(qx, qy, plane);
            int qnew = 0, ib = world_bridge_node(b, parent, cq ? cq : (0x80000000u | qp), &qnew);
            if (ib < 0) break;
            world_bridge_union(parent, ia, ib);
            if (!cq && qnew) zq[ztail++] = qp;
        }
    }
    if (b->overflow) return NULL;
    for (uint32_t i = 0; i < b->n; i++) b->root[i] = b->id[world_bridge_find(parent, (uint8_t)i)];
    return b;
}

/* Per solve component lookup cache and window cover state. */
typedef struct {
    const OsrsWorldReachMap* map;
    const WorldReachBridge* bridge;
    const OsrsWorldStatic* s;
    uint32_t plane, zone, uniform, last_comp, last_root;
    uint64_t enterable;
    const uint32_t* line;
    const World* w;
    WorldScratch* sc;
    uint32_t x, y;
    int slot;
} WorldRouteComponents;

static inline uint32_t world_bridge_resolve(WorldRouteComponents* c, uint32_t comp) {
    const WorldReachBridge* b = c->bridge;
    if (!b) return comp;
    if (comp == c->last_comp) return c->last_root;
    uint32_t root = comp;
    for (uint32_t i = 0; i < b->n; i++)
        if (b->id[i] == comp) {
            root = b->root[i];
            break;
        }
    c->last_comp = comp;
    c->last_root = root;
    return root;
}

/** encounter_route_cover_fn of a world window: checks plane_cols bitmask in O(1), aligns uncovered ranges to 8-col zone boundaries. */
static inline void world_route_cover(const void* ctx, int c0, int c1) {
    WorldRouteComponents* c = (WorldRouteComponents*)ctx;
    uint64_t* pcols = c->sc->window_plane_cols[c->slot];
    uint64_t m0 = c0 < 64 ? ((c1 >= 63 ? ~0ull : (1ull << (c1 + 1)) - 1) & (~0ull << c0)) : 0;
    uint64_t m1 = c1 >= 64 ? ((c1 == 127 ? ~0ull : (1ull << (c1 - 63)) - 1) & (~0ull << (c0 > 64 ? c0 - 64 : 0))) : 0;
    uint64_t miss0 = m0 & ~pcols[0], miss1 = m1 & ~pcols[1];
    if (!(miss0 | miss1)) return;
    int first = miss0 ? __builtin_ctzll(miss0) : 64 + __builtin_ctzll(miss1);
    int last = miss1 ? 127 - __builtin_clzll(miss1) : 63 - __builtin_clzll(miss0);
    uint32_t ox = c->x - OSRS_ROUTE_WINDOW_MAX / 2;
    int g0 = first - (int)((ox + (uint32_t)first) & 7u);
    if (g0 < 0) g0 = 0;
    int g1 = last + (int)(7u - ((ox + (uint32_t)last) & 7u));
    if (g1 >= OSRS_ROUTE_WINDOW_MAX) g1 = OSRS_ROUTE_WINDOW_MAX - 1;
    c->sc->gather_cols += (uint64_t)world_window_columns(c->w, c->sc->step1[c->slot], c->sc->step_planes[c->slot],
                                                         c->sc->window_cols[c->slot], pcols, c->x, c->y, c->plane, g0, g1);
}

static inline uint32_t world_route_component(const void* ctx, int x, int y) {
    WorldRouteComponents* c = (WorldRouteComponents*)ctx;
    uint32_t zone = osrs_world_zone(c->s, (uint32_t)x, (uint32_t)y, c->plane), tile = osrs_world_zone_tile((uint32_t)x, (uint32_t)y);
    if (zone != c->zone) {
        uint32_t ref = c->map->zone_ref[zone];
        c->zone = zone;
        c->enterable = c->map->enterable[zone];
        c->uniform = ref & OSRS_WORLD_REACH_UNIFORM ? ref & ~OSRS_WORLD_REACH_UNIFORM : 0;
        c->line = ref & OSRS_WORLD_REACH_UNIFORM ? NULL : c->map->pool + ((size_t)ref << 6);
    }
    uint32_t comp = !(c->enterable >> tile & 1) ? 0 : (c->line ? c->line[tile] : c->uniform);
    const WorldReachBridge* b = c->bridge;
    if (!b) return comp;
    if (!comp) {
        if (!b->zero_n) return 0;
        uint32_t id = 0x80000000u | osrs_world_pack_tile((uint32_t)x, (uint32_t)y, c->plane);
        for (uint32_t i = 0; i < b->n; i++)
            if (b->id[i] == id) return b->root[i];
        return 0;
    }
    return world_bridge_resolve(c, comp);
}

static inline void world_route_comp_mask(const void* ctx, int x0, int y0, int x1, int y1, uint32_t comp, int origin_x, int origin_y,
                                         unsigned __int128* out) {
    WorldRouteComponents* c = (WorldRouteComponents*)ctx;
    const OsrsWorldReachMap* map = c->map;
    uint32_t zx0 = (uint32_t)x0 >> 3, zx1 = (uint32_t)x1 >> 3, zy0 = (uint32_t)y0 >> 3, zy1 = (uint32_t)y1 >> 3;
    for (uint32_t zx = zx0; zx <= zx1; zx++) {
        int wx0 = (int)(zx << 3);
        int ix0 = wx0 > x0 ? wx0 : x0, ix1 = wx0 + 7 < x1 ? wx0 + 7 : x1;
        for (uint32_t zy = zy0; zy <= zy1; zy++) {
            uint32_t zone = osrs_world_zone(c->s, zx << 3, zy << 3, c->plane);
            uint64_t ent = map->enterable[zone];
            if (!ent) continue;
            int wy0 = (int)(zy << 3);
            int iy0 = wy0 > y0 ? wy0 : y0, iy1 = wy0 + 7 < y1 ? wy0 + 7 : y1;
            uint8_t yclip = (uint8_t)(((1u << (iy1 - iy0 + 1)) - 1u) << (iy0 & 7));
            uint32_t ref = map->zone_ref[zone];
            if (ref & OSRS_WORLD_REACH_UNIFORM) {
                if (world_bridge_resolve(c, ref & ~OSRS_WORLD_REACH_UNIFORM) != comp) continue;
                int ylo = iy0 & 7, ysh = iy0 - origin_y;
                for (int tx = ix0; tx <= ix1; tx++) {
                    uint8_t cb = (uint8_t)((ent >> ((tx & 7) << 3)) & yclip);
                    if (cb) out[tx - origin_x] |= (unsigned __int128)(cb >> ylo) << ysh;
                }
            } else {
                const uint32_t* line = map->pool + ((size_t)ref << 6);
                for (int tx = ix0; tx <= ix1; tx++) {
                    uint32_t col_off = (uint32_t)(tx & 7) << 3;
                    uint8_t cb = (uint8_t)((ent >> col_off) & yclip);
                    if (!cb) continue;
                    unsigned __int128 col_out = 0;
                    for (uint32_t m = cb; m; m &= m - 1) {
                        int ty = __builtin_ctz(m);
                        if (world_bridge_resolve(c, line[col_off | (uint32_t)ty]) == comp)
                            col_out |= (unsigned __int128)1 << (wy0 + ty - origin_y);
                    }
                    out[tx - origin_x] |= col_out;
                }
            }
        }
    }
    const WorldReachBridge* b = c->bridge;
    if (b && b->zero_n)
        for (uint32_t i = 0; i < b->n; i++)
            if ((b->id[i] & 0x80000000u) && b->root[i] == comp) {
                uint32_t p = b->id[i] & ~0x80000000u;
                int px = (int)osrs_world_tile_x(p), py = (int)osrs_world_tile_y(p);
                if (px >= x0 && px <= x1 && py >= y0 && py <= y1 && osrs_world_tile_plane(p) == c->plane)
                    out[px - origin_x] |= (unsigned __int128)1 << (py - origin_y);
            }
}

typedef struct {
    const World* w;
    WorldStripCache* cache;
    uint32_t ox, zy0, plane;
    uint8_t zx_valid;
    const uint8_t* zx_steps[8][8];
} WorldStrip64;

static inline void world_strip64_cover(const void* ctx, int c0, int c1) {
    WorldStrip64* c = (WorldStrip64*)ctx;
    uint64_t mask = (c1 == 63 ? ~0ull : (1ull << (c1 + 1)) - 1) & (~0ull << c0);
    uint64_t miss = mask & ~c->cache->gathered;
    if (!miss) return;
    c->cache->gathered |= miss;
    const World* w = c->w;
    uint32_t ox = c->ox, zy0 = c->zy0, plane = c->plane;
    while (miss) {
        int lx = __builtin_ctzll(miss);
        miss &= miss - 1;
        int zslot = lx >> 3;
        uint32_t col = ((uint32_t)lx & 7u) << 3;
        if (!(c->zx_valid & (1u << zslot))) {
            c->zx_valid |= (uint8_t)(1u << zslot);
            uint32_t zx = (ox >> 3) + (uint32_t)zslot;
            uint32_t rx = zx >> 3, cur_ry = WORLD_NONE32, r_base = 0;
            uint16_t r_ov = 0;
            for (int j = 0; j < 8; j++) {
                uint32_t zy = zy0 + (uint32_t)j, ry = zy >> 3;
                if (ry != cur_ry) {
                    cur_ry = ry;
                    uint32_t r = (uint32_t)w->s->region_slot[(rx & 0xFF) << 8 | (ry & 0xFF)] << 2 | plane;
                    r_base = r << 6 | ((zx & 7) << 3);
                    r_ov = w->region_overlays[r];
                }
                uint32_t z = r_base | (zy & 7);
                if (r_ov) {
                    const WorldZone* wz = world_zone_find(w, z);
                    c->zx_steps[zslot][j] = wz && wz->overlay != WORLD_NONE16 ? w->overlays[wz->overlay].step : osrs_world_zone_steps(w->s, z);
                } else {
                    c->zx_steps[zslot][j] = osrs_world_zone_steps(w->s, z);
                }
            }
        }
        const uint8_t* const* steps = c->zx_steps[zslot];
        uint64_t col_w[8];
        for (int k = 0; k < 8; k++) memcpy(&col_w[k], steps[k] + col, 8);
        world_transpose_col64((const uint8_t*)col_w, c->cache->planes + ((size_t)lx << 3));
    }
}

/* Nearby solves share a zone-aligned strip. Its four corners cover every touched 64-tile region; counting a
   region twice is harmless because its revision only increases. Keep overlay pointers local to this solve. */
static inline int world_try_strip64(const World* w, WorldScratch* sc, const EncounterRouteInput* in, uint32_t plane,
                                    int ox, int oy, const uint64_t* cols, int first, int last,
                                    const uint16_t* fallback, int count, EncounterRouteResult* result) {
    uint64_t origin = (uint64_t)(uint32_t)ox << 32 | (uint32_t)oy | plane;
    WorldStripCache* cache = &sc->strips[world_mix64(origin) & (WORLD_STRIP_SLOTS - 1)];
    uint64_t revs = 0;
    for (int dx = 0; dx <= 63; dx += 63)
        for (int dy = 0; dy <= 63; dy += 63)
            revs += w->region_rev[osrs_world_zone(w->s, (uint32_t)(ox + dx), (uint32_t)(oy + dy), plane) >> 6];
    if (cache->origin != origin || cache->uid != w->uid || cache->revs != revs) {
        cache->origin = origin, cache->uid = w->uid, cache->revs = revs, cache->gathered = 0;
    }
    WorldStrip64 strip = {.w = w, .cache = cache, .ox = (uint32_t)ox, .zy0 = (uint32_t)oy >> 3, .plane = plane};
    return osrs_route_try_strip64(in, sc->route, cache->planes, world_strip64_cover, &strip, ox, oy, cols, first, last,
                                  fallback, count, result);
}

static inline uint8_t world_step_bit(int dx, int dy) {
    int bit = (dy + 1) * 3 + (dx + 1);
    return (uint8_t)(1u << (bit - (bit > 4)));
}

/** Direct straight-line route attempt reading world_flags / world_step_mask directly without gathering any 128-tile window columns.
    When target_cols != NULL, also collects valid target tiles in local 64x64 coordinates (origin ox64, oy64) for strip64 fallback. */
static inline int world_try_direct(const World* w, uint32_t plane, const EncounterRouteInput* input, EncounterRouteResult* result,
                                   int ox64, int oy64, uint64_t* target_cols, int* tmin_x_out, int* tmax_x_out) {
    int sx = input->source_x, sy = input->source_y;
    int tmin_x = 64, tmax_x = -1;
    int dest_x = INT_MIN, dest_y = INT_MIN;
    if (input->target_kind == ENCOUNTER_ROUTE_TARGET_TILE) {
        if (input->target_size != 1) return 0;
        dest_x = input->target_x, dest_y = input->target_y;
        if (target_cols) {
            int lx = dest_x - ox64, ly = dest_y - oy64;
            target_cols[lx] = 1ull << ly;
            tmin_x = tmax_x = lx;
        }
    } else if (input->target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH) {
        if (osrs_reach_size1(world_flags(w, (uint32_t)sx, (uint32_t)sy, plane), sx, sy, input->target_x, input->target_y, &input->loc)) {
            dest_x = sx, dest_y = sy;
        } else {
            int max_x = input->target_x + osrs_reach_rotated_width(&input->loc);
            int max_y = input->target_y + osrs_reach_rotated_length(&input->loc);
            if (target_cols) {
                int lx0 = input->target_x - 1 - ox64, lx1 = max_x - ox64;
                for (int lx = lx0; lx <= lx1; lx++) target_cols[lx] = 0;
            }
            uint32_t fz = WORLD_NONE32;
            const uint32_t* fl = NULL;
            for (int x = input->target_x - 1; x <= max_x; x++)
                for (int y = input->target_y - 1; y <= max_y; y++) {
                    uint32_t z = osrs_world_zone(w->s, (uint32_t)x, (uint32_t)y, plane);
                    if (z != fz) fz = z, fl = world_zone_flag_line(w, z);
                    uint32_t f = fl[osrs_world_zone_tile((uint32_t)x, (uint32_t)y)];
                    if ((x != sx || y != sy) && (f & OSRS_WORLD_FLOOR_BLOCKED)) continue;
                    if (!osrs_reach_size1(f, x, y, input->target_x, input->target_y, &input->loc)) continue;
                    if (target_cols) {
                        int lx = x - ox64, ly = y - oy64;
                        target_cols[lx] |= 1ull << ly;
                        if (lx < tmin_x) tmin_x = lx;
                        if (lx > tmax_x) tmax_x = lx;
                    }
                    if (encounter_route_direct_candidate_before(input, x, y, dest_x, dest_y)) dest_x = x, dest_y = y;
                }
        }
    } else if (input->target_kind == ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY) {
        int tmax_wx = input->target_x + input->target_size - 1, tmax_wy = input->target_y + input->target_size - 1;
        if (target_cols) {
            int lx0 = input->target_x - 1 - ox64, lx1 = tmax_wx + 1 - ox64;
            for (int lx = lx0; lx <= lx1; lx++) target_cols[lx] = 0;
        }
        uint32_t fz = WORLD_NONE32;
        const uint32_t* fl = NULL;
        for (int y = input->target_y; y <= tmax_wy; y++) {
            int cx[2] = {input->target_x - 1, tmax_wx + 1};
            uint32_t wall[2] = {COLLISION_WALL_EAST, COLLISION_WALL_WEST};
            for (int i = 0; i < 2; i++) {
                uint32_t z = osrs_world_zone(w->s, (uint32_t)cx[i], (uint32_t)y, plane);
                if (z != fz) fz = z, fl = world_zone_flag_line(w, z);
                uint32_t f = fl[osrs_world_zone_tile((uint32_t)cx[i], (uint32_t)y)];
                if ((cx[i] != sx || y != sy) && (f & OSRS_WORLD_FLOOR_BLOCKED)) continue;
                if (f & wall[i]) continue;
                if (target_cols) {
                    int lx = cx[i] - ox64, ly = y - oy64;
                    target_cols[lx] |= 1ull << ly;
                    if (lx < tmin_x) tmin_x = lx;
                    if (lx > tmax_x) tmax_x = lx;
                }
                if (encounter_route_direct_candidate_before(input, cx[i], y, dest_x, dest_y)) dest_x = cx[i], dest_y = y;
            }
        }
        for (int x = input->target_x; x <= tmax_wx; x++) {
            int cy[2] = {input->target_y - 1, tmax_wy + 1};
            uint32_t wall[2] = {COLLISION_WALL_NORTH, COLLISION_WALL_SOUTH};
            for (int i = 0; i < 2; i++) {
                uint32_t z = osrs_world_zone(w->s, (uint32_t)x, (uint32_t)cy[i], plane);
                if (z != fz) fz = z, fl = world_zone_flag_line(w, z);
                uint32_t f = fl[osrs_world_zone_tile((uint32_t)x, (uint32_t)cy[i])];
                if ((x != sx || cy[i] != sy) && (f & OSRS_WORLD_FLOOR_BLOCKED)) continue;
                if (f & wall[i]) continue;
                if (target_cols) {
                    int lx = x - ox64, ly = cy[i] - oy64;
                    target_cols[lx] |= 1ull << ly;
                    if (lx < tmin_x) tmin_x = lx;
                    if (lx > tmax_x) tmax_x = lx;
                }
                if (encounter_route_direct_candidate_before(input, x, cy[i], dest_x, dest_y)) dest_x = x, dest_y = cy[i];
            }
        }
    } else {
        return 0;
    }
    if (target_cols) *tmin_x_out = tmin_x, *tmax_x_out = tmax_x;
    if (dest_x == INT_MIN) return 0;
    EncounterRouteLeg legs[2];
    encounter_route_direct_parts(input, dest_x, dest_y, legs);
    int cx = sx, cy = sy;
    uint32_t sz = WORLD_NONE32;
    const uint8_t* sl = NULL;
    for (int i = 0; i < 2; i++) {
        if (!legs[i].count) continue;
        int dx = legs[i].dx, dy = legs[i].dy;
        uint8_t bit = world_step_bit(dx, dy);
        for (int step = 0; step < legs[i].count; step++) {
            uint32_t z = osrs_world_zone(w->s, (uint32_t)cx, (uint32_t)cy, plane);
            if (z != sz) sz = z, sl = world_zone_step_line(w, z);
            if (!(sl[osrs_world_zone_tile((uint32_t)cx, (uint32_t)cy)] & bit)) return 0;
            cx += dx, cy += dy;
        }
    }
    memset(result, 0, sizeof(*result));
    return encounter_route_direct_result(input, legs, dest_x, dest_y, result);
}

/** Routes the agent with the OSRS BFS on the rsmod 128x128 window around it. Flags are written where the solver reads
    them: the source (and the escape ring under an entity), the target rectangle and its edge, or the whole window when
    the target's edge leaves it. The source never counts as blocked (rsmod RouteFinding.findRoute reads no collision at the source: a
    landing on a blocked tile, the Draynor sewer ladder's, walks off). */
static inline EncounterRouteResult world_route_at(const World* w, WorldScratch* sc, const WorldAgent* a, uint8_t speed, EncounterRouteInput in) {
    uint32_t x = (uint32_t)a->p.x, y = (uint32_t)a->p.y, plane = a->plane;
    in.grid = &sc->grid;
    in.source_x = (int)x, in.source_y = (int)y, in.actor_size = 1;
    in.cost_policy = ENCOUNTER_ROUTE_COST_OSRS;
    in.result_detail = ENCOUNTER_ROUTE_RESULT_FULL;
    in.movement_mode = speed == WORLD_MOVE_RUN ? ENCOUNTER_ROUTE_MOVEMENT_RUN : ENCOUNTER_ROUTE_MOVEMENT_WALK;
    sc->solves++;
    const uint32_t half = OSRS_ROUTE_WINDOW_MAX / 2;
    int ox = (int)(x - half), oy = (int)(y - half);
    int tw = encounter_route_target_width(&in), th = encounter_route_target_length(&in);
    int inside = in.target_x - 1 >= ox && in.target_y - 1 >= oy &&
                 in.target_x + tw <= ox + OSRS_ROUTE_WINDOW_MAX - 1 && in.target_y + th <= oy + OSRS_ROUTE_WINDOW_MAX - 1;
    EncounterRouteInput direct = in;
    if (direct.target_kind == ENCOUNTER_ROUTE_TARGET_OBJ) direct.target_kind = ENCOUNTER_ROUTE_TARGET_TILE, direct.target_size = 1;
    int overlap = inside && in.target_kind == ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY && in.target_size >= 1 &&
                  encounter_entity_footprints_overlap((int)x, (int)y, 1, in.target_x, in.target_y, in.target_size);
    int direct_first = inside && (
        (in.target_kind == ENCOUNTER_ROUTE_TARGET_TILE && in.target_size == 1) ||
        (in.target_kind == ENCOUNTER_ROUTE_TARGET_OBJ && in.target_size >= 1) ||
        (in.target_kind == ENCOUNTER_ROUTE_TARGET_LOC_REACH && in.loc.angle <= 3 && in.loc.width >= 1 && in.loc.length >= 1) ||
        (in.target_kind == ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY && in.target_size >= 1 && !overlap));
    uint64_t target_cols[64];
    /* Center the two BFS frontiers together, rounded to the nearest zone. For longer routes an open frontier
       would hit the strip edge before they meet, forcing a second solve in the full window. */
    int ox64 = (int)(((x + (uint32_t)in.target_x) / 2 - 28u) & ~7u);
    int oy64 = (int)(((y + (uint32_t)in.target_y) / 2 - 28u) & ~7u);
    int in64 = 0, tmin_x = 64, tmax_x = -1;
    if (direct_first) {
        uint64_t t1 = WORLD_PROF_NOW();
        EncounterRouteResult r;
        int is_tile = direct.target_kind == ENCOUNTER_ROUTE_TARGET_TILE;
        int tx0 = is_tile ? in.target_x : in.target_x - 1;
        int ty0 = is_tile ? in.target_y : in.target_y - 1;
        int tx1 = is_tile ? in.target_x : in.target_x + tw;
        int ty1 = is_tile ? in.target_y : in.target_y + th;
        in64 = abs((int)x - in.target_x) <= 32 && abs((int)y - in.target_y) <= 32 &&
               tx0 >= ox64 + 1 && ty0 >= oy64 + 1 && tx1 <= ox64 + 62 && ty1 <= oy64 + 62;
        int reached = world_try_direct(w, plane, &direct, &r, ox64, oy64, in64 ? target_cols : NULL, &tmin_x, &tmax_x);
        WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t1);
        if (reached) return r;
    }
    uint64_t t0 = WORLD_PROF_NOW();
    uint32_t rx0 = (x - half) >> 6, rx1 = (x + half - 1) >> 6, ry0 = (y - half) >> 6, ry1 = (y + half - 1) >> 6;
    uint64_t revs = 0;
    uint32_t extra_r[9], extra_rev[9];
    int extra_n = 0;
    for (uint32_t rx = rx0; rx <= rx1; rx++)
        for (uint32_t ry = ry0; ry <= ry1; ry++) {
            uint32_t r = (uint32_t)w->s->region_slot[(rx & 0xFF) << 8 | (ry & 0xFF)] << 2 | plane;
            uint32_t rev = w->region_rev[r];
            revs += rev;
            if (w->region_extra[r]) extra_r[extra_n] = r, extra_rev[extra_n] = rev, extra_n++;
        }
    const WorldReachBridge* bridge = w->reach && extra_n ? world_bridge_get(w, sc, extra_r, extra_rev, extra_n, plane) : NULL;
    const OsrsWorldReachMap* map = !w->reach ? NULL : (!extra_n || bridge) ? &w->reach->baked : &w->reach->stripped;
    WorldRouteComponents comps = {.map = map, .bridge = bridge && bridge->n ? bridge : NULL, .s = w->s, .plane = plane, .zone = WORLD_NONE32,
                                  .w = w, .sc = sc, .x = x, .y = y, .slot = 0};
    if (in64) {
        uint32_t src_comp = map ? world_route_component(&comps, (int)x, (int)y) : 0;
        int try64 = tmin_x <= tmax_x;
        if (try64 && src_comp) {
            try64 = 0;
            for (int lx = tmin_x; lx <= tmax_x && !try64; lx++) {
                uint64_t col = target_cols[lx];
                int wx = ox64 + lx;
                while (col) {
                    int ly = __builtin_ctzll(col);
                    col &= col - 1;
                    if (world_route_component(&comps, wx, oy64 + ly) == src_comp) {
                        try64 = 1;
                        break;
                    }
                }
            }
        }
        if (try64) {
            EncounterRouteResult r;
            uint64_t ts64 = WORLD_PROF_NOW();
            int reached = world_try_strip64(w, sc, &direct, plane, ox64, oy64, target_cols, tmin_x, tmax_x, NULL, 0, &r);
            if (reached) {
                WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t0);
                return r;
            }
            WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, ts64);
            t0 = WORLD_PROF_NOW();
        } else if (src_comp) {
            int ftw = encounter_route_target_width(&direct), fth = encounter_route_target_length(&direct);
            int bmin_x = in.target_x - PATHFIND_MAX_FALLBACK_RADIUS - ox;
            int bmax_x = in.target_x + ftw - 1 + PATHFIND_MAX_FALLBACK_RADIUS - ox;
            int bmin_y = in.target_y - PATHFIND_MAX_FALLBACK_RADIUS - oy;
            int bmax_y = in.target_y + fth - 1 + PATHFIND_MAX_FALLBACK_RADIUS - oy;
            if (bmin_x < 0) bmin_x = 0;
            if (bmax_x >= OSRS_ROUTE_WINDOW_MAX) bmax_x = OSRS_ROUTE_WINDOW_MAX - 1;
            if (bmin_y < 0) bmin_y = 0;
            if (bmax_y >= OSRS_ROUTE_WINDOW_MAX) bmax_y = OSRS_ROUTE_WINDOW_MAX - 1;
            int tx0 = in.target_x - ox, ty0 = in.target_y - oy, tx1 = tx0 + ftw - 1, ty1 = ty0 + fth - 1;
            /* The footprint and its first ring have squared distance <= 2; every other tile has >= 4.
               Only an empty ring needs the full fallback box. Keep all ties in x-major order. */
            unsigned __int128 cmask[128];
            for (int lx = bmin_x; lx <= bmax_x; lx++) cmask[lx] = 0;
            world_route_comp_mask(&comps, ox + tx0 - 1, oy + ty0 - 1, ox + tx1 + 1, oy + ty1 + 1, src_comp, ox, oy, cmask);
            int near = 0;
            for (int lx = tx0 - 1; lx <= tx1 + 1; lx++) near |= cmask[lx] != 0;
            if (near) {
                bmin_x = tx0 - 1, bmax_x = tx1 + 1;
            } else {
                world_route_comp_mask(&comps, ox + bmin_x, oy + bmin_y, ox + bmax_x, oy + bmax_y, src_comp, ox, oy, cmask);
            }
            uint16_t* g0_tiles = sc->route->queue;
            EncounterRouteLocalBox target = {tx0, tx1, ty0, ty1};
            int g1 = encounter_route_world_nearest(cmask, bmin_x, bmax_x, ~(unsigned __int128)0, target, g0_tiles);
            if (!g1) {
                EncounterRouteResult r;
                memset(&r, 0, sizeof(r));
                r.outcome = ROUTE_UNREACHABLE;
                WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t0);
                return r;
            }
            int src128 = ((int)(x - (uint32_t)ox) << 7) | (int)(y - (uint32_t)oy);
            int src_in_g0 = 0, fb_in64 = 1, fmin_x = 64, fmax_x = -1;
            for (int i = 0; i < g1; i++) {
                if (g0_tiles[i] == (uint16_t)src128) { src_in_g0 = 1; break; }
                int wx = ox + (g0_tiles[i] >> 7), wy = oy + (g0_tiles[i] & 127);
                if (wx < ox64 + 1 || wx > ox64 + 62 || wy < oy64 + 1 || wy > oy64 + 62) fb_in64 = 0;
            }
            if (src_in_g0) {
                EncounterRouteResult r;
                memset(&r, 0, sizeof(r));
                r.outcome = ROUTE_REACHED_FALLBACK;
                r.destination_x = (int)x, r.destination_y = (int)y;
                WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t0);
                return r;
            }
            if (g1 == 1) {
                EncounterRouteInput fb_in = direct;
                fb_in.target_kind = ENCOUNTER_ROUTE_TARGET_TILE;
                fb_in.target_size = 1;
                fb_in.target_x = ox + (g0_tiles[0] >> 7);
                fb_in.target_y = oy + (g0_tiles[0] & 127);
                EncounterRouteResult r;
                if (world_try_direct(w, plane, &fb_in, &r, ox64, oy64, NULL, NULL, NULL)) {
                    r.outcome = ROUTE_REACHED_FALLBACK;
                    WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t0);
                    return r;
                }
            }
            if (fb_in64) {
                uint64_t fb_cols[64];
                uint16_t fb_s64[64];
                if (g1 <= 64) {
                    for (int i = 0; i < g1; i++) {
                        int lx64 = ox + (g0_tiles[i] >> 7) - ox64;
                        if (lx64 < fmin_x) fmin_x = lx64;
                        if (lx64 > fmax_x) fmax_x = lx64;
                    }
                    for (int lx = fmin_x; lx <= fmax_x; lx++) fb_cols[lx] = 0;
                    for (int i = 0; i < g1; i++) {
                        int lx64 = ox + (g0_tiles[i] >> 7) - ox64;
                        int ly64 = oy + (g0_tiles[i] & 127) - oy64;
                        fb_cols[lx64] |= 1ull << ly64;
                        fb_s64[i] = (uint16_t)((lx64 << 6) | ly64);
                    }
                    EncounterRouteResult r;
                    uint64_t ts64 = WORLD_PROF_NOW();
                    int reached = world_try_strip64(w, sc, &direct, plane, ox64, oy64, fb_cols, fmin_x, fmax_x,
                                                    g1 > 1 ? fb_s64 : NULL, g1, &r);
                    if (reached) {
                        r.outcome = ROUTE_REACHED_FALLBACK;
                        WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t0);
                        return r;
                    }
                    WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, ts64);
                    t0 = WORLD_PROF_NOW();
                }
            }
        }
    }
    uint64_t key = world_mix64(world_mix64((uint64_t)osrs_world_pack_tile(x, y, plane) + (revs ? w->uid << 32 : 0)) ^ revs) | 1;
    int slot = world_window_select(sc, x, y, key);
    comps.slot = slot;
    int ring = in.target_kind == ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY ? (in.target_size + 1) / 2 + 1 : 0;
    world_window_patch(w, sc, (int)x - ring, (int)y - ring, (int)x + ring, (int)y + ring, plane);
    const OsrsStepGrid* g = &sc->grid;
    if (inside) world_window_patch(w, sc, in.target_x - 1, in.target_y - 1, in.target_x + tw, in.target_y + th, plane);
    else world_window_patch(w, sc, g->origin_x, g->origin_y, g->origin_x + g->width - 1, g->origin_y + g->height - 1, plane);
    sc->blocked[osrs_step_grid_index(g, (int)x, (int)y)] = 0;
    if (map) in.components = (EncounterRouteComponents){world_route_component, &comps, NULL, sc->step_planes[slot], world_route_comp_mask};
    if (map && direct_first) in.components.cover = world_route_cover;
    /* Escape queues only positions still under the target, and reads their step masks, not the BFS planes. */
    else if (overlap) sc->gather_cols += (uint64_t)world_window_columns(w, sc->step1[slot], NULL, sc->window_cols[slot],
                                                                      sc->window_plane_cols[slot], x, y, plane,
                                                                      in.target_x - ox, in.target_x - ox + tw - 1);
    else sc->gather_cols += (uint64_t)world_window_columns(w, sc->step1[slot], map ? sc->step_planes[slot] : NULL,
                                                           sc->window_cols[slot], sc->window_plane_cols[slot],
                                                           x, y, plane, 0, OSRS_ROUTE_WINDOW_MAX - 1);
    uint64_t t1 = WORLD_PROF_NOW();
    WORLD_PROF_SPLIT(sc, WORLD_PROF_GATHER, t0);
    EncounterRouteResult r = osrs_route_solve(&in, sc->route);
    WORLD_PROF_SPLIT(sc, WORLD_PROF_SOLVE, t1);
    return r;
}

static inline EncounterRouteResult world_route(const World* w, WorldScratch* sc, const WorldAgent* a, EncounterRouteInput in) {
    return world_route_at(w, sc, a, a->move_speed, in);
}

typedef struct {
    uint64_t window, target;
    uint32_t loc;
} WorldRouteKey;

/** Every input world_route_at reads for agent a's route to in at speed: its window and the packed target. */
static inline WorldRouteKey world_route_key(const World* w, const WorldAgent* a, uint8_t speed, const EncounterRouteInput* in) {
    uint64_t mode = speed == WORLD_MOVE_RUN ? ENCOUNTER_ROUTE_MOVEMENT_RUN : ENCOUNTER_ROUTE_MOVEMENT_WALK;
    return (WorldRouteKey){world_route_window(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane),
                           (uint64_t)(uint16_t)in->target_x | (uint64_t)(uint16_t)in->target_y << 16 | (uint64_t)(uint8_t)in->target_size << 32 |
                               (uint64_t)in->target_kind << 40 | mode << 44 | (uint64_t)(uint8_t)in->loc.shape << 48 | (uint64_t)in->loc.angle << 56,
                           (uint32_t)in->loc.width | (uint32_t)in->loc.length << 8 | (uint32_t)in->loc.block_access << 16};
}

static inline WorldSharedMemo* world_shared_memo_slot(WorldSharedMemo* memo, WorldRouteKey k) {
    return &memo[world_mix64(k.window ^ world_mix64(k.target ^ k.loc)) & (WORLD_SHARED_MEMO_MASK & ~1u)];
}

/* A failed sequence check cannot undo a data race. Snapshot each payload field atomically: seeing any new
   release store also orders that writer's odd sequence before the final check. Never expose a torn route. */
static inline int world_shared_memo_snapshot(WorldSharedMemo* m, WorldRouteKey k, int8_t* d) {
    for (int slot = 0; slot < 2; slot++, m++) {
        uint32_t seq = __atomic_load_n(&m->seq, __ATOMIC_ACQUIRE);
        if ((seq & 1u) || __atomic_load_n(&m->window, __ATOMIC_ACQUIRE) != k.window ||
            __atomic_load_n(&m->target, __ATOMIC_ACQUIRE) != k.target || __atomic_load_n(&m->loc, __ATOMIC_ACQUIRE) != k.loc)
            continue;
        int n = __atomic_load_n(&m->n, __ATOMIC_ACQUIRE);
        for (int i = 0; i < 2 * n; i++) d[i] = __atomic_load_n(&m->d[i], __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&m->seq, __ATOMIC_RELAXED) == seq) return n;
    }
    return -1;
}

static inline WorldSharedMemo* world_shared_memo_claim(WorldSharedMemo* m, WorldRouteKey k, uint8_t n, uint32_t* publish) {
    if (n > WORLD_SHARED_MEMO_WP) return NULL;
    uint32_t s0 = __atomic_load_n(&m[0].seq, __ATOMIC_RELAXED);
    uint32_t s1 = __atomic_load_n(&m[1].seq, __ATOMIC_RELAXED);
    int w = (s0 == 0 || ((s0 & 1u) == 0 && (s1 & 1u) == 0 && s0 <= s1)) ? 0 : 1;
    WorldSharedMemo* dst = &m[w];
    uint32_t s = w ? s1 : s0;
    if ((s & 1u) || !__atomic_compare_exchange_n(&dst->seq, &s, s + 1u, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return NULL;
    *publish = s + 2u;
    __atomic_store_n(&dst->window, k.window, __ATOMIC_RELEASE);
    __atomic_store_n(&dst->target, k.target, __ATOMIC_RELEASE);
    __atomic_store_n(&dst->loc, k.loc, __ATOMIC_RELEASE);
    __atomic_store_n(&dst->n, n, __ATOMIC_RELEASE);
    return dst;
}

static inline int world_shared_memo_read_xy(WorldSharedMemo* m, WorldRouteKey k, int px, int py, uint8_t* n_out, uint16_t (*rxy)[2]) {
    int8_t d[2 * WORLD_SHARED_MEMO_WP];
    int n = world_shared_memo_snapshot(m, k, d);
    if (n < 0) return 0;
    *n_out = (uint8_t)n;
    for (int i = 0; i < n; i++) rxy[i][0] = (uint16_t)(px + d[2 * i]), rxy[i][1] = (uint16_t)(py + d[2 * i + 1]);
    return 1;
}

static inline void world_shared_memo_write_xy(WorldSharedMemo* m, WorldRouteKey k, int px, int py, uint8_t n, const uint16_t (*rxy)[2]) {
    uint32_t publish;
    WorldSharedMemo* dst = world_shared_memo_claim(m, k, n, &publish);
    if (!dst) return;
    for (int i = 0; i < n; i++) {
        __atomic_store_n(&dst->d[2 * i], (int8_t)(rxy[i][0] - px), __ATOMIC_RELEASE);
        __atomic_store_n(&dst->d[2 * i + 1], (int8_t)(rxy[i][1] - py), __ATOMIC_RELEASE);
    }
    __atomic_store_n(&dst->seq, publish, __ATOMIC_RELEASE);
}

/** Presolve and the agent turn use the same key. Publish it only with a complete route. */
static inline const WorldRoutePre* world_route_cached(World* w, WorldScratch* sc, const WorldAgent* a, uint8_t speed,
                                                      EncounterRouteInput in) {
    WorldRoutePre* pre = &w->route_pre[a - w->agents];
    WorldRouteKey k = world_route_key(w, a, speed, &in);
    if (pre->window == k.window && pre->target == k.target && pre->loc == k.loc) return pre;
    WorldSharedMemo* m = world_shared_memo_slot(world_shared_memo(), k);
    if (!world_shared_memo_read_xy(m, k, a->p.x, a->p.y, &pre->n, pre->xy)) {
        EncounterRouteResult r = world_route_at(w, sc, a, speed, in);
        pre->n = r.outcome == ROUTE_REACHED_TARGET || r.outcome == ROUTE_REACHED_FALLBACK ? r.waypoint_count : 0;
        for (int i = 0; i < pre->n; i++) {
            pre->xy[i][0] = (uint16_t)r.waypoint_x[i];
            pre->xy[i][1] = (uint16_t)r.waypoint_y[i];
        }
        world_shared_memo_write_xy(m, k, a->p.x, a->p.y, pre->n, pre->xy);
    }
    pre->window = k.window, pre->target = k.target, pre->loc = k.loc;
    return pre;
}

static inline void world_agent_route(World* w, WorldScratch* sc, WorldAgent* a, EncounterRouteInput in) {
    const WorldRoutePre* pre = world_route_cached(w, sc, a, a->move_speed, in);
    a->route_i = 0;
    a->route_n = pre->n;
    memcpy(a->route_xy, pre->xy, pre->n * sizeof(pre->xy[0]));
}

/* ---- reach ---- */

typedef struct {
    int x, y, w, h;
} WorldRect;

static inline WorldRect world_target_rect(const World* w, const WorldTarget* t) {
    switch (t->kind) {
        case WORLD_TARGET_LOC: {
            const OsrsWorldLocDef* d = &w->s->loc_defs[t->type];
            int turned = t->shape_angle & 1;
            return (WorldRect){(int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile), turned ? d->size_y : d->size_x, turned ? d->size_x : d->size_y};
        }
        case WORLD_TARGET_NPC: {
            const WorldNpc* n = &w->npcs[t->handle];
            return (WorldRect){n->x, n->y, n->size, n->size};
        }
        case WORLD_TARGET_PLAYER: return (WorldRect){w->agents[t->handle].p.x, w->agents[t->handle].p.y, 1, 1};
        default: return (WorldRect){(int)osrs_world_tile_x(t->tile), (int)osrs_world_tile_y(t->tile), 1, 1};
    }
}

/** Chebyshev distance from the agent to the target's rectangle, 0 inside it (LostCity npc_range). */
static inline int world_rect_range(const WorldAgent* a, WorldRect r) {
    int dx = a->p.x < r.x ? r.x - a->p.x : a->p.x >= r.x + r.w ? a->p.x - (r.x + r.w - 1) : 0;
    int dy = a->p.y < r.y ? r.y - a->p.y : a->p.y >= r.y + r.h ? a->p.y - (r.y + r.h - 1) : 0;
    return dx > dy ? dx : dy;
}

static inline int world_target_range(const World* w, const WorldAgent* a, const WorldTarget* t) {
    return world_rect_range(a, world_target_rect(w, t));
}

static inline int world_target_pathing(const WorldTarget* t) {
    return t->kind == WORLD_TARGET_NPC || t->kind == WORLD_TARGET_PLAYER;
}

static inline OsrsLocReach world_loc_reach(const World* w, const WorldTarget* t) {
    const OsrsWorldLocDef* d = &w->s->loc_defs[t->type];
    return (OsrsLocReach){(int8_t)(t->shape_angle >> 2), (uint8_t)(t->shape_angle & 3), d->size_x, d->size_y, d->block_access};
}

/** rsmod collides-or-touches: loc target t from (x, y) on its plane. */
static inline int world_loc_touch(const World* w, const WorldTarget* t, int x, int y) {
    WorldRect r = world_target_rect(w, t);
    if (x < r.x - 1 || x > r.x + r.w || y < r.y - 1 || y > r.y + r.h) return 0;
    OsrsLocReach reach = world_loc_reach(w, t);
    return osrs_reach_size1(world_flags(w, (uint32_t)x, (uint32_t)y, osrs_world_tile_plane(t->tile)), x, y, r.x, r.y, &reach);
}

/** Op range: rsmod collides-or-touches for locs or their world_far_origin, touches for objs and entities (LostCity
    reachedLoc/Entity/Obj). */
static inline int world_target_op_reach(const World* w, const WorldAgent* a, const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_LOC)
        return world_loc_touch(w, t, a->p.x, a->p.y) ||
               world_far_origin(w, a, t) == osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    uint32_t src = world_flags(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    WorldRect r = world_target_rect(w, t);
    if (t->kind == WORLD_TARGET_OBJ) return osrs_reach_obj(src, a->p.x, a->p.y, r.x, r.y);
    OsrsLocReach entity = {OSRS_REACH_SHAPE_ENTITY, 0, (uint8_t)r.w, (uint8_t)r.h, 0};
    return osrs_reach_size1(src, a->p.x, a->p.y, r.x, r.y, &entity);
}

/** Ap range: not under a pathing target, within ap_range of its rectangle, line of sight, both ways for players
    (rsmod isValidApRange, PlayerInteractionProcessor). */
static inline int world_target_ap_reach(const World* w, const WorldAgent* a, const WorldTarget* t) {
    if (t->ap_range < 0) return 0;
    WorldRect r = world_target_rect(w, t);
    int d = world_rect_range(a, r);
    if ((world_target_pathing(t) && !d) || d > t->ap_range) return 0;
    if (t->kind == WORLD_TARGET_NPC) {
        uint8_t bk = world_boss_owned_kind(w, t->handle);
        if (__builtin_expect(bk == WBOSS_TZHAAR, 0)) return world_tzhaar_player_los(w, a, t->handle);
        if (__builtin_expect(bk == WBOSS_GAUNTLET_COLO, 0)) return world_gc_player_los(w, a, t->handle);
    }
    return world_line_of_sight(w, a->plane, a->p.x, a->p.y, r.x, r.y, r.w, r.h) &&
           (t->kind != WORLD_TARGET_PLAYER || world_line_of_sight(w, a->plane, r.x, r.y, a->p.x, a->p.y, 1, 1));
}

/** Private spawns belong to their player, except for shared encounter targets. */
static inline int world_npc_clickable_by(const World* w, uint32_t i, uint32_t agent) {
    if (world_npc_for(w, i, agent)) return 1;
    switch (world_boss_owned_kind(w, i)) {
        case WBOSS_COX: return world_cox_has_agent(w, agent);
        case WBOSS_TOA: return world_toa_has_agent(w, agent);
        case WBOSS_NEX_MOONS: return world_nex_moons_has_agent(w, agent);
        case WBOSS_TOB: return world_tob_has_agent(w, agent);
        case WBOSS_GAUNTLET_COLO: return world_gc_has_agent(w, agent);
        case WBOSS_SKILLING: return world_skilling_boss_has_agent(w, agent);
        case WBOSS_DT2_NM: return world_dt2_nm_can_target(w, agent, i);
        case WBOSS_MINIGAMES_BIS: return world_minigames_bis_can_target(w, agent, i);
        case WBOSS_MIDGAME: return world_midgame_can_target(w, agent, i);
        default: return 0;
    }
}

/** LostCity validateTarget: same plane, loc/npc unchanged in type, obj still there and visible. */
static inline int world_target_valid(const World* w, uint32_t agent, const WorldTarget* t) {
    const WorldAgent* a = &w->agents[agent];
    switch (t->kind) {
        case WORLD_TARGET_LOC: {
            if (osrs_world_tile_plane(t->tile) != a->plane) return 0;
            const WorldAgentIxCache* ic = &w->agent_ix_cache[agent];
            if (ic->valid && ic->loc_clock == w->loc_clock && ic->tile == t->tile && ic->type == t->type && ic->sa == t->shape_angle) return 1;
            return world_loc_find(w, t->tile, t->type, t->shape_angle).src != WORLD_NONE32;
        }
        case WORLD_TARGET_OBJ: {
            const WorldObj* o = &w->objs[t->handle];
            return o->obj == t->type && o->gen == t->gen && o->tile == t->tile && world_obj_visible(w, o, agent);
        }
        case WORLD_TARGET_NPC: {
            const WorldNpc* n = &w->npcs[t->handle];
            return world_npc_active(w, t->handle) && world_npc_targetable(n) && n->plane == a->plane &&
                world_npc_type(w, t->handle) == t->type && world_npc_clickable_by(w, t->handle, agent);
        }
        case WORLD_TARGET_PLAYER:
            return w->agents[t->handle].placed && w->agents[t->handle].c.life == WORLD_LIFE_ALIVE && w->agents[t->handle].plane == a->plane;
        case WORLD_TARGET_GRAVE: {
            const WorldGrave* g = &w->combat.graves[t->handle];
            return g->n && g->tile == t->tile && osrs_world_tile_plane(t->tile) == a->plane;
        }
        default: return 0;
    }
}

/* ---- engine verbs (content scripts call only these) ---- */

static inline int w_can_access(const WorldAgent* a) {
    return a->delay_state == WORLD_DELAY_NONE && a->modal == WORLD_MODAL_NONE;
}

/** Runs the open modal's close script once (if_close). */
static inline void w_modal_closing(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (!(a->cold_modal & 2)) return;
    a->cold_modal &= (uint8_t)~2;
    uint16_t s = a->cold->close_script;
    a->cold->close_script = WORLD_SCRIPT_NONE;
    if (s) world_content_script(w, agent, s, &WORLD_NO_TARGET, 0);
}

static inline void w_close_modal(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->modal = WORLD_MODAL_NONE;
    if (__builtin_expect(a->cold_modal != 0, 0)) {
        if (a->cold_modal & 1) a->cold_modal &= (uint8_t)~1, a->cold->modal_script = WORLD_SCRIPT_NONE;
        w_modal_closing(w, agent);
    }
    if (__builtin_expect(a->queue_n != 0, 0)) {
        int n = 0;
        for (int i = 0; i < a->queue_n; i++)
            if (a->cold->queue[i].kind != WORLD_QUEUE_WEAK) a->cold->queue[n++] = a->cold->queue[i];
        a->queue_n = (uint8_t)n;
    }
}

static inline void w_open_modal(World* w, uint32_t agent, WorldModal modal) {
    WorldAgent* a = &w->agents[agent];
    if (a->modal != modal) w_modal_closing(w, agent);
    w->tally[agent].opens[modal] += a->modal != modal;
    a->modal = (uint8_t)modal;
    if (a->cold_modal & 1) a->cold_modal &= (uint8_t)~1, a->cold->modal_script = WORLD_SCRIPT_NONE;
}

/** script runs once when the agent's open modal closes or another modal replaces it. */
static inline void w_on_close(World* w, uint32_t agent, uint16_t script) {
    WorldAgent* a = &w->agents[agent];
    a->cold->close_script = script;
    if (script) a->cold_modal |= 2;
    else a->cold_modal &= (uint8_t)~2;
}

/** Opens modal and parks script on it with target t and modal_arg = arg (p_pause): the modal's buttons run script (a
    WORLD_TARGET_IF), before any owner's button script. */
static inline void w_pause(World* w, uint32_t agent, WorldModal modal, uint16_t script, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    w_open_modal(w, agent, modal);
    a->cold->modal_script = script;
    if (script) a->cold_modal |= 1;
    a->cold->modal_target = *t;
    a->cold->modal_arg = arg;
}

static inline void w_message(World* w, uint32_t agent, WorldMessage m) {
    w->agents[agent].message = (uint8_t)m;
    if (m != WORLD_MSG_NONE) {
        if (w->msg_n < 16) w->msg_agents[w->msg_n++] = agent;
        else w->msg_n = 17;
    }
}

static inline void w_set_action_delay(World* w, uint32_t agent, uint32_t ticks) { w->agents[agent].action_delay = w->tick + ticks; }

typedef enum { WORLD_ACTION_EXPIRED, WORLD_ACTION_DUE, WORLD_ACTION_PENDING } WorldActionClock;

/** The shared skilling clock (rsmod Player.actionDelay vs mapClock). */
static inline WorldActionClock w_action_clock_at(const WorldAgent* a, uint32_t tick) {
    uint32_t d = a->action_delay;
    return d < tick ? WORLD_ACTION_EXPIRED : d == tick ? WORLD_ACTION_DUE : WORLD_ACTION_PENDING;
}

static inline WorldActionClock w_action_clock(const World* w, uint32_t agent) {
    return w_action_clock_at(&w->agents[agent], w->tick);
}

/** LostCity PathingEntity.setInteraction: a loc, obj or grave target records the centre of its footprint (loc size turned by its
    angle) in half tiles at face_x2/face_y2, stamped face_tick; the agent faces it on its next turn without a step (reorient), which
    the viewer plays. NPC and player targets are faced while interacting. Read only by the viewer. */
static inline void w_face_target(World* w, WorldAgent* a, const WorldTarget* t) {
    if (t->kind != WORLD_TARGET_LOC && t->kind != WORLD_TARGET_OBJ && t->kind != WORLD_TARGET_GRAVE) return;
    WorldRect r = world_target_rect(w, t);
    a->cold->face_x2 = (uint16_t)(2 * r.x + r.w), a->cold->face_y2 = (uint16_t)(2 * r.y + r.h);
    a->cold->face_tick = w->tick;
}

/** p_oploc/p_opnpc: interact with t through op again next tick. */
static inline void w_reop(World* w, uint32_t agent, const WorldTarget* t, uint8_t op) {
    WorldAgent* a = &w->agents[agent];
    w_face_target(w, a, t);
    a->ix = *t;
    a->ix.op = op;
    a->ix_flags |= WORLD_IX_REOPENED;
}

/** p_aprange: keep approaching until within range, the interaction stays. */
static inline void w_aprange(World* w, uint32_t agent, int8_t range) {
    w->agents[agent].ix.ap_range = range;
    w->agents[agent].ix_flags |= WORLD_IX_AP_RANGE_CALLED;
}

/** LostCity banker.rs2: a server across a counter or bars that answers within range, 0 for adjacent only; farther than range it keeps
    the agent approaching (npc_range > 2: p_aprange(2)) and returns 1. */
static inline int w_ap_far(World* w, uint32_t agent, const WorldTarget* t, uint8_t range) {
    if (!range || world_target_range(w, &w->agents[agent], t) <= range) return 0;
    w_aprange(w, agent, (int8_t)range);
    return 1;
}

/** p_delay(ticks): busy until now + 1 + ticks, then script resumes with t and arg. */
static inline void w_delay(World* w, uint32_t agent, uint32_t ticks, uint16_t script, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    a->delay_state = WORLD_DELAY_ACTIVE;
    a->delayed_until = w->tick + 1 + ticks;
    a->cold->resume_script = script;
    a->cold->resume_target = *t;
    a->cold->resume_arg = arg;
}

/** p_arrivedelay: if the agent moved this tick or last, delay one tick and resume with script; returns 1 then. */
static inline int w_arrive_delay(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    if (w->agents[agent].last_movement < w->tick) return 0;
    w_delay(w, agent, 0, script, t, arg);
    return 1;
}

static inline void world_content_on_teleport(World* w, uint32_t agent, uint16_t dst_x, uint16_t dst_y, uint8_t dst_plane);

/** p_telejump / p_teleport: the agent stands on tile at once (occupancy, watched zones and last step follow). */
static inline void w_teleport(World* w, uint32_t agent, uint32_t tile) {
    uint16_t dst_x = (uint16_t)osrs_world_tile_x(tile), dst_y = (uint16_t)osrs_world_tile_y(tile);
    uint8_t dst_plane = (uint8_t)osrs_world_tile_plane(tile);
    world_content_on_teleport(w, agent, dst_x, dst_y, dst_plane);
    world_agent_place(w, agent, dst_x, dst_y, dst_plane);
}

/** LostCity ~agility_walk: one tile toward dest per tick (diagonal first while both axes differ), each a p_teleport then
    p_delay(0), collision ignored, anim as the walk animation; script resumes with t and arg on the tick after the last
    step. The first step lands at once. */
static inline void w_force_walk(World* w, uint32_t agent, uint32_t dest, uint16_t anim, uint16_t script, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    a->cold->force_dest = dest, a->cold->force_script = script, a->cold->force_anim = anim;
    world_script_force_walk(w, agent, t, arg);
}

/** Queues script to run in the first queue pass at or after tick due. */
static inline void w_queue_at(World* w, uint32_t agent, WorldQueueKind kind, uint16_t script, uint32_t due, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    if (a->queue_n == WORLD_QUEUE_CAP) world_abort("agent queue full");
    a->cold->queue[a->queue_n++] = (WorldQueueEntry){.due = due, .arg = arg, .script = script, .kind = (uint8_t)kind};
}

/** Queues script after delay ticks. Added after this tick's queue pass, delay 0 runs next tick. */
static inline void w_queue(World* w, uint32_t agent, WorldQueueKind kind, uint16_t script, uint32_t delay, int32_t arg) {
    w_queue_at(w, agent, kind, script, w->tick + delay + (w->agents[agent].queues_run_tick == w->tick), arg);
}

/** Sets (or resets) the timer running script every interval ticks from now. */
static inline void w_timer_set(World* w, uint32_t agent, WorldTimerKind kind, uint16_t script, uint16_t interval) {
    WorldAgent* a = &w->agents[agent];
    int i = 0;
    while (i < a->timer_n && a->cold->timers[i].script != script) i++;
    if (i == WORLD_TIMER_CAP) world_abort("agent timers full");
    if (i == a->timer_n) a->timer_n++;
    a->cold->timers[i] = (WorldTimer){.clock = w->tick, .interval = interval, .script = script, .kind = (uint8_t)kind};
}

/** Replaces the loc target t by def at tile with shape_angle for revert_ticks (0 = until changed again). */
static inline void w_loc_change(World* w, const WorldTarget* t, uint16_t def, uint32_t tile, uint8_t shape_angle, uint32_t revert_ticks) {
    WorldLoc l = world_loc_find(w, t->tile, t->type, t->shape_angle);
    if (l.src == WORLD_NONE32) world_abort("w_loc_change on a loc that is gone");
    world_loc_change(w, l.src, def, tile, shape_angle, revert_ticks);
}

/** Adds def at tile for revert_ticks (0 = until changed), deleted again by the revert. Returns its src. */
static inline uint32_t w_loc_add(World* w, uint16_t def, uint32_t tile, uint8_t shape_angle, uint32_t revert_ticks) {
    return world_loc_add(w, def, tile, shape_angle, revert_ticks);
}

static inline uint16_t w_obj_add(World* w, uint16_t obj, uint32_t count, uint32_t tile, uint32_t owner, uint32_t public_delay, uint32_t despawn_delay) {
    return world_obj_add(w, obj, count, tile, owner, public_delay, despawn_delay);
}

/** Puts count of obj on tile owned by owner with wiki Drop timers: tradeables private 100 ticks then public until 300
    (in the Wilderness public at once), untradeables private until 300. */
static inline uint16_t world_obj_drop_at(World* w, uint16_t obj, uint32_t count, uint32_t tile, uint32_t owner) {
    uint32_t wild = osrs_world_area(w->s, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile)) & OSRS_WORLD_AREA_WILDERNESS;
    uint32_t public_delay = !osrs_obj_has(obj, OSRS_OBJ_TRADEABLE) ? WORLD_NONE32 : wild ? 0 : 100;
    return world_obj_add(w, obj, count, tile, owner, public_delay, 300);
}

#define WORLD_RAPID_REDROP_TICKS 10u

/** Only a public stack can receive another agent's discard. Keep ordinary single-owner piles allocation-free. */
static inline void world_record_discard(World* w, uint16_t i, uint32_t agent, uint32_t count) {
    WorldObj* o = &w->objs[i];
    if (!o->drop_by && o->owner != agent) {
        o->drop_by = (uint32_t*)calloc(w->agent_count, sizeof(uint32_t));
        if (!o->drop_by) world_abort("ground drop shares allocation failed");
        if (o->dropped && o->owner != WORLD_NO_OWNER) o->drop_by[o->owner] = o->dropped;
    }
    if (o->drop_by) o->drop_by[agent] += count;
    o->dropped += count;
}

/** A charged obj drops as what Uncharge leaves of it (wiki Barrows equipment: a dropped piece degrades to 0).
    Count only explicit discards, not script placements such as laying a log for Firemaking. */
static inline void world_obj_drop_slot(World* w, uint32_t agent, uint8_t slot, int discard) {
    WorldAgent* a = &w->agents[agent];
    WorldTally* y = &w->tally[agent];
    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    uint16_t obj = a->inv.obj[slot];
    uint32_t count = a->inv.count[slot], vars = a->inv.vars[slot];
    if (y->recovered_rev != a->inv.rev) y->recovered_slots = 0;
    if (discard) {
        y->drops++;
        y->dropped_gp += world_obj_value(obj, vars) * count;
        if (obj == WORLD_OBJ_COINS) y->dropped_cash += count;
        if ((y->recovered_slots & (1u << slot)) && w->tick - y->recovered_at[slot] <= WORLD_RAPID_REDROP_TICKS)
            y->rapid_redrops++;
    }
    WorldChargeParts p = vars ? world_charge_parts(world_charge_obj(obj), vars) : (WorldChargeParts){1, {obj}, {count}};
    a->inv.obj[slot] = OSRS_OBJ_NONE, a->inv.count[slot] = 0, a->inv.vars[slot] = 0;
    a->inv.rev = osrs_rev_next(a->inv.rev);
    y->recovered_slots &= ~(1u << slot);
    y->recovered_rev = a->inv.rev;
    for (int k = 0; k < p.n; k++) {
        uint16_t i = world_obj_drop_at(w, p.obj[k], p.count[k], tile, agent);
        if (discard) world_record_discard(w, i, agent, p.count[k]);
    }
}

static inline void w_obj_drop(World* w, uint32_t agent, uint8_t slot) {
    world_obj_drop_slot(w, agent, slot, 0);
}

/** Interval ticks a worn obj adds to the desert heat timer, negative for armour (the cache armour categories), 0 for the rest. */
static inline int world_heat_obj(uint16_t obj) {
    int lo = 0, hi = WORLD_ENV_HEAT_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (WORLD_ENV_HEAT[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < WORLD_ENV_HEAT_COUNT && WORLD_ENV_HEAT[lo].obj == obj ? WORLD_ENV_HEAT[lo].ticks : 0;
}

static inline int w_inv_add(World* w, uint32_t agent, uint16_t obj, uint32_t count) { return osrs_obj_inv_add(&w->agents[agent].inv, obj, count); }
/** invAddOrDrop: count of obj to the inventory, else to the agent's tile (world_obj_drop_at, owned by the agent). */
static inline void w_give(World* w, uint32_t agent, uint16_t obj, uint32_t count) {
    if (w_inv_add(w, agent, obj, count)) return;
    const WorldAgent* a = &w->agents[agent];
    world_obj_drop_at(w, obj, count, osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), agent);
}
static inline uint32_t w_inv_del(World* w, uint32_t agent, uint16_t obj, uint32_t count) { return osrs_obj_inv_del(&w->agents[agent].inv, obj, count); }
/** A weapon or armour (OpenRune EntranaFerryScript isWeaponOrArmour): an equipable obj outside the amulet and ring slots (and, wiki Entrana, the ammo slot)
    with a nonzero attack, defence, strength or magic damage bonus. */
static inline int world_armed_obj(uint16_t obj) {
    const OsrsObjEquip* e = obj == OSRS_OBJ_NONE ? NULL : osrs_obj_equip(obj);
    if (!e || e->wearpos[0] == OSRS_WEARPOS_FRONT || e->wearpos[0] == OSRS_WEARPOS_RING || e->wearpos[0] == OSRS_WEARPOS_QUIVER) return 0;
    for (int b = 0; b < OSRS_OBJ_BONUS_COUNT; b++)
        if (b != OSRS_OBJ_BONUS_PRAYER && e->bonus[b]) return 1;
    return 0;
}

static inline uint32_t w_inv_count(const World* w, uint32_t agent, uint16_t obj) { return osrs_obj_inv_count(&w->agents[agent].inv, obj); }

/** Consume a unit in the clicked slot; replace the last unit by its next stage or OSRS_OBJ_NONE. */
static inline void w_inv_consume(OsrsObjInventory* inv, uint32_t slot, uint16_t next) {
    if (inv->count[slot] > 1) inv->count[slot]--;
    else {
        inv->obj[slot] = next;
        inv->count[slot] = next != OSRS_OBJ_NONE;
    }
    inv->rev = osrs_rev_next(inv->rev);
}

static inline int w_has_obj(const WorldAgent* a, uint16_t obj) {
    if (osrs_obj_inv_count(&a->inv, obj)) return 1;
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] == obj) return 1;
    return 0;
}

static inline uint16_t w_group_tool(const WorldAgent* a, uint16_t group) {
    for (int k = SKILL_GROUP_OFF[group]; k < SKILL_GROUP_OFF[group + 1]; k++)
        if (w_has_obj(a, SKILL_GROUP_OBJS[k])) return SKILL_GROUP_OBJS[k];
    return SKILL_NONE16;
}

/** An axe or pickaxe check without a tree or rock success roll. */
static inline int w_require_gather_tool(World* w, uint32_t agent, OsrsSkill skill) {
    const WorldAgent* a = &w->agents[agent];
    WorldMessage refusal = WORLD_MSG_TOOL_REQUIRED;
    for (size_t i = 0; i < sizeof(SKILL_GATHER_TOOLS) / sizeof(SKILL_GATHER_TOOLS[0]); i++) {
        const SkillGatherTool* t = &SKILL_GATHER_TOOLS[i];
        if (t->skill != skill || w_group_tool(a, t->group) == SKILL_NONE16) continue;
        if (a->p.current[skill] >= t->level) return 1;
        refusal = WORLD_MSG_LEVEL_TOO_LOW;
    }
    w_message(w, agent, refusal);
    return 0;
}

/** Grants xp; returns levels gained (the level-up hook). */
static inline int w_stat_advance(World* w, uint32_t agent, OsrsSkill skill, uint32_t xp_tenths) {
    const WorldAgent* a = &w->agents[agent];
    w->tally[agent].xp_tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    return world_skill_add_xp(&w->agents[agent].p, skill, xp_tenths);
}

/** Plays seq anim on the agent ticks game ticks from now (the anim packet's delay). */
static inline void w_anim_in(World* w, uint32_t agent, uint16_t anim, uint32_t ticks) {
    w->agents[agent].cold->anim = anim;
    w->agents[agent].cold->anim_tick = w->tick + ticks;
}

static inline void w_anim(World* w, uint32_t agent, uint16_t anim) { w_anim_in(w, agent, anim, 0); }

static inline WorldSpot w_spot(const World* w, uint16_t id, int16_t height, uint16_t delay) {
    return (WorldSpot){.tick = w->tick, .spot = id == WORLD_NONE16 ? (uint16_t)0 : (uint16_t)(id + 1), .height = height, .delay = delay};
}

/** spotanim(id, delay, height, slot) on the agent: replaces what slot shows, WORLD_NONE16 clears it (resetSpotanim). */
static inline void w_spotanim(World* w, uint32_t agent, uint32_t slot, uint16_t id, int16_t height, uint16_t delay) {
    assert(slot < WORLD_SPOT_SLOTS);
    w->agents[agent].cold->spot[slot] = w_spot(w, id, height, delay);
}

/** spotanim(id, delay, height, slot) on npc i: replaces what slot shows, WORLD_NONE16 clears it. */
static inline void w_npc_spotanim(World* w, uint32_t i, uint32_t slot, uint16_t id, int16_t height, uint16_t delay) {
    assert(slot < WORLD_SPOT_SLOTS);
    if (w->npc_spot) w->npc_spot[i * WORLD_SPOT_SLOTS + slot] = w_spot(w, id, height, delay);
}

/** Uniform 0..bound-1, keyed (world seed, tick, agent, purpose): content draws one per purpose per tick. */
static inline uint32_t w_random(const World* w, uint32_t agent, uint32_t purpose, uint32_t bound) {
    return world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_CONTENT + purpose), bound);
}

typedef enum { WORLD_DOOR_OPEN, WORLD_DOOR_CLOSE } WorldDoorMove;

/** Where a straight or diagonal wall door stands after opening or closing (rsmod DoorTranslations, angle +1 / -1). */
static inline uint32_t world_door_tile(uint32_t tile, uint8_t shape_angle, WorldDoorMove move) {
    static const int8_t open_straight[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    static const int8_t open_diagonal[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    static const int8_t close_straight[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    static const int8_t close_diagonal[4][2] = {{1, 0}, {0, -1}, {-1, 0}, {0, 1}};
    static const int8_t still[2] = {0, 0};
    uint32_t shape = (uint32_t)shape_angle >> 2, angle = shape_angle & 3u;
    const int8_t* d = shape == 0 ? (move == WORLD_DOOR_OPEN ? open_straight : close_straight)[angle]
                    : shape == 9 ? (move == WORLD_DOOR_OPEN ? open_diagonal : close_diagonal)[angle]
                                 : still;
    return osrs_world_pack_tile(osrs_world_tile_x(tile) + (uint32_t)d[0], osrs_world_tile_y(tile) + (uint32_t)d[1], osrs_world_tile_plane(tile));
}

static inline uint8_t world_door_shape_angle(uint8_t shape_angle, WorldDoorMove move) {
    return (uint8_t)((shape_angle & ~3u) | ((shape_angle + (move == WORLD_DOOR_OPEN ? 1u : 3u)) & 3u));
}

/* ---- scripts ---- */

static inline uint32_t world_pickup_slots(const OsrsObjInventory* inv, uint16_t obj) {
    uint32_t slots = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) slots |= (uint32_t)(inv->obj[s] == obj) << s;
    return slots;
}

/** Take and Telekinetic Grab commit the whole pile or nothing. A mixed pile can count once for each of own and peer;
    only the taker's own discarded units are recovered GP. A rapid redrop is an explicit discard within 10 ticks of
    recovering one's own item into that slot. Untracked inventory rewrites break slot identity, even for the same obj. */
static inline int world_obj_take(World* w, uint32_t agent, uint16_t i, uint32_t to_quiver) {
    const WorldObj* o = &w->objs[i];
    WorldAgent* a = &w->agents[agent];
    WorldTally* y = &w->tally[agent];
    uint32_t own = o->drop_by ? o->drop_by[agent] : o->owner == agent ? o->dropped : 0;
    if (o->count > to_quiver) {
        uint32_t rev = a->inv.rev;
        /* For a split stack only mark the inventory if at least one own unit must have reached it. */
        uint32_t held = own > to_quiver && !osrs_obj_has(o->obj, OSRS_OBJ_STACKABLE) ? world_pickup_slots(&a->inv, o->obj) : 0;
        if (!w_inv_add(w, agent, o->obj, o->count - to_quiver)) return 0;
        if (y->recovered_rev != rev) y->recovered_slots = 0;
        y->recovered_rev = a->inv.rev;
        if (own > to_quiver) {
            uint32_t slots = world_pickup_slots(&a->inv, o->obj) & ~held;
            y->recovered_slots |= slots;
            for (; slots; slots &= slots - 1) y->recovered_at[__builtin_ctz(slots)] = w->tick;
        }
    }
    if (to_quiver) {
        a->worn.count[OSRS_WEARPOS_QUIVER] += to_quiver;
        a->worn.rev = osrs_rev_next(a->worn.rev);
    }
    y->takes++;
    if (own) {
        y->own_pickups++;
        y->recovered_gp += world_obj_value(o->obj, 0) * own;
    }
    y->peer_pickups += own < o->dropped;
    world_obj_remove(w, i);
    return 1;
}

static inline int world_script_obj_take(World* w, uint32_t agent, const WorldTarget* t) {
    const WorldObj* o = &w->objs[t->handle];
    if (world_combat_take_locked(w, agent, o->obj)) return 0;
    const WorldAgent* a = &w->agents[agent];
    uint32_t to_quiver = 0;
    if (a->worn.obj[OSRS_WEARPOS_QUIVER] == o->obj && osrs_obj_has(o->obj, OSRS_OBJ_STACKABLE)) {
        uint32_t room = OSRS_OBJ_STACK_LIMIT - a->worn.count[OSRS_WEARPOS_QUIVER];
        to_quiver = o->count < room ? o->count : room;
    }
    if (world_obj_take(w, agent, (uint16_t)t->handle, to_quiver)) return 1;
    w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
    return 0;
}

/** Verb of iop op in the env table, from the cache iop names. */
static inline int world_iop_verb(uint16_t obj, uint8_t op) {
    return op >= 1 && op <= 5 ? (int)(WORLD_ENV_OBJ_OPS[obj] >> (3 * (op - 1)) & 7) : 0;
}

static inline int world_iop_equips(uint16_t obj, uint8_t op) {
    return world_iop_verb(obj, op) == WORLD_ENV_OBJ_VERB_EQUIP;
}

/** The unlock (OSRS_QUEST_UNLOCK_*) wearing obj needs, -1 for none. */
static inline int world_wear_unlock(uint16_t obj) {
    for (int i = 0; i < OSRS_QUEST_WEAR_COUNT; i++)
        if (OSRS_QUEST_WEAR[i][0] == obj) return OSRS_QUEST_WEAR[i][1];
    return -1;
}

/** wiki Special attacks: a weapon change turns the special bar off. */
static inline void world_spec_bar_check(WorldAgent* a) {
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != a->c.spec_obj) a->c.spec_obj = OSRS_OBJ_NONE;
}

/** wiki Lightbearer: equipping or unequipping Lightbearer resets the special attack regeneration timer. */
static inline void world_lightbearer_check(WorldAgent* a, uint16_t ring_before) {
    uint16_t ring_after = a->worn.obj[OSRS_WEARPOS_RING];
    uint16_t lb = ITEM_DATABASE[ITEM_LIGHTBEARER].item_id;
    if (ring_before != ring_after && (ring_before == lb || ring_after == lb))
        a->p.item_effect_state.special_regen_ticks = 0;
}

static inline void world_script_equip(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    int unlock = world_wear_unlock(a->inv.obj[t->handle]);
    if (unlock >= 0 && !osrs_quest_gate_open(a->quest, OSRS_QUEST_UNLOCK_GATES[unlock])) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    uint16_t ring_before = a->worn.obj[OSRS_WEARPOS_RING];
    OsrsEquipResult r = osrs_obj_equip_slot(&a->inv, &a->worn, (int)t->handle, a->p.base);
    world_spec_bar_check(a);
    world_lightbearer_check(a, ring_before);
    if (r == OSRS_EQUIP_LEVEL) w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
    if (r == OSRS_EQUIP_INV_FULL) w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
}

static inline int world_req_var_met(const OsrsWorldReqTerm* t, uint32_t v) {
    return t->kind == OSRS_WORLD_REQ_VAR_EQ ? v == t->value : t->kind == OSRS_WORLD_REQ_VAR_GT ? v > t->value : v < t->value;
}

static inline int world_req_term_met_fare(const WorldAgent* a, const OsrsWorldReqTerm* t, int half_fare) {
    if (t->kind == OSRS_WORLD_REQ_SKILL) return a->p.current[t->id] >= (int)t->value;
    if (t->kind == OSRS_WORLD_REQ_QUEST) return osrs_quest_status(a->quest, t->id) == OSRS_QUEST_DONE;
    if (t->kind == OSRS_WORLD_REQ_ITEM) {
        uint32_t n = osrs_obj_inv_count(&a->inv, t->id);
        for (int s = 0; s < OSRS_WORN_SLOTS; s++) n += a->worn.obj[s] == t->id ? a->worn.count[s] : 0;
        uint32_t need = half_fare && t->id == WORLD_OBJ_COINS ? t->value / 2 : t->value;
        return t->value ? n >= need : !n;
    }
    if (t->kind == OSRS_WORLD_REQ_NEVER) return 0;
    return world_req_var_met(t, osrs_quest_var_get(a->quest, (OsrsQuestVarRef){t->id, t->lo, t->hi}));
}

static inline int world_req_term_met(const WorldAgent* a, const OsrsWorldReqTerm* t) {
    return world_req_term_met_fare(a, t, 0);
}

/** 0 when the agent meets edge requirement r, else the kind of the first ORed run it misses. */
static inline int world_req_unmet_fare(const WorldAgent* a, uint16_t r, int half_fare) {
    int met = 0;
    for (uint32_t i = WORLD_ENV_REQ_FIRST[r]; i < WORLD_ENV_REQ_FIRST[r + 1]; i++) {
        const OsrsWorldReqTerm* t = &WORLD_ENV_REQ_TERM[i];
        met |= world_req_term_met_fare(a, t, half_fare);
        if (t->or_next) continue;
        if (!met) return t->kind;
        met = 0;
    }
    return 0;
}

static inline int world_req_unmet(const WorldAgent* a, uint16_t r) {
    return world_req_unmet_fare(a, r, 0);
}

/* Reach geometry needs only a traversed source and a destination, not a particular loc op. */
static inline int world_traverse_candidate(const OsrsWorldEdge* g) {
    return g->dest != OSRS_WORLD_NO_TILE && (OSRS_WORLD_EDGE_TRAVERSED >> g->source & 1);
}

static inline int world_traverse_edge_blocked(const World* w, uint16_t def, const OsrsWorldEdge* g) {
    uint32_t cid = w->s->loc_def_cache_id[def];
    if (cid == 12349 && g->dest == osrs_world_pack_tile(1866, 5323, 0)) return 1;
    if (cid == 12350 && g->origin == osrs_world_pack_tile(1866, 5323, 0) && g->dest == osrs_world_pack_tile(3213, 3221, 0)) return 1;
    if (cid == 17028 && g->origin == osrs_world_pack_tile(3154, 3743, 0) && g->dest == osrs_world_pack_tile(3154, 3743, 1)) return 1;
    if (cid == 29635 && g->origin == osrs_world_pack_tile(2452, 3231, 0) && g->dest == osrs_world_pack_tile(2452, 9631, 0)) return 1;
    return 0;
}

static inline int world_traverse_matches(const World* w, uint16_t def, uint16_t op, const OsrsWorldEdge* g) {
    return g->op == op && world_traverse_candidate(g) && !world_traverse_edge_blocked(w, def, g);
}

/* A leading NEVER disqualifies the op only if every matching edge has one. */
static inline int world_traverse_req_possible(uint16_t first, uint16_t end) {
    return first == end || WORLD_ENV_REQ_TERM[first].kind != OSRS_WORLD_REQ_NEVER;
}

/** First edge at the nearest origin for this placement and visible op. Requirements never change which side the player is on.
    A non-NULL agent selects the first met alternative at that same origin, keeping the first refusal if none is met. */
static inline const OsrsWorldEdge* world_traverse_pick(const World* w, const WorldTarget* t, uint16_t view, int x, int y, uint32_t plane,
                                                      const WorldAgent* a) {
    if (t->kind != WORLD_TARGET_LOC || t->op < 1 || t->op > 5 || view == WORLD_NONE16 ||
        !(w->loc_def_has_edge[t->type >> 6] & (1ull << (t->type & 63))))
        return NULL;
    uint16_t op = w->s->loc_defs[view].op[t->op - 1];
    WorldLoc l = world_loc_find(w, t->tile, t->type, t->shape_angle);
    if (!op || l.src == WORLD_NONE32 || (l.src & WORLD_LOC_DELTA_BIT)) return NULL;
    const OsrsWorldLoc* p = &w->s->locs[l.src];
    const OsrsWorldEdge* best = NULL;
    int best_d = 1 << 30, open = 0;
    for (uint32_t e = p->edge_first; e < (uint32_t)p->edge_first + p->edge_count; e++) {
        const OsrsWorldEdge* g = &w->s->edges[e];
        if (!world_traverse_matches(w, t->type, op, g)) continue;
        open |= world_traverse_req_possible(WORLD_ENV_REQ_FIRST[g->req], WORLD_ENV_REQ_FIRST[g->req + 1]);
        int dx = abs((int)osrs_world_tile_x(g->origin) - x), dy = abs((int)osrs_world_tile_y(g->origin) - y);
        int d = (dx > dy ? dx : dy) + (osrs_world_tile_plane(g->origin) != plane) * 64;
        if (d < best_d) best_d = d, best = g;
        else if (a && g->origin == best->origin && g->req != best->req && world_req_unmet(a, best->req) && !world_req_unmet(a, g->req))
            best = g;
    }
    return open ? best : NULL;
}

/** Geometry only: script ownership, path finding and graph construction don't depend on the agent's current unlocks. */
static inline const OsrsWorldEdge* world_traverse_edge(const World* w, const WorldTarget* t, uint16_t view, int x, int y, uint32_t plane) {
    return world_traverse_pick(w, t, view, x, y, plane, NULL);
}

static inline const OsrsWorldEdge* world_agent_traversal(const World* w, const WorldAgent* a, const WorldTarget* t, uint16_t view) {
    return world_traverse_pick(w, t, view, a->p.x, a->p.y, a->plane, a);
}

/** The fare edge requirement r takes when met: of each ORed run, its first met term when that term is coins (wiki Resource Area,
    Brimhaven Dungeon: fees paid on every entry; minecart and boat fares likewise). */
static inline uint32_t world_req_fare(const WorldAgent* a, uint16_t r) {
    uint32_t fare = 0;
    int met = 0;
    for (uint32_t i = WORLD_ENV_REQ_FIRST[r]; i < WORLD_ENV_REQ_FIRST[r + 1]; i++) {
        const OsrsWorldReqTerm* t = &WORLD_ENV_REQ_TERM[i];
        if (!met && world_req_term_met(a, t)) met = 1, fare += t->kind == OSRS_WORLD_REQ_ITEM && t->id == WORLD_OBJ_COINS ? t->value : 0;
        if (!t->or_next) met = 0;
    }
    return fare;
}

/* Transports a Tele Block also stops (wiki Tele Block): the Corporeal Beast's cave entrance and the Mage Arena's enter and exit levers, by
   cache loc id. Teleport levers and portals are stopped by their edge source. */
static const uint32_t WORLD_TELEBLOCK_LOCS[] = {678, 9706, 9707};

static inline int world_traverse_teleblocked(const World* w, const WorldAgent* a, const WorldTarget* t, const OsrsWorldEdge* e) {
    if (!world_teleblocked(a, w->tick)) return 0;
    if (e->source == OSRS_WORLD_EDGE_TELEPORTATION_LEVERS || e->source == OSRS_WORLD_EDGE_TELEPORTATION_PORTALS) return 1;
    for (size_t k = 0; k < sizeof(WORLD_TELEBLOCK_LOCS) / sizeof(WORLD_TELEBLOCK_LOCS[0]); k++)
        if (w->s->loc_def_cache_id[t->type] == WORLD_TELEBLOCK_LOCS[k]) return 1;
    return 0;
}

/* Per OsrsWorldReqKind. */
static const WorldMessage WORLD_REQ_MESSAGE[] = {WORLD_MSG_NONE,           WORLD_MSG_CANT_NOW,       WORLD_MSG_LEVEL_TOO_LOW,
                                                 WORLD_MSG_QUEST_REQUIRED, WORLD_MSG_TOOL_REQUIRED,  WORLD_MSG_QUEST_REQUIRED,
                                                 WORLD_MSG_QUEST_REQUIRED, WORLD_MSG_QUEST_REQUIRED};

/** rsmod SkillingSuccessRate: success iff rand8 < threshold, L = min(visible, 99) + invisible. */
static inline int wsk_threshold(int low, int high, int level) {
    int num = 2 * (low * (99 - level) + high * (level - 1)) + 98;
    int t = 1 + (num >= 0 ? num / 196 : -((-num + 195) / 196));
    return t < 0 ? 0 : t > 256 ? 256 : t;
}

static inline int wsk_roll_level(const WorldPlayer* p, uint8_t skill, int invisible) {
    return (p->current[skill] < 99 ? p->current[skill] : 99) + invisible;
}

/** Typeless self hit, at most the hitpoints left; runs low-HP triggers and starts death immediately at 0 HP. */
static inline void w_self_hit_from(World* w, uint32_t agent, int32_t dmg, WorldDeathCause cause) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE || dmg <= 0) return;
    int16_t* hp = &a->p.current[OSRS_SKILL_HITPOINTS];
    int taken = *hp > dmg ? dmg : *hp;
    *hp -= taken;
    world_combat_event_hit(w, agent, agent, taken, WORLD_SWING_SELF, 0);
    if (*hp > 0) {
        world_phoenix(w, agent);
        world_redemption(a);
        world_worn_low_hp(w, agent);
    } else {
        world_death_begin_from(w, agent, cause);
    }
}

static inline void w_self_hit(World* w, uint32_t agent, int32_t dmg) {
    w_self_hit_from(w, agent, dmg, WORLD_DEATH_OTHER);
}

enum { WORLD_RNG_SHORTCUT = 0x10060 };

/** SKILL_SHORTCUT row of cache loc id, NULL for none. */
static inline const SkillShortcut* world_shortcut(uint16_t loc) {
    int lo = 0, hi = SKILL_SHORTCUT_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (SKILL_SHORTCUT[mid].loc < loc) lo = mid + 1;
        else hi = mid;
    }
    return lo < SKILL_SHORTCUT_COUNT && SKILL_SHORTCUT[lo].loc == loc ? &SKILL_SHORTCUT[lo] : NULL;
}

/** A failed shortcut's hit (hp * permille / 1000 + 1, else the flat damage) and poison. */
static inline void world_shortcut_hurt(World* w, uint32_t agent, const SkillShortcut* s) {
    int hp = w->agents[agent].p.current[OSRS_SKILL_HITPOINTS];
    if (s->fail_permille || s->fail_damage) w_self_hit(w, agent, s->fail_permille ? hp * s->fail_permille / 1000 + 1 : s->fail_damage);
    if (s->poison && w->agents[agent].c.life == WORLD_LIFE_ALIVE) world_toxin_poison_agent(w, agent, s->poison);
}

/** Ladders (generic climbs: LostCity ~climb_ladder, anim, p_delay(0), p_telejump keeping the agent's x and y, or, when that tile has no
    step on the far plane, the nearest one over the loc and its border that has: LostCity stairs.rs2 lands a staircase per placement
    past its far end). Agility shortcuts and
    any edge of a loc with a SKILL_SHORTCUT row: the row's anim and fail roll, then the destination and xp after the edge's duration,
    or the fail tile, fail xp, hit and poison after its fail ticks. Transports, levers, portals and boats (LostCity stairs.rs2:
    p_arrivedelay, p_telejump to the destination). An unmet requirement of the edge from the agent's side or a Tele Block on a teleport
    (world_traverse_teleblocked) stops it with a message; a transport's coins term is its fare, paid on the jump. */
static inline int world_tile_landing_ok(const OsrsWorldStatic* s, uint32_t x, uint32_t y, uint32_t plane) {
    return osrs_world_step(s, x, y, plane) != 0 && !(osrs_world_flags(s, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED);
}

static inline int world_transport_landing_ok(const OsrsWorldStatic* s, uint32_t x, uint32_t y, uint32_t plane) {
    if (osrs_world_step(s, x, y, plane) != 0) return 1;
    if (osrs_world_flags(s, x, y, plane) & 0x7FFFFFFFu) return 0;
    for (int ox = -2; ox <= 2; ox++)
        for (int oy = -2; oy <= 2; oy++) {
            uint32_t nx = (uint32_t)((int)x + ox), ny = (uint32_t)((int)y + oy);
            uint32_t z = osrs_world_zone(s, nx, ny, plane);
            if (z == UINT32_MAX) continue;
            uint8_t lt = (uint8_t)(((nx & 7u) << 3) | (ny & 7u));
            for (uint32_t li = s->zone_loc_begin[z]; li < s->zone_loc_begin[z + 1]; li++)
                if (s->locs[li].tile == lt && s->locs[li].edge_count > 0) return 1;
        }
    return 0;
}

static inline uint32_t world_resolve_landing(const OsrsWorldStatic* s, uint32_t dest) {
    if (dest == OSRS_WORLD_NO_TILE) return OSRS_WORLD_NO_TILE;
    uint32_t x = osrs_world_tile_x(dest), y = osrs_world_tile_y(dest), p = osrs_world_tile_plane(dest);
    if (world_transport_landing_ok(s, x, y, p)) return dest;
    uint32_t best_tile = OSRS_WORLD_NO_TILE;
    int best_score = 1 << 30;
    for (int ox = -2; ox <= 2; ox++)
        for (int oy = -2; oy <= 2; oy++) {
            if (!ox && !oy) continue;
            uint32_t nx = (uint32_t)((int)x + ox), ny = (uint32_t)((int)y + oy);
            if (!world_tile_landing_ok(s, nx, ny, p)) continue;
            int cheb = abs(ox) > abs(oy) ? abs(ox) : abs(oy);
            int score = cheb * 8 + abs(ox) + abs(oy);
            if (score < best_score) best_score = score, best_tile = osrs_world_pack_tile(nx, ny, p);
        }
    return best_tile;
}

static inline int world_generic_climb(const OsrsWorldEdge* e) {
    return e->source == OSRS_WORLD_EDGE_GENERIC_CLIMB_UP || e->source == OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN;
}

static inline WorldMessage world_climb_landing(const World* w, const WorldAgent* a, const WorldTarget* t, const OsrsWorldEdge* e, uint32_t* dest) {
    int dx = (int)osrs_world_tile_x(e->dest) - (int)osrs_world_tile_x(e->origin), dy = (int)osrs_world_tile_y(e->dest) - (int)osrs_world_tile_y(e->origin);
    uint32_t p = osrs_world_tile_plane(e->dest);
    WorldRect r = world_target_rect(w, t);
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    if ((cid == 245 || cid == 246) && !dx && !dy) {
        static const int8_t SDX[4] = {0, 1, 0, -1}, SDY[4] = {1, 0, -1, 0};
        uint8_t ang = t->shape_angle & 3;
        uint32_t x = (uint32_t)(r.x + SDX[ang]), y = (uint32_t)(r.y + SDY[ang]);
        if (!osrs_world_step(w->s, x, y, p) || (osrs_world_walk_flags(osrs_world_flags(w->s, x, y, p)) & COLLISION_BLOCKED))
            return WORLD_MSG_NOTHING_INTERESTING;
        *dest = osrs_world_pack_tile(x, y, p);
        return WORLD_MSG_NONE;
    }
    int lx = a->p.x, ly = a->p.y;
    int best = world_tile_landing_ok(w->s, (uint32_t)(lx + dx), (uint32_t)(ly + dy), p) ? 0 : 1 << 30;
    for (int x = r.x - 1; x <= r.x + r.w && best; x++)
        for (int y = r.y - 1; y <= r.y + r.h; y++) {
            int d = abs(x - a->p.x) > abs(y - a->p.y) ? abs(x - a->p.x) : abs(y - a->p.y);
            if (d < best && world_tile_landing_ok(w->s, (uint32_t)(x + dx), (uint32_t)(y + dy), p)) best = d, lx = x, ly = y;
        }
    if (best == (1 << 30)) return WORLD_MSG_CANT_REACH;
    *dest = osrs_world_pack_tile((uint32_t)(lx + dx), (uint32_t)(ly + dy), p);
    return WORLD_MSG_NONE;
}

static inline void world_script_traverse(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    const OsrsWorldEdge* e = world_agent_traversal(w, a, t, world_loc_view(w, a, t->type));
    if (!e) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    int unmet = world_req_unmet(a, e->req);
    if (unmet) {
        w_message(w, agent, WORLD_REQ_MESSAGE[unmet]);
        return;
    }
    if (world_traverse_teleblocked(w, a, t, e)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (world_generic_climb(e)) {
        WorldMessage err = world_climb_landing(w, a, t, e, &a->cold->force_dest);
        if (err) w_message(w, agent, err);
        else w_delay(w, agent, 0, WORLD_SCRIPT_TRAVERSE_LAND, t, 0);
        return;
    }
    const SkillShortcut* s = world_shortcut((uint16_t)w->s->loc_def_cache_id[t->type]);
    if (!s && e->source != OSRS_WORLD_EDGE_AGILITY_SHORTCUTS) {
        if (w_arrive_delay(w, agent, WORLD_SCRIPT_TRAVERSE, t, 0)) return;
        uint32_t dest = world_resolve_landing(w->s, e->dest);
        if (dest == OSRS_WORLD_NO_TILE) {
            w_message(w, agent, WORLD_MSG_CANT_REACH);
            return;
        }
        w_inv_del(w, agent, WORLD_OBJ_COINS, world_req_fare(a, e->req));
        w_teleport(w, agent, dest);
        if (e->source == OSRS_WORLD_EDGE_FAIRY_RINGS || e->source == OSRS_WORLD_EDGE_SPIRIT_TREES ||
            e->source == OSRS_WORLD_EDGE_TELEPORTATION_LEVERS || e->source == OSRS_WORLD_EDGE_TELEPORTATION_PORTALS)
            w->tally[agent].teleports++;
        return;
    }
    a->cold->force_dest = e->dest;
    uint32_t ticks = e->duration;
    int32_t arg = s ? s->xp_tenths : 0;
    if (s && s->anim != WORLD_NONE16) w_anim(w, agent, s->anim);
    if (s && (s->fail_low | s->fail_high) &&
        (int)world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_SHORTCUT), 256) >=
            wsk_threshold(s->fail_low, s->fail_high, wsk_roll_level(&a->p, OSRS_SKILL_AGILITY, 0))) {
        w_stat_advance(w, agent, OSRS_SKILL_AGILITY, s->fail_xp_tenths);
        if (s->fail_plane >= 0) a->cold->force_dest = osrs_world_pack_tile((uint32_t)s->fail_x, (uint32_t)s->fail_y, (uint32_t)s->fail_plane);
        else a->cold->force_dest = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
        ticks = s->fail_ticks;
        arg = ~(int32_t)(s - SKILL_SHORTCUT);
    }
    w_delay(w, agent, ticks ? ticks - 1u : 0, WORLD_SCRIPT_TRAVERSE_LAND, t, arg);
}

/** The first travel row of npc spawn i's op (WORLD_ENV_NPC_TRAVEL; a quest multinpc has one per view carrying the op, the same options
    in each), NULL when that op travels nowhere. */
static inline const WorldEnvNpcTravel* world_npc_travel(uint32_t i, uint8_t op) {
    uint32_t lo = 0, hi = WORLD_ENV_NPC_TRAVELS, key = i << 3 | op;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if ((WORLD_ENV_NPC_TRAVEL[mid].spawn << 3 | WORLD_ENV_NPC_TRAVEL[mid].op) < key) lo = mid + 1;
        else hi = mid;
    }
    return lo < WORLD_ENV_NPC_TRAVELS && (WORLD_ENV_NPC_TRAVEL[lo].spawn << 3 | WORLD_ENV_NPC_TRAVEL[lo].op) == key ? &WORLD_ENV_NPC_TRAVEL[lo] : NULL;
}

/** The travel row of npc spawn i's op the agent's view of npc type carries, NULL when it sees none. */
static inline const WorldEnvNpcTravel* world_npc_travel_seen(const WorldAgent* a, uint32_t i, uint8_t op, uint16_t type) {
    for (const WorldEnvNpcTravel* r = world_npc_travel(i, op); r && r < WORLD_ENV_NPC_TRAVEL + WORLD_ENV_NPC_TRAVELS && r->spawn == i && r->op == op; r++)
        if (r->view == WORLD_NONE16 || world_quest_view(a, OSRS_QUEST_MULTI_NPC, type) == r->view) return r;
    return NULL;
}

/* The voyage of an npc transport: OpenRune ShipTravel.kt sailFerry, delay 1 + 4, then the telejump. */
#define WORLD_SAIL_TICKS 5

/** Option o of an npc travel: an unmet requirement stops it with a message, else the fare is paid and the agent lands after the voyage. */
static inline void world_npc_sail(World* w, uint32_t agent, const WorldTarget* t, const WorldEnvNpcTravelOpt* o) {
    WorldAgent* a = &w->agents[agent];
    const OsrsWorldEdge* g = &w->s->edges[o->edge];
    int half = g->source == OSRS_WORLD_EDGE_CHARTER_SHIPS && osrs_quest_status(a->quest, OSRS_QUEST_CABINFEVER) == OSRS_QUEST_DONE;
    int unmet = world_req_unmet_fare(a, g->req, half);
    if (unmet) {
        w_message(w, agent, WORLD_REQ_MESSAGE[unmet]);
        return;
    }
    w_inv_del(w, agent, WORLD_ENV_FARE_OBJ, half ? o->fare / 2 : o->fare);
    a->cold->force_dest = g->dest;
    w_delay(w, agent, WORLD_SAIL_TICKS - 1, WORLD_SCRIPT_TRAVERSE_LAND, t, 0);
}

/** Npc transports (world.bin ships, boats, charters on an npc op): one option sails at once, more open a menu of them, window row k the
    k-th; the menu's click picks it. A quest multinpc travels only while the agent sees the view carrying the op. */
static inline void world_script_npc_travel(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (t->kind == WORLD_TARGET_IF) {
        const WorldTarget m = a->cold->modal_target;
        w_close_modal(w, agent);
        const WorldEnvNpcTravel* r = world_npc_travel_seen(a, m.handle, m.op, m.type);
        if (!r || t->op < 1 || t->op > r->n) return;
        world_npc_sail(w, agent, &m, &WORLD_ENV_NPC_TRAVEL_OPT[r->first + t->op - 1]);
        return;
    }
    const WorldEnvNpcTravel* r = world_npc_travel_seen(a, t->handle, t->op, t->type);
    if (!r) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    if (r->n == 1) world_npc_sail(w, agent, t, &WORLD_ENV_NPC_TRAVEL_OPT[r->first]);
    else w_pause(w, agent, WORLD_MODAL_DIALOG, WORLD_SCRIPT_NPC_TRAVEL, t, 0);
}

static inline uint16_t world_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_OBJ && t->op == 3 && trigger == WORLD_TRIGGER_OP) {
        uint16_t content = world_content_target_script(w, t, trigger);
        return content ? content : WORLD_SCRIPT_OBJ_TAKE;
    }
    /* A targeted spell is not the ordinary op on a shopkeeper, raid NPC or scenery. */
    if (t->op == WORLD_OP_SPELL && (t->kind == WORLD_TARGET_NPC || t->kind == WORLD_TARGET_PLAYER ||
                                    t->kind == WORLD_TARGET_LOC || t->kind == WORLD_TARGET_OBJ)) {
        if (t->kind == WORLD_TARGET_NPC) {
            uint16_t spell = world_midgame_target_script(w, t, trigger);
            if (spell) return spell;
        }
        return world_content_target_script(w, t, trigger);
    }
    uint16_t cox = world_cox_target_script(w, t, trigger);
    if (cox) return cox;
    uint16_t toa = world_toa_target_script(w, t, trigger);
    if (toa) return toa;
    uint16_t tz = world_tzhaar_target_script(w, t, trigger);
    if (tz) return tz;
    uint16_t nm = world_nex_moons_target_script(w, t, trigger);
    if (nm) return nm;
    uint16_t tob = world_tob_target_script(w, t, trigger);
    if (tob) return tob;
    uint16_t gc = world_gc_target_script(w, t, trigger);
    if (gc) return gc;
    uint16_t skb = world_skilling_boss_target_script(w, t, trigger);
    if (skb) return skb;
    uint16_t dt2 = world_dt2_nm_target_script(w, t, trigger);
    if (dt2) return dt2;
    uint16_t mbi = world_minigames_bis_target_script(w, t, trigger);
    if (mbi) return mbi;
    uint16_t mg = world_midgame_target_script(w, t, trigger);
    if (mg) return mg;
    uint16_t combat = world_combat_target_script(w, t, trigger);
    if (combat) return combat;
    uint16_t content = world_content_target_script(w, t, trigger);
    if (content || trigger != WORLD_TRIGGER_OP) return content;
    if (t->kind == WORLD_TARGET_HELD && world_iop_equips(t->type, t->op)) return WORLD_SCRIPT_EQUIP;
    if (t->kind == WORLD_TARGET_LOC && world_loc_traversed(w, t) && !world_content_target_script(w, t, WORLD_TRIGGER_AP)) return WORLD_SCRIPT_TRAVERSE;
    if (t->kind == WORLD_TARGET_NPC && t->op >= 1 && t->op <= 5 && t->handle < w->s->npc_spawn_count && world_npc_travel(t->handle, t->op))
        return WORLD_SCRIPT_NPC_TRAVEL;
    return WORLD_SCRIPT_NONE;
}

/** The origin of the edge loc target t's op takes from where a stands, when the op is the engine's traversal and that origin does not
    touch the loc (stepping stones and log crossings over water), else OSRS_WORLD_NO_TILE: a click walks there and the op runs from it
    (Void SteppingStones.kt walks to the start tile). */
static inline uint32_t world_far_origin(const World* w, const WorldAgent* a, const WorldTarget* t) {
    if (!(w->loc_def_has_edge[t->type >> 6] & (1ull << (t->type & 63)))) return OSRS_WORLD_NO_TILE;
    const OsrsWorldEdge* e = world_traverse_edge(w, t, world_loc_view(w, a, t->type), a->p.x, a->p.y, a->plane);
    if (!e || osrs_world_tile_plane(e->origin) != a->plane ||
        world_loc_touch(w, t, (int)osrs_world_tile_x(e->origin), (int)osrs_world_tile_y(e->origin)) ||
        world_target_script(w, t, WORLD_TRIGGER_OP) != WORLD_SCRIPT_TRAVERSE)
        return OSRS_WORLD_NO_TILE;
    return e->origin;
}

static inline void world_run_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    switch (script) {
        case WORLD_SCRIPT_OBJ_TAKE: world_script_obj_take(w, agent, t); return;
        case WORLD_SCRIPT_EQUIP: world_script_equip(w, agent, t); return;
        case WORLD_SCRIPT_FORCE_WALK: world_script_force_walk(w, agent, t, arg); return;
        case WORLD_SCRIPT_TRAVERSE: world_script_traverse(w, agent, t); return;
        case WORLD_SCRIPT_NPC_TRAVEL: world_script_npc_travel(w, agent, t); return;
        case WORLD_SCRIPT_TRAVERSE_LAND:
            w_teleport(w, agent, w->agents[agent].cold->force_dest);
            if (arg < 0) world_shortcut_hurt(w, agent, &SKILL_SHORTCUT[~arg]);
            else if (arg) w_stat_advance(w, agent, OSRS_SKILL_AGILITY, (uint32_t)arg);
            return;
        case WORLD_SCRIPT_COX: world_cox_script(w, agent, t); return;
        case WORLD_SCRIPT_TOA: world_toa_script(w, agent, t); return;
        case WORLD_SCRIPT_ZULRAH: world_zulrah_script(w, agent, t); return;
        case WORLD_SCRIPT_TZHAAR: world_tzhaar_script(w, agent, t); return;
        case WORLD_SCRIPT_SLAYER_BOSS: world_slayer_boss_script(w, agent, t); return;
        case WORLD_SCRIPT_NEX_MOONS: world_nex_moons_script(w, agent, t); return;
        case WORLD_SCRIPT_TOB: world_tob_script(w, agent, t); return;
        case WORLD_SCRIPT_GAUNTLET_COLO: world_gc_script(w, agent, t); return;
        case WORLD_SCRIPT_SKILLING_BOSS: world_skilling_boss_script(w, agent, t); return;
        case WORLD_SCRIPT_DT2_NIGHTMARE: world_dt2_nm_script(w, agent, t); return;
        case WORLD_SCRIPT_MINIGAMES_BIS: world_minigames_bis_script(w, agent, t); return;
        case WORLD_SCRIPT_MIDGAME_BOSS: world_midgame_script(w, agent, t); return;
        default:
            if (script < WORLD_SCRIPT_CONTENT_FIRST) world_combat_script(w, agent, script, t);
            else world_content_script(w, agent, script, t, arg);
    }
}

static inline void world_script_force_walk(World* w, uint32_t agent, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    int x = a->p.x, y = a->p.y, tx = (int)osrs_world_tile_x(a->cold->force_dest), ty = (int)osrs_world_tile_y(a->cold->force_dest);
    int dx = (tx > x) - (tx < x), dy = (ty > y) - (ty < y);
    if (!dx && !dy) {
        uint16_t script = a->cold->force_script;
        a->cold->force_script = WORLD_SCRIPT_NONE;
        world_run_script(w, agent, script, t, arg);
        return;
    }
    w_teleport(w, agent, osrs_world_pack_tile((uint32_t)(x + dx), (uint32_t)(y + dy), osrs_world_tile_plane(a->cold->force_dest)));
    a->cold->anim = a->cold->force_anim, a->cold->anim_tick = w->tick;
    w_delay(w, agent, 0, WORLD_SCRIPT_FORCE_WALK, t, arg);
}

/* ---- input ---- */

static inline void world_clear_pending_action(World* w, uint32_t agent) {
    w->agents[agent].ix.kind = WORLD_TARGET_NONE;
    w_close_modal(w, agent);
}

/** An op on a held or worn obj t: runs at once, "Nothing interesting happens." without a script; returns the script. */
static inline uint16_t world_item_op(World* w, uint32_t agent, const WorldTarget* t) {
    world_clear_pending_action(w, agent);
    uint16_t script = world_target_script(w, t, WORLD_TRIGGER_OP);
    if (script) world_run_script(w, agent, script, t, 0);
    else w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
    return script;
}

/** OPHELD / OPHELDU on held slot (use_obj from use_slot for WORLD_OP_USE). */
static inline void world_held_op(World* w, uint32_t agent, uint8_t slot, uint8_t op, uint16_t use_obj, uint8_t use_slot) {
    const WorldTarget h = {.handle = slot, .type = w->agents[agent].inv.obj[slot], .kind = WORLD_TARGET_HELD, .op = op, .use_obj = use_obj,
                           .use_slot = use_slot};
    w->tally[agent].uses += world_item_op(w, agent, &h) && op == WORLD_OP_USE;
}

/** Worn interface Remove on wearpos: into the inventory, cancelling the pending action like any inventory action. */
static inline void world_unequip(World* w, uint32_t agent, uint8_t wearpos) {
    WorldAgent* a = &w->agents[agent];
    world_clear_pending_action(w, agent);
    uint16_t ring_before = a->worn.obj[OSRS_WEARPOS_RING];
    if (!osrs_obj_worn_take_off(&a->inv, &a->worn, wearpos, -1)) w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
    world_spec_bar_check(a);
    world_lightbearer_check(a, ring_before);
}

/** The target and route of agent's click in (the delay and the other heads aside); 0 when it targets nothing. */
static inline int world_click(const World* w, uint32_t agent, const WorldInput* in, WorldTarget* t, EncounterRouteInput* r) {
    const WorldAgent* a = &w->agents[agent];
    uint16_t use_obj = in->op == WORLD_OP_USE ? a->inv.obj[in->inv_slot] : in->op == WORLD_OP_SPELL ? (uint16_t)(in->spell - 1u) : OSRS_OBJ_NONE;
    if (in->op == WORLD_OP_USE && use_obj == OSRS_OBJ_NONE) return 0;
    *t = (WorldTarget){.tile = in->tile, .handle = in->handle, .type = in->type, .kind = WORLD_TARGET_NONE, .op = in->op,
                     .shape_angle = in->shape_angle, .ap_range = WORLD_DEFAULT_AP_RANGE, .use_obj = use_obj,
                     .use_slot = in->op == WORLD_OP_USE ? in->inv_slot : 0};
    *r = (EncounterRouteInput){.target_size = 1, .target_kind = ENCOUNTER_ROUTE_TARGET_TILE};
    switch (in->click) {
        case WORLD_CLICK_WALK:
            if (osrs_world_tile_plane(in->tile) != a->plane) return 0;
            r->target_x = (int)osrs_world_tile_x(in->tile), r->target_y = (int)osrs_world_tile_y(in->tile);
            break;
        case WORLD_CLICK_LOC: {
            WorldLoc l = world_loc_find(w, in->tile, in->type, in->shape_angle);
            if (l.src == WORLD_NONE32 || osrs_world_tile_plane(in->tile) != a->plane) return 0;
            t->kind = WORLD_TARGET_LOC;
            uint32_t far = world_far_origin(w, a, t);
            if (far != OSRS_WORLD_NO_TILE) {
                r->target_x = (int)osrs_world_tile_x(far), r->target_y = (int)osrs_world_tile_y(far);
                break;
            }
            r->target_kind = ENCOUNTER_ROUTE_TARGET_LOC_REACH;
            r->target_x = (int)osrs_world_tile_x(in->tile), r->target_y = (int)osrs_world_tile_y(in->tile);
            r->loc = world_loc_reach(w, t);
            break;
        }
        case WORLD_CLICK_NPC: {
            if (in->handle >= w->npc_count || !world_npc_active(w, in->handle)) return 0;
            if (!world_npc_clickable_by(w, in->handle, agent)) return 0;
            const WorldNpc* n = &w->npcs[in->handle];
            if (!world_npc_targetable(n) || n->plane != a->plane) return 0;
            t->kind = WORLD_TARGET_NPC, t->type = world_npc_type(w, in->handle);
            r->target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY;
            r->target_x = n->x, r->target_y = n->y, r->target_size = n->size;
            break;
        }
        case WORLD_CLICK_OBJ: {
            uint16_t i = world_obj_find(w, in->tile, in->type, agent);
            if (i == WORLD_NONE16 || osrs_world_tile_plane(in->tile) != a->plane) return 0;
            t->kind = WORLD_TARGET_OBJ, t->handle = i, t->gen = w->objs[i].gen;
            r->target_kind = ENCOUNTER_ROUTE_TARGET_OBJ;
            r->target_x = (int)osrs_world_tile_x(in->tile), r->target_y = (int)osrs_world_tile_y(in->tile);
            break;
        }
        case WORLD_CLICK_PLAYER: {
            if (in->handle >= w->agent_count || in->handle == agent) return 0;
            const WorldAgent* b = &w->agents[in->handle];
            if (!b->placed || b->plane != a->plane) return 0;
            if (in->op == WORLD_PLAYER_FOLLOW_OP && b->ix.kind == WORLD_TARGET_PLAYER &&
                b->ix.op == WORLD_PLAYER_FOLLOW_OP && b->ix.handle == agent) return 0;
            t->kind = WORLD_TARGET_PLAYER;
            r->target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY;
            r->target_x = b->p.x, r->target_y = b->p.y;
            break;
        }
        case WORLD_CLICK_GRAVE: {
            const WorldGrave* g = &w->combat.graves[agent];
            if (!g->n || osrs_world_tile_plane(g->tile) != a->plane) return 0;
            t->kind = WORLD_TARGET_GRAVE, t->handle = agent, t->tile = g->tile;
            t->op = in->op == 2 ? 2 : 1, t->ap_range = WORLD_GRAVE_AP_RANGE;
            r->target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY;
            r->target_x = (int)osrs_world_tile_x(g->tile), r->target_y = (int)osrs_world_tile_y(g->tile);
            break;
        }
        default: return 0;
    }
    return 1;
}

/** The move speed agent's input in leaves it at before its click. */
static inline uint8_t world_input_speed(const WorldAgent* a, const WorldInput* in) {
    return in->if_op == WORLD_IF_RUN_ON && a->p.run_energy >= OSRS_RUN_ENERGY_UNITS_PER_PERCENT ? WORLD_MOVE_RUN
           : in->if_op == WORLD_IF_RUN_OFF                                                     ? WORLD_MOVE_WALK
                                                                                               : a->move_speed;
}

/** The iop of obj's Drop verb in the env tables (a bloated toad's Drop is iop 1, its iop 5 Release), 5 when they list none. */
static inline uint8_t world_obj_drop_iop(uint16_t obj) {
    for (int k = 0; k < 5; k++)
        if ((WORLD_ENV_OBJ_OPS[obj] >> (3 * k) & 7) == WORLD_ENV_OBJ_VERB_DROP) return (uint8_t)(k + 1);
    return 5;
}

/** The route of agent's click in, at the speed in leaves it at, into its route_pre: kept when route_pre holds it, from the memo when
    that holds it, else solved. Reads the world and writes route_pre[agent] only, so agents presolve on any thread; world_agent_route
    takes it when its key still matches. */
static inline void world_route_presolve(World* w, WorldScratch* sc, uint32_t agent, const WorldInput* in) {
    const WorldAgent* a = &w->agents[agent];
    WorldTarget t;
    EncounterRouteInput r;
    if (!in->click || a->delay_state == WORLD_DELAY_ACTIVE || !world_click(w, agent, in, &t, &r)) return;
    WORLD_PROF_BEGIN(sc, WORLD_PROF_INPUT);
    world_route_cached(w, sc, a, world_input_speed(a, in), r);
    WORLD_PROF_END(sc, WORLD_PROF_INPUT);
}

static inline void world_agent_input(World* w, WorldScratch* sc, uint32_t agent, const WorldInput* in) {
    if (!world_input_any(in)) return;
    WorldAgent* a = &w->agents[agent];
    a->c.input_tick = w->tick;
    int intro = world_death_intro_active(a);
    if (intro) {
        if (!in->modal_op || in->modal_op == WORLD_MODAL_OP_CLOSE) return;
    } else {
        a->move_speed = world_input_speed(a, in);
        if (in->if_op == WORLD_IF_CLOSE_MODAL) w_close_modal(w, agent);
        if (in->if_op == WORLD_IF_BUTTON) {
            const WorldTarget b = {.handle = in->button, .type = WORLD_MODAL_NONE, .kind = WORLD_TARGET_IF};
            uint16_t s = world_target_script(w, &b, WORLD_TRIGGER_OP);
            if (!s) world_abort("interface button has no owner, its SIDE class must stay masked");
            world_run_script(w, agent, s, &b, 0);
        }
        if (in->autocast) world_autocast_pick(w, agent, (uint16_t)(in->autocast - 1u));
    }
    if (a->delay_state == WORLD_DELAY_ACTIVE) return;
    int skip_click = 0;
    if (in->modal_op == WORLD_MODAL_OP_CLOSE) {
        if (a->modal != WORLD_MODAL_NONE) w_close_modal(w, agent);
        skip_click = 1;
    } else if (in->modal_op && a->modal == WORLD_MODAL_NONE) {
        w->tally[agent].stale_buttons++;
    } else if (in->modal_op) {
        const WorldTarget m = {.tile = in->modal_value, .handle = in->modal_slot, .type = a->modal, .kind = WORLD_TARGET_IF, .op = in->modal_op};
        uint16_t s = a->cold->modal_script ? a->cold->modal_script : world_target_script(w, &m, WORLD_TRIGGER_OP);
        if (s) world_run_script(w, agent, s, &m, 0);
        if (intro) return; /* Leave also consumes the entire input. */
        skip_click = 1;
    }
    int inv_slot_occupied = in->inv_op && in->inv_slot < OSRS_INVENTORY_SIZE && a->inv.obj[in->inv_slot] != OSRS_OBJ_NONE;
    uint32_t held_mut = 0;
    static const int HELD_NORMAL[WORLD_HELD_EXTRA] = {0, 1, 2};
    static const int HELD_COMBO[WORLD_HELD_EXTRA] = {0, 2, 1};
    const int* held_order = in->held_iop[1] && a->inv.obj[in->held_slot[1]] != OSRS_OBJ_NONE &&
                                    world_obj_is_combo_food(a->inv.obj[in->held_slot[1]])
                                ? HELD_COMBO
                                : HELD_NORMAL;
    for (int k = 0; k < WORLD_HELD_EXTRA; k++) {
        int i = held_order[k];
        uint8_t s = in->held_slot[i];
        if (!in->held_iop[i] || a->inv.obj[s] == OSRS_OBJ_NONE) continue;
        uint32_t prev_rev = a->inv.rev;
        world_held_op(w, agent, s, in->held_iop[i], OSRS_OBJ_NONE, 0);
        if (a->inv.rev != prev_rev) held_mut |= 1u << s;
    }
    if (in->worn && a->worn.obj[in->worn - 1] != OSRS_OBJ_NONE) {
        const WorldTarget t = {.handle = in->worn - 1u, .type = a->worn.obj[in->worn - 1], .kind = WORLD_TARGET_WORN, .op = in->worn_op};
        if (in->worn_op) {
            world_item_op(w, agent, &t);
            if (a->modal != WORLD_MODAL_NONE) skip_click = 1;
        } else {
            world_unequip(w, agent, (uint8_t)(in->worn - 1));
        }
    }
    uint16_t dropped_obj = OSRS_OBJ_NONE;
    if (inv_slot_occupied && !(held_mut & (1u << in->inv_slot)) && a->inv.obj[in->inv_slot] != OSRS_OBJ_NONE) {
        if (in->inv_op == WORLD_INV_DROP) {
            dropped_obj = a->inv.obj[in->inv_slot];
            uint8_t iop = world_obj_drop_iop(dropped_obj);
            const WorldTarget dropped = {.handle = in->inv_slot, .type = dropped_obj, .kind = WORLD_TARGET_HELD, .op = iop};
            if (world_quest_target_script(w, &dropped, WORLD_TRIGGER_OP)) {
                world_held_op(w, agent, in->inv_slot, iop, OSRS_OBJ_NONE, 0);
            } else {
                world_clear_pending_action(w, agent);
                world_obj_drop_slot(w, agent, in->inv_slot, 1);
            }
        } else if (in->inv_op == WORLD_INV_OP) {
            world_held_op(w, agent, in->inv_slot, in->inv_iop, OSRS_OBJ_NONE, 0);
            if (a->modal != WORLD_MODAL_NONE) skip_click = 1;
        } else if (in->inv_op == WORLD_INV_USE && in->inv_target < OSRS_INVENTORY_SIZE && in->inv_target != in->inv_slot &&
                   !(held_mut & (1u << in->inv_target)) && a->inv.obj[in->inv_target] != OSRS_OBJ_NONE) {
            world_held_op(w, agent, in->inv_target, WORLD_OP_USE, a->inv.obj[in->inv_slot], in->inv_slot);
            if (a->modal != WORLD_MODAL_NONE) skip_click = 1;
        }
    }
    if (in->spell && in->op != WORLD_OP_SPELL) {
        if (in->inv_slot >= OSRS_INVENTORY_SIZE) world_abort("spell input inv_slot past the inventory");
        world_clear_pending_action(w, agent);
        WorldTarget c = {.tile = in->inv_slot | (uint32_t)a->inv.obj[in->inv_slot] << 8, .type = (uint16_t)(in->spell - 1u), .kind = WORLD_TARGET_SPELL, .op = 1};
        uint16_t s = world_target_script(w, &c, WORLD_TRIGGER_OP);
        if (s) world_run_script(w, agent, s, &c, 0);
        else w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        if (SKILL_ROWS[c.type].kind == SKILL_ROW_SPELL && SKILL_SPELL[SKILL_ROWS[c.type].aux].type == SKILL_SPELL_HOME) skip_click = 1;
    }
    if (!in->click || skip_click || a->delay_state == WORLD_DELAY_ACTIVE) return;
    if (dropped_obj != OSRS_OBJ_NONE && in->click == WORLD_CLICK_OBJ && in->type == dropped_obj) return;
    WorldTarget t;
    EncounterRouteInput r;
    if (!world_click(w, agent, in, &t, &r)) return;
    if (dropped_obj != OSRS_OBJ_NONE && t.kind == WORLD_TARGET_OBJ &&
        w->objs[t.handle].owner == agent && w->objs[t.handle].despawn_tick == w->tick + 300u)
        return;
    world_clear_pending_action(w, agent);
    w_face_target(w, a, &t);
    a->ix = t;
    if (t.kind == WORLD_TARGET_LOC)
        w->agent_ix_cache[agent] = (WorldAgentIxCache){w->loc_clock, t.tile, t.type, t.shape_angle, 1};
    world_agent_route(w, sc, a, r);
}

/* ---- agent turn ---- */

static inline void world_freeze_release(const World* w, WorldAgent* a) {
    a->c.q->freezer = 0;
    if (w->tick < a->frozen_until) {
        a->frozen_until = w->tick;
        a->c.q->freeze_immune_until = w->tick + OSRS_FREEZE_IMMUNE_TICKS;
    }
}

/** wiki Freeze: a player's freeze on a player holds only while the two stand within OSRS_PVP_FREEZE_RANGE on x and y (any plane); past it
    the freeze ends now and its immunity starts. */
static inline int world_freeze_holds(World* w, WorldAgent* a) {
    if (w->tick >= a->frozen_until) return 0;
    if (!a->c.q->freezer) return 1;
    const WorldAgent* f = &w->agents[a->c.q->freezer - 1];
    if (abs(f->p.x - a->p.x) <= OSRS_PVP_FREEZE_RANGE && abs(f->p.y - a->p.y) <= OSRS_PVP_FREEZE_RANGE) return 1;
    world_freeze_release(w, a);
    return 0;
}

/** Advances agent up to 1 (walk) or 2 (run) steps along a->route_xy, straight before diagonal, popping each waypoint
    immediately upon arrival (rsmod PlayerMovementProcessor.kt, LostCity PathingEntity.ts). Thread-safe per agent. */
static inline uint8_t world_agent_move_steps(World* w, uint32_t agent, WorldZone** cur_z_out) {
    WorldAgent* a = &w->agents[agent];
    *cur_z_out = NULL;
    if (a->route_i >= a->route_n && w->tick >= a->frozen_until) return 0;
    if (world_freeze_holds(w, a)) return 0;
    int steps = a->move_speed == WORLD_MOVE_RUN ? 2 : 1;
    uint32_t pl = a->plane;
    uint32_t cur_zone = WORLD_NONE32;
    WorldZone* cur_z = NULL;
    const uint8_t* cur_steps = NULL;
    while (a->steps_taken < steps && a->route_i < a->route_n) {
        int x = a->p.x, y = a->p.y, tx = a->route_xy[a->route_i][0], ty = a->route_xy[a->route_i][1];
        if (x == tx && y == ty) {
            a->route_i++;
            continue;
        }
        int adx = tx > x ? tx - x : x - tx, ady = ty > y ? ty - y : y - ty;
        int dx = adx >= ady ? (tx > x) - (tx < x) : 0, dy = ady >= adx ? (ty > y) - (ty < y) : 0;
        uint32_t zone = osrs_world_zone(w->s, (uint32_t)x, (uint32_t)y, pl);
        if (zone != cur_zone) {
            cur_zone = zone;
            cur_z = world_zone_find(w, zone);
            cur_steps = cur_z && cur_z->overlay != WORLD_NONE16 ? w->overlays[cur_z->overlay].step : osrs_world_zone_steps(w->s, zone);
        }
        if (!(cur_steps[osrs_world_zone_tile((uint32_t)x, (uint32_t)y)] & world_step_bit(dx, dy))) {
            a->route_n = a->route_i = 0;
            break;
        }
        int sx = x + dx, sy = y + dy;
        if (__builtin_expect(w->tzhaar != NULL, 0) &&
            (world_tzhaar_tile_blocked(w, agent, sx, sy) ||
             (dx && dy && (world_tzhaar_tile_blocked(w, agent, sx, y) || world_tzhaar_tile_blocked(w, agent, x, sy))))) {
            a->route_n = a->route_i = 0;
            break;
        }
        a->last_step_x = (uint16_t)x, a->last_step_y = (uint16_t)y;
        a->p.x = sx, a->p.y = sy;
        a->steps_taken++;
        if (sx == tx && sy == ty) a->route_i++;
    }
    *cur_z_out = cur_z;
    return a->steps_taken;
}

/** Walks (1 step) or runs (2) along the waypoints, straight before diagonal between checkpoints. A blocked step ends the route. */
static inline void world_agent_move(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    uint32_t x0 = (uint32_t)a->p.x, y0 = (uint32_t)a->p.y, pl = a->plane;
    WorldZone* cur_z = NULL;
    if (!world_agent_move_steps(w, agent, &cur_z)) return;
    w->tally[agent].walked += a->steps_taken;
    uint32_t nx = (uint32_t)a->p.x, ny = (uint32_t)a->p.y;
    if (((x0 ^ nx) | (y0 ^ ny)) >> 3 == 0) {
        WorldZone* z = __builtin_expect(cur_z != NULL, 1) ? cur_z : world_zone_get(w, osrs_world_zone(w->s, nx, ny, pl));
        z->occ_player = (z->occ_player & ~(1ull << osrs_world_zone_tile(x0, y0))) | (1ull << osrs_world_zone_tile(nx, ny));
        a->last_movement = w->tick + 1;
        if (__builtin_expect(a->watch_plane != pl || a->watch_box[0] != (uint16_t)((nx >> 3) - WORLD_WATCH_ZONES) ||
                                 a->watch_box[1] != (uint16_t)((ny >> 3) - WORLD_WATCH_ZONES),
                             0))
            world_agent_watch(w, agent);
    } else {
        if ((x0 ^ nx) >> 6 || (y0 ^ ny) >> 6) world_tally_region(w, agent);
        world_occupy(w, x0, y0, pl, 1, 0, 0);
        world_occupy(w, nx, ny, pl, 1, 0, 1);
        a->last_movement = w->tick + 1;
        world_agent_watch(w, agent);
    }
    world_agent_hunt_sync(w, agent);
    world_quest_moved(w, agent, (int)x0, (int)y0);
    if (__builtin_expect(w->toa != NULL, 0)) world_toa_moved(w, agent, (int)x0, (int)y0);
    if (__builtin_expect(w->tob != NULL, 0)) world_tob_moved(w, agent, (int)x0, (int)y0);
    world_combat_moved(w, agent);
}

/** Run energy units lost on a tick the agent ran two tiles (wiki Energy, rsmod PlayerRunUpdateProcessor): weight in
    whole kg clamped to 0..64, floor(60 + 67 * kg / 64) scaled by (300 - agility) / 300, a stamina effect keeps 30%. */
static inline int world_run_drain(int weight_g, int agility, int stamina) {
    int kg = weight_g < 0 ? 0 : weight_g / 1000 > 64 ? 64 : weight_g / 1000;
    int loss = (60 + 67 * kg / 64) * (300 - agility) / 300;
    return stamina ? loss * 30 / 100 : loss;
}

/** Run energy units regained on a tick without running (wiki Energy): floor(agility / 10) + 15. */
static inline int world_run_regen(int agility) { return agility / 10 + 15; }

/** Carried weight in grams: held weights of the inventory plus worn weights (weight reducers are negative). */
static inline int world_carried_weight_g(const WorldAgent* a) {
    int g = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (a->inv.obj[i] != OSRS_OBJ_NONE) g += osrs_obj_held_weight_g(a->inv.obj[i]);
    for (int i = 0; i < OSRS_WORN_SLOTS; i++)
        if (a->worn.obj[i] != OSRS_OBJ_NONE) g += osrs_obj_equip(a->worn.obj[i])->worn_weight_g;
    return g;
}

static inline int world_agent_weight_cached(World* w, uint32_t agent, const WorldAgent* a) {
    WorldAgentWeight* cw = &w->agent_weight[agent];
    if (cw->valid && !memcmp(cw->inv, a->inv.obj, sizeof(cw->inv)) && !memcmp(cw->worn, a->worn.obj, sizeof(cw->worn))) return cw->g;
    int g = world_carried_weight_g(a);
    memcpy(cw->inv, a->inv.obj, sizeof(cw->inv));
    memcpy(cw->worn, a->worn.obj, sizeof(cw->worn));
    cw->g = g;
    cw->valid = 1;
    return g;
}

/** Standard and all 11 recoloured Graceful outfit obj ids (inv & worn forms from osrs_obj_table_generated.h). */
static inline int world_obj_is_graceful(uint16_t id) {
    return (id >= 11850 && id <= 11861) || (id >= 13579 && id <= 13638) || (id >= 13667 && id <= 13678) ||
           (id >= 21061 && id <= 21078) || (id >= 24743 && id <= 24760) || (id >= 25069 && id <= 25086) ||
           (id >= 27444 && id <= 27461) || (id >= 30045 && id <= 30062);
}

/** Graceful outfit run-energy restore bonus percentage (rsmod ObjEdits.kt & PlayerRunUpdateProcessor.kt, wiki Graceful outfit):
    Hood +3%, Cape (+Agility/Max cape) +3%, Top +4%, Legs +4%, Gloves +3%, Boots +3%; full 6/6 set = +30% total. */
static inline int world_graceful_regen_pct(const WorldAgent* a) {
    static const uint8_t slots[6] = {OSRS_WEARPOS_HAT, OSRS_WEARPOS_BACK, OSRS_WEARPOS_TORSO,
                                     OSRS_WEARPOS_LEGS, OSRS_WEARPOS_HANDS, OSRS_WEARPOS_FEET};
    static const uint8_t pct[6] = {3, 3, 4, 4, 3, 3};
    int total = 0, pieces = 0;
    for (int i = 0; i < 6; i++) {
        uint16_t id = a->worn.obj[slots[i]];
        if (id == OSRS_OBJ_NONE) continue;
        int match = world_obj_is_graceful(id) ||
                    (i == 1 && (id == 9771 || id == 9772 || id == 13340 || id == 13341 || id == 13280 || id == 13342));
        if (match) total += pct[i], pieces++;
    }
    return pieces == 6 ? 30 : total;
}

/** End of the agent turn (LostCity Player.updateEnergy, rsmod PlayerRunUpdateProcessor): nothing while delayed, drain after a
    two-tile step (down to 0, then walk), regen otherwise scaled by Graceful pieces. Agility is the current level (rsmod agilityLvl). */
static inline void world_agent_energy(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->delay_state == WORLD_DELAY_ACTIVE) return;
    if (a->steps_taken < 2) {
        if (a->p.run_energy >= OSRS_RUN_ENERGY_FULL) return;
        int regen = world_run_regen(a->p.current[OSRS_SKILL_AGILITY]);
        int bonus = world_graceful_regen_pct(a);
        if (bonus) regen = regen * (100 + bonus) / 100;
        int e = a->p.run_energy + regen;
        a->p.run_energy = e > OSRS_RUN_ENERGY_FULL ? OSRS_RUN_ENERGY_FULL : e;
        return;
    }
    int e = a->p.run_energy - world_run_drain(world_agent_weight_cached(w, agent, a), a->p.current[OSRS_SKILL_AGILITY], w->tick < a->stamina_until);
    a->p.run_energy = e < 0 ? 0 : e;
    if (!a->p.run_energy) a->move_speed = WORLD_MOVE_WALK;
}

/** LostCity tryInteract: op if allowed and in op range, else ap script in ap range, else engine ap, else default op. */
static inline int world_try_interact(World* w, uint32_t agent, int allow_static) {
    WorldAgent* a = &w->agents[agent];
    const WorldTarget t = a->ix;
    int pathing = world_target_pathing(&t);
    int in_op = (pathing || allow_static) ? world_target_op_reach(w, a, &t) : 0;
    uint16_t op_script = in_op ? world_target_script(w, &t, WORLD_TRIGGER_OP) : WORLD_SCRIPT_NONE;
    if (op_script) {
        a->route_n = a->route_i = 0;
        w->tally[agent].uses += t.op == WORLD_OP_USE;
        world_run_script(w, agent, op_script, &t, 0);
        return 1;
    }
    int in_ap = world_target_ap_reach(w, a, &t);
    uint16_t ap_script = in_ap ? world_target_script(w, &t, WORLD_TRIGGER_AP) : WORLD_SCRIPT_NONE;
    if (ap_script) {
        uint8_t route_n = a->route_n, route_i = a->route_i;
        a->route_n = a->route_i = 0;
        a->ix_flags &= (uint8_t)~WORLD_IX_AP_RANGE_CALLED;
        world_run_script(w, agent, ap_script, &t, 0);
        if (a->ix_flags & WORLD_IX_REOPENED) {
            a->route_n = a->route_i = 0;
        } else if (a->ix_flags & WORLD_IX_AP_RANGE_CALLED) {
            a->route_n = route_n, a->route_i = route_i;
            return 0;
        }
        w->tally[agent].uses += t.op == WORLD_OP_USE;
        return 1;
    }
    if (in_ap) {
        a->ix.ap_range = -1;
        return 0;
    }
    if (in_op) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return 1;
    }
    return 0;
}

static inline int world_validate_interaction(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (world_target_valid(w, agent, &a->ix)) return 1;
    a->ix.kind = WORLD_TARGET_NONE;
    a->route_n = a->route_i = 0;
    return 0;
}

/** LostCity Player.processInteraction. Follow (player op 3) has no script: it re-queues the leader's last-step tile as the
    single waypoint whenever the route is on its last waypoint, and never interacts. */
static inline void world_agent_interact(World* w, WorldScratch* sc, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->follow_x = a->last_step_x, a->follow_y = a->last_step_y;
    if (__builtin_expect(a->ix.kind == WORLD_TARGET_NONE, 1)) {
        if (a->route_i < a->route_n || w->tick < a->frozen_until) world_agent_move(w, agent);
        return;
    }
    int interacted = 0;
    int follow = a->ix.kind == WORLD_TARGET_PLAYER && a->ix.op == WORLD_PLAYER_FOLLOW_OP;
    if (w_can_access(a)) {
        if (!world_validate_interaction(w, agent)) return;
        if (a->ix.kind == WORLD_TARGET_LOC)
            w->agent_ix_cache[agent] = (WorldAgentIxCache){w->loc_clock, a->ix.tile, a->ix.type, a->ix.shape_angle, 1};
        if (!follow) interacted = world_try_interact(w, agent, 0);
    }
    if (!interacted) {
        if (a->ix.kind != WORLD_TARGET_NONE && w_can_access(a)) {
            /* Only p_aprange can run a script and still leave a move pending. */
            if ((a->ix_flags & WORLD_IX_AP_RANGE_CALLED) && !world_validate_interaction(w, agent)) return;
            if (a->route_i + 1 >= a->route_n) {
                if (follow) {
                    const WorldAgent* b = &w->agents[a->ix.handle];
                    if (a->p.x != (int)b->follow_x || a->p.y != (int)b->follow_y)
                        world_agent_route(w, sc, a, (EncounterRouteInput){
                            .target_x = (int)b->follow_x, .target_y = (int)b->follow_y, .target_size = 1, .target_kind = ENCOUNTER_ROUTE_TARGET_TILE});
                } else if (world_target_pathing(&a->ix) && !world_target_op_reach(w, a, &a->ix)) {
                    WorldRect r = world_target_rect(w, &a->ix);
                    world_agent_route(w, sc, a, (EncounterRouteInput){
                        .target_x = r.x, .target_y = r.y, .target_size = r.w, .target_kind = ENCOUNTER_ROUTE_TARGET_CARDINAL_ADJACENCY});
                }
            }
        }
        world_agent_move(w, agent);
        if (a->ix.kind == WORLD_TARGET_NONE || !w_can_access(a) || !world_validate_interaction(w, agent)) return;
        if (!follow) interacted = world_try_interact(w, agent, a->steps_taken == 0);
        if (!interacted && a->route_i >= a->route_n && !a->steps_taken) {
            if (follow) {
                if (w->tick < a->frozen_until) return;
                const WorldAgent* b = &w->agents[a->ix.handle];
                if (a->p.x == (int)b->follow_x && a->p.y == (int)b->follow_y) return;
            }
            w_message(w, agent, WORLD_MSG_CANT_REACH);
            a->ix.kind = WORLD_TARGET_NONE;
        }
    }
    if (interacted && !(a->ix_flags & (WORLD_IX_REOPENED | WORLD_IX_AP_RANGE_CALLED))) a->ix.kind = WORLD_TARGET_NONE;
}

/** Queue pass: a strong entry closes the modal first; strong/normal then weak run when due and accessible, soft when due. */
static inline void world_agent_queues(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->queues_run_tick = w->tick;
    if (!a->queue_n) return;
    for (int i = 0; i < a->queue_n; i++)
        if (a->cold->queue[i].kind == WORLD_QUEUE_STRONG) {
            w_close_modal(w, agent);
            break;
        }
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < a->queue_n;) {
            WorldQueueEntry e = a->cold->queue[i];
            int weak = e.kind == WORLD_QUEUE_WEAK;
            if (weak != pass || e.due > w->tick || (e.kind != WORLD_QUEUE_SOFT && !w_can_access(a))) {
                i++;
                continue;
            }
            memmove(&a->cold->queue[i], &a->cold->queue[i + 1], (size_t)(a->queue_n - i - 1) * sizeof(a->cold->queue[0]));
            a->queue_n--;
            world_run_script(w, agent, e.script, &WORLD_NO_TARGET, e.arg);
            i = 0;
        }
}

static inline void world_agent_timers(World* w, uint32_t agent, WorldTimerKind kind) {
    WorldAgent* a = &w->agents[agent];
    for (int i = 0; i < a->timer_n; i++) {
        WorldTimer* t = &a->cold->timers[i];
        if (t->kind != kind || w->tick < t->clock + t->interval || (kind == WORLD_TIMER_NORMAL && !w_can_access(a))) continue;
        t->clock = w->tick;
        world_run_script(w, agent, t->script, &WORLD_NO_TARGET, 0);
    }
}

__attribute__((noinline)) static void world_agent_turn_slow(World* w, WorldScratch* sc, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->steps_taken = 0;
    a->ix_flags = 0;
    world_combat_agent_turn(w, agent);
    if (a->delay_state == WORLD_DELAY_ACTIVE && w->tick >= a->delayed_until) {
        a->delay_state = WORLD_DELAY_NONE;
        uint16_t script = a->cold->resume_script;
        a->cold->resume_script = WORLD_SCRIPT_NONE;
        if (script) {
            WorldTarget t = a->cold->resume_target;
            world_run_script(w, agent, script, &t, a->cold->resume_arg);
        }
    }
    world_agent_queues(w, agent);
    if (__builtin_expect(a->timer_n != 0, 0)) {
        world_agent_timers(w, agent, WORLD_TIMER_NORMAL);
        world_agent_timers(w, agent, WORLD_TIMER_SOFT);
    }
    world_agent_interact(w, sc, agent);
    world_agent_energy(w, agent);
}

static inline void world_agent_turn(World* w, WorldScratch* sc, uint32_t agent) {
    if (__builtin_expect(world_agent_turn_fast(w, agent), 1)) return;
    world_agent_turn_slow(w, sc, agent);
}

/* ---- NPCs ---- */

/* rsmod CollisionFlag BLOCK_* of the tile a step (dx, dy) enters: the walls facing the mover, LOC and the floor block. */
static inline uint32_t world_step_block(int dx, int dy) {
    static const uint32_t walls[3][3] = {
        {OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_NORTH_EAST | OSRS_WORLD_WALL_EAST, OSRS_WORLD_WALL_EAST,
         OSRS_WORLD_WALL_EAST | OSRS_WORLD_WALL_SOUTH_EAST | OSRS_WORLD_WALL_SOUTH},
        {OSRS_WORLD_WALL_NORTH, 0, OSRS_WORLD_WALL_SOUTH},
        {OSRS_WORLD_WALL_NORTH_WEST | OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_WEST, OSRS_WORLD_WALL_WEST,
         OSRS_WORLD_WALL_SOUTH | OSRS_WORLD_WALL_SOUTH_WEST | OSRS_WORLD_WALL_WEST}};
    return walls[dx + 1][dy + 1] | OSRS_WORLD_FLOOR_BLOCKED;
}

#define WORLD_BLK_SW  (OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_NORTH_EAST | OSRS_WORLD_WALL_EAST | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_NW  (OSRS_WORLD_WALL_EAST | OSRS_WORLD_WALL_SOUTH_EAST | OSRS_WORLD_WALL_SOUTH | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_SE  (OSRS_WORLD_WALL_NORTH_WEST | OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_WEST | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_NE  (OSRS_WORLD_WALL_SOUTH | OSRS_WORLD_WALL_SOUTH_WEST | OSRS_WORLD_WALL_WEST | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_NEW (OSRS_WORLD_WALL_NORTH_WEST | OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_NORTH_EAST | OSRS_WORLD_WALL_WEST | OSRS_WORLD_WALL_EAST | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_SEW (OSRS_WORLD_WALL_SOUTH_WEST | OSRS_WORLD_WALL_SOUTH | OSRS_WORLD_WALL_SOUTH_EAST | OSRS_WORLD_WALL_WEST | OSRS_WORLD_WALL_EAST | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_NSE (OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_NORTH_EAST | OSRS_WORLD_WALL_EAST | OSRS_WORLD_WALL_SOUTH_EAST | OSRS_WORLD_WALL_SOUTH | OSRS_WORLD_FLOOR_BLOCKED)
#define WORLD_BLK_NSW (OSRS_WORLD_WALL_NORTH_WEST | OSRS_WORLD_WALL_NORTH | OSRS_WORLD_WALL_WEST | OSRS_WORLD_WALL_SOUTH_WEST | OSRS_WORLD_WALL_SOUTH | OSRS_WORLD_FLOOR_BLOCKED)

/** rsmod CollisionStrategy canMove of move entering a tile of flags f against block; an unallocated tile blocks every one. */
static inline int world_move_enter(uint8_t move, uint32_t f, uint32_t block) {
    if (move == OSRS_WORLD_MOVE_NORMAL || move == OSRS_WORLD_MOVE_PASSTHRU) return !(f & block);
    if (f == OSRS_WORLD_UNALLOCATED) return 0;
    switch (move) {
    case OSRS_WORLD_MOVE_BLOCKED: return !(f & block & ~OSRS_WORLD_BLOCK_WALK) && (f & OSRS_WORLD_BLOCK_WALK);
    case OSRS_WORLD_MOVE_BLOCKED_NORMAL: return !(f & (block & (OSRS_WORLD_WALL_BITS | OSRS_WORLD_LOC)) << OSRS_WORLD_WALL_PROJ_SHIFT);
    case OSRS_WORLD_MOVE_INDOORS: return !(f & block) && (f & OSRS_WORLD_ROOF);
    default: return !(f & (block | OSRS_WORLD_ROOF));
    }
}

/** Whether move lets a size-1 mover step (dx, dy) from (x, y) (rsmod StepValidator size 1: the entered tile, a diagonal also both
    sides): NORMAL and PASSTHRU read the baked step masks. */
static inline int world_move_step(const World* w, uint8_t move, uint32_t x, uint32_t y, uint32_t plane, int dx, int dy) {
    if (move == OSRS_WORLD_MOVE_NORMAL || move == OSRS_WORLD_MOVE_PASSTHRU) return (world_step_mask(w, x, y, plane) & world_step_bit(dx, dy)) != 0;
    uint32_t tx = x + (uint32_t)dx, ty = y + (uint32_t)dy;
    if (!world_move_enter(move, world_flags(w, tx, ty, plane), world_step_block(dx, dy))) return 0;
    return !(dx && dy) || (world_move_enter(move, world_flags(w, tx, y, plane), world_step_block(dx, 0)) &&
                           world_move_enter(move, world_flags(w, x, ty, plane), world_step_block(0, dy)));
}

/** Whether an agent or NPC on (x, y) stops a mover of move (LostCity Npc blockWalkFlag): BLOCKED walks through both, PASSTHRU
    through agents. */
static inline int world_move_occupied(const World* w, uint8_t move, uint32_t x, uint32_t y, uint32_t plane) {
    if (move == OSRS_WORLD_MOVE_BLOCKED) return 0;
    const WorldZone* z = world_zone_find(w, osrs_world_zone(w->s, x, y, plane));
    return z && ((z->occ_npc | (move == OSRS_WORLD_MOVE_PASSTHRU ? 0 : z->occ_player)) >> osrs_world_zone_tile(x, y) & 1);
}

/** Size-n footprint collision under move: rsmod StepValidator wall and floor masks, without entity occupancy. */
static inline int world_npc_step_clear(const World* w, const WorldNpc* n, uint8_t move, int dx, int dy) {
    int x = n->x, y = n->y, size = n->size, plane = n->plane;
    if (size == 1) return world_move_step(w, move, n->x, n->y, n->plane, dx, dy);
    if (!dx) {
        int ty = dy < 0 ? y - 1 : y + size;
        uint32_t b_w = dy < 0 ? WORLD_BLK_SW : WORLD_BLK_NW;
        uint32_t b_e = dy < 0 ? WORLD_BLK_SE : WORLD_BLK_NE;
        uint32_t b_m = dy < 0 ? WORLD_BLK_NEW : WORLD_BLK_SEW;
        if (!world_move_enter(move, world_flags(w, (uint32_t)x, (uint32_t)ty, (uint32_t)plane), b_w) ||
            !world_move_enter(move, world_flags(w, (uint32_t)(x + size - 1), (uint32_t)ty, (uint32_t)plane), b_e)) return 0;
        for (int c = x + 1; c < x + size - 1; c++)
            if (!world_move_enter(move, world_flags(w, (uint32_t)c, (uint32_t)ty, (uint32_t)plane), b_m)) return 0;
    } else if (!dy) {
        int tx = dx < 0 ? x - 1 : x + size;
        uint32_t b_s = dx < 0 ? WORLD_BLK_SW : WORLD_BLK_SE;
        uint32_t b_n = dx < 0 ? WORLD_BLK_NW : WORLD_BLK_NE;
        uint32_t b_m = dx < 0 ? WORLD_BLK_NSE : WORLD_BLK_NSW;
        if (!world_move_enter(move, world_flags(w, (uint32_t)tx, (uint32_t)y, (uint32_t)plane), b_s) ||
            !world_move_enter(move, world_flags(w, (uint32_t)tx, (uint32_t)(y + size - 1), (uint32_t)plane), b_n)) return 0;
        for (int r = y + 1; r < y + size - 1; r++)
            if (!world_move_enter(move, world_flags(w, (uint32_t)tx, (uint32_t)r, (uint32_t)plane), b_m)) return 0;
    } else {
        int cx = dx < 0 ? x - 1 : x + size, cy = dy < 0 ? y - 1 : y + size;
        uint32_t b_c = dx < 0 ? (dy < 0 ? WORLD_BLK_SW : WORLD_BLK_NW) : (dy < 0 ? WORLD_BLK_SE : WORLD_BLK_NE);
        uint32_t b_v = dx < 0 ? WORLD_BLK_NSE : WORLD_BLK_NSW;
        uint32_t b_h = dy < 0 ? WORLD_BLK_NEW : WORLD_BLK_SEW;
        if (!world_move_enter(move, world_flags(w, (uint32_t)cx, (uint32_t)cy, (uint32_t)plane), b_c)) return 0;
        int x_off = dx < 0 ? -1 : 0, y_off = dy < 0 ? -1 : 0;
        for (int m = 1; m < size; m++) {
            if (!world_move_enter(move, world_flags(w, (uint32_t)cx, (uint32_t)(y + m + y_off), (uint32_t)plane), b_v) ||
                !world_move_enter(move, world_flags(w, (uint32_t)(x + m + x_off), (uint32_t)cy, (uint32_t)plane), b_h)) return 0;
        }
    }
    return 1;
}

/** LostCity BlockWalk.NPC with player occupancy: 1 if legal, 0 if occupied, -1 if blocked by collision. */
static inline int world_npc_can_step(const World* w, const WorldNpc* n, uint8_t move, int dx, int dy) {
    if (!world_npc_step_clear(w, n, move, dx, dy)) return -1;
    int x = n->x, y = n->y, size = n->size, plane = n->plane;
    int lead_x = dx > 0 ? x + size - 1 : x, lead_y = dy > 0 ? y + size - 1 : y;
    if (dx)
        for (int r = y + (dy < 0 ? dy : 0); r < y + size + (dy > 0 ? dy : 0); r++)
            if (world_move_occupied(w, move, (uint32_t)(lead_x + dx), (uint32_t)r, (uint32_t)plane)) return 0;
    if (dy)
        for (int c = x + (dx < 0 ? dx : 0); c < x + size + (dx > 0 ? dx : 0); c++)
            if (world_move_occupied(w, move, (uint32_t)c, (uint32_t)(lead_y + dy), (uint32_t)plane)) return 0;
    return 1;
}

static inline void world_npc_move_to(World* w, WorldNpc* n, uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t i = (uint32_t)(n - w->npcs);
    world_npc_turn_wake(w, i);
    uint32_t zone = osrs_world_zone(w->s, n->x, n->y, n->plane);
    if (n->size == 1 && zone == osrs_world_zone(w->s, x, y, plane)) {
        WorldZone* z = world_zone_get(w, zone);
        z->occ_npc = (z->occ_npc & ~(1ull << osrs_world_zone_tile(n->x, n->y))) | 1ull << osrs_world_zone_tile(x, y);
        n->x = (uint16_t)x, n->y = (uint16_t)y;
        return;
    }
    world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
    n->x = (uint16_t)x, n->y = (uint16_t)y, n->plane = (uint8_t)plane;
    world_occupy(w, x, y, plane, n->size, 1, 1);
    world_npc_roam_check(w, i);
}

/** Whether tile (x + dx, y + dy) is occupied, read from z, the zone of (x, y) (NULL: absent, nothing in it), when it lies in that zone. */
static inline int world_occupied_near(const World* w, const WorldZone* z, uint32_t x, uint32_t y, uint32_t plane, int dx, int dy) {
    uint32_t tx = x + (uint32_t)dx, ty = y + (uint32_t)dy;
    if (tx >> 3 != x >> 3 || ty >> 3 != y >> 3) return world_occupied(w, tx, ty, plane);
    return z && (int)((z->occ_npc | z->occ_player) >> osrs_world_zone_tile(tx, ty) & 1);
}

static inline int world_npc_can_step_zone(const uint32_t* flags, uint64_t occ, uint32_t lx, uint32_t ly, int size, int dx, int dy) {
    int x = (int)lx, y = (int)ly;
    int lead_x = dx > 0 ? x + size - 1 : x, lead_y = dy > 0 ? y + size - 1 : y;
    if (!dx) {
        int ty = dy < 0 ? y - 1 : y + size;
        uint32_t b_w = dy < 0 ? WORLD_BLK_SW : WORLD_BLK_NW;
        uint32_t b_e = dy < 0 ? WORLD_BLK_SE : WORLD_BLK_NE;
        uint32_t b_m = dy < 0 ? WORLD_BLK_NEW : WORLD_BLK_SEW;
        if ((flags[x << 3 | ty] & b_w) || (flags[(x + size - 1) << 3 | ty] & b_e)) return -1;
        for (int c = x + 1; c < x + size - 1; c++)
            if (flags[c << 3 | ty] & b_m) return -1;
    } else if (!dy) {
        int tx = dx < 0 ? x - 1 : x + size;
        uint32_t b_s = dx < 0 ? WORLD_BLK_SW : WORLD_BLK_SE;
        uint32_t b_n = dx < 0 ? WORLD_BLK_NW : WORLD_BLK_NE;
        uint32_t b_m = dx < 0 ? WORLD_BLK_NSE : WORLD_BLK_NSW;
        if ((flags[tx << 3 | y] & b_s) || (flags[tx << 3 | (y + size - 1)] & b_n)) return -1;
        for (int r = y + 1; r < y + size - 1; r++)
            if (flags[tx << 3 | r] & b_m) return -1;
    } else {
        int cx = dx < 0 ? x - 1 : x + size, cy = dy < 0 ? y - 1 : y + size;
        uint32_t b_c = dx < 0 ? (dy < 0 ? WORLD_BLK_SW : WORLD_BLK_NW) : (dy < 0 ? WORLD_BLK_SE : WORLD_BLK_NE);
        uint32_t b_v = dx < 0 ? WORLD_BLK_NSE : WORLD_BLK_NSW;
        uint32_t b_h = dy < 0 ? WORLD_BLK_NEW : WORLD_BLK_SEW;
        if (flags[cx << 3 | cy] & b_c) return -1;
        int x_off = dx < 0 ? -1 : 0, y_off = dy < 0 ? -1 : 0;
        for (int m = 1; m < size; m++)
            if ((flags[cx << 3 | (y + m + y_off)] & b_v) || (flags[(x + m + x_off) << 3 | cy] & b_h)) return -1;
    }
    if (dx) {
        int cx = lead_x + dx;
        for (int r = y + (dy < 0 ? dy : 0); r < y + size + (dy > 0 ? dy : 0); r++)
            if (occ >> (cx << 3 | r) & 1) return 0;
    }
    if (dy) {
        int cy = lead_y + dy;
        for (int c = x + (dx < 0 ? dx : 0); c < x + size + (dx > 0 ? dx : 0); c++)
            if (occ >> (c << 3 | cy) & 1) return 0;
    }
    return 1;
}

static inline int world_npc_step_size2_zone(World* w, WorldNpc* n, int dx, int dy, int* walled) {
    uint32_t bx0 = (uint32_t)(n->x + (dx < 0 ? dx : 0)), bx1 = (uint32_t)(n->x + 1 + (dx > 0 ? dx : 0));
    uint32_t by0 = (uint32_t)(n->y + (dy < 0 ? dy : 0)), by1 = (uint32_t)(n->y + 1 + (dy > 0 ? dy : 0));
    if ((bx0 >> 3) != (bx1 >> 3) || (by0 >> 3) != (by1 >> 3)) return -1;
    uint32_t zone = osrs_world_zone(w->s, bx0, by0, n->plane);
    WorldZone* z = world_zone_find(w, zone);
    const uint32_t* flags = z && z->overlay != WORLD_NONE16 ? w->overlays[z->overlay].flags : world_static_flag_line(w->s, zone);
    uint64_t occ = z ? (z->occ_npc | z->occ_player) : 0;
    uint32_t lx = n->x & 7u, ly = n->y & 7u;
    uint32_t lead_x = dx > 0 ? lx + 1 : lx, lead_y = dy > 0 ? ly + 1 : ly;
    int r_diag = -1, r_x = -1, r_y = -1;
    if (dx && dy) {
        uint32_t cx = dx < 0 ? lx - 1 : lx + 2, cy = dy < 0 ? ly - 1 : ly + 2;
        uint32_t b_c = dx < 0 ? (dy < 0 ? WORLD_BLK_SW : WORLD_BLK_NW) : (dy < 0 ? WORLD_BLK_SE : WORLD_BLK_NE);
        uint32_t b_v = dx < 0 ? WORLD_BLK_NSE : WORLD_BLK_NSW;
        uint32_t b_h = dy < 0 ? WORLD_BLK_NEW : WORLD_BLK_SEW;
        uint32_t vx = cx, vy = dy < 0 ? ly : ly + 1;
        uint32_t hx = dx < 0 ? lx : lx + 1, hy = cy;
        if (!(flags[cx << 3 | cy] & b_c) && !(flags[vx << 3 | vy] & b_v) && !(flags[hx << 3 | hy] & b_h)) {
            uint64_t om = (0x7ull << ((lead_x + (uint32_t)dx) << 3 | (ly + (uint32_t)(dy < 0 ? -1 : 0)))) |
                          (0x010101ull << ((lx + (uint32_t)(dx < 0 ? -1 : 0)) << 3 | (lead_y + (uint32_t)dy)));
            r_diag = (occ & om) == 0 ? 1 : 0;
        }
    }
    if (r_diag <= 0) {
        if (dx) {
            uint32_t tx = dx < 0 ? lx - 1 : lx + 2;
            uint32_t b_s = dx < 0 ? WORLD_BLK_SW : WORLD_BLK_SE;
            uint32_t b_n = dx < 0 ? WORLD_BLK_NW : WORLD_BLK_NE;
            if (!(flags[tx << 3 | ly] & b_s) && !(flags[tx << 3 | (ly + 1)] & b_n))
                r_x = (occ & (0x3ull << (tx << 3 | ly))) == 0 ? 1 : 0;
        }
        if (r_x > 0) {
            dy = 0;
        } else {
            if (dy) {
                uint32_t ty = dy < 0 ? ly - 1 : ly + 2;
                uint32_t b_w = dy < 0 ? WORLD_BLK_SW : WORLD_BLK_NW;
                uint32_t b_e = dy < 0 ? WORLD_BLK_SE : WORLD_BLK_NE;
                if (!(flags[lx << 3 | ty] & b_w) && !(flags[(lx + 1) << 3 | ty] & b_e))
                    r_y = (occ & (0x0101ull << (lx << 3 | ty))) == 0 ? 1 : 0;
            }
            if (r_y > 0) {
                dx = 0;
            } else {
                if (walled && r_diag < 0 && r_x < 0 && r_y < 0) *walled = 1;
                return 0;
            }
        }
    }
    uint64_t old_mask = 0x0303ull << (lx << 3 | ly);
    uint64_t new_mask = 0x0303ull << ((lx + (uint32_t)dx) << 3 | (ly + (uint32_t)dy));
    if (z && (z->watchers || (z->occ_npc & ~old_mask) || z->occ_player || z->obj_head != WORLD_NONE16 || z->loc_head != WORLD_NONE16 ||
              z->overlay != WORLD_NONE16)) {
        z->occ_npc = (z->occ_npc & ~old_mask) | new_mask;
        n->x = (uint16_t)(n->x + dx), n->y = (uint16_t)(n->y + dy);
        return 1;
    }
    world_npc_move_to(w, n, (uint32_t)(n->x + dx), (uint32_t)(n->y + dy), n->plane);
    return 1;
}

__attribute__((noinline)) static int world_npc_step_slow(World* w, WorldNpc* n, uint8_t move, int dx, int dy, int* walled) {
    if (move == OSRS_WORLD_MOVE_NORMAL && n->size > 2) {
            uint32_t bx0 = (uint32_t)(n->x + (dx < 0 ? dx : 0)), bx1 = (uint32_t)(n->x + n->size - 1 + (dx > 0 ? dx : 0));
            uint32_t by0 = (uint32_t)(n->y + (dy < 0 ? dy : 0)), by1 = (uint32_t)(n->y + n->size - 1 + (dy > 0 ? dy : 0));
            if ((bx0 >> 3) == (bx1 >> 3) && (by0 >> 3) == (by1 >> 3)) {
                uint32_t zone = osrs_world_zone(w->s, bx0, by0, n->plane);
                WorldZone* z = world_zone_find(w, zone);
                const uint32_t* flags = z && z->overlay != WORLD_NONE16 ? w->overlays[z->overlay].flags : world_static_flag_line(w->s, zone);
                uint64_t occ = z ? (z->occ_npc | z->occ_player) : 0;
                uint32_t lx = n->x & 7u, ly = n->y & 7u;
                int r_diag = (dx && dy) ? world_npc_can_step_zone(flags, occ, lx, ly, n->size, dx, dy) : -1;
                if (r_diag > 0) {
                } else {
                    int r_x = dx ? world_npc_can_step_zone(flags, occ, lx, ly, n->size, dx, 0) : -1;
                    if (r_x > 0) {
                        dy = 0;
                    } else {
                        int r_y = dy ? world_npc_can_step_zone(flags, occ, lx, ly, n->size, 0, dy) : -1;
                        if (r_y > 0) {
                            dx = 0;
                        } else {
                            if (walled && r_diag < 0 && r_x < 0 && r_y < 0) *walled = 1;
                            return 0;
                        }
                    }
                }
                uint64_t col_bits = (1ull << n->size) - 1ull, old_mask = 0, new_mask = 0;
                for (int c = 0; c < n->size; c++) {
                    old_mask |= col_bits << ((lx + (uint32_t)c) << 3 | ly);
                    new_mask |= col_bits << ((lx + (uint32_t)dx + (uint32_t)c) << 3 | (ly + (uint32_t)dy));
                }
                if (z && (z->watchers || (z->occ_npc & ~old_mask) || z->occ_player || z->obj_head != WORLD_NONE16 || z->loc_head != WORLD_NONE16 ||
                          z->overlay != WORLD_NONE16)) {
                    z->occ_npc = (z->occ_npc & ~old_mask) | new_mask;
                    n->x = (uint16_t)(n->x + dx), n->y = (uint16_t)(n->y + dy);
                    return 1;
                }
                world_npc_move_to(w, n, (uint32_t)(n->x + dx), (uint32_t)(n->y + dy), n->plane);
                return 1;
            }
    } else if (n->size == 1 && move != OSRS_WORLD_MOVE_PASSTHRU) {
        uint32_t x = n->x, y = n->y, lx = x & 7u, ly = y & 7u;
        if (lx >= 1 && lx <= 6 && ly >= 1 && ly <= 6) {
            uint32_t zone = osrs_world_zone(w->s, x, y, n->plane);
            WorldZone* z = world_zone_find(w, zone);
            const uint32_t* flags = z && z->overlay != WORLD_NONE16 ? w->overlays[z->overlay].flags : world_static_flag_line(w->s, zone);
            uint64_t occ = (move == OSRS_WORLD_MOVE_BLOCKED || !z) ? 0 : (z->occ_npc | z->occ_player);
            uint32_t tx = lx + (uint32_t)dx, ty = ly + (uint32_t)dy;
            int ex = dx ? world_move_enter(move, flags[tx << 3 | ly], world_step_block(dx, 0)) : 0;
            int ey = dy ? world_move_enter(move, flags[lx << 3 | ty], world_step_block(0, dy)) : 0;
            int ed = (dx && dy) ? (ex && ey && world_move_enter(move, flags[tx << 3 | ty], world_step_block(dx, dy))) : 0;
            if (!ed && !ex && !ey) {
                if (walled) *walled = 1;
                return 0;
            }
            if (ed && !(occ >> (tx << 3 | ty) & 1) && !(occ >> (tx << 3 | ly) & 1) && !(occ >> (lx << 3 | ty) & 1)) {
            } else if (ex && !(occ >> (tx << 3 | ly) & 1)) {
                dy = 0, ty = ly;
            } else if (ey && !(occ >> (lx << 3 | ty) & 1)) {
                dx = 0, tx = lx;
            } else {
                return 0;
            }
            if (z) {
                z->occ_npc = (z->occ_npc & ~(1ull << (lx << 3 | ly))) | 1ull << (tx << 3 | ty);
                n->x = (uint16_t)(x + (uint32_t)dx), n->y = (uint16_t)(y + (uint32_t)dy);
                return 1;
            }
            world_npc_move_to(w, n, x + (uint32_t)dx, y + (uint32_t)dy, n->plane);
            return 1;
        }
    }
    int r_diag = (dx && dy) ? world_npc_can_step(w, n, move, dx, dy) : -1;
    if (r_diag > 0) {
    } else {
        int r_x = dx ? world_npc_can_step(w, n, move, dx, 0) : -1;
        if (r_x > 0) {
            dy = 0;
        } else {
            int r_y = dy ? world_npc_can_step(w, n, move, 0, dy) : -1;
            if (r_y > 0) {
                dx = 0;
            } else {
                if (walled && r_diag < 0 && r_x < 0 && r_y < 0) *walled = 1;
                return 0;
            }
        }
    }
    world_npc_move_to(w, n, (uint32_t)(n->x + dx), (uint32_t)(n->y + dy), n->plane);
    return 1;
}

/** Expire freezes even on NOMOVE spawns (OpenRune NpcMovementProcessor, LostCity Npc updateMovement). */
static inline int world_npc_move_allowed(const World* w, WorldNpc* n, uint8_t move) {
    if (__builtin_expect((n->flags & WORLD_NPC_FROZEN) != 0, 0)) {
        if (w->tick < w->combat.npc[n - w->npcs].frozen_until) return 0;
        n->flags &= (uint8_t)~WORLD_NPC_FROZEN;
    }
    return move != OSRS_WORLD_MOVE_NOMOVE;
}

/** Naive step toward dest under the spawn's move restriction: diagonal, else x, else y.
    Sets *walled when every candidate step hit collision. */
static inline int world_npc_step_toward_ex(World* w, WorldNpc* n, uint8_t move, int* walled) {
    if (!world_npc_move_allowed(w, n, move)) return 0;
    int dx = (n->dest_x > n->x) - (n->dest_x < n->x), dy = (n->dest_y > n->y) - (n->dest_y < n->y);
    if (n->size != 1 || move != OSRS_WORLD_MOVE_NORMAL) {
        if (n->size == 2 && move == OSRS_WORLD_MOVE_NORMAL) {
            int r2 = world_npc_step_size2_zone(w, n, dx, dy, walled);
            if (r2 >= 0) return r2;
        }
        return world_npc_step_slow(w, n, move, dx, dy, walled);
    }
    static const uint8_t DIAG_BIT[9] = {1, 0, 4, 0, 0, 0, 32, 0, 128};
    static const uint8_t X_BIT[3] = {8, 0, 16};
    static const uint8_t Y_BIT[3] = {2, 0, 64};
    uint8_t bd = DIAG_BIT[(dy + 1) * 3 + (dx + 1)];
    uint8_t bx = X_BIT[dx + 1];
    uint8_t by = Y_BIT[dy + 1];
    uint32_t x = n->x, y = n->y, lx = x & 7u, ly = y & 7u;
    uint32_t zone = osrs_world_zone(w->s, x, y, n->plane);
    WorldZone* z = world_zone_find(w, zone);
    uint8_t mask = (z && z->overlay != WORLD_NONE16 ? w->overlays[z->overlay].step : osrs_world_zone_steps(w->s, zone))[lx << 3 | ly];
    if (!(mask & (bd | bx | by))) {
        n->walled_rev = w->region_rev[zone >> 6] + 1;
        if (walled) *walled = 1;
        return 0;
    }
    uint32_t tx = lx + (uint32_t)dx, ty = ly + (uint32_t)dy;
    if (__builtin_expect((tx | ty) < 8u, 1)) {
        uint64_t occ = z ? (z->occ_npc | z->occ_player) : 0;
        int ok_x = ((mask & bx) != 0) & !((occ >> (tx << 3 | ly)) & 1);
        int ok_y = ((mask & by) != 0) & !((occ >> (lx << 3 | ty)) & 1);
        int ok_d = ((mask & bd) != 0) & !((occ >> (tx << 3 | ty)) & 1) & !((occ >> (tx << 3 | ly)) & 1) & !((occ >> (lx << 3 | ty)) & 1);
        if (!(ok_d | ok_x | ok_y)) return 0;
        int use_x = ok_d | ok_x;
        int use_y = ok_d | ((!ok_x) & ok_y);
        dx = use_x ? dx : 0;
        dy = use_y ? dy : 0;
        tx = lx + (uint32_t)dx;
        ty = ly + (uint32_t)dy;
        if (__builtin_expect(z != NULL, 1)) {
            z->occ_npc = (z->occ_npc & ~(1ull << (lx << 3 | ly))) | 1ull << (tx << 3 | ty);
            n->x = (uint16_t)(x + (uint32_t)dx), n->y = (uint16_t)(y + (uint32_t)dy);
            return 1;
        }
        world_npc_move_to(w, n, x + (uint32_t)dx, y + (uint32_t)dy, n->plane);
        return 1;
    }
    if (bd && (mask & bd) && !world_occupied_near(w, z, x, y, n->plane, dx, dy) &&
        !world_occupied_near(w, z, x, y, n->plane, dx, 0) && !world_occupied_near(w, z, x, y, n->plane, 0, dy)) {
    } else if (bx && (mask & bx) && !world_occupied_near(w, z, x, y, n->plane, dx, 0)) {
        dy = 0;
    } else if (by && (mask & by) && !world_occupied_near(w, z, x, y, n->plane, 0, dy)) {
        dx = 0;
    } else {
        return 0;
    }
    uint32_t nx = (uint32_t)(n->x + dx), ny = (uint32_t)(n->y + dy);
    if (!z || nx >> 3 != x >> 3 || ny >> 3 != y >> 3) {
        if (z) {
            z->occ_npc &= ~(1ull << (lx << 3 | ly));
            if (!z->watchers && !(z->occ_npc | z->occ_player)) world_zone_release_at(w, (uint32_t)(z - w->zones));
            WorldZone* nz = world_zone_get(w, osrs_world_zone(w->s, nx, ny, n->plane));
            nz->occ_npc |= 1ull << osrs_world_zone_tile(nx, ny);
            n->x = (uint16_t)nx, n->y = (uint16_t)ny;
            world_npc_roam_check(w, (uint32_t)(n - w->npcs));
            return 1;
        }
        world_npc_move_to(w, n, nx, ny, n->plane);
        return 1;
    }
    z->occ_npc = (z->occ_npc & ~(1ull << (lx << 3 | ly))) | 1ull << osrs_world_zone_tile(nx, ny);
    n->x = (uint16_t)nx, n->y = (uint16_t)ny;
    return 1;
}

static inline int world_npc_step_toward(World* w, WorldNpc* n) {
    return world_npc_step_toward_ex(w, n, world_npc_spawn(w, (uint32_t)(n - w->npcs))->move, NULL);
}

static inline int world_npc_step_out(World* w, WorldNpc* n, uint8_t move, uint32_t start, int max_range, int sx, int sy) {
    if (!world_npc_move_allowed(w, n, move)) return 0;
    static const int8_t DX[4] = {0, 1, 0, -1}, DY[4] = {1, 0, -1, 0};
    for (int k = 0; k < 4; k++) {
        int dir = (int)((start + (uint32_t)k) & 3u);
        int nx = n->x + DX[dir], ny = n->y + DY[dir];
        if (max_range >= 0) {
            int rx = abs(nx - sx), ry = abs(ny - sy);
            if ((rx > ry ? rx : ry) > max_range) continue;
        }
        if (world_npc_can_step(w, n, move, DX[dir], DY[dir]) > 0) {
            world_npc_move_to(w, n, (uint32_t)nx, (uint32_t)ny, n->plane);
            return 1;
        }
    }
    return 0;
}

/** Kills npc i (the death owner calls this when its death sequence ends): a static spawn respawns at its spawn after its respawn
    ticks, an owned slot is freed. */
static inline void world_npc_despawn(World* w, uint32_t i) {
    WorldNpc* n = &w->npcs[i];
    world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
    n->mode = WORLD_NPC_DEAD;
    n->respawn_tick = w->tick + world_npc_spawn(w, i)->respawn_ticks;
    w->npc_combat_active[i >> 6] &= ~(1ull << (i & 63));
    if (i < w->s->npc_spawn_count) {
        if (n->respawn_tick > w->tick) world_npc_turn_sleep(w, i, n->respawn_tick, 0);
        else world_npc_turn_wake(w, i);
        return;
    }
    world_npc_turn_stop(w, i);
    world_npc_active_clear(w, i);
    world_npc_damaged_clear(w, i);
    w->owned_by[i - w->s->npc_spawn_count] = WORLD_NO_AGENT;
    w->owned_superior[i - w->s->npc_spawn_count] = 0;
    w->owned_kind[i - w->s->npc_spawn_count] = WBOSS_NONE;
}

static inline void world_npc_retreat(World* w, uint32_t i) {
    w->npcs[i].mode = WORLD_NPC_RETREAT;
    world_npc_combat_activate(w, i);
    world_npc_turn_wake(w, i);
}

static inline uint32_t world_npc_wander_due(const WorldNpc* n) {
    uint32_t stuck = n->last_move + WORLD_NPC_STUCK_TICKS;
    return n->next_roll < stuck ? n->next_roll : stuck;
}

/** One NPC turn: respawn when due; wander rolls 1/8 every tick, also mid-walk (rsmod NpcWanderModeProcessor), drawn
    as geometric gaps between successes so an idle NPC between rolls costs one record read; naive walk; 500 ticks without
    moving off spawn teleports home; retreat walks home. */
static inline void world_npc_turn(World* w, uint32_t i) {
    WorldNpc* n = &w->npcs[i];
    const OsrsWorldNpcSpawn* s = world_npc_spawn(w, i);
    int can_sleep = i < w->s->npc_spawn_count;
    if (n->flags & WORLD_NPC_SCRIPTED) {
        if (can_sleep && !s->wander) world_npc_turn_stop(w, i);
        return;
    }
    if (n->mode == WORLD_NPC_DEAD) {
        if (w->tick < n->respawn_tick) {
            if (can_sleep) world_npc_turn_sleep(w, i, n->respawn_tick, 0);
            return;
        }
        world_npc_place(w, i, s->tile);
        n->mode = WORLD_NPC_WANDER;
        n->last_move = w->tick;
        n->next_roll = w->tick + world_npc_roll_gap(w->seed, w->tick, i);
        world_occupy(w, n->x, n->y, n->plane, n->size, 1, 1);
        const WorldNpcCombat* c = &w->combat.npc[i];
        if (c->def != WORLD_NONE16 && ((c->flags & (WORLD_NPC_HUNTS | WORLD_NPC_HERO)) || c->toxin || c->retal_tick || c->lock_until > w->tick))
            world_npc_combat_activate(w, i);
        if (can_sleep) {
            uint32_t due = world_npc_wander_due(n);
            if (due > w->tick) world_npc_turn_sleep(w, i, due, 0);
        }
        return;
    }
    if (n->mode == WORLD_NPC_WANDER && w->tick < n->next_roll && w->tick - n->last_move < WORLD_NPC_STUCK_TICKS) {
        int at_dest = n->x == n->dest_x && n->y == n->dest_y;
        int walled = !at_dest && n->walled_rev && n->walled_rev == world_npc_region_rev(w, n) + 1;
        if (at_dest || walled) {
            if (can_sleep) world_npc_turn_sleep(w, i, world_npc_wander_due(n), walled);
            return;
        }
    }
    uint32_t sx = osrs_world_tile_x(s->tile), sy = osrs_world_tile_y(s->tile), sp = osrs_world_tile_plane(s->tile);
    if (n->mode == WORLD_NPC_RETREAT || !s->wander) {
        n->dest_x = (uint16_t)sx, n->dest_y = (uint16_t)sy;
        if (!s->wander) n->next_roll = WORLD_NONE32;
    } else if (w->tick >= n->next_roll) {
        n->next_roll = w->tick + world_npc_roll_gap(w->seed, w->tick, i);
        n->walled_rev = 0;
        uint32_t span = 2u * s->wander + 1;
        n->dest_x = (uint16_t)(sx - s->wander + world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_NPC_WANDER_X), span));
        n->dest_y = (uint16_t)(sy - s->wander + world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_NPC_WANDER_Y), span));
    }
    int walled = 0;
    int nomove = s->move == OSRS_WORLD_MOVE_NOMOVE;
    int moved = (nomove || n->x != n->dest_x || n->y != n->dest_y) && world_npc_step_toward_ex(w, n, s->move, &walled);
    int on_spawn = n->x == sx && n->y == sy && n->plane == sp;
    if (n->mode == WORLD_NPC_RETREAT && on_spawn) n->mode = WORLD_NPC_WANDER;
    if (moved) {
        n->last_move = w->tick;
    } else if (w->tick - n->last_move >= WORLD_NPC_STUCK_TICKS) {
        if (!on_spawn) world_npc_move_to(w, n, sx, sy, sp);
        n->dest_x = n->x, n->dest_y = n->y;
        n->last_move = w->tick;
        if (n->mode == WORLD_NPC_RETREAT) n->mode = WORLD_NPC_WANDER;
    }
    if (can_sleep && n->mode == WORLD_NPC_WANDER) {
        int at_dest = n->x == n->dest_x && n->y == n->dest_y;
        if (at_dest || walled || nomove) {
            uint32_t due = world_npc_wander_due(n);
            if (due > w->tick) world_npc_turn_sleep(w, i, due, !at_dest && !nomove);
        }
    }
}

/* ---- the tick ---- */

static inline int world_has_active_boss(const World* w) {
    return w->combat.vorkath_n || w->combat.zulrah_n || w->combat.slayer_boss_n || w->cox != NULL || w->toa != NULL || w->tzhaar != NULL ||
           w->nex_moons != NULL || w->tob != NULL || w->gauntlet_colo != NULL || w->skilling_boss != NULL || w->dt2_nm != NULL ||
           w->minigames_bis != NULL || w->midgame_boss != NULL;
}

static inline void world_boss_tick_all(World* w) {
    if (__builtin_expect(w->cox != NULL, 0)) world_cox_tick(w);
    if (__builtin_expect(w->toa != NULL, 0)) world_toa_tick(w);
    if (__builtin_expect(w->tzhaar != NULL, 0)) world_tzhaar_tick(w);
    if (__builtin_expect(w->nex_moons != NULL, 0)) world_nex_moons_tick(w);
    if (__builtin_expect(w->tob != NULL, 0)) world_tob_tick(w);
    if (__builtin_expect(w->gauntlet_colo != NULL, 0)) world_gc_tick(w);
    if (__builtin_expect(w->skilling_boss != NULL, 0)) world_skilling_boss_tick(w);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) world_dt2_nm_tick(w);
    if (__builtin_expect(w->minigames_bis != NULL, 0)) world_minigames_bis_tick(w);
    if (__builtin_expect(w->midgame_boss != NULL, 0)) world_midgame_tick(w);
}

static inline uint64_t world_boss_hash_all(const World* w, uint64_t h) {
    if (__builtin_expect(w->combat.vorkath_n != 0, 0)) h = world_vorkath_hash(w, h);
    if (__builtin_expect(w->combat.zulrah != NULL, 0)) h = world_zulrah_hash(w, h);
    if (__builtin_expect(w->combat.slayer_boss_n != 0, 0)) h = world_slayer_boss_hash(w, h);
    if (__builtin_expect(w->cox != NULL, 0)) h = world_cox_hash(w, h);
    if (__builtin_expect(w->toa != NULL, 0)) h = world_toa_hash(w, h);
    if (__builtin_expect(w->tzhaar != NULL, 0)) h = world_tzhaar_hash(w, h);
    if (__builtin_expect(w->nex_moons != NULL, 0)) h = world_nex_moons_hash(w, h);
    if (__builtin_expect(w->tob != NULL, 0)) h = world_tob_hash(w, h);
    if (__builtin_expect(w->gauntlet_colo != NULL, 0)) h = world_gc_hash(w, h);
    if (__builtin_expect(w->skilling_boss != NULL, 0)) h = world_skilling_boss_hash(w, h);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) h = world_dt2_nm_hash(w, h);
    if (__builtin_expect(w->minigames_bis != NULL, 0)) h = world_minigames_bis_hash(w, h);
    if (__builtin_expect(w->midgame_boss != NULL, 0)) h = world_midgame_hash(w, h);
    return h;
}

static inline void world_step_events(World* w, WorldScratch* sc) {
    w->tick++;
    w->combat_event_n = 0;
    WORLD_PROF_BEGIN(sc, WORLD_PROF_EVENTS);
    world_events_fire(w);
    if (w->tick >= w->next_pid_shuffle) {
        for (uint32_t i = w->agent_count; i > 1; i--) {
            uint32_t j = world_rng_below(world_rng(w->seed, w->tick, i, WORLD_RNG_PID_SHUFFLE), i);
            uint32_t t = w->pid_order[i - 1];
            w->pid_order[i - 1] = w->pid_order[j], w->pid_order[j] = t;
        }
        w->next_pid_shuffle = w->tick + 100 + world_rng_below(world_rng(w->seed, w->tick, 0, WORLD_RNG_PID_INTERVAL), 51);
    }
    WORLD_PROF_END(sc, WORLD_PROF_EVENTS);
}

static inline void world_step_clear_messages(World* w) {
    if (__builtin_expect(w->msg_n != 0, 0)) {
        if (w->msg_n <= 16) {
            for (uint8_t m = 0; m < w->msg_n; m++) w->agents[w->msg_agents[m]].message = WORLD_MSG_NONE;
        } else {
            for (uint32_t k = 0; k < w->agent_count; k++)
                if (w->agents[k].message != WORLD_MSG_NONE) w->agents[k].message = WORLD_MSG_NONE;
        }
        w->msg_n = 0;
    }
}

static inline void world_step_npcs(World* w, WorldScratch* sc) {
    WORLD_PROF_BEGIN(sc, WORLD_PROF_NPCS);
    world_npc_roam_tick(w);
    world_npc_wake_tick(w);
    world_combat_npc_phase(w);
    uint32_t hi_n = (w->npc_count + 4095u) >> 12;
    for (uint32_t hi = 0; hi < hi_n; hi++) {
        uint64_t hm = w->npc_active_hi[hi];
        while (hm) {
            uint32_t hb = (uint32_t)__builtin_ctzll(hm);
            uint32_t word = (hi << 6) | hb;
            uint64_t comb_w = w->npc_combat_active[word];
            uint64_t work_w = w->npc_active[word] & (comb_w | w->npc_turn_active[word]);
            int worked = 0;
            while (work_w) {
                uint32_t b = (uint32_t)__builtin_ctzll(work_w);
                uint32_t i = (word << 6) | b;
                uint64_t bit = 1ull << b;
                if (i >= w->s->npc_spawn_count && world_npc_owned_lost(w, i))
                    world_npc_owned_leave(w, i);
                else if (!(comb_w & bit) || !world_combat_npc_turn(w, i)) {
                    if (w->npc_turn_active[word] & bit) world_npc_turn(w, i);
                }
                worked = 1;
                if (b == 63) break;
                uint64_t after = ~((1ull << (b + 1)) - 1ull);
                comb_w = w->npc_combat_active[word];
                work_w = w->npc_active[word] & (comb_w | w->npc_turn_active[word]) & after;
            }
            if (hb == 63) break;
            if (worked) hm = w->npc_active_hi[hi] & ~((1ull << (hb + 1)) - 1ull);
            else hm &= hm - 1;
        }
    }
    WORLD_PROF_END(sc, WORLD_PROF_NPCS);
}

/** Processes tick w->tick + 1: uniform start-of-tick prayer sync, events, PID shuffle (every 100..150 ticks, rsmod
    PlayerIdShuffleProcess), input in PID order, active NPCs in index order, agents in PID order. input[agent] holds every
    agent's input. Between steps w->tick is the last processed tick. */
static inline void world_step(World* w, WorldScratch* sc, const WorldInput* input) {
    world_step_events(w, sc);
    WORLD_PROF_BEGIN(sc, WORLD_PROF_INPUT);
    world_step_clear_messages(w);
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (k + 12 < w->agent_count) __builtin_prefetch(&input[w->pid_order[k + 12]], 0, 1);
        if (k + 4 < w->agent_count) {
            uint32_t na = w->pid_order[k + 4];
            if (world_input_any(&input[na])) {
                const char* pa = (const char*)&w->agents[na];
                __builtin_prefetch(pa + 64, 1, 1);
                __builtin_prefetch(pa + 192, 1, 1);
                __builtin_prefetch(pa + 448, 1, 1);
            }
        }
        uint32_t ag = w->pid_order[k];
        const WorldInput* in = &input[ag];
        if (!world_input_any(in)) continue;
        world_agent_input(w, sc, ag, in);
    }
    WORLD_PROF_END(sc, WORLD_PROF_INPUT);
    world_step_npcs(w, sc);
    WORLD_PROF_BEGIN(sc, WORLD_PROF_AGENTS);
    if (w->tog.active) world_tog_tick(w);
    world_boss_tick_all(w);
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (k + 12 < w->agent_count) {
            uint32_t na = w->pid_order[k + 12];
            const char* pa = (const char*)&w->agents[na];
            __builtin_prefetch(pa + 128, 1, 1);
            __builtin_prefetch(pa + 192, 0, 1);
        }
        if (k + 4 < w->agent_count) {
            uint32_t na = w->pid_order[k + 4];
            const WorldAgent* a4 = &w->agents[na];
            if (a4->route_i < a4->route_n) {
                __builtin_prefetch((const char*)a4 + 448, 1, 1);
                __builtin_prefetch(&w->tally[na].walked, 1, 1);
                __builtin_prefetch(&w->combat.hunt_pos[na], 1, 1);
            }
        }
        world_agent_turn(w, sc, w->pid_order[k]);
    }
    world_prayers_sync_start(w);
    WORLD_PROF_END(sc, WORLD_PROF_AGENTS);
}

/** FNV-1a over every piece of simulated world state. */
static inline uint64_t world_hash(const World* w) {
    uint64_t h = osrs_world_fnv(OSRS_WORLD_FNV_SEED, &w->tick, sizeof(w->tick));
    h = osrs_world_fnv(h, &w->next_pid_shuffle, sizeof(w->next_pid_shuffle));
    h = osrs_world_fnv(h, w->pid_order, (size_t)w->agent_count * sizeof(w->pid_order[0]));
    for (uint32_t i = 0; i < w->agent_count; i++) {
        const WorldAgent* a = &w->agents[i];
        const WorldAgentCold* ac = a->cold;
        h = osrs_world_fnv(h, &a->p.x, sizeof(a->p.x));
        h = osrs_world_fnv(h, &a->p.y, sizeof(a->p.y));
        h = osrs_world_fnv(h, &a->p.run_energy, sizeof(a->p.run_energy));
        h = osrs_world_fnv(h, a->p.xp_tenths, sizeof(a->p.xp_tenths));
        h = osrs_world_fnv(h, &a->inv, offsetof(OsrsObjInventory, rev));
        h = osrs_world_fnv(h, &a->worn, offsetof(OsrsObjWorn, rev));
        h = osrs_world_fnv(h, &a->ix, sizeof(a->ix));
        h = osrs_world_fnv(h, &a->home_landed, sizeof(a->home_landed));
        h = osrs_world_fnv(h, &ac->resume_target, sizeof(ac->resume_target));
        h = osrs_world_fnv(h, &ac->modal_target, sizeof(ac->modal_target));
        h = osrs_world_fnv(h, a->quest, sizeof(*a->quest));
        h = osrs_world_fnv(h, &a->slayer, sizeof(a->slayer));
        uint16_t rx[ENCOUNTER_ROUTE_MAX_WAYPOINTS], ry[ENCOUNTER_ROUTE_MAX_WAYPOINTS];
        for (int j = 0; j < ENCOUNTER_ROUTE_MAX_WAYPOINTS; j++) rx[j] = a->route_xy[j][0], ry[j] = a->route_xy[j][1];
        h = osrs_world_fnv(h, rx, sizeof(rx));
        h = osrs_world_fnv(h, ry, sizeof(ry));
        h = osrs_world_fnv(h, ac->queue, sizeof(ac->queue));
        h = osrs_world_fnv(h, ac->timers, sizeof(ac->timers));
        struct {
            uint32_t delayed_until, action_delay, last_movement, frozen_until, queues_run_tick, stamina_until, heat_at;
            uint16_t watch_box[4], last_step_x, last_step_y, follow_x, follow_y;
            uint8_t placed, plane, watch_plane, move_speed, delay_state, queue_n, timer_n, steps_taken;
            uint8_t ix_flags, route_n, route_i, fx, modal, message, cold_modal, pad0;
        } ha;
        memset(&ha, 0, sizeof(ha));
        ha.delayed_until = a->delayed_until, ha.action_delay = a->action_delay, ha.last_movement = a->last_movement;
        ha.frozen_until = a->frozen_until, ha.queues_run_tick = a->queues_run_tick, ha.stamina_until = a->stamina_until, ha.heat_at = a->heat_at;
        memcpy(ha.watch_box, a->watch_box, sizeof(ha.watch_box));
        ha.last_step_x = a->last_step_x, ha.last_step_y = a->last_step_y, ha.follow_x = a->follow_x, ha.follow_y = a->follow_y;
        ha.placed = a->placed, ha.plane = a->plane, ha.watch_plane = a->watch_plane, ha.move_speed = a->move_speed;
        ha.delay_state = a->delay_state, ha.queue_n = a->queue_n, ha.timer_n = a->timer_n, ha.steps_taken = a->steps_taken;
        ha.ix_flags = a->ix_flags, ha.route_n = a->route_n, ha.route_i = a->route_i, ha.fx = a->fx;
        ha.modal = a->modal, ha.message = a->message, ha.cold_modal = a->cold_modal, ha.pad0 = a->pad0;
        h = osrs_world_fnv(h, &ha, sizeof(ha));
        h = osrs_world_fnv(h, &ac->anim_tick, sizeof(*ac) - offsetof(WorldAgentCold, anim_tick));
        h = osrs_world_fnv(h, a->p.current, sizeof(a->p.current));
        int32_t clocks[6] = {a->p.food_timer, a->p.potion_timer, a->p.karambwan_timer, a->p.prayer_drain_counter, a->p.special_energy,
                             a->p.item_effect_state.special_regen_ticks};
        h = osrs_world_fnv(h, clocks, sizeof(clocks));
        struct {
            uint32_t tol_r1, tol_r2, tol_start, prayers, prayers_new, prayers_on, divine_until, retal_tick, teleblock_end, input_tick;
            EncounterStatClocks clocks;
            uint16_t pvp_in_count, disease_level;
            uint8_t life, in_n, out_n, toxin, stance_pending, autocast_pick, auto_retaliate, protect_item;
            uint8_t retal_kind, recoil_used, pvp_from_overflow, autocast;
            uint64_t stances;
            uint32_t pvp_with, pvp_hitter, pvn_last, aggr_npc, pvp_last, skull_until, last_pvp_hit, retal_source;
            uint16_t spec_obj, toxin_level, autocast_row;
            uint8_t autocast_class;
        } hc;
        memset(&hc, 0, sizeof(hc));
        hc.tol_r1 = a->c.tol_r1, hc.tol_r2 = a->c.tol_r2, hc.tol_start = a->c.tol_start;
        hc.prayers = a->c.prayers, hc.prayers_new = a->c.prayers_new, hc.prayers_on = a->c.prayers_on, hc.divine_until = a->c.divine_until;
        hc.retal_tick = a->c.retal_tick, hc.teleblock_end = a->c.teleblock_end, hc.input_tick = a->c.input_tick, hc.clocks = a->c.clocks;
        hc.pvp_in_count = a->c.pvp_in_count, hc.disease_level = a->c.disease_level, hc.life = a->c.life, hc.in_n = a->c.in_n;
        hc.out_n = a->c.out_n, hc.toxin = a->c.toxin, hc.stance_pending = a->c.stance_pending, hc.autocast_pick = a->c.autocast_pick;
        hc.auto_retaliate = a->c.auto_retaliate, hc.protect_item = a->c.protect_item, hc.retal_kind = a->c.retal_kind;
        hc.recoil_used = a->c.recoil_used, hc.pvp_from_overflow = a->c.pvp_from_overflow, hc.autocast = a->c.autocast;
        hc.stances = a->c.stances, hc.pvp_with = a->c.pvp_with, hc.pvp_hitter = a->c.pvp_hitter, hc.pvn_last = a->c.pvn_last;
        hc.aggr_npc = a->c.aggr_npc, hc.pvp_last = a->c.pvp_last, hc.skull_until = a->c.skull_until, hc.last_pvp_hit = a->c.last_pvp_hit;
        hc.retal_source = a->c.retal_source, hc.spec_obj = a->c.spec_obj, hc.toxin_level = a->c.toxin_level;
        hc.autocast_row = a->c.autocast_row, hc.autocast_class = a->c.autocast_class;
        h = osrs_world_fnv(h, &hc, sizeof(hc));
        h = osrs_world_fnv(h, a->c.q, sizeof(*a->c.q));
        static const WorldGrave z_grave = {0};
        static const WorldOffice z_office = {0};
        h = osrs_world_fnv(h, w->combat.has_grave ? &w->combat.graves[i] : &z_grave, sizeof(WorldGrave));
        const WorldOffice* office = &w->combat.offices[i];
        h = osrs_world_fnv(h, w->combat.has_office || office->coffer ? office : &z_office, sizeof(WorldOffice));
        if (w->combat.retrieval && w->combat.retrieval[i].n) {
            const WorldRetrieval* r = &w->combat.retrieval[i];
            h = osrs_world_fnv(h, &r->service, sizeof(r->service));
            h = osrs_world_fnv(h, &r->fee, sizeof(r->fee));
            h = osrs_world_fnv(h, &r->value, sizeof(r->value));
            h = osrs_world_fnv(h, &r->n, sizeof(r->n));
            h = osrs_world_fnv(h, r->obj, (size_t)r->n * sizeof(r->obj[0]));
            h = osrs_world_fnv(h, r->count, (size_t)r->n * sizeof(r->count[0]));
            h = osrs_world_fnv(h, r->vars, (size_t)r->n * sizeof(r->vars[0]));
        }
    }
    h = osrs_world_fnv(h, w->combat.npc, (size_t)w->s->npc_spawn_count * sizeof(WorldNpcCombat));
    h = osrs_world_fnv(h, w->combat.heroes, (size_t)w->combat.hero_used * sizeof(WorldHero));
    h = osrs_world_fnv(h, &w->combat.boss_blast_n, sizeof(w->combat.boss_blast_n));
    if (w->combat.boss_blast_n) h = osrs_world_fnv(h, w->combat.boss_blasts, w->combat.boss_blast_n * sizeof(WorldBossBlast));
    h = osrs_world_fnv(h, w->combat.boss_attacks, sizeof(w->combat.boss_attacks));
    h = osrs_world_fnv(h, &w->combat.scorpia, sizeof(w->combat.scorpia));
    h = osrs_world_fnv(h, w->combat.boss, sizeof(w->combat.boss));
    h = osrs_world_fnv(h, &w->combat.boss_hazards_n, sizeof(w->combat.boss_hazards_n));
    if (w->combat.boss_hazards_n)
        h = osrs_world_fnv(h, w->combat.boss_hazards, (size_t)w->combat.boss_hazards_n * sizeof(WorldBossHazard));
    h = osrs_world_fnv(h, &w->combat.corp_core, sizeof(w->combat.corp_core));
    h = osrs_world_fnv(h, &w->temple_build, sizeof(w->temple_build));
    h = osrs_world_fnv(h, &w->temple_aggro, sizeof(w->temple_aggro));
    h = osrs_world_fnv(h, &w->tog, sizeof(w->tog));
    if (w->combat.pvp_damage) {
        for (uint32_t i = 0; i < w->agent_count; i++) {
            const WorldPvpDamage* d = &w->combat.pvp_damage[i];
            if (!d->n) continue;
            h = osrs_world_fnv(h, &i, sizeof(i));
            h = osrs_world_fnv(h, &d->n, sizeof(d->n));
            h = osrs_world_fnv(h, d->agent, (size_t)d->n * sizeof(d->agent[0]));
            h = osrs_world_fnv(h, d->dmg, (size_t)d->n * sizeof(d->dmg[0]));
        }
    }
    h = osrs_world_fnv(h, w->zones, ((size_t)1 << w->zone_bits) * sizeof(WorldZone));
    h = osrs_world_fnv(h, w->overlays, (size_t)w->overlay_used * sizeof(WorldOverlay));
    h = osrs_world_fnv(h, w->loc_deltas, (size_t)w->loc_delta_used * sizeof(WorldLocDelta));
    /* Like WorldTally, discard credit is telemetry, not simulated state. */
    for (uint16_t i = 0; i < w->obj_used; i++) h = osrs_world_fnv(h, &w->objs[i], offsetof(WorldObj, dropped));
    h = osrs_world_fnv(h, w->obj_spawn_back, (size_t)w->s->obj_spawn_count * sizeof(uint32_t));
    h = osrs_world_fnv(h, w->obj_spawn_live, (size_t)w->s->obj_spawn_count * sizeof(uint16_t));
    h = osrs_world_fnv(h, w->events, (size_t)w->event_used * sizeof(WorldEvent));
    h = osrs_world_fnv(h, w->wheel, sizeof(w->wheel));
    h = osrs_world_fnv(h, w->npcs, (size_t)w->s->npc_spawn_count * sizeof(WorldNpc));
    h = osrs_world_fnv(h, w->roam, w->roam_n * sizeof(uint32_t));
    h = osrs_world_fnv(h, w->npc_type, (size_t)w->npc_count * sizeof(uint16_t));
    h = osrs_world_fnv(h, w->npc_revert, (size_t)w->npc_count * sizeof(uint32_t));
    h = osrs_world_fnv(h, w->npc_active, (size_t)(w->s->npc_spawn_count / 64 + 1) * sizeof(uint64_t));
    h = osrs_world_fnv(h, w->loc_hidden, (size_t)(w->s->loc_count / 64 + 1) * sizeof(uint64_t));
    for (uint32_t k = 0; k < w->owned_cap; k++) {
        if (w->owned_by[k] == WORLD_NO_AGENT) continue;
        uint32_t i = w->s->npc_spawn_count + k;
        h = osrs_world_fnv(h, &w->owned[k], sizeof(w->owned[k]));
        h = osrs_world_fnv(h, &w->owned_by[k], sizeof(w->owned_by[k]));
        h = osrs_world_fnv(h, &w->owned_until[k], sizeof(w->owned_until[k]));
        h = osrs_world_fnv(h, &w->owned_kind[k], sizeof(w->owned_kind[k]));
        h = osrs_world_fnv(h, &w->npcs[i], sizeof(WorldNpc));
        h = osrs_world_fnv(h, &w->combat.npc[i], sizeof(WorldNpcCombat));
    }
    h = world_boss_hash_all(w, h);
    if (__builtin_expect(w->con_hash != NULL, 0)) h = w->con_hash(w, h);
    return h;
}

#include "ocean/osrs/world/world_quest.h"
#include "ocean/osrs/world/world_slayer.h"
#include "ocean/osrs/world/world_combat.h"
#include "ocean/osrs/world/world_boss_common.h"
#include "ocean/osrs/world/world_raid_cox.h"
#include "ocean/osrs/world/world_raid_toa.h"
#include "ocean/osrs/world/world_boss_tzhaar.h"
#include "ocean/osrs/world/world_boss_nex_moons.h"
#include "ocean/osrs/world/world_raid_tob.h"
#include "ocean/osrs/world/world_boss_gauntlet_colo.h"
#include "ocean/osrs/world/world_boss_skilling.h"
#include "ocean/osrs/world/world_boss_dt2_nightmare.h"
#include "ocean/osrs/world/world_minigames_bis.h"
#include "ocean/osrs/world/world_boss_midgame.h"

/** Tears down all boss/raid/minigame heap state (including dynamic owned_maps) and core World allocations. */
static inline void world_destroy(World* w) {
    if (!w) return;
    if (w->tzhaar) {
        world_tzhaar_destroy(w->tzhaar);
        w->tzhaar = NULL;
    }
    if (w->gauntlet_colo) {
        world_gc_destroy(w->gauntlet_colo);
        w->gauntlet_colo = NULL;
    }
    if (w->dt2_nm) world_dt2_nm_destroy(w);
    if (w->midgame_boss) world_midgame_destroy(w);
    world_state_destroy(w);
}

/** Resets per-agent state across all 13 boss, raid and minigame subsystems on logout/retire/login (restores Blue Moon frozen weapon before snapshot). */
static inline void world_content_agent_logout(World* w, uint32_t agent) {
    world_tog_agent_logout(w, agent);
    if (__builtin_expect(w->tzhaar != NULL, 0)) world_tzhaar_agent_logout(w, agent);
    if (__builtin_expect(w->combat.zulrah != NULL, 0)) world_zulrah_agent_logout(w, agent);
    if (__builtin_expect(w->combat.vorkath != NULL, 0)) world_vorkath_agent_logout(w, agent);
    if (__builtin_expect(w->gauntlet_colo != NULL, 0)) world_gc_agent_logout(w, agent);
    if (__builtin_expect(w->nex_moons != NULL, 0)) world_nex_moons_agent_logout(w, agent);
    if (__builtin_expect(w->skilling_boss != NULL, 0)) world_skilling_boss_agent_logout(w, agent);
    if (__builtin_expect(w->minigames_bis != NULL, 0)) world_minigames_bis_agent_logout(w, agent);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) world_dt2_nm_agent_logout(w, agent);
    if (__builtin_expect(w->midgame_boss != NULL, 0)) world_midgame_agent_logout(w, agent);
    if (__builtin_expect(w->combat.slayer_boss != NULL, 0)) world_slayer_boss_agent_logout(w, agent);
    if (__builtin_expect(w->cox != NULL, 0)) world_cox_agent_logout(w, agent);
    if (__builtin_expect(w->toa != NULL, 0)) world_toa_agent_logout(w, agent);
    if (__builtin_expect(w->tob != NULL, 0)) world_tob_agent_logout(w, agent);
}

/** Cleans up active raid/minigame/instanced-boss membership and strips arena-only items when an agent teleports out of bounds. */
static inline void world_content_on_teleport(World* w, uint32_t agent, uint16_t dst_x, uint16_t dst_y, uint8_t dst_plane) {
    if (__builtin_expect(w->cox != NULL, 0)) {
        if (cox_member_idx(w->cox, agent) >= 0 && cox_room_at(dst_x, dst_y, dst_plane) < 0)
            cox_leave_raid(w, agent);
    }
    if (__builtin_expect(w->tob != NULL, 0)) {
        if (tob_member_idx(w->tob, agent) >= 0 && tob_room_at(dst_x, dst_y, dst_plane) < 0)
            world_tob_agent_logout(w, agent);
    }
    if (__builtin_expect(w->toa != NULL, 0)) {
        if (toa_member_idx(w->toa, agent) >= 0 && toa_room_at(dst_x, dst_y, dst_plane) < 0)
            world_toa_agent_logout(w, agent);
    }
    if (__builtin_expect(w->tzhaar != NULL, 0) && agent < w->tzhaar->agent_cap) {
        uint8_t mode = w->tzhaar->inst[agent].mode;
        if (mode == TZ_MODE_FIGHT_CAVE &&
            !(dst_plane == 0 && dst_x >= TZ_FC_X0 && dst_x <= TZ_FC_X1 && dst_y >= TZ_FC_Y0 && dst_y <= TZ_FC_Y1))
            world_tzhaar_agent_logout(w, agent);
        else if (mode == TZ_MODE_INFERNO &&
                 !(dst_plane == 0 && dst_x >= TZ_INF_MIN_X && dst_x <= TZ_INF_MAX_X && dst_y >= TZ_INF_MIN_Y && dst_y <= TZ_INF_MAX_Y))
            world_tzhaar_agent_logout(w, agent);
    }
    if (__builtin_expect(w->gauntlet_colo != NULL, 0) && agent < w->gauntlet_colo->agent_cap) {
        uint8_t mode = w->gauntlet_colo->inst[agent].mode;
        if (mode == GC_MODE_COLO &&
            !(dst_plane == 0 && dst_x >= GC_COLO_OX && dst_x < GC_COLO_OX + 32 && dst_y >= GC_COLO_OY && dst_y < GC_COLO_OY + 32))
            world_gc_agent_logout(w, agent);
        else if (mode == GC_MODE_GAUNTLET &&
                 !(dst_plane == GC_G_PLANE && dst_x >= GC_G_NORM_OX && dst_x < GC_G_NORM_OX + 64 && dst_y >= GC_G_OY && dst_y < GC_G_OY + 64))
            world_gc_agent_logout(w, agent);
        else if (mode == GC_MODE_CG &&
                 !(dst_plane == GC_G_PLANE && dst_x >= GC_G_CG_OX && dst_x < GC_G_CG_OX + 64 && dst_y >= GC_G_OY && dst_y < GC_G_OY + 64))
            world_gc_agent_logout(w, agent);
    }
    if (__builtin_expect(w->skilling_boss != NULL, 0))
        world_skilling_boss_on_teleport(w, agent, dst_x, dst_y, dst_plane);
    if (__builtin_expect(w->minigames_bis != NULL, 0))
        world_minigames_bis_on_teleport(w, agent, dst_x, dst_y, dst_plane);
    world_tog_on_teleport(w, agent, dst_x, dst_y, dst_plane);
}

#endif
