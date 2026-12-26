#ifndef OSRS_WORLD_BOSS_TZHAAR_H
#define OSRS_WORLD_BOSS_TZHAAR_H

#include "ocean/osrs/osrs_monsters_generated.h"
#include "ocean/osrs/encounters/inferno/inferno_core.h"
#include "ocean/osrs/world/world_boss_common.h"

/* Solo instanced TzHaar Fight Cave (63 waves -> Fire Cape + 8,064 Tokkul) and
   The Inferno (69 waves -> Infernal Cape + 16,440 Tokkul).
   Lazily allocated on World.tzhaar on first TzHaar entrance or TzHaar-Ket-Keh interaction;
   zero memory and near-zero branch cost when w->tzhaar == NULL. */

#define TZ_MAX_NPCS 24
#define TZ_MAX_DEAD_MOBS 12
#define TZ_MAX_JAD_HITS 8
#define TZ_MAX_SPARKS 24
#define TZ_MAX_NPC_HITS 16
#define TZ_NO_SLOT 0xFFu
#define TZ_RNG_BASE 0x7A00u

enum {
    TZ_LOC_FC_ENTRANCE = 11833,
    TZ_LOC_FC_EXIT = 11834,
    TZ_LOC_INF_ENTRANCE = 30352,
    TZ_LOC_INF_EXIT = 30283,
    TZ_NPC_KET_KEH = 7690,
    TZ_OBJ_TOKKUL = 6529,
    TZ_OBJ_FIRE_CAPE = 6570,
    TZ_OBJ_INFERNAL_CAPE = 21295,
};

enum {
    TZ_FC_OUT_X = 2438,
    TZ_FC_OUT_Y = 5168,
    TZ_FC_IN_X = 2413,
    TZ_FC_IN_Y = 5117,
    TZ_FC_X0 = 2368,
    TZ_FC_X1 = 2431,
    TZ_FC_Y0 = 5056,
    TZ_FC_Y1 = 5119,
    TZ_FC_WAVES = 63,
    TZ_FC_TOKKUL_WIN = 8064,
    TZ_FC_WAVE_DELAY = 4,

    TZ_INF_OUT_X = 2495,
    TZ_INF_OUT_Y = 5113,
    TZ_INF_ORIGIN_X = INF_CORE_SCENE_ORIGIN_X,
    TZ_INF_ORIGIN_Y = INF_CORE_SCENE_ORIGIN_Y,
    TZ_INF_MIN_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ARENA_MIN_X,
    TZ_INF_MAX_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ARENA_MAX_X,
    TZ_INF_MIN_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_ARENA_MIN_Y,
    TZ_INF_MAX_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_ARENA_MAX_Y,
    TZ_INF_START_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_PLAYER_START_X,
    TZ_INF_START_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_PLAYER_START_Y,
    TZ_INF_W67_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_W67_PLAYER_X,
    TZ_INF_W67_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_W67_PLAYER_Y,
    TZ_INF_W68_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_W68_PLAYER_X,
    TZ_INF_W68_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_W68_PLAYER_Y,
    TZ_INF_ZUK_PLAYER_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ZUK_PLAYER_START_X,
    TZ_INF_ZUK_PLAYER_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_ZUK_PLAYER_START_Y,
    TZ_INF_ZUK_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ZUK_X,
    TZ_INF_ZUK_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_ZUK_Y,
    TZ_INF_SHIELD_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ZUK_SHIELD_X,
    TZ_INF_SHIELD_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_ZUK_SHIELD_Y,
    TZ_INF_SHIELD_MIN_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ZUK_SHIELD_MIN_X,
    TZ_INF_SHIELD_MAX_X = INF_CORE_SCENE_ORIGIN_X + INF_CORE_ZUK_SHIELD_MAX_X,
    TZ_INF_SAFE_MIN_Y = INF_CORE_SCENE_ORIGIN_Y + INF_CORE_ZUK_SHIELD_SAFE_MIN_Y,
    TZ_INF_PILLARS = INF_CORE_NUM_PILLARS,
    TZ_INF_PILLAR_SIZE = INF_CORE_PILLAR_SIZE,
    TZ_INF_PILLAR_HP = INF_CORE_PILLAR_HP,
    TZ_INF_WAVES = INF_CORE_NUM_WAVES,
    TZ_INF_TOKKUL_WIN = 16440,
    TZ_INF_TOKKUL_PARTIAL_MAX = 8220,
    TZ_INF_WAVE_DELAY = 6,
    TZ_INF_ZUK_MAX_HIT = INF_CORE_ZUK_MAX_HIT,
    TZ_JAD_TELEGRAPH_TICKS = 3,
};

typedef enum {
    TZ_MODE_NONE = 0,
    TZ_MODE_FIGHT_CAVE = 1,
    TZ_MODE_INFERNO = 2,
} TzhaarMode;

typedef enum {
    TZ_MOB_FC_KIH = 0,
    TZ_MOB_FC_KEK,
    TZ_MOB_FC_KEK_SPLIT,
    TZ_MOB_FC_XIL,
    TZ_MOB_FC_MEJKOT,
    TZ_MOB_FC_ZEK,
    TZ_MOB_FC_JAD,
    TZ_MOB_FC_HURKOT,
    TZ_MOB_INF_NIBBLER,
    TZ_MOB_INF_BAT,
    TZ_MOB_INF_BLOB,
    TZ_MOB_INF_BLOB_MELEE,
    TZ_MOB_INF_BLOB_RANGE,
    TZ_MOB_INF_BLOB_MAGE,
    TZ_MOB_INF_MELEER,
    TZ_MOB_INF_RANGER,
    TZ_MOB_INF_MAGER,
    TZ_MOB_INF_JAD,
    TZ_MOB_INF_HEALER_JAD,
    TZ_MOB_INF_ZUK,
    TZ_MOB_INF_SHIELD,
    TZ_MOB_INF_HEALER_ZUK,
    TZ_MOB_COUNT,
} TzhaarMobKind;

typedef struct {
    uint16_t npc_id;
    uint16_t hp;
    int16_t att, str, def, mag, rng;
    int16_t att_melee, str_melee, att_mag, att_rng, str_rng;
    int16_t def_melee, def_mag, def_rng;
    uint16_t max_hit;
    uint8_t size, speed, range, style, can_melee, stun_spawn, can_move;
} TzMobSpec;

typedef struct {
    uint32_t world_idx;
    uint16_t npc_id;
    uint16_t max_hp, max_hit;
    uint8_t active, kind, attackable, size, speed, range, style, can_melee, can_move;
    uint8_t aggro_slot, owner_slot, healer_spawned, resurrected, healed_full;
    uint8_t telegraph_style, blob_scanned, had_los;
    uint8_t attack_timer, stun_timer, heal_timer, dig_freeze, dig_delay, no_los_ticks, revive_cd;
    uint32_t frozen_until, telegraph_tick;
    OsrsNpcCombat combat;
} WorldTzhaarNpc;

typedef struct {
    int16_t x, y, hp;
    uint8_t active, pad;
} WorldTzhaarPillar;

typedef struct {
    uint8_t kind;
    uint16_t hp, max_hp;
} WorldTzhaarDead;

typedef struct {
    uint8_t active, style, src_slot;
    uint16_t max_hit;
    uint32_t src_world_idx, check_tick, land_tick;
} WorldTzhaarJadHit;

typedef struct {
    uint8_t active, damage;
    int16_t x, y;
    uint32_t land_tick, src_world_idx;
} WorldTzhaarSpark;

typedef struct {
    uint8_t active, target_slot;
    uint16_t damage;
    uint32_t land_tick;
} WorldTzhaarNpcHit;

typedef struct {
    uint8_t inferno_unlocked, mode, wave, rotation;
    uint8_t wave_pending, nibbler_target_pillar, dead_mob_n;
    uint8_t shield_slot, shield_freeze, enraged, has_paused, timer_paused, jad_spawned, healers_spawned;
    int8_t shield_dir;
    uint16_t set_timer, set_interval;
    uint32_t wave_spawn_tick, rng_seq;
    uint32_t fc_clears, inf_clears;
    WorldTzhaarPillar pillars[TZ_INF_PILLARS];
    WorldTzhaarNpc npcs[TZ_MAX_NPCS];
    WorldTzhaarDead dead_mobs[TZ_MAX_DEAD_MOBS];
    WorldTzhaarJadHit jad_hits[TZ_MAX_JAD_HITS];
    WorldTzhaarSpark sparks[TZ_MAX_SPARKS];
    WorldTzhaarNpcHit npc_hits[TZ_MAX_NPC_HITS];
} WorldTzhaarInst;

typedef struct WorldTzhaar {
    uint32_t agent_cap;
    uint32_t active_n;
    uint8_t* owned_map;
    WorldTzhaarInst inst[] __attribute__((aligned(16)));
} WorldTzhaar;

static const int16_t TZ_FC_SPAWN_XY[5][2] = {
    {2416, 5080}, /* SE */
    {2379, 5070}, /* SW */
    {2398, 5086}, /* C  */
    {2379, 5103}, /* NW */
    {2402, 5070}, /* S  */
};

static const uint8_t TZ_FC_ROTATION[15] = {
    0, 1, 2, 3, 1, 0, 4, 3, 2, 0, 1, 4, 4, 2, 4,
};

static inline uint8_t tz_inf_kind_from_core(uint8_t core_type) {
    switch ((InfCoreNpcType)core_type) {
        case INF_CORE_NPC_NIBBLER:    return TZ_MOB_INF_NIBBLER;
        case INF_CORE_NPC_BAT:        return TZ_MOB_INF_BAT;
        case INF_CORE_NPC_BLOB:       return TZ_MOB_INF_BLOB;
        case INF_CORE_NPC_BLOB_MELEE: return TZ_MOB_INF_BLOB_MELEE;
        case INF_CORE_NPC_BLOB_RANGE: return TZ_MOB_INF_BLOB_RANGE;
        case INF_CORE_NPC_BLOB_MAGE:  return TZ_MOB_INF_BLOB_MAGE;
        case INF_CORE_NPC_MELEER:     return TZ_MOB_INF_MELEER;
        case INF_CORE_NPC_RANGER:     return TZ_MOB_INF_RANGER;
        case INF_CORE_NPC_MAGER:      return TZ_MOB_INF_MAGER;
        case INF_CORE_NPC_JAD:        return TZ_MOB_INF_JAD;
        case INF_CORE_NPC_ZUK:        return TZ_MOB_INF_ZUK;
        case INF_CORE_NPC_HEALER_JAD: return TZ_MOB_INF_HEALER_JAD;
        case INF_CORE_NPC_HEALER_ZUK: return TZ_MOB_INF_HEALER_ZUK;
        case INF_CORE_NPC_ZUK_SHIELD: return TZ_MOB_INF_SHIELD;
        default: world_abort("tz_inf_kind_from_core: unknown InfCoreNpcType");
    }
    return TZ_MOB_INF_NIBBLER;
}

/* Canonical Fight Cave stats (OSRS Wiki / osrs-dps-calc); Inferno mobs read MONSTER_DATABASE directly. */
static const TzMobSpec TZ_FC_SPECS[8] = {
    {3116,  10,  20,  30,  15,  15,  30, 0, 0,  0, 0, 0, 0,   0,   0,  4, 1, 4,  1, ATTACK_STYLE_MELEE,  0, 0, 1}, /* Tz-Kih */
    {3118,  20,  40,  60,  30,  30,  60, 0, 0,  0, 0, 0, 0,   0,   0,  7, 2, 4,  1, ATTACK_STYLE_MELEE,  0, 0, 1}, /* Tz-Kek 45 */
    {3120,  10,  20,  30,  15,  15,  30, 0, 0,  0, 0, 0, 0,   0,   0,  4, 1, 4,  1, ATTACK_STYLE_MELEE,  0, 0, 1}, /* Tz-Kek 22 */
    {3121,  40,  80, 120,  60,  60, 120, 0, 0,  0, 0, 0, 0,   0,   0, 13, 3, 4, 15, ATTACK_STYLE_RANGED, 1, 0, 1}, /* Tok-Xil */
    {3123,  80, 160, 240, 120, 120, 240, 0, 0,  0, 0, 0, 0,   0,   0, 25, 4, 4,  1, ATTACK_STYLE_MELEE,  0, 0, 1}, /* Yt-MejKot */
    {3125, 160, 320, 480, 240, 240, 480, 0, 0, 60, 0, 0, 0,   0,   0, 52, 5, 4, 15, ATTACK_STYLE_MAGIC,  1, 0, 1}, /* Ket-Zek */
    {3127, 250, 640, 960, 480, 480, 960, 0, 0, 60, 0, 0, 0,   0,   0, 97, 5, 8, 15, ATTACK_STYLE_RANGED, 1, 0, 1}, /* TzTok-Jad */
    {3128,  60, 140, 100,  60, 120, 120, 0, 0,  0, 0, 0, 0, 100, 100, 14, 1, 4,  1, ATTACK_STYLE_MELEE,  0, 1, 1}, /* Yt-HurKot */
};

static inline TzMobSpec tz_mob_spec(uint8_t kind) {
    if (kind < 8) return TZ_FC_SPECS[kind];
    static const MonsterIndex INF_MON[14] = {
        MON_JAL_NIB, MON_JAL_MEJRAH, MON_JAL_AK, MON_JAL_AKREK_KET, MON_JAL_AKREK_XIL,
        MON_JAL_AKREK_MEJ, MON_JAL_IMKOT, MON_JAL_XIL, MON_JAL_ZEK, MON_JALTOK_JAD,
        MON_YT_HURKOT, MON_TZKAL_ZUK, MON_ZUK_SHIELD, MON_JAL_MEJJAK,
    };
    static const struct { uint8_t range, style, can_melee, stun, can_move, decision; uint16_t max_override; } INF_OV[14] = {
        { 1, ATTACK_STYLE_MELEE,  0, 1, 1, 0, 0},                  /* Jal-Nib */
        { 4, ATTACK_STYLE_RANGED, 0, 0, 1, 0, 0},                  /* Jal-MejRah */
        {15, ATTACK_STYLE_MAGIC,  1, 0, 1, INF_CORE_BLOB_HALF_CYCLE_TICKS, 0}, /* Jal-Ak (3t half-cycle) */
        { 1, ATTACK_STYLE_MELEE,  0, 0, 1, 0, 0},                  /* Jal-AkRek-Ket */
        {15, ATTACK_STYLE_RANGED, 0, 0, 1, 0, 0},                  /* Jal-AkRek-Xil */
        {15, ATTACK_STYLE_MAGIC,  0, 0, 1, 0, 0},                  /* Jal-AkRek-Mej */
        { 1, ATTACK_STYLE_MELEE,  0, 0, 1, 0, 0},                  /* Jal-ImKot */
        {15, ATTACK_STYLE_RANGED, 1, 0, 1, 0, 0},                  /* Jal-Xil */
        {15, ATTACK_STYLE_MAGIC,  1, 0, 1, 0, 0},                  /* Jal-Zek */
        {50, ATTACK_STYLE_RANGED, 1, 0, 1, 0, 0},                  /* JalTok-Jad */
        { 1, ATTACK_STYLE_MELEE,  0, 1, 1, 0, 0},                  /* Yt-HurKot */
        {99, ATTACK_STYLE_MAGIC,  0, 8, 0, 0, INF_CORE_ZUK_MAX_HIT}, /* TzKal-Zuk (148 unshielded) */
        { 0, ATTACK_STYLE_NONE,   0, 1, 0, 0, 0},                  /* Ancestral Glyph */
        {99, ATTACK_STYLE_MAGIC,  0, 1, 0, 0, 0},                  /* Jal-MejJak */
    };
    uint8_t idx = (uint8_t)(kind - 8);
    const MonsterStats* m = &MONSTER_DATABASE[INF_MON[idx]];
    uint8_t spd = INF_OV[idx].decision ? INF_OV[idx].decision : (uint8_t)m->attack_speed;
    uint16_t mh = INF_OV[idx].max_override ? INF_OV[idx].max_override : (uint16_t)m->max_hit;
    return (TzMobSpec){
        (uint16_t)m->npc_id, (uint16_t)m->hp,
        m->att_level, m->str_level, m->def_level, m->magic_level, m->range_level,
        m->melee_att_bonus, m->melee_str_bonus, m->magic_att_bonus, m->range_att_bonus, m->ranged_str_bonus,
        m->stab_def, m->magic_def, m->ranged_def, mh,
        (uint8_t)m->size, spd, INF_OV[idx].range, INF_OV[idx].style,
        INF_OV[idx].can_melee, INF_OV[idx].stun, INF_OV[idx].can_move,
    };
}

/* ---- lazy allocation & ownership ---- */

static inline WorldTzhaar* tz_ensure(World* w) {
    if (w->tzhaar) return w->tzhaar;
    uint32_t ac = w->agent_count ? w->agent_count : 1u;
    size_t bytes = sizeof(WorldTzhaar) + ac * sizeof(WorldTzhaarInst);
    WorldTzhaar* tz = (WorldTzhaar*)calloc(1, bytes + w->owned_cap);
    if (!tz) world_abort("world tzhaar allocation failed");
    tz->agent_cap = ac;
    tz->owned_map = (uint8_t*)tz + bytes;
    memset(tz->owned_map, TZ_NO_SLOT, w->owned_cap);
    for (uint32_t a = 0; a < ac; a++) tz->inst[a].shield_slot = TZ_NO_SLOT;
    w->tzhaar = tz;
    return tz;
}

static inline void world_tzhaar_destroy(WorldTzhaar* tz) {
    free(tz);
}

static inline const WorldTzhaarInst* world_tzhaar_inst(const World* w, uint32_t agent) {
    if (!w->tzhaar || agent >= w->tzhaar->agent_cap) return NULL;
    return &w->tzhaar->inst[agent];
}

static inline int world_tzhaar_owns_npc(const World* w, uint32_t i) {
    if (!w->tzhaar || i < w->s->npc_spawn_count || i >= w->npc_count) return 0;
    uint32_t k = i - w->s->npc_spawn_count;
    return w->tzhaar->owned_map[k] != TZ_NO_SLOT;
}

static inline WorldTzhaarNpc* tz_npc_of(const World* w, uint32_t i, uint32_t* out_agent, uint8_t* out_slot) {
    WorldTzhaar* tz = w->tzhaar;
    uint32_t ag;
    uint8_t slot = world_boss_instance_slot(w, i, tz->owned_map, tz->agent_cap, &ag);
    if (slot == TZ_NO_SLOT) return NULL;
    if (out_agent) *out_agent = ag;
    if (out_slot) *out_slot = slot;
    return &tz->inst[ag].npcs[slot];
}

static inline uint32_t tz_rand(const World* w, uint32_t agent, WorldTzhaarInst* inst, uint32_t bound) {
    uint32_t seq = inst->rng_seq++;
    return world_rng_below(world_rng(w->seed, w->tick, (agent << 16) ^ seq, TZ_RNG_BASE + (seq & 0xFFu)), bound);
}

static inline int tz_in_arena(const WorldAgent* a, uint8_t mode) {
    if (a->plane != 0) return 0;
    if (mode == TZ_MODE_FIGHT_CAVE)
        return a->p.x >= TZ_FC_X0 && a->p.x <= TZ_FC_X1 && a->p.y >= TZ_FC_Y0 && a->p.y <= TZ_FC_Y1;
    if (mode == TZ_MODE_INFERNO)
        return a->p.x >= 2240 && a->p.x <= 2303 && a->p.y >= 5312 && a->p.y <= 5375;
    return 0;
}

/* ---- collision, pillars & LoS ---- */

static inline void tz_pillar_arrays(const WorldTzhaarInst* inst,
                                    int px[INF_CORE_NUM_PILLARS],
                                    int py[INF_CORE_NUM_PILLARS],
                                    uint8_t alive[INF_CORE_NUM_PILLARS]) {
    for (int p = 0; p < INF_CORE_NUM_PILLARS; p++) {
        px[p] = inst->pillars[p].x;
        py[p] = inst->pillars[p].y;
        alive[p] = inst->pillars[p].active;
    }
}

static inline int world_tzhaar_tile_blocked(const World* w, uint32_t agent, int x, int y) {
    if (!w->tzhaar || agent >= w->tzhaar->agent_cap) return 0;
    const WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    if (inst->mode != TZ_MODE_INFERNO) return 0;
    int px[INF_CORE_NUM_PILLARS], py[INF_CORE_NUM_PILLARS];
    uint8_t alive[INF_CORE_NUM_PILLARS];
    tz_pillar_arrays(inst, px, py, alive);
    return inf_core_tile_in_pillar(x, y, px, py, alive);
}

static inline int tz_pillar_blocks(const WorldTzhaarInst* inst, int x, int y, int size) {
    if (inst->mode != TZ_MODE_INFERNO) return 0;
    int px[INF_CORE_NUM_PILLARS], py[INF_CORE_NUM_PILLARS];
    uint8_t alive[INF_CORE_NUM_PILLARS];
    tz_pillar_arrays(inst, px, py, alive);
    return inf_core_footprint_in_pillar(x, y, size, px, py, alive);
}

static inline int tz_tile_walkable(const World* w, const WorldTzhaarInst* inst, int x, int y, int size) {
    if (inst->mode == TZ_MODE_INFERNO) {
        if (x < TZ_INF_MIN_X || x + size - 1 > TZ_INF_MAX_X || y < TZ_INF_MIN_Y || y + size - 1 > TZ_INF_MAX_Y) return 0;
        if (tz_pillar_blocks(inst, x, y, size)) return 0;
    } else {
        if (x < TZ_FC_X0 || x + size - 1 > TZ_FC_X1 || y < TZ_FC_Y0 || y + size - 1 > TZ_FC_Y1) return 0;
    }
    for (int dx = 0; dx < size; dx++)
        for (int dy = 0; dy < size; dy++)
            if ((world_flags(w, (uint32_t)(x + dx), (uint32_t)(y + dy), 0) & OSRS_WORLD_FLOOR_BLOCKED) ||
                world_step_mask(w, (uint32_t)(x + dx), (uint32_t)(y + dy), 0) == 0)
                return 0;
    return 1;
}

static inline int tz_npc_collides_peer(const World* w, const WorldTzhaarInst* inst, uint8_t self_slot, int x, int y, int size) {
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++) {
        if (s == self_slot || !inst->npcs[s].active) continue;
        uint8_t k = inst->npcs[s].kind;
        if (k == TZ_MOB_INF_NIBBLER || k == TZ_MOB_INF_SHIELD) continue;
        const WorldNpc* m = &w->npcs[inst->npcs[s].world_idx];
        if (los_aabb_overlap(x, y, size, m->x, m->y, m->size)) return 1;
    }
    return 0;
}

static inline int tz_pillar_los_blocked(const WorldTzhaarInst* inst, int ax, int ay, int asz, int tx, int ty, int tsz) {
    if (inst->mode != TZ_MODE_INFERNO) return 0;
    int px[INF_CORE_NUM_PILLARS], py[INF_CORE_NUM_PILLARS];
    uint8_t alive[INF_CORE_NUM_PILLARS];
    tz_pillar_arrays(inst, px, py, alive);
    return inf_core_pillar_blocks_los(ax, ay, asz, tx, ty, tsz, px, py, alive);
}

static inline int tz_los_clear(const World* w, const WorldTzhaarInst* inst, int ax, int ay, int asz, int tx, int ty, int tsz, int range) {
    if (range == 1)
        return tsz == 1 ? inf_core_cardinal_adjacent(tx, ty, ax, ay, asz)
                        : (encounter_rect_distance(ax, ay, asz, tx, ty, tsz) == 1);
    int dist = encounter_rect_distance(ax, ay, asz, tx, ty, tsz);
    if (dist == 0 || dist > range) return 0;
    if (tz_pillar_los_blocked(inst, ax, ay, asz, tx, ty, tsz)) return 0;
    if (inst->mode == TZ_MODE_FIGHT_CAVE) {
        int sx = ax + asz / 2, sy = ay + asz / 2;
        return world_line_of_sight(w, 0, sx, sy, tx, ty, tsz, tsz);
    }
    return 1;
}

static inline int world_tzhaar_player_los(const World* w, const WorldAgent* a, uint32_t i) {
    uint32_t owner = WORLD_NO_AGENT;
    const WorldTzhaarNpc* tn = tz_npc_of(w, i, &owner, NULL);
    if (!tn || !tn->active) return 0;
    const WorldTzhaarInst* inst = &w->tzhaar->inst[owner];
    const WorldNpc* n = &w->npcs[i];
    if (inst->mode == TZ_MODE_INFERNO) return !tz_pillar_los_blocked(inst, a->p.x, a->p.y, 1, n->x, n->y, n->size);
    return world_line_of_sight(w, 0, a->p.x, a->p.y, n->x, n->y, n->size, n->size);
}

/* ---- spawn / despawn ---- */

static inline uint8_t tz_spawn_npc(World* w, uint32_t agent, uint8_t kind, int x, int y) {
    WorldTzhaar* tz = w->tzhaar;
    WorldTzhaarInst* inst = &tz->inst[agent];
    uint8_t slot = TZ_NO_SLOT;
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++)
        if (!inst->npcs[s].active) { slot = s; break; }
    if (slot == TZ_NO_SLOT) world_abort("tz_spawn_npc: tzhaar npc slots full");

    TzMobSpec sp = tz_mob_spec(kind);
    uint32_t i = world_boss_spawn_npc_ex(w, agent, WBOSS_TZHAAR, sp.npc_id, x, y, 0, sp.size, sp.hp, WBOSS_SPAWN_INSTANCED);
    uint32_t k = i - w->s->npc_spawn_count;
    w->npcs[i].mode = WORLD_NPC_COMBAT;
    w->combat.npc[i].target = agent;

    WorldTzhaarNpc* tn = &inst->npcs[slot];
    memset(tn, 0, sizeof(*tn));
    tn->world_idx = i;
    tn->npc_id = sp.npc_id;
    tn->max_hp = sp.hp;
    tn->max_hit = sp.max_hit;
    tn->active = 1;
    tn->kind = kind;
    tn->attackable = (uint8_t)(kind != TZ_MOB_INF_SHIELD);
    tn->size = sp.size;
    tn->speed = sp.speed;
    tn->range = sp.range;
    tn->style = sp.style;
    tn->can_melee = sp.can_melee;
    tn->can_move = sp.can_move;
    tn->aggro_slot = TZ_NO_SLOT;
    tn->owner_slot = TZ_NO_SLOT;
    tn->healed_full = 1;
    tn->blob_scanned = TZ_NO_SLOT;
    tn->attack_timer = sp.speed;
    tn->stun_timer = sp.stun_spawn;
    tn->combat = (OsrsNpcCombat){
        .att_level = sp.att, .str_level = sp.str, .def_level = sp.def, .magic_level = sp.mag, .ranged_level = sp.rng,
        .att_bonus_melee = sp.att_melee, .str_bonus_melee = sp.str_melee,
        .att_bonus_magic = sp.att_mag, .att_bonus_ranged = sp.att_rng, .str_bonus_ranged = sp.str_rng,
        .def_stab = sp.def_melee, .def_slash = sp.def_melee, .def_crush = sp.def_melee,
        .def_magic = sp.def_mag, .def_light = sp.def_rng, .def_standard = sp.def_rng, .def_heavy = sp.def_rng,
        .weak_element = 0xFF,
    };
    tz->owned_map[k] = slot;
    return slot;
}

static inline void tz_despawn_slot(World* w, uint32_t agent, uint8_t slot) {
    WorldTzhaar* tz = w->tzhaar;
    WorldTzhaarInst* inst = &tz->inst[agent];
    WorldTzhaarNpc* tn = &inst->npcs[slot];
    if (!tn->active) return;
    uint32_t i = tn->world_idx;
    uint32_t k = i - w->s->npc_spawn_count;
    if (k < w->owned_cap) tz->owned_map[k] = TZ_NO_SLOT;
    world_boss_despawn_npc(w, i, 1);
    tn->active = 0;
    if (inst->shield_slot == slot) inst->shield_slot = TZ_NO_SLOT;
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].aggro_slot == slot) inst->npcs[s].aggro_slot = TZ_NO_SLOT;
}

static inline void tz_clear_npcs(World* w, uint32_t agent) {
    WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active) tz_despawn_slot(w, agent, s);
    memset(inst->jad_hits, 0, sizeof(inst->jad_hits));
    memset(inst->sparks, 0, sizeof(inst->sparks));
    memset(inst->npc_hits, 0, sizeof(inst->npc_hits));
    inst->dead_mob_n = 0;
    inst->shield_slot = TZ_NO_SLOT;
}

static inline void tz_finish_instance(World* w, uint32_t agent, int won) {
    WorldTzhaar* tz = w->tzhaar;
    WorldTzhaarInst* inst = &tz->inst[agent];
    if (inst->mode == TZ_MODE_NONE) return;
    uint8_t mode = inst->mode;
    uint8_t wave = inst->wave;
    tz_clear_npcs(w, agent);
    inst->mode = TZ_MODE_NONE;
    inst->wave = 0;
    inst->wave_pending = 0;
    if (tz->active_n) tz->active_n--;

    uint32_t out_x = mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_OUT_X : TZ_INF_OUT_X;
    uint32_t out_y = mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_OUT_Y : TZ_INF_OUT_Y;
    uint32_t out_tile = osrs_world_pack_tile(out_x, out_y, 0);
    world_death_clear_combat(w, agent);
    world_agent_place(w, agent, out_x, out_y, 0);
    w_anim(w, agent, WORLD_ANIM_RESET);

    if (mode == TZ_MODE_FIGHT_CAVE) {
        uint32_t tokkul = won ? TZ_FC_TOKKUL_WIN : (wave > 1 ? (uint32_t)(wave - 1) * (uint32_t)wave : 0u);
        if (won) {
            inst->fc_clears++;
            world_boss_loot_drop_at(w, agent, TZ_OBJ_FIRE_CAPE, 1, out_tile, 1);
        }
        world_boss_loot_drop_at(w, agent, TZ_OBJ_TOKKUL, tokkul, out_tile, 1);
    } else {
        uint32_t tokkul = won ? TZ_INF_TOKKUL_WIN : (wave > 1 ? (uint32_t)(wave - 1) * TZ_INF_TOKKUL_PARTIAL_MAX / 68u : 0u);
        if (won) {
            inst->inf_clears++;
            world_boss_loot_drop_at(w, agent, TZ_OBJ_INFERNAL_CAPE, 1, out_tile, 1);
        }
        world_boss_loot_drop_at(w, agent, TZ_OBJ_TOKKUL, tokkul, out_tile, 1);
    }
}

/* ---- wave spawning ---- */

static inline int tz_fc_wave_mobs(uint8_t wave, uint8_t out_mobs[8]) {
    if (wave == 63) {
        out_mobs[0] = TZ_MOB_FC_JAD;
        return 1;
    }
    static const uint8_t VAL[5] = {31, 15, 7, 3, 1};
    static const uint8_t KIND[5] = {TZ_MOB_FC_ZEK, TZ_MOB_FC_MEJKOT, TZ_MOB_FC_XIL, TZ_MOB_FC_KEK, TZ_MOB_FC_KIH};
    int rem = (int)wave, n = 0;
    for (int i = 0; i < 5 && rem > 0; i++) {
        while (rem >= VAL[i] && n < 8) {
            out_mobs[n++] = KIND[i];
            rem -= VAL[i];
        }
    }
    return n;
}

static inline void tz_spawn_inf_zuk_jad(World* w, uint32_t agent, uint8_t shield_slot) {
    uint8_t js = tz_spawn_npc(w, agent, TZ_MOB_INF_JAD,
                              TZ_INF_ORIGIN_X + INF_CORE_ZUK_JAD_X,
                              TZ_INF_ORIGIN_Y + INF_CORE_ZUK_JAD_Y);
    WorldTzhaarNpc* jn = &w->tzhaar->inst[agent].npcs[js];
    jn->aggro_slot = shield_slot;
    jn->stun_timer = INF_CORE_ZUK_JAD_STUN;
}

static inline void tz_spawn_inf_zuk_healers(World* w, uint32_t agent, uint8_t zuk_slot) {
    for (int h = 0; h < INF_CORE_ZUK_HEALER_COUNT; h++) {
        uint8_t hs = tz_spawn_npc(w, agent, TZ_MOB_INF_HEALER_ZUK,
                                  TZ_INF_ORIGIN_X + INF_CORE_ZUK_HEALER_COORDS[h][0],
                                  TZ_INF_ORIGIN_Y + INF_CORE_ZUK_HEALER_COORDS[h][1]);
        WorldTzhaarNpc* hn = &w->tzhaar->inst[agent].npcs[hs];
        hn->aggro_slot = zuk_slot;
        hn->owner_slot = zuk_slot;
    }
}

static inline void world_tzhaar_start_wave(World* w, uint32_t agent, uint8_t wave) {
    WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    tz_clear_npcs(w, agent);
    inst->wave = wave;
    inst->wave_pending = 0;
    if (inst->mode == TZ_MODE_FIGHT_CAVE) {
        uint8_t mobs[8];
        int n = tz_fc_wave_mobs(wave, mobs);
        for (int i = 0; i < n; i++) {
            uint8_t rot_idx = (uint8_t)((inst->rotation + wave - 1 + i) % 15);
            uint8_t area = TZ_FC_ROTATION[rot_idx];
            tz_spawn_npc(w, agent, mobs[i], TZ_FC_SPAWN_XY[area][0], TZ_FC_SPAWN_XY[area][1]);
        }
        return;
    }

    /* Inferno waves 1..69 (1-based wave -> INF_CORE_WAVES[wave - 1]) */
    if (wave >= 67) {
        for (int p = 0; p < INF_CORE_NUM_PILLARS; p++) inst->pillars[p].active = 0, inst->pillars[p].hp = 0;
    }
    if (wave == 67) {
        world_agent_place(w, agent, TZ_INF_W67_X, TZ_INF_W67_Y, 0);
        uint8_t js = tz_spawn_npc(w, agent, TZ_MOB_INF_JAD,
                                  TZ_INF_ORIGIN_X + INF_CORE_W67_JAD_X,
                                  TZ_INF_ORIGIN_Y + INF_CORE_W67_JAD_Y);
        uint8_t spd = (uint8_t)inf_core_jad_attack_speed(wave - 1);
        inst->npcs[js].speed = spd;
        inst->npcs[js].stun_timer = 1;
        inst->npcs[js].attack_timer = spd;
        return;
    }
    if (wave == 68) {
        world_agent_place(w, agent, TZ_INF_W68_X, TZ_INF_W68_Y, 0);
        uint8_t stuns[3] = {1, 4, 7};
        for (int i = 2; i > 0; i--) {
            uint32_t j = tz_rand(w, agent, inst, (uint32_t)(i + 1));
            uint8_t tmp = stuns[i];
            stuns[i] = stuns[j];
            stuns[j] = tmp;
        }
        uint8_t spd = (uint8_t)inf_core_jad_attack_speed(wave - 1);
        for (int i = 0; i < 3; i++) {
            uint8_t js = tz_spawn_npc(w, agent, TZ_MOB_INF_JAD,
                                      TZ_INF_ORIGIN_X + INF_CORE_W68_JAD_COORDS[i][0],
                                      TZ_INF_ORIGIN_Y + INF_CORE_W68_JAD_COORDS[i][1]);
            inst->npcs[js].speed = spd;
            inst->npcs[js].stun_timer = stuns[i];
            inst->npcs[js].attack_timer = (uint8_t)(spd + stuns[i]);
        }
        return;
    }
    if (wave == INF_CORE_NUM_WAVES) {
        world_agent_place(w, agent, TZ_INF_ZUK_PLAYER_X, TZ_INF_ZUK_PLAYER_Y, 0);
        uint8_t zs = tz_spawn_npc(w, agent, TZ_MOB_INF_ZUK, TZ_INF_ZUK_X, TZ_INF_ZUK_Y);
        inst->npcs[zs].stun_timer = 8;
        inst->npcs[zs].attack_timer = 14;
        uint8_t ss = tz_spawn_npc(w, agent, TZ_MOB_INF_SHIELD, TZ_INF_SHIELD_X, TZ_INF_SHIELD_Y);
        inst->shield_slot = ss;
        inst->shield_dir = tz_rand(w, agent, inst, 2) == 0 ? 1 : -1;
        inst->shield_freeze = 1;
        inst->set_timer = INF_CORE_ZUK_INITIAL_SET_TIMER;
        inst->set_interval = INF_CORE_ZUK_SET_INTERVAL;
        inst->enraged = inst->has_paused = inst->timer_paused = inst->jad_spawned = inst->healers_spawned = 0;
        return;
    }

    uint8_t live_p[INF_CORE_NUM_PILLARS];
    int live_n = 0;
    for (int p = 0; p < INF_CORE_NUM_PILLARS; p++)
        if (inst->pillars[p].active) live_p[live_n++] = (uint8_t)p;
    inst->nibbler_target_pillar = live_n > 0 ? live_p[tz_rand(w, agent, inst, (uint32_t)live_n)] : TZ_NO_SLOT;

    uint8_t order[INF_CORE_NUM_SPAWN_TILES];
    for (int i = 0; i < INF_CORE_NUM_SPAWN_TILES; i++) order[i] = (uint8_t)i;
    for (int i = INF_CORE_NUM_SPAWN_TILES - 1; i > 0; i--) {
        uint32_t j = tz_rand(w, agent, inst, (uint32_t)(i + 1));
        uint8_t tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    const InfCoreWaveDef* wd = &INF_CORE_WAVES[wave - 1];
    int sp_i = 0;
    for (int i = 0; i < wd->count; i++) {
        uint8_t kind = tz_inf_kind_from_core(wd->types[i]);
        int sx, sy;
        if (kind == TZ_MOB_INF_NIBBLER) {
            sx = TZ_INF_ORIGIN_X + INF_CORE_NIBBLER_SPAWN_X + (int)tz_rand(w, agent, inst, 3) - 1;
            sy = TZ_INF_ORIGIN_Y + INF_CORE_NIBBLER_SPAWN_Y + (int)tz_rand(w, agent, inst, 3) - 1;
        } else {
            uint8_t pi = order[sp_i++ % INF_CORE_NUM_SPAWN_TILES];
            sx = TZ_INF_ORIGIN_X + INF_CORE_SPAWN_TILES[pi][0];
            sy = TZ_INF_ORIGIN_Y + INF_CORE_SPAWN_TILES[pi][1];
        }
        tz_spawn_npc(w, agent, kind, sx, sy);
    }
}

static inline void world_tzhaar_enter_fight_cave(World* w, uint32_t agent) {
    WorldTzhaar* tz = tz_ensure(w);
    WorldTzhaarInst* inst = &tz->inst[agent];
    if (inst->mode != TZ_MODE_NONE) return;
    inst->mode = TZ_MODE_FIGHT_CAVE;
    inst->rotation = (uint8_t)tz_rand(w, agent, inst, 15);
    tz->active_n++;
    world_agent_place(w, agent, TZ_FC_IN_X, TZ_FC_IN_Y, 0);
    world_tzhaar_start_wave(w, agent, 1);
}

static inline int world_tzhaar_enter_inferno(World* w, uint32_t agent) {
    WorldTzhaar* tz = tz_ensure(w);
    WorldTzhaarInst* inst = &tz->inst[agent];
    if (!inst->inferno_unlocked) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return 0;
    }
    if (inst->mode != TZ_MODE_NONE) return 0;
    inst->mode = TZ_MODE_INFERNO;
    for (int p = 0; p < INF_CORE_NUM_PILLARS; p++) {
        inst->pillars[p] = (WorldTzhaarPillar){
            .x = (int16_t)(TZ_INF_ORIGIN_X + INF_CORE_PILLAR_COORDS[p][0]),
            .y = (int16_t)(TZ_INF_ORIGIN_Y + INF_CORE_PILLAR_COORDS[p][1]),
            .hp = INF_CORE_PILLAR_HP, .active = 1, .pad = 0,
        };
    }
    tz->active_n++;
    world_agent_place(w, agent, TZ_INF_START_X, TZ_INF_START_Y, 0);
    world_tzhaar_start_wave(w, agent, 1);
    return 1;
}

/* ---- combat hooks called from world_combat.h ---- */

static inline const OsrsNpcCombat* world_tzhaar_npc_combat(const World* w, uint32_t i) {
    const WorldTzhaarNpc* tn = tz_npc_of(w, i, NULL, NULL);
    return &tn->combat;
}

static inline int world_tzhaar_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    uint32_t owner = WORLD_NO_AGENT;
    const WorldTzhaarNpc* tn = tz_npc_of(w, i, &owner, NULL);
    return tn && tn->active && tn->attackable && owner == agent;
}

static inline uint8_t world_tzhaar_npc_attack_op(const World* w, uint32_t i) {
    const WorldTzhaarNpc* tn = tz_npc_of(w, i, NULL, NULL);
    return tn && tn->active && tn->attackable ? 2u : 0u;
}

static inline int world_tzhaar_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage) {
    uint32_t owner = WORLD_NO_AGENT;
    WorldTzhaarNpc* tn = tz_npc_of(w, i, &owner, NULL);
    if (!tn || !tn->active || owner != agent) return 0;
    /* Tagging healers or Zuk shield-attacking adds switches their aggro to the player */
    if (tn->aggro_slot != TZ_NO_SLOT) tn->aggro_slot = TZ_NO_SLOT, tn->heal_timer = 0;
    /* Fight Cave Tz-Kek (level 45) recoils 1 typeless damage on melee hit */
    if (tn->kind == TZ_MOB_FC_KEK && style == ATTACK_STYLE_MELEE && damage > 0)
        world_boss_damage_agent(w, agent, 1, i, 1);
    return damage;
}

static inline void tz_spawn_jad_healers(World* w, uint32_t agent, uint8_t jad_slot) {
    WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    WorldTzhaarNpc* jn = &inst->npcs[jad_slot];
    const WorldNpc* n = &w->npcs[jn->world_idx];
    uint8_t hkind = inst->mode == TZ_MODE_FIGHT_CAVE ? TZ_MOB_FC_HURKOT : TZ_MOB_INF_HEALER_JAD;
    int count = inst->mode == TZ_MODE_FIGHT_CAVE ? 4 : inf_core_jad_healer_count(inst->wave - 1);
    static const int8_t OFF[5][2] = {{-2, 0}, {6, 0}, {0, -2}, {0, 6}, {6, 6}};
    for (int h = 0; h < count; h++) {
        int hx = n->x + OFF[h][0], hy = n->y + OFF[h][1];
        if (!tz_tile_walkable(w, inst, hx, hy, 1)) {
            hx = n->x;
            hy = n->y;
            for (int r = 1; r <= 6; r++) {
                int cand[4][2] = {{n->x - r, n->y}, {n->x + n->size + r - 1, n->y}, {n->x, n->y - r}, {n->x, n->y + n->size + r - 1}};
                int ok = 0;
                for (int c = 0; c < 4; c++) {
                    if (tz_tile_walkable(w, inst, cand[c][0], cand[c][1], 1)) {
                        hx = cand[c][0], hy = cand[c][1], ok = 1;
                        break;
                    }
                }
                if (ok) break;
            }
        }
        uint8_t hs = tz_spawn_npc(w, agent, hkind, hx, hy);
        inst->npcs[hs].aggro_slot = jad_slot;
        inst->npcs[hs].owner_slot = jad_slot;
    }
}

static inline void tz_on_npc_death(World* w, uint32_t agent, uint8_t slot) {
    WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    WorldTzhaarNpc* tn = &inst->npcs[slot];
    uint8_t kind = tn->kind;
    uint8_t res = tn->resurrected;
    uint16_t max_hp = tn->max_hp;
    int dx = w->npcs[tn->world_idx].x, dy = w->npcs[tn->world_idx].y;
    tz_despawn_slot(w, agent, slot);

    /* Fight Cave Tz-Kek splits into 2x level 22 Tz-Kek */
    if (kind == TZ_MOB_FC_KEK) {
        int sx0 = dx, sy0 = dy, sx1 = dx + 1, sy1 = dy;
        if (!tz_tile_walkable(w, inst, sx1, sy1, 1)) sx1 = dx, sy1 = dy;
        tz_spawn_npc(w, agent, TZ_MOB_FC_KEK_SPLIT, sx0, sy0);
        tz_spawn_npc(w, agent, TZ_MOB_FC_KEK_SPLIT, sx1, sy1);
    }

    /* Inferno Jal-Ak blob splits into 3 bloblets */
    if (kind == TZ_MOB_INF_BLOB) {
        static const uint8_t SP[3] = {TZ_MOB_INF_BLOB_RANGE, TZ_MOB_INF_BLOB_MELEE, TZ_MOB_INF_BLOB_MAGE};
        static const int8_t OFF[3][2] = {{1, 1}, {0, 0}, {2, 2}};
        for (int b = 0; b < 3; b++) {
            int bx = dx + OFF[b][0], by = dy + OFF[b][1];
            if (!tz_tile_walkable(w, inst, bx, by, 1)) bx = dx, by = dy;
            uint8_t bs = tz_spawn_npc(w, agent, SP[b], bx, by);
            inst->npcs[bs].attack_timer = INF_CORE_BLOB_SPLIT_ATTACK_TIMER;
        }
    }

    /* Inferno dead mob pool for Jal-Zek revival (Bat, Blob, Meleer, Ranger only, not already revived) */
    if (inst->mode == TZ_MODE_INFERNO && inst->wave < INF_CORE_NUM_WAVES && !res && inst->dead_mob_n < TZ_MAX_DEAD_MOBS &&
        (kind == TZ_MOB_INF_BAT || kind == TZ_MOB_INF_BLOB || kind == TZ_MOB_INF_MELEER || kind == TZ_MOB_INF_RANGER)) {
        inst->dead_mobs[inst->dead_mob_n++] = (WorldTzhaarDead){kind, (uint16_t)(max_hp / INF_CORE_MAGER_REVIVE_HP_DIVISOR), max_hp};
    }

    /* Boss kills complete the encounter immediately */
    if (kind == TZ_MOB_FC_JAD) {
        tz_finish_instance(w, agent, 1);
        return;
    }
    if (kind == TZ_MOB_INF_ZUK) {
        tz_finish_instance(w, agent, 1);
        return;
    }

    /* Check wave clear (ignore non-required healers / shield if boss already dead) */
    int alive = 0;
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++) {
        if (!inst->npcs[s].active) continue;
        if (inst->npcs[s].kind == TZ_MOB_INF_SHIELD) continue;
        if (inst->mode == TZ_MODE_FIGHT_CAVE && inst->npcs[s].kind == TZ_MOB_FC_HURKOT) continue;
        alive++;
    }
    if (!alive) {
        uint8_t max_w = inst->mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_WAVES : TZ_INF_WAVES;
        if (inst->wave < max_w) {
            inst->wave_pending = 1;
            inst->wave_spawn_tick = w->tick + (inst->mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_WAVE_DELAY : TZ_INF_WAVE_DELAY);
        }
    }
}

static inline void world_tzhaar_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit) {
    uint32_t owner = WORLD_NO_AGENT;
    uint8_t slot = TZ_NO_SLOT;
    WorldTzhaarNpc* tn = tz_npc_of(w, i, &owner, &slot);
    if (!tn || !tn->active || owner != agent) return;
    WorldNpcCombat* c = &w->combat.npc[i];
    int dmg = hit->damage;
    int before = c->hp;
    c->hp = dmg >= before ? 0 : (uint16_t)(before - dmg);
    if (dmg > 0) world_npc_damaged_set(w, i);
    world_combat_event(w, WORLD_EVENT_HIT, agent, WORLD_ENTITY_NPC | i, dmg, WORLD_SWING_WEAPON, 0, 0);

    if (hit->ancient) {
        world_blood_heal(&w->agents[agent], hit);
        if (hit->freeze) tn->frozen_until = w->tick + hit->freeze;
    } else if (hit->freeze) {
        tn->frozen_until = w->tick + hit->freeze;
    }

    if (tn->aggro_slot != TZ_NO_SLOT) tn->aggro_slot = TZ_NO_SLOT;

    if (c->hp == 0) {
        tz_on_npc_death(w, agent, slot);
        return;
    }

    /* Jad healer threshold at <= 50% HP on a damaging hit */
    if (dmg > 0 && (tn->kind == TZ_MOB_FC_JAD || tn->kind == TZ_MOB_INF_JAD) && !tn->healer_spawned && tn->healed_full &&
        c->hp <= tn->max_hp / 2) {
        tn->healer_spawned = 1;
        tn->healed_full = 0;
        tz_spawn_jad_healers(w, agent, slot);
    }
}

static inline void world_tzhaar_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage) {
    uint32_t owner = WORLD_NO_AGENT;
    WorldTzhaarNpc* tn = tz_npc_of(w, source, &owner, NULL);
    if (!tn || !tn->active || owner != agent) return;
    WorldAgent* a = &w->agents[agent];
    if (tn->kind == TZ_MOB_FC_KIH) {
        int drain = 1 + (damage > 0 ? damage : 0);
        int cur = a->p.current[OSRS_SKILL_PRAYER];
        a->p.current[OSRS_SKILL_PRAYER] = (int16_t)(cur > drain ? cur - drain : 0);
        if (a->p.current[OSRS_SKILL_PRAYER] == 0) {
            world_prayers_set(a, 0);
            a->c.prayers_on = 0;
        }
    } else if (tn->kind == TZ_MOB_INF_BAT && damage > 0) {
        WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
        if (tz_rand(w, agent, inst, INF_CORE_BAT_STAT_DRAIN_CHANCE_DENOM) == 0) {
            static const OsrsSkill DR[5] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};
            for (int k = 0; k < 5; k++)
                if (a->p.current[DR[k]] > 0) a->p.current[DR[k]]--;
        }
    }
}

/* ---- AI movement, special mechanics & attack tick ---- */

static inline void tz_step_toward(World* w, WorldTzhaarInst* inst, uint8_t slot, int tx, int ty, int tsz) {
    WorldTzhaarNpc* tn = &inst->npcs[slot];
    WorldNpc* n = &w->npcs[tn->world_idx];
    if (!tn->can_move || w->tick < tn->frozen_until) return;
    if (tn->range == 1 && tsz == 1 && inf_core_cardinal_adjacent(tx, ty, n->x, n->y, n->size)) return;
    int cx = tx + tsz / 2, cy = ty + tsz / 2;
    int nx0 = n->x + n->size / 2, ny0 = n->y + n->size / 2;
    int dx = (cx > nx0) - (cx < nx0);
    int dy = (cy > ny0) - (cy < ny0);
    if (!dx && !dy) return;
    int cand[3][2] = {{dx, dy}, {dx, 0}, {0, dy}};
    for (int k = 0; k < 3; k++) {
        int sx = cand[k][0], sy = cand[k][1];
        if (!sx && !sy) continue;
        int nx = (int)n->x + sx, ny = (int)n->y + sy;
        if (los_aabb_overlap(nx, ny, n->size, tx, ty, tsz)) continue;
        if (!tz_tile_walkable(w, inst, nx, ny, n->size)) continue;
        if (!world_npc_step_clear(w, n, OSRS_WORLD_MOVE_NORMAL, sx, sy)) continue;
        if (tn->kind != TZ_MOB_INF_NIBBLER && tz_npc_collides_peer(w, inst, slot, nx, ny, n->size)) continue;
        world_boss_move_npc(w, tn->world_idx, nx, ny, 1);
        return;
    }
}

static inline int tz_inf_behind_shield(const World* w, const WorldTzhaarInst* inst, const WorldAgent* a) {
    if (inst->shield_slot == TZ_NO_SLOT || !inst->npcs[inst->shield_slot].active) return 0;
    const WorldNpc* sh = &w->npcs[inst->npcs[inst->shield_slot].world_idx];
    return inf_core_player_behind_shield(a->p.x, a->p.y, sh->x, sh->size, TZ_INF_SAFE_MIN_Y);
}

static inline uint32_t tz_npc_proj_delay(uint8_t kind, AttackStyle style, int dist) {
    if (style == ATTACK_STYLE_MELEE) return 1u;
    EncounterProjectileDelayOptions opts = {0};
    if (kind == TZ_MOB_INF_RANGER && style == ATTACK_STYLE_RANGED) {
        opts.reduce_delay = INF_CORE_RANGER_REDUCE_DELAY;
    } else if (kind == TZ_MOB_INF_JAD) {
        opts.reduce_delay = INF_CORE_JAD_REDUCE_DELAY;
    } else if (kind == TZ_MOB_INF_ZUK) {
        opts.set_delay = INF_CORE_ZUK_HIT_DELAY;
    }
    int d = encounter_projectile_timing(dist, 0, encounter_projectile_delay_kind_for_style(style), opts).damage_delay_ticks;
    if (kind == TZ_MOB_INF_JAD) d += INF_CORE_JAD_REDUCE_DELAY;
    return (uint32_t)d;
}

static inline void tz_queue_npc_hit(WorldTzhaarInst* inst, uint8_t target_slot, uint16_t dmg, uint32_t land_tick) {
    for (int i = 0; i < TZ_MAX_NPC_HITS; i++) {
        if (inst->npc_hits[i].active) continue;
        inst->npc_hits[i] = (WorldTzhaarNpcHit){1, target_slot, dmg, land_tick};
        return;
    }
}

static inline void tz_queue_jad_hit(WorldTzhaarInst* inst, uint8_t slot, uint32_t world_idx, uint8_t style,
                                    uint16_t max_hit, uint32_t check_tick, uint32_t land_tick) {
    for (int i = 0; i < TZ_MAX_JAD_HITS; i++) {
        if (inst->jad_hits[i].active) continue;
        inst->jad_hits[i] = (WorldTzhaarJadHit){1, style, slot, max_hit, world_idx, check_tick, land_tick};
        return;
    }
}

static inline void tz_queue_spark(WorldTzhaarInst* inst, int x, int y, uint8_t dmg, uint32_t land_tick, uint32_t src_world_idx) {
    for (int i = 0; i < TZ_MAX_SPARKS; i++) {
        if (inst->sparks[i].active) continue;
        inst->sparks[i] = (WorldTzhaarSpark){1, dmg, (int16_t)x, (int16_t)y, land_tick, src_world_idx};
        return;
    }
}

static inline int tz_mager_revive(World* w, uint32_t agent, WorldTzhaarInst* inst, uint8_t slot) {
    WorldTzhaarNpc* tn = &inst->npcs[slot];
    if (inst->wave >= INF_CORE_NUM_WAVES || tn->revive_cd > 0 || inst->dead_mob_n == 0) return 0;
    if (tz_rand(w, agent, inst, INF_CORE_MAGER_REVIVE_CHANCE_DENOM) != 0) return 0;
    uint32_t di = tz_rand(w, agent, inst, inst->dead_mob_n);
    WorldTzhaarDead dm = inst->dead_mobs[di];
    TzMobSpec sp = tz_mob_spec(dm.kind);
    int rx = TZ_INF_ORIGIN_X + 26, ry = TZ_INF_ORIGIN_Y + 26, found = 0;
    for (int x = TZ_INF_ORIGIN_X + 26; x < TZ_INF_ORIGIN_X + 33 && !found; x++) {
        for (int y = TZ_INF_ORIGIN_Y + 24; y < TZ_INF_ORIGIN_Y + 37 && !found; y++) {
            if (!tz_tile_walkable(w, inst, x, y, sp.size)) continue;
            if (tz_npc_collides_peer(w, inst, TZ_NO_SLOT, x, y, sp.size)) continue;
            rx = x, ry = y, found = 1;
        }
    }
    if (!found) return 0;
    uint8_t ns = tz_spawn_npc(w, agent, dm.kind, rx, ry);
    inst->npcs[ns].resurrected = 1;
    inst->npcs[ns].max_hp = dm.max_hp;
    w->combat.npc[inst->npcs[ns].world_idx].hp = dm.hp;
    inst->dead_mobs[di] = inst->dead_mobs[--inst->dead_mob_n];
    tn->revive_cd = INF_CORE_MAGER_REVIVE_COOLDOWN;
    return 1;
}

static inline void tz_tick_zuk(World* w, uint32_t agent, WorldTzhaarInst* inst) {
    if (inst->mode != TZ_MODE_INFERNO || inst->wave != INF_CORE_NUM_WAVES) return;
    uint8_t zuk_slot = TZ_NO_SLOT;
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++)
        if (inst->npcs[s].active && inst->npcs[s].kind == TZ_MOB_INF_ZUK) { zuk_slot = s; break; }
    if (zuk_slot == TZ_NO_SLOT) return;
    uint16_t zuk_hp = w->combat.npc[inst->npcs[zuk_slot].world_idx].hp;

    /* Ancestral Glyph shield movement via canonical inferno_core bounds & 4t corner pause */
    if (inst->shield_slot != TZ_NO_SLOT && inst->npcs[inst->shield_slot].active) {
        WorldNpc* sh = &w->npcs[inst->npcs[inst->shield_slot].world_idx];
        int sx = (int)sh->x;
        int sdir = (int)inst->shield_dir;
        int spause = (int)inst->shield_freeze;
        if (inf_core_zuk_shield_step(&sx, &sdir, &spause, TZ_INF_SHIELD_MIN_X, TZ_INF_SHIELD_MAX_X))
            world_boss_move_npc(w, inst->npcs[inst->shield_slot].world_idx, sx, (int)sh->y, 1);
        inst->shield_dir = (int8_t)sdir;
        inst->shield_freeze = (uint8_t)spause;
    }

    if (!inst->has_paused && zuk_hp < INF_CORE_ZUK_PAUSE_HP) {
        inst->has_paused = 1;
        inst->timer_paused = 1;
    }
    if (!inst->jad_spawned && inst->timer_paused && zuk_hp < INF_CORE_ZUK_JAD_HP && inst->shield_slot != TZ_NO_SLOT) {
        inst->jad_spawned = 1;
        inst->timer_paused = 0;
        inst->set_timer = (uint16_t)(inst->set_timer + INF_CORE_ZUK_JAD_TIMER_BONUS);
        tz_spawn_inf_zuk_jad(w, agent, inst->shield_slot);
    }
    if (!inst->timer_paused) {
        if (inst->set_timer > 0) inst->set_timer--;
        if (inst->set_timer == 0) {
            uint8_t ms = tz_spawn_npc(w, agent, TZ_MOB_INF_MAGER,
                                      TZ_INF_ORIGIN_X + INF_CORE_ZUK_SET_MAGER_X,
                                      TZ_INF_ORIGIN_Y + INF_CORE_ZUK_SET_MAGER_Y);
            inst->npcs[ms].aggro_slot = inst->shield_slot;
            inst->npcs[ms].stun_timer = INF_CORE_ZUK_SET_MAGER_STUN;
            uint8_t rs = tz_spawn_npc(w, agent, TZ_MOB_INF_RANGER,
                                      TZ_INF_ORIGIN_X + INF_CORE_ZUK_SET_RANGER_X,
                                      TZ_INF_ORIGIN_Y + INF_CORE_ZUK_SET_RANGER_Y);
            inst->npcs[rs].aggro_slot = inst->shield_slot;
            inst->npcs[rs].stun_timer = INF_CORE_ZUK_SET_RANGER_STUN;
            inst->set_timer = inst->set_interval;
        }
    }
    if (!inst->healers_spawned && zuk_hp < INF_CORE_ZUK_HEALERS_HP) {
        inst->healers_spawned = 1;
        inst->enraged = 1;
        inst->npcs[zuk_slot].speed = INF_CORE_ZUK_ENRAGED_ATTACK_SPEED;
        tz_spawn_inf_zuk_healers(w, agent, zuk_slot);
    }
}

static inline void tz_tick_agent(World* w, uint32_t agent) {
    WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    if (inst->mode == TZ_MODE_NONE) return;
    WorldAgent* a = &w->agents[agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) return;
    if (!tz_in_arena(a, inst->mode)) {
        tz_finish_instance(w, agent, 0);
        return;
    }

    if (inst->wave_pending && w->tick >= inst->wave_spawn_tick) {
        world_tzhaar_start_wave(w, agent, (uint8_t)(inst->wave + 1u));
        return;
    }

    /* Resolve NPC-to-NPC hits (sets/Jad hitting Ancestral Glyph) */
    for (int i = 0; i < TZ_MAX_NPC_HITS; i++) {
        WorldTzhaarNpcHit* nh = &inst->npc_hits[i];
        if (!nh->active || w->tick < nh->land_tick) continue;
        nh->active = 0;
        if (nh->target_slot < TZ_MAX_NPCS && inst->npcs[nh->target_slot].active) {
            uint32_t ti = inst->npcs[nh->target_slot].world_idx;
            uint16_t hp = w->combat.npc[ti].hp;
            w->combat.npc[ti].hp = nh->damage >= hp ? 0 : (uint16_t)(hp - nh->damage);
            if (w->combat.npc[ti].hp == 0 && inst->npcs[nh->target_slot].kind == TZ_MOB_INF_SHIELD)
                tz_despawn_slot(w, agent, nh->target_slot);
        }
    }

    /* Resolve delayed Jad prayer-check hits (Fight Cave +3t, Inferno +4t) */
    for (int i = 0; i < TZ_MAX_JAD_HITS; i++) {
        WorldTzhaarJadHit* jh = &inst->jad_hits[i];
        if (!jh->active || w->tick < jh->check_tick) continue;
        jh->active = 0;
        if (jh->src_slot >= TZ_MAX_NPCS || !inst->npcs[jh->src_slot].active) continue;
        WorldTzhaarNpc* jn = &inst->npcs[jh->src_slot];
        int att_lvl = jh->style == ATTACK_STYLE_MAGIC ? jn->combat.magic_level : jn->combat.ranged_level;
        int att_bon = jh->style == ATTACK_STYLE_MAGIC ? jn->combat.att_bonus_magic : jn->combat.att_bonus_ranged;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | jh->src_world_idx, TZ_RNG_BASE + 0x40u + (uint32_t)i);
        int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bon, (AttackStyle)jh->style, 0, (int)jh->max_hit, 0, &st);
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        uint32_t land = jh->land_tick > w->tick ? jh->land_tick : w->tick;
        world_npc_hit_in_cue(a, jh->src_world_idx, land, dmg, jh->style, 0, land > w->tick ? world_style_cue(jh->style) : WORLD_CUE_NONE);
    }

    /* Resolve Zuk healer sparks (3x3 AoE typeless 5..10) */
    for (int i = 0; i < TZ_MAX_SPARKS; i++) {
        WorldTzhaarSpark* sp = &inst->sparks[i];
        if (!sp->active || w->tick < sp->land_tick) continue;
        sp->active = 0;
        if (world_cheb(a->p.x, a->p.y, sp->x, sp->y) <= 1)
            world_boss_damage_agent(w, agent, sp->damage, sp->src_world_idx, 1);
    }

    tz_tick_zuk(w, agent, inst);

    /* Per-NPC AI tick */
    for (uint8_t s = 0; s < TZ_MAX_NPCS; s++) {
        WorldTzhaarNpc* tn = &inst->npcs[s];
        if (!tn->active) continue;
        WorldNpc* n = &w->npcs[tn->world_idx];

        /* Pending healer heal delivery */
        if (tn->heal_timer > 0) {
            tn->heal_timer--;
            if (tn->heal_timer == 0 && tn->owner_slot < TZ_MAX_NPCS && inst->npcs[tn->owner_slot].active) {
                WorldTzhaarNpc* own = &inst->npcs[tn->owner_slot];
                WorldNpcCombat* oc = &w->combat.npc[own->world_idx];
                int cap = tn->kind == TZ_MOB_INF_HEALER_ZUK ? INF_CORE_ZUK_HEALER_HEAL_CAP
                        : (tn->kind == TZ_MOB_INF_HEALER_JAD ? INF_CORE_JAD_HEALER_HEAL_CAP : 10);
                int heal = 1 + (int)tz_rand(w, agent, inst, (uint32_t)cap);
                world_boss_heal_npc(w, own->world_idx, heal, own->max_hp);
                /* Fight Cave Jad respawns healers if healed to full; Inferno JalTok-Jad NEVER does */
                if (oc->hp >= own->max_hp && inst->mode == TZ_MODE_FIGHT_CAVE) {
                    own->healed_full = 1;
                    own->healer_spawned = 0;
                }
            }
        }

        if (tn->kind == TZ_MOB_INF_SHIELD) continue;
        if (tn->revive_cd > 0) tn->revive_cd--;
        if (tn->attack_timer > 0) tn->attack_timer--;
        if (tn->stun_timer > 0) { tn->stun_timer--; continue; }

        /* Inferno Jal-ImKot meleer dig check */
        if (tn->kind == TZ_MOB_INF_MELEER) {
            if (tn->dig_freeze > 0) {
                tn->dig_freeze--;
                if (tn->dig_freeze == 0) {
                    int cand[5][2] = {
                        {a->p.x - tn->size + 1, a->p.y - tn->size + 1},
                        {a->p.x, a->p.y},
                        {a->p.x - tn->size + 1, a->p.y},
                        {a->p.x, a->p.y - tn->size + 1},
                        {a->p.x - 1, a->p.y - 1},
                    };
                    for (int c = 0; c < 5; c++) {
                        if (tz_tile_walkable(w, inst, cand[c][0], cand[c][1], tn->size)) {
                            world_boss_move_npc(w, tn->world_idx, cand[c][0], cand[c][1], 1);
                            break;
                        }
                    }
                    tn->stun_timer = INF_CORE_MELEER_DIG_STUN_TICKS;
                    tn->dig_delay = INF_CORE_MELEER_DIG_ATTACK_DELAY;
                    tn->no_los_ticks = 0;
                }
                continue;
            }
            if (tn->dig_delay > 0) { tn->dig_delay--; continue; }
            if (!inf_core_cardinal_adjacent(a->p.x, a->p.y, n->x, n->y, n->size)) {
                tn->no_los_ticks++;
                if (tn->no_los_ticks >= INF_CORE_MELEER_DIG_MAX_TICKS ||
                    (tn->no_los_ticks >= INF_CORE_MELEER_DIG_MIN_TICKS &&
                     tz_rand(w, agent, inst, INF_CORE_MELEER_DIG_CHANCE_DENOM) == 0)) {
                    tn->dig_freeze = INF_CORE_MELEER_DIG_FREEZE_TICKS;
                    continue;
                }
            } else {
                tn->no_los_ticks = 0;
            }
        }

        /* Inferno Nibbler AI: target active pillar */
        if (tn->kind == TZ_MOB_INF_NIBBLER) {
            int p_idx = -1;
            if (inst->nibbler_target_pillar < INF_CORE_NUM_PILLARS && inst->pillars[inst->nibbler_target_pillar].active)
                p_idx = inst->nibbler_target_pillar;
            else {
                for (int p = 0; p < INF_CORE_NUM_PILLARS; p++)
                    if (inst->pillars[p].active) { p_idx = p; break; }
            }
            if (p_idx >= 0) {
                WorldTzhaarPillar* pil = &inst->pillars[p_idx];
                if (inf_core_tile_adjacent_to_pillar(n->x, n->y, pil->x, pil->y)) {
                    if (tn->attack_timer == 0) {
                        int dmg = (int)tz_rand(w, agent, inst, INF_CORE_NIBBLER_DMG_ROLL);
                        pil->hp = (int16_t)(pil->hp - dmg);
                        if (pil->hp <= 0) {
                            pil->hp = 0;
                            pil->active = 0;
                            for (uint8_t m = 0; m < TZ_MAX_NPCS; m++) {
                                if (!inst->npcs[m].active || inst->npcs[m].kind == TZ_MOB_INF_SHIELD) continue;
                                const WorldNpc* mn = &w->npcs[inst->npcs[m].world_idx];
                                if (inf_core_tile_adjacent_to_pillar(mn->x, mn->y, pil->x, pil->y)) {
                                    uint16_t mhp = w->combat.npc[inst->npcs[m].world_idx].hp;
                                    w->combat.npc[inst->npcs[m].world_idx].hp =
                                        mhp > INF_CORE_PILLAR_COLLAPSE_NPC_DMG
                                            ? (uint16_t)(mhp - INF_CORE_PILLAR_COLLAPSE_NPC_DMG) : 0;
                                    if (w->combat.npc[inst->npcs[m].world_idx].hp == 0) tz_on_npc_death(w, agent, m);
                                }
                            }
                            if (inf_core_tile_adjacent_to_pillar(a->p.x, a->p.y, pil->x, pil->y))
                                world_boss_damage_agent(w, agent, INF_CORE_PILLAR_COLLAPSE_PLAYER_DMG, tn->world_idx, 1);
                        }
                        tn->attack_timer = tn->speed;
                    }
                } else {
                    tz_step_toward(w, inst, s, pil->x, pil->y, INF_CORE_PILLAR_SIZE);
                }
                continue;
            }
        }

        /* Zuk Healer (Jal-MejJak): heals Zuk while untagged, throws 3 sparks when tagged */
        if (tn->kind == TZ_MOB_INF_HEALER_ZUK) {
            if (tn->attack_timer > 0) continue;
            if (tn->aggro_slot < TZ_MAX_NPCS && inst->npcs[tn->aggro_slot].active) {
                tn->heal_timer = INF_CORE_HEALER_HEAL_DELAY;
            } else {
                int cx = a->p.x;
                if (cx < (int)n->x - 5) cx = (int)n->x - 5;
                if (cx > (int)n->x + 4) cx = (int)n->x + 4;
                tz_queue_spark(inst, cx, a->p.y,
                               (uint8_t)(INF_CORE_ZUK_HEALER_SPARK_MIN_DMG + tz_rand(w, agent, inst, INF_CORE_ZUK_HEALER_SPARK_RANGE)),
                               w->tick + INF_CORE_ZUK_HEALER_SPARK_DELAY, tn->world_idx);
                for (int k = 0; k < 2; k++) {
                    int sx = (int)n->x + (int)tz_rand(w, agent, inst, 11) - 5;
                    int sy = TZ_INF_ORIGIN_Y + 40 + (int)tz_rand(w, agent, inst, 4);
                    tz_queue_spark(inst, sx, sy,
                                   (uint8_t)(INF_CORE_ZUK_HEALER_SPARK_MIN_DMG + tz_rand(w, agent, inst, INF_CORE_ZUK_HEALER_SPARK_RANGE)),
                                   w->tick + INF_CORE_ZUK_HEALER_SPARK_DELAY, tn->world_idx);
                }
            }
            tn->attack_timer = tn->speed;
            continue;
        }

        /* Jad Healer (Yt-HurKot): walks to Jad and heals until tagged, then melees player */
        if ((tn->kind == TZ_MOB_FC_HURKOT || tn->kind == TZ_MOB_INF_HEALER_JAD) &&
            tn->aggro_slot < TZ_MAX_NPCS && inst->npcs[tn->aggro_slot].active) {
            const WorldNpc* jn = &w->npcs[inst->npcs[tn->aggro_slot].world_idx];
            if (encounter_rect_distance(n->x, n->y, n->size, jn->x, jn->y, jn->size) <= 4) {
                if (tn->attack_timer == 0) {
                    tn->heal_timer = INF_CORE_HEALER_HEAL_DELAY;
                    tn->attack_timer = tn->speed;
                }
            } else {
                tz_step_toward(w, inst, s, jn->x, jn->y, jn->size);
            }
            continue;
        }

        /* NPC attacking Ancestral Glyph shield until tagged */
        if (tn->aggro_slot < TZ_MAX_NPCS && inst->npcs[tn->aggro_slot].active) {
            const WorldNpc* sh = &w->npcs[inst->npcs[tn->aggro_slot].world_idx];
            if (tn->attack_timer == 0) {
                int dist = encounter_rect_distance(n->x, n->y, n->size, sh->x, sh->y, sh->size);
                int dmg = (int)tz_rand(w, agent, inst, (uint32_t)tn->max_hit + 1u);
                uint32_t delay = tz_npc_proj_delay(tn->kind, (AttackStyle)tn->style, dist);
                tz_queue_npc_hit(inst, tn->aggro_slot, (uint16_t)dmg, w->tick + delay);
                tn->attack_timer = tn->speed;
            }
            continue;
        }

        /* Movement toward player if out of range / LoS */
        int has_los = tz_los_clear(w, inst, n->x, n->y, n->size, a->p.x, a->p.y, 1, tn->range);
        if (!has_los && tn->can_move) {
            tz_step_toward(w, inst, s, a->p.x, a->p.y, 1);
            has_los = tz_los_clear(w, inst, n->x, n->y, n->size, a->p.x, a->p.y, 1, tn->range);
        }

        /* Jal-Ak scans on acquiring sight or when ready for the next attack cycle. */
        if (tn->kind == TZ_MOB_INF_BLOB && tn->blob_scanned == TZ_NO_SLOT && has_los &&
            (!tn->had_los || tn->attack_timer == 0)) {
            OverheadPrayer ov = osrs_prayer_overhead(a->c.prayers_on);
            tn->blob_scanned = (uint8_t)ov;
            if (ov == PRAYER_PROTECT_MAGIC) tn->style = ATTACK_STYLE_RANGED;
            else if (ov == PRAYER_PROTECT_RANGED) tn->style = ATTACK_STYLE_MAGIC;
            else tn->style = tz_rand(w, agent, inst, 2) == 0 ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
            tn->had_los = 1;
            tn->attack_timer = tn->speed;
            continue;
        }
        tn->had_los = (uint8_t)has_los;

        if (tn->attack_timer > 0) continue;

        /* Fight Cave Yt-MejKot self/nearby heal below 50% HP */
        if (tn->kind == TZ_MOB_FC_MEJKOT && w->combat.npc[tn->world_idx].hp < tn->max_hp / 2 &&
            inf_core_cardinal_adjacent(a->p.x, a->p.y, n->x, n->y, n->size) && !tn->revive_cd) {
            int heal = 1 + (int)tz_rand(w, agent, inst, 10);
            for (uint8_t m = 0; m < TZ_MAX_NPCS; m++) {
                if (!inst->npcs[m].active) continue;
                const WorldNpc* mn = &w->npcs[inst->npcs[m].world_idx];
                if (encounter_rect_distance(n->x, n->y, n->size, mn->x, mn->y, mn->size) > 2) continue;
                if (w->combat.npc[inst->npcs[m].world_idx].hp < inst->npcs[m].max_hp / 2)
                    world_boss_heal_npc(w, inst->npcs[m].world_idx, heal, inst->npcs[m].max_hp);
            }
            tn->revive_cd = 8;
            tn->attack_timer = tn->speed;
            continue;
        }

        /* TzKal-Zuk attack: 0 damage behind moving Ancestral Glyph, up to 148 typeless outside, fixed 4t hit delay */
        if (tn->kind == TZ_MOB_INF_ZUK) {
            if (!tz_inf_behind_shield(w, inst, a)) {
                int dmg = (int)tz_rand(w, agent, inst, (uint32_t)tn->max_hit + 1u);
                int hp = a->p.current[OSRS_SKILL_HITPOINTS];
                if (dmg > hp) dmg = hp;
                uint32_t zland = w->tick + INF_CORE_ZUK_HIT_DELAY;
                world_npc_hit_in_cue(a, tn->world_idx, zland, dmg, ATTACK_STYLE_NONE, 0, zland > w->tick ? WORLD_CUE_SPECIAL : WORLD_CUE_NONE);
                world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | tn->world_idx, agent, WORLD_SWING_NPC, 0, 0, zland, WORLD_CUE_SPECIAL);
            }
            tn->attack_timer = tn->speed;
            continue;
        }

        if (!has_los && !(tn->kind == TZ_MOB_INF_BLOB && tn->blob_scanned != TZ_NO_SLOT)) continue;

        if (tn->kind == TZ_MOB_INF_BLOB) tn->blob_scanned = TZ_NO_SLOT;

        /* Inferno Jal-Zek revive attempt */
        if (tn->kind == TZ_MOB_INF_MAGER && tz_mager_revive(w, agent, inst, s)) {
            tn->attack_timer = tn->speed;
            continue;
        }

        int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
        int melee_adj = inf_core_cardinal_adjacent(a->p.x, a->p.y, n->x, n->y, n->size);
        AttackStyle style = (AttackStyle)tn->style;
        if (tn->kind == TZ_MOB_FC_JAD || tn->kind == TZ_MOB_INF_JAD) {
            if (melee_adj && tz_rand(w, agent, inst, 3) == 0) style = ATTACK_STYLE_MELEE;
            else style = tz_rand(w, agent, inst, 2) == 0 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;
        } else if (tn->can_melee && melee_adj && tz_rand(w, agent, inst, 2) == 0) {
            style = ATTACK_STYLE_MELEE;
        }

        /* Inferno Bat drains 300 run energy per attack */
        if (tn->kind == TZ_MOB_INF_BAT) {
            a->p.run_energy = a->p.run_energy > INF_CORE_BAT_RUN_ENERGY_DRAIN
                                  ? a->p.run_energy - INF_CORE_BAT_RUN_ENERGY_DRAIN : 0;
        }

        /* Telegraphed Jad Ranged/Magic attack: Fight Cave +3t check, Inferno +4t check & reduce_delay = 3 */
        if ((tn->kind == TZ_MOB_FC_JAD || tn->kind == TZ_MOB_INF_JAD) && style != ATTACK_STYLE_MELEE) {
            tn->telegraph_style = (uint8_t)style;
            tn->telegraph_tick = w->tick;
            uint32_t check_tick, land_tick;
            if (tn->kind == TZ_MOB_INF_JAD) {
                uint32_t impact = tz_npc_proj_delay(TZ_MOB_INF_JAD, style, dist);
                check_tick = w->tick + INF_CORE_JAD_PRAYER_CHECK_DELAY;
                land_tick = w->tick + impact;
                if (land_tick < check_tick) land_tick = check_tick;
            } else {
                uint32_t proj = (uint32_t)encounter_projectile_base_hit_delay(dist, 0,
                    style == ATTACK_STYLE_MAGIC ? ENCOUNTER_PROJECTILE_DELAY_MAGIC : ENCOUNTER_PROJECTILE_DELAY_RANGED);
                check_tick = w->tick + TZ_JAD_TELEGRAPH_TICKS;
                land_tick = w->tick + TZ_JAD_TELEGRAPH_TICKS + proj;
            }
            tz_queue_jad_hit(inst, s, tn->world_idx, (uint8_t)style, tn->max_hit, check_tick, land_tick);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | tn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land_tick, world_style_cue((int)style));
            tn->attack_timer = tn->speed;
            continue;
        }

        /* Standard immediate/projectile NPC attack */
        int att_lvl = style == ATTACK_STYLE_MELEE ? tn->combat.att_level
                    : style == ATTACK_STYLE_MAGIC ? tn->combat.magic_level : tn->combat.ranged_level;
        int att_bon = style == ATTACK_STYLE_MELEE ? tn->combat.att_bonus_melee
                    : style == ATTACK_STYLE_MAGIC ? tn->combat.att_bonus_magic : tn->combat.att_bonus_ranged;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | tn->world_idx, TZ_RNG_BASE + 0x80u + s);
        int dmg = world_boss_npc_roll_hit_agent(w, agent, att_lvl, att_bon, style, MELEE_STYLE_CRUSH, (int)tn->max_hit, 0, &st);
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        uint32_t delay = tz_npc_proj_delay(tn->kind, style, dist);
        uint32_t land = w->tick + delay;
        uint8_t atk_cue = world_style_cue((int)style);
        world_npc_hit_in_cue(a, tn->world_idx, land, dmg, (uint8_t)style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | tn->world_idx, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
        a->c.pvn_last = w->tick;
        a->c.aggr_npc = tn->world_idx;
        a->c.retal_tick = w->tick + 1;
        a->c.retal_kind = WORLD_HIT_NPC;
        a->c.retal_source = tn->world_idx;
        tn->attack_timer = tn->speed;
    }
}

static inline void world_tzhaar_tick(World* w) {
    WorldTzhaar* tz = w->tzhaar;
    if (!tz || !tz->active_n) return;
    for (uint32_t a = 0; a < tz->agent_cap; a++) {
        if (tz->inst[a].mode != TZ_MODE_NONE) tz_tick_agent(w, a);
    }
}

static inline int world_tzhaar_on_agent_death(World* w, uint32_t agent) {
    if (!w->tzhaar || agent >= w->tzhaar->agent_cap) return 0;
    WorldTzhaarInst* inst = &w->tzhaar->inst[agent];
    if (inst->mode == TZ_MODE_NONE || !tz_in_arena(&w->agents[agent], inst->mode)) return 0;
    uint8_t mode = inst->mode;
    uint16_t rx = (uint16_t)(mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_OUT_X : TZ_INF_OUT_X);
    uint16_t ry = (uint16_t)(mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_OUT_Y : TZ_INF_OUT_Y);
    tz_finish_instance(w, agent, 0);
    return world_boss_safe_death_reset(w, agent, rx, ry, 0);
}

static inline uint64_t world_tzhaar_hash(const World* w, uint64_t h) {
    const WorldTzhaar* tz = w->tzhaar;
    h = osrs_world_fnv(h, &tz->active_n, sizeof(tz->active_n));
    for (uint32_t a = 0; a < tz->agent_cap; a++) {
        const WorldTzhaarInst* inst = &tz->inst[a];
        if (inst->mode == TZ_MODE_NONE && !inst->inferno_unlocked && !inst->fc_clears && !inst->inf_clears) continue;
        h = osrs_world_fnv(h, &a, sizeof(a));
        h = osrs_world_fnv(h, inst, sizeof(*inst));
    }
    return h;
}

/* ---- script target & dispatch ---- */

static inline uint16_t world_tzhaar_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == TZ_LOC_FC_ENTRANCE && t->op == 1) return WORLD_SCRIPT_TZHAAR;
        if (cid == TZ_LOC_INF_ENTRANCE && t->op == 1) return WORLD_SCRIPT_TZHAAR;
        if (__builtin_expect(w->tzhaar != NULL, 0) && (cid == TZ_LOC_FC_EXIT || cid == TZ_LOC_INF_EXIT) && (t->op == 1 || t->op == 2))
            return WORLD_SCRIPT_TZHAAR;
    } else if (t->kind == WORLD_TARGET_NPC && t->type == TZ_NPC_KET_KEH) {
        if (t->op == 1 || (t->op == WORLD_OP_USE && t->use_obj == TZ_OBJ_FIRE_CAPE)) return WORLD_SCRIPT_TZHAAR;
    }
    return WORLD_SCRIPT_NONE;
}

static inline void world_tzhaar_script(World* w, uint32_t agent, const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_NPC && t->type == TZ_NPC_KET_KEH) {
        WorldTzhaar* tz = tz_ensure(w);
        WorldTzhaarInst* inst = &tz->inst[agent];
        if (inst->inferno_unlocked) return;
        if (w_inv_count(w, agent, TZ_OBJ_FIRE_CAPE) > 0) {
            w_inv_del(w, agent, TZ_OBJ_FIRE_CAPE, 1);
            inst->inferno_unlocked = 1;
        } else {
            w_message(w, agent, WORLD_MSG_CANT_NOW);
        }
        return;
    }
    if (t->kind != WORLD_TARGET_LOC) return;
    uint32_t cid = w->s->loc_def_cache_id[t->type];
    if (cid == TZ_LOC_FC_ENTRANCE) {
        world_tzhaar_enter_fight_cave(w, agent);
    } else if (cid == TZ_LOC_INF_ENTRANCE) {
        world_tzhaar_enter_inferno(w, agent);
    } else if (cid == TZ_LOC_FC_EXIT || cid == TZ_LOC_INF_EXIT) {
        if (w->tzhaar && agent < w->tzhaar->agent_cap && w->tzhaar->inst[agent].mode != TZ_MODE_NONE)
            tz_finish_instance(w, agent, 0);
    }
}

__attribute__((cold, noinline)) static void world_tzhaar_agent_logout(World* w, uint32_t agent) {
    WorldTzhaar* tz = w->tzhaar;
    if (!tz || agent >= tz->agent_cap) return;
    WorldTzhaarInst* inst = &tz->inst[agent];
    if (inst->mode != TZ_MODE_NONE) {
        uint8_t mode = inst->mode;
        tz_clear_npcs(w, agent);
        if (tz->active_n) tz->active_n--;
        uint32_t out_x = mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_OUT_X : TZ_INF_OUT_X;
        uint32_t out_y = mode == TZ_MODE_FIGHT_CAVE ? TZ_FC_OUT_Y : TZ_INF_OUT_Y;
        world_agent_place(w, agent, out_x, out_y, 0);
    }
    memset(inst, 0, sizeof(*inst));
    inst->shield_slot = TZ_NO_SLOT;
}

#endif
