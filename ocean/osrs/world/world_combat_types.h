#ifndef OSRS_WORLD_COMBAT_TYPES_H
#define OSRS_WORLD_COMBAT_TYPES_H

#include <stdint.h>
#include <string.h>

#include "ocean/osrs/osrs_types.h"
#include "ocean/osrs/osrs_inventory_obj.h"
#include "ocean/osrs/osrs_granite_maul.h"

#define WORLD_HITS_OUT 24
#define WORLD_HITS_IN 16
#define WORLD_HERO_COUNT 16
#define WORLD_HERO_POOL 1024
#define WORLD_PVP_DMG_SLOTS 16
#define WORLD_GRAVE_SLOTS 120
#define WORLD_OFFICE_SLOTS 120
#define WORLD_BOSS_BLASTS 32
#define WORLD_NO_AGENT 0xFFFFFFFFu
#define WORLD_HUNT_SMALL_END 0xFFu
#define WORLD_ATTACKER_SLOTS 16

/* Compact set of up to WORLD_ATTACKER_SLOTS uint32_t agent ids (O(1) memory for arbitrary agent_count). */
typedef struct {
    uint32_t id[WORLD_ATTACKER_SLOTS];
    uint8_t n;
} WorldAttackerSet;

static inline int world_aset_has(const WorldAttackerSet* s, uint32_t a) {
    for (uint8_t k = 0; k < s->n; k++)
        if (s->id[k] == a) return 1;
    return 0;
}

static inline int world_aset_add(WorldAttackerSet* s, uint32_t a) {
    for (uint8_t k = 0; k < s->n; k++)
        if (s->id[k] == a) return 1;
    if (s->n == WORLD_ATTACKER_SLOTS) return 0;
    s->id[s->n++] = a;
    return 1;
}

static inline void world_aset_del(WorldAttackerSet* s, uint32_t a) {
    for (uint8_t k = 0; k < s->n; k++) {
        if (s->id[k] != a) continue;
        uint8_t last = --s->n;
        s->id[k] = s->id[last];
        s->id[last] = 0;
        return;
    }
}

static inline void world_aset_clear(WorldAttackerSet* s) {
    if (!s->n) return;
    memset(s, 0, sizeof(*s));
}

/* A set of agents of one world, bit a for agent a (up to WORLD_MEGA_MAX_AGENTS = 2048). */
#define WORLD_AGENT_SET_WORDS 32
typedef struct {
    uint64_t w[WORLD_AGENT_SET_WORDS];
} WorldAgentSet;

static inline int world_set_has(const WorldAgentSet* s, uint32_t a) { return (int)(s->w[a >> 6] >> (a & 63) & 1); }
static inline void world_set_add(WorldAgentSet* s, uint32_t a) { s->w[a >> 6] |= 1ull << (a & 63); }
static inline void world_set_del(WorldAgentSet* s, uint32_t a) { s->w[a >> 6] &= ~(1ull << (a & 63)); }
static inline int world_set_any_n(const WorldAgentSet* s, uint32_t n) {
    uint32_t nw = (n + 63u) >> 6;
    if (nw > WORLD_AGENT_SET_WORDS) nw = WORLD_AGENT_SET_WORDS;
    uint64_t acc = 0;
    for (uint32_t k = 0; k < nw; k++) acc |= s->w[k];
    return acc != 0;
}
#define WORLD_HUNT_NOWHERE (1 << 30)

typedef enum { WORLD_LIFE_ALIVE, WORLD_LIFE_DYING } WorldCombatLife;

/* How a combat spell is cast (wiki Autocast): a manual cast (one cast, the autocast setting off), an autocast, a defensive autocast. */
typedef enum { WORLD_CAST_MANUAL, WORLD_CAST_AUTO, WORLD_CAST_DEFENSIVE } WorldCastMode;

/* What an attack event's attacker swung: a weapon, a special attack (arg: the item), a combat spell (arg: the SKILL_ROWS row), an
   NPC's attack, a magic attack whose accuracy roll missed (an agent's spell, arg its row, or an NPC's), a ranged shot (arg: the obj
   fired, the quiver ammo or the thrown weapon). stance: the agent's combat tab slot 0..3 at the swing (world_stance_slot; weapon
   attack seqs are per slot). */
typedef enum { WORLD_SWING_WEAPON, WORLD_SWING_SPEC, WORLD_SWING_SPELL, WORLD_SWING_NPC, WORLD_SWING_SPLASH, WORLD_SWING_RANGED, WORLD_SWING_SELF } WorldSwing;
typedef enum { WORLD_EVENT_ATTACK, WORLD_EVENT_HIT } WorldCombatEventKind;

/* Semantic human-visible attack cue class (never encodes pre-rolled hit/miss outcome or animation IDs). */
typedef enum {
    WORLD_CUE_NONE = 0,
    WORLD_CUE_GENERIC = 1, /* visible attack fired, style ambiguous from visual alone */
    WORLD_CUE_MELEE = 2,   /* visibly telegraphed melee swing */
    WORLD_CUE_RANGED = 3,  /* visibly telegraphed ranged projectile/attack */
    WORLD_CUE_MAGIC = 4,   /* visibly telegraphed magic projectile/spell */
    WORLD_CUE_SPECIAL = 5, /* visibly telegraphed special / boss mechanic */
} WorldAttackCue;

static inline uint8_t world_cue_u8(uint8_t cue) { return cue <= WORLD_CUE_SPECIAL ? (uint8_t)(cue * 51u) : 0u; }

/* One combat event of the current tick, for the viewer and telemetry; the simulation never reads them. src and dst are agent
   indices or WORLD_ENTITY_NPC | spawn index. ATTACK: src rolled an attack on dst (swing, arg); a spell's or an NPC's hit lands delay
   ticks later. HIT: a hit of damage from src landed on dst. cue: WorldAttackCue of the visibly telegraphed attack (hit == miss). */
typedef struct {
    uint32_t src, dst;
    int16_t damage;
    uint16_t arg;
    uint8_t kind, swing;
    uint8_t stance : 4, cue : 4;
    uint8_t delay : 7, is_max : 1;
} WorldCombatEvent;

#ifdef __cplusplus
static_assert(sizeof(WorldCombatEvent) == 16, "WorldCombatEvent stays 16 bytes");
#else
_Static_assert(sizeof(WorldCombatEvent) == 16, "WorldCombatEvent stays 16 bytes");
#endif

static inline int world_hit_max_pop(uint64_t* mask, int bit, int last_bit) {
    uint64_t m = *mask;
    int v = (int)((m >> bit) & 1u);
    m &= ~(1ull << bit);
    if (bit != last_bit && ((m >> last_bit) & 1u)) m |= 1ull << bit;
    *mask = m & ~(1ull << last_bit);
    return v;
}
typedef enum { WORLD_HIT_NPC, WORLD_HIT_PLAYER } WorldHitTarget;

/* An agent's attack on a quest-hooked npc as it is rolled (world_quest_hit): its OsrsQuestHitStyle, its elemental standard spell as
   1 + SkillSpellElement * 8 + tier (0 Strike .. 4 Surge, 0 none), and nohit, set by the npc's HIT_NPC trigger (quest NOHIT). */
typedef struct {
    uint8_t style, spell, nohit;
} WorldQuestHit;

/* What an agent's DIED trigger (quest DEATH_DROP) adds to the death's lost items, lost like them (world_death_respawn). */
#define WORLD_QUEST_DEATH_DROPS 4
typedef struct {
    uint16_t obj[WORLD_QUEST_DEATH_DROPS];
    uint32_t count[WORLD_QUEST_DEATH_DROPS];
    uint8_t n;
} WorldQuestDeath;

/* A hit an agent rolled, applied in the target's phase of tick `tick`. drop: the fired ammo that falls under the target as the hit
   lands (OSRS_OBJ_NONE: none). freeze: ticks a curse or ice spell that hit holds the target from the landing. ancient: 1 + the
   OsrsAncientSpell that hit (its effect lands with it, OpenRune AncientSpells queues it on the hit delay), 0 none. poison: the smoke
   poison severity it applies (its 1 in 8 rolled at the cast), 0 none. recoil: 1 for a recoil, which recoils nothing. finish: 1 for a Slayer
   finishing blow, which kills whatever the hitpoints (world_slayer_land). teleblock: a landed Tele Block's ticks in WORLD_TELE_BLOCK_HALF
   units (2, 1 under Protect from Magic at the roll), 0 none. */
enum {
    WORLD_HIT_F_ACCURATE        = 1u << 0,
    WORLD_HIT_F_BLOOD_FURY      = 1u << 1,
    WORLD_HIT_F_GUTHAN          = 1u << 2,
    WORLD_HIT_F_GUTHAN_DAMNED   = 1u << 3,
    WORLD_HIT_F_ECLIPSE_BURN    = 1u << 4,
    WORLD_HIT_F_BLOOD_SACRIFICE = 1u << 5,
    WORLD_HIT_F_BLOOD_FOLLOWUP  = 1u << 6,
    WORLD_HIT_F_ONYX_HEAL       = 1u << 7,
    WORLD_HIT_F_PURGING_KILL    = 1u << 8,
    WORLD_HIT_F_NONMELEE        = 1u << 9,
};

typedef struct {
    uint32_t tick, target;
    int16_t damage;
    uint8_t kind, freeze;
    uint16_t drop, flags;
    uint8_t ancient, poison, recoil, finish, teleblock, burn, vis_cue, pad1;
} WorldHitOut;

/* A hit an NPC (spawn index source) rolled on this agent, applied in its turn of tick `tick`. Prayer is resolved at the roll. freeze:
   ticks it holds the agent from the landing (0 none). melee_type: stab/slash/crush for Justiciar style defence. vis_cue: WorldAttackCue
   set ONLY when this pending hit has a visibly telegraphed / in-flight projectile cue (0 = none/instant/unprojected). */
typedef struct {
    uint32_t tick, source;
    int16_t damage;
    uint8_t style, freeze, melee_type, vis_cue, pad1, pad2;
} WorldHitIn;

/* Per-agent combat state (equipment is WorldAgent.worn). Clocks are absolute ticks:
   pvn_last/aggr_npc the last NPC attack on the agent, pvp_last/pvp_with the last PvP exchange (the PJ protection), last_pvp_hit/pvp_hitter the last player hit landed on
   it (the attack restriction), retal_tick the queued
   auto-retaliate (retal_kind WORLD_HIT_NPC: retal_source is a spawn index, else an agent). attacked_by: agents that attacked
   this one first, who it may retaliate on without a skull. tol_*: the two tolerance region centres (packed tiles) and the
   tick the timer started. protect_item: Protect Item was on when the agent died (read by the respawn). prayers: active OsrsPrayer
   bits, prayers_new the ones turned on this tick (no drain on their first tick), prayers_on the ones active at the start of the
   tick (what attacks see). stances: the saved combat stance (com_mode 0..3)
   of each weapon category, 2 bits per rsmod WeaponCategory id. stance_pending: 1 + a stance picked while delayed (rsmod queues it).
   clocks: the stat boost, restore and heal clocks. spec_obj: the weapon the special bar was turned on with (OSRS_OBJ_NONE: off; the bar is
   on only while that weapon is wielded). input_tick: the last tick the agent sent any input (login counts). divine_until: a divine
   potion holds Attack, Strength, Defence, Ranged and Magic at divine_floor (0: not held) until this tick, then they drop to base.
   charge_clock: the tick the worn objs of a COMBAT charged family next spend charges, by WORLD_CHARGE_COMBAT_WEARPOS (world_charge_combat).
   recoil_used: recoil points the account's rings of recoil dealt (wiki Ring of recoil: kept per player, 40 shatter a ring). toxin: the
   WorldToxin running, toxin_level its poison severity or venom pulses so far, toxin_tick its next pulse; poison_immune_until and
   venom_immune_until: no new poison or venom before these ticks (world_toxin.h). autocast: the autocast setting (WorldCastMode,
   MANUAL off) of SKILL_ROWS row autocast_row, class autocast_class of its spellbook; autocast_pick: the autocast spell chooser open for
   that mode (MANUAL closed). freeze_immune_until: no new freeze before this tick; freezer: 1 + the agent whose freeze holds this one
   (0 none: an NPC's, a stun or none), released past OSRS_PVP_FREEZE_RANGE. teleblock_end: the tick its Tele Block runs out with the
   WORLD_TELE_BLOCK_IMMUNE ticks of immunity after it (world_teleblocked); teleblocker: 1 + the agent whose Tele Block holds it (0 none). */
typedef struct {
    WorldAttackerSet attacked_by;
    WorldAttackerSet pvp_from;
    uint32_t melee_ward_until, spear_immune_until, wrath_until, wrath_target, confliction_target;
    uint32_t charge_clock[4], toxin_tick, poison_immune_until, venom_immune_until;
    uint32_t disease_tick, disease_immune_until, gwd_altar_until;
    uint32_t antifire_until, super_antifire_until, freeze_immune_until, freezer, teleblocker;
    uint32_t divine_until[5];
    uint32_t preserve_ready_tick;
    OsrsGraniteMaulState gmaul;
    int16_t divine_floor[5];
    uint16_t next_dmg_bonus, rapid_restore_clock, gmaul_last_wpn;
    uint8_t speed_cut, confliction_primed, soul_decay_ticks, retribution;
    uint8_t charge_row[4];
    uint8_t gmaul_inited, gmaul_target_kind, pad_q0, pad_q1;
    WorldHitOut out[WORLD_HITS_OUT];
    WorldHitIn in[WORLD_HITS_IN];
} WorldCombatQueues;

typedef struct {
    uint32_t tile, area;
    int32_t hx, hy;
} WorldHuntPos;

typedef struct {
    WorldCombatQueues* q;
    uint64_t stances;
    uint32_t tol_start, prayers_new, input_tick;
    uint32_t pvp_with, pvp_hitter, pvn_last, aggr_npc, pvp_last, skull_until, last_pvp_hit, retal_source;
    uint16_t spec_obj, toxin_level, autocast_row, pvp_in_count;
    uint8_t out_n, autocast_pick, auto_retaliate, protect_item;
    uint8_t retal_kind, recoil_used, pvp_from_overflow, autocast, autocast_class;
    uint8_t pad_cold[3];
    /* Hot 40 B at offset 80..119 (lands at WorldAgent CL 2: 128..167). */
    uint32_t tol_r1, tol_r2;
    uint32_t prayers, prayers_on, divine_until;
    uint32_t retal_tick, teleblock_end;
    uint16_t disease_level;
    EncounterStatClocks clocks;
    uint8_t life, in_n, toxin, stance_pending;
} WorldCombatAgent;

#ifdef __cplusplus
static_assert(sizeof(WorldCombatAgent) == 120, "WorldCombatAgent stays 120 bytes");
#else
_Static_assert(sizeof(WorldCombatAgent) == 120, "WorldCombatAgent stays 120 bytes");
#endif

enum { WORLD_NPC_CAN_ATTACK = 1, WORLD_NPC_HUNTS = 2, WORLD_NPC_HERO = 4 };

typedef struct {
    uint32_t action_clock, hp_tick, last_combat, retal_tick, lock_until, frozen_until, immune_until, toxin_tick, burn_tick;
    uint32_t target, aggr_agent;
    uint16_t def, hp, hero, def_drain, att_drain, toxin_level, magic_def_drain, burn_remaining;
    uint8_t flags, toxin;
} WorldNpcCombat;

typedef struct {
    uint32_t agent[WORLD_HERO_COUNT];
    uint32_t dmg[WORLD_HERO_COUNT];
    uint32_t npc;
    uint16_t next;
} WorldHero;


/* A store's value is its wealth to the owner: liquidation value net of the reclaim fee (world_store_revalue). */
typedef struct {
    uint64_t value;
    uint16_t obj[WORLD_GRAVE_SLOTS];
    uint32_t count[WORLD_GRAVE_SLOTS];
    uint32_t vars[WORLD_GRAVE_SLOTS];
    uint32_t tile, expire_tick, started_tick; /* Pausing extends expiry, not the last refresh. */
    uint32_t paid; /* Fees already paid toward this grave's cap. */
    uint16_t n, pad;
    uint8_t discounted_cap; /* Only discounted losses since the grave opened. */
    uint8_t discount_quarter[WORLD_GRAVE_SLOTS];
    uint8_t inv_slot[WORLD_GRAVE_SLOTS]; /* 1 + pre-death inventory slot, 0 for no prior slot. */
} WorldGrave;

typedef struct {
    uint64_t value;
    uint16_t obj[WORLD_OFFICE_SLOTS];
    uint32_t count[WORLD_OFFICE_SLOTS];
    uint32_t vars[WORLD_OFFICE_SLOTS];
    uint16_t n, pad;
    uint32_t coffer; /* Fee credit, not liquid GP. */
} WorldOffice;

typedef struct {
    uint32_t dmg[WORLD_PVP_DMG_SLOTS];
    uint32_t agent[WORLD_PVP_DMG_SLOTS];
    uint8_t n;
} WorldPvpDamage;

static inline void world_pvp_dmg_add(WorldPvpDamage* d, uint32_t attacker, uint32_t points) {
    if (!points) return;
    for (uint8_t k = 0; k < d->n; k++) {
        if (d->agent[k] == attacker) {
            d->dmg[k] += points;
            return;
        }
    }
    if (d->n < WORLD_PVP_DMG_SLOTS) {
        d->agent[d->n] = attacker;
        d->dmg[d->n] = points;
        d->n++;
        return;
    }
    uint8_t worst = 0;
    for (uint8_t k = 1; k < WORLD_PVP_DMG_SLOTS; k++)
        if (d->dmg[k] < d->dmg[worst]) worst = k;
    if (points > d->dmg[worst]) {
        d->agent[worst] = attacker;
        d->dmg[worst] = points;
    }
}

static inline void world_pvp_dmg_clear_victim(WorldPvpDamage* d) {
    if (!d->n) return;
    memset(d, 0, sizeof(*d));
}

static inline void world_pvp_dmg_clear_attacker(WorldPvpDamage* d, uint32_t attacker) {
    for (uint8_t k = 0; k < d->n; k++) {
        if (d->agent[k] != attacker) continue;
        uint8_t last = --d->n;
        d->agent[k] = d->agent[last];
        d->dmg[k] = d->dmg[last];
        d->agent[last] = 0;
        d->dmg[last] = 0;
        return;
    }
}

static inline uint32_t world_pvp_dmg_best(const WorldPvpDamage* d) {
    uint32_t best = WORLD_NO_AGENT, most = 0;
    for (uint8_t k = 0; k < d->n; k++)
        if (d->dmg[k] > most || (d->dmg[k] == most && d->agent[k] < best)) best = d->agent[k], most = d->dmg[k];
    return best;
}

#define WORLD_BOSS_HAZARDS 32

typedef enum {
    WORLD_BOSS_SARACHNIS,
    WORLD_BOSS_CALLISTO,
    WORLD_BOSS_ARTIO,
    WORLD_BOSS_VENENATIS,
    WORLD_BOSS_SPINDEL,
    WORLD_BOSS_COUNT,
} WorldBossSlot;

typedef enum {
    WORLD_HAZARD_NONE = 0,
    WORLD_HAZARD_BEAR_TRAP,
    WORLD_HAZARD_STICKY_WEB,
} WorldBossHazardKind;

typedef struct {
    uint32_t minion_tick;
    uint16_t attacks;
    uint8_t phase, corner, minions, pad[3];
} WorldBossState;

typedef struct {
    uint32_t expire_tick;
    uint16_t x, y, source;
    uint8_t plane, kind, rx, ry, pad[2];
} WorldBossHazard;

typedef struct {
    uint32_t tick, source, tile;
    uint16_t npc_id;
    uint8_t max_hit, bounce;
} WorldBossBlast;

typedef struct {
    uint32_t next_heal[2], last_heal[2];
    uint16_t gx[2], gy[2];
    uint8_t active, summoned;
} WorldScorpiaState;

typedef struct {
    uint32_t npc, boss, next_tick;
    uint8_t stunned, pad[3];
} WorldCorpCore;

typedef struct WorldVorkathInstance WorldVorkathInstance;
typedef struct WorldZulrahInstance WorldZulrahInstance;
typedef struct WorldSlayerBosses WorldSlayerBosses;

enum {
    WORLD_RETRIEVAL_NONE, WORLD_RETRIEVAL_ZULRAH, WORLD_RETRIEVAL_VORKATH, WORLD_RETRIEVAL_TOB, WORLD_RETRIEVAL_TOA,
    WORLD_RETRIEVAL_HYDRA, WORLD_RETRIEVAL_NEX, WORLD_RETRIEVAL_NIGHTMARE, WORLD_RETRIEVAL_PHOSANI
};

/* One unsafe death replaces the previous service's contents. One entry per source slot, in inventory then worn order. */
#define WORLD_RETRIEVAL_SLOTS (OSRS_INVENTORY_SIZE + OSRS_WORN_SLOTS)
typedef struct {
    uint64_t value;
    uint16_t obj[WORLD_RETRIEVAL_SLOTS];
    uint32_t count[WORLD_RETRIEVAL_SLOTS], vars[WORLD_RETRIEVAL_SLOTS];
    uint32_t fee; /* Outstanding until the first successful collection. */
    uint8_t n, service;
} WorldRetrieval;

typedef struct {
    WorldNpcCombat* npc;
    WorldHero* heroes;
    uint16_t hero_cap, hero_used, hero_free;
    uint32_t pvp_hits, out_npc_hits;
    WorldHuntPos* hunt_pos;
    WorldCombatQueues* queues;
    uint64_t* hit_max_mask;
    uint8_t* hunt_gwd_agent;
    uint32_t hunt_gwd_count[4];
    uint32_t *hunt_cell_key, *hunt_cell_head, *hunt_cell_used, *hunt_agent_next;
    uint32_t hunt_bits, hunt_used_n;
    WorldGrave* graves;
    WorldOffice* offices;
    WorldRetrieval* retrieval;
    WorldPvpDamage* pvp_damage;
    WorldVorkathInstance* vorkath;
    WorldZulrahInstance* zulrah;
    WorldSlayerBosses* slayer_boss;
    WorldBossBlast boss_blasts[WORLD_BOSS_BLASTS];
    WorldScorpiaState scorpia;
    WorldCorpCore corp_core;
    uint8_t boss_blast_n, boss_attacks[3];
    WorldBossState boss[WORLD_BOSS_COUNT];
    WorldBossHazard boss_hazards[WORLD_BOSS_HAZARDS];
    uint8_t boss_hazards_n, has_grave, has_office, hunt_dirty;
    uint16_t vorkath_n, zulrah_n, slayer_boss_n;
} WorldCombat;

#endif
