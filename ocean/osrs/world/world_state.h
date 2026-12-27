#ifndef OSRS_WORLD_STATE_H
#define OSRS_WORLD_STATE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include "ocean/osrs/world/world_static.h"
#include "ocean/osrs/world/world_quest_data.h"
#include "ocean/osrs/world/gen/world_env_tables_generated.h"
#include "ocean/osrs/osrs_inventory_obj.h"
#include "ocean/osrs/world/world_bank.h"
#include "ocean/osrs/osrs_pathfinding.h"
#include "ocean/osrs/osrs_skills.h"
#include "ocean/osrs/osrs_types.h"

/* Small-world cutoff; mega worlds scale up to WORLD_MEGA_MAX_AGENTS. */
#define WORLD_MAX_AGENTS 255
#define WORLD_MEGA_MAX_AGENTS 2048
#define WORLD_OVERLAY_CAP 1024
#define WORLD_LOC_DELTA_CAP 8192
#define WORLD_OBJ_CAP 8192
#define WORLD_EVENT_CAP 32768
#define WORLD_WHEEL_BITS 10
#define WORLD_WHEEL_SLOTS (1u << WORLD_WHEEL_BITS)
#define WORLD_QUEUE_CAP 8
#define WORLD_TIMER_CAP 4
#define WORLD_NONE16 0xFFFFu
#define WORLD_NONE32 0xFFFFFFFFu
#define WORLD_NO_OWNER 0xFFFFFFFFu
#define WORLD_LOC_DELTA_BIT 0x80000000u
#define WORLD_LOC_LOG 256
#define WORLD_OBJ_LOG 256
#define WORLD_ENTITY_NPC 0x80000000u
#define WORLD_WATCH_ZONES 3
#define WORLD_WATCH_AREA ((2 * WORLD_WATCH_ZONES + 1) * (2 * WORLD_WATCH_ZONES + 1))
#define WORLD_NPC_WAKE_HOME_TICKS 500u
/* Static npcs out of their spawn zone's watch reach at once (quest pushes and walks, long chases). */
#define WORLD_ROAM_CAP 256
#define WORLD_NPC_STUCK_TICKS 500u
#define WORLD_DEFAULT_AP_RANGE 10
/* wiki Grave: a grave is looted from up to 7 tiles away with line of sight. */
#define WORLD_GRAVE_AP_RANGE 7
#define WORLD_OWNED_NPCS 64
#define WORLD_OWNED_LEASH 16
#define WORLD_HUNT_SLOTS 512
#define WORLD_HUNT_MASK (WORLD_HUNT_SLOTS - 1)
#define WORLD_NPC_WAKE_SLOTS 512
#define WORLD_NPC_WAKE_MASK (WORLD_NPC_WAKE_SLOTS - 1)
/* Reserve one previous-link value per wheel head, below the empty sentinel. */
#define WORLD_NPC_WAKE_HEAD_BASE (WORLD_NONE16 - WORLD_NPC_WAKE_SLOTS)

#include "ocean/osrs/world/world_combat_types.h"
#include "ocean/osrs/world/gen/npc_data.h"

static inline void world_abort(const char* what) {
    fprintf(stderr, "world: %s\n", what);
    abort();
}

typedef enum {
    WORLD_RNG_PID_SHUFFLE,
    WORLD_RNG_PID_INTERVAL,
    WORLD_RNG_NPC_WANDER,
    WORLD_RNG_NPC_WANDER_X,
    WORLD_RNG_NPC_WANDER_Y,
    WORLD_RNG_CONTENT,
} WorldRngPurpose;

static inline uint64_t world_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/** Counter-based draw: same (seed, tick, entity, purpose) gives the same value on any thread in any order. */
static inline uint64_t world_rng(uint64_t seed, uint32_t tick, uint32_t entity, uint32_t purpose) {
    return world_mix64(seed + world_mix64(((uint64_t)tick << 32 | entity) + 0x9E3779B97F4A7C15ull * ((uint64_t)purpose + 1)));
}

/** Uniform in 0..bound-1 from the high half of a draw. */
static inline uint32_t world_rng_below(uint64_t r, uint32_t bound) {
    return (uint32_t)(((r >> 32) * bound) >> 32);
}

typedef struct {
    uint64_t occ_npc, occ_player;
    uint32_t key, watchers;
    uint16_t obj_head, loc_head, overlay, pad;
} WorldZone;

/* extra: some tile steps where the baked map does not (counted in World.region_extra). */
typedef struct {
    uint32_t zone;
    uint32_t flags[64];
    uint8_t step[64];
    uint8_t extra, pad[3];
} WorldOverlay;

typedef struct {
    uint32_t tile, hidden, hidden_tile, revert_tick;
    uint16_t def, next, gen;
    uint8_t shape_angle, pad;
} WorldLocDelta;

/* spawn: index of the OsrsWorldObjSpawn it stands for, WORLD_NONE16 for a dropped obj.
   Telemetry only: dropped counts explicit discards, not loot or spawns. All belong to owner unless a public
   merge needed drop_by, the shares of live agents. Retired shares stay in dropped but have no live owner. */
typedef struct {
    uint32_t tile, count, public_tick, despawn_tick, owner;
    uint16_t obj, next, gen, spawn;
    uint32_t dropped;
    uint32_t* drop_by;
} WorldObj;

/* Derived links, outside the hashed WorldObj and WorldZone records. One bucket per pool slot:
   head is indexed by bucket; the other links are indexed by object slot. */
typedef struct {
    uint16_t head, next, prev, zone_prev;
} WorldObjIndex;

typedef enum { WORLD_EVENT_LOC_REVERT, WORLD_EVENT_OBJ_DESPAWN, WORLD_EVENT_OBJ_RESPAWN, WORLD_EVENT_NPC_REVERT } WorldEventKind;

typedef struct {
    uint32_t due, handle, next;
    uint16_t gen;
    uint8_t kind, pad;
} WorldEvent;

/* DYING: hitpoints reached 0, the death seq plays (still drawn and occupying its tile, no ops, hits or turns), DEAD: despawned. */
typedef enum { WORLD_NPC_WANDER, WORLD_NPC_RETREAT, WORLD_NPC_DEAD, WORLD_NPC_COMBAT, WORLD_NPC_DYING } WorldNpcMode;

/* SCRIPTED: content owns the position (fishing spot moves), the NPC turn leaves it alone. CHANGED: it shows World.npc_type (npcChangeType)
   until World.npc_revert, not its spawn's type. FROZEN: a freeze was set (WorldNpcCombat.frozen_until), cleared once it ran out.
   TELEPORTS: a two-bit count of WORLD_NPC_TELEPORT steps (Dessous's teleports to his target). */
enum { WORLD_NPC_SCRIPTED = 1, WORLD_NPC_CHANGED = 2, WORLD_NPC_FROZEN = 4, WORLD_NPC_TELEPORT = 8, WORLD_NPC_TELEPORTS = 24, WORLD_NPC_QUEST_HIT = 32,
       WORLD_NPC_QUEST_DEATH = 64, WORLD_NPC_QUEST_KILLS = 128 };

/** WORLD_NPC_QUEST_HIT, WORLD_NPC_QUEST_DEATH and WORLD_NPC_QUEST_KILLS of npc type type: quest content runs as an attack on it is rolled,
    as a hit takes it to 0, as its hit would take an agent to 0. */
static inline uint8_t world_npc_quest_hooks(uint16_t type) {
    return (uint8_t)((osrs_quest_trigger_entry(OSRS_QT_HIT_NPC, type, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE) != OSRS_QUEST_NODE_END ? WORLD_NPC_QUEST_HIT : 0) |
                     (osrs_quest_trigger_entry(OSRS_QT_DEATH_NPC, type, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE) != OSRS_QUEST_NODE_END ? WORLD_NPC_QUEST_DEATH : 0) |
                     (osrs_quest_trigger_entry(OSRS_QT_DEATH_AGENT, type, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE) != OSRS_QUEST_NODE_END ? WORLD_NPC_QUEST_KILLS : 0));
}

/** The OsrsQuestCycle npc type type shows in, NULL for none. */
static inline const OsrsQuestCycle* world_npc_cycle(uint16_t type) {
    for (int k = 0; k < OSRS_QUEST_CYCLE_COUNT; k++)
        if (OSRS_QUEST_CYCLES[k].npc == type) return &OSRS_QUEST_CYCLES[k];
    return NULL;
}

/* A spotanim (client ActorSpotAnim) the sim started on an actor at tick, delay client cycles later, model raised by height (model
   units, signed). spot: the spotanim id + 1, 0 none. An actor has WORLD_SPOT_SLOTS of them by the server's slot (client
   spotAnimations keyed by slot: a new one replaces its slot only). Read only by the viewer. */
#define WORLD_SPOT_SLOTS 4
typedef struct {
    uint32_t tick;
    uint16_t spot;
    int16_t height;
    uint16_t delay, pad;
} WorldSpot;

/* walled_rev: 1 + the collision revision of its region when its last step toward dest was walled off, 0 when not.
   respawn_tick: DEAD the tick it respawns, DYING the tick it despawns. */
typedef struct {
    uint16_t x, y, dest_x, dest_y;
    uint32_t last_move, respawn_tick, dormant_since, next_roll, walled_rev;
    uint8_t plane, mode, size, flags;
} WorldNpc;

/** An NPC agents can click, attack and hit: neither dying nor despawned. */
static inline int world_npc_targetable(const WorldNpc* n) { return n->mode != WORLD_NPC_DEAD && n->mode != WORLD_NPC_DYING; }

typedef enum { WORLD_TARGET_NONE, WORLD_TARGET_LOC, WORLD_TARGET_NPC, WORLD_TARGET_OBJ, WORLD_TARGET_PLAYER, WORLD_TARGET_HELD, WORLD_TARGET_IF, WORLD_TARGET_SPELL, WORLD_TARGET_GRAVE, WORLD_TARGET_WORN } WorldTargetKind;

/* Target op of a held obj used on a target (opheldu, oplocu, opnpcu), and of a spell cast on one (opnpct; 7 is WSK_OP_CONTINUE). */
#define WORLD_OP_USE 6
#define WORLD_OP_SPELL 8

/* An interaction target as clicked. tile: loc origin or obj tile (packed with plane). handle: npc index, agent index
   or obj pool slot. type: loc def, npc cache id or obj id at click, rechecked every tick. op 1..5, or WORLD_OP_USE with
   use_obj the held obj in inventory slot use_slot used on the target, or WORLD_OP_SPELL with use_obj the spell row cast on it.
   HELD (inventory op, run at once): type obj, handle slot.
   IF (a button of the open modal, run at once): type modal, op button, handle WorldInput.modal_slot, tile modal_value.
   SPELL (spellbook cast, run at once): type spell row, tile = inv slot | obj << 8 of the item it is cast on (0 for none).
   GRAVE (the agent's own grave): handle the owner, tile the grave tile, op 1 Loot (default) or 2 Check.
   The grave modal takes one entry with op 1 and modal_slot, or loots all with op 2.
   WORN (equipment tab op, run at once): type obj, handle wearpos, op its worn op 1.. (cache params 451-458 order), or 0 on the ring: a hit
   left the wearer alive at 10% of its Hitpoints or less (world_worn_low_hp). */
typedef struct {
    uint32_t tile, handle;
    uint16_t type;
    uint8_t kind, op, shape_angle;
    int8_t ap_range;
    uint16_t gen, use_obj;
    uint8_t use_slot, pad;
} WorldTarget;

static const WorldTarget WORLD_NO_TARGET = {0, 0, 0, WORLD_TARGET_NONE, 0, 0, 0, 0, 0, 0, 0};

typedef enum { WORLD_IF_NONE, WORLD_IF_RUN_ON, WORLD_IF_RUN_OFF, WORLD_IF_CLOSE_MODAL, WORLD_IF_BUTTON } WorldIfOp;
#define WORLD_MODAL_OP_CLOSE 0xFFu
typedef enum { WORLD_INV_NONE, WORLD_INV_DROP, WORLD_INV_OP, WORLD_INV_USE } WorldInvOp;
#define WORLD_HELD_EXTRA 3
typedef enum { WORLD_CLICK_NONE, WORLD_CLICK_WALK, WORLD_CLICK_LOC, WORLD_CLICK_NPC, WORLD_CLICK_OBJ, WORLD_CLICK_PLAYER, WORLD_CLICK_GRAVE } WorldClickKind;

/* One agent's input for one tick, applied interface, then modal button, then held ops, then inventory, then spell, then
   world click. tile: walk target, loc origin or obj tile (packed). handle: npc index or agent index. type: loc def or obj id.
   WORLD_IF_BUTTON: side-panel button `button`, run as a WORLD_TARGET_IF of modal WORLD_MODAL_NONE (it cancels nothing).
   held_slot/held_iop: up to WORLD_HELD_EXTRA extra iops this tick (held_iop 0 = none), each a WORLD_INV_OP. worn: 1 + wearpos
   of a worn interface op after them (0 none), worn_op 0 its Remove, else worn op worn_op of the worn obj (WORLD_TARGET_WORN).
   modal_op: button 1.. of the open modal (0 none) with modal_slot and modal_value, run as a WORLD_TARGET_IF.
   WORLD_INV_OP: iop inv_iop 1..5 on inv_slot. WORLD_INV_USE: inv_slot used on held slot inv_target (opheldu). A click with
   op WORLD_OP_USE uses inv_slot on the click target (oplocu, opnpcu, opobju, opplayeru). spell: spell row + 1 cast this tick (0 none), on inv_slot when it targets an item,
   on the click target with op WORLD_OP_SPELL. autocast: spell row + 1 picked in the open autocast chooser (0 none, world_autocast_pick). */
typedef struct {
    uint16_t spell, autocast;
    uint8_t click, if_op, inv_op, modal_op, worn, held_iop[WORLD_HELD_EXTRA];
    uint32_t tile, handle, modal_value;
    uint16_t type, button, modal_slot;
    uint8_t inv_slot, inv_iop, inv_target, op, shape_angle, worn_op, held_slot[WORLD_HELD_EXTRA];
} WorldInput;

static inline int world_input_any(const WorldInput* in) {
    uint32_t w0;
    uint64_t w1;
    memcpy(&w0, in, 4);
    memcpy(&w1, (const char*)in + 4, 8);
    return (w0 | w1) != 0;
}

#ifdef __cplusplus
static_assert(offsetof(WorldInput, tile) == 12, "WorldInput trigger fields must pack into bytes 0..11");
#else
_Static_assert(offsetof(WorldInput, tile) == 12, "WorldInput trigger fields must pack into bytes 0..11");
#endif

typedef enum { WORLD_QUEUE_NORMAL, WORLD_QUEUE_STRONG, WORLD_QUEUE_WEAK, WORLD_QUEUE_SOFT } WorldQueueKind;

typedef struct {
    uint32_t due;
    int32_t arg;
    uint16_t script;
    uint8_t kind, pad;
} WorldQueueEntry;

typedef enum { WORLD_TIMER_NORMAL, WORLD_TIMER_SOFT } WorldTimerKind;

typedef struct {
    uint32_t clock;
    uint16_t interval, script;
    uint8_t kind, pad[3];
} WorldTimer;

typedef enum { WORLD_MODAL_NONE, WORLD_MODAL_BANK, WORLD_MODAL_SHOP, WORLD_MODAL_GE, WORLD_MODAL_TRADE, WORLD_MODAL_DIALOG, WORLD_MODAL_MAKE, WORLD_MODAL_BUILD, WORLD_MODAL_SLAYER, WORLD_MODAL_LOCK, WORLD_MODAL_OFFICE, WORLD_MODAL_GRAVE, WORLD_MODAL_COUNT } WorldModal;
/* First grave loss: bits 0..2 are the remaining fee, duration and item protection topics. Zero means complete. */
enum { WORLD_DEATH_INTRO_TOPICS = 7, WORLD_DEATH_INTRO_PENDING = 8, WORLD_DEATH_INTRO_LEAVE = 16 };
typedef enum { WORLD_MOVE_WALK, WORLD_MOVE_RUN } WorldMoveSpeed;
typedef enum { WORLD_DELAY_NONE, WORLD_DELAY_ACTIVE } WorldDelayState;
/* Engine messages (the chatbox line a refusal prints) by kind. TOOL_REQUIRED: "You need a set of shears to do this.", "You need an axe to chop
   down this tree.", fishing without its tool or bait and the like, CANT_NOW: "You
   can't use that teleport at the moment.", COOLDOWN: "You need to wait another N minutes to cast this spell.", IN_COMBAT: "I'm already under
   attack." and "Someone else is fighting that." */
typedef enum {
    WORLD_MSG_NONE,
    WORLD_MSG_CANT_REACH,
    WORLD_MSG_NOTHING_INTERESTING,
    WORLD_MSG_INVENTORY_FULL,
    WORLD_MSG_LEVEL_TOO_LOW,
    WORLD_MSG_QUEST_REQUIRED,
    WORLD_MSG_TOOL_REQUIRED,
    WORLD_MSG_CANT_NOW,
    WORLD_MSG_COOLDOWN,
    WORLD_MSG_IN_COMBAT,
    WORLD_MSG_COUNT
} WorldMessage;

enum { WORLD_IX_INTERACTED = 1, WORLD_IX_AP_RANGE_CALLED = 2, WORLD_IX_REOPENED = 4 };

/* WorldAgent.anim is the last seq the sim started on the agent (anim_tick its tick), read only by the viewer. WORLD_ANIM_RESET is
   the server's resetAnim: seq -1, which ends any playing seq, held final frames included. */
#define WORLD_ANIM_RESET 0xFFFFu

/* Slayer account state (cache varps slayer_target, slayer_count, slayer_rewards_unlocks, varbits slayer_master, slayer_points, the two task
   streaks and the block slots): task the dense WORLD_SLAYER_TASKS row (0 none), master 1 + its WORLD_SLAYER_MASTERS row, count the kills
   left, streak and wild_streak the tasks completed in a row for standard and Wilderness masters, unlocks one bit per WORLD_SLAYER_UNLOCKS
   row bought, blocked the task row filed in each block slot (0 empty), area the WORLD_SLAYER_AREAS row a Konar task is bound to (0 none). */
#define WORLD_SLAYER_BLOCK_SLOTS 6
typedef struct {
    uint64_t unlocks;
    uint32_t points;
    uint16_t count, streak, wild_streak;
    uint8_t task, master, blocked[WORLD_SLAYER_BLOCK_SLOTS], area, last_task;
} WorldSlayer;

/* One agent. p.x/p.y is the position, every shared combat/consumable/prayer owner takes &p. p.interaction is the
   encounter interaction and is never used by the world: ix is. All world clocks are absolute ticks. A script parked on
   an open modal (w_pause) is modal_script with modal_target and modal_arg; its buttons arrive as WORLD_TARGET_IF. close_script
   (w_on_close) runs once when the open modal closes or another replaces it (if_close). Account vars the content keeps across logins:
   home_landed, the tick of the last Lumbridge Home Teleport landing (WORLD_NONE32 never; OR perm varp aide_tele_timer, real time, so
   it runs on while the account is archived), ess_teleporter, 1 + the SKILL_ESS_TELEPORTERS row that last sent the agent into the
   rune essence mine (0 none; OR perm varp essence_mine_teleporter), thread_used, the uses spent of the reel of thread a craft takes next
   (wiki Thread: a reel goes after 5; LC perm varp thread_used). heat_at: the tick the next desert heat drink or thirst hit is
   due, 0 outside the desert heat. fx: the WorldFx area effect (chill, smoke) the agent stands in, fx_at the tick its next pulse is due;
   fx_first: the next chill pulse is the first of this stay. lock: the open combination lock's wheels, letter k (A = 0) at bits 5k. */
typedef struct {
    int x, y;
    int special_energy;
    struct {
        int special_regen_ticks;
    } item_effect_state;
    int16_t run_energy, food_timer, potion_timer, karambwan_timer;
    uint8_t soul_stacks, pvp_overheal_block;
    int16_t current[OSRS_SKILL_COUNT];
    uint16_t xp_rev;
    OverheadPrayer prayer;
    OffensivePrayer offensive_prayer;
    int prayer_drain_counter;
    int16_t base[OSRS_SKILL_COUNT];
    uint32_t xp_tenths[OSRS_SKILL_COUNT];
} WorldPlayer;

#ifdef __cplusplus
static_assert(sizeof(WorldPlayer) == 232, "WorldPlayer size must remain 232 bytes");
#else
_Static_assert(sizeof(WorldPlayer) == 232, "WorldPlayer size must remain 232 bytes");
#endif

static inline void world_skill_set_level(WorldPlayer* p, OsrsSkill s, int level) {
    osrs_skill_set_level_raw(p->base, p->current, p->xp_tenths, s, level);
    p->xp_rev = osrs_rev16_next(p->xp_rev);
}
static inline int world_skill_add_xp(WorldPlayer* p, OsrsSkill s, uint32_t xp_tenths) {
    if (xp_tenths) p->xp_rev = osrs_rev16_next(p->xp_rev);
    return osrs_skill_add_xp_raw(p->base, p->current, p->xp_tenths, s, xp_tenths);
}
static inline int world_total_level(const WorldPlayer* p) { return osrs_total_level_raw(p->base); }
static inline int world_combat_level(const WorldPlayer* p) { return osrs_combat_level_raw(p->base); }
typedef struct {
    WorldQueueEntry queue[WORLD_QUEUE_CAP];
    WorldTimer timers[WORLD_TIMER_CAP];
    WorldSpot spot[WORLD_SPOT_SLOTS];
    WorldTarget resume_target;
    WorldTarget modal_target;
    uint32_t anim_tick, fx_at, lock, force_dest, face_tick;
    int32_t resume_arg, modal_arg;
    uint16_t resume_script, anim, force_script, force_anim, face_x2, face_y2, close_script, modal_script;
    uint8_t mill_flour, mill_hopper, ess_teleporter, thread_used, dodgy_used, fx_first, death_intro;
} WorldAgentCold;

typedef struct __attribute__((aligned(64))) {
    OsrsQuestVars* quest;
    WorldAgentCold* cold;
    WorldSlayer slayer;
    WorldCombatAgent c;
    uint32_t queues_run_tick, frozen_until, heat_at;
    uint16_t follow_x, follow_y, last_step_x, last_step_y;
    uint8_t steps_taken, ix_flags, placed, plane;
    uint8_t delay_state, queue_n, timer_n, route_n, route_i, fx, move_speed, watch_plane;
    WorldTarget ix;
    WorldPlayer p;
    uint32_t last_movement;
    uint16_t watch_box[4];
    uint8_t modal, message, cold_modal, pad0;
    uint16_t route_xy[ENCOUNTER_ROUTE_MAX_WAYPOINTS][2];
    uint32_t delayed_until, action_delay, stamina_until, home_landed;
    OsrsObjInventory inv;
    OsrsObjWorn worn;
    uint32_t pad_tail[4];
} WorldAgent;

#ifdef __cplusplus
static_assert(sizeof(WorldAgent) == 1088, "WorldAgent size must remain 1088 bytes");
static_assert(offsetof(WorldAgent, c) + offsetof(WorldCombatAgent, tol_r1) == 128, "hot turn CL 2 must start at 128");
static_assert(offsetof(WorldAgent, delay_state) == 192, "hot turn CL 3 must start at 192");
static_assert(offsetof(WorldAgent, p) + offsetof(WorldPlayer, current) + (OSRS_SKILL_HITPOINTS + 1) * sizeof(int16_t) <= 256, "hot turn CL 3 must fit HP");
static_assert(offsetof(WorldAgent, last_movement) >= 448 && offsetof(WorldAgent, route_xy) + 11 * 4 == 512, "walk CL 7 must fit last_movement, watch_box, modal, route[0..10]");
#else
_Static_assert(sizeof(WorldAgent) == 1088, "WorldAgent size must remain 1088 bytes");
_Static_assert(offsetof(WorldAgent, c) + offsetof(WorldCombatAgent, tol_r1) == 128, "hot turn CL 2 must start at 128");
_Static_assert(offsetof(WorldAgent, delay_state) == 192, "hot turn CL 3 must start at 192");
_Static_assert(offsetof(WorldAgent, p) + offsetof(WorldPlayer, current) + (OSRS_SKILL_HITPOINTS + 1) * sizeof(int16_t) <= 256, "hot turn CL 3 must fit HP");
_Static_assert(offsetof(WorldAgent, last_movement) >= 448 && offsetof(WorldAgent, route_xy) + 11 * 4 == 512, "walk CL 7 must fit last_movement, watch_box, modal, route[0..10]");
#endif

static inline int world_death_intro_in_progress(uint8_t status) {
    return status != 0 && status != WORLD_DEATH_INTRO_PENDING;
}

static inline int world_death_intro_active(const WorldAgent* a) {
    return a->modal == WORLD_MODAL_OFFICE && world_death_intro_in_progress(a->cold->death_intro);
}

#define WORLD_OBJ_COINS 995u
#define WORLD_OBJ_LOOTING_BAG 11941u
#define WORLD_OBJ_LOOTING_BAG_OPEN 22586u

/* wiki Tele Block: a block holds 5 minutes, half under Protect from Magic. osrs-dumps [clientscript,teleblock_timer_tooltip]: the
   teleblock_cycles varbit runs WORLD_TELE_BLOCK_IMMUNE ticks past the block, the immunity to another one. */
#define WORLD_TELE_BLOCK_HALF 250
#define WORLD_TELE_BLOCK_IMMUNE 100

/** A Tele Block holds the agent at tick (wiki Tele Block: most teleports refused). */
static inline int world_teleblocked(const WorldAgent* a, uint32_t tick) { return a->c.teleblock_end > tick + WORLD_TELE_BLOCK_IMMUNE; }

/* Native logs aggregate floats, but keep exact, typed per-life counters at the event sites. */
#define WORLD_LIFE_COUNTERS(X) \
    X(uint32_t, quest_aux) X(uint32_t, empty_trades) X(uint32_t, neutral_trades) X(uint32_t, trade_gifts) \
    X(uint32_t, deaths_npc) X(uint32_t, deaths_pvp) X(uint32_t, deaths_pickpocket) X(uint32_t, deaths_other) \
    X(uint32_t, pick_rolls) X(uint32_t, pick_successes) X(uint32_t, pouch_limit_hits) X(uint32_t, pouches_opened) \
    X(uint32_t, home_starts) X(uint32_t, home_landings) \
    X(uint32_t, armed_ticks) X(uint32_t, armored_ticks) X(uint32_t, unarmed_weapon_ready_ticks) \
    X(uint32_t, low_hp_ticks) X(uint32_t, low_hp_food_ticks) X(uint32_t, low_hp_eat_ready_ticks) X(uint32_t, low_hp_eats) \
    X(uint32_t, own_pickups) X(uint32_t, peer_pickups) X(uint32_t, rapid_redrops) \
    X(uint64_t, recovered_gp) X(uint64_t, dropped_cash) X(uint64_t, shop_spent) \
    X(uint64_t, ge_units_bought) X(uint64_t, ge_units_sold) \
    X(uint64_t, ge_spent) X(uint64_t, ge_proceeds) X(uint64_t, ge_tax) X(uint64_t, trade_gp_in) X(uint64_t, trade_gp_out) \
    X(int64_t, realized_profit) \
    X(uint64_t, grave_fees) X(uint64_t, office_fees) X(uint64_t, coffer_spent) X(uint64_t, retrieval_fees) \
    X(uint32_t, grave_expiries) X(uint32_t, grave_transfers) X(uint32_t, grave_chargeable)

/* Event counts of one agent for telemetry, written at the event sites and never read by the simulation (outside world_hash). opens:
   per WorldModal, counted when that modal replaces another. dropped_gp: gross liquidation value of discards. coins_*: coins the
   agent received from a shop sale or collected from a GE sell offer. xp_tile: where the agent stood at its last xp gain. walked: route
   steps taken, teleports: placements (teleports, forced moves, respawns). slot: region slot of the open region visit, entered at tick
   slot_since (closed visits add to World.region_ticks). uses: item-use scripts run (opheldu, oplocu, opnpcu, opobju, opplayeru), casts:
   spells cast (runes spent: teleports, item spells, combat spells). reclaims: graves and Offices emptied by collection, including free collections.
   stale_buttons: modal buttons that arrived after the modal closed earlier in the tick (the server ignores them). */
typedef struct {
    uint32_t drops, takes, deaths, kills, pks, bank_moves, shop_buys, shop_sells, ge_offers, ge_collects, trades, uses, casts, dialog_pages,
        quest_steps, quests_done, xp_tile, walked, teleports, slot, slot_since, reclaims, stale_buttons;
    uint32_t recovered_rev, recovered_slots, recovered_at[OSRS_INVENTORY_SIZE];
    uint32_t opens[WORLD_MODAL_COUNT];
    uint64_t dropped_gp, coins_shop, coins_ge;
#define WORLD_TALLY_FIELD(type, name) type name;
    WORLD_LIFE_COUNTERS(WORLD_TALLY_FIELD)
#undef WORLD_TALLY_FIELD
} WorldTally;

#define WORLD_REGION_INLINE 16
typedef struct {
    uint16_t* extra_slot;
    uint32_t* extra_ticks;
    uint16_t n, cap;
    uint16_t slot[WORLD_REGION_INLINE];
    uint32_t ticks[WORLD_REGION_INLINE];
} WorldRegionLog;

static inline void world_region_log_clear(WorldRegionLog* r) { r->n = 0; }

static inline void world_region_log_free(WorldRegionLog* r) {
    free(r->extra_slot);
    free(r->extra_ticks);
    r->extra_slot = NULL;
    r->extra_ticks = NULL;
    r->n = r->cap = 0;
}

static inline void world_region_log_add(WorldRegionLog* r, uint32_t slot, uint32_t dt) {
    if (!dt) return;
    uint16_t s = (uint16_t)slot;
    uint16_t in_n = r->n < WORLD_REGION_INLINE ? r->n : WORLD_REGION_INLINE;
    for (uint16_t i = 0; i < in_n; i++) {
        if (r->slot[i] == s) {
            r->ticks[i] += dt;
            return;
        }
    }
    for (uint16_t i = WORLD_REGION_INLINE; i < r->n; i++) {
        uint16_t k = (uint16_t)(i - WORLD_REGION_INLINE);
        if (r->extra_slot[k] == s) {
            r->extra_ticks[k] += dt;
            return;
        }
    }
    if (r->n < WORLD_REGION_INLINE) {
        r->slot[r->n] = s;
        r->ticks[r->n] = dt;
        r->n++;
        return;
    }
    uint16_t ek = (uint16_t)(r->n - WORLD_REGION_INLINE);
    if (ek == r->cap) {
        uint16_t ncap = r->cap ? (uint16_t)(r->cap * 2) : 32;
        uint16_t* ns = (uint16_t*)realloc(r->extra_slot, (size_t)ncap * sizeof(uint16_t));
        uint32_t* nt = (uint32_t*)realloc(r->extra_ticks, (size_t)ncap * sizeof(uint32_t));
        if (!ns || !nt) world_abort("region log allocation failed");
        r->extra_slot = ns;
        r->extra_ticks = nt;
        r->cap = ncap;
    }
    r->extra_slot[ek] = s;
    r->extra_ticks[ek] = dt;
    r->n++;
}

static inline void world_region_log_summary(const WorldRegionLog* r, uint32_t* out_regions, uint32_t* out_top, uint32_t* out_top_ticks) {
    uint32_t regions = 0, top = 0, top_ticks = 0;
    uint16_t in_n = r->n < WORLD_REGION_INLINE ? r->n : WORLD_REGION_INLINE;
    for (uint16_t i = 0; i < in_n; i++) {
        uint32_t t = r->ticks[i];
        if (!t) continue;
        regions++;
        if (t > top_ticks || (t == top_ticks && r->slot[i] < top)) top = r->slot[i], top_ticks = t;
    }
    for (uint16_t i = WORLD_REGION_INLINE; i < r->n; i++) {
        uint16_t k = (uint16_t)(i - WORLD_REGION_INLINE);
        uint32_t t = r->extra_ticks[k];
        if (!t) continue;
        regions++;
        if (t > top_ticks || (t == top_ticks && r->extra_slot[k] < top)) top = r->extra_slot[k], top_ticks = t;
    }
    *out_regions = regions;
    *out_top = top;
    *out_top_ticks = top_ticks;
}

/* Static walk components (built by world_reach.h). */
#define OSRS_WORLD_REACH_UNIFORM 0x80000000u

/* Per zone: enterable tiles, and zone_ref = OSRS_WORLD_REACH_UNIFORM | component when its enterable tiles share one, else
   a 64-entry line of pool. Component 0: a tile no step enters. */
typedef struct {
    uint64_t* enterable;
    uint32_t* zone_ref;
    uint32_t* pool;
    uint32_t zone_count, line_count, comp_count;
} OsrsWorldReachMap;

typedef struct OsrsWorldReach {
    OsrsWorldReachMap baked, stripped;
} OsrsWorldReach;

static inline uint32_t osrs_world_reach_comp(const OsrsWorldReachMap* m, const OsrsWorldStatic* s, uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t zone = osrs_world_zone(s, x, y, plane), tile = osrs_world_zone_tile(x, y);
    if (!(m->enterable[zone] >> tile & 1)) return 0;
    uint32_t ref = m->zone_ref[zone];
    return ref & OSRS_WORLD_REACH_UNIFORM ? ref & ~OSRS_WORLD_REACH_UNIFORM : m->pool[(size_t)ref << 6 | tile];
}

/** 0 when a walk on a subgraph of m from (x0, y0) never reaches (x1, y1) on plane, 1 when it may. */
static inline int osrs_world_reach_maybe(const OsrsWorldReachMap* m, const OsrsWorldStatic* s, uint32_t x0, uint32_t y0, uint32_t x1,
                                         uint32_t y1, uint32_t plane) {
    if (x0 == x1 && y0 == y1) return 1;
    uint32_t c = osrs_world_reach_comp(m, s, x0, y0, plane);
    return !c || c == osrs_world_reach_comp(m, s, x1, y1, plane);
}

static const int8_t OSRS_WORLD_STEP_DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
static const int8_t OSRS_WORLD_STEP_DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

/* A loc change: the tiles [x, x + w) x [y, y + h) of tile's plane hold a changed placement; collision: it edited collision
   there (which also changes the step masks one tile around). */
typedef struct {
    uint32_t tile;
    uint8_t w, h, collision, pad;
} WorldLocChange;

#define WORLD_SHARED_MEMO_SLOTS (1u << 20)
#define WORLD_SHARED_MEMO_MASK (WORLD_SHARED_MEMO_SLOTS - 1u)
#define WORLD_SHARED_MEMO_WP 19

/* 64-byte cache-line seqlock slot shared across worlds and threads. The window and packed target key
   a solved route; d holds its n waypoints as x,y offsets from the source. */
typedef struct {
    volatile uint32_t seq;
    uint32_t loc;
    uint64_t window, target;
    uint8_t n;
    int8_t d[2 * WORLD_SHARED_MEMO_WP];
    uint8_t pad;
} WorldSharedMemo;

__attribute__((weak)) WorldSharedMemo* world_shared_memo_ptr;

static inline WorldSharedMemo* world_shared_memo(void) {
    WorldSharedMemo* m = __atomic_load_n(&world_shared_memo_ptr, __ATOMIC_ACQUIRE);
    if (__builtin_expect(m != NULL, 1)) return m;
    WorldSharedMemo* fresh = (WorldSharedMemo*)calloc(WORLD_SHARED_MEMO_SLOTS, sizeof(WorldSharedMemo));
    if (!fresh) world_abort("shared route memo allocation failed");
    WorldSharedMemo* exp = NULL;
    if (__atomic_compare_exchange_n(&world_shared_memo_ptr, &exp, fresh, 0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) return fresh;
    free(fresh);
    return exp;
}

static inline void world_advise_huge(void* p, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (bytes >= (2u << 20)) madvise(p, bytes, MADV_HUGEPAGE);
#else
    (void)p, (void)bytes;
#endif
}

/* A presolve must not change the active route. Keep its absolute waypoints in WorldAgent.route_xy order. */
typedef struct {
    uint64_t window, target;
    uint32_t loc;
    uint8_t n;
    uint16_t xy[ENCOUNTER_ROUTE_MAX_WAYPOINTS][2];
} WorldRoutePre;

/* region_rev: collision revision per (region slot, plane), indexed zone >> 6; it moves on every collision edit there.
   region_extra: overlay zones per (region slot, plane) with steps the baked map lacks.
   loc_span: the widest blocking loc placement in tiles (world_collision_rebuild scans that far for locs covering a tile).
   uid: unique per world in the process, keys caches shared by the worlds of one thread. reach: static walk components
   (world_reach.h), NULL without. loc_log: ring of the last WORLD_LOC_LOG loc changes, change c at loc_log[c % WORLD_LOC_LOG];
   loc_clock counts every change (world_loc_log_touches reads the changes since a reader's clock). obj_log, obj_clock: the same
   for ground objs joining or leaving a zone list, by packed tile. combat_events: the tick's attacks and landed hits for the viewer and
   telemetry, cleared when world_step starts, never read by the simulation. route_pre: each agent's last solved route, including
   routes solved ahead of world_step, never hashed. banks: each agent's bank (the econ layer serves
   them; quest conditions count in them). */
typedef struct {
    uint16_t inv[OSRS_INVENTORY_SIZE];
    uint16_t worn[OSRS_WORN_SLOTS];
    int32_t g;
    uint8_t valid;
} WorldAgentWeight;

typedef struct {
    uint32_t loc_clock, tile;
    uint16_t type;
    uint8_t sa, valid;
} WorldAgentIxCache;

typedef struct {
    uint8_t active;
    uint8_t init;
    uint8_t stream_wall[6];
    uint8_t wall_kind[9];
    uint32_t next_move[6];
} WorldTog;

typedef enum {
    WBOSS_NONE = 0,
    WBOSS_VORKATH,
    WBOSS_ZULRAH,
    WBOSS_SLAYER,
    WBOSS_COX,
    WBOSS_TOA,
    WBOSS_TZHAAR,
    WBOSS_NEX_MOONS,
    WBOSS_TOB,
    WBOSS_GAUNTLET_COLO,
    WBOSS_SKILLING,
    WBOSS_DT2_NM,
    WBOSS_MINIGAMES_BIS,
    WBOSS_MIDGAME,
    WBOSS_COUNT
} WorldBossKind;

typedef struct World {
    const OsrsWorldStatic* s;
    const OsrsWorldReach* reach;
    uint64_t seed, uid;
    uint32_t tick, next_pid_shuffle, zone_count, loc_clock, obj_clock, loc_span;
    WorldLocChange loc_log[WORLD_LOC_LOG];
    uint32_t obj_log[WORLD_OBJ_LOG];
    uint32_t agent_count;
    uint16_t overlay_cap, overlay_max, overlay_used, overlay_free;
    uint16_t loc_delta_cap, loc_delta_max, loc_delta_used, loc_delta_free;
    uint16_t obj_cap, obj_max, obj_used, obj_free;
    uint16_t hero_max;
    uint32_t event_cap, event_max, event_used, event_free;
    uint32_t* pid_order;
    uint32_t wheel[WORLD_WHEEL_SLOTS];
    WorldZone* zones;
    uint32_t zone_bits;
    WorldOverlay* overlays;
    WorldLocDelta* loc_deltas;
    WorldObj* objs;
    WorldObjIndex* obj_index;
    WorldEvent* events;
    WorldAgent* agents;
    WorldAgentCold* agent_cold;
    OsrsQuestVars* quest_vars;
    WorldTally* tally;
    struct WorldSkill* skill;
    void (*skill_login)(struct World* w, uint32_t agent);
    struct WorldEcon* econ;
    WorldBank* banks;
    struct WorldConstruction* con;
    uint64_t (*con_hash)(const struct World* w, uint64_t h);
    uint16_t* region_overlays;
    uint16_t* region_extra;
    uint32_t* region_rev;
    uint64_t* loc_hidden;
    uint64_t* npc_active;
    uint64_t* npc_combat_active;
    uint64_t* npc_turn_active;
    uint64_t* npc_walled_sleep;
    uint64_t* npc_damaged;
    uint16_t* active_npc_list;
    uint32_t active_npc_count, active_npc_cap;
    uint16_t* npc_wake_prev;
    uint16_t* npc_wake_next;
    uint64_t* npc_roam;
    uint32_t roam[WORLD_ROAM_CAP], roam_n;
    WorldNpc* npcs;
    uint16_t* npc_type;
    uint32_t* npc_revert;
    WorldSpot* npc_spot;
    uint32_t npc_count;
    OsrsWorldNpcSpawn* owned;
    uint32_t* owned_by;
    uint32_t* owned_until;
    uint8_t* owned_superior;
    uint8_t* owned_kind;
    uint32_t owned_cap;
    uint32_t* obj_spawn_back;
    uint16_t* obj_spawn_live;
    WorldRegionLog* region_logs;
    WorldCombat combat;
    WorldCombatEvent* combat_events;
    uint32_t combat_event_cap, combat_event_n;
    WorldRoutePre* route_pre;
    WorldQuestHit* quest_hit;
    WorldQuestDeath* quest_death;
    uint16_t temple_build;
    uint8_t temple_aggro;
    WorldTog tog;
    uint32_t hunt_slot[WORLD_HUNT_SLOTS];
    uint16_t hunt_used[WORLD_MAX_AGENTS];
    uint8_t hunt_next[WORLD_MAX_AGENTS];
    uint16_t hunt_used_n;
    uint8_t hunt_gwd_mask;
    uint32_t hunt_tag[WORLD_MAX_AGENTS];
    uint16_t npc_wake_head[WORLD_NPC_WAKE_SLOTS];
    uint16_t dirty_coll_regs[16];
    uint8_t dirty_coll_n, msg_n;
    uint32_t msg_agents[16];
    uint64_t* loc_def_has_edge;
    WorldAgentWeight* agent_weight;
    WorldAgentIxCache* agent_ix_cache;
    uint64_t npc_active_hi[16];
    struct WorldCox* cox;
    struct WorldToa* toa;
    struct WorldTzhaar* tzhaar;
    struct WorldNexMoons* nex_moons;
    struct WorldTob* tob;
    struct WorldGauntletColo* gauntlet_colo;
    struct WorldSkillingBoss* skilling_boss;
    struct WorldDt2Nm* dt2_nm;
    struct WorldMinigamesBis* minigames_bis;
    struct WorldMidgameBoss* midgame_boss;
} World;

static inline uint32_t world_npc_active_lower_bound(const World* w, uint32_t i) {
    uint32_t lo = 0, hi = w->active_npc_count;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (w->active_npc_list[mid] < i) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline void world_npc_active_set(World* w, uint32_t i) {
    uint32_t word = i >> 6;
    uint64_t bit = 1ull << (i & 63);
    if (w->npc_active[word] & bit) return;
    w->npc_active[word] |= bit;
    w->npc_active_hi[word >> 6] |= 1ull << (word & 63);
    if (w->active_npc_count == w->active_npc_cap) {
        uint32_t ncap = w->active_npc_cap * 2;
        if (ncap > w->npc_count) ncap = w->npc_count;
        uint16_t* p = (uint16_t*)realloc(w->active_npc_list, (size_t)ncap * sizeof(uint16_t));
        if (!p) world_abort("active_npc_list grow failed");
        w->active_npc_list = p;
        w->active_npc_cap = ncap;
    }
    uint32_t n = w->active_npc_count, pos;
    if (!n || i > w->active_npc_list[n - 1]) {
        pos = n;
    } else {
        pos = world_npc_active_lower_bound(w, i);
        memmove(&w->active_npc_list[pos + 1], &w->active_npc_list[pos], (size_t)(n - pos) * sizeof(uint16_t));
    }
    w->active_npc_list[pos] = (uint16_t)i;
    w->active_npc_count = n + 1;
}

static inline void world_npc_active_clear(World* w, uint32_t i) {
    uint32_t word = i >> 6;
    uint64_t bit = 1ull << (i & 63);
    if (!(w->npc_active[word] & bit)) return;
    if (!(w->npc_active[word] &= ~bit)) w->npc_active_hi[word >> 6] &= ~(1ull << (word & 63));
    uint32_t n = w->active_npc_count, lo = world_npc_active_lower_bound(w, i);
    if (lo < n && w->active_npc_list[lo] == i) {
        if (lo + 1 < n) memmove(&w->active_npc_list[lo], &w->active_npc_list[lo + 1], (size_t)(n - lo - 1) * sizeof(uint16_t));
        w->active_npc_count = n - 1;
    }
}

static inline int world_npc_active(const World* w, uint32_t i) { return (int)(w->npc_active[i >> 6] >> (i & 63) & 1); }

static inline void world_npc_damaged_set(World* w, uint32_t i) { w->npc_damaged[i >> 6] |= 1ull << (i & 63); }
static inline void world_npc_damaged_clear(World* w, uint32_t i) { w->npc_damaged[i >> 6] &= ~(1ull << (i & 63)); }
static inline int world_npc_damaged(const World* w, uint32_t i) { return (int)(w->npc_damaged[i >> 6] >> (i & 63) & 1); }
static inline void world_npc_damaged_sync(World* w, uint32_t i) {
    const WorldNpcCombat* c = &w->combat.npc[i];
    if (c->def != WORLD_NONE16 && c->hp < OSRS_NPC_DEFS[c->def].hp) world_npc_damaged_set(w, i);
    else world_npc_damaged_clear(w, i);
}

static inline void world_npc_combat_activate(World* w, uint32_t i) { w->npc_combat_active[i >> 6] |= 1ull << (i & 63); }

static inline void world_npc_wake_unlink(World* w, uint32_t i) {
    uint16_t prev = w->npc_wake_prev[i];
    if (prev == WORLD_NONE16) return;
    uint16_t next = w->npc_wake_next[i];
    if (prev >= WORLD_NPC_WAKE_HEAD_BASE) w->npc_wake_head[prev - WORLD_NPC_WAKE_HEAD_BASE] = next;
    else w->npc_wake_next[prev] = next;
    if (next != WORLD_NONE16) w->npc_wake_prev[next] = prev;
    w->npc_wake_prev[i] = w->npc_wake_next[i] = WORLD_NONE16;
}

static inline void world_npc_turn_wake(World* w, uint32_t i) {
    world_npc_wake_unlink(w, i);
    w->npc_turn_active[i >> 6] |= 1ull << (i & 63);
    w->npc_walled_sleep[i >> 6] &= ~(1ull << (i & 63));
}

static inline void world_npc_turn_stop(World* w, uint32_t i) {
    world_npc_wake_unlink(w, i);
    w->npc_turn_active[i >> 6] &= ~(1ull << (i & 63));
    w->npc_walled_sleep[i >> 6] &= ~(1ull << (i & 63));
}

static inline void world_npc_turn_sleep(World* w, uint32_t i, uint32_t due, int walled) {
    world_npc_wake_unlink(w, i);
    w->npc_turn_active[i >> 6] &= ~(1ull << (i & 63));
    if (walled) w->npc_walled_sleep[i >> 6] |= 1ull << (i & 63);
    else w->npc_walled_sleep[i >> 6] &= ~(1ull << (i & 63));
    uint32_t delta = due - w->tick;
    if (delta >= WORLD_NPC_WAKE_SLOTS) delta = WORLD_NPC_WAKE_SLOTS - 1;
    uint32_t slot = (w->tick + delta) & WORLD_NPC_WAKE_MASK;
    uint16_t head = w->npc_wake_head[slot];
    w->npc_wake_next[i] = head;
    w->npc_wake_prev[i] = (uint16_t)(WORLD_NPC_WAKE_HEAD_BASE + slot);
    if (head != WORLD_NONE16) w->npc_wake_prev[head] = (uint16_t)i;
    w->npc_wake_head[slot] = (uint16_t)i;
}

static inline void world_npc_wake_walled_range(World* w, uint32_t begin, uint32_t end) {
    if (begin >= end) return;
    uint32_t w0 = begin >> 6, w1 = (end - 1) >> 6;
    for (uint32_t word = w0; word <= w1; word++) {
        uint64_t mask = ~0ull;
        if (word == w0) mask &= ~0ull << (begin & 63);
        if (word == w1 && (end & 63)) mask &= (1ull << (end & 63)) - 1;
        uint64_t ws = w->npc_walled_sleep[word] & mask;
        if (!ws) continue;
        w->npc_turn_active[word] |= ws;
        w->npc_walled_sleep[word] &= ~ws;
    }
}

static inline void world_npc_wake_tick(World* w) {
    if (w->dirty_coll_n) {
        if (w->dirty_coll_n > 16) {
            for (uint32_t word = 0; word <= w->npc_count / 64; word++) {
                uint64_t ws = w->npc_walled_sleep[word];
                if (!ws) continue;
                w->npc_turn_active[word] |= ws;
                w->npc_walled_sleep[word] = 0;
            }
        } else {
            for (uint8_t k = 0; k < w->dirty_coll_n; k++) {
                uint32_t reg = w->dirty_coll_regs[k], plane = reg & 3u, rkey = w->s->slot_region[reg >> 2];
                uint32_t rx = rkey >> 8, ry = rkey & 0xFFu;
                for (int dx = -1; dx <= 1; dx++)
                    for (int dy = -1; dy <= 1; dy++) {
                        uint32_t nx = rx + (uint32_t)dx, ny = ry + (uint32_t)dy;
                        if (nx >= 256 || ny >= 256) continue;
                        uint32_t ns = w->s->region_slot[nx << 8 | ny];
                        if (ns == OSRS_WORLD_VOID_SLOT) continue;
                        uint32_t nreg = ns << 2 | plane;
                        world_npc_wake_walled_range(w, w->s->zone_npc_begin[nreg << 6], w->s->zone_npc_begin[(nreg + 1) << 6]);
                    }
            }
            for (uint32_t k = 0; k < w->roam_n; k++) {
                uint32_t ri = w->roam[k];
                uint64_t bit = 1ull << (ri & 63);
                if (w->npc_walled_sleep[ri >> 6] & bit) {
                    w->npc_turn_active[ri >> 6] |= bit;
                    w->npc_walled_sleep[ri >> 6] &= ~bit;
                }
            }
        }
        w->dirty_coll_n = 0;
    }
    uint32_t slot = w->tick & WORLD_NPC_WAKE_MASK;
    uint16_t i = w->npc_wake_head[slot];
    w->npc_wake_head[slot] = WORLD_NONE16;
    while (i != WORLD_NONE16) {
        uint16_t next = w->npc_wake_next[i];
        w->npc_wake_prev[i] = w->npc_wake_next[i] = WORLD_NONE16;
        w->npc_turn_active[i >> 6] |= 1ull << (i & 63);
        w->npc_walled_sleep[i >> 6] &= ~(1ull << (i & 63));
        i = next;
    }
}

/* NPC indices: static spawns 0..npc_spawn_count-1, then owned_cap shared slots for player-specific spawns. */
static inline const OsrsWorldNpcSpawn* world_npc_spawn(const World* w, uint32_t i) {
    return i < w->s->npc_spawn_count ? &w->s->npc_spawns[i] : &w->owned[i - w->s->npc_spawn_count];
}

/* ---- zones: open addressing, linear probe, backward-shift delete. Pointers die at the next release. Release drops
   an entry only when it is present and holds nothing. ---- */

static inline uint32_t world_zone_home(const World* w, uint32_t zone) {
    return (zone * 0x9E3779B1u) >> (32 - w->zone_bits);
}

static inline WorldZone* world_zone_find(const World* w, uint32_t zone) {
    for (uint32_t i = world_zone_home(w, zone);; i = (i + 1) & ((1u << w->zone_bits) - 1)) {
        const WorldZone* z = &w->zones[i];
        if (z->key == zone + 1) return (WorldZone*)z;
        if (!z->key) return NULL;
    }
}

static inline void world_zone_grow(World* w) {
    uint32_t old_cap = 1u << w->zone_bits;
    uint32_t new_bits = w->zone_bits + 1;
    uint32_t new_cap = 1u << new_bits;
    uint32_t mask = new_cap - 1;
    WorldZone* nz = (WorldZone*)calloc(new_cap, sizeof(WorldZone));
    if (!nz) world_abort("zone table grow failed");
    for (uint32_t i = 0; i < old_cap; i++) {
        if (!w->zones[i].key) continue;
        uint32_t j = ((w->zones[i].key - 1) * 0x9E3779B1u) >> (32 - new_bits);
        while (nz[j].key) j = (j + 1) & mask;
        nz[j] = w->zones[i];
    }
    free(w->zones);
    w->zones = nz;
    w->zone_bits = new_bits;
}

static inline WorldZone* world_zone_get(World* w, uint32_t zone) {
    for (;;) {
        uint32_t mask = (1u << w->zone_bits) - 1;
        for (uint32_t i = world_zone_home(w, zone);; i = (i + 1) & mask) {
            WorldZone* z = &w->zones[i];
            if (z->key == zone + 1) return z;
            if (z->key) continue;
            if (w->zone_count + 1 > (1u << (w->zone_bits - 1))) {
                world_zone_grow(w);
                break;
            }
            w->zone_count++;
            *z = (WorldZone){.key = zone + 1, .obj_head = WORLD_NONE16, .loc_head = WORLD_NONE16, .overlay = WORLD_NONE16};
            return z;
        }
    }
}

static inline void world_zone_release_at(World* w, uint32_t i) {
    const WorldZone* z = &w->zones[i];
    if ((z->occ_npc | z->occ_player) || z->obj_head != WORLD_NONE16 || z->loc_head != WORLD_NONE16 || z->overlay != WORLD_NONE16 ||
        z->watchers)
        return;
    const uint32_t mask = (1u << w->zone_bits) - 1;
    for (uint32_t j = (i + 1) & mask; w->zones[j].key; j = (j + 1) & mask) {
        uint32_t home = world_zone_home(w, w->zones[j].key - 1);
        if (((j - home) & mask) >= ((j - i) & mask)) {
            w->zones[i] = w->zones[j];
            i = j;
        }
    }
    w->zones[i] = (WorldZone){0};
    w->zone_count--;
}

static inline void world_zone_release(World* w, uint32_t zone) {
    const uint32_t mask = (1u << w->zone_bits) - 1;
    uint32_t i = world_zone_home(w, zone);
    for (; w->zones[i].key != zone + 1; i = (i + 1) & mask)
        if (!w->zones[i].key) return;
    world_zone_release_at(w, i);
}

/* ---- collision through the per-world overlay ---- */

static inline const uint32_t* world_static_flag_line(const OsrsWorldStatic* s, uint32_t zone) {
    return s->flag_pool + ((size_t)s->zone_flag_ref[zone] << 6);
}

static inline const WorldOverlay* world_overlay_find(const World* w, uint32_t zone) {
    if (!w->region_overlays[zone >> 6]) return NULL;
    const WorldZone* z = world_zone_find(w, zone);
    return z && z->overlay != WORLD_NONE16 ? &w->overlays[z->overlay] : NULL;
}

static inline const uint8_t* world_zone_step_line(const World* w, uint32_t zone) {
    const WorldOverlay* o = world_overlay_find(w, zone);
    return o ? o->step : osrs_world_zone_steps(w->s, zone);
}

static inline const uint32_t* world_zone_flag_line(const World* w, uint32_t zone) {
    const WorldOverlay* o = world_overlay_find(w, zone);
    return o ? o->flags : world_static_flag_line(w->s, zone);
}

static inline uint8_t world_step_mask(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return world_zone_step_line(w, osrs_world_zone(w->s, x, y, plane))[osrs_world_zone_tile(x, y)];
}

static inline uint32_t world_flags(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return world_zone_flag_line(w, osrs_world_zone(w->s, x, y, plane))[osrs_world_zone_tile(x, y)];
}

#define WORLD_BLOCK_PLAYERS 0x100000u

static inline int world_ray_coordinate(int a, int b, int size) {
    return a >= b ? a : a + size - 1 <= b ? a + size - 1 : b;
}

typedef enum { WORLD_RAY_SIGHT, WORLD_RAY_WALK } WorldRay;

static inline uint32_t world_ray_flags_cached(const World* w, uint32_t x, uint32_t y, uint32_t plane, uint32_t* cur_z, const uint32_t** cur_fl) {
    uint32_t z = osrs_world_zone(w->s, x, y, plane);
    if (z != *cur_z) {
        *cur_z = z;
        *cur_fl = world_zone_flag_line(w, z);
    }
    return (*cur_fl)[osrs_world_zone_tile(x, y)];
}

/** rsmod LineValidator.hasLineOfSight / hasLineOfWalk (extraFlag BLOCK_PLAYERS) from a src_size x src_size source to a dest_w x dest_l rectangle:
    sight is blocked by projectile walls and blockers (start-tile LOC blocks, destination-tile projectile blocker does not);
    walk is blocked by directional walls and floor blockers (LOC | GROUND_DECOR | BLOCK_WALK) including on the destination tile. */
static inline int world_line_ray_ex(const World* w, uint32_t plane, int sx, int sy, int src_size, int dx0, int dy0, int dest_w, int dest_l,
                                    WorldRay ray) {
    int x0 = world_ray_coordinate(sx, dx0, src_size), y0 = world_ray_coordinate(sy, dy0, src_size);
    int x1 = world_ray_coordinate(dx0, sx, dest_w), y1 = world_ray_coordinate(dy0, sy, dest_l);
    if (x0 == x1 && y0 == y1) return 1;
    uint32_t cur_z = WORLD_NONE32;
    const uint32_t* cur_fl = NULL;
    int los = ray == WORLD_RAY_SIGHT;
    if (los && (world_ray_flags_cached(w, (uint32_t)x0, (uint32_t)y0, plane, &cur_z, &cur_fl) & (OSRS_WORLD_LOC | WORLD_BLOCK_PLAYERS))) return 0;
    int ddx = x1 - x0, ddy = y1 - y0, adx = ddx < 0 ? -ddx : ddx, ady = ddy < 0 ? -ddy : ddy;
    uint32_t block = los ? OSRS_WORLD_LOC_PROJ_BLOCKER : OSRS_WORLD_FLOOR_BLOCKED;
    uint32_t shift = los ? OSRS_WORLD_WALL_PROJ_SHIFT : 0;
    uint32_t proj = los ? (OSRS_WORLD_LOC_PROJ_BLOCKER | WORLD_BLOCK_PLAYERS) : 0;
    uint32_t xflags = block | (ddx >= 0 ? OSRS_WORLD_WALL_WEST : OSRS_WORLD_WALL_EAST) << shift | WORLD_BLOCK_PLAYERS;
    uint32_t yflags = block | (ddy >= 0 ? OSRS_WORLD_WALL_SOUTH : OSRS_WORLD_WALL_NORTH) << shift | WORLD_BLOCK_PLAYERS;
    if (ady == 0) {
        int ox = ddx > 0 ? 1 : -1;
        for (int x = x0 + ox;; x += ox) {
            if (x == x1) return !(world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y0, plane, &cur_z, &cur_fl) & (xflags & ~proj));
            if (world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y0, plane, &cur_z, &cur_fl) & xflags) return 0;
        }
    }
    if (adx == 0) {
        int oy = ddy > 0 ? 1 : -1;
        for (int y = y0 + oy;; y += oy) {
            if (y == y1) return !(world_ray_flags_cached(w, (uint32_t)x0, (uint32_t)y, plane, &cur_z, &cur_fl) & (yflags & ~proj));
            if (world_ray_flags_cached(w, (uint32_t)x0, (uint32_t)y, plane, &cur_z, &cur_fl) & yflags) return 0;
        }
    }
    if (adx == ady) {
        int ox = ddx > 0 ? 1 : -1, oy = ddy > 0 ? 1 : -1;
        for (int x = x0, y = y0; y != y1;) {
            y += oy;
            if (world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y, plane, &cur_z, &cur_fl) & yflags) return 0;
            x += ox;
            if (y == y1) return !(world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y, plane, &cur_z, &cur_fl) & (xflags & ~proj));
            if (world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y, plane, &cur_z, &cur_fl) & xflags) return 0;
        }
        return 1;
    }
    if (adx > ady) {
        int ox = ddx >= 0 ? 1 : -1, scaled = (y0 << 16) + 0x8000 + (ddy >= 0 ? 0 : -1), tangent = ddy * 65536 / adx;
        for (int x = x0; x != x1;) {
            x += ox;
            int y = (int)((uint32_t)scaled >> 16);
            if (los && x == x1 && y == y1) xflags &= ~proj;
            if (world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y, plane, &cur_z, &cur_fl) & xflags) return 0;
            scaled += tangent;
            int ny = (int)((uint32_t)scaled >> 16);
            if (los && x == x1 && ny == y1) yflags &= ~proj;
            if (ny != y && (world_ray_flags_cached(w, (uint32_t)x, (uint32_t)ny, plane, &cur_z, &cur_fl) & yflags)) return 0;
        }
    } else {
        int oy = ddy >= 0 ? 1 : -1, scaled = (x0 << 16) + 0x8000 + (ddx >= 0 ? 0 : -1), tangent = ddx * 65536 / ady;
        for (int y = y0; y != y1;) {
            y += oy;
            int x = (int)((uint32_t)scaled >> 16);
            if (los && x == x1 && y == y1) yflags &= ~proj;
            if (world_ray_flags_cached(w, (uint32_t)x, (uint32_t)y, plane, &cur_z, &cur_fl) & yflags) return 0;
            scaled += tangent;
            int nx = (int)((uint32_t)scaled >> 16);
            if (los && nx == x1 && y == y1) xflags &= ~proj;
            if (nx != x && (world_ray_flags_cached(w, (uint32_t)nx, (uint32_t)y, plane, &cur_z, &cur_fl) & xflags)) return 0;
        }
    }
    return 1;
}

static inline int world_line_ray(const World* w, uint32_t plane, int sx, int sy, int dx0, int dy0, int dest_w, int dest_l, WorldRay ray) {
    return world_line_ray_ex(w, plane, sx, sy, 1, dx0, dy0, dest_w, dest_l, ray);
}

static inline int world_line_of_sight_ex(const World* w, uint32_t plane, int sx, int sy, int src_size, int dx0, int dy0, int dest_w, int dest_l) {
    return world_line_ray_ex(w, plane, sx, sy, src_size, dx0, dy0, dest_w, dest_l, WORLD_RAY_SIGHT);
}

static inline int world_line_of_sight(const World* w, uint32_t plane, int sx, int sy, int dx0, int dy0, int dest_w, int dest_l) {
    return world_line_of_sight_ex(w, plane, sx, sy, 1, dx0, dy0, dest_w, dest_l);
}


static inline WorldOverlay* world_overlay_get(World* w, uint32_t zone) {
    if (zone >> 8 == OSRS_WORLD_VOID_SLOT) world_abort("collision edit in the void");
    WorldZone* z = world_zone_get(w, zone);
    uint16_t reg = (uint16_t)(zone >> 6);
    w->region_rev[reg]++;
    if (w->dirty_coll_n < 16) {
        int seen = 0;
        for (uint8_t k = 0; k < w->dirty_coll_n; k++)
            if (w->dirty_coll_regs[k] == reg) {
                seen = 1;
                break;
            }
        if (!seen) w->dirty_coll_regs[w->dirty_coll_n++] = reg;
    } else {
        w->dirty_coll_n = 17;
    }
    if (z->overlay != WORLD_NONE16) return &w->overlays[z->overlay];
    uint16_t i;
    if (w->overlay_free != WORLD_NONE16) {
        i = w->overlay_free;
        w->overlay_free = (uint16_t)w->overlays[i].zone;
    } else {
        if (w->overlay_used == w->overlay_cap) {
            if (w->overlay_cap >= w->overlay_max) {
                world_abort("collision overlay pool full");
                return NULL;
            }
            uint32_t ncap = (uint32_t)w->overlay_cap * 2;
            if (ncap > w->overlay_max) ncap = w->overlay_max;
            WorldOverlay* p = (WorldOverlay*)realloc(w->overlays, (size_t)ncap * sizeof(WorldOverlay));
            if (!p) world_abort("collision overlay pool grow failed");
            memset(p + w->overlay_cap, 0, (size_t)(ncap - w->overlay_cap) * sizeof(WorldOverlay));
            w->overlays = p;
            w->overlay_cap = (uint16_t)ncap;
        }
        i = w->overlay_used++;
    }
    WorldOverlay* o = &w->overlays[i];
    o->zone = zone;
    o->extra = 0;
    memcpy(o->flags, world_static_flag_line(w->s, zone), sizeof(o->flags));
    memcpy(o->step, osrs_world_zone_steps(w->s, zone), sizeof(o->step));
    z->overlay = i;
    w->region_overlays[zone >> 6]++;
    return o;
}

static inline void world_overlay_release_if_static(World* w, uint32_t zone) {
    WorldZone* z = world_zone_find(w, zone);
    if (!z || z->overlay == WORLD_NONE16) return;
    WorldOverlay* o = &w->overlays[z->overlay];
    if (memcmp(o->flags, world_static_flag_line(w->s, zone), sizeof(o->flags)) ||
        memcmp(o->step, osrs_world_zone_steps(w->s, zone), sizeof(o->step)))
        return;
    o->zone = w->overlay_free;
    w->overlay_free = z->overlay;
    z->overlay = WORLD_NONE16;
    w->region_overlays[zone >> 6]--;
    world_zone_release(w, zone);
}

static inline void world_zone_restep(World* w, uint32_t ox, uint32_t oy, uint32_t plane) {
    uint32_t window[10][10];
    uint8_t steps[64];
    for (uint32_t i = 0; i < 10; i++)
        for (uint32_t j = 0; j < 10; j++) window[i][j] = world_flags(w, ox - 1 + i, oy - 1 + j, plane);
    osrs_world_zone_step_masks((const uint32_t(*)[10])window, steps);
    uint32_t zone = osrs_world_zone(w->s, ox, oy, plane);
    if (!memcmp(steps, world_zone_step_line(w, zone), sizeof(steps))) return;
    WorldOverlay* o = world_overlay_get(w, zone);
    memcpy(o->step, steps, sizeof(steps));
    const uint8_t* baked = osrs_world_zone_steps(w->s, zone);
    uint8_t extra = 0;
    for (int t = 0; t < 64; t++) extra |= steps[t] & (uint8_t)~baked[t];
    extra = extra != 0;
    w->region_extra[zone >> 6] = (uint16_t)(w->region_extra[zone >> 6] + extra - o->extra);
    o->extra = extra;
}

typedef struct {
    uint32_t x[64], y[64];
    int n;
} WorldZoneSet;

static inline void world_zone_set_add_around(WorldZoneSet* set, uint32_t x, uint32_t y) {
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) {
            uint32_t ox = (x + (uint32_t)dx) & ~7u, oy = (y + (uint32_t)dy) & ~7u;
            int seen = 0;
            for (int i = 0; i < set->n && !seen; i++) seen = set->x[i] == ox && set->y[i] == oy;
            if (seen) continue;
            if (set->n == 64) world_abort("collision edit spans too many zones");
            set->x[set->n] = ox, set->y[set->n] = oy, set->n++;
        }
}

static inline OsrsWorldLocCollision world_loc_def_collision(const OsrsWorldStatic* s, uint16_t def, uint8_t shape_angle) {
    const OsrsWorldLocDef* d = &s->loc_defs[def];
    return osrs_world_loc_collision((uint32_t)shape_angle >> 2, shape_angle & 3u, d->size_x, d->size_y, d->blockwalk,
                                    d->flags & OSRS_WORLD_LOC_BLOCK_RANGE, d->flags & OSRS_WORLD_LOC_BREAK_ROUTE);
}

static inline int world_loc_collision_tiles(const OsrsWorldLocCollision* c) { return c->count + c->rect_w * c->rect_h; }

/** Tile i (0..world_loc_collision_tiles - 1) of a loc's collision: offset from the loc tile and the bits it carries. */
static inline uint32_t world_loc_collision_tile(const OsrsWorldLocCollision* c, int i, uint32_t* dx, uint32_t* dy) {
    int rect = i >= c->count;
    *dx = (uint32_t)(rect ? (i - c->count) / c->rect_h : c->dx[i]);
    *dy = (uint32_t)(rect ? (i - c->count) % c->rect_h : c->dy[i]);
    return rect ? c->rect_bits : c->bits[i];
}

static inline void world_loc_log(World* w, uint32_t tile, uint32_t width, uint32_t length, int collision) {
    w->loc_log[++w->loc_clock & (WORLD_LOC_LOG - 1)] = (WorldLocChange){tile, (uint8_t)width, (uint8_t)length, (uint8_t)collision, 0};
}

/** Whether a loc change logged after clock since may touch tiles [x0, x1] x [y0, y1] of plane (collision edits only when
    collision_only), counting the step masks one tile around an edit. 1 when the ring no longer reaches back to since. */
static inline int world_loc_log_touches(const World* w, uint32_t since, int x0, int y0, int x1, int y1, uint32_t plane, int collision_only) {
    if (w->loc_clock - since > WORLD_LOC_LOG) return 1;
    for (uint32_t c = since + 1; c != w->loc_clock + 1; c++) {
        const WorldLocChange* e = &w->loc_log[c & (WORLD_LOC_LOG - 1)];
        int x = (int)osrs_world_tile_x(e->tile), y = (int)osrs_world_tile_y(e->tile);
        if ((collision_only && !e->collision) || osrs_world_tile_plane(e->tile) != plane) continue;
        if (x - 2 <= x1 && x + e->w + 1 >= x0 && y - 2 <= y1 && y + e->h + 1 >= y0) return 1;
    }
    return 0;
}

/* ---- timing wheel: absolute due ticks, a bucket entry fires only on its own lap ---- */

static inline void world_event_push(World* w, uint32_t due, WorldEventKind kind, uint32_t handle, uint16_t gen) {
    if (due <= w->tick) world_abort("event due in the past");
    uint32_t i;
    if (w->event_free != WORLD_NONE32) {
        i = w->event_free;
        w->event_free = w->events[i].next;
    } else {
        if (w->event_used == w->event_cap) {
            if (w->event_cap == w->event_max) world_abort("event pool full");
            uint64_t ncap = (uint64_t)w->event_cap * 2;
            if (ncap > w->event_max) ncap = w->event_max;
            if (ncap > SIZE_MAX / sizeof(WorldEvent)) world_abort("event pool size overflow");
            WorldEvent* p = (WorldEvent*)realloc(w->events, (size_t)ncap * sizeof(WorldEvent));
            if (!p) world_abort("event pool grow failed");
            w->events = p;
            w->event_cap = (uint32_t)ncap;
        }
        i = w->event_used++;
    }
    WorldEvent* e = &w->events[i];
    uint32_t slot = due & (WORLD_WHEEL_SLOTS - 1);
    *e = (WorldEvent){.due = due, .handle = handle, .next = w->wheel[slot], .gen = gen, .kind = (uint8_t)kind};
    w->wheel[slot] = i;
}

/* ---- loc deltas ---- */

static inline uint32_t world_zone_tile_packed(const OsrsWorldStatic* s, uint32_t zone, uint32_t zone_tile) {
    uint32_t region = s->slot_region[zone >> 8];
    uint32_t x = (region >> 8) * 64 + (zone >> 3 & 7) * 8 + (zone_tile >> 3);
    uint32_t y = (region & 0xFF) * 64 + (zone & 7) * 8 + (zone_tile & 7);
    return osrs_world_pack_tile(x, y, zone >> 6 & 3);
}

static inline uint32_t world_tile_zone(const OsrsWorldStatic* s, uint32_t tile) {
    return osrs_world_zone(s, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile));
}

static inline int world_loc_hidden(const World* w, uint32_t index) {
    return (int)(w->loc_hidden[index >> 6] >> (index & 63) & 1);
}

/** A live loc as an agent sees its placement: src is a static placement index or WORLD_LOC_DELTA_BIT | delta. */
typedef struct {
    uint32_t src, tile;
    uint16_t def;
    uint8_t shape_angle;
} WorldLoc;

/** Zone holding static placement index src (zone_loc_begin is non-decreasing). */
static inline uint32_t world_static_loc_zone(const OsrsWorldStatic* s, uint32_t src) {
    uint32_t lo = 0, hi = s->slot_count << 8;
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (s->zone_loc_begin[mid] <= src) lo = mid;
        else hi = mid;
    }
    return lo;
}

/** Live locs of one zone in static order then delta order. Returns the count written, aborts past cap. */
static inline int world_zone_locs(const World* w, uint32_t zone, WorldLoc* out, int cap) {
    uint32_t count;
    const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &count);
    uint32_t base = (uint32_t)(locs - w->s->locs);
    int n = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (world_loc_hidden(w, base + i)) continue;
        if (n == cap) world_abort("world_zone_locs: more live locs than cap");
        out[n++] = (WorldLoc){base + i, world_zone_tile_packed(w->s, zone, locs[i].tile), locs[i].def, locs[i].shape_angle};
    }
    const WorldZone* z = world_zone_find(w, zone);
    for (uint16_t d = z ? z->loc_head : WORLD_NONE16; d != WORLD_NONE16; d = w->loc_deltas[d].next) {
        if (w->loc_deltas[d].def == WORLD_NONE16) continue;
        if (n == cap) world_abort("world_zone_locs: more live locs than cap");
        out[n++] = (WorldLoc){WORLD_LOC_DELTA_BIT | d, w->loc_deltas[d].tile, w->loc_deltas[d].def, w->loc_deltas[d].shape_angle};
    }
    return n;
}

/** The live loc of def and shape_angle at tile, or src WORLD_NONE32. */
static inline WorldLoc world_loc_find(const World* w, uint32_t tile, uint16_t def, uint8_t shape_angle) {
    uint32_t zone = world_tile_zone(w->s, tile), count;
    const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &count);
    uint32_t base = (uint32_t)(locs - w->s->locs);
    uint8_t zt = (uint8_t)osrs_world_zone_tile(osrs_world_tile_x(tile), osrs_world_tile_y(tile));
    for (uint32_t i = 0; i < count; i++)
        if (locs[i].tile == zt && locs[i].def == def && locs[i].shape_angle == shape_angle && !world_loc_hidden(w, base + i))
            return (WorldLoc){base + i, tile, def, shape_angle};
    const WorldZone* z = world_zone_find(w, zone);
    for (uint16_t d = z ? z->loc_head : WORLD_NONE16; d != WORLD_NONE16; d = w->loc_deltas[d].next) {
        const WorldLocDelta* l = &w->loc_deltas[d];
        if (l->tile == tile && l->def == def && l->shape_angle == shape_angle) return (WorldLoc){WORLD_LOC_DELTA_BIT | d, tile, def, shape_angle};
    }
    return (WorldLoc){.src = WORLD_NONE32};
}

/** Whether any live loc stands on tile. */
static inline int world_tile_has_loc(const World* w, uint32_t tile) {
    uint32_t zone = world_tile_zone(w->s, tile), count;
    const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &count);
    uint32_t base = (uint32_t)(locs - w->s->locs);
    uint8_t zt = (uint8_t)osrs_world_zone_tile(osrs_world_tile_x(tile), osrs_world_tile_y(tile));
    for (uint32_t i = 0; i < count; i++)
        if (locs[i].tile == zt && !world_loc_hidden(w, base + i)) return 1;
    const WorldZone* z = world_zone_find(w, zone);
    for (uint16_t d = z ? z->loc_head : WORLD_NONE16; d != WORLD_NONE16; d = w->loc_deltas[d].next)
        if (w->loc_deltas[d].tile == tile && w->loc_deltas[d].def != WORLD_NONE16) return 1;
    return 0;
}

/** A live centrepiece loc (shape 10 or 11) placed on tile: OpenRune BurnLogEvents tileHasCentrepieceLoc, the only locs that refuse a fire. */
static inline int world_tile_has_centrepiece(const World* w, uint32_t tile) {
    uint32_t zone = world_tile_zone(w->s, tile), count;
    const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &count);
    uint32_t base = (uint32_t)(locs - w->s->locs);
    uint8_t zt = (uint8_t)osrs_world_zone_tile(osrs_world_tile_x(tile), osrs_world_tile_y(tile));
    for (uint32_t i = 0; i < count; i++)
        if (locs[i].tile == zt && (locs[i].shape_angle >> 2 == 10 || locs[i].shape_angle >> 2 == 11) && !world_loc_hidden(w, base + i)) return 1;
    const WorldZone* z = world_zone_find(w, zone);
    for (uint16_t d = z ? z->loc_head : WORLD_NONE16; d != WORLD_NONE16; d = w->loc_deltas[d].next)
        if (w->loc_deltas[d].tile == tile && w->loc_deltas[d].def != WORLD_NONE16 &&
            (w->loc_deltas[d].shape_angle >> 2 == 10 || w->loc_deltas[d].shape_angle >> 2 == 11))
            return 1;
    return 0;
}

#define WORLD_LOC_SPAN_MAX 32
#define WORLD_REBUILD_SPAN (WORLD_LOC_SPAN_MAX + 2)

/** Footprint span in tiles of a blocking def (0 when it does not block). */
static inline uint32_t world_loc_def_span(const OsrsWorldStatic* s, uint16_t def) {
    const OsrsWorldLocDef* d = &s->loc_defs[def];
    return !d->blockwalk ? 0 : d->size_x > d->size_y ? d->size_x : d->size_y;
}

static inline void world_collision_accumulate(const World* w, uint32_t tile, uint16_t def, uint8_t shape_angle, uint32_t x0, uint32_t y0,
                                              uint32_t bw, uint32_t bh, uint32_t (*acc)[WORLD_REBUILD_SPAN]) {
    OsrsWorldLocCollision c = world_loc_def_collision(w->s, def, shape_angle);
    uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile);
    for (int i = 0; i < world_loc_collision_tiles(&c); i++) {
        uint32_t dx, dy, bits = world_loc_collision_tile(&c, i, &dx, &dy);
        uint32_t ox = x + dx - x0, oy = y + dy - y0;
        if (ox < bw && oy < bh) acc[ox][oy] |= bits;
    }
}

/** Collision of tiles [x0, x0 + bw) x [y0, y0 + bh) of plane rebuilt from the static map: the bits of every static placement
    covering a tile cleared, the bits of every live loc (placements not hidden, deltas) set again. A tile whose locs are all
    back is its static flags exactly, whatever bits other locs share with them. House squares are skipped: the Construction
    owner composes their collision (world_construction.h). */
static inline void world_collision_rebuild(World* w, uint32_t x0, uint32_t y0, uint32_t bw, uint32_t bh, uint32_t plane) {
    uint32_t strip[WORLD_REBUILD_SPAN][WORLD_REBUILD_SPAN] = {{0}}, live[WORLD_REBUILD_SPAN][WORLD_REBUILD_SPAN] = {{0}};
    world_loc_log(w, osrs_world_pack_tile(x0, y0, plane), bw, bh, 1);
    for (uint32_t zx = (x0 - w->loc_span) >> 3; zx <= (x0 + bw) >> 3; zx++)
        for (uint32_t zy = (y0 - w->loc_span) >> 3; zy <= (y0 + bh) >> 3; zy++) {
            uint32_t zone = osrs_world_zone(w->s, zx << 3, zy << 3, plane), count;
            if (zone >> 8 == OSRS_WORLD_VOID_SLOT) continue;
            const OsrsWorldLoc* locs = osrs_world_zone_locs(w->s, zone, &count);
            uint32_t base = (uint32_t)(locs - w->s->locs);
            for (uint32_t i = 0; i < count; i++) {
                uint32_t tile = world_zone_tile_packed(w->s, zone, locs[i].tile);
                world_collision_accumulate(w, tile, locs[i].def, locs[i].shape_angle, x0, y0, bw, bh, strip);
                if (!world_loc_hidden(w, base + i)) world_collision_accumulate(w, tile, locs[i].def, locs[i].shape_angle, x0, y0, bw, bh, live);
            }
            const WorldZone* z = world_zone_find(w, zone);
            for (uint16_t d = z ? z->loc_head : WORLD_NONE16; d != WORLD_NONE16; d = w->loc_deltas[d].next)
                if (w->loc_deltas[d].def != WORLD_NONE16)
                    world_collision_accumulate(w, w->loc_deltas[d].tile, w->loc_deltas[d].def, w->loc_deltas[d].shape_angle, x0, y0, bw, bh, live);
        }
    WorldZoneSet set = {.n = 0};
    for (uint32_t i = 0; i < bw; i++)
        for (uint32_t j = 0; j < bh; j++) {
            uint32_t x = x0 + i, y = y0 + j, zone = osrs_world_zone(w->s, x, y, plane);
            if (zone >> 8 == OSRS_WORLD_VOID_SLOT || zone >> 8 >= w->s->house_slot) continue;
            uint32_t want = (world_static_flag_line(w->s, zone)[osrs_world_zone_tile(x, y)] & ~strip[i][j]) | live[i][j];
            if (want == world_flags(w, x, y, plane)) continue;
            world_overlay_get(w, zone)->flags[osrs_world_zone_tile(x, y)] = want;
            world_zone_set_add_around(&set, x, y);
        }
    for (int i = 0; i < set.n; i++)
        if (osrs_world_zone(w->s, set.x[i], set.y[i], plane) >> 8 != OSRS_WORLD_VOID_SLOT) world_zone_restep(w, set.x[i], set.y[i], plane);
    for (int i = 0; i < set.n; i++) world_overlay_release_if_static(w, osrs_world_zone(w->s, set.x[i], set.y[i], plane));
}

/** Rebuilds the tiles the collision of loc def at tile with shape_angle covers (world_collision_rebuild). */
static inline void world_collision_refresh(World* w, uint32_t tile, uint16_t def, uint8_t shape_angle) {
    if (world_loc_def_span(w->s, def) > w->loc_span) world_abort("loc delta wider than every placement (World.loc_span)");
    OsrsWorldLocCollision c = world_loc_def_collision(w->s, def, shape_angle);
    int n = world_loc_collision_tiles(&c);
    if (!n) return;
    int lo_x = 0, lo_y = 0, hi_x = 0, hi_y = 0;
    for (int i = 0; i < n; i++) {
        uint32_t dx, dy;
        world_loc_collision_tile(&c, i, &dx, &dy);
        int x = (int)dx, y = (int)dy;
        lo_x = x < lo_x ? x : lo_x, lo_y = y < lo_y ? y : lo_y, hi_x = x > hi_x ? x : hi_x, hi_y = y > hi_y ? y : hi_y;
    }
    world_collision_rebuild(w, osrs_world_tile_x(tile) + (uint32_t)lo_x, osrs_world_tile_y(tile) + (uint32_t)lo_y, (uint32_t)(hi_x - lo_x + 1),
                            (uint32_t)(hi_y - lo_y + 1), osrs_world_tile_plane(tile));
}

static inline void world_loc_delta_link(World* w, uint16_t d) {
    world_loc_log(w, w->loc_deltas[d].tile, 1, 1, 0);
    WorldZone* z = world_zone_get(w, world_tile_zone(w->s, w->loc_deltas[d].tile));
    w->loc_deltas[d].next = z->loc_head;
    z->loc_head = d;
}

static inline void world_loc_delta_unlink(World* w, uint16_t d) {
    world_loc_log(w, w->loc_deltas[d].tile, 1, 1, 0);
    uint32_t zone = world_tile_zone(w->s, w->loc_deltas[d].tile);
    WorldZone* z = world_zone_find(w, zone);
    uint16_t* link = &z->loc_head;
    while (*link != d) link = &w->loc_deltas[*link].next;
    *link = w->loc_deltas[d].next;
    world_zone_release(w, zone);
}

/** Two placements collide identically (same tile, shape_angle and collision fields of their defs): swapping one for the
    other leaves the collision map, and every route cache keyed on it, untouched (a tree and its stump, a rock and its
    empty rock). */
static inline int world_loc_same_collision(const OsrsWorldStatic* s, uint32_t tile_a, uint16_t def_a, uint8_t sa_a, uint32_t tile_b, uint16_t def_b, uint8_t sa_b) {
    if (def_a == WORLD_NONE16 || def_b == WORLD_NONE16 || tile_a != tile_b || sa_a != sa_b) return 0;
    const OsrsWorldLocDef *a = &s->loc_defs[def_a], *b = &s->loc_defs[def_b];
    uint8_t mask = OSRS_WORLD_LOC_BLOCK_RANGE | OSRS_WORLD_LOC_BREAK_ROUTE;
    return a->size_x == b->size_x && a->size_y == b->size_y && a->blockwalk == b->blockwalk && (a->flags & mask) == (b->flags & mask);
}

static inline void world_loc_revert(World* w, uint16_t d) {
    if (d >= w->loc_delta_used || w->loc_deltas[d].tile == WORLD_NONE32)
        world_abort("world_loc_revert: invalid or already-reverted loc delta");
    WorldLocDelta* l = &w->loc_deltas[d];
    const OsrsWorldLoc* hs = l->hidden != WORLD_NONE32 ? &w->s->locs[l->hidden] : NULL;
    int same = hs && world_loc_same_collision(w->s, l->tile, l->def, l->shape_angle, l->hidden_tile, hs->def, hs->shape_angle);
    uint32_t tile = l->tile;
    uint16_t def = l->def;
    uint8_t shape_angle = l->shape_angle;
    world_loc_delta_unlink(w, d);
    if (hs) {
        w->loc_hidden[l->hidden >> 6] &= ~(1ull << (l->hidden & 63));
        world_loc_log(w, l->hidden_tile, 1, 1, 0);
    }
    l->tile = WORLD_NONE32;
    l->gen++;
    l->next = w->loc_delta_free;
    w->loc_delta_free = d;
    if (same) return;
    if (def != WORLD_NONE16) world_collision_refresh(w, tile, def, shape_angle);
    if (hs) world_collision_refresh(w, l->hidden_tile, hs->def, hs->shape_angle);
}

static inline uint16_t world_loc_delta_alloc(World* w) {
    if (w->loc_delta_free != WORLD_NONE16) {
        uint16_t d = w->loc_delta_free;
        w->loc_delta_free = w->loc_deltas[d].next;
        return d;
    }
    if (w->loc_delta_used == w->loc_delta_cap) {
        if (w->loc_delta_cap >= w->loc_delta_max) world_abort("loc delta pool full");
        uint32_t ncap = (uint32_t)w->loc_delta_cap * 2;
        if (ncap > w->loc_delta_max) ncap = w->loc_delta_max;
        WorldLocDelta* p = (WorldLocDelta*)realloc(w->loc_deltas, (size_t)ncap * sizeof(WorldLocDelta));
        if (!p) world_abort("loc delta pool grow failed");
        memset(p + w->loc_delta_cap, 0, (size_t)(ncap - w->loc_delta_cap) * sizeof(WorldLocDelta));
        w->loc_deltas = p;
        w->loc_delta_cap = (uint16_t)ncap;
    }
    uint16_t d = w->loc_delta_used++;
    w->loc_deltas[d] = (WorldLocDelta){.tile = WORLD_NONE32};
    return d;
}

/** Replaces the live loc src by def at tile with shape_angle (def WORLD_NONE16 deletes it) for revert_ticks ticks
    (0 = until changed again). Changing a delta back to the static loc it hides reverts it at once. */
static inline void world_loc_change(World* w, uint32_t src, uint16_t def, uint32_t tile, uint8_t shape_angle, uint32_t revert_ticks) {
    uint16_t d, was_def;
    uint32_t was_tile;
    uint8_t was_sa;
    int same;
    if (src & WORLD_LOC_DELTA_BIT) {
        d = (uint16_t)(src & ~WORLD_LOC_DELTA_BIT);
        WorldLocDelta* l = &w->loc_deltas[d];
        if (l->hidden != WORLD_NONE32 && l->hidden_tile == tile && w->s->locs[l->hidden].def == def &&
            w->s->locs[l->hidden].shape_angle == shape_angle) {
            world_loc_revert(w, d);
            return;
        }
        same = world_loc_same_collision(w->s, l->tile, l->def, l->shape_angle, tile, def, shape_angle);
        was_tile = l->tile, was_def = l->def, was_sa = l->shape_angle;
        world_loc_delta_unlink(w, d);
        l->gen++;
    } else {
        d = world_loc_delta_alloc(w);
        WorldLocDelta* l = &w->loc_deltas[d];
        const OsrsWorldLoc* s = &w->s->locs[src];
        w->loc_hidden[src >> 6] |= 1ull << (src & 63);
        l->hidden = src;
        l->hidden_tile = world_zone_tile_packed(w->s, world_static_loc_zone(w->s, src), s->tile);
        world_loc_log(w, l->hidden_tile, 1, 1, 0);
        same = world_loc_same_collision(w->s, l->hidden_tile, s->def, s->shape_angle, tile, def, shape_angle);
        was_tile = l->hidden_tile, was_def = s->def, was_sa = s->shape_angle;
    }
    WorldLocDelta* l = &w->loc_deltas[d];
    l->tile = tile, l->def = def, l->shape_angle = shape_angle;
    l->revert_tick = revert_ticks ? w->tick + revert_ticks : 0;
    world_loc_delta_link(w, d);
    if (!same && was_def != WORLD_NONE16) world_collision_refresh(w, was_tile, was_def, was_sa);
    if (!same && def != WORLD_NONE16) world_collision_refresh(w, tile, def, shape_angle);
    if (revert_ticks) world_event_push(w, l->revert_tick, WORLD_EVENT_LOC_REVERT, d, l->gen);
}

/** Adds def at tile for revert_ticks (0 = until changed again) where no static loc is replaced: the revert deletes it.
    Returns its src. */
static inline uint32_t world_loc_add(World* w, uint16_t def, uint32_t tile, uint8_t shape_angle, uint32_t revert_ticks) {
    uint16_t d = world_loc_delta_alloc(w);
    WorldLocDelta* l = &w->loc_deltas[d];
    l->hidden = WORLD_NONE32;
    l->tile = tile, l->def = def, l->shape_angle = shape_angle;
    l->revert_tick = revert_ticks ? w->tick + revert_ticks : 0;
    world_loc_delta_link(w, d);
    world_collision_refresh(w, tile, def, shape_angle);
    if (revert_ticks) world_event_push(w, l->revert_tick, WORLD_EVENT_LOC_REVERT, d, l->gen);
    return WORLD_LOC_DELTA_BIT | d;
}

/** A delta placement whose collision its owner composes (house squares, world_construction.h): linked and logged, no collision
    rebuild, no revert. Returns the delta index. */
static inline uint16_t world_loc_put(World* w, uint16_t def, uint32_t tile, uint8_t shape_angle) {
    uint16_t d = world_loc_delta_alloc(w);
    WorldLocDelta* l = &w->loc_deltas[d];
    l->hidden = WORLD_NONE32, l->revert_tick = 0;
    l->tile = tile, l->def = def, l->shape_angle = shape_angle;
    world_loc_delta_link(w, d);
    return d;
}

/** Removes a world_loc_put delta (no collision rebuild). */
static inline void world_loc_drop(World* w, uint16_t d) {
    WorldLocDelta* l = &w->loc_deltas[d];
    world_loc_delta_unlink(w, d);
    l->tile = WORLD_NONE32;
    l->gen++;
    l->next = w->loc_delta_free;
    w->loc_delta_free = d;
}

/* ---- ground objs ---- */

static inline int world_obj_visible(const World* w, const WorldObj* o, uint32_t agent) {
    return o->owner == agent || w->tick >= o->public_tick;
}

/** Every ground obj that joins or leaves a zone list bumps obj_clock and logs its packed tile: obj_log[clock % WORLD_OBJ_LOG]. Count,
    despawn and gen changes of a listed obj are not logged. */
static inline void world_obj_logged(World* w, uint32_t tile) { w->obj_log[++w->obj_clock & (WORLD_OBJ_LOG - 1)] = tile; }

/* Only tile and obj are stable: a pile can turn public or lose its owner without being relinked. */
static inline uint16_t* world_obj_bucket(const World* w, uint32_t tile, uint16_t obj) {
    uint32_t hash = (uint32_t)world_mix64((uint64_t)tile << 16 | obj);
    return &w->obj_index[((uint64_t)hash * w->obj_cap) >> 32].head;
}

static inline void world_obj_index_link(World* w, uint16_t i) {
    uint16_t* head = world_obj_bucket(w, w->objs[i].tile, w->objs[i].obj);
    w->obj_index[i].prev = WORLD_NONE16;
    w->obj_index[i].next = *head;
    if (*head != WORLD_NONE16) w->obj_index[*head].prev = i;
    *head = i;
}

static inline void world_obj_index_grow(World* w) {
    WorldObjIndex* p = (WorldObjIndex*)realloc(w->obj_index, (size_t)w->obj_cap * sizeof(WorldObjIndex));
    if (!p) world_abort("ground obj index allocation failed");
    w->obj_index = p;
    for (uint16_t i = 0; i < w->obj_cap; i++) p[i].head = WORLD_NONE16;
    /* Growth only happens with no free slots. Prepend from each zone's tail so reused slots
       keep their newest-first order for every (tile, obj) pair. */
    for (uint16_t i = 0; i < w->obj_used; i++) {
        if (w->objs[i].next != WORLD_NONE16) continue;
        for (uint16_t j = i; j != WORLD_NONE16; j = p[j].zone_prev) world_obj_index_link(w, j);
    }
}

static inline void world_obj_link(World* w, uint16_t i) {
    WorldObj* o = &w->objs[i];
    WorldZone* z = world_zone_get(w, world_tile_zone(w->s, o->tile));
    w->obj_index[i].zone_prev = WORLD_NONE16;
    o->next = z->obj_head;
    if (o->next != WORLD_NONE16) w->obj_index[o->next].zone_prev = i;
    z->obj_head = i;
    world_obj_index_link(w, i);
    world_obj_logged(w, o->tile);
}

static inline void world_obj_unlink(World* w, uint16_t i) {
    WorldObj* o = &w->objs[i];
    const WorldObjIndex* p = &w->obj_index[i];
    world_obj_logged(w, o->tile);
    if (p->prev == WORLD_NONE16) *world_obj_bucket(w, o->tile, o->obj) = p->next;
    else w->obj_index[p->prev].next = p->next;
    if (p->next != WORLD_NONE16) w->obj_index[p->next].prev = p->prev;
    if (p->zone_prev == WORLD_NONE16) {
        WorldZone* z = world_zone_find(w, world_tile_zone(w->s, o->tile));
        z->obj_head = o->next;
        if (o->next == WORLD_NONE16) world_zone_release_at(w, (uint32_t)(z - w->zones));
    } else {
        w->objs[p->zone_prev].next = o->next;
    }
    if (o->next != WORLD_NONE16) w->obj_index[o->next].zone_prev = p->zone_prev;
    if (o->drop_by) {
        free(o->drop_by);
        o->drop_by = NULL;
    }
    o->dropped = 0;
    o->obj = OSRS_OBJ_NONE;
    o->gen++;
    o->next = w->obj_free;
    w->obj_free = i;
}

/** Removes ground obj i; a map spawn comes back respawn_ticks later (LostCity obj_takeitem: removeObj(obj, respawnrate)). */
static inline void world_obj_remove(World* w, uint16_t i) {
    uint16_t sp = w->objs[i].spawn;
    world_obj_unlink(w, i);
    if (sp == WORLD_NONE16) return;
    w->obj_spawn_live[sp] = WORLD_NONE16;
    w->obj_spawn_back[sp] = w->tick + w->s->obj_spawns[sp].respawn_ticks;
    world_event_push(w, w->obj_spawn_back[sp], WORLD_EVENT_OBJ_RESPAWN, sp, 0);
}

static inline uint16_t world_obj_slot(World* w) {
    if (w->obj_free != WORLD_NONE16) {
        uint16_t i = w->obj_free;
        w->obj_free = w->objs[i].next;
        return i;
    }
    if (w->obj_used == w->obj_cap) {
        if (w->obj_cap >= w->obj_max) world_abort("ground obj pool full");
        uint32_t ncap = (uint32_t)w->obj_cap * 2;
        if (ncap > w->obj_max) ncap = w->obj_max;
        WorldObj* p = (WorldObj*)realloc(w->objs, (size_t)ncap * sizeof(WorldObj));
        if (!p) world_abort("ground obj pool grow failed");
        memset(p + w->obj_cap, 0, (size_t)(ncap - w->obj_cap) * sizeof(WorldObj));
        w->objs = p;
        w->obj_cap = (uint16_t)ncap;
        world_obj_index_grow(w);
    }
    uint16_t i = w->obj_used++;
    w->objs[i] = (WorldObj){.obj = OSRS_OBJ_NONE};
    return i;
}

/** Puts map spawn sp on the ground: public, never despawns, never joins a stack. */
static inline void world_obj_spawn_place(World* w, uint32_t sp) {
    const OsrsWorldObjSpawn* s = &w->s->obj_spawns[sp];
    uint16_t i = world_obj_slot(w);
    WorldObj* o = &w->objs[i];
    *o = (WorldObj){.tile = s->tile, .count = s->count, .public_tick = 0, .despawn_tick = WORLD_NONE32, .owner = WORLD_NO_OWNER,
                    .obj = s->obj, .gen = (uint16_t)(o->gen + 1), .spawn = (uint16_t)sp};
    world_obj_link(w, i);
    w->obj_spawn_live[sp] = i;
}

/* NPC loot (rsmod/LostCity lootdrop_duration): tradeables reveal at 100 ticks, everything despawns at 200. */
#define WORLD_LOOT_REVEAL_TICKS 100u
#define WORLD_LOOT_DESPAWN_TICKS 200u

/** Puts count of obj on tile. owner WORLD_NO_OWNER = public. public_delay WORLD_NONE32 = never public. A stackable
    joins a stack of the same obj and owner on the tile (LostCity World.addObj) and refreshes its despawn. Returns the slot. */
static inline uint16_t world_obj_add(World* w, uint16_t obj, uint32_t count, uint32_t tile, uint32_t owner, uint32_t public_delay, uint32_t despawn_delay) {
    uint32_t new_public_tick = public_delay == WORLD_NONE32 ? WORLD_NONE32 : w->tick + public_delay;
    int new_is_public = (owner == WORLD_NO_OWNER) || (new_public_tick <= w->tick);
    if (osrs_obj_has(obj, OSRS_OBJ_STACKABLE))
        for (uint16_t i = *world_obj_bucket(w, tile, obj); i != WORLD_NONE16; i = w->obj_index[i].next) {
            WorldObj* o = &w->objs[i];
            if (o->tile != tile || o->obj != obj || o->spawn != WORLD_NONE16 || count > OSRS_OBJ_STACK_LIMIT - o->count) continue;
            int o_is_public = (o->owner == WORLD_NO_OWNER) || (o->public_tick <= w->tick);
            if (new_is_public != o_is_public) continue;
            if (!new_is_public && o->owner != owner) continue;
            o->count += count;
            if (!new_is_public && new_public_tick > o->public_tick) o->public_tick = new_public_tick;
            uint32_t next_despawn = w->tick + despawn_delay;
            if (next_despawn > o->despawn_tick) {
                o->despawn_tick = next_despawn;
                world_event_push(w, o->despawn_tick, WORLD_EVENT_OBJ_DESPAWN, i, o->gen);
            }
            return i;
        }
    uint16_t i = world_obj_slot(w);
    WorldObj* o = &w->objs[i];
    uint16_t gen = (uint16_t)(o->gen + 1);
    *o = (WorldObj){
        .tile = tile, .count = count,
        .public_tick = new_public_tick,
        .despawn_tick = w->tick + despawn_delay,
        .owner = owner,
        .obj = obj, .gen = gen, .spawn = WORLD_NONE16,
    };
    world_obj_link(w, i);
    world_event_push(w, o->despawn_tick, WORLD_EVENT_OBJ_DESPAWN, i, gen);
    return i;
}

/** First obj of id on tile that agent can see, or WORLD_NONE16. */
static inline uint16_t world_obj_find(const World* w, uint32_t tile, uint16_t obj, uint32_t agent) {
    for (uint16_t i = *world_obj_bucket(w, tile, obj); i != WORLD_NONE16; i = w->obj_index[i].next) {
        const WorldObj* o = &w->objs[i];
        if (o->tile == tile && o->obj == obj && world_obj_visible(w, o, agent)) return i;
    }
    return WORLD_NONE16;
}

static inline void world_npc_change_type(World* w, uint32_t i, uint16_t type, uint32_t ticks);

/** Npc i shows type, with that type's quest hook flags. */
static inline void world_npc_show(World* w, uint32_t i, uint16_t type) {
    w->npc_type[i] = type;
    w->npcs[i].flags = (uint8_t)((w->npcs[i].flags & ~(WORLD_NPC_QUEST_HIT | WORLD_NPC_QUEST_DEATH | WORLD_NPC_QUEST_KILLS)) | world_npc_quest_hooks(type));
}

static inline void world_events_fire(World* w) {
    uint32_t slot = w->tick & (WORLD_WHEEL_SLOTS - 1);
    uint32_t due = WORLD_NONE32;
    for (uint32_t* link = &w->wheel[slot]; *link != WORLD_NONE32;) {
        WorldEvent* e = &w->events[*link];
        if (e->due != w->tick) {
            link = &e->next;
            continue;
        }
        uint32_t i = *link;
        *link = e->next;
        e->next = due;
        due = i;
    }
    while (due != WORLD_NONE32) {
        uint32_t i = due;
        WorldEvent e = w->events[i];
        due = e.next;
        w->events[i].next = w->event_free;
        w->event_free = i;
        if (e.kind == WORLD_EVENT_LOC_REVERT) {
            WorldLocDelta* l = &w->loc_deltas[e.handle];
            if (l->tile != WORLD_NONE32 && l->gen == e.gen) world_loc_revert(w, (uint16_t)e.handle);
        } else if (e.kind == WORLD_EVENT_NPC_REVERT) {
            const OsrsQuestCycle* cy = world_npc_cycle(w->npc_type[e.handle]);
            if (w->npc_revert[e.handle] == w->tick && cy && world_npc_active(w, e.handle)) world_npc_change_type(w, e.handle, cy->next, cy->ticks);
            else if (w->npc_revert[e.handle] == w->tick) {
                w->npcs[e.handle].flags &= (uint8_t)~WORLD_NPC_CHANGED;
                world_npc_show(w, e.handle, world_npc_spawn(w, e.handle)->npc);
            }
        } else if (e.kind == WORLD_EVENT_OBJ_RESPAWN) {
            const WorldZone* z = world_zone_find(w, world_tile_zone(w->s, w->s->obj_spawns[e.handle].tile));
            if (w->obj_spawn_back[e.handle] == w->tick && w->obj_spawn_live[e.handle] == WORLD_NONE16 && z && z->watchers)
                world_obj_spawn_place(w, e.handle);
        } else {
            WorldObj* o = &w->objs[e.handle];
            if (o->obj != OSRS_OBJ_NONE && o->gen == e.gen && o->despawn_tick == w->tick) world_obj_remove(w, (uint16_t)e.handle);
        }
    }
}

/* ---- occupancy, kept outside collision ---- */

/** Sets or clears a footprint's occupancy bits. A toggle, as LostCity's occupancy flags: entities stacked on a tile share
    one bit, the first to leave clears it, and clearing a clear tile does nothing. */
static inline void world_occupy(World* w, uint32_t x, uint32_t y, uint32_t plane, uint32_t size, int npc, int on) {
    for (uint32_t i = 0; i < size; i++)
        for (uint32_t j = 0; j < size; j++) {
            uint32_t zone = osrs_world_zone(w->s, x + i, y + j, plane);
            uint64_t bit = 1ull << osrs_world_zone_tile(x + i, y + j);
            if (on) {
                WorldZone* z = world_zone_get(w, zone);
                *(npc ? &z->occ_npc : &z->occ_player) |= bit;
            } else {
                WorldZone* z = world_zone_find(w, zone);
                if (!z) continue;
                *(npc ? &z->occ_npc : &z->occ_player) &= ~bit;
                if (!z->watchers && !(z->occ_npc | z->occ_player)) world_zone_release_at(w, (uint32_t)(z - w->zones));
            }
        }
}

static inline int world_occupied(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    const WorldZone* z = world_zone_find(w, osrs_world_zone(w->s, x, y, plane));
    return z && ((z->occ_npc | z->occ_player) >> osrs_world_zone_tile(x, y) & 1);
}

/* ---- NPC dormancy: an NPC ticks while an agent watches its spawn zone (within WORLD_WATCH_ZONES zones of it) ---- */

/** The npc type i shows now: its spawn's, or the one content changed it to (world_npc_change_type). */
static inline uint16_t world_npc_type(const World* w, uint32_t i) { return w->npc_type[i]; }

/** rsmod npcChangeType: npc i shows type for ticks, then its spawn's type again (a live one in an OsrsQuestCycle the cycle's next type). */
static inline void world_npc_change_type(World* w, uint32_t i, uint16_t type, uint32_t ticks) {
    w->npcs[i].flags |= WORLD_NPC_CHANGED;
    world_npc_show(w, i, type);
    w->npc_revert[i] = w->tick + ticks;
    world_event_push(w, w->npc_revert[i], WORLD_EVENT_NPC_REVERT, i, 0);
}

/** The agent an owned slot belongs to, WORLD_NO_AGENT for a static spawn or a free slot. */
static inline uint32_t world_npc_owner(const World* w, uint32_t i) {
    return i < w->s->npc_spawn_count ? WORLD_NO_AGENT : w->owned_by[i - w->s->npc_spawn_count];
}

/** O(1) boss/raid/minigame subsystem tag for npc_idx (WBOSS_NONE for static spawns or non-boss owned slots). */
static inline uint8_t world_boss_owned_kind(const World* w, uint32_t npc_idx) {
    uint32_t k = npc_idx - w->s->npc_spawn_count;
    return k < w->owned_cap ? w->owned_kind[k] : (uint8_t)WBOSS_NONE;
}

/** Whether agent may click or attack npc i: static spawns are everyone's, owned ones their owner's (except Corporeal Beast's core). */
static inline int world_npc_for(const World* w, uint32_t i, uint32_t agent) {
    uint32_t owner = world_npc_owner(w, i);
    return owner == WORLD_NO_AGENT || owner == agent || i == w->combat.corp_core.npc;
}


static inline uint32_t world_npc_region_rev(const World* w, const WorldNpc* n) {
    return w->region_rev[osrs_world_zone(w->s, n->x, n->y, n->plane) >> 6];
}

/* ---- roaming: a static npc ticks while an agent watches its spawn zone, so one standing out of that zone's watch reach (more than
   WORLD_WATCH_ZONES zones from it, or on another plane) is listed in World.roam (World.npc_roam its bit) and ticks while its own zone
   or its spawn zone is watched (world_npc_roam_tick). ---- */

static inline int world_npc_roams(const World* w, uint32_t i) { return (int)(w->npc_roam[i >> 6] >> (i & 63) & 1); }

/** Whether static npc i stands out of its spawn zone's watch reach. */
static inline int world_npc_far(const World* w, uint32_t i) {
    const WorldNpc* n = &w->npcs[i];
    uint32_t t = w->s->npc_spawns[i].tile;
    int dx = (int)(n->x >> 3) - (int)(osrs_world_tile_x(t) >> 3), dy = (int)(n->y >> 3) - (int)(osrs_world_tile_y(t) >> 3);
    return n->plane != osrs_world_tile_plane(t) || abs(dx) > WORLD_WATCH_ZONES || abs(dy) > WORLD_WATCH_ZONES;
}

/** Lists static npc i once it stands out of reach; every move of a static npc across zones calls it (world_npc_roam_tick unlists). */
static inline void world_npc_roam_check(World* w, uint32_t i) {
    if (i >= w->s->npc_spawn_count || world_npc_roams(w, i) || !world_npc_far(w, i)) return;
    if (w->roam_n == WORLD_ROAM_CAP) world_abort("roaming npc list full");
    w->npc_roam[i >> 6] |= 1ull << (i & 63);
    w->roam[w->roam_n++] = i;
}

static inline void world_npc_place(World* w, uint32_t i, uint32_t tile) {
    WorldNpc* n = &w->npcs[i];
    n->x = n->dest_x = (uint16_t)osrs_world_tile_x(tile);
    n->y = n->dest_y = (uint16_t)osrs_world_tile_y(tile);
    n->plane = (uint8_t)osrs_world_tile_plane(tile);
    world_npc_roam_check(w, i);
    world_npc_turn_wake(w, i);
}

/** Ticks until the next successful 1-in-8 wander roll, a geometric draw: the first zero 3-bit group of counter draws. */
static inline uint32_t world_npc_roll_gap(uint64_t seed, uint32_t tick, uint32_t npc) {
    uint32_t gap = 1;
    for (uint32_t draw = 0;; draw++, gap += 21) {
        uint64_t r = world_rng(seed, tick, WORLD_ENTITY_NPC | npc, WORLD_RNG_NPC_WANDER + (draw << 8));
        uint64_t m = ~(r | (r >> 1) | (r >> 2)) & 0111111111111111111111ull;
        if (m) return gap + (uint32_t)__builtin_ctzll(m) / 3u;
    }
}

/** Return long sleepers home, except pending deaths: the next combat turn settles them where they fell. */
static inline void world_npc_wake(World* w, uint32_t i) {
    WorldNpc* n = &w->npcs[i];
    world_npc_active_set(w, i);
    world_npc_turn_wake(w, i);
    if (n->mode == WORLD_NPC_DEAD) return;
    n->next_roll = w->tick + world_npc_roll_gap(w->seed, w->tick, i);
    uint32_t slept = w->tick - n->dormant_since;
    if (slept >= WORLD_NPC_WAKE_HOME_TICKS && n->mode != WORLD_NPC_DYING) {
        world_npc_place(w, i, world_npc_spawn(w, i)->tile);
        n->mode = WORLD_NPC_WANDER;
        n->last_move = w->tick;
    } else {
        n->last_move += slept;
    }
    world_occupy(w, n->x, n->y, n->plane, n->size, 1, 1);
}

/** Static npc i stops ticking where it stands. */
static inline void world_npc_sleep(World* w, uint32_t i) {
    WorldNpc* n = &w->npcs[i];
    world_npc_active_clear(w, i);
    world_npc_turn_stop(w, i);
    n->dormant_since = w->tick;
    if (n->mode != WORLD_NPC_DEAD) world_occupy(w, n->x, n->y, n->plane, n->size, 1, 0);
}

static inline int world_zone_watched(const World* w, uint32_t zone) {
    const WorldZone* z = world_zone_find(w, zone);
    return z && z->watchers;
}

/** Each listed npc ticks while its own zone or its spawn zone is watched (waking one that slept long sends it home). One back in reach
    whose ticking then matches its spawn zone's watch leaves the list, to the spawn zone's watch again. */
static inline void world_npc_roam_tick(World* w) {
    for (uint32_t k = 0; k < w->roam_n;) {
        uint32_t i = w->roam[k];
        const WorldNpc* n = &w->npcs[i];
        uint32_t t = w->s->npc_spawns[i].tile;
        int home = world_zone_watched(w, osrs_world_zone(w->s, osrs_world_tile_x(t), osrs_world_tile_y(t), osrs_world_tile_plane(t)));
        int want = home || world_zone_watched(w, osrs_world_zone(w->s, n->x, n->y, n->plane));
        if (want && !world_npc_active(w, i)) world_npc_wake(w, i);
        if (!want && world_npc_active(w, i)) world_npc_sleep(w, i);
        if (world_npc_far(w, i) || want != home) {
            k++;
            continue;
        }
        w->npc_roam[i >> 6] &= ~(1ull << (i & 63));
        memmove(&w->roam[k], &w->roam[k + 1], (w->roam_n - k - 1) * sizeof(uint32_t));
        w->roam_n--;
    }
}

static inline void world_zone_watch(World* w, uint32_t zone, int delta) {
    if (zone >> 8 == OSRS_WORLD_VOID_SLOT) return;
    WorldZone* z = delta > 0 ? world_zone_get(w, zone) : world_zone_find(w, zone);
    uint32_t before = z->watchers;
    z->watchers = (uint32_t)((int64_t)before + delta);
    int wake = !before, sleep = !z->watchers;
    int untouched = 1;
    if (wake || sleep) {
        uint32_t ob = w->s->zone_obj_begin[zone], oe = w->s->zone_obj_begin[zone + 1];
        if (ob < oe) {
            untouched = 0;
            for (uint32_t i = ob; i < oe; i++) {
                if (wake && w->obj_spawn_back[i] <= w->tick) world_obj_spawn_place(w, i);
                if (sleep && w->obj_spawn_live[i] != WORLD_NONE16) {
                    world_obj_unlink(w, w->obj_spawn_live[i]);
                    w->obj_spawn_live[i] = WORLD_NONE16;
                }
            }
        }
        uint32_t begin = w->s->zone_npc_begin[zone], end = w->s->zone_npc_begin[zone + 1];
        if (begin < end) {
            untouched = 0;
            for (uint32_t i = begin; i < end; i++) {
                if (world_npc_roams(w, i)) continue;
                if (wake) world_npc_wake(w, i);
                else world_npc_sleep(w, i);
            }
        }
    }
    if (sleep) {
        if (untouched) world_zone_release_at(w, (uint32_t)(z - w->zones));
        else world_zone_release(w, zone);
    }
}

static inline void world_watch_box(uint16_t box[4], uint32_t x, uint32_t y) {
    uint32_t zx = x >> 3, zy = y >> 3;
    box[0] = (uint16_t)(zx - WORLD_WATCH_ZONES);
    box[1] = (uint16_t)(zy - WORLD_WATCH_ZONES);
    box[2] = (uint16_t)(zx + WORLD_WATCH_ZONES);
    box[3] = (uint16_t)(zy + WORLD_WATCH_ZONES);
}

static inline int world_watch_box_has(const uint16_t box[4], uint32_t zx, uint32_t zy) {
    return zx >= box[0] && zx <= box[2] && zy >= box[1] && zy <= box[3];
}

static inline int world_watch_boxes_overlap(const uint16_t a[4], const uint16_t b[4]) {
    return a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
}

/* Overlapping equal-size boxes leave at most one strip per axis. Visit full columns first,
   then rows across the shared x range so the corners count once. All ends are exclusive. */
typedef struct {
    uint32_t col, col_end, row, row_end, shared_x, shared_x_end;
} WorldWatchStrips;

static inline WorldWatchStrips world_watch_strips(const uint16_t box[4], const uint16_t other[4]) {
    WorldWatchStrips s = {
        box[0] < other[0] ? box[0] : other[2] + 1u, box[2] > other[2] ? box[2] + 1u : other[0],
        box[1] < other[1] ? box[1] : other[3] + 1u, box[3] > other[3] ? box[3] + 1u : other[1],
        box[0] > other[0] ? box[0] : other[0], (box[2] < other[2] ? box[2] : other[2]) + 1u,
    };
    return s;
}

static inline void world_watch_apply_strips(World* w, const uint16_t box[4], const uint16_t other[4], uint8_t plane, int delta) {
    WorldWatchStrips s = world_watch_strips(box, other);
    for (uint32_t x = s.col; x < s.col_end; x++)
        for (uint32_t y = box[1]; y <= box[3]; y++) world_zone_watch(w, osrs_world_zone(w->s, x << 3, y << 3, plane), delta);
    for (uint32_t y = s.row; y < s.row_end; y++)
        for (uint32_t x = s.shared_x; x < s.shared_x_end; x++) world_zone_watch(w, osrs_world_zone(w->s, x << 3, y << 3, plane), delta);
}

/** Keeps the agent's watched zones (Chebyshev WORLD_WATCH_ZONES zones around its own, its plane) in the refcounts:
    only the zones entering and leaving the box change. */
static inline void world_agent_watch(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    uint16_t box[4];
    world_watch_box(box, (uint32_t)a->p.x, (uint32_t)a->p.y);
    const uint16_t* old = a->watch_box;
    int same_plane = a->watch_plane == a->plane;
    if (same_plane && !memcmp(box, old, sizeof(box))) return;
    if (same_plane && world_watch_boxes_overlap(box, old)) {
        world_watch_apply_strips(w, box, old, a->plane, 1);
        world_watch_apply_strips(w, old, box, a->plane, -1);
    } else {
        for (uint32_t x = box[0]; x <= box[2]; x++)
            for (uint32_t y = box[1]; y <= box[3]; y++) world_zone_watch(w, osrs_world_zone(w->s, x << 3, y << 3, a->plane), 1);
        for (uint32_t x = old[0]; x <= old[2]; x++)
            for (uint32_t y = old[1]; y <= old[3]; y++) world_zone_watch(w, osrs_world_zone(w->s, x << 3, y << 3, a->watch_plane), -1);
    }
    memcpy(a->watch_box, box, sizeof(box));
    a->watch_plane = a->plane;
}

/** Telemetry: closes the agent's open region visit into region_logs when it stands in another region. */
static inline void world_tally_region(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    WorldTally* y = &w->tally[agent];
    uint32_t slot = w->s->region_slot[((uint32_t)a->p.x >> 6 & 0xFF) << 8 | ((uint32_t)a->p.y >> 6 & 0xFF)];
    if (slot == y->slot) return;
    world_region_log_add(&w->region_logs[agent], y->slot, w->tick - y->slot_since);
    y->slot = slot, y->slot_since = w->tick;
}

static inline uint8_t world_gwd_mask_at(uint32_t x, uint32_t y, uint32_t plane) {
    if (__builtin_expect(!(y >= 5258 && y <= 5369 && x >= 2824 && x <= 2936), 1)) return 0;
    uint8_t gm = 0;
    if (plane == 0 && x >= 2889 && x <= 2907 && y >= 5258 && y <= 5275) gm |= 1u;
    if (plane == 2) {
        if (x >= 2864 && x <= 2876 && y >= 5351 && y <= 5369) gm |= 2u;
        if (x >= 2918 && x <= 2936 && y >= 5318 && y <= 5331) gm |= 4u;
        if (x >= 2824 && x <= 2842 && y >= 5296 && y <= 5308) gm |= 8u;
    }
    return gm;
}

static inline void world_agent_hunt_sync(World* w, uint32_t k) {
    const WorldAgent* a = &w->agents[k];
    WorldHuntPos* hp = &w->combat.hunt_pos[k];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) {
        uint32_t prev = hp->tile;
        *hp = (WorldHuntPos){WORLD_NONE32, 0, WORLD_HUNT_NOWHERE, a->p.y};
        if (__builtin_expect(w->hunt_gwd_mask != 0, 0) && w->combat.hunt_gwd_agent[k]) {
            uint8_t og = w->combat.hunt_gwd_agent[k];
            w->combat.hunt_gwd_agent[k] = 0;
            uint8_t mask = 0;
            for (int r = 0; r < 4; r++) {
                if (og & (1u << r)) w->combat.hunt_gwd_count[r]--;
                if (w->combat.hunt_gwd_count[r]) mask |= (uint8_t)(1u << r);
            }
            w->hunt_gwd_mask = mask;
        }
        if (w->combat.hunt_cell_key) {
            if (prev != WORLD_NONE32) w->combat.hunt_dirty = 1;
        } else if (w->hunt_tag[k] != WORLD_NONE32) {
            w->hunt_tag[k] = WORLD_NONE32;
            w->combat.hunt_dirty = 1;
        }
        return;
    }
    uint32_t x = (uint32_t)a->p.x, y = (uint32_t)a->p.y, plane = a->plane;
    uint32_t tile = osrs_world_pack_tile(x, y, plane);
    uint32_t prev = hp->tile;
    if (tile == prev) return;
    *hp = (WorldHuntPos){tile, osrs_world_area(w->s, x, y, plane), (int32_t)(x | plane << 15), (int32_t)y};
    uint8_t ng = world_gwd_mask_at(x, y, plane);
    if (__builtin_expect((ng | w->hunt_gwd_mask) != 0, 0)) {
        uint8_t og = w->combat.hunt_gwd_agent[k];
        if (og != ng) {
            w->combat.hunt_gwd_agent[k] = ng;
            uint8_t mask = 0;
            for (int r = 0; r < 4; r++) {
                if (og & (1u << r)) w->combat.hunt_gwd_count[r]--;
                if (ng & (1u << r)) w->combat.hunt_gwd_count[r]++;
                if (w->combat.hunt_gwd_count[r]) mask |= (uint8_t)(1u << r);
            }
            w->hunt_gwd_mask = mask;
        }
    }
    if (w->combat.hunt_cell_key) {
        if (prev == WORLD_NONE32 || osrs_world_tile_plane(prev) != plane || (osrs_world_tile_x(prev) >> 3) != (x >> 3) ||
            (osrs_world_tile_y(prev) >> 3) != (y >> 3))
            w->combat.hunt_dirty = 1;
    } else {
        uint32_t tag = (plane << 22 | (x >> 3) << 11 | (y >> 3)) << 8;
        if (tag != w->hunt_tag[k]) {
            w->hunt_tag[k] = tag;
            w->combat.hunt_dirty = 1;
        }
    }
}

/** Moves agent to tile (spawn, teleport): occupancy and watched regions follow. */
static inline void world_agent_place(World* w, uint32_t agent, uint32_t x, uint32_t y, uint32_t plane) {
    WorldAgent* a = &w->agents[agent];
    if (a->placed) world_occupy(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane, 1, 0, 0);
    a->p.x = (int)x, a->p.y = (int)y, a->plane = (uint8_t)plane, a->placed = 1;
    a->follow_x = a->last_step_x = (uint16_t)(x - 1), a->follow_y = a->last_step_y = (uint16_t)y;
    a->route_n = a->route_i = 0;
    world_occupy(w, x, y, plane, 1, 0, 1);
    world_agent_watch(w, agent);
    world_tally_region(w, agent);
    world_agent_hunt_sync(w, agent);
}

static inline void world_agent_init_zeroed(WorldAgent* a, OsrsQuestVars* quest, WorldCombatQueues* queues, WorldAgentCold* cold) {
    a->quest = quest;
    a->c.q = queues;
    a->cold = cold;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) world_skill_set_level(&a->p, (OsrsSkill)s, s == OSRS_SKILL_HITPOINTS ? 10 : 1);
    osrs_obj_inv_clear(&a->inv);
    a->c.auto_retaliate = 1;
    a->c.pvp_with = WORLD_NO_AGENT;
    a->c.pvp_hitter = WORLD_NO_AGENT;
    a->c.aggr_npc = WORLD_NONE32;
    osrs_obj_worn_clear(&a->worn);
    a->ix.kind = WORLD_TARGET_NONE;
    a->queues_run_tick = WORLD_NONE32;
    a->p.run_energy = OSRS_RUN_ENERGY_FULL;
    a->p.special_energy = 100;
    a->c.spec_obj = OSRS_OBJ_NONE;
    a->watch_box[0] = a->watch_box[1] = 1;
    a->home_landed = WORLD_NONE32;
}

static inline void world_agent_init(WorldAgent* a) {
    OsrsQuestVars* qv = a->quest;
    WorldCombatQueues* cq = a->c.q;
    WorldAgentCold* cold = a->cold;
    if (qv && (qv->rev || qv->v[OSRS_QUEST_VARP_QP])) memset(qv, 0, sizeof(*qv));
    if (cq) memset(cq, 0, sizeof(*cq));
    if (cold) memset(cold, 0, sizeof(*cold));
    memset(a, 0, sizeof(*a));
    world_agent_init_zeroed(a, qv, cq, cold);
}

static inline int world_npc_melee_style(uint8_t styles) {
    return (styles & (OSRS_NPC_STYLE_STAB | OSRS_NPC_STYLE_SLASH | OSRS_NPC_STYLE_CRUSH | OSRS_NPC_STYLE_MELEE)) != 0;
}

/** Combat flags of a def: it attacks when its attack data is known (wiki max hit, attack speed, a typed style; cache-only
    rows and max hit 0 stay passive), it hunts when it also has an aggressive hunt mode with a range. */
static inline uint8_t world_npc_combat_flags(const OsrsNpcDef* d) {
    int attacks = !(d->flags & OSRS_NPC_CACHE_ONLY) && d->max_hit > 0 && d->attack_speed > 0 &&
                  (world_npc_melee_style(d->styles) || (d->styles & (OSRS_NPC_STYLE_MAGIC | OSRS_NPC_STYLE_RANGED)));
    int hunts = attacks && d->hunt_mode != OSRS_NPC_HUNT_NONE && d->hunt_range > 0;
    return (uint8_t)((attacks ? WORLD_NPC_CAN_ATTACK : 0) | (hunts ? WORLD_NPC_HUNTS : 0));
}

/** Combat def of a spawned npc type: its own, else (a quest multinpc base with no stats, Elvarg) its first view that has one. */
static inline uint16_t world_npc_spawn_def(uint32_t npc) {
    if (osrs_npc_has_def(npc)) return (uint16_t)osrs_npc_def_index(npc);
    for (int i = 0; i < OSRS_QUEST_MULTI_COUNT; i++) {
        const OsrsQuestMulti* m = &OSRS_QUEST_MULTIS[i];
        if (m->kind != OSRS_QUEST_MULTI_NPC || m->base != npc) continue;
        for (uint32_t j = 0; j < m->count; j++)
            if (osrs_npc_has_def(OSRS_QUEST_MULTI_TYPES[m->first + j])) return (uint16_t)osrs_npc_def_index(OSRS_QUEST_MULTI_TYPES[m->first + j]);
    }
    return WORLD_NONE16;
}

static inline void world_npc_spot_enable(World* w) {
    if (w->npc_spot) return;
    w->npc_spot = (WorldSpot*)calloc((size_t)(w->npc_count + 1) * WORLD_SPOT_SLOTS, sizeof(WorldSpot));
    if (!w->npc_spot) world_abort("world npc_spot allocation failed");
}

static inline void world_pvp_damage_add(World* w, uint32_t victim, uint32_t attacker, uint32_t points) {
    if (!points) return;
    if (!w->combat.pvp_damage) {
        uint32_t n = w->agent_count ? w->agent_count : 1;
        w->combat.pvp_damage = (WorldPvpDamage*)calloc(n, sizeof(WorldPvpDamage));
        if (!w->combat.pvp_damage) world_abort("world pvp_damage allocation failed");
    }
    world_pvp_dmg_add(&w->combat.pvp_damage[victim], attacker, points);
}

/* Both the static template and a newly placed spawn start with zeroed combat state. */
static inline void world_npc_spawn_stats(WorldNpc* n, WorldNpcCombat* c, uint16_t type) {
    c->def = world_npc_spawn_def(type);
    c->hp = c->def == WORLD_NONE16 ? 0 : OSRS_NPC_DEFS[c->def].hp;
    c->flags = c->def == WORLD_NONE16 ? 0 : world_npc_combat_flags(&OSRS_NPC_DEFS[c->def]);
    c->hero = WORLD_NONE16;
    c->target = c->aggr_agent = WORLD_NO_AGENT;
    n->size = c->def == WORLD_NONE16 ? WORLD_ENV_NPC[WORLD_ENV_NPC_ROW_OF_ID[type]].size : OSRS_NPC_DEFS[c->def].size;
}

/** Places npc i at its spawn tile with fresh combat state (a def when the npc type has one). */
static inline void world_npc_init(World* w, uint32_t i) {
    const OsrsWorldNpcSpawn* sp = world_npc_spawn(w, i);
    world_npc_place(w, i, sp->tile);
    w->npcs[i].flags &= (uint8_t)~(WORLD_NPC_CHANGED | WORLD_NPC_FROZEN);
    world_npc_show(w, i, sp->npc);
    w->npc_revert[i] = 0;
    if (w->npc_spot) memset(&w->npc_spot[i * WORLD_SPOT_SLOTS], 0, sizeof(WorldSpot) * WORLD_SPOT_SLOTS);
    WorldNpcCombat* c = &w->combat.npc[i];
    *c = (WorldNpcCombat){0};
    world_npc_spawn_stats(&w->npcs[i], c, sp->npc);
    world_npc_damaged_clear(w, i);
    if (c->flags & WORLD_NPC_HUNTS) world_npc_combat_activate(w, i);
    else w->npc_combat_active[i >> 6] &= ~(1ull << (i & 63));
}

/** A quest spawn for agent alone (SPAWN_OWNED): npc at tile in the first free owned slot, standing still, fighting agent from the
    tick it appears when its def attacks, hunting nobody, its OsrsQuestCycle started. Only agent can click or attack it; it leaves when it
    dies or the agent leaves it (world_npc_owned_lost). Returns its index. */
static inline uint32_t world_npc_spawn_owned(World* w, uint32_t agent, uint16_t npc, uint32_t tile) {
    uint32_t k = 0;
    while (k < w->owned_cap && w->owned_by[k] != WORLD_NO_AGENT) k++;
    if (k == w->owned_cap) world_abort("owned npc slots full");
    uint32_t i = w->s->npc_spawn_count + k;
    w->owned[k] = (OsrsWorldNpcSpawn){.tile = tile, .npc = npc};
    w->owned_by[k] = agent;
    w->owned_until[k] = WORLD_NONE32;
    w->owned_superior[k] = 0;
    w->owned_kind[k] = WBOSS_NONE;
    w->npcs[i] = (WorldNpc){.last_move = w->tick, .next_roll = WORLD_NONE32, .mode = WORLD_NPC_WANDER};
    world_npc_init(w, i);
    WorldNpcCombat* c = &w->combat.npc[i];
    c->flags &= (uint8_t)~WORLD_NPC_HUNTS;
    if (c->flags & WORLD_NPC_CAN_ATTACK) c->target = agent, w->npcs[i].mode = WORLD_NPC_COMBAT;
    world_npc_active_set(w, i);
    world_npc_combat_activate(w, i);
    world_occupy(w, w->npcs[i].x, w->npcs[i].y, w->npcs[i].plane, w->npcs[i].size, 1, 1);
    const OsrsQuestCycle* cy = world_npc_cycle(npc);
    if (cy) world_npc_change_type(w, i, npc, cy->ticks);
    return i;
}

/** An owned spawn whose owner is gone: not placed, dying, on another plane or more than WORLD_OWNED_LEASH tiles away (twice that for a
    quest spawn fighting its owner: 2009scape KamilBehavior, Kamil spawned at the far side of his 31-tile area attacks the player and
    stays); or one with an owned_until (a Slayer superior, WORLD_NONE32 for none) past it that nobody has hit. */
static inline int world_npc_owned_lost(const World* w, uint32_t i) {
    uint32_t k = i - w->s->npc_spawn_count;
    if (w->owned_kind[k] != WBOSS_NONE) return 0;
    if (i == w->combat.corp_core.npc) {
        uint32_t boss = w->combat.corp_core.boss;
        return boss == WORLD_NONE32 || !world_npc_targetable(&w->npcs[boss]);
    }
    uint32_t owner = w->owned_by[k];
    if (w->combat.vorkath_n && (w->owned[k].npc == 8059 || w->owned[k].npc == 8061 || w->owned[k].npc == 8063)) return 0;
    if (w->combat.zulrah_n && ((w->owned[k].npc >= 2042 && w->owned[k].npc <= 2046) || w->owned[k].npc == 2124)) return 0;
    if (w->combat.slayer_boss_n && (w->owned[k].npc == 8615 || w->owned[k].npc == 5916 || w->owned[k].npc == 5918 ||
                                    w->owned[k].npc == 5867 || w->owned[k].npc == 5868 || w->owned[k].npc == 5869))
        return 0;
    const WorldAgent* a = &w->agents[owner];
    const WorldNpc* n = &w->npcs[i];
    int dx = a->p.x - n->x, dy = a->p.y - n->y;
    int quest_fight = w->owned_until[k] == WORLD_NONE32 && n->mode == WORLD_NPC_COMBAT && w->combat.npc[i].target == owner;
    int leash = quest_fight ? 2 * WORLD_OWNED_LEASH : WORLD_OWNED_LEASH;
    return !a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != n->plane || (dx < 0 ? -dx : dx) > leash || (dy < 0 ? -dy : dy) > leash ||
           (w->tick >= w->owned_until[k] && !w->combat.npc[i].last_combat);
}

/* Weak: one counter shared by every translation unit of the process. */
__attribute__((weak)) uint64_t world_uid_next;

typedef struct {
    uint64_t content_hash;
    uint32_t loc_span, loc_words, npc_count, npc_words;
    uint64_t* loc_def_has_edge;
    WorldNpc* npcs;
    uint16_t* npc_type;
    WorldNpcCombat* npc_combat;
    uint64_t* npc_combat_active;
} WorldStaticTemplate;

__attribute__((weak)) WorldStaticTemplate* world_static_tpl_ptr;

static inline uint32_t world_loc_index_build(const OsrsWorldStatic* s, uint64_t* has_edge) {
    uint32_t span = 0;
    for (uint32_t i = 0; i < s->loc_count; i++) {
        uint16_t def = s->locs[i].def;
        uint32_t sp = world_loc_def_span(s, def);
        if (sp > span) span = sp;
        if (s->locs[i].edge_count) has_edge[def >> 6] |= 1ull << (def & 63);
    }
    return span;
}

static inline const WorldStaticTemplate* world_static_template(const OsrsWorldStatic* s) {
    if (!s->header) return NULL;
    osrs_world_require_hash(s, WORLD_ENV_WORLD_HASH, "world_env_tables_generated.h");
    if (s->loc_def_count != WORLD_ENV_LOC_DEFS) {
        fprintf(stderr, "world: incompatible world.bin: world_env_tables_generated.h requires %u loc definitions, got %u\n",
                (unsigned)WORLD_ENV_LOC_DEFS, s->loc_def_count);
        abort();
    }
    uint64_t ch = osrs_world_content_hash(s);
    WorldStaticTemplate* cur = __atomic_load_n(&world_static_tpl_ptr, __ATOMIC_ACQUIRE);
    if (__builtin_expect(cur && cur->content_hash == ch && cur->npc_count == s->npc_spawn_count, 1)) return cur;
    WorldStaticTemplate* t = (WorldStaticTemplate*)calloc(1, sizeof(WorldStaticTemplate));
    if (!t) world_abort("static template allocation failed");
    t->content_hash = ch;
    t->loc_words = s->loc_def_count / 64 + 1;
    t->npc_count = s->npc_spawn_count;
    t->npc_words = t->npc_count / 64 + 1;
    t->loc_def_has_edge = (uint64_t*)calloc(t->loc_words, sizeof(uint64_t));
    t->npcs = (WorldNpc*)calloc(t->npc_count + 1, sizeof(WorldNpc));
    t->npc_type = (uint16_t*)calloc(t->npc_count + 1, sizeof(uint16_t));
    t->npc_combat = (WorldNpcCombat*)calloc(t->npc_count + 1, sizeof(WorldNpcCombat));
    t->npc_combat_active = (uint64_t*)calloc(t->npc_words, sizeof(uint64_t));
    if (!t->loc_def_has_edge || !t->npcs || !t->npc_type || !t->npc_combat || !t->npc_combat_active)
        world_abort("static template allocation failed");
    t->loc_span = world_loc_index_build(s, t->loc_def_has_edge);
    for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
        WorldNpc* n = &t->npcs[i];
        n->x = n->dest_x = (uint16_t)osrs_world_tile_x(sp->tile);
        n->y = n->dest_y = (uint16_t)osrs_world_tile_y(sp->tile);
        n->plane = (uint8_t)osrs_world_tile_plane(sp->tile);
        n->flags = world_npc_quest_hooks(sp->npc);
        t->npc_type[i] = sp->npc;
        WorldNpcCombat* c = &t->npc_combat[i];
        world_npc_spawn_stats(n, c, sp->npc);
        if (c->flags & WORLD_NPC_HUNTS) t->npc_combat_active[i >> 6] |= 1ull << (i & 63);
    }
    WorldStaticTemplate* exp = cur;
    if (__atomic_compare_exchange_n(&world_static_tpl_ptr, &exp, t, 0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) return t;
    free(t->loc_def_has_edge), free(t->npcs), free(t->npc_type), free(t->npc_combat), free(t->npc_combat_active), free(t);
    return exp && exp->content_hash == ch && exp->npc_count == s->npc_spawn_count ? exp : NULL;
}

/* Death to the Dorgeshuun spawns Zanik, Sigmund and three guards per player in one scene. */
static inline uint32_t world_owned_capacity(uint32_t agents) {
    return 5 * agents > WORLD_OWNED_NPCS ? 5 * agents : WORLD_OWNED_NPCS;
}

/** One world over the shared static map: all spawns dormant at their spawn tiles, agents unplaced. */
static inline World* world_create(const OsrsWorldStatic* s, uint64_t seed, uint32_t agent_count) {
    if (agent_count > WORLD_MEGA_MAX_AGENTS) world_abort("too many agents per world");
    const WorldStaticTemplate* tpl = world_static_template(s);
    World* w = (World*)calloc(1, sizeof(World));
    if (!w) world_abort("world allocation failed");
    uint32_t an = agent_count ? agent_count : 1;
    w->s = s, w->seed = seed, w->agent_count = agent_count;
    w->zone_bits = 8;
    w->zones = (WorldZone*)calloc((size_t)1 << w->zone_bits, sizeof(WorldZone));
    w->uid = __atomic_add_fetch(&world_uid_next, 1, __ATOMIC_RELAXED);
    w->loc_def_has_edge = (uint64_t*)calloc(s->loc_def_count / 64 + 1, sizeof(uint64_t));
    w->agent_weight = (WorldAgentWeight*)calloc(an, sizeof(WorldAgentWeight));
    w->agent_ix_cache = (WorldAgentIxCache*)calloc(an, sizeof(WorldAgentIxCache));
    if (!w->loc_def_has_edge || !w->agent_weight || !w->agent_ix_cache) world_abort("world allocation failed");
    if (tpl) {
        w->loc_span = tpl->loc_span;
        memcpy(w->loc_def_has_edge, tpl->loc_def_has_edge, (size_t)tpl->loc_words * sizeof(uint64_t));
    } else {
        w->loc_span = world_loc_index_build(s, w->loc_def_has_edge);
    }
    if (w->loc_span > WORLD_LOC_SPAN_MAX) world_abort("loc placement wider than WORLD_LOC_SPAN_MAX");
    w->pid_order = (uint32_t*)calloc(an, sizeof(uint32_t));
    if (posix_memalign((void**)&w->agents, 64, (size_t)an * sizeof(WorldAgent)) != 0) world_abort("world agents allocation failed");
    memset(w->agents, 0, (size_t)an * sizeof(WorldAgent));
    world_advise_huge(w->agents, (size_t)an * sizeof(WorldAgent));
    w->agent_cold = (WorldAgentCold*)calloc(an, sizeof(WorldAgentCold));
    w->quest_vars = (OsrsQuestVars*)calloc(an, sizeof(OsrsQuestVars));
    w->tally = (WorldTally*)calloc(an, sizeof(WorldTally));
    w->route_pre = (WorldRoutePre*)calloc(an, sizeof(WorldRoutePre));
    w->region_logs = (WorldRegionLog*)calloc(an, sizeof(WorldRegionLog));
    int mega = agent_count > WORLD_MAX_AGENTS;
    w->overlay_max = mega ? (uint16_t)(agent_count * 4 > 32768 ? 32768 : agent_count * 4) : WORLD_OVERLAY_CAP;
    w->loc_delta_max = mega ? 65534u : WORLD_LOC_DELTA_CAP;
    w->obj_max = mega ? 65534u : WORLD_OBJ_CAP;
    /* Removed objects and refreshed stacks leave timers until their original due tick.
       Pending events can outnumber every 16-bit object slot in a populated world. */
    w->event_max = mega ? UINT32_MAX : WORLD_EVENT_CAP;
    w->overlay_cap = w->overlay_max < 16 ? w->overlay_max : 16;
    w->loc_delta_cap = w->loc_delta_max < 256 ? w->loc_delta_max : 256;
    w->obj_cap = w->obj_max < 256 ? w->obj_max : 256;
    w->event_cap = 256;
    w->event_free = WORLD_NONE32;
    w->overlay_free = w->loc_delta_free = w->obj_free = WORLD_NONE16;
    w->overlays = (WorldOverlay*)calloc(w->overlay_cap, sizeof(WorldOverlay));
    w->loc_deltas = (WorldLocDelta*)calloc(w->loc_delta_cap, sizeof(WorldLocDelta));
    w->objs = (WorldObj*)calloc(w->obj_cap, sizeof(WorldObj));
    w->events = (WorldEvent*)calloc(w->event_cap, sizeof(WorldEvent));
    w->region_overlays = (uint16_t*)calloc((size_t)s->slot_count * 4, sizeof(uint16_t));
    w->region_rev = (uint32_t*)calloc((size_t)s->slot_count * 4, sizeof(uint32_t));
    w->region_extra = (uint16_t*)calloc((size_t)s->slot_count * 4, sizeof(uint16_t));
    w->loc_hidden = (uint64_t*)calloc(s->loc_count / 64 + 1, sizeof(uint64_t));
    w->owned_cap = world_owned_capacity(agent_count);
    w->combat_event_cap = 64;
    w->owned = (OsrsWorldNpcSpawn*)calloc(w->owned_cap, sizeof(OsrsWorldNpcSpawn));
    w->owned_by = (uint32_t*)malloc(w->owned_cap * sizeof(uint32_t));
    w->owned_until = (uint32_t*)calloc(w->owned_cap, sizeof(uint32_t));
    w->owned_superior = (uint8_t*)calloc(w->owned_cap, sizeof(uint8_t));
    w->owned_kind = (uint8_t*)calloc(w->owned_cap, sizeof(uint8_t));
    w->combat_events = (WorldCombatEvent*)calloc(w->combat_event_cap, sizeof(WorldCombatEvent));
    w->npc_count = s->npc_spawn_count + w->owned_cap;
    if (w->npc_count > WORLD_NPC_WAKE_HEAD_BASE) world_abort("npc_count exceeds wake wheel range");
    if (w->npc_count / 64 + 1 > 16 * 64) world_abort("npc_count exceeds npc_active_hi");
    w->npc_active = (uint64_t*)calloc(w->npc_count / 64 + 1, sizeof(uint64_t));
    w->npc_combat_active = (uint64_t*)calloc(w->npc_count / 64 + 1, sizeof(uint64_t));
    w->npc_turn_active = (uint64_t*)calloc(w->npc_count / 64 + 1, sizeof(uint64_t));
    w->npc_walled_sleep = (uint64_t*)calloc(w->npc_count / 64 + 1, sizeof(uint64_t));
    w->npc_damaged = (uint64_t*)calloc(w->npc_count / 64 + 1, sizeof(uint64_t));
    w->active_npc_cap = w->npc_count < 128 ? (w->npc_count ? w->npc_count : 1) : 128;
    w->active_npc_list = (uint16_t*)malloc((size_t)w->active_npc_cap * sizeof(uint16_t));
    w->active_npc_count = 0;
    w->npc_wake_prev = (uint16_t*)malloc((w->npc_count + 1) * sizeof(uint16_t));
    w->npc_wake_next = (uint16_t*)malloc((w->npc_count + 1) * sizeof(uint16_t));
    w->npc_roam = (uint64_t*)calloc(w->npc_count / 64 + 1, sizeof(uint64_t));
    w->npcs = (WorldNpc*)calloc(w->npc_count + 1, sizeof(WorldNpc));
    w->npc_type = (uint16_t*)calloc(w->npc_count + 1, sizeof(uint16_t));
    w->npc_revert = (uint32_t*)calloc(w->npc_count + 1, sizeof(uint32_t));
    w->npc_spot = NULL;
    w->obj_spawn_back = (uint32_t*)calloc(s->obj_spawn_count + 1, sizeof(uint32_t));
    w->obj_spawn_live = (uint16_t*)malloc((s->obj_spawn_count + 1) * sizeof(uint16_t));
    w->combat.npc = (WorldNpcCombat*)calloc(w->npc_count + 1, sizeof(WorldNpcCombat));
    w->hero_max = mega ? (uint16_t)(agent_count > 32768 ? 32768 : agent_count) : WORLD_HERO_POOL;
    w->combat.hero_cap = w->hero_max < 64 ? w->hero_max : 64;
    w->combat.hero_free = WORLD_NONE16;
    w->combat.heroes = (WorldHero*)calloc(w->combat.hero_cap, sizeof(WorldHero));
    w->combat.hunt_pos = (WorldHuntPos*)calloc(an, sizeof(WorldHuntPos));
    w->combat.queues = (WorldCombatQueues*)calloc(an, sizeof(WorldCombatQueues));
    w->combat.hit_max_mask = (uint64_t*)calloc(an, sizeof(uint64_t));
    w->combat.hunt_gwd_agent = (uint8_t*)calloc(an, sizeof(uint8_t));
    if (mega) {
        w->combat.hunt_bits = 15;
        uint32_t hcap = 1u << w->combat.hunt_bits;
        w->combat.hunt_cell_key = (uint32_t*)calloc(hcap, sizeof(uint32_t));
        w->combat.hunt_cell_head = (uint32_t*)malloc(hcap * sizeof(uint32_t));
        w->combat.hunt_cell_used = (uint32_t*)malloc(hcap * sizeof(uint32_t));
        w->combat.hunt_agent_next = (uint32_t*)malloc(an * sizeof(uint32_t));
        if (!w->combat.hunt_cell_key || !w->combat.hunt_cell_head || !w->combat.hunt_cell_used || !w->combat.hunt_agent_next)
            world_abort("world hunt grid allocation failed");
    }
    w->combat.graves = (WorldGrave*)calloc(agent_count + 1, sizeof(WorldGrave));
    w->banks = (WorldBank*)calloc(an, sizeof(WorldBank));
    w->combat.offices = (WorldOffice*)calloc(agent_count + 1, sizeof(WorldOffice));
    w->combat.pvp_damage = NULL;
    w->combat.corp_core = (WorldCorpCore){.npc = WORLD_NONE32, .boss = WORLD_NONE32};
    if (!w->zones || !w->pid_order || !w->agents || !w->agent_cold || !w->quest_vars || !w->tally || !w->route_pre || !w->region_logs || !w->overlays ||
        !w->loc_deltas || !w->objs || !w->events || !w->region_overlays || !w->region_rev || !w->region_extra || !w->loc_hidden ||
        !w->owned || !w->owned_by || !w->owned_until || !w->owned_superior || !w->owned_kind || !w->combat_events ||
        !w->npc_active || !w->npc_combat_active || !w->npc_turn_active || !w->npc_walled_sleep || !w->npc_damaged || !w->active_npc_list ||
        !w->npc_wake_prev || !w->npc_wake_next ||
        !w->npc_roam || !w->npcs || !w->npc_type || !w->npc_revert || !w->obj_spawn_back || !w->obj_spawn_live ||
        !w->combat.npc || !w->combat.heroes || !w->combat.hunt_pos || !w->combat.queues || !w->combat.hit_max_mask ||
        !w->combat.hunt_gwd_agent || !w->combat.graves || !w->banks || !w->combat.offices)
        world_abort("world allocation failed");
    world_obj_index_grow(w);
    for (uint32_t k = 0; k < w->owned_cap; k++) w->owned_by[k] = WORLD_NO_AGENT;
    memset(w->npc_wake_prev, 0xFF, (w->npc_count + 1) * sizeof(uint16_t));
    memset(w->npc_wake_next, 0xFF, (w->npc_count + 1) * sizeof(uint16_t));
    memset(w->npc_wake_head, 0xFF, sizeof(w->npc_wake_head));
    for (uint32_t k = 0; k < an; k++) w->combat.hunt_pos[k] = (WorldHuntPos){WORLD_NONE32, 0, WORLD_HUNT_NOWHERE, 0};
    memset(w->hunt_tag, 0xFF, sizeof(w->hunt_tag));
    memset(w->wheel, 0xFF, sizeof(w->wheel));
    for (uint32_t i = 0; i <= s->obj_spawn_count; i++) w->obj_spawn_live[i] = WORLD_NONE16;
    if (tpl) {
        memcpy(w->npcs, tpl->npcs, (size_t)tpl->npc_count * sizeof(WorldNpc));
        memcpy(w->npc_type, tpl->npc_type, (size_t)tpl->npc_count * sizeof(uint16_t));
        memcpy(w->combat.npc, tpl->npc_combat, (size_t)tpl->npc_count * sizeof(WorldNpcCombat));
        memcpy(w->npc_combat_active, tpl->npc_combat_active, (size_t)tpl->npc_words * sizeof(uint64_t));
        /* Every static spawn starts with its turn enabled, no owned slot does. */
        uint32_t full = tpl->npc_count >> 6;
        memset(w->npc_turn_active, 0xFF, (size_t)full * sizeof(uint64_t));
        w->npc_turn_active[full] = (1ull << (tpl->npc_count & 63)) - 1;
    } else {
        for (uint32_t i = 0; i < s->npc_spawn_count; i++) world_npc_init(w, i);
    }
    for (uint32_t i = 0; i < agent_count; i++) {
        world_agent_init_zeroed(&w->agents[i], &w->quest_vars[i], &w->combat.queues[i], &w->agent_cold[i]);
        w->pid_order[i] = i;
    }
    return w;
}

static inline void world_state_destroy(World* w) {
    if (w->region_logs) {
        for (uint32_t i = 0; i < w->agent_count; i++) world_region_log_free(&w->region_logs[i]);
        free(w->region_logs);
    }
    free(w->zones);
    free(w->pid_order);
    free(w->agents);
    free(w->agent_cold);
    free(w->quest_vars);
    free(w->tally);
    free(w->route_pre);
    free(w->overlays);
    free(w->loc_deltas);
    for (uint16_t i = 0; i < w->obj_used; i++)
        if (w->objs[i].drop_by) free(w->objs[i].drop_by);
    free(w->objs);
    free(w->obj_index);
    free(w->events);
    free(w->region_overlays);
    free(w->region_rev);
    free(w->region_extra);
    free(w->loc_hidden);
    free(w->owned);
    free(w->owned_by);
    free(w->owned_until);
    free(w->owned_superior);
    free(w->owned_kind);
    free(w->combat_events);
    free(w->npc_active);
    free(w->npc_combat_active);
    free(w->npc_turn_active);
    free(w->npc_walled_sleep);
    free(w->npc_damaged);
    free(w->active_npc_list);
    free(w->npc_wake_prev);
    free(w->npc_wake_next);
    free(w->npc_roam);
    free(w->npcs);
    free(w->npc_type);
    free(w->npc_revert);
    free(w->npc_spot);
    free(w->obj_spawn_back);
    free(w->obj_spawn_live);
    free(w->combat.npc);
    free(w->combat.heroes);
    free(w->combat.hunt_pos);
    free(w->combat.queues);
    free(w->combat.hit_max_mask);
    free(w->combat.hunt_gwd_agent);
    free(w->combat.hunt_cell_key);
    free(w->combat.hunt_cell_head);
    free(w->combat.hunt_cell_used);
    free(w->combat.hunt_agent_next);
    free(w->combat.graves);
    free(w->banks);
    free(w->combat.offices);
    free(w->combat.retrieval);
    free(w->combat.pvp_damage);
    free(w->loc_def_has_edge);
    free(w->agent_weight);
    free(w->agent_ix_cache);
    free(w->combat.vorkath);
    free(w->combat.zulrah);
    free(w->combat.slayer_boss);
    free(w->cox);
    free(w->toa);
    free(w->tzhaar);
    free(w->nex_moons);
    free(w->tob);
    free(w->gauntlet_colo);
    free(w->skilling_boss);
    free(w->dt2_nm);
    free(w->minigames_bis);
    free(w->midgame_boss);
    free(w);
}

#endif
