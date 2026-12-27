#ifndef OSRS_WORLD_QUEST_TYPES_H
#define OSRS_WORLD_QUEST_TYPES_H

#include <stdint.h>

#define OSRS_QUEST_NONE 0xFFFFu
#define OSRS_QUEST_NODE_END 0u
#define OSRS_QUEST_ANY_TILE 0xFFFFFFFFu
#define OSRS_QUEST_TRIGGER_NPC_TILE 0xFFFFFFFEu
/* Bytes of the obs quest block: content quest q writes OSRS_QUEST_CONTENT_SLOTS[q] (osrs_quest_ids.tsv, append-only). */
#define OSRS_QUEST_OBS_SLOTS 256

/* A var is a bit range of one dense varp slot. A whole varp is lo 0, hi 31. */
typedef struct {
    uint16_t varp;
    uint8_t lo, hi;
} OsrsQuestVarRef;

typedef enum {
    OSRS_QUEST_MEMBERS = 1,
    OSRS_QUEST_CHECK_SKILLS_ON_START = 2,
    OSRS_QUEST_BOOSTABLE = 4,
} OsrsQuestFlag;

typedef struct {
    OsrsQuestVarRef progress;
    uint16_t endstate, unstartedstate;
    uint16_t req_first, xp_first, reward_first, parent;
    uint8_t req_count, xp_count, reward_count, qp;
    uint8_t req_qp, req_combat, flags, pad;
} OsrsQuestDef;

typedef enum { OSRS_QUEST_REQ_STAT, OSRS_QUEST_REQ_QUEST } OsrsQuestReqKind;

/* REQ_STAT: stat = OsrsSkill, value = level. REQ_QUEST: value = quest index, which must be done. */
typedef struct {
    uint8_t kind, stat;
    uint16_t value;
} OsrsQuestReq;

typedef struct {
    uint8_t stat;
    uint32_t xp_tenths;
} OsrsQuestXp;

typedef struct {
    uint16_t obj, qty;
} OsrsQuestItem;

/* Passes when var >= min. Other modules embed these, never quest names. */
typedef struct {
    OsrsQuestVarRef var;
    uint32_t min;
} OsrsQuestGate;

/* Dialogue and trigger graph. Pausing nodes are the PAGE_*, MENU and LOCK kinds. Every other kind runs and moves on in the same tick.
 * PAGE_NPC: b = speaking npc type, OSRS_QUEST_NONE for the interaction target. next.
 * PAGE_PLAYER, PAGE_MESBOX: next.
 * PAGE_OBJBOX: b = obj. next.
 * MENU: a = option count (2..5), b = first OsrsQuestOption, c = menu code (dense over all menus).
 * BRANCH: a = OsrsQuestCond, b and c its operands. alt when true, next when false.
 * EFFECT: a = OsrsQuestEffect, b and c its operands. next.
 * LOCK: a = wheel count (1..4), c = the word, letter k (A = 0) at bits 5k. Opens the combination lock with every wheel at A; at Confirm
 *   alt when the wheels spell the word, next otherwise.
 * END: closes the dialogue. Node 0 is the one END node. */
typedef enum {
    OSRS_QN_END,
    OSRS_QN_PAGE_NPC,
    OSRS_QN_PAGE_PLAYER,
    OSRS_QN_PAGE_MESBOX,
    OSRS_QN_PAGE_OBJBOX,
    OSRS_QN_MENU,
    OSRS_QN_BRANCH,
    OSRS_QN_EFFECT,
    OSRS_QN_LOCK,
} OsrsQuestNodeKind;

/* HAS: obj b, count >= c in inventory. WORN: obj b equipped. VAR_EQ, VAR_GE: var ref b against c.
 * STAT_GE: base level of skill b >= c, current level when the quest is boostable. QP_GE: c. SLOTS_GE: free inventory slots >= c.
 * COMBAT_GE: combat level >= c. IN_AREA: the agent stands in OsrsQuestArea b. CARRIES_NONE: no inventory or worn obj is in obj set b.
 * LOC_SIDE: the agent stands on side b of the interacted loc's origin (OsrsQuestSide: SOUTH y <= loc y, NORTH y > loc y,
 * WEST x <= loc x, EAST x > loc x). LOC_AXIS: the agent shares the interacted loc's row (angle north or south) or column (west or
 * east), the loc's own side of a wall (lostcity check_axis). STAT_CURRENT_GE: current level of skill b >= c (stat checks of a boostable quest).
 * STAT_RANDOM: LostCity stat_random(b, low c & 0xFFFF, high c >> 16): a draw below 256 under floor(low (99-L) / 98) + floor(high (L-1) / 98) + 1, L the current level (max 99).
 * SINCE_LT: 32-bit var ref b holds a STAMP and fewer than c ticks passed since it.
 * OBJ_AT: a ground obj b the agent sees lies on packed tile c, OSRS_QUEST_ANY_TILE for the interacted loc's tile.
 * WEIGHT_GE: carried weight (held weights of the inventory plus worn weights) in grams >= c, signed.
 * LOC_IN_AREA: the interacted loc's tile is in OsrsQuestArea b (LostCity inzone(..., loc_coord)).
 * ARMOURED: some worn obj is armour (negative desert heat ticks, world_heat_obj). WIELDS_ONLY: the weapon slot is empty or holds an obj in set b.
 * ARMED: some inventory or worn obj outside set b is a weapon or armour (world_armed_obj). GLOVED: the hands slot is worn (LostCity
 * inv_totalcat(worn, armour_hands)). NEAR: the agent within c tiles of the interacted target's rectangle (LostCity npc_range <= c).
 * LOC_NEAR: a live centrepiece or ground decoration (shape 10, 11 or 22) of loc cache id b within c tiles of the agent (LostCity loc_find around coord). NPC_NEAR: a
 * live npc of cache id b within c tiles of the agent (LostCity npc_find around coord). HIT_SPELL: the attack a HIT_NPC trigger runs on is an
 * elemental standard spell of SkillSpellElement b, of tier c (0 Strike .. 4 Surge, -1 any). HIT_STYLE: that attack's OsrsQuestHitStyle
 * is b. EMPTY: no inventory or worn obj. USED: the trigger's used obj is b (of an item-on-item use, the one the agent used, lostcity
 * last_useitem). OWNS: obj b in the inventory, worn or in the bank (lostcity ~obj_gettotal). VAR_EQ_VAR: var refs b and c hold the same value. VAR_GE_VAR: var ref b's value >= var ref c's.
 * FACING: the agent's last step moved in cardinal OsrsQuestSide b. */
typedef enum {
    OSRS_QC_HAS,
    OSRS_QC_WORN,
    OSRS_QC_VAR_EQ,
    OSRS_QC_VAR_GE,
    OSRS_QC_STAT_GE,
    OSRS_QC_QP_GE,
    OSRS_QC_SLOTS_GE,
    OSRS_QC_COMBAT_GE,
    OSRS_QC_IN_AREA,
    OSRS_QC_CARRIES_NONE,
    OSRS_QC_LOC_SIDE,
    OSRS_QC_STAT_CURRENT_GE,
    OSRS_QC_STAT_RANDOM,
    OSRS_QC_SINCE_LT,
    OSRS_QC_OBJ_AT,
    OSRS_QC_WEIGHT_GE,
    OSRS_QC_LOC_IN_AREA,
    OSRS_QC_ARMOURED,
    OSRS_QC_WIELDS_ONLY,
    OSRS_QC_ARMED,
    OSRS_QC_STAT_SUM_GE,
    OSRS_QC_GLOVED,
    OSRS_QC_NEAR,
    OSRS_QC_LOC_NEAR,
    OSRS_QC_NPC_NEAR,
    OSRS_QC_HIT_SPELL,
    OSRS_QC_HIT_STYLE,
    OSRS_QC_EMPTY,
    OSRS_QC_USED,
    OSRS_QC_OWNS,
    OSRS_QC_LOC_AXIS,
    OSRS_QC_AFFORD,
    OSRS_QC_KILLED_BY_PLAYER,
    OSRS_QC_SPELL_READY,
    OSRS_QC_VAR_EQ_VAR,
    OSRS_QC_VAR_GE_VAR,
    OSRS_QC_FACING,
    OSRS_QC_WORN_COUNT_GE,
    OSRS_QC_AGENT_AT,
} OsrsQuestCond;

/* The style of an agent's attack on an npc as world_quest_hit sees it. */
typedef enum { OSRS_QUEST_HIT_NONE, OSRS_QUEST_HIT_MELEE, OSRS_QUEST_HIT_RANGED, OSRS_QUEST_HIT_MAGIC } OsrsQuestHitStyle;

typedef enum { OSRS_QUEST_SIDE_SOUTH, OSRS_QUEST_SIDE_NORTH, OSRS_QUEST_SIDE_WEST, OSRS_QUEST_SIDE_EAST } OsrsQuestSide;

/* SET_VAR, ADD_VAR: var ref b, value c (signed for ADD).
 * DELIVER: obj b, var ref c & 0xFFFF, cap c >> 16: n = min(held, cap - var), delete n, var += n.
 * INV_DEL, INV_ADD: obj b, count c (INV_DEL count 0: every held one, obj OSRS_QUEST_NONE: the obj the trigger used). XP: skill b, c tenths.
 * COMPLETE: quest b: progress = endstate, qp, cache xp, reward items.
 * SPAWN_OWNED: npc b at packed tile c (OSRS_QUEST_ANY_TILE: the agent's tile, OSRS_QUEST_TRIGGER_NPC_TILE: where the trigger npc stands),
 *   owned by the acting agent.
 * TELEPORT: packed tile c. DELAY: c ticks.
 * MES: chatbox line, text only. PASS_LOC: walk through the interacted door or gate to the tile across.
 * TELEPORT_REL: move by dx = (int16_t)(c & 0xFFFF), dy = (int16_t)(c >> 16) and (int16_t)b planes.
 * DROP: obj b, count c on the ground at the interacted npc, private to the agent. DAMAGE: c + b percent of the current hitpoints, at most
 * hitpoints - 1, typeless, never lethal. DROP_AT: one obj b on the ground at packed tile c (OSRS_QUEST_ANY_TILE: the interacted loc's tile),
 * private to the agent.
 * DESPAWN_OWNED: the agent's owned npc b leaves. DISCARD: the interacted held slot is dropped as the engine's Drop.
 * ROLL: var ref b = 1 + a uniform draw below c (counter rng of the world seed, tick, agent and var ref: rolls of different vars in one tick are independent). DRAIN: current level of skill b down by (c & 0xFFFF)
 * + base * (c >> 16) / 100 (lostcity stat_sub), floored at 0 (c 0: to 0).
 * STAMP: 32-bit var ref b = world tick + 1.
 * ENGAGE: the interacted npc attacks the agent from the next tick (it retaliates as if hit). INV_ADD_VAR: obj b, count = var ref c.
 * SWAP: one held obj b, else the worn obj b, becomes obj c in its slot (lostcity inv_setslot). TRAVERSE: the engine's traversal of the
 * interacted loc (world_script_traverse: the world.bin edge nearest the agent, its requirement message, duration and landing).
 * APRANGE: the agent keeps approaching the interacted target until within c tiles, the ap trigger runs again there (LostCity p_aprange).
 * WORN_DEL: the worn obj b leaves its slot (lostcity inv_del(worn, ...)).
 * PICKUP: the engine's take of the interacted ground obj (lostcity @pickup_obj).
 * LOC_CHANGE: the nearest live centrepiece or ground decoration of loc cache id b within c >> 16 & 15 tiles of the agent becomes loc cache id c & 0xFFFF
 * for c >> 20 ticks (lostcity loc_change(loc, duration); back to the static loc it hides reverts at once).
 * NOHIT: the attack of a HIT_NPC trigger rolls 0, so it gives no damage xp (lostcity npc_max_dealt 0; a spell still gives its cast xp). NPC_HEAL: the trigger's npc to full hitpoints, which stops
 * a DEATH_NPC trigger's death (lostcity npc_statheal(hitpoints, 0, 100)). BANK_ALL: every inventory obj, then every worn obj, into the agent's
 * bank; a refused one stays (lostcity viking_peer peer_deposit). OPEN_SHOP: the shop bound to the trigger npc's op, or its op c when c is set, as
 * the npc shows now, opens (lostcity ~openshop_activenpc). CHANGE_TYPE: the trigger's owned npc becomes npc b; a static spawn shows npc b for c ticks, then its
 * spawn's type (lostcity npc_changetype(type, duration)). TEMPLE: the Flamtaer temple's action c (world_mortton.h: WMT_SYNC the agent's
 * sanctity drain, WMT_REPAIR a try on the trigger's wall, WMT_KILL a shade killed in the temple, WMT_CHEST the trigger's chest opened).
 * DROP_ALL: obj b, count c on the ground at the interacted npc, seen by every agent at once (lostcity obj_addall). NPC_WALK: the live static
 * spawn of npc b nearest the agent on its plane walks to packed tile c and holds there 6 ticks before it wanders again (lostcity npc_walk,
 * p_delay(6), npc_setmode(null)). BARROWS: the Barrows' action c on the trigger (world_barrows.h WBR_*).
 * SPAWN_FOR: npc b on the agent's tile, owned by it, leaving c ticks later unless in a fight (lostcity npc_add(coord, npc, duration)). */
typedef enum {
    OSRS_QE_SET_VAR,
    OSRS_QE_ADD_VAR,
    OSRS_QE_DELIVER,
    OSRS_QE_INV_DEL,
    OSRS_QE_INV_ADD,
    OSRS_QE_XP,
    OSRS_QE_COMPLETE,
    OSRS_QE_SPAWN_OWNED,
    OSRS_QE_TELEPORT,
    OSRS_QE_DELAY,
    OSRS_QE_MES,
    OSRS_QE_PASS_LOC,
    OSRS_QE_TELEPORT_REL,
    OSRS_QE_DROP,
    OSRS_QE_DAMAGE,
    OSRS_QE_DROP_AT,
    OSRS_QE_DESPAWN_OWNED,
    OSRS_QE_DISCARD,
    OSRS_QE_ROLL,
    OSRS_QE_DRAIN,
    OSRS_QE_STAMP,
    OSRS_QE_ENGAGE,
    OSRS_QE_INV_ADD_VAR,
    OSRS_QE_SWAP,
    OSRS_QE_LOC_ADD,
    OSRS_QE_QUEUE,
    OSRS_QE_TRAVERSE,
    OSRS_QE_APRANGE,
    OSRS_QE_WORN_DEL,
    OSRS_QE_PICKUP,
    OSRS_QE_LOC_CHANGE,
    OSRS_QE_NOHIT,
    OSRS_QE_NPC_HEAL,
    OSRS_QE_RESTORE,
    OSRS_QE_CHANGE_TYPE,
    OSRS_QE_BANK_ALL,
    OSRS_QE_OPEN_SHOP,
    OSRS_QE_OPEN_BANK,
    OSRS_QE_OPEN_COLLECT,
    OSRS_QE_TEMPLE,
    OSRS_QE_DROP_ALL,
    OSRS_QE_NPC_WALK,
    OSRS_QE_BARROWS,
    OSRS_QE_SPAWN_FOR,
    OSRS_QE_NPC_PUSH,
    OSRS_QE_NPC_DEL,
    OSRS_QE_DAMAGE_ROLL,
    OSRS_QE_PAY,
    OSRS_QE_DEATH_DROP,
    OSRS_QE_CAST,
    OSRS_QE_TOG,
    OSRS_QE_ABYSS,
    OSRS_QE_WYSON,
    OSRS_QE_WB_SUPPORT,
    OSRS_QE_FALLTHROUGH,
    OSRS_QE_FEEL_ORB, /* b: dig area. Sample temperature and comparison on Feel, not while walking. */
    OSRS_QE_MAGE_ARENA_DUEL,
} OsrsQuestEffect;

/* OSRS_QE_QUEUE: node alt runs c ticks later on a soft queue (lostcity queue). */
/* OSRS_QE_LOC_ADD: b the loc cache id, c the packed tile | angle << 30; a centrepiece (shape 10) for OSRS_QUEST_LOC_ADD_TICKS, once per
   tile (lostcity loc_add with the duration Monk's Friend's blanket ladder uses). */
#define OSRS_QUEST_LOC_ADD_TICKS 200u

typedef struct {
    uint8_t kind, a;
    uint16_t b;
    int32_t c;
    uint16_t next, alt;
} OsrsQuestNode;

typedef struct {
    uint16_t target, text;
} OsrsQuestOption;

#define OSRS_QUEST_OP_AP 0x80u
/* OPLOC op of a spell cast on the loc (WORLD_OP_SPELL): the cast spell row is the target's use_obj (`on spellloc`, `castable`, `cast`). */
#define OSRS_QUEST_OP_SPELL 8u

/* OPNPC/OPLOC/OPHELD: type = npc/loc/obj, op = 1..5, | OSRS_QUEST_OP_AP for the approach trigger (USE kinds: op 0 or OSRS_QUEST_OP_AP). USE_ON_NPC/LOC: obj = the held item. USE_ON_HELD: type = the larger obj id, obj = the smaller. KILL: npc. OBTAIN: obj enters the inventory.
 * OPOBJ: type = ground obj, op 1..5 its ground op. USE_ON_OBJ: type = ground obj, obj = the held item.
 * AREA_ENTER: type = area index. HIT_NPC: type = npc, as an agent's attack on it is rolled, before its xp (a spell's only when it hits, never a
 * splash: lostcity pvm_spell_success). DEATH_NPC: type = npc, as an
 * agent's hit takes it to 0 hitpoints, before it dies. tile: packed tile of the one loc placement this entry handles, OSRS_QUEST_ANY_TILE for all.
 * Sorted by (kind, type, obj, op, tile): an exact tile sorts before the any-tile entry of the same key. */
typedef enum {
    OSRS_QT_OPNPC,
    OSRS_QT_OPLOC,
    OSRS_QT_OPHELD,
    OSRS_QT_USE_ON_NPC,
    OSRS_QT_USE_ON_LOC,
    OSRS_QT_USE_ON_HELD,
    OSRS_QT_KILL,
    OSRS_QT_OBTAIN,
    OSRS_QT_AREA_ENTER,
    OSRS_QT_OPOBJ,
    OSRS_QT_USE_ON_OBJ,
    OSRS_QT_HIT_NPC,
    OSRS_QT_DEATH_NPC,
    OSRS_QT_DEATH_AGENT,
    OSRS_QT_AGENT_DIED,
} OsrsQuestTriggerKind;

/* An npc type that shows the next type every ticks ticks while it lives, from its owned spawn on (lostcity ai_timer npc_changetype). */
typedef struct {
    uint16_t npc, next, ticks;
} OsrsQuestCycle;

typedef struct {
    uint8_t kind, op;
    uint16_t type, obj, entry;
    uint32_t tile;
} OsrsQuestTrigger;

/* A multinpc or multiloc base (cache id) and its per-agent views: var ref `var` picks view `value` for value < count - 1, else the last
 * (default) view. Views are cache ids in OSRS_QUEST_MULTI_TYPES[first ..], OSRS_QUEST_NONE when that view hides the entity. Sorted by
 * (kind, base). */
typedef enum { OSRS_QUEST_MULTI_NPC, OSRS_QUEST_MULTI_LOC } OsrsQuestMultiKind;

typedef struct {
    uint8_t kind, pad;
    uint16_t base, var, count;
    uint32_t first;
} OsrsQuestMulti;

/* Var ref `ref` reads `value` while obj is worn in its wear slot, else its stored value. */
typedef struct {
    uint16_t ref, obj;
    uint32_t value;
} OsrsQuestWornVar;

/* Var ref `ref` holds `value` on a fresh account (what a server sets at login before any content runs). */
typedef struct {
    uint16_t ref;
    uint32_t value;
} OsrsQuestInit;

/* Inclusive tile rectangle. trigger: its AREA_ENTER trigger, 0xFFFF for none. */
typedef struct {
    uint16_t x0, y0, x1, y1;
    uint8_t plane, pad;
    uint16_t trigger;
} OsrsQuestArea;

#endif
