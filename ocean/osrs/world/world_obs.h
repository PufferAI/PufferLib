/* Open-world observations, action masks and action decoding.
   Obs: one byte per feature, scalars then SLOT record blocks [id lo, id hi, bytes...] that osrs_world_encoder.cu expands through
   the type tables built here (row 0 = empty, a record's id is its table row). Record k of an entity block is action slot k of
   PRIMARY, record k of the modal block is window slot k of IFACE. Inventory record k: item, wobs_qty8, 255 when selected, wobs_qty8 of
   its charges (world_obj_shown_charges). Worn record: item, wobs_qty8, wobs_qty8 of its charges. NPC record k: type row, dx, dy, my
   target, retreating, 255 when a kill counts for the agent's Slayer task, 255 when it fights the agent. Slayer record (WOBS_SLAYER_AT): the task's representative npc
   type row, wobs_qty8 of the kills left, 255 for a Wilderness-only task (all 0 without a task), wobs_log8 of the Slayer points, the cache
   slayer_area id x4 of a Konar task's area (0 none). Self toxin (WOBS_SELF_TOXIN): the next pulse's damage x6, +128 for venom, then the
   ticks to it x8 (0 and 0 without poison or venom). Self Tele Block (WOBS_SELF_TELEBLOCK): the blocked ticks left / 2 (0 when free, its
   immunity included).
   Absent or common states are 0: a skill at its minimum level, full run energy and spec, an empty inventory, no grave, the default stance. */
#ifndef OSRS_WORLD_OBS_H
#define OSRS_WORLD_OBS_H

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/world_life.h"
#include "ocean/osrs/world/world_skill.h"
#include "ocean/osrs/world/world_skill_other.h"
#include "ocean/osrs/world/gen/npc_data.h"
#include "ocean/osrs/world/gen/quests/osrs_quest_text_generated.h"
#include "ocean/osrs/osrs_obj_names_generated.h"


enum {
    WOBS_VIEW = 15,
    WOBS_GRID_R = 7,
    WOBS_GRID = 2 * WOBS_GRID_R + 1,
    WOBS_FAR = 64,
    WOBS_FAR_R = 18,
    WOBS_TERRAIN_SPAN = (2 * WOBS_FAR_R + 7) / 8 + 1,
    WOBS_NPCS = 16,
    WOBS_PLAYERS = 8,
    WOBS_LOCS = 24,
    WOBS_OBJS = 8,
    WOBS_INV = OSRS_INVENTORY_SIZE,
    WOBS_WORN = NUM_GEAR_SLOTS,
    WOBS_OPS = 5,
    WOBS_WORN_OPS = 6,
    WOBS_PLAYER_OPS = 3,
    WOBS_STYLES = 4,
    WOBS_PRAYERS = 32,
    WOBS_SPELLS = SKILL_BOOK_SLOTS,
    WOBS_WIN = 48,
    WOBS_MREC = 2 * WT_INV_SLOTS,
    WOBS_SUMMARY = WOBS_MREC - WOBS_WIN,
    WOBS_GE = WM_SLOTS,
    WOBS_GE_OPS = 5,
    WOBS_DIALOG_OPTIONS = 5,
    WOBS_LETTERS = 27,
    WOBS_NO_LETTER = 0xFF,
    WOBS_LOC_CAND = 1024,
    WOBS_GATHER = 8192,
    WOBS_NPC_BLOCK = 8,
};

/* Map bounds of the world's regions (x 960..4223, y 1216..12607): position is coarse (x 16 tiles, y 64 tiles, the y range spans
   the underground band) plus the tile inside the coarse cell. */
#define WOBS_MAP_X0 960
#define WOBS_MAP_Y0 1216

/* Checkpoints encode through LOCK in steps of 28. The two later modals use distinct spare bytes. */
enum { WOBS_MODAL_SCALE = 28, WOBS_MODAL_GRAVE = 254, WOBS_MODAL_OFFICE = 255 };

enum {
    WOBS_SELF_RUN_MISSING,
    WOBS_SELF_RUN_ON,
    WOBS_SELF_SPEC_MISSING,
    WOBS_SELF_COMBAT,
    WOBS_SELF_USED_SLOTS,
    WOBS_SELF_DELAY,
    WOBS_SELF_MODAL,
    WOBS_SELF_MESSAGE,
    WOBS_SELF_ECON_MESSAGE,
    WOBS_SELF_INTERACT,
    WOBS_SELF_ROUTE,
    WOBS_SELF_STEPS,
    WOBS_SELF_X_COARSE,
    WOBS_SELF_X_FINE,
    WOBS_SELF_Y_COARSE,
    WOBS_SELF_Y_FINE,
    WOBS_SELF_PLANE,
    WOBS_SELF_WILDY_LEVEL,
    WOBS_SELF_WILDERNESS,
    WOBS_SELF_MULTI,
    WOBS_SELF_ACTION_CLOCK,
    WOBS_SELF_QP,
    WOBS_SELF_LOG_WEALTH,
    WOBS_SELF_LOG_COINS,
    WOBS_SELF_GRAVE,
    WOBS_SELF_GRAVE_DX,
    WOBS_SELF_GRAVE_DY,
    WOBS_SELF_GRAVE_TICKS,
    WOBS_SELF_GRAVE_VALUE,
    WOBS_SELF_OFFICE_VALUE,
    WOBS_SELF_TOXIN,
    WOBS_SELF_TOXIN_TICKS,
    WOBS_SELF_TELEBLOCK,
    WOBS_SELF_HOME_CHANNEL,
    WOBS_SELF_HOME_COOLDOWN,
    WOBS_SELF_FOOD_TIMER,
    WOBS_SELF_POTION_TIMER,
    WOBS_SELF_FROZEN,
    WOBS_SELF_ATTACK_TIMER,
    WOBS_SELF_ROUTE_DX,
    WOBS_SELF_ROUTE_DY,
    WOBS_SELF_BANK_LOG_COINS,
    WOBS_SELF_BANK_USED,
    WOBS_SELF_SEEN,
    WOBS_SKILLS = WOBS_SELF_SEEN + 4,
    WOBS_SKILL_BYTES = 4,
    WOBS_QUEST_AT = WOBS_SKILLS + OSRS_SKILL_COUNT * WOBS_SKILL_BYTES,
    WOBS_EXT_AT = WOBS_QUEST_AT + 129,
    WOBS_EXT_MODAL = WOBS_EXT_AT,
    WOBS_EXT_POS = WOBS_EXT_MODAL + WORLD_MODAL_LOCK, /* Checkpoint one-hot ends at LOCK. */
    WOBS_EXT_FLAGS = WOBS_EXT_POS + 8,
    WOBS_EXT_COMPASS = WOBS_EXT_FLAGS + 4,
    WOBS_EXT_SKILL_JOB = WOBS_EXT_COMPASS + 24,
    WOBS_EXT_GRAVE_COMPASS = WOBS_EXT_SKILL_JOB + 1,
    WOBS_EXT_NPC_CUE = WOBS_EXT_GRAVE_COMPASS + 3,
    WOBS_EXT_HAZARD = WOBS_EXT_NPC_CUE + WOBS_NPCS,
    WOBS_EXT_PROJECTILE = WOBS_EXT_HAZARD + 9,
    WOBS_EXT_PLAYER_GEAR = WOBS_EXT_PROJECTILE + 8,
    WOBS_EXT_PLAYER_OVERHEAD = WOBS_EXT_PLAYER_GEAR + WOBS_PLAYERS,
    WOBS_EXT_OVERFLOW = WOBS_EXT_PLAYER_OVERHEAD + WOBS_PLAYERS,
    WOBS_EXT_HITS = WOBS_EXT_OVERFLOW + 4,
    WOBS_EXT_GE_QTY = WOBS_EXT_HITS + 4,
    WOBS_EXT_SOCIAL_SELF = WOBS_EXT_GE_QTY + WOBS_GE,
    WOBS_EXT_END = WOBS_EXT_SOCIAL_SELF + 4,
    WOBS_QUESTS = (WOBS_EXT_END - WOBS_QUEST_AT + 7) & ~7,
    WOBS_GRID_AT = WOBS_QUEST_AT + WOBS_QUESTS,
    WOBS_MH_AT = WOBS_GRID_AT + WOBS_GRID * WOBS_GRID * 2,
    WOBS_SIDE_AT = WOBS_MH_AT + 20,
    WOBS_SIDE_RETALIATE = WOBS_SIDE_AT + WOBS_PRAYERS + WOBS_STYLES - 1,
    WOBS_SIDE_SPEC_ON,
    WOBS_SIDE_BOOK,
    WOBS_SIDE_AUTOCAST,
    WOBS_SIDE_CHOOSER,
    WOBS_SEL_AT,
    WOBS_JOB_AT = WOBS_SEL_AT + 1 + WOBS_SPELLS,
    WOBS_GEAR_AT = WOBS_JOB_AT + 8,
    WOBS_CLUE_AT = WOBS_GEAR_AT + 8,
    WOBS_REQUIRE_AT = WOBS_CLUE_AT + 8,
    WOBS_SCALARS = WOBS_REQUIRE_AT + 8,
};
#ifdef __cplusplus
static_assert(OSRS_QUEST_CONTENT_COUNT <= 129, "WOBS_EXT_AT overlaps quest bytes");
static_assert(WOBS_QUESTS <= OSRS_QUEST_OBS_SLOTS, "quest and extension bytes exceed the observation budget");
#else
_Static_assert(OSRS_QUEST_CONTENT_COUNT <= 129, "WOBS_EXT_AT overlaps quest bytes");
_Static_assert(WOBS_QUESTS <= OSRS_QUEST_OBS_SLOTS, "quest and extension bytes exceed the observation budget");
#endif

/* Selection (scalars at WOBS_SEL_AT): 128 with an inventory item selected (its inventory record carries 255 in byte 3), 255 with a
   spell selected, then 255 on the selected class of the WOBS_SPELLS classes of the agent's spellbook, 128 on the autocast setting's class
   when it is of that spellbook and not selected. */

/* Skill k (scalars at WOBS_SKILLS + 4k): base level over its minimum (10 for Hitpoints, 1 otherwise), boost (current over base), drain (base over current), xp fraction of the level. */

/* Side panel state (scalars at WOBS_SIDE_AT): 255 per active prayer (OsrsPrayer order), 255 on the current combat stance when it is
   stance 1..3 (stance 0 or an autocast all zero), auto retaliate 255 when off, special attack bar 255 when on, the spellbook (SkillBook) x64,
   the autocast attacks cast (world_autocast) 128 or 255 defensive, the autocast chooser open 128 or 255 defensive. */

/* Modal header (scalars at WOBS_MH_AT): page, pages, entry count lo/hi, then 16 bytes A..P whose meaning depends on the open
   modal (obs-action-layout.md). Zero while no modal is open. */
enum { WOBS_MH_PAGE, WOBS_MH_PAGES, WOBS_MH_COUNT_LO, WOBS_MH_COUNT_HI, WOBS_MH_A };

enum {
    WOBS_OFFICE_COFFER = WOBS_MH_A,
    WOBS_OFFICE_FEE,
    WOBS_OFFICE_GRAVE,
    WOBS_OFFICE_GRAVE_FEE,
    WOBS_OFFICE_TRANSFER_FEE,
    WOBS_OFFICE_HELD_GP,
    WOBS_OFFICE_BANK_GP,
    WOBS_OFFICE_INTRO_FEE,
    WOBS_OFFICE_INTRO_DURATION,
    WOBS_OFFICE_INTRO_PROTECTION,
    WOBS_OFFICE_INTRO_LEAVE,
};

enum {
    WOBS_INV_BYTES = 5,
    WOBS_WORN_BYTES = 4,
    WOBS_NPC_BYTES = 11,
    WOBS_PLAYER_BYTES = 8,
    WOBS_LOC_BYTES = 6,
    WOBS_OBJ_BYTES = 6,
    WOBS_GE_BYTES = 6,
    WOBS_MREC_BYTES = 6,
    WOBS_SLAYER_BYTES = 6,
};

enum {
    WOBS_INV_AT = WOBS_SCALARS,
    WOBS_WORN_AT = WOBS_INV_AT + WOBS_INV * WOBS_INV_BYTES,
    WOBS_NPC_AT = WOBS_WORN_AT + WOBS_WORN * WOBS_WORN_BYTES,
    WOBS_PLAYER_AT = WOBS_NPC_AT + WOBS_NPCS * WOBS_NPC_BYTES,
    WOBS_LOC_AT = WOBS_PLAYER_AT + WOBS_PLAYERS * WOBS_PLAYER_BYTES,
    WOBS_OBJ_AT = WOBS_LOC_AT + WOBS_LOCS * WOBS_LOC_BYTES,
    WOBS_GE_AT = WOBS_OBJ_AT + WOBS_OBJS * WOBS_OBJ_BYTES,
    WOBS_MREC_AT = WOBS_GE_AT + WOBS_GE * WOBS_GE_BYTES,
    WOBS_SLAYER_AT = WOBS_MREC_AT + WOBS_MREC * WOBS_MREC_BYTES,
    WOBS_SIZE = WOBS_SLAYER_AT + WOBS_SLAYER_BYTES,
};

/* Heads and their classes. Class 0 of every head is noop. PRIMARY: fine walk to offset (dx, dy) in -7..7 at 1 + (dx+7)*15 + dy+7,
   far walk WORLD_ENV_FAR[k], then (slot, op) pairs, then Loot of the agent's own grave. INV: (slot, iop) for every iop that is not
   equip, eat or drink, then Use of each slot (select the item; with a selection: use it or cast the selected spell on the slot, the
   selected slot deselects). EQUIP, EAT, DRINK: the slot whose item carries that verb; EQUIP then Remove of each worn record (GEAR_SLOT
   order), then worn op k + 1 of worn record s at s * WOBS_WORN_OPS + k (the equipment tab's options: a charged teleport jewel's
   destinations in its menu order, or its menu op; the slayer ring's Check). SIDE: run toggle, special bar, auto retaliate, 4 combat styles, 32 prayers in the order of the
   wiki Prayer list table, the autocast and defensive autocast buttons (open the autocast chooser, with it open Cancel). IFACE: the open
   modal's window slots,
   inventory-side slots, GE slot ops and buttons. COUNT: the amount an IFACE class uses, WeAmount + 1 (noop = 1). SPELL: class k + 1 is
   spell k of the agent's spellbook (SKILL_BOOKS), a teleport casts at once, an item or combat spell is selected; with the autocast
   chooser open it picks the autocast spell instead. With an item selected PRIMARY entity class (slot, op 1) is Use on that entity, with a
   combat spell selected PRIMARY NPC or player class (slot, op 1) casts it on that NPC or player; any walk, INV, IFACE or SPELL class deselects. */
enum { WHEAD_PRIMARY, WHEAD_INV, WHEAD_EQUIP, WHEAD_EAT, WHEAD_DRINK, WHEAD_SIDE, WHEAD_IFACE, WHEAD_COUNT, WHEAD_SPELL, WHEAD_N };

enum {
    WACT_WALK = 1,
    WACT_FAR = WACT_WALK + WOBS_GRID * WOBS_GRID,
    WACT_NPC = WACT_FAR + WOBS_FAR,
    WACT_PLAYER = WACT_NPC + WOBS_NPCS * WOBS_OPS,
    WACT_LOC = WACT_PLAYER + WOBS_PLAYERS * WOBS_PLAYER_OPS,
    WACT_OBJ = WACT_LOC + WOBS_LOCS * WOBS_OPS,
    WACT_GRAVE = WACT_OBJ + WOBS_OBJS * WOBS_OPS,
    WACT_PRIMARY = WACT_GRAVE + 1,
    WACT_INV_USE = 1 + WOBS_INV * WOBS_OPS,
    WACT_INV = WACT_INV_USE + WOBS_INV,
    WACT_SLOT = 1 + WOBS_INV,
    WACT_WORN_OP = WACT_SLOT + WOBS_WORN,
    WACT_EQUIP = WACT_WORN_OP + WOBS_WORN * WOBS_WORN_OPS,
    WACT_SIDE_RUN = 1,
    WACT_SIDE_SPECIAL,
    WACT_SIDE_RETALIATE,
    WACT_SIDE_STYLE,
    WACT_SIDE_PRAYER = WACT_SIDE_STYLE + WOBS_STYLES,
    WACT_SIDE_AUTOCAST = WACT_SIDE_PRAYER + WOBS_PRAYERS,
    WACT_SIDE_AUTOCAST_DEFENSIVE,
    WACT_SIDE,
    WACT_COUNT = 1 + WE_AMT_COUNT,
    WACT_SPELL = 1 + WOBS_SPELLS,
};

/* IFACE classes. WIN k: window slot k (bank withdraw, shop buy, GE search pick, trade remove own offer k, dialogue option k, make-X
   product k). INV k: inventory slot k (bank deposit, shop sell, GE offer, trade offer). GE s*5+j: GE slot s, j = WobsGeOp. Then
   buttons in WobsButton order. */
typedef enum { WOBS_GE_BUY, WOBS_GE_ABORT, WOBS_GE_COLLECT_ITEMS, WOBS_GE_COLLECT_NOTES, WOBS_GE_COLLECT_BANK } WobsGeOp;

typedef enum {
    WOBS_BTN_DEPOSIT_INV,
    WOBS_BTN_GE_PRICE = WOBS_BTN_DEPOSIT_INV,
    WOBS_BTN_DEPOSIT_WORN,
    WOBS_BTN_NOTE,
    WOBS_BTN_PLACEHOLDER,
    WOBS_BTN_PAGE_UP,
    WOBS_BTN_PAGE_DOWN,
    WOBS_BTN_GE_QTY,
    WOBS_BTN_GE_QTY_ADD,
    WOBS_BTN_GE_PRICE_DOWN,
    WOBS_BTN_GE_PRICE_UP,
    WOBS_BTN_GE_PRICE_GUIDE,
    WOBS_BTN_GE_CONFIRM,
    WOBS_BTN_GE_BACK,
    WOBS_BTN_GE_COLLECT_INV,
    WOBS_BTN_GE_COLLECT_BANK,
    WOBS_BTN_TRADE_ACCEPT,
    WOBS_BTN_TRADE_DECLINE,
    WOBS_BTN_CLOSE = WOBS_BTN_TRADE_DECLINE,
    WOBS_BTN_LETTER,
    WOBS_BUTTONS = WOBS_BTN_LETTER + WOBS_LETTERS,
} WobsButton;

enum {
    WIF_WIN = 1,
    WIF_INV = WIF_WIN + WOBS_WIN,
    WIF_GE = WIF_INV + WOBS_INV,
    WIF_BTN = WIF_GE + WOBS_GE * WOBS_GE_OPS,
    WACT_IFACE = WIF_BTN + WOBS_BUTTONS,
};

enum {
    WMASK_PRIMARY = 0,
    WMASK_INV = WMASK_PRIMARY + WACT_PRIMARY,
    WMASK_EQUIP = WMASK_INV + WACT_INV,
    WMASK_EAT = WMASK_EQUIP + WACT_EQUIP,
    WMASK_DRINK = WMASK_EAT + WACT_SLOT,
    WMASK_SIDE = WMASK_DRINK + WACT_SLOT,
    WMASK_IFACE = WMASK_SIDE + WACT_SIDE,
    WMASK_COUNT = WMASK_IFACE + WACT_IFACE,
    WMASK_SPELL = WMASK_COUNT + WACT_COUNT,
    WMASK_SIZE = WMASK_SPELL + WACT_SPELL,
};

#define WORLD_ACT_SIZES {WACT_PRIMARY, WACT_INV, WACT_EQUIP, WACT_SLOT, WACT_SLOT, WACT_SIDE, WACT_IFACE, WACT_COUNT, WACT_SPELL}
static const int WMASK_AT[WHEAD_N] = {WMASK_PRIMARY, WMASK_INV, WMASK_EQUIP, WMASK_EAT, WMASK_DRINK, WMASK_SIDE, WMASK_IFACE, WMASK_COUNT, WMASK_SPELL};

/* Only Cancel can be outside the current candidate list: a selected item spell may lose its last target. */
typedef enum { WOBS_SPELLS_CLEAR, WOBS_SPELLS_HELD, WOBS_SPELLS_CANCEL } WobsSpellsDrawn;

/* Client-side selection (WobsAgent.sel): none, an inventory item (sel_slot holding sel_obj), or class sel_spell of the spellbook. */
typedef enum { WOBS_SEL_NONE, WOBS_SEL_ITEM, WOBS_SEL_SPELL } WobsSel;

/* SIDE class c is WORLD_IF_BUTTON c - 1 (world_combat.h WORLD_BUTTON_*; class 1, run, is engine-owned and never a button). */

/* Player menu op (WorldInput.op) of each PLAYER class: attack (combat owner), trade with (economy owner), follow (engine). */
static const uint8_t WOBS_PLAYER_OP[WOBS_PLAYER_OPS] = {WORLD_PLAYER_ATTACK_OP, WE_PLAYER_TRADE_OP, WORLD_PLAYER_FOLLOW_OP};

/* ---- type tables: one float row per record id, row 0 empty ---- */

enum {
    WTAB_ITEM_BONUS = 13,
    WTAB_ITEM_IOPS = WTAB_ITEM_BONUS + OSRS_OBJ_BONUS_COUNT,
    WTAB_ITEM_GOPS = WTAB_ITEM_IOPS + WOBS_OPS * (WORLD_ENV_OBJ_VERB_COUNT - 1),
    WTAB_ITEM_SEM = WTAB_ITEM_GOPS + WOBS_OPS,
    WTAB_ITEM_COLS = WTAB_ITEM_SEM + 28,
    WTAB_ITEM_ROWS = WORLD_ENV_OBJ_COUNT + 1,
    WTAB_NPC_OPS = 19,
    WTAB_NPC_SEM = WTAB_NPC_OPS + WOBS_OPS * (WORLD_ENV_NPC_VERB_COUNT - 1),
    WTAB_NPC_COLS = WTAB_NPC_SEM + 17,
    WTAB_NPC_ROWS = WORLD_ENV_NPC_ROWS,
    WTAB_LOC_OPS = 3,
    WTAB_LOC_SEM = WTAB_LOC_OPS + WOBS_OPS * (WORLD_ENV_LOC_VERB_COUNT - 1),
    WTAB_LOC_COLS = WTAB_LOC_SEM + 24,
    WTAB_LOC_ROWS = WORLD_ENV_LOC_DEFS + 1,
    WTAB_PLAYER_COLS = 1,
    WTAB_PLAYER_ROWS = 2,
};

/* Checkpoint order shared by the trainer and CPU viewer: offset, slots, bytes per slot, type table. */
#define WOBS_ENCODER_BRANCHES(X) \
    X(WOBS_INV_AT,    WOBS_INV,     WOBS_INV_BYTES,    ITEM) \
    X(WOBS_WORN_AT,   WOBS_WORN,    WOBS_WORN_BYTES,   ITEM) \
    X(WOBS_NPC_AT,    WOBS_NPCS,    WOBS_NPC_BYTES,    NPC) \
    X(WOBS_PLAYER_AT, WOBS_PLAYERS, WOBS_PLAYER_BYTES, PLAYER) \
    X(WOBS_LOC_AT,    WOBS_LOCS,    WOBS_LOC_BYTES,    LOC) \
    X(WOBS_OBJ_AT,    WOBS_OBJS,    WOBS_OBJ_BYTES,    ITEM) \
    X(WOBS_GE_AT,     WOBS_GE,      WOBS_GE_BYTES,     ITEM) \
    X(WOBS_MREC_AT,   WOBS_MREC,    WOBS_MREC_BYTES,   ITEM) \
    X(WOBS_SLAYER_AT, 1,            WOBS_SLAYER_BYTES, NPC)

static inline float* wtab_alloc(void (*build)(float*), int rows, int cols) {
    float* out = (float*)malloc(sizeof(float) * (size_t)rows * (size_t)cols);
    if (!out) world_abort("world encoder: type table allocation failed");
    build(out);
    return out;
}

static inline int wtab_kind(uint32_t packed, int op) { return (int)(packed >> (3 * op) & 7); }

static inline int wobs_iop_with(uint16_t obj, int kind) {
    uint32_t ops = WORLD_ENV_OBJ_OPS[obj];
    for (int k = 0; k < WOBS_OPS; k++)
        if (wtab_kind(ops, k) == kind) return k + 1;
    return 0;
}

static inline void wtab_op_kinds(float* out, uint32_t packed, int kinds) {
    for (int k = 0; k < WOBS_OPS; k++) {
        int kind = wtab_kind(packed, k);
        if (kind) out[k * (kinds - 1) + kind - 1] = 1.0f;
    }
}

static inline float wtab_log2(double v) { return (float)(log2(1.0 + v) / 32.0); }

static inline void wtab_hash4(float* out, uint64_t key) {
    uint64_t h = world_mix64(key);
    for (int k = 0; k < 4; k++) out[k] = (float)(uint16_t)(h >> (16 * k)) / 32767.5f - 1.0f;
}

static inline float* wtab_item_sem(float* rows, uint32_t id) {
    if (id >= WORLD_ENV_OBJ_COUNT || osrs_obj_form(id) == OSRS_OBJ_FORM_ABSENT) return NULL;
    return rows + (size_t)(id + 1) * WTAB_ITEM_COLS + WTAB_ITEM_SEM;
}

static inline void wtab_item_skill(float* s, uint8_t skill, uint8_t level, uint32_t xp_tenths) {
    float lv = (float)level / 99.0f;
    float xp = (float)(log2(1.0 + (double)xp_tenths / 10.0) / 16.0);
    if (lv > s[21]) s[21] = lv;
    if (xp > s[22]) {
        s[22] = xp;
        if (skill < OSRS_SKILL_COUNT) s[23] = (float)(skill + 1) / 24.0f;
    } else if (s[23] == 0.0f && skill < OSRS_SKILL_COUNT) {
        s[23] = (float)(skill + 1) / 24.0f;
    }
}

/** Item table: row obj + 1. Writes WTAB_ITEM_ROWS x WTAB_ITEM_COLS floats. */
static inline void wtab_items(float* rows) {
    memset(rows, 0, sizeof(float) * WTAB_ITEM_ROWS * WTAB_ITEM_COLS);
    for (uint32_t id = 0; id < WORLD_ENV_OBJ_COUNT; id++) {
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_ABSENT) continue;
        float* r = rows + (size_t)(id + 1) * WTAB_ITEM_COLS;
        float* s = r + WTAB_ITEM_SEM;
        r[0] = osrs_obj_form(id) == OSRS_OBJ_FORM_CERT;
        r[1] = (float)osrs_obj_has(id, OSRS_OBJ_STACKABLE);
        r[2] = (float)osrs_obj_has(id, OSRS_OBJ_MEMBERS);
        r[3] = (float)osrs_obj_has(id, OSRS_OBJ_TRADEABLE);
        r[4] = (float)osrs_obj_has(id, OSRS_OBJ_GE_TRADEABLE);
        r[5] = wtab_log2((double)osrs_obj_value(id));
        r[6] = wtab_log2((double)osrs_obj_high_alch(id));
        r[7] = wtab_log2((double)wm_liquidation_value(id));
        r[8] = (float)osrs_obj_held_weight_g(id) / 32768.0f;
        const OsrsObjEquip* e = osrs_obj_equip(id);
        if (e) {
            r[9] = 1.0f;
            r[10] = (float)e->wearpos[0] / 16.0f;
            r[11] = (float)e->attack_speed / 16.0f;
            r[12] = (float)osrs_obj_equip_two_handed(e);
            for (int b = 0; b < OSRS_OBJ_BONUS_COUNT; b++) r[WTAB_ITEM_BONUS + b] = (float)e->bonus[b] / 256.0f;
            for (int q = 0; q < 2; q++)
                if (e->req_skill[q] < OSRS_SKILL_COUNT) wtab_item_skill(s, e->req_skill[q], e->req_level[q], 0);
        }
        uint8_t cat = OSRS_WEAPON_CATEGORY[id];
        if (cat == WORLD_CATEGORY_STAFF || cat == WORLD_CATEGORY_BLADED_STAFF ||
            (cat < WORLD_WEAPON_CATEGORIES && WORLD_WEAPON_STYLES[cat].type[0] == WORLD_TYPE_MAGIC))
            s[15] = 0.75f;
        uint32_t ops = WORLD_ENV_OBJ_OPS[id];
        wtab_op_kinds(r + WTAB_ITEM_IOPS, ops, WORLD_ENV_OBJ_VERB_COUNT);
        for (int k = 0; k < WOBS_OPS; k++) r[WTAB_ITEM_GOPS + k] = (float)(ops >> (15 + k) & 1);
    }
    for (int i = 0; i < OSRS_CONSUMABLE_COUNT; i++) {
        const OsrsConsumable* c = &OSRS_CONSUMABLES[i];
        float* s = wtab_item_sem(rows, c->obj);
        if (!s) continue;
        if (c->kind == OSRS_CONSUMABLE_POTION) s[2] = 1.0f;
        else s[1] = c->heal ? (float)c->heal / 32.0f : 0.5f;
    }
    for (int i = 0; i < OSRS_RANGED_OBJ_COUNT; i++) {
        const OsrsRangedObj* ro = &OSRS_RANGED_OBJS[i];
        float* s = wtab_item_sem(rows, ro->obj);
        if (!s) continue;
        if (ro->kind == OSRS_RANGED_AMMO) s[14] = 1.0f;
        else if (ro->kind <= OSRS_RANGED_CHINCHOMPA) s[14] = -1.0f;
        wtab_item_skill(s, OSRS_SKILL_RANGED, ro->level, 0);
    }
    for (int i = 0; i < WORLD_BLOWPIPE_DART_COUNT; i++) {
        float* s = wtab_item_sem(rows, WORLD_BLOWPIPE_DARTS[i]);
        if (s) s[14] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_RUNE_STAVES) / sizeof(SKILL_RUNE_STAVES[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_RUNE_STAVES[i].obj);
        if (s) s[15] = 1.0f;
        s = wtab_item_sem(rows, SKILL_RUNE_STAVES[i].rune_a);
        if (s) s[7] = 1.0f;
        s = wtab_item_sem(rows, SKILL_RUNE_STAVES[i].rune_b);
        if (s) s[7] = 1.0f;
    }
    for (int i = 0; i < WORLD_JEWEL_OBJ_COUNT; i++) {
        float* s = wtab_item_sem(rows, WORLD_JEWEL_OBJS[i].obj);
        if (s && s[15] == 0.0f) s[15] = 0.5f;
    }
    for (int ri = 0; ri < SKILL_ROW_COUNT; ri++) {
        const SkillRow* sr = &SKILL_ROWS[ri];
        int has_chisel = 0;
        if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_CRAFTING)
            for (int r = 0; r < sr->req_count; r++)
                if (SKILL_GROUP_OBJS[SKILL_GROUP_OFF[SKILL_REQS[sr->req_first + r]]] == 1755) has_chisel = 1;
        for (int i = 0; i < sr->in_count; i++) {
            uint16_t obj = SKILL_IO[sr->io_first + i].obj;
            float* s = wtab_item_sem(rows, obj);
            if (!s) continue;
            s[19] = 1.0f;
            wtab_item_skill(s, sr->skill, sr->level, sr->xp_tenths);
            if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_COOKING) s[0] = 1.0f;
            if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_SMITHING && (sr->facility_mask & SKILL_FACILITY_FURNACE)) s[3] = 1.0f;
            if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_SMITHING && (sr->facility_mask & SKILL_FACILITY_ANVIL)) s[4] = 1.0f;
            if (sr->kind == SKILL_ROW_FIREMAKING) s[5] = 1.0f;
            if (sr->kind == SKILL_ROW_RUNECRAFT && s[8] == 0.0f) s[8] = 0.5f;
            if (sr->kind == SKILL_ROW_SPELL && !(SKILL_SPELL[sr->aux].type == SKILL_SPELL_ITEM && i == 0)) s[7] = 1.0f;
            if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_HERBLORE && (sr->flags & SKILL_ROW_HELD_ALL) && s[9] == 0.0f) s[9] = 0.5f;
            if (has_chisel && s[10] == 0.0f) s[10] = 0.5f;
            if (sr->kind == SKILL_ROW_TAN && obj != SKILL_COINS_OBJ && s[11] == 0.0f) s[11] = 0.5f;
            if (sr->kind == SKILL_ROW_PLANT) s[12] = 1.0f;
            if (sr->kind == SKILL_ROW_BURY) s[16] = 1.0f;
        }
        for (int i = 0; i < sr->out_count; i++) {
            uint16_t obj = SKILL_IO[sr->io_first + sr->in_count + i].obj;
            float* s = wtab_item_sem(rows, obj);
            if (!s) continue;
            s[20] = 1.0f;
            wtab_item_skill(s, sr->skill, sr->level, sr->xp_tenths);
            if (sr->kind == SKILL_ROW_GATHER_NPC && sr->skill == OSRS_SKILL_FISHING) s[0] = 1.0f;
            if (sr->kind == SKILL_ROW_GATHER_LOC && sr->skill == OSRS_SKILL_MINING) s[3] = 1.0f;
            if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_SMITHING && (sr->facility_mask & SKILL_FACILITY_FURNACE)) s[4] = 1.0f;
            if (sr->kind == SKILL_ROW_GATHER_LOC && sr->skill == OSRS_SKILL_WOODCUTTING) s[5] = 1.0f;
            if (sr->kind == SKILL_ROW_RUNECRAFT) s[7] = 1.0f;
            if (sr->kind == SKILL_ROW_PRODUCE && sr->skill == OSRS_SKILL_HERBLORE) {
                if (sr->flags & SKILL_ROW_HELD_ALL) s[9] = 1.0f;
                else if (s[2] == 0.0f) s[2] = 0.5f;
            }
            if (has_chisel) s[10] = 1.0f;
            if (sr->kind == SKILL_ROW_TAN) s[11] = 1.0f;
        }
        for (int t = 0; t < sr->tier_count; t++) {
            const SkillTier* ti = &SKILL_TIERS[sr->tier_first + t];
            if (!(ti->cond & SKILL_TIER_TOOL)) continue;
            for (uint16_t j = SKILL_GROUP_OFF[ti->group]; j < SKILL_GROUP_OFF[ti->group + 1]; j++) {
                float* s = wtab_item_sem(rows, SKILL_GROUP_OBJS[j]);
                if (s) wtab_item_skill(s, sr->skill, ti->level, 0);
            }
        }
    }
    for (size_t i = 0; i < sizeof(SKILL_GROUP_OBJS) / sizeof(SKILL_GROUP_OBJS[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_GROUP_OBJS[i]);
        if (s) s[13] = 1.0f;
    }
    static const uint16_t extra_tools[] = {SKILL_LOCKPICK_OBJ, SKILL_SHEARS_OBJ, SKILL_FARM_RAKE, SKILL_FARM_DIBBER,
                                           SKILL_FARM_SPADE, SKILL_FARM_SECATEURS, SKILL_FARM_MAGIC_SECATEURS, SKILL_FARM_PLANT_CURE};
    for (size_t i = 0; i < sizeof(extra_tools) / sizeof(extra_tools[0]); i++) {
        float* s = wtab_item_sem(rows, extra_tools[i]);
        if (s) s[13] = 1.0f;
    }
    for (uint16_t o = SKILL_FARM_WATERING_CAN_0; o <= SKILL_FARM_WATERING_CAN_8; o++) {
        float* s = wtab_item_sem(rows, o);
        if (s) s[13] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_TRAPS) / sizeof(SKILL_TRAPS[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_TRAPS[i].obj);
        if (s) { s[13] = 1.0f; wtab_item_skill(s, OSRS_SKILL_HUNTER, SKILL_TRAPS[i].level, 0); }
    }
    for (size_t i = 0; i < sizeof(SKILL_HUNT) / sizeof(SKILL_HUNT[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_HUNT[i].trap_obj);
        if (s) s[13] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_RUINS[i].talisman);
        if (s) s[8] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_GEM_TABLE) / sizeof(SKILL_GEM_TABLE[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_GEM_TABLE[i].obj);
        if (s) s[10] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_CROP) / sizeof(SKILL_CROP[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_CROP[i].crop_obj);
        if (!s) continue;
        if (SKILL_CROP[i].patch == SKILL_PATCH_HERB) s[9] = 1.0f;
        if (s[12] == 0.0f) s[12] = 0.25f;
        s[20] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_COMPOSTS) / sizeof(SKILL_COMPOSTS[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_COMPOSTS[i].obj);
        if (s && s[12] == 0.0f) s[12] = 0.5f;
    }
    for (size_t i = 0; i < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_FORAGE[i].in_obj);
        if (s) s[19] = 1.0f;
        s = wtab_item_sem(rows, SKILL_FORAGE[i].out_obj);
        if (s) s[20] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(SKILL_LOOT) / sizeof(SKILL_LOOT[0]); i++) {
        float* s = wtab_item_sem(rows, SKILL_LOOT[i].obj);
        if (s) s[20] = 1.0f;
    }
    for (int i = 0; i < WCN_PLANK_COUNT; i++) {
        float* s = wtab_item_sem(rows, WCN_PLANKS[i].logs);
        if (s) s[5] = 1.0f;
        s = wtab_item_sem(rows, WCN_PLANKS[i].plank);
        if (s) s[6] = 1.0f;
    }
    for (int i = 0; i < WCN_MAT_COUNT; i++) {
        float* s = wtab_item_sem(rows, WCN_MATS[i].obj);
        if (s && s[6] == 0.0f) s[6] = 0.5f;
    }
    for (int i = 0; i < WCN_OPT_COUNT; i++) {
        float* s = wtab_item_sem(rows, WCN_OPTS[i].obj);
        if (s) wtab_item_skill(s, OSRS_SKILL_CONSTRUCTION, WCN_OPTS[i].level, WCN_OPTS[i].xp_tenths);
    }
    for (int t = 0; t < OSRS_QUEST_TRIGGER_COUNT; t++) {
        const OsrsQuestTrigger* qt = &OSRS_QUEST_TRIGGERS[t];
        if (qt->kind == OSRS_QT_OPHELD || qt->kind == OSRS_QT_OPOBJ || qt->kind == OSRS_QT_OBTAIN || qt->kind == OSRS_QT_USE_ON_HELD) {
            float* s = wtab_item_sem(rows, qt->type);
            if (s) s[17] = 1.0f;
        }
        if (qt->kind == OSRS_QT_USE_ON_NPC || qt->kind == OSRS_QT_USE_ON_LOC || qt->kind == OSRS_QT_USE_ON_OBJ || qt->kind == OSRS_QT_USE_ON_HELD) {
            float* s = wtab_item_sem(rows, qt->obj);
            if (s) s[17] = 1.0f;
        }
    }
    for (size_t i = 0; i < sizeof(OSRS_QUEST_WEAR) / sizeof(OSRS_QUEST_WEAR[0]); i++) {
        float* s = wtab_item_sem(rows, OSRS_QUEST_WEAR[i][0]);
        if (s) s[17] = 1.0f;
    }
    for (size_t i = 0; i < sizeof(OSRS_QUEST_HARM) / sizeof(OSRS_QUEST_HARM[0]); i++) {
        float* s = wtab_item_sem(rows, OSRS_QUEST_HARM[i][0]);
        if (s) s[17] = 1.0f;
    }
    for (int n = 0; n < OSRS_QUEST_NODE_COUNT; n++) {
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
        if (x->kind == OSRS_QN_PAGE_OBJBOX ||
            (x->kind == OSRS_QN_BRANCH &&
             (x->a == OSRS_QC_HAS || x->a == OSRS_QC_WORN || x->a == OSRS_QC_OWNS || x->a == OSRS_QC_USED || x->a == OSRS_QC_OBJ_AT)) ||
            (x->kind == OSRS_QN_EFFECT &&
             (x->a == OSRS_QE_INV_ADD || x->a == OSRS_QE_INV_DEL || x->a == OSRS_QE_DELIVER || x->a == OSRS_QE_DROP ||
              x->a == OSRS_QE_DROP_AT || x->a == OSRS_QE_DROP_ALL || x->a == OSRS_QE_WORN_DEL || x->a == OSRS_QE_INV_ADD_VAR ||
              x->a == OSRS_QE_SWAP))) {
            float* s = wtab_item_sem(rows, x->b);
            if (s) s[17] = 1.0f;
            if (x->kind == OSRS_QN_EFFECT && x->a == OSRS_QE_SWAP) {
                s = wtab_item_sem(rows, (uint32_t)x->c);
                if (s) s[17] = 1.0f;
            }
        }
    }
    static const uint16_t currencies[] = {SKILL_COINS_OBJ, SKILL_MARK_OF_GRACE_OBJ, 4278, 6306, 6529, 13204};
    for (size_t i = 0; i < sizeof(currencies) / sizeof(currencies[0]); i++) {
        float* s = wtab_item_sem(rows, currencies[i]);
        if (s) s[18] = 1.0f;
    }
    for (uint32_t id = 0; id < WORLD_ENV_OBJ_COUNT; id++) {
        if (osrs_obj_form(id) != OSRS_OBJ_FORM_CERT) continue;
        uint16_t u = osrs_obj_uncert((uint16_t)id);
        float* dst = wtab_item_sem(rows, id);
        float* src = u != id ? wtab_item_sem(rows, u) : NULL;
        if (dst && src) memcpy(dst, src, sizeof(float) * 24);
    }
    for (uint32_t id = 0; id < WORLD_ENV_OBJ_COUNT; id++) {
        float* s = wtab_item_sem(rows, id);
        if (s) wtab_hash4(s + 24, 0x4954454D00000000ull | (uint64_t)id);
    }
}

/** Npc table: row WORLD_ENV_NPC_ROW_OF_ID[npc]. */
static inline void wtab_npcs(float* rows) {
    memset(rows, 0, sizeof(float) * WTAB_NPC_ROWS * WTAB_NPC_COLS);
    for (int i = 1; i < WTAB_NPC_ROWS; i++) {
        const WorldEnvNpcRow* n = &WORLD_ENV_NPC[i];
        float* r = rows + (size_t)i * WTAB_NPC_COLS;
        r[0] = n->combat_level > 0 ? (float)n->combat_level / 256.0f : 0.0f;
        r[1] = (float)n->size / 8.0f;
        if (osrs_npc_has_def(n->npc)) {
            uint32_t d = osrs_npc_def_index(n->npc);
            const OsrsNpcDef* def = &OSRS_NPC_DEFS[d];
            const OsrsNpcCombat* c = &OSRS_NPC_COMBAT[d];
            r[2] = 1.0f;
            r[3] = (float)(log2(1.0 + def->hp) / 16.0);
            r[4] = (float)def->max_hit / 128.0f;
            r[5] = (float)def->attack_speed / 16.0f;
            r[6] = (float)!!(def->flags & OSRS_NPC_AGGRESSIVE);
            r[7] = (float)!!(def->flags & (OSRS_NPC_POISONOUS | OSRS_NPC_VENOMOUS));
            r[8] = (float)!!(def->flags & OSRS_NPC_BOSS);
            r[9] = (float)world_npc_melee_style(def->styles);
            r[10] = (float)!!(def->styles & OSRS_NPC_STYLE_MAGIC);
            r[11] = (float)!!(def->styles & OSRS_NPC_STYLE_RANGED);
            r[12] = (float)!!(def->styles & OSRS_NPC_STYLE_DRAGONFIRE);
            r[13] = (float)c->att_level / 512.0f;
            r[14] = (float)c->def_level / 512.0f;
            if (c->weak_pct) r[15 + c->weak_element] = (float)c->weak_pct / 100.0f;
            uint8_t slv = WORLD_SLAYER_DEF_LEVEL[d];
            if (slv || WORLD_SLAYER_DEF_TASK[d][0]) {
                r[WTAB_NPC_SEM + 7] = slv ? (float)slv / 99.0f : 0.1f;
                float sxp = (float)(log2(1.0 + (double)WORLD_SLAYER_DEF_XP[d] / 10.0) / 16.0);
                if (sxp > r[WTAB_NPC_SEM + 10]) r[WTAB_NPC_SEM + 10] = sxp;
            }
        }
        wtab_op_kinds(r + WTAB_NPC_OPS, n->ops, WORLD_ENV_NPC_VERB_COUNT);
    }
    for (int ri = 0; ri < SKILL_ROW_COUNT; ri++) {
        const SkillRow* sr = &SKILL_ROWS[ri];
        if (sr->kind != SKILL_ROW_PICKPOCKET && sr->kind != SKILL_ROW_TRAP && sr->kind != SKILL_ROW_TAN) continue;
        if (sr->target == SKILL_NONE16) continue;
        uint32_t a = SKILL_TARGET_OFF[sr->target], b = SKILL_TARGET_OFF[sr->target + 1];
        for (uint32_t t = a; t < b; t++) {
            uint32_t npc = SKILL_TARGET_IDS[t];
            if (npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
            uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
            if (!row) continue;
            float* s = rows + (size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM;
            if (sr->kind == SKILL_ROW_PICKPOCKET) {
                s[0] = 1.0f;
                if (sr->aux != SKILL_NONE16 && SKILL_THIEVE[sr->aux].damage_max != SKILL_NONE8)
                    s[11] = (float)SKILL_THIEVE[sr->aux].damage_max / 16.0f;
            } else if (sr->kind == SKILL_ROW_TRAP) {
                s[2] = 1.0f;
            } else {
                s[8] = 1.0f;
            }
            float lv = (float)sr->level / 99.0f;
            float xp = (float)(log2(1.0 + (double)sr->xp_tenths / 10.0) / 16.0);
            if (lv > s[9]) s[9] = lv;
            if (xp > s[10]) s[10] = xp;
        }
    }
    for (size_t k = 0; k < sizeof(SKILL_NPC_OPS) / sizeof(SKILL_NPC_OPS[0]); k++) {
        uint32_t npc = SKILL_NPC_OPS[k].npc;
        if (npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
        if (!row) continue;
        float* s = rows + (size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM;
        s[1] = 1.0f;
        uint16_t r0 = SKILL_NPC_OPS[k].row;
        for (int j = 0; j < SKILL_NPC_OPS[k].count; j++) {
            const SkillRow* sr = &SKILL_ROWS[r0 + j];
            float lv = (float)sr->level / 99.0f;
            float xp = (float)(log2(1.0 + (double)sr->xp_tenths / 10.0) / 16.0);
            if (lv > s[9]) s[9] = lv;
            if (xp > s[10]) s[10] = xp;
        }
    }
    for (int k = 0; k < WE_NPC_BINDING_COUNT; k++) {
        uint16_t npc = WE_NPC_BINDINGS[k].key;
        if (npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
        if (!row) continue;
        float* s = rows + (size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM;
        uint8_t role = WE_NPC_BINDINGS[k].role;
        if (role == WE_ROLE_SHOP) {
            s[3] = 1.0f;
        } else {
            float v = role == WE_ROLE_EXCHANGE ? 1.0f : role == WE_ROLE_BANK ? 0.5f : 0.25f;
            if (v > s[4]) s[4] = v;
        }
    }
    for (int m = 0; m < WORLD_SLAYER_MASTER_COUNT; m++) {
        for (int j = 0; j < 2; j++) {
            uint16_t npc = WORLD_SLAYER_MASTERS[m].npc[j];
            if (!npc || npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
            uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
            if (!row) continue;
            float* s = rows + (size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM;
            s[6] = (float)(m + 1) / (float)WORLD_SLAYER_MASTER_COUNT;
        }
    }
    for (size_t k = 0; k < sizeof(SKILL_SHEAR) / sizeof(SKILL_SHEAR[0]); k++) {
        uint32_t npc = SKILL_SHEAR[k].npc;
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
            rows[(size_t)WORLD_ENV_NPC_ROW_OF_ID[npc] * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] = 1.0f;
    }
    for (size_t k = 0; k < sizeof(SKILL_GARDENERS) / sizeof(SKILL_GARDENERS[0]); k++) {
        uint32_t npc = SKILL_GARDENERS[k].npc;
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
            rows[(size_t)WORLD_ENV_NPC_ROW_OF_ID[npc] * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] = 1.0f;
    }
    for (size_t k = 0; k < sizeof(SKILL_LEPRECHAUNS) / sizeof(SKILL_LEPRECHAUNS[0]); k++) {
        uint32_t npc = SKILL_LEPRECHAUNS[k];
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
            rows[(size_t)WORLD_ENV_NPC_ROW_OF_ID[npc] * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] = 1.0f;
    }
    for (size_t k = 0; k < sizeof(SKILL_ESS_TELEPORTERS) / sizeof(SKILL_ESS_TELEPORTERS[0]); k++) {
        uint32_t npc = SKILL_ESS_TELEPORTERS[k].npc;
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc]) {
            uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
            rows[(size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] = 1.0f;
            rows[(size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM + 12] = 1.0f;
        }
    }
    for (int k = 0; k < WORLD_ENV_NPC_TRAVELS; k++) {
        uint16_t npc = WORLD_ENV_NPC_TRAVEL[k].view;
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
            rows[(size_t)WORLD_ENV_NPC_ROW_OF_ID[npc] * WTAB_NPC_COLS + WTAB_NPC_SEM + 12] = 1.0f;
    }
    static const uint16_t con_npcs[] = {WCN_NPC_SAWMILL, WCN_NPC_ESTATE_AGENT};
    for (size_t k = 0; k < sizeof(con_npcs) / sizeof(con_npcs[0]); k++) {
        uint16_t npc = con_npcs[k];
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
            rows[(size_t)WORLD_ENV_NPC_ROW_OF_ID[npc] * WTAB_NPC_COLS + WTAB_NPC_SEM + 8] = 1.0f;
    }
    for (int t = 0; t < OSRS_QUEST_TRIGGER_COUNT; t++) {
        const OsrsQuestTrigger* qt = &OSRS_QUEST_TRIGGERS[t];
        if (qt->kind != OSRS_QT_OPNPC && qt->kind != OSRS_QT_USE_ON_NPC && qt->kind != OSRS_QT_KILL) continue;
        if (qt->type >= WORLD_ENV_NPC_ID_LIMIT) continue;
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[qt->type];
        if (row) rows[(size_t)row * WTAB_NPC_COLS + WTAB_NPC_SEM + 5] = 1.0f;
    }
    for (int i = 1; i < WTAB_NPC_ROWS; i++)
        wtab_hash4(rows + (size_t)i * WTAB_NPC_COLS + WTAB_NPC_SEM + 13, 0x4E50435F00000000ull | (uint64_t)WORLD_ENV_NPC[i].npc);
}

/** Loc table: row shown def + 1. */
static inline void wtab_locs(float* rows) {
    memset(rows, 0, sizeof(float) * WTAB_LOC_ROWS * WTAB_LOC_COLS);
    uint16_t* row_of_cid = (uint16_t*)calloc(65536, sizeof(uint16_t));
    if (!row_of_cid) world_abort("wtab_locs allocation failed");
    for (int d = 0; d < WORLD_ENV_LOC_DEFS; d++) {
        uint32_t v = WORLD_ENV_LOC[d];
        float* r = rows + (size_t)(d + 1) * WTAB_LOC_COLS;
        float* s = r + WTAB_LOC_SEM;
        r[0] = (float)(v >> 16 & 0xFF) / 16.0f;
        r[1] = (float)(v >> 24) / 16.0f;
        r[2] = (float)(v >> 15 & 1);
        wtab_op_kinds(r + WTAB_LOC_OPS, v, WORLD_ENV_LOC_VERB_COUNT);
        int climb_ops = 0;
        for (int k = 0; k < WOBS_OPS; k++) {
            int kind = wtab_kind(v, k);
            if (kind == WORLD_ENV_LOC_VERB_DOOR) s[17] = 1.0f;
            if (kind == WORLD_ENV_LOC_VERB_CLIMB) climb_ops++;
        }
        if (climb_ops) s[18] = climb_ops >= 2 ? 1.0f : 0.5f;
        uint16_t cid = WORLD_ENV_LOC_CACHE_ID[d];
        if (wso_ess_portal(cid) || cid - WSO_OBELISK_LOC < WSO_OBELISKS || cid == 29495u || cid == 29560u) s[19] = 1.0f;
        for (size_t tk = 0; tk < sizeof(WORLD_TELEBLOCK_LOCS) / sizeof(WORLD_TELEBLOCK_LOCS[0]); tk++)
            if (cid == WORLD_TELEBLOCK_LOCS[tk]) s[19] = 1.0f;
        row_of_cid[cid] = (uint16_t)(d + 1);
    }
    for (int ri = 0; ri < SKILL_ROW_COUNT; ri++) {
        const SkillRow* sr = &SKILL_ROWS[ri];
        if (sr->target == SKILL_NONE16) continue;
        int role = -1;
        if (sr->kind == SKILL_ROW_GATHER_LOC) role = sr->skill == OSRS_SKILL_MINING ? 0 : sr->skill == OSRS_SKILL_WOODCUTTING ? 1 : 5;
        else if (sr->kind == SKILL_ROW_STALL || sr->kind == SKILL_ROW_CHEST) role = 2;
        else if (sr->kind == SKILL_ROW_OBSTACLE) role = 3;
        else if (sr->kind == SKILL_ROW_RUNECRAFT) role = 4;
        else if (sr->kind == SKILL_ROW_PLANT) role = 5;
        if (role < 0) continue;
        uint16_t out_obj = sr->out_count ? SKILL_IO[sr->io_first + sr->in_count].obj : OSRS_OBJ_NONE;
        float out_val = out_obj != OSRS_OBJ_NONE ? wtab_log2((double)wm_liquidation_value(out_obj)) : 0.0f;
        float lv = (float)sr->level / 99.0f;
        float xp = (float)(log2(1.0 + (double)sr->xp_tenths / 10.0) / 16.0);
        uint32_t a = SKILL_TARGET_OFF[sr->target], b = SKILL_TARGET_OFF[sr->target + 1];
        for (uint32_t t = a; t < b; t++) {
            uint32_t cid = SKILL_TARGET_IDS[t];
            if (cid >= 65536 || !row_of_cid[cid]) continue;
            uint16_t row = row_of_cid[cid];
            float* s = rows + (size_t)row * WTAB_LOC_COLS + WTAB_LOC_SEM;
            s[role] = 1.0f;
            if (lv > s[14]) s[14] = lv;
            if (xp > s[15]) s[15] = xp;
            if (out_val > s[16]) s[16] = out_val;
        }
    }
    for (size_t k = 0; k < sizeof(SKILL_FACILITY_LOCS) / sizeof(SKILL_FACILITY_LOCS[0]); k++) {
        uint32_t cid = SKILL_FACILITY_LOCS[k].loc;
        if (cid >= 65536 || !row_of_cid[cid]) continue;
        uint16_t row = row_of_cid[cid];
        uint16_t fm = SKILL_FACILITY_LOCS[k].facility_mask;
        float* s = rows + (size_t)row * WTAB_LOC_COLS + WTAB_LOC_SEM;
        if (fm & (SKILL_FACILITY_FIRE | SKILL_FACILITY_RANGE | SKILL_FACILITY_RANGE_LUMBRIDGE | SKILL_FACILITY_RANGE_HOSIDIUS)) s[7] = 1.0f;
        if (fm & SKILL_FACILITY_FURNACE) s[8] = 1.0f;
        if (fm & SKILL_FACILITY_ANVIL) s[9] = 1.0f;
        if (fm & ~(SKILL_FACILITY_FIRE | SKILL_FACILITY_RANGE | SKILL_FACILITY_RANGE_LUMBRIDGE | SKILL_FACILITY_RANGE_HOSIDIUS | SKILL_FACILITY_FURNACE | SKILL_FACILITY_ANVIL))
            s[10] = 1.0f;
    }
    for (size_t k = 0; k < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); k++) {
        uint32_t cid = SKILL_FORAGE[k].loc;
        if (cid >= 65536 || !row_of_cid[cid]) continue;
        uint16_t row = row_of_cid[cid];
        float* s = rows + (size_t)row * WTAB_LOC_COLS + WTAB_LOC_SEM;
        s[5] = 1.0f;
        if (SKILL_FORAGE[k].out_obj != SKILL_NONE16) {
            float v = wtab_log2((double)wm_liquidation_value(SKILL_FORAGE[k].out_obj));
            if (v > s[16]) s[16] = v;
        }
    }
    for (size_t k = 0; k < sizeof(SKILL_PRAY_AT) / sizeof(SKILL_PRAY_AT[0]); k++) {
        uint32_t cid = SKILL_PRAY_AT[k].loc;
        if (cid < 65536 && row_of_cid[cid]) rows[(size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM + 6] = 1.0f;
    }
    for (size_t k = 0; k < sizeof(SKILL_ALTARS) / sizeof(SKILL_ALTARS[0]); k++) {
        uint32_t cid = SKILL_ALTARS[k].loc;
        if (cid < 65536 && row_of_cid[cid]) rows[(size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM + 6] = 1.0f;
    }
    for (size_t k = 0; k < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); k++) {
        uint32_t rc[2] = {SKILL_RUINS[k].ruins_loc, SKILL_RUINS[k].portal_loc};
        for (int j = 0; j < 2; j++) {
            if (rc[j] >= 65536 || !row_of_cid[rc[j]]) continue;
            uint16_t row = row_of_cid[rc[j]];
            float* s = rows + (size_t)row * WTAB_LOC_COLS + WTAB_LOC_SEM;
            s[4] = 1.0f;
            s[19] = j == 0 ? 1.0f : -1.0f;
        }
    }
    for (int k = 0; k < SKILL_SHORTCUT_COUNT; k++) {
        uint32_t cid = SKILL_SHORTCUT[k].loc;
        if (cid >= 65536 || !row_of_cid[cid]) continue;
        uint16_t row = row_of_cid[cid];
        float* s = rows + (size_t)row * WTAB_LOC_COLS + WTAB_LOC_SEM;
        s[3] = 1.0f;
        float xp = (float)(log2(1.0 + (double)SKILL_SHORTCUT[k].xp_tenths / 10.0) / 16.0);
        if (xp > s[15]) s[15] = xp;
    }
    for (size_t k = 0; k < sizeof(SKILL_DOORS) / sizeof(SKILL_DOORS[0]); k++) {
        uint32_t cid = SKILL_DOORS[k].loc;
        if (cid < 65536 && row_of_cid[cid]) {
            float* s = rows + (size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM;
            s[13] = 1.0f;
            s[17] = 1.0f;
        }
    }
    for (size_t k = 0; k < sizeof(SKILL_DEPLETED) / sizeof(SKILL_DEPLETED[0]); k++) {
        uint32_t cid = SKILL_DEPLETED[k].depleted;
        if (cid < 65536 && row_of_cid[cid]) rows[(size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM + 13] = -1.0f;
    }
    for (int k = 0; k < WE_LOC_BINDING_COUNT; k++) {
        uint16_t def = WE_LOC_BINDINGS[k].key;
        if (def >= WORLD_ENV_LOC_DEFS) continue;
        uint16_t row = (uint16_t)(def + 1);
        float v = (float)WE_LOC_BINDINGS[k].role / 8.0f;
        float* s = rows + (size_t)row * WTAB_LOC_COLS + WTAB_LOC_SEM;
        if (v > s[11]) s[11] = v;
    }
    if (WCN_LOC_PORTAL_RIMMINGTON < 65536 && row_of_cid[WCN_LOC_PORTAL_RIMMINGTON]) {
        float* s = rows + (size_t)row_of_cid[WCN_LOC_PORTAL_RIMMINGTON] * WTAB_LOC_COLS + WTAB_LOC_SEM;
        s[10] = 1.0f, s[19] = 1.0f;
    }
    if (WCN_LOC_EXIT_PORTAL < 65536 && row_of_cid[WCN_LOC_EXIT_PORTAL]) {
        float* s = rows + (size_t)row_of_cid[WCN_LOC_EXIT_PORTAL] * WTAB_LOC_COLS + WTAB_LOC_SEM;
        s[10] = 1.0f, s[19] = -1.0f;
    }
    for (int k = 0; k < WCN_HOT_LOC_COUNT; k++) {
        uint32_t cid = WCN_HOT_LOCS[k].loc;
        if (cid < 65536 && row_of_cid[cid]) rows[(size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM + 10] = 1.0f;
    }
    for (int k = 0; k < WCN_BUILT_COUNT; k++) {
        uint32_t cid = WCN_BUILT[k].loc;
        if (cid < 65536 && row_of_cid[cid]) rows[(size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM + 10] = 1.0f;
    }
    if (WCN_LOC_DOOR_L < 65536 && row_of_cid[WCN_LOC_DOOR_L])
        rows[(size_t)row_of_cid[WCN_LOC_DOOR_L] * WTAB_LOC_COLS + WTAB_LOC_SEM + 10] = 1.0f;
    if (WCN_LOC_DOOR_R < 65536 && row_of_cid[WCN_LOC_DOOR_R])
        rows[(size_t)row_of_cid[WCN_LOC_DOOR_R] * WTAB_LOC_COLS + WTAB_LOC_SEM + 10] = 1.0f;
    for (size_t k = 0; k < sizeof(SKILL_TRAPS) / sizeof(SKILL_TRAPS[0]); k++) {
        if (SKILL_TRAPS[k].set_loc < 65536 && row_of_cid[SKILL_TRAPS[k].set_loc]) {
            float* s = rows + (size_t)row_of_cid[SKILL_TRAPS[k].set_loc] * WTAB_LOC_COLS + WTAB_LOC_SEM;
            s[5] = 0.5f, s[13] = 0.25f;
        }
        if (SKILL_TRAPS[k].failed_loc < 65536 && row_of_cid[SKILL_TRAPS[k].failed_loc]) {
            float* s = rows + (size_t)row_of_cid[SKILL_TRAPS[k].failed_loc] * WTAB_LOC_COLS + WTAB_LOC_SEM;
            s[5] = 0.5f, s[13] = -0.5f;
        }
    }
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        if (SKILL_ROWS[r].kind != SKILL_ROW_TRAP) continue;
        uint32_t cid = SKILL_HUNT[SKILL_ROWS[r].aux].caught_loc;
        if (cid < 65536 && row_of_cid[cid]) {
            float* s = rows + (size_t)row_of_cid[cid] * WTAB_LOC_COLS + WTAB_LOC_SEM;
            s[5] = 1.0f, s[13] = 0.5f;
        }
    }
    for (int t = 0; t < OSRS_QUEST_TRIGGER_COUNT; t++) {
        const OsrsQuestTrigger* qt = &OSRS_QUEST_TRIGGERS[t];
        if (qt->kind != OSRS_QT_OPLOC && qt->kind != OSRS_QT_USE_ON_LOC) continue;
        if (!row_of_cid[qt->type]) continue;
        rows[(size_t)row_of_cid[qt->type] * WTAB_LOC_COLS + WTAB_LOC_SEM + 12] = 1.0f;
    }
    for (int d = 0; d < WORLD_ENV_LOC_DEFS; d++)
        wtab_hash4(rows + (size_t)(d + 1) * WTAB_LOC_COLS + WTAB_LOC_SEM + 20, 0x4C4F435F00000000ull | (uint64_t)WORLD_ENV_LOC_CACHE_ID[d]);
    free(row_of_cid);
}

static inline void wtab_players(float* rows) {
    rows[0] = 0.0f;
    rows[1] = 1.0f;
}

/* ---- content owners and the GE search order: built once per process ---- */

/* Menu ops some content owner runs (op or ap trigger), bit op - 1: per npc spawn (combat binds by spawn) and per ground obj also
   shown by the client, per loc def at any tile. npc_row: type table row of each npc spawn. exact_tiles: loc placements whose quest
   triggers (op or use) name their tile; their candidates and use legality resolve at that tile. loc_edges: defs with a static
   placement that owns a traversal edge (the engine's climb and transport ops resolve per placement), their candidates also resolve
   at the tile.
   ge_order: market items by gameval name, ge_letter[l]..ge_letter[l + 1] the items whose name starts with letter l ('a'..'z', then
   everything else). */
typedef struct {
    uint32_t src, tile, reach_comp, reach_comp_strip;
    uint16_t def, shown;
    uint8_t shape_angle, owned, flags, live_flags;
} WobsLoc;

enum {
    WOBS_LOC_EXACT = 1,
    WOBS_SLOC_QMULTI = 2,
    WOBS_SLOC_LIVE = 4,
    WOBS_LOC_SINGLE_ZONE = 8,
};

enum {
    WOBS_LF_RUINS = 1u << 0,
    WOBS_LF_SPECIAL_CID = 1u << 1,
    WOBS_LF_FACILITY = 1u << 2,
    WOBS_LF_GATHER = 1u << 3,
    WOBS_LF_OBSTACLE = 1u << 4,
    WOBS_LF_THIEVE = 1u << 5,
    WOBS_LF_EDGE = 1u << 6,
    WOBS_LF_FARM = 1u << 7,
};

#define WOBS_NPC_SPELL_OK (1u << 21)
#define WOBS_NPC_MAXHP_SHIFT 22
#define WOBS_NPC_MAXHP_CAP 1023u

static inline uint32_t wobs_use_bloom_bit(uint16_t use) { return ((uint32_t)use * 0x9E3779B1u) >> 25; }

typedef struct {
    uint64_t* slot;
    uint32_t mask, count;
} WobsPairTab;

static inline void wobs_pair_grow(WobsPairTab* t, uint32_t cap) {
    uint64_t* ns = (uint64_t*)calloc(cap, sizeof(uint64_t));
    if (!ns) world_abort("obs pair table allocation failed");
    uint32_t nm = cap - 1u;
    if (t->slot) {
        uint32_t old_cap = t->mask + 1u;
        for (uint32_t i = 0; i < old_cap; i++) {
            uint64_t e = t->slot[i];
            if (!e) continue;
            uint32_t s = (uint32_t)world_mix64(e >> 8) & nm;
            while (ns[s]) s = (s + 1u) & nm;
            ns[s] = e;
        }
        free(t->slot);
    }
    t->slot = ns, t->mask = nm;
}

static inline void wobs_pair_put(WobsPairTab* t, uint16_t a, uint16_t b, uint8_t val) {
    if (!t->slot) wobs_pair_grow(t, 64);
    else if ((t->count + 1u) * 2u >= t->mask + 1u) wobs_pair_grow(t, (t->mask + 1u) * 2u);
    uint64_t key = ((uint64_t)a << 16 | b) + 1u;
    uint32_t s = (uint32_t)world_mix64(key) & t->mask;
    for (;; s = (s + 1u) & t->mask) {
        uint64_t e = t->slot[s];
        if (!e) {
            t->slot[s] = key << 8 | val;
            t->count++;
            return;
        }
        if ((e >> 8) == key) {
            t->slot[s] = key << 8 | (uint8_t)(e | val);
            return;
        }
    }
}

static inline uint8_t wobs_pair_get(const WobsPairTab* t, uint16_t a, uint16_t b) {
    if (!t->slot) return 0;
    uint64_t key = ((uint64_t)a << 16 | b) + 1u;
    uint32_t s = (uint32_t)world_mix64(key) & t->mask;
    for (;; s = (s + 1u) & t->mask) {
        uint64_t e = t->slot[s];
        if (!e) return 0;
        if ((e >> 8) == key) return (uint8_t)(e & 0xFFu);
    }
}

typedef struct {
    int16_t* x;
    int16_t* y;
    int16_t* surf_x;   /* x if y < 6400, else mapped surface entrance x (or x if unmapped) */
    int16_t* surf_y;   /* y if y < 6400, else mapped surface entrance y (or y if unmapped) */
    int16_t* plane;
    int16_t* pen_free; /* 4096 if unmapped underground, 64 if portal-mapped underground, else 0 */
    int16_t* pen_toll; /* pen_free + (256 if surface target/entrance is al_kharid_east) */
    uint32_t n;
} WobsNavSoA;

typedef struct {
    int16_t x0, x1, y0, y1;
    int16_t ux0, ux1, uy0, uy1;
    uint8_t has_surf, has_under;
} WobsNavBBox;

typedef struct {
    int16_t px, py;
    int16_t tx, ty;
    int16_t margin; /* d2 - d1; valid while 2 * cheb(p, p0) < margin */
    uint8_t plane, key;
    uint8_t valid, pad;
} WobsCompassCache;

static inline int wobs_max(int a, int b) { return a > b ? a : b; }

static inline int wobs_cheb(int dx, int dy) { return wobs_max(wobs_max(dx, -dx), wobs_max(dy, -dy)); }

static inline int wobs_al_kharid_east(int x, int y) {
    return y >= 3117 && y <= 3326 && (x >= 3268 || (x == 3267 && y < 3220));
}

static inline void wobs_nav_soa_alloc(WobsNavSoA* s, uint32_t n) {
    uint32_t cap = n ? n : 1u;
    s->n = n;
    s->x = (int16_t*)malloc(cap * sizeof(int16_t));
    s->y = (int16_t*)malloc(cap * sizeof(int16_t));
    s->surf_x = (int16_t*)malloc(cap * sizeof(int16_t));
    s->surf_y = (int16_t*)malloc(cap * sizeof(int16_t));
    s->plane = (int16_t*)malloc(cap * sizeof(int16_t));
    s->pen_free = (int16_t*)malloc(cap * sizeof(int16_t));
    s->pen_toll = (int16_t*)malloc(cap * sizeof(int16_t));
    if (!s->x || !s->y || !s->surf_x || !s->surf_y || !s->plane || !s->pen_free || !s->pen_toll)
        world_abort("obs nav soa allocation failed");
}

static inline void wobs_nav_soa_set(WobsNavSoA* s, uint32_t i, int16_t x, int16_t y, uint8_t pl) {
    s->x[i] = x;
    s->y[i] = y;
    s->surf_x[i] = x;
    s->surf_y[i] = y;
    s->plane[i] = (int16_t)pl;
    int16_t under = y >= 6400 ? 4096 : 0;
    s->pen_free[i] = under;
    s->pen_toll[i] = under ? under : (wobs_al_kharid_east(x, y) ? 256 : 0);
}

static inline void wobs_nav_soa_set_portal(WobsNavSoA* s, uint32_t i, int16_t ex, int16_t ey) {
    s->surf_x[i] = ex;
    s->surf_y[i] = ey;
    s->pen_free[i] = 64;
    s->pen_toll[i] = (int16_t)(64 + (wobs_al_kharid_east(ex, ey) ? 256 : 0));
}

static inline void wobs_nav_bbox_init(WobsNavBBox* b) {
    b->x0 = b->y0 = b->ux0 = b->uy0 = 32767;
    b->x1 = b->y1 = b->ux1 = b->uy1 = -32768;
    b->has_surf = b->has_under = 0;
}

static inline void wobs_nav_bbox_add(WobsNavBBox* b, int16_t x, int16_t y) {
    if (y < 6400) {
        b->has_surf = 1;
        if (x < b->x0) b->x0 = x;
        if (x > b->x1) b->x1 = x;
        if (y < b->y0) b->y0 = y;
        if (y > b->y1) b->y1 = y;
    } else {
        b->has_under = 1;
        if (x < b->ux0) b->ux0 = x;
        if (x > b->ux1) b->ux1 = x;
        if (y < b->uy0) b->uy0 = y;
        if (y > b->uy1) b->uy1 = y;
    }
}

typedef struct {
    uint32_t* npc_row_ops;
    uint8_t* loc_ops;
    uint8_t* loc_ap;
    uint8_t* loc_shows;
    uint8_t* loc_edges;
    uint8_t* loc_fac_ops;
    uint8_t* def_live_flags;
    uint8_t* def_gather_id;
    uint8_t* loc_collect_op;
    uint8_t* loc_open_door;
    uint8_t* obj_ops;
    uint8_t* obj_weapon_cue; /* per obj: 0 unarmed, 85 melee, 170 ranged, 255 magic staff/powered */
    uint32_t* exact_tiles;
    uint32_t n_exact;
    uint8_t* use_src; /* per obj: bit 1 << WorldTargetKind for each target kind some owner takes it on by use */
    uint8_t* obj_use_tgt; /* per ground obj: 1 when some owner takes an item used on it */
    uint16_t* obj_fac_mask; /* per inv obj: OR of SKILL_ROWS[].facility_mask over production rows using it */
    uint64_t* obj_tool_groups; /* per obj: bit g set when obj belongs to SKILL_GROUP_OFF[g] */
    uint16_t gather_rows[64];
    uint64_t gather_stackable_mask;
    uint8_t n_gather_rows;
    uint8_t* is_fm_log; /* per obj: 1 when wsk_fire_row >= 0 */
    uint8_t* inv_mask; /* per obj in an inventory slot: bit k < WOBS_OPS its INV op class k + 1, then its EQUIP, EAT and DRINK class */
    uint8_t* herb_clean_level;
    uint8_t* charged;  /* per obj: 1 when it is of a charged family (world_charge_obj) */
    uint8_t* worn_ops; /* per obj: bit k when some owner runs worn op k + 1 on it */
    uint8_t* loc_use; /* per loc def: 1 when some owner takes an item used on it (a lit fire, ruins, an altar: slotted without a client op) */
    uint64_t* loc_use_bloom; /* per loc def: 128-bit bloom of valid use_obj items (2 u64s per def) */
    uint8_t has_quest_npc_spell;
    const OsrsQuestMulti* npc_multi[WTAB_NPC_ROWS];
    uint8_t npc_missing_ops[sizeof(OSRS_QUEST_MULTI_TYPES) / sizeof(OSRS_QUEST_MULTI_TYPES[0])];
    uint8_t npc_req_ops[WTAB_NPC_ROWS];
    uint8_t npc_attack_op[WTAB_NPC_ROWS];
    uint8_t npc_row_use[WTAB_NPC_ROWS];
    uint8_t npc_op_skill[WTAB_NPC_ROWS][WOBS_OPS];
    uint8_t npc_op_level[WTAB_NPC_ROWS][WOBS_OPS];
    uint8_t npc_shop_op[WTAB_NPC_ROWS];
    uint8_t npc_shop_dyn[WTAB_NPC_ROWS];
    uint16_t npc_shop_id[WTAB_NPC_ROWS][WOBS_OPS];
    uint8_t npc_collect_op[WTAB_NPC_ROWS];
    uint8_t npc_slayer_master[WTAB_NPC_ROWS];
    uint8_t npc_ess_tele_op[WTAB_NPC_ROWS];
    uint8_t npc_shear_op[WTAB_NPC_ROWS];
    uint8_t npc_special_ops[WTAB_NPC_ROWS];
    uint16_t npc_q_first[WTAB_NPC_ROWS + 1];
    uint8_t* npc_q_list;
    uint32_t* loc_q_first;
    uint8_t* loc_q_list;
    WobsPairTab use_loc_tab, use_npc_tab, use_obj_tab;
    uint16_t ge_order[WM_ITEM_COUNT];
    uint16_t ge_letter[WOBS_LETTERS + 1];
    uint32_t book_skill_mask;
    uint8_t book[SKILL_BOOK_KINDS][WOBS_SPELLS];
    uint8_t book_level[SKILL_BOOK_KINDS][WOBS_SPELLS];
    uint8_t n_book[SKILL_BOOK_KINDS];
    uint8_t log8_lut[256];
    uint8_t step_edge[256];
    uint8_t pack16[256][16];
    uint8_t pack_cnt[256];
    uint64_t byte_bits[256]; /* byte i is 0xFF where bit i of the index is set */
    uint32_t prayer_level[OSRS_MAX_SKILL_LEVEL + 1]; /* per base Prayer level: the prayers world_prayer_usable allows with points left */
    uint32_t* zone_iloc_begin; /* per static zone: range in ilocs of potentially interactive static locs */
    WobsLoc* ilocs;
    uint64_t* zone_open;     /* per static zone: wobs_open_mask of its step and flag lines */
    struct { uint8_t z[WOBS_FAR], b[WOBS_FAR]; } far[64]; /* per (x & 7) << 3 | (y & 7): far target k's terrain zone and tile bit */
    struct { uint16_t npc, op_first, op_count, pad; } *fish_types;
    uint16_t fish_type_n;
    uint32_t slayer_off[256];
    uint16_t slayer_n[256];
    uint32_t quest_off[256];
    uint16_t quest_n[256];
    WobsNavSoA nav_soa[6], fish_soa, slayer_soa, quest_soa, under_exits_soa;
    uint8_t *fish_wild, *fish_type;
    WobsNavBBox quest_bbox[256];
    uint32_t quest_boost_skill_mask;
} WobsStatic;

/* Build in encounter order: the first nearby point wins, including ties in the compass scan.
   Only quests distinguish NPC rows from loc defs. Fishing thins by NPC type before grouping usable ops. */
typedef struct { int16_t x, y; uint8_t plane, is_loc; uint16_t ent; } WobsNavPt;
typedef struct { WobsNavPt* p; uint16_t n; uint32_t cap; } WobsNavBuf;
typedef struct { int16_t sx, sy, ux, uy; } WobsPortal;

static inline void wobs_nav_push(WobsNavBuf* b, WobsNavPt pt, int rad) {
    for (uint16_t j = 0; j < b->n; j++) {
        const WobsNavPt* p = &b->p[j];
        if (p->plane == pt.plane && p->is_loc == pt.is_loc && p->ent == pt.ent &&
            wobs_cheb(p->x - pt.x, p->y - pt.y) <= rad) return;
    }
    if (b->n == UINT16_MAX) world_abort("obs nav point count exceeds u16");
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 8u;
        b->p = (WobsNavPt*)realloc(b->p, (size_t)b->cap * sizeof(WobsNavPt));
        if (!b->p) world_abort("obs nav dynamic realloc failed");
    }
    b->p[b->n++] = pt;
}

static inline void wobs_nav_finish(WobsNavSoA* s, WobsNavBuf* b) {
    wobs_nav_soa_alloc(s, b->n);
    for (uint16_t j = 0; j < b->n; j++)
        wobs_nav_soa_set(s, j, b->p[j].x, b->p[j].y, b->p[j].plane);
    free(b->p);
}

/* Slayer and quest points also have a surface approach. Quest pruning needs both positions. */
static inline void wobs_nav_finish_tasks(WobsNavSoA* s, WobsNavBuf* buf, uint32_t* off, uint16_t* count,
                                         const WobsPortal* portals, uint32_t n_portals, WobsNavBBox* boxes) {
    uint32_t total = 0;
    for (int i = 0; i < 256; i++) {
        off[i] = total;
        count[i] = buf[i].n;
        total += buf[i].n;
    }
    wobs_nav_soa_alloc(s, total);
    for (int i = 0; i < 256; i++) {
        if (boxes) wobs_nav_bbox_init(&boxes[i]);
        for (uint16_t j = 0; j < buf[i].n; j++) {
            const WobsNavPt* pt = &buf[i].p[j];
            uint32_t k = off[i] + j;
            wobs_nav_soa_set(s, k, pt->x, pt->y, pt->plane);
            if (boxes) wobs_nav_bbox_add(&boxes[i], pt->x, pt->y);
            if (pt->y < 6400) continue;
            int best_d = 257;
            int16_t ex = pt->x, ey = (int16_t)(pt->y - 6400);
            for (uint32_t p = 0; p < n_portals; p++) {
                int d = wobs_cheb(portals[p].ux - pt->x, portals[p].uy - pt->y);
                if (d < best_d) best_d = d, ex = portals[p].sx, ey = portals[p].sy;
            }
            if (best_d <= 256 || (ey >= 2496 && ey < 4224)) {
                wobs_nav_soa_set_portal(s, k, ex, ey);
                if (boxes) wobs_nav_bbox_add(&boxes[i], ex, ey);
            }
        }
        free(buf[i].p);
    }
}

/** Tiles a step leaves whose floor is not blocked. */
static inline uint64_t wobs_open_mask(const uint8_t* step, const uint32_t* flags) {
    uint64_t m = 0;
    for (int t = 0; t < 64; t++) m |= (uint64_t)(step[t] && !(flags[t] & OSRS_WORLD_FLOOR_BLOCKED)) << t;
    return m;
}

/** Bit i of bits as byte i (0 or 1), the WOBS_OPS op classes of an entity slot. */
static inline void wobs_put_ops(const WobsStatic* st, uint8_t* m, uint8_t bits) {
    uint64_t b = st->byte_bits[bits] & 0x0101010101010101ull;
    memcpy(m, &b, WOBS_OPS);
}

static inline uint8_t wobs_owned_ops_mask(const World* w, WorldTarget t, uint8_t want) {
    uint8_t bits = 0;
    for (uint32_t m = want; m; m &= m - 1) {
        int op = __builtin_ctz(m) + 1;
        t.op = (uint8_t)op;
        if (world_target_script(w, &t, WORLD_TRIGGER_OP) || world_target_script(w, &t, WORLD_TRIGGER_AP)) bits |= (uint8_t)(1u << (op - 1));
    }
    return bits;
}

static inline uint8_t wobs_owned_ops(const World* w, WorldTarget t) {
    return wobs_owned_ops_mask(w, t, (1u << WOBS_OPS) - 1u);
}

/** Type table row of an npc id, 0 when no row describes it. */
static inline uint16_t wobs_npc_row(uint16_t npc) { return npc < WORLD_ENV_NPC_ID_LIMIT ? WORLD_ENV_NPC_ROW_OF_ID[npc] : 0; }

/** Ops of an owned slot as its owner sees them: shown by the client (type row) and run by some owner. */
static inline uint8_t wobs_npc_owned_ops(const World* w, uint32_t i, uint16_t row) {
    uint8_t shown = 0;
    for (int op = 0; op < WOBS_OPS; op++) shown |= (uint8_t)((wtab_kind(WORLD_ENV_NPC[row].ops, op) != 0) << op);
    return shown & wobs_owned_ops(w, (WorldTarget){.handle = i, .type = world_npc_type(w, i), .kind = WORLD_TARGET_NPC});
}

static inline int wobs_letter(uint16_t obj) {
    char c = osrs_obj_gameval_name(obj)[0];
    return c >= 'a' && c <= 'z' ? c - 'a' : WOBS_LETTERS - 1;
}

static int wobs_ge_cmp(const void* a, const void* b) {
    uint16_t x = WM_ITEMS[*(const uint16_t*)a].obj, y = WM_ITEMS[*(const uint16_t*)b].obj;
    int lx = wobs_letter(x), ly = wobs_letter(y);
    if (lx != ly) return lx - ly;
    int c = strcmp(osrs_obj_gameval_name(x), osrs_obj_gameval_name(y));
    return c ? c : (int)x - (int)y;
}

static int wobs_u32_cmp(const void* a, const void* b) {
    uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
    return x < y ? -1 : x > y;
}

static inline int wobs_exact_tile(const WobsStatic* st, uint32_t tile) {
    uint32_t lo = 0, hi = st->n_exact;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (st->exact_tiles[mid] < tile) lo = mid + 1;
        else hi = mid;
    }
    return lo < st->n_exact && st->exact_tiles[lo] == tile;
}

static inline uint32_t wobs_static_loc_reach_comp(const OsrsWorldStatic* s, const OsrsWorldReachMap* rmap, uint32_t src, uint32_t tile,
                                                  uint16_t def, uint8_t shape_angle, uint8_t* single_zone_out) {
    if (!rmap) return 0xFFFFFFFFu;
    const OsrsWorldLocDef* d = &s->loc_defs[def];
    uint8_t shape = shape_angle >> 2, angle = shape_angle & 3;
    int tw = (angle & 1) ? d->size_y : d->size_x, th = (angle & 1) ? d->size_x : d->size_y;
    if (tw > 4 || th > 4) return 0xFFFFFFFFu;
    int lx = (int)osrs_world_tile_x(tile), ly = (int)osrs_world_tile_y(tile);
    uint32_t plane = osrs_world_tile_plane(tile);
    if (lx < 1 || ly < 1) return 0xFFFFFFFFu;
    if (((lx - 1) >> 6) != ((lx + tw) >> 6) || ((ly - 1) >> 6) != ((ly + th) >> 6)) return 0xFFFFFFFFu;
    if (single_zone_out && ((lx - 1) >> 3) == ((lx + tw) >> 3) && ((ly - 1) >> 3) == ((ly + th) >> 3)) *single_zone_out = WOBS_LOC_SINGLE_ZONE;
    OsrsLocReach reach = {(int8_t)shape, angle, d->size_x, d->size_y, d->block_access};
    uint32_t comp = 0;
    for (int x = lx - 1; x <= lx + tw; x++)
        for (int y = ly - 1; y <= ly + th; y++) {
            uint32_t f = world_static_flag_line(s, osrs_world_zone(s, (uint32_t)x, (uint32_t)y, plane))[osrs_world_zone_tile((uint32_t)x, (uint32_t)y)];
            if (!osrs_reach_size1(f, x, y, lx, ly, &reach)) continue;
            uint32_t c = osrs_world_reach_comp(rmap, s, (uint32_t)x, (uint32_t)y, plane);
            if (!c) continue;
            if (!comp) comp = c;
            else if (comp != c) return 0xFFFFFFFFu;
        }
    const OsrsWorldLoc* p = &s->locs[src];
    for (uint32_t e = p->edge_first; e < (uint32_t)p->edge_first + p->edge_count; e++) {
        const OsrsWorldEdge* g = &s->edges[e];
        if (!world_traverse_candidate(g) || osrs_world_tile_plane(g->origin) != plane) continue;
        int gx = (int)osrs_world_tile_x(g->origin), gy = (int)osrs_world_tile_y(g->origin);
        if (gx < lx - 1 || gx > lx + tw || gy < ly - 1 || gy > ly + th) return 0xFFFFFFFFu;
        uint32_t c = osrs_world_reach_comp(rmap, s, (uint32_t)gx, (uint32_t)gy, plane);
        if (!c) continue;
        if (!comp) comp = c;
        else if (comp != c) return 0xFFFFFFFFu;
    }
    return comp;
}

/* Both the static pair table and tile-specific Use clicks need the same direct/approach binding.
   Bit 0 admits the pair; bit 1 permits approach without a walkable adjacent tile. */
static inline uint8_t wobs_loc_use_binding(const World* w, const WorldTarget* t, uint16_t direct) {
    return world_target_script(w, t, WORLD_TRIGGER_AP) ? 3u : direct != WORLD_SCRIPT_NONE;
}

/** From a world with every content owner attached (target scripts read only static content and world-init npc combat defs). */
static inline WobsStatic* wobs_static_create(const World* w) {
    const OsrsWorldStatic* s = w->s;
    WobsStatic* st = (WobsStatic*)calloc(1, sizeof(WobsStatic));
    if (!st) world_abort("obs owner tables allocation failed");
    st->npc_row_ops = (uint32_t*)calloc(s->npc_spawn_count, sizeof(uint32_t));
    st->loc_ops = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_ap = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_shows = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_edges = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_fac_ops = (uint8_t*)calloc(s->loc_def_count, 1);
    st->def_live_flags = (uint8_t*)calloc(s->loc_def_count, 1);
    st->def_gather_id = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_collect_op = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_open_door = (uint8_t*)calloc(s->loc_def_count, 1);
    st->obj_ops = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->obj_weapon_cue = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->use_src = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->obj_use_tgt = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->obj_fac_mask = (uint16_t*)calloc(OSRS_OBJ_COUNT, sizeof(uint16_t));
    st->obj_tool_groups = (uint64_t*)calloc(OSRS_OBJ_COUNT, sizeof(uint64_t));
    st->is_fm_log = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->inv_mask = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->herb_clean_level = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->charged = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->worn_ops = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    st->loc_use = (uint8_t*)calloc(s->loc_def_count, 1);
    st->loc_use_bloom = (uint64_t*)calloc((size_t)s->loc_def_count * 2, sizeof(uint64_t));
    st->exact_tiles = (uint32_t*)calloc(OSRS_QUEST_TRIGGER_COUNT + 1, sizeof(uint32_t));
    if (!st->npc_row_ops || !st->loc_ops || !st->loc_ap || !st->loc_shows || !st->loc_edges || !st->loc_fac_ops || !st->def_live_flags ||
        !st->def_gather_id || !st->loc_collect_op || !st->loc_open_door || !st->obj_ops || !st->obj_weapon_cue || !st->use_src || !st->obj_use_tgt || !st->obj_fac_mask ||
        !st->obj_tool_groups || !st->is_fm_log || !st->inv_mask || !st->herb_clean_level || !st->charged || !st->worn_ops || !st->loc_use ||
        !st->loc_use_bloom || !st->exact_tiles)
        world_abort("obs owner tables allocation failed");
    world_quest_use_objs(st->use_src);
    wsk_use_objs(w->skill->ix, st->use_src);
    wso_use_objs(w->skill->other->ix, st->use_src);
    world_charge_use_objs(st->use_src);
    world_slayer_use_objs(st->use_src);
    world_quest_use_locs(s, st->loc_use);
    wsk_use_locs(w->skill->ix, st->loc_use);
    wso_use_locs(w->skill->other->ix, st->loc_use);
    st->book_skill_mask = 1u << OSRS_SKILL_MAGIC;
    for (size_t i = 0; i < sizeof(SKILL_SPELL) / sizeof(SKILL_SPELL[0]); i++)
        if (SKILL_SPELL[i].xp2_skill != SKILL_NONE8) st->book_skill_mask |= 1u << SKILL_SPELL[i].xp2_skill;
    for (int b = 0; b < SKILL_BOOK_KINDS; b++) {
        for (int k = 0; k < WOBS_SPELLS; k++)
            if (w->skill->other->ix->book[b][k] != WSO_BOOK_NONE) {
                uint8_t lv = SKILL_ROWS[SKILL_BOOKS[b][k]].level;
                int pos = st->n_book[b]++;
                while (pos > 0 && st->book_level[b][pos - 1] > lv)
                    st->book[b][pos] = st->book[b][pos - 1], st->book_level[b][pos] = st->book_level[b][pos - 1], pos--;
                st->book[b][pos] = (uint8_t)k, st->book_level[b][pos] = lv;
            }
    }
    for (int v = 0; v < 256; v++) {
        int l = (int)(log2(1.0 + (double)v) * 8.0);
        st->log8_lut[v] = (uint8_t)(l < 0 ? 0 : l > 255 ? 255 : l);
        st->step_edge[v] = (uint8_t)((((v >> 6 & 1) | (v >> 4 & 1) << 1 | (v >> 1 & 1) << 2 | (v >> 3 & 1) << 3) ^ 15) * 17);
        int out = 0;
        for (int j = 0; j < 8; j++)
            if (v >> j & 1) {
                st->pack16[v][out * 2] = (uint8_t)(j * 2);
                st->pack16[v][out * 2 + 1] = (uint8_t)(j * 2 + 1);
                out++;
            }
        st->pack_cnt[v] = (uint8_t)out;
        for (; out < 8; out++) st->pack16[v][out * 2] = st->pack16[v][out * 2 + 1] = 0x80;
    }
    for (int b = 0; b < 256; b++)
        for (int i = 0; i < 8; i++) st->byte_bits[b] |= (uint64_t)(b >> i & 1) * 0xFFull << 8 * i;
    for (int level = 0; level <= OSRS_MAX_SKILL_LEVEL; level++)
        for (int k = 0; k < WOBS_PRAYERS; k++)
            st->prayer_level[level] |= (uint32_t)(!OSRS_PRAYER_DEFS[k].unlock && level >= OSRS_PRAYER_DEFS[k].level) << k;
    for (int px = 0; px < 8; px++)
        for (int py = 0; py < 8; py++)
            for (int k = 0; k < WOBS_FAR; k++) {
                int tx = px + WORLD_ENV_FAR[k][0], ty = py + WORLD_ENV_FAR[k][1], zx = (tx >> 3) - ((px - WOBS_FAR_R) >> 3);
                st->far[px << 3 | py].z[k] = (uint8_t)(zx * WOBS_TERRAIN_SPAN + (ty >> 3) - ((py - WOBS_FAR_R) >> 3));
                st->far[px << 3 | py].b[k] = (uint8_t)((tx & 7) << 3 | (ty & 7));
            }
    uint32_t row_spawn[WTAB_NPC_ROWS];
    memset(row_spawn, 0xFF, sizeof(row_spawn));
    for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[s->npc_spawns[i].npc];
        if (row && row_spawn[row] == WORLD_NONE32) row_spawn[row] = i;
        uint8_t shown = 0;
        for (int op = 0; op < WOBS_OPS; op++) shown |= (uint8_t)((wtab_kind(WORLD_ENV_NPC[row].ops, op) != 0) << op);
        uint8_t ops = shown & wobs_owned_ops(w, (WorldTarget){.handle = i, .type = s->npc_spawns[i].npc, .kind = WORLD_TARGET_NPC});
        uint16_t cd = w->combat.npc[i].def;
        uint32_t mhp = cd != WORLD_NONE16 ? OSRS_NPC_DEFS[cd].hp : 0u;
        uint32_t spok = (cd != WORLD_NONE16 && OSRS_NPC_DEFS[cd].attack_op) ? WOBS_NPC_SPELL_OK : 0u;
        if (mhp > WOBS_NPC_MAXHP_CAP) mhp = WOBS_NPC_MAXHP_CAP;
        st->npc_row_ops[i] = mhp << WOBS_NPC_MAXHP_SHIFT | spok | (uint32_t)ops << 16 | row;
    }
    const WskIndex* wsk_ix = w->skill->ix;
    const WsoIndex* wso_ix = w->skill->other->ix;
    for (uint32_t i = 0; i < wsk_ix->use_n; i++) {
        uint16_t obj = (uint16_t)(wsk_ix->uses[i] >> 32);
        uint16_t fm = SKILL_ROWS[(uint32_t)wsk_ix->uses[i]].facility_mask;
        if (obj < OSRS_OBJ_COUNT) st->obj_fac_mask[obj] |= fm;
    }
    for (uint32_t i = 0; i < wsk_ix->fm_n; i++)
        if (wsk_ix->fm_obj[i] < OSRS_OBJ_COUNT) st->is_fm_log[wsk_ix->fm_obj[i]] = 1;
    uint32_t n_groups = (uint32_t)(sizeof(SKILL_GROUP_OFF) / sizeof(SKILL_GROUP_OFF[0])) - 1u;
    if (n_groups > 64u) world_abort("skill tool groups exceed 64 bits");
    for (uint32_t g = 0; g < n_groups; g++)
        for (uint16_t k = SKILL_GROUP_OFF[g]; k < SKILL_GROUP_OFF[g + 1]; k++)
            if (SKILL_GROUP_OBJS[k] < OSRS_OBJ_COUNT) st->obj_tool_groups[SKILL_GROUP_OBJS[k]] |= 1ull << g;
    uint8_t row_gid[SKILL_ROW_COUNT];
    memset(row_gid, 0xFF, sizeof(row_gid));
    for (size_t ri = 0; ri < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); ri++)
        if (SKILL_RUINS[ri].talisman < OSRS_OBJ_COUNT) st->use_src[SKILL_RUINS[ri].talisman] |= 1u << WORLD_TARGET_LOC;
    for (int k = 0; k < WE_LOC_BINDING_COUNT; k++)
        if (WE_LOC_BINDINGS[k].role == WE_ROLE_COLLECT && WE_LOC_BINDINGS[k].key < s->loc_def_count && WE_LOC_BINDINGS[k].op >= 1 && WE_LOC_BINDINGS[k].op <= WOBS_OPS)
            st->loc_collect_op[WE_LOC_BINDINGS[k].key] |= (uint8_t)(1u << (WE_LOC_BINDINGS[k].op - 1));
    for (uint32_t d = 0; d < s->loc_def_count; d++) {
        uint16_t gr = wsk_ix->def_gather[d];
        if (gr == WORLD_NONE16) continue;
        if (row_gid[gr] == 0xFF) {
            if (st->n_gather_rows >= 64) world_abort("gather_loc rows exceed 64 bits");
            uint8_t gid = st->n_gather_rows;
            row_gid[gr] = gid;
            st->gather_rows[st->n_gather_rows++] = gr;
            const SkillRow* sr = &SKILL_ROWS[gr];
            if (sr->out_count) {
                uint16_t out_obj = SKILL_IO[sr->io_first + sr->in_count].obj;
                if (out_obj < OSRS_OBJ_COUNT && osrs_obj_has(out_obj, OSRS_OBJ_STACKABLE)) st->gather_stackable_mask |= 1ull << gid;
            }
        }
        st->def_gather_id[d] = row_gid[gr];
    }
    for (uint32_t d = 0; d < s->loc_def_count; d++) {
        WorldTarget lt = {.tile = OSRS_QUEST_ANY_TILE, .type = (uint16_t)d, .kind = WORLD_TARGET_LOC};
        st->loc_ops[d] = wobs_owned_ops(w, lt);
        uint8_t sh = 0, ap = 0, fops = 0;
        for (int op = 0; op < WOBS_OPS; op++) {
            sh |= (uint8_t)((wtab_kind(WORLD_ENV_LOC[d], op) != 0) << op);
            lt.op = (uint8_t)(op + 1);
            if (world_target_script(w, &lt, WORLD_TRIGGER_AP)) ap |= (uint8_t)(1u << op);
            if (wsk_ix->def_facility[d] && world_target_script(w, &lt, WORLD_TRIGGER_OP) == WSK_S_FACILITY) fops |= (uint8_t)(1u << op);
        }
        st->loc_shows[d] = sh;
        st->loc_ap[d] = ap;
        st->loc_fac_ops[d] = fops;
        uint32_t cid = s->loc_def_cache_id[d];
        uint8_t lf = 0;
        if (wso_ix->def_ruins[d] != 0xFF && (st->loc_ops[d] & 1u)) lf |= WOBS_LF_RUINS;
        int is_open_door = wso_ix->def_door[d] != WORLD_NONE16 && SKILL_DOORS[wso_ix->def_door[d]].state == SKILL_DOOR_OPENED;
        if (is_open_door) {
            WorldTarget dt = {.tile = OSRS_QUEST_ANY_TILE, .type = (uint16_t)d, .kind = WORLD_TARGET_LOC, .op = 1};
            if (world_target_script(w, &dt, WORLD_TRIGGER_OP) == WSO_S_DOOR) st->loc_open_door[d] = 1;
        }
        if (cid == 134u || cid == 135u || cid == 29495u || cid == 29560u || cid == 44598u || cid == 44599u ||
            (w->con && d == w->con->ix->portal_def) || wso_ix->def_pray[d] != 0xFF || st->loc_collect_op[d] || st->loc_open_door[d] ||
            wht_is_trap_def(wso_ix->hunt, (uint16_t)d))
            lf |= WOBS_LF_SPECIAL_CID;
        if (wsk_ix->def_facility[d]) lf |= WOBS_LF_FACILITY;
        if (wsk_ix->def_gather[d] != WORLD_NONE16) lf |= WOBS_LF_GATHER;
        if (wso_ix->def_obstacle[d] != WORLD_NONE16) lf |= WOBS_LF_OBSTACLE;
        if (wso_ix->def_thieve[d] != WORLD_NONE16) lf |= WOBS_LF_THIEVE;
        if (wso_ix->farm->def_type[d] != 0xFF) lf |= WOBS_LF_FARM;
        st->def_live_flags[d] = lf;
    }
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
        const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[i];
        if (tr->kind == OSRS_QT_OPLOC && (tr->op & OSRS_QUEST_OP_AP) && (tr->op & 7) >= 1 && (tr->op & 7) <= WOBS_OPS) {
            uint16_t def = osrs_world_def_of_cache_id(s, (uint32_t)tr->type);
            if (def != WORLD_NONE16) st->loc_ap[def] |= (uint8_t)(1u << ((tr->op & 7) - 1));
        }
        /* ruins now use exact (talisman, def) pairs in use_loc_tab */
        if (tr->kind == OSRS_QT_OPNPC && (tr->op & 15) == WORLD_OP_SPELL) st->has_quest_npc_spell = 1;
        if (tr->kind == OSRS_QT_USE_ON_OBJ && tr->type < OSRS_OBJ_COUNT && tr->obj < OSRS_OBJ_COUNT) {
            st->obj_use_tgt[tr->type] = 1;
            wobs_pair_put(&st->use_obj_tab, (uint16_t)tr->obj, (uint16_t)tr->type, 1);
        }
    }
    for (uint32_t i = 0; i < wsk_ix->pair_n; i++) {
        uint64_t e = wsk_ix->pairs[i];
        if ((e >> 32 & 0xFFFFu) != 0xFFFFu) continue;
        const SkillRow* row = &SKILL_ROWS[(uint32_t)e];
        if (row->skill == OSRS_SKILL_HERBLORE) st->herb_clean_level[e >> 48] = row->level ? row->level : 1;
    }
    for (uint32_t i = 0; i < s->loc_count; i++) st->loc_edges[s->locs[i].def] |= s->locs[i].edge_count != 0;
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++) {
        st->obj_ops[o] = (uint8_t)(WORLD_ENV_OBJ_OPS[o] >> 15 & 0x1F) & wobs_owned_ops(w, (WorldTarget){.type = (uint16_t)o, .kind = WORLD_TARGET_OBJ});
        if (ma_turn_in_god(o) >= 0 || pc_elite_upgrade(o) != PC_SHOP_COUNT) st->use_src[o] |= 1u << WORLD_TARGET_NPC;
        if (world_ranged_weapon_obj((uint16_t)o)) {
            st->obj_weapon_cue[o] = 170u;
        } else {
            const WorldChargeObj* c = world_charge_obj((uint16_t)o);
            if ((c && c->form != WORLD_CHARGE_FORM_UNCHARGED && world_charge_row(c)->spell != WORLD_CHARGE_SPELL_NONE) ||
                world_gear_extra_powered_base((uint16_t)o, 99, NULL) > 0) {
                st->obj_weapon_cue[o] = 255u;
            } else {
                uint32_t cat = o == 31113 ? 24u : OSRS_WEAPON_CATEGORY[o];
                st->obj_weapon_cue[o] = (cat == WORLD_CATEGORY_STAFF || cat == WORLD_CATEGORY_BLADED_STAFF || cat == 24u) ? 255u : 85u;
            }
        }
    }
    uint8_t npc_use_cand[WTAB_NPC_ROWS] = {0};
    for (int row = 1; row < WTAB_NPC_ROWS; row++) {
        uint16_t npc = WORLD_ENV_NPC[row].npc;
        for (int op = 0; op < WOBS_OPS; op++)
            if (wtab_kind(WORLD_ENV_NPC[row].ops, op) == WORLD_ENV_NPC_VERB_ATTACK) st->npc_attack_op[row] |= (uint8_t)(1u << op);
        if (osrs_npc_has_def(npc)) {
            uint32_t d = osrs_npc_def_index(npc);
            uint8_t slv = WORLD_SLAYER_DEF_LEVEL[d], aop = OSRS_NPC_DEFS[d].attack_op;
            if (aop >= 1 && aop <= WOBS_OPS) st->npc_attack_op[row] |= (uint8_t)(1u << (aop - 1));
            if (slv > 1 && aop >= 1 && aop <= WOBS_OPS) {
                st->npc_req_ops[row] |= (uint8_t)(1u << (aop - 1));
                st->npc_op_skill[row][aop - 1] = OSRS_SKILL_SLAYER;
                st->npc_op_level[row][aop - 1] = slv;
            }
            if (WORLD_SLAYER_DEF_FINISH[d]) npc_use_cand[row] = 1;
        }
        const OsrsQuestMulti* multi = world_quest_multi(OSRS_QUEST_MULTI_NPC, npc);
        st->npc_multi[row] = multi;
        if (npc == MA_NPC_KOLODION || pc_exchange_npc(npc) || npc == WG_NPC_KAMFREENA || npc == WG_NPC_LORELAI || multi) npc_use_cand[row] = 1;
        if (!multi || row_spawn[row] == WORLD_NONE32) continue;
        /* The base's ops are a union over all views. Only remove quest-owned
           buttons absent from this view, never an independent shop or combat op. */
        WorldTarget target = {.handle = row_spawn[row], .type = npc, .kind = WORLD_TARGET_NPC};
        for (int op = 1; op <= WOBS_OPS; op++) {
            target.op = (uint8_t)op;
            uint16_t direct = world_target_script(w, &target, WORLD_TRIGGER_OP);
            uint16_t approach = world_target_script(w, &target, WORLD_TRIGGER_AP);
            if ((!direct && !approach) || (direct && direct != WORLD_SCRIPT_QUEST) || (approach && approach != WORLD_SCRIPT_QUEST_AP)) continue;
            for (uint32_t j = multi->first; j < multi->first + multi->count; j++) {
                uint16_t view = OSRS_QUEST_MULTI_TYPES[j];
                if (view == OSRS_QUEST_NONE) continue;
                if (!world_quest_npc_entry(OSRS_QT_OPNPC, npc, view, OSRS_QUEST_NONE, op) &&
                    !world_quest_npc_entry(OSRS_QT_OPNPC, npc, view, OSRS_QUEST_NONE, op | OSRS_QUEST_OP_AP))
                    st->npc_missing_ops[j] |= (uint8_t)(1u << (op - 1));
            }
        }
    }
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++)
        if (OSRS_QUEST_TRIGGERS[i].kind == OSRS_QT_USE_ON_NPC && OSRS_QUEST_TRIGGERS[i].type < WORLD_ENV_NPC_ID_LIMIT) {
            uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[OSRS_QUEST_TRIGGERS[i].type];
            if (row) npc_use_cand[row] = 1;
        }
    for (size_t k = 0; k < sizeof(SKILL_SHEAR) / sizeof(SKILL_SHEAR[0]); k++)
        if (SKILL_SHEAR[k].npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[SKILL_SHEAR[k].npc])
            npc_use_cand[WORLD_ENV_NPC_ROW_OF_ID[SKILL_SHEAR[k].npc]] = 1;
    for (size_t k = 0; k < sizeof(SKILL_LEPRECHAUNS) / sizeof(SKILL_LEPRECHAUNS[0]); k++)
        if (SKILL_LEPRECHAUNS[k] < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[SKILL_LEPRECHAUNS[k]])
            npc_use_cand[WORLD_ENV_NPC_ROW_OF_ID[SKILL_LEPRECHAUNS[k]]] = 1;
    /* Precompute exact static (use_obj, loc_def) and (use_obj, npc_row) use tables once per process. */
    uint16_t* use_loc_objs = (uint16_t*)malloc(OSRS_OBJ_COUNT * sizeof(uint16_t));
    uint16_t* use_npc_objs = (uint16_t*)malloc(OSRS_OBJ_COUNT * sizeof(uint16_t));
    uint16_t* use_loc_defs = (uint16_t*)malloc((s->loc_def_count ? s->loc_def_count : 1) * sizeof(uint16_t));
    if (!use_loc_objs || !use_npc_objs || !use_loc_defs) world_abort("obs use table scratch allocation failed");
    uint32_t n_ulo = 0, n_uno = 0, n_uld = 0;
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++) {
        if (st->use_src[o] >> WORLD_TARGET_LOC & 1) use_loc_objs[n_ulo++] = (uint16_t)o;
        if (st->use_src[o] >> WORLD_TARGET_NPC & 1) use_npc_objs[n_uno++] = (uint16_t)o;
    }
    for (uint32_t d = 0; d < s->loc_def_count; d++)
        if (st->loc_use[d]) use_loc_defs[n_uld++] = (uint16_t)d;
    for (uint32_t ui = 0; ui < n_ulo; ui++) {
        uint16_t use = use_loc_objs[ui];
        uint32_t hb = wobs_use_bloom_bit(use);
        uint64_t hmask = 1ull << (hb & 63);
        uint32_t hword = hb >> 6;
        for (uint32_t di = 0; di < n_uld; di++) {
            uint16_t def = use_loc_defs[di];
            WorldTarget t = {.tile = OSRS_QUEST_ANY_TILE, .type = def, .kind = WORLD_TARGET_LOC, .op = WORLD_OP_USE, .use_obj = use};
            uint8_t binding = wobs_loc_use_binding(w, &t, world_target_script(w, &t, WORLD_TRIGGER_OP));
            if (binding) {
                wobs_pair_put(&st->use_loc_tab, use, def, binding);
                st->loc_use_bloom[(size_t)def * 2 + hword] |= hmask;
            }
        }
    }
    for (int row = 1; row < WTAB_NPC_ROWS; row++) {
        if (!npc_use_cand[row] || row_spawn[row] == WORLD_NONE32) continue;
        uint32_t sp = row_spawn[row];
        uint16_t npc = WORLD_ENV_NPC[row].npc;
        for (uint32_t ui = 0; ui < n_uno; ui++) {
            uint16_t use = use_npc_objs[ui];
            WorldTarget t = {.handle = sp, .type = npc, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_USE, .use_obj = use};
            uint16_t direct = world_target_script(w, &t, WORLD_TRIGGER_OP);
            uint16_t approach = world_target_script(w, &t, WORLD_TRIGGER_AP);
            if (direct || approach) {
                int per_view = st->npc_multi[row] && (!direct || world_quest_owns(direct)) && (!approach || world_quest_owns(approach));
                st->npc_row_use[row] = 1;
                wobs_pair_put(&st->use_npc_tab, use, (uint16_t)row, per_view ? 2 : 1);
            }
        }
    }
    free(use_loc_objs), free(use_npc_objs), free(use_loc_defs);
    for (size_t k = 0; k < sizeof(SKILL_NPC_OPS) / sizeof(SKILL_NPC_OPS[0]); k++) {
        uint32_t npc = SKILL_NPC_OPS[k].npc;
        uint8_t slot = SKILL_NPC_OPS[k].slot;
        if (npc >= WORLD_ENV_NPC_ID_LIMIT || slot < 1 || slot > WOBS_OPS) continue;
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
        if (!row) continue;
        uint16_t r0 = SKILL_NPC_OPS[k].row;
        uint8_t kind = SKILL_ROWS[r0].kind;
        if (kind == SKILL_ROW_PICKPOCKET) {
            if (!w->skill->other->ix->row_on[r0]) continue;
            uint8_t lv = SKILL_ROWS[r0].level;
            if (lv > 1) {
                st->npc_req_ops[row] |= (uint8_t)(1u << (slot - 1));
                st->npc_op_skill[row][slot - 1] = OSRS_SKILL_THIEVING;
                st->npc_op_level[row][slot - 1] = lv;
            }
        } else if (kind == SKILL_ROW_GATHER_NPC && SKILL_ROWS[r0].skill == OSRS_SKILL_FISHING) {
            st->npc_req_ops[row] |= (uint8_t)(1u << (slot - 1));
            st->npc_op_skill[row][slot - 1] = OSRS_SKILL_FISHING;
        }
    }
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++) {
        uint8_t m = 0;
        for (int k = 0; k < WOBS_OPS; k++) {
            int kind = wtab_kind(WORLD_ENV_OBJ_OPS[o], k);
            if (kind == WORLD_ENV_OBJ_VERB_DROP) {
                m |= (uint8_t)(1u << k);
            } else if (kind != WORLD_ENV_OBJ_VERB_EQUIP && kind != WORLD_ENV_OBJ_VERB_EAT && kind != WORLD_ENV_OBJ_VERB_DRINK) {
                WorldTarget ht = {.type = (uint16_t)o, .kind = WORLD_TARGET_HELD, .op = (uint8_t)(k + 1)};
                if (world_target_script(w, &ht, WORLD_TRIGGER_OP) != 0) m |= (uint8_t)(1u << k);
            }
        }
        const OsrsConsumable* c = world_consumable((uint16_t)o);
        int eat_op = wobs_iop_with((uint16_t)o, WORLD_ENV_OBJ_VERB_EAT);
        int drink_op = wobs_iop_with((uint16_t)o, WORLD_ENV_OBJ_VERB_DRINK);
        m |= (uint8_t)((wobs_iop_with((uint16_t)o, WORLD_ENV_OBJ_VERB_EQUIP) != 0 && osrs_obj_equip((uint16_t)o) != NULL &&
                        o != 288u && o != 286u && o != 287u) << WOBS_OPS);
        m |= (uint8_t)((eat_op && ((c && c->op == eat_op) ||
            osrs_quest_trigger_entry(OSRS_QT_OPHELD, (int)o, OSRS_QUEST_NONE, eat_op, OSRS_QUEST_ANY_TILE) != OSRS_QUEST_NODE_END)) << (WOBS_OPS + 1));
        m |= (uint8_t)((drink_op && ((c && c->op == drink_op) || (drink_op == 1 && (cox_is_potion(o) || toa_is_supply_item(o))) ||
            osrs_quest_trigger_entry(OSRS_QT_OPHELD, (int)o, OSRS_QUEST_NONE, drink_op, OSRS_QUEST_ANY_TILE) != OSRS_QUEST_NODE_END)) << (WOBS_OPS + 2));
        st->inv_mask[o] = m;
        st->charged[o] = world_charge_obj((uint16_t)o) != NULL;
        WorldTarget t = {.type = (uint16_t)o, .kind = WORLD_TARGET_WORN};
        for (int op = 1; op <= WOBS_WORN_OPS + 1; op++) {
            t.op = (uint8_t)op;
            if (!world_target_script(w, &t, WORLD_TRIGGER_OP)) continue;
            if (op > WOBS_WORN_OPS) world_abort("a worn op past the WOBS_WORN_OPS classes of its record");
            st->worn_ops[o] |= (uint8_t)(1u << (op - 1));
        }
    }
    for (int i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++)
        if ((OSRS_QUEST_TRIGGERS[i].kind == OSRS_QT_OPLOC || OSRS_QUEST_TRIGGERS[i].kind == OSRS_QT_USE_ON_LOC) &&
            OSRS_QUEST_TRIGGERS[i].tile != OSRS_QUEST_ANY_TILE)
            st->exact_tiles[st->n_exact++] = OSRS_QUEST_TRIGGERS[i].tile;
    qsort(st->exact_tiles, st->n_exact, sizeof(uint32_t), wobs_u32_cmp);
    const WhtIndex* hunt = w->skill->other->ix->hunt;
    st->zone_open = (uint64_t*)malloc(((size_t)s->slot_count << 8) * sizeof(uint64_t));
    st->zone_iloc_begin = (uint32_t*)malloc((((size_t)s->slot_count << 8) + 1) * sizeof(uint32_t));
    st->ilocs = (WobsLoc*)malloc((size_t)(s->loc_count ? s->loc_count : 1) * sizeof(WobsLoc));
    if (!st->zone_open || !st->zone_iloc_begin || !st->ilocs) world_abort("obs iloc tables allocation failed");
    uint32_t ni = 0;
    for (uint32_t zone = 0; zone < s->slot_count << 8; zone++) {
        st->zone_open[zone] = wobs_open_mask(osrs_world_zone_steps(s, zone), world_static_flag_line(s, zone));
        st->zone_iloc_begin[zone] = ni;
        for (uint32_t i = s->zone_loc_begin[zone]; i < s->zone_loc_begin[zone + 1]; i++) {
            const OsrsWorldLoc* l = &s->locs[i];
            const OsrsWorldLocDef* d = &s->loc_defs[l->def];
            uint32_t tile = world_zone_tile_packed(s, zone, l->tile);
            int exact = st->n_exact && wobs_exact_tile(st, tile);
            uint8_t flags = exact && (st->loc_use[l->def] || l->edge_count) ? WOBS_LOC_EXACT : 0;
            uint8_t owned = st->loc_ops[l->def];
            if (st->loc_edges[l->def] || exact) {
                if (wht_is_trap_def(hunt, l->def)) flags |= WOBS_SLOC_LIVE;
                else owned |= wobs_owned_ops(w, (WorldTarget){.tile = tile, .type = l->def, .kind = WORLD_TARGET_LOC, .shape_angle = l->shape_angle});
            }
            if (d->multi_count && world_quest_multi(OSRS_QUEST_MULTI_LOC, (int)s->loc_def_cache_id[l->def])) flags |= WOBS_SLOC_QMULTI;
            uint16_t shown = l->def;
            uint8_t lf = st->def_live_flags[l->def];
            if (flags & (WOBS_SLOC_QMULTI | WOBS_SLOC_LIVE)) {
                if (l->edge_count) lf |= WOBS_LF_EDGE;
            } else {
                shown = osrs_world_loc_shown(s, l->def);
                if (shown == WORLD_NONE16) continue;
                owned &= st->loc_shows[shown];
                if (l->edge_count && owned) {
                    uint8_t trav = (uint8_t)(owned & ~st->loc_ops[l->def]);
                    for (uint8_t m = trav; m; m &= (uint8_t)(m - 1)) {
                        int op = __builtin_ctz(m) + 1;
                        /* A placement-only op can belong to a quest rather than the traversal edge. */
                        if (exact && osrs_quest_trigger_entry(OSRS_QT_OPLOC, s->loc_def_cache_id[l->def], OSRS_QUEST_NONE, op, tile) != OSRS_QUEST_NODE_END) continue;
                        uint16_t op_str = s->loc_defs[shown].op[op - 1];
                        int open = 0, has_req = 0;
                        if (op_str) {
                            for (uint32_t e = l->edge_first; e < (uint32_t)l->edge_first + l->edge_count; e++) {
                                const OsrsWorldEdge* g = &s->edges[e];
                                if (!world_traverse_matches(w, l->def, op_str, g)) continue;
                                uint16_t first = WORLD_ENV_REQ_FIRST[g->req], end = WORLD_ENV_REQ_FIRST[g->req + 1];
                                open |= world_traverse_req_possible(first, end);
                                has_req |= first != end;
                            }
                        }
                        if (!open) owned &= (uint8_t)~(1u << (op - 1));
                        else if (has_req) lf |= WOBS_LF_EDGE;
                    }
                }
                if (!owned && !st->loc_use[l->def]) continue;
                if (wsk_ix->def_facility[shown]) lf |= WOBS_LF_FACILITY;
            }
            uint8_t sz = 0;
            uint32_t rcomp = wobs_static_loc_reach_comp(s, w->reach ? &w->reach->baked : NULL, i, tile, l->def, l->shape_angle, &sz);
            uint32_t rstrip = wobs_static_loc_reach_comp(s, w->reach ? &w->reach->stripped : NULL, i, tile, l->def, l->shape_angle, NULL);
            st->ilocs[ni++] = (WobsLoc){i, tile, rcomp, rstrip, l->def, shown, l->shape_angle, owned, (uint8_t)(flags | sz), lf};
        }
    }
    st->zone_iloc_begin[s->slot_count << 8] = ni;
    for (uint16_t i = 0; i < WM_ITEM_COUNT; i++) st->ge_order[i] = i;
    qsort(st->ge_order, WM_ITEM_COUNT, sizeof(uint16_t), wobs_ge_cmp);
    for (int i = 0, l = 0; l <= WOBS_LETTERS; l++) {
        while (i < WM_ITEM_COUNT && wobs_letter(WM_ITEMS[st->ge_order[i]].obj) < l) i++;
        st->ge_letter[l] = (uint16_t)i;
    }
    for (int r = 0; r < WTAB_NPC_ROWS; r++)
        for (int op = 0; op < WOBS_OPS; op++) st->npc_shop_id[r][op] = WORLD_NONE16;
    for (int k = 0; k < WE_NPC_BINDING_COUNT; k++) {
        uint16_t npc = WE_NPC_BINDINGS[k].key;
        if (npc >= WORLD_ENV_NPC_ID_LIMIT || WE_NPC_BINDINGS[k].op < 1 || WE_NPC_BINDINGS[k].op > WOBS_OPS) continue;
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
        if (!row) continue;
        if (WE_NPC_BINDINGS[k].role == WE_ROLE_SHOP) {
            int op = WE_NPC_BINDINGS[k].op - 1;
            uint8_t bit = (uint8_t)(1u << op);
            st->npc_shop_op[row] |= bit;
            uint16_t sid = (WS_SHOPS[WE_NPC_BINDINGS[k].shop].flags & WS_SHOP_GENERAL) ? WORLD_NONE16 : WE_NPC_BINDINGS[k].shop;
            if (st->npc_shop_id[row][op] == WORLD_NONE16) st->npc_shop_id[row][op] = sid;
            else if (st->npc_shop_id[row][op] != sid) st->npc_shop_dyn[row] |= bit;
        } else if (WE_NPC_BINDINGS[k].role == WE_ROLE_COLLECT) {
            st->npc_collect_op[row] |= (uint8_t)(1u << (WE_NPC_BINDINGS[k].op - 1));
        }
    }
    for (int ti = 0; ti < OSRS_QUEST_TRIGGER_COUNT; ti++) {
        const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[ti];
        if (tr->kind == OSRS_QT_OPNPC && tr->type < WORLD_ENV_NPC_ID_LIMIT) {
            uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[tr->type];
            if (row && st->npc_shop_op[row]) st->npc_shop_dyn[row] |= st->npc_shop_op[row];
        }
    }
    for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
        uint16_t npc = s->npc_spawns[i].npc;
        if (npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
        uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
        if (!row || !st->npc_shop_op[row]) continue;
        for (uint8_t sm = st->npc_shop_op[row]; sm; sm &= (uint8_t)(sm - 1)) {
            int op = __builtin_ctz(sm);
            if (st->npc_shop_dyn[row] >> op & 1) continue;
            WorldTarget nt = {.handle = i, .type = npc, .kind = WORLD_TARGET_NPC, .op = (uint8_t)(op + 1)};
            uint16_t s_op = world_target_script(w, &nt, WORLD_TRIGGER_OP);
            uint16_t s_ap = world_target_script(w, &nt, WORLD_TRIGGER_AP);
            if (s_op != WE_SCRIPT_SHOP || (s_ap && s_ap != WE_SCRIPT_SHOP)) {
                st->npc_shop_dyn[row] |= (uint8_t)(1u << op);
            } else {
                const WeBinding* b = we_target_binding(&nt);
                uint16_t sid = (!b || b->role != WE_ROLE_SHOP || (WS_SHOPS[b->shop].flags & WS_SHOP_GENERAL)) ? WORLD_NONE16 : b->shop;
                if (sid != st->npc_shop_id[row][op]) st->npc_shop_dyn[row] |= (uint8_t)(1u << op);
            }
        }
    }
    for (int m = 0; m < WORLD_SLAYER_MASTER_COUNT; m++)
        for (int j = 0; j < 2; j++) {
            uint16_t npc = WORLD_SLAYER_MASTERS[m].npc[j];
            if (npc && npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
                st->npc_slayer_master[WORLD_ENV_NPC_ROW_OF_ID[npc]] = (uint8_t)(m + 1);
        }
    for (size_t k = 0; k < sizeof(SKILL_ESS_TELEPORTERS) / sizeof(SKILL_ESS_TELEPORTERS[0]); k++) {
        uint32_t npc = SKILL_ESS_TELEPORTERS[k].npc;
        uint8_t op = SKILL_ESS_TELEPORTERS[k].op;
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc] && op >= 1 && op <= WOBS_OPS)
            st->npc_ess_tele_op[WORLD_ENV_NPC_ROW_OF_ID[npc]] |= (uint8_t)(1u << (op - 1));
    }
    for (size_t k = 0; k < sizeof(SKILL_SHEAR) / sizeof(SKILL_SHEAR[0]); k++) {
        uint32_t npc = SKILL_SHEAR[k].npc;
        if (npc < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[npc])
            st->npc_shear_op[WORLD_ENV_NPC_ROW_OF_ID[npc]] |= 1u;
    }
    for (uint32_t r = 0; r < WTAB_NPC_ROWS; r++)
        st->npc_special_ops[r] = (uint8_t)(st->npc_req_ops[r] | st->npc_collect_op[r] | st->npc_shop_op[r] |
                                           st->npc_ess_tele_op[r] | st->npc_shear_op[r] | (st->npc_slayer_master[r] ? 0xFFu : 0u));
    /* Per-NPC-row and per-loc-def content quest relevance lists (for dynamic active/startable quest obs bit). */
    {
        uint64_t (*nqm)[3] = (uint64_t (*)[3])calloc(WTAB_NPC_ROWS, sizeof(*nqm));
        uint64_t (*lqm)[3] = (uint64_t (*)[3])calloc(s->loc_def_count ? s->loc_def_count : 1, sizeof(*lqm));
        if (!nqm || !lqm) world_abort("obs quest map allocation failed");
        for (int ti = 0; ti < OSRS_QUEST_TRIGGER_COUNT; ti++) {
            const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[ti];
            int is_npc = tr->kind == OSRS_QT_OPNPC || tr->kind == OSRS_QT_USE_ON_NPC || tr->kind == OSRS_QT_KILL;
            int is_loc = tr->kind == OSRS_QT_OPLOC || tr->kind == OSRS_QT_USE_ON_LOC;
            if (!is_npc && !is_loc) continue;
            uint16_t ents[32];
            int n_ents = 0;
            if (is_npc) {
                if (tr->type < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[tr->type])
                    ents[n_ents++] = WORLD_ENV_NPC_ROW_OF_ID[tr->type];
                for (int m = 0; m < (int)(sizeof(OSRS_QUEST_MULTIS) / sizeof(OSRS_QUEST_MULTIS[0])) && n_ents < 32; m++) {
                    const OsrsQuestMulti* xm = &OSRS_QUEST_MULTIS[m];
                    if (xm->kind != OSRS_QUEST_MULTI_NPC || xm->base >= WORLD_ENV_NPC_ID_LIMIT) continue;
                    int match = 0;
                    for (uint32_t j = 0; j < xm->count; j++)
                        if (OSRS_QUEST_MULTI_TYPES[xm->first + j] == tr->type) { match = 1; break; }
                    if (!match) continue;
                    uint16_t br = WORLD_ENV_NPC_ROW_OF_ID[xm->base];
                    if (!br) continue;
                    int dup = 0;
                    for (int k = 0; k < n_ents; k++) if (ents[k] == br) { dup = 1; break; }
                    if (!dup) ents[n_ents++] = br;
                }
            } else if (is_loc) {
                uint16_t d0 = osrs_world_def_of_cache_id(s, (uint32_t)tr->type);
                if (d0 != WORLD_NONE16) ents[n_ents++] = d0;
                for (int m = 0; m < (int)(sizeof(OSRS_QUEST_MULTIS) / sizeof(OSRS_QUEST_MULTIS[0])) && n_ents < 32; m++) {
                    const OsrsQuestMulti* xm = &OSRS_QUEST_MULTIS[m];
                    if (xm->kind != OSRS_QUEST_MULTI_LOC) continue;
                    int match = 0;
                    for (uint32_t j = 0; j < xm->count; j++)
                        if (OSRS_QUEST_MULTI_TYPES[xm->first + j] == tr->type) { match = 1; break; }
                    if (!match) continue;
                    uint16_t bd = osrs_world_def_of_cache_id(s, (uint32_t)xm->base);
                    if (bd == WORLD_NONE16) continue;
                    int dup = 0;
                    for (int k = 0; k < n_ents; k++) if (ents[k] == bd) { dup = 1; break; }
                    if (!dup) ents[n_ents++] = bd;
                }
            }
            if (!n_ents) continue;
            uint16_t q[256];
            int qh = 0, qt = 0;
            if (tr->entry != OSRS_QUEST_NODE_END) q[qt++] = tr->entry;
            uint64_t cm[3] = {0, 0, 0};
            while (qh < qt) {
                const OsrsQuestNode* x = &OSRS_QUEST_NODES[q[qh++]];
                uint16_t nxt[WOBS_DIALOG_OPTIONS];
                int nn = 0;
                int ci = -1;
                if (x->kind == OSRS_QN_EFFECT) {
                    if (x->a == OSRS_QE_COMPLETE) {
                        for (int c = 0; c < OSRS_QUEST_CONTENT_COUNT; c++)
                            if (OSRS_QUEST_CONTENT_QUESTS[c] == x->b) { ci = c; break; }
                    } else if (x->a == OSRS_QE_SET_VAR || x->a == OSRS_QE_ADD_VAR || x->a == OSRS_QE_DELIVER) {
                        uint16_t vr = x->a == OSRS_QE_DELIVER ? (uint16_t)(x->c & 0xFFFFu) : x->b;
                        OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[vr];
                        for (int c = 0; c < OSRS_QUEST_CONTENT_COUNT; c++) {
                            const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[c]];
                            if (d->progress.varp == r.varp && d->progress.lo == r.lo && d->progress.hi == r.hi) { ci = c; break; }
                        }
                    }
                    if (x->a != OSRS_QE_FALLTHROUGH) nxt[nn++] = x->next;
                } else if (x->kind == OSRS_QN_BRANCH) {
                    if (x->a == OSRS_QC_VAR_EQ || x->a == OSRS_QC_VAR_GE) {
                        OsrsQuestVarRef r = OSRS_QUEST_VAR_REFS[x->b];
                        for (int c = 0; c < OSRS_QUEST_CONTENT_COUNT; c++) {
                            const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[c]];
                            if (d->progress.varp == r.varp && d->progress.lo == r.lo && d->progress.hi == r.hi) { ci = c; break; }
                        }
                    }
                    nxt[nn++] = x->alt;
                    nxt[nn++] = x->next;
                } else if (x->kind == OSRS_QN_MENU) {
                    for (int k = 0; k < x->a && nn < WOBS_DIALOG_OPTIONS; k++) nxt[nn++] = OSRS_QUEST_OPTIONS[x->b + k].target;
                } else if (x->kind != OSRS_QN_END && x->kind != OSRS_QN_LOCK) {
                    nxt[nn++] = x->next;
                }
                if (ci >= 0 && ci < OSRS_QUEST_CONTENT_COUNT) cm[ci >> 6] |= 1ull << (ci & 63);
                for (int j = 0; j < nn && qt < 256; j++) {
                    uint16_t to = nxt[j];
                    if (to == OSRS_QUEST_NODE_END) continue;
                    int seen = 0;
                    for (int v = 0; v < qt; v++)
                        if (q[v] == to) { seen = 1; break; }
                    if (!seen) q[qt++] = to;
                }
            }
            for (int ei = 0; ei < n_ents; ei++) {
                uint16_t ent = ents[ei];
                if (is_npc)
                    for (int b = 0; b < 3; b++) nqm[ent][b] |= cm[b];
                else
                    for (int b = 0; b < 3; b++) lqm[ent][b] |= cm[b];
            }
        }
        uint32_t ntot = 0, ltot = 0;
        for (int r = 0; r < WTAB_NPC_ROWS; r++)
            for (int b = 0; b < 3; b++) ntot += (uint32_t)__builtin_popcountll(nqm[r][b]);
        for (uint32_t d = 0; d < s->loc_def_count; d++)
            for (int b = 0; b < 3; b++) ltot += (uint32_t)__builtin_popcountll(lqm[d][b]);
        st->npc_q_list = (uint8_t*)malloc(ntot ? ntot : 1);
        st->loc_q_first = (uint32_t*)calloc(s->loc_def_count + 1, sizeof(uint32_t));
        st->loc_q_list = (uint8_t*)malloc(ltot ? ltot : 1);
        if (!st->npc_q_list || !st->loc_q_first || !st->loc_q_list) world_abort("obs quest list allocation failed");
        uint32_t ni2 = 0;
        for (int r = 0; r < WTAB_NPC_ROWS; r++) {
            st->npc_q_first[r] = (uint16_t)ni2;
            for (int b = 0; b < 3; b++)
                for (uint64_t m = nqm[r][b]; m; m &= m - 1) st->npc_q_list[ni2++] = (uint8_t)(b * 64 + __builtin_ctzll(m));
        }
        st->npc_q_first[WTAB_NPC_ROWS] = (uint16_t)ni2;
        uint32_t li2 = 0;
        for (uint32_t d = 0; d < s->loc_def_count; d++) {
            st->loc_q_first[d] = li2;
            for (int b = 0; b < 3; b++)
                for (uint64_t m = lqm[d][b]; m; m &= m - 1) st->loc_q_list[li2++] = (uint8_t)(b * 64 + __builtin_ctzll(m));
        }
        st->loc_q_first[s->loc_def_count] = li2;
        free(nqm), free(lqm);
    }
    /* Compass order: Bank, GE, Furnace, Anvil, Fishing, Shop, Slayer tasks, Quests. */
    {
        WobsNavBuf nav[6] = {{0}}, fish = {0};
        uint8_t npc_cat[WTAB_NPC_ROWS];
        memset(npc_cat, 0, sizeof(npc_cat));
        for (int k = 0; k < WE_NPC_BINDING_COUNT; k++) {
            uint16_t npc = WE_NPC_BINDINGS[k].key;
            if (npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
            uint16_t row = WORLD_ENV_NPC_ROW_OF_ID[npc];
            if (!row) continue;
            if (WE_NPC_BINDINGS[k].role == WE_ROLE_BANK) npc_cat[row] |= 1u << 0;
            else if (WE_NPC_BINDINGS[k].role == WE_ROLE_EXCHANGE) npc_cat[row] |= 1u << 1;
            else if (WE_NPC_BINDINGS[k].role == WE_ROLE_SHOP) npc_cat[row] |= 1u << 5;
        }
        int16_t* npc_fish_type = (int16_t*)malloc(WORLD_ENV_NPC_ID_LIMIT * sizeof(int16_t));
        if (!npc_fish_type) world_abort("obs nav fish_type allocation failed");
        for (uint32_t i = 0; i < WORLD_ENV_NPC_ID_LIMIT; i++) npc_fish_type[i] = -1;
        uint16_t ft_cap = 64;
        st->fish_types = (typeof(st->fish_types))malloc(ft_cap * sizeof(*st->fish_types));
        if (!st->fish_types) world_abort("obs nav fish allocation failed");
        for (size_t k = 0; k < sizeof(SKILL_NPC_OPS) / sizeof(SKILL_NPC_OPS[0]); k++) {
            uint32_t npc = SKILL_NPC_OPS[k].npc;
            if (npc >= WORLD_ENV_NPC_ID_LIMIT) continue;
            const SkillRow* sr = &SKILL_ROWS[SKILL_NPC_OPS[k].row];
            if (sr->kind != SKILL_ROW_GATHER_NPC || sr->skill != OSRS_SKILL_FISHING) continue;
            if (st->fish_type_n && st->fish_types[st->fish_type_n - 1].npc == (uint16_t)npc) {
                st->fish_types[st->fish_type_n - 1].op_count++;
            } else {
                if (st->fish_type_n == ft_cap) {
                    ft_cap *= 2;
                    st->fish_types = (typeof(st->fish_types))realloc(st->fish_types, ft_cap * sizeof(*st->fish_types));
                    if (!st->fish_types) world_abort("obs nav fish_types realloc failed");
                }
                if (st->fish_type_n >= 255) world_abort("obs nav too many fishing npc types");
                npc_fish_type[npc] = (int16_t)st->fish_type_n;
                st->fish_types[st->fish_type_n++] = (typeof(st->fish_types[0])){(uint16_t)npc, (uint16_t)k, 1, 0};
            }
        }
        WobsNavBuf slayer_buf[256] = {{0}}, quest_buf[256] = {{0}};
        uint8_t* loc_cat = (uint8_t*)calloc(s->loc_def_count, 1);
        if (!loc_cat) world_abort("obs nav loc_cat allocation failed");
        for (int k = 0; k < WE_LOC_BINDING_COUNT; k++)
            if (WE_LOC_BINDINGS[k].role == WE_ROLE_BANK && WE_LOC_BINDINGS[k].key < s->loc_def_count)
                loc_cat[WE_LOC_BINDINGS[k].key] |= 1u << 0;
        for (uint32_t d = 0; d < s->loc_def_count; d++) {
            if (wsk_ix->def_facility[d] & SKILL_FACILITY_FURNACE) loc_cat[d] |= 1u << 2;
            if (wsk_ix->def_facility[d] & SKILL_FACILITY_ANVIL) loc_cat[d] |= 1u << 3;
        }
        for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
            const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
            int16_t x = (int16_t)osrs_world_tile_x(sp->tile), y = (int16_t)osrs_world_tile_y(sp->tile);
            uint8_t pl = (uint8_t)osrs_world_tile_plane(sp->tile);
            if (sp->npc < WORLD_ENV_NPC_ID_LIMIT && npc_fish_type[sp->npc] >= 0)
                wobs_nav_push(&fish, (WobsNavPt){x, y, pl, 0, (uint16_t)npc_fish_type[sp->npc]}, 24);
            uint16_t row = wobs_npc_row(sp->npc);
            if (row) {
                for (int c = 0; c < 6; c++)
                    if (npc_cat[row] >> c & 1) wobs_nav_push(&nav[c], (WobsNavPt){x, y, pl, 0, 0}, 24);
                for (uint16_t qk = st->npc_q_first[row]; qk < st->npc_q_first[row + 1]; qk++)
                    wobs_nav_push(&quest_buf[st->npc_q_list[qk]], (WobsNavPt){x, y, pl, 0, row}, 16);
            }
            if (osrs_npc_has_def(sp->npc)) {
                uint16_t def = (uint16_t)osrs_npc_def_index(sp->npc);
                for (int t = 0; t < 2; t++) {
                    uint8_t tid = WORLD_SLAYER_DEF_TASK[def][t];
                    if (tid) wobs_nav_push(&slayer_buf[tid], (WobsNavPt){x, y, pl, 0, 0}, 16);
                }
            }
        }
        for (uint32_t z = 0; z < s->slot_count << 8; z++) {
            uint32_t cnt = 0;
            const OsrsWorldLoc* locs = osrs_world_zone_locs(s, z, &cnt);
            if (!cnt) continue;
            for (uint32_t i = 0; i < cnt; i++) {
                uint16_t def = locs[i].def;
                uint8_t cats = loc_cat[def];
                int has_q = st->loc_q_first[def] < st->loc_q_first[def + 1];
                if (!cats && !has_q) continue;
                uint32_t lt = world_zone_tile_packed(s, z, locs[i].tile);
                int16_t x = (int16_t)osrs_world_tile_x(lt), y = (int16_t)osrs_world_tile_y(lt);
                uint8_t pl = (uint8_t)osrs_world_tile_plane(lt);
                for (int c = 0; c < 6; c++)
                    if (cats >> c & 1) wobs_nav_push(&nav[c], (WobsNavPt){x, y, pl, 0, 0}, 24);
                for (uint32_t qk = st->loc_q_first[def]; qk < st->loc_q_first[def + 1]; qk++)
                    wobs_nav_push(&quest_buf[st->loc_q_list[qk]], (WobsNavPt){x, y, pl, 1, def}, 16);
            }
        }
        free(loc_cat);
        free(npc_fish_type);
        for (int c = 0; c < 6; c++)
            if (c != 4) wobs_nav_finish(&st->nav_soa[c], &nav[c]);
        st->fish_wild = (uint8_t*)malloc(fish.n ? fish.n : 1u);
        st->fish_type = (uint8_t*)malloc(fish.n ? fish.n : 1u);
        if (!st->fish_wild || !st->fish_type) world_abort("obs fish soa allocation failed");
        /* The tool, level and bait predicate reads only each op's (row, count).
           Group identical cascades after thinning points by NPC, preserving point order. */
        uint8_t group[256];
        int groups = 0;
        for (int t = 0; t < st->fish_type_n; t++) {
            int g = 0, n = st->fish_types[t].op_count;
            for (; g < groups; g++) {
                if (st->fish_types[g].op_count != n) continue;
                const SkillNpcOp* a = SKILL_NPC_OPS + st->fish_types[t].op_first;
                const SkillNpcOp* b = SKILL_NPC_OPS + st->fish_types[g].op_first;
                int k = 0;
                while (k < n && a[k].row == b[k].row && a[k].count == b[k].count) k++;
                if (k == n) break;
            }
            if (g == groups) st->fish_types[groups++] = st->fish_types[t];
            group[t] = (uint8_t)g;
        }
        st->fish_type_n = (uint16_t)groups;
        for (uint16_t j = 0; j < fish.n; j++) {
            const WobsNavPt* pt = &fish.p[j];
            st->fish_wild[j] = (osrs_world_area(s, (uint32_t)pt->x, (uint32_t)pt->y, pt->plane) & OSRS_WORLD_AREA_WILDERNESS) != 0;
            st->fish_type[j] = group[pt->ent];
        }
        wobs_nav_finish(&st->fish_soa, &fish);
        /* Collect traversable surface<->underground portals from static edges for dungeon compass geometry. */
        uint32_t n_s2u = 0, cap_s2u = 512;
        WobsPortal* s2u = (WobsPortal*)malloc(cap_s2u * sizeof(WobsPortal));
        WobsNavBuf u2s_buf = {0};
        if (!s2u) world_abort("obs portal table allocation failed");
        const uint32_t req_limit = (uint32_t)(sizeof(WORLD_ENV_REQ_FIRST) / sizeof(WORLD_ENV_REQ_FIRST[0])) - 1u;
        for (uint32_t ei = 0; ei < s->edge_count; ei++) {
            const OsrsWorldEdge* e = &s->edges[ei];
            if (!world_traverse_candidate(e)) continue;
            if (e->req && e->req < req_limit && WORLD_ENV_REQ_FIRST[e->req] < WORLD_ENV_REQ_FIRST[e->req + 1] &&
                WORLD_ENV_REQ_TERM[WORLD_ENV_REQ_FIRST[e->req]].kind == OSRS_WORLD_REQ_NEVER)
                continue;
            int fx = (int)osrs_world_tile_x(e->origin), fy = (int)osrs_world_tile_y(e->origin);
            uint8_t fpl = (uint8_t)osrs_world_tile_plane(e->origin);
            int tx = (int)osrs_world_tile_x(e->dest), ty = (int)osrs_world_tile_y(e->dest);
            if (fy < 6400 && ty >= 6400) {
                if (n_s2u == cap_s2u) {
                    cap_s2u *= 2u;
                    s2u = (WobsPortal*)realloc(s2u, cap_s2u * sizeof(WobsPortal));
                    if (!s2u) world_abort("obs portal realloc failed");
                }
                s2u[n_s2u++] = (WobsPortal){(int16_t)fx, (int16_t)fy, (int16_t)tx, (int16_t)ty};
            } else if (fy >= 6400 && ty < 6400) {
                wobs_nav_push(&u2s_buf, (WobsNavPt){(int16_t)fx, (int16_t)fy, fpl, 0, 0}, 4);
            }
        }
        wobs_nav_finish(&st->under_exits_soa, &u2s_buf);
        wobs_nav_finish_tasks(&st->slayer_soa, slayer_buf, st->slayer_off, st->slayer_n, s2u, n_s2u, NULL);
        wobs_nav_finish_tasks(&st->quest_soa, quest_buf, st->quest_off, st->quest_n, s2u, n_s2u, st->quest_bbox);
        free(s2u);
    }
    /* Skills whose boosts can change which quests are startable. */
    {
        uint32_t bmask = 0;
        for (int ci = 0; ci < OSRS_QUEST_CONTENT_COUNT; ci++) {
            const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[ci]];
            if ((d->flags & (OSRS_QUEST_CHECK_SKILLS_ON_START | OSRS_QUEST_BOOSTABLE)) !=
                (OSRS_QUEST_CHECK_SKILLS_ON_START | OSRS_QUEST_BOOSTABLE))
                continue;
            for (int i = d->req_first; i < d->req_first + d->req_count; i++) {
                const OsrsQuestReq* r = &OSRS_QUEST_REQS[i];
                if (r->kind == OSRS_QUEST_REQ_STAT && r->stat < OSRS_SKILL_COUNT) bmask |= 1u << r->stat;
            }
        }
        st->quest_boost_skill_mask = bmask;
    }
    return st;
}

/* ---- per-world obs state ---- */

typedef struct {
    uint32_t tile;
    uint16_t obj, pool;
    uint8_t ops, qty8, flags, pad;
} WobsObj;

typedef struct {
    uint32_t tile;
    uint16_t pool, rank, obj;
    uint8_t qty8, stackable;
} WobsObjRef;

typedef struct {
    uint16_t pool, rank, owner;
} WobsPrivRef;

typedef struct {
    int16_t x0[8], x1[8], y0[8], y1[8];
} WobsBox8;

typedef struct {
    int16_t x[8], y[8];
} WobsXY8;

typedef struct {
    uint64_t occ, pub_sig;
    uint32_t item_off, zkey, world_zone, next_pub_tick, priv_off, dirty_next;
    uint16_t item_n, priv_n;
    uint8_t dirty;
    uint64_t extra[3]; /* bit planes of the visible pile size minus one on occupied tiles */
} WobsObjZone;
#ifdef __cplusplus
static_assert(WOBS_OBJS == 8 && WOBS_VIEW == 15, "public pile bit planes and inner ring visibility");
#else
_Static_assert(WOBS_OBJS == 8 && WOBS_VIEW == 15, "public pile bit planes and inner ring visibility");
#endif

/* New zones enter the index before stale zones leave it, so indices can exceed the object slot range. */
typedef struct {
    uint32_t key, idx;
} WobsOzSlot;

/* owner: 1 + the owning agent of an owned slot, WOBS_NPC_CHANGED for a static spawn showing a changed type, 0 for any other static spawn. */
#define WOBS_NPC_CHANGED 0xFFFFu
typedef struct {
    uint16_t x, y, idx, row;
    uint16_t owner, target;
    uint8_t plane, size, mode, ops, hp;
} WobsNpcRec;

/* Per-tick agent record: area flags, combat level, hp ratio, interaction target (WORLD_NONE16: none), weapon style, overhead, target op. */
typedef struct {
    uint32_t area;
    uint16_t target;
    uint8_t combat, hp, weapon_cue, overhead_cue, target_op, trade_available;
    uint16_t prev, next; /* Neighbors in the display order on a crowded tile. */
} WobsAgentRec;

#define WOBS_LANES 8
#define WOBS_LOC_SLAB 64
#define WOBS_FAR_AWAY 30000
#define WOBS_LEGAL_MEMO 512
#define WOBS_PGRID_CAP 4096u
#define WOBS_PGRID_MASK (WOBS_PGRID_CAP - 1u)
enum { WOBS_PGRID_SIDE = WOBS_VIEW + 1, WOBS_PGRID_HANDLES = WOBS_PGRID_CAP / 2 };
#ifdef __cplusplus
static_assert(WOBS_PLAYERS == WOBS_LANES && WOBS_VIEW * WOBS_PGRID_HANDLES <= INT16_MAX, "player ranks must fit one signed 16-bit vector");
#else
_Static_assert(WOBS_PLAYERS == WOBS_LANES && WOBS_VIEW * WOBS_PGRID_HANDLES <= INT16_MAX, "player ranks must fit one signed 16-bit vector");
#endif

/* Nearest peers including self, ordered by distance then handle. When the tile
   alone overflows, occupants use their own window into its display order. */
typedef struct {
    uint16_t x, y, plane, count, peers;
    uint16_t nearest[WOBS_PLAYERS + 1];
} WobsPlayerTile;

typedef struct {
    uint16_t begin, end;
} WobsPlayerCell;

typedef struct {
    WobsNpcRec npc[WOBS_NPCS];
    uint16_t player[WOBS_PLAYERS];
    WobsLoc loc[WOBS_LOCS];
    WobsObj obj[WOBS_OBJS];
    uint16_t shop_obj[WOBS_WIN]; /* Displayed page: earlier buyers and sellers can reorder live shop lines. */
    uint8_t n_npc, n_player, n_loc, n_obj;
    uint32_t pos, loc_seen, cand_key, terrain_key, n_cand, far_ok_lo, far_ok_hi, obj_pos, obj_pub_rev, obj_priv_rev, obj_bank_rev;
    uint64_t wealth_seen;
    int32_t grid_x, grid_y;
    uint8_t fresh, modal_seen, page, letter, obj_has_stackable, wealth_log8, ge_drawn, prev_n_npc, prev_n_player, prev_n_loc, prev_n_obj;
    uint8_t sel, sel_slot, sel_spell, book_stale, book, ac_drawn, delay_drawn, modal_drawn;
    uint8_t inv_mask_stale, loc_mask_stale, loc_obs_stale, gather_mask_stale, coins_10_seen, toll_seen, combat_makex_seen, broader_seen;
    uint8_t has_farm_loc, has_fm_pair, tile_fire_ok_seen, fm_lvl_seen;
    uint8_t ge_mask_nz_seen, inv_full_seen, npc_threat, prayer_combat_ok, unequip_cd_active, nav_dyn_dirty, consume_skill_dirty;
    uint8_t cues_drawn, hazards_drawn, proj_drawn;
    uint16_t npc_overflow, player_overflow, loc_overflow, obj_overflow;
    uint32_t inv_consume_bits, inv_trap_bits, inv_heal_bits;
    uint8_t gear_weapon, gear_held, gear_held_slot, gear_armor, gear_loaded, gear_spare, gear_heal;
    uint64_t consume_sig_seen, consume_skill_hash;
    uint16_t inv_fac_mask, unequip_cd_mask_seen;
    uint64_t gather_ok_mask;
    uint64_t fish_ok[4];
    int16_t fish_lvl_seen;
    WobsCompassCache nav_cache[6], fish_cache, slayer_cache, quest_cache;
    uint64_t q_active[3], q_startable[3];
    uint32_t sel_key_drawn, inv_use_held_ok, inv_use_loc_ok;
    uint32_t inv_loc_slots, inv_dyn_base;
    uint64_t inv_uloc_b0, inv_uloc_b1;
    uint8_t inv_dyn_base_kinds;
    uint32_t inv_use_dyn_ok, inv_use_dyn_mask_seen, inv_use_dyn_inv_rev;
    uint64_t inv_use_dyn_sig, terrain_ov_mask;
    uint32_t loc_reach_known, loc_reach_val;
    uint32_t side_style_cd, side_retal_cd, side_run_cd, side_spec_cd, side_ac_cd, side_acd_cd, side_prayer_cd;
    uint32_t unequip_cd[WOBS_WORN];
    uint64_t side_k0, side_k1, side_k2, side_stances;
    uint32_t slayer_points_seen;
    uint16_t slayer_count_seen;
    uint8_t slayer_task_seen, slayer_ma_seen;
    uint8_t walk_ok[WOBS_GRID * WOBS_GRID];
    uint32_t quest_views, cand_live;
    uint16_t cand_seg[25];
    WobsLoc* cand_big;
    WobsXY8* cand_xy_big;
    uint16_t sel_obj;
    uint8_t n_held, spells_drawn, held[WOBS_SPELLS];
    const uint8_t* steps[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
    OsrsObjInventory inv_seen;
    uint16_t worn_op_recs;
    uint32_t worn_rev_seen, xp_rev_seen;
    uint32_t xp_seen[OSRS_SKILL_COUNT];
    int16_t cur_seen[OSRS_SKILL_COUNT], base_seen[OSRS_SKILL_COUNT];
    uint32_t quest_seen, view_rev;
    const OsrsWorldReachMap* reach_map;
    uint64_t reach_key, rbox_key;
    uint64_t reach[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
    uint64_t open[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
    uint64_t walk[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
} WobsAgent;

typedef struct {
    uint32_t dmg_taken, dmg_dealt;
    uint8_t taken_kind, dealt_kind, touched, pad;
} WobsCombatAgent;

typedef struct {
    const WobsStatic* st;
    WobsAgent* agents;
    uint32_t agent_cap;
    WobsLoc* cand_slab;
    WobsXY8* cand_xy_slab;
    WobsNpcRec* npc;
    uint16_t* npc_live;
    WobsBox8 *nbox, *bbox;
    uint8_t* npc_personal; /* per box: lanes with per-player ownership or quest visibility */
    uint32_t n_npc, npc_cap, npc_live_cap, npc_b_begin[4], npc_b_end[4];
    int16_t *agent_x, *agent_y, *agent_p;
    uint8_t all_plane0;
    WobsAgentRec* agent_rec;
    uint32_t *pgrid_key, pgrid_used_n;
    WobsPlayerCell* pgrid_cells;
    uint16_t *pgrid_used, *agent_tile;
    WobsPlayerTile* player_tiles;
    uint64_t obj_uid;
    uint32_t obj_clock, obj_next_pub_tick, pub_rev;
    uint32_t pub_zlog[64];
    uint64_t oz_bloom[16];
    WobsObjZone* oz;
    uint16_t* oz_tinfo;
    WobsOzSlot* oz_tab;
    uint32_t oz_n, oz_pub_n, oz_cap, oz_tab_bits;
    uint16_t* pub_rank;
    WobsObj* pub_obj;
    WobsPrivRef *priv_pool, *priv_spare;
    WobsObjRef* agent_priv;
    uint32_t pub_i_used, pub_i_cap, priv_used, priv_cap, agent_priv_cap;
    uint32_t *priv_begin, *priv_count, *priv_rev;
    uint64_t *priv_sig, *priv_sig_next;
    uint64_t* legal;
    uint32_t legal_mask;
    WobsCombatAgent* ce_agents;
    uint32_t* ce_agent_dirty;
    uint32_t ce_agent_dirty_n;
    uint8_t* ce_npc_cue;
    uint32_t* ce_npc_dirty;
    uint32_t ce_npc_dirty_n, ce_npc_dirty_cap, ce_npc_cap;
    uint8_t ce_has_npc_cue;
} WobsWorld;

static inline void wobs_npc_ensure(WobsWorld* o, uint32_t need) {
    if (need <= o->npc_cap) return;
    uint32_t cap = o->npc_cap ? o->npc_cap : 256u;
    while (cap < need) cap *= 2u;
    o->npc = (WobsNpcRec*)realloc(o->npc, (size_t)cap * sizeof(WobsNpcRec));
    o->nbox = (WobsBox8*)realloc(o->nbox, (size_t)(cap / WOBS_NPC_BLOCK) * sizeof(WobsBox8));
    o->bbox = (WobsBox8*)realloc(o->bbox, (size_t)(((cap / WOBS_NPC_BLOCK) + 7u) / 8u) * sizeof(WobsBox8));
    o->npc_personal = (uint8_t*)realloc(o->npc_personal, cap / WOBS_NPC_BLOCK);
    if (!o->npc || !o->nbox || !o->bbox || !o->npc_personal) world_abort("obs npc allocation failed");
    o->npc_cap = cap;
}

static inline void wobs_npc_live_ensure(WobsWorld* o, uint32_t need) {
    if (need <= o->npc_live_cap) return;
    uint32_t cap = o->npc_live_cap ? o->npc_live_cap : 64u;
    while (cap < need) cap *= 2u;
    o->npc_live = (uint16_t*)realloc(o->npc_live, (size_t)cap * sizeof(uint16_t));
    if (!o->npc_live) world_abort("obs npc_live allocation failed");
    o->npc_live_cap = cap;
}

static inline void wobs_world_init(WobsWorld* o, const OsrsWorldStatic* s, const WobsStatic* st, uint32_t agents) {
    memset(o, 0, sizeof(*o));
    o->st = st, o->agent_cap = agents;
    size_t lanes = (s->npc_spawn_count + world_owned_capacity(agents) + 256 + 63) / 64 * 64;
    if (lanes >= WORLD_NONE16) world_abort("npc index does not fit u16");
    for (o->legal_mask = WOBS_LEGAL_MEMO - 1; o->legal_mask + 1 < 16 * agents; o->legal_mask = 2 * o->legal_mask + 1) {}
    o->agents = (WobsAgent*)calloc(agents, sizeof(WobsAgent));
    o->legal = (uint64_t*)calloc((size_t)o->legal_mask + 1, sizeof(uint64_t));
    o->cand_slab = (WobsLoc*)calloc((size_t)agents * WOBS_LOC_SLAB, sizeof(WobsLoc));
    o->cand_xy_slab = (WobsXY8*)calloc((size_t)agents * (WOBS_LOC_SLAB / 8), sizeof(WobsXY8));
    size_t agent_pad = agents < WOBS_LANES ? WOBS_LANES : agents;
    o->agent_x = (int16_t*)calloc(agent_pad, sizeof(int16_t));
    o->agent_y = (int16_t*)calloc(agent_pad, sizeof(int16_t));
    o->agent_p = (int16_t*)calloc(agent_pad, sizeof(int16_t));
    o->agent_rec = (WobsAgentRec*)calloc(agents, sizeof(WobsAgentRec));
    o->priv_begin = (uint32_t*)calloc((size_t)agents + 1, sizeof(uint32_t));
    o->priv_count = (uint32_t*)calloc(agents, sizeof(uint32_t));
    o->priv_rev = (uint32_t*)calloc(agents, sizeof(uint32_t));
    o->priv_sig = (uint64_t*)calloc(agents, sizeof(uint64_t));
    o->priv_sig_next = (uint64_t*)malloc(agents * sizeof(uint64_t));
    if (agents > WOBS_LANES) {
        if (agents > WOBS_PGRID_HANDLES) world_abort("obs agents exceeds pgrid capacity");
        o->pgrid_cells = (WobsPlayerCell*)malloc(WOBS_PGRID_CAP * sizeof(WobsPlayerCell));
        o->pgrid_key = (uint32_t*)calloc(WOBS_PGRID_CAP, sizeof(uint32_t));
        o->pgrid_used = (uint16_t*)malloc((size_t)agents * sizeof(uint16_t));
        o->agent_tile = (uint16_t*)malloc((size_t)agents * sizeof(uint16_t));
        o->player_tiles = (WobsPlayerTile*)malloc((size_t)agents * sizeof(WobsPlayerTile));
        if (!o->pgrid_cells || !o->pgrid_key || !o->pgrid_used || !o->agent_tile || !o->player_tiles)
            world_abort("obs pgrid allocation failed");
    }
    if (agents > 1) {
        uint32_t init_npc = agents * 32u;
        if (init_npc < 256u) init_npc = 256u;
        if (init_npc > 8192u) init_npc = 8192u;
        init_npc = (init_npc + 255u) & ~63u;
        wobs_npc_ensure(o, init_npc);
        wobs_npc_live_ensure(o, 64u);
    }
    o->oz_cap = 32, o->oz_tab_bits = 6;
    o->oz = (WobsObjZone*)malloc(o->oz_cap * sizeof(WobsObjZone));
    o->oz_tinfo = (uint16_t*)malloc(o->oz_cap * 64 * sizeof(uint16_t));
    o->oz_tab = (WobsOzSlot*)calloc((size_t)1 << o->oz_tab_bits, sizeof(WobsOzSlot));
    o->pub_i_cap = 256, o->priv_cap = 128, o->agent_priv_cap = 128;
    o->pub_rank = (uint16_t*)malloc(o->pub_i_cap * sizeof(uint16_t));
    o->pub_obj = (WobsObj*)malloc(o->pub_i_cap * sizeof(WobsObj));
    o->priv_pool = (WobsPrivRef*)malloc(o->priv_cap * sizeof(WobsPrivRef));
    o->agent_priv = (WobsObjRef*)malloc(o->agent_priv_cap * sizeof(WobsObjRef));
    o->ce_agents = (WobsCombatAgent*)calloc(agents, sizeof(WobsCombatAgent));
    o->ce_agent_dirty = (uint32_t*)malloc((size_t)agents * sizeof(uint32_t));
    o->ce_npc_cap = (uint32_t)lanes;
    o->ce_npc_cue = (uint8_t*)calloc(o->ce_npc_cap, 1);
    o->ce_npc_dirty_cap = 64u;
    o->ce_npc_dirty = (uint32_t*)malloc((size_t)o->ce_npc_dirty_cap * sizeof(uint32_t));
    if (!o->agents || !o->legal || !o->cand_slab || !o->cand_xy_slab ||
        !o->agent_x || !o->agent_y || !o->agent_p || !o->agent_rec ||
        !o->priv_begin || !o->priv_count || !o->priv_rev || !o->priv_sig || !o->priv_sig_next ||
        !o->oz || !o->oz_tinfo || !o->oz_tab || !o->pub_rank || !o->pub_obj || !o->priv_pool || !o->agent_priv ||
        !o->ce_agents || !o->ce_agent_dirty || !o->ce_npc_cue || !o->ce_npc_dirty)
        world_abort("obs allocation failed");
    o->obj_next_pub_tick = WORLD_NONE32;
    for (uint32_t a = 0; a < agents; a++) o->agents[a].fresh = 1;
}

static inline void wobs_world_free(WobsWorld* o) {
    for (uint32_t a = 0; a < o->agent_cap; a++) {
        free(o->agents[a].cand_big);
        free(o->agents[a].cand_xy_big);
    }
    free(o->agents);
    free(o->legal);
    free(o->cand_slab);
    free(o->cand_xy_slab);
    free(o->npc);
    free(o->npc_live);
    free(o->nbox);
    free(o->npc_personal);
    free(o->bbox);
    free(o->agent_x);
    free(o->agent_y);
    free(o->agent_p);
    free(o->agent_rec);
    free(o->pgrid_cells);
    free(o->pgrid_key);
    free(o->pgrid_used);
    free(o->agent_tile);
    free(o->player_tiles);
    free(o->oz);
    free(o->oz_tinfo);
    free(o->oz_tab);
    free(o->pub_rank);
    free(o->pub_obj);
    free(o->priv_pool);
    free(o->priv_spare);
    free(o->agent_priv);
    free(o->priv_begin);
    free(o->priv_count);
    free(o->priv_rev);
    free(o->priv_sig);
    free(o->priv_sig_next);
    free(o->ce_agents);
    free(o->ce_agent_dirty);
    free(o->ce_npc_cue);
    free(o->ce_npc_dirty);
}

/* Candidate rebuild and scan temps of the thread writing an agent's obs (agents of one world are written on any thread). */
typedef struct {
    WobsLoc ltmp[WOBS_LOC_CAND];
    WorldLoc gather[WOBS_GATHER];
} WobsScratch;

static inline WobsScratch* wobs_scratch(void) {
    static OSRS_THREAD_LOCAL WobsScratch* sc;
    if (!sc) sc = (WobsScratch*)malloc(sizeof(WobsScratch));
    return sc;
}

/** Every block and mask head of agent is rewritten at its next write (spawn, reset), its modal client state starts over. */
static inline void wobs_invalidate(WobsWorld* o, uint32_t agent) {
    WobsAgent* a = &o->agents[agent];
    a->fresh = 1;
    a->inv_seen.rev = a->worn_rev_seen = a->xp_rev_seen = 0;
    a->n_npc = a->n_player = a->n_loc = a->n_obj = 0;
    a->modal_seen = WORLD_MODAL_NONE, a->page = 0, a->letter = WOBS_NO_LETTER;
    a->sel = WOBS_SEL_NONE;
    a->modal_drawn = a->inv_mask_stale = a->loc_mask_stale = a->loc_obs_stale = a->toll_seen = a->combat_makex_seen = a->broader_seen = 0;
    a->inv_consume_bits = 0, a->consume_sig_seen = 0, a->consume_skill_hash = 0, a->consume_skill_dirty = 1;
    a->ge_mask_nz_seen = a->inv_full_seen = a->npc_threat = a->prayer_combat_ok = a->unequip_cd_active = 0;
    a->cues_drawn = a->hazards_drawn = a->proj_drawn = 0;
    a->npc_overflow = a->player_overflow = a->loc_overflow = a->obj_overflow = 0;
    a->nav_dyn_dirty = 1;
    a->unequip_cd_mask_seen = 0;
    a->gather_mask_stale = 1;
    a->gather_ok_mask = 0;
    a->inv_use_held_ok = a->inv_use_loc_ok = a->inv_loc_slots = a->inv_dyn_base = 0;
    a->inv_uloc_b0 = a->inv_uloc_b1 = 0;
    a->inv_dyn_base_kinds = 0;
    a->inv_use_dyn_ok = a->inv_use_dyn_mask_seen = a->inv_use_dyn_inv_rev = 0;
    a->inv_use_dyn_sig = a->terrain_ov_mask = 0;
    a->loc_reach_known = a->loc_reach_val = 0;
    a->has_fm_pair = a->tile_fire_ok_seen = a->fm_lvl_seen = 0;
    a->inv_fac_mask = 0;
    a->side_style_cd = a->side_retal_cd = a->side_run_cd = a->side_spec_cd = a->side_ac_cd = a->side_acd_cd = a->side_prayer_cd = 0;
    memset(a->unequip_cd, 0, sizeof(a->unequip_cd));
}

static inline uint8_t wobs_u8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }
static inline uint8_t wobs_log8(double v) { return wobs_u8((int)(log2(1.0 + v) * 8.0)); }
static inline uint8_t wobs_log8_u64(const WobsStatic* st, uint64_t v) { return v < 256 ? st->log8_lut[v] : wobs_log8((double)v); }
#define WOBS_OFF_SCALE 8
static inline uint8_t wobs_off(int d) { return (uint8_t)(128 + d * WOBS_OFF_SCALE); }
static inline int wobs_off_decode(uint8_t v) { return ((int)v - 128) / WOBS_OFF_SCALE; }
static inline uint8_t wobs_qty8(uint32_t count) { return wobs_log8((double)count - 1.0); }
static inline uint8_t wobs_qty8_fast(const WobsStatic* st, uint32_t count) {
    return count <= 1 ? 0 : count <= 256 ? st->log8_lut[count - 1] : wobs_qty8(count);
}

/** Zone key from tile coordinates alone, no region lookup: plane, zone x, zone y. */
static inline uint32_t wobs_zone_key(int zx, int zy, int plane) { return (uint32_t)plane << 22 | (uint32_t)zx << 11 | (uint32_t)zy; }

static inline uint32_t wobs_oz_home(const WobsWorld* o, uint32_t key) {
    return (key * 0x9E3779B1u) >> (32 - o->oz_tab_bits);
}

static inline int32_t wobs_oz_find_idx(const WobsWorld* o, uint32_t zkey) {
    uint32_t key = zkey + 1, mask = (1u << o->oz_tab_bits) - 1;
    for (uint32_t s = wobs_oz_home(o, key);; s = (s + 1) & mask) {
        uint32_t k = o->oz_tab[s].key;
        if (k == key) return (int32_t)o->oz_tab[s].idx;
        if (!k) return -1;
    }
}

static inline void wobs_oz_rehash(WobsWorld* o) {
    o->oz_tab_bits++;
    uint32_t cap = 1u << o->oz_tab_bits, mask = cap - 1;
    free(o->oz_tab);
    o->oz_tab = (WobsOzSlot*)calloc(cap, sizeof(WobsOzSlot));
    if (!o->oz_tab) world_abort("obs oz_tab allocation failed");
    for (uint32_t i = 0; i < o->oz_n; i++) {
        uint32_t key = o->oz[i].zkey + 1, s = wobs_oz_home(o, key);
        while (o->oz_tab[s].key) s = (s + 1) & mask;
        o->oz_tab[s] = (WobsOzSlot){key, i};
    }
}

static inline uint32_t wobs_oz_get(WobsWorld* o, uint32_t zkey, uint32_t world_zone) {
    uint32_t key = zkey + 1, mask = (1u << o->oz_tab_bits) - 1;
    for (uint32_t s = wobs_oz_home(o, key);; s = (s + 1) & mask) {
        if (o->oz_tab[s].key == key) return o->oz_tab[s].idx;
        if (!o->oz_tab[s].key) {
            if (o->oz_n + 1 >= (1u << o->oz_tab_bits) * 3 / 4) {
                wobs_oz_rehash(o);
                return wobs_oz_get(o, zkey, world_zone);
            }
            if (o->oz_n == o->oz_cap) {
                o->oz_cap *= 2;
                o->oz = (WobsObjZone*)realloc(o->oz, o->oz_cap * sizeof(WobsObjZone));
                o->oz_tinfo = (uint16_t*)realloc(o->oz_tinfo, o->oz_cap * 64 * sizeof(uint16_t));
                if (!o->oz || !o->oz_tinfo) world_abort("obs oz allocation failed");
            }
            uint32_t idx = o->oz_n++;
            o->oz[idx] = (WobsObjZone){.zkey = zkey, .world_zone = world_zone, .next_pub_tick = WORLD_NONE32};
            o->oz_tab[s] = (WobsOzSlot){key, idx};
            return idx;
        }
    }
}

static inline void wobs_oz_remove(WobsWorld* o, uint32_t idx) {
    uint32_t mask = (1u << o->oz_tab_bits) - 1, key = o->oz[idx].zkey + 1;
    uint32_t i = wobs_oz_home(o, key);
    while (o->oz_tab[i].key != key) i = (i + 1) & mask;
    for (uint32_t j = (i + 1) & mask; o->oz_tab[j].key; j = (j + 1) & mask) {
        uint32_t home = wobs_oz_home(o, o->oz_tab[j].key);
        if (((j - home) & mask) >= ((j - i) & mask)) o->oz_tab[i] = o->oz_tab[j], i = j;
    }
    o->oz_tab[i].key = 0;
    uint32_t last = --o->oz_n;
    if (idx != last) {
        o->oz[idx] = o->oz[last];
        memcpy(o->oz_tinfo + (size_t)idx * 64, o->oz_tinfo + (size_t)last * 64, 64 * sizeof(uint16_t));
        uint32_t lkey = o->oz[idx].zkey + 1, s = wobs_oz_home(o, lkey);
        while (o->oz_tab[s].key != lkey) s = (s + 1) & mask;
        o->oz_tab[s].idx = idx;
    }
}

static inline uint32_t wobs_pub_item_alloc(WobsWorld* o, uint32_t n) {
    if (o->pub_i_used + n > o->pub_i_cap) {
        uint32_t need = n;
        for (uint32_t i = 0; i < o->oz_n; i++) need += o->oz[i].item_n;
        uint32_t new_cap = o->pub_i_cap;
        while (need > new_cap) new_cap *= 2;
        uint16_t* nrank = (uint16_t*)malloc(new_cap * sizeof(uint16_t));
        WobsObj* nobj = (WobsObj*)malloc(new_cap * sizeof(WobsObj));
        if (!nrank || !nobj) world_abort("obs pub_pr allocation failed");
        uint32_t u = 0;
        for (uint32_t i = 0; i < o->oz_n; i++) {
            uint16_t in = o->oz[i].item_n;
            if (!in) continue;
            memcpy(nrank + u, o->pub_rank + o->oz[i].item_off, in * sizeof(uint16_t));
            memcpy(nobj + u, o->pub_obj + o->oz[i].item_off, in * sizeof(WobsObj));
            o->oz[i].item_off = u;
            u += in;
        }
        free(o->pub_rank);
        free(o->pub_obj);
        o->pub_rank = nrank, o->pub_obj = nobj, o->pub_i_cap = new_cap, o->pub_i_used = u;
    }
    uint32_t off = o->pub_i_used;
    o->pub_i_used += n;
    return off;
}

/* A zone streams straight into the pool tail. On exhaustion, keep its unfinished
   prefix last so the caller can continue without replaying the world list. */
static inline void wobs_priv_make_room(WobsWorld* o, uint32_t partial) {
    uint32_t live = 0;
    for (uint32_t i = 0; i < o->oz_n; i++) live += o->oz[i].priv_n;
    if (!live && partial < o->priv_cap) {
        if (partial) memmove(o->priv_pool, o->priv_pool + o->priv_used, partial * sizeof(WobsPrivRef));
        o->priv_used = 0;
        return;
    }
    uint32_t cap = o->priv_cap;
    if (live + partial == cap) cap *= 2;
    WobsPrivRef* pool = o->priv_spare;
    if (!pool || cap != o->priv_cap) {
        free(pool);
        pool = (WobsPrivRef*)malloc(cap * sizeof(WobsPrivRef));
        if (!pool) world_abort("obs priv_pool allocation failed");
    }
    uint32_t u = 0;
    for (uint32_t i = 0; i < o->oz_n; i++) {
        uint16_t pn = o->oz[i].priv_n;
        if (!pn) continue;
        memcpy(pool + u, o->priv_pool + o->oz[i].priv_off, pn * sizeof(WobsPrivRef));
        o->oz[i].priv_off = u;
        u += pn;
    }
    if (partial) memcpy(pool + u, o->priv_pool + o->priv_used, partial * sizeof(WobsPrivRef));
    o->priv_spare = cap == o->priv_cap ? o->priv_pool : NULL;
    if (cap != o->priv_cap) free(o->priv_pool);
    o->priv_pool = pool, o->priv_cap = cap, o->priv_used = u;
}

/* Queue each zone once in discovery order. Indices survive growth of o->oz during collection. */
static inline void wobs_oz_mark_dirty(WobsWorld* o, uint32_t idx, uint32_t* first, uint32_t* last) {
    WobsObjZone* oz = &o->oz[idx];
    if (oz->dirty) return;
    oz->dirty = 1;
    oz->dirty_next = WORLD_NONE32;
    if (*last == WORLD_NONE32) *first = idx;
    else o->oz[*last].dirty_next = idx;
    *last = idx;
}

static inline void wobs_obj_index(const World* w, WobsWorld* o) {
    int full = o->obj_uid != w->uid || w->obj_clock - o->obj_clock > WORLD_OBJ_LOG;
    if (!full && w->obj_clock == o->obj_clock && w->tick < o->obj_next_pub_tick) return;
    uint32_t first = WORLD_NONE32, last = WORLD_NONE32;
    int pub_changed = 0, priv_changed = 0;
    WorldAgentSet priv_touched = {{0}};
    if (full) {
        o->obj_uid = w->uid;
        o->oz_n = 0, o->pub_i_used = 0, o->priv_used = 0;
        memset(o->priv_count, 0, w->agent_count * sizeof(uint32_t));
        memset(o->oz_tab, 0, ((size_t)1 << o->oz_tab_bits) * sizeof(WobsOzSlot));
        pub_changed = priv_changed = 1;
        for (uint32_t a = 0; a < w->agent_count; a++) world_set_add(&priv_touched, a);
        uint32_t zcap = 1u << w->zone_bits;
        for (uint32_t zi = 0; zi < zcap; zi++) {
            const WorldZone* z = &w->zones[zi];
            if (!z->key || z->obj_head == WORLD_NONE16) continue;
            uint32_t t = w->objs[z->obj_head].tile;
            uint32_t zkey = wobs_zone_key((int)osrs_world_tile_x(t) >> 3, (int)osrs_world_tile_y(t) >> 3, (int)osrs_world_tile_plane(t));
            uint32_t idx = wobs_oz_get(o, zkey, z->key - 1);
            wobs_oz_mark_dirty(o, idx, &first, &last);
        }
    } else {
        uint32_t n = w->obj_clock - o->obj_clock;
        for (uint32_t c = o->obj_clock + 1; n; c++, n--) {
            uint32_t t = w->obj_log[c & (WORLD_OBJ_LOG - 1)];
            uint32_t zkey = wobs_zone_key((int)osrs_world_tile_x(t) >> 3, (int)osrs_world_tile_y(t) >> 3, (int)osrs_world_tile_plane(t));
            uint32_t idx = wobs_oz_get(o, zkey, world_tile_zone(w->s, t));
            wobs_oz_mark_dirty(o, idx, &first, &last);
        }
        if (w->tick >= o->obj_next_pub_tick) {
            for (uint32_t idx = 0; idx < o->oz_n; idx++)
                if (o->oz[idx].next_pub_tick <= w->tick) wobs_oz_mark_dirty(o, idx, &first, &last);
        }
    }
    o->obj_clock = w->obj_clock;
    for (uint32_t idx = first; idx != WORLD_NONE32; idx = o->oz[idx].dirty_next) {
        WobsObjZone* oz = &o->oz[idx];
        if (oz->occ) oz->occ = 0, oz->item_n = 0;
        if (oz->priv_n) {
            priv_changed = 1;
            const WobsPrivRef* pr = o->priv_pool + oz->priv_off;
            for (uint16_t k = 0; k < oz->priv_n; k++) {
                world_set_add(&priv_touched, pr[k].owner);
                o->priv_count[pr[k].owner]--;
            }
            oz->priv_n = 0;
        }
    }
    const WobsStatic* st = o->st;
    for (uint32_t oz_idx = first; oz_idx != WORLD_NONE32; oz_idx = o->oz[oz_idx].dirty_next) {
        WobsObjZone* oz = &o->oz[oz_idx];
        oz->dirty = 0;
        const WorldZone* z = world_zone_find(w, oz->world_zone);
        uint32_t tile_items[64][WOBS_OBJS];
        uint8_t tc[64] = {0};
        WobsPrivRef* dst = o->priv_pool + o->priv_used;
        uint32_t room = o->priv_cap - o->priv_used;
        uint64_t occ = 0, pub_sig = 0;
        uint32_t np = 0, npr = 0, next_pub = WORLD_NONE32;
        uint16_t rank = 0;
        for (uint16_t i = z ? z->obj_head : WORLD_NONE16; i != WORLD_NONE16; i = w->objs[i].next, rank++) {
            const WorldObj* g = &w->objs[i];
            if (w->tick >= g->public_tick) {
                uint8_t ti = (uint8_t)((osrs_world_tile_x(g->tile) & 7) << 3 | (osrs_world_tile_y(g->tile) & 7));
                if (tc[ti] < WOBS_OBJS) {
                    occ |= 1ull << ti;
                    tile_items[ti][tc[ti]++] = (uint32_t)rank << 16 | i;
                    pub_sig = ((pub_sig ? pub_sig : OSRS_WORLD_FNV_SEED) ^
                               ((uint64_t)g->tile << 32 | (uint64_t)g->obj << 16 | i) ^ ((uint64_t)g->gen << 48)) *
                              1099511628211ull;
                    np++;
                }
            } else {
                if (g->public_tick < next_pub) next_pub = g->public_tick;
                if (g->owner < w->agent_count) {
                    if (npr == room) {
                        wobs_priv_make_room(o, npr);
                        dst = o->priv_pool + o->priv_used;
                        room = o->priv_cap - o->priv_used;
                    }
                    world_set_add(&priv_touched, g->owner);
                    o->priv_count[g->owner]++;
                    dst[npr++] = (WobsPrivRef){i, rank, (uint16_t)g->owner};
                }
            }
        }
        oz->next_pub_tick = next_pub;
        if (pub_sig != oz->pub_sig) oz->pub_sig = pub_sig, pub_changed = 1, o->pub_zlog[++o->pub_rev & 63] = oz->zkey;
        if (occ) {
            uint16_t* tinfo = o->oz_tinfo + (size_t)oz_idx * 64;
            uint32_t off = wobs_pub_item_alloc(o, np);
            uint16_t* dst_rank = o->pub_rank + off;
            WobsObj* dst_obj = o->pub_obj + off;
            uint32_t rel = 0;
            oz->extra[0] = oz->extra[1] = oz->extra[2] = 0;
            for (uint64_t m = occ; m; m &= m - 1) {
                int ti = __builtin_ctzll(m);
                uint8_t cnt = tc[ti];
                for (int b = 0; b < 3; b++) oz->extra[b] |= (uint64_t)(((cnt - 1) >> b) & 1) << ti;
                tinfo[ti] = (uint16_t)(rel << 4 | cnt);
                for (uint8_t q = 0; q < cnt; q++) {
                    uint32_t pr = tile_items[ti][q];
                    uint16_t i = (uint16_t)pr;
                    const WorldObj* g = &w->objs[i];
                    uint16_t obj = g->obj;
                    uint8_t stackable = (uint8_t)osrs_obj_has(obj, OSRS_OBJ_STACKABLE);
                    dst_rank[rel] = (uint16_t)(pr >> 16);
                    dst_obj[rel] = (WobsObj){g->tile, obj, i, st->obj_ops[obj], (uint8_t)(stackable ? 0 : wobs_qty8_fast(st, g->count)), stackable, 0};
                    rel++;
                }
            }
            oz->item_off = off, oz->occ = occ, oz->item_n = (uint16_t)np;
        }
        if (npr) {
            priv_changed = 1;
            oz->priv_off = o->priv_used;
            oz->priv_n = (uint16_t)npr;
            o->priv_used += npr;
        }
    }
    uint32_t next_pub = WORLD_NONE32;
    for (uint32_t i = 0; i < o->oz_n;) {
        if (!o->oz[i].occ && !o->oz[i].priv_n) {
            wobs_oz_remove(o, i);
            continue;
        }
        if (o->oz[i].next_pub_tick < next_pub) next_pub = o->oz[i].next_pub_tick;
        i++;
    }
    o->obj_next_pub_tick = next_pub;
    if (pub_changed) {
        if (full) o->pub_rev += 65;
        memset(o->oz_bloom, 0, sizeof(o->oz_bloom));
        uint32_t pub_n = 0;
        for (uint32_t i = 0; i < o->oz_n; i++)
            if (o->oz[i].occ) {
                pub_n++;
                uint32_t bh = (o->oz[i].zkey * 0x9E3779B1u) >> 22;
                o->oz_bloom[bh >> 6] |= 1ull << (bh & 63);
            }
        o->oz_pub_n = pub_n;
    }
    if (!priv_changed) return;
    /* After scattering, each cursor is the next owner's start. priv_begin[0] stays zero. */
    uint32_t* at = o->priv_begin + 1;
    uint32_t total_priv = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        at[a] = total_priv;
        total_priv += o->priv_count[a];
    }
    if (total_priv > o->agent_priv_cap) {
        while (total_priv > o->agent_priv_cap) o->agent_priv_cap *= 2;
        free(o->agent_priv);
        o->agent_priv = (WobsObjRef*)malloc(o->agent_priv_cap * sizeof(WobsObjRef));
        if (!o->agent_priv) world_abort("obs agent_priv allocation failed");
    }
    /* Read live generations in zone order while scattering. Keep the immutable
       slot data together for selection; stack quantities are read by the writer. */
    uint64_t* sig = o->priv_sig_next;
    memset(sig, 0, w->agent_count * sizeof(uint64_t));
    for (uint32_t i = 0; i < o->oz_n; i++) {
        const WobsPrivRef* pr = o->priv_pool + o->oz[i].priv_off;
        for (uint16_t k = 0; k < o->oz[i].priv_n; k++) {
            uint16_t ow = pr[k].owner, pool = pr[k].pool;
            const WorldObj* g = &w->objs[pool];
            sig[ow] ^= ((uint64_t)g->tile << 32 | (uint64_t)g->obj << 16 | pool) * 0x9E3779B97F4A7C15ull ^
                       ((uint64_t)g->gen * 0xBF58476D1CE4E5B9ull);
            uint8_t stackable = (uint8_t)osrs_obj_has(g->obj, OSRS_OBJ_STACKABLE);
            uint8_t qty8 = stackable ? 0 : wobs_qty8_fast(st, g->count);
            o->agent_priv[at[ow]++] = (WobsObjRef){g->tile, pool, pr[k].rank, g->obj, qty8, stackable};
        }
    }
    uint32_t nw = (w->agent_count + 63u) >> 6;
    for (uint32_t k = 0; k < nw; k++)
        for (uint64_t bits = priv_touched.w[k]; bits; bits &= bits - 1) {
            uint32_t ow = k * 64 + (uint32_t)__builtin_ctzll(bits);
            if (full || sig[ow] != o->priv_sig[ow]) o->priv_sig[ow] = sig[ow], o->priv_rev[ow]++;
        }
}

static inline uint8_t wobs_npc_hp8_fast(const World* w, const uint32_t* npc_ro, uint32_t i, uint16_t owner) {
    if (!owner) {
        uint32_t max_hp = npc_ro[i] >> WOBS_NPC_MAXHP_SHIFT;
        if (!max_hp) return 0;
        if (!world_npc_damaged(w, i)) return 255;
        const WorldNpcCombat* nc = &w->combat.npc[i];
        if (max_hp == WOBS_NPC_MAXHP_CAP) max_hp = OSRS_NPC_DEFS[nc->def].hp;
        return nc->hp >= max_hp ? 255 : (uint8_t)((uint32_t)nc->hp * 255u / max_hp);
    }
    const WorldNpcCombat* nc = &w->combat.npc[i];
    uint16_t d = nc->def;
    if (d == WORLD_NONE16) return 0;
    uint16_t max_hp = OSRS_NPC_DEFS[d].hp;
    if (!max_hp) return 0;
    return nc->hp >= max_hp ? 255 : (uint8_t)((uint32_t)nc->hp * 255u / max_hp);
}

static inline uint32_t wobs_pgrid_cell_key(uint32_t cx, uint32_t cy, uint32_t plane) {
    return ((plane << 24) | (cx << 12) | cy) + 1u;
}

static inline uint32_t wobs_pgrid_hash(uint32_t key) { return (key * 0x9E3779B1u) >> 20; }

static inline uint32_t wobs_pgrid_slot(const WobsWorld* o, uint32_t key) {
    uint32_t slot = wobs_pgrid_hash(key);
    while (o->pgrid_key[slot] && o->pgrid_key[slot] != key) slot = (slot + 1u) & WOBS_PGRID_MASK;
    return slot;
}

static inline void wobs_pgrid_nearest(WobsWorld* o, WobsPlayerCell home);

/* A seeded, stable display order independent of policy, turn priority and game RNG.
   Link only overflowing stacks: four neighbors each way give every occupant eight
   reciprocal targets, without ranking the whole stack for every observer. */
static inline void wobs_link_stacks(WobsWorld* o, uint32_t agents, uint64_t seed) {
    uint16_t order[WOBS_PGRID_HANDLES];
    for (uint32_t a = 0; a < agents; a++) {
        uint32_t j = world_rng_below(world_mix64(seed + a), a + 1);
        if (j != a) order[a] = order[j];
        order[j] = (uint16_t)a;
    }
    for (uint32_t k = 0; k < agents; k++) {
        uint16_t a = order[k], i = o->agent_tile[a];
        if (i == WORLD_NONE16) continue;
        const WobsPlayerTile* tile = &o->player_tiles[i];
        uint16_t head = tile->nearest[0];
        if (tile->count <= WOBS_PLAYERS + 1 || a == head) continue;
        uint16_t tail = o->agent_rec[head].prev;
        o->agent_rec[tail].next = o->agent_rec[head].prev = a;
        o->agent_rec[a].prev = tail;
        o->agent_rec[a].next = head;
    }
}

static inline void wobs_pgrid_index(WobsWorld* o, uint32_t agents, uint64_t seed) {
    for (uint32_t k = 0; k < o->pgrid_used_n; k++) o->pgrid_key[o->pgrid_used[k]] = 0;
    o->pgrid_used_n = 0;
    /* Temporarily link agents by cell, lowest handle first. Each link
       becomes its agent's final tile index as we consume the list. */
    for (uint32_t a = agents; a-- > 0;) {
        uint16_t p = (uint16_t)o->agent_p[a];
        if (p >= 4u) {
            o->agent_tile[a] = WORLD_NONE16;
            continue;
        }
        uint16_t x = (uint16_t)o->agent_x[a], y = (uint16_t)o->agent_y[a];
        uint32_t key = wobs_pgrid_cell_key(x / WOBS_PGRID_SIDE, y / WOBS_PGRID_SIDE, p);
        uint32_t slot = wobs_pgrid_slot(o, key);
        if (!o->pgrid_key[slot]) {
            o->pgrid_key[slot] = key;
            o->pgrid_used[o->pgrid_used_n++] = (uint16_t)slot;
            o->pgrid_cells[slot].begin = WORLD_NONE16;
        }
        o->agent_tile[a] = o->pgrid_cells[slot].begin;
        o->pgrid_cells[slot].begin = (uint16_t)a;
    }
    uint16_t n_tiles = 0;
    int stacked = 0;
    uint16_t index[WOBS_PGRID_SIDE][WOBS_PGRID_SIDE];
    for (uint32_t k = 0; k < o->pgrid_used_n; k++) {
        WobsPlayerCell* cell = &o->pgrid_cells[o->pgrid_used[k]];
        uint16_t a = cell->begin;
        cell->begin = n_tiles;
        memset(index, 0xff, sizeof(index));
        while (a != WORLD_NONE16) {
            uint16_t x = (uint16_t)o->agent_x[a], y = (uint16_t)o->agent_y[a];
            uint16_t* pos = &index[y % WOBS_PGRID_SIDE][x % WOBS_PGRID_SIDE];
            uint16_t i = *pos;
            if (i == WORLD_NONE16) {
                i = *pos = n_tiles++;
                o->player_tiles[i] = (WobsPlayerTile){.x = x, .y = y, .plane = (uint16_t)o->agent_p[a]};
            }
            WobsPlayerTile* tile = &o->player_tiles[i];
            if (tile->count <= WOBS_PLAYERS) tile->nearest[tile->count] = a;
            else stacked = 1;
            tile->count++;
            uint16_t next = o->agent_tile[a];
            o->agent_tile[a] = i;
            a = next;
        }
        cell->end = n_tiles;
    }
    if (stacked) wobs_link_stacks(o, agents, seed);
    for (uint32_t k = 0; k < o->pgrid_used_n; k++) wobs_pgrid_nearest(o, o->pgrid_cells[o->pgrid_used[k]]);
}

static inline void wobs_index_npc_view(WobsWorld* o, uint32_t pos) {
    const WobsNpcRec* n = &o->npc[pos];
    uint32_t box = pos / WOBS_NPC_BLOCK, lane = pos % WOBS_NPC_BLOCK;
    if (!lane) o->npc_personal[box] = 0;
    if (n->owner || o->st->npc_multi[n->row]) o->npc_personal[box] |= (uint8_t)(1u << lane);
}

/** Once per world tick, after every agent moved, retired and respawned: every live active NPC into per-plane box lanes (when multi-agent),
    every agent's position, and the shared ground obj index. */
static inline void wobs_index(const World* w, WobsWorld* o) {
    if (o->npc) {
        const uint32_t* npc_ro = o->st->npc_row_ops;
        uint32_t n0 = 0, n_hi = 0, pcnt[4] = {0};
        int16_t bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
        const uint16_t* alist = w->active_npc_list;
        for (uint32_t idx = 0, an = w->active_npc_count; idx < an; idx++) {
            uint32_t i = alist[idx];
            if (idx + 1 < an) __builtin_prefetch(&w->npcs[alist[idx + 1]], 0, 0);
            const WorldNpc* m = &w->npcs[i];
            if (m->mode == WORLD_NPC_DEAD) continue;
            if (!m->plane) {
                if (n0 >= o->npc_cap) wobs_npc_ensure(o, n0 + 64u);
                uint32_t owner = world_npc_owner(w, i);
                uint16_t own = (uint16_t)(owner != WORLD_NO_AGENT ? owner + 1 : m->flags & WORLD_NPC_CHANGED ? WOBS_NPC_CHANGED : 0);
                uint32_t ro = !own ? npc_ro[i] : 0;
                uint16_t tgt = m->mode == WORLD_NPC_COMBAT && w->combat.npc[i].target != WORLD_NO_AGENT
                                   ? (uint16_t)w->combat.npc[i].target
                                   : (uint16_t)WORLD_NONE16;
                o->npc[n0] = (WobsNpcRec){m->x, m->y, (uint16_t)i,
                                          !own ? (uint16_t)ro : wobs_npc_row(world_npc_type(w, i)),
                                          own, tgt, 0, m->size, m->mode,
                                          (uint8_t)(m->mode == WORLD_NPC_DYING || own ? 0 : (ro >> 16 & 0x1Fu)), 0};
                int16_t x0 = (int16_t)m->x, x1 = (int16_t)(m->x + m->size - 1);
                int16_t y0 = (int16_t)m->y, y1 = (int16_t)(m->y + m->size - 1);
                wobs_index_npc_view(o, n0);
                uint32_t blk = n0 >> 3, lane = n0 & 7u;
                WobsBox8* nb = &o->nbox[blk];
                nb->x0[lane] = x0, nb->x1[lane] = x1, nb->y0[lane] = y0, nb->y1[lane] = y1;
                if (!lane) {
                    bx0 = x0, bx1 = x1, by0 = y0, by1 = y1;
                } else {
                    if (x0 < bx0) bx0 = x0;
                    if (x1 > bx1) bx1 = x1;
                    if (y0 < by0) by0 = y0;
                    if (y1 > by1) by1 = y1;
                }
                if (lane == 7u) {
                    WobsBox8* bb = &o->bbox[blk >> 3];
                    uint32_t bl = blk & 7u;
                    bb->x0[bl] = bx0, bb->x1[bl] = bx1, bb->y0[bl] = by0, bb->y1[bl] = by1;
                }
                n0++;
            } else {
                if (n_hi >= o->npc_live_cap) wobs_npc_live_ensure(o, n_hi + 64u);
                o->npc_live[n_hi++] = (uint16_t)i;
                pcnt[m->plane]++;
            }
        }
        if (n0 & 7u) {
            uint32_t blk = n0 >> 3;
            WobsBox8* bb = &o->bbox[blk >> 3];
            uint32_t bl = blk & 7u;
            bb->x0[bl] = bx0, bb->x1[bl] = bx1, bb->y0[bl] = by0, bb->y1[bl] = by1;
        }
        pcnt[0] = n0;
        o->n_npc = n0 + n_hi;
        uint32_t pbegin[4], pat[4], pend[4], off = 0;
        for (int p = 0; p < 4; p++) {
            pbegin[p] = pat[p] = off;
            pend[p] = off + pcnt[p];
            off = (pend[p] + 63u) & ~63u;
        }
        if (off > o->npc_cap) wobs_npc_ensure(o, off);
        for (uint32_t k = 0; k < n_hi; k++) {
            uint32_t i = o->npc_live[k];
            const WorldNpc* m = &w->npcs[i];
            uint32_t pos = pat[m->plane]++;
            uint32_t owner = world_npc_owner(w, i);
            uint16_t own = (uint16_t)(owner != WORLD_NO_AGENT ? owner + 1 : m->flags & WORLD_NPC_CHANGED ? WOBS_NPC_CHANGED : 0);
            uint32_t ro = !own ? npc_ro[i] : 0;
            uint16_t tgt = m->mode == WORLD_NPC_COMBAT && w->combat.npc[i].target != WORLD_NO_AGENT
                               ? (uint16_t)w->combat.npc[i].target
                               : (uint16_t)WORLD_NONE16;
            o->npc[pos] = (WobsNpcRec){m->x, m->y, (uint16_t)i,
                                       !own ? (uint16_t)ro : wobs_npc_row(world_npc_type(w, i)),
                                       own, tgt, m->plane, m->size, m->mode,
                                       (uint8_t)(m->mode == WORLD_NPC_DYING || own ? 0 : (ro >> 16 & 0x1Fu)), 0};
            wobs_index_npc_view(o, pos);
            WobsBox8* nb = &o->nbox[pos >> 3];
            uint32_t lane = pos & 7u;
            nb->x0[lane] = (int16_t)m->x, nb->x1[lane] = (int16_t)(m->x + m->size - 1);
            nb->y0[lane] = (int16_t)m->y, nb->y1[lane] = (int16_t)(m->y + m->size - 1);
        }
        for (int p = 0; p < 4; p++) {
            uint32_t b0 = pbegin[p] / WOBS_NPC_BLOCK, b1 = (pend[p] + WOBS_NPC_BLOCK - 1) / WOBS_NPC_BLOCK;
            o->npc_b_begin[p] = b0, o->npc_b_end[p] = b1;
            for (uint32_t pos = pend[p]; pos < b1 * WOBS_NPC_BLOCK; pos++) {
                WobsBox8* nb = &o->nbox[pos >> 3];
                uint32_t lane = pos & 7u;
                nb->x0[lane] = nb->x1[lane] = nb->y0[lane] = nb->y1[lane] = WOBS_FAR_AWAY;
            }
            if (p) {
                for (uint32_t b = b0; b < b1; b++) {
                    const WobsBox8* nb = &o->nbox[b];
                    uint32_t end = (b + 1) * WOBS_NPC_BLOCK <= pend[p] ? WOBS_NPC_BLOCK : pend[p] - b * WOBS_NPC_BLOCK;
                    int16_t x0 = nb->x0[0], x1 = nb->x1[0], y0 = nb->y0[0], y1 = nb->y1[0];
                    for (uint32_t k = 1; k < end; k++) {
                        if (nb->x0[k] < x0) x0 = nb->x0[k];
                        if (nb->x1[k] > x1) x1 = nb->x1[k];
                        if (nb->y0[k] < y0) y0 = nb->y0[k];
                        if (nb->y1[k] > y1) y1 = nb->y1[k];
                    }
                    WobsBox8* bb = &o->bbox[b >> 3];
                    uint32_t bl = b & 7u;
                    bb->x0[bl] = x0, bb->x1[bl] = x1, bb->y0[bl] = y0, bb->y1[bl] = y1;
                }
            }
            for (uint32_t b = b1; b < ((b1 + 7u) & ~7u); b++) {
                WobsBox8* bb = &o->bbox[b >> 3];
                uint32_t bl = b & 7u;
                bb->x0[bl] = bb->x1[bl] = bb->y0[bl] = bb->y1[bl] = WOBS_FAR_AWAY;
            }
        }
    }
    uint8_t all0 = 1;
    for (uint32_t agent = 0; agent < w->agent_count; agent++) {
        const WorldAgent* a = &w->agents[agent];
        o->agent_x[agent] = (int16_t)a->p.x, o->agent_y[agent] = (int16_t)a->p.y;
        o->agent_p[agent] = (int16_t)(a->placed ? a->plane : 0xFF);
        all0 &= a->placed && !a->plane;
        int hp_base = a->p.base[OSRS_SKILL_HITPOINTS];
        uint16_t wep = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
        uint8_t wep_cue = wep < OSRS_OBJ_COUNT ? o->st->obj_weapon_cue[wep] : 0u;
        uint32_t pr = a->c.prayers_on;
        uint8_t ov_cue = (pr & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE)) ? 51u
                       : (pr & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES)) ? 102u
                       : (pr & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC)) ? 153u
                       : (pr & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE)) ? 204u
                       : (pr & (OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION) | OSRS_PRAYER_BIT(OSRS_PRAYER_RETRIBUTION))) ? 255u
                       : 0u;
        uint8_t top = 0u;
        uint16_t tgt = (uint16_t)WORLD_NONE16;
        if (a->ix.kind == WORLD_TARGET_PLAYER) {
            tgt = (uint16_t)a->ix.handle;
            if (a->ix.op == WORLD_PLAYER_ATTACK_OP || a->ix.op == WORLD_OP_SPELL) top = 1u;
            else if (a->ix.op == WORLD_PLAYER_FOLLOW_OP) top = 2u;
            else if (a->ix.op == WE_PLAYER_TRADE_OP) top = 3u;
        }
        o->agent_rec[agent] = (WobsAgentRec){
            osrs_world_area(w->s, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), tgt,
            wobs_u8(world_combat_level(&a->p)),
            wobs_u8(hp_base ? a->p.current[OSRS_SKILL_HITPOINTS] * 255 / hp_base : 0),
            wep_cue, ov_cue, top, (uint8_t)we_trade_available(w->econ, w, agent), (uint16_t)agent, (uint16_t)agent};
    }
    o->all_plane0 = all0;
    for (uint32_t agent = w->agent_count; agent < WOBS_LANES; agent++) o->agent_x[agent] = o->agent_y[agent] = WOBS_FAR_AWAY, o->agent_p[agent] = -1;
    if (o->pgrid_key) wobs_pgrid_index(o, w->agent_count, w->seed);
    if (o->ce_agent_dirty_n) {
        for (uint32_t k = 0, n = o->ce_agent_dirty_n; k < n; k++) {
            WobsCombatAgent* ca = &o->ce_agents[o->ce_agent_dirty[k]];
            ca->dmg_taken = 0, ca->dmg_dealt = 0, ca->taken_kind = 0, ca->dealt_kind = 0, ca->touched = 0;
        }
        o->ce_agent_dirty_n = 0;
    }
    if (o->ce_npc_dirty_n) {
        for (uint32_t k = 0, n = o->ce_npc_dirty_n; k < n; k++) o->ce_npc_cue[o->ce_npc_dirty[k]] = 0;
        o->ce_npc_dirty_n = 0;
    }
    o->ce_has_npc_cue = 0;
    if (w->combat_event_n > 0) {
        if (w->npc_count > o->ce_npc_cap) {
            uint32_t old_cap = o->ce_npc_cap;
            o->ce_npc_cue = (uint8_t*)realloc(o->ce_npc_cue, (size_t)w->npc_count);
            if (!o->ce_npc_cue) world_abort("obs ce_npc_cue allocation failed");
            memset(o->ce_npc_cue + old_cap, 0, (size_t)(w->npc_count - old_cap));
            o->ce_npc_cap = w->npc_count;
        }
        uint32_t ac = w->agent_count;
        uint32_t nc = o->ce_npc_cap;
        for (uint32_t e = 0, en = w->combat_event_n; e < en; e++) {
            const WorldCombatEvent* ev = &w->combat_events[e];
            if (ev->kind == WORLD_EVENT_ATTACK) {
                if (ev->cue != WORLD_CUE_NONE && (ev->src & WORLD_ENTITY_NPC)) {
                    uint32_t npc_idx = ev->src & ~WORLD_ENTITY_NPC;
                    uint8_t v = world_cue_u8(ev->cue);
                    if (v && npc_idx < nc && v > o->ce_npc_cue[npc_idx]) {
                        if (!o->ce_npc_cue[npc_idx]) {
                            if (o->ce_npc_dirty_n == o->ce_npc_dirty_cap) {
                                uint32_t ncap = o->ce_npc_dirty_cap ? o->ce_npc_dirty_cap * 2u : 64u;
                                o->ce_npc_dirty = (uint32_t*)realloc(o->ce_npc_dirty, (size_t)ncap * sizeof(uint32_t));
                                if (!o->ce_npc_dirty) world_abort("obs ce_npc_dirty allocation failed");
                                o->ce_npc_dirty_cap = ncap;
                            }
                            o->ce_npc_dirty[o->ce_npc_dirty_n++] = npc_idx;
                        }
                        o->ce_npc_cue[npc_idx] = v;
                        o->ce_has_npc_cue = 1;
                    }
                }
            } else if (ev->kind == WORLD_EVENT_HIT) {
                uint32_t dmg = ev->damage > 0 ? (uint32_t)ev->damage : 0u;
                uint8_t kind = dmg == 0u ? 85u : ev->is_max ? 255u : 170u;
                if (ev->dst < ac) {
                    WobsCombatAgent* ca = &o->ce_agents[ev->dst];
                    if (!ca->touched) ca->touched = 1, o->ce_agent_dirty[o->ce_agent_dirty_n++] = ev->dst;
                    ca->dmg_taken += dmg;
                    if (kind > ca->taken_kind) ca->taken_kind = kind;
                }
                if (ev->src < ac && ev->src != ev->dst) {
                    WobsCombatAgent* ca = &o->ce_agents[ev->src];
                    if (!ca->touched) ca->touched = 1, o->ce_agent_dirty[o->ce_agent_dirty_n++] = ev->src;
                    ca->dmg_dealt += dmg;
                    if (kind > ca->dealt_kind) ca->dealt_kind = kind;
                }
            }
        }
    }
    wobs_obj_index(w, o);
}

/* ---- top-k by (distance, tiebreak) ---- */

typedef int16_t WobsLanes16 __attribute__((vector_size(WOBS_LANES * sizeof(int16_t))));

static inline WobsLanes16 wobs_l16(int16_t v) {
    WobsLanes16 r;
    for (int i = 0; i < WOBS_LANES; i++) r[i] = v;
    return r;
}

static inline WobsLanes16 wobs_l16_at(const int16_t* p) {
    WobsLanes16 r;
    memcpy(&r, p, sizeof(r));
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_l16_max(WobsLanes16 a, WobsLanes16 b) {
#if defined(__aarch64__)
    int16x8_t x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    int16x8_t z = vmaxq_s16(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#elif defined(__SSE2__)
    __m128i x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    __m128i z = _mm_max_epi16(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#else
    WobsLanes16 gt = a > b;
    return (a & gt) | (b & ~gt);
#endif
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_l16_min(WobsLanes16 a, WobsLanes16 b) {
#if defined(__aarch64__)
    int16x8_t x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    int16x8_t z = vminq_s16(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#elif defined(__SSE2__)
    __m128i x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    __m128i z = _mm_min_epi16(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#else
    WobsLanes16 lt = a < b;
    return (a & lt) | (b & ~lt);
#endif
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_l16_abd(WobsLanes16 a, WobsLanes16 b) {
#if defined(__aarch64__)
    int16x8_t x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    int16x8_t z = vabdq_s16(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#elif defined(__SSSE3__)
    __m128i x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    __m128i z = _mm_abs_epi16(_mm_sub_epi16(x, y));
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#else
    return wobs_l16_max(a - b, b - a);
#endif
}

static inline __attribute__((always_inline)) int wobs_l16_any(WobsLanes16 in) {
#if defined(__aarch64__)
    uint32x4_t u;
    memcpy(&u, &in, 16);
    return vmaxvq_u32(u) != 0;
#elif defined(__SSE4_1__)
    __m128i v;
    memcpy(&v, &in, 16);
    return !_mm_testz_si128(v, v);
#else
    uint64_t w[2];
    memcpy(w, &in, 16);
    return (w[0] | w[1]) != 0;
#endif
}

#if defined(__aarch64__)
typedef uint64_t WobsMask8;

static inline WobsMask8 wobs_l16_mask(WobsLanes16 in) {
    uint16x8_t u;
    memcpy(&u, &in, 16);
    uint8x8_t n = vshrn_n_u16(u, 4);
    return vget_lane_u64(vreinterpret_u64_u8(n), 0) & 0x0101010101010101ull;
}
static inline uint32_t wobs_m8_lane(WobsMask8 m) { return (uint32_t)__builtin_ctzll(m) >> 3; }

static inline __attribute__((always_inline)) uint32_t wobs_l16_mask8(WobsLanes16 in) {
    static const uint16_t bits[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    uint16x8_t u;
    memcpy(&u, &in, 16);
    return (uint32_t)vaddvq_u16(vandq_u16(u, vld1q_u16(bits)));
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_pack16(const WobsStatic* st, WobsLanes16 v, uint32_t m) {
    uint8x16_t s;
    memcpy(&s, &v, 16);
    uint8x16_t z = vqtbl1q_u8(s, vld1q_u8(st->pack16[m]));
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}

static inline __attribute__((always_inline)) int wobs_l16_sum(WobsLanes16 v) {
    int16x8_t s;
    memcpy(&s, &v, 16);
    return (int)vaddvq_s16(s);
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev32_16(WobsLanes16 v) {
    int16x8_t s;
    memcpy(&s, &v, 16);
    s = vrev32q_s16(s);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_swap2_16(WobsLanes16 v) {
    int32x4_t s;
    memcpy(&s, &v, 16);
    s = vrev64q_s32(s);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_swap4_16(WobsLanes16 v) {
    int16x8_t s;
    memcpy(&s, &v, 16);
    s = vextq_s16(s, s, 4);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev64_16(WobsLanes16 v) {
    int16x8_t s;
    memcpy(&s, &v, 16);
    s = vrev64q_s16(s);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev8_16(WobsLanes16 v) {
    int16x8_t s;
    memcpy(&s, &v, 16);
    s = vrev64q_s16(s);
    s = vextq_s16(s, s, 4);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_64(WobsLanes16 a, WobsLanes16 b) {
    int64x2_t x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    int64x2_t z = vtrn1q_s64(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_32(WobsLanes16 a, WobsLanes16 b) {
    int32x4_t x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    int32x4_t z = vtrn1q_s32(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_16(WobsLanes16 a, WobsLanes16 b) {
    int16x8_t x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    int16x8_t z = vtrn1q_s16(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}
#elif defined(__SSE2__)
typedef uint32_t WobsMask8;

static inline WobsMask8 wobs_l16_mask(WobsLanes16 in) {
    __m128i v;
    memcpy(&v, &in, 16);
    return (uint32_t)_mm_movemask_epi8(_mm_packs_epi16(v, v)) & 0xFFu;
}
static inline uint32_t wobs_m8_lane(WobsMask8 m) { return (uint32_t)__builtin_ctz(m); }

static inline __attribute__((always_inline)) uint32_t wobs_l16_mask8(WobsLanes16 in) { return wobs_l16_mask(in); }

#if defined(__SSSE3__)
static inline __attribute__((always_inline)) WobsLanes16 wobs_pack16(const WobsStatic* st, WobsLanes16 v, uint32_t m) {
    __m128i s;
    memcpy(&s, &v, 16);
    __m128i z = _mm_shuffle_epi8(s, _mm_loadu_si128((const __m128i*)st->pack16[m]));
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}
#endif

static inline __attribute__((always_inline)) int wobs_l16_sum(WobsLanes16 v) {
    uint64_t w[2];
    memcpy(w, &v, 16);
    uint64_t s = w[0] + w[1];
    s += s >> 32;
    return (int)(int16_t)(s + (s >> 16));
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev32_16(WobsLanes16 v) {
    __m128i s;
    memcpy(&s, &v, 16);
    s = _mm_shufflehi_epi16(_mm_shufflelo_epi16(s, 0xB1), 0xB1);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_swap2_16(WobsLanes16 v) {
    __m128i s;
    memcpy(&s, &v, 16);
    s = _mm_shuffle_epi32(s, 0xB1);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_swap4_16(WobsLanes16 v) {
    __m128i s;
    memcpy(&s, &v, 16);
    s = _mm_shuffle_epi32(s, 0x4E);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev64_16(WobsLanes16 v) {
    __m128i s;
    memcpy(&s, &v, 16);
    s = _mm_shufflehi_epi16(_mm_shufflelo_epi16(s, 0x1B), 0x1B);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev8_16(WobsLanes16 v) {
    __m128i s;
    memcpy(&s, &v, 16);
    s = _mm_shuffle_epi32(_mm_shufflehi_epi16(_mm_shufflelo_epi16(s, 0x1B), 0x1B), 0x4E);
    WobsLanes16 r;
    memcpy(&r, &s, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_64(WobsLanes16 a, WobsLanes16 b) {
    __m128i x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    __m128i z = _mm_unpacklo_epi64(x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_32(WobsLanes16 a, WobsLanes16 b) {
    __m128i x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    __m128i z = _mm_shuffle_epi32(_mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(x), _mm_castsi128_ps(y), 0x88)), 0xD8);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_16(WobsLanes16 a, WobsLanes16 b) {
    __m128i x, y;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
#if defined(__SSE4_1__)
    __m128i z = _mm_blend_epi16(x, _mm_slli_epi32(y, 16), 0xAA);
#else
    __m128i z = _mm_or_si128(_mm_and_si128(x, _mm_set1_epi32(0x0000FFFF)), _mm_slli_epi32(y, 16));
#endif
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
}
#else
typedef uint32_t WobsMask8;

static inline WobsMask8 wobs_l16_mask(WobsLanes16 in) {
    uint64_t w[2];
    memcpy(w, &in, 16);
    if (!(w[0] | w[1])) return 0;
    uint64_t a = ((w[0] & 0x0001000100010001ull) * 0x0001000200040008ull) >> 48;
    uint64_t b = ((w[1] & 0x0001000100010001ull) * 0x0001000200040008ull) >> 44;
    return (uint32_t)(a | b);
}
static inline uint32_t wobs_m8_lane(WobsMask8 m) { return (uint32_t)__builtin_ctz(m); }

static inline __attribute__((always_inline)) int wobs_l16_sum(WobsLanes16 v) {
    uint64_t w[2];
    memcpy(w, &v, 16);
    uint64_t s = w[0] + w[1];
    s += s >> 32;
    return (int)(int16_t)(s + (s >> 16));
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev32_16(WobsLanes16 v) {
    return (WobsLanes16){v[1], v[0], v[3], v[2], v[5], v[4], v[7], v[6]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_swap2_16(WobsLanes16 v) {
    return (WobsLanes16){v[2], v[3], v[0], v[1], v[6], v[7], v[4], v[5]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_swap4_16(WobsLanes16 v) {
    return (WobsLanes16){v[4], v[5], v[6], v[7], v[0], v[1], v[2], v[3]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev64_16(WobsLanes16 v) {
    return (WobsLanes16){v[3], v[2], v[1], v[0], v[7], v[6], v[5], v[4]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_rev8_16(WobsLanes16 v) {
    return (WobsLanes16){v[7], v[6], v[5], v[4], v[3], v[2], v[1], v[0]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_64(WobsLanes16 a, WobsLanes16 b) {
    return (WobsLanes16){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_32(WobsLanes16 a, WobsLanes16 b) {
    return (WobsLanes16){a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]};
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_trn1_16(WobsLanes16 a, WobsLanes16 b) {
    return (WobsLanes16){a[0], b[0], a[2], b[2], a[4], b[4], a[6], b[6]};
}
#endif

static inline __attribute__((always_inline)) WobsLanes16 wobs_l16_sel(WobsLanes16 m, WobsLanes16 a, WobsLanes16 b) {
#if defined(__aarch64__)
    int16x8_t x, y;
    uint16x8_t mk;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    memcpy(&mk, &m, 16);
    int16x8_t z = vbslq_s16(mk, x, y);
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#elif defined(__SSE2__)
    __m128i x, y, mk;
    memcpy(&x, &a, 16);
    memcpy(&y, &b, 16);
    memcpy(&mk, &m, 16);
    __m128i z = _mm_or_si128(_mm_and_si128(mk, x), _mm_andnot_si128(mk, y));
    WobsLanes16 r;
    memcpy(&r, &z, 16);
    return r;
#else
    return (a & m) | (b & ~m);
#endif
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_bitonic_merge8_asc(WobsLanes16 v) {
    WobsLanes16 p = wobs_swap4_16(v);
    v = wobs_trn1_64(wobs_l16_min(v, p), wobs_l16_max(v, p));
    p = wobs_swap2_16(v);
    v = wobs_trn1_32(wobs_l16_min(v, p), wobs_l16_max(v, p));
    p = wobs_rev32_16(v);
    return wobs_trn1_16(wobs_l16_min(v, p), wobs_l16_max(v, p));
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_bitonic_merge8_desc(WobsLanes16 v) {
    WobsLanes16 p = wobs_swap4_16(v);
    v = wobs_trn1_64(wobs_l16_max(v, p), wobs_l16_min(v, p));
    p = wobs_swap2_16(v);
    v = wobs_trn1_32(wobs_l16_max(v, p), wobs_l16_min(v, p));
    p = wobs_rev32_16(v);
    return wobs_trn1_16(wobs_l16_max(v, p), wobs_l16_min(v, p));
}

static inline __attribute__((always_inline)) WobsLanes16 wobs_sort8_desc(WobsLanes16 v) {
    WobsLanes16 p = wobs_rev32_16(v);
    v = wobs_trn1_16(wobs_l16_min(v, p), wobs_l16_max(v, p));
    p = wobs_rev64_16(v);
    v = wobs_trn1_32(wobs_l16_min(v, p), wobs_l16_max(v, p));
    p = wobs_rev32_16(v);
    v = wobs_trn1_16(wobs_l16_min(v, p), wobs_l16_max(v, p));
    p = wobs_rev8_16(v);
    v = wobs_trn1_64(wobs_l16_max(v, p), wobs_l16_min(v, p));
    p = wobs_swap2_16(v);
    v = wobs_trn1_32(wobs_l16_max(v, p), wobs_l16_min(v, p));
    p = wobs_rev32_16(v);
    return wobs_trn1_16(wobs_l16_max(v, p), wobs_l16_min(v, p));
}

static inline __attribute__((always_inline)) void wobs_top16_merge(WobsLanes16* top0, WobsLanes16* top1, WobsLanes16 cand) {
    WobsLanes16 lo1 = wobs_bitonic_merge8_desc(wobs_l16_min(*top1, wobs_sort8_desc(cand)));
    WobsLanes16 t0 = *top0;
    *top0 = wobs_bitonic_merge8_asc(wobs_l16_min(t0, lo1));
    *top1 = wobs_bitonic_merge8_asc(wobs_l16_max(t0, lo1));
}

static inline __attribute__((always_inline)) void wobs_top24_merge(WobsLanes16* top0, WobsLanes16* top1, WobsLanes16* top2, WobsLanes16 cand) {
    WobsLanes16 lo2 = wobs_bitonic_merge8_desc(wobs_l16_min(*top2, wobs_sort8_desc(cand)));
    WobsLanes16 t1 = *top1;
    *top2 = wobs_bitonic_merge8_asc(wobs_l16_max(t1, lo2));
    WobsLanes16 lo1 = wobs_bitonic_merge8_desc(wobs_l16_min(t1, lo2));
    WobsLanes16 t0 = *top0;
    *top0 = wobs_bitonic_merge8_asc(wobs_l16_min(t0, lo1));
    *top1 = wobs_bitonic_merge8_asc(wobs_l16_max(t0, lo1));
}

/* ---- slot refresh ---- */

/* Reject invisible NPCs before distance ranking, including the overflow count.
   A crowd's private copies at one tile must not displace the player's own NPC. */
static inline int wobs_npc_visible(const WobsStatic* st, const WorldAgent* a, uint16_t row) {
    const OsrsQuestMulti* m = st->npc_multi[row];
    return !m || OSRS_QUEST_MULTI_TYPES[world_quest_view_slot(a, m)] != OSRS_QUEST_NONE;
}

static inline WobsLanes16 wobs_npc_distances(const World* w, const WobsWorld* o, const WorldAgent* a, uint32_t box,
                                            WobsLanes16 vx, WobsLanes16 vy) {
    const WobsBox8* nb = &o->nbox[box];
    WobsLanes16 dx = wobs_l16_max(wobs_l16_at(nb->x0) - vx, vx - wobs_l16_at(nb->x1));
    WobsLanes16 dy = wobs_l16_max(wobs_l16_at(nb->y0) - vy, vy - wobs_l16_at(nb->y1));
    WobsLanes16 d = wobs_l16_max(wobs_l16_max(dx, dy), wobs_l16(0));
    for (uint32_t bits = o->npc_personal[box]; bits; bits &= bits - 1) {
        uint32_t k = __builtin_ctz(bits);
        if (d[k] > WOBS_VIEW) continue;
        const WobsNpcRec* n = &o->npc[box * WOBS_NPC_BLOCK + k];
        if (!wobs_npc_visible(o->st, a, n->row) || (n->owner && !world_npc_clickable_by(w, n->idx, (uint32_t)(a - w->agents))))
            d[k] = WOBS_VIEW + 1;
    }
    return d;
}

static inline void wobs_slots_npcs(const World* w, const WobsWorld* o, WobsAgent* oa, const WorldAgent* a) {
    if (!o->npc) {
        if (!a->placed) {
            oa->n_npc = 0;
            oa->npc_overflow = 0;
            return;
        }
        int ax = a->p.x, ay = a->p.y, plane = a->plane;
        uint32_t top[WOBS_NPCS];
        int got = 0, max_d = WOBS_VIEW;
        const uint16_t* alist = w->active_npc_list;
        for (uint32_t idx = 0, an = w->active_npc_count; idx < an; idx++) {
            uint32_t i = alist[idx];
            if (idx + 1 < an) __builtin_prefetch(&w->npcs[alist[idx + 1]], 0, 0);
            const WorldNpc* m = &w->npcs[i];
            if (m->mode == WORLD_NPC_DEAD || m->plane != plane) continue;
            int x0 = m->x, x1 = x0 + m->size - 1;
            int dx = ax < x0 ? x0 - ax : ax > x1 ? ax - x1 : 0;
            if (dx > max_d) continue;
            int y0 = m->y, y1 = y0 + m->size - 1;
            int dy = ay < y0 ? y0 - ay : ay > y1 ? ay - y1 : 0;
            int d = dx > dy ? dx : dy;
            if (d > max_d || !wobs_npc_visible(o->st, a, wobs_npc_row(world_npc_type(w, i)))) continue;
            uint32_t key = (uint32_t)d << 16 | i;
            if (got == WOBS_NPCS) {
                if (key >= top[WOBS_NPCS - 1]) continue;
                int pos = WOBS_NPCS - 1;
                while (pos > 0 && top[pos - 1] > key) top[pos] = top[pos - 1], pos--;
                top[pos] = key;
                max_d = (int)(top[WOBS_NPCS - 1] >> 16);
            } else {
                int pos = got++;
                while (pos > 0 && top[pos - 1] > key) top[pos] = top[pos - 1], pos--;
                top[pos] = key;
                if (got == WOBS_NPCS) max_d = (int)(top[WOBS_NPCS - 1] >> 16);
            }
        }
        const uint32_t* npc_ro = o->st->npc_row_ops;
        for (int k = 0; k < got; k++) {
            uint32_t i = top[k] & 0xFFFFu;
            const WorldNpc* m = &w->npcs[i];
            uint32_t owner = world_npc_owner(w, i);
            uint16_t own = (uint16_t)(owner != WORLD_NO_AGENT ? owner + 1 : m->flags & WORLD_NPC_CHANGED ? WOBS_NPC_CHANGED : 0);
            uint32_t ro = !own ? npc_ro[i] : 0;
            uint16_t tgt = m->mode == WORLD_NPC_COMBAT && w->combat.npc[i].target != WORLD_NO_AGENT
                               ? (uint16_t)w->combat.npc[i].target
                               : (uint16_t)WORLD_NONE16;
            oa->npc[k] = (WobsNpcRec){m->x, m->y, (uint16_t)i,
                                      !own ? (uint16_t)ro : wobs_npc_row(world_npc_type(w, i)),
                                      own, tgt, (uint8_t)plane, m->size, m->mode,
                                      (uint8_t)(m->mode == WORLD_NPC_DYING || own ? 0 : (ro >> 16 & 0x1Fu)), 0};
        }
        oa->n_npc = (uint8_t)got;
        if (got == WOBS_NPCS) {
            uint32_t total = 0;
            for (uint32_t idx = 0, an = w->active_npc_count; idx < an; idx++) {
                const WorldNpc* m = &w->npcs[alist[idx]];
                if (m->mode == WORLD_NPC_DEAD || m->plane != plane) continue;
                int x0 = m->x, x1 = x0 + m->size - 1;
                int dx = ax < x0 ? x0 - ax : ax > x1 ? ax - x1 : 0;
                if (dx > WOBS_VIEW) continue;
                int y0 = m->y, y1 = y0 + m->size - 1;
                int dy = ay < y0 ? y0 - ay : ay > y1 ? ay - y1 : 0;
                if (dy <= WOBS_VIEW && wobs_npc_visible(o->st, a, wobs_npc_row(world_npc_type(w, alist[idx])))) total++;
            }
            oa->npc_overflow = total > WOBS_NPCS ? (uint16_t)(total - WOBS_NPCS) : 0u;
        } else {
            oa->npc_overflow = 0u;
        }
        return;
    }
    int plane = a->plane;
    uint32_t b0 = o->npc_b_begin[plane], b1 = o->npc_b_end[plane];
    if (b0 == b1) {
        oa->n_npc = 0;
        oa->npc_overflow = 0;
        return;
    }
    uint32_t base_pos = b0 * WOBS_NPC_BLOCK;
    if (__builtin_expect((b1 - b0) * WOBS_NPC_BLOCK > 2048, 0)) {
        WobsLanes16 vx = wobs_l16((int16_t)a->p.x), vy = wobs_l16((int16_t)a->p.y), zero = wobs_l16(0);
        WobsLanes16 vlim = wobs_l16(WOBS_VIEW);
        const WobsBox8* bbox = o->bbox;
        uint32_t top[WOBS_NPCS];
        int got = 0;
        for (uint32_t b = b0; b < b1; b += WOBS_LANES) {
            const WobsBox8* bb = &bbox[b >> 3];
            WobsLanes16 bdx = wobs_l16_max(wobs_l16_max(wobs_l16_at(bb->x0) - vx, vx - wobs_l16_at(bb->x1)), zero);
            WobsLanes16 bdy = wobs_l16_max(wobs_l16_max(wobs_l16_at(bb->y0) - vy, vy - wobs_l16_at(bb->y1)), zero);
            WobsMask8 bm = wobs_l16_mask(wobs_l16_max(bdx, bdy) <= vlim);
            for (; bm; bm &= bm - 1) {
                uint32_t bj = wobs_m8_lane(bm);
                WobsLanes16 d = wobs_npc_distances(w, o, a, b + bj, vx, vy);
                WobsMask8 nm = wobs_l16_mask(d <= vlim);
                if (!nm) continue;
                int16_t dv[8];
                memcpy(dv, &d, 16);
                uint32_t rel0 = ((b + bj) - b0) * WOBS_NPC_BLOCK;
                for (; nm; nm &= nm - 1) {
                    uint32_t lane = wobs_m8_lane(nm);
                    uint32_t key = ((uint32_t)(uint16_t)dv[lane] << 16) | (rel0 + lane);
                    if (got == WOBS_NPCS) {
                        if (key >= top[WOBS_NPCS - 1]) continue;
                        int pos = WOBS_NPCS - 1;
                        while (pos > 0 && top[pos - 1] > key) top[pos] = top[pos - 1], pos--;
                        top[pos] = key;
                        vlim = wobs_l16((int16_t)(top[WOBS_NPCS - 1] >> 16));
                    } else {
                        int pos = got++;
                        while (pos > 0 && top[pos - 1] > key) top[pos] = top[pos - 1], pos--;
                        top[pos] = key;
                        if (got == WOBS_NPCS) vlim = wobs_l16((int16_t)(top[WOBS_NPCS - 1] >> 16));
                    }
                }
            }
        }
        const WobsNpcRec* npcs = o->npc + base_pos;
        for (int k = 0; k < got; k++) oa->npc[k] = npcs[top[k] & 0xFFFFu];
        oa->n_npc = (uint8_t)got;
        if (got == WOBS_NPCS) {
            WobsLanes16 vview = wobs_l16(WOBS_VIEW), vcnt = zero;
            for (uint32_t b = b0; b < b1; b += WOBS_LANES) {
                const WobsBox8* bb = &bbox[b >> 3];
                WobsLanes16 bdx = wobs_l16_max(wobs_l16_max(wobs_l16_at(bb->x0) - vx, vx - wobs_l16_at(bb->x1)), zero);
                WobsLanes16 bdy = wobs_l16_max(wobs_l16_max(wobs_l16_at(bb->y0) - vy, vy - wobs_l16_at(bb->y1)), zero);
                WobsMask8 bm = wobs_l16_mask(wobs_l16_max(bdx, bdy) <= vview);
                for (; bm; bm &= bm - 1) {
                    vcnt -= (wobs_npc_distances(w, o, a, b + wobs_m8_lane(bm), vx, vy) <= vview);
                }
            }
            int total = wobs_l16_sum(vcnt);
            oa->npc_overflow = total > WOBS_NPCS ? (uint16_t)(total - WOBS_NPCS) : 0u;
        } else {
            oa->npc_overflow = 0u;
        }
        return;
    }
    WobsLanes16 vx = wobs_l16((int16_t)a->p.x), vy = wobs_l16((int16_t)a->p.y), zero = wobs_l16(0);
    WobsLanes16 v16 = wobs_l16(WOBS_VIEW + 1), vlim = wobs_l16(WOBS_VIEW), vcnt = zero, v2048 = wobs_l16(2048);
    WobsLanes16 vlane = {0, 1, 2, 3, 4, 5, 6, 7};
    WobsLanes16 top0 = zero, top1 = zero;
    const WobsBox8* bbox = o->bbox;
#if defined(__aarch64__) || defined(__SSSE3__)
    WobsLanes16 vcut = v16;
    const WobsStatic* st = o->st;
    int16_t buf[16];
    int nb = 0, flushes = 0;
#endif
    for (uint32_t b = b0; b < b1; b += WOBS_LANES) {
        const WobsBox8* bb = &bbox[b >> 3];
        WobsLanes16 bdx = wobs_l16_max(wobs_l16_max(wobs_l16_at(bb->x0) - vx, vx - wobs_l16_at(bb->x1)), zero);
        WobsLanes16 bdy = wobs_l16_max(wobs_l16_max(wobs_l16_at(bb->y0) - vy, vy - wobs_l16_at(bb->y1)), zero);
        WobsMask8 bm = wobs_l16_mask(wobs_l16_max(bdx, bdy) <= vlim);
        for (; bm; bm &= bm - 1) {
            uint32_t bj = wobs_m8_lane(bm);
            WobsLanes16 dm = wobs_npc_distances(w, o, a, b + bj, vx, vy);
            vcnt -= (dm <= vlim);
            WobsLanes16 d = wobs_l16_min(dm, v16);
#if defined(__aarch64__) || defined(__SSSE3__)
            uint32_t m = wobs_l16_mask8(d < vcut);
            if (!m) continue;
            WobsLanes16 rel = wobs_l16((int16_t)(((b + bj) - b0) * WOBS_NPC_BLOCK)) + vlane;
            WobsLanes16 pk = wobs_pack16(st, ((d - v16) * v2048) | rel, m);
            memcpy(buf + nb, &pk, 16);
            nb += st->pack_cnt[m];
            if (nb >= 8) {
                WobsLanes16 blk = wobs_l16_at(buf);
                if (!flushes) top0 = wobs_rev8_16(wobs_sort8_desc(blk));
                else if (flushes == 1) {
                    WobsLanes16 c1 = wobs_sort8_desc(blk), t0 = top0;
                    top0 = wobs_bitonic_merge8_asc(wobs_l16_min(t0, c1));
                    top1 = wobs_bitonic_merge8_asc(wobs_l16_max(t0, c1));
                } else {
                    wobs_top16_merge(&top0, &top1, blk);
                }
                flushes++;
                nb -= 8;
                memcpy(buf, buf + 8, 16);
                if (flushes >= 2) {
                    int cut = ((int)(uint16_t)top1[7] >> 11) - 16;
                    vcut = wobs_l16((int16_t)cut);
                }
            }
#else
            WobsLanes16 rel = wobs_l16((int16_t)(((b + bj) - b0) * WOBS_NPC_BLOCK)) + vlane;
            WobsLanes16 k = ((d - v16) * v2048) | (rel & (d < v16));
            wobs_top16_merge(&top0, &top1, k);
#endif
        }
    }
#if defined(__aarch64__) || defined(__SSSE3__)
    if (nb) {
        memcpy(buf + nb, &zero, 16);
        WobsLanes16 blk = wobs_l16_at(buf);
        if (!flushes) top0 = wobs_rev8_16(wobs_sort8_desc(blk));
        else if (flushes == 1) {
            WobsLanes16 c1 = wobs_sort8_desc(blk), t0 = top0;
            top0 = wobs_bitonic_merge8_asc(wobs_l16_min(t0, c1));
            top1 = wobs_bitonic_merge8_asc(wobs_l16_max(t0, c1));
        } else {
            wobs_top16_merge(&top0, &top1, blk);
        }
    }
#endif
    const WobsNpcRec* npcs = o->npc + base_pos;
    int16_t out[WOBS_NPCS];
    memcpy(out, &top0, 16);
    memcpy(out + 8, &top1, 16);
    int got = 0;
    for (; got < WOBS_NPCS && out[got] < 0; got++) oa->npc[got] = npcs[out[got] & 0x7FF];
    oa->n_npc = (uint8_t)got;
    int total = wobs_l16_sum(vcnt);
    oa->npc_overflow = total > WOBS_NPCS ? (uint16_t)(total - WOBS_NPCS) : 0u;
}

#ifdef OSRS_WORLD_NPC_TIE_SHUFFLE
/* Break distance ties only after the visibility cutoff. The same seat keeps its
   ordering across ticks, even when other NPCs enter or leave a tie. */
static inline void wobs_shuffle_npc_ties(const World* w, WobsAgent* oa, uint32_t agent) {
    if (oa->n_npc < 2) return;
    const WorldAgent* a = &w->agents[agent];
    uint64_t salt = world_rng(w->seed, 0, agent, 0x534C4F54u);
    uint64_t rank[WOBS_NPCS];
    int first = 0, prev = -1;
    for (int k = 0; k < oa->n_npc; k++) {
        WobsNpcRec n = oa->npc[k];
        WorldTarget target = {.handle = n.idx, .kind = WORLD_TARGET_NPC};
        int d = n.size == 1 ? wobs_cheb(n.x - a->p.x, n.y - a->p.y) : world_target_range(w, a, &target);
        if (d != prev) {
            first = k;
            prev = d;
            continue;
        }
        if (k == first + 1) rank[first] = world_mix64(salt ^ oa->npc[first].idx);
        uint64_t key = world_mix64(salt ^ n.idx);
        int j = k;
        while (j > first && key < rank[j - 1]) {
            oa->npc[j] = oa->npc[j - 1];
            rank[j] = rank[j - 1];
            j--;
        }
        oa->npc[j] = n;
        rank[j] = key;
    }
}
#endif

/* Distance zero is already in tile->nearest. Insert nonzero (distance, handle)
   keys in parallel: each new lane is the key bounded by the two old neighbors. */
typedef struct {
    WobsLanes16 top;
    int seen, need;
} WobsPlayerRank;

static inline void wobs_pgrid_add(WobsPlayerRank* r, const WobsPlayerTile* other, int d) {
    r->seen += other->count;
    int n = other->count < r->need ? other->count : r->need;
    for (int k = 0; k < n; k++) {
        WobsLanes16 key = wobs_l16((int16_t)((d - 1) * WOBS_PGRID_HANDLES + other->nearest[k]));
        WobsLanes16 t = r->top, prev = {0, t[0], t[1], t[2], t[3], t[4], t[5], t[6]};
        r->top = wobs_l16_min(t, wobs_l16_max(prev, key));
    }
}

/* Share the 3x3 cell lookup among all observers in the home cell. For dense
   neighborhoods project each occupied tile's view onto the home cell. Prefix
   sums give exact visible counts, so ranking can stop after the last tie. */
static inline void wobs_pgrid_nearest(WobsWorld* o, WobsPlayerCell home) {
    enum { S = WOBS_PGRID_SIDE, WIDTH = 3 * S };
    const WobsPlayerTile* origin = &o->player_tiles[home.begin];
    int cx = origin->x / S, cy = origin->y / S;
    WobsPlayerCell cells[9] = {home};
    int nc = 1, tiles = home.end - home.begin;
    for (int ix = cx - 1; ix <= cx + 1; ix++) {
        for (int iy = cy - 1; iy <= cy + 1; iy++) {
            if (ix < 0 || iy < 0 || (ix == cx && iy == cy)) continue;
            uint32_t slot = wobs_pgrid_slot(o, wobs_pgrid_cell_key((uint32_t)ix, (uint32_t)iy, origin->plane));
            if (!o->pgrid_key[slot]) continue;
            WobsPlayerCell cell = o->pgrid_cells[slot];
            cells[nc++] = cell;
            tiles += cell.end - cell.begin;
        }
    }

    /* Scan sparse neighborhoods directly when there are fewer tile pairs
       than entries in the count table. A set bit always owns a valid index. */
    int dense = (home.end - home.begin) * tiles >= S * S;
    uint16_t index[WIDTH][WIDTH];
    uint64_t row[WIDTH], col[WIDTH];
    int16_t visible[S][S];
    if (dense) {
        memset(row, 0, sizeof(row));
        memset(col, 0, sizeof(col));
        memset(visible, 0, sizeof(visible));
        for (int c = 0; c < nc; c++) {
            for (int i = cells[c].begin; i < cells[c].end; i++) {
                const WobsPlayerTile* tile = &o->player_tiles[i];
                int x = tile->x - (cx - 1) * S, y = tile->y - (cy - 1) * S;
                /* In home coordinates [0,S), a left neighbor covers [0,x),
                   a right neighbor [x-2S+1,S), and a home tile the whole axis. */
                int x0 = x >= 2 * S ? x - 2 * S + 1 : 0;
                int y0 = y >= 2 * S ? y - 2 * S + 1 : 0;
                if (!x || !y || x0 == S || y0 == S) continue;
                index[y][x] = (uint16_t)i;
                row[y] |= 1ull << x;
                col[x] |= 1ull << y;
                visible[y0][x0] += tile->count;
                if (x < S) visible[y0][x] -= tile->count;
                if (y < S) visible[y][x0] -= tile->count;
                if (x < S && y < S) visible[y][x] += tile->count;
            }
        }
        int16_t columns[S] = {0};
        for (int y = 0; y < S; y++) {
            for (int x = 0; x < S; x++) columns[x] += visible[y][x];
            int sum = 0;
            for (int x = 0; x < S; x++) visible[y][x] = (int16_t)(sum += columns[x]);
        }
    }

    for (int i = home.begin; i < home.end; i++) {
        WobsPlayerTile* tile = &o->player_tiles[i];
        WobsPlayerRank r = {wobs_l16(INT16_MAX), tile->count, WOBS_PLAYERS + 1 - tile->count};
        int total;
        if (!dense) {
            for (int c = 0; c < nc; c++) {
                for (int j = cells[c].begin; j < cells[c].end; j++) {
                    const WobsPlayerTile* other = &o->player_tiles[j];
                    int d = wobs_cheb(other->x - tile->x, other->y - tile->y);
                    if (d && d <= WOBS_VIEW) wobs_pgrid_add(&r, other, d);
                }
            }
            total = r.seen;
        } else {
            int x = S + tile->x % S, y = S + tile->y % S;
            total = visible[y - S][x - S];
            /* Each Chebyshev ring comprises two rows and two columns without
               their corners. Finish the whole ring to break ties by handle. */
            for (int d = 1; r.seen < total && r.seen <= WOBS_PLAYERS; d++) {
                uint64_t mask = (1ull << (2 * d + 1)) - 1;
                for (int b = y - d; b <= y + d; b += 2 * d) {
                    for (uint64_t m = row[b] & (mask << (x - d)); m; m &= m - 1)
                        wobs_pgrid_add(&r, &o->player_tiles[index[b][__builtin_ctzll(m)]], d);
                }
                for (int a = x - d; a <= x + d; a += 2 * d) {
                    for (uint64_t m = col[a] & ((mask >> 2) << (y - d + 1)); m; m &= m - 1)
                        wobs_pgrid_add(&r, &o->player_tiles[index[__builtin_ctzll(m)][a]], d);
                }
            }
        }
        tile->peers = (uint16_t)(total - 1);
        int end = total < WOBS_PLAYERS + 1 ? total : WOBS_PLAYERS + 1;
        r.top &= wobs_l16(WOBS_PGRID_HANDLES - 1);
        /* Other cells still need the distance-zero prefix in handle order. */
        for (int k = 0; k < end - tile->count; k++) tile->nearest[tile->count + k] = (uint16_t)r.top[k];
    }
}

static inline void wobs_slots_players(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent) {
    uint32_t n = w->agent_count;
    if (n <= 1) {
        oa->n_player = 0;
        oa->player_overflow = 0;
        return;
    }
    if (n > WOBS_LANES) {
        uint16_t i = o->agent_tile[agent];
        if (i == WORLD_NONE16) {
            oa->n_player = 0;
            oa->player_overflow = 0;
            return;
        }
        const WobsPlayerTile* tile = &o->player_tiles[i];
        int got = tile->peers < WOBS_PLAYERS ? tile->peers : WOBS_PLAYERS;
        if (tile->count > WOBS_PLAYERS + 1) {
            uint16_t left = (uint16_t)agent, right = (uint16_t)agent;
            for (int k = 0; k < WOBS_PLAYERS; k += 2) {
                oa->player[k] = left = o->agent_rec[left].prev;
                oa->player[k + 1] = right = o->agent_rec[right].next;
            }
        } else {
            for (int k = 0, j = 0; k < got; k++) {
                if (tile->nearest[j] == agent) j++;
                oa->player[k] = tile->nearest[j++];
            }
        }
        oa->n_player = (uint8_t)got;
        oa->player_overflow = (uint16_t)(tile->peers - got);
        return;
    }
    WobsLanes16 vx = wobs_l16(o->agent_x[agent]), vy = wobs_l16(o->agent_y[agent]);
    WobsLanes16 ids = {0, 1, 2, 3, 4, 5, 6, 7};
    WobsLanes16 d = wobs_l16_max(wobs_l16_abd(wobs_l16_at(o->agent_x), vx), wobs_l16_abd(wobs_l16_at(o->agent_y), vy));
    WobsLanes16 ok = (d <= wobs_l16(WOBS_VIEW)) & (ids != wobs_l16((int16_t)agent));
    if (!o->all_plane0) ok &= (wobs_l16_at(o->agent_p) == wobs_l16(o->agent_p[agent]));
    oa->player_overflow = 0;
    oa->n_player = (uint8_t)wobs_l16_sum(-ok);
    if (!oa->n_player) return;
    WobsLanes16 keys = wobs_l16_sel(ok, (d * wobs_l16(256)) | ids, wobs_l16(INT16_MAX));
    WobsLanes16 top = wobs_rev8_16(wobs_sort8_desc(keys));
    for (int k = 0; k < oa->n_player; k++) oa->player[k] = (uint16_t)(top[k] & 0xFF);
}

/* Keep ordinary targeting usable even if the whole crowd sends requests.
   Rotate one slot among in-view senders who otherwise have no reply button. */
static inline void wobs_trade_slot(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, const WorldAgentSet* requests) {
    int slot = WOBS_PLAYERS - 1;
    while (slot && world_set_has(requests, oa->player[slot])) slot--;
    uint16_t replies[WORLD_MEGA_MAX_AGENTS];
    uint32_t count = 0;
    for (uint32_t i = 0; i < (w->agent_count + 63u) / 64u; i++) {
        for (uint64_t bits = requests->w[i]; bits; bits &= bits - 1) {
            uint32_t b = i * 64u + __builtin_ctzll(bits);
            if (!o->agent_rec[b].trade_available || o->agent_p[b] != o->agent_p[agent] ||
                wobs_cheb(o->agent_x[b] - o->agent_x[agent], o->agent_y[b] - o->agent_y[agent]) > WOBS_VIEW) continue;
            int k = 0;
            while (k < WOBS_PLAYERS && oa->player[k] != b) k++;
            if (k == WOBS_PLAYERS || k == slot) replies[count++] = (uint16_t)b;
        }
    }
    if (count) oa->player[slot] = replies[w->tick % count];
}

#define WOBS_ZONES_ALL ((1u << 25) - 1)

/** Loc changes since the view last looked (advanced to now): any change in the loc candidate zones (agent zone +-2) dirties only
    that zone's bit in cand_dirty, a collision edit in the cached terrain zones refetches their lines, one in the regions of the agent's
    route window (whose map choice keys the reach masks) rewrites the terrain. */
static inline void wobs_loc_changes(const World* w, WobsAgent* oa, const WorldAgent* a, uint32_t* cand_dirty, int* refetch, int* terrain_dirty) {
    uint32_t since = oa->loc_seen;
    if (since == w->loc_clock) return;
    oa->loc_seen = w->loc_clock;
    if (w->loc_clock - since > WORLD_LOC_LOG) {
        *cand_dirty = WOBS_ZONES_ALL;
        *terrain_dirty = 1;
        *refetch = 1;
        return;
    }
    int x = a->p.x, y = a->p.y, zx = x >> 3, zy = y >> 3;
    int tx0 = ((x - WOBS_FAR_R) >> 3) << 3, ty0 = ((y - WOBS_FAR_R) >> 3) << 3;
    int tx1 = tx0 + 8 * WOBS_TERRAIN_SPAN - 1, ty1 = ty0 + 8 * WOBS_TERRAIN_SPAN - 1;
    int rx0 = ((x - OSRS_ROUTE_WINDOW_MAX / 2) >> 6) << 6, ry0 = ((y - OSRS_ROUTE_WINDOW_MAX / 2) >> 6) << 6;
    int rx1 = (((x + OSRS_ROUTE_WINDOW_MAX / 2 - 1) >> 6) << 6) + 63, ry1 = (((y + OSRS_ROUTE_WINDOW_MAX / 2 - 1) >> 6) << 6) + 63;
    uint32_t plane = a->plane, cd = *cand_dirty;
    int td = *terrain_dirty, rf = *refetch;
    for (uint32_t c = since + 1; c != w->loc_clock + 1; c++) {
        const WorldLocChange* e = &w->loc_log[c & (WORLD_LOC_LOG - 1)];
        if (osrs_world_tile_plane(e->tile) != plane) continue;
        int ex = (int)osrs_world_tile_x(e->tile), ey = (int)osrs_world_tile_y(e->tile);
        int dzx = (ex >> 3) - zx, dzy = (ey >> 3) - zy;
        if ((unsigned)(dzx + 2) <= 4u && (unsigned)(dzy + 2) <= 4u) cd |= 1u << ((dzx + 2) * 5 + (dzy + 2));
        if (e->collision && ex - 2 <= rx1 && ex + e->w + 1 >= rx0 && ey - 2 <= ry1 && ey + e->h + 1 >= ry0) {
            td = 1;
            if (ex - 2 <= tx1 && ex + e->w + 1 >= tx0 && ey - 2 <= ty1 && ey + e->h + 1 >= ty0) rf = 1;
        }
    }
    *cand_dirty = cd, *terrain_dirty = td, *refetch = rf;
}

/** Live locs of the 5x5 zones around the agent's zone with an op some owner runs or that some owner takes an item used on, each with its
    owned ops, and their x, y lanes, one segment per zone in zone order (dx, then dy). Only zones flagged in dirty_mask, newly shifted
    into the 5x5 window, with live-op placements (cand_live), or with quest multilocs when qview_dirty are rebuilt; the rest keep their
    existing segments. */
static inline void wobs_loc_candidates(const World* w, WobsWorld* o, WobsAgent* oa, uint32_t agent, const WorldAgent* a, uint32_t dirty_mask,
                                       int qview_dirty, WobsScratch* ws) {
    int zx = a->p.x >> 3, zy = a->p.y >> 3;
    uint32_t key = wobs_zone_key(zx, zy, a->plane);
    int sx = zx - (int)(oa->cand_key >> 11 & 0x7FF), sy = zy - (int)(oa->cand_key & 0x7FF);
    uint32_t dirty = dirty_mask | (oa->cand_key >> 22 != (uint32_t)a->plane ? WOBS_ZONES_ALL : 0);
    for (int s = 0; s < 25; s++) {
        int ox = s / 5 + sx, oy = s % 5 + sy;
        if (ox < 0 || ox > 4 || oy < 0 || oy > 4) {
            dirty |= 1u << s;
        } else {
            int old = ox * 5 + oy;
            if ((oa->cand_live >> old & 1) || (qview_dirty && (oa->quest_views >> old & 1))) dirty |= 1u << s;
        }
    }
    oa->cand_key = key;
    const WobsStatic* st = o->st;
    const WobsLoc* old_cand = oa->n_cand <= WOBS_LOC_SLAB ? o->cand_slab + (size_t)agent * WOBS_LOC_SLAB : oa->cand_big;
    WobsLoc* ltmp = ws->ltmp;
    uint32_t start[25], c = 0, views = 0, live = 0;
    for (int s = 0, at = 0; s < 25; s++) start[s] = (uint32_t)at, at += oa->cand_seg[s];
    uint16_t seg[25];
    for (int s = 0; s < 25; s++) {
        uint32_t first = c;
        if (!(dirty >> s & 1)) {
            int old = (s / 5 + sx) * 5 + s % 5 + sy;
            if (c + oa->cand_seg[old] + WOBS_LANES > WOBS_LOC_CAND) world_abort("more interactive locs around an agent than WOBS_LOC_CAND");
            memcpy(ltmp + c, old_cand + start[old], oa->cand_seg[old] * sizeof(WobsLoc));
            c += oa->cand_seg[old], views |= (oa->quest_views >> old & 1) << s;
            seg[s] = (uint16_t)(c - first);
            continue;
        }
        uint32_t zone = osrs_world_zone(w->s, (uint32_t)(a->p.x + (s / 5 - 2) * 8), (uint32_t)(a->p.y + (s % 5 - 2) * 8), a->plane);
        uint32_t i0 = st->zone_iloc_begin[zone], i1 = st->zone_iloc_begin[zone + 1];
        const WobsLoc* ilocs = st->ilocs;
        for (uint32_t i = i0; i < i1; i++) {
            const WobsLoc* il = &ilocs[i];
            if (world_loc_hidden(w, il->src)) continue;
            if (!(il->flags & (WOBS_SLOC_QMULTI | WOBS_SLOC_LIVE))) {
                if (c + WOBS_LANES >= WOBS_LOC_CAND) world_abort("more interactive locs around an agent than WOBS_LOC_CAND");
                ltmp[c++] = *il;
                continue;
            }
            if (il->flags & WOBS_SLOC_QMULTI) views |= 1u << s;
            uint16_t shown = world_loc_view(w, a, il->def);
            if (shown == WORLD_NONE16) continue;
            uint8_t shows = st->loc_shows[shown];
            uint8_t owned = il->owned;
            if (il->flags & WOBS_SLOC_LIVE) {
                WorldTarget t = {.tile = il->tile, .type = il->def, .kind = WORLD_TARGET_LOC, .shape_angle = il->shape_angle};
                owned |= wobs_owned_ops(w, t), live |= 1u << s;
            }
            if (!(owned & shows) && !st->loc_use[il->def]) continue;
            if (c + WOBS_LANES >= WOBS_LOC_CAND) world_abort("more interactive locs around an agent than WOBS_LOC_CAND");
            uint8_t lf = (uint8_t)(il->live_flags | (w->skill->ix->def_facility[shown] ? WOBS_LF_FACILITY : 0));
            ltmp[c++] = (WobsLoc){il->src, il->tile, il->reach_comp, il->reach_comp_strip, il->def, shown, il->shape_angle,
                                  (uint8_t)(owned & shows), (uint8_t)(il->flags & (WOBS_LOC_EXACT | WOBS_LOC_SINGLE_ZONE)), lf};
        }
        const WorldZone* z = world_zone_find(w, zone);
        if (z && z->loc_head != WORLD_NONE16) {
            const WhtIndex* hunt = w->skill->other->ix->hunt;
            int has_inst = (w->cox != NULL) | (w->toa != NULL) | (w->tzhaar != NULL) | (w->nex_moons != NULL) | (w->tob != NULL) |
                           (w->gauntlet_colo != NULL) | (w->skilling_boss != NULL) | (w->dt2_nm != NULL) | (w->minigames_bis != NULL) |
                           (w->midgame_boss != NULL);
            for (uint16_t di = z->loc_head; di != WORLD_NONE16; di = w->loc_deltas[di].next) {
                const WorldLocDelta* dl = &w->loc_deltas[di];
                if (dl->def == WORLD_NONE16) continue;
                const OsrsWorldLocDef* d = &w->s->loc_defs[dl->def];
                if (d->multi_count && world_quest_multi(OSRS_QUEST_MULTI_LOC, (int)w->s->loc_def_cache_id[dl->def])) views |= 1u << s;
                uint16_t shown = world_loc_view(w, a, dl->def);
                if (shown == WORLD_NONE16) continue;
                uint8_t shows = st->loc_shows[shown];
                uint8_t owned = st->loc_ops[dl->def];
                uint8_t exact = 0;
                int exact_known = 0;
                uint8_t missing = (uint8_t)(shows & ~owned);
                if (missing) {
                    int need_live = has_inst || st->loc_edges[dl->def] || wht_is_trap_def(hunt, dl->def);
                    if (!need_live && st->n_exact) {
                        exact = wobs_exact_tile(st, dl->tile) ? WOBS_LOC_EXACT : 0, exact_known = 1;
                        need_live = exact != 0;
                    }
                    if (need_live) {
                        WorldTarget t = {.tile = dl->tile, .type = dl->def, .kind = WORLD_TARGET_LOC, .shape_angle = dl->shape_angle};
                        owned |= wobs_owned_ops_mask(w, t, missing), live |= 1u << s;
                    }
                }
                if (!(owned & shows) && !st->loc_use[dl->def]) continue;
                if (!exact_known && st->loc_use[dl->def] && st->n_exact) exact = wobs_exact_tile(st, dl->tile) ? WOBS_LOC_EXACT : 0;
                if (c + WOBS_LANES >= WOBS_LOC_CAND) world_abort("more interactive locs around an agent than WOBS_LOC_CAND");
                uint8_t lf = (uint8_t)(st->def_live_flags[dl->def] | (w->skill->ix->def_facility[shown] ? WOBS_LF_FACILITY : 0));
                ltmp[c++] = (WobsLoc){WORLD_LOC_DELTA_BIT | di, dl->tile, 0xFFFFFFFFu, 0xFFFFFFFFu, dl->def, shown, dl->shape_angle, (uint8_t)(owned & shows), exact, lf};
            }
        }
        seg[s] = (uint16_t)(c - first);
    }
    WobsLoc* dst;
    WobsXY8* dxy;
    if (c <= WOBS_LOC_SLAB) {
        dst = o->cand_slab + (size_t)agent * WOBS_LOC_SLAB;
        dxy = o->cand_xy_slab + (size_t)agent * (WOBS_LOC_SLAB / 8);
    } else {
        if (!oa->cand_big) {
            oa->cand_big = (WobsLoc*)malloc(WOBS_LOC_CAND * sizeof(WobsLoc));
            oa->cand_xy_big = (WobsXY8*)malloc((WOBS_LOC_CAND / 8) * sizeof(WobsXY8));
            if (!oa->cand_big || !oa->cand_xy_big) world_abort("obs cand_big allocation failed");
        }
        dst = oa->cand_big;
        dxy = oa->cand_xy_big;
    }
    memcpy(dst, ltmp, c * sizeof(WobsLoc));
    uint32_t k = 0;
    for (; k < c; k++) dxy[k >> 3].x[k & 7] = (int16_t)osrs_world_tile_x(dst[k].tile), dxy[k >> 3].y[k & 7] = (int16_t)osrs_world_tile_y(dst[k].tile);
    for (; k & 7u; k++) dxy[k >> 3].x[k & 7] = dxy[k >> 3].y[k & 7] = WOBS_FAR_AWAY;
    memcpy(oa->cand_seg, seg, sizeof(seg));
    oa->n_cand = c, oa->quest_views = views, oa->cand_live = live, oa->view_rev = a->quest->rev;
}

static inline void wobs_slots_locs(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, const WorldAgent* a) {
    uint32_t n = oa->n_cand;
    if (!n) {
        oa->n_loc = 0;
        oa->has_farm_loc = 0;
        oa->loc_overflow = 0;
        return;
    }
    const WobsLoc* cand = n <= WOBS_LOC_SLAB ? o->cand_slab + (size_t)agent * WOBS_LOC_SLAB : oa->cand_big;
    const WobsXY8* cxy = n <= WOBS_LOC_SLAB ? o->cand_xy_slab + (size_t)agent * (WOBS_LOC_SLAB / 8) : oa->cand_xy_big;
    WobsLanes16 vx = wobs_l16((int16_t)a->p.x), vy = wobs_l16((int16_t)a->p.y);
    WobsLanes16 v15 = wobs_l16(WOBS_VIEW), v16 = wobs_l16(WOBS_VIEW + 1), v1024 = wobs_l16(1024);
    WobsLanes16 vcnt = wobs_l16(0);
    WobsLanes16 vidx = {0, 1, 2, 3, 4, 5, 6, 7}, v8 = wobs_l16(8);
    const int16_t sent = (int16_t)((WOBS_VIEW + 1) << 10);
    WobsLanes16 vsent = wobs_l16(sent);
    uint32_t nblk = (n + 7u) >> 3;
    WobsLanes16 d0 = wobs_l16_min(wobs_l16_max(wobs_l16_abd(wobs_l16_at(cxy[0].x), vx), wobs_l16_abd(wobs_l16_at(cxy[0].y), vy)), v16);
    vcnt -= (d0 <= v15);
    WobsLanes16 top0 = wobs_rev8_16(wobs_sort8_desc((d0 * v1024) | vidx)), top1 = vsent, top2 = vsent;
    vidx += v8;
    if (nblk > 1) {
        WobsLanes16 d1 = wobs_l16_min(wobs_l16_max(wobs_l16_abd(wobs_l16_at(cxy[1].x), vx), wobs_l16_abd(wobs_l16_at(cxy[1].y), vy)), v16);
        vcnt -= (d1 <= v15);
        WobsLanes16 c1 = wobs_sort8_desc((d1 * v1024) | vidx);
        WobsLanes16 t0 = top0;
        top0 = wobs_bitonic_merge8_asc(wobs_l16_min(t0, c1));
        top1 = wobs_bitonic_merge8_asc(wobs_l16_max(t0, c1));
        vidx += v8;
    }
    if (nblk > 2) {
        WobsLanes16 d2 = wobs_l16_min(wobs_l16_max(wobs_l16_abd(wobs_l16_at(cxy[2].x), vx), wobs_l16_abd(wobs_l16_at(cxy[2].y), vy)), v16);
        vcnt -= (d2 <= v15);
        WobsLanes16 lo2 = wobs_sort8_desc((d2 * v1024) | vidx);
        WobsLanes16 t1 = top1;
        top2 = wobs_bitonic_merge8_asc(wobs_l16_max(t1, lo2));
        WobsLanes16 lo1 = wobs_bitonic_merge8_desc(wobs_l16_min(t1, lo2));
        WobsLanes16 t0 = top0;
        top0 = wobs_bitonic_merge8_asc(wobs_l16_min(t0, lo1));
        top1 = wobs_bitonic_merge8_asc(wobs_l16_max(t0, lo1));
        vidx += v8;
        WobsLanes16 vcut = wobs_l16((int16_t)(top2[7] >> 10));
        for (uint32_t blk = 3; blk < nblk; blk++, vidx += v8) {
            WobsLanes16 d = wobs_l16_max(wobs_l16_abd(wobs_l16_at(cxy[blk].x), vx), wobs_l16_abd(wobs_l16_at(cxy[blk].y), vy));
            vcnt -= (d <= v15);
            if (!wobs_l16_any(d < vcut)) continue;
            d = wobs_l16_min(d, v16);
            wobs_top24_merge(&top0, &top1, &top2, (d * v1024) | vidx);
            vcut = wobs_l16((int16_t)(top2[7] >> 10));
        }
    }
    int16_t out[WOBS_LOCS];
    memcpy(out, &top0, 16);
    memcpy(out + 8, &top1, 16);
    memcpy(out + 16, &top2, 16);
    const uint8_t* fdef = w->skill->other->ix->farm->def_type;
    int got = 0;
    uint8_t has_farm = 0;
    for (; got < WOBS_LOCS && out[got] < sent; got++) {
        oa->loc[got] = cand[out[got] & 0x3FF];
        has_farm |= fdef[oa->loc[got].def] != 0xFF;
    }
    oa->n_loc = (uint8_t)got;
    oa->has_farm_loc = has_farm;
    if (got == WOBS_LOCS) {
        int total = wobs_l16_sum(vcnt);
        oa->loc_overflow = total > WOBS_LOCS ? (uint16_t)(total - WOBS_LOCS) : 0u;
    } else {
        oa->loc_overflow = 0u;
    }
}

static inline __attribute__((always_inline)) void wobs_top8_put(uint64_t top[WOBS_OBJS], uint64_t e, int* max_d) {
    top[7] = e;
    uint64_t a, b;
#define WOBS_CSWAP(i, j) a = top[i], b = top[j], top[i] = a < b ? a : b, top[j] = a < b ? b : a
    WOBS_CSWAP(6, 7);
    WOBS_CSWAP(5, 6);
    WOBS_CSWAP(4, 5);
    WOBS_CSWAP(3, 4);
    WOBS_CSWAP(2, 3);
    WOBS_CSWAP(1, 2);
    WOBS_CSWAP(0, 1);
#undef WOBS_CSWAP
    int md = (int)(top[7] >> 56);
    if (md < *max_d) *max_d = md;
}

typedef struct {
    int8_t dx, dy;
    uint8_t zorder, pad;
    uint32_t dzkey;
} WobsObjRingEntry;

#define WOBS_RING_E(dx, dy) {(dx), (dy), (uint8_t)(((dx) + 2) * 5 + ((dy) + 2)), 0, (uint32_t)((dx) * 2048 + (dy))}
static const WobsObjRingEntry WOBS_OBJ_RING[25] = {
    WOBS_RING_E(0, 0),
    WOBS_RING_E(-1, 0), WOBS_RING_E(1, 0), WOBS_RING_E(0, -1), WOBS_RING_E(0, 1),
    WOBS_RING_E(-1, -1), WOBS_RING_E(-1, 1), WOBS_RING_E(1, -1), WOBS_RING_E(1, 1),
    WOBS_RING_E(-2, 0), WOBS_RING_E(2, 0), WOBS_RING_E(0, -2), WOBS_RING_E(0, 2),
    WOBS_RING_E(-2, -1), WOBS_RING_E(-2, 1), WOBS_RING_E(2, -1), WOBS_RING_E(2, 1),
    WOBS_RING_E(-1, -2), WOBS_RING_E(1, -2), WOBS_RING_E(-1, 2), WOBS_RING_E(1, 2),
    WOBS_RING_E(-2, -2), WOBS_RING_E(-2, 2), WOBS_RING_E(2, -2), WOBS_RING_E(2, 2),
};
#undef WOBS_RING_E

static inline uint64_t wobs_zone_box_mask(int ax, int ay, int x0, int y0, int rad) {
    int lx0 = ax - rad - x0, lx1 = ax + rad - x0;
    int ly0 = ay - rad - y0, ly1 = ay + rad - y0;
    if (lx1 < 0 || lx0 > 7 || ly1 < 0 || ly0 > 7) return 0;
    if (lx0 < 0) lx0 = 0;
    if (lx1 > 7) lx1 = 7;
    if (ly0 < 0) ly0 = 0;
    if (ly1 > 7) ly1 = 7;
    uint64_t col = (~0ull >> (64 - (lx1 - lx0 + 1) * 8)) << (lx0 * 8);
    uint64_t row = (uint64_t)(((1u << (ly1 - ly0 + 1)) - 1u) << ly0) * 0x0101010101010101ull;
    return col & row;
}

static inline uint32_t wobs_visible_count(const WobsObjZone* oz, int x, int y, int x0, int y0) {
    uint64_t m = oz->occ & wobs_zone_box_mask(x, y, x0, y0, WOBS_VIEW);
    return __builtin_popcountll(m) + __builtin_popcountll(m & oz->extra[0]) +
           2 * __builtin_popcountll(m & oz->extra[1]) + 4 * __builtin_popcountll(m & oz->extra[2]);
}

static inline void wobs_slots_objs_scan(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, uint32_t pos) {
    oa->obj_pos = pos, oa->obj_pub_rev = o->pub_rev, oa->obj_priv_rev = o->priv_rev[agent];
    if (!o->oz_n && !o->priv_count[agent]) {
        oa->n_obj = 0, oa->obj_has_stackable = 0, oa->obj_overflow = 0;
        return;
    }
    const WorldAgent* a = &w->agents[agent];
    int ax = a->p.x, ay = a->p.y, plane = a->plane, azx = ax >> 3, azy = ay >> 3;
    uint64_t top[WOBS_OBJS] = {~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull};
    int max_d = WOBS_VIEW;
    uint32_t total = 0;
    const WobsObjRef* pr = o->agent_priv + o->priv_begin[agent];
    for (uint32_t k = 0, pn = o->priv_count[agent]; k < pn; k++) {
        uint32_t tile = pr[k].tile;
        if ((int)osrs_world_tile_plane(tile) != plane) continue;
        int gx = (int)osrs_world_tile_x(tile), gy = (int)osrs_world_tile_y(tile);
        int d = wobs_cheb(gx - ax, gy - ay);
        total += d <= WOBS_VIEW;
        if (d > max_d) continue;
        uint32_t zorder = (uint32_t)(((gx >> 3) - azx + 2) * 5 + ((gy >> 3) - azy + 2));
        uint64_t e = (uint64_t)d << 56 | (uint64_t)zorder << 48 | (uint64_t)pr[k].rank << 32 | 0x80000000u | k;
        if (e < top[7]) wobs_top8_put(top, e, &max_d);
    }
    if (o->oz_pub_n) {
        int lx = ax & 7, ly = ay & 7;
        int zdx_tbl[5] = {lx + 9, lx + 1, 0, 8 - lx, 16 - lx};
        int zdy_tbl[5] = {ly + 9, ly + 1, 0, 8 - ly, 16 - ly};
        const uint16_t* oz_tinfo = o->oz_tinfo;
        const uint16_t* pub_rank = o->pub_rank;
        if (o->oz_n <= 8) {
            for (uint32_t oz_idx = 0; oz_idx < o->oz_n; oz_idx++) {
                const WobsObjZone* oz = &o->oz[oz_idx];
                uint64_t occ = oz->occ;
                if (!occ) continue;
                uint32_t zk = oz->zkey;
                if ((int)(zk >> 22) != plane) continue;
                int dzx = (int)(zk >> 11 & 0x7FF) - azx, dzy = (int)(zk & 0x7FF) - azy;
                if ((unsigned)(dzx + 2) > 4u || (unsigned)(dzy + 2) > 4u) continue;
                int zdx = zdx_tbl[dzx + 2], zdy = zdy_tbl[dzy + 2];
                int x0 = (azx + dzx) << 3, y0 = (azy + dzy) << 3;
                total += wobs_visible_count(oz, ax, ay, x0, y0);
                if ((zdx > zdy ? zdx : zdy) > max_d) continue;
                uint64_t m = occ & wobs_zone_box_mask(ax, ay, x0, y0, max_d);
                if (!m) continue;
                const uint16_t* tinfo = oz_tinfo + (size_t)oz_idx * 64;
                uint32_t item_off = oz->item_off;
                uint64_t zord_hi = (uint64_t)((dzx + 2) * 5 + (dzy + 2)) << 48;
                for (; m; m &= m - 1) {
                    int ti = __builtin_ctzll(m);
                    int d = wobs_cheb(x0 + (ti >> 3) - ax, y0 + (ti & 7) - ay);
                    if (d > max_d) continue;
                    uint16_t info = tinfo[ti];
                    uint32_t idx = item_off + (info >> 4), cnt = info & 15u;
                    uint64_t base = (uint64_t)d << 56 | zord_hi;
                    if (base >= top[7]) continue;
                    int prev_md = max_d;
                    for (uint32_t q = 0; q < cnt; q++, idx++) {
                        uint64_t eq = base | (uint64_t)pub_rank[idx] << 32 | idx;
                        if (eq >= top[7]) break;
                        wobs_top8_put(top, eq, &max_d);
                    }
                    if (max_d < prev_md) m &= wobs_zone_box_mask(ax, ay, x0, y0, max_d);
                }
            }
        } else {
            uint32_t zkey0 = wobs_zone_key(azx, azy, plane);
            const uint64_t* bloom = o->oz_bloom;
            for (int r = 0; r < 25; r++) {
                const WobsObjRingEntry* re = &WOBS_OBJ_RING[r];
                uint32_t zkey = zkey0 + re->dzkey;
                uint32_t bh = (zkey * 0x9E3779B1u) >> 22;
                if (!(bloom[bh >> 6] >> (bh & 63) & 1)) continue;
                int32_t oz_idx = wobs_oz_find_idx(o, zkey);
                if (oz_idx < 0) continue;
                const WobsObjZone* oz = &o->oz[oz_idx];
                uint64_t occ = oz->occ;
                if (!occ) continue;
                int x0 = (azx + re->dx) << 3, y0 = (azy + re->dy) << 3;
                /* All tiles of the central 3x3 are visible. Count before pruning by nearest distance. */
                total += r < 9 ? oz->item_n : wobs_visible_count(oz, ax, ay, x0, y0);
                int zdx = zdx_tbl[re->dx + 2], zdy = zdy_tbl[re->dy + 2];
                if ((zdx > zdy ? zdx : zdy) > max_d) continue;
                uint64_t m = occ & wobs_zone_box_mask(ax, ay, x0, y0, max_d);
                if (!m) continue;
                const uint16_t* tinfo = oz_tinfo + (size_t)oz_idx * 64;
                uint32_t item_off = oz->item_off;
                uint64_t zord_hi = (uint64_t)re->zorder << 48;
                uint64_t masks[3];
                int nm = 0;
                if (r == 0) {
                    uint64_t b0 = m & (1ull << (lx << 3 | ly));
                    if (b0) masks[nm++] = b0, m &= ~b0;
                    if (m && max_d > 2) {
                        uint64_t m2 = m & wobs_zone_box_mask(ax, ay, x0, y0, 2);
                        if (m2) masks[nm++] = m2, m &= ~m2;
                    }
                }
                if (m) masks[nm++] = m;
                for (int mi = 0; mi < nm; mi++) {
                    uint64_t mm = mi ? (masks[mi] & wobs_zone_box_mask(ax, ay, x0, y0, max_d)) : masks[mi];
                    for (; mm; mm &= mm - 1) {
                        int ti = __builtin_ctzll(mm);
                        int d = wobs_cheb(x0 + (ti >> 3) - ax, y0 + (ti & 7) - ay);
                        if (d > max_d) continue;
                        uint16_t info = tinfo[ti];
                        uint32_t idx = item_off + (info >> 4), cnt = info & 15u;
                        uint64_t base = (uint64_t)d << 56 | zord_hi;
                        if (base >= top[7]) continue;
                        int prev_md = max_d;
                        for (uint32_t q = 0; q < cnt; q++, idx++) {
                            uint64_t eq = base | (uint64_t)pub_rank[idx] << 32 | idx;
                            if (eq >= top[7]) break;
                            wobs_top8_put(top, eq, &max_d);
                        }
                        if (max_d < prev_md) mm &= wobs_zone_box_mask(ax, ay, x0, y0, max_d);
                    }
                }
            }
        }
    }
    const WobsObj* pub_obj = o->pub_obj;
    const uint8_t* obj_ops = o->st->obj_ops;
    int n = 0;
    uint8_t has_stack = 0;
    for (; n < WOBS_OBJS && top[n] != ~0ull; n++) {
        uint32_t idx = (uint32_t)top[n];
        if (!(idx >> 31)) {
            oa->obj[n] = pub_obj[idx];
            has_stack |= oa->obj[n].flags & 1;
        } else {
            const WobsObjRef* g = &pr[idx & 0x7fffffffu];
            oa->obj[n] = (WobsObj){g->tile, g->obj, g->pool, obj_ops[g->obj], g->qty8, (uint8_t)(g->stackable | 2u), 0};
            has_stack |= g->stackable;
        }
    }
    oa->obj_has_stackable = has_stack;
    oa->n_obj = (uint8_t)n;
    oa->obj_overflow = total > WOBS_OBJS ? (uint16_t)(total - WOBS_OBJS) : 0u;
}

/** Nearest visible ground objs from the shared per-zone public index and agent's private list, matching (distance, zone, list rank). Returns 1 when oa->obj was rewritten. */
static inline int wobs_slots_objs(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, uint32_t pos) {
    if (!o->oz_n && !o->priv_count[agent]) {
        oa->obj_pos = pos, oa->obj_pub_rev = o->pub_rev, oa->obj_priv_rev = o->priv_rev[agent];
        if (!oa->fresh && !oa->n_obj) return 0;
        oa->n_obj = 0, oa->obj_has_stackable = 0, oa->obj_overflow = 0;
        return 1;
    }
    if (!oa->fresh && pos == oa->obj_pos && o->priv_rev[agent] == oa->obj_priv_rev) {
        uint32_t diff = o->pub_rev - oa->obj_pub_rev;
        if (!diff) return 0;
        if (diff <= 64) {
            const WorldAgent* a = &w->agents[agent];
            int ax = a->p.x, ay = a->p.y, plane = a->plane, azx = ax >> 3, azy = ay >> 3;
            int hit = 0;
            for (uint32_t c = oa->obj_pub_rev + 1; diff; c++, diff--) {
                uint32_t zk = o->pub_zlog[c & 63];
                if ((int)(zk >> 22) != plane) continue;
                int zx = (int)(zk >> 11 & 0x7FF), zy = (int)(zk & 0x7FF);
                int dx = zx - azx, dy = zy - azy;
                if (dx < -2 || dx > 2 || dy < -2 || dy > 2) continue;
                int x0 = zx << 3, y0 = zy << 3;
                int zdx = dx < 0 ? ax - (x0 + 7) : dx > 0 ? x0 - ax : 0;
                int zdy = dy < 0 ? ay - (y0 + 7) : dy > 0 ? y0 - ay : 0;
                /* Even outside the nearest eight, a visible pile changes the overflow observation. */
                if ((zdx > zdy ? zdx : zdy) <= WOBS_VIEW) {
                    hit = 1;
                    break;
                }
            }
            if (!hit) {
                oa->obj_pub_rev = o->pub_rev;
                return 0;
            }
        }
    }
    wobs_slots_objs_scan(w, o, oa, agent, pos);
    return 1;
}

/* ---- writers ---- */

static inline void wobs_id(uint8_t* r, uint32_t row) {
    r[0] = (uint8_t)(row & 0xFF);
    r[1] = (uint8_t)(row >> 8);
}

static inline uint8_t wobs_xp_frac(uint32_t xp) {
    int level = osrs_level_for_xp_tenths(xp);
    if (level == OSRS_MAX_SKILL_LEVEL) return 255;
    uint32_t lo = OSRS_XP_TENTHS_FOR_LEVEL[level], hi = OSRS_XP_TENTHS_FOR_LEVEL[level + 1];
    return (uint8_t)((uint64_t)(xp - lo) * 256 / (hi - lo));
}

/** The low 4 bytes of x at the even bytes. */
static inline uint64_t wobs_spread(uint64_t x) {
    x &= 0xFFFFFFFFull;
    x = (x | x << 16) & 0x0000FFFF0000FFFFull;
    return (x | x << 8) & 0x00FF00FF00FF00FFull;
}

/** Grid cells and walk bits of column c (tile x - WOBS_GRID_R + c), a zone chunk of 8 rows at a time. */
static inline void wobs_grid_column(const WobsStatic* st, WobsAgent* oa, int x, int y, int zx0, int zy0, int c, uint8_t* obs) {
    int tx = x - WOBS_GRID_R + c, ty0 = y - WOBS_GRID_R, col = (tx & 7) << 3, off = ty0 & 7, chunks = (off + WOBS_GRID - 1) / 8 + 1;
    int zi = ((tx >> 3) - zx0) * WOBS_TERRAIN_SPAN + (ty0 >> 3) - zy0;
    uint64_t cells[6], walk[3];
    for (int j = 0; j < chunks; j++, zi++) {
        uint64_t s, blocked = ~st->byte_bits[oa->open[zi] >> col & 0xFF];
        memcpy(&s, oa->steps[zi] + col, 8);
        uint64_t nib = ((s >> 6 & 0x0101010101010101ull) | (s >> 3 & 0x0202020202020202ull) | (s << 1 & 0x0404040404040404ull) |
                        (s & 0x0808080808080808ull)) ^ 0x0F0F0F0F0F0F0F0Full;
        uint64_t edge = nib | nib << 4;
        cells[2 * j] = wobs_spread(blocked) | wobs_spread(edge) << 8;
        cells[2 * j + 1] = wobs_spread(blocked >> 32) | wobs_spread(edge >> 32) << 8;
        walk[j] = st->byte_bits[oa->walk[zi] >> col & 0xFF] & 0x0101010101010101ull;
    }
    memcpy(obs + WOBS_GRID_AT + 2 * WOBS_GRID * c, (const uint8_t*)cells + 2 * off, 2 * WOBS_GRID);
    memcpy(oa->walk_ok + WOBS_GRID * c, (const uint8_t*)walk + off, WOBS_GRID);
}

static inline const OsrsWorldReachMap* wobs_reach_map(const World* w, uint32_t rx0, uint32_t rx1, uint32_t ry0, uint32_t ry1, uint32_t plane) {
    if (!w->reach) return NULL;
    for (uint32_t rx = rx0; rx <= rx1; rx++)
        for (uint32_t ry = ry0; ry <= ry1; ry++)
            if (w->region_extra[(uint32_t)w->s->region_slot[(rx & 0xFF) << 8 | (ry & 0xFF)] << 2 | plane]) return &w->reach->stripped;
    return &w->reach->baked;
}

/** Moves a column-major WOBS_GRID x WOBS_GRID block of e-byte cells by one offset so cell (c, r) takes old cell (c + gx, r + gy);
    cells whose old source left the block hold bytes the caller rewrites. */
static inline void wobs_grid_shift(uint8_t* g, int e, int gx, int gy) {
    int d = WOBS_GRID * gx + gy, n = WOBS_GRID * WOBS_GRID - (d < 0 ? -d : d);
    if (d > 0) memmove(g, g + d * e, (size_t)(n * e));
    else memmove(g - d * e, g, (size_t)(n * e));
}

/** Fine walk grid and its mask, far walk mask: a walk target is open and, by the static components of the agent's route window
    (wobs_reach_map), maybe reachable. Zone lines are cached for the agent's terrain origin zone (a one-zone origin step reuses
    the overlapping lines, refetch reloads all) with their open masks (a step leaves the tile and its floor is not blocked). The
    component masks are static per (map, source component, zone span) and kept in oa; walk = open and in the source's component. A
    step of at most 2 tiles with the same lines and component shifts the grid block and walk_ok and rewrites only the cells that
    entered the view. */
static inline void wobs_write_terrain(const World* w, const WobsStatic* st, WobsAgent* oa, const WorldAgent* a, int refetch, int terrain_dirty, uint8_t* obs) {
    int x = a->p.x, y = a->p.y;
    int zx0 = (x - WOBS_FAR_R) >> 3, zy0 = (y - WOBS_FAR_R) >> 3;
    uint32_t key = wobs_zone_key(zx0, zy0, a->plane);
    int keep = !refetch && oa->terrain_key >> 22 == (uint32_t)a->plane, walk_dirty = oa->fresh;
    if (refetch || key != oa->terrain_key) {
        walk_dirty = 1;
        int sx = zx0 - (int)(oa->terrain_key >> 11 & 0x7FF), sy = zy0 - (int)(oa->terrain_key & 0x7FF);
        int shift = !refetch && oa->terrain_key >> 22 == (uint32_t)a->plane && sx >= -1 && sx <= 1 && sy >= -1 && sy <= 1;
        const uint8_t* steps[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
        uint64_t open[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
        uint64_t old_ov = oa->terrain_ov_mask, new_ov = 0;
        memcpy(steps, oa->steps, sizeof(steps));
        memcpy(open, oa->open, sizeof(open));
        oa->terrain_key = key;
        for (int i = 0; i < WOBS_TERRAIN_SPAN; i++)
            for (int j = 0; j < WOBS_TERRAIN_SPAN; j++) {
                int oi = i + sx, oj = j + sy, k = i * WOBS_TERRAIN_SPAN + j;
                if (shift && oi >= 0 && oi < WOBS_TERRAIN_SPAN && oj >= 0 && oj < WOBS_TERRAIN_SPAN) {
                    int ok = oi * WOBS_TERRAIN_SPAN + oj;
                    oa->steps[k] = steps[ok], oa->open[k] = open[ok];
                    new_ov |= ((old_ov >> ok) & 1ull) << k;
                    continue;
                }
                uint32_t zone = osrs_world_zone(w->s, (uint32_t)(zx0 + i) << 3, (uint32_t)(zy0 + j) << 3, a->plane);
                const WorldOverlay* ov = world_overlay_find(w, zone);
                oa->steps[k] = ov ? ov->step : osrs_world_zone_steps(w->s, zone);
                oa->open[k] = ov ? wobs_open_mask(ov->step, ov->flags) : st->zone_open[zone];
                if (ov) new_ov |= 1ull << k;
            }
        oa->terrain_ov_mask = new_ov;
    }
    const uint32_t half = OSRS_ROUTE_WINDOW_MAX / 2;
    uint32_t rx0 = ((uint32_t)x - half) >> 6, rx1 = ((uint32_t)x + half - 1) >> 6;
    uint32_t ry0 = ((uint32_t)y - half) >> 6, ry1 = ((uint32_t)y + half - 1) >> 6;
    uint64_t rbox = 1ull << 63 | (uint64_t)a->plane << 40 | (uint64_t)rx0 << 30 | (uint64_t)rx1 << 20 | (uint64_t)ry0 << 10 | ry1;
    const OsrsWorldReachMap* map = !terrain_dirty && rbox == oa->rbox_key ? oa->reach_map : (oa->rbox_key = rbox, wobs_reach_map(w, rx0, rx1, ry0, ry1, a->plane));
    uint32_t src = map ? osrs_world_reach_comp(map, w->s, (uint32_t)x, (uint32_t)y, a->plane) : 0;
    uint64_t rkey = 1ull << 63 | (uint64_t)src << 32 | key;
    keep &= oa->reach_key >> 32 == rkey >> 32 && map == oa->reach_map;
    if (rkey != oa->reach_key || map != oa->reach_map) {
        walk_dirty = 1;
        uint32_t okey = (uint32_t)oa->reach_key;
        int sx = zx0 - (int)(okey >> 11 & 0x7FF), sy = zy0 - (int)(okey & 0x7FF);
        int shift = map == oa->reach_map && oa->reach_key >> 32 == rkey >> 32 && okey >> 22 == (uint32_t)a->plane;
        uint64_t old[WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN];
        memcpy(old, oa->reach, sizeof(old));
        oa->reach_key = rkey, oa->reach_map = map;
        for (int i = 0; i < WOBS_TERRAIN_SPAN; i++)
            for (int j = 0; j < WOBS_TERRAIN_SPAN; j++) {
                uint64_t* r = &oa->reach[i * WOBS_TERRAIN_SPAN + j];
                int oi = i + sx, oj = j + sy;
                if (shift && oi >= 0 && oi < WOBS_TERRAIN_SPAN && oj >= 0 && oj < WOBS_TERRAIN_SPAN) {
                    *r = old[oi * WOBS_TERRAIN_SPAN + oj];
                    continue;
                }
                *r = ~0ull;
                if (!src) continue;
                uint32_t zone = osrs_world_zone(w->s, (uint32_t)(zx0 + i) << 3, (uint32_t)(zy0 + j) << 3, a->plane), ref = map->zone_ref[zone];
                if (ref & OSRS_WORLD_REACH_UNIFORM) {
                    *r = (ref & ~OSRS_WORLD_REACH_UNIFORM) == src ? map->enterable[zone] : 0;
                    continue;
                }
                const uint32_t* line = map->pool + ((size_t)ref << 6);
                *r = 0;
                for (int t = 0; t < 64; t++) *r |= (uint64_t)(line[t] == src) << t;
            }
    }
    if (walk_dirty)
        for (int k = 0; k < WOBS_TERRAIN_SPAN * WOBS_TERRAIN_SPAN; k++) oa->walk[k] = oa->open[k] & oa->reach[k];
    int gx = x - oa->grid_x, gy = y - oa->grid_y;
    if (keep && gx >= -2 && gx <= 2 && gy >= -2 && gy <= 2) {
        wobs_grid_shift(obs + WOBS_GRID_AT, 2, gx, gy);
        wobs_grid_shift(oa->walk_ok, 1, gx, gy);
        for (int c = 0; c < WOBS_GRID; c++)
            if (c + gx < 0 || c + gx >= WOBS_GRID) wobs_grid_column(st, oa, x, y, zx0, zy0, c, obs);
        if (gy) {
            int r0 = gy > 0 ? WOBS_GRID - gy : 0, r1 = gy > 0 ? WOBS_GRID : -gy;
            int c0 = gx < 0 ? -gx : 0, c1 = gx > 0 ? WOBS_GRID - gx : WOBS_GRID;
            for (int r = r0; r < r1; r++) {
                int ty = y - WOBS_GRID_R + r, tzy = (ty >> 3) - zy0, tly = ty & 7;
                for (int c = c0; c < c1; c++) {
                    int tx = x - WOBS_GRID_R + c, ti = (tx & 7) << 3 | tly;
                    int zi = ((tx >> 3) - zx0) * WOBS_TERRAIN_SPAN + tzy;
                    uint8_t* g = obs + WOBS_GRID_AT + 2 * (WOBS_GRID * c + r);
                    g[0] = (uint8_t)(0u - (uint32_t)(~oa->open[zi] >> ti & 1));
                    g[1] = st->step_edge[oa->steps[zi][ti]];
                    oa->walk_ok[WOBS_GRID * c + r] = (uint8_t)(oa->walk[zi] >> ti & 1);
                }
            }
        }
    } else {
        for (int c = 0; c < WOBS_GRID; c++) wobs_grid_column(st, oa, x, y, zx0, zy0, c, obs);
    }
    oa->grid_x = x, oa->grid_y = y;
    uint64_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    const uint8_t *fz = st->far[(x & 7) << 3 | (y & 7)].z, *fb = st->far[(x & 7) << 3 | (y & 7)].b;
    for (int k = 0; k < WOBS_FAR; k += 4) {
        f0 |= (oa->walk[fz[k]] >> fb[k] & 1) << k;
        f1 |= (oa->walk[fz[k + 1]] >> fb[k + 1] & 1) << (k + 1);
        f2 |= (oa->walk[fz[k + 2]] >> fb[k + 2] & 1) << (k + 2);
        f3 |= (oa->walk[fz[k + 3]] >> fb[k + 3] & 1) << (k + 3);
    }
    uint64_t far = f0 | f1 | f2 | f3;
    oa->far_ok_lo = (uint32_t)far, oa->far_ok_hi = (uint32_t)(far >> 32);
}

#define WOBS_COMPASS_NONE (1 << 30)

static inline void wobs_compass_encode(const WobsStatic* st, int px, int py, int tx, int ty, uint8_t* out) {
    int dx = tx - px, dy = ty - py;
    int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
    int m = adx > ady ? adx : ady;
    if (!m) { out[0] = 128, out[1] = 128, out[2] = 0; return; }
    out[0] = (uint8_t)(128 + (dx * 120) / m);
    out[1] = (uint8_t)(128 + (dy * 120) / m);
    out[2] = wobs_log8_u64(st, (uint64_t)m);
}

static inline int wobs_nav_bbox_lb(const WobsNavBBox* b, int px, int py) {
    if (py >= 6400) {
        if (!b->has_under) return WOBS_COMPASS_NONE;
        int dx = px < b->ux0 ? b->ux0 - px : px > b->ux1 ? px - b->ux1 : 0;
        int dy = py < b->uy0 ? b->uy0 - py : py > b->uy1 ? py - b->uy1 : 0;
        int d = dx > dy ? dx : dy;
        return d > 256 ? WOBS_COMPASS_NONE : d;
    }
    int best = WOBS_COMPASS_NONE;
    if (b->has_surf) {
        int dx = px < b->x0 ? b->x0 - px : px > b->x1 ? px - b->x1 : 0;
        int dy = py < b->y0 ? b->y0 - py : py > b->y1 ? py - b->y1 : 0;
        best = dx > dy ? dx : dy;
    }
    if (b->has_under) {
        int dx = px < b->ux0 ? b->ux0 - px : px > b->ux1 ? px - b->ux1 : 0;
        int dy = py < b->uy0 ? b->uy0 - py : py > b->uy1 ? py - b->uy1 : 0;
        int ud = (dx > dy ? dx : dy) + 4096;
        if (ud < best) best = ud;
    }
    return best;
}

static inline int wobs_compass_cache_hit(const WobsCompassCache* c, int px, int py, uint8_t plane, uint8_t key) {
    if (!c->valid || c->plane != plane || c->key != key) return 0;
    int dx = px - c->px, dy = py - c->py;
    int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
    int step = adx > ady ? adx : ady;
    return 2 * step < (int)c->margin;
}

static inline void wobs_compass_cache_set(WobsCompassCache* c, int px, int py, uint8_t plane, uint8_t key, int16_t tx, int16_t ty, int d1, int d2) {
    if (py >= 6400 && d2 > 257) d2 = 257;
    int diff = d2 - d1;
    if (diff > 0) {
        c->px = (int16_t)px, c->py = (int16_t)py, c->tx = tx, c->ty = ty;
        c->margin = (int16_t)(diff > 32767 ? 32767 : diff);
        c->plane = plane, c->key = key, c->valid = 1;
    } else {
        c->valid = 0;
    }
}

static inline void wobs_nav_soa_min2_slice(const WobsNavSoA* s, uint32_t off, uint16_t n, int px, int py, uint8_t plane, int toll_blocked,
                                           int* best_d, int* best_d2, int* best_i) {
    const int16_t* sx = (py < 6400 ? s->surf_x : s->x) + off;
    const int16_t* sy = (py < 6400 ? s->surf_y : s->y) + off;
    const int16_t* spl = s->plane + off;
    int bd = *best_d, bd2 = *best_d2, bi = *best_i;
    uint32_t i = 0;
    if (py < 6400) {
        const int16_t* spen = (toll_blocked ? s->pen_toll : s->pen_free) + off;
#if defined(__AVX2__)
        __m256i vpx = _mm256_set1_epi16((int16_t)px);
        __m256i vpy = _mm256_set1_epi16((int16_t)py);
        __m256i vpl = _mm256_set1_epi16((int16_t)plane);
        __m256i v24 = _mm256_set1_epi16(24);
        __m256i vlim = _mm256_set1_epi16((int16_t)(bd2 > 32767 ? 32767 : bd2));
        for (; i + 16u <= n; i += 16u) {
            __m256i dx = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(sx + i)), vpx));
            __m256i dy = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(sy + i)), vpy));
            __m256i cheb = _mm256_max_epi16(dx, dy);
            __m256i ppen = _mm256_andnot_si256(_mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i*)(spl + i)), vpl), v24);
            __m256i d = _mm256_add_epi16(cheb, _mm256_add_epi16(ppen, _mm256_loadu_si256((const __m256i*)(spen + i))));
            if (__builtin_expect(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vlim, d)) != 0, 0)) {
                int16_t tmp[16];
                _mm256_storeu_si256((__m256i*)tmp, d);
                for (int k = 0; k < 16; k++) {
                    int dk = tmp[k];
                    if (dk < bd) bd2 = bd, bd = dk, bi = (int)(off + i + (uint32_t)k);
                    else if (dk < bd2) bd2 = dk;
                }
                vlim = _mm256_set1_epi16((int16_t)(bd2 > 32767 ? 32767 : bd2));
            }
        }
#elif defined(__aarch64__)
        int16x8_t vpx = vdupq_n_s16((int16_t)px);
        int16x8_t vpy = vdupq_n_s16((int16_t)py);
        int16x8_t vpl = vdupq_n_s16((int16_t)plane);
        int16x8_t v24 = vdupq_n_s16(24);
        int16x8_t vlim = vdupq_n_s16((int16_t)(bd2 > 32767 ? 32767 : bd2));
        for (; i + 8u <= n; i += 8u) {
            int16x8_t dx = vabdq_s16(vld1q_s16(sx + i), vpx);
            int16x8_t dy = vabdq_s16(vld1q_s16(sy + i), vpy);
            int16x8_t cheb = vmaxq_s16(dx, dy);
            int16x8_t ppen = vreinterpretq_s16_u16(vbicq_u16(vreinterpretq_u16_s16(v24), vceqq_s16(vld1q_s16(spl + i), vpl)));
            int16x8_t d = vaddq_s16(cheb, vaddq_s16(ppen, vld1q_s16(spen + i)));
            if (__builtin_expect(vmaxvq_u16(vcltq_s16(d, vlim)) != 0, 0)) {
                int16_t tmp[8];
                vst1q_s16(tmp, d);
                for (int k = 0; k < 8; k++) {
                    int dk = tmp[k];
                    if (dk < bd) bd2 = bd, bd = dk, bi = (int)(off + i + (uint32_t)k);
                    else if (dk < bd2) bd2 = dk;
                }
                vlim = vdupq_n_s16((int16_t)(bd2 > 32767 ? 32767 : bd2));
            }
        }
#endif
        for (; i < n; i++) {
            int dx = sx[i] - px, dy = sy[i] - py;
            int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
            int d = (adx > ady ? adx : ady) + (spl[i] != plane ? 24 : 0) + spen[i];
            if (d < bd) bd2 = bd, bd = d, bi = (int)(off + i);
            else if (d < bd2) bd2 = d;
        }
    } else {
#if defined(__AVX2__)
        __m256i vpx = _mm256_set1_epi16((int16_t)px);
        __m256i vpy = _mm256_set1_epi16((int16_t)py);
        __m256i vpl = _mm256_set1_epi16((int16_t)plane);
        __m256i v24 = _mm256_set1_epi16(24);
        __m256i v6399 = _mm256_set1_epi16(6399);
        __m256i v257 = _mm256_set1_epi16(257);
        __m256i vinf = _mm256_set1_epi16(32767);
        __m256i vlim = _mm256_set1_epi16((int16_t)(bd2 > 32767 ? 32767 : bd2));
        for (; i + 16u <= n; i += 16u) {
            __m256i vy = _mm256_loadu_si256((const __m256i*)(sy + i));
            __m256i dx = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(sx + i)), vpx));
            __m256i dy = _mm256_abs_epi16(_mm256_sub_epi16(vy, vpy));
            __m256i cheb = _mm256_max_epi16(dx, dy);
            __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi16(vy, v6399), _mm256_cmpgt_epi16(v257, cheb));
            __m256i ppen = _mm256_andnot_si256(_mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i*)(spl + i)), vpl), v24);
            __m256i d = _mm256_blendv_epi8(vinf, _mm256_add_epi16(cheb, ppen), ok);
            if (__builtin_expect(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vlim, d)) != 0, 0)) {
                int16_t tmp[16];
                _mm256_storeu_si256((__m256i*)tmp, d);
                for (int k = 0; k < 16; k++) {
                    int dk = tmp[k];
                    if (dk < bd) bd2 = bd, bd = dk, bi = (int)(off + i + (uint32_t)k);
                    else if (dk < bd2) bd2 = dk;
                }
                vlim = _mm256_set1_epi16((int16_t)(bd2 > 32767 ? 32767 : bd2));
            }
        }
#elif defined(__aarch64__)
        int16x8_t vpx = vdupq_n_s16((int16_t)px);
        int16x8_t vpy = vdupq_n_s16((int16_t)py);
        int16x8_t vpl = vdupq_n_s16((int16_t)plane);
        int16x8_t v24 = vdupq_n_s16(24);
        int16x8_t v6399 = vdupq_n_s16(6399);
        int16x8_t v257 = vdupq_n_s16(257);
        int16x8_t vinf = vdupq_n_s16(32767);
        int16x8_t vlim = vdupq_n_s16((int16_t)(bd2 > 32767 ? 32767 : bd2));
        for (; i + 8u <= n; i += 8u) {
            int16x8_t vy = vld1q_s16(sy + i);
            int16x8_t dx = vabdq_s16(vld1q_s16(sx + i), vpx);
            int16x8_t dy = vabdq_s16(vy, vpy);
            int16x8_t cheb = vmaxq_s16(dx, dy);
            uint16x8_t ok = vandq_u16(vcgtq_s16(vy, v6399), vcltq_s16(cheb, v257));
            int16x8_t ppen = vreinterpretq_s16_u16(vbicq_u16(vreinterpretq_u16_s16(v24), vceqq_s16(vld1q_s16(spl + i), vpl)));
            int16x8_t d = vbslq_s16(ok, vaddq_s16(cheb, ppen), vinf);
            if (__builtin_expect(vmaxvq_u16(vcltq_s16(d, vlim)) != 0, 0)) {
                int16_t tmp[8];
                vst1q_s16(tmp, d);
                for (int k = 0; k < 8; k++) {
                    int dk = tmp[k];
                    if (dk < bd) bd2 = bd, bd = dk, bi = (int)(off + i + (uint32_t)k);
                    else if (dk < bd2) bd2 = dk;
                }
                vlim = vdupq_n_s16((int16_t)(bd2 > 32767 ? 32767 : bd2));
            }
        }
#endif
        for (; i < n; i++) {
            if (sy[i] < 6400) continue;
            int dx = sx[i] - px, dy = sy[i] - py;
            int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
            int cheb = adx > ady ? adx : ady;
            if (cheb > 256) continue;
            int d = cheb + (spl[i] != plane ? 24 : 0);
            if (d < bd) bd2 = bd, bd = d, bi = (int)(off + i);
            else if (d < bd2) bd2 = d;
        }
    }
    *best_d = bd;
    *best_d2 = bd2;
    *best_i = bi;
}

static inline void wobs_write_compass_soa_cached(const WobsStatic* st, WobsCompassCache* cache, int px, int py, uint8_t plane, int toll_blocked,
                                                 const WobsNavSoA* s, uint32_t off, uint16_t n, uint8_t* out) {
    uint8_t key = (uint8_t)((toll_blocked ? 1 : 0) | (py >= 6400 ? 2 : 0));
    if (wobs_compass_cache_hit(cache, px, py, plane, key)) {
        wobs_compass_encode(st, px, py, cache->tx, cache->ty, out);
        return;
    }
    int d1 = WOBS_COMPASS_NONE, d2 = WOBS_COMPASS_NONE, bi = -1;
    wobs_nav_soa_min2_slice(s, off, n, px, py, plane, toll_blocked, &d1, &d2, &bi);
    if (bi < 0) {
        if (py >= 6400 && s == &st->slayer_soa && st->under_exits_soa.n > 0) {
            int has_surf = 0;
            for (uint32_t j = 0; j < n; j++)
                if (s->y[off + j] < 6400) { has_surf = 1; break; }
            if (has_surf) {
                int ed1 = WOBS_COMPASS_NONE, ed2 = WOBS_COMPASS_NONE, ebi = -1;
                wobs_nav_soa_min2_slice(&st->under_exits_soa, 0, (uint16_t)st->under_exits_soa.n, px, py, plane, 0, &ed1, &ed2, &ebi);
                if (ebi >= 0) {
                    int16_t ex = st->under_exits_soa.x[ebi], ey = st->under_exits_soa.y[ebi];
                    wobs_compass_cache_set(cache, px, py, plane, key, ex, ey, ed1, ed2);
                    wobs_compass_encode(st, px, py, ex, ey, out);
                    return;
                }
            }
        }
        cache->valid = 0;
        out[0] = out[1] = out[2] = 0;
        return;
    }
    int16_t tx = py < 6400 ? s->surf_x[bi] : s->x[bi];
    int16_t ty = py < 6400 ? s->surf_y[bi] : s->y[bi];
    wobs_compass_cache_set(cache, px, py, plane, key, tx, ty, d1, d2);
    wobs_compass_encode(st, px, py, tx, ty, out);
}

/** Active skill job, including farming. Only queued production fills the eight detail bytes: counted/all, skill,
    product row lo/hi, log8 actions left, ticks to next x32, progress through the normal cycle, log8 scheduled ticks left.
    The product is the recipe choice, never the result of a future roll. */
static inline uint8_t wobs_write_job(const World* w, const WobsStatic* st, uint32_t agent, uint8_t* job) {
    const WorldAgent* a = &w->agents[agent];
    uint8_t active = 0;
    memset(job, 0, 8);
    for (int i = 0; i < a->queue_n; i++) {
        const WorldQueueEntry* q = &a->cold->queue[i];
        if (q->script == WSO_S_FARM_RAKE || q->script == WSO_S_FARM_HARVEST || q->script == WSO_S_FARM_DIG) active = 255;
        if (q->script != WSK_S_JOB) continue;
        const SkillRow* row = &SKILL_ROWS[(uint16_t)q->arg];
        uint32_t left = wsk_makeable(w, agent, row);
        if (!left) continue;
        uint32_t count = (uint32_t)q->arg >> 16;
        if (count != WSK_MAKE_ALL && count < left) left = count;
        uint32_t ticks = q->due > w->tick ? q->due - w->tick : 0;
        uint32_t cycle = wsk_job_cycle(row);
        job[0] = count == WSK_MAKE_ALL ? 255 : 128;
        job[1] = (uint8_t)((row->skill + 1) * (255 / OSRS_SKILL_COUNT));
        if (row->out_count) wobs_id(job + 2, (uint32_t)SKILL_IO[row->io_first + row->in_count].obj + 1);
        job[4] = wobs_log8_u64(st, left);
        job[5] = wobs_u8((int)ticks * 32);
        job[6] = ticks < cycle ? (uint8_t)((cycle - ticks) * 255 / cycle) : 0;
        job[7] = wobs_log8_u64(st, ticks + (uint64_t)(left - 1) * cycle);
        return 255;
    }
    return active;
}

static inline void wobs_write_self(const World* w, WobsWorld* o, uint32_t agent, uint64_t wealth, uint8_t* obs) {
    WobsAgent* oa = &o->agents[agent];
    const WorldAgent* a = &w->agents[agent];
    const WorldPlayer* p = &a->p;
    uint32_t area = o->agent_rec[agent].area;
    uint32_t qp = osrs_quest_points(a->quest);
    obs[WOBS_SELF_RUN_MISSING] = wobs_u8((100 - osrs_run_energy_percent(p->run_energy)) * 255 / 100);
    obs[WOBS_SELF_RUN_ON] = a->move_speed == WORLD_MOVE_RUN ? 255 : 0;
    obs[WOBS_SELF_SPEC_MISSING] = wobs_u8((100 - p->special_energy) * 255 / 100);
    obs[WOBS_SELF_COMBAT] = (uint8_t)(o->agent_rec[agent].combat - 3);
    int free_slots = osrs_obj_inv_free_slots(&a->inv);
    oa->inv_full_seen = free_slots == 0;
    obs[WOBS_SELF_USED_SLOTS] = (uint8_t)((OSRS_INVENTORY_SIZE - free_slots) * 9);
    obs[WOBS_SELF_DELAY] = a->delay_state == WORLD_DELAY_ACTIVE ? 255 : 0;
    obs[WOBS_SELF_MODAL] = a->modal == WORLD_MODAL_OFFICE ? WOBS_MODAL_OFFICE :
                           a->modal == WORLD_MODAL_GRAVE ? WOBS_MODAL_GRAVE : (uint8_t)(a->modal * WOBS_MODAL_SCALE);
    obs[WOBS_SELF_MESSAGE] = (uint8_t)(a->message * (256 / WORLD_MSG_COUNT));
    obs[WOBS_SELF_ECON_MESSAGE] = (uint8_t)(w->econ->agents[agent].message * 16);
    obs[WOBS_SELF_INTERACT] = (uint8_t)(a->ix.kind * 28);
    obs[WOBS_SELF_ROUTE] = wobs_u8((a->route_n - a->route_i) * 10);
    obs[WOBS_SELF_STEPS] = (uint8_t)(a->steps_taken * 127);
    assert(p->x >= WOBS_MAP_X0 && (p->x - WOBS_MAP_X0) >> 4 < 256 && p->y >= WOBS_MAP_Y0 && (p->y - WOBS_MAP_Y0) >> 6 < 256);
    obs[WOBS_SELF_X_COARSE] = (uint8_t)((p->x - WOBS_MAP_X0) >> 4);
    obs[WOBS_SELF_X_FINE] = (uint8_t)((p->x & 15) << 4);
    obs[WOBS_SELF_Y_COARSE] = (uint8_t)((p->y - WOBS_MAP_Y0) >> 6);
    obs[WOBS_SELF_Y_FINE] = (uint8_t)((p->y & 63) << 2);
    obs[WOBS_SELF_PLANE] = (uint8_t)(a->plane * 64);
    obs[WOBS_SELF_WILDY_LEVEL] = (uint8_t)(area & OSRS_WORLD_AREA_WILDY_LEVEL);
    obs[WOBS_SELF_WILDERNESS] = area & OSRS_WORLD_AREA_WILDERNESS ? 255 : 0;
    obs[WOBS_SELF_MULTI] = area & OSRS_WORLD_AREA_MULTI ? 255 : 0;
    obs[WOBS_SELF_ACTION_CLOCK] = a->action_delay >= w->tick ? 255 : 0;
    obs[WOBS_SELF_QP] = qp <= 1 ? 0 : qp >= 256 ? 255 : (uint8_t)(qp - 1);
    if (oa->fresh || wealth != oa->wealth_seen) oa->wealth_seen = wealth, oa->wealth_log8 = wobs_log8_u64(o->st, wealth);
    obs[WOBS_SELF_LOG_WEALTH] = oa->wealth_log8;
    const WorldGrave* g = &w->combat.graves[agent];
    if (!g->n) {
        obs[WOBS_SELF_GRAVE] = obs[WOBS_SELF_GRAVE_DX] = obs[WOBS_SELF_GRAVE_DY] = obs[WOBS_SELF_GRAVE_TICKS] = 0;
        obs[WOBS_SELF_GRAVE_VALUE] = wobs_log8_u64(o->st, g->value);
        memset(obs + WOBS_EXT_GRAVE_COMPASS, 0, 3);
    } else {
        int gx = (int)osrs_world_tile_x(g->tile), gy = (int)osrs_world_tile_y(g->tile);
        int gdx = gx - p->x, gdy = gy - p->y;
        obs[WOBS_SELF_GRAVE] = osrs_world_tile_plane(g->tile) == a->plane ? 255 : 128;
        obs[WOBS_SELF_GRAVE_DX] = (uint8_t)(gdx < -127 ? 1 : gdx > 127 ? 255 : gdx + 128);
        obs[WOBS_SELF_GRAVE_DY] = (uint8_t)(gdy < -127 ? 1 : gdy > 127 ? 255 : gdy + 128);
        obs[WOBS_SELF_GRAVE_TICKS] = wobs_u8((int)((g->expire_tick - w->tick) * 255 / WORLD_GRAVE_TICKS));
        obs[WOBS_SELF_GRAVE_VALUE] = wobs_log8_u64(o->st, g->value);
        wobs_compass_encode(o->st, p->x, p->y, gx, gy, obs + WOBS_EXT_GRAVE_COMPASS);
    }
    obs[WOBS_SELF_OFFICE_VALUE] = wobs_log8_u64(o->st, w->combat.offices[agent].value);
    const WorldCombatAgent* c = &a->c;
    obs[WOBS_SELF_TOXIN] = (uint8_t)(c->toxin == WORLD_TOXIN_VENOM ? 128 + 6 * osrs_venom_damage(c->toxin_level)
                                     : c->toxin                    ? 6 * osrs_poison_damage(c->toxin_level)
                                                                   : 0);
    obs[WOBS_SELF_TOXIN_TICKS] = (uint8_t)(c->toxin && c->q->toxin_tick > w->tick ? (c->q->toxin_tick - w->tick) * 8 : 0);
    obs[WOBS_SELF_TELEBLOCK] = (uint8_t)(world_teleblocked(a, w->tick) ? (c->teleblock_end - WORLD_TELE_BLOCK_IMMUNE - w->tick + 1) / 2 : 0);
    obs[WOBS_SELF_HOME_CHANNEL] = wso_queued(a, WSO_S_HOME_STAGE) ? 255 : 0;
    if (a->home_landed != WORLD_NONE32 && w->tick < a->home_landed + SKILL_HOME_TELEPORT_COOLDOWN) {
        uint32_t rem = a->home_landed + SKILL_HOME_TELEPORT_COOLDOWN - w->tick;
        obs[WOBS_SELF_HOME_COOLDOWN] = wobs_u8((int)((rem * 255u + SKILL_HOME_TELEPORT_COOLDOWN - 1u) / SKILL_HOME_TELEPORT_COOLDOWN));
    } else {
        obs[WOBS_SELF_HOME_COOLDOWN] = 0;
    }
    obs[WOBS_SELF_FOOD_TIMER] = wobs_u8(p->food_timer * 64);
    obs[WOBS_SELF_POTION_TIMER] = wobs_u8(p->potion_timer * 64);
    obs[WOBS_SELF_FROZEN] = a->frozen_until > w->tick ? wobs_u8((int)((a->frozen_until - w->tick) * 8u)) : 0;
    obs[WOBS_SELF_ATTACK_TIMER] = a->action_delay > w->tick ? wobs_u8((int)((a->action_delay - w->tick) * 32u)) : 0;
    if (a->route_i < a->route_n) {
        int rdx = (int)a->route_xy[a->route_n - 1][0] - p->x, rdy = (int)a->route_xy[a->route_n - 1][1] - p->y;
        obs[WOBS_SELF_ROUTE_DX] = (uint8_t)(rdx < -127 ? 1 : rdx > 127 ? 255 : rdx + 128);
        obs[WOBS_SELF_ROUTE_DY] = (uint8_t)(rdy < -127 ? 1 : rdy > 127 ? 255 : rdy + 128);
    } else {
        obs[WOBS_SELF_ROUTE_DX] = obs[WOBS_SELF_ROUTE_DY] = 0;
    }
    const WorldBank* bank = &w->econ->banks[agent];
    obs[WOBS_SELF_BANK_LOG_COINS] = wobs_log8_u64(o->st, we_bank_cash(bank));
    obs[WOBS_SELF_BANK_USED] = bank->used ? wobs_u8((int)(((uint32_t)bank->used * 255u + WB_CAPACITY - 1u) / WB_CAPACITY)) : 0;
    /* Extended scalars follow the quest slots: modal one-hot, multi-scale pos, flags. */
    memset(obs + WOBS_EXT_MODAL, 0, WORLD_MODAL_LOCK);
    if (a->modal >= 1 && a->modal <= WORLD_MODAL_LOCK) obs[WOBS_EXT_MODAL + a->modal - 1] = 255;
    uint8_t* ep = obs + WOBS_EXT_POS;
    ep[0] = (uint8_t)(((p->x - WOBS_MAP_X0) >> 2) & 0xFF);
    ep[1] = (uint8_t)(((p->y - WOBS_MAP_Y0) >> 2) & 0xFF);
    ep[2] = wobs_u8((p->x - WOBS_MAP_X0) * 255 / 3264);
    ep[3] = wobs_u8((p->y - WOBS_MAP_Y0) * 255 / 11392);
    ep[4] = p->y >= 6400 ? 255 : 0;
    ep[5] = (uint8_t)((p->x & 63) * 4);
    ep[6] = (uint8_t)((p->y & 63) * 4);
    ep[7] = (w->con && wcn_house_of(w->s, (uint32_t)p->x, (uint32_t)p->y) == (int)agent) ? 255 : 0;
    uint8_t* ef = obs + WOBS_EXT_FLAGS;
    ef[0] = (w->con && wcn_owns_house(w, agent)) ? 255 : 0;
    ef[1] = (w->con && w->con->agents[agent].build) ? 255 : 0;
}

/** Skill and quest blocks, rewritten when an xp total, a current level or a quest var moved: the skills whose xp, current or base
    level differ from their last write, and every quest. */
static inline void wobs_write_account(const WobsStatic* st, WobsAgent* oa, const WorldAgent* a, uint8_t* obs) {
    if (!oa->fresh && oa->xp_rev_seen == a->p.xp_rev && !memcmp(oa->cur_seen, a->p.current, sizeof(oa->cur_seen)) &&
        oa->quest_seen == a->quest->rev)
        return;
    int q_chg = oa->quest_seen != a->quest->rev;
    int lvl_chg = q_chg;
    int q_start_chg = q_chg;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) {
        if (!oa->fresh && oa->xp_seen[s] == a->p.xp_tenths[s] && oa->cur_seen[s] == a->p.current[s] && oa->base_seen[s] == a->p.base[s]) continue;
        int base_diff = oa->base_seen[s] != a->p.base[s];
        int cur_diff = oa->cur_seen[s] != a->p.current[s];
        lvl_chg |= base_diff || cur_diff;
        if (cur_diff && ((st->book_skill_mask >> s) & 1u)) oa->book_stale = 1;
        if (base_diff || (cur_diff && ((st->quest_boost_skill_mask >> s) & 1u))) q_start_chg = 1;
        uint8_t* k = obs + WOBS_SKILLS + WOBS_SKILL_BYTES * s;
        k[0] = (uint8_t)(a->p.base[s] - (s == OSRS_SKILL_HITPOINTS ? 10 : 1));
        k[1] = wobs_u8(a->p.current[s] - a->p.base[s]);
        k[2] = wobs_u8(a->p.base[s] - a->p.current[s]);
        k[3] = wobs_xp_frac(a->p.xp_tenths[s]);
    }
    if (lvl_chg) oa->inv_mask_stale = oa->loc_mask_stale = oa->loc_obs_stale = oa->gather_mask_stale = oa->nav_dyn_dirty = oa->consume_skill_dirty = 1;
    if (q_chg) oa->book_stale = 1;
    memcpy(oa->xp_seen, a->p.xp_tenths, sizeof(oa->xp_seen));
    memcpy(oa->cur_seen, a->p.current, sizeof(oa->cur_seen));
    memcpy(oa->base_seen, a->p.base, sizeof(oa->base_seen));
    oa->xp_rev_seen = a->p.xp_rev;
    oa->quest_seen = a->quest->rev;
    if (oa->fresh || q_start_chg) {
        oa->q_active[0] = oa->q_active[1] = oa->q_active[2] = 0;
        oa->q_startable[0] = oa->q_startable[1] = oa->q_startable[2] = 0;
        int cb = world_combat_level(&a->p);
        for (int q = 0; q < OSRS_QUEST_CONTENT_COUNT; q++) {
            int qid = OSRS_QUEST_CONTENT_QUESTS[q];
            const OsrsQuestDef* d = &OSRS_QUEST_DEFS[qid];
            OsrsQuestStatus qst = osrs_quest_status(a->quest, qid);
            if (oa->fresh || q_chg) {
                uint64_t p = osrs_quest_var_get(a->quest, d->progress), u = d->unstartedstate, e = d->endstate;
                obs[WOBS_QUEST_AT + OSRS_QUEST_CONTENT_SLOTS[q]] =
                    (uint8_t)(qst == OSRS_QUEST_DONE ? 255 : qst == OSRS_QUEST_NOT_STARTED ? 0 : 32 + 223 * (p - u - 1) / (e - u - 1));
            }
            if (qst == OSRS_QUEST_IN_PROGRESS) oa->q_active[q >> 6] |= 1ull << (q & 63);
            else if (qst == OSRS_QUEST_NOT_STARTED && osrs_quest_can_start(qid, a->p.base, a->p.current, cb, a->quest) == OSRS_QUEST_START_OK)
                oa->q_startable[q >> 6] |= 1ull << (q & 63);
        }
    }
}

static inline int wobs_equip_req_met(const WorldAgent* a, uint16_t obj) {
    const OsrsObjEquip* e = osrs_obj_equip(obj);
    if (!e) return 0;
    for (int r = 0; r < 2; r++)
        if (e->req_skill[r] != 0xFF && a->p.base[e->req_skill[r]] < e->req_level[r]) return 0;
    int unlock = world_wear_unlock(obj);
    if (unlock >= 0 && !osrs_quest_gate_open(a->quest, OSRS_QUEST_UNLOCK_GATES[unlock])) return 0;
    if (osrs_obj_equip_two_handed(e) && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE &&
        a->worn.obj[OSRS_WEARPOS_LEFT_HAND] != OSRS_OBJ_NONE && osrs_obj_inv_free_slots(&a->inv) == 0)
        return 0;
    return 1;
}

static inline int wobs_unequip_fits(const WorldAgent* a, int s, int free_slots) {
    uint8_t wp = WORLD_GEAR_WEARPOS[s];
    uint16_t obj = a->worn.obj[wp];
    if (obj == OSRS_OBJ_NONE) return 0;
    if (free_slots > 0) return 1;
    if (!a->worn.vars[wp] && osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
        uint32_t held = osrs_obj_inv_count(&a->inv, obj);
        return held > 0 && held <= OSRS_OBJ_STACK_LIMIT - a->worn.count[wp];
    }
    return 0;
}

static inline int wobs_potion_effect_needed(const WorldAgent* a, uint8_t eff_idx, int combat_ok, uint32_t tick) {
    const OsrsPotionEffect* e = &OSRS_POTION_EFFECTS[eff_idx];
    const uint32_t COMBAT_BOOST_MASK = (1u << OSRS_SKILL_ATTACK) | (1u << OSRS_SKILL_DEFENCE) | (1u << OSRS_SKILL_STRENGTH) |
                                       (1u << OSRS_SKILL_RANGED) | (1u << OSRS_SKILL_MAGIC);
    switch (e->kind) {
        case OSRS_POTION_NO_WORLD_EFFECT:
        case OSRS_POTION_DRAIN: return 0;
        case OSRS_POTION_RESTORE:
            for (uint32_t m = e->skills; m; m &= m - 1) {
                int s = __builtin_ctz(m);
                if (s < OSRS_SKILL_COUNT && a->p.current[s] < a->p.base[s]) return 1;
            }
            return 0;
        case OSRS_POTION_BOOST:
            if ((e->skills & ~COMBAT_BOOST_MASK) == 0 && !combat_ok) return 0;
            for (uint32_t m = e->skills; m; m &= m - 1) {
                int s = __builtin_ctz(m);
                if (s < OSRS_SKILL_COUNT) {
                    int boost = (int)e->base + (int)a->p.base[s] * (int)e->percent / 100;
                    int thresh = boost >= 2 ? a->p.base[s] + boost / 2 : a->p.base[s] + 1;
                    if (a->p.current[s] < thresh) return 1;
                }
            }
            return 0;
        case OSRS_POTION_POISON_CURE:
            return a->c.toxin != WORLD_TOXIN_NONE ||
                   (combat_ok && e->poison_ticks > 0 && a->c.q->poison_immune_until <= tick);
        case OSRS_POTION_VENOM_CURE:
            return a->c.toxin != WORLD_TOXIN_NONE ||
                   (combat_ok && ((e->venom_ticks > 0 && a->c.q->venom_immune_until <= tick) ||
                                  (e->poison_ticks > 0 && a->c.q->poison_immune_until <= tick)));
        case OSRS_POTION_DISEASE_CURE: return a->c.disease_level > 0;
        case OSRS_POTION_RUN_ENERGY: return a->p.run_energy < OSRS_RUN_ENERGY_FULL;
        case OSRS_POTION_SARADOMIN_BREW:
            return combat_ok || a->p.current[OSRS_SKILL_HITPOINTS] < a->p.base[OSRS_SKILL_HITPOINTS];
        case OSRS_POTION_ANTIFIRE: {
            if (!combat_ok) return 0;
            uint32_t until = e->base ? a->c.q->super_antifire_until
                                     : (a->c.q->super_antifire_until > a->c.q->antifire_until ? a->c.q->super_antifire_until : a->c.q->antifire_until);
            uint32_t rem = until > tick ? until - tick : 0u;
            return rem <= (uint32_t)(e->stamina_ticks / 2);
        }
        case OSRS_POTION_DIVINE:
            return a->p.current[OSRS_SKILL_HITPOINTS] > e->damage && e->sub[0] != 0xFF &&
                   wobs_potion_effect_needed(a, e->sub[0], combat_ok, tick);
        case OSRS_POTION_COMPOUND:
            return (e->sub[0] != 0xFF && wobs_potion_effect_needed(a, e->sub[0], combat_ok, tick)) ||
                   (e->sub[1] != 0xFF && wobs_potion_effect_needed(a, e->sub[1], combat_ok, tick)) ||
                   (e->disease_ticks && a->c.disease_level > 0) ||
                   (e->stamina_ticks && a->p.run_energy < OSRS_RUN_ENERGY_FULL);
    }
    return 1;
}

static inline int wobs_consume_ok_ex(const WorldAgent* a, const OsrsConsumable* c, int in_wildy, int combat_ok, uint32_t tick) {
    if (!c) return 1;
    if ((c->flags & OSRS_CONSUMABLE_WILDERNESS_ONLY) && !in_wildy) return 0;
    if (!world_consume_ready(&a->p, c->kind)) return 0;
    int heal_ok = c->heal > 0 && ((c->flags & OSRS_CONSUMABLE_OVERHEAL) ||
                                  a->p.current[OSRS_SKILL_HITPOINTS] < a->p.base[OSRS_SKILL_HITPOINTS]);
    if (c->effect == 0xFF) return heal_ok || c->heal == 0;
    return heal_ok || wobs_potion_effect_needed(a, c->effect, combat_ok, tick);
}

static inline int wobs_consume_ok(const WorldAgent* a, uint16_t obj, int in_wildy) {
    return wobs_consume_ok_ex(a, world_consumable(obj), in_wildy, 0, 0);
}

static inline uint8_t wobs_inv_ops_live(const WobsStatic* st, const WorldAgent* a, uint16_t obj, int herblore_open) {
    uint8_t m = st->inv_mask[obj];
    uint8_t hlv = st->herb_clean_level[obj];
    if (hlv && (!herblore_open || a->p.current[OSRS_SKILL_HERBLORE] < hlv)) m &= (uint8_t)~1u;
    if (obj == WE_OBJ_COINS) {
        int dop = wobs_iop_with(obj, WORLD_ENV_OBJ_VERB_DROP);
        if (dop) m &= (uint8_t)~(1u << (dop - 1));
    }
    return m;
}

static inline void wobs_clear_item_masks(uint8_t* mask) {
    memset(mask + WMASK_INV, 0, WMASK_SIDE - WMASK_INV);
    mask[WMASK_INV] = mask[WMASK_EQUIP] = mask[WMASK_EAT] = mask[WMASK_DRINK] = 1;
}

/** Inventory and worn records, the coins scalar, and the INV/EQUIP masks without a selection (Use written by wobs_write_inv_use,
    EAT/DRINK by wobs_write_consume): rewritten when either container changed or the selection, delay, modal or skill/quest state changed. */
static inline int wobs_write_items(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, uint8_t* obs, uint8_t* mask, int* inv_chg_out,
                                   int* worn_chg_out) {
    const WobsStatic* st = o->st;
    const WorldAgent* a = &w->agents[agent];
    uint16_t ucd_mask = 0;
    if (__builtin_expect(oa->unequip_cd_active, 0)) {
        for (int s = 0; s < WOBS_WORN; s++) ucd_mask |= (uint16_t)((w->tick < oa->unequip_cd[s]) << s);
        if (!ucd_mask) oa->unequip_cd_active = 0;
    }
    int redraw = oa->fresh || oa->inv_mask_stale || ucd_mask != oa->unequip_cd_mask_seen ||
                 (oa->sel_key_drawn && oa->sel == WOBS_SEL_NONE) || (oa->delay_drawn && a->delay_state != WORLD_DELAY_ACTIVE) ||
                 (oa->modal_drawn && a->modal == WORLD_MODAL_NONE);
    int inv_chg = oa->inv_seen.rev != a->inv.rev;
    int worn_chg = oa->worn_rev_seen != a->worn.rev;
    *inv_chg_out = inv_chg;
    *worn_chg_out = worn_chg;
    if (!redraw && !inv_chg && !worn_chg) return 0;
    oa->inv_mask_stale = 0;
    oa->unequip_cd_mask_seen = ucd_mask;
    if (oa->fresh || inv_chg || worn_chg) oa->book_stale = oa->gather_mask_stale = 1;
    if (inv_chg || worn_chg) oa->loc_mask_stale = 1;
    if (redraw) wobs_clear_item_masks(mask);
    if (redraw || inv_chg) {
        const OsrsObjInventory* inv = &a->inv;
        OsrsObjInventory* seen = &oa->inv_seen;
        int herblore_open = world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_HERBLORE);
        uint16_t facilities = 0;
        uint32_t consume = 0, traps = 0, coins = 0;
        int has_tinder = 0, has_log = 0, coins_chg = redraw;
        for (int i = 0; i < WOBS_INV; i++) {
            uint16_t obj = inv->obj[i];
            /* Aggregate all slots, but only rewrite changed records on a revision bump. */
            if (obj != OSRS_OBJ_NONE) {
                facilities |= st->obj_fac_mask[obj];
                if (st->inv_mask[obj] >> (WOBS_OPS + 1) || toa_is_supply_item(obj)) consume |= 1u << i;
                if (wht_trap_kind(obj) >= 0) traps |= 1u << i;
                has_tinder |= obj == 590u;
                has_log |= st->is_fm_log[obj];
                if (obj == WORLD_ENV_COINS) coins += inv->count[i];
            }
            if (!redraw && obj == seen->obj[i] && inv->count[i] == seen->count[i] && inv->vars[i] == seen->vars[i]) continue;
            if (!coins_chg) coins_chg = obj == WORLD_ENV_COINS || seen->obj[i] == WORLD_ENV_COINS;
            seen->obj[i] = obj, seen->count[i] = inv->count[i], seen->vars[i] = inv->vars[i];
            uint8_t* r = obs + WOBS_INV_AT + i * WOBS_INV_BYTES;
            uint8_t* ops = mask + WMASK_INV + 1 + i * WOBS_OPS;
            if (obj == OSRS_OBJ_NONE) {
                r[0] = r[1] = r[2] = r[4] = 0; /* Selection owns byte 3. */
                if (!redraw) {
                    memset(ops, 0, WOBS_OPS);
                    mask[WMASK_INV + WACT_INV_USE + i] = 0;
                    mask[WMASK_EQUIP + 1 + i] = mask[WMASK_EAT + 1 + i] = mask[WMASK_DRINK + 1 + i] = 0;
                }
                continue;
            }
            wobs_id(r, (uint32_t)obj + 1);
            r[2] = wobs_qty8_fast(st, inv->count[i]);
            r[4] = st->charged[obj] ? wobs_qty8_fast(st, world_obj_shown_charges(obj, inv->vars[i])) : 0;
            uint8_t m = wobs_inv_ops_live(st, a, obj, herblore_open);
            wobs_put_ops(st, ops, m);
            mask[WMASK_EQUIP + 1 + i] = (uint8_t)((m >> WOBS_OPS & 1) && wobs_equip_req_met(a, obj));
        }
        seen->rev = inv->rev;
        oa->inv_fac_mask = facilities;
        oa->inv_consume_bits = consume;
        oa->inv_trap_bits = traps;
        oa->has_fm_pair = (uint8_t)(has_tinder && has_log);
        if (coins_chg) {
            obs[WOBS_SELF_LOG_COINS] = wobs_log8_u64(st, coins);
            if (oa->coins_10_seen != (coins >= 10u)) oa->loc_mask_stale = 1;
            oa->coins_10_seen = coins >= 10u;
        }
    }

    /* Inventory changes alone refresh worn quantities and Remove eligibility. */
    int refresh_worn = redraw || worn_chg;
    if (refresh_worn) oa->worn_op_recs = 0;
    for (int s = 0; s < WOBS_WORN; s++) {
        uint8_t wp = WORLD_GEAR_WEARPOS[s];
        uint16_t obj = a->worn.obj[wp];
        uint8_t* r = obs + WOBS_WORN_AT + s * WOBS_WORN_BYTES;
        mask[WMASK_EQUIP + WACT_SLOT + s] = (uint8_t)(!(ucd_mask >> s & 1) && wobs_unequip_fits(a, s, !oa->inv_full_seen));
        if (obj != OSRS_OBJ_NONE) r[2] = wobs_qty8_fast(st, a->worn.count[wp]);
        if (!refresh_worn) continue;
        if (obj == OSRS_OBJ_NONE) {
            memset(r, 0, WOBS_WORN_BYTES);
        } else {
            wobs_id(r, (uint32_t)obj + 1);
            r[3] = st->charged[obj] ? wobs_qty8_fast(st, world_obj_shown_charges(obj, a->worn.vars[wp])) : 0;
        }
        if (obj != OSRS_OBJ_NONE && st->worn_ops[obj]) oa->worn_op_recs |= (uint16_t)(1u << s);
        else if (!redraw) memset(mask + WMASK_EQUIP + WACT_WORN_OP + s * WOBS_WORN_OPS, 0, WOBS_WORN_OPS);
    }
    oa->worn_rev_seen = a->worn.rev;
    return 1;
}

/** The worn op classes of the worn records whose obj has worn ops, every tick: the owned ops that may be clicked now. */
static inline void wobs_write_worn_ops(const World* w, const WobsWorld* o, const WobsAgent* oa, uint32_t agent, uint8_t* mask) {
    for (uint32_t b = oa->worn_op_recs; b; b &= b - 1) {
        int s = __builtin_ctz(b);
        uint16_t obj = world_agent_worn_obj(&w->agents[agent], s);
        uint64_t v = o->st->byte_bits[o->st->worn_ops[obj] & wso_jewel_worn_now(w, agent, obj, o->agent_rec[agent].area)] & 0x0101010101010101ull;
        memcpy(mask + WMASK_EQUIP + WACT_WORN_OP + s * WOBS_WORN_OPS, &v, WOBS_WORN_OPS);
    }
}

static inline int wobs_tile_reach(const WobsAgent* oa, int zx0, int zy0, int x, int y) {
    int izx = (x >> 3) - zx0, izy = (y >> 3) - zy0;
    if ((unsigned)izx >= WOBS_TERRAIN_SPAN || (unsigned)izy >= WOBS_TERRAIN_SPAN) return 1;
    return (int)(oa->reach[izx * WOBS_TERRAIN_SPAN + izy] >> (((x & 7) << 3) | (y & 7)) & 1);
}

static inline int wobs_loc_reachable(const World* w, const WobsAgent* oa, const WobsLoc* l, int zx0, int zy0) {
    if (!oa->reach_map) return 1;
    uint32_t src = (uint32_t)((oa->reach_key >> 32) & 0x7FFFFFFFu);
    if (src) {
        uint32_t rcomp = oa->reach_map == &w->reach->baked ? l->reach_comp : l->reach_comp_strip;
        if (rcomp != 0xFFFFFFFFu) {
            if (!oa->terrain_ov_mask) return rcomp == src;
            uint32_t zone = world_tile_zone(w->s, l->tile);
            if (!w->region_overlays[zone >> 6] || ((l->flags & WOBS_LOC_SINGLE_ZONE) && !world_overlay_find(w, zone)))
                return rcomp == src;
        }
    }
    const OsrsWorldLocDef* d = &w->s->loc_defs[l->def];
    uint8_t shape = l->shape_angle >> 2, angle = l->shape_angle & 3;
    int lx = (int)osrs_world_tile_x(l->tile), ly = (int)osrs_world_tile_y(l->tile);
    uint32_t plane = osrs_world_tile_plane(l->tile);
    int tw = (angle & 1) ? d->size_y : d->size_x, th = (angle & 1) ? d->size_x : d->size_y;
    OsrsLocReach reach = {(int8_t)shape, angle, d->size_x, d->size_y, d->block_access};
    for (int x = lx - 1; x <= lx + tw; x++)
        for (int y = ly - 1; y <= ly + th; y++) {
            if (!wobs_tile_reach(oa, zx0, zy0, x, y)) continue;
            if (osrs_reach_size1(world_flags(w, (uint32_t)x, (uint32_t)y, plane), x, y, lx, ly, &reach)) return 1;
        }
    if (!(l->src & WORLD_LOC_DELTA_BIT)) {
        const OsrsWorldLoc* p = &w->s->locs[l->src];
        for (uint32_t e = p->edge_first; e < (uint32_t)p->edge_first + p->edge_count; e++) {
            const OsrsWorldEdge* g = &w->s->edges[e];
            if (world_traverse_candidate(g) && osrs_world_tile_plane(g->origin) == plane &&
                wobs_tile_reach(oa, zx0, zy0, (int)osrs_world_tile_x(g->origin), (int)osrs_world_tile_y(g->origin)))
                return 1;
        }
    }
    return 0;
}

static inline int wobs_loc_reach_cached(const World* w, WobsAgent* oa, int k, int zx0, int zy0) {
    uint32_t bit = 1u << k;
    if (oa->loc_reach_known & bit) return (oa->loc_reach_val & bit) != 0;
    int r = wobs_loc_reachable(w, oa, &oa->loc[k], zx0, zy0);
    oa->loc_reach_known |= bit;
    if (r) oa->loc_reach_val |= bit;
    return r;
}

static inline int wobs_loc_lumbridge_locked(const World* w, uint32_t agent, uint16_t shown) {
    return (w->skill->ix->def_facility[shown] & SKILL_FACILITY_RANGE_LUMBRIDGE) &&
           !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_COOKS_RANGE);
}

static inline int wobs_fac_obj_ok(const World* w, uint32_t agent, uint16_t obj, uint16_t fac) {
    const WskIndex* ix = w->skill->ix;
    for (uint32_t i = wsk_lower_bound(ix->uses, ix->use_n, (uint64_t)obj << 32); i < ix->use_n && ix->uses[i] >> 32 == obj; i++) {
        int r = (int)(uint32_t)ix->uses[i];
        if ((SKILL_ROWS[r].facility_mask & fac) && wsk_refusal(w, agent, r, fac) == WORLD_MSG_NONE) return 1;
    }
    return 0;
}

static inline int wobs_fac_has_input(const World* w, const WobsStatic* st, uint32_t agent, uint16_t fac) {
    const OsrsObjInventory* inv = &w->agents[agent].inv;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        uint16_t obj = inv->obj[s];
        if (obj == OSRS_OBJ_NONE || !(st->obj_fac_mask[obj] & fac)) continue;
        if (wobs_fac_obj_ok(w, agent, obj, fac)) return 1;
    }
    return 0;
}

static inline void wobs_sync_gather_mask(const WobsStatic* st, WobsAgent* oa, const WorldAgent* a) {
    uint64_t held = 0;
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
        uint16_t o = a->inv.obj[i];
        if (o != OSRS_OBJ_NONE) held |= st->obj_tool_groups[o];
    }
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        uint16_t o = a->worn.obj[s];
        if (o != OSRS_OBJ_NONE) held |= st->obj_tool_groups[o];
    }
    uint64_t ok = 0;
    for (uint8_t gid = 0; gid < st->n_gather_rows; gid++) {
        const SkillRow* grow = &SKILL_ROWS[st->gather_rows[gid]];
        int lv = a->p.current[grow->skill];
        if (lv < grow->level) continue;
        int req_ok = 1;
        for (int q = 0; q < grow->req_count; q++)
            if (!(held >> SKILL_REQS[grow->req_first + q] & 1)) { req_ok = 0; break; }
        if (!req_ok) continue;
        if (grow->tier_count) {
            int tier_ok = 0;
            for (int t = 0; t < grow->tier_count; t++) {
                const SkillTier* ti = &SKILL_TIERS[grow->tier_first + t];
                if ((ti->cond & ~SKILL_TIER_TOOL) || lv < ti->level) continue;
                if (!(ti->cond & SKILL_TIER_TOOL) || (held >> ti->group & 1)) { tier_ok = 1; break; }
            }
            if (!tier_ok) continue;
        }
        ok |= 1ull << gid;
    }
    oa->gather_ok_mask = ok;
    oa->gather_mask_stale = 0;
}

static inline int wobs_farm_op_ok(const World* w, uint32_t agent, const WobsLoc* l) {
    const WfmWorld* fm = w->skill->other->farm;
    uint32_t p = wfm_patch_of_src(fm->ix, l->src);
    if (p == WORLD_NONE32) return 0;
    WfmPatch pt = wfm_peek(w, fm, agent, p);
    uint8_t ptype = fm->ix->patches[p].type;
    switch ((WfmState)pt.state) {
        case WFM_WEEDS: return pt.weeds && w_has_obj(&w->agents[agent], SKILL_FARM_RAKE);
        case WFM_DEAD: return w_has_obj(&w->agents[agent], SKILL_FARM_SPADE);
        case WFM_DISEASED:
            return wfm_tree_like(ptype) ? (w_has_obj(&w->agents[agent], SKILL_FARM_SECATEURS) || w_has_obj(&w->agents[agent], SKILL_FARM_MAGIC_SECATEURS))
                                        : w_has_obj(&w->agents[agent], SKILL_FARM_PLANT_CURE);
        case WFM_GROWN: {
            const SkillCrop* c = &SKILL_CROP[pt.crop - 1];
            if (c->check_xp_tenths && !(pt.flags & WFM_F_CHECKED)) return 1;
            if (c->yield == SKILL_YIELD_CHECK || (c->yield == SKILL_YIELD_REGROW && !pt.count)) return 0;
            if ((c->patch == SKILL_PATCH_ALLOTMENT || c->patch == SKILL_PATCH_HOPS) && !w_has_obj(&w->agents[agent], SKILL_FARM_SPADE)) return 0;
            return osrs_obj_inv_free_slots(&w->agents[agent].inv) > 0 ||
                   (osrs_obj_has(c->crop_obj, OSRS_OBJ_STACKABLE) && w_inv_count(w, agent, c->crop_obj) > 0);
        }
        case WFM_GROWING: return 0;
    }
    return 0;
}

static inline int wobs_farm_use_ok(const World* w, uint32_t agent, const WobsLoc* l, uint16_t use) {
    const WfmWorld* fm = w->skill->other->farm;
    uint32_t p = wfm_patch_of_src(fm->ix, l->src);
    if (p == WORLD_NONE32) return 0;
    uint8_t ptype = fm->ix->patches[p].type;
    WfmPatch pt = wfm_peek(w, fm, agent, p);
    int empty = pt.state == WFM_WEEDS && !pt.weeds;
    int r = wfm_plant_row(ptype, use);
    if (r >= 0) {
        const SkillRow* row = &SKILL_ROWS[r];
        return empty && w->agents[agent].p.current[OSRS_SKILL_FARMING] >= row->level && wsk_tools_held(w, agent, row) &&
               w_inv_count(w, agent, use) >= SKILL_IO[row->io_first].qty_min;
    }
    int compost = wfm_compost_of(use);
    if (compost >= 0) return wfm_compost_ok(&pt, compost);
    if (use == SKILL_FARM_PLANT_CURE || use == SKILL_FARM_SECATEURS || use == SKILL_FARM_MAGIC_SECATEURS) {
        int prune = use == SKILL_FARM_SECATEURS || use == SKILL_FARM_MAGIC_SECATEURS;
        return pt.state == WFM_DISEASED && prune == wfm_tree_like(ptype);
    }
    if (use >= SKILL_FARM_WATERING_CAN_1 && use <= SKILL_FARM_WATERING_CAN_8)
        return wfm_waterable(ptype) && pt.state == WFM_GROWING && !(pt.flags & WFM_F_WATERED);
    if (use == SKILL_FARM_RAKE) return pt.state == WFM_WEEDS && pt.weeds > 0;
    if (use == SKILL_FARM_SPADE) return !empty && pt.state != WFM_WEEDS;
    return 0;
}

static inline uint8_t wobs_loc_ops_live(const World* w, const WobsStatic* st, WobsAgent* oa, uint32_t agent, int k, int zx0, int zy0) {
    const WobsLoc* l = &oa->loc[k];
    uint8_t bits = l->owned;
    uint8_t lf = l->live_flags;
    if (lf) {
        const WorldAgent* a = &w->agents[agent];
        if (lf & WOBS_LF_RUINS) {
            uint8_t ri = w->skill->other->ix->def_ruins[l->def];
            if (wso_ruins_tiara_ok(SKILL_RUINS[ri].talisman, a->worn.obj[OSRS_WEARPOS_HAT])) bits |= 1u;
            else bits &= (uint8_t)~1u;
        }
        if (!bits) return 0;
        const OsrsWorldStatic* s = w->s;
        if (lf & WOBS_LF_SPECIAL_CID) {
            uint32_t cid = s->loc_def_cache_id[l->def];
            if ((cid == 134u || cid == 135u) && a->p.y >= 3354) return 0;
            if (cid == 29495u || cid == 29560u) {
                uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
                if ((wpn != 772u && wpn != 9084u) || !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_FAIRY_RINGS)) return 0;
            }
            if ((cid == 44598u || cid == 44599u) && (bits & 8u) &&
                osrs_quest_status(a->quest, OSRS_QUEST_PRINCEALIRESCUE) != OSRS_QUEST_DONE &&
                osrs_obj_inv_count(&a->inv, WORLD_ENV_COINS) < 10u)
                bits &= (uint8_t)~8u;
            if (w->con && l->def == w->con->ix->portal_def && !wcn_owns_house(w, agent)) bits &= (uint8_t)~6u;
            uint8_t pi = w->skill->other->ix->def_pray[l->def];
            if (pi != 0xFF && a->p.current[OSRS_SKILL_PRAYER] >= a->p.base[OSRS_SKILL_PRAYER] + SKILL_PRAY_AT[pi].boost) {
                uint8_t pop = w->skill->other->ix->def_pray_op[l->def];
                if (bits & (1u << (pop - 1))) {
                    WorldTarget pt = {.tile = l->tile, .type = l->def, .kind = WORLD_TARGET_LOC, .op = pop, .shape_angle = l->shape_angle};
                    if (world_target_script(w, &pt, WORLD_TRIGGER_OP) == WSO_S_PRAY)
                        bits &= (uint8_t)~(1u << (pop - 1));
                }
            }
            if (st->loc_collect_op[l->def] && w->econ->ge_mask[agent] == 0) bits &= (uint8_t)~st->loc_collect_op[l->def];
            if (st->loc_open_door[l->def] && (bits & 1u)) {
                if (!(l->flags & WOBS_LOC_EXACT)) bits &= (uint8_t)~1u;
                else {
                    WorldTarget dt = {.tile = l->tile, .type = l->def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = l->shape_angle};
                    if (world_target_script(w, &dt, WORLD_TRIGGER_OP) == WSO_S_DOOR) bits &= (uint8_t)~1u;
                }
            }
            if (wht_is_trap_def(w->skill->other->hunt->ix, l->def)) {
                const WhtWorld* hw = w->skill->other->hunt;
                int hi = wht_find(hw, l->tile);
                if (hi < 0 || hw->traps[hi].owner != agent || hw->traps[hi].state == WHT_CATCHING) return 0;
                const WhtTrap* tr = &hw->traps[hi];
                if (tr->state != WHT_FAILED) bits &= (uint8_t)~2u;
                if (bits & 1u) {
                    uint16_t trap_obj = SKILL_TRAPS[tr->kind].obj;
                    int joins = osrs_obj_has(trap_obj, OSRS_OBJ_STACKABLE) && w_inv_count(w, agent, trap_obj);
                    int need = !joins + (tr->state == WHT_CAUGHT ? SKILL_HUNT[SKILL_ROWS[tr->row].aux].loot_count : 0);
                    if (osrs_obj_inv_free_slots(&a->inv) < need) bits &= (uint8_t)~1u;
                }
            }
        }
        if (lf & WOBS_LF_FACILITY) {
            uint16_t fac = w->skill->ix->def_facility[l->shown];
            if (fac) {
                if ((fac & SKILL_FACILITY_RANGE_LUMBRIDGE) && !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_COOKS_RANGE)) return 0;
                uint8_t fops = st->loc_fac_ops[l->def] & bits;
                if (fops && (!(oa->inv_fac_mask & fac) || !wobs_fac_has_input(w, st, agent, fac))) {
                    if (!(l->flags & WOBS_LOC_EXACT)) {
                        bits &= (uint8_t)~fops;
                    } else {
                        for (uint8_t fm = fops; fm; fm &= (uint8_t)(fm - 1)) {
                            int op = __builtin_ctz(fm) + 1;
                            WorldTarget t = {.tile = l->tile, .type = l->def, .kind = WORLD_TARGET_LOC, .op = (uint8_t)op, .shape_angle = l->shape_angle};
                            if (world_target_script(w, &t, WORLD_TRIGGER_OP) == WSK_S_FACILITY) bits &= (uint8_t)~(1u << (op - 1));
                        }
                    }
                }
            }
        }
        if (lf & WOBS_LF_GATHER) {
            uint8_t gid = st->def_gather_id[l->def];
            if (!(oa->gather_ok_mask >> gid & 1) || (oa->inv_full_seen && !(st->gather_stackable_mask >> gid & 1)))
                bits &= (uint8_t)~(1u << (w->skill->ix->def_gather_op[l->def] - 1));
        }
        if (lf & WOBS_LF_OBSTACLE) {
            if (!wso_obstacle_level_ok(w, a, wso_obstacle_row_at(w, agent, l->def, l->tile)))
                bits &= (uint8_t)~(1u << (w->skill->other->ix->def_obstacle_op[l->def] - 1));
        }
        if (lf & WOBS_LF_THIEVE) {
            uint16_t th = w->skill->other->ix->def_thieve[l->def];
            if (a->p.current[OSRS_SKILL_THIEVING] < SKILL_ROWS[th].level)
                bits &= (uint8_t)~(1u << (w->skill->other->ix->def_thieve_op[l->def] - 1));
        }
        if ((lf & WOBS_LF_FARM) && (bits & 1u) && !wobs_farm_op_ok(w, agent, l)) bits &= (uint8_t)~1u;
        if ((lf & WOBS_LF_EDGE) && bits) {
            uint8_t trav = (uint8_t)(bits & ~st->loc_ops[l->def]);
            for (uint8_t m = trav; m; m &= (uint8_t)(m - 1)) {
                int op = __builtin_ctz(m) + 1;
                WorldTarget t = {.tile = l->tile, .type = l->def, .kind = WORLD_TARGET_LOC, .op = (uint8_t)op, .shape_angle = l->shape_angle};
                if ((l->flags & WOBS_LOC_EXACT) && world_quest_entry(w, agent, &t, WORLD_TRIGGER_OP) != OSRS_QUEST_NODE_END) continue;
                const OsrsWorldEdge* e = world_agent_traversal(w, a, &t, l->shown);
                if (!e || world_req_unmet(a, e->req) != 0) bits &= (uint8_t)~(1u << (op - 1));
            }
        }
    }
    if (!bits) return 0;
    uint8_t ap = (uint8_t)(st->loc_ap[l->def] | st->loc_ap[l->shown]);
    if ((bits & ~ap) && !wobs_loc_reach_cached(w, oa, k, zx0, zy0)) bits &= ap;
    return bits;
}

static inline int wobs_ranged_ammo_ok(const WorldAgent* a) {
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) return 1;
    WorldStyle style = world_style(a);
    if (style.type != WORLD_TYPE_RANGED) return 1;
    const OsrsRangedObj* weapon = world_ranged_weapon(a);
    if (!weapon) return 1;
    if (weapon == &WORLD_BLOWPIPE_RANGED) {
        uint32_t bp = a->worn.vars[OSRS_WEARPOS_RIGHT_HAND];
        return world_bp_darts(bp) && world_bp_scales(bp);
    }
    if (world_ranged_self_fired(weapon)) return 1;
    const OsrsRangedObj* ammo = world_ranged_worn(a, OSRS_WEARPOS_QUIVER, OSRS_RANGED_AMMO);
    return world_ranged_ammo_refusal(weapon, ammo) == WORLD_MSG_NONE;
}

static inline int wobs_magic_attack_ok(const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    if (osrs_spec_kind_is_magic(world_spec_kind_armed(a))) return 1;
    uint16_t ac = world_autocast(a);
    if (ac != WORLD_NONE16) {
        const SkillRow* r = &SKILL_ROWS[ac];
        return a->p.current[OSRS_SKILL_MAGIC] >= r->level && world_runes_held(w, agent, r);
    }
    WorldStyle style = world_style(a);
    if (style.type != WORLD_TYPE_MAGIC) return 1;
    const WorldChargeObj* ps = world_powered_staff(a);
    if (ps) return world_charges(ps, a->worn.vars[OSRS_WEARPOS_RIGHT_HAND]) > 0;
    return world_gear_extra_powered_base(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND], 99, NULL) > 0;
}

static inline void wobs_write_farm_loc(const World* w, uint32_t agent, const WobsLoc* l, uint8_t* r) {
    const WfmWorld* fm = w->skill->other->farm;
    uint32_t p = wfm_patch_of_src(fm->ix, l->src);
    if (p == WORLD_NONE32) return;
    WfmPatch pt = wfm_peek(w, fm, agent, p);
    if (pt.state == WFM_WEEDS) {
        r[4] = pt.weeds ? (uint8_t)(48 + pt.weeds * 16) : (uint8_t)(16 + pt.compost * 8);
        r[5] = (uint8_t)(pt.compost * 64);
    } else {
        const SkillCrop* c = &SKILL_CROP[pt.crop - 1];
        if (pt.state == WFM_GROWING)
            r[4] = (uint8_t)(112 + (uint32_t)pt.stage * 40 / c->stages + ((pt.flags & WFM_F_WATERED) ? 4 : 0));
        else if (pt.state == WFM_DISEASED) r[4] = 176;
        else if (pt.state == WFM_DEAD) r[4] = 208;
        else r[4] = (uint8_t)(240 + ((pt.flags & WFM_F_CHECKED) ? 8 : 0));
        r[5] = (uint8_t)(pt.crop * 4 - 1);
    }
}

/** NPC, player, loc and ground obj records with the PRIMARY entity classes: an op is legal when the client shows it and some
    content owner runs it (no Talk-to without dialogue). The loc records and classes only when relocs (their slots or the agent's tile
    moved, or a selection or delay drew over the classes). */
typedef enum { WOBS_ATTACK_CLICK, WOBS_CAST_CLICK, WOBS_CAST_SELECT } WobsAttackInput;

static inline int wobs_attack_at(const World* w, const WobsWorld* o, uint32_t agent, uint8_t kind, uint32_t target, uint32_t tick) {
    if (kind == WORLD_TARGET_NPC) return world_can_attack_npc_at(w, agent, target, tick);
    const WobsAgentRec* me = &o->agent_rec[agent];
    const WobsAgentRec* other = &o->agent_rec[target];
    return world_can_attack_player_at(w, agent, me->area, me->combat, target, other->area, other->combat, tick);
}

/* The server checks singles on contact, not when it accepts the route. Selection costs a tick before a manual cast.
   Only a refused click needs a travel bound; never advance the world or predict another entity's movement. */
static inline int wobs_attack_legal(const World* w, const WobsWorld* o, uint32_t agent, uint8_t kind, uint32_t target, WobsAttackInput input) {
    uint32_t click = w->tick + 1u + (input == WOBS_CAST_SELECT);
    if (wobs_attack_at(w, o, agent, kind, target, click)) return 1;
    const WorldAgent* a = &w->agents[agent];
    int range = input == WOBS_ATTACK_CLICK ? world_attack_ap_range(w, agent, world_style(a)) : WORLD_DEFAULT_AP_RANGE;
    WorldTarget t = {.handle = target, .kind = kind};
    int steps = world_target_range(w, a, &t) - range;
    if (range == 1 && steps > 0) {
        /* A melee route to a diagonal corner needs one more step for cardinal adjacency. */
        WorldRect r = world_target_rect(w, &t);
        if ((a->p.x == r.x - steps - 1 || a->p.x == r.x + r.w + steps) &&
            (a->p.y == r.y - steps - 1 || a->p.y == r.y + r.h + steps)) steps++;
    }
    int run = a->move_speed == WORLD_MOVE_RUN;
    if (steps <= 1 + run) return 0;
    uint32_t travel = (uint32_t)(steps + run) >> run;
    return wobs_attack_at(w, o, agent, kind, target, click + travel - 1u);
}

/* An NPC's Trade op and the shop's Sell buttons must agree on whether a sale can start. */
static inline uint8_t wobs_sale_amounts(const World* w, const OsrsObjInventory* inv, int slot, uint16_t shop, uint16_t currency,
                                        uint32_t cash, int free_slots, int general) {
    uint16_t obj = inv->obj[slot];
    if (obj == OSRS_OBJ_NONE) return 0;
    uint16_t base = osrs_obj_uncert(obj);
    uint32_t min = we_shop_min_sale(inv->count[slot], cash || free_slots);
    uint32_t price;
    if (base == OSRS_OBJ_NONE || we_cash_obj(base) || base == currency || min > WS_MAX_BATCH ||
        !ws_quote_sale(&w->econ->shops, shop, base, w->tick, &price) || (!general && !price)) return 0;
    uint32_t max = we_shop_max_sale(&w->econ->shops, shop, base, w->tick, price, cash);
    if (max < min) return 0;
    if (max < WS_MAX_BATCH && osrs_obj_inv_count(inv, obj) <= max) max = WS_MAX_BATCH;
    uint8_t amounts = 0;
    for (int amt = WE_AMT_1; amt <= WE_AMT_50; amt++)
        if (WE_AMOUNT_UNITS[amt] >= min && WE_AMOUNT_UNITS[amt] <= max) amounts |= 1u << amt;
    return amounts;
}

static inline uint8_t wobs_quest_tag(const WobsAgent* oa, const uint8_t* list, uint32_t first, uint32_t end, uint8_t active, uint8_t startable) {
    uint8_t tag = 0;
    for (uint32_t k = first; k < end; k++) {
        uint8_t ci = list[k];
        if (oa->q_active[ci >> 6] >> (ci & 63) & 1) return active;
        if (oa->q_startable[ci >> 6] >> (ci & 63) & 1) tag = startable;
    }
    return tag;
}

static inline void wobs_write_entities(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, int draw_m, int relocs_obs, int relocs_mask, int reobjs_obs,
                                       int reobjs_mask, uint8_t* obs, uint8_t* m) {
    const WorldAgent* a = &w->agents[agent];
    const WobsStatic* st = o->st;
    int fresh = oa->fresh;
    int px = a->p.x, py = a->p.y;
    uint32_t ix_npc = a->ix.kind == WORLD_TARGET_NPC ? a->ix.handle : WORLD_NONE32;
    uint8_t slayer_task = a->slayer.task;
    int weapon_ok = world_style_attacks(a, world_style(a)) && wobs_ranged_ammo_ok(a) && wobs_magic_attack_ok(w, agent);
    obs[WOBS_EXT_FLAGS + 2] = weapon_ok ? 0 : 255;
    const uint32_t* npc_ro = st->npc_row_ops;
    int ge_empty = w->econ->ge_mask[agent] == 0;
    int ess_open = -1, has_shears = -1, sm_has_reward = -1;
    int64_t inv_coins_cached = -1;
    uint8_t threat = 0;
    for (int k = 0; k < oa->n_npc; k++) {
        const WobsNpcRec* n = &oa->npc[k];
        uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        if (n->mode != WORLD_NPC_DYING && n->target == agent) threat = 1;
        uint8_t obj_tag = 0;
        if (slayer_task && w->combat.npc[n->idx].def != WORLD_NONE16 && world_slayer_member(slayer_task, w->combat.npc[n->idx].def)) {
            int wild_ok = !a->slayer.master || WORLD_SLAYER_MASTERS[a->slayer.master - 1].kind != WORLD_SLAYER_WILDERNESS ||
                          (osrs_world_area(w->s, n->x, n->y, n->plane) & OSRS_WORLD_AREA_WILDERNESS) != 0;
            if (wild_ok && world_slayer_in_area(w, &a->slayer, n->idx)) obj_tag = 255u;
        }
        if (!obj_tag) obj_tag = wobs_quest_tag(oa, st->npc_q_list, st->npc_q_first[n->row], st->npc_q_first[n->row + 1], 192, 96);
        uint64_t rec = (uint64_t)n->row |
                       (uint64_t)wobs_off(n->x - px) << 16 |
                       (uint64_t)wobs_off(n->y - py) << 24 |
                       (uint64_t)(ix_npc == n->idx ? 255u : 0u) << 32 |
                       (uint64_t)(n->mode == WORLD_NPC_RETREAT ? 255u : 0u) << 40 |
                       (uint64_t)obj_tag << 48 |
                       (uint64_t)(n->target == agent ? 255u : 0u) << 56;
        memcpy(r, &rec, 8);
        r[8] = wobs_npc_hp8_fast(w, npc_ro, n->idx, n->owner);
        r[9] = (uint8_t)(n->target != WORLD_NONE16 && n->target != agent ? 255u : 0u);
        r[10] = (uint8_t)(n->mode == WORLD_NPC_DYING ? 255u : 0u);
        if (draw_m) {
            uint8_t legal = !n->owner ? n->ops
                          : n->mode == WORLD_NPC_DYING ? 0
                          : wobs_npc_owned_ops(w, n->idx, n->row);
            const OsrsQuestMulti* multi = st->npc_multi[n->row];
            if (multi) legal &= (uint8_t)~st->npc_missing_ops[world_quest_view_slot(a, multi)];
            uint8_t atk_ops = st->npc_attack_op[n->row] & legal;
            if (atk_ops && (!weapon_ok || !wobs_attack_legal(w, o, agent, WORLD_TARGET_NPC, n->idx, WOBS_ATTACK_CLICK))) legal &= (uint8_t)~atk_ops;
            if (__builtin_expect((st->npc_special_ops[n->row] & legal) != 0, 0)) {
                uint8_t req_ops = st->npc_req_ops[n->row] & legal;
                for (uint8_t rm = req_ops; rm; rm &= (uint8_t)(rm - 1)) {
                    int op = __builtin_ctz(rm);
                    uint8_t skill = st->npc_op_skill[n->row][op];
                    /* INV can drop before PRIMARY starts fishing. Capacity is checked by wsk_gather_npc. */
                    int ok = skill == OSRS_SKILL_FISHING
                                 ? wsk_fish_op_usable(w, agent, wsk_npc_op(world_npc_type(w, n->idx), (uint8_t)(op + 1)), oa->fish_lvl_seen)
                                 : a->p.current[skill] >= st->npc_op_level[n->row][op];
                    if (!ok) legal &= (uint8_t)~(1u << op);
                }
                if (ge_empty && st->npc_collect_op[n->row]) legal &= (uint8_t)~st->npc_collect_op[n->row];
                uint8_t sops = st->npc_shop_op[n->row] & legal;
                if (sops) {
                    for (uint8_t sm = sops; sm; sm &= (uint8_t)(sm - 1)) {
                        int op = __builtin_ctz(sm);
                        uint16_t shop_id = st->npc_shop_id[n->row][op];
                        if (__builtin_expect((st->npc_shop_dyn[n->row] >> op & 1) || n->owner != 0, 0)) {
                            WorldTarget nt = {.handle = n->idx, .type = world_npc_type(w, n->idx), .kind = WORLD_TARGET_NPC, .op = (uint8_t)(op + 1)};
                            uint16_t s_op = world_target_script(w, &nt, WORLD_TRIGGER_OP);
                            uint16_t s_ap = world_target_script(w, &nt, WORLD_TRIGGER_AP);
                            if (s_op != WE_SCRIPT_SHOP || (s_ap && s_ap != WE_SCRIPT_SHOP)) continue;
                            const WeBinding* b = we_target_binding(&nt);
                            if (!b || b->role != WE_ROLE_SHOP || (WS_SHOPS[b->shop].flags & WS_SHOP_GENERAL)) continue;
                            shop_id = b->shop;
                        } else if (shop_id == WORLD_NONE16) {
                            continue;
                        }
                        uint16_t cur = ws_shop_currency(shop_id);
                        uint32_t cur_held;
                        if (cur == WE_OBJ_COINS) {
                            if (inv_coins_cached < 0) inv_coins_cached = (int64_t)osrs_obj_inv_count(&a->inv, WE_OBJ_COINS);
                            cur_held = (uint32_t)inv_coins_cached;
                        } else {
                            cur_held = osrs_obj_inv_count(&a->inv, cur);
                        }
                        if (cur_held == 0) {
                            int can_sell = 0;
                            for (int ii = 0; ii < WOBS_INV && !can_sell; ii++)
                                can_sell = wobs_sale_amounts(w, &a->inv, ii, shop_id, cur, 0, !oa->inv_full_seen, 0);
                            if (!can_sell) legal &= (uint8_t)~(1u << op);
                        }
                    }
                }
                if (st->npc_slayer_master[n->row]) {
                    uint8_t sm = st->npc_slayer_master[n->row];
                    const WorldSlayerMaster* mdef = &WORLD_SLAYER_MASTERS[sm - 1];
                    if (mdef->rewards_op >= 1 && mdef->rewards_op <= WOBS_OPS && (legal & (1u << (mdef->rewards_op - 1)))) {
                        if (sm_has_reward < 0) {
                            sm_has_reward = a->slayer.points > 0;
                            for (int e = 0; e < WORLD_SLAYER_ENTRIES && !sm_has_reward; e++)
                                if (world_slayer_entry_ok(a, e)) sm_has_reward = 1;
                        }
                        if (!sm_has_reward) legal &= (uint8_t)~(1u << (mdef->rewards_op - 1));
                    }
                    if (a->slayer.task && a->slayer.master == sm && mdef->op >= 1 && mdef->op <= WOBS_OPS)
                        legal &= (uint8_t)~(1u << (mdef->op - 1));
                }
                if (st->npc_ess_tele_op[n->row] && (legal & st->npc_ess_tele_op[n->row])) {
                    if (ess_open < 0) ess_open = world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_ESSENCE_MINE);
                    if (!ess_open) legal &= (uint8_t)~st->npc_ess_tele_op[n->row];
                }
                if (st->npc_shear_op[n->row] && (legal & st->npc_shear_op[n->row])) {
                    if (has_shears < 0) has_shears = osrs_obj_inv_count(&a->inv, SKILL_SHEARS_OBJ) > 0;
                    if (!has_shears) legal &= (uint8_t)~st->npc_shear_op[n->row];
                }
            }
            wobs_put_ops(st, m + WACT_NPC + k * WOBS_OPS, legal);
        }
    }
    oa->npc_threat = threat;
    int prev_npc = fresh ? WOBS_NPCS : oa->prev_n_npc;
    if (oa->n_npc < prev_npc) {
        memset(obs + WOBS_NPC_AT + oa->n_npc * WOBS_NPC_BYTES, 0, (size_t)(prev_npc - oa->n_npc) * WOBS_NPC_BYTES);
        if (draw_m) memset(m + WACT_NPC + oa->n_npc * WOBS_OPS, 0, (size_t)(prev_npc - oa->n_npc) * WOBS_OPS);
    }
    oa->prev_n_npc = oa->n_npc;
    const WobsAgentRec* me = &o->agent_rec[agent];
    int attacks = draw_m && (me->area & OSRS_WORLD_AREA_WILDERNESS) && weapon_ok && world_style_attacks_player(a, world_style(a));
    const WorldAgentSet* asked_me = &w->econ->agents[agent].trade_requests;
    int any_trade = world_set_any_n(asked_me, w->agent_count);
    if (any_trade && oa->player_overflow) wobs_trade_slot(w, o, oa, agent, asked_me);
    uint8_t peer_atk = 0u, peer_fol = 0u;
    int in_slot_trade = 0;
    for (int k = 0; k < oa->n_player; k++) {
        uint32_t b = oa->player[k];
        const WobsAgentRec* rec = &o->agent_rec[b];
        int has_tr = any_trade && world_set_has(asked_me, b);
        if (has_tr) in_slot_trade++;
        if (rec->target == agent) {
            if (rec->target_op == 1u) peer_atk = 255u;
            else if (rec->target_op == 2u) peer_fol = 255u;
        }
        obs[WOBS_EXT_PLAYER_GEAR + k] = rec->weapon_cue;
        obs[WOBS_EXT_PLAYER_OVERHEAD + k] = rec->overhead_cue;
        uint8_t* r = obs + WOBS_PLAYER_AT + k * WOBS_PLAYER_BYTES;
        uint64_t pv = 1ull |
                      (uint64_t)wobs_off((int)o->agent_x[b] - px) << 16 |
                      (uint64_t)wobs_off((int)o->agent_y[b] - py) << 24 |
                      (uint64_t)rec->combat << 32 |
                      (uint64_t)rec->hp << 40 |
                      (uint64_t)(rec->target == agent ? 255u : 0u) << 48 |
                      (uint64_t)(has_tr ? 255u : 0u) << 56;
        memcpy(r, &pv, 8);
        if (draw_m) {
            int following_b = me->target == b && me->target_op == 2;
            int b_following_a = rec->target == agent && rec->target_op == 2;
            int trading_b = me->target == b && me->target_op == 3;
            m[WACT_PLAYER + k * WOBS_PLAYER_OPS] = (uint8_t)(attacks && wobs_attack_legal(w, o, agent, WORLD_TARGET_PLAYER, b, WOBS_ATTACK_CLICK));
            m[WACT_PLAYER + k * WOBS_PLAYER_OPS + 1] = (uint8_t)(!trading_b && rec->trade_available && !world_set_has(&w->econ->agents[b].trade_requests, agent));
            m[WACT_PLAYER + k * WOBS_PLAYER_OPS + 2] = (uint8_t)(!following_b && !b_following_a);
        }
    }
    int prev_ply = fresh ? WOBS_PLAYERS : oa->prev_n_player;
    if (oa->n_player < prev_ply) {
        memset(obs + WOBS_PLAYER_AT + oa->n_player * WOBS_PLAYER_BYTES, 0, (size_t)(prev_ply - oa->n_player) * WOBS_PLAYER_BYTES);
        memset(obs + WOBS_EXT_PLAYER_GEAR + oa->n_player, 0, (size_t)(prev_ply - oa->n_player));
        memset(obs + WOBS_EXT_PLAYER_OVERHEAD + oa->n_player, 0, (size_t)(prev_ply - oa->n_player));
        if (draw_m) memset(m + WACT_PLAYER + oa->n_player * WOBS_PLAYER_OPS, 0, (size_t)(prev_ply - oa->n_player) * WOBS_PLAYER_OPS);
    }
    oa->prev_n_player = oa->n_player;
    uint8_t off_slot_trade = 0u;
    if (any_trade) {
        int total_tr = 0;
        uint32_t nw = (w->agent_count + 63u) >> 6;
        if (nw > WORLD_AGENT_SET_WORDS) nw = WORLD_AGENT_SET_WORDS;
        for (uint32_t wi = 0; wi < nw; wi++) total_tr += __builtin_popcountll(asked_me->w[wi]);
        if (total_tr > in_slot_trade) off_slot_trade = 255u;
    }
    obs[WOBS_EXT_SOCIAL_SELF + 0] = a->c.skull_until > w->tick ? 255u : 0u;
    obs[WOBS_EXT_SOCIAL_SELF + 1] = peer_atk;
    obs[WOBS_EXT_SOCIAL_SELF + 2] = peer_fol;
    obs[WOBS_EXT_SOCIAL_SELF + 3] = off_slot_trade;
    obs[WOBS_EXT_OVERFLOW + 0] = oa->npc_overflow ? wobs_log8_u64(st, oa->npc_overflow) : 0u;
    obs[WOBS_EXT_OVERFLOW + 1] = oa->player_overflow ? wobs_log8_u64(st, oa->player_overflow) : 0u;
    obs[WOBS_EXT_OVERFLOW + 2] = oa->loc_overflow ? wobs_log8_u64(st, oa->loc_overflow) : 0u;
    obs[WOBS_EXT_OVERFLOW + 3] = oa->obj_overflow ? wobs_log8_u64(st, oa->obj_overflow) : 0u;
    int zx0 = (px - WOBS_FAR_R) >> 3, zy0 = (py - WOBS_FAR_R) >> 3;
    int draw_locs = draw_m && relocs_mask;
    if (relocs_obs) oa->loc_reach_known = oa->loc_reach_val = 0;
    if (relocs_obs || oa->has_farm_loc || draw_locs) {
        const uint8_t* fdef = oa->has_farm_loc ? w->skill->other->ix->farm->def_type : NULL;
        for (int k = 0; k < oa->n_loc; k++) {
            const WobsLoc* l = &oa->loc[k];
            uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
            if (relocs_obs) {
                wobs_id(r, (uint32_t)l->shown + 1);
                r[2] = wobs_off((int)osrs_world_tile_x(l->tile) - px);
                r[3] = wobs_off((int)osrs_world_tile_y(l->tile) - py);
                r[4] = (uint8_t)((l->shape_angle & 3) * 64);
                r[5] = (uint8_t)((l->shape_angle >> 2) * 8);
            }
            if (fdef && fdef[l->def] != 0xFF) {
                wobs_write_farm_loc(w, agent, l, r);
            } else if (relocs_obs) {
                uint8_t tag = wobs_quest_tag(oa, st->loc_q_list, st->loc_q_first[l->shown], st->loc_q_first[l->shown + 1], 255, 224);
                if (tag) r[5] = tag;
            }
            if (draw_locs) wobs_put_ops(st, m + WACT_LOC + k * WOBS_OPS, wobs_loc_ops_live(w, st, oa, agent, k, zx0, zy0));
        }
    }
    if (relocs_obs) {
        int prev_loc = fresh ? WOBS_LOCS : oa->prev_n_loc;
        if (oa->n_loc < prev_loc) {
            memset(obs + WOBS_LOC_AT + oa->n_loc * WOBS_LOC_BYTES, 0, (size_t)(prev_loc - oa->n_loc) * WOBS_LOC_BYTES);
            if (draw_m) memset(m + WACT_LOC + oa->n_loc * WOBS_OPS, 0, (size_t)(prev_loc - oa->n_loc) * WOBS_OPS);
        }
        oa->prev_n_loc = oa->n_loc;
    }

    int draw_objs = draw_m && reobjs_mask;
    if (reobjs_obs || oa->obj_has_stackable || draw_objs) {
        int has_tinder = -1;
        for (int k = 0; k < oa->n_obj; k++) {
            const WobsObj* g = &oa->obj[k];
            uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
            if (reobjs_obs) {
                wobs_id(r, (uint32_t)g->obj + 1);
                r[3] = wobs_off((int)osrs_world_tile_x(g->tile) - px);
                r[4] = wobs_off((int)osrs_world_tile_y(g->tile) - py);
                r[5] = g->flags & 2 ? 255 : 0;
            }
            if (g->flags & 1) r[2] = wobs_qty8_fast(st, w->objs[g->pool].count);
            else if (reobjs_obs) r[2] = g->qty8;
            if (!draw_objs) continue;
            uint8_t gops = g->ops;
            if (gops & 4u) {
                if (world_combat_take_locked(w, agent, g->obj)) {
                    gops &= (uint8_t)~4u;
                } else if (oa->inv_full_seen) {
                    int can_take = 0;
                    if (osrs_obj_has(g->obj, OSRS_OBJ_STACKABLE)) {
                        uint32_t cnt = osrs_obj_inv_count(&a->inv, g->obj);
                        can_take = (cnt > 0 && cnt < OSRS_OBJ_STACK_LIMIT) ||
                                   (a->worn.obj[OSRS_WEARPOS_QUIVER] == g->obj && a->worn.count[OSRS_WEARPOS_QUIVER] < OSRS_OBJ_STACK_LIMIT);
                    }
                    if (!can_take) gops &= (uint8_t)~4u;
                }
            }
            if ((gops & (1u << (WSK_OBJ_OP_LIGHT - 1))) && st->is_fm_log[g->obj]) {
                if (has_tinder < 0) has_tinder = osrs_obj_inv_count(&a->inv, 590u) > 0;
                int fr = wsk_fire_row(w->skill->ix, g->obj);
                if (!has_tinder || (fr >= 0 && a->p.current[OSRS_SKILL_FIREMAKING] < SKILL_ROWS[fr].level))
                    gops &= (uint8_t)~(1u << (WSK_OBJ_OP_LIGHT - 1));
            }
            wobs_put_ops(st, m + WACT_OBJ + k * WOBS_OPS, gops);
        }
    }
    if (reobjs_obs) {
        int prev_obj = fresh ? WOBS_OBJS : oa->prev_n_obj;
        if (oa->n_obj < prev_obj) {
            memset(obs + WOBS_OBJ_AT + oa->n_obj * WOBS_OBJ_BYTES, 0, (size_t)(prev_obj - oa->n_obj) * WOBS_OBJ_BYTES);
            if (draw_m) memset(m + WACT_OBJ + oa->n_obj * WOBS_OPS, 0, (size_t)(prev_obj - oa->n_obj) * WOBS_OPS);
        }
        oa->prev_n_obj = oa->n_obj;
    }
    uint8_t ma = (uint8_t)(a->slayer.master << 4 | a->slayer.area);
    if (fresh || a->slayer.task != oa->slayer_task_seen || a->slayer.count != oa->slayer_count_seen ||
        a->slayer.points != oa->slayer_points_seen || ma != oa->slayer_ma_seen) {
        oa->slayer_task_seen = a->slayer.task, oa->slayer_count_seen = a->slayer.count;
        oa->slayer_points_seen = a->slayer.points, oa->slayer_ma_seen = ma;
        uint8_t* sr = obs + WOBS_SLAYER_AT;
        if (a->slayer.task) {
            wobs_id(sr, WORLD_ENV_NPC_ROW_OF_ID[WORLD_SLAYER_TASKS[a->slayer.task].rep_npc]);
            sr[2] = wobs_qty8_fast(st, a->slayer.count);
            sr[3] = (a->slayer.master > 0 && a->slayer.master <= WORLD_SLAYER_MASTER_COUNT &&
                     WORLD_SLAYER_MASTERS[a->slayer.master - 1].kind == WORLD_SLAYER_WILDERNESS) ? 255 : 0;
        } else {
            memset(sr, 0, 4);
        }
        sr[4] = wobs_log8_u64(st, a->slayer.points);
        sr[5] = (uint8_t)(WORLD_SLAYER_AREAS[a->slayer.area].area_id * 4);
    }
    if (draw_m) {
        const WorldGrave* g = &w->combat.graves[agent];
        m[WACT_GRAVE] = (uint8_t)(g->n && osrs_world_tile_plane(g->tile) == a->plane &&
                                  wobs_cheb((int)osrs_world_tile_x(g->tile) - px, (int)osrs_world_tile_y(g->tile) - py) <= WOBS_VIEW);
    }
}

/** Semantic combat cues, landed hitsplats, 3x3 boss hazards/blasts, and 2 soonest in-flight visible projectiles (zero leakage). */
static inline void wobs_write_combat_cues(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, uint8_t* obs) {
    const WorldAgent* a = &w->agents[agent];
    const WobsStatic* st = o->st;
    if (w->combat_event_n == 0) {
        if (oa->fresh || oa->cues_drawn) {
            memset(obs + WOBS_EXT_NPC_CUE, 0, WOBS_NPCS);
            memset(obs + WOBS_EXT_HITS, 0, 4);
            oa->cues_drawn = 0;
        }
    } else {
        const WobsCombatAgent* ca = &o->ce_agents[agent];
        if (!o->ce_has_npc_cue && !ca->touched) {
            if (oa->fresh || oa->cues_drawn) {
                memset(obs + WOBS_EXT_NPC_CUE, 0, WOBS_NPCS);
                memset(obs + WOBS_EXT_HITS, 0, 4);
                oa->cues_drawn = 0;
            }
        } else {
            uint8_t* dst_cue = obs + WOBS_EXT_NPC_CUE;
            if (o->ce_has_npc_cue) {
                const uint8_t* npc_cue_tab = o->ce_npc_cue;
                int k = 0;
                uint8_t any_cue = 0;
                for (; k < oa->n_npc; k++) {
                    uint8_t v = npc_cue_tab[oa->npc[k].idx];
                    dst_cue[k] = v;
                    any_cue |= v;
                }
                if (k < WOBS_NPCS) memset(dst_cue + k, 0, (size_t)(WOBS_NPCS - k));
                if (ca->touched) {
                    obs[WOBS_EXT_HITS + 0] = ca->dmg_taken ? wobs_log8_u64(st, ca->dmg_taken) : 0u;
                    obs[WOBS_EXT_HITS + 1] = ca->taken_kind;
                    obs[WOBS_EXT_HITS + 2] = ca->dmg_dealt ? wobs_log8_u64(st, ca->dmg_dealt) : 0u;
                    obs[WOBS_EXT_HITS + 3] = ca->dealt_kind;
                    oa->cues_drawn = 1;
                } else {
                    if (oa->fresh || oa->cues_drawn) memset(obs + WOBS_EXT_HITS, 0, 4);
                    oa->cues_drawn = (uint8_t)(any_cue != 0);
                }
            } else {
                if (oa->fresh || oa->cues_drawn) memset(dst_cue, 0, WOBS_NPCS);
                obs[WOBS_EXT_HITS + 0] = ca->dmg_taken ? wobs_log8_u64(st, ca->dmg_taken) : 0u;
                obs[WOBS_EXT_HITS + 1] = ca->taken_kind;
                obs[WOBS_EXT_HITS + 2] = ca->dmg_dealt ? wobs_log8_u64(st, ca->dmg_dealt) : 0u;
                obs[WOBS_EXT_HITS + 3] = ca->dealt_kind;
                oa->cues_drawn = 1;
            }
        }
    }

    if (w->combat.boss_hazards_n == 0 && w->combat.boss_blast_n == 0) {
        if (oa->fresh || oa->hazards_drawn) {
            memset(obs + WOBS_EXT_HAZARD, 0, 9);
            oa->hazards_drawn = 0;
        }
    } else {
        uint8_t hz[9];
        memset(hz, 0, sizeof(hz));
        int ax = a->p.x, ay = a->p.y;
        uint8_t pl = a->plane;
        for (uint8_t i = 0; i < w->combat.boss_blast_n; i++) {
            const WorldBossBlast* b = &w->combat.boss_blasts[i];
            if (b->tick < w->tick || osrs_world_tile_plane(b->tile) != pl) continue;
            int dx = (int)osrs_world_tile_x(b->tile) - ax;
            int dy = (int)osrs_world_tile_y(b->tile) - ay;
            if (dx < -1 || dx > 1 || dy < -1 || dy > 1) continue;
            uint8_t val = b->tick == w->tick ? 255u : 128u;
            int cell = (dy + 1) * 3 + (dx + 1);
            if (val > hz[cell]) hz[cell] = val;
        }
        for (uint8_t i = 0; i < w->combat.boss_hazards_n; i++) {
            const WorldBossHazard* h = &w->combat.boss_hazards[i];
            if (h->expire_tick <= w->tick || h->plane != pl) continue;
            int hx = (int)h->x, hy = (int)h->y, rx = (int)h->rx, ry = (int)h->ry;
            if (hx + rx < ax - 1 || hx - rx > ax + 1 || hy + ry < ay - 1 || hy - ry > ay + 1) continue;
            for (int dy = -1; dy <= 1; dy++) {
                int ty = ay + dy;
                if (ty < hy - ry || ty > hy + ry) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    int tx = ax + dx;
                    if (tx < hx - rx || tx > hx + rx) continue;
                    hz[(dy + 1) * 3 + (dx + 1)] = 255u;
                }
            }
        }
        memcpy(obs + WOBS_EXT_HAZARD, hz, 9);
        oa->hazards_drawn = 1;
    }

    if (a->c.in_n == 0 && a->c.pvp_in_count == 0) {
        if (oa->fresh || oa->proj_drawn) {
            memset(obs + WOBS_EXT_PROJECTILE, 0, 8);
            oa->proj_drawn = 0;
        }
    } else {
        uint32_t best_tick[2] = {UINT32_MAX, UINT32_MAX};
        uint32_t best_src[2] = {UINT32_MAX, UINT32_MAX};
        uint8_t best_cue[2] = {0, 0}, best_dx[2] = {128, 128}, best_dy[2] = {128, 128};
        int ax = a->p.x, ay = a->p.y;
        uint8_t pl = a->plane;
        if (a->c.in_n > 0 && a->c.q) {
            for (uint8_t i = 0; i < a->c.in_n; i++) {
                const WorldHitIn* h = &a->c.q->in[i];
                if (h->tick <= w->tick || h->vis_cue == WORLD_CUE_NONE) continue;
                uint32_t src_key = WORLD_ENTITY_NPC | h->source;
                uint8_t dx_u8 = 128u, dy_u8 = 128u;
                if (h->source < w->npc_count) {
                    const WorldNpc* m = &w->npcs[h->source];
                    if (m->mode != WORLD_NPC_DEAD && m->plane == pl) {
                        dx_u8 = wobs_u8(128 + ((int)m->x - ax) * WOBS_OFF_SCALE);
                        dy_u8 = wobs_u8(128 + ((int)m->y - ay) * WOBS_OFF_SCALE);
                    }
                }
                if (h->tick < best_tick[0] || (h->tick == best_tick[0] && src_key < best_src[0])) {
                    best_tick[1] = best_tick[0]; best_src[1] = best_src[0];
                    best_cue[1] = best_cue[0]; best_dx[1] = best_dx[0]; best_dy[1] = best_dy[0];
                    best_tick[0] = h->tick; best_src[0] = src_key;
                    best_cue[0] = h->vis_cue; best_dx[0] = dx_u8; best_dy[0] = dy_u8;
                } else if (h->tick < best_tick[1] || (h->tick == best_tick[1] && src_key < best_src[1])) {
                    best_tick[1] = h->tick; best_src[1] = src_key;
                    best_cue[1] = h->vis_cue; best_dx[1] = dx_u8; best_dy[1] = dy_u8;
                }
            }
        }
        if (a->c.pvp_in_count > 0 && a->c.q) {
            uint32_t att_n = a->c.pvp_from_overflow ? w->agent_count : (uint32_t)a->c.q->pvp_from.n;
            for (uint32_t ai = 0; ai < att_n; ai++) {
                uint32_t att = a->c.pvp_from_overflow ? ai : a->c.q->pvp_from.id[ai];
                if (att >= w->agent_count) continue;
                const WorldAgent* at = &w->agents[att];
                if (!at->c.out_n || !at->c.q) continue;
                uint8_t dx_u8 = 128u, dy_u8 = 128u;
                if (at->placed && at->plane == pl) {
                    dx_u8 = wobs_u8(128 + ((int)at->p.x - ax) * WOBS_OFF_SCALE);
                    dy_u8 = wobs_u8(128 + ((int)at->p.y - ay) * WOBS_OFF_SCALE);
                }
                for (uint8_t i = 0; i < at->c.out_n; i++) {
                    const WorldHitOut* h = &at->c.q->out[i];
                    if (h->kind != WORLD_HIT_PLAYER || h->target != agent) continue;
                    if (h->tick <= w->tick || h->vis_cue == WORLD_CUE_NONE) continue;
                    if (h->tick < best_tick[0] || (h->tick == best_tick[0] && att < best_src[0])) {
                        best_tick[1] = best_tick[0]; best_src[1] = best_src[0];
                        best_cue[1] = best_cue[0]; best_dx[1] = best_dx[0]; best_dy[1] = best_dy[0];
                        best_tick[0] = h->tick; best_src[0] = att;
                        best_cue[0] = h->vis_cue; best_dx[0] = dx_u8; best_dy[0] = dy_u8;
                    } else if (h->tick < best_tick[1] || (h->tick == best_tick[1] && att < best_src[1])) {
                        best_tick[1] = h->tick; best_src[1] = att;
                        best_cue[1] = h->vis_cue; best_dx[1] = dx_u8; best_dy[1] = dy_u8;
                    }
                }
            }
        }
        for (int s = 0; s < 2; s++) {
            uint8_t* p = obs + WOBS_EXT_PROJECTILE + s * 4;
            if (best_tick[s] == UINT32_MAX) {
                memset(p, 0, 4);
            } else {
                uint32_t dt = best_tick[s] - w->tick;
                p[0] = world_cue_u8(best_cue[s]);
                p[1] = (uint8_t)((dt > 15u ? 15u : dt) * 16u);
                p[2] = best_dx[s];
                p[3] = best_dy[s];
            }
        }
        oa->proj_drawn = 1;
    }
}

/** The GE offer slots, shown with the interface closed too: item, side, filled fraction, price, something to collect. */
static inline void wobs_write_ge(const World* w, const WobsStatic* st, WobsAgent* oa, uint32_t agent, uint8_t* obs) {
    uint8_t gmask = w->econ->ge_mask[agent];
    if (!gmask) {
        if (!oa->fresh && !oa->ge_drawn) return;
        memset(obs + WOBS_GE_AT, 0, WOBS_GE * WOBS_GE_BYTES);
        memset(obs + WOBS_EXT_GE_QTY, 0, WOBS_GE);
        oa->ge_drawn = 0;
        return;
    }
    oa->ge_drawn = 1;
    for (uint32_t s = 0; s < WOBS_GE; s++) {
        uint8_t* r = obs + WOBS_GE_AT + s * WOBS_GE_BYTES;
        if (!(gmask >> s & 1)) {
            memset(r, 0, WOBS_GE_BYTES);
            obs[WOBS_EXT_GE_QTY + s] = 0;
            continue;
        }
        const WmSlot* sl = wm_slot(&w->econ->ge, agent, s);
        wobs_id(r, (uint32_t)WM_ITEMS[sl->item].obj + 1);
        r[2] = sl->state == WM_SLOT_BUY ? 128 : 255;
        r[3] = sl->qty ? (uint8_t)((uint64_t)sl->done * 255 / sl->qty) : 0;
        r[4] = wobs_log8((double)sl->price);
        r[5] = sl->collect_coins || sl->collect_items ? 255 : 0;
        obs[WOBS_EXT_GE_QTY + s] = wobs_qty8_fast(st, sl->qty);
    }
}

/* ---- modal interfaces ---- */

static inline uint32_t wobs_pages(uint32_t n) { return n ? (n + WOBS_WIN - 1) / WOBS_WIN : 1; }

static inline void wobs_rec(uint8_t* recs, int k, uint16_t obj, uint8_t b2, uint8_t b3, uint8_t b4, uint8_t b5) {
    uint8_t* r = recs + k * WOBS_MREC_BYTES;
    wobs_id(r, obj == OSRS_OBJ_NONE ? 0u : (uint32_t)obj + 1u);
    r[2] = b2, r[3] = b3, r[4] = b4, r[5] = b5;
}

static inline int wobs_page_slot(const WobsAgent* oa, int k) { return oa->page * WOBS_WIN + k; }

/* Clamp after a list shrinks, then expose exactly this page in the header, navigation and window rows. */
static inline int wobs_window(WobsAgent* oa, uint8_t* h, uint8_t* mi, uint32_t n) {
    uint32_t pages = wobs_pages(n);
    if (oa->page >= pages) oa->page = (uint8_t)(pages - 1);
    h[WOBS_MH_PAGE] = oa->page;
    h[WOBS_MH_PAGES] = wobs_u8((int)pages);
    h[WOBS_MH_COUNT_LO] = (uint8_t)(n & 0xFF);
    h[WOBS_MH_COUNT_HI] = (uint8_t)(n >> 8);
    mi[WIF_BTN + WOBS_BTN_PAGE_UP] = oa->page > 0;
    mi[WIF_BTN + WOBS_BTN_PAGE_DOWN] = (uint32_t)oa->page + 1 < pages;
    uint32_t remaining = n - (uint32_t)wobs_page_slot(oa, 0);
    return remaining < WOBS_WIN ? (int)remaining : WOBS_WIN;
}

/** COUNT is independent of IFACE: keep an amount if any legal source can transfer it. */
static inline void wobs_transfer_counts(uint8_t* mc, int any, int multiple) {
    memset(mc + 1, any, WE_AMT_ALL_BUT_ONE);
    mc[1 + WE_AMT_ALL_BUT_ONE] = (uint8_t)multiple;
}

static inline void wobs_modal_bank(const World* w, WobsAgent* oa, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    const WorldBank* b = &w->econ->banks[agent];
    const WorldAgent* a = &w->agents[agent];
    int visible = wobs_window(oa, h, mi, b->used);
    h[WOBS_MH_A] = b->withdraw_note ? 255 : 0;
    h[WOBS_MH_A + 1] = b->always_placeholder ? 255 : 0;
    h[WOBS_MH_A + 2] = wobs_log8((double)b->value);
    h[WOBS_MH_A + 3] = wobs_log8((double)we_bank_cash(b));
    int free_slots = osrs_obj_inv_free_slots(&a->inv);
    int withdraw = 0, multiple = 0;
    for (int k = 0; k < visible; k++) {
        int slot = wobs_page_slot(oa, k);
        wobs_rec(recs, k, b->obj[slot], b->count[slot] ? wobs_qty8(b->count[slot]) : 0, wobs_log8((double)world_obj_value(b->obj[slot], b->vars[slot])), b->count[slot] ? 0 : 255, 0);
        WbWithdrawal fit = wb_fit_withdraw(b, &a->inv, slot, b->count[slot], b->withdraw_note, &free_slots);
        withdraw |= fit.count != 0;
        multiple |= fit.count && b->count[slot] > 1;
        mi[WIF_WIN + k] = (uint8_t)(fit.count || !b->count[slot]); /* A placeholder click releases it. */
    }
    int top[WOBS_SUMMARY], n_top = 0;
    uint64_t top_v[WOBS_SUMMARY];
    for (int slot = 0; slot < b->used; slot++) {
        uint64_t v = world_obj_value(b->obj[slot], b->vars[slot]) * b->count[slot];
        if (!v || (n_top == WOBS_SUMMARY && v <= top_v[n_top - 1])) continue;
        int i = n_top < WOBS_SUMMARY ? n_top++ : n_top - 1;
        for (; i > 0 && top_v[i - 1] < v; i--) top[i] = top[i - 1], top_v[i] = top_v[i - 1];
        top[i] = slot, top_v[i] = v;
    }
    for (int i = 0; i < n_top; i++)
        wobs_rec(recs, WOBS_WIN + i, b->obj[top[i]], wobs_qty8(b->count[top[i]]), wobs_log8((double)world_obj_value(b->obj[top[i]], b->vars[top[i]])),
                 (uint8_t)(top[i] / WOBS_WIN), (uint8_t)(top[i] % WOBS_WIN));
    int held = 0, worn = 0;
    for (int i = 0; i < WOBS_INV; i++) {
        mi[WIF_INV + i] = (uint8_t)(a->inv.obj[i] != OSRS_OBJ_NONE &&
                                    wb_can_deposit_vars(b, a->inv.obj[i], 1, a->inv.vars[i]) == WB_OK);
        held |= mi[WIF_INV + i];
        if (!multiple && mi[WIF_INV + i]) multiple = we_bank_deposit_count(&a->inv, i) > 1;
    }
    for (int s = 0; s < OSRS_WORN_SLOTS && !worn; s++)
        worn = a->worn.obj[s] != OSRS_OBJ_NONE && wb_can_deposit_vars(b, a->worn.obj[s], 1, a->worn.vars[s]) == WB_OK;
    mi[WIF_BTN + WOBS_BTN_DEPOSIT_INV] = (uint8_t)held;
    mi[WIF_BTN + WOBS_BTN_DEPOSIT_WORN] = (uint8_t)worn;
    mi[WIF_BTN + WOBS_BTN_NOTE] = mi[WIF_BTN + WOBS_BTN_PLACEHOLDER] = 1;
    wobs_transfer_counts(mc, withdraw || held, multiple);
}

static inline int wobs_is_basic_tool(uint16_t obj) {
    switch (obj) {
        case 1351: case 1349: case 1353: case 1361: case 1355: case 1357: case 1359: /* bronze..rune axe */
        case 1265: case 1267: case 1269: case 12297: case 1273: case 1271: case 1275: /* bronze..rune pickaxe */
        case 946: case 590: case 2347: case 303: case 1735: case 5341: case 5343: case 952: /* knife, tinderbox, hammer, net, shears, rake, dibber, spade */
            return 1;
        default: return 0;
    }
}

static inline void wobs_modal_shop(const World* w, WobsAgent* oa, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    const WorldEcon* e = w->econ;
    const WorldAgent* a = &w->agents[agent];
    uint16_t shop = e->agents[agent].shop;
    WsView lines[WE_SHOP_LINES];
    uint32_t n = ws_lines_at(&e->shops, shop, w->tick, lines, WE_SHOP_LINES);
    uint16_t cur = ws_shop_currency(shop);
    uint32_t currency = osrs_obj_inv_count(&a->inv, cur);
    int free_slots = osrs_obj_inv_free_slots(&a->inv);
    int visible = wobs_window(oa, h, mi, n);
    int general = (WS_SHOPS[shop].flags & WS_SHOP_GENERAL) != 0;
    h[WOBS_MH_A] = general ? 255 : 0;
    uint8_t amounts = 0;
    for (int k = 0; k < visible; k++) {
        const WsView* v = &lines[wobs_page_slot(oa, k)];
        oa->shop_obj[k] = v->obj;
        int room;
        if (osrs_obj_has(v->obj, OSRS_OBJ_STACKABLE)) {
            uint32_t held = osrs_obj_inv_count(&a->inv, v->obj);
            room = held ? held < OSRS_OBJ_STACK_LIMIT : free_slots > 0;
        } else {
            room = free_slots > 0;
        }
        wobs_rec(recs, k, v->obj, wobs_log8((double)(v->count > 0 ? v->count : 0)), wobs_log8((double)v->buy_price), wobs_log8((double)v->sell_price),
                 v->count > 0 ? 255 : 0);
        int dup_tool = wobs_is_basic_tool(v->obj) && w_has_obj(a, v->obj);
        mi[WIF_WIN + k] = (uint8_t)(v->count > 0 && room && currency >= v->buy_price && !dup_tool);
        if (mi[WIF_WIN + k]) amounts = (1u << (WE_AMT_50 + 1)) - 1;
    }
    for (int i = 0; i < WOBS_INV; i++) {
        uint8_t sale = wobs_sale_amounts(w, &a->inv, i, shop, cur, currency, free_slots, general);
        mi[WIF_INV + i] = sale != 0;
        amounts |= sale;
    }
    for (int amt = WE_AMT_1; amt <= WE_AMT_50; amt++) mc[1 + amt] = (amounts >> amt) & 1;
}

static inline uint32_t wobs_ge_collect_all_form(WorldEcon* e, uint32_t agent) {
    for (uint32_t s = 0; s < WOBS_GE; s++) {
        const WmSlot* sl = wm_slot(&e->ge, agent, s);
        if (sl->state == WM_SLOT_EMPTY || sl->collect_items <= 1) continue;
        uint16_t obj = WM_ITEMS[sl->item].obj;
        if (we_ge_note(obj) != obj) return WE_COLLECT_NOTES;
    }
    return WE_COLLECT_ITEMS;
}

static inline void wobs_modal_ge(const World* w, WobsAgent* oa, const WobsStatic* st, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    WorldEcon* e = w->econ;
    const WeAgent* ea = &e->agents[agent];
    const WorldAgent* a = &w->agents[agent];
    uint64_t total_cash = we_inv_cash(&a->inv) + we_bank_cash(&e->banks[agent]);
    int offers = ea->ge_view == WE_GE_VIEW_OFFERS, setup = ea->setup_slot != WE_NONE8, any_collect_bank = 0, any_collect_inv = 0, free_slot = 0;
    uint32_t collect_all_form = wobs_ge_collect_all_form(e, agent);
    for (uint32_t s = 0; s < WOBS_GE; s++) {
        const WmSlot* sl = wm_slot(&e->ge, agent, s);
        uint8_t* g = mi + WIF_GE + s * WOBS_GE_OPS;
        g[WOBS_GE_BUY] = (uint8_t)(offers && !setup && sl->state == WM_SLOT_EMPTY && total_cash > 0);
        g[WOBS_GE_ABORT] = (uint8_t)(offers && sl->state != WM_SLOT_EMPTY && sl->done < sl->qty);
        WeCollectRoom room = we_ge_collect_room(&a->inv, &e->banks[agent], sl);
        g[WOBS_GE_COLLECT_ITEMS] = room.items;
        g[WOBS_GE_COLLECT_NOTES] = room.notes;
        g[WOBS_GE_COLLECT_BANK] = room.bank;
        any_collect_bank |= room.bank;
        any_collect_inv |= collect_all_form == WE_COLLECT_NOTES ? room.notes : room.items;
        free_slot |= sl->state == WM_SLOT_EMPTY;
    }
    mi[WIF_BTN + WOBS_BTN_GE_COLLECT_INV] = (uint8_t)any_collect_inv;
    mi[WIF_BTN + WOBS_BTN_GE_COLLECT_BANK] = (uint8_t)any_collect_bank;
    h[WOBS_MH_A] = offers ? 0 : 255;
    h[WOBS_MH_A + 1] = setup ? 255 : 0;
    if (offers && !setup)
        for (int i = 0; i < WOBS_INV; i++) {
            uint16_t item = a->inv.obj[i] != OSRS_OBJ_NONE ? wm_item_of_obj(a->inv.obj[i]) : WM_NO_ITEM;
            mi[WIF_INV + i] = (uint8_t)(free_slot && item != WM_NO_ITEM);
        }
    if (!offers || !setup) {
        wobs_window(oa, h, mi, 0);
        return;
    }
    int buy = ea->setup_side == WM_BUY, chosen = ea->setup_obj != OSRS_OBJ_NONE;
    h[WOBS_MH_A + 2] = buy ? 0 : 255;
    wobs_id(h + WOBS_MH_A + 3, chosen ? (uint32_t)ea->setup_obj + 1 : 0);
    h[WOBS_MH_A + 5] = wobs_log8((double)ea->setup_qty);
    h[WOBS_MH_A + 6] = wobs_log8((double)ea->setup_price);
    uint32_t guide = chosen ? we_ge_default_price(e->market, wm_item_of_obj(ea->setup_obj)) : 0;
    h[WOBS_MH_A + 7] = wobs_log8((double)guide);
    h[WOBS_MH_A + 8] = (uint8_t)(oa->letter == WOBS_NO_LETTER ? 0 : oa->letter + 1);
    uint32_t sale_qty = chosen && !buy ? we_held_both(&a->inv, ea->setup_obj) : 0;
    h[WOBS_MH_A + 9] = sale_qty ? wobs_log8((double)sale_qty) : 0;
    if (chosen)
        wobs_rec(recs, WOBS_MREC - 1, ea->setup_obj, wobs_log8((double)ea->setup_qty), wobs_log8((double)ea->setup_price),
                 h[WOBS_MH_A + 7], buy ? 128 : 255);
    mi[WIF_BTN + WOBS_BTN_GE_QTY] = mi[WIF_BTN + WOBS_BTN_GE_QTY_ADD] = (uint8_t)chosen;
    mi[WIF_BTN + WOBS_BTN_GE_PRICE] = (uint8_t)chosen;
    mi[WIF_BTN + WOBS_BTN_GE_PRICE_DOWN] = (uint8_t)(chosen && ea->setup_price > 1);
    mi[WIF_BTN + WOBS_BTN_GE_PRICE_UP] = (uint8_t)(chosen && ea->setup_price < WM_MAX_PRICE);
    mi[WIF_BTN + WOBS_BTN_GE_PRICE_GUIDE] = (uint8_t)(guide != 0);
    int confirm_ok = chosen && ea->setup_qty && ea->setup_price;
    if (confirm_ok) {
        uint16_t item = wm_item_of_obj(ea->setup_obj);
        if (buy) {
            WeTender held, bank;
            uint64_t escrow = wm_buy_escrow(ea->setup_price, ea->setup_qty);
            confirm_ok = wm_buy_admissible(e->market, &e->ge, agent, item, w->tick) &&
                         we_payment(&a->inv, &e->banks[agent], escrow, &held, &bank) == WE_MSG_NONE;
        } else {
            confirm_ok = sale_qty > 0;
        }
    }
    mi[WIF_BTN + WOBS_BTN_GE_CONFIRM] = (uint8_t)confirm_ok;
    mi[WIF_BTN + WOBS_BTN_GE_BACK] = 1;
    if (chosen) memset(mc + 1, 1, WE_AMT_COUNT);
    if (!buy) {
        wobs_window(oa, h, mi, 0);
        return;
    }
    for (int l = 0; l < WOBS_LETTERS; l++) mi[WIF_BTN + WOBS_BTN_LETTER + l] = st->ge_letter[l + 1] > st->ge_letter[l];
    uint32_t first = oa->letter == WOBS_NO_LETTER ? 0 : st->ge_letter[oa->letter];
    uint32_t n = oa->letter == WOBS_NO_LETTER ? 0 : (uint32_t)st->ge_letter[oa->letter + 1] - first;
    int visible = wobs_window(oa, h, mi, n);
    for (int k = 0; k < visible; k++) {
        uint16_t item = st->ge_order[first + (uint32_t)wobs_page_slot(oa, k)];
        uint32_t last = we_ge_default_price(e->market, item);
        wobs_rec(recs, k, WM_ITEMS[item].obj, wobs_log8((double)last), wobs_log8((double)WM_ITEMS[item].limit), 0, 0);
        mi[WIF_WIN + k] = (uint8_t)(total_cash > 0 && wm_buy_admissible(e->market, &e->ge, agent, item, w->tick));
    }
}

static inline void wobs_modal_trade(const World* w, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    WorldEcon* e = w->econ;
    const WorldAgent* a = &w->agents[agent];
    uint32_t p = e->agents[agent].trade_partner;
    int side = we_side(agent, p);
    const WtSession* t = we_session(e, agent);
    h[WOBS_MH_A] = (uint8_t)(t->stage * 127);
    h[WOBS_MH_A + 1] = t->accepted >> side & 1 ? 255 : 0;
    h[WOBS_MH_A + 2] = t->accepted >> (1 - side) & 1 ? 255 : 0;
    h[WOBS_MH_A + 3] = (uint8_t)(osrs_obj_inv_free_slots(&w->agents[p].inv) * 9);
    for (int s = 0; s < 2; s++)
        for (int i = 0; i < t->n[s]; i++)
            wobs_rec(recs, (s == side ? 0 : WT_INV_SLOTS) + i, t->offer[s][i].obj, wobs_qty8(t->offer[s][i].qty),
                     wobs_log8((double)wm_liquidation_value(t->offer[s][i].obj)), 0, 0);
    if (t->stage == WT_SCREEN1) {
        int any = t->n[side] != 0, multiple = 0;
        for (int i = 0; i < t->n[side]; i++) {
            mi[WIF_WIN + i] = 1;
            multiple |= t->offer[side][i].qty > 1;
        }
        for (int i = 0; i < WOBS_INV; i++) {
            uint16_t obj = a->inv.obj[i];
            mi[WIF_INV + i] = (uint8_t)(obj != OSRS_OBJ_NONE && osrs_obj_has(obj, OSRS_OBJ_TRADEABLE));
            any |= mi[WIF_INV + i];
            if (!multiple && mi[WIF_INV + i]) multiple = osrs_obj_inv_count(&a->inv, obj) > 1;
        }
        wobs_transfer_counts(mc, any, multiple);
    }
    mi[WIF_BTN + WOBS_BTN_TRADE_ACCEPT] = (uint8_t)(!(t->accepted >> side & 1));
    mi[WIF_BTN + WOBS_BTN_TRADE_DECLINE] = 1;
}

/* Quest journal / inventory facts. The item gamevals and counts are the hand-ins in
   cooks_assistant, sheep_shearer, restless_ghost, rune_mysteries, dorics_quest and
   druidic_ritual.qst. No contact, location or solution is encoded. */
enum {
    WOBS_REQ_UNKNOWN = 0, WOBS_REQ_MISSING = 64, WOBS_REQ_BANKED = 96, WOBS_REQ_SPACE = 128,
    WOBS_REQ_UNWORN = 160, WOBS_REQ_INTERACT = 192, WOBS_REQ_GIVEN = 255,
    WOBS_MILK = 1927, WOBS_EGG = 1944, WOBS_FLOUR = 1933, WOBS_BALL_OF_WOOL = 1759,
    WOBS_GHOSTSPEAK = 552, WOBS_GHOST_SKULL = 553,
    WOBS_AIR_TALISMAN = 1438, WOBS_RESEARCH_PACKAGE = 290, WOBS_RESEARCH_NOTES = 291,
};

static inline uint8_t wobs_cook_ingredient(const WorldAgent* a, OsrsQuestVarRef given, uint16_t obj) {
    return osrs_quest_var_get(a->quest, given) ? WOBS_REQ_GIVEN :
           osrs_obj_inv_count(&a->inv, obj) ? WOBS_REQ_INTERACT : WOBS_REQ_MISSING;
}

static inline void wobs_cook_requirements(const WorldAgent* a, uint8_t* out) {
    out[0] = wobs_cook_ingredient(a, OSRS_QUEST_VAR_COOK_MILK, WOBS_MILK);
    out[1] = wobs_cook_ingredient(a, OSRS_QUEST_VAR_COOK_EGG, WOBS_EGG);
    out[2] = wobs_cook_ingredient(a, OSRS_QUEST_VAR_COOK_FLOUR, WOBS_FLOUR);
}

static inline int wobs_wool_missing(const WorldAgent* a, uint32_t stage) {
    int need = (int)OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER].endstate - (int)stage;
    int held = (int)osrs_obj_inv_count(&a->inv, WOBS_BALL_OF_WOOL);
    return held < need ? need - held : 0;
}

static inline uint16_t wobs_courier_item(uint32_t stage) {
    return stage == 1 ? WOBS_AIR_TALISMAN : stage == 3 ? WOBS_RESEARCH_PACKAGE : WOBS_RESEARCH_NOTES;
}

/* Whether all items for this stage are present, not whether a partial hand-in
   is possible. Unmodelled stages have no inferred blocker. */
static inline int wobs_quest_requirement(const WorldAgent* a, int qid) {
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[qid];
    uint32_t stage = osrs_quest_var_get(a->quest, d->progress);
    if (stage <= d->unstartedstate || stage >= d->endstate) return WOBS_REQ_UNKNOWN;
    switch (qid) {
        case OSRS_QUEST_COOKSASSISTANT: {
            uint8_t items[3];
            wobs_cook_requirements(a, items);
            return items[0] == WOBS_REQ_MISSING || items[1] == WOBS_REQ_MISSING || items[2] == WOBS_REQ_MISSING
                       ? WOBS_REQ_MISSING : WOBS_REQ_INTERACT;
        }
        case OSRS_QUEST_SHEEPSHEARER: return wobs_wool_missing(a, stage) ? WOBS_REQ_MISSING : WOBS_REQ_INTERACT;
        case OSRS_QUEST_XMARKSTHESPOT: {
            /* Dig consumes the old clue only if carried. A banked or lost clue doesn't block the dig. */
            if (stage >= 2 && stage <= 5) return osrs_obj_inv_count(&a->inv, SKILL_FARM_SPADE) ? WOBS_REQ_INTERACT : WOBS_REQ_MISSING;
            uint16_t item = world_quest_xm_item(stage);
            if (item != OSRS_QUEST_NONE && !osrs_obj_inv_count(&a->inv, item)) return WOBS_REQ_MISSING;
            int slots = stage == 1 ? 1 : stage == 6 ? 2 : 3;
            return osrs_obj_inv_free_slots(&a->inv) < slots ? WOBS_REQ_SPACE : WOBS_REQ_INTERACT;
        }
        case OSRS_QUEST_RESTLESSGHOST:
            if (stage == 2) {
                if (a->worn.obj[OSRS_WEARPOS_FRONT] == WOBS_GHOSTSPEAK || osrs_obj_inv_count(&a->inv, WOBS_GHOSTSPEAK))
                    return WOBS_REQ_INTERACT;
                return WOBS_REQ_MISSING;
            }
            if (stage == 4) return osrs_obj_inv_count(&a->inv, WOBS_GHOST_SKULL) ? WOBS_REQ_INTERACT : WOBS_REQ_MISSING;
            return osrs_obj_inv_free_slots(&a->inv) ? WOBS_REQ_INTERACT : WOBS_REQ_SPACE;
        case OSRS_QUEST_RUNEMYSTERIES: {
            if (stage == 2 || stage == 4) return osrs_obj_inv_free_slots(&a->inv) ? WOBS_REQ_INTERACT : WOBS_REQ_SPACE;
            return osrs_obj_inv_count(&a->inv, wobs_courier_item(stage)) ? WOBS_REQ_INTERACT : WOBS_REQ_MISSING;
        }
        case OSRS_QUEST_DORICS:
            if (stage != 10) return WOBS_REQ_UNKNOWN;
            return osrs_obj_inv_count(&a->inv, 434) >= 6 && osrs_obj_inv_count(&a->inv, 436) >= 4 &&
                   osrs_obj_inv_count(&a->inv, 440) >= 2 ? WOBS_REQ_INTERACT : WOBS_REQ_MISSING;
        case OSRS_QUEST_DRUIDICRITUAL:
            if (stage == 2)
                for (uint16_t meat = 522; meat <= 525; meat++)
                    if (!osrs_obj_inv_count(&a->inv, meat)) return WOBS_REQ_MISSING;
            return WOBS_REQ_INTERACT;
        default: return WOBS_REQ_UNKNOWN;
    }
}

static inline uint8_t wobs_required_item(const WorldAgent* a, const WorldBank* bank, uint16_t obj) {
    return osrs_obj_inv_count(&a->inv, obj) ? WOBS_REQ_INTERACT : wb_count(bank, obj) ? WOBS_REQ_BANKED : WOBS_REQ_MISSING;
}

/* Milk, egg, flour (requested / held / handed in); wool shortfall (255 minus
   ten per missing ball); ghost and courier readiness; current clue/casket and spade. */
static inline void wobs_write_requirements(const WorldAgent* a, const WorldBank* bank, const WobsAgent* oa, uint8_t* out) {
    memset(out, 0, 8);
    if (!(oa->q_active[0] | oa->q_active[1] | oa->q_active[2])) return;
    if (osrs_quest_status(a->quest, OSRS_QUEST_COOKSASSISTANT) == OSRS_QUEST_IN_PROGRESS) {
        wobs_cook_requirements(a, out);
        static const uint16_t ingredients[] = {WOBS_MILK, WOBS_EGG, WOBS_FLOUR};
        for (int k = 0; k < 3; k++)
            if (out[k] == WOBS_REQ_MISSING && wb_count(bank, ingredients[k])) out[k] = WOBS_REQ_BANKED;
    }
    if (osrs_quest_status(a->quest, OSRS_QUEST_SHEEPSHEARER) == OSRS_QUEST_IN_PROGRESS) {
        uint32_t stage = osrs_quest_var_get(a->quest, OSRS_QUEST_DEFS[OSRS_QUEST_SHEEPSHEARER].progress);
        out[3] = (uint8_t)(255 - 10 * wobs_wool_missing(a, stage));
    }
    out[4] = (uint8_t)wobs_quest_requirement(a, OSRS_QUEST_RESTLESSGHOST);
    uint32_t ghost = osrs_quest_var_get(a->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RESTLESSGHOST].progress);
    if (out[4] == WOBS_REQ_INTERACT && ghost == 2 && a->worn.obj[OSRS_WEARPOS_FRONT] != WOBS_GHOSTSPEAK)
        out[4] = WOBS_REQ_UNWORN;
    if (out[4] == WOBS_REQ_MISSING && wb_count(bank, ghost == 2 ? WOBS_GHOSTSPEAK : WOBS_GHOST_SKULL)) out[4] = WOBS_REQ_BANKED;
    out[5] = (uint8_t)wobs_quest_requirement(a, OSRS_QUEST_RUNEMYSTERIES);
    if (out[5] == WOBS_REQ_MISSING) {
        uint32_t stage = osrs_quest_var_get(a->quest, OSRS_QUEST_DEFS[OSRS_QUEST_RUNEMYSTERIES].progress);
        if (wb_count(bank, wobs_courier_item(stage))) out[5] = WOBS_REQ_BANKED;
    }
    if (osrs_quest_status(a->quest, OSRS_QUEST_XMARKSTHESPOT) == OSRS_QUEST_IN_PROGRESS) {
        uint32_t stage = osrs_quest_var_get(a->quest, OSRS_QUEST_DEFS[OSRS_QUEST_XMARKSTHESPOT].progress);
        uint16_t item = world_quest_xm_item(stage);
        out[6] = item == OSRS_QUEST_NONE ? (uint8_t)wobs_quest_requirement(a, OSRS_QUEST_XMARKSTHESPOT)
                                         : wobs_required_item(a, bank, item);
        if ((stage >= 2 && stage <= 5) || (stage == 6 && out[6] == WOBS_REQ_MISSING))
            out[7] = wobs_required_item(a, bank, SKILL_FARM_SPADE);
        if (stage == 6 && out[6] == WOBS_REQ_INTERACT && osrs_obj_inv_free_slots(&a->inv) < 2) out[6] = WOBS_REQ_SPACE;
    }
}

/** Header A+3 is the displayed page or question string ID + 1 (zero for an untitled menu).
    Window slots carry the displayed object or the option strings in client order. */
static inline void wobs_modal_dialog(const World* w, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi) {
    const WorldAgent* a = &w->agents[agent];
    if (a->cold->modal_script == WORLD_SCRIPT_NPC_TRAVEL) {
        const WorldEnvNpcTravel* r = world_npc_travel_seen(a, a->cold->modal_target.handle, a->cold->modal_target.op, a->cold->modal_target.type);
        h[WOBS_MH_A] = r->n;
        int cabin_done = osrs_quest_status(a->quest, OSRS_QUEST_CABINFEVER) == OSRS_QUEST_DONE;
        uint32_t coins = osrs_obj_inv_count(&a->inv, WORLD_ENV_FARE_OBJ);
        for (int k = 0; k < r->n; k++) {
            const WorldEnvNpcTravelOpt* o = &WORLD_ENV_NPC_TRAVEL_OPT[r->first + k];
            const OsrsWorldEdge* g = &w->s->edges[o->edge];
            uint32_t d = g->dest;
            int half = g->source == OSRS_WORLD_EDGE_CHARTER_SHIPS && cabin_done;
            uint32_t fare = half ? o->fare / 2 : o->fare;
            wobs_rec(recs, k, WORLD_ENV_FARE_OBJ, wobs_log8((double)o->fare), (uint8_t)(osrs_world_tile_x(d) >> 6), (uint8_t)(osrs_world_tile_y(d) >> 6),
                     (uint8_t)osrs_world_tile_plane(d));
            mi[WIF_WIN + k] = (uint8_t)(coins >= fare && world_req_unmet_fare(a, g->req, half) == 0);
        }
        return;
    }
    if (a->cold->modal_script == WSO_S_JEWEL_PICK || a->cold->modal_script == WSO_S_JEWEL_CONFIRM) {
        uint16_t jewel = a->cold->modal_target.type;
        const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[wso_jewel(jewel)->family];
        if (a->cold->modal_script == WSO_S_JEWEL_PICK) {
            h[WOBS_MH_A] = f->dest_n;
            h[WOBS_MH_A + 1] = 128;
            for (int k = 0; k < f->dest_n; k++) {
                const WorldJewelDest* d = &WORLD_JEWEL_DESTS[f->dest_first + k];
                int open = wso_jewel_quest_open(a, d->quest);
                wobs_rec(recs, k, jewel, (uint8_t)(d->x >> 6), (uint8_t)(d->y >> 6), d->plane, open ? 255 : 0);
                mi[WIF_WIN + k] = (uint8_t)open;
            }
        } else {
            h[WOBS_MH_A] = 2;
            h[WOBS_MH_A + 1] = 255;
            const WorldJewelDest* d = &WORLD_JEWEL_DESTS[f->dest_first + a->cold->modal_target.op - 1];
            wobs_rec(recs, 0, jewel, (uint8_t)(d->x >> 6), (uint8_t)(d->y >> 6), d->plane, 255);
            wobs_rec(recs, 1, jewel, 0, 0, 0, 128);
            mi[WIF_WIN] = mi[WIF_WIN + 1] = 1;
        }
        return;
    }
    if (a->cold->modal_script == WORLD_SCRIPT_GAUNTLET_COLO) {
        if (!w->gauntlet_colo || agent >= w->gauntlet_colo->agent_cap) return;
        const WorldGcInst* inst = &w->gauntlet_colo->inst[agent];
        if (inst->modal_kind == GC_MODAL_COLO_DRAFT) {
            mi[WIF_BTN + WOBS_BTN_CLOSE] = 0;
            h[WOBS_MH_A] = inst->wave;
            h[WOBS_MH_A + 1] = 64;
            h[WOBS_MH_A + 2] = inst->chest_n;
            int cnt = 0;
            for (int k = 0; k < 3; k++) {
                int8_t mod = inst->draft_opt[k];
                if (mod >= 0 && mod < GC_MOD_COUNT) {
                    wobs_rec(recs, k, OSRS_OBJ_NONE, (uint8_t)(mod + 1), (uint8_t)(inst->mod_tier[mod] + 1), GC_COLO_MOD_MAX_TIER[mod], 255);
                    mi[WIF_WIN + k] = 1;
                    cnt++;
                }
            }
            if (inst->wave > 0 && inst->chest_n > 0) {
                wobs_rec(recs, 3, inst->chest[0].obj, wobs_qty8(inst->chest[0].qty), inst->chest_n, 0, 128);
                mi[WIF_WIN + 3] = 1;
                cnt++;
            }
            h[WOBS_MH_COUNT_LO] = (uint8_t)cnt;
            return;
        }
        if (inst->modal_kind == GC_MODAL_COLO_CLAIM) {
            mi[WIF_BTN + WOBS_BTN_CLOSE] = 0;
            h[WOBS_MH_A] = inst->wave;
            h[WOBS_MH_A + 1] = 128;
            h[WOBS_MH_A + 2] = inst->chest_n;
            h[WOBS_MH_COUNT_LO] = 1;
            for (int k = 0; k < inst->chest_n && k < WOBS_WIN; k++)
                wobs_rec(recs, k, inst->chest[k].obj, wobs_qty8(inst->chest[k].qty), 0, 0, 255);
            mi[WIF_WIN] = 1;
            return;
        }
        if (inst->modal_kind == GC_MODAL_SINGING_BOWL) {
            int cg = inst->mode == GC_MODE_CG;
            h[WOBS_MH_A] = cg ? 255 : 128;
            h[WOBS_MH_A + 1] = 192;
            h[WOBS_MH_COUNT_LO] = GC_BOWL_HALB_T3;
            for (uint8_t r = GC_BOWL_VIAL; r <= GC_BOWL_HALB_T3; r++) {
                GcBowlRecipe rec;
                gc_bowl_recipe(cg, r, &rec);
                int ok = gc_bowl_can_craft(a, cg, r);
                wobs_rec(recs, (int)(r - 1), rec.out, ok ? 255 : 0, (uint8_t)rec.need_sh, rec.need_res, r);
                mi[WIF_WIN + (int)(r - 1)] = (uint8_t)ok;
            }
            return;
        }
        return;
    }
    uint16_t node = world_quest_dialog_node(w, agent);
    if (node == OSRS_QUEST_NODE_END) return;
    const OsrsQuestNode* x = &OSRS_QUEST_NODES[node];
    h[WOBS_MH_A + 1] = x->kind == OSRS_QN_MENU ? 255 : 128;
    h[WOBS_MH_A + 2] = (uint8_t)(x->kind * 32);
    uint16_t text = OSRS_QUEST_NODE_TEXT[node];
    if (text != OSRS_QUEST_NONE) wobs_id(h + WOBS_MH_A + 3, text + 1u);
    if (x->kind != OSRS_QN_MENU) {
        mi[WIF_BTN + WOBS_BTN_CLOSE] = 0;
        if (x->kind == OSRS_QN_PAGE_OBJBOX) wobs_rec(recs, 0, x->b, 0, 0, 0, 0);
        return;
    }
    if (x->a > WOBS_DIALOG_OPTIONS) world_abort("dialogue menu with more options than WOBS_DIALOG_OPTIONS");
    h[WOBS_MH_A] = x->a;
    for (int k = 0; k < x->a; k++) {
        wobs_id(recs + k * WOBS_MREC_BYTES + 4, OSRS_QUEST_OPTIONS[x->b + k].text + 1u);
        mi[WIF_WIN + k] = 1;
    }
}

static inline void wobs_modal_make(const World* w, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    const WskAgent* sa = &w->skill->agents[agent];
    uint16_t live = wsk_fac_live(w, &sa->fac);
    h[WOBS_MH_COUNT_LO] = sa->menu_n;
    uint32_t max_actions = 0;
    for (int k = 0; k < sa->menu_n; k++) {
        const SkillRow* row = &SKILL_ROWS[sa->menu[k]];
        int ok = live != WORLD_NONE16 && wsk_refusal(w, agent, sa->menu[k], live) == WORLD_MSG_NONE;
        uint32_t actions = wsk_makeable(w, agent, row);
        if (ok && actions > max_actions) max_actions = actions;
        wobs_rec(recs, k, SKILL_IO[row->io_first + row->in_count].obj, wobs_log8((double)actions), row->level,
                 wobs_log8((double)row->xp_tenths / 10.0), ok ? 255 : 0);
        mi[WIF_WIN + k] = (uint8_t)ok;
    }
    /* COUNT is shared across rows. Finite jobs store a 16-bit action count; All runs until inputs run out. */
    for (int amt = 0; amt < WE_AMT_ALL && WE_AMOUNT_UNITS[amt] <= UINT16_MAX && WE_AMOUNT_UNITS[amt] <= max_actions; amt++)
        mc[amt + 1] = 1;
    mc[WE_AMT_ALL + 1] = max_actions != 0;
}

/** Construction's BUILD modal: header A the menu kind x32, the picked room and its turns x64 while placing; records furniture options (obj,
    buildable, level, log xp), rooms (obj, buildable, level, log cost), the furniture or room a removal confirms, or planks (obj, log
    affordable, 0, log price). Windows are the entries, placing: build, turn clockwise, turn anticlockwise, cancel; removal: yes, no. */
static inline void wobs_modal_build(const World* w, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    const WcnAgent* ca = &w->con->agents[agent];
    const WcnHouse* hs = &w->con->houses[agent];
    const WcnRoom* r = &hs->rooms[ca->room];
    int n = 0;
    h[WOBS_MH_A] = (uint8_t)(ca->menu * 32);
    switch ((WcnMenu)ca->menu) {
        case WCN_MENU_FURNITURE:
            n = wcn_hotspot(r, ca->slot)->opt_n;
            for (int k = 0; k < n; k++) {
                const WcnOptRow* o = wcn_opt(r, ca->slot, k);
                wobs_rec(recs, k, o->obj, (uint8_t)(wcn_buildable(w, agent, o) * 255), o->level, wobs_log8((double)o->xp_tenths / 10.0), 0);
            }
            break;
        case WCN_MENU_ROOM:
            n = WCN_ROOM_COUNT;
            for (int k = 0; k < n; k++)
                wobs_rec(recs, k, WCN_ROOMS[k].obj, (uint8_t)(wcn_entry_ok(w, agent, k) * 255), WCN_ROOMS[k].level, wobs_log8((double)WCN_ROOMS[k].cost), 0);
            break;
        case WCN_MENU_PLACE:
            n = WCN_PLACE_N;
            h[WOBS_MH_A + 1] = (uint8_t)((ca->pick + 1) * 8);
            h[WOBS_MH_A + 3] = (uint8_t)(ca->rot * 64);
            wobs_rec(recs, 0, WCN_ROOMS[ca->pick].obj, (uint8_t)(ca->rot * 64), WCN_ROOMS[ca->pick].level,
                     wobs_log8((double)WCN_ROOMS[ca->pick].cost), 255);
            break;
        case WCN_MENU_REMOVE:
            n = WCN_CONFIRM_N;
            wobs_rec(recs, 0, wcn_opt(r, ca->slot, r->furn[ca->slot] - 1)->obj, 0, 0, 0, 0);
            break;
        case WCN_MENU_REMOVE_ROOM:
            n = WCN_CONFIRM_N;
            wobs_rec(recs, 0, WCN_ROOMS[r->type].obj, 0, 0, 0, 0);
            break;
        case WCN_MENU_PLANKS:
            n = WCN_PLANK_COUNT;
            for (int k = 0; k < n; k++)
                wobs_rec(recs, k, WCN_PLANKS[k].plank, wobs_log8((double)wcn_planks_affordable(w, agent, k)), 0, wobs_log8((double)WCN_PLANKS[k].price), 0);
            memset(mc + 1, 1, WE_AMT_COUNT - 1);
            break;
    }
    h[WOBS_MH_COUNT_LO] = (uint8_t)n;
    for (int k = 0; k < n; k++) mi[WIF_WIN + k] = (uint8_t)wcn_entry_ok(w, agent, k);
}

/** The combination lock (OSRS_QN_LOCK): entry count the wheel count n, header A + k 9 x (1 + the letter on wheel k, A = 0); window slots 2k
    and 2k + 1 turn wheel k down and up, 2n is Confirm. */
static inline void wobs_modal_lock(const World* w, uint32_t agent, uint8_t* h, uint8_t* mi) {
    const WorldAgent* a = &w->agents[agent];
    int n = OSRS_QUEST_NODES[a->cold->modal_arg].a;
    h[WOBS_MH_COUNT_LO] = (uint8_t)n;
    for (int k = 0; k < n; k++) h[WOBS_MH_A + k] = (uint8_t)(9 * (1 + (a->cold->lock >> 5 * k & 31u)));
    memset(mi + WIF_WIN, 1, (size_t)(2 * n + 1));
}

/** Slayer Rewards: header A the log8 points; records the window's entries (WORLD_SLAYER_E_* order: unlocks, item rewards, cancel, block,
    unblock per slot): obj (the unlock's icon, the item, none for the task buttons), log8 cost, 255 owned (an unlock bought, a slot holding a
    blocked task), 255 affordable. A window is legal when world_slayer_entry_ok; COUNT 1..50 sets of an item. */
static inline void wobs_modal_slayer(const World* w, WobsAgent* oa, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi, uint8_t* mc) {
    const WorldAgent* a = &w->agents[agent];
    const WorldSlayer* s = &a->slayer;
    int visible = wobs_window(oa, h, mi, WORLD_SLAYER_ENTRIES);
    h[WOBS_MH_A] = wobs_log8((double)s->points);
    for (int k = 0; k < visible; k++) {
        int e = wobs_page_slot(oa, k), owned = 0;
        uint16_t obj = OSRS_OBJ_NONE;
        uint32_t cost = 0;
        if (e < WORLD_SLAYER_E_ITEM) obj = WORLD_SLAYER_UNLOCKS[e].icon, cost = WORLD_SLAYER_UNLOCKS[e].cost, owned = world_slayer_has(s, (uint8_t)e);
        else if (e < WORLD_SLAYER_E_CANCEL) obj = WORLD_SLAYER_ITEMS[e - WORLD_SLAYER_E_ITEM].obj, cost = WORLD_SLAYER_ITEMS[e - WORLD_SLAYER_E_ITEM].cost;
        else if (e == WORLD_SLAYER_E_CANCEL) cost = WORLD_SLAYER_CANCEL_COST;
        else if (e == WORLD_SLAYER_E_BLOCK) cost = WORLD_SLAYER_BLOCK_COST;
        else owned = s->blocked[e - WORLD_SLAYER_E_UNBLOCK] != 0;
        uint8_t b5 = e == WORLD_SLAYER_E_CANCEL ? 64 : e == WORLD_SLAYER_E_BLOCK ? 128 : e >= WORLD_SLAYER_E_UNBLOCK ? 192 : 0;
        wobs_rec(recs, k, obj, wobs_log8((double)cost), owned ? 255 : 0, s->points >= cost ? 255 : 0, b5);
        mi[WIF_WIN + k] = (uint8_t)world_slayer_entry_ok(a, e);
    }
    memset(mc + 1, 1, WE_AMT_50 + 1);
}

/** Office: log8 GP amounts (no platinum), separate prices for stored items and a live grave. During the first loss,
    INTRO bytes are 255 for the remaining WIN choices (fee, duration, protection, leave). Otherwise each WIN record
    shows the item, quantity, fee, remaining charges and whether the agent can take it. INV offers one item. */
static inline void wobs_modal_office(const World* w, WobsAgent* oa, const WobsStatic* st, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi) {
    const WorldAgent* a = &w->agents[agent];
    const WorldOffice* o = &w->combat.offices[agent];
    const WorldGrave* g = &w->combat.graves[agent];
    h[WOBS_OFFICE_COFFER] = wobs_log8_u64(st, o->coffer);
    h[WOBS_OFFICE_FEE] = wobs_log8_u64(st, world_office_fee(o, NULL));
    h[WOBS_OFFICE_HELD_GP] = wobs_log8_u64(st, osrs_obj_inv_count(&a->inv, WE_OBJ_COINS));
    h[WOBS_OFFICE_BANK_GP] = wobs_log8_u64(st, w->banks[agent].coins_count);
    if (g->n) {
        h[WOBS_OFFICE_GRAVE] = 255;
        h[WOBS_OFFICE_GRAVE_FEE] = wobs_log8_u64(st, world_grave_fee(g, NULL));
        h[WOBS_OFFICE_TRANSFER_FEE] = wobs_log8_u64(st, world_grave_transfer_fee(w, agent));
    }
    if (world_death_intro_active(a)) {
        uint8_t intro = a->cold->death_intro;
        mi[WIF_BTN + WOBS_BTN_CLOSE] = 0;
        for (int k = 0; k < 4; k++) {
            if (k == 3 ? intro != WORLD_DEATH_INTRO_LEAVE : !(intro & (1u << k))) continue;
            mi[WIF_WIN + k] = 1;
            h[WOBS_OFFICE_INTRO_FEE + k] = 255;
            h[WOBS_MH_COUNT_LO]++;
        }
        return;
    }
    int visible = wobs_window(oa, h, mi, o->n);
    mi[WIF_BTN + WOBS_BTN_GE_CONFIRM] = g->n != 0;
    for (int k = 0; k < visible; k++) {
        int slot = wobs_page_slot(oa, k);
        uint16_t obj = o->obj[slot];
        uint32_t count = o->count[slot], vars = o->vars[slot];
        uint64_t fee = world_office_fee_entry(obj, count, vars);
        mi[WIF_WIN + k] = (uint8_t)world_office_can_reclaim(w, agent, slot);
        wobs_rec(recs, k, obj, wobs_qty8_fast(st, count), wobs_log8_u64(st, fee),
                 st->charged[obj] ? wobs_qty8_fast(st, world_obj_shown_charges(obj, vars)) : 0, mi[WIF_WIN + k] ? 255 : 0);
    }
    for (uint16_t k = 0; k < WOBS_INV; k++)
        mi[WIF_INV + k] = a->inv.obj[k] != OSRS_OBJ_NONE && we_office_offer_value(w, agent, k) != 0;
    mi[WIF_BTN + WOBS_BTN_GE_COLLECT_INV] = o->n && world_office_can_reclaim(w, agent, -1);
}

/** Check uses the Office grave quote and payment fields. A row's price includes the remaining per-grave cap. */
static inline void wobs_modal_grave(const World* w, WobsAgent* oa, const WobsStatic* st, uint32_t agent, uint8_t* h, uint8_t* recs, uint8_t* mi) {
    const WorldGrave* g = &w->combat.graves[agent];
    h[WOBS_OFFICE_GRAVE_FEE] = wobs_log8_u64(st, world_grave_fee(g, NULL));
    h[WOBS_OFFICE_COFFER] = wobs_log8_u64(st, w->combat.offices[agent].coffer);
    h[WOBS_OFFICE_HELD_GP] = wobs_log8_u64(st, osrs_obj_inv_count(&w->agents[agent].inv, WE_OBJ_COINS));
    h[WOBS_OFFICE_BANK_GP] = wobs_log8_u64(st, w->banks[agent].coins_count);
    int visible = wobs_window(oa, h, mi, g->n);
    int reachable = world_grave_in_reach(w, agent);
    uint8_t moved[WORLD_GRAVE_SLOTS];
    uint64_t fee;
    for (int k = 0; k < visible; k++) {
        int slot = wobs_page_slot(oa, k);
        uint16_t obj = g->obj[slot];
        WorldReclaim plan = world_reclaim_plan(w, agent, 1, slot, moved, &fee);
        mi[WIF_WIN + k] = reachable && plan == WORLD_RECLAIM_OK;
        wobs_rec(recs, k, obj, wobs_qty8_fast(st, g->count[slot]), wobs_log8_u64(st, fee),
                 st->charged[obj] ? wobs_qty8_fast(st, world_obj_shown_charges(obj, g->vars[slot])) : 0, mi[WIF_WIN + k] ? 255 : 0);
    }
    mi[WIF_BTN + WOBS_BTN_GE_COLLECT_INV] = reachable && world_reclaim_plan(w, agent, 1, -1, moved, &fee) == WORLD_RECLAIM_OK;
}

/** The modal header and records with the IFACE and COUNT masks: rewritten every tick a modal is open, cleared once when it closes.
    Buttons wait while the agent is delayed (world_agent_input), so both heads are noop-only then. */
static inline void wobs_write_modal(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, uint8_t* obs, uint8_t* mask) {
    const WorldAgent* a = &w->agents[agent];
    WorldModal m = (WorldModal)a->modal;
    if (m == oa->modal_seen && m == WORLD_MODAL_NONE && !oa->fresh) return;
    if (m != oa->modal_seen) oa->page = 0, oa->letter = WOBS_NO_LETTER;
    oa->modal_seen = (uint8_t)m;
    uint8_t *h = obs + WOBS_MH_AT, *recs = obs + WOBS_MREC_AT, *mi = mask + WMASK_IFACE, *mc = mask + WMASK_COUNT;
    memset(h, 0, WOBS_SIDE_AT - WOBS_MH_AT);
    memset(recs, 0, WOBS_MREC * WOBS_MREC_BYTES);
    memset(mi, 0, WACT_IFACE);
    memset(mc, 0, WACT_COUNT);
    if (m != WORLD_MODAL_NONE) mi[WIF_BTN + WOBS_BTN_CLOSE] = 1;
    switch (m) {
        case WORLD_MODAL_BANK: wobs_modal_bank(w, oa, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_SHOP: wobs_modal_shop(w, oa, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_GE: wobs_modal_ge(w, oa, o->st, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_TRADE: wobs_modal_trade(w, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_DIALOG: wobs_modal_dialog(w, agent, h, recs, mi); break;
        case WORLD_MODAL_MAKE: wobs_modal_make(w, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_BUILD: wobs_modal_build(w, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_SLAYER: wobs_modal_slayer(w, oa, agent, h, recs, mi, mc); break;
        case WORLD_MODAL_LOCK: wobs_modal_lock(w, agent, h, mi); break;
        case WORLD_MODAL_OFFICE: wobs_modal_office(w, oa, o->st, agent, h, recs, mi); break;
        case WORLD_MODAL_GRAVE: wobs_modal_grave(w, oa, o->st, agent, h, recs, mi); break;
        default: break;
    }
    if (a->delay_state == WORLD_DELAY_ACTIVE || a->c.life != WORLD_LIFE_ALIVE) {
        memset(mi, 0, WACT_IFACE);
        memset(mc, 0, WACT_COUNT);
    }
    mi[0] = mc[0] = 1;
}

enum { WOBS_SIDE_CD = 64, WOBS_PRAYER_CD = 16, WOBS_UNEQUIP_CD = 8 };

static inline void wobs_sync_book(const World* w, const WobsStatic* st, WobsAgent* oa, uint32_t agent, SkillBook book, uint8_t* ms) {
    const WorldAgent* a = &w->agents[agent];
    const uint8_t* live = st->book[book];
    const WsoIndex* ix = w->skill->other->ix;
    if (!oa->book_stale) return;
    if (oa->spells_drawn == WOBS_SPELLS_HELD)
        for (int i = 0; i < oa->n_held; i++) ms[1 + oa->held[i]] = 0;
    oa->n_held = 0;
    int magic = a->p.current[OSRS_SKILL_MAGIC];
    const uint8_t* lv = st->book_level[book];
    for (int i = 0; i < st->n_book[book] && lv[i] <= magic; i++) {
        uint8_t k = live[i];
        if (!wso_book_held(w, agent, book, k)) continue;
        if (ix->book[book][k] == WSO_BOOK_ON_ITEM) {
            uint16_t row = SKILL_BOOKS[book][k];
            int slot = 0;
            for (; slot < WOBS_INV; slot++)
                if (wso_book_item_ok(w, agent, row, slot)) break;
            if (slot == WOBS_INV) continue;
        }
        oa->held[oa->n_held++] = k;
    }
    oa->book_stale = 0;
}

static inline void wobs_write_side(const WobsStatic* st, WobsAgent* oa, const WorldAgent* a, SkillBook book, uint32_t tick, uint32_t area,
                                   uint8_t* obs, uint8_t* m) {
    int modal_open = a->modal != WORLD_MODAL_NONE;
    int delayed = a->delay_state == WORLD_DELAY_ACTIVE;
    int blocked = modal_open || delayed;
    int run_cd_ok = tick >= oa->side_run_cd;
    int retal_cd_ok = tick >= oa->side_retal_cd;
    int style_cd_ok = tick >= oa->side_style_cd;
    int spec_cd_ok = tick >= oa->side_spec_cd;
    int ac_cd_ok = tick >= oa->side_ac_cd;
    int acd_cd_ok = tick >= oa->side_acd_cd;
    int prayer_cd_ok = tick >= oa->side_prayer_cd;
    int run_ok = !blocked && run_cd_ok && a->move_speed != WORLD_MOVE_RUN && a->p.run_energy >= 20 * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
    int spec_ok = !blocked && spec_cd_ok && world_spec_clickable(a);
    int attack_ix = (a->ix.kind == WORLD_TARGET_PLAYER && (a->ix.op == WORLD_PLAYER_ATTACK_OP || a->ix.op == WORLD_OP_SPELL)) ||
                    (a->ix.kind == WORLD_TARGET_NPC && a->ix.op && (st->npc_attack_op[wobs_npc_row(a->ix.type)] >> (a->ix.op - 1) & 1));
    int prayer_combat_ok = (a->c.pvn_last && tick <= a->c.pvn_last + 12u) || (a->c.pvp_last && tick <= a->c.pvp_last + 12u) ||
                           a->c.in_n > 0 || (area & OSRS_WORLD_AREA_WILDERNESS) != 0 || attack_ix || oa->npc_threat != 0;
    oa->prayer_combat_ok = (uint8_t)prayer_combat_ok;
    obs[WOBS_EXT_FLAGS + 3] = prayer_combat_ok ? 255 : 0;
    int ac_has_spell = 0;
    if (world_autocast_book(a, book)) {
        for (int i = 0; i < oa->n_held; i++)
            if (world_autocastable(a, SKILL_BOOKS[book][oa->held[i]])) { ac_has_spell = 1; break; }
    }
    uint64_t k0 = (uint64_t)a->c.prayers << 32 | ((uint64_t)(a->p.current[OSRS_SKILL_PRAYER] > 0) << 31) |
                  ((uint64_t)(uint8_t)a->p.base[OSRS_SKILL_PRAYER] << 24) | ((uint64_t)a->p.special_energy << 16) |
                  (uint64_t)a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    uint64_t k1 = (uint64_t)a->c.spec_obj | ((uint64_t)a->c.autocast_row << 16) | ((uint64_t)book << 32) |
                  ((uint64_t)(a->c.life == WORLD_LIFE_ALIVE) << 34) | ((uint64_t)a->c.autocast_pick << 35) |
                  ((uint64_t)a->c.autocast << 37) | ((uint64_t)a->c.auto_retaliate << 39) |
                  ((uint64_t)blocked << 40) | ((uint64_t)run_ok << 41) | ((uint64_t)spec_ok << 42) |
                  ((uint64_t)a->c.stance_pending << 43) | ((uint64_t)style_cd_ok << 46) | ((uint64_t)retal_cd_ok << 47) |
                  ((uint64_t)ac_cd_ok << 48) | ((uint64_t)acd_cd_ok << 49) | ((uint64_t)ac_has_spell << 50) |
                  ((uint64_t)prayer_cd_ok << 51) | ((uint64_t)prayer_combat_ok << 52);
    uint64_t k2 = (uint64_t)a->move_speed;
    if (!oa->fresh && !oa->delay_drawn && k0 == oa->side_k0 && k1 == oa->side_k1 && k2 == oa->side_k2 && a->c.stances == oa->side_stances) return;
    oa->side_k0 = k0, oa->side_k1 = k1, oa->side_k2 = k2, oa->side_stances = a->c.stances;
    uint8_t* s = obs + WOBS_SIDE_AT;
    int alive = a->c.life == WORLD_LIFE_ALIVE, tab = alive && a->c.autocast_pick == WORLD_CAST_MANUAL;
    int casts = world_autocast(a) != WORLD_NONE16, stance = casts ? 0 : world_stance_slot(a);
    int eff_stance = a->c.stance_pending ? (int)a->c.stance_pending - 1 : stance;
    m[0] = 1;
    m[WACT_SIDE_RUN] = (uint8_t)run_ok;
    m[WACT_SIDE_SPECIAL] = (uint8_t)(alive && spec_ok);
    m[WACT_SIDE_RETALIATE] = (uint8_t)(!blocked && tab && retal_cd_ok);
    for (int k = 0; k < WOBS_STYLES; k++) {
        if (k) s[WOBS_PRAYERS + k - 1] = k == stance ? 255 : 0;
        m[WACT_SIDE_STYLE + k] = (uint8_t)(!blocked && tab && style_cd_ok && world_stance_legal(a, k) && (casts || k != eff_stance));
    }
    m[WACT_SIDE_AUTOCAST] = (uint8_t)(!blocked && alive && (!tab || (ac_cd_ok && ac_has_spell)));
    m[WACT_SIDE_AUTOCAST_DEFENSIVE] = (uint8_t)(!blocked && alive && (!tab || (acd_cd_ok && ac_has_spell)));
    obs[WOBS_SIDE_AUTOCAST] = !casts ? 0 : a->c.autocast == WORLD_CAST_DEFENSIVE ? 255 : 128;
    obs[WOBS_SIDE_CHOOSER] = a->c.autocast_pick == WORLD_CAST_MANUAL ? 0 : a->c.autocast_pick == WORLD_CAST_DEFENSIVE ? 255 : 128;
    uint32_t on = a->c.prayers;
    uint32_t usable = (prayer_combat_ok && a->p.current[OSRS_SKILL_PRAYER] > 0) ? st->prayer_level[a->p.base[OSRS_SKILL_PRAYER]] : 0;
    uint32_t ok = (alive && !blocked && prayer_cd_ok) ? (on | usable) : 0;
    for (int j = 0; j < WOBS_PRAYERS / 8; j++) {
        uint64_t shown = st->byte_bits[on >> 8 * j & 0xFF], legal = st->byte_bits[ok >> 8 * j & 0xFF] & 0x0101010101010101ull;
        memcpy(s + 8 * j, &shown, 8);
        memcpy(m + WACT_SIDE_PRAYER + 8 * j, &legal, 8);
    }
    obs[WOBS_SIDE_RETALIATE] = a->c.auto_retaliate ? 0 : 255;
    obs[WOBS_SIDE_SPEC_ON] = world_spec_on(a) ? 255 : 0;
}

static inline uint8_t wobs_use_legal(const World* w, WorldTarget t) {
    return world_target_script(w, &t, WORLD_TRIGGER_OP) || world_target_script(w, &t, WORLD_TRIGGER_AP);
}

enum { WOBS_LEGAL_SPELL_NPC = 1, WOBS_LEGAL_USE_HELD = 2, WOBS_LEGAL_USE_NPC = 4 };

/* Only memoize the binding. Combat locks and available recipes depend on the agent and tick. */
enum { WOBS_BIND_NONE, WOBS_BIND_DIRECT, WOBS_BIND_HELD, WOBS_BIND_CAST };

static inline uint8_t wobs_legal_memo(const World* w, WobsWorld* o, uint64_t key, WorldTarget t) {
    uint64_t* slot = &o->legal[(uint32_t)world_mix64(key) & o->legal_mask];
    uint64_t e = __atomic_load_n(slot, __ATOMIC_RELAXED);
    if ((e & ~(3ull << 62)) != key) {
        uint16_t script = world_target_script(w, &t, WORLD_TRIGGER_OP);
        if (!script) script = world_target_script(w, &t, WORLD_TRIGGER_AP);
        uint8_t binding = !script ? WOBS_BIND_NONE : script == WSK_S_HELD ? WOBS_BIND_HELD : script == WSO_S_CAST ? WOBS_BIND_CAST : WOBS_BIND_DIRECT;
        e = key | (uint64_t)binding << 62;
        __atomic_store_n(slot, e, __ATOMIC_RELAXED);
    }
    return (uint8_t)(e >> 62);
}

static inline int wobs_spell_npc_legal(const World* w, WobsWorld* o, uint32_t agent, const WobsNpcRec* n, uint16_t row, WobsAttackInput input) {
    if (n->mode == WORLD_NPC_DYING) return 0;
    uint32_t i = n->idx;
    uint16_t type = world_npc_type(w, i);
    uint64_t key = (uint64_t)WOBS_LEGAL_SPELL_NPC << 48 | (uint64_t)row << 32 | (uint64_t)type << 16 | w->combat.npc[i].def;
    uint8_t binding = wobs_legal_memo(w, o, key, (WorldTarget){.handle = i, .type = type, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_SPELL, .use_obj = row});
    return binding == WOBS_BIND_CAST ? wobs_attack_legal(w, o, agent, WORLD_TARGET_NPC, i, input) : binding == WOBS_BIND_DIRECT;
}

static inline uint8_t wobs_use_held_legal(const World* w, WobsWorld* o, uint32_t agent, uint16_t use, uint16_t obj, uint8_t from,
                                          uint32_t dst_slot, int tile_fire_ok, int combat_makex) {
    uint64_t key = (uint64_t)WOBS_LEGAL_USE_HELD << 48 | (uint64_t)use << 32 | (uint64_t)obj << 16;
    WorldTarget t = {.handle = dst_slot, .type = obj, .kind = WORLD_TARGET_HELD, .op = WORLD_OP_USE, .use_obj = use, .use_slot = from};
    uint8_t binding = wobs_legal_memo(w, o, key, t);
    if (binding != WOBS_BIND_HELD) return binding == WOBS_BIND_DIRECT;

    const WskIndex* ix = w->skill->ix;
    uint32_t pk = wsk_pair_key(obj, use);
    int only = -1;
    for (uint32_t i = wsk_lower_bound(ix->pairs, ix->pair_n, (uint64_t)pk << 32); i < ix->pair_n && ix->pairs[i] >> 32 == pk; i++) {
        int r = (int)(uint32_t)ix->pairs[i];
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind == SKILL_ROW_FIREMAKING) return tile_fire_ok && wsk_startable(w, agent, r, 0);
        if (!combat_makex) {
            if (wsk_startable(w, agent, r, 0)) return 1;
            continue;
        }
        /* wsk_held builds the menu before checking levels or tools. Two distinct entries always need make-X. */
        if (r == only || !wsk_inputs_held(w, agent, row) || !wsk_gate_open(w, agent, r)) continue;
        if (only >= 0) return 0;
        only = r;
    }
    return only >= 0 && wsk_direct_recipe(w, agent, &SKILL_ROWS[only]) && wsk_startable(w, agent, only, 0);
}

static inline void wobs_write_consume(const World* w, const WobsWorld* o, WobsAgent* oa, uint32_t agent, int inv_chg, uint8_t* mask) {
    if (oa->sel != WOBS_SEL_NONE) return;
    const WorldAgent* a = &w->agents[agent];
    uint32_t cbits = oa->inv_consume_bits;
    int need_base = oa->fresh || inv_chg || oa->sel_key_drawn || oa->delay_drawn || oa->modal_drawn;
    if (!cbits) {
        if (need_base || oa->consume_sig_seen != 0) {
            mask[WMASK_EAT] = mask[WMASK_DRINK] = 1;
            memset(mask + WMASK_EAT + 1, 0, WOBS_INV);
            memset(mask + WMASK_DRINK + 1, 0, WOBS_INV);
            oa->consume_sig_seen = 0;
        }
        return;
    }
    int in_wildy = (o->agent_rec[agent].area & OSRS_WORLD_AREA_WILDERNESS) != 0;
    int combat_ok = oa->prayer_combat_ok || a->c.in_n > 0 ||
                    (a->c.pvn_last && w->tick <= a->c.pvn_last + 32u) ||
                    (a->c.pvp_last && w->tick <= a->c.pvp_last + 32u);
    if (oa->fresh || oa->consume_skill_dirty) {
        uint64_t sh0 = 0;
        for (int s = 0; s < OSRS_SKILL_COUNT; s++) {
            uint32_t d = (uint32_t)(uint16_t)a->p.current[s] | ((uint32_t)(uint16_t)a->p.base[s] << 16);
            sh0 = sh0 * 0x9E3779B97F4A7C15ull ^ d;
        }
        oa->consume_skill_hash = sh0;
        oa->consume_skill_dirty = 0;
    }
    uint64_t sh = oa->consume_skill_hash;
    uint32_t af_until = a->c.q->super_antifire_until > a->c.q->antifire_until ? a->c.q->super_antifire_until : a->c.q->antifire_until;
    uint32_t af_rem = af_until > w->tick ? af_until - w->tick : 0u;
    uint32_t saf_rem = a->c.q->super_antifire_until > w->tick ? a->c.q->super_antifire_until - w->tick : 0u;
    int in_cox = cox_potion_member(w, agent) >= 0;
    int in_toa = world_toa_has_agent(w, agent);
    int on_diet = in_toa && world_toa_blocks_consume(w, agent, OSRS_CONSUMABLE_FOOD);
    uint64_t flags = ((uint64_t)(a->p.food_timer > 0) << 0) |
                     ((uint64_t)(a->p.karambwan_timer > 0) << 1) |
                     ((uint64_t)(a->p.potion_timer > 0) << 2) |
                     ((uint64_t)in_wildy << 3) |
                     ((uint64_t)combat_ok << 4) |
                     ((uint64_t)(a->c.toxin != WORLD_TOXIN_NONE) << 5) |
                     ((uint64_t)(a->c.disease_level > 0) << 6) |
                     ((uint64_t)(a->p.run_energy < OSRS_RUN_ENERGY_FULL) << 7) |
                     ((uint64_t)(a->c.q->poison_immune_until <= w->tick) << 8) |
                     ((uint64_t)(a->c.q->venom_immune_until <= w->tick) << 9) |
                     ((uint64_t)(af_rem <= 300u) << 10) |
                     ((uint64_t)(af_rem <= 600u) << 11) |
                     ((uint64_t)(saf_rem <= 150u) << 12) |
                     ((uint64_t)(saf_rem <= 300u) << 13) |
                     ((uint64_t)on_diet << 14) |
                     ((uint64_t)in_cox << 15) |
                     ((uint64_t)in_toa << 16);
    uint64_t sig = world_mix64(sh ^ (flags * 0xBF58476D1CE4E5B9ull)) | 1ull;
    if (!need_base && sig == oa->consume_sig_seen) return;
    oa->consume_sig_seen = sig;
    mask[WMASK_EAT] = mask[WMASK_DRINK] = 1;
    memset(mask + WMASK_EAT + 1, 0, WOBS_INV);
    memset(mask + WMASK_DRINK + 1, 0, WOBS_INV);
    const WobsStatic* st = o->st;
    for (uint32_t bm = cbits; bm; bm &= bm - 1) {
        int i = __builtin_ctz(bm);
        uint16_t obj = a->inv.obj[i];
        const OsrsConsumable* c = world_consumable(obj);
        /* Raid-only rows are excluded from OSRS_CONSUMABLES. Salts, silk and scarabs use INV op 1, not Drink. */
        if (!c && (cox_is_potion(obj) || toa_is_supply_item(obj))) {
            int allowed = cox_is_potion(obj) ? in_cox && cox_potion_hp_ok(&a->p, obj) : in_toa;
            int ready = allowed && world_consume_ready(&a->p, OSRS_CONSUMABLE_POTION);
            if (world_iop_verb(obj, 1) == WORLD_ENV_OBJ_VERB_DRINK) mask[WMASK_DRINK + 1 + i] = (uint8_t)ready;
            else mask[WMASK_INV + 1 + i * WOBS_OPS] = (uint8_t)ready;
            continue;
        }
        if (__builtin_expect(on_diet, 0) && c && world_toa_blocks_consume(w, agent, c->kind)) continue;
        if (!wobs_consume_ok_ex(a, c, in_wildy, combat_ok, w->tick)) continue;
        uint8_t m = st->inv_mask[obj];
        mask[WMASK_EAT + 1 + i] = (m >> (WOBS_OPS + 1)) & 1;
        mask[WMASK_DRINK + 1 + i] = (m >> (WOBS_OPS + 2)) & 1;
    }
}

static inline uint8_t wobs_use_loc_legal(const World* w, const WobsStatic* st, WobsAgent* oa, uint32_t agent, int k, uint16_t use, uint8_t from, int zx0, int zy0) {
    const WobsLoc* l = &oa->loc[k];
    uint16_t def = l->def;
    if (!st->loc_use[def]) return 0;
    if ((l->live_flags & WOBS_LF_FACILITY) && wobs_loc_lumbridge_locked(w, agent, l->shown)) return 0;
    int exact = __builtin_expect(w->cox != NULL, 0) || (l->flags & WOBS_LOC_EXACT);
    uint8_t binding = exact ? 0 : wobs_pair_get(&st->use_loc_tab, use, def);
    if (!exact && !binding) return 0;
    int facility = (l->live_flags & WOBS_LF_FACILITY) && (st->obj_fac_mask[use] & w->skill->ix->def_facility[l->shown]);
    int farm = (l->live_flags & WOBS_LF_FARM) && (w->skill->other->ix->obj_use[use] & WSO_USE_FARM);
    if (exact || facility || farm) {
        WorldTarget t = {.tile = l->tile, .type = def, .kind = WORLD_TARGET_LOC, .op = WORLD_OP_USE,
                         .shape_angle = l->shape_angle, .use_obj = use, .use_slot = from};
        uint16_t direct = world_target_script(w, &t, WORLD_TRIGGER_OP);
        if (exact) {
            binding = wobs_loc_use_binding(w, &t, direct);
            if (!binding) return 0;
        }
        if (facility && direct == WSK_S_FACILITY && !wobs_fac_obj_ok(w, agent, use, w->skill->ix->def_facility[l->shown])) return 0;
        if (farm && direct == WSO_S_FARM_USE && !wobs_farm_use_ok(w, agent, l, use)) return 0;
    }
    return (uint8_t)((binding & 2u) || wobs_loc_reach_cached(w, oa, k, zx0, zy0));
}

static inline uint8_t wobs_use_npc_legal(const World* w, WobsWorld* o, uint32_t agent, const WobsNpcRec* n, uint16_t use, uint8_t from) {
    if (n->mode == WORLD_NPC_DYING) return 0;
    if (!n->owner) {
        if (!o->st->npc_row_use[n->row]) return 0;
        uint8_t binding = wobs_pair_get(&o->st->use_npc_tab, use, n->row);
        if (binding != 2) return binding;
        const OsrsQuestMulti* multi = o->st->npc_multi[n->row];
        uint16_t view = OSRS_QUEST_MULTI_TYPES[world_quest_view_slot(&w->agents[agent], multi)];
        return world_quest_npc_entry(OSRS_QT_USE_ON_NPC, multi->base, view, use, 0) ||
               world_quest_npc_entry(OSRS_QT_USE_ON_NPC, multi->base, view, use, OSRS_QUEST_OP_AP);
    }
    uint32_t idx = n->idx;
    uint16_t type = world_npc_type(w, idx);
    uint64_t key = (uint64_t)WOBS_LEGAL_USE_NPC << 48 | (uint64_t)use << 32 | (uint64_t)type << 16 | w->combat.npc[idx].def;
    WorldTarget t = {.handle = idx, .type = type, .kind = WORLD_TARGET_NPC, .op = WORLD_OP_USE, .use_obj = use, .use_slot = from};
    return wobs_legal_memo(w, o, key, t) == WOBS_BIND_DIRECT;
}

static inline int wobs_spell_loc_legal(const World* w, const WobsLoc* l, uint16_t row) {
    return w->skill->other->ix->def_spell[l->def] == row ||
           osrs_quest_trigger_entry(OSRS_QT_OPLOC, (int)w->s->loc_def_cache_id[l->def], OSRS_QUEST_NONE,
                                    (int)OSRS_QUEST_OP_SPELL, l->tile) != OSRS_QUEST_NODE_END;
}

/** The selection and the SPELL mask, every tick (wobs_write ended a selection that ends). Item selected: Use on an inventory slot, an NPC,
    a loc, a ground obj or a player wherever some owner takes the item there (PRIMARY op class 1 of the slot; only target kinds in use_src are asked), Use on itself deselects, walks stay legal, EQUIP/EAT/DRINK and the other INV classes
    are noop-only. Spell selected: Use on the slots an item spell takes or PRIMARY op class 1 of the NPCs a combat spell takes and of the
    players the agent may attack, walks, and the selected SPELL class to cancel. SPELL: the castable classes of the agent's spellbook, nothing
    while delayed; with the autocast chooser open, the classes it may pick (world_autocastable) while alive. The autocast setting's class
    reads 128 in the spell block. */
static inline void wobs_write_select(const World* w, WobsWorld* o, WobsAgent* oa, uint32_t agent, int items_touched, int relocs_obs,
                                     int tile_fire_ok, int fire_chg, int combat_makex, uint8_t* obs, uint8_t* mask) {
    const WorldAgent* a = &w->agents[agent];
    const WobsStatic* st = o->st;
    int picker = a->c.autocast_pick != WORLD_CAST_MANUAL;
    uint8_t* ms = mask + WMASK_SPELL;
    SkillBook book = (SkillBook)oa->book;
    const WsoIndex* ix = w->skill->other->ix;
    if (a->modal != WORLD_MODAL_NONE || a->c.life != WORLD_LIFE_ALIVE || (!picker && a->delay_state == WORLD_DELAY_ACTIVE)) {
        if (oa->spells_drawn != WOBS_SPELLS_CLEAR) memset(ms + 1, 0, WOBS_SPELLS);
        oa->spells_drawn = WOBS_SPELLS_CLEAR;
    } else if (!picker && oa->sel == WOBS_SEL_SPELL) {
        memset(ms + 1, 0, WOBS_SPELLS);
        ms[1 + oa->sel_spell] = 1;
        oa->spells_drawn = WOBS_SPELLS_CANCEL;
    } else {
        if (oa->spells_drawn == WOBS_SPELLS_CANCEL) memset(ms + 1, 0, WOBS_SPELLS);
        oa->spells_drawn = WOBS_SPELLS_HELD;
        if (picker) {
            for (int i = 0; i < oa->n_held; i++)
                ms[1 + oa->held[i]] = (uint8_t)world_autocastable(a, SKILL_BOOKS[book][oa->held[i]]);
        } else {
            int tele_ok = -1, player_ok = -1, npc_combat_ok = -1;
            for (int i = 0; i < oa->n_held; i++) {
                uint8_t k = oa->held[i], kind = ix->book[book][k], ok = 0;
                if (kind == WSO_BOOK_CAST) {
                    if (tele_ok < 0) tele_ok = wso_teleport_click(w, agent, o->agent_rec[agent].area, OSRS_WILDY_TELEPORT_MAX_LEVEL);
                    ok = tele_ok && (SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[book][k]].aux].type != SKILL_SPELL_HOME ||
                                     wso_home_refusal_at(a, w->tick + 1) == WORLD_MSG_NONE);
                } else if (kind == WSO_BOOK_ON_ITEM) ok = 1;
                else if (kind == WSO_BOOK_ON_OBJ) {
                    for (int j = 0; j < oa->n_obj && !ok; j++)
                        ok = (uint8_t)!world_duplicate_looting_bag(w, agent, oa->obj[j].obj);
                } else if (kind == WSO_BOOK_ON_LOC) {
                    uint16_t row = SKILL_BOOKS[book][k];
                    for (int j = 0; j < oa->n_loc && !ok; j++)
                        ok = (uint8_t)wobs_spell_loc_legal(w, &oa->loc[j], row);
                } else {
                    if (player_ok < 0) {
                        player_ok = 0;
                        const WobsAgentRec* me = &o->agent_rec[agent];
                        if (me->area & OSRS_WORLD_AREA_WILDERNESS)
                            for (int j = 0; j < oa->n_player && !player_ok; j++)
                                player_ok = wobs_attack_legal(w, o, agent, WORLD_TARGET_PLAYER, oa->player[j], WOBS_CAST_SELECT);
                    }
                    uint16_t row = SKILL_BOOKS[book][k];
                    WorldTarget player = {.kind = WORLD_TARGET_PLAYER, .use_obj = row};
                    ok = (uint8_t)(player_ok && wso_cast_ok(w, &player));
                    if (!ok) {
                        if (!st->has_quest_npc_spell) {
                            if (npc_combat_ok < 0) {
                                npc_combat_ok = 0;
                                const uint32_t* npc_ro = st->npc_row_ops;
                                for (int j = 0; j < oa->n_npc; j++) {
                                    const WobsNpcRec* n = &oa->npc[j];
                                    if (n->mode == WORLD_NPC_DYING) continue;
                                    int attack_op = !n->owner ? (npc_ro[n->idx] & WOBS_NPC_SPELL_OK) != 0
                                                              : (w->combat.npc[n->idx].def != WORLD_NONE16 && OSRS_NPC_DEFS[w->combat.npc[n->idx].def].attack_op != 0);
                                    if (attack_op && wobs_attack_legal(w, o, agent, WORLD_TARGET_NPC, n->idx, WOBS_CAST_SELECT)) {
                                        npc_combat_ok = 1;
                                        break;
                                    }
                                }
                            }
                            if (npc_combat_ok && ix->cast_on[row] && SKILL_SPELL[SKILL_ROWS[row].aux].tier != SKILL_TELE_BLOCK_TIER) ok = 1;
                        } else {
                            for (int j = 0; j < oa->n_npc && !ok; j++)
                                ok = (uint8_t)wobs_spell_npc_legal(w, o, agent, &oa->npc[j], row, WOBS_CAST_SELECT);
                        }
                    }
                }
                ms[1 + k] = ok;
            }
        }
    }
    uint8_t* sel = obs + WOBS_SEL_AT;
    if (oa->fresh) oa->ac_drawn = 0;
    int ac = a->c.autocast != WORLD_CAST_MANUAL && SKILL_SPELL[SKILL_ROWS[a->c.autocast_row].aux].book == book ? 1 + a->c.autocast_class : 0;
    if (ac != oa->ac_drawn) {
        if (oa->ac_drawn && sel[oa->ac_drawn] == 128) sel[oa->ac_drawn] = 0;
        if (ac && !sel[ac]) sel[ac] = 128;
        oa->ac_drawn = (uint8_t)ac;
    }
    if (oa->sel == WOBS_SEL_NONE && !oa->sel_key_drawn && !oa->fresh) return;
    /* Kind, slot/class, then the full 16-bit item id or the spellbook. */
    uint32_t skey = (uint32_t)oa->sel << 24 |
                    (uint32_t)(oa->sel == WOBS_SEL_ITEM ? oa->sel_slot : oa->sel_spell) << 16 |
                    (oa->sel == WOBS_SEL_ITEM ? (uint32_t)oa->sel_obj : (uint32_t)book);
    int same_sel = oa->sel_key_drawn && !oa->delay_drawn && !oa->modal_drawn && skey == oa->sel_key_drawn;
    uint8_t* mi = mask + WMASK_INV;
    uint8_t* m = mask + WMASK_PRIMARY;
    if (!same_sel) {
        memset(sel, 0, 1 + WOBS_SPELLS);
        if (oa->ac_drawn) sel[oa->ac_drawn] = 128;
        if (oa->fresh)
            for (int i = 0; i < WOBS_INV; i++) obs[WOBS_INV_AT + i * WOBS_INV_BYTES + 3] = 0;
        else if (oa->sel_key_drawn >> 24 == WOBS_SEL_ITEM)
            obs[WOBS_INV_AT + (uint8_t)(oa->sel_key_drawn >> 16) * WOBS_INV_BYTES + 3] = 0;
        if (oa->sel == WOBS_SEL_NONE) {
            oa->sel_key_drawn = 0;
            return;
        }
        oa->sel_key_drawn = skey;
        memset(m + WACT_NPC, 0, WACT_PRIMARY - WACT_NPC);
    }
    if (!same_sel || items_touched) wobs_clear_item_masks(mask);
    if (oa->sel == WOBS_SEL_SPELL) {
        if (!same_sel) sel[0] = 255, sel[1 + oa->sel_spell] = 255;
        if (ix->book[book][oa->sel_spell] == WSO_BOOK_ON_TARGET) {
            if (same_sel) memset(m + WACT_NPC, 0, WOBS_NPCS * WOBS_OPS + WOBS_PLAYERS * WOBS_PLAYER_OPS);
            uint16_t row = SKILL_BOOKS[book][oa->sel_spell];
            for (int k = 0; k < oa->n_npc; k++)
                m[WACT_NPC + k * WOBS_OPS] = (uint8_t)wobs_spell_npc_legal(w, o, agent, &oa->npc[k], row, WOBS_CAST_CLICK);
            WorldTarget player = {.kind = WORLD_TARGET_PLAYER, .use_obj = row};
            if (wso_cast_ok(w, &player))
                for (int k = 0; k < oa->n_player; k++)
                    m[WACT_PLAYER + k * WOBS_PLAYER_OPS] = (uint8_t)wobs_attack_legal(w, o, agent, WORLD_TARGET_PLAYER, oa->player[k], WOBS_CAST_CLICK);
            return;
        }
        if (ix->book[book][oa->sel_spell] == WSO_BOOK_ON_LOC) {
            if (same_sel && !relocs_obs) return;
            if (same_sel) memset(m + WACT_LOC, 0, WOBS_LOCS * WOBS_OPS);
            uint16_t row = SKILL_BOOKS[book][oa->sel_spell];
            for (int k = 0; k < oa->n_loc; k++)
                m[WACT_LOC + k * WOBS_OPS] = (uint8_t)wobs_spell_loc_legal(w, &oa->loc[k], row);
            return;
        }
        if (ix->book[book][oa->sel_spell] == WSO_BOOK_ON_OBJ) {
            if (same_sel) memset(m + WACT_OBJ, 0, WOBS_OBJS * WOBS_OPS);
            for (int k = 0; k < oa->n_obj; k++)
                m[WACT_OBJ + k * WOBS_OPS] = (uint8_t)!world_duplicate_looting_bag(w, agent, oa->obj[k].obj);
            return;
        }
        if (!same_sel || items_touched) {
            uint16_t row = SKILL_BOOKS[book][oa->sel_spell];
            for (int i = 0; i < WOBS_INV; i++)
                mi[WACT_INV_USE + i] = (uint8_t)wso_book_item_ok(w, agent, row, i);
        }
        return;
    }
    if (!same_sel) sel[0] = 128, obs[WOBS_INV_AT + oa->sel_slot * WOBS_INV_BYTES + 3] = 255;
    uint16_t use = oa->sel_obj;
    uint8_t from = oa->sel_slot, kinds = st->use_src[use];
    if (!same_sel || items_touched || fire_chg) {
        for (int i = 0; (kinds >> WORLD_TARGET_HELD & 1) && i < WOBS_INV; i++) {
            uint16_t obj = a->inv.obj[i];
            if (i == from) continue;
            if (obj == OSRS_OBJ_NONE) {
                mi[WACT_INV_USE + i] = 0;
                continue;
            }
            mi[WACT_INV_USE + i] = wobs_use_held_legal(w, o, agent, use, obj, from, (uint32_t)i, tile_fire_ok, combat_makex);
        }
    }
    mi[WACT_INV_USE + from] = 1;
    if (kinds >> WORLD_TARGET_NPC & 1) {
        if (same_sel) memset(m + WACT_NPC, 0, WOBS_NPCS * WOBS_OPS);
        for (int k = 0; k < oa->n_npc; k++)
            m[WACT_NPC + k * WOBS_OPS] = wobs_use_npc_legal(w, o, agent, &oa->npc[k], use, from);
    }
    if (kinds >> WORLD_TARGET_PLAYER & 1) {
        if (same_sel) memset(m + WACT_PLAYER, 0, WOBS_PLAYERS * WOBS_PLAYER_OPS);
        for (int k = 0; k < oa->n_player; k++)
            m[WACT_PLAYER + k * WOBS_PLAYER_OPS] =
                wobs_use_legal(w, (WorldTarget){.handle = oa->player[k], .kind = WORLD_TARGET_PLAYER, .op = WORLD_OP_USE, .use_obj = use, .use_slot = from});
    }
    if ((kinds >> WORLD_TARGET_LOC & 1) && (!same_sel || relocs_obs)) {
        if (same_sel) memset(m + WACT_LOC, 0, WOBS_LOCS * WOBS_OPS);
        int zx0 = (a->p.x - WOBS_FAR_R) >> 3, zy0 = (a->p.y - WOBS_FAR_R) >> 3;
        for (int k = 0; k < oa->n_loc; k++)
            m[WACT_LOC + k * WOBS_OPS] = wobs_use_loc_legal(w, st, oa, agent, k, use, from, zx0, zy0);
    }
    if (kinds >> WORLD_TARGET_OBJ & 1) {
        if (same_sel) memset(m + WACT_OBJ, 0, WOBS_OBJS * WOBS_OPS);
        for (int k = 0; k < oa->n_obj; k++) {
            uint16_t obj = oa->obj[k].obj;
            m[WACT_OBJ + k * WOBS_OPS] = st->obj_use_tgt[obj] ? wobs_pair_get(&st->use_obj_tab, use, obj) : 0;
        }
    }
}

static inline void wobs_write_inv_use(const World* w, WobsWorld* o, WobsAgent* oa, uint32_t agent, int inv_use_stale, int locs_chg,
                                      int tile_fire_ok, int fire_chg, int combat_makex, int skill_job, uint8_t* mask) {
    const WorldAgent* a = &w->agents[agent];
    const WobsStatic* st = o->st;
    if (oa->fresh || inv_use_stale || fire_chg) {
        uint16_t uniq[WOBS_INV];
        uint8_t ucnt[WOBS_INV], uslot0[WOBS_INV];
        int nu = 0;
        for (int i = 0; i < WOBS_INV; i++) {
            uint16_t obj = a->inv.obj[i];
            if (obj == OSRS_OBJ_NONE) continue;
            int found = -1;
            for (int u = 0; u < nu; u++)
                if (uniq[u] == obj) { found = u; break; }
            if (found >= 0) ucnt[found]++;
            else uniq[nu] = obj, ucnt[nu] = 1, uslot0[nu] = (uint8_t)i, nu++;
        }
        uint32_t hbits = 0, loc_slots = 0, dbase = 0;
        uint8_t dkinds = 0;
        uint64_t ub0 = 0, ub1 = 0;
        for (int u = 0; u < nu; u++) {
            uint16_t use = uniq[u];
            uint8_t kinds = st->use_src[use];
            if (!kinds) continue;
            if (kinds >> WORLD_TARGET_HELD & 1) {
                for (int v = 0; v < nu; v++) {
                    if (v == u && ucnt[u] < 2) continue;
                    if (wobs_use_held_legal(w, o, agent, use, uniq[v], uslot0[u], uslot0[v], tile_fire_ok, combat_makex)) {
                        hbits |= 1u << uslot0[u];
                        break;
                    }
                }
                if (hbits & (1u << uslot0[u])) continue;
            }
            if (kinds >> WORLD_TARGET_LOC & 1) {
                loc_slots |= 1u << uslot0[u];
                uint32_t hb = wobs_use_bloom_bit(use);
                if (hb < 64) ub0 |= 1ull << hb;
                else ub1 |= 1ull << (hb - 64);
            }
            if (kinds & ((1u << WORLD_TARGET_NPC) | (1u << WORLD_TARGET_OBJ) | (1u << WORLD_TARGET_PLAYER))) {
                dbase |= 1u << uslot0[u];
                dkinds |= kinds;
            }
        }
        oa->inv_use_held_ok = hbits;
        oa->inv_loc_slots = loc_slots;
        oa->inv_uloc_b0 = ub0, oa->inv_uloc_b1 = ub1;
        oa->inv_dyn_base = dbase;
        oa->inv_dyn_base_kinds = dkinds;
    }
    if (oa->fresh || inv_use_stale || locs_chg || fire_chg || oa->has_farm_loc) {
        /* Keep the same canonical inventory slot bits from discovery through the final Use mask. */
        uint32_t rem = oa->inv_loc_slots;
        if (rem && oa->n_loc) {
            uint64_t rb0 = oa->inv_uloc_b0, rb1 = oa->inv_uloc_b1;
            int zx0 = (a->p.x - WOBS_FAR_R) >> 3, zy0 = (a->p.y - WOBS_FAR_R) >> 3;
            int has_cox = __builtin_expect(w->cox != NULL, 0);
            for (int k = 0; k < oa->n_loc && rem; k++) {
                const WobsLoc* l = &oa->loc[k];
                uint16_t def = l->def;
                if (!st->loc_use[def]) continue;
                if ((l->live_flags & WOBS_LF_FACILITY) && wobs_loc_lumbridge_locked(w, agent, l->shown)) continue;
                int exact = has_cox || (l->flags & WOBS_LOC_EXACT);
                uint64_t b0 = 0, b1 = 0;
                if (!exact) {
                    b0 = st->loc_use_bloom[(size_t)def * 2];
                    b1 = st->loc_use_bloom[(size_t)def * 2 + 1];
                    if (!((b0 & rb0) | (b1 & rb1))) continue;
                }
                for (uint32_t bm = rem; bm; bm &= bm - 1) {
                    int slot = __builtin_ctz(bm);
                    uint16_t use = a->inv.obj[slot];
                    if (!exact) {
                        uint32_t hb = wobs_use_bloom_bit(use);
                        if (!(((hb < 64 ? b0 : b1) >> (hb & 63)) & 1)) continue;
                    }
                    if (wobs_use_loc_legal(w, st, oa, agent, k, use, (uint8_t)slot, zx0, zy0))
                        rem &= ~(1u << slot);
                }
            }
        }
        oa->inv_use_loc_ok = oa->inv_loc_slots & ~rem;
    }
    uint32_t dyn = oa->inv_dyn_base & ~oa->inv_use_loc_ok;
    uint32_t dyn_ok = 0;
    if (__builtin_expect(dyn != 0, 0)) {
        uint8_t dkinds = oa->inv_dyn_base_kinds;
        uint64_t dyn_sig = OSRS_WORLD_FNV_SEED;
        uint8_t unpc[WOBS_NPCS], uobj[WOBS_OBJS];
        int n_unpc = 0, n_uobj = 0, has_ply = (dkinds >> WORLD_TARGET_PLAYER & 1) && oa->n_player;
        if (dkinds >> WORLD_TARGET_NPC & 1) {
            for (int k = 0; k < oa->n_npc; k++) {
                const WobsNpcRec* n = &oa->npc[k];
                if (n->mode == WORLD_NPC_DYING) continue;
                if (!n->owner) {
                    if (!st->npc_row_use[n->row]) continue;
                    unpc[n_unpc++] = (uint8_t)k;
                    uint64_t key = (uint64_t)n->row + 1u;
                    const OsrsQuestMulti* multi = st->npc_multi[n->row];
                    if (multi) key |= (uint64_t)world_quest_view_slot(a, multi) << 16;
                    dyn_sig = (dyn_sig ^ key) * 1099511628211ull;
                } else {
                    unpc[n_unpc++] = (uint8_t)k;
                    uint32_t idx = n->idx;
                    dyn_sig = (dyn_sig ^ (1ull << 63 | (uint64_t)idx << 32 | (uint64_t)world_npc_type(w, idx) << 16 | w->combat.npc[idx].def)) * 1099511628211ull;
                }
            }
        }
        if (dkinds >> WORLD_TARGET_OBJ & 1) {
            for (int k = 0; k < oa->n_obj; k++) {
                uint16_t obj = oa->obj[k].obj;
                if (!st->obj_use_tgt[obj]) continue;
                uobj[n_uobj++] = (uint8_t)k;
                dyn_sig = (dyn_sig ^ (1ull << 62 | (uint64_t)obj)) * 1099511628211ull;
            }
        }
        if (has_ply) {
            for (int k = 0; k < oa->n_player; k++)
                dyn_sig = (dyn_sig ^ (1ull << 61 | (uint64_t)oa->player[k])) * 1099511628211ull;
        }
        if (n_unpc || n_uobj || has_ply) {
            if (!oa->fresh && dyn == oa->inv_use_dyn_mask_seen && a->inv.rev == oa->inv_use_dyn_inv_rev && dyn_sig == oa->inv_use_dyn_sig) {
                dyn_ok = oa->inv_use_dyn_ok;
            } else {
                for (uint32_t b = dyn; b; b &= b - 1) {
                    int i = __builtin_ctz(b);
                    uint16_t use = a->inv.obj[i];
                    int res = 0;
                    uint8_t kinds = st->use_src[use];
                    if ((kinds >> WORLD_TARGET_NPC & 1) && n_unpc) {
                        for (int ui = 0; ui < n_unpc && !res; ui++)
                            res = wobs_use_npc_legal(w, o, agent, &oa->npc[unpc[ui]], use, (uint8_t)i);
                    }
                    if (!res && (kinds >> WORLD_TARGET_OBJ & 1) && n_uobj) {
                        for (int ui = 0; ui < n_uobj && !res; ui++)
                            res = wobs_pair_get(&st->use_obj_tab, use, oa->obj[uobj[ui]].obj);
                    }
                    if (!res && (kinds >> WORLD_TARGET_PLAYER & 1) && has_ply) {
                        for (int k = 0; k < oa->n_player && !res; k++)
                            res = wobs_use_legal(w, (WorldTarget){.handle = oa->player[k], .kind = WORLD_TARGET_PLAYER, .op = WORLD_OP_USE,
                                                                  .use_obj = use, .use_slot = (uint8_t)i});
                    }
                    if (res) dyn_ok |= 1u << i;
                }
                oa->inv_use_dyn_ok = dyn_ok;
                oa->inv_use_dyn_mask_seen = dyn;
                oa->inv_use_dyn_inv_rev = a->inv.rev;
                oa->inv_use_dyn_sig = dyn_sig;
            }
        }
    }
    uint32_t use_bits = skill_job ? 0u : (oa->inv_use_held_ok | oa->inv_use_loc_ok | dyn_ok);
    uint8_t* um = mask + WMASK_INV + WACT_INV_USE;
    for (int j = 0; j < 3; j++) {
        uint64_t v = st->byte_bits[use_bits >> (8 * j) & 0xFF] & 0x0101010101010101ull;
        memcpy(um + 8 * j, &v, 8);
    }
    uint64_t v3 = st->byte_bits[use_bits >> 24 & 0x0F] & 0x01010101ull;
    memcpy(um + 24, &v3, 4);
}

/* Read/Feel pages only: Bob's walk, castle map, orb, ciphertext; sampled temperature (ice cold .. shaking),
   then warmer, colder, unchanged. No continuously updated distance, bearings or decoded solutions. */
static inline void wobs_write_clue(const WorldAgent* a, uint8_t* out) {
    memset(out, 0, 8);
    if (a->modal != WORLD_MODAL_DIALOG || a->cold->modal_script != WORLD_SCRIPT_QUEST_CHOICE) return;
    const WorldTarget* t = &a->cold->modal_target;
    if (t->kind != WORLD_TARGET_HELD || t->op != 1 || t->type < WORLD_XM_BOB || t->type > WORLD_XM_CIPHER) return;
    out[t->type - WORLD_XM_BOB] = 255;
    if (t->type == WORLD_XM_ORB && osrs_quest_var_get(a->quest, OSRS_QUEST_DEFS[OSRS_QUEST_XMARKSTHESPOT].progress) == 4) {
        out[4] = (uint8_t)(31 * osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_XM_HEAT));
        uint32_t trend = osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_XM_TREND);
        if (trend) out[4 + trend] = 255;
    }
}

/** Count compatible ammunition for the wielded ranged weapon, or the first equippable ranged weapon in the bag.
    Self-supplying bows need no ammunition; the blowpipe overlay shows the lesser of darts and scales. */
static inline void wobs_sync_ammo(const WobsStatic* st, WobsAgent* oa, const WorldAgent* a, int held_slot, uint32_t quiver_slots) {
    const OsrsRangedObj* weapon = world_ranged_weapon(a);
    uint32_t loaded = 0;
    uint64_t spare = 0;
    if (!weapon && held_slot != WOBS_INV) weapon = world_ranged_weapon_obj(a->inv.obj[held_slot]);
    if (weapon == &WORLD_BLOWPIPE_RANGED) {
        uint32_t vars = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WORLD_BLOWPIPE_OBJ ? a->worn.vars[OSRS_WEARPOS_RIGHT_HAND] : a->inv.vars[held_slot];
        loaded = world_obj_shown_charges(WORLD_BLOWPIPE_OBJ, vars);
        for (int i = 0; i < WOBS_INV; i++)
            if (world_bp_dart_type(a->inv.obj[i])) spare += a->inv.count[i];
    } else if (weapon && !world_ranged_self_fired(weapon)) {
        const OsrsRangedObj* ammo = world_ranged_worn(a, OSRS_WEARPOS_QUIVER, OSRS_RANGED_AMMO);
        if (world_ranged_ammo_refusal(weapon, ammo) == WORLD_MSG_NONE) loaded = a->worn.count[OSRS_WEARPOS_QUIVER];
        for (uint32_t bm = quiver_slots; bm; bm &= bm - 1) {
            int i = __builtin_ctz(bm);
            if (world_ranged_ammo_refusal(weapon, world_ranged_row(a->inv.obj[i])) == WORLD_MSG_NONE) spare += a->inv.count[i];
        }
    } else if (weapon && osrs_obj_has(weapon->obj, OSRS_OBJ_STACKABLE)) {
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == weapon->obj) loaded = a->worn.count[OSRS_WEARPOS_RIGHT_HAND];
        spare = osrs_obj_inv_count(&a->inv, weapon->obj);
    }
    oa->gear_loaded = wobs_log8_u64(st, loaded);
    oa->gear_spare = wobs_log8_u64(st, spare);
}

/** Worn weapon cue, attack supplied, first equippable weapon cue, armour (128 equippable, 255 worn),
    log8 loaded/spare ammunition, log8 healing stock (current bite/dose per item, random heals at their upper bound),
    and a healing action available now. Only the two readiness flags depend on live style, spell, timers and UI. */
static inline void wobs_write_gear(const WobsStatic* st, WobsAgent* oa, const WorldAgent* a, int items_touched, uint8_t* obs, const uint8_t* mask) {
    if (items_touched) {
        uint16_t worn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
        int ranged_slot = WOBS_INV;
        uint32_t quiver_slots = 0;
        uint64_t healing = 0;
        oa->gear_weapon = world_weapon_obj(worn) ? st->obj_weapon_cue[worn] : 0;
        oa->gear_held = 0;
        oa->gear_held_slot = WOBS_INV;
        oa->gear_armor = world_agent_armored(a) ? 255 : 0;
        oa->inv_heal_bits = 0;
        for (int i = 0; i < WOBS_INV; i++) {
            uint16_t obj = a->inv.obj[i];
            if (obj == OSRS_OBJ_NONE) continue;
            if (oa->inv_consume_bits & (1u << i)) {
                const OsrsConsumable* c = world_consumable(obj);
                if (c) {
                    int hp = a->p.base[OSRS_SKILL_HITPOINTS];
                    int heal = c->flags & OSRS_CONSUMABLE_HEAL_ANGLERFISH ? osrs_anglerfish_heal_amount(hp) : c->heal;
                    if (c->effect != 0xFF && OSRS_POTION_EFFECTS[c->effect].kind == OSRS_POTION_SARADOMIN_BREW)
                        heal += osrs_brew_heal_amount(hp);
                    if (heal > 0) {
                        oa->inv_heal_bits |= 1u << i;
                        healing += (uint64_t)heal * a->inv.count[i];
                    }
                }
            }
            if (!(st->inv_mask[obj] & (1u << WOBS_OPS)) || !wobs_equip_req_met(a, obj)) continue;
            if (world_weapon_obj(obj)) {
                if (!oa->gear_held) oa->gear_held = st->obj_weapon_cue[obj], oa->gear_held_slot = (uint8_t)i;
                if (ranged_slot == WOBS_INV && st->obj_weapon_cue[obj] == 170) ranged_slot = i;
            }
            if (!oa->gear_armor && world_armor_obj(obj)) oa->gear_armor = 128;
            if (osrs_obj_equip(obj)->wearpos[0] == OSRS_WEARPOS_QUIVER) quiver_slots |= 1u << i;
        }
        oa->gear_heal = wobs_log8_u64(st, healing);
        wobs_sync_ammo(st, oa, a, ranged_slot, quiver_slots);
    }
    uint8_t* g = obs + WOBS_GEAR_AT;
    g[0] = oa->gear_weapon;
    g[1] = g[0] && !obs[WOBS_EXT_FLAGS + 2] ? 255 : 0;
    g[2] = oa->gear_held;
    g[3] = oa->gear_armor;
    g[4] = oa->gear_loaded;
    g[5] = oa->gear_spare;
    g[6] = oa->gear_heal;
    g[7] = 0;
    for (uint32_t bm = oa->inv_heal_bits; bm; bm &= bm - 1) {
        int i = __builtin_ctz(bm);
        if (mask[WMASK_EAT + 1 + i] || mask[WMASK_DRINK + 1 + i]) {
            g[7] = 255;
            break;
        }
    }
}

/** Refreshes agent's slots and writes its obs and mask. the world must be indexed this tick (wobs_index). A selection ends when its
    item leaves the slot, its spell stops being castable (delay ticks keep it), the spellbook changes or the agent dies. While the agent
    is delayed (dying included) PRIMARY, EQUIP, EAT, DRINK, the special bar, auto retaliate and the INV classes that reach the server
    are noop-only: the delay outlasts the next tick's input, which world_agent_input and world_side_button drop. Selecting an item and
    deselecting it stay (client side). */
static inline void wobs_write(const World* w, WobsWorld* o, uint32_t agent, uint64_t wealth, uint8_t* obs, uint8_t* mask) {
    WobsAgent* oa = &o->agents[agent];
    const WorldAgent* a = &w->agents[agent];
    WobsScratch* ws = wobs_scratch();
    uint32_t pos = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    uint32_t cand_dirty = oa->fresh ? WOBS_ZONES_ALL : 0;
    int refetch = oa->fresh, terrain_dirty = oa->fresh;
    wobs_loc_changes(w, oa, a, &cand_dirty, &refetch, &terrain_dirty);
    int qview_dirty = oa->quest_views && (oa->view_rev != a->quest->rev || oa->worn_rev_seen != a->worn.rev);
    uint32_t cand_key = wobs_zone_key(a->p.x >> 3, a->p.y >> 3, a->plane);
    if (cand_dirty || qview_dirty || cand_key != oa->cand_key) {
        wobs_loc_candidates(w, o, oa, agent, a, cand_dirty, qview_dirty, ws);
        oa->pos = WORLD_NONE32;
    }
    int moved = terrain_dirty || pos != oa->pos;
    if (moved) {
        wobs_write_terrain(w, o->st, oa, a, refetch, terrain_dirty, obs);
        wobs_slots_locs(w, o, oa, agent, a);
        oa->pos = pos;
    }
    wobs_slots_npcs(w, o, oa, a);
#ifdef OSRS_WORLD_NPC_TIE_SHUFFLE
    wobs_shuffle_npc_ties(w, oa, agent);
#endif
    wobs_slots_players(w, o, oa, agent);
    int objs_moved = wobs_slots_objs(w, o, oa, agent, pos);
    int was_full = oa->inv_full_seen;
    wobs_write_self(w, o, agent, wealth, obs);
    obs[WOBS_EXT_SKILL_JOB] = wobs_write_job(w, o->st, agent, obs + WOBS_JOB_AT);
    wobs_write_account(o->st, oa, a, obs);
    wobs_write_requirements(a, &w->banks[agent], oa, obs + WOBS_REQUIRE_AT);
    SkillBook book = world_book(a);
    if (book != oa->book) {
        if (oa->sel == WOBS_SEL_SPELL) oa->sel = WOBS_SEL_NONE;
        oa->book = (uint8_t)book, oa->book_stale = 1;
    }
    obs[WOBS_SIDE_BOOK] = (uint8_t)(book * 64);
    if ((oa->sel == WOBS_SEL_ITEM && a->inv.obj[oa->sel_slot] != oa->sel_obj) ||
        (oa->sel == WOBS_SEL_SPELL && !wso_book_castable(w, agent, oa->sel_spell)) || a->c.life != WORLD_LIFE_ALIVE)
        oa->sel = WOBS_SEL_NONE;
    int inv_chg = 0, worn_chg = 0;
    int modal_now = a->modal != WORLD_MODAL_NONE;
    int delay_now = a->delay_state == WORLD_DELAY_ACTIVE;
    int suppressed = modal_now || delay_now;
    int items_touched = wobs_write_items(w, o, oa, agent, obs, mask, &inv_chg, &worn_chg);
    if (!suppressed && oa->sel == WOBS_SEL_NONE) wobs_write_worn_ops(w, o, oa, agent, mask);
    wobs_write_ge(w, o->st, oa, agent, obs);
    wobs_write_modal(w, o, oa, agent, obs, mask);

    int toll_blocked = a->p.y >= 3117 && a->p.y <= 3326 && !wobs_al_kharid_east(a->p.x, a->p.y) &&
                       !oa->coins_10_seen && osrs_quest_status(a->quest, OSRS_QUEST_PRINCEALIRESCUE) != OSRS_QUEST_DONE;
    int toll_chg = oa->fresh || toll_blocked != oa->toll_seen;
    oa->toll_seen = (uint8_t)toll_blocked;
    if (oa->fresh) {
        for (int c = 0; c < 6; c++) oa->nav_cache[c].valid = 0;
        oa->fish_cache.valid = oa->slayer_cache.valid = oa->quest_cache.valid = 0;
    }
    if (oa->fresh || moved || toll_chg) {
        for (int c = 0; c < 6; c++)
            if (c != 4)
                wobs_write_compass_soa_cached(o->st, &oa->nav_cache[c], a->p.x, a->p.y, a->plane, toll_blocked, &o->st->nav_soa[c], 0,
                                              (uint16_t)o->st->nav_soa[c].n, obs + WOBS_EXT_COMPASS + c * 3);
    }
    {
        int fish_l = wsk_roll_level(&a->p, OSRS_SKILL_FISHING, 0);
        int fish_ok_dirty = oa->fresh || inv_chg || worn_chg || fish_l != oa->fish_lvl_seen;
        if (fish_ok_dirty) {
            oa->fish_lvl_seen = (int16_t)fish_l;
            oa->fish_cache.valid = 0;
            oa->fish_ok[0] = oa->fish_ok[1] = oa->fish_ok[2] = oa->fish_ok[3] = 0;
            for (int t = 0; t < o->st->fish_type_n; t++) {
                int usable = 0;
                uint16_t f0 = o->st->fish_types[t].op_first, fc = o->st->fish_types[t].op_count;
                for (uint16_t k = 0; k < fc && !usable; k++)
                    usable = wsk_fish_op_usable(w, agent, &SKILL_NPC_OPS[f0 + k], fish_l);
                if (usable) oa->fish_ok[t >> 6] |= 1ull << (t & 63);
            }
        }
        if (fish_ok_dirty || moved || oa->nav_dyn_dirty || toll_chg) {
            int in_wildy = (o->agent_rec[agent].area & OSRS_WORLD_AREA_WILDERNESS) != 0;
            int px = a->p.x, py = a->p.y;
            uint8_t pl = a->plane;
            uint8_t fkey = (uint8_t)((toll_blocked ? 1 : 0) | (py >= 6400 ? 2 : 0) | (in_wildy ? 4 : 0));
            if (wobs_compass_cache_hit(&oa->fish_cache, px, py, pl, fkey)) {
                wobs_compass_encode(o->st, px, py, oa->fish_cache.tx, oa->fish_cache.ty, obs + WOBS_EXT_COMPASS + 4 * 3);
            } else {
                const WobsNavSoA* fs = &o->st->fish_soa;
                const uint8_t* fw = o->st->fish_wild;
                const uint8_t* ft = o->st->fish_type;
                uint32_t fn = fs->n;
                int best_ok_d = WOBS_COMPASS_NONE, best_ok_d2 = WOBS_COMPASS_NONE, best_ok_i = -1;
                int best_any_d = WOBS_COMPASS_NONE, best_any_d2 = WOBS_COMPASS_NONE, best_any_i = -1;
                int16_t d_buf[16];
                uint32_t i = 0;
                if (py < 6400) {
                    const int16_t* spen = toll_blocked ? fs->pen_toll : fs->pen_free;
#if defined(__AVX2__)
                    __m256i vpx = _mm256_set1_epi16((int16_t)px), vpy = _mm256_set1_epi16((int16_t)py);
                    __m256i vpl = _mm256_set1_epi16((int16_t)pl), v24 = _mm256_set1_epi16(24);
                    for (; i + 16u <= fn; i += 16u) {
                        __m256i dx = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(fs->x + i)), vpx));
                        __m256i dy = _mm256_abs_epi16(_mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(fs->y + i)), vpy));
                        __m256i ppen = _mm256_andnot_si256(_mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i*)(fs->plane + i)), vpl), v24);
                        __m256i dv = _mm256_add_epi16(_mm256_max_epi16(dx, dy), _mm256_add_epi16(ppen, _mm256_loadu_si256((const __m256i*)(spen + i))));
                        int cap = best_ok_d2 > best_any_d2 ? best_ok_d2 : best_any_d2;
                        __m256i vcap = _mm256_set1_epi16((int16_t)(cap > 32767 ? 32767 : cap));
                        if (__builtin_expect(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vcap, dv)) != 0, 0)) {
                            _mm256_storeu_si256((__m256i*)d_buf, dv);
                            for (int k = 0; k < 16; k++) {
                                uint32_t j = i + (uint32_t)k;
                                if (!in_wildy && fw[j]) continue;
                                int d = d_buf[k];
                                if (d < best_any_d) best_any_d2 = best_any_d, best_any_d = d, best_any_i = (int)j;
                                else if (d < best_any_d2) best_any_d2 = d;
                                uint8_t t = ft[j];
                                if (oa->fish_ok[t >> 6] >> (t & 63) & 1) {
                                    if (d < best_ok_d) best_ok_d2 = best_ok_d, best_ok_d = d, best_ok_i = (int)j;
                                    else if (d < best_ok_d2) best_ok_d2 = d;
                                }
                            }
                        }
                    }
#elif defined(__aarch64__)
                    int16x8_t vpx = vdupq_n_s16((int16_t)px), vpy = vdupq_n_s16((int16_t)py);
                    int16x8_t vpl = vdupq_n_s16((int16_t)pl), v24 = vdupq_n_s16(24);
                    for (; i + 8u <= fn; i += 8u) {
                        int16x8_t dx = vabdq_s16(vld1q_s16(fs->x + i), vpx);
                        int16x8_t dy = vabdq_s16(vld1q_s16(fs->y + i), vpy);
                        int16x8_t ppen = vreinterpretq_s16_u16(vbicq_u16(vreinterpretq_u16_s16(v24), vceqq_s16(vld1q_s16(fs->plane + i), vpl)));
                        int16x8_t dv = vaddq_s16(vmaxq_s16(dx, dy), vaddq_s16(ppen, vld1q_s16(spen + i)));
                        int cap = best_ok_d2 > best_any_d2 ? best_ok_d2 : best_any_d2;
                        int16x8_t vcap = vdupq_n_s16((int16_t)(cap > 32767 ? 32767 : cap));
                        if (__builtin_expect(vmaxvq_u16(vcltq_s16(dv, vcap)) != 0, 0)) {
                            vst1q_s16(d_buf, dv);
                            for (int k = 0; k < 8; k++) {
                                uint32_t j = i + (uint32_t)k;
                                if (!in_wildy && fw[j]) continue;
                                int d = d_buf[k];
                                if (d < best_any_d) best_any_d2 = best_any_d, best_any_d = d, best_any_i = (int)j;
                                else if (d < best_any_d2) best_any_d2 = d;
                                uint8_t t = ft[j];
                                if (oa->fish_ok[t >> 6] >> (t & 63) & 1) {
                                    if (d < best_ok_d) best_ok_d2 = best_ok_d, best_ok_d = d, best_ok_i = (int)j;
                                    else if (d < best_ok_d2) best_ok_d2 = d;
                                }
                            }
                        }
                    }
#endif
                    for (; i < fn; i++) {
                        if (!in_wildy && fw[i]) continue;
                        int dx = fs->x[i] - px, dy = fs->y[i] - py;
                        int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
                        int d = (adx > ady ? adx : ady) + (fs->plane[i] != pl ? 24 : 0) + spen[i];
                        if (d < best_any_d) best_any_d2 = best_any_d, best_any_d = d, best_any_i = (int)i;
                        else if (d < best_any_d2) best_any_d2 = d;
                        uint8_t t = ft[i];
                        if (oa->fish_ok[t >> 6] >> (t & 63) & 1) {
                            if (d < best_ok_d) best_ok_d2 = best_ok_d, best_ok_d = d, best_ok_i = (int)i;
                            else if (d < best_ok_d2) best_ok_d2 = d;
                        }
                    }
                } else {
                    for (; i < fn; i++) {
                        if ((!in_wildy && fw[i]) || fs->y[i] < 6400) continue;
                        int dx = fs->x[i] - px, dy = fs->y[i] - py;
                        int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
                        int cheb = adx > ady ? adx : ady;
                        if (cheb > 256) continue;
                        int d = cheb + (fs->plane[i] != pl ? 24 : 0);
                        if (d < best_any_d) best_any_d2 = best_any_d, best_any_d = d, best_any_i = (int)i;
                        else if (d < best_any_d2) best_any_d2 = d;
                        uint8_t t = ft[i];
                        if (oa->fish_ok[t >> 6] >> (t & 63) & 1) {
                            if (d < best_ok_d) best_ok_d2 = best_ok_d, best_ok_d = d, best_ok_i = (int)i;
                            else if (d < best_ok_d2) best_ok_d2 = d;
                        }
                    }
                }
                int pick = best_ok_i >= 0 ? best_ok_i : best_any_i;
                if (pick >= 0) {
                    if (best_ok_i >= 0) wobs_compass_cache_set(&oa->fish_cache, px, py, pl, fkey, fs->x[pick], fs->y[pick], best_ok_d, best_ok_d2);
                    else if (py < 6400) wobs_compass_cache_set(&oa->fish_cache, px, py, pl, fkey, fs->x[pick], fs->y[pick], best_any_d, best_any_d2);
                    else oa->fish_cache.valid = 0;
                    wobs_compass_encode(o->st, px, py, fs->x[pick], fs->y[pick], obs + WOBS_EXT_COMPASS + 4 * 3);
                } else {
                    oa->fish_cache.valid = 0;
                    memset(obs + WOBS_EXT_COMPASS + 4 * 3, 0, 3);
                }
            }
        }
    }
    if (oa->fresh || moved || a->slayer.task != oa->slayer_task_seen || toll_chg) {
        if (a->slayer.task != oa->slayer_task_seen) oa->slayer_cache.valid = 0;
        if (a->slayer.task && o->st->slayer_n[a->slayer.task])
            wobs_write_compass_soa_cached(o->st, &oa->slayer_cache, a->p.x, a->p.y, a->plane, toll_blocked, &o->st->slayer_soa,
                                          o->st->slayer_off[a->slayer.task], o->st->slayer_n[a->slayer.task],
                                          obs + WOBS_EXT_COMPASS + 6 * 3);
        else {
            oa->slayer_cache.valid = 0;
            memset(obs + WOBS_EXT_COMPASS + 6 * 3, 0, 3);
        }
    }
    /* A quest compass points to the nearest associated map contact. The journal
       selects active quests before startable ones, never a predicted next step. */
    if (oa->nav_dyn_dirty || moved || toll_chg) {
        if (oa->nav_dyn_dirty) oa->quest_cache.valid = 0;
        oa->nav_dyn_dirty = 0;
        int px = a->p.x, py = a->p.y;
        uint8_t pl = a->plane;
        uint8_t key = (uint8_t)((toll_blocked ? 1 : 0) | (py >= 6400 ? 2 : 0));
        uint8_t* out = obs + WOBS_EXT_COMPASS + 7 * 3;
        if (wobs_compass_cache_hit(&oa->quest_cache, px, py, pl, key)) {
            wobs_compass_encode(o->st, px, py, oa->quest_cache.tx, oa->quest_cache.ty, out);
        } else {
            const WobsNavSoA* points = &o->st->quest_soa;
            int d1 = WOBS_COMPASS_NONE, d2 = WOBS_COMPASS_NONE, best = -1;
            for (int pass = 0; pass < 2 && best < 0; pass++) {
                const uint64_t* quests = pass ? oa->q_startable : oa->q_active;
                int has_surface = 0;
                for (int b = 0; b < 3; b++)
                    for (uint64_t qm = quests[b]; qm; qm &= qm - 1) {
                        int ci = b * 64 + __builtin_ctzll(qm);
                        const WobsNavBBox* box = &o->st->quest_bbox[ci];
                        has_surface |= box->has_surf;
                        if (wobs_nav_bbox_lb(box, px, py) >= d2) continue;
                        wobs_nav_soa_min2_slice(points, o->st->quest_off[ci], o->st->quest_n[ci], px, py, pl, toll_blocked, &d1, &d2, &best);
                    }
                if (!pass && best < 0 && py >= 6400 && has_surface && o->st->under_exits_soa.n) {
                    const WobsNavSoA* exits = &o->st->under_exits_soa;
                    wobs_nav_soa_min2_slice(exits, 0, (uint16_t)exits->n, px, py, pl, 0, &d1, &d2, &best);
                    if (best >= 0) points = exits;
                }
            }
            if (best >= 0) {
                int16_t tx = py < 6400 ? points->surf_x[best] : points->x[best];
                int16_t ty = py < 6400 ? points->surf_y[best] : points->y[best];
                wobs_compass_cache_set(&oa->quest_cache, px, py, pl, key, tx, ty, d1, d2);
                wobs_compass_encode(o->st, px, py, tx, ty, out);
            } else {
                oa->quest_cache.valid = 0;
                memset(out, 0, 3);
            }
        }
    }

    uint8_t* m = mask + WMASK_PRIMARY;
    if (oa->fresh) m[0] = 1;
    if (!suppressed && (oa->fresh || moved || oa->delay_drawn || oa->modal_drawn)) {
        m[0] = 1;
        memcpy(m + WACT_WALK, oa->walk_ok, WOBS_GRID * WOBS_GRID);
        m[WACT_WALK + WOBS_GRID_R * WOBS_GRID + WOBS_GRID_R] = 0;
        uint64_t far = (uint64_t)oa->far_ok_hi << 32 | oa->far_ok_lo;
        for (int j = 0; j < WOBS_FAR / 8; j++) {
            uint64_t b = o->st->byte_bits[far >> 8 * j & 0xFF] & 0x0101010101010101ull;
            memcpy(m + WACT_FAR + 8 * j, &b, 8);
        }
    }
    uint8_t ge_nz = w->econ->ge_mask[agent] != 0;
    int ge_chg = oa->fresh || ge_nz != oa->ge_mask_nz_seen;
    oa->ge_mask_nz_seen = ge_nz;
    int full_chg = oa->fresh || was_full != oa->inv_full_seen;
    int relocs_obs = oa->fresh || moved || oa->loc_obs_stale;
    oa->loc_obs_stale = 0;
    int locs_stale = oa->loc_mask_stale;
    oa->loc_mask_stale = 0;
    int restore_masks = oa->delay_drawn || oa->modal_drawn;
    int refresh_entities = restore_masks || (oa->sel_key_drawn && oa->sel == WOBS_SEL_NONE) || locs_stale || full_chg;
    int loc_targets_changed = relocs_obs || locs_stale || oa->has_farm_loc;
    int relocs_mask = refresh_entities || relocs_obs || oa->has_farm_loc || ge_chg || w->skill->other->hunt->n != 0;
    int reobjs_obs = oa->fresh || objs_moved;
    int reobjs_mask = refresh_entities || reobjs_obs || inv_chg || oa->obj_bank_rev != w->banks[agent].rev;
    oa->obj_bank_rev = w->banks[agent].rev;
    int tile_fire_ok = 1, fire_chg = 0;
    if (oa->has_fm_pair) {
        tile_fire_ok = !((world_flags(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) & OSRS_WORLD_FLOOR_BLOCKED) ||
                         world_tile_has_centrepiece(w, pos) ||
                         (wsk_area_flags(a->p.x, a->p.y, a->plane) & SKILL_AREA_NO_FIRE));
        uint8_t fm_lv = (uint8_t)a->p.current[OSRS_SKILL_FIREMAKING];
        fire_chg = oa->fresh || tile_fire_ok != oa->tile_fire_ok_seen || fm_lv != oa->fm_lvl_seen;
        oa->tile_fire_ok_seen = (uint8_t)tile_fire_ok;
        oa->fm_lvl_seen = fm_lv;
    }
    if (oa->gather_mask_stale) wobs_sync_gather_mask(o->st, oa, a);
    wobs_write_entities(w, o, oa, agent, !suppressed && oa->sel == WOBS_SEL_NONE, relocs_obs, relocs_mask, reobjs_obs, reobjs_mask, obs, m);
    wobs_write_combat_cues(w, o, oa, agent, obs);
    int combat_makex = wsk_in_combat(w, a, w->tick + 1u);
    int broader = world_slayer_has(&a->slayer, WORLD_SLAYER_UNLOCK_BROADER);
    int inv_use_stale = items_touched || locs_stale || combat_makex != oa->combat_makex_seen || broader != oa->broader_seen;
    oa->combat_makex_seen = (uint8_t)combat_makex;
    oa->broader_seen = (uint8_t)broader;
    /* Deselecting already forces an item redraw; only the unselected mask needs source slots. */
    if (!suppressed && oa->sel == WOBS_SEL_NONE)
        wobs_write_inv_use(w, o, oa, agent, inv_use_stale || restore_masks, loc_targets_changed,
                           tile_fire_ok, fire_chg, combat_makex, obs[WOBS_EXT_SKILL_JOB], mask);
    if (oa->fresh) {
        mask[WMASK_SPELL] = 1;
        memset(mask + WMASK_SPELL + 1, 0, WOBS_SPELLS);
        oa->spells_drawn = WOBS_SPELLS_CLEAR;
        oa->sel_key_drawn = 0;
    }
    wobs_sync_book(w, o->st, oa, agent, book, mask + WMASK_SPELL);
    wobs_write_side(o->st, oa, a, book, w->tick, o->agent_rec[agent].area, obs, mask + WMASK_SIDE);
    if (!suppressed && oa->sel == WOBS_SEL_NONE && oa->inv_trap_bits) {
        const WhtWorld* hw = w->skill->other->hunt;
        for (uint32_t tb = oa->inv_trap_bits; tb; tb &= tb - 1u) {
            int i = __builtin_ctz(tb);
            int tk = wht_trap_kind(a->inv.obj[i]);
            mask[WMASK_INV + 1 + i * WOBS_OPS] = (uint8_t)(wht_lay_refusal(w, hw, agent, tk, pos) == WORLD_MSG_NONE);
        }
    }
    if (!suppressed) wobs_write_consume(w, o, oa, agent, items_touched, mask);
    wobs_write_select(w, o, oa, agent, inv_use_stale, loc_targets_changed, tile_fire_ok, fire_chg, combat_makex, obs, mask);
    wobs_write_clue(a, obs + WOBS_CLUE_AT);
    oa->modal_drawn = (uint8_t)modal_now;
    oa->delay_drawn = (uint8_t)delay_now;
    if (suppressed) {
        memset(mask + WMASK_PRIMARY + 1, 0, WACT_PRIMARY - 1);
        wobs_clear_item_masks(mask);
    }
    if (delay_now) {
        if (oa->sel == WOBS_SEL_ITEM) mask[WMASK_INV + WACT_INV_USE + oa->sel_slot] = 1;
        memset(mask + WMASK_SIDE + 1, 0, WACT_SIDE - 1);
    }
    /* Outside interfaces COUNT=1 modifies Loot to Check. Mirror the final primary mask even on cached ticks. */
    if (!modal_now) mask[WMASK_COUNT + 1] = m[WACT_GRAVE];
    wobs_write_gear(o->st, oa, a, items_touched, obs, mask);
    oa->fresh = 0;
}

/* ---- decode ---- */

static const int WOBS_HELD_KIND[WORLD_HELD_EXTRA] = {WORLD_ENV_OBJ_VERB_EQUIP, WORLD_ENV_OBJ_VERB_EAT, WORLD_ENV_OBJ_VERB_DRINK};

/** Units of WeAmount amt out of held: the fixed amount, all, or all but one. */
static inline uint32_t wobs_units(int amt, uint32_t held) {
    if (amt == WE_AMT_ALL) return held;
    if (amt == WE_AMT_ALL_BUT_ONE) return held ? held - 1 : 0;
    return WE_AMOUNT_UNITS[amt];
}

/** IFACE class c with WeAmount amt into the modal button of in, or client state (page, search letter) for buttons the server never
    sees. */
static inline void wobs_decode_iface(const World* w, WobsWorld* o, uint32_t agent, int c, int amt, WorldInput* in) {
    WobsAgent* oa = &o->agents[agent];
    const WorldAgent* a = &w->agents[agent];
    WorldEcon* e = w->econ;
    int win = c >= WIF_WIN && c < WIF_INV ? c - WIF_WIN : -1, inv = c >= WIF_INV && c < WIF_GE ? c - WIF_INV : -1;
    int ge = c >= WIF_GE && c < WIF_BTN ? c - WIF_GE : -1, btn = c >= WIF_BTN ? c - WIF_BTN : -1;
    if (btn == WOBS_BTN_PAGE_UP) {
        oa->page--;
        return;
    }
    if (btn == WOBS_BTN_PAGE_DOWN) {
        oa->page++;
        return;
    }
    if (btn == WOBS_BTN_CLOSE && a->modal != WORLD_MODAL_TRADE) {
        in->modal_op = WORLD_MODAL_OP_CLOSE;
        return;
    }
    if (btn >= WOBS_BTN_LETTER) {
        oa->letter = (uint8_t)(btn - WOBS_BTN_LETTER), oa->page = 0;
        return;
    }
    int slot = wobs_page_slot(oa, win);
    WeButton b = {0, 0, 0};
    switch ((WorldModal)a->modal) {
        case WORLD_MODAL_BANK: {
            const WorldBank* bank = &e->banks[agent];
            if (win >= 0) b = (WeButton){WE_BANK_WITHDRAW, (uint16_t)slot, (uint32_t)amt};
            else if (inv >= 0) b = (WeButton){WE_BANK_DEPOSIT, (uint16_t)inv, (uint32_t)amt};
            else if (btn == WOBS_BTN_DEPOSIT_INV) b.op = WE_BANK_DEPOSIT_INV;
            else if (btn == WOBS_BTN_DEPOSIT_WORN) b.op = WE_BANK_DEPOSIT_WORN;
            else if (btn == WOBS_BTN_NOTE) b = (WeButton){WE_BANK_NOTE, 0, (uint32_t)!bank->withdraw_note};
            else if (btn == WOBS_BTN_PLACEHOLDER) b = (WeButton){WE_BANK_ALWAYS_PLACEHOLDER, 0, (uint32_t)!bank->always_placeholder};
            break;
        }
        case WORLD_MODAL_SHOP:
            if (win >= 0) b = (WeButton){WE_SHOP_BUY, oa->shop_obj[win], (uint32_t)amt};
            else if (inv >= 0) b = (WeButton){WE_SHOP_SELL, (uint16_t)inv, (uint32_t)amt};
            break;
        case WORLD_MODAL_GE: {
            const WeAgent* ea = &e->agents[agent];
            if (ge >= 0) {
                int s = ge / WOBS_GE_OPS, j = ge % WOBS_GE_OPS;
                b = j == WOBS_GE_BUY ? (WeButton){WE_GE_OPEN_BUY, (uint16_t)s, 0}
                    : j == WOBS_GE_ABORT ? (WeButton){WE_GE_ABORT, (uint16_t)s, 0}
                                         : (WeButton){WE_GE_COLLECT, (uint16_t)s, (uint32_t)(WE_COLLECT_ITEMS + j - WOBS_GE_COLLECT_ITEMS)};
            } else if (inv >= 0) b = (WeButton){WE_GE_OPEN_SELL, (uint16_t)inv, 0};
            else if (win >= 0) b = (WeButton){WE_GE_SEARCH, 0, WM_ITEMS[o->st->ge_order[o->st->ge_letter[oa->letter] + slot]].obj};
            else if (btn == WOBS_BTN_GE_QTY || btn == WOBS_BTN_GE_QTY_ADD || btn == WOBS_BTN_GE_PRICE) {
                /* Only sale quantities have a source stack. Numeric input uses the last two classes for 10M and 100M. */
                WeOp op = btn == WOBS_BTN_GE_PRICE ? WE_GE_PRICE : btn == WOBS_BTN_GE_QTY ? WE_GE_QTY : WE_GE_QTY_ADD;
                uint32_t value = amt == WE_AMT_ALL ? 10000000u : amt == WE_AMT_ALL_BUT_ONE ? 100000000u : WE_AMOUNT_UNITS[amt];
                if (op != WE_GE_PRICE && ea->setup_side == WM_SELL) value = wobs_units(amt, we_held_both(&a->inv, ea->setup_obj));
                b = (WeButton){op, 0, value};
            } else if (btn == WOBS_BTN_GE_PRICE_DOWN) b = (WeButton){WE_GE_PRICE_PCT, 0, (uint32_t)-5};
            else if (btn == WOBS_BTN_GE_PRICE_UP) b = (WeButton){WE_GE_PRICE_PCT, 0, 5};
            else if (btn == WOBS_BTN_GE_PRICE_GUIDE) b.op = WE_GE_PRICE_GUIDE;
            else if (btn == WOBS_BTN_GE_CONFIRM) b.op = WE_GE_CONFIRM;
            else if (btn == WOBS_BTN_GE_BACK) b.op = WE_GE_BACK;
            else if (btn == WOBS_BTN_GE_COLLECT_INV) b = (WeButton){WE_GE_COLLECT_ALL, 0, wobs_ge_collect_all_form(e, agent)};
            else if (btn == WOBS_BTN_GE_COLLECT_BANK) b = (WeButton){WE_GE_COLLECT_ALL, 0, WE_COLLECT_BANK};
            break;
        }
        case WORLD_MODAL_TRADE:
            if (win >= 0) b = (WeButton){WE_TRADE_REMOVE, (uint16_t)win, (uint32_t)amt};
            else if (inv >= 0) b = (WeButton){WE_TRADE_OFFER, (uint16_t)inv, (uint32_t)amt};
            else if (btn == WOBS_BTN_TRADE_ACCEPT) b.op = WE_TRADE_ACCEPT;
            else if (btn == WOBS_BTN_TRADE_DECLINE) b.op = WE_TRADE_DECLINE;
            break;
        case WORLD_MODAL_DIALOG:
        case WORLD_MODAL_LOCK: b.op = (uint8_t)(1 + win); break;
        case WORLD_MODAL_MAKE:
        case WORLD_MODAL_BUILD: b = (WeButton){1, (uint16_t)win, amt == WE_AMT_ALL ? WSK_MAKE_ALL : wobs_units(amt, 0)}; break;
        case WORLD_MODAL_SLAYER: b = (WeButton){1, (uint16_t)slot, wobs_units(amt, 0)}; break;
        case WORLD_MODAL_GRAVE:
            if (win >= 0) b = (WeButton){1, (uint16_t)slot, 0};
            else if (btn == WOBS_BTN_GE_COLLECT_INV) b.op = 2;
            break;
        case WORLD_MODAL_OFFICE:
            if (world_death_intro_active(a)) b = (WeButton){WE_OFFICE_INTRO, (uint16_t)win, 0};
            else if (win >= 0) b = (WeButton){WE_OFFICE_TAKE, (uint16_t)slot, 0};
            else if (inv >= 0) b = (WeButton){WE_OFFICE_OFFER, (uint16_t)inv, 0};
            else if (btn == WOBS_BTN_GE_COLLECT_INV) b.op = WE_OFFICE_ALL;
            else if (btn == WOBS_BTN_GE_CONFIRM) b.op = WE_OFFICE_TRANSFER;
            break;
        default: break;
    }
    if (!b.op) world_abort("iface class with no button in the open modal");
    in->modal_op = b.op, in->modal_slot = b.slot, in->modal_value = b.value;
}

/** Turns agent's heads (class per head) into its WorldInput through the slots its last obs showed. A class outside mask (the mask
    that obs carried) aborts. The selection the obs showed applies this tick: INV Use on a slot and PRIMARY entity classes use the
    selected item (or cast the selected spell on the slot); any non-noop class of PRIMARY, INV, IFACE or SPELL ends it. A new
    selection (INV Use without one, an item spell) costs the tick: the server sees it only with the next click. A SPELL class beats an
    INV Use select in the same tick. */
static inline void wobs_decode(const World* w, WobsWorld* o, uint32_t agent, const int act[WHEAD_N], const uint8_t* mask, WorldInput* in) {
    for (int h = 0; h < WHEAD_N; h++)
        if (!mask[WMASK_AT[h] + act[h]]) {
            fprintf(stderr, "world: tick %u agent %u head %d class %d, modal %d\n", w->tick, agent, h, act[h], w->agents[agent].modal);
            world_abort("decoded a class its mask did not allow");
        }
    WobsAgent* oa = &o->agents[agent];
    const WorldAgent* a = &w->agents[agent];
    memset(in, 0, sizeof(*in));
    WobsSel sel = (WobsSel)oa->sel;
    int spell = act[WHEAD_SPELL] - 1;
    int spell_selected = 0;
    if (act[WHEAD_PRIMARY] || act[WHEAD_IFACE] || act[WHEAD_INV] || spell >= 0) oa->sel = WOBS_SEL_NONE;
    if (spell >= 0 && a->c.autocast_pick != WORLD_CAST_MANUAL) {
        in->autocast = (uint16_t)(SKILL_BOOKS[oa->book][spell] + 1);
        if (a->c.autocast_pick == WORLD_CAST_DEFENSIVE) oa->side_acd_cd = w->tick + WOBS_PRAYER_CD;
        else oa->side_ac_cd = w->tick + WOBS_PRAYER_CD;
    } else if (spell >= 0 && w->skill->other->ix->book[oa->book][spell] == WSO_BOOK_CAST) {
        in->spell = (uint16_t)(SKILL_BOOKS[oa->book][spell] + 1);
    } else if (spell >= 0 && !(sel == WOBS_SEL_SPELL && spell == oa->sel_spell)) {
        oa->sel = WOBS_SEL_SPELL, oa->sel_spell = (uint8_t)spell;
        spell_selected = 1;
    }
    int side = act[WHEAD_SIDE];
    if (side == WACT_SIDE_RUN) {
        in->if_op = a->move_speed == WORLD_MOVE_RUN ? WORLD_IF_RUN_OFF : WORLD_IF_RUN_ON;
        oa->side_run_cd = w->tick + WOBS_SIDE_CD;
    } else if (side) {
        in->if_op = WORLD_IF_BUTTON, in->button = (uint16_t)(side - 1);
        if (side == WACT_SIDE_SPECIAL) oa->side_spec_cd = w->tick + WOBS_SIDE_CD;
        else if (side == WACT_SIDE_RETALIATE) oa->side_retal_cd = w->tick + WOBS_SIDE_CD;
        else if (side >= WACT_SIDE_STYLE && side < WACT_SIDE_PRAYER) oa->side_style_cd = w->tick + WOBS_SIDE_CD;
        else if (side >= WACT_SIDE_PRAYER && side < WACT_SIDE_AUTOCAST)
            oa->side_prayer_cd = w->tick + (a->p.base[OSRS_SKILL_PRAYER] >= 37 ? 4u : WOBS_PRAYER_CD);
        else if (side == WACT_SIDE_AUTOCAST) oa->side_ac_cd = w->tick + WOBS_SIDE_CD;
        else if (side == WACT_SIDE_AUTOCAST_DEFENSIVE) oa->side_acd_cd = w->tick + WOBS_SIDE_CD;
    }
    if (act[WHEAD_IFACE]) {
        int def_amt = (a->modal == WORLD_MODAL_MAKE || (a->modal == WORLD_MODAL_BUILD && w->con->agents[agent].menu == WCN_MENU_PLANKS)) ? WE_AMT_ALL : WE_AMT_1;
        wobs_decode_iface(w, o, agent, act[WHEAD_IFACE], act[WHEAD_COUNT] ? act[WHEAD_COUNT] - 1 : def_amt, in);
    }
    for (int h = 0; h < WORLD_HELD_EXTRA; h++) {
        int c = act[WHEAD_EQUIP + h];
        if (!c) continue;
        if (c >= WACT_SLOT) {
            int op = c < WACT_WORN_OP ? 0 : (c - WACT_WORN_OP) % WOBS_WORN_OPS + 1;
            in->worn = (uint8_t)(1 + WORLD_GEAR_WEARPOS[op ? (c - WACT_WORN_OP) / WOBS_WORN_OPS : c - WACT_SLOT]);
            in->worn_op = (uint8_t)op;
            continue;
        }
        in->held_slot[h] = (uint8_t)(c - 1);
        in->held_iop[h] = (uint8_t)wobs_iop_with(a->inv.obj[c - 1], WOBS_HELD_KIND[h]);
        if (h == 0) {
            const OsrsObjEquip* eq = osrs_obj_equip(a->inv.obj[c - 1]);
            if (eq) {
                for (int gs = 0; gs < WOBS_WORN; gs++)
                    if (WORLD_GEAR_WEARPOS[gs] == eq->wearpos[0]) { oa->unequip_cd[gs] = w->tick + WOBS_UNEQUIP_CD, oa->unequip_cd_active = 1; break; }
            }
        }
    }
    int inv = act[WHEAD_INV];
    if (inv >= WACT_INV_USE) {
        int slot = inv - WACT_INV_USE;
        if (sel == WOBS_SEL_NONE && spell < 0) oa->sel = WOBS_SEL_ITEM, oa->sel_slot = (uint8_t)slot, oa->sel_obj = a->inv.obj[slot];
        else if (sel == WOBS_SEL_ITEM && slot != oa->sel_slot) in->inv_op = WORLD_INV_USE, in->inv_slot = oa->sel_slot, in->inv_target = (uint8_t)slot;
        else if (sel == WOBS_SEL_SPELL) in->spell = (uint16_t)(SKILL_BOOKS[oa->book][oa->sel_spell] + 1), in->inv_slot = (uint8_t)slot;
    } else if (inv) {
        int slot = (inv - 1) / WOBS_OPS, iop = (inv - 1) % WOBS_OPS + 1;
        int kind = wtab_kind(WORLD_ENV_OBJ_OPS[a->inv.obj[slot]], iop - 1);
        int drop_collide = 0;
        if (kind == WORLD_ENV_OBJ_VERB_DROP)
            for (int h = 0; h < WORLD_HELD_EXTRA; h++)
                if (in->held_iop[h] && in->held_slot[h] == (uint8_t)slot) drop_collide = 1;
        if (!drop_collide) {
            in->inv_op = kind == WORLD_ENV_OBJ_VERB_DROP ? WORLD_INV_DROP : WORLD_INV_OP;
            in->inv_slot = (uint8_t)slot, in->inv_iop = (uint8_t)iop;
        }
    }
    int c = act[WHEAD_PRIMARY];
    if (!c || (spell_selected && c >= WACT_NPC)) return;
    if (sel == WOBS_SEL_ITEM) in->inv_slot = oa->sel_slot;
    if (c < WACT_NPC) {
        int dx, dy;
        if (c < WACT_FAR) dx = (c - WACT_WALK) / WOBS_GRID - WOBS_GRID_R, dy = (c - WACT_WALK) % WOBS_GRID - WOBS_GRID_R;
        else dx = WORLD_ENV_FAR[c - WACT_FAR][0], dy = WORLD_ENV_FAR[c - WACT_FAR][1];
        in->click = WORLD_CLICK_WALK;
        in->tile = osrs_world_pack_tile((uint32_t)(a->p.x + dx), (uint32_t)(a->p.y + dy), a->plane);
        return;
    }
    if (c == WACT_GRAVE) {
        in->click = WORLD_CLICK_GRAVE;
        if (act[WHEAD_COUNT] == 1) in->op = 2;
        return;
    }
    /* Selection overrides the menu op identically for every entity kind. */
    if (sel == WOBS_SEL_ITEM) in->op = WORLD_OP_USE;
    else if (sel == WOBS_SEL_SPELL) {
        in->op = WORLD_OP_SPELL;
        in->spell = (uint16_t)(SKILL_BOOKS[oa->book][oa->sel_spell] + 1);
    }
    if (c < WACT_PLAYER) {
        int k = c - WACT_NPC;
        in->click = WORLD_CLICK_NPC;
        in->handle = oa->npc[k / WOBS_OPS].idx;
        if (!in->op) in->op = (uint8_t)(k % WOBS_OPS + 1);
    } else if (c < WACT_LOC) {
        int k = c - WACT_PLAYER;
        in->click = WORLD_CLICK_PLAYER;
        in->handle = oa->player[k / WOBS_PLAYER_OPS];
        if (!in->op) in->op = WOBS_PLAYER_OP[k % WOBS_PLAYER_OPS];
    } else if (c < WACT_OBJ) {
        int k = c - WACT_LOC;
        const WobsLoc* l = &oa->loc[k / WOBS_OPS];
        in->click = WORLD_CLICK_LOC;
        in->tile = l->tile, in->type = l->def, in->shape_angle = l->shape_angle;
        if (!in->op) in->op = (uint8_t)(k % WOBS_OPS + 1);
    } else {
        int k = c - WACT_OBJ;
        const WobsObj* g = &oa->obj[k / WOBS_OPS];
        in->click = WORLD_CLICK_OBJ;
        in->tile = g->tile, in->type = g->obj;
        if (!in->op) in->op = (uint8_t)(k % WOBS_OPS + 1);
    }
}

#endif
