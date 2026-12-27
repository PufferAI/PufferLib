/* Other skills on the world_skill.h row tables: Thieving (pickpockets, stalls, chests), Prayer (bury/scatter, bone
   offering on SKILL_ALTARS), Magic utility (alchemy, enchant and superheat recipe spells, teleports), Runecraft (talisman on
   the ruins, craft at the altar, exit portal), doors and gates (open op), Agility courses (OBSTACLE rows with their SKILL_OBSTACLE moves, marks of
   grace), Farming (world_farming.h), Hunter (world_hunter.h), and the skill-less SKILL_FORAGE loc interactions (crops, water sources, dairy
   cows, windmills), sheep shearing (shear.tsv), the Lumbridge Home Teleport stages and the rune essence mine teleports and exit portals
   (essence_mine.tsv), teleport jewellery (jewellery.tsv: Rub menus, worn ops, Wilderness warnings, the ring of life, landings, fountain recharges). Run energy is the engine's
   (world_agent_energy).

   world_content.h attaches this after the base skills. world_account_enter calls the registered
   skill_login hook once per login. wsk_world_tick runs the hunter tick through WorldSkill.other_tick.

   Disabled rows (target_script never binds them, so they are masked): OBSTACLE rows without a move source or with an EDGE move on a
   placement that owns no agility edge, PLANT rows without a sourced yield, TRAP rows of a trap with no SKILL_TRAPS locs, pickpockets
   with an unpublished stun or damage, stalls and chests without a whole-tick respawn, spells off the standard book, recipe spells
   matching no item spell, OTHER spells, teleports without coords. wso_index_create counts them in WsoIndex.disabled[kind]. */
#ifndef OSRS_WORLD_SKILL_OTHER_H
#define OSRS_WORLD_SKILL_OTHER_H

#include <ctype.h>

#include "ocean/osrs/world/gen/jewellery_generated.h"
#include "ocean/osrs/world/gen/npc_rules_generated.h"
#include "ocean/osrs/world/world_skill.h"

enum {
    WSO_SCRIPT_BASE = 0x1100,
    WSO_S_PICK = WSO_SCRIPT_BASE,
    WSO_S_PICK_ROLL,
    WSO_S_STUN_HIT,
    WSO_S_STALL,
    WSO_S_STALL_LOOT,
    WSO_S_CHEST,
    WSO_S_CHEST_LOOT,
    WSO_S_WAIT,
    WSO_S_BURY,
    WSO_S_BURY_DONE,
    WSO_S_ALTAR,
    WSO_S_ALTAR_OFFER,
    WSO_S_PRAY,
    WSO_S_SPELL,
    WSO_S_SPELL_QUEUED,
    WSO_S_TELEPORT,
    WSO_S_RUINS,
    WSO_S_PORTAL,
    WSO_S_CRAFT,
    WSO_S_FORAGE,
    WSO_S_FORAGE_DONE,
    WSO_S_OBSTACLE,
    WSO_S_OBSTACLE_LAND,
    WSO_S_OBSTACLE_DONE,
    WSO_S_OBSTACLE_FAIL,
    WSO_S_OBSTACLE_AP,
    WSO_S_DOOR,
    WSO_S_FARM_OP,
    WSO_S_FARM_USE,
    WSO_S_FARM_PLANT,
    WSO_S_FARM_TREAT,
    WSO_S_FARM_RAKE,
    WSO_S_FARM_DIG,
    WSO_S_FARM_HARVEST,
    WSO_S_FARM_PAY,
    WSO_S_FARM_NOTE,
    WSO_S_HUNT_LAY,
    WSO_S_HUNT_LAID,
    WSO_S_HUNT_TAKE,
    WSO_S_HUNT_TAKEN,
    WSO_S_HUNT_CATCH,
    WSO_S_HUNT_NETTED,
    WSO_S_HUNT_RESET,
    WSO_S_IMPLING_LOOT,
    WSO_S_CAST,
    WSO_S_SHEAR,
    WSO_S_SHEAR_DONE,
    WSO_S_HOME_STAGE,
    WSO_S_HOME_LAND,
    WSO_S_ESS_TELE,
    WSO_S_ESS_PORTAL,
    WSO_S_ESS_IMPACT,
    WSO_S_ESS_JUMP,
    WSO_S_JEWEL_RUB,
    WSO_S_JEWEL_PICK,
    WSO_S_JEWEL_LAND,
    WSO_S_JEWEL_FOUNTAIN,
    WSO_S_JEWEL_WORN,
    WSO_S_JEWEL_CONFIRM,
    WSO_S_JEWEL_HIT,
    WSO_S_OBELISK,
    WSO_S_DISPENSER_TAG,
    WSO_S_DISPENSER_REDEEM,
    WSO_S_LOC_SPELL,
    WSO_S_LOC_SPELL_AGAIN,
    WSO_S_OBJ_SPELL,
    WSO_S_OBJ_SPELL_LAND,
    WSO_S_COIN_POUCH,
    WSO_S_ECTO_REFILL,
    WSO_SCRIPT_END,
};

#define WSO_ECTOPHIAL_FULL 4251u
#define WSO_ECTOPHIAL_EMPTY 4252u
#define WSO_ECTOFUNTUS_LOC 16648u
#define WSO_COIN_POUCH_CAP 28u

#define WSO_MILL_FLOUR_MAX 30
/* osrs-dumps rev 241 dump.loc wilderness_portal_stone_0..5 (14826..14831, op1 Activate; one id per site, its four obelisks on the corners
   of a 5x5 around the pad). Void WildernessObelisk.kt (the wiki: "after a short delay"): the pad goes WSO_OBELISK_TICKS after Activate. */
#define WSO_OBELISK_LOC 14826
#define WSO_OBELISKS 6
#define WSO_OBELISK_TICKS 7
/* osrs-dumps rev 241: wildy_agility_pillar (op1 Tag, op3 Redeem), wildy_agility_token, the course's obstical_pipe2. Wiki Wilderness Agility
   Course, Ticket bonuses: tickets redeemed at once give 200 xp each, 210 from 11, 220 from 51, 230 from 101. */
#define WSO_DISPENSER_LOC 53224
#define WSO_AGILITY_TICKET_OBJ 29460
#define WSO_WILDY_COURSE_PIPE 23137
#define WSO_DOOR_TICKS 500u
#define WSO_SHORTCUT_XP_COOLDOWN 20u
#define WSO_DOOR_ZONE_LOCS 512
#define WSO_DOOR_STEPPED 1
#define WSO_TICKS_PER_MINUTE 100u
#define WSO_MARK_COOLDOWN_MINUTES 3u
#define WSO_MARK_DESPAWN_TICKS 1000u
#define WSO_MARK_LEVEL_OVER 20
#define WSO_MARK_PENALTY 5

enum {
    WSO_RNG_ROLL = 0x200,
    WSO_RNG_STUN_DAMAGE,
    WSO_RNG_LOOT,
    WSO_RNG_LOOT_QTY,
    WSO_RNG_LANDING,
    WSO_RNG_KEEP,
    WSO_RNG_DEPLETE,
    WSO_RNG_OBSTACLE,
    WSO_RNG_MARK,
    WSO_RNG_MARK_TILE,
    WSO_RNG_ESS_LANDING,
    WSO_RNG_ESS_EXIT,
    WSO_RNG_OBELISK,
    WSO_RNG_OBELISK_LANDING,
    WSO_RNG_DODGY,
    WSO_RNG_ETERNAL = 0x210,
    WSO_RNG_TERTIARY = 0x240,
    WSO_RNG_POUCH = 0x280,
    WSO_RNG_ROGUE = 0x2a0,
    WSO_RNG_ROGUE_COINS,
};

#define WSO_LOOT_FRACTION_BITS 24
#define WSO_RC_ROWS 2

/* ---- shared pieces ---- */

static inline const SkillPouch* wso_coin_pouch(uint16_t obj) {
    for (size_t i = 0; i < sizeof(SKILL_POUCHES) / sizeof(SKILL_POUCHES[0]); i++) {
        if (obj == SKILL_POUCHES[i].obj) return &SKILL_POUCHES[i];
        if (obj < SKILL_POUCHES[i].obj) break;
    }
    return NULL;
}

/** SKILL_LOOT range semantics (world_skill_rows.h): Always entries all award, tertiaries roll alone, the rest share one
    exclusive roll at 2^-24 resolution. */
static inline void wso_loot_mult(World* w, uint32_t agent, uint16_t first, uint16_t count, uint32_t mult) {
    uint32_t x = w_random(w, agent, WSO_RNG_LOOT, 1u << WSO_LOOT_FRACTION_BITS), picked = 0;
    uint64_t cum = 0;
    for (uint16_t i = 0; i < count; i++) {
        const SkillLoot* e = &SKILL_LOOT[first + i];
        int always = e->num == e->den, tertiary = e->flags & SKILL_LOOT_TERTIARY;
        if (!always && tertiary && w_random(w, agent, WSO_RNG_TERTIARY + i, e->den) >= e->num) continue;
        if (!always && !tertiary) {
            if (picked) continue;
            cum += ((uint64_t)e->num << WSO_LOOT_FRACTION_BITS) / e->den;
            if (x >= cum) continue;
            picked = 1;
        }
        if (e->obj == OSRS_OBJ_NONE) continue;
        if (mult == 2) {
            const SkillPouch* p = wso_coin_pouch(e->obj);
            if (p) {
                /* Rogue equipment gives the second share directly, not another pouch. */
                w_give(w, agent, p->obj, 1);
                /* Wiki Hero: 200 bonus coins even though the pouch contains 200..300. */
                uint32_t coins = p->gp_min;
                if (p->gp_max > p->gp_min && p->obj != 22537)
                    coins += w_random(w, agent, WSO_RNG_ROGUE_COINS, p->gp_max - p->gp_min + 1);
                w_give(w, agent, WORLD_OBJ_COINS, coins);
                continue;
            }
        }
        uint32_t n = (e->qty_min + (e->qty_max > e->qty_min ? w_random(w, agent, WSO_RNG_LOOT_QTY + i, e->qty_max - e->qty_min + 1) : 0)) * mult;
        w_give(w, agent, (e->flags & SKILL_IO_NOTED) ? osrs_obj_cert_link(e->obj) : e->obj, n);
    }
}

static inline void wso_loot(World* w, uint32_t agent, uint16_t first, uint16_t count) {
    wso_loot_mult(w, agent, first, count, 1);
}

#include "ocean/osrs/world/world_farming.h"
#include "ocean/osrs/world/world_hunter.h"

typedef struct {
    const OsrsWorldStatic* s;
    uint16_t* obj_bury; /* Bury and Scatter rows; only WSO_USE_BONE inputs can be offered. */
    uint16_t* def_rc;
    uint8_t* def_rc_op;
    uint8_t* def_ruins;
    uint8_t* def_portal;
    uint8_t* def_portal_op;
    uint16_t* def_thieve;
    uint16_t* def_spell; /* per loc def: the loc spell row cast on it (Charge Orb on its obelisk), WORLD_NONE16 none */
    uint8_t* def_thieve_op;
    uint8_t* def_altar;
    uint8_t* def_pray;
    uint8_t* def_pray_op;
    uint16_t* def_forage;
    uint8_t* def_forage_n;
    uint16_t* def_obstacle;
    uint8_t* def_obstacle_op;
    uint16_t* def_door;
    uint32_t* thieve_place;
    uint32_t thieve_n;
    uint8_t* row_on;
    uint8_t* cast_on;
    uint8_t* obj_use;
    uint64_t* recipes;
    uint32_t recipe_n;
    uint8_t book[SKILL_BOOK_KINDS][SKILL_BOOK_SLOTS];
    uint32_t disabled[SKILL_ROW_KIND_COUNT];
    WfmIndex* farm;
    WhtIndex* hunt;
    uint32_t obelisk[WSO_OBELISKS]; /* the packed centre of each obelisk site's 3x3 pad, by cache id - WSO_OBELISK_LOC */
    uint16_t dispenser_def, wildy_course;
} WsoIndex;

/* Queued item spell (OR AlchemyScript.kt queueAlchemy), the altar being offered at (OR GildedAltarEvents.kt), agility course
   progress (LostCity %<course>_progress, one course at a time), the obstacle landing tile and the mark of grace cooldown minute.
   home_cast, home_row: the tick and row of the home teleport cast in progress. The account's own Home Teleport landing and essence mine teleporter are
   WorldAgent.home_landed and ess_teleporter (they survive logins). */
typedef struct {
    uint32_t altar_tile;
    uint16_t altar_def, spell_row, spell_obj;
    uint8_t altar_shape_angle, spell_slot;
    uint32_t obstacle_dest, mark_minute;
    uint16_t course;
    uint8_t course_step, lap_untagged; /* a Wilderness Agility Course lap done since the dispenser was last tagged */
    uint32_t home_cast;
    uint32_t shortcut_xp_until;
    uint32_t pick_stun_until;
    uint16_t home_row, pad2;
    WorldTarget loc_spell; /* the last loc spell cast (row in use_obj), recast by its weak queue */
} WsoAgent;

typedef struct WorldSkillOther {
    const WsoIndex* ix;
    uint32_t* restock_until;
    WfmWorld* farm;
    WhtWorld* hunt;
    uint32_t obelisk_due[WSO_OBELISKS]; /* the tick each obelisk site's pad goes, 0 idle */
    WsoAgent* agents;
} WorldSkillOther;

/* ---- index ---- */

/** Op names equal up to case, with '-' and ' ' alike (the cache spells Steal-from, Steal-From and Steal from). */
static inline int wso_op_eq(const char* a, const char* b) {
    for (; *a && *b; a++, b++) {
        char x = *a == '-' ? ' ' : (char)tolower((unsigned char)*a), y = *b == '-' ? ' ' : (char)tolower((unsigned char)*b);
        if (x != y) return 0;
    }
    return *a == *b;
}

static inline int wso_loc_op(const OsrsWorldStatic* s, uint16_t def, const char* name) {
    for (int k = 0; k < 5; k++)
        if (s->loc_defs[def].op[k] && wso_op_eq(osrs_world_op_name(s, s->loc_defs[def].op[k]), name)) return k + 1;
    return 0;
}

/** Rows enabled by their data alone. EDGE obstacles require a placement with a shortcut edge. */
static inline int wso_row_supported(int r) {
    const SkillRow* row = &SKILL_ROWS[r];
    switch (row->kind) {
        case SKILL_ROW_PICKPOCKET: {
            const SkillThieve* th = &SKILL_THIEVE[row->aux];
            return th->stun_ticks != SKILL_NONE8 && th->damage_min != SKILL_NONE8 && th->damage_max != SKILL_NONE8;
        }
        case SKILL_ROW_STALL:
        case SKILL_ROW_CHEST: return SKILL_THIEVE[row->aux].respawn_ticks != SKILL_NONE16;
        case SKILL_ROW_BURY: return row->in_count == 1;
        case SKILL_ROW_RUNECRAFT: return 1;
        case SKILL_ROW_OBSTACLE: {
            uint8_t move = SKILL_OBSTACLE[row->aux].move;
            return move != SKILL_MOVE_NONE && move != SKILL_MOVE_EDGE;
        }
        case SKILL_ROW_SPELL: {
            const SkillSpell* sp = &SKILL_SPELL[row->aux];
            if (sp->book > SKILL_BOOK_LUNAR) return 0;
            if (sp->type == SKILL_SPELL_TELEPORT || sp->type == SKILL_SPELL_HOME) return sp->dest_count > 0;
            if (sp->type == SKILL_SPELL_HIGH_ALCH || sp->type == SKILL_SPELL_LOW_ALCH || sp->type == SKILL_SPELL_COMBAT || sp->type == SKILL_SPELL_OBJ) return 1;
            if (sp->type == SKILL_SPELL_LOC) return row->out_count > 0 && row->target != SKILL_NONE16;
            return sp->type == SKILL_SPELL_ITEM && row->out_count > 0;
        }
        case SKILL_ROW_PLANT: return SKILL_CROP[row->aux].yield != SKILL_YIELD_NONE;
        case SKILL_ROW_TRAP: return row->tier_count > 0 || wht_trap_kind(SKILL_HUNT[row->aux].trap_obj) >= 0;
        default: return 0;
    }
}

/** Traversal edges from the agility shortcut data owned by static placement p. */
static inline uint32_t wso_agility_edge_count(const OsrsWorldStatic* s, uint32_t p) {
    uint32_t n = 0;
    for (uint32_t e = s->locs[p].edge_first; e < (uint32_t)s->locs[p].edge_first + s->locs[p].edge_count; e++)
        n += s->edges[e].source == OSRS_WORLD_EDGE_AGILITY_SHORTCUTS;
    return n;
}

/** Binds every target loc of row r in def_row (abort on a second row), its op slot named by the row in def_op. */
static inline void wso_bind_locs(const OsrsWorldStatic* s, int r, uint16_t* def_row, uint8_t* def_op) {
    const SkillRow* row = &SKILL_ROWS[r];
    for (uint32_t i = SKILL_TARGET_OFF[row->target]; i < SKILL_TARGET_OFF[row->target + 1]; i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_TARGET_IDS[i]);
        if (def == OSRS_WORLD_NONE16) continue;
        if (def_row[def] != WORLD_NONE16 && def_row[def] != r) world_abort("wso: one thieving loc on two rows");
        def_row[def] = (uint16_t)r;
        def_op[def] = (uint8_t)wso_loc_op(s, def, SKILL_OP_NAMES[row->op]);
        if (!def_op[def]) {
            fprintf(stderr, "wso: thieving loc %u (row %d) has no op %s\n", SKILL_TARGET_IDS[i], r, SKILL_OP_NAMES[row->op]);
            world_abort("wso: thieving loc without its row op");
        }
    }
}

/* Spellbook class kinds (SKILL_BOOKS order): no row casts it, cast at once (teleports), cast on an inventory item
   (alchemy, enchant, superheat: the spell is selected, then the item), or cast on a target (combat spells: selected, then the NPC or player). */
typedef enum { WSO_BOOK_NONE, WSO_BOOK_CAST, WSO_BOOK_ON_ITEM, WSO_BOOK_ON_TARGET, WSO_BOOK_ON_LOC, WSO_BOOK_ON_OBJ } WsoBookKind;

#define WSO_USE_LOC 1u
#define WSO_USE_FARM 2u
#define WSO_USE_RC 4u
#define WSO_USE_NPC 8u
#define WSO_USE_BONE 16u
#define WSO_USE_NOTE 32u

static inline uint64_t wso_recipe_key(uint16_t parent, uint16_t obj) {
    return (uint64_t)parent << 40 | (uint64_t)obj << 24;
}

/** Spell rows castable by row id (enabled rows and every item spell with an enabled recipe row), the recipe index (parent spell,
    cast obj, inputs descending, row), the book kinds and the item uses not bound by skill rows. */
static inline void wso_index_book(WsoIndex* ix) {
    ix->cast_on = (uint8_t*)calloc(SKILL_ROW_COUNT, 1);
    ix->recipes = (uint64_t*)malloc(SKILL_ROW_COUNT * sizeof(uint64_t));
    if (!ix->cast_on || !ix->recipes) world_abort("wso: index allocation failed");
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_SPELL || !ix->row_on[r]) continue;
        ix->cast_on[r] = 1;
        uint16_t parent = SKILL_SPELL_PARENT[row->aux];
        if (parent == SKILL_NONE16) continue;
        ix->cast_on[parent] = 1;
        ix->recipes[ix->recipe_n++] = wso_recipe_key(parent, SKILL_IO[row->io_first].obj) | (uint64_t)(0xFFu - row->in_count) << 16 | (uint64_t)r;
    }
    qsort(ix->recipes, ix->recipe_n, sizeof(uint64_t), wsk_u64_cmp);
    for (int b = 0; b < SKILL_BOOK_KINDS; b++)
        for (int k = 0; k < SKILL_BOOK_SLOTS; k++) {
            uint16_t r = SKILL_BOOKS[b][k];
            uint8_t type = r == SKILL_NONE16 ? SKILL_SPELL_OTHER : SKILL_SPELL[SKILL_ROWS[r].aux].type;
            ix->book[b][k] = r == SKILL_NONE16 || !ix->cast_on[r] ? WSO_BOOK_NONE
                             : type == SKILL_SPELL_TELEPORT || type == SKILL_SPELL_HOME ? WSO_BOOK_CAST
                             : type == SKILL_SPELL_COMBAT                                ? WSO_BOOK_ON_TARGET
                             : type == SKILL_SPELL_LOC                                   ? WSO_BOOK_ON_LOC
                             : type == SKILL_SPELL_OBJ                                   ? WSO_BOOK_ON_OBJ
                                                                                         : WSO_BOOK_ON_ITEM;
        }
    for (int i = 0; i < WORLD_JEWEL_OBJ_COUNT; i++)
        if (WORLD_JEWEL_FAMILIES[WORLD_JEWEL_OBJS[i].family].rune) ix->obj_use[WORLD_JEWEL_OBJS[i].obj] |= WSO_USE_LOC;
    for (uint32_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++) ix->obj_use[SKILL_RUINS[i].talisman] |= WSO_USE_LOC;
    ix->obj_use[SKILL_SHEARS_OBJ] |= WSO_USE_NPC;
    for (uint32_t i = 0; i < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); i++)
        if (SKILL_FORAGE[i].op == SKILL_FORAGE_USE) ix->obj_use[SKILL_FORAGE[i].in_obj] |= WSO_USE_LOC;
    for (uint32_t i = 0; i < sizeof(SKILL_COMPOSTS) / sizeof(SKILL_COMPOSTS[0]); i++) ix->obj_use[SKILL_COMPOSTS[i].obj] |= WSO_USE_FARM;
    ix->obj_use[WSO_ECTOPHIAL_EMPTY] |= WSO_USE_LOC;
    static const uint16_t farm_tools[] = {SKILL_FARM_PLANT_CURE, SKILL_FARM_SECATEURS, SKILL_FARM_MAGIC_SECATEURS, SKILL_FARM_RAKE, SKILL_FARM_SPADE};
    for (uint32_t i = 0; i < sizeof(farm_tools) / sizeof(farm_tools[0]); i++) ix->obj_use[farm_tools[i]] |= WSO_USE_FARM;
    for (uint16_t o = SKILL_FARM_WATERING_CAN_1; o <= SKILL_FARM_WATERING_CAN_8; o++) ix->obj_use[o] |= WSO_USE_FARM;
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++)
        if (ix->farm->obj_crop[o] != WORLD_NONE16 && osrs_obj_cert_link((uint16_t)o) != OSRS_OBJ_NONE && !osrs_obj_has((uint16_t)o, OSRS_OBJ_STACKABLE))
            ix->obj_use[o] |= WSO_USE_NOTE;
}

/** Marks bit 1 << WorldTargetKind of every obj a wso owner takes by use on that kind of target. */
static inline void wso_use_objs(const WsoIndex* ix, uint8_t* bits) {
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++) {
        if (ix->obj_use[o] & (WSO_USE_LOC | WSO_USE_FARM | WSO_USE_RC | WSO_USE_BONE)) bits[o] |= 1u << WORLD_TARGET_LOC;
        if (ix->obj_use[o] & (WSO_USE_NPC | WSO_USE_NOTE)) bits[o] |= 1u << WORLD_TARGET_NPC;
    }
}

/** Marks every loc def a wso owner takes an item used on: runecraft altars and ruins, bone altars, forage use rows, farming patches. */
static inline void wso_use_locs(const WsoIndex* ix, uint8_t* defs) {
    for (uint32_t d = 0; d < ix->s->loc_def_count; d++) {
        defs[d] |= ix->def_spell[d] != WORLD_NONE16 || ix->def_rc[d * WSO_RC_ROWS] != WORLD_NONE16 || ix->def_ruins[d] != 0xFF || ix->def_altar[d] != 0xFF || ix->farm->def_type[d] != 0xFF ||
                   ix->s->loc_def_cache_id[d] == WORLD_JEWEL_FOUNTAIN_OF_RUNE || ix->s->loc_def_cache_id[d] == WORLD_JEWEL_FOUNTAIN_OF_HEROES;
        for (int i = ix->def_forage[d], n = ix->def_forage_n[d]; n > 0; i++, n--) defs[d] |= SKILL_FORAGE[i].op == SKILL_FORAGE_USE;
    }
}

static inline WsoIndex* wso_index_create(const OsrsWorldStatic* s) {
    WsoIndex* ix = (WsoIndex*)calloc(1, sizeof(WsoIndex));
    if (!ix) world_abort("wso: index allocation failed");
    ix->s = s;
    uint32_t nd = s->loc_def_count;
    ix->obj_bury = (uint16_t*)malloc(OSRS_OBJ_COUNT * sizeof(uint16_t));
    ix->obj_use = (uint8_t*)calloc(OSRS_OBJ_COUNT, 1);
    ix->def_rc = (uint16_t*)malloc(nd * WSO_RC_ROWS * sizeof(uint16_t));
    ix->def_rc_op = (uint8_t*)calloc(nd, 1);
    ix->def_ruins = (uint8_t*)malloc(nd);
    ix->def_portal = (uint8_t*)malloc(nd);
    ix->def_portal_op = (uint8_t*)calloc(nd, 1);
    ix->def_thieve = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->def_spell = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->def_thieve_op = (uint8_t*)calloc(nd, 1);
    ix->def_altar = (uint8_t*)malloc(nd);
    ix->def_pray = (uint8_t*)malloc(nd);
    ix->def_pray_op = (uint8_t*)calloc(nd, 1);
    ix->def_forage = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->def_forage_n = (uint8_t*)calloc(nd, 1);
    ix->def_obstacle = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->def_obstacle_op = (uint8_t*)calloc(nd, 1);
    ix->def_door = (uint16_t*)malloc(nd * sizeof(uint16_t));
    ix->thieve_place = (uint32_t*)malloc(SKILL_NODE_COUNT * sizeof(uint32_t));
    ix->row_on = (uint8_t*)calloc(SKILL_ROW_COUNT, 1);
    if (!ix->obj_bury || !ix->obj_use || !ix->def_rc || !ix->def_rc_op || !ix->def_ruins || !ix->def_portal || !ix->def_portal_op ||
        !ix->def_thieve || !ix->def_spell || !ix->def_thieve_op || !ix->def_altar || !ix->def_pray || !ix->def_pray_op || !ix->def_forage || !ix->def_forage_n || !ix->def_obstacle ||
        !ix->def_obstacle_op || !ix->def_door || !ix->thieve_place || !ix->row_on)
        world_abort("wso: index allocation failed");
    for (uint32_t i = 0; i < nd; i++) ix->def_forage[i] = ix->def_obstacle[i] = ix->def_door[i] = WORLD_NONE16;
    for (uint32_t i = 0; i < sizeof(SKILL_DOORS) / sizeof(SKILL_DOORS[0]); i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_DOORS[i].loc);
        if (def != OSRS_WORLD_NONE16 && osrs_world_def_of_cache_id(s, SKILL_DOORS[i].next) != OSRS_WORLD_NONE16) ix->def_door[def] = (uint16_t)i;
    }
    for (uint32_t i = 0; i < sizeof(SKILL_FORAGE) / sizeof(SKILL_FORAGE[0]); i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_FORAGE[i].loc);
        if (def == OSRS_WORLD_NONE16) continue;
        if (ix->def_forage[def] == WORLD_NONE16) ix->def_forage[def] = (uint16_t)i;
        ix->def_forage_n[def]++;
    }
    for (uint32_t i = 0; i < OSRS_OBJ_COUNT; i++) ix->obj_bury[i] = WORLD_NONE16;
    for (uint32_t i = 0; i < nd * WSO_RC_ROWS; i++) ix->def_rc[i] = WORLD_NONE16;
    for (uint32_t i = 0; i < nd; i++) ix->def_thieve[i] = ix->def_spell[i] = WORLD_NONE16;
    memset(ix->def_ruins, 0xFF, nd);
    memset(ix->def_portal, 0xFF, nd);
    memset(ix->def_altar, 0xFF, nd);
    memset(ix->def_pray, 0xFF, nd);
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind < SKILL_ROW_PICKPOCKET) continue;
        ix->row_on[r] = (uint8_t)wso_row_supported(r);
        if (row->kind == SKILL_ROW_OBSTACLE) continue; /* Count and bind after the placement pass. */
        if (!ix->row_on[r]) {
            ix->disabled[row->kind]++;
            continue;
        }
        if (row->kind == SKILL_ROW_STALL || row->kind == SKILL_ROW_CHEST) wso_bind_locs(s, r, ix->def_thieve, ix->def_thieve_op);
        if (row->kind == SKILL_ROW_SPELL && SKILL_SPELL[row->aux].type == SKILL_SPELL_LOC)
            for (uint32_t i = SKILL_TARGET_OFF[row->target]; i < SKILL_TARGET_OFF[row->target + 1]; i++) {
                uint16_t def = osrs_world_def_of_cache_id(s, SKILL_TARGET_IDS[i]);
                if (def != OSRS_WORLD_NONE16) ix->def_spell[def] = (uint16_t)r;
            }
        if (row->kind == SKILL_ROW_BURY) {
            uint16_t obj = SKILL_IO[row->io_first].obj;
            ix->obj_bury[obj] = (uint16_t)r;
            if (!strcmp(SKILL_OP_NAMES[row->op], "Bury")) ix->obj_use[obj] |= WSO_USE_BONE;
        }
        if (row->kind == SKILL_ROW_PLANT) ix->obj_use[SKILL_IO[row->io_first].obj] |= WSO_USE_FARM;
        if (row->kind != SKILL_ROW_RUNECRAFT) continue;
        ix->obj_use[SKILL_IO[row->io_first].obj] |= WSO_USE_RC;
        for (uint32_t i = SKILL_TARGET_OFF[row->target]; i < SKILL_TARGET_OFF[row->target + 1]; i++) {
            uint16_t def = osrs_world_def_of_cache_id(s, SKILL_TARGET_IDS[i]);
            if (def == OSRS_WORLD_NONE16) continue;
            int k = 0;
            while (k < WSO_RC_ROWS && ix->def_rc[def * WSO_RC_ROWS + k] != WORLD_NONE16) k++;
            if (k == WSO_RC_ROWS) world_abort("wso: more runecraft rows on one altar than WSO_RC_ROWS");
            ix->def_rc[def * WSO_RC_ROWS + k] = (uint16_t)r;
            ix->def_rc_op[def] = (uint8_t)wso_loc_op(s, def, SKILL_OP_NAMES[row->op]);
            if (!ix->def_rc_op[def]) world_abort("wso: runecraft altar without its craft op");
        }
    }
    for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
        const SkillNode* node = &SKILL_NODES[i];
        const SkillRow* row = &SKILL_ROWS[node->row];
        if (row->kind == SKILL_ROW_OBSTACLE && !ix->row_on[node->row] && SKILL_OBSTACLE[row->aux].move == SKILL_MOVE_EDGE &&
            wso_agility_edge_count(s, node->placement))
            ix->row_on[node->row] = 1;
        if ((row->kind != SKILL_ROW_STALL && row->kind != SKILL_ROW_CHEST) || !ix->row_on[node->row]) continue;
        if (ix->thieve_n && ix->thieve_place[ix->thieve_n - 1] == node->placement) continue;
        ix->thieve_place[ix->thieve_n++] = node->placement;
    }
    for (int r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind != SKILL_ROW_OBSTACLE) continue;
        if (!ix->row_on[r]) {
            ix->disabled[SKILL_ROW_OBSTACLE]++;
            continue;
        }
        for (uint32_t i = SKILL_TARGET_OFF[row->target]; i < SKILL_TARGET_OFF[row->target + 1]; i++) {
            uint16_t def = osrs_world_def_of_cache_id(s, SKILL_TARGET_IDS[i]);
            if (def == OSRS_WORLD_NONE16 || ix->def_obstacle[def] != WORLD_NONE16) continue;
            ix->def_obstacle[def] = (uint16_t)r;
            ix->def_obstacle_op[def] = 1;
        }
    }
    for (uint32_t i = 0; i < sizeof(SKILL_ALTARS) / sizeof(SKILL_ALTARS[0]); i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_ALTARS[i].loc);
        if (def == OSRS_WORLD_NONE16) world_abort("wso: bone altar missing from world.bin");
        ix->def_altar[def] = (uint8_t)i;
    }
    for (uint32_t i = 0; i < sizeof(SKILL_PRAY_AT) / sizeof(SKILL_PRAY_AT[0]); i++) {
        uint16_t def = osrs_world_def_of_cache_id(s, SKILL_PRAY_AT[i].loc);
        if (def == OSRS_WORLD_NONE16) world_abort("wso: prayer altar missing from world.bin");
        ix->def_pray[def] = (uint8_t)i;
        ix->def_pray_op[def] = (uint8_t)(wso_loc_op(s, def, "Pray-at") | wso_loc_op(s, def, "Pray"));
        if (!ix->def_pray_op[def]) world_abort("wso: prayer altar without a Pray or Pray-at op");
    }
    for (uint32_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++) {
        uint16_t ruins = osrs_world_def_of_cache_id(s, SKILL_RUINS[i].ruins_loc), portal = osrs_world_def_of_cache_id(s, SKILL_RUINS[i].portal_loc);
        if (ruins == OSRS_WORLD_NONE16 || portal == OSRS_WORLD_NONE16) world_abort("wso: runecraft ruins or portal missing from world.bin");
        ix->def_ruins[ruins] = (uint8_t)i, ix->def_portal[portal] = (uint8_t)i;
        ix->def_portal_op[portal] = (uint8_t)wso_loc_op(s, portal, "Use");
        if (!ix->def_portal_op[portal]) world_abort("wso: runecraft exit portal without a Use op");
    }
    ix->farm = wfm_index_create(s);
    ix->hunt = wht_index_create(s, ix->row_on);
    wso_index_book(ix);
    ix->dispenser_def = osrs_world_def_of_cache_id(s, WSO_DISPENSER_LOC);
    uint16_t pipe = osrs_world_def_of_cache_id(s, WSO_WILDY_COURSE_PIPE);
    if (ix->dispenser_def == OSRS_WORLD_NONE16 || pipe == OSRS_WORLD_NONE16 || ix->def_obstacle[pipe] == WORLD_NONE16)
        world_abort("wso: the Wilderness Agility Course pipe or dispenser missing");
    ix->wildy_course = SKILL_OBSTACLE[SKILL_ROWS[ix->def_obstacle[pipe]].aux].course;
    uint32_t corners[WSO_OBELISKS] = {0}, sx[WSO_OBELISKS] = {0}, sy[WSO_OBELISKS] = {0};
    for (uint32_t zone = 0; zone < s->slot_count << 8; zone++)
        for (uint32_t i = s->zone_loc_begin[zone]; i < s->zone_loc_begin[zone + 1]; i++) {
            uint32_t k = s->loc_def_cache_id[s->locs[i].def] - WSO_OBELISK_LOC, t = world_zone_tile_packed(s, zone, s->locs[i].tile);
            uint32_t x = osrs_world_tile_x(t), y = osrs_world_tile_y(t);
            if (k >= WSO_OBELISKS || !(osrs_world_area(s, x, y, osrs_world_tile_plane(t)) & OSRS_WORLD_AREA_WILDERNESS)) continue;
            corners[k]++, sx[k] += x, sy[k] += y;
        }
    for (int k = 0; k < WSO_OBELISKS; k++) {
        if (corners[k] != 4) world_abort("wso: a Wilderness obelisk site without its four obelisks");
        ix->obelisk[k] = osrs_world_pack_tile(sx[k] / 4, sy[k] / 4, 0);
    }
    return ix;
}

static inline void wso_index_destroy(WsoIndex* ix) {
    free(ix->obj_bury), free(ix->def_rc), free(ix->def_rc_op), free(ix->def_ruins), free(ix->def_portal);
    free(ix->def_portal_op), free(ix->def_thieve), free(ix->def_spell), free(ix->def_thieve_op), free(ix->def_altar), free(ix->def_pray), free(ix->def_pray_op), free(ix->thieve_place), free(ix->row_on);
    free(ix->def_forage), free(ix->def_forage_n), free(ix->def_obstacle), free(ix->def_obstacle_op), free(ix->def_door);
    free(ix->cast_on), free(ix->obj_use), free(ix->recipes);
    wfm_index_destroy(ix->farm), wht_index_destroy(ix->hunt);
    free(ix);
}

static inline void wso_obelisk_go(World* w, int k);

/** Per tick after world_step: the hunter traps, then every obelisk pad due this tick. */
static inline void wso_world_tick(World* w) {
    wht_world_tick(w, w->skill->other->hunt);
    for (int k = 0; k < WSO_OBELISKS; k++)
        if (w->skill->other->obelisk_due[k] == w->tick) wso_obelisk_go(w, k);
    for (uint32_t i = 0; i < w->agent_count; i++) {
        WorldAgent* a = &w->agents[i];
        if (a->delay_state != WORLD_DELAY_ACTIVE || a->delayed_until != w->tick + 1u ||
            a->cold->resume_script != WORLD_SCRIPT_TRAVERSE_LAND || a->cold->resume_arg <= 0)
            continue;
        WsoAgent* oa = &w->skill->other->agents[i];
        if (a->delayed_until < oa->shortcut_xp_until) a->cold->resume_arg = 0;
        else oa->shortcut_xp_until = a->delayed_until + WSO_SHORTCUT_XP_COOLDOWN;
    }
}

/** A new account in agent's slot: clears per-agent skill state, fresh patches and growth offset, the old account's traps gone. */
static inline void wso_agent_login(World* w, uint32_t agent) {
    wsk_agent_login(w, agent);
    memset(&w->skill->other->agents[agent], 0, sizeof(WsoAgent));
    wfm_agent_login(w, w->skill->other->farm, agent);
    wht_agent_logout(w, w->skill->other->hunt, agent);
}

static inline void wso_world_attach(World* w, const WsoIndex* ix) {
    WorldSkillOther* o = (WorldSkillOther*)calloc(1, sizeof(WorldSkillOther));
    if (!o) world_abort("wso: world allocation failed");
    uint32_t an = w->agent_count ? w->agent_count : 1;
    o->ix = ix;
    o->restock_until = (uint32_t*)calloc(ix->thieve_n ? ix->thieve_n : 1, sizeof(uint32_t));
    o->agents = (WsoAgent*)calloc(an, sizeof(WsoAgent));
    if (!o->restock_until || !o->agents) world_abort("wso: world allocation failed");
    o->farm = wfm_world_create(ix->farm, w->agent_count);
    o->hunt = wht_world_create(ix->hunt, w->agent_count);
    w->skill->other = o;
    w->skill->other_tick = wso_world_tick;
    w->skill_login = wso_agent_login;
    for (uint32_t a = 0; a < w->agent_count; a++) wfm_agent_login(w, o->farm, a);
}

static inline void wso_world_detach(World* w) {
    wfm_world_destroy(w->skill->other->farm);
    wht_world_destroy(w->skill->other->hunt);
    free(w->skill->other->restock_until);
    free(w->skill->other->agents);
    free(w->skill->other);
    w->skill->other = NULL;
    w->skill->other_tick = NULL;
    w->skill_login = wsk_agent_login;
}

static inline uint64_t wso_hash(const World* w) {
    const WorldSkillOther* o = w->skill->other;
    uint64_t h = osrs_world_fnv(OSRS_WORLD_FNV_SEED, o->agents, w->agent_count * sizeof(WsoAgent));
    h = osrs_world_fnv(h, o->farm->patches, (size_t)w->agent_count * o->ix->farm->patch_n * sizeof(WfmPatch));
    h = osrs_world_fnv(h, o->farm->agents, w->agent_count * sizeof(WfmAgent));
    h = osrs_world_fnv(h, o->hunt->traps, o->hunt->n * sizeof(WhtTrap));
    return osrs_world_fnv(h, o->restock_until, o->ix->thieve_n * sizeof(uint32_t));
}

/* ---- thieving: pickpocket (OR ThievingScript.kt; stun durations wiki Thieving) ---- */

static inline void wso_coin_pouch_open(World* w, uint32_t agent, const WorldTarget* t) {
    const OsrsObjInventory* inv = &w->agents[agent].inv;
    const SkillPouch* p = wso_coin_pouch(t->type);
    uint32_t stack = inv->count[t->handle], count = t->op == 1 ? stack : 1;
    uint32_t held = w_inv_count(w, agent, WORLD_OBJ_COINS);
    uint64_t add = (uint64_t)count * p->gp_min;
    if (p->gp_max > p->gp_min)
        for (uint32_t i = 0; i < count; i++) add += w_random(w, agent, WSO_RNG_POUCH + i, p->gp_max - p->gp_min + 1);
    if (add > OSRS_OBJ_STACK_LIMIT - held || (count < stack && !held && !osrs_obj_inv_free_slots(inv))) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    if (w_inv_del(w, agent, p->obj, count) != count || !w_inv_add(w, agent, WORLD_OBJ_COINS, (uint32_t)add))
        world_abort("coin pouch exchange failed after capacity check");
    w->tally[agent].pouches_opened += count;
}

static inline int wso_pick_can_stack(const World* w, uint32_t agent, const SkillThieve* th) {
    for (uint16_t i = 0; i < th->loot_count; i++) {
        uint16_t obj = SKILL_LOOT[th->loot_first + i].obj;
        if (obj == OSRS_OBJ_NONE) continue;
        if (osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
            uint32_t held = w_inv_count(w, agent, obj);
            if (held > 0 && held < OSRS_OBJ_STACK_LIMIT) return 1;
        }
    }
    return 0;
}

/** Attempt: level, the shared clock and pickpocket stun, pouch cap, a free slot, then the roll next tick. */
static inline void wso_pick(World* w, uint32_t agent, const WorldTarget* t) {
    int r = wsk_npc_op(t->type, t->op)->row;
    const SkillRow* row = &SKILL_ROWS[r];
    WorldAgent* a = &w->agents[agent];
    if (a->p.current[OSRS_SKILL_THIEVING] < row->level) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
    if (w_action_clock(w, agent) == WORLD_ACTION_PENDING || w->tick < w->skill->other->agents[agent].pick_stun_until) {
        w_reop(w, agent, t, t->op);
        return;
    }
    const SkillThieve* th = &SKILL_THIEVE[row->aux];
    uint32_t held = th->pouch ? w_inv_count(w, agent, SKILL_POUCHES[th->pouch - 1].obj) : 0;
    if (held >= WSO_COIN_POUCH_CAP) {
        w->tally[agent].pouch_limit_hits++;
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    if (!held && !osrs_obj_inv_free_slots(&a->inv) && (th->pouch || !wso_pick_can_stack(w, agent, th))) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    a->route_n = a->route_i = 0;
    w_delay(w, agent, SKILL_PICKPOCKET_ROLL_DELAY, WSO_S_PICK_ROLL, t, r);
}

/** Wiki Rogue equipment: 15% per piece, 100% for the set. */
static inline int wso_rogue_double(const World* w, uint32_t agent) {
    const uint16_t* gear = w->agents[agent].worn.obj;
    int pieces = (gear[OSRS_WEARPOS_TORSO] == 5553) + (gear[OSRS_WEARPOS_HAT] == 5554) +
                 (gear[OSRS_WEARPOS_LEGS] == 5555) + (gear[OSRS_WEARPOS_HANDS] == 5556) + (gear[OSRS_WEARPOS_FEET] == 5557);
    return pieces == 5 || (pieces && w_random(w, agent, WSO_RNG_ROGUE, 100) < 15u * pieces);
}

/** Roll: loot, xp and human_pickpocket, or busy until a typeless hit of damage_min..damage_max lands
    SKILL_PICKPOCKET_HIT_DELAY + 1 ticks later (OR ThievingScript failPickpocket). */
static inline void wso_pick_roll(World* w, uint32_t agent, const WorldTarget* t, int32_t r) {
    if (!world_target_valid(w, agent, t)) return;
    const SkillRow* row = &SKILL_ROWS[r];
    const SkillThieve* th = &SKILL_THIEVE[row->aux];
    WorldAgent* a = &w->agents[agent];
    int thr = wsk_threshold(row->low, row->high, wsk_roll_level(&a->p, OSRS_SKILL_THIEVING, 0));
    uint16_t cape = a->worn.obj[OSRS_WEARPOS_BACK];
    if (cape >= 13122 && cape <= 13124) thr = thr * 11 / 10;
    if (a->worn.obj[OSRS_WEARPOS_HANDS] == 10075) thr = thr * 21 / 20;
    if (thr > 256) thr = 256;
    w->tally[agent].pick_rolls++;
    if ((int)w_random(w, agent, WSO_RNG_ROLL, 256) < thr) {
        w->tally[agent].pick_successes++;
        wso_loot_mult(w, agent, th->loot_first, th->loot_count, wso_rogue_double(w, agent) ? 2u : 1u);
        w_stat_advance(w, agent, OSRS_SKILL_THIEVING, row->xp_tenths);
        w_anim(w, agent, SKILL_SEQ_HUMAN_PICKPOCKET);
        return;
    }
    /* Wiki Dodgy necklace: ten prevented stuns per player, even across necklace swaps. */
    if (a->worn.obj[OSRS_WEARPOS_FRONT] == 21143 && !w_random(w, agent, WSO_RNG_DODGY, 4)) {
        if (++a->cold->dodgy_used == 10) {
            a->cold->dodgy_used = 0;
            a->worn.obj[OSRS_WEARPOS_FRONT] = OSRS_OBJ_NONE;
            a->worn.count[OSRS_WEARPOS_FRONT] = a->worn.vars[OSRS_WEARPOS_FRONT] = 0;
            a->worn.rev = osrs_rev_next(a->worn.rev);
        }
        return;
    }
    w_anim_in(w, agent, SKILL_SEQ_HUMAN_UNARMEDBLOCK, 1);
    w_spotanim(w, agent, 0, SKILL_SPOTANIM_STUNNED_THIEVING, SKILL_SPOTANIM_STUNNED_THIEVING_HEIGHT, SKILL_SPOTANIM_STUNNED_THIEVING_DELAY);
    /* Wiki Thieving rev 15424150, Pickpocketing: a failure adds eight ticks to the two-tick cycle.
       Block the next eight op ticks, not the roll tick. Food can extend the shared clock independently. */
    w_set_action_delay(w, agent, th->stun_ticks);
    a->frozen_until = w->tick + th->stun_ticks + 1u;
    a->c.q->freezer = 0;
    w->skill->other->agents[agent].pick_stun_until = a->frozen_until;
    a->route_n = a->route_i = 0;
    uint32_t dmg = th->damage_min + w_random(w, agent, WSO_RNG_STUN_DAMAGE, (uint32_t)th->damage_max - th->damage_min + 1);
    w_delay(w, agent, SKILL_PICKPOCKET_HIT_DELAY, WSO_S_STUN_HIT, &WORLD_NO_TARGET, (int32_t)dmg);
}

/* ---- thieving: stalls (OR ThievingScript.kt stealFromStall) and chests (LC trapped_chest.rs2) ---- */

/** Restock slot of the stall or chest placement t. */
static inline uint32_t* wso_restock(World* w, const WorldTarget* t) {
    const WsoIndex* ix = w->skill->other->ix;
    uint32_t src = world_loc_find(w, t->tile, t->type, t->shape_angle).src, lo = 0, hi = ix->thieve_n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (ix->thieve_place[mid] < src) lo = mid + 1;
        else hi = mid;
    }
    if (lo == ix->thieve_n || ix->thieve_place[lo] != src) world_abort("wso: thieving loc placement without a restock slot");
    return &w->skill->other->restock_until[lo];
}

/** Steal: frozen agents cannot, arrive delay, level, restocking, a free slot, then the loot SKILL_STALL_DELAY + 1 ticks later.
    Owners and guards do not watch (DEVIATIONS). */
static inline void wso_stall(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (w->tick < a->frozen_until || w_arrive_delay(w, agent, WSO_S_STALL, t, 0)) return;
    uint16_t r = w->skill->other->ix->def_thieve[t->type];
    if (a->p.current[OSRS_SKILL_THIEVING] < SKILL_ROWS[r].level) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
    if (*wso_restock(w, t) > w->tick) return;
    if (!osrs_obj_inv_free_slots(&a->inv)) { w_message(w, agent, WORLD_MSG_INVENTORY_FULL); return; }
    w_anim(w, agent, SKILL_SEQ_HUMAN_PICKUPTABLE);
    w_delay(w, agent, SKILL_STALL_DELAY, WSO_S_STALL_LOOT, t, r);
}

/** Search for traps (or Pick-lock with a lockpick): level, looted, then the loot SKILL_CHEST_DISARM_DELAY + 1 ticks later.
    A search plays human_lockedchest before the level check (LC trapped_chest.rs2). */
static inline void wso_chest(World* w, uint32_t agent, const WorldTarget* t) {
    uint16_t r = w->skill->other->ix->def_thieve[t->type];
    const SkillRow* row = &SKILL_ROWS[r];
    int lock = !strcmp(SKILL_OP_NAMES[row->op], "Pick-lock") || !strcmp(SKILL_OP_NAMES[row->op], "Picklock");
    int looted = *wso_restock(w, t) > w->tick;
    if (!lock && !looted) w_anim(w, agent, SKILL_SEQ_HUMAN_LOCKEDCHEST);
    if (w->agents[agent].p.current[OSRS_SKILL_THIEVING] < row->level || looted ||
        (lock && !w_inv_count(w, agent, SKILL_LOCKPICK_OBJ))) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    w_delay(w, agent, SKILL_CHEST_DISARM_DELAY, WSO_S_CHEST_LOOT, t, r);
}

/** Loot and xp, the placement restocks after respawn_ticks (chests: after the looted delay, then respawn_ticks; human_openchest). */
static inline void wso_thieve_loot(World* w, uint32_t agent, const WorldTarget* t, int32_t r, int chest) {
    const SkillRow* row = &SKILL_ROWS[r];
    const SkillThieve* th = &SKILL_THIEVE[row->aux];
    if (chest && (row->low | row->high)) {
        WorldAgent* a = &w->agents[agent];
        if ((int)w_random(w, agent, WSO_RNG_ROLL, 256) >= wsk_threshold(row->low, row->high, wsk_roll_level(&a->p, OSRS_SKILL_THIEVING, 0))) {
            uint32_t dmg = th->damage_max ? th->damage_min + w_random(w, agent, WSO_RNG_STUN_DAMAGE, (uint32_t)th->damage_max - th->damage_min + 1) : 1u;
            w_self_hit(w, agent, (int32_t)dmg);
            w_delay(w, agent, SKILL_CHEST_LOOTED_DELAY, WSO_S_WAIT, &WORLD_NO_TARGET, 0);
            return;
        }
    }
    wso_loot(w, agent, th->loot_first, th->loot_count);
    w_stat_advance(w, agent, OSRS_SKILL_THIEVING, row->xp_tenths);
    uint32_t respawn = chest && !th->respawn_ticks ? 8u : th->respawn_ticks;
    *wso_restock(w, t) = w->tick + respawn + (chest ? SKILL_CHEST_LOOTED_DELAY + 1 : 0);
    if (!chest) return;
    w_anim(w, agent, SKILL_SEQ_HUMAN_OPENCHEST);
    w_delay(w, agent, SKILL_CHEST_LOOTED_DELAY, WSO_S_WAIT, &WORLD_NO_TARGET, 0);
}

/* ---- prayer: bury / scatter (LC bury_bone.rs2, the bury rate of wiki Bones), bone offering (OR GildedAltarEvents.kt) ---- */

/** Bury plays human_pickupfloor, Scatter farming_ingredient_sprinkle (OR PrayerBuryEvents). */
static inline void wso_bury(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    if (w->tick < a->frozen_until) return;
    uint16_t r = w->skill->other->ix->obj_bury[t->type];
    if (a->p.base[OSRS_SKILL_PRAYER] < SKILL_ROWS[r].level) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
    a->route_n = a->route_i = 0;
    w_anim(w, agent, strcmp(SKILL_OP_NAMES[SKILL_ROWS[r].op], "Scatter") ? SKILL_SEQ_HUMAN_PICKUPFLOOR : SKILL_SEQ_FARMING_INGREDIENT_SPRINKLE);
    w_delay(w, agent, SKILL_BURY_DELAY, WSO_S_BURY_DONE, t, r);
}

static inline void wso_consume_slot(OsrsObjInventory* inv, uint8_t slot) {
    if (!--inv->count[slot]) inv->obj[slot] = OSRS_OBJ_NONE, inv->vars[slot] = 0;
    inv->rev = osrs_rev_next(inv->rev);
}

/** The bone must still be in the clicked slot t->handle, deleted from it. */
static inline void wso_bury_done(World* w, uint32_t agent, const WorldTarget* t, int32_t r) {
    WorldAgent* a = &w->agents[agent];
    uint8_t slot = (uint8_t)t->handle;
    const SkillRow* row = &SKILL_ROWS[r];
    if (a->inv.obj[slot] != SKILL_IO[row->io_first].obj) return;
    wso_consume_slot(&a->inv, slot);
    w_stat_advance(w, agent, OSRS_SKILL_PRAYER, row->xp_tenths);
}

/** Bone used on an altar: the offering (human_bone_sacrifice) repeats on the weak queue while the bone is held and the agent
    stands within 1. */
static inline void wso_altar(World* w, uint32_t agent, const WorldTarget* t) {
    uint16_t r = w->skill->other->ix->obj_bury[t->use_obj];
    if (w->agents[agent].p.base[OSRS_SKILL_PRAYER] < SKILL_ROWS[r].level) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
    WsoAgent* oa = &w->skill->other->agents[agent];
    oa->altar_tile = t->tile, oa->altar_def = t->type, oa->altar_shape_angle = t->shape_angle;
    w->agents[agent].route_n = w->agents[agent].route_i = 0;
    w_queue(w, agent, WORLD_QUEUE_WEAK, WSO_S_ALTAR_OFFER, SKILL_ALTAR_OFFER_FIRST, r);
}

static inline void wso_altar_offer(World* w, uint32_t agent, int32_t r) {
    const WsoAgent* oa = &w->skill->other->agents[agent];
    const WorldAgent* a = &w->agents[agent];
    const OsrsWorldLocDef* d = &w->s->loc_defs[oa->altar_def];
    int swap = oa->altar_shape_angle & 1;
    int x0 = (int)osrs_world_tile_x(oa->altar_tile), y0 = (int)osrs_world_tile_y(oa->altar_tile);
    int x1 = x0 + (swap ? d->size_y : d->size_x) - 1, y1 = y0 + (swap ? d->size_x : d->size_y) - 1;
    int dx = a->p.x < x0 ? x0 - a->p.x : a->p.x > x1 ? a->p.x - x1 : 0, dy = a->p.y < y0 ? y0 - a->p.y : a->p.y > y1 ? a->p.y - y1 : 0;
    const SkillRow* row = &SKILL_ROWS[r];
    if (a->p.base[OSRS_SKILL_PRAYER] < row->level) { w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW); return; }
    uint16_t bone = SKILL_IO[row->io_first].obj;
    if (!w_inv_count(w, agent, bone) || a->plane != osrs_world_tile_plane(oa->altar_tile) || dx > 1 || dy > 1) return;
    const SkillAltar* al = &SKILL_ALTARS[w->skill->other->ix->def_altar[oa->altar_def]];
    w_anim(w, agent, SKILL_SEQ_HUMAN_BONE_SACRIFICE);
    w_stat_advance(w, agent, OSRS_SKILL_PRAYER, row->xp_tenths * al->xp_percent / 100);
    if (w_random(w, agent, WSO_RNG_KEEP, 100) >= al->keep_chance_100) w_inv_del(w, agent, bone, 1);
    w_queue(w, agent, WORLD_QUEUE_WEAK, WSO_S_ALTAR_OFFER, SKILL_ALTAR_OFFER_REPEAT, r);
}

/** Pray or Pray-at at a SKILL_PRAY_AT altar (LostCity altar.rs2 pray_at_altar, wiki Altar): Prayer to its level plus the altar's boost
    and the drain clock reset (wiki Altar, 5 April 2023); refused at that amount already, or before the altar's quest. The kneel only
    below the level (wiki Altar (Edgeville Monastery)). */
static inline void wso_pray(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    const SkillPrayAt* al = &SKILL_PRAY_AT[w->skill->other->ix->def_pray[t->type]];
    int base = a->p.base[OSRS_SKILL_PRAYER], amount = base + al->boost;
    if (al->quest != OSRS_QUEST_NONE && osrs_quest_status(a->quest, al->quest) != OSRS_QUEST_DONE) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    if (a->p.current[OSRS_SKILL_PRAYER] >= amount) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (a->p.current[OSRS_SKILL_PRAYER] < base) w_anim(w, agent, SKILL_SEQ_HUMAN_PRAY);
    a->p.current[OSRS_SKILL_PRAYER] = (int16_t)amount;
    a->p.prayer_drain_counter = 0;
}

/** Tag on the Agility dispenser (wiki Agility dispenser, Wilderness Agility Course): run energy to full, a ticket for the lap done since
    the last tag. */
static inline void wso_dispenser_tag(World* w, uint32_t agent) {
    WsoAgent* oa = &w->skill->other->agents[agent];
    w->agents[agent].p.run_energy = OSRS_RUN_ENERGY_FULL;
    if (oa->lap_untagged) w_give(w, agent, WSO_AGILITY_TICKET_OBJ, 1);
    oa->lap_untagged = 0;
}

/** Redeem: every held ticket for Agility xp at the rate of that many turned in at once. */
static inline void wso_dispenser_redeem(World* w, uint32_t agent) {
    uint32_t n = w_inv_count(w, agent, WSO_AGILITY_TICKET_OBJ);
    if (!n) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    w_inv_del(w, agent, WSO_AGILITY_TICKET_OBJ, n);
    w_stat_advance(w, agent, OSRS_SKILL_AGILITY, n * (n > 100 ? 2300u : n > 50 ? 2200u : n > 10 ? 2100u : 2000u));
}

/* ---- magic (OR SpellTeleportScript.kt, AlchemyScript.kt) ---- */

/** A teleport landing: a uniform pick among the tiles within radius of dest that a walk from dest inside that square reaches, that see
    dest when sight is set (mapFindSquareLineOfWalk, line of sight standing in for line of walk; mapFindSquareNone without), dest itself
    when none. The walk (a deviation from OR's square search) keeps a landing out of pockets it cannot leave: the rune essence mine's rocks
    leave one-tile gaps inside its radius. */
static inline uint32_t wso_landing(const World* w, uint32_t agent, uint32_t dest, int radius, int sight, uint32_t purpose) {
    enum { SIDE = 2 * SKILL_ESSENCE_MINE_RADIUS + 1 };
    int cx = (int)osrs_world_tile_x(dest), cy = (int)osrs_world_tile_y(dest), plane = (int)osrs_world_tile_plane(dest), side = 2 * radius + 1;
    uint8_t seen[SIDE * SIDE] = {0};
    uint32_t cand[SIDE * SIDE], queue[SIDE * SIDE], n = 0, head = 0, tail = 0;
    assert(radius <= SKILL_ESSENCE_MINE_RADIUS);
    if (!(osrs_world_walk_flags(world_flags(w, (uint32_t)cx, (uint32_t)cy, (uint32_t)plane)) & COLLISION_BLOCKED))
        seen[radius * side + radius] = 1, queue[tail++] = (uint32_t)(radius * side + radius);
    while (head < tail) {
        int lx = (int)(queue[head] / (uint32_t)side), ly = (int)(queue[head] % (uint32_t)side);
        head++;
        uint8_t mask = world_step_mask(w, (uint32_t)(cx - radius + lx), (uint32_t)(cy - radius + ly), (uint32_t)plane);
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++) {
                int nx = lx + dx, ny = ly + dy;
                if ((!dx && !dy) || nx < 0 || ny < 0 || nx >= side || ny >= side || seen[nx * side + ny] || !(mask & world_step_bit(dx, dy))) continue;
                seen[nx * side + ny] = 1, queue[tail++] = (uint32_t)(nx * side + ny);
            }
    }
    for (int x = cx - radius; x <= cx + radius; x++)
        for (int y = cy - radius; y <= cy + radius; y++) {
            if (!seen[(x - cx + radius) * side + (y - cy + radius)]) continue;
            if (sight && !world_line_of_sight(w, (uint32_t)plane, x, y, cx, cy, 1, 1)) continue;
            cand[n++] = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane);
        }
    return n ? cand[w_random(w, agent, purpose, n)] : dest;
}

/** A teleport that works up to Wilderness level wild may leave area. */
static inline int wso_area_teleport(uint32_t area, uint32_t wild) { return (area & OSRS_WORLD_AREA_WILDY_LEVEL) <= wild; }

static inline int wso_can_teleport(const World* w, uint32_t agent, uint32_t wild) {
    const WorldAgent* a = &w->agents[agent];
    return !world_teleblocked(a, w->tick) && wso_area_teleport(osrs_world_area(w->s, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), wild);
}

static inline int wso_no_alch(uint16_t obj) {
    uint32_t lo = 0, hi = sizeof(SKILL_NO_ALCH_OBJS) / sizeof(SKILL_NO_ALCH_OBJS[0]);
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (SKILL_NO_ALCH_OBJS[mid] < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < sizeof(SKILL_NO_ALCH_OBJS) / sizeof(SKILL_NO_ALCH_OBJS[0]) && SKILL_NO_ALCH_OBJS[lo] == obj;
}

static inline int wso_queued(const WorldAgent* a, uint16_t script) {
    for (int i = 0; i < a->queue_n; i++)
        if (a->cold->queue[i].script == script) return 1;
    return 0;
}

static inline int wso_spell_held(const World* w, uint32_t agent, const SkillRow* row) {
    return w->agents[agent].p.current[OSRS_SKILL_MAGIC] >= row->level && world_runes_held(w, agent, row);
}

static inline int wso_recipe_level(const WorldAgent* a, const SkillSpell* sp) {
    return sp->xp2_skill == SKILL_NONE8 || a->p.current[sp->xp2_skill] >= sp->xp2_level;
}

/** The target stack must have an item left after world_runes_del pays for the cast. */
static inline int wso_alch_target_ok(const World* w, uint32_t agent, const SkillRow* row, int slot) {
    const OsrsObjInventory* inv = &w->agents[agent].inv;
    uint16_t obj = inv->obj[slot];
    if (obj == SKILL_COINS_OBJ || wso_no_alch(osrs_obj_uncert(obj))) return 0;
    for (int i = 0; i < row->in_count; i++) {
        const SkillIo* io = &SKILL_IO[row->io_first + i];
        if (io->obj == obj && inv->count[slot] <= io->qty_min && !world_staff_supplies(w, agent, obj)) return 0;
    }
    return 1;
}

/** Item spell row r on slot holding obj: alchemy or a recipe spell, its cast seq and xp at the cast,
    the shared skilling clock set to the row's ticks. */
static inline void wso_item_spell(World* w, uint32_t agent, int r, uint8_t slot, uint16_t obj) {
    const SkillRow* row = &SKILL_ROWS[r];
    const SkillSpell* sp = &SKILL_SPELL[row->aux];
    WorldAgent* a = &w->agents[agent];
    if (a->inv.obj[slot] != obj || obj == OSRS_OBJ_NONE || !wso_spell_held(w, agent, row)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    int alch = sp->type == SKILL_SPELL_HIGH_ALCH || sp->type == SKILL_SPELL_LOW_ALCH;
    int32_t coins = 0;
    if (alch) {
        if (!wso_alch_target_ok(w, agent, row, slot)) {
            w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
            return;
        }
        uint16_t base = osrs_obj_uncert(obj);
        coins = sp->type == SKILL_SPELL_HIGH_ALCH ? osrs_obj_high_alch(base) : osrs_obj_low_alch(base);
    } else if (SKILL_IO[row->io_first].obj != obj || !wso_recipe_level(a, sp)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    OsrsObjInventory before = a->inv;
    world_runes_del(w, agent, row);
    int added = 1;
    if (alch) {
        wso_consume_slot(&a->inv, slot);
        if (coins > 0) added = w_inv_add(w, agent, SKILL_COINS_OBJ, (uint32_t)coins);
    } else {
        for (int i = 0; i < row->out_count && added; i++) {
            const SkillIo* io = &SKILL_IO[row->io_first + row->in_count + i];
            added = w_inv_add(w, agent, io->obj, io->qty_min);
        }
    }
    if (!added) {
        a->inv = before;
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        return;
    }
    if (!alch && sp->xp2_skill != SKILL_NONE8)
        w_stat_advance(w, agent, (OsrsSkill)sp->xp2_skill, wsk_goldsmith(a, row) ? SKILL_GOLDSMITH_GOLD_BAR_XP : sp->xp2_tenths);
    if (sp->type == SKILL_SPELL_HIGH_ALCH) {
        w_anim(w, agent, SKILL_SEQ_HUMAN_CASTHIGHLVLALCHEMY);
        w_spotanim(w, agent, 0, SKILL_SPOTANIM_HIGHLVLALCHEMY_CASTING, SKILL_SPOTANIM_HIGHLVLALCHEMY_CASTING_HEIGHT, SKILL_SPOTANIM_HIGHLVLALCHEMY_CASTING_DELAY);
    } else if (sp->type == SKILL_SPELL_LOW_ALCH) {
        w_anim(w, agent, SKILL_SEQ_HUMAN_CASTLOWLVLALCHEMY);
        w_spotanim(w, agent, 0, SKILL_SPOTANIM_LOWLVLALCHEMY_CASTING, SKILL_SPOTANIM_LOWLVLALCHEMY_CASTING_HEIGHT, SKILL_SPOTANIM_LOWLVLALCHEMY_CASTING_DELAY);
    } else {
        wsk_play(w, agent, wsk_produce_anim(row, 0));
    }
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, row->xp_tenths);
    uint32_t delay = row->ticks;
    if (sp->type == SKILL_SPELL_ITEM && row->out_count == 1) {
        uint16_t out = SKILL_IO[row->io_first + row->in_count].obj;
        if (((out >= 9236 && out <= 9245) || (out >= 21932 && out <= 21950)) && delay < 3u) delay = 3u;
    }
    w_set_action_delay(w, agent, delay);
    w->tally[agent].casts++;
}

/** The matching recipe with the most inputs whose materials and secondary skill level are met, or -1.
    Superheat on iron ore prefers steel when two coal and 30 Smithing are available. */
static inline int wso_recipe_row(const World* w, uint32_t agent, uint16_t parent, uint16_t obj) {
    const WsoIndex* ix = w->skill->other->ix;
    const WorldAgent* a = &w->agents[agent];
    uint64_t key = wso_recipe_key(parent, obj);
    uint32_t i = wsk_lower_bound(ix->recipes, ix->recipe_n, key);
    for (; i < ix->recipe_n && ix->recipes[i] >> 24 == key >> 24; i++) {
        const SkillRow* rr = &SKILL_ROWS[(uint16_t)ix->recipes[i]];
        if (wso_recipe_level(a, &SKILL_SPELL[rr->aux]) && world_runes_held(w, agent, rr)) return (uint16_t)ix->recipes[i];
    }
    return -1;
}

/** A valid alchemy target or an item with a usable recipe for spell row r. */
static inline int wso_book_item_ok(const World* w, uint32_t agent, uint16_t r, int slot) {
    uint16_t obj = w->agents[agent].inv.obj[slot];
    if (obj == OSRS_OBJ_NONE) return 0;
    const SkillRow* row = &SKILL_ROWS[r];
    uint8_t type = SKILL_SPELL[row->aux].type;
    if (type == SKILL_SPELL_HIGH_ALCH || type == SKILL_SPELL_LOW_ALCH) return wso_alch_target_ok(w, agent, row, slot);
    if (row->out_count) return SKILL_IO[row->io_first].obj == obj;
    return wso_recipe_row(w, agent, r, obj) >= 0;
}

/** Class k of book (some row casts it) has its level and runes: the current Magic level reaches it, its runes are held or supplied by
    the staff. Depends on the inventory, the worn staff and the Magic level only. */
static inline int wso_book_held(const World* w, uint32_t agent, SkillBook book, int k) {
    return wso_spell_held(w, agent, &SKILL_ROWS[SKILL_BOOKS[book][k]]);
}

/** OR castHomeTeleport refusals, in its order: moving (a route to walk) or in combat (attacked within SKILL_COMBAT_ACTIVE_TICKS) is
    WORLD_MSG_CANT_NOW ("You can't use that teleport at the moment."), the cooldown WORLD_MSG_COOLDOWN ("You need to wait another N minutes
    to cast this spell."; one cooldown for every home teleport, wiki Edgeville Home Teleport), WORLD_MSG_NONE when it may be cast. */
static inline WorldMessage wso_home_refusal_at(const WorldAgent* a, uint32_t tick) {
    uint32_t attacked = a->c.pvn_last > a->c.pvp_last ? a->c.pvn_last : a->c.pvp_last;
    if (a->route_i < a->route_n || (attacked && attacked + SKILL_COMBAT_ACTIVE_TICKS >= tick) || wso_queued(a, WSO_S_HOME_STAGE)) return WORLD_MSG_CANT_NOW;
    return a->home_landed != WORLD_NONE32 && tick < a->home_landed + SKILL_HOME_TELEPORT_COOLDOWN ? WORLD_MSG_COOLDOWN : WORLD_MSG_NONE;
}

static inline WorldMessage wso_home_refusal(const World* w, uint32_t agent) {
    return wso_home_refusal_at(&w->agents[agent], w->tick);
}

/** A click submitted now reaches the engine next tick. Only advance the clock checks. */
static inline int wso_teleport_click(const World* w, uint32_t agent, uint32_t area, uint32_t wild) {
    const WorldAgent* a = &w->agents[agent];
    uint32_t tick = w->tick + 1;
    return wso_area_teleport(area, wild) && !world_teleblocked(a, tick) && w_action_clock_at(a, tick) != WORLD_ACTION_PENDING;
}

/** Class k of book with its level and runes may be clicked now: a teleport is not refused here (Wilderness above 20, skilling clock
    running, and for a home teleport wso_home_refusal). area: osrs_world_area of the agent's tile. */
static inline int wso_book_now(const World* w, uint32_t agent, SkillBook book, int k, uint32_t area) {
    if (w->skill->other->ix->book[book][k] != WSO_BOOK_CAST) return 1;
    return wso_teleport_click(w, agent, area, OSRS_WILDY_TELEPORT_MAX_LEVEL) &&
           (SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[book][k]].aux].type != SKILL_SPELL_HOME ||
            wso_home_refusal_at(&w->agents[agent], w->tick + 1) == WORLD_MSG_NONE);
}

/** Class k of the agent's current book may be cast now. */
static inline int wso_book_castable(const World* w, uint32_t agent, int k) {
    const WorldAgent* a = &w->agents[agent];
    SkillBook book = world_book(&w->agents[agent]);
    return w->skill->other->ix->book[book][k] != WSO_BOOK_NONE && wso_book_held(w, agent, book, k) &&
           wso_book_now(w, agent, book, k, osrs_world_area(w->s, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane));
}

static inline void wso_teleport_start(World* w, uint32_t agent, int ancient, uint16_t script, int32_t arg) {
    w_set_action_delay(w, agent, SKILL_TELEPORT_ACTION_DELAY);
    w->agents[agent].route_n = w->agents[agent].route_i = 0;
    if (ancient) {
        w_anim(w, agent, SKILL_SEQ_ZAROS_VERTICAL_CASTING);
        w_spotanim(w, agent, 0, SKILL_SPOTANIM_ZAROS_TELEPORT, SKILL_SPOTANIM_ZAROS_TELEPORT_HEIGHT, SKILL_SPOTANIM_ZAROS_TELEPORT_DELAY);
    } else {
        w_anim(w, agent, SKILL_SEQ_HUMAN_CASTTELEPORT);
        w_spotanim(w, agent, 0, SKILL_SPOTANIM_TELEPORT_CASTING, SKILL_SPOTANIM_TELEPORT_CASTING_HEIGHT, SKILL_SPOTANIM_TELEPORT_CASTING_DELAY);
    }
    w_queue(w, agent, WORLD_QUEUE_NORMAL, script, SKILL_TELEPORT_QUEUE, arg);
}

/** Cast spell row t->type (item spells on inventory slot t->tile & 0xFF holding obj t->tile >> 8). Teleports refuse while
    the skilling clock runs; item spells then queue for the tick it ends (one pending cast, the latest wins). */
static inline void wso_spell(World* w, uint32_t agent, const WorldTarget* t) {
    int r = t->type;
    if (SKILL_SPELL[SKILL_ROWS[r].aux].type == SKILL_SPELL_ITEM && !SKILL_ROWS[r].out_count) {
        r = wso_recipe_row(w, agent, (uint16_t)r, (uint16_t)(t->tile >> 8));
        if (r < 0) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
    }
    const SkillRow* row = &SKILL_ROWS[r];
    WorldAgent* a = &w->agents[agent];
    int pending = w_action_clock(w, agent) == WORLD_ACTION_PENDING;
    if (SKILL_SPELL[row->aux].type == SKILL_SPELL_HOME) {
        if (pending || !wso_can_teleport(w, agent, OSRS_WILDY_TELEPORT_MAX_LEVEL)) return;
        WorldMessage refused = wso_home_refusal(w, agent);
        if (refused != WORLD_MSG_NONE) { w_message(w, agent, refused); return; }
        w->tally[agent].home_starts++;
        w->skill->other->agents[agent].home_cast = w->tick, w->skill->other->agents[agent].home_row = (uint16_t)r;
        a->route_n = a->route_i = 0;
        w_anim(w, agent, WORLD_ANIM_RESET);
        w_spotanim(w, agent, 0, WORLD_NONE16, 0, 0);
        w_queue_at(w, agent, WORLD_QUEUE_WEAK, WSO_S_HOME_STAGE, w->tick + SKILL_HOME_STAGES[0].tick, 0);
        return;
    }
    if (SKILL_SPELL[row->aux].type != SKILL_SPELL_TELEPORT) {
        if (!pending) { wso_item_spell(w, agent, r, (uint8_t)(t->tile & 0xFF), (uint16_t)(t->tile >> 8)); return; }
        WsoAgent* oa = &w->skill->other->agents[agent];
        oa->spell_row = (uint16_t)r, oa->spell_slot = (uint8_t)(t->tile & 0xFF), oa->spell_obj = (uint16_t)(t->tile >> 8);
        if (!wso_queued(a, WSO_S_SPELL_QUEUED)) w_queue(w, agent, WORLD_QUEUE_NORMAL, WSO_S_SPELL_QUEUED, a->action_delay - w->tick, 0);
        return;
    }
    if (pending) return;
    if (!wso_spell_held(w, agent, row) || !wso_can_teleport(w, agent, OSRS_WILDY_TELEPORT_MAX_LEVEL)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    world_runes_del(w, agent, row);
    w->tally[agent].casts++;
    wso_teleport_start(w, agent, SKILL_SPELL[row->aux].book == SKILL_BOOK_ANCIENT, WSO_S_TELEPORT, r);
}

/** Spell-on-NPC or spell-on-player trigger (op or ap, range 10): an enabled combat spell row t->use_obj on an NPC with an attack op or on a
    player (world_cast decides whether the player may be attacked). */
static inline int wso_cast_ok(const World* w, const WorldTarget* t) {
    if (t->use_obj >= SKILL_ROW_COUNT || !w->skill->other->ix->cast_on[t->use_obj]) return 0;
    const SkillRow* row = &SKILL_ROWS[t->use_obj];
    if (row->kind != SKILL_ROW_SPELL || SKILL_SPELL[row->aux].type != SKILL_SPELL_COMBAT) return 0;
    if (t->kind == WORLD_TARGET_PLAYER) return SKILL_SPELL[row->aux].tier != SKILL_CRUMBLE_UNDEAD_TIER;
    if (SKILL_SPELL[row->aux].tier == SKILL_TELE_BLOCK_TIER) return 0;
    const WorldNpcCombat* c = &w->combat.npc[t->handle];
    return c->def != WORLD_NONE16 && OSRS_NPC_DEFS[c->def].attack_op;
}

/** A loc spell row t->use_obj (Charge Orb) on loc t: the row's own loc, the Magic level and its inputs (runes, the unpowered orb),
    then the charged orb, the xp, the cast and row->ticks of action delay (lostcity charge_orb.rs2); cast again SKILL_LOC_SPELL_REPEAT
    ticks later on a weak queue, which any click clears (wiki Charge Air Orb: it autocasts every 3.6 seconds). While the action clock
    runs the cast waits for it. */
static inline void wso_loc_spell(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    const SkillRow* row = &SKILL_ROWS[t->use_obj];
    w->skill->other->agents[agent].loc_spell = *t;
    if (w_action_clock(w, agent) == WORLD_ACTION_PENDING) {
        if (!wso_queued(a, WSO_S_LOC_SPELL_AGAIN)) w_queue(w, agent, WORLD_QUEUE_NORMAL, WSO_S_LOC_SPELL_AGAIN, a->action_delay - w->tick, 0);
        return;
    }
    if (w->skill->other->ix->def_spell[t->type] != t->use_obj || !wso_spell_held(w, agent, row)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    static const uint16_t spot[4] = {SKILL_SPOTANIM_CHARGEWINDORB_CASTING, SKILL_SPOTANIM_CHARGEWATERORB_CASTING, SKILL_SPOTANIM_CHARGEEARTHORB_CASTING,
                                     SKILL_SPOTANIM_CHARGEFIREORB_CASTING};
    world_runes_del(w, agent, row);
    if (!w_inv_add(w, agent, SKILL_IO[row->io_first + row->in_count].obj, 1)) world_abort("wso: no room for the charged orb after its unpowered orb went");
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, row->xp_tenths);
    w->tally[agent].casts++;
    w_anim(w, agent, SKILL_SEQ_HUMAN_CASTCHARGEORB);
    w_spotanim(w, agent, 0, spot[SKILL_SPELL[row->aux].element], SKILL_SPOTANIM_CHARGEWINDORB_CASTING_HEIGHT, SKILL_SPOTANIM_CHARGEWINDORB_CASTING_DELAY);
    w_set_action_delay(w, agent, row->ticks);
    w_queue_at(w, agent, WORLD_QUEUE_WEAK, WSO_S_LOC_SPELL_AGAIN, w->tick + SKILL_LOC_SPELL_REPEAT, 0);
}

static inline void wso_obj_spell_land(World* w, uint32_t agent, const WorldTarget* t, int32_t gen) {
    if (t->handle < w->obj_cap) {
        const WorldObj* o = &w->objs[t->handle];
        if (o->obj != OSRS_OBJ_NONE && o->gen == (uint32_t)gen && !world_combat_take_locked(w, agent, o->obj) &&
            world_obj_take(w, agent, (uint16_t)t->handle, 0)) {
            w_stat_advance(w, agent, OSRS_SKILL_MAGIC, SKILL_ROWS[t->use_obj].xp_tenths);
        }
    }
    w_delay(w, agent, 0, WSO_S_WAIT, &WORLD_NO_TARGET, 0);
}

static inline void wso_obj_spell(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    const SkillRow* row = &SKILL_ROWS[t->use_obj];
    if (w_action_clock(w, agent) == WORLD_ACTION_PENDING) return;
    if (!wso_spell_held(w, agent, row)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        a->ix.kind = WORLD_TARGET_NONE;
        return;
    }
    const WorldObj* o = &w->objs[t->handle];
    if (o->obj == OSRS_OBJ_NONE || world_combat_take_locked(w, agent, o->obj)) {
        a->ix.kind = WORLD_TARGET_NONE;
        return;
    }
    int fits = osrs_obj_inv_free_slots(&a->inv) > 0;
    if (!fits && osrs_obj_has(o->obj, OSRS_OBJ_STACKABLE))
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (a->inv.obj[s] == o->obj && o->count <= OSRS_OBJ_STACK_LIMIT - a->inv.count[s]) { fits = 1; break; }
    if (!fits) {
        w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
        a->ix.kind = WORLD_TARGET_NONE;
        return;
    }
    world_runes_del(w, agent, row);
    w->tally[agent].casts++;
    w_anim(w, agent, SKILL_SEQ_HUMAN_CASTTELEPORT);
    a->route_n = a->route_i = 0;
    a->ix.kind = WORLD_TARGET_NONE;
    w_delay(w, agent, 2, WSO_S_OBJ_SPELL_LAND, t, (int32_t)o->gen);
}

static inline void wso_spell_queued(World* w, uint32_t agent) {
    const WsoAgent* oa = &w->skill->other->agents[agent];
    WorldTarget c = {.tile = oa->spell_slot | (uint32_t)oa->spell_obj << 8, .type = oa->spell_row, .kind = WORLD_TARGET_SPELL, .op = 1};
    wso_spell(w, agent, &c);
}

static inline void wso_jump(World* w, uint32_t agent, uint32_t tile) {
    world_agent_place(w, agent, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile));
    w->tally[agent].teleports++;
    w->agents[agent].ix.kind = WORLD_TARGET_NONE;
}

/** Landing: still allowed to teleport, then the jump, human_castteleport_reverse (an Ancient teleport resets the seq) and the xp
    (OR SpellTeleportScript TeleportStyle Standard, Ancient). */
static inline void wso_teleport(World* w, uint32_t agent, int32_t r) {
    if (!wso_can_teleport(w, agent, OSRS_WILDY_TELEPORT_MAX_LEVEL)) return;
    const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
    wso_jump(w, agent, wso_landing(w, agent, SKILL_DEST[sp->dest_first], SKILL_TELEPORT_RADIUS, 1, WSO_RNG_LANDING));
    w_anim(w, agent, sp->book == SKILL_BOOK_ANCIENT ? WORLD_ANIM_RESET : SKILL_SEQ_HUMAN_CASTTELEPORT_REVERSE);
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, SKILL_ROWS[r].xp_tenths);
}

/** Home Teleport stage k (OR SpellTeleportScript.kt processHomeTeleport, a weak queue: any click, and any hit queued on the agent, clears
    it): its seq and spotanim, then the next stage, or after the last one busy until SKILL_HOME_TELEPORT_LAND. */
static inline void wso_home_stage(World* w, uint32_t agent, int32_t k) {
    uint32_t cast = w->skill->other->agents[agent].home_cast;
    const SkillHomeStage* st = &SKILL_HOME_STAGES[k];
    if (st->spot != SKILL_NONE16) w_spotanim(w, agent, 0, st->spot, st->height, 0);
    w_anim(w, agent, st->seq);
    if ((size_t)k + 1 < sizeof(SKILL_HOME_STAGES) / sizeof(SKILL_HOME_STAGES[0])) {
        w_queue_at(w, agent, WORLD_QUEUE_WEAK, WSO_S_HOME_STAGE, cast + SKILL_HOME_STAGES[k + 1].tick, k + 1);
        return;
    }
    w_delay(w, agent, SKILL_HOME_TELEPORT_LAND - st->tick - 1u, WSO_S_HOME_LAND, &WORLD_NO_TARGET, 0);
}

/** Home Teleport landing: still allowed to teleport (else nothing, no cooldown), the cooldown starts, the jump, seq and spotanim reset. */
static inline void wso_home_land(World* w, uint32_t agent) {
    if (wso_can_teleport(w, agent, OSRS_WILDY_TELEPORT_MAX_LEVEL)) {
        w->agents[agent].home_landed = w->tick;
        w->tally[agent].home_landings++;
        wso_jump(w, agent, wso_landing(w, agent, SKILL_DEST[SKILL_SPELL[SKILL_ROWS[w->skill->other->agents[agent].home_row].aux].dest_first],
                                       SKILL_HOME_TELEPORT_RADIUS, 1, WSO_RNG_LANDING));
    }
    w_anim(w, agent, WORLD_ANIM_RESET);
    w_spotanim(w, agent, 0, WORLD_NONE16, 0, 0);
}

/* ---- teleport jewellery (jewellery.tsv; OR SpellTeleportScript.kt for the cast and landing) ---- */

/** The WORLD_JEWEL_OBJS entry of obj, NULL when obj is no teleport jewellery. */
static inline const WorldJewelObj* wso_jewel(uint16_t obj) {
    int lo = 0, hi = WORLD_JEWEL_OBJ_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (WORLD_JEWEL_OBJS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < WORLD_JEWEL_OBJ_COUNT && WORLD_JEWEL_OBJS[lo].obj == obj ? &WORLD_JEWEL_OBJS[lo] : NULL;
}

static inline int wso_jewel_quest_open(const WorldAgent* a, uint16_t quest) {
    return quest == WORLD_JEWEL_OPEN || (quest != WORLD_JEWEL_LOCKED && osrs_quest_status(a->quest, quest) == OSRS_QUEST_DONE);
}

/** Spend one charge in the clicked inventory slot or wearpos, then queue the landing. */
static inline void wso_jewel_cast(World* w, uint32_t agent, const WorldTarget* s, const WorldJewelObj* j, int k) {
    WorldAgent* a = &w->agents[agent];
    const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[j->family];
    assert(j->charges && k < f->dest_n);
    if (s->kind == WORLD_TARGET_WORN) {
        a->worn.obj[s->handle] = j->next;
        if (j->next == OSRS_OBJ_NONE) a->worn.count[s->handle] = 0;
        a->worn.rev = osrs_rev_next(a->worn.rev);
    } else {
        a->inv.obj[s->handle] = j->next;
        if (j->next == OSRS_OBJ_NONE) a->inv.count[s->handle] = 0;
        a->inv.rev = osrs_rev_next(a->inv.rev);
    }
    wso_teleport_start(w, agent, 0, WSO_S_JEWEL_LAND, (int32_t)((uint32_t)(f->dest_first + k) | (uint32_t)f->wild << 16));
}

/** A manual teleport checks the clock, quest and Wilderness limit both before and after a warning (wiki Burning amulet). */
static inline void wso_jewel_teleport(World* w, uint32_t agent, const WorldTarget* s, const WorldJewelObj* j, int k, int confirmed) {
    const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[j->family];
    if (w_action_clock(w, agent) == WORLD_ACTION_PENDING) return;
    if (!wso_jewel_quest_open(&w->agents[agent], WORLD_JEWEL_DESTS[f->dest_first + k].quest)) {
        w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
        return;
    }
    if (!wso_can_teleport(w, agent, f->wild)) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    if (f->use == WORLD_JEWEL_WARN && !confirmed) {
        WorldTarget m = *s;
        m.op = (uint8_t)(k + 1);
        w_pause(w, agent, WORLD_MODAL_DIALOG, WSO_S_JEWEL_CONFIRM, &m, 0);
        return;
    }
    wso_jewel_cast(w, agent, s, j, k);
}

/** Rub and worn menus skip the picker for a single destination. Ring of life fires on a hit, outside the manual action clock. */
static inline void wso_jewel_op(World* w, uint32_t agent, const WorldTarget* t) {
    const WorldJewelObj* j = wso_jewel(t->type);
    const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[j->family];
    if (!j->charges) w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
    else if (f->use == WORLD_JEWEL_HIT) {
        if (wso_can_teleport(w, agent, f->wild)) wso_jewel_cast(w, agent, t, j, 0);
    } else if (t->kind == WORLD_TARGET_WORN && !f->worn_menu) wso_jewel_teleport(w, agent, t, j, t->op - 1, 0);
    else if (f->dest_n == 1) wso_jewel_teleport(w, agent, t, j, 0, 0);
    else w_pause(w, agent, WORLD_MODAL_DIALOG, WSO_S_JEWEL_PICK, t, 0);
}

/** A picker or warning is bound to the original slot, not to another copy of the same jewel. */
static inline void wso_jewel_answer(World* w, uint32_t agent, const WorldTarget* t, int confirm) {
    WorldAgent* a = &w->agents[agent];
    const WorldTarget m = a->cold->modal_target;
    w_close_modal(w, agent);
    if (confirm && t->op != 1) return;
    if ((m.kind == WORLD_TARGET_WORN ? a->worn.obj[m.handle] : a->inv.obj[m.handle]) != m.type) return;
    const WorldJewelObj* j = wso_jewel(m.type);
    int k = (confirm ? m.op : t->op) - 1;
    if (k < 0 || k >= WORLD_JEWEL_FAMILIES[j->family].dest_n) return;
    wso_jewel_teleport(w, agent, &m, j, k, confirm);
}

/** Worn ops of the charged jewel obj that may be clicked now (wiki Amulet of glory: operated from the equipment tab): the jewel's own ops,
    its menu op or bit k for destination k, none past its Wilderness limit or while the skilling clock runs, else the menu op or the
    destinations whose quest is done; ops other owners run on it pass. area: osrs_world_area of the agent's tile. */
static inline uint8_t wso_jewel_worn_now(const World* w, uint32_t agent, uint16_t obj, uint32_t area) {
    const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[wso_jewel(obj)->family];
    uint8_t own = (uint8_t)(f->worn_menu ? 1u << (f->worn_menu - 1) : (1u << f->dest_n) - 1), m = (uint8_t)~own;
    if (!wso_teleport_click(w, agent, area, f->wild)) return m;
    if (f->worn_menu) return 0xFF;
    for (int k = 0; k < f->dest_n; k++) m |= (uint8_t)(wso_jewel_quest_open(&w->agents[agent], WORLD_JEWEL_DESTS[f->dest_first + k].quest) << k);
    return m;
}

static inline void wso_ecto_refill(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        if (a->inv.obj[s] == WSO_ECTOPHIAL_EMPTY) {
            a->inv.obj[s] = WSO_ECTOPHIAL_FULL;
            a->inv.rev = osrs_rev_next(a->inv.rev);
            return;
        }
    }
}

/** Landing on destination arg & 0xFFFF: still within the jewel's Wilderness limit arg >> 16, the jump, human_castteleport_reverse. */
static inline void wso_jewel_land(World* w, uint32_t agent, int32_t arg) {
    if (!wso_can_teleport(w, agent, (uint32_t)arg >> 16)) return;
    const WorldJewelDest* d = &WORLD_JEWEL_DESTS[arg & 0xFFFF];
    wso_jump(w, agent, wso_landing(w, agent, osrs_world_pack_tile(d->x, d->y, d->plane), d->radius, 1, WSO_RNG_LANDING));
    w_anim(w, agent, SKILL_SEQ_HUMAN_CASTTELEPORT_REVERSE);
    if (d->x == 3659 && d->y == 3522 && d->plane == 0) wso_ecto_refill(w, agent);
}

/** Jewellery used on the Fountain of Rune or the Fountain of Heroes (wiki Fountain of Rune: Recharging dragonstone jewellery, wiki
    Amulet of glory: Recharging): every carried and worn obj of a family the fountain charges, whose quest is done and that holds
    fewer charges, becomes the family's obj of the fountain's charges, at the Fountain of Rune the eternal obj 1 time in 25,000;
    nothing charged: "Nothing interesting happens". */
static inline void wso_jewel_fountain(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    int rune = w->s->loc_def_cache_id[t->type] == WORLD_JEWEL_FOUNTAIN_OF_RUNE, n = 0;
    for (int k = 0; k < OSRS_INVENTORY_SIZE + OSRS_WORN_SLOTS; k++) {
        uint16_t* obj = k < OSRS_INVENTORY_SIZE ? &a->inv.obj[k] : &a->worn.obj[k - OSRS_INVENTORY_SIZE];
        const WorldJewelObj* j = *obj == OSRS_OBJ_NONE ? NULL : wso_jewel(*obj);
        if (!j) continue;
        const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[j->family];
        if (j->charges >= (rune ? f->rune : f->heroes) || !wso_jewel_quest_open(a, rune ? f->rune_quest : f->heroes_quest)) continue;
        *obj = !rune ? f->heroes_obj : f->eternal != OSRS_OBJ_NONE && !w_random(w, agent, WSO_RNG_ETERNAL + (uint32_t)k, 25000) ? f->eternal : f->rune_obj;
        if (k < OSRS_INVENTORY_SIZE) a->inv.rev = osrs_rev_next(a->inv.rev);
        else a->worn.rev = osrs_rev_next(a->worn.rev);
        n++;
    }
    if (!n) w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
}

/* ---- Wilderness obelisks (wiki Wilderness Obelisk; Void WildernessObelisk.kt) ---- */

/** Activate on an obelisk of site t (wiki Wilderness Obelisk): its pad goes WSO_OBELISK_TICKS later; a pad already counting down keeps
    its tick (Set Destination and Teleport to Destination need the hard Wilderness Diary, which the world does not model). */
static inline void wso_obelisk(World* w, const WorldTarget* t) {
    uint32_t* due = &w->skill->other->obelisk_due[w->s->loc_def_cache_id[t->type] - WSO_OBELISK_LOC];
    if (!*due) *due = w->tick + WSO_OBELISK_TICKS;
}

/** Obelisk site k's pad goes: one destination site drawn among all six (Void WildernessObelisk.kt, the same site included; wiki: "players
    may even be teleported to the same location"), every placed living agent on the 3x3 pad that no Tele Block holds lands on a random
    open tile of the destination's pad (wiki: "This will teleport everyone in the 3x3 grid regardless if they activated it or not"). */
static inline void wso_obelisk_go(World* w, int k) {
    const WsoIndex* ix = w->skill->other->ix;
    w->skill->other->obelisk_due[k] = 0;
    uint32_t c = ix->obelisk[k], dest = ix->obelisk[world_rng_below(world_rng(w->seed, w->tick, (uint32_t)k, WSO_RNG_OBELISK), WSO_OBELISKS)];
    int cx = (int)osrs_world_tile_x(c), cy = (int)osrs_world_tile_y(c);
    for (uint32_t a = 0; a < w->agent_count; a++) {
        const WorldAgent* g = &w->agents[a];
        if (!g->placed || g->c.life != WORLD_LIFE_ALIVE || g->plane || abs(g->p.x - cx) > 1 || abs(g->p.y - cy) > 1 || world_teleblocked(g, w->tick))
            continue;
        wso_jump(w, a, wso_landing(w, a, dest, 1, 0, WSO_RNG_OBELISK_LANDING));
    }
}

/* ---- sheep (OR Sheep.kt) and the rune essence mine (OR RuneEssenceTeleport.kt) ---- */

static inline int wso_shear_row(uint32_t npc) {
    for (size_t i = 0; i < sizeof(SKILL_SHEAR) / sizeof(SKILL_SHEAR[0]); i++)
        if (SKILL_SHEAR[i].npc == npc) return (int)i;
    return -1;
}

/** Shear op or shears used on a sheep: shears held (else "You need a set of shears to do this."), the anim, the wool SKILL_SHEAR_DELAY + 1 ticks later. */
static inline void wso_shear(World* w, uint32_t agent, const WorldTarget* t) {
    if (!w_inv_count(w, agent, SKILL_SHEARS_OBJ)) { w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return; }
    int r = wso_shear_row(t->type);
    w_anim(w, agent, SKILL_SHEAR[r].anim);
    w_delay(w, agent, SKILL_SHEAR_DELAY, WSO_S_SHEAR_DONE, t, r);
}

/** The sheep turns sheared for its regrow ticks and the agent gets the wool (dropped when full), unless someone sheared it first. */
static inline void wso_shear_done(World* w, uint32_t agent, const WorldTarget* t, int32_t r) {
    if (world_npc_type(w, t->handle) != t->type) return;
    world_npc_change_type(w, t->handle, (uint16_t)SKILL_SHEAR[r].sheared, SKILL_SHEAR[r].regrow_ticks);
    w_give(w, agent, SKILL_WOOL_OBJ, 1);
}

static inline int wso_teleporter(uint32_t npc) {
    for (size_t i = 0; i < sizeof(SKILL_ESS_TELEPORTERS) / sizeof(SKILL_ESS_TELEPORTERS[0]); i++)
        if (SKILL_ESS_TELEPORTERS[i].npc == npc) return (int)i;
    return -1;
}

static inline int wso_ess_portal(uint32_t loc) {
    for (size_t i = 0; i < sizeof(SKILL_ESS_PORTALS) / sizeof(SKILL_ESS_PORTALS[0]); i++)
        if (SKILL_ESS_PORTALS[i] == loc) return 1;
    return 0;
}

/** The tile a static exit portal's op jumps to: a runecraft altar's portal its ruins' exit, a rune essence mine portal the exit of
    teleporter (WorldAgent ess_teleporter: 1 + its SKILL_ESS_TELEPORTERS row, 0 none, Archmage Sedridor's), OSRS_WORLD_NO_TILE for any
    other loc op. The engine, the reach graph and the bot fields plan and take these exits through it. */
static inline uint32_t wso_portal_exit(const OsrsWorldStatic* s, const WsoIndex* ix, uint16_t def, uint8_t op, uint8_t teleporter) {
    if (ix->def_portal[def] != 0xFF && op == ix->def_portal_op[def]) return SKILL_RUINS[ix->def_portal[def]].exit;
    if (op == 1 && wso_ess_portal(s->loc_def_cache_id[def])) return SKILL_ESS_TELEPORTERS[teleporter ? teleporter - 1 : SKILL_ESS_UNRECORDED_TELEPORTER].exit;
    return OSRS_WORLD_NO_TILE;
}

/** A teleporter's Teleport op: Rune Mysteries done (else nothing), its curse_casting spotanim, the agent's impact and the jump later. */
static inline void wso_ess_tele(World* w, uint32_t agent, const WorldTarget* t) {
    if (!world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_ESSENCE_MINE)) { w_message(w, agent, WORLD_MSG_QUEST_REQUIRED); return; }
    w_npc_spotanim(w, t->handle, 0, SKILL_ESSENCE_SPOT_CURSE_CASTING, SKILL_ESSENCE_SPOT_CURSE_CASTING_HEIGHT, SKILL_ESSENCE_SPOT_CURSE_CASTING_DELAY);
    w_delay(w, agent, SKILL_ESSENCE_TELEPORT_IMPACT, WSO_S_ESS_IMPACT, t, wso_teleporter(t->type));
}

/** The agent's curse_impact, then the jump next tick: arg the teleporter row going in, -1 going out through a portal. */
static inline void wso_ess_impact(World* w, uint32_t agent, const WorldTarget* t, int32_t arg) {
    w_spotanim(w, agent, 0, SKILL_ESSENCE_SPOT_CURSE_IMPACT, SKILL_ESSENCE_SPOT_CURSE_IMPACT_HEIGHT, SKILL_ESSENCE_SPOT_CURSE_IMPACT_DELAY);
    w_delay(w, agent, SKILL_ESSENCE_JUMP_DELAY, WSO_S_ESS_JUMP, t, arg);
}

/** Into the mine on a random unblocked tile within SKILL_ESSENCE_MINE_RADIUS of its centre (OR mapFindSquareNone), remembering the
    teleporter; out to the last teleporter's exit (Archmage Sedridor's when none, OR UNRECORDED_TELEPORTER_NPC), half the time moved by
    -1..1 in x and in y (OR randomizeLocation) onto a tile of the exit's walk component (Aubury's 3254,3400 is shut in by the counter). */
static inline void wso_ess_jump(World* w, uint32_t agent, const WorldTarget* t, int32_t arg) {
    WorldAgent* a = &w->agents[agent];
    if (arg >= 0) {
        int x0 = a->p.x, y0 = a->p.y;
        a->cold->ess_teleporter = (uint8_t)(arg + 1);
        world_abyss_on_ess_tele(w, agent, arg);
        wso_jump(w, agent, wso_landing(w, agent, osrs_world_pack_tile(SKILL_ESSENCE_MINE_X, SKILL_ESSENCE_MINE_Y, 0), SKILL_ESSENCE_MINE_RADIUS, 0,
                                       WSO_RNG_ESS_LANDING));
        if (osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_WANTED_MAIN) == 9) world_quest_moved(w, agent, x0, y0);
        return;
    }
    uint32_t tile = wso_portal_exit(w->s, w->skill->other->ix, t->type, 1, a->cold->ess_teleporter);
    uint32_t r = w_random(w, agent, WSO_RNG_ESS_EXIT, 18), x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile), plane = osrs_world_tile_plane(tile);
    uint32_t ox = x + r % 3 - 1, oy = y + r / 3 % 3 - 1, c = osrs_world_reach_comp(&w->reach->baked, w->s, ox, oy, plane);
    if (r >= 9 && c && c == osrs_world_reach_comp(&w->reach->baked, w->s, x, y, plane)) tile = osrs_world_pack_tile(ox, oy, plane);
    wso_jump(w, agent, tile);
}

/* ---- runecraft (OR AltarEvents.kt; wiki Chaos Altar: no delay after crafting since 23 March 2022) ---- */

static inline int wso_ruins_tiara_ok(uint16_t talisman, uint16_t hat) {
    switch (talisman) {
        case 1438: return hat == 5527 || hat == 26804;
        case 1448: return hat == 5529 || hat == 26801;
        case 1444: return hat == 5531 || hat == 26804;
        case 1440: return hat == 5535 || hat == 26804;
        case 1442: return hat == 5537 || hat == 26804;
        case 1446: return hat == 5533 || hat == 26801;
        case 1454: return hat == 5539 || hat == 26801;
        case 1452: return hat == 5543 || hat == 26801;
        case 1462: return hat == 5541 || hat == 26801;
        case 1458: return hat == 5545 || hat == 26801;
        case 1456: return hat == 5547 || hat == 26801;
        case 22118: return hat == 22121 || hat == 26801;
        default: return 0;
    }
}

static inline void wso_ruins(World* w, uint32_t agent, const WorldTarget* t) {
    const SkillRuins* ru = &SKILL_RUINS[w->skill->other->ix->def_ruins[t->type]];
    if (t->op == WORLD_OP_USE) {
        if (t->use_obj != ru->talisman) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
    } else if (!wso_ruins_tiara_ok(ru->talisman, w->agents[agent].worn.obj[OSRS_WEARPOS_HAT])) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    wso_jump(w, agent, ru->enter);
}

/** Binds every held essence the altar takes: runes per essence 1 + multiples at or below the current level (wiki Runecraft
    Multiple runes: boosts count), xp per essence (multiples give no extra xp). */
static inline void wso_craft(World* w, uint32_t agent, const WorldTarget* t) {
    const WsoIndex* ix = w->skill->other->ix;
    WorldAgent* a = &w->agents[agent];
    int crafted = 0;
    for (int k = 0; k < WSO_RC_ROWS; k++) {
        uint16_t r = ix->def_rc[t->type * WSO_RC_ROWS + k];
        if (r == WORLD_NONE16) continue;
        const SkillRow* row = &SKILL_ROWS[r];
        uint16_t ess = SKILL_IO[row->io_first].obj, rune = SKILL_IO[row->io_first + row->in_count].obj;
        if (rune == 9075u && !world_quest_unlock_open(w, agent, OSRS_QUEST_UNLOCK_LUNAR_SPELLBOOK)) {
            w_message(w, agent, WORLD_MSG_QUEST_REQUIRED);
            return;
        }
        uint32_t n = w_inv_count(w, agent, ess);
        int level = a->p.current[OSRS_SKILL_RUNECRAFT];
        if (!n || level < row->level) continue;
        const SkillRunecraft* rc = &SKILL_RUNECRAFT[row->aux];
        uint32_t per = 1;
        for (int m = 0; m < rc->mult_count; m++) per += SKILL_RC_MULT[rc->mult_first + m] <= level;
        uint64_t produced = (uint64_t)n * (uint64_t)per;
        if (produced > (uint64_t)(OSRS_OBJ_STACK_LIMIT - w_inv_count(w, agent, rune))) {
            w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
            return;
        }
        w_inv_del(w, agent, ess, n);
        if (!w_inv_add(w, agent, rune, (uint32_t)produced)) world_abort("wso: runes did not fit after the essence left");
        w_stat_advance(w, agent, OSRS_SKILL_RUNECRAFT, n * row->xp_tenths);
        crafted = 1;
    }
    if (!crafted) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    w_anim(w, agent, SKILL_SEQ_HUMAN_RUNECRAFT);
    w_spotanim(w, agent, 0, SKILL_SPOTANIM_RUNECRAFTING, SKILL_SPOTANIM_RUNECRAFTING_HEIGHT, SKILL_SPOTANIM_RUNECRAFTING_DELAY);
}

/* ---- forage: crops (LC pickables.rs2), water sources (LC water_sources.rs2), dairy cows (Void MilkCow.kt), windmills
   (LC windmills.rs2) ---- */

/** The SKILL_FORAGE row loc def and op (or the used obj) select, -1 for none. */
static inline int wso_forage_row(const WsoIndex* ix, const WorldTarget* t) {
    for (int i = ix->def_forage[t->type], n = ix->def_forage_n[t->type]; n > 0; i++, n--) {
        const SkillForage* f = &SKILL_FORAGE[i];
        if (t->op == WORLD_OP_USE ? f->op == SKILL_FORAGE_USE && f->in_obj == t->use_obj : f->op == t->op) return i;
    }
    return -1;
}

static inline void wso_replace(World* w, uint32_t agent, uint16_t in, uint16_t out) {
    w_inv_del(w, agent, in, 1);
    if (!w_inv_add(w, agent, out, 1)) world_abort("wso: replacement obj did not fit");
}

static inline void wso_forage(World* w, uint32_t agent, const WorldTarget* t) {
    int r = wso_forage_row(w->skill->other->ix, t);
    const SkillForage* f = &SKILL_FORAGE[r];
    WorldAgent* a = &w->agents[agent];
    if ((f->flags & SKILL_FORAGE_ARRIVE) && f->kind != SKILL_FORAGE_HOPPER && w_arrive_delay(w, agent, WSO_S_FORAGE, t, 0)) return;
    int held = f->in_obj == SKILL_NONE16 || w_inv_count(w, agent, f->in_obj);
    switch (f->kind) {
        case SKILL_FORAGE_CROP:
            if (!osrs_obj_inv_free_slots(&a->inv)) { w_message(w, agent, WORLD_MSG_INVENTORY_FULL); return; }
            if ((f->flags & SKILL_FORAGE_GLOVES) && a->worn.obj[OSRS_WEARPOS_HANDS] == OSRS_OBJ_NONE) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
            w_anim(w, agent, f->anim);
            if (f->flags & SKILL_FORAGE_ONTO) w_teleport(w, agent, t->tile);
            w_delay(w, agent, f->delay, WSO_S_FORAGE_DONE, t, r);
            return;
        case SKILL_FORAGE_FILL:
            if (!held) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
            wso_replace(w, agent, f->in_obj, f->out_obj);
            w_anim(w, agent, f->anim);
            w_delay(w, agent, f->delay, WSO_S_WAIT, &WORLD_NO_TARGET, 0);
            return;
        case SKILL_FORAGE_MILK:
            if (!held) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
            w_anim(w, agent, f->anim);
            w_delay(w, agent, f->delay, WSO_S_FORAGE_DONE, t, r);
            return;
        case SKILL_FORAGE_HOPPER:
            if (!held || a->cold->mill_hopper) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
            w_inv_del(w, agent, f->in_obj, 1);
            a->cold->mill_hopper = 1;
            if (w_arrive_delay(w, agent, WSO_S_WAIT, &WORLD_NO_TARGET, 0)) return;
            w_anim(w, agent, f->anim);
            w_delay(w, agent, f->delay, WSO_S_WAIT, &WORLD_NO_TARGET, 0);
            return;
        case SKILL_FORAGE_LEVER:
            w_anim(w, agent, f->anim);
            if (!a->cold->mill_hopper || a->cold->mill_flour >= WSO_MILL_FLOUR_MAX) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
            a->cold->mill_hopper = 0;
            a->cold->mill_flour++;
            return;
        case SKILL_FORAGE_BIN:
            if (!held || !a->cold->mill_flour) { w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING); return; }
            wso_replace(w, agent, f->in_obj, f->out_obj);
            a->cold->mill_flour--;
            return;
    }
}

/** Crop: the obj, the loc gone for respawn_ticks with chance deplete_num/deplete_den (gone already: nothing). Milk: the bucket. */
static inline void wso_forage_done(World* w, uint32_t agent, const WorldTarget* t, int32_t r) {
    const SkillForage* f = &SKILL_FORAGE[r];
    if (f->kind == SKILL_FORAGE_MILK) {
        if (w_inv_count(w, agent, f->in_obj)) wso_replace(w, agent, f->in_obj, f->out_obj);
        return;
    }
    if (!world_target_valid(w, agent, t)) return;
    w_give(w, agent, f->out_obj, 1);
    if (w_random(w, agent, WSO_RNG_DEPLETE, f->deplete_den) >= f->deplete_num) return;
    uint32_t dep = wsk_depleted_cache_id(w->s->loc_def_cache_id[t->type]);
    uint16_t into = dep == WORLD_NONE32 ? WORLD_NONE16 : osrs_world_def_of_cache_id(w->s, dep);
    if (dep != WORLD_NONE32 && into == WORLD_NONE16) into = wsk_standin_def(w->s, t->type);
    w_loc_change(w, t, into, t->tile, t->shape_angle, f->respawn_ticks);
}

/* ---- doors and gates (OpenRune DoorScript.kt, DoubleDoorScript.kt, PicketGate.kt, MembersGateScript.kt, DoorTranslations.kt, GateTranslations.kt;
   doors.tsv): op 1 opens a closed half and closes an opened one, each change lasting 500 ticks. Closing a half whose original
   is pending respawn at the closed tile puts the original back for good (DoorScript closeDoor findPendingRespawn). ---- */

static inline uint32_t wso_offset(uint32_t tile, int dx, int dy) {
    return osrs_world_pack_tile(osrs_world_tile_x(tile) + (uint32_t)dx, osrs_world_tile_y(tile) + (uint32_t)dy, osrs_world_tile_plane(tile));
}

/** DoorTranslations: translateOpen / translateClose (sign 1) and their Opposite forms (sign -1). */
static inline uint32_t wso_door_translate(uint32_t tile, uint8_t shape_angle, WorldDoorMove move, int sign) {
    uint32_t moved = world_door_tile(tile, shape_angle, move);
    if (sign > 0) return moved;
    return wso_offset(tile, (int)osrs_world_tile_x(tile) - (int)osrs_world_tile_x(moved), (int)osrs_world_tile_y(tile) - (int)osrs_world_tile_y(moved));
}

static inline uint8_t wso_turn(uint8_t shape_angle, int turn) { return (uint8_t)((shape_angle & ~3u) | ((shape_angle + (uint32_t)turn) & 3u)); }

/** Moves half l to tile turned `turn` quarters as def for 500 ticks, or puts back the original it hides when that stands at tile. */
static inline void wso_door_swing(World* w, WorldLoc l, uint16_t def, uint32_t tile, int turn) {
    if (l.src & WORLD_LOC_DELTA_BIT) {
        const WorldLocDelta* d = &w->loc_deltas[l.src & ~WORLD_LOC_DELTA_BIT];
        if (d->hidden != WORLD_NONE32 && d->hidden_tile == tile) {
            world_loc_revert(w, (uint16_t)(l.src & ~WORLD_LOC_DELTA_BIT));
            return;
        }
    }
    world_loc_change(w, l.src, def, tile, wso_turn(l.shape_angle, turn), WSO_DOOR_TICKS);
}

/** The other side's half of kind in state standing at tile with shape (OpenRune findExact by content group and shape), src
    WORLD_NONE32 when absent. */
static inline WorldLoc wso_door_partner(const World* w, uint32_t tile, const SkillDoor* d, uint8_t shape) {
    WorldLoc locs[WSO_DOOR_ZONE_LOCS];
    int n = world_zone_locs(w, world_tile_zone(w->s, tile), locs, WSO_DOOR_ZONE_LOCS);
    for (int i = 0; i < n; i++) {
        uint16_t r = w->skill->other->ix->def_door[locs[i].def];
        if (locs[i].tile != tile || locs[i].shape_angle >> 2 != shape || r == WORLD_NONE16) continue;
        const SkillDoor* p = &SKILL_DOORS[r];
        if (p->kind == d->kind && p->side != d->side && p->state == d->state) return locs[i];
    }
    return (WorldLoc){.src = WORLD_NONE32};
}

static inline void wso_door(World* w, uint32_t agent, const WorldTarget* t, int32_t arg) {
    static const int8_t gate_pair[4][2] = {{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
    static const int8_t gate_left_open[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    static const int8_t gate_right_open[4][2] = {{-2, -1}, {-1, 2}, {2, 1}, {1, -2}};
    static const int8_t open_step_away[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
    static const int8_t close_step_away[4][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};
    if (arg == WSO_DOOR_STEPPED && !world_target_valid(w, agent, t)) return;
    const OsrsWorldStatic* s = w->s;
    const uint16_t* def_door = w->skill->other->ix->def_door;
    const SkillDoor* d = &SKILL_DOORS[def_door[t->type]];
    int opened = d->state == SKILL_DOOR_OPENED, left = d->side == SKILL_DOOR_LEFT;
    uint16_t to = osrs_world_def_of_cache_id(s, d->next);
    WorldLoc self = world_loc_find(w, t->tile, t->type, t->shape_angle);
    uint8_t sa = t->shape_angle, shape = sa >> 2, angle = sa & 3;
    WorldDoorMove move = opened ? WORLD_DOOR_CLOSE : WORLD_DOOR_OPEN;
    if (d->kind == SKILL_DOOR_SINGLE) {
        uint32_t dest = wso_door_translate(t->tile, sa, move, 1);
        const int8_t* away = opened ? close_step_away[angle] : open_step_away[angle];
        if (shape == 9 && arg != WSO_DOOR_STEPPED && w->agents[agent].p.x == (int)osrs_world_tile_x(dest) &&
            w->agents[agent].p.y == (int)osrs_world_tile_y(dest)) {
            w_teleport(w, agent, wso_offset(dest, away[0], away[1]));
            w_delay(w, agent, 1, WSO_S_DOOR, t, WSO_DOOR_STEPPED);
            return;
        }
        wso_door_swing(w, self, to, dest, opened ? 3 : 1);
        return;
    }
    if (d->kind == SKILL_DOOR_DOUBLE) {
        uint32_t ptile = opened ? wso_door_translate(t->tile, sa, WORLD_DOOR_OPEN, -1)
                                : wso_door_translate(t->tile, sa, WORLD_DOOR_CLOSE, left ? 1 : -1);
        WorldLoc p = wso_door_partner(w, ptile, d, shape);
        int self_turn = left != opened ? 3 : 1, partner_turn = 4 - self_turn;
        uint32_t dest = wso_door_translate(t->tile, sa, move, opened && left ? -1 : 1);
        wso_door_swing(w, self, to, dest, self_turn);
        if (p.src == WORLD_NONE32) return;
        wso_door_swing(w, p, osrs_world_def_of_cache_id(s, SKILL_DOORS[def_door[p.def]].next), wso_door_translate(p.tile, p.shape_angle, move, opened && !left ? -1 : 1), partner_turn);
        return;
    }
    if (d->kind == SKILL_DOOR_MEMBER) {
        static const int8_t pair[4][2] = {{0, -1}, {-1, 0}, {0, 1}, {1, 0}}, swing[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
        int c = opened ? (angle + (left ? 1 : 3)) & 3 : angle, side = left ? -1 : 1, away = opened ? -1 : 1, turn = left != opened ? 3 : 1;
        WorldLoc p = wso_door_partner(w, wso_offset(t->tile, side * pair[c][0], side * pair[c][1]), d, shape);
        wso_door_swing(w, self, to, wso_offset(t->tile, away * swing[c][0], away * swing[c][1]), turn);
        if (p.src == WORLD_NONE32) return;
        wso_door_swing(w, p, osrs_world_def_of_cache_id(s, SKILL_DOORS[def_door[p.def]].next), wso_offset(p.tile, away * swing[c][0], away * swing[c][1]),
                       4 - turn);
        return;
    }
    if (shape != 0) world_abort("wso: picket gate that is not a straight wall");
    int sign = left ? 1 : -1, turn = opened ? 1 : 3;
    WorldLoc p = wso_door_partner(w, wso_offset(t->tile, sign * gate_pair[angle][0], sign * gate_pair[angle][1]), d, shape);
    uint32_t pa = (p.shape_angle + (opened ? 3u : 0u)) & 3u;
    uint32_t ga = (angle + (opened ? 3u : 0u)) & 3u;
    const int8_t* own = left ? gate_left_open[ga] : gate_right_open[ga];
    wso_door_swing(w, self, to, wso_offset(t->tile, own[0], own[1]), turn);
    if (p.src == WORLD_NONE32) return;
    const int8_t* other = left ? gate_right_open[pa] : gate_left_open[pa];
    wso_door_swing(w, p, osrs_world_def_of_cache_id(s, SKILL_DOORS[def_door[p.def]].next), wso_offset(p.tile, other[0], other[1]), turn);
}

/* ---- agility courses (agility_moves.tsv: LC gnome/wilderness course scripts, shortest-path edges for rooftops) ---- */

static inline const SkillCourse* wso_course_of(int r) { return &SKILL_COURSES[SKILL_OBSTACLE[SKILL_ROWS[r].aux].course]; }

/** The row among those sharing the clicked loc's target in its course whose step comes next in the agent's progress, else the
    first (Gnome nets 2 and 6). Barbarian Outpost crumbling walls share loc 1948 / target 265 and are distinguished by tile X. */
static inline int wso_obstacle_row_at(const World* w, uint32_t agent, uint16_t loc_def, uint32_t tile) {
    int r = w->skill->other->ix->def_obstacle[loc_def];
    const WsoAgent* oa = &w->skill->other->agents[agent];
    const SkillCourse* c = wso_course_of(r);
    if (SKILL_OBSTACLE[SKILL_ROWS[r].aux].course == 10 && SKILL_ROWS[r].target == 265) {
        uint32_t tx = osrs_world_tile_x(tile);
        uint8_t want_step = tx >= 2542u ? 8u : tx >= 2539u ? 7u : 6u;
        for (int k = c->row_first; k < c->row_first + c->row_count; k++)
            if (SKILL_ROWS[k].target == SKILL_ROWS[r].target && w->skill->other->ix->row_on[k] && SKILL_OBSTACLE[SKILL_ROWS[k].aux].step == want_step)
                return k;
        return r;
    }
    for (int k = c->row_first; k < c->row_first + c->row_count; k++)
        if (SKILL_ROWS[k].target == SKILL_ROWS[r].target && w->skill->other->ix->row_on[k] && oa->course == SKILL_OBSTACLE[SKILL_ROWS[r].aux].course &&
            SKILL_OBSTACLE[SKILL_ROWS[k].aux].step == oa->course_step + 1)
            return k;
    return r;
}

/** The Wilderness pipe admits 49 Agility; later obstacles require 52 despite their level-1 scenery rows. */
static inline int wso_obstacle_level_ok(const World* w, const WorldAgent* a, int r) {
    const SkillRow* row = &SKILL_ROWS[r];
    const SkillObstacle* ob = &SKILL_OBSTACLE[row->aux];
    int level = row->level;
    if (ob->course == w->skill->other->ix->wildy_course && level < 52) level = ob->step == 1 ? 49 : 52;
    return a->p.current[OSRS_SKILL_AGILITY] >= level;
}

static inline int wso_side_ok(uint8_t side, int ax, int ay, int lx, int ly) {
    switch (side) {
        case SKILL_SIDE_NORTH: return ay > ly;
        case SKILL_SIDE_SOUTH: return ay < ly;
        case SKILL_SIDE_EAST: return ax > lx;
        case SKILL_SIDE_WEST: return ax < lx;
        case SKILL_SIDE_AT_SOUTH: return ay <= ly;
        case SKILL_SIDE_AT_WEST: return ax <= lx;
        default: return 1;
    }
}

static inline uint32_t wso_tile_from(uint8_t from, int x, int y, int plane, const WorldAgent* a, const WorldTarget* t) {
    if (from == SKILL_FROM_ABS) return osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane);
    int bx = from == SKILL_FROM_AGENT ? a->p.x : (int)osrs_world_tile_x(t->tile), by = from == SKILL_FROM_AGENT ? a->p.y : (int)osrs_world_tile_y(t->tile);
    return osrs_world_pack_tile((uint32_t)(bx + x), (uint32_t)(by + y), (uint32_t)((int)a->plane + plane));
}

/** The agility edge of the clicked static placement whose origin is nearest the agent: landing tile, duration in *ticks. */
static inline uint32_t wso_edge_dest(const World* w, const WorldAgent* a, const WorldTarget* t, uint32_t* ticks) {
    uint32_t src = world_loc_find(w, t->tile, t->type, t->shape_angle).src, best = WORLD_NONE32;
    int best_d = 1 << 30;
    const OsrsWorldLoc* l = &w->s->locs[src];
    for (uint32_t e = l->edge_first; e < (uint32_t)l->edge_first + l->edge_count; e++) {
        const OsrsWorldEdge* g = &w->s->edges[e];
        if (g->source != OSRS_WORLD_EDGE_AGILITY_SHORTCUTS) continue;
        int dx = abs((int)osrs_world_tile_x(g->origin) - a->p.x), dy = abs((int)osrs_world_tile_y(g->origin) - a->p.y);
        int d = (dx > dy ? dx : dy) + (osrs_world_tile_plane(g->origin) != a->plane) * 64;
        if (d < best_d) best_d = d, best = e;
    }
    *ticks = w->s->edges[best].duration;
    return w->s->edges[best].dest;
}

/** Lap completed (wiki Mark of Grace, Spawning mechanics): past the cooldown minute, a mark with the course chance (a fifth of it
    from 20 base levels over the course level when the course has the penalty) on one of its spawn tiles, private to the agent
    for 10 minutes, stacking on the tile; the cooldown is 3 game minutes from the spawn. */
static inline void wso_lap_mark(World* w, uint32_t agent, const SkillCourse* c) {
    WsoAgent* oa = &w->skill->other->agents[agent];
    uint32_t minute = w->tick / WSO_TICKS_PER_MINUTE;
    if (!c->mark_den || minute < oa->mark_minute) return;
    uint32_t den = c->mark_den * (c->mark_penalty && w->agents[agent].p.base[OSRS_SKILL_AGILITY] >= c->level + WSO_MARK_LEVEL_OVER ? WSO_MARK_PENALTY : 1);
    if (w_random(w, agent, WSO_RNG_MARK, den) >= c->mark_num) return;
    uint32_t tile = SKILL_DEST[c->mark_first + w_random(w, agent, WSO_RNG_MARK_TILE, c->mark_count)];
    w_obj_add(w, SKILL_MARK_OF_GRACE_OBJ, 1, tile, agent, WORLD_NONE32, WSO_MARK_DESPAWN_TICKS);
    oa->mark_minute = minute + WSO_MARK_COOLDOWN_MINUTES;
}

/** xp, then LC ~update_<course>_varp: progress moves to this step when it is at most one ahead; the last step completes the
    lap (completion bonus, mark roll) and restarts it. */
static inline void wso_obstacle_done(World* w, uint32_t agent, int32_t r) {
    const SkillObstacle* ob = &SKILL_OBSTACLE[SKILL_ROWS[r].aux];
    const SkillCourse* c = &SKILL_COURSES[ob->course];
    WsoAgent* oa = &w->skill->other->agents[agent];
    w_stat_advance(w, agent, OSRS_SKILL_AGILITY, SKILL_ROWS[r].xp_tenths);
    if (oa->course != ob->course) oa->course = ob->course, oa->course_step = 0;
    if (oa->course_step + 1 >= ob->step) oa->course_step = ob->step;
    if (oa->course_step != c->row_count) return;
    w_stat_advance(w, agent, OSRS_SKILL_AGILITY, c->bonus_xp_tenths);
    if (c->bonus2_xp_tenths && ob->course != 10) w_stat_advance(w, agent, (OsrsSkill)c->bonus2_skill, c->bonus2_xp_tenths);
    oa->course_step = 0;
    oa->lap_untagged |= ob->course == w->skill->other->ix->wildy_course;
    wso_lap_mark(w, agent, c);
}

static inline void wso_obstacle_land(World* w, uint32_t agent, const WorldTarget* t, int32_t r) {
    const SkillObstacle* ob = &SKILL_OBSTACLE[SKILL_ROWS[r].aux];
    w_teleport(w, agent, w->skill->other->agents[agent].obstacle_dest);
    if (ob->post) w_delay(w, agent, ob->post - 1u, WSO_S_OBSTACLE_DONE, t, r);
    else wso_obstacle_done(w, agent, r);
}

/** LC ~agility_delay_fail / ~agility_instant_fail: onto the fail tile, a typeless hit of hp * permille / 1000 + 1. */
static inline void wso_obstacle_fail_land(World* w, uint32_t agent, int32_t r) {
    const SkillObstacle* ob = &SKILL_OBSTACLE[SKILL_ROWS[r].aux];
    w_teleport(w, agent, w->skill->other->agents[agent].obstacle_dest);
    w_self_hit(w, agent, w->agents[agent].p.current[OSRS_SKILL_HITPOINTS] * ob->fail_permille / 1000 + 1);
}

/** Op: level, side, arrive delay, then the fail roll and the move; xp and course progress when it completes. */
static inline void wso_obstacle(World* w, uint32_t agent, const WorldTarget* t) {
    int r = wso_obstacle_row_at(w, agent, t->type, t->tile);
    const SkillRow* row = &SKILL_ROWS[r];
    const SkillObstacle* ob = &SKILL_OBSTACLE[row->aux];
    WorldAgent* a = &w->agents[agent];
    WsoAgent* oa = &w->skill->other->agents[agent];
    int lx = (int)osrs_world_tile_x(t->tile), ly = (int)osrs_world_tile_y(t->tile);
    int side_ok = wso_side_ok(ob->side, a->p.x, a->p.y, lx, ly);
    if (ob->course == 0 && ob->step == 1) side_ok = a->p.y >= ly;
    if (ob->course == 0 && ob->step == 4) side_ok = a->p.x <= lx;
    if (!wso_obstacle_level_ok(w, a, r) || !side_ok) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    if (ob->move == SKILL_MOVE_EDGE && !wso_agility_edge_count(w->s, world_loc_find(w, t->tile, t->type, t->shape_angle).src)) {
        w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
        return;
    }
    if (ob->arrive && w_arrive_delay(w, agent, WSO_S_OBSTACLE, t, 0)) return;
    a->route_n = a->route_i = 0;
    w_anim(w, agent, ob->anim);
    if ((ob->fail_low | ob->fail_high) &&
        (int)w_random(w, agent, WSO_RNG_OBSTACLE, 256) >= wsk_threshold(ob->fail_low, ob->fail_high, wsk_roll_level(&a->p, OSRS_SKILL_AGILITY, 0))) {
        oa->obstacle_dest = wso_tile_from(ob->fail_from, ob->fail_x, ob->fail_y, ob->fail_plane, a, t);
        if (!ob->fail_ticks) wso_obstacle_fail_land(w, agent, r);
        else w_delay(w, agent, ob->fail_ticks - 1u, WSO_S_OBSTACLE_FAIL, t, r);
        return;
    }
    if (ob->move == SKILL_MOVE_WALK) {
        w_force_walk(w, agent, wso_tile_from(ob->from, ob->x, ob->y, ob->plane, a, t), ob->anim, WSO_S_OBSTACLE_DONE, t, r);
        return;
    }
    uint32_t pre = ob->pre;
    oa->obstacle_dest = ob->move == SKILL_MOVE_EDGE ? wso_edge_dest(w, a, t, &pre) : wso_tile_from(ob->from, ob->x, ob->y, ob->plane, a, t);
    if (pre) w_delay(w, agent, pre - 1u, WSO_S_OBSTACLE_LAND, t, r);
    else wso_obstacle_land(w, agent, t, r);
}

/** Approach to an EDGE obstacle: standing on one of the placement's shortcut edge origins (shortest-path's tile the obstacle is
    taken from, which a blockwalk-only wall can cut off from op range: the Al Kharid tropical tree behind desertroofwall_noblockrange)
    it runs as the op, elsewhere the approach goes on. */
static inline void wso_obstacle_ap(World* w, uint32_t agent, const WorldTarget* t) {
    const WorldAgent* a = &w->agents[agent];
    const OsrsWorldLoc* l = &w->s->locs[world_loc_find(w, t->tile, t->type, t->shape_angle).src];
    uint32_t here = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    for (uint32_t e = l->edge_first; e < (uint32_t)l->edge_first + l->edge_count; e++)
        if (w->s->edges[e].source == OSRS_WORLD_EDGE_AGILITY_SHORTCUTS && w->s->edges[e].origin == here) {
            wso_obstacle(w, agent, t);
            return;
        }
    w_aprange(w, agent, WORLD_DEFAULT_AP_RANGE);
}

static inline int world_skill_other_owns(uint16_t script) {
    return script >= WSO_SCRIPT_BASE && script < WSO_SCRIPT_END;
}

static inline uint16_t world_skill_other_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (!w->skill || !w->skill->other) return WORLD_SCRIPT_NONE;
    if ((t->kind == WORLD_TARGET_NPC || t->kind == WORLD_TARGET_PLAYER) && t->op == WORLD_OP_SPELL) return wso_cast_ok(w, t) ? WSO_S_CAST : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_LOC && t->op == WORLD_OP_SPELL)
        return trigger == WORLD_TRIGGER_OP && t->use_obj < SKILL_ROW_COUNT && w->skill->other->ix->cast_on[t->use_obj] &&
                       SKILL_SPELL[SKILL_ROWS[t->use_obj].aux].type == SKILL_SPELL_LOC
                   ? WSO_S_LOC_SPELL
                   : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_OBJ && t->op == WORLD_OP_SPELL)
        return t->use_obj < SKILL_ROW_COUNT && w->skill->other->ix->cast_on[t->use_obj] &&
                       SKILL_SPELL[SKILL_ROWS[t->use_obj].aux].type == SKILL_SPELL_OBJ
                   ? WSO_S_OBJ_SPELL
                   : WORLD_SCRIPT_NONE;
    const WsoIndex* ix = w->skill->other->ix;
    if (trigger == WORLD_TRIGGER_AP && t->kind == WORLD_TARGET_LOC && ix->def_obstacle[t->type] != WORLD_NONE16 &&
        t->op == ix->def_obstacle_op[t->type] && SKILL_OBSTACLE[SKILL_ROWS[ix->def_obstacle[t->type]].aux].move == SKILL_MOVE_EDGE)
        return WSO_S_OBSTACLE_AP;
    if (trigger != WORLD_TRIGGER_OP) return WORLD_SCRIPT_NONE;
    switch (t->kind) {
        case WORLD_TARGET_NPC: {
            const SkillNpcOp* e = wsk_npc_op(t->type, t->op);
            if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_PICKPOCKET && ix->row_on[e->row]) return WSO_S_PICK;
            int tp = wso_teleporter(t->type);
            if (tp >= 0 && t->op == SKILL_ESS_TELEPORTERS[tp].op) return WSO_S_ESS_TELE;
            if (wso_shear_row(t->type) >= 0 && (t->op == 1 || (t->op == WORLD_OP_USE && t->use_obj == SKILL_SHEARS_OBJ))) return WSO_S_SHEAR;
            if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_TRAP && ix->row_on[e->row]) return WSO_S_HUNT_CATCH;
            if (t->op == WORLD_OP_USE && wfm_is_leprechaun(t->type) && (ix->obj_use[t->use_obj] & WSO_USE_NOTE)) return WSO_S_FARM_NOTE;
            return wfm_pay_of(ix->farm, t->handle, t->op) ? WSO_S_FARM_PAY : WORLD_SCRIPT_NONE;
        }
        case WORLD_TARGET_HELD: {
            if ((t->op == 1 || t->op == 2) && wso_coin_pouch(t->type)) return WSO_S_COIN_POUCH;
            if (t->op == 1 && wht_is_impling_jar(t->type)) return WSO_S_IMPLING_LOOT;
            const WorldJewelObj* j = wso_jewel(t->type);
            if (j) {
                const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[j->family];
                if (f->use != WORLD_JEWEL_HIT && t->op == f->op) return WSO_S_JEWEL_RUB;
            }
            if (t->op == 1 && wht_trap_kind(t->type) >= 0) return WSO_S_HUNT_LAY;
            return t->op == 1 && ix->obj_bury[t->type] != WORLD_NONE16 ? WSO_S_BURY : WORLD_SCRIPT_NONE;
        }
        case WORLD_TARGET_WORN: {
            const WorldJewelObj* j = wso_jewel(t->type);
            if (!j || !j->charges) return WORLD_SCRIPT_NONE;
            const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[j->family];
            if (f->use == WORLD_JEWEL_HIT) return t->op ? WORLD_SCRIPT_NONE : WSO_S_JEWEL_HIT;
            return t->op && (f->worn_menu ? t->op == f->worn_menu : t->op <= f->dest_n) ? WSO_S_JEWEL_WORN : WORLD_SCRIPT_NONE;
        }
        case WORLD_TARGET_SPELL:
            return t->type < SKILL_ROW_COUNT && SKILL_ROWS[t->type].kind == SKILL_ROW_SPELL && ix->cast_on[t->type] &&
                           SKILL_SPELL[SKILL_ROWS[t->type].aux].type != SKILL_SPELL_COMBAT
                       ? WSO_S_SPELL
                       : WORLD_SCRIPT_NONE;
        case WORLD_TARGET_LOC:
            if ((t->op == 1 || t->op == 2) && wht_is_trap_def(ix->hunt, t->type) && wht_find(w->skill->other->hunt, t->tile) >= 0)
                return t->op == 2 ? WSO_S_HUNT_RESET : WSO_S_HUNT_TAKE;
            if (t->op == 1 && w->s->loc_def_cache_id[t->type] - WSO_OBELISK_LOC < WSO_OBELISKS) return WSO_S_OBELISK;
            if (t->op == WORLD_OP_USE && t->use_obj == WSO_ECTOPHIAL_EMPTY && w->s->loc_def_cache_id[t->type] == WSO_ECTOFUNTUS_LOC)
                return WSO_S_ECTO_REFILL;
            if (t->op == WORLD_OP_USE && wso_jewel(t->use_obj) &&
                (w->s->loc_def_cache_id[t->type] == WORLD_JEWEL_FOUNTAIN_OF_RUNE || w->s->loc_def_cache_id[t->type] == WORLD_JEWEL_FOUNTAIN_OF_HEROES))
                return WSO_S_JEWEL_FOUNTAIN;
            if (ix->def_rc[t->type * WSO_RC_ROWS] != WORLD_NONE16 &&
                (t->op == ix->def_rc_op[t->type] || (t->op == WORLD_OP_USE && (ix->obj_use[t->use_obj] & WSO_USE_RC))))
                return WSO_S_CRAFT;
            if (ix->def_ruins[t->type] != 0xFF && (t->op == 1 || (t->op == WORLD_OP_USE && t->use_obj == SKILL_RUINS[ix->def_ruins[t->type]].talisman)))
                return WSO_S_RUINS;
            if (ix->def_portal[t->type] != 0xFF && t->op == ix->def_portal_op[t->type]) return WSO_S_PORTAL;
            if (t->op == 1 && wso_ess_portal(w->s->loc_def_cache_id[t->type])) return WSO_S_ESS_PORTAL;
            if (ix->def_thieve[t->type] != WORLD_NONE16 && t->op == ix->def_thieve_op[t->type])
                return SKILL_ROWS[ix->def_thieve[t->type]].kind == SKILL_ROW_STALL ? WSO_S_STALL : WSO_S_CHEST;
            if (ix->def_altar[t->type] != 0xFF && t->op == WORLD_OP_USE && (ix->obj_use[t->use_obj] & WSO_USE_BONE)) return WSO_S_ALTAR;
            if (ix->def_pray[t->type] != 0xFF && t->op == ix->def_pray_op[t->type]) return WSO_S_PRAY;
            if (t->type == ix->dispenser_def && (t->op == 1 || t->op == 3)) return t->op == 1 ? WSO_S_DISPENSER_TAG : WSO_S_DISPENSER_REDEEM;
            if (ix->def_forage_n[t->type] && wso_forage_row(ix, t) >= 0) return WSO_S_FORAGE;
            if (ix->def_obstacle[t->type] != WORLD_NONE16 && t->op == ix->def_obstacle_op[t->type]) return WSO_S_OBSTACLE;
            if (ix->def_door[t->type] != WORLD_NONE16 && t->op == 1) return WSO_S_DOOR;
            if (ix->farm->def_type[t->type] != 0xFF) {
                if (t->op == WORLD_OP_USE && (ix->obj_use[t->use_obj] & WSO_USE_FARM)) return WSO_S_FARM_USE;
                if (t->op == 1) return WSO_S_FARM_OP;
                if (t->op == 2) {
                    const OsrsWorldLocDef* d = &w->s->loc_defs[t->type];
                    if (d->multi_count) {
                        uint16_t v = w->s->multi_targets[d->multi_first];
                        if (v != OSRS_WORLD_NONE16) d = &w->s->loc_defs[v];
                    }
                    if (!d->op[0] && d->op[1]) return WSO_S_FARM_OP;
                }
            }
            return WORLD_SCRIPT_NONE;
        default: return WORLD_SCRIPT_NONE;
    }
}

static inline void world_skill_other_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    switch (script) {
        case WSO_S_PICK: wso_pick(w, agent, t); return;
        case WSO_S_PICK_ROLL: wso_pick_roll(w, agent, t, arg); return;
        case WSO_S_STUN_HIT: w_self_hit_from(w, agent, arg, WORLD_DEATH_PICKPOCKET); return;
        case WSO_S_STALL: wso_stall(w, agent, t); return;
        case WSO_S_STALL_LOOT: wso_thieve_loot(w, agent, t, arg, 0); return;
        case WSO_S_CHEST: wso_chest(w, agent, t); return;
        case WSO_S_CHEST_LOOT: wso_thieve_loot(w, agent, t, arg, 1); return;
        case WSO_S_WAIT: return;
        case WSO_S_BURY: wso_bury(w, agent, t); return;
        case WSO_S_BURY_DONE: wso_bury_done(w, agent, t, arg); return;
        case WSO_S_ALTAR: wso_altar(w, agent, t); return;
        case WSO_S_ALTAR_OFFER: wso_altar_offer(w, agent, arg); return;
        case WSO_S_PRAY: wso_pray(w, agent, t); return;
        case WSO_S_DISPENSER_TAG: wso_dispenser_tag(w, agent); return;
        case WSO_S_DISPENSER_REDEEM: wso_dispenser_redeem(w, agent); return;
        case WSO_S_SPELL: wso_spell(w, agent, t); return;
        case WSO_S_SPELL_QUEUED: wso_spell_queued(w, agent); return;
        case WSO_S_LOC_SPELL: wso_loc_spell(w, agent, t); return;
        case WSO_S_LOC_SPELL_AGAIN: wso_loc_spell(w, agent, &w->skill->other->agents[agent].loc_spell); return;
        case WSO_S_OBJ_SPELL: wso_obj_spell(w, agent, t); return;
        case WSO_S_OBJ_SPELL_LAND: wso_obj_spell_land(w, agent, t, arg); return;
        case WSO_S_COIN_POUCH: wso_coin_pouch_open(w, agent, t); return;
        case WSO_S_ECTO_REFILL: wso_ecto_refill(w, agent); return;
        case WSO_S_TELEPORT: wso_teleport(w, agent, arg); return;
        case WSO_S_RUINS: wso_ruins(w, agent, t); return;
        case WSO_S_PORTAL: wso_jump(w, agent, wso_portal_exit(w->s, w->skill->other->ix, t->type, t->op, 0)); return;
        case WSO_S_CRAFT: wso_craft(w, agent, t); return;
        case WSO_S_FORAGE: wso_forage(w, agent, t); return;
        case WSO_S_FORAGE_DONE: wso_forage_done(w, agent, t, arg); return;
        case WSO_S_OBSTACLE: wso_obstacle(w, agent, t); return;
        case WSO_S_OBSTACLE_LAND: wso_obstacle_land(w, agent, t, arg); return;
        case WSO_S_OBSTACLE_DONE: wso_obstacle_done(w, agent, arg); return;
        case WSO_S_OBSTACLE_FAIL: wso_obstacle_fail_land(w, agent, arg); return;
        case WSO_S_OBSTACLE_AP: wso_obstacle_ap(w, agent, t); return;
        case WSO_S_DOOR: wso_door(w, agent, t, arg); return;
        case WSO_S_FARM_OP: wfm_op(w, w->skill->other->farm, agent, t); return;
        case WSO_S_FARM_USE: wfm_use(w, w->skill->other->farm, agent, t); return;
        case WSO_S_FARM_PLANT: wfm_plant(w, w->skill->other->farm, agent, t, arg); return;
        case WSO_S_FARM_TREAT: wfm_treat(w, w->skill->other->farm, agent, t, arg); return;
        case WSO_S_FARM_RAKE: wfm_rake(w, w->skill->other->farm, agent, (uint32_t)arg); return;
        case WSO_S_FARM_DIG: wfm_dig(w, w->skill->other->farm, agent, (uint32_t)arg); return;
        case WSO_S_FARM_HARVEST: wfm_harvest(w, w->skill->other->farm, agent, (uint32_t)arg); return;
        case WSO_S_FARM_PAY: wfm_pay(w, w->skill->other->farm, agent, t); return;
        case WSO_S_FARM_NOTE: wfm_note(w, agent, t); return;
        case WSO_S_HUNT_LAY: wht_lay(w, w->skill->other->hunt, agent, t); return;
        case WSO_S_HUNT_LAID: wht_laid(w, w->skill->other->hunt, agent, arg); return;
        case WSO_S_HUNT_TAKE: wht_take(w, w->skill->other->hunt, agent, t); return;
        case WSO_S_HUNT_TAKEN: wht_taken(w, w->skill->other->hunt, agent, t); return;
        case WSO_S_HUNT_CATCH: wht_catch(w, agent, t); return;
        case WSO_S_HUNT_NETTED: wht_netted(w, agent, t, arg); return;
        case WSO_S_HUNT_RESET: wht_reset(w, w->skill->other->hunt, agent, t); return;
        case WSO_S_IMPLING_LOOT: wht_impling_loot(w, agent, t); return;
        case WSO_S_CAST: world_cast(w, agent, t, t->use_obj, WORLD_CAST_MANUAL); return;
        case WSO_S_SHEAR: wso_shear(w, agent, t); return;
        case WSO_S_SHEAR_DONE: wso_shear_done(w, agent, t, arg); return;
        case WSO_S_HOME_STAGE: wso_home_stage(w, agent, arg); return;
        case WSO_S_HOME_LAND: wso_home_land(w, agent); return;
        case WSO_S_ESS_TELE: wso_ess_tele(w, agent, t); return;
        case WSO_S_ESS_PORTAL: wso_ess_impact(w, agent, t, -1); return;
        case WSO_S_ESS_IMPACT: wso_ess_impact(w, agent, t, arg); return;
        case WSO_S_ESS_JUMP: wso_ess_jump(w, agent, t, arg); return;
        case WSO_S_JEWEL_RUB:
        case WSO_S_JEWEL_WORN:
        case WSO_S_JEWEL_HIT: wso_jewel_op(w, agent, t); return;
        case WSO_S_JEWEL_PICK:
        case WSO_S_JEWEL_CONFIRM: wso_jewel_answer(w, agent, t, script == WSO_S_JEWEL_CONFIRM); return;
        case WSO_S_JEWEL_LAND: wso_jewel_land(w, agent, arg); return;
        case WSO_S_JEWEL_FOUNTAIN: wso_jewel_fountain(w, agent, t); return;
        case WSO_S_OBELISK: wso_obelisk(w, t); return;
        default: world_abort("wso: unknown script");
    }
}

#endif
