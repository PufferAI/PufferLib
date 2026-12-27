/* Scripted players for standalone play and tests. Each tick a bot reads one agent's obs and mask and picks a class per head.
   Scripts use world.bin collision and placements, skill rows, shop stock and econ bindings.
   Kinds: woodcutting with banking, fishing with cooking and banking,
   mining with smelting and shop selling, woodcutting with GE selling and GE tool upgrades, woodcutting with firemaking, pickpocketing,
   woodcutting with fletching and banking, killing chickens to bury their bones, mining with smelting, smithing and banking, molten
   glass, fighting the best target the combat level beats with food it fishes and cooks, air runes of GE pure essence, the F2P quests near
   Lumbridge (the quester reads its agent's quest state from the world). A kind without its tools loots them from the
   grave a death left them in, else buys them, pickpocketing for the coins. */
#ifndef OSRS_WORLD_BOT_H
#define OSRS_WORLD_BOT_H

#include <stddef.h>

#include "ocean/osrs/world/world_obs.h"

typedef enum {
    WBOT_WOODCUT, WBOT_FISH_COOK, WBOT_MINE_SMELT, WBOT_GE_TRADE, WBOT_FIREMAKE, WBOT_THIEVE, WBOT_FLETCH, WBOT_PRAYER, WBOT_SMITH, WBOT_CRAFT, WBOT_COMBAT, WBOT_RUNES, WBOT_QUEST, WBOT_SPIN,
    WBOT_MAGIC, WBOT_RANGED, WBOT_AGILITY, WBOT_SLAYER, WBOT_FARMING, WBOT_HUNTER, WBOT_CONSTRUCTION, WBOT_HERBLORE,
    WBOT_KINDS
} WbotKind;

static const char* const WBOT_KIND_NAME[WBOT_KINDS] = {
    "woodcut_bank", "fish_cook_bank", "mine_smelt_shop", "woodcut_ge", "chop_firemake", "thieve", "chop_fletch_bank", "kill_bury", "mine_smith_bank", "ge_glass", "fight_eat", "ge_runes", "quester", "spin_wool",
    "magic", "ranged", "agility", "slayer", "farming", "hunter", "construction", "herblore"};
/* The skills a kind trains (a thief's fishing and cooking are its food). */
static const uint8_t WBOT_KIND_SKILLS[WBOT_KINDS][2] = {
    {OSRS_SKILL_WOODCUTTING, OSRS_SKILL_WOODCUTTING}, {OSRS_SKILL_FISHING, OSRS_SKILL_COOKING},    {OSRS_SKILL_MINING, OSRS_SKILL_SMITHING},
    {OSRS_SKILL_WOODCUTTING, OSRS_SKILL_WOODCUTTING}, {OSRS_SKILL_FIREMAKING, OSRS_SKILL_WOODCUTTING}, {OSRS_SKILL_THIEVING, OSRS_SKILL_THIEVING},
    {OSRS_SKILL_FLETCHING, OSRS_SKILL_WOODCUTTING}, {OSRS_SKILL_PRAYER, OSRS_SKILL_PRAYER}, {OSRS_SKILL_SMITHING, OSRS_SKILL_MINING},
    {OSRS_SKILL_CRAFTING, OSRS_SKILL_CRAFTING}, {OSRS_SKILL_ATTACK, OSRS_SKILL_DEFENCE},
    {OSRS_SKILL_RUNECRAFT, OSRS_SKILL_RUNECRAFT}, {OSRS_SKILL_ATTACK, OSRS_SKILL_ATTACK},
    {OSRS_SKILL_CRAFTING, OSRS_SKILL_CRAFTING},
    {OSRS_SKILL_MAGIC, OSRS_SKILL_MAGIC}, {OSRS_SKILL_RANGED, OSRS_SKILL_RANGED}, {OSRS_SKILL_AGILITY, OSRS_SKILL_AGILITY},
    {OSRS_SKILL_SLAYER, OSRS_SKILL_SLAYER}, {OSRS_SKILL_FARMING, OSRS_SKILL_FARMING}, {OSRS_SKILL_HUNTER, OSRS_SKILL_HUNTER},
    {OSRS_SKILL_CONSTRUCTION, OSRS_SKILL_CONSTRUCTION}, {OSRS_SKILL_HERBLORE, OSRS_SKILL_HERBLORE}};

typedef enum { WSITE_TREE, WSITE_ROCK, WSITE_SPOT, WSITE_PICK, WSITE_KILL, WSITE_FIGHT, WSITE_BANK, WSITE_FURNACE, WSITE_COOK, WSITE_GENERAL, WSITE_GE, WSITE_ANVIL, WSITE_RUINS, WSITE_WHEEL, WSITE_SHEEP, WSITE_KINDS } WsiteKind;

/* Per kind: work anchor and radius (its work sites within it, outside the reach of the aggressive spawns its walk fields avoid), service
   anchor (its service sites nearest it), the site kinds it uses. */
static const int32_t WBOT_WORK[WBOT_KINDS][3] = {
    {3200, 3235, 30}, {3243, 3150, 10}, {3227, 3146, 12}, {3165, 3490, 40},
    {3205, 3235, 32}, {3215, 3255, 55}, {3165, 3490, 40}, {3180, 3292, 15}, {3286, 3365, 10}, {3140, 3495, 0}, {3205, 3225, 70}, {3165, 3490, 0}, {3222, 3218, 0}, {3212, 3225, 0},
    {3180, 3292, 15}, {3180, 3292, 15}, {3103, 3279, 0}, {2931, 3536, 0}, {3055, 3305, 0}, {3437, 2792, 0}, {3302, 3492, 30}, {3165, 3490, 0}};
static const int32_t WBOT_SERVICE[WBOT_KINDS][2] = {
    {3208, 3221}, {3092, 3245}, {3226, 3256}, {3165, 3490}, {3205, 3235}, {3215, 3255}, {3165, 3490}, {3180, 3292}, {3190, 3430}, {3140, 3495}, {3205, 3225}, {3165, 3490}, {3222, 3218}, {3212, 3225},
    {3253, 3402}, {3232, 3423}, {3103, 3279}, {2931, 3536}, {3038, 3292}, {3443, 2902}, {3302, 3492}, {3165, 3490}};
static const uint16_t WBOT_SITES[WBOT_KINDS] = {
    1u << WSITE_TREE | 1u << WSITE_BANK, 1u << WSITE_SPOT | 1u << WSITE_BANK | 1u << WSITE_COOK, 1u << WSITE_ROCK | 1u << WSITE_FURNACE | 1u << WSITE_GENERAL,
    1u << WSITE_TREE | 1u << WSITE_BANK | 1u << WSITE_GE, 1u << WSITE_TREE, 1u << WSITE_PICK, 1u << WSITE_TREE | 1u << WSITE_BANK,
    1u << WSITE_KILL, 1u << WSITE_ROCK | 1u << WSITE_FURNACE | 1u << WSITE_ANVIL | 1u << WSITE_BANK, 1u << WSITE_GE | 1u << WSITE_FURNACE | 1u << WSITE_BANK, 1u << WSITE_FIGHT,
    1u << WSITE_GE | 1u << WSITE_RUINS | 1u << WSITE_BANK, 1u << WSITE_GE | 1u << WSITE_WHEEL | 1u << WSITE_SHEEP | 1u << WSITE_COOK,
    1u << WSITE_GENERAL | 1u << WSITE_SHEEP | 1u << WSITE_WHEEL | 1u << WSITE_BANK,
    1u << WSITE_KILL, 1u << WSITE_KILL, 0, 0, 0, 0, 1u << WSITE_TREE | 1u << WSITE_GE, 1u << WSITE_GE | 1u << WSITE_BANK};

/* aux: gathered obj (tree, rock), fishing npc id (spot), pickpocket npc id (pick, pad its Thieving level), npc id to kill (kill), npc
   id to fight (fight, pad its combat level). */
typedef struct {
    int32_t x, y;
    uint16_t aux;
    uint8_t kind, pad, plane;
} Wsite;

#define WBOT_WORK_SITES 256
#define WBOT_QUESTS 9
#define WBOT_STARTERS 5
#define WBOT_QUESTS_ALL (WBOT_QUESTS + 1)
#define WBOT_QUEST_TRIGGERS 32
#define WBOT_QWANTS 64
#define WBOT_KSRCS 64
#define WBOT_KSITES 8
#define WBOT_GE_WAIT 200
#define WBOT_GE_PAUSE 500
#define WBOT_QCHAIN 4
#define WBOT_COURSES 3
#define WBOT_SLAYER_N 32
#define WBOT_FARM_MAX 8

/* Cycle the first WBOT_STARTERS from different starting points, then the remaining F2P quests.
   Druidic Ritual at index WBOT_QUESTS belongs to Herblore. */
static const uint16_t WBOT_QUEST_LIST[WBOT_QUESTS_ALL] = {OSRS_QUEST_RESTLESSGHOST, OSRS_QUEST_RUNEMYSTERIES, OSRS_QUEST_ROMEOANDJULIET, OSRS_QUEST_COOKSASSISTANT,
                                                          OSRS_QUEST_SHEEPSHEARER, OSRS_QUEST_WITCHSPOTION, OSRS_QUEST_DORICS, OSRS_QUEST_IMPCATCHER,
                                                          OSRS_QUEST_GOBLINDIPLOMACY, OSRS_QUEST_DRUIDICRITUAL};

#define WBOT_DANGER_COST 25
#define WBOT_EDGE_COST 2
#define WBOT_INF UINT32_MAX
#define WBOT_INF16 0xFFFFu
#define WBOT_FIELD_R 320
#define WBOT_AREA_R 32
#define WBOT_LAYERS 12
#define WBOT_AREAS 128
#define WBOT_EXIT_LAYERS (2 * WBOT_AREAS)

/* One plane's box of a walk field, 8x8-tiled (bh = (h+7)>>3). dir: 4-bit packed steepest-descent step per tile (0..7 open dir, 8..11 cardinal door dir, 15 none). */
typedef struct {
    int32_t x, y, w, h, bh;
    uint32_t plane;
    uint16_t* dist;
    uint8_t* dir;
} WbotLayer;

static inline size_t wbot_tidx(int lx, int ly, int bh) {
    return ((((size_t)(lx >> 3) * (size_t)bh) + (size_t)(ly >> 3)) << 6) | (size_t)(((lx & 7) << 3) | (ly & 7));
}

/* Dial distances to a goal over up to cap boxes (WBOT_LAYERS, the exit field WBOT_EXIT_LAYERS): the goal's, those of the planes and regions
   the edges into it come from, and the exit boxes of known areas off the surface. */
typedef struct {
    WbotLayer l[WBOT_EXIT_LAYERS];
    uint32_t n, cap;
} WbotField;

/* A transport a loc's op takes from origin to dest (a gate, stile, stair, ladder or agility shortcut) with a requirement every agent meets
   (wbot_req_free): the loc's tile and shown def, the op its Pay-toll op when it has one (one click, no dialogue). A generic climb is one
   edge per tile beside the loc's footprint, to that tile on the other plane; an exit portal (wso_portal_exit, a fresh agent's) one per
   tile beside it, to where it lands. */
typedef struct {
    uint32_t origin, dest, loc;
    uint16_t shown;
    uint8_t op, pad;
} WbotEdge;

enum { WBOT_OBJ_COOKABLE = 1, WBOT_OBJ_AXE = 2, WBOT_OBJ_PICKAXE = 4, WBOT_OBJ_NET = 8, WBOT_OBJ_TINDERBOX = 16, WBOT_OBJ_KNIFE = 32, WBOT_OBJ_HAMMER = 64,
       WBOT_OBJ_FOOD = 128, WBOT_TOOLS = 6, WBOT_OBJ_TOOLS = WBOT_OBJ_AXE | WBOT_OBJ_PICKAXE | WBOT_OBJ_NET | WBOT_OBJ_TINDERBOX | WBOT_OBJ_KNIFE | WBOT_OBJ_HAMMER };

/* The shop npc selling a tool nearest the Lumbridge spawn: its tile, shop, the tool obj it sells cheapest and that price at default stock. */
typedef struct {
    int32_t x, y;
    uint16_t shop, obj;
    uint32_t price;
    const WbotField* field;
} WbotSeller;

/* Where the quester kills for obj: the WBOT_KSITES plane-0 spawns outside the Wilderness nearest the Lumbridge spawn
   whose npcs qualify under wbot_kill_p. */
typedef struct {
    uint16_t obj;
    uint8_t n;
    uint32_t tile[WBOT_KSITES];
    const WbotField* field[WBOT_KSITES];
} WbotKillSrc;

typedef enum { WSHOP_AUBURY, WSHOP_ZAFF, WSHOP_LOWE, WSHOP_SARAH, WSHOP_OLIVIA, WSHOP_SHANTAY, WSHOP_NARDAH, WSHOP_SAWMILL, WBOT_SHOP_N } WbotShopId;

typedef struct {
    int32_t x, y;
    uint16_t shop;
    const WbotField* field;
} WbotShopPt;

typedef struct {
    int32_t x, y;
    uint16_t shown;
    uint8_t op, plane;
} WbotObs;

typedef struct {
    uint8_t level, n;
    WbotObs s[12];
    const WbotField* start_field;
} WbotCourse;

typedef struct {
    int32_t x, y;
    uint16_t shown;
    uint8_t allot;
    const WbotField* field;
} WbotPatch;

/* aggro: aggressive spawns of plane 0 as sites, aux the tiles they hunt from their spawn (hunt range + wander + 2), pad the combat
   level clamped to 255. Per env npc row: its pickpocket op (0 none), that row's Thieving level and max stun hit, combat level clamped to 255, attack op
   (0 none), 1 when the prayer kind kills it (non-aggressive, combat 1, an attack op, no pickpocket op). */
typedef struct {
    const OsrsWorldStatic* s;
    Wsite* sites;
    uint32_t n_sites;
    Wsite* aggro;
    uint32_t n_aggro;
    uint16_t* shown_out;
    uint16_t* shown_fac;
    uint8_t* shown_bank;
    uint8_t* shown_door;
    uint32_t* doors;
    uint32_t n_doors;
    WbotEdge* edges;
    uint32_t n_edges;
    uint8_t obj[OSRS_OBJ_COUNT];
    uint16_t copper, tin, bar;
    uint16_t axe_obj[16];
    uint8_t axe_level[16], n_axe;
    uint16_t shrimp, bones, sand, soda, glass, talisman, pure, ruins_shown, altar_shown, portal_shown, shears, wool, ball, beef, burnt;
    uint16_t airrune, mindrune, staff_air, shortbow, bronze_arrow, rake, dibber, spade, potato_seed, bird_snare, shantay_pass, waterskin4;
    uint16_t saw, nails, plank, grimy_guam, trout, essence, mark_grace;
    uint16_t trap_set_shown, trap_failed_shown, trap_caught_shown, shantay_gate_shown, con_portal_shown, con_exit_shown, chair_shown[3], tav_ladder_shown;
    uint8_t wind_strike_slot;
    uint16_t tree_out[3];
    uint8_t tree_level[3], tree_fire[3], tree_fletch[3];
    WbotSeller seller[WBOT_TOOLS];
    WbotShopPt shops[WBOT_SHOP_N];
    WbotCourse courses[WBOT_COURSES];
    uint32_t turael_tile, sarim_tile, musa_tile, slayer_tile[WBOT_SLAYER_N];
    uint8_t slayer_cb[WBOT_SLAYER_N], slayer_karamja[WBOT_SLAYER_N];
    const WbotField *turael_field, *sarim_field, *musa_field, *slayer_field[WBOT_SLAYER_N];
    WbotPatch farm[WBOT_FARM_MAX];
    int n_farm;
    uint32_t shantay_gate_tile, swift_tile, warbler_tile, estate_tile, rimm_portal_tile, tav_exit_tile, alkharid_detour_tile;
    const WbotField *shantay_gate_field, *swift_field, *warbler_field, *estate_field, *rimm_portal_field, *tav_exit_field, *alkharid_detour_field;
    uint8_t pick_op[WORLD_ENV_NPC_ROWS], pick_level[WORLD_ENV_NPC_ROWS], pick_hit[WORLD_ENV_NPC_ROWS];
    uint8_t npc_combat[WORLD_ENV_NPC_ROWS], attack_op[WORLD_ENV_NPC_ROWS], kill[WORLD_ENV_NPC_ROWS], npc_is_multi[WORLD_ENV_NPC_ROWS];
    Wsite work[WBOT_KINDS][WBOT_WORK_SITES];
    uint32_t n_work[WBOT_KINDS];
    const Wsite* service[WBOT_KINDS][WSITE_KINDS];
    const WbotField* work_field[WBOT_KINDS][WBOT_WORK_SITES];
    const WbotField* service_field[WBOT_KINDS][WSITE_KINDS];
    WbotField* fields;
    uint32_t n_fields;
    WbotField exit;
    WbotLayer areas[WBOT_AREAS];
    uint32_t n_areas;
    uint16_t qtrig[WBOT_QUESTS_ALL][WBOT_QUEST_TRIGGERS];
    WorldTarget qt[WBOT_QUESTS_ALL][WBOT_QUEST_TRIGGERS];
    uint8_t qown[WBOT_QUESTS_ALL][WBOT_QUEST_TRIGGERS];
    uint8_t qobj[WBOT_QUESTS_ALL][OSRS_OBJ_COUNT];
    WbotKillSrc ksrc[WBOT_KSRCS];
    int n_ksrc;
    const WbotField* qfield[WBOT_QUESTS_ALL][WBOT_QUEST_TRIGGERS];
    uint8_t n_qtrig[WBOT_QUESTS_ALL];
    uint32_t* exits;
    uint32_t n_exits;
    uint32_t* portals;
    uint32_t n_portals;
    uint64_t door_bloom[64];
    struct WbotNearZone* near_zones;
    uint32_t near_zone_mask;
    struct WbotEdgeSpan* edge_spans;
    uint32_t edge_span_mask;
    uint8_t thieve_want[256];
    uint8_t combat_want[260];
    uint16_t far_class[2 * WOBS_FAR_R + 1][2 * WOBS_FAR_R + 1];
} WbotStatic;

typedef struct WbotNearZone {
    uint32_t key;
    uint32_t pad;
    uint64_t door_near_mask;
    uint64_t edge_near_mask;
} WbotNearZone;

typedef struct WbotEdgeSpan {
    uint32_t tile;
    uint32_t first;
    uint32_t count;
} WbotEdgeSpan;

typedef struct {
    uint8_t a, ge;
    uint16_t b;
    int32_t c;
} WbotQgoal;
enum { WBOT_QG_WEAR = 0xFD, WBOT_QG_END = 0xFE, WBOT_QG_NONE = 0xFF };

typedef struct {
    uint32_t tick;
    int32_t x, y;
    const char* what;
} WbotEvent;

#define WBOT_EVENTS 32
#define WBOT_DEPLETED 32

/* One bot's memory: the kind whose sites it walks this tick (its own, the fishing kind's while a thief forages food), walk goal with its
   shared field (NULL: Chebyshev distance to the goal), sites seen without their loc (depleted until), GE and cooking
   sub-steps, the tools held last tick and those a death left in the grave, the flight (where the npc fighting it was last seen, and
   when), stuck events. */
typedef struct {
    WbotKind kind, at;
    uint32_t t;
    const char* doing;
    int32_t ax, ay;
    int32_t gx, gy, gp, gr;
    const WbotField* f;
    int32_t lx, ly;
    uint32_t ld, still, doors_tried, best_d, since_best, depl_max;
    uint32_t depl_tile[WBOT_DEPLETED], depl_until[WBOT_DEPLETED];
    uint8_t cooking, selling, banked_kit, ge_wait, quest_start;
    uint32_t ge_resume;
    uint8_t held, grave_tools, grave_ticks, resting, foraging, fleeing, blind, inherited_ix;
    int32_t fx, fy;
    uint32_t cook_last, cook_raw, flee_hit, hp_rose;
    int32_t hp;
    uint32_t n_ev;
    WbotEvent ev[WBOT_EVENTS];
    const WbotField* walk_f;
    uint32_t walk_pos, walk_d0;
    uint16_t walk_c[WOBS_FAR_R];
    int8_t walk_dx[WOBS_FAR_R], walk_dy[WOBS_FAR_R];
    uint8_t walk_len, walk_valid;
    uint32_t qplan_qrev, qplan_irev, qplan_wrev, qplan_xrev, qplan_bused;
    uint64_t qplan_bval, qplan_own_mask;
    WbotQgoal qplan_g[WBOT_QCHAIN];
    int8_t qplan_qi, qplan_n, qplan_tr;
    uint8_t qplan_valid;
    uint8_t farm_i, aux_flag, aux_cnt;
    uint16_t hunt_nosnare;
} WbotState;

/* ---- obs view ---- */

typedef struct {
    int x, y, plane, modal, interact, route, used, run_on, run_pct, combat, hp, hp_base, delayed;
    int level[OSRS_SKILL_COUNT];
    uint16_t inv[WOBS_INV], weapon;
    uint32_t coins;
} WbotView;

static inline uint32_t wbot_rec_id(const uint8_t* r) { return (uint32_t)r[0] | (uint32_t)r[1] << 8; }

static inline uint16_t wbot_worn_obj(const uint8_t* obs, int slot) {
    uint32_t id = wbot_rec_id(obs + WOBS_WORN_AT + slot * WOBS_WORN_BYTES);
    return id ? (uint16_t)(id - 1) : OSRS_OBJ_NONE;
}

static inline uint32_t wbot_log_coins(uint8_t b) {
    static const double EXP2_8[8] = {
        1.0, 1.0905077326652577, 1.1892071150027210, 1.2968395546510096,
        1.4142135623730951, 1.5422108254079407, 1.6817928305074290, 1.8340080864093424,
    };
    return b ? (uint32_t)((double)(1ull << (b >> 3)) * EXP2_8[b & 7]) - 1u : 0u;
}

static inline void wbot_view(WbotView* v, const uint8_t* o) {
    v->x = WOBS_MAP_X0 + o[WOBS_SELF_X_COARSE] * 16 + (o[WOBS_SELF_X_FINE] >> 4);
    v->y = WOBS_MAP_Y0 + o[WOBS_SELF_Y_COARSE] * 64 + (o[WOBS_SELF_Y_FINE] >> 2);
    v->plane = o[WOBS_SELF_PLANE] / 64;
    uint8_t modal = o[WOBS_SELF_MODAL];
    v->modal = modal == WOBS_MODAL_OFFICE ? WORLD_MODAL_OFFICE :
               modal == WOBS_MODAL_GRAVE ? WORLD_MODAL_GRAVE : modal / WOBS_MODAL_SCALE;
    v->interact = o[WOBS_SELF_INTERACT] / 28;
    v->route = o[WOBS_SELF_ROUTE] / 10;
    v->used = o[WOBS_SELF_USED_SLOTS] / 9;
    v->run_on = o[WOBS_SELF_RUN_ON] != 0;
    v->delayed = o[WOBS_SELF_DELAY] != 0;
    v->run_pct = 100 - o[WOBS_SELF_RUN_MISSING] * 100 / 255;
    v->combat = o[WOBS_SELF_COMBAT] + 3;
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) v->level[s] = o[WOBS_SKILLS + WOBS_SKILL_BYTES * s] + (s == OSRS_SKILL_HITPOINTS ? 10 : 1);
    const uint8_t* hp = o + WOBS_SKILLS + WOBS_SKILL_BYTES * OSRS_SKILL_HITPOINTS;
    v->hp_base = v->level[OSRS_SKILL_HITPOINTS];
    v->hp = v->hp_base + hp[1] - hp[2];
    for (int i = 0; i < WOBS_INV; i++) {
        uint32_t id = wbot_rec_id(o + WOBS_INV_AT + i * WOBS_INV_BYTES);
        v->inv[i] = id ? (uint16_t)(id - 1) : OSRS_OBJ_NONE;
    }
    v->weapon = wbot_worn_obj(o, GEAR_SLOT_WEAPON);
    v->coins = wbot_log_coins(o[WOBS_SELF_LOG_COINS]);
}

static inline int wbot_count(const WbotView* v, uint16_t obj) {
    int n = 0;
    for (int i = 0; i < WOBS_INV; i++) n += v->inv[i] == obj;
    return n;
}

static inline int wbot_slot(const WbotView* v, uint16_t obj) {
    for (int i = 0; i < WOBS_INV; i++)
        if (v->inv[i] == obj) return i;
    return -1;
}

static inline int wbot_cheb(int ax, int ay, int bx, int by) {
    int dx = abs(ax - bx), dy = abs(ay - by);
    return dx > dy ? dx : dy;
}

/* ---- static knowledge ---- */

static inline uint16_t wbot_obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    fprintf(stderr, "world_bot: no obj named %s\n", name);
    abort();
}

static inline uint16_t wbot_row_out(const SkillRow* r) { return SKILL_IO[r->io_first + r->in_count].obj; }

static inline void wbot_mark_tools(WbotStatic* bs, const SkillRow* r, uint8_t flag) {
    for (int i = 0; i < r->tier_count; i++) {
        const SkillTier* t = &SKILL_TIERS[r->tier_first + i];
        if (!(t->cond & SKILL_TIER_TOOL)) continue;
        for (int k = SKILL_GROUP_OFF[t->group]; k < SKILL_GROUP_OFF[t->group + 1]; k++) bs->obj[SKILL_GROUP_OBJS[k]] |= flag;
    }
    for (int q = 0; q < r->req_count; q++) {
        uint16_t g = SKILL_REQS[r->req_first + q];
        for (int k = SKILL_GROUP_OFF[g]; k < SKILL_GROUP_OFF[g + 1]; k++) bs->obj[SKILL_GROUP_OBJS[k]] |= flag;
    }
}

static inline void wbot_site(WbotStatic* bs, uint32_t* cap, int x, int y, int plane, uint16_t aux, WsiteKind kind) {
    if (bs->n_sites == *cap) {
        *cap = *cap ? *cap * 2 : 4096;
        bs->sites = (Wsite*)realloc(bs->sites, *cap * sizeof(Wsite));
    }
    bs->sites[bs->n_sites++] = (Wsite){x, y, aux, (uint8_t)kind, 0, (uint8_t)plane};
}

static int wbot_cmp_u32(const void* a, const void* b) { return (*(const uint32_t*)a > *(const uint32_t*)b) - (*(const uint32_t*)a < *(const uint32_t*)b); }

static int wbot_cmp_edge(const void* a, const void* b) {
    const WbotEdge *x = (const WbotEdge*)a, *y = (const WbotEdge*)b;
    return (x->origin > y->origin) - (x->origin < y->origin);
}

static inline uint32_t wbot_tile_bloom(uint32_t t) { return (t * 0x9E3779B1u) >> 20; }

/** 1 when a closed door or gate stands on (x, y, plane). */
static inline int wbot_door_at(const WbotStatic* bs, int x, int y, int plane) {
    uint32_t t = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)plane);
    uint32_t bh = wbot_tile_bloom(t);
    if (!(bs->door_bloom[bh >> 6] >> (bh & 63) & 1)) return 0;
    uint32_t lo = 0, hi = bs->n_doors;
    const uint32_t* doors = bs->doors;
    while (lo < hi) {
        uint32_t m = (lo + hi) >> 1;
        if (doors[m] < t) lo = m + 1;
        else hi = m;
    }
    return lo < bs->n_doors && doors[lo] == t;
}

/** 1 when (x1, y1) is reachable from (x0, y0) on plane over world.bin steps (closed doors and gates are walls) inside their bounding box
    grown by 3 tiles; (x1, y1) within WOBS_FAR_R of (x0, y0). */
static inline int wbot_reaches(const WbotStatic* bs, int x0, int y0, int x1, int y1, int plane) {
    int cx = x0, cy = y0;
    while (cx != x1 || cy != y1) {
        int sx = (x1 > cx) - (x1 < cx), sy = (y1 > cy) - (y1 < cy);
        if (!(osrs_world_step(bs->s, (uint32_t)cx, (uint32_t)cy, (uint32_t)plane) & world_step_bit(sx, sy))) break;
        cx += sx, cy += sy;
    }
    if (cx == x1 && cy == y1) return 1;
    enum { R = 2 * WOBS_FAR_R + 7 };
    static const int8_t BDX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int8_t BDY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    uint8_t seen[R * R];
    uint16_t q[R * R];
    int bx = (x0 < x1 ? x0 : x1) - 3, by = (y0 < y1 ? y0 : y1) - 3, bw = abs(x1 - x0) + 7, bh = abs(y1 - y0) + 7, n = 0, h = 0;
    memset(seen, 0, (size_t)bw * (size_t)bh);
    int tx = x1 - bx, ty = y1 - by;
    q[n++] = (uint16_t)((x0 - bx) * bh + y0 - by), seen[q[0]] = 1;
    while (h < n) {
        int i = q[h++], lx = i / bh, ly = i % bh;
        uint8_t m = osrs_world_step(bs->s, (uint32_t)(bx + lx), (uint32_t)(by + ly), (uint32_t)plane);
        while (m) {
            int bit = __builtin_ctz(m);
            m &= (uint8_t)(m - 1);
            int nx = lx + BDX[bit], ny = ly + BDY[bit];
            if ((unsigned)nx >= (unsigned)bw || (unsigned)ny >= (unsigned)bh) continue;
            if (nx == tx && ny == ty) return 1;
            int j = nx * bh + ny;
            if (!seen[j]) seen[j] = 1, q[n++] = (uint16_t)j;
        }
    }
    return 0;
}

/** 1 when (x, y) is within the hunt reach of an aggressive spawn of at least half combat. */
static inline int wbot_danger(const WbotStatic* bs, int x, int y, int combat) {
    for (uint32_t i = 0; i < bs->n_aggro; i++)
        if (bs->aggro[i].pad * 2 >= combat && wbot_cheb(x, y, bs->aggro[i].x, bs->aggro[i].y) <= bs->aggro[i].aux) return 1;
    return 0;
}

/* ---- quests: the engine's quest graph ---- */

/* What an effect node must do for the quester. COMPLETE: move quest b on from progress c (a SET_VAR of its progress above c, an ADD_VAR or
   DELIVER into it, its COMPLETE). SET_VAR: var ref b to c (to at least c with ge). INV_ADD: obj b (c held), given or dropped for the
   taking. SPAWN_OWNED: npc b.
   WBOT_QG_WEAR: wear held obj b. WBOT_QG_END: the dialogue's end. */

static inline int wbot_ref_is(uint16_t r, OsrsQuestVarRef y) {
    OsrsQuestVarRef x = OSRS_QUEST_VAR_REFS[r];
    return x.varp == y.varp && x.lo == y.lo && x.hi == y.hi;
}

static inline int wbot_qmeets(const OsrsQuestNode* x, WbotQgoal g) {
    if (x->kind != OSRS_QN_EFFECT) return 0;
    if (g.a == OSRS_QE_COMPLETE) {
        OsrsQuestVarRef p = OSRS_QUEST_DEFS[g.b].progress;
        return (x->a == OSRS_QE_SET_VAR && wbot_ref_is(x->b, p) && x->c > g.c) || (x->a == OSRS_QE_ADD_VAR && wbot_ref_is(x->b, p) && x->c > 0) ||
               (x->a == OSRS_QE_DELIVER && wbot_ref_is((uint16_t)(x->c & 0xFFFF), p)) || (x->a == OSRS_QE_COMPLETE && x->b == g.b);
    }
    if (g.a == OSRS_QE_SET_VAR) return x->a == OSRS_QE_SET_VAR && wbot_ref_is(x->b, OSRS_QUEST_VAR_REFS[g.b]) && (g.ge ? x->c >= g.c : x->c == g.c);
    return (x->a == g.a || (g.a == OSRS_QE_INV_ADD && (x->a == OSRS_QE_DROP || x->a == OSRS_QE_DROP_AT))) && x->b == g.b;
}

/** 1 when var ref r is the progress of a quest outside WBOT_QUEST_LIST, which the quester never starts: it reads 0. */
static inline int wbot_ref_foreign(uint16_t r) {
    for (int q = 0; q < OSRS_QUEST_COUNT; q++) {
        if (!wbot_ref_is(r, OSRS_QUEST_DEFS[q].progress)) continue;
        int listed = 0;
        for (int k = 0; k < WBOT_QUESTS_ALL; k++) listed |= WBOT_QUEST_LIST[k] == q;
        if (!listed) return 1;
    }
    return 0;
}

static inline int wbot_qcond_cacheable(uint8_t a) {
    switch (a) {
        case OSRS_QC_HAS: case OSRS_QC_WORN: case OSRS_QC_VAR_EQ: case OSRS_QC_VAR_EQ_VAR:
        case OSRS_QC_VAR_GE_VAR: case OSRS_QC_VAR_GE: case OSRS_QC_STAT_GE: case OSRS_QC_WEIGHT_GE:
        case OSRS_QC_QP_GE: case OSRS_QC_SLOTS_GE: case OSRS_QC_COMBAT_GE: case OSRS_QC_STAT_SUM_GE:
        case OSRS_QC_CARRIES_NONE: case OSRS_QC_ARMOURED: case OSRS_QC_GLOVED: case OSRS_QC_USED:
        case OSRS_QC_OWNS: case OSRS_QC_AFFORD: case OSRS_QC_KILLED_BY_PLAYER: case OSRS_QC_EMPTY:
        case OSRS_QC_ARMED: case OSRS_QC_WIELDS_ONLY: case OSRS_QC_WORN_COUNT_GE:
            return 1;
        default:
            return 0;
    }
}

static OSRS_THREAD_LOCAL uint32_t wbot_qvis[OSRS_QUEST_NODE_COUNT], wbot_qgen;
static OSRS_THREAD_LOCAL uint16_t wbot_qpar[OSRS_QUEST_NODE_COUNT];
static OSRS_THREAD_LOCAL uint8_t wbot_qdyn;

/** The node meeting one of the ng goals g that the graph from entry reaches without passing node avoid (OSRS_QUEST_NODE_END for the
    dialogue's end, -1 for none), each node's parent on its path into wbot_qpar: through every menu option and, with w, the side of each
    branch the agent's state takes (world_quest_cond on target t); without w both sides, but a non-quester quest's progress reads 0; with w and relax both sides on a path with the
    fewest branches taken against the state. */
static inline int wbot_qreach(const World* w, uint32_t agent, const WorldTarget* t, uint16_t entry, uint16_t avoid, const WbotQgoal* g, int ng, int relax) {
    enum { Q = 2048 };
    uint32_t dq[Q];
    uint32_t head = 0, tail = 0;
    int end = 0;
    for (int k = 0; k < ng; k++) end |= g[k].a == WBOT_QG_END;
    wbot_qgen++;
    wbot_qvis[avoid] = wbot_qgen;
    dq[tail++] = entry;
    while (head != tail) {
        uint32_t e = dq[head++ % Q];
        uint16_t n = (uint16_t)e;
        if (n == OSRS_QUEST_NODE_END && end) return n;
        if (n == OSRS_QUEST_NODE_END || wbot_qvis[n] == wbot_qgen) continue;
        wbot_qvis[n] = wbot_qgen, wbot_qpar[n] = (uint16_t)(e >> 16);
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
        for (int k = 0; k < ng; k++)
            if (wbot_qmeets(x, g[k])) return n;
        if (tail - head + 8 > Q) world_abort("world_bot: quest graph search wider than its queue");
        uint32_t up = (uint32_t)n << 16;
        int side = 0;
        if (x->kind == OSRS_QN_BRANCH && w) {
            if (!wbot_qcond_cacheable(x->a)) wbot_qdyn = 1;
            side = world_quest_cond(w, agent, x, t) != 0;
        }
        if (x->kind == OSRS_QN_MENU)
            for (int k = 0; k < x->a; k++) dq[--head % Q] = OSRS_QUEST_OPTIONS[x->b + k].target | up;
        else if (x->kind == OSRS_QN_BRANCH && w && relax) dq[tail++ % Q] = (side ? x->next : x->alt) | up, dq[--head % Q] = (side ? x->alt : x->next) | up;
        else if (x->kind == OSRS_QN_BRANCH && w) dq[--head % Q] = (side ? x->alt : x->next) | up;
        else if (x->kind == OSRS_QN_BRANCH && (x->a == OSRS_QC_VAR_EQ || x->a == OSRS_QC_VAR_GE) && wbot_ref_foreign(x->b)) dq[--head % Q] = (x->c == 0 ? x->alt : x->next) | up;
        else if (x->kind == OSRS_QN_BRANCH) dq[--head % Q] = x->alt | up, dq[--head % Q] = x->next | up;
        else dq[--head % Q] = x->next | up;
    }
    return -1;
}

/** Minimum BFS hops from entry to a node meeting g under the agent's current state (0x7FFFFFFF when unreachable). */
static inline int wbot_qdist(const World* w, uint32_t agent, const WorldTarget* t, uint16_t entry, WbotQgoal g) {
    enum { Q = 2048 };
    uint32_t q[Q];
    uint32_t head = 0, tail = 0;
    int end = g.a == WBOT_QG_END;
    wbot_qgen++;
    q[tail++] = entry;
    while (head != tail) {
        uint32_t e = q[head++ % Q];
        uint16_t n = (uint16_t)e;
        int d = (int)(e >> 16);
        if (n == OSRS_QUEST_NODE_END) {
            if (end) return d;
            continue;
        }
        if (wbot_qvis[n] == wbot_qgen) continue;
        wbot_qvis[n] = wbot_qgen;
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
        if (wbot_qmeets(x, g)) return d;
        if (tail - head + 8 > Q) world_abort("world_bot: quest bfs wider than its queue");
        uint32_t nd = (uint32_t)(d + 1) << 16;
        if (x->kind == OSRS_QN_MENU)
            for (int k = 0; k < x->a; k++) q[tail++ % Q] = OSRS_QUEST_OPTIONS[x->b + k].target | nd;
        else if (x->kind == OSRS_QN_BRANCH) {
            int side = world_quest_cond(w, agent, x, t) != 0;
            q[tail++ % Q] = (side ? x->alt : x->next) | nd;
        } else
            q[tail++ % Q] = x->next | nd;
    }
    return 0x7FFFFFFF;
}

/** 1 when var ref r is a quest's progress. */
static inline int wbot_ref_progress(uint16_t r) {
    int p = 0;
    for (int q = 0; q < OSRS_QUEST_COUNT; q++) p |= wbot_ref_is(r, OSRS_QUEST_DEFS[q].progress);
    return p;
}

/** The goal lifting the first branch against the agent's state on the path wbot_qreach recorded from entry to node n: an obj it must hold
    or wear, a var it must set (not a quest's progress), WBOT_QG_NONE when that branch has none. */
static inline WbotQgoal wbot_qblocker(const World* w, uint32_t agent, const WorldTarget* t, uint16_t entry, uint16_t n) {
    WbotQgoal blk = {.a = WBOT_QG_NONE};
    for (uint16_t c = n; c != entry; c = wbot_qpar[c]) {
        const OsrsQuestNode* x = &OSRS_QUEST_NODES[wbot_qpar[c]];
        if (x->kind != OSRS_QN_BRANCH || x->alt == x->next || (world_quest_cond(w, agent, x, t) != 0) == (c == x->alt)) continue;
        int want = c == x->alt;
        blk = !want                               ? (WbotQgoal){.a = WBOT_QG_NONE}
              : x->a == OSRS_QC_HAS               ? (WbotQgoal){.a = OSRS_QE_INV_ADD, .b = x->b, .c = x->c}
              : x->a == OSRS_QC_WORN              ? (WbotQgoal){.a = WBOT_QG_WEAR, .b = x->b, .c = 1}
              : (x->a == OSRS_QC_VAR_EQ || x->a == OSRS_QC_VAR_GE) && !wbot_ref_progress(x->b) ? (WbotQgoal){.a = OSRS_QE_SET_VAR, .ge = x->a == OSRS_QC_VAR_GE, .b = x->b, .c = x->c}
                                                  : (WbotQgoal){.a = WBOT_QG_NONE};
    }
    return blk;
}

/** 1 when an npc spawn of type npc shows type (itself or a view of its multinpc). */
static inline int wbot_npc_shows(uint16_t npc, uint16_t type) {
    if (npc == type) return 1;
    for (int m = 0; m < (int)(sizeof(OSRS_QUEST_MULTIS) / sizeof(OSRS_QUEST_MULTIS[0])); m++) {
        const OsrsQuestMulti* x = &OSRS_QUEST_MULTIS[m];
        if (x->kind != OSRS_QUEST_MULTI_NPC || x->base != npc) continue;
        for (uint32_t j = 0; j < x->count; j++)
            if (OSRS_QUEST_MULTI_TYPES[x->first + j] == type) return 1;
    }
    return 0;
}

/** 1 when a placement of def may show the loc of cache id type: def, its shown view or a view of its quest multiloc. */
static inline int wbot_loc_shows(const OsrsWorldStatic* s, uint16_t def, uint16_t type) {
    uint32_t base = s->loc_def_cache_id[def];
    if (base == type || s->loc_def_cache_id[osrs_world_loc_shown(s, def)] == type) return 1;
    for (int m = 0; m < (int)(sizeof(OSRS_QUEST_MULTIS) / sizeof(OSRS_QUEST_MULTIS[0])); m++) {
        const OsrsQuestMulti* x = &OSRS_QUEST_MULTIS[m];
        if (x->kind != OSRS_QUEST_MULTI_LOC || x->base != base) continue;
        for (uint32_t j = 0; j < x->count; j++)
            if (OSRS_QUEST_MULTI_TYPES[x->first + j] == type) return 1;
    }
    return 0;
}

/** The chance per roll of drop table table (its sub-tables to depth 4) dropping obj: always rows 1, main rows their weight's share of
    each main roll, tertiary rows their own chance (pre-roll rows left out). */
static inline double wbot_drop_p(uint32_t table, uint16_t obj, int depth) {
    const OsrsDropTable* t = &OSRS_DROP_TABLES[table];
    double p = 0;
    for (uint32_t g = 0; g < 3; g++) {
        uint32_t first = g == 0 ? t->always_first : g == 1 ? t->main_first : t->tert_first, n = g == 0 ? t->always_n : g == 1 ? t->main_n : t->tert_n;
        for (uint32_t i = 0; i < n; i++) {
            const OsrsDropRow* r = &OSRS_DROP_ROWS[first + i];
            double q = g == 0 ? 1.0 : g == 1 ? (double)r->num / (double)t->main_total * t->main_rolls : (double)r->num / (double)r->den;
            if (r->kind == OSRS_DROP_ITEM && r->ref == obj) p += q;
            if (r->kind == OSRS_DROP_TABLE && depth < 4) p += q * wbot_drop_p(r->ref, obj, depth + 1);
        }
    }
    return p;
}

/** The quester doesn't train Slayer. An attack op alone doesn't mean it can wound the npc. */
static inline double wbot_kill_p(uint16_t npc, uint16_t obj) {
    if (!osrs_npc_has_def(npc)) return 0;
    uint32_t def = osrs_npc_def_index(npc);
    if (WORLD_SLAYER_DEF_LEVEL[def] > 1) return 0;
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[def];
    return d->drop_table != OSRS_DROP_TABLE_NONE && d->combat_level <= 10 && d->attack_op ? wbot_drop_p(d->drop_table, obj, 0) : 0;
}

/** Quest trigger x's target for the quester: an npc's static spawn nearest the Lumbridge spawn, else the tile a quest effect raises it on
    (*own 1); a loc's placement at the trigger's tile or nearest the Lumbridge spawn; a use on held objs held, tile 0. Tile
    OSRS_WORLD_NO_TILE for none. */
static inline WorldTarget wbot_qtarget(const OsrsWorldStatic* s, const OsrsQuestTrigger* x, uint8_t* own) {
    int npc = x->kind == OSRS_QT_OPNPC || x->kind == OSRS_QT_USE_ON_NPC || x->kind == OSRS_QT_KILL, gd = 1 << 30;
    *own = 0;
    if (x->kind == OSRS_QT_USE_ON_HELD) return (WorldTarget){.tile = 0, .type = x->type, .kind = (uint8_t)WORLD_TARGET_HELD};
    WorldTarget t = {.tile = OSRS_WORLD_NO_TILE, .type = x->type, .kind = (uint8_t)(npc ? WORLD_TARGET_NPC : WORLD_TARGET_LOC), .op = (uint8_t)(x->op & ~OSRS_QUEST_OP_AP)};
    for (uint32_t k = 0; npc && k < s->npc_spawn_count; k++) {
        const OsrsWorldNpcSpawn* sp = &s->npc_spawns[k];
        int d = wbot_cheb((int)osrs_world_tile_x(sp->tile), (int)osrs_world_tile_y(sp->tile) % 6400, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y);
        if (d < gd && wbot_npc_shows(sp->npc, x->type)) t.tile = sp->tile, gd = d;
    }
    for (uint32_t n = 0; npc && t.tile == OSRS_WORLD_NO_TILE && n < OSRS_QUEST_NODE_COUNT; n++)
        if (OSRS_QUEST_NODES[n].kind == OSRS_QN_EFFECT && OSRS_QUEST_NODES[n].a == OSRS_QE_SPAWN_OWNED && OSRS_QUEST_NODES[n].b == x->type)
            t.tile = (uint32_t)OSRS_QUEST_NODES[n].c, *own = 1;
    if (npc) return t;
    uint8_t* shows = (uint8_t*)malloc(s->loc_def_count);
    for (uint32_t d = 0; d < s->loc_def_count; d++) shows[d] = (uint8_t)wbot_loc_shows(s, (uint16_t)d, x->type);
    for (uint32_t i = 0; i < s->loc_count; i++) {
        uint32_t tile = world_zone_tile_packed(s, world_static_loc_zone(s, i), s->locs[i].tile);
        int d = wbot_cheb((int)osrs_world_tile_x(tile), (int)osrs_world_tile_y(tile) % 6400, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y);
        if (shows[s->locs[i].def] && (x->tile == OSRS_QUEST_ANY_TILE ? d < gd : tile == x->tile)) t.tile = tile, t.type = s->locs[i].def, gd = d;
    }
    free(shows);
    return t;
}

/** Listing permits an offer, not a purchase. */
static inline int wbot_ge_obj(uint16_t obj) { return wm_item_of_obj(obj) != WM_NO_ITEM; }

/** Adds g once to the goals of quest qi and records the count to keep. */
static inline void wbot_qwant(WbotStatic* bs, int qi, WbotQgoal* want, int* nw, WbotQgoal g) {
    if (g.a == OSRS_QE_INV_ADD && g.c > bs->qobj[qi][g.b]) bs->qobj[qi][g.b] = (uint8_t)(g.c < 255 ? g.c : 255);
    /* Common goods can be picked up, looted or ordered. Don't recursively enroll unrelated
       quests just because a branch of their dialogue also hands out that commodity. */
    if (g.a == OSRS_QE_INV_ADD && wbot_ge_obj(g.b)) return;
    for (int j = 0; j < *nw; j++)
        if (want[j].a == g.a && want[j].b == g.b) return;
    if (*nw == WBOT_QWANTS) world_abort("world_bot: more quest goals than WBOT_QWANTS");
    want[(*nw)++] = g;
}

/** Sites (banks on any plane, the rest of plane 0), doors and edges, and the per-shown-def and per-obj classes, from world.bin and the content
    indexes (ix, ox built once per process). */
/** 1 when every agent meets edge requirement r: none, or Agility 1 in each ORed run. */
static inline int wbot_req_free(uint16_t r) {
    int run = 0;
    for (uint32_t i = WORLD_ENV_REQ_FIRST[r]; i < WORLD_ENV_REQ_FIRST[r + 1]; i++) {
        const OsrsWorldReqTerm* t = &WORLD_ENV_REQ_TERM[i];
        run |= t->kind == OSRS_WORLD_REQ_SKILL && t->id == OSRS_SKILL_AGILITY && t->value <= 1;
        if (t->or_next) continue;
        if (!run) return 0;
        run = 0;
    }
    return 1;
}

/** The tiles beside loc i's footprint at (x, y, plane), corners excepted, steppable there, into out; their count. */
static inline uint32_t wbot_loc_sides(const OsrsWorldStatic* s, uint32_t i, int x, int y, int plane, uint32_t out[64]) {
    uint16_t d = s->locs[i].def;
    int sw = s->locs[i].shape_angle & 1 ? s->loc_defs[d].size_y : s->loc_defs[d].size_x, sh = s->locs[i].shape_angle & 1 ? s->loc_defs[d].size_x : s->loc_defs[d].size_y;
    uint32_t n = 0;
    for (int ax = x - 1; ax <= x + sw; ax++)
        for (int ay = y - 1; ay <= y + sh; ay++)
            if ((ax == x - 1 || ax == x + sw) != (ay == y - 1 || ay == y + sh) && osrs_world_step(s, (uint32_t)ax, (uint32_t)ay, (uint32_t)plane))
                out[n++] = osrs_world_pack_tile((uint32_t)ax, (uint32_t)ay, (uint32_t)plane);
    return n;
}

static inline void wbot_edge_add(WbotStatic* bs, uint32_t* cap, uint32_t origin, uint32_t dest, uint32_t loc, uint16_t shown, uint8_t op) {
    if (bs->n_edges == *cap) *cap = *cap ? *cap * 2 : 4096, bs->edges = (WbotEdge*)realloc(bs->edges, *cap * sizeof(WbotEdge));
    bs->edges[bs->n_edges++] = (WbotEdge){origin, dest, loc, shown, op, 0};
}

static inline WbotStatic* wbot_static_create(const OsrsWorldStatic* s, const WskIndex* ix, const WsoIndex* ox) {
    WbotStatic* bs = (WbotStatic*)calloc(1, sizeof(WbotStatic));
    bs->s = s;
    uint32_t nd = s->loc_def_count;
    bs->shown_out = (uint16_t*)malloc(nd * sizeof(uint16_t));
    bs->shown_fac = (uint16_t*)calloc(nd, sizeof(uint16_t));
    bs->shown_bank = (uint8_t*)calloc(nd, 1);
    bs->shown_door = (uint8_t*)calloc(nd, 1);
    for (uint32_t d = 0; d < nd; d++) bs->shown_out[d] = OSRS_OBJ_NONE;
    uint8_t* bank_def = (uint8_t*)calloc(nd, 1);
    for (uint32_t d = 0; d < nd; d++) {
        for (uint8_t op = 1; op <= WOBS_OPS && !bank_def[d]; op++) {
            const WeBinding* b = we_binding(WE_LOC_BINDINGS, WE_LOC_BINDING_COUNT, d, op);
            if (b && b->role == WE_ROLE_BANK) bank_def[d] = op;
        }
        uint16_t shown = osrs_world_loc_shown(s, (uint16_t)d);
        if (shown == WORLD_NONE16) continue;
        if (ix->def_gather[d] != WORLD_NONE16) bs->shown_out[shown] = wbot_row_out(&SKILL_ROWS[ix->def_gather[d]]);
        bs->shown_fac[shown] |= ix->def_facility[d];
        if (bank_def[d]) bs->shown_bank[shown] = bank_def[d];
        if (ox->def_door[d] != WORLD_NONE16 && SKILL_DOORS[ox->def_door[d]].state == SKILL_DOOR_CLOSED) bs->shown_door[shown] = 1;
    }
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++) {
        const OsrsConsumable* c = world_consumable((uint16_t)o);
        if (c && c->op == wobs_iop_with((uint16_t)o, WORLD_ENV_OBJ_VERB_EAT)) bs->obj[o] |= WBOT_OBJ_FOOD;
    }
    for (uint32_t row = 1; row < WORLD_ENV_NPC_ROWS; row++) {
        uint16_t npc = WORLD_ENV_NPC[row].npc;
        for (uint8_t op = 1; op <= WOBS_OPS; op++) {
            const SkillNpcOp* e = wsk_npc_op(npc, op);
            if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_PICKPOCKET)
                bs->pick_op[row] = op, bs->pick_level[row] = SKILL_ROWS[e->row].level, bs->pick_hit[row] = SKILL_THIEVE[SKILL_ROWS[e->row].aux].damage_max;
        }
        if (!osrs_npc_has_def(npc)) continue;
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[osrs_npc_def_index(npc)];
        bs->npc_combat[row] = (uint8_t)(d->combat_level > 255 ? 255 : d->combat_level);
        bs->attack_op[row] = d->attack_op;
        bs->kill[row] = d->combat_level <= 1 && d->attack_op && !(d->flags & OSRS_NPC_AGGRESSIVE) && !bs->pick_op[row];
    }
    bs->shrimp = wbot_obj_named("raw_shrimp"), bs->bones = wbot_obj_named("bones");
    bs->sand = wbot_obj_named("bucket_sand"), bs->soda = wbot_obj_named("soda_ash"), bs->glass = wbot_obj_named("molten_glass");
    bs->talisman = wbot_obj_named("air_talisman"), bs->pure = wbot_obj_named("blankrune_high"), bs->essence = wbot_obj_named("blankrune");
    bs->shears = wbot_obj_named("shears"), bs->wool = wbot_obj_named("wool"), bs->ball = wbot_obj_named("ball_of_wool");
    bs->beef = wbot_obj_named("raw_beef"), bs->burnt = wbot_obj_named("burnt_meat");
    bs->airrune = wbot_obj_named("airrune"), bs->mindrune = wbot_obj_named("mindrune"), bs->staff_air = wbot_obj_named("staff_of_air");
    bs->shortbow = wbot_obj_named("shortbow"), bs->bronze_arrow = wbot_obj_named("bronze_arrow");
    bs->rake = wbot_obj_named("rake"), bs->dibber = wbot_obj_named("dibber"), bs->spade = wbot_obj_named("spade"), bs->potato_seed = wbot_obj_named("potato_seed");
    bs->bird_snare = SKILL_TRAPS[0].obj, bs->shantay_pass = 1854, bs->waterskin4 = wbot_obj_named("water_skin4");
    bs->saw = wbot_obj_named("poh_saw"), bs->nails = 4819, bs->plank = WCN_PLANKS[0].plank;
    bs->grimy_guam = 199, bs->trout = wbot_obj_named("trout"), bs->mark_grace = SKILL_MARK_OF_GRACE_OBJ;
    bs->wind_strike_slot = 3;
    for (int k = 0; k < WOBS_SPELLS; k++)
        if (SKILL_BOOKS[0][k] != 0xFFFFu && SKILL_ROWS[SKILL_BOOKS[0][k]].kind == SKILL_ROW_SPELL && SKILL_ROWS[SKILL_BOOKS[0][k]].level == 1) {
            bs->wind_strike_slot = (uint8_t)k;
            break;
        }
    bs->trap_set_shown = osrs_world_loc_shown(s, ox->hunt->def[0][WHT_LOC_SET]);
    bs->trap_failed_shown = osrs_world_loc_shown(s, ox->hunt->def[0][WHT_LOC_FAILED]);
    bs->trap_caught_shown = osrs_world_loc_shown(s, ox->hunt->def[0][WHT_LOC_CAUGHT]);
    bs->con_portal_shown = bs->con_exit_shown = bs->shantay_gate_shown = WORLD_NONE16;
    for (int c = 0; c < 3; c++) bs->chair_shown[c] = WORLD_NONE16;
    for (uint32_t d = 0; d < nd; d++) {
        uint32_t cid = s->loc_def_cache_id[d];
        if (cid == WCN_LOC_PORTAL_RIMMINGTON) bs->con_portal_shown = osrs_world_loc_shown(s, (uint16_t)d);
        if (cid == WCN_LOC_EXIT_PORTAL) bs->con_exit_shown = osrs_world_loc_shown(s, (uint16_t)d);
        if (cid == 4515) bs->chair_shown[0] = osrs_world_loc_shown(s, (uint16_t)d);
        if (cid == 4516) bs->chair_shown[1] = osrs_world_loc_shown(s, (uint16_t)d);
        if (cid == 4517) bs->chair_shown[2] = osrs_world_loc_shown(s, (uint16_t)d);
    }
    static const struct { int32_t x, y; const char* name; } shop_spec[WBOT_SHOP_N] = {
        {3253, 3402, "Aubury's Rune Shop."},
        {3203, 3433, "Zaff's Superior Staffs!"},
        {3232, 3423, "Lowe's Archery Emporium"},
        {3038, 3292, "Sarah's Farming shop."},
        {3078, 3251, "Draynor Seed Market"},
        {3304, 3123, "Shantay Pass Shop"},
        {3443, 2902, "Nardah Hunter Shop."},
        {3302, 3492, "Construction supplies"},
    };
    for (int si = 0; si < WBOT_SHOP_N; si++) {
        uint16_t sid = WORLD_NONE16;
        for (uint32_t j = 0; j < WS_SHOP_COUNT; j++)
            if (!strcmp(WS_SHOP_NAMES[j], shop_spec[si].name)) { sid = (uint16_t)j; break; }
        if (sid == WORLD_NONE16) world_abort("world_bot: missing shop in WS_SHOP_NAMES");
        bs->shops[si] = (WbotShopPt){shop_spec[si].x, shop_spec[si].y, sid, NULL};
    }
    for (int c = 0; c < WBOT_COURSES; c++) {
        const SkillCourse* co = &SKILL_COURSES[c + 1];
        bs->courses[c].level = co->level;
        bs->courses[c].n = 0;
        for (int j = 0; j < co->row_count && bs->courses[c].n < 12; j++) {
            int r = co->row_first + j;
            for (uint32_t i = 0; i < SKILL_NODE_COUNT; i++) {
                if (SKILL_NODES[i].row != r) continue;
                uint32_t pl = SKILL_NODES[i].placement;
                uint32_t tile = world_zone_tile_packed(s, world_static_loc_zone(s, pl), s->locs[pl].tile);
                uint16_t def = s->locs[pl].def;
                bs->courses[c].s[bs->courses[c].n++] = (WbotObs){
                    (int32_t)osrs_world_tile_x(tile), (int32_t)osrs_world_tile_y(tile),
                    osrs_world_loc_shown(s, def), ox->def_obstacle_op[def], (uint8_t)osrs_world_tile_plane(tile)};
                break;
            }
        }
    }
    bs->turael_tile = osrs_world_pack_tile(2931, 3536, 0);
    bs->sarim_tile = osrs_world_pack_tile(3028, 3217, 0);
    bs->musa_tile = osrs_world_pack_tile(2954, 3146, 0);
    bs->shantay_gate_tile = osrs_world_pack_tile(3304, 3117, 0);
    bs->swift_tile = osrs_world_pack_tile(3439, 2794, 0);
    bs->warbler_tile = osrs_world_pack_tile(3404, 3148, 0);
    bs->estate_tile = osrs_world_pack_tile(3240, 3476, 0);
    bs->rimm_portal_tile = osrs_world_pack_tile(2951, 3222, 0);
    bs->tav_exit_tile = osrs_world_pack_tile(2884, 9798, 0);
    bs->alkharid_detour_tile = osrs_world_pack_tile(3272, 3328, 0);
    bs->tav_ladder_shown = osrs_world_loc_shown(s, osrs_world_def_of_cache_id(s, 17385));
    for (int pass = 0; pass < 2; pass++)
        for (uint32_t i = 0; i < ox->farm->patch_n && bs->n_farm < WBOT_FARM_MAX; i++) {
            const WfmPatchDef* pd = &ox->farm->patches[i];
            int cx = (pd->x0 + pd->x1) / 2, cy = (pd->y0 + pd->y1) / 2;
            int allot = pd->type == SKILL_PATCH_ALLOTMENT;
            if (pd->plane != 0 || (pass == 0 ? !allot : allot) || wbot_cheb(cx, cy, 3100, 3320) > 180) continue;
            bs->farm[bs->n_farm++] = (WbotPatch){cx, cy, osrs_world_loc_shown(s, pd->def), (uint8_t)allot, NULL};
        }
    const WorldSlayerMaster* tm = &WORLD_SLAYER_MASTERS[0];
    for (int i = 0; i < tm->count; i++) {
        uint8_t tid = WORLD_SLAYER_ASSIGNS[tm->first + i].task;
        if (tid >= WBOT_SLAYER_N) continue;
        if (tid == 2) {
            bs->slayer_tile[tid] = osrs_world_pack_tile(2879, 3161, 0), bs->slayer_cb[tid] = 3, bs->slayer_karamja[tid] = 1;
            continue;
        }
        if (tid == 4) {
            bs->slayer_tile[tid] = osrs_world_pack_tile(3180, 3292, 0), bs->slayer_cb[tid] = 1;
            continue;
        }
        if (tid == 13) {
            bs->slayer_tile[tid] = osrs_world_pack_tile(2907, 9818, 0), bs->slayer_cb[tid] = 19;
            continue;
        }
        if (tid == 15) {
            bs->slayer_tile[tid] = osrs_world_pack_tile(1870, 5235, 0), bs->slayer_cb[tid] = 12;
            continue;
        }
        if (tid == 22) {
            bs->slayer_tile[tid] = osrs_world_pack_tile(3116, 3524, 0), bs->slayer_cb[tid] = 22;
            continue;
        }
        int best_surf = -1, best_cb = 999, best_d = 99999;
        uint32_t bt = 0;
        for (uint32_t j = 0; j < s->npc_spawn_count; j++) {
            uint16_t npc = s->npc_spawns[j].npc;
            if (!osrs_npc_has_def(npc)) continue;
            uint32_t def = osrs_npc_def_index(npc);
            if (!world_slayer_member(tid, def)) continue;
            const OsrsNpcDef* d = &OSRS_NPC_DEFS[def];
            if (!d->attack_op) continue;
            uint32_t tile = s->npc_spawns[j].tile;
            int x = (int)osrs_world_tile_x(tile), y = (int)osrs_world_tile_y(tile), p = (int)osrs_world_tile_plane(tile);
            if (p != 0 || !osrs_world_step(s, (uint32_t)x, (uint32_t)y, 0)) continue;
            if (x >= 3203 && x <= 3220 && y >= 3205 && y <= 3230) continue;
            if (x >= 3090 && x <= 3128 && y >= 3353 && y <= 3376) continue;
            if (x < 2965 && y <= 3210 && y >= 2880) continue;
            if (x >= 2920 && x <= 2945 && y >= 3245 && y <= 3270) continue;
            if (x >= 2800 && x <= 2885 && y >= 3230 && y <= 3395) continue;
            if (!osrs_world_step(s, (uint32_t)(x - 1), (uint32_t)y, 0) || !osrs_world_step(s, (uint32_t)(x + 1), (uint32_t)y, 0) ||
                !osrs_world_step(s, (uint32_t)x, (uint32_t)(y - 1), 0) || !osrs_world_step(s, (uint32_t)x, (uint32_t)(y + 1), 0))
                continue;
            int surf = y < 4500;
            if (!surf && !(x >= 3070 && x <= 3150 && y >= 9850 && y <= 9920)) continue;
            if (surf && (x < 2850 || x > 3380 || (osrs_world_area(s, (uint32_t)x, (uint32_t)y, 0) & OSRS_WORLD_AREA_WILDERNESS))) continue;
            int ay = y >= 6400 ? y - 6400 : y;
            int dd = wbot_cheb(x, ay, 3120, 3380);
            if (dd > 320) continue;
            if (surf) {
                int peers = 0;
                for (uint32_t k = 0; k < s->npc_spawn_count && peers < 2; k++)
                    peers += s->npc_spawns[k].npc == npc && wbot_cheb((int)osrs_world_tile_x(s->npc_spawns[k].tile), (int)osrs_world_tile_y(s->npc_spawns[k].tile), x, y) <= 16;
                if (peers < 2) continue;
            }
            if (surf > best_surf || (surf == best_surf && (d->combat_level < best_cb || (d->combat_level == best_cb && dd < best_d))))
                best_surf = surf, best_cb = d->combat_level, best_d = dd, bt = tile;
        }
        if (bt) bs->slayer_tile[tid] = bt, bs->slayer_cb[tid] = (uint8_t)(best_cb > 255 ? 255 : best_cb);
    }
    const SkillRuins* ru = NULL;
    for (size_t i = 0; i < sizeof(SKILL_RUINS) / sizeof(SKILL_RUINS[0]); i++)
        if (SKILL_RUINS[i].talisman == bs->talisman) ru = &SKILL_RUINS[i];
    bs->ruins_shown = bs->altar_shown = bs->portal_shown = WORLD_NONE16;
    for (uint32_t d = 0; d < nd; d++) {
        if (s->loc_def_cache_id[d] == ru->ruins_loc) bs->ruins_shown = osrs_world_loc_shown(s, (uint16_t)d);
        if (s->loc_def_cache_id[d] == ru->portal_loc) bs->portal_shown = osrs_world_loc_shown(s, (uint16_t)d);
        if (ox->def_rc[d * WSO_RC_ROWS] != WORLD_NONE16 && wbot_row_out(&SKILL_ROWS[ox->def_rc[d * WSO_RC_ROWS]]) == wbot_obj_named("airrune"))
            bs->altar_shown = osrs_world_loc_shown(s, (uint16_t)d);
    }
    if (bs->ruins_shown == WORLD_NONE16 || bs->altar_shown == WORLD_NONE16 || bs->portal_shown == WORLD_NONE16) world_abort("world_bot: no air ruins, altar or portal");
    uint16_t logs = wbot_obj_named("logs");
    bs->tree_out[0] = wbot_obj_named("willow_logs"), bs->tree_out[1] = wbot_obj_named("oak_logs"), bs->tree_out[2] = logs;
    for (uint32_t r = 0; r < SKILL_ROW_COUNT; r++) {
        const SkillRow* row = &SKILL_ROWS[r];
        if (row->kind == SKILL_ROW_PRODUCE && row->skill == OSRS_SKILL_COOKING && (row->facility_mask & SKILL_FACILITY_FIRE))
            for (int i = 0; i < row->in_count; i++) bs->obj[SKILL_IO[row->io_first + i].obj] |= WBOT_OBJ_COOKABLE;
        if (row->kind == SKILL_ROW_PRODUCE && row->skill == OSRS_SKILL_SMITHING && (row->facility_mask & SKILL_FACILITY_FURNACE) && row->level == 1 &&
            row->in_count == 2)
            bs->copper = SKILL_IO[row->io_first].obj, bs->tin = SKILL_IO[row->io_first + 1].obj, bs->bar = wbot_row_out(row);
        if (row->kind == SKILL_ROW_GATHER_LOC && wbot_row_out(row) == logs) {
            wbot_mark_tools(bs, row, WBOT_OBJ_AXE);
            for (int i = 0; i < row->tier_count && bs->n_axe < 16; i++) {
                const SkillTier* t = &SKILL_TIERS[row->tier_first + i];
                if (!(t->cond & SKILL_TIER_TOOL)) continue;
                bs->axe_obj[bs->n_axe] = SKILL_GROUP_OBJS[SKILL_GROUP_OFF[t->group]];
                bs->axe_level[bs->n_axe++] = t->level;
            }
        }
        if (row->kind == SKILL_ROW_GATHER_LOC && row->skill == OSRS_SKILL_MINING) wbot_mark_tools(bs, row, WBOT_OBJ_PICKAXE);
        if (row->kind == SKILL_ROW_PRODUCE && row->skill == OSRS_SKILL_SMITHING && (row->facility_mask & SKILL_FACILITY_ANVIL)) wbot_mark_tools(bs, row, WBOT_OBJ_HAMMER);
        for (int t = 0; t < 3; t++) {
            if (row->kind == SKILL_ROW_GATHER_LOC && wbot_row_out(row) == bs->tree_out[t]) bs->tree_level[t] = row->level;
            if (SKILL_IO[row->io_first].obj != bs->tree_out[t]) continue;
            if (row->kind == SKILL_ROW_FIREMAKING) bs->tree_fire[t] = row->level, wbot_mark_tools(bs, row, WBOT_OBJ_TINDERBOX);
            if (row->kind == SKILL_ROW_PRODUCE && row->skill == OSRS_SKILL_FLETCHING && row->in_count == 1 && row->req_count &&
                (!bs->tree_fletch[t] || row->level < bs->tree_fletch[t]))
                bs->tree_fletch[t] = row->level, wbot_mark_tools(bs, row, WBOT_OBJ_KNIFE);
        }
        if (row->kind == SKILL_ROW_GATHER_NPC && wbot_row_out(row) == bs->shrimp) wbot_mark_tools(bs, row, WBOT_OBJ_NET);
    }
    if (bs->bar == 0 || !bs->n_axe) world_abort("world_bot: no bronze bar furnace row or no axe tiers");
    for (int t = 0; t < 3; t++)
        if (!bs->tree_fire[t] || !bs->tree_fletch[t]) world_abort("world_bot: a tree's logs have no firemaking or knife fletching row");
    uint32_t cap = 0, aggro_cap = 0, door_cap = 0, edge_cap = 0;
    for (uint32_t i = 0; i < s->loc_count; i++) {
        uint32_t t = world_zone_tile_packed(s, world_static_loc_zone(s, i), s->locs[i].tile);
        int x = (int)osrs_world_tile_x(t), y = (int)osrs_world_tile_y(t), plane = (int)osrs_world_tile_plane(t);
        uint16_t d = s->locs[i].def, fac = ix->def_facility[d];
        uint32_t side[64];
        if (ox->def_door[d] != WORLD_NONE16 && SKILL_DOORS[ox->def_door[d]].state == SKILL_DOOR_CLOSED) {
            if (bs->n_doors == door_cap) door_cap = door_cap ? door_cap * 2 : 1024, bs->doors = (uint32_t*)realloc(bs->doors, door_cap * sizeof(uint32_t));
            bs->doors[bs->n_doors++] = t;
        }
        if (s->loc_def_cache_id[d] == 2143 && plane == 0 && x == 2889 && y == 9831) {
            uint16_t shown = osrs_world_loc_shown(s, d);
            uint32_t w_tile = osrs_world_pack_tile(2888, 9831, 0);
            if (shown != WORLD_NONE16) {
                wbot_edge_add(bs, &edge_cap, w_tile, t, t, shown, 1);
                wbot_edge_add(bs, &edge_cap, t, w_tile, t, shown, 1);
            }
        }
        for (uint32_t e = s->locs[i].edge_first; e < (uint32_t)s->locs[i].edge_first + s->locs[i].edge_count; e++) {
            const OsrsWorldEdge* g = &s->edges[e];
            if ((g->source != OSRS_WORLD_EDGE_TRANSPORTS && g->source != OSRS_WORLD_EDGE_GENERIC_CLIMB_UP && g->source != OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN &&
                 g->source != OSRS_WORLD_EDGE_AGILITY_SHORTCUTS) ||
                !wbot_req_free(g->req) || g->dest == OSRS_WORLD_NO_TILE)
                continue;
            uint16_t shown = osrs_world_loc_shown(s, d);
            uint8_t op = 1;
            while (shown != WORLD_NONE16 && op <= WOBS_OPS && s->loc_defs[shown].op[op - 1] != g->op) op++;
            if (shown == WORLD_NONE16 || op > WOBS_OPS) continue;
            for (uint8_t o = 1; o <= WOBS_OPS; o++)
                if (s->loc_defs[shown].op[o - 1] && !strncmp(osrs_world_op_name(s, s->loc_defs[shown].op[o - 1]), "Pay-toll", 8)) op = o;
            if (g->source != OSRS_WORLD_EDGE_GENERIC_CLIMB_UP && g->source != OSRS_WORLD_EDGE_GENERIC_CLIMB_DOWN) {
                wbot_edge_add(bs, &edge_cap, g->origin, g->dest, t, shown, op);
                continue;
            }
            uint32_t dp = osrs_world_tile_plane(g->dest);
            for (uint32_t k = 0, m = wbot_loc_sides(s, i, x, y, plane, side); k < m; k++) {
                uint32_t sx = osrs_world_tile_x(side[k]), sy = osrs_world_tile_y(side[k]);
                if (osrs_world_step(s, sx, sy, dp)) wbot_edge_add(bs, &edge_cap, side[k], osrs_world_pack_tile(sx, sy, dp), t, shown, op);
            }
        }
        for (uint8_t op = 1; op <= WOBS_OPS; op++) {
            uint32_t dest = wso_portal_exit(s, ox, d, op, 0);
            uint16_t shown = osrs_world_loc_shown(s, d);
            if (dest == OSRS_WORLD_NO_TILE || shown == WORLD_NONE16 || !s->loc_defs[shown].op[op - 1]) continue;
            for (uint32_t k = 0, m = wbot_loc_sides(s, i, x, y, plane, side); k < m; k++) wbot_edge_add(bs, &edge_cap, side[k], dest, t, shown, op);
            bs->portals = (uint32_t*)realloc(bs->portals, sizeof(uint32_t) * (bs->n_portals + 1));
            bs->portals[bs->n_portals++] = t;
        }
        if (bank_def[d]) wbot_site(bs, &cap, x, y, plane, 0, WSITE_BANK);
        if (fac & SKILL_FACILITY_SPINNING_WHEEL) wbot_site(bs, &cap, x, y, plane, 0, WSITE_WHEEL);
        if (plane) continue;
        if (osrs_world_loc_shown(s, d) == bs->ruins_shown) wbot_site(bs, &cap, x, y, 0, 0, WSITE_RUINS);
        if (ix->def_gather[d] != WORLD_NONE16) {
            const SkillRow* row = &SKILL_ROWS[ix->def_gather[d]];
            wbot_site(bs, &cap, x, y, 0, wbot_row_out(row), row->skill == OSRS_SKILL_MINING ? WSITE_ROCK : WSITE_TREE);
        }
        if (fac & SKILL_FACILITY_FURNACE) wbot_site(bs, &cap, x, y, 0, 0, WSITE_FURNACE);
        if ((fac & (SKILL_FACILITY_FIRE | SKILL_FACILITY_RANGE)) && !(fac & SKILL_FACILITY_RANGE_LUMBRIDGE)) wbot_site(bs, &cap, x, y, 0, 0, WSITE_COOK);
        if (fac & SKILL_FACILITY_ANVIL) wbot_site(bs, &cap, x, y, 0, 0, WSITE_ANVIL);
    }
    for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
        int x = (int)osrs_world_tile_x(sp->tile), y = (int)osrs_world_tile_y(sp->tile), plane = (int)osrs_world_tile_plane(sp->tile);
        for (uint8_t op = 1; op <= WOBS_OPS && plane; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, op);
            if (b && b->role == WE_ROLE_BANK) wbot_site(bs, &cap, x, y, plane, 0, WSITE_BANK);
        }
        if (plane) continue;
        if (wso_shear_row(sp->npc) >= 0) wbot_site(bs, &cap, x, y, 0, 0, WSITE_SHEEP);
        const OsrsNpcDef* nd = osrs_npc_has_def(sp->npc) ? &OSRS_NPC_DEFS[osrs_npc_def_index(sp->npc)] : NULL;
        if (nd && (nd->flags & OSRS_NPC_AGGRESSIVE)) {
            if (bs->n_aggro == aggro_cap) aggro_cap = aggro_cap ? aggro_cap * 2 : 1024, bs->aggro = (Wsite*)realloc(bs->aggro, aggro_cap * sizeof(Wsite));
            bs->aggro[bs->n_aggro++] = (Wsite){x, y, (uint16_t)(nd->hunt_range + 2 + sp->wander), 0, (uint8_t)(nd->combat_level > 255 ? 255 : nd->combat_level)};
        }
        for (uint8_t op = 1; op <= WOBS_OPS; op++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, op);
            if (b && b->role == WE_ROLE_BANK) wbot_site(bs, &cap, x, y, 0, 0, WSITE_BANK);
            if (b && b->role == WE_ROLE_EXCHANGE) wbot_site(bs, &cap, x, y, 0, 0, WSITE_GE);
            if (b && b->role == WE_ROLE_SHOP && (WS_SHOPS[b->shop].flags & WS_SHOP_GENERAL)) wbot_site(bs, &cap, x, y, 0, 0, WSITE_GENERAL);
            if (b && b->role == WE_ROLE_SHOP)
                for (uint32_t r = WS_SHOPS[b->shop].first_row; r < WS_SHOPS[b->shop].first_row + WS_SHOPS[b->shop].n_rows; r++)
                    for (int t = 0; t < WBOT_TOOLS; t++) {
                        WbotSeller* o = &bs->seller[t];
                        uint32_t price = ws_row_buy_price(&WS_ROWS[r], WS_ROWS[r].stock);
                        int d = wbot_cheb(x, y, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y), od = wbot_cheb(o->x, o->y, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y);
                        if ((bs->obj[WS_ROWS[r].obj] & 2 << t) && (!o->price || d < od || (d == od && price < o->price)))
                            *o = (WbotSeller){x, y, b->shop, WS_ROWS[r].obj, price, NULL};
                    }
            const SkillNpcOp* e = wsk_npc_op(sp->npc, op);
            if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_GATHER_NPC) {
                for (int k = 0; k < e->count; k++)
                    if (wbot_row_out(&SKILL_ROWS[e->row + k]) == bs->shrimp) wbot_site(bs, &cap, x, y, 0, sp->npc, WSITE_SPOT);
            }
            uint32_t row = WORLD_ENV_NPC_ROW_OF_ID[sp->npc];
            if (op == 1 && bs->kill[row]) wbot_site(bs, &cap, x, y, 0, sp->npc, WSITE_KILL);
            if (op == 1 && bs->attack_op[row] && bs->npc_combat[row] >= 2) {
                wbot_site(bs, &cap, x, y, 0, sp->npc, WSITE_FIGHT);
                bs->sites[bs->n_sites - 1].pad = bs->npc_combat[row];
            }
            if (e && SKILL_ROWS[e->row].kind == SKILL_ROW_PICKPOCKET) {
                wbot_site(bs, &cap, x, y, 0, sp->npc, WSITE_PICK);
                bs->sites[bs->n_sites - 1].pad = SKILL_ROWS[e->row].level;
            }
        }
    }
    free(bank_def);
    for (int m = 0; m < (int)(sizeof(OSRS_QUEST_MULTIS) / sizeof(OSRS_QUEST_MULTIS[0])); m++) {
        const OsrsQuestMulti* x = &OSRS_QUEST_MULTIS[m];
        if (x->kind == OSRS_QUEST_MULTI_NPC && x->base < WORLD_ENV_NPC_ID_LIMIT && WORLD_ENV_NPC_ROW_OF_ID[x->base])
            bs->npc_is_multi[WORLD_ENV_NPC_ROW_OF_ID[x->base]] = 1;
    }
    qsort(bs->doors, bs->n_doors, sizeof(uint32_t), wbot_cmp_u32);
    qsort(bs->edges, bs->n_edges, sizeof(WbotEdge), wbot_cmp_edge);
    {
        uint32_t nz_cap = 256u, nz_used = 0u;
        bs->near_zones = (WbotNearZone*)malloc((size_t)nz_cap * sizeof(WbotNearZone));
        if (!bs->near_zones) world_abort("world_bot: near_zones alloc failed");
        for (uint32_t k = 0; k < nz_cap; k++) bs->near_zones[k].key = 0xFFFFFFFFu;
        bs->near_zone_mask = nz_cap - 1u;
#define WBOT_NZ_SET(px, py, pp, is_edge)                                                                                                  \
    do {                                                                                                                                  \
        uint32_t _x = (uint32_t)(px), _y = (uint32_t)(py), _p = (uint32_t)(pp);                                                           \
        uint32_t _key = (_p << 24) | ((_x >> 3) << 12) | (_y >> 3);                                                                       \
        uint64_t _bit = 1ull << (((_y & 7u) << 3) | (_x & 7u));                                                                           \
        if (nz_used * 2u >= nz_cap) {                                                                                                     \
            uint32_t _nc = nz_cap * 2u, _nm = _nc - 1u;                                                                                   \
            WbotNearZone* _nt = (WbotNearZone*)malloc((size_t)_nc * sizeof(WbotNearZone));                                                \
            if (!_nt) world_abort("world_bot: near_zones grow failed");                                                                   \
            for (uint32_t _k = 0; _k < _nc; _k++) _nt[_k].key = 0xFFFFFFFFu;                                                              \
            for (uint32_t _k = 0; _k < nz_cap; _k++) {                                                                                    \
                if (bs->near_zones[_k].key == 0xFFFFFFFFu) continue;                                                                      \
                uint32_t _s = ((bs->near_zones[_k].key ^ (bs->near_zones[_k].key >> 16)) * 0x9E3779B1u) & _nm;                            \
                while (_nt[_s].key != 0xFFFFFFFFu) _s = (_s + 1u) & _nm;                                                                  \
                _nt[_s] = bs->near_zones[_k];                                                                                             \
            }                                                                                                                             \
            free(bs->near_zones);                                                                                                         \
            bs->near_zones = _nt;                                                                                                         \
            nz_cap = _nc;                                                                                                                 \
            bs->near_zone_mask = _nm;                                                                                                     \
        }                                                                                                                                 \
        uint32_t _slot = ((_key ^ (_key >> 16)) * 0x9E3779B1u) & bs->near_zone_mask;                                                      \
        while (bs->near_zones[_slot].key != 0xFFFFFFFFu && bs->near_zones[_slot].key != _key) _slot = (_slot + 1u) & bs->near_zone_mask;  \
        if (bs->near_zones[_slot].key == 0xFFFFFFFFu) {                                                                                   \
            bs->near_zones[_slot].key = _key;                                                                                             \
            bs->near_zones[_slot].pad = 0;                                                                                                \
            bs->near_zones[_slot].door_near_mask = 0;                                                                                     \
            bs->near_zones[_slot].edge_near_mask = 0;                                                                                     \
            nz_used++;                                                                                                                    \
        }                                                                                                                                 \
        if (is_edge) bs->near_zones[_slot].edge_near_mask |= _bit;                                                                        \
        else bs->near_zones[_slot].door_near_mask |= _bit;                                                                                \
    } while (0)
        for (uint32_t i = 0; i < bs->n_doors; i++) {
            uint32_t dt = bs->doors[i];
            uint32_t bh = wbot_tile_bloom(dt);
            bs->door_bloom[bh >> 6] |= 1ull << (bh & 63);
            int dx0 = (int)osrs_world_tile_x(dt), dy0 = (int)osrs_world_tile_y(dt), dp0 = (int)osrs_world_tile_plane(dt);
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    WBOT_NZ_SET(dx0 + dx, dy0 + dy, dp0, 0);
        }
        for (uint32_t i = 0; i < bs->n_edges; i++) {
            uint32_t ot = bs->edges[i].origin;
            int ox = (int)osrs_world_tile_x(ot), oy = (int)osrs_world_tile_y(ot), op = (int)osrs_world_tile_plane(ot);
            if (op == 0 && ox == 3303 && oy == 3115) bs->shantay_gate_shown = bs->edges[i].shown;
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    WBOT_NZ_SET(ox + dx, oy + dy, op, 1);
        }
#undef WBOT_NZ_SET
        uint32_t n_orig = 0;
        for (uint32_t i = 0; i < bs->n_edges; ) {
            uint32_t ot = bs->edges[i].origin;
            n_orig++;
            while (i < bs->n_edges && bs->edges[i].origin == ot) i++;
        }
        uint32_t es_cap = 16u;
        while (es_cap < n_orig * 2u) es_cap *= 2u;
        bs->edge_spans = (WbotEdgeSpan*)malloc((size_t)es_cap * sizeof(WbotEdgeSpan));
        if (!bs->edge_spans) world_abort("world_bot: edge_spans alloc failed");
        for (uint32_t k = 0; k < es_cap; k++) bs->edge_spans[k].tile = 0xFFFFFFFFu, bs->edge_spans[k].first = 0, bs->edge_spans[k].count = 0;
        bs->edge_span_mask = es_cap - 1u;
        for (uint32_t i = 0; i < bs->n_edges; ) {
            uint32_t ot = bs->edges[i].origin, first = i;
            while (i < bs->n_edges && bs->edges[i].origin == ot) i++;
            uint32_t slot = ((ot ^ (ot >> 16)) * 0x9E3779B1u) & bs->edge_span_mask;
            while (bs->edge_spans[slot].tile != 0xFFFFFFFFu) slot = (slot + 1u) & bs->edge_span_mask;
            bs->edge_spans[slot].tile = ot;
            bs->edge_spans[slot].first = first;
            bs->edge_spans[slot].count = i - first;
        }
    }
    for (int dx = -WOBS_GRID_R; dx <= WOBS_GRID_R; dx++)
        for (int dy = -WOBS_GRID_R; dy <= WOBS_GRID_R; dy++)
            bs->far_class[dx + WOBS_FAR_R][dy + WOBS_FAR_R] = (uint16_t)(WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R);
    for (int f = 0; f < WOBS_FAR; f++) {
        int dx = WORLD_ENV_FAR[f][0], dy = WORLD_ENV_FAR[f][1];
        if (!bs->far_class[dx + WOBS_FAR_R][dy + WOBS_FAR_R]) bs->far_class[dx + WOBS_FAR_R][dy + WOBS_FAR_R] = (uint16_t)(WACT_FAR + f);
    }
    for (int t = 0; t < WBOT_TOOLS; t++)
        if (!bs->seller[t].price) world_abort("world_bot: no shop sells a tool");
    for (int kind = 0; kind < WBOT_KINDS; kind++) {
        int ax = WBOT_WORK[kind][0], ay = WBOT_WORK[kind][1], sx = WBOT_SERVICE[kind][0], sy = WBOT_SERVICE[kind][1];
        for (uint32_t i = 0; i < bs->n_sites; i++) {
            const Wsite* s = &bs->sites[i];
            if (!(WBOT_SITES[kind] >> s->kind & 1)) continue;
            int keep = s->kind <= WSITE_FIGHT && wbot_cheb(s->x, s->y, ax, ay) <= WBOT_WORK[kind][2] && (s->kind == WSITE_FIGHT || !wbot_danger(bs, s->x, s->y, 3));
            if (keep && s->kind == WSITE_FIGHT) {
                int peers = 0;
                for (uint32_t j = 0; j < bs->n_sites && peers < 2; j++)
                    peers += bs->sites[j].kind == WSITE_FIGHT && bs->sites[j].pad == s->pad && wbot_cheb(bs->sites[j].x, bs->sites[j].y, s->x, s->y) <= 16;
                keep = peers >= 2;
            }
            for (uint32_t j = 0; j < bs->n_work[kind] && keep && s->kind == WSITE_FIGHT; j++)
                keep = bs->work[kind][j].pad != s->pad || wbot_cheb(bs->work[kind][j].x, bs->work[kind][j].y, s->x, s->y) > 8;
            if (keep) {
                if (bs->n_work[kind] == WBOT_WORK_SITES) world_abort("world_bot: more gather sites than WBOT_WORK_SITES");
                bs->work[kind][bs->n_work[kind]++] = *s;
            }
            const Wsite* o = bs->service[kind][s->kind];
            if (s->kind > WSITE_FIGHT && (!o || wbot_cheb(s->x, s->y, sx, sy) < wbot_cheb(o->x, o->y, sx, sy))) bs->service[kind][s->kind] = s;
        }
    }
    for (int lvl = 0; lvl < 256; lvl++) {
        uint8_t want = 0;
        for (uint32_t i = 0; i < bs->n_work[WBOT_THIEVE]; i++)
            if (bs->work[WBOT_THIEVE][i].pad <= lvl && bs->work[WBOT_THIEVE][i].pad > want) want = bs->work[WBOT_THIEVE][i].pad;
        bs->thieve_want[lvl] = want;
    }
    for (int cb = 0; cb < 260; cb++) {
        uint8_t want = 2;
        for (uint32_t i = 0; i < bs->n_work[WBOT_COMBAT]; i++)
            if (bs->work[WBOT_COMBAT][i].pad * 4 <= cb * 3 && bs->work[WBOT_COMBAT][i].pad > want) want = bs->work[WBOT_COMBAT][i].pad;
        bs->combat_want[cb] = want;
    }
    for (int qi = 0; qi < WBOT_QUESTS_ALL; qi++) {
        WbotQgoal want[WBOT_QWANTS] = {{.a = OSRS_QE_COMPLETE, .b = WBOT_QUEST_LIST[qi]}};
        int nw = 1;
        for (int round = 0; round < 4; round++) {
            int had = bs->n_qtrig[qi];
            for (uint16_t i = 0; i < OSRS_QUEST_TRIGGER_COUNT; i++) {
                const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[i];
                int in = tr->kind != OSRS_QT_OPNPC && tr->kind != OSRS_QT_OPLOC && tr->kind != OSRS_QT_USE_ON_NPC && tr->kind != OSRS_QT_USE_ON_LOC &&
                         tr->kind != OSRS_QT_USE_ON_HELD && tr->kind != OSRS_QT_KILL;
                for (int k = 0; k < bs->n_qtrig[qi]; k++) in |= bs->qtrig[qi][k] == i;
                if (in || wbot_qreach(NULL, 0, NULL, tr->entry, OSRS_QUEST_NODE_END, want, nw, 0) < 0) continue;
                uint8_t own;
                WorldTarget t = wbot_qtarget(s, tr, &own);
                if (t.tile == OSRS_WORLD_NO_TILE) continue;
                if (bs->n_qtrig[qi] == WBOT_QUEST_TRIGGERS) world_abort("world_bot: more quest triggers than WBOT_QUEST_TRIGGERS");
                bs->qtrig[qi][bs->n_qtrig[qi]] = i, bs->qt[qi][bs->n_qtrig[qi]] = t, bs->qown[qi][bs->n_qtrig[qi]++] = own;
            }
            if (bs->n_qtrig[qi] == had) break;
            for (int k = had; k < bs->n_qtrig[qi]; k++) {
                const OsrsQuestTrigger* tr = &OSRS_QUEST_TRIGGERS[bs->qtrig[qi][k]];
                if (bs->qown[qi][k]) wbot_qwant(bs, qi, want, &nw, (WbotQgoal){.a = OSRS_QE_SPAWN_OWNED, .b = tr->type});
                if (tr->kind == OSRS_QT_USE_ON_NPC || tr->kind == OSRS_QT_USE_ON_LOC || tr->kind == OSRS_QT_USE_ON_HELD)
                    wbot_qwant(bs, qi, want, &nw, (WbotQgoal){.a = OSRS_QE_INV_ADD, .b = tr->obj, .c = 1});
                if (tr->kind == OSRS_QT_USE_ON_HELD) wbot_qwant(bs, qi, want, &nw, (WbotQgoal){.a = OSRS_QE_INV_ADD, .b = tr->type, .c = 1});
                wbot_qreach(NULL, 0, NULL, tr->entry, OSRS_QUEST_NODE_END, NULL, 0, 0);
                uint32_t gen = wbot_qgen;
                for (uint32_t n = 0; n < OSRS_QUEST_NODE_COUNT; n++) {
                    const OsrsQuestNode* x = &OSRS_QUEST_NODES[n];
                    if (wbot_qvis[n] != gen || x->kind != OSRS_QN_BRANCH) continue;
                    if (x->a == OSRS_QC_HAS || x->a == OSRS_QC_WORN)
                        wbot_qwant(bs, qi, want, &nw, (WbotQgoal){.a = OSRS_QE_INV_ADD, .b = x->b, .c = x->a == OSRS_QC_HAS ? x->c : 1});
                    else if ((x->a == OSRS_QC_VAR_EQ || x->a == OSRS_QC_VAR_GE) && !wbot_ref_progress(x->b))
                        wbot_qwant(bs, qi, want, &nw, (WbotQgoal){.a = OSRS_QE_SET_VAR, .ge = 1, .b = x->b, .c = INT32_MIN});
                }
            }
        }
    }
    for (int qi = 0; qi < WBOT_QUESTS_ALL; qi++)
        for (uint32_t o = 0; o < OSRS_OBJ_COUNT; o++) {
            if (!bs->qobj[qi][o]) continue;
            int seen = 0;
            for (int k = 0; k < bs->n_ksrc; k++) seen |= bs->ksrc[k].obj == o;
            if (seen) continue;
            WbotKillSrc src = {.obj = (uint16_t)o};
            int dist[WBOT_KSITES];
            for (uint32_t i = 0; i < s->npc_spawn_count; i++) {
                const OsrsWorldNpcSpawn* sp = &s->npc_spawns[i];
                int x = (int)osrs_world_tile_x(sp->tile), y = (int)osrs_world_tile_y(sp->tile), d = wbot_cheb(x, y, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y), at = src.n;
                double p = osrs_world_tile_plane(sp->tile) || (osrs_world_area(s, (uint32_t)x, (uint32_t)y, 0) & OSRS_WORLD_AREA_WILDERNESS) ? 0 : wbot_kill_p(sp->npc, (uint16_t)o);
                if (p <= 0) continue;
                while (at > 0 && dist[at - 1] > d) at--;
                if (at == WBOT_KSITES) continue;
                for (int j = (src.n < WBOT_KSITES ? src.n : WBOT_KSITES - 1); j > at; j--) src.tile[j] = src.tile[j - 1], dist[j] = dist[j - 1];
                src.tile[at] = sp->tile, dist[at] = d;
                if (src.n < WBOT_KSITES) src.n++;
            }
            if (!src.n) continue;
            if (bs->n_ksrc == WBOT_KSRCS) world_abort("world_bot: more kill sources than WBOT_KSRCS");
            bs->ksrc[bs->n_ksrc++] = src;
        }
    return bs;
}

static inline void wbot_static_free(WbotStatic* bs) {
    for (uint32_t i = 0; i < bs->n_fields; i++)
        for (uint32_t k = 0; k < bs->fields[i].n; k++) free(bs->fields[i].l[k].dist), free(bs->fields[i].l[k].dir);
    for (uint32_t k = 0; k < bs->exit.n; k++) free(bs->exit.l[k].dist), free(bs->exit.l[k].dir);
    free(bs->fields);
    free(bs->near_zones), free(bs->edge_spans);
    free(bs->sites), free(bs->aggro), free(bs->doors), free(bs->edges), free(bs->exits), free(bs->portals), free(bs->shown_out), free(bs->shown_fac), free(bs->shown_bank), free(bs->shown_door);
    free(bs);
}

/** The op of npc that fishes shrimp (its cascade holds the shrimp row), 0 for none. */
static inline uint8_t wbot_net_op(const WbotStatic* bs, uint16_t npc) {
    for (uint8_t op = 1; op <= WOBS_OPS; op++) {
        const SkillNpcOp* e = wsk_npc_op(npc, op);
        if (!e || SKILL_ROWS[e->row].kind != SKILL_ROW_GATHER_NPC) continue;
        for (int k = 0; k < e->count; k++)
            if (wbot_row_out(&SKILL_ROWS[e->row + k]) == bs->shrimp) return op;
    }
    return 0;
}

#define WBOT_ANY_GENERAL 0xFFFFu

/** The op of npc that opens role (for WE_ROLE_SHOP: shop, or any general store with WBOT_ANY_GENERAL), 0 for none. */
static inline uint8_t wbot_npc_role_op(uint16_t npc, WeRole role, uint16_t shop) {
    for (uint8_t op = 1; op <= WOBS_OPS; op++) {
        const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, npc, op);
        if (b && b->role == role && (role != WE_ROLE_SHOP || b->shop == shop || (shop == WBOT_ANY_GENERAL && (WS_SHOPS[b->shop].flags & WS_SHOP_GENERAL))))
            return op;
    }
    return 0;
}

/* ---- bot memory ---- */

/** A bot of kind, walking on the fields of wbot_fields_create. */
static inline void wbot_init(const WbotStatic* bs, WbotState* b, WbotKind kind) {
    if (!bs->n_fields) world_abort("world_bot: wbot_fields_create before wbot_init");
    memset(b, 0, sizeof(*b));
    b->kind = b->at = kind;
    b->ax = WBOT_WORK[kind][0], b->ay = WBOT_WORK[kind][1];
    b->doing = "start";
}

static inline void wbot_event(WbotState* b, const WbotView* v, const char* what) {
    WbotEvent* e = &b->ev[b->n_ev++ % WBOT_EVENTS];
    *e = (WbotEvent){b->t, v->x, v->y, what};
}

static inline int wbot_depleted(const WbotState* b, int x, int y) {
    if (b->t >= b->depl_max) return 0;
    uint32_t tile = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, 0);
    for (int i = 0; i < WBOT_DEPLETED; i++)
        if (b->depl_tile[i] == tile && b->depl_until[i] > b->t) return 1;
    return 0;
}

static inline void wbot_mark_depleted(WbotState* b, int x, int y, uint32_t ticks) {
    int pick = 0;
    for (int i = 1; i < WBOT_DEPLETED; i++)
        if (b->depl_until[i] < b->depl_until[pick]) pick = i;
    uint32_t until = b->t + ticks;
    b->depl_tile[pick] = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, 0);
    b->depl_until[pick] = until;
    if (until > b->depl_max) b->depl_max = until;
}

/** The bot's work site of kind (aux 0: any; pad 0: any) nearest (x, y) and not marked depleted, NULL for none. */
static inline const Wsite* wbot_site_near(const WbotStatic* bs, const WbotState* b, WsiteKind kind, uint16_t aux, uint8_t pad, int x, int y) {
    const Wsite* pick = NULL;
    int pick_d = 1 << 30;
    for (uint32_t i = 0; i < bs->n_work[b->at]; i++) {
        const Wsite* s = &bs->work[b->at][i];
        if (s->kind != kind || (aux && s->aux != aux) || (pad && s->pad != pad) || wbot_depleted(b, s->x, s->y)) continue;
        int d = wbot_cheb(s->x, s->y, x, y);
        if (d < pick_d) pick = s, pick_d = d;
    }
    return pick;
}

/* ---- walking: Dial's algorithm from the goal over world.bin step masks, across planes and regions by the engine's transports ---- */

static inline int wbot_layer_at(const WbotField* f, int x, int y, int plane) {
    for (uint32_t k = 0; k < f->n; k++) {
        const WbotLayer* l = &f->l[k];
        if ((int)l->plane == plane && x >= l->x && y >= l->y && x < l->x + l->w && y < l->y + l->h) return (int)k;
    }
    return -1;
}

static inline int wbot_layer_at_tile(const WbotField* f, uint32_t t) {
    return wbot_layer_at(f, (int)osrs_world_tile_x(t), (int)osrs_world_tile_y(t), (int)osrs_world_tile_plane(t));
}

/** f's distance at (x, y, plane), WBOT_INF outside its layers. */
static inline uint32_t wbot_field_dist(const WbotField* f, int x, int y, int plane) {
    int k = wbot_layer_at(f, x, y, plane);
    if (k < 0) return WBOT_INF;
    const WbotLayer* l = &f->l[k];
    uint16_t v = l->dist[wbot_tidx(x - l->x, y - l->y, l->bh)];
    return v == WBOT_INF16 ? WBOT_INF : (uint32_t)v;
}

static inline uint32_t wbot_dist(const WbotState* b, int x, int y, int plane) {
    return b->f ? wbot_field_dist(b->f, x, y, plane) : (uint32_t)wbot_cheb(x, y, b->gx, b->gy);
}

/** 1 for a tile of the mainland's ground floor (no upper floor, no underground region). */
static inline int wbot_surface(int plane, int y) { return plane == 0 && y < 4500; }

/** Chebyshev distance of tiles a and b with an underground tile (y from 6400) moved up to the ground it lies under. */
static inline int wbot_cheb_above(uint32_t a, uint32_t b) {
    int ay = (int)osrs_world_tile_y(a), by = (int)osrs_world_tile_y(b);
    return wbot_cheb((int)osrs_world_tile_x(a), ay >= 6400 ? ay - 6400 : ay, (int)osrs_world_tile_x(b), by >= 6400 ? by - 6400 : by);
}

static inline int wbot_layer_add(WbotField* f, uint32_t t, int r) {
    if (f->n == f->cap) return 0;
    int x = (int)osrs_world_tile_x(t), y = (int)osrs_world_tile_y(t), d = 2 * r + 1;
    f->l[f->n++] = (WbotLayer){x - r, y - r, d, d, (d + 7) >> 3, osrs_world_tile_plane(t), NULL, NULL};
    return 1;
}

/** The layers of the field to goal: its box (+- WBOT_FIELD_R on plane 0, else +- WBOT_AREA_R); off the surface, the box around the origin
    of every edge into a layer from outside them all within WBOT_FIELD_R of the goal (wbot_cheb_above), the surface's once and around the
    goal's ground (wbot_cheb_above); then an exit box (+- WBOT_AREA_R) around the origin of every
    edge from a known area into a layer. */
static inline void wbot_field_layers(const WbotStatic* bs, WbotField* f, uint32_t goal) {
    f->n = 0, f->cap = WBOT_LAYERS;
    int surface = wbot_surface((int)osrs_world_tile_plane(goal), (int)osrs_world_tile_y(goal));
    uint32_t gy = osrs_world_tile_y(goal);
    wbot_layer_add(f, goal, surface ? WBOT_FIELD_R : osrs_world_tile_plane(goal) ? WBOT_AREA_R : WBOT_AREA_R + 16);
    int far_dung = !surface && gy < 6400;
    for (uint32_t k = 0; k < f->n; k++) {
        if (wbot_surface((int)f->l[k].plane, f->l[k].y + f->l[k].h / 2)) continue;
        for (uint32_t e = 0; e < bs->n_edges; e++) {
            const WbotEdge* g = &bs->edges[e];
            int op = (int)osrs_world_tile_plane(g->origin), on = wbot_surface(op, (int)osrs_world_tile_y(g->origin));
            if (wbot_layer_at_tile(f, g->dest) != (int)k || wbot_layer_at_tile(f, g->origin) >= 0 || (on && surface) ||
                (!(on && far_dung) && wbot_cheb_above(g->origin, goal) > WBOT_FIELD_R))
                continue;
            surface |= on;
            wbot_layer_add(f, !on ? g->origin : far_dung ? g->origin : osrs_world_pack_tile(osrs_world_tile_x(goal), gy >= 6400 ? gy - 6400 : gy, 0),
                           on ? WBOT_FIELD_R : WBOT_AREA_R);
        }
    }
    for (int grew = 1; grew;) {
        grew = 0;
        for (uint32_t e = 0; e < bs->n_exits; e++) {
            const WbotEdge* g = &bs->edges[bs->exits[e]];
            if (wbot_layer_at_tile(f, g->dest) >= 0 && wbot_layer_at_tile(f, g->origin) < 0) grew |= wbot_layer_add(f, g->origin, WBOT_AREA_R);
        }
    }
}

static OSRS_THREAD_LOCAL uint32_t* wbot_bucket[WBOT_DANGER_COST + 1];
static OSRS_THREAD_LOCAL uint32_t wbot_bucket_cap[WBOT_DANGER_COST + 1];
static OSRS_THREAD_LOCAL uint8_t* wbot_cost;
static OSRS_THREAD_LOCAL size_t wbot_cost_cap;
static OSRS_THREAD_LOCAL uint32_t* wbot_fe;
static OSRS_THREAD_LOCAL uint32_t wbot_fe_cap;

#define WBOT_EDGE_DEST 0x80
#define WBOT_PACK(k, i) ((uint32_t)(k) << 20 | (uint32_t)(i))

static const int8_t WBOT_DIR_DX[12] = {-1, -1, -1, 0, 0, 1, 1, 1, -1, 0, 0, 1};
static const int8_t WBOT_DIR_DY[12] = {-1, 0, 1, -1, 1, -1, 0, 1, 0, -1, 1, 0};
static const uint8_t WBOT_DIR_BIT[8] = {1, 8, 32, 2, 64, 4, 16, 128};
static const uint8_t WBOT_DIR_DOOR[8] = {0xF, 8, 0xF, 9, 10, 0xF, 11, 0xF};
#define WBOT_DIR_NONE 0xFu

/** Dial over f's layers from every steppable tile within r of goal into their dist (allocated here): a closed door or gate passable (the
    walk opens it), an edge's origin WBOT_EDGE_COST from its dest, a surface tile in the hunt reach of an aggressive spawn of at least half
    combat WBOT_DANGER_COST. Then packs 4-bit steepest-descent step codes into each layer's dir grid. */
static inline void wbot_field_dial(const WbotStatic* bs, WbotField* f, uint32_t goal, int r, int combat) {
    const OsrsWorldStatic* s = bs->s;
    size_t off[WBOT_EXIT_LAYERS + 1] = {0};
    for (uint32_t k = 0; k < f->n; k++) {
        f->l[k].bh = (f->l[k].h + 7) >> 3;
        size_t cells = (size_t)f->l[k].w * f->l[k].h;
        off[k + 1] = off[k] + cells;
        f->l[k].dist = (uint16_t*)malloc(sizeof(uint16_t) * cells);
        memset(f->l[k].dist, 0xFF, sizeof(uint16_t) * cells);
    }
    if (off[f->n] > wbot_cost_cap) {
        free(wbot_cost);
        wbot_cost = (uint8_t*)malloc(off[f->n]);
        wbot_cost_cap = off[f->n];
    }
    uint8_t* cost = wbot_cost;
    memset(cost, 1, off[f->n]);
    for (uint32_t k = 0; k < f->n; k++) {
        const WbotLayer* l = &f->l[k];
        if (!wbot_surface((int)l->plane, l->y + l->h / 2)) continue;
        for (uint32_t i = 0; i < bs->n_aggro; i++) {
            const Wsite* a = &bs->aggro[i];
            if (a->pad * 2 < combat) continue;
            int rr = a->aux, cx = a->x - l->x, cy = a->y - l->y;
            if (cx + rr < 0 || cy + rr < 0 || cx - rr >= l->w || cy - rr >= l->h) continue;
            for (int i = cx - rr; i <= cx + rr; i++)
                for (int j = cy - rr; j <= cy + rr; j++)
                    if (i >= 0 && j >= 0 && i < l->w && j < l->h) cost[off[k] + (size_t)i * l->h + j] = WBOT_DANGER_COST;
        }
    }
    uint32_t nfe = 0;
    for (uint32_t e = 0; e < bs->n_edges; e++) {
        const WbotEdge* g = &bs->edges[e];
        int kd = wbot_layer_at_tile(f, g->dest), ko = wbot_layer_at_tile(f, g->origin);
        if (kd < 0 || ko < 0) continue;
        if (nfe + 2 > wbot_fe_cap) wbot_fe = (uint32_t*)realloc(wbot_fe, sizeof(uint32_t) * (wbot_fe_cap = wbot_fe_cap ? wbot_fe_cap * 2 : 1024));
        size_t id = (size_t)((int)osrs_world_tile_x(g->dest) - f->l[kd].x) * f->l[kd].h + (size_t)((int)osrs_world_tile_y(g->dest) - f->l[kd].y);
        size_t io = (size_t)((int)osrs_world_tile_x(g->origin) - f->l[ko].x) * f->l[ko].h + (size_t)((int)osrs_world_tile_y(g->origin) - f->l[ko].y);
        wbot_fe[nfe++] = WBOT_PACK(kd, id), wbot_fe[nfe++] = WBOT_PACK(ko, io);
        cost[off[kd] + id] |= WBOT_EDGE_DEST;
    }
    uint32_t** q = wbot_bucket;
    uint32_t qn[WBOT_DANGER_COST + 1] = {0};
#define WBOT_PUSH(b, p)                                                                                                                          \
    do {                                                                                                                                         \
        if (qn[b] == wbot_bucket_cap[b])                                                                                                         \
            q[b] = (uint32_t*)realloc(q[b], sizeof(uint32_t) * (wbot_bucket_cap[b] = wbot_bucket_cap[b] ? wbot_bucket_cap[b] * 2 : 4096));       \
        q[b][qn[b]++] = (p);                                                                                                                     \
    } while (0)
    int gx = (int)osrs_world_tile_x(goal), gy = (int)osrs_world_tile_y(goal), gp = (int)osrs_world_tile_plane(goal);
    const WbotLayer* root = &f->l[0];
    for (int x = gx - r; x <= gx + r; x++)
        for (int y = gy - r; y <= gy + r; y++)
            if (osrs_world_step(s, (uint32_t)x, (uint32_t)y, (uint32_t)gp)) {
                size_t i = (size_t)(x - root->x) * root->h + (y - root->y);
                root->dist[i] = 0;
                WBOT_PUSH(0, WBOT_PACK(0, i));
            }
    for (uint32_t d = 0, empty = 0; empty <= WBOT_DANGER_COST; d++) {
        uint32_t bk = d % (WBOT_DANGER_COST + 1), m = qn[bk];
        qn[bk] = 0;
        empty = m ? 0 : empty + 1;
        for (uint32_t e = 0; e < m; e++) {
            uint32_t p = q[bk][e], k = p >> 20, i = p & 0xFFFFFu;
            WbotLayer* l = &f->l[k];
            if (l->dist[i] != d) continue;
            for (uint32_t c = 0; (cost[off[k] + i] & WBOT_EDGE_DEST) && c < nfe; c += 2) {
                if (wbot_fe[c] != p) continue;
                WbotLayer* lo = &f->l[wbot_fe[c + 1] >> 20];
                uint32_t io = wbot_fe[c + 1] & 0xFFFFFu;
                if (d + WBOT_EDGE_COST >= lo->dist[io]) continue;
                if (d + WBOT_EDGE_COST >= WBOT_INF16) world_abort("world_bot: field dist overflow");
                lo->dist[io] = (uint16_t)(d + WBOT_EDGE_COST);
                WBOT_PUSH((d + WBOT_EDGE_COST) % (WBOT_DANGER_COST + 1), wbot_fe[c + 1]);
            }
            int x = l->x + (int)(i / (uint32_t)l->h), y = l->y + (int)(i % (uint32_t)l->h);
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++) {
                    int sx = x + dx, sy = y + dy;
                    if ((!dx && !dy) || sx < l->x || sy < l->y || sx >= l->x + l->w || sy >= l->y + l->h) continue;
                    if (!(osrs_world_step(s, (uint32_t)sx, (uint32_t)sy, l->plane) & world_step_bit(-dx, -dy)) &&
                        ((dx && dy) || (!wbot_door_at(bs, x, y, (int)l->plane) && !wbot_door_at(bs, sx, sy, (int)l->plane))))
                        continue;
                    size_t j = (size_t)(sx - l->x) * l->h + (sy - l->y);
                    uint32_t nd = d + (cost[off[k] + j] & (WBOT_EDGE_DEST - 1));
                    if (nd >= l->dist[j]) continue;
                    if (nd >= WBOT_INF16) world_abort("world_bot: field dist overflow");
                    l->dist[j] = (uint16_t)nd;
                    WBOT_PUSH(nd % (WBOT_DANGER_COST + 1), WBOT_PACK(k, j));
                }
        }
    }
#undef WBOT_PUSH
    for (uint32_t k = 0; k < f->n; k++) {
        WbotLayer* l = &f->l[k];
        int h = l->h, bh = l->bh, bw = (l->w + 7) >> 3;
        size_t tcells = (size_t)bw * (size_t)bh * 64u;
        uint16_t* lin_dist = l->dist;
        uint16_t* tdist = (uint16_t*)malloc(sizeof(uint16_t) * tcells);
        memset(tdist, 0xFF, sizeof(uint16_t) * tcells);
        l->dir = (uint8_t*)malloc(tcells >> 1);
        memset(l->dir, 0xFF, tcells >> 1);
        const int off[8] = {-h - 1, -h, -h + 1, -1, 1, h - 1, h, h + 1};
        for (int lx = 0; lx < l->w; lx++) {
            int x = l->x + lx, in_x = lx > 0 && lx + 1 < l->w;
            for (int ly = 0; ly < h; ly++) {
                size_t idx = (size_t)lx * h + ly;
                uint16_t d = lin_dist[idx];
                size_t ti = wbot_tidx(lx, ly, bh);
                tdist[ti] = d;
                if (!d || d == WBOT_INF16) continue;
                int y = l->y + ly;
                uint8_t step = osrs_world_step(s, (uint32_t)x, (uint32_t)y, l->plane);
                int cur_door = (step & 0x5Au) != 0x5Au ? wbot_door_at(bs, x, y, (int)l->plane) : 0;
                uint32_t nd = d;
                uint8_t best = WBOT_DIR_NONE;
                if (in_x && ly > 0 && ly + 1 < h) {
                    const uint16_t* base = lin_dist + idx;
                    for (int j = 0; j < 8; j++) {
                        int open = (step & WBOT_DIR_BIT[j]) != 0;
                        int through = !open && (WBOT_DIR_BIT[j] & 0x5Au) && (cur_door || wbot_door_at(bs, x + WBOT_DIR_DX[j], y + WBOT_DIR_DY[j], (int)l->plane));
                        if (!(open || through)) continue;
                        uint16_t ev = base[off[j]];
                        if (ev < nd) nd = ev, best = through ? WBOT_DIR_DOOR[j] : (uint8_t)j;
                    }
                } else {
                    for (int j = 0; j < 8; j++) {
                        int open = (step & WBOT_DIR_BIT[j]) != 0;
                        int through = !open && (WBOT_DIR_BIT[j] & 0x5Au) && (cur_door || wbot_door_at(bs, x + WBOT_DIR_DX[j], y + WBOT_DIR_DY[j], (int)l->plane));
                        if (!(open || through)) continue;
                        int nx = x + WBOT_DIR_DX[j], ny = y + WBOT_DIR_DY[j];
                        int nk = wbot_layer_at(f, nx, ny, (int)l->plane);
                        if (nk < 0) continue;
                        const WbotLayer* nl = &f->l[nk];
                        uint16_t ev = nk < (int)k ? nl->dist[wbot_tidx(nx - nl->x, ny - nl->y, nl->bh)]
                                                  : nl->dist[(size_t)(nx - nl->x) * nl->h + (ny - nl->y)];
                        if (ev < nd) nd = ev, best = through ? WBOT_DIR_DOOR[j] : (uint8_t)j;
                    }
                }
                if (best != WBOT_DIR_NONE) {
                    if (ti & 1) l->dir[ti >> 1] = (uint8_t)((l->dir[ti >> 1] & 0x0Fu) | (best << 4));
                    else l->dir[ti >> 1] = (uint8_t)((l->dir[ti >> 1] & 0xF0u) | best);
                }
            }
        }
        l->dist = tdist;
        free(lin_dist);
    }
}

/** Adds f's layers off the surface (a bigger one +- WBOT_AREA_R around its centre, where its goal is) to the known areas and lists the
    edges leaving them (wbot_field_layers' exit boxes). */
static inline void wbot_field_areas(WbotStatic* bs, const WbotField* f) {
    for (uint32_t k = 0; k < f->n; k++) {
        WbotLayer box = f->l[k];
        int ar = box.plane == 0 && box.y >= 4500 ? WBOT_AREA_R + 4 : WBOT_AREA_R;
        if (box.w > 2 * ar + 1) box = (WbotLayer){box.x + box.w / 2 - ar, box.y + box.h / 2 - ar, 2 * ar + 1, 2 * ar + 1, (2 * ar + 8) >> 3, box.plane, NULL, NULL};
        const WbotLayer* l = &box;
        int seen = wbot_surface((int)l->plane, l->y + l->h / 2);
        for (uint32_t a = 0; a < bs->n_areas && !seen; a++) seen = !memcmp(&bs->areas[a], l, offsetof(WbotLayer, dist));
        if (seen) continue;
        if (bs->n_areas == WBOT_AREAS) world_abort("world_bot: more off-surface areas than WBOT_AREAS");
        bs->areas[bs->n_areas++] = *l;
        for (uint32_t e = 0; e < bs->n_edges; e++) {
            int x = (int)osrs_world_tile_x(bs->edges[e].origin), y = (int)osrs_world_tile_y(bs->edges[e].origin);
            if ((int)l->plane != (int)osrs_world_tile_plane(bs->edges[e].origin) || x < l->x || y < l->y || x >= l->x + l->w || y >= l->y + l->h) continue;
            bs->exits = (uint32_t*)realloc(bs->exits, sizeof(uint32_t) * (bs->n_exits + 1));
            bs->exits[bs->n_exits++] = e;
        }
    }
}

/** The field to goal (r its radius) with layers and distances, at combat 3. */
static inline void wbot_field_build(const WbotStatic* bs, WbotField* f, uint32_t goal, int r) {
    wbot_field_layers(bs, f, goal);
    wbot_field_dial(bs, f, goal, r, 3);
}

typedef struct {
    uint32_t tile;
    int32_t r;
} WbotGoal;

static inline uint32_t wbot_goal_id(WbotGoal* g, uint32_t* n, uint32_t tile, int r) {
    for (uint32_t i = 0; i < *n; i++)
        if (g[i].tile == tile && g[i].r == r) return i;
    g[*n] = (WbotGoal){tile, r};
    return (*n)++;
}

/** Index of the first edge whose origin equals tile, or bs->n_edges if none. */
static inline uint32_t wbot_edge_at(const WbotStatic* bs, uint32_t tile) {
    uint32_t mask = bs->edge_span_mask;
    uint32_t slot = ((tile ^ (tile >> 16)) * 0x9E3779B1u) & mask;
    for (;;) {
        uint32_t k = bs->edge_spans[slot].tile;
        if (k == tile) return bs->edge_spans[slot].first;
        if (k == 0xFFFFFFFFu) return bs->n_edges;
        slot = (slot + 1u) & mask;
    }
}

/** Adds to the exit field, unless a layer holds tile, the bounding box of the tiles a walk from tile reaches within WBOT_FIELD_R on its
    plane: over world.bin steps (a closed door or gate passable) and the edges staying on it (stepping stones). */
static inline void wbot_exit_box(WbotStatic* bs, uint32_t tile) {
    if (wbot_layer_at_tile(&bs->exit, tile) >= 0) return;
    if (bs->exit.n == bs->exit.cap) world_abort("world_bot: the exit field needs more than WBOT_EXIT_LAYERS layers");
    const int w = 2 * WBOT_FIELD_R + 1, cx = (int)osrs_world_tile_x(tile), cy = (int)osrs_world_tile_y(tile), p = (int)osrs_world_tile_plane(tile);
    uint8_t* seen = (uint8_t*)calloc((size_t)w * w, 1);
    uint32_t* q = (uint32_t*)malloc(sizeof(uint32_t) * (size_t)w * w);
    uint32_t n = 0;
    int x0 = cx, y0 = cy, x1 = cx, y1 = cy;
#define WBOT_REACH(px, py)                                                                                                                       \
    do {                                                                                                                                         \
        int ix = (px) - cx + WBOT_FIELD_R, iy = (py) - cy + WBOT_FIELD_R;                                                                        \
        if (ix >= 0 && iy >= 0 && ix < w && iy < w && !seen[(size_t)ix * w + iy]) seen[(size_t)ix * w + iy] = 1, q[n++] = (uint32_t)(ix * w + iy); \
    } while (0)
    WBOT_REACH(cx, cy);
    for (uint32_t h = 0; h < n; h++) {
        int x = cx - WBOT_FIELD_R + (int)(q[h] / (uint32_t)w), y = cy - WBOT_FIELD_R + (int)(q[h] % (uint32_t)w);
        x0 = x < x0 ? x : x0, y0 = y < y0 ? y : y0, x1 = x > x1 ? x : x1, y1 = y > y1 ? y : y1;
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                if ((dx || dy) && ((osrs_world_step(bs->s, (uint32_t)x, (uint32_t)y, (uint32_t)p) & world_step_bit(dx, dy)) ||
                                   (!(dx && dy) && (wbot_door_at(bs, x, y, p) || wbot_door_at(bs, x + dx, y + dy, p)))))
                    WBOT_REACH(x + dx, y + dy);
        uint32_t here = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)p);
        for (uint32_t i = wbot_edge_at(bs, here); i < bs->n_edges && bs->edges[i].origin == here; i++)
            if ((int)osrs_world_tile_plane(bs->edges[i].dest) == p) WBOT_REACH((int)osrs_world_tile_x(bs->edges[i].dest), (int)osrs_world_tile_y(bs->edges[i].dest));
    }
#undef WBOT_REACH
    free(seen), free(q);
    bs->exit.l[bs->exit.n++] = (WbotLayer){x0, y0, x1 - x0 + 1, y1 - y0 + 1, ((y1 - y0 + 1) + 7) >> 3, (uint32_t)p, NULL, NULL};
}

/** The shared field of every work site (r 4, a fishing spot r 3, a kill or fight site r 1), service site and tool seller (r 3) of every
    kind (wbot_field_build), the off-surface layers of them all its known areas, built on the calling thread's team; then the exit field to
    the Lumbridge spawn over its surface box (+- WBOT_FIELD_R + 2 WBOT_AREA_R), every known area and the walk from the dest of every edge from
    one that leads outside them and from every exit portal (the rune essence mine, the altars), by wbot_exit_box. */
static inline void wbot_fields_create(WbotStatic* bs) {
    WbotGoal* g = (WbotGoal*)malloc(sizeof(WbotGoal) * (WBOT_KINDS * (WBOT_WORK_SITES + WSITE_KINDS) + WBOT_TOOLS + WBOT_QUESTS_ALL * WBOT_QUEST_TRIGGERS + WBOT_KSRCS * WBOT_KSITES + WBOT_SHOP_N + WBOT_COURSES + WBOT_SLAYER_N + WBOT_FARM_MAX + 16));
    uint32_t work_id[WBOT_KINDS][WBOT_WORK_SITES], service_id[WBOT_KINDS][WSITE_KINDS], seller_id[WBOT_TOOLS], quest_id[WBOT_QUESTS_ALL][WBOT_QUEST_TRIGGERS],
        kill_id[WBOT_KSRCS][WBOT_KSITES], shop_id[WBOT_SHOP_N], course_id[WBOT_COURSES], slayer_id[WBOT_SLAYER_N] = {0}, farm_id[WBOT_FARM_MAX],
        turael_id, sarim_id, musa_id, sgate_id, swift_id, warb_id, estate_id, rimm_id, tav_id, ak_id, n = 0;
    for (int k = 0; k < WBOT_KINDS; k++) {
        for (uint32_t i = 0; i < bs->n_work[k]; i++) {
            const Wsite* s = &bs->work[k][i];
            work_id[k][i] = wbot_goal_id(g, &n, osrs_world_pack_tile((uint32_t)s->x, (uint32_t)s->y, s->plane),
                                         s->kind == WSITE_SPOT ? 3 : s->kind == WSITE_KILL || s->kind == WSITE_FIGHT ? 1 : 4);
        }
        for (int t = 0; t < WSITE_KINDS; t++)
            if (bs->service[k][t])
                service_id[k][t] = wbot_goal_id(g, &n, osrs_world_pack_tile((uint32_t)bs->service[k][t]->x, (uint32_t)bs->service[k][t]->y, bs->service[k][t]->plane),
                                                t == WSITE_SHEEP ? 1 : 3);
    }
    for (int t = 0; t < WBOT_TOOLS; t++) seller_id[t] = wbot_goal_id(g, &n, osrs_world_pack_tile((uint32_t)bs->seller[t].x, (uint32_t)bs->seller[t].y, 0), 3);
    for (int qi = 0; qi < WBOT_QUESTS_ALL; qi++)
        for (int t = 0; t < bs->n_qtrig[qi]; t++)
            if (bs->qt[qi][t].kind != WORLD_TARGET_HELD) quest_id[qi][t] = wbot_goal_id(g, &n, bs->qt[qi][t].tile, 1);
    for (int k = 0; k < bs->n_ksrc; k++)
        for (int t = 0; t < bs->ksrc[k].n; t++) kill_id[k][t] = wbot_goal_id(g, &n, bs->ksrc[k].tile[t], 3);
    for (int i = 0; i < WBOT_SHOP_N; i++) shop_id[i] = wbot_goal_id(g, &n, osrs_world_pack_tile((uint32_t)bs->shops[i].x, (uint32_t)bs->shops[i].y, 0), 3);
    for (int c = 0; c < WBOT_COURSES; c++) course_id[c] = wbot_goal_id(g, &n, osrs_world_pack_tile((uint32_t)bs->courses[c].s[0].x, (uint32_t)bs->courses[c].s[0].y, 0), 3);
    for (int i = 0; i < WBOT_SLAYER_N; i++)
        if (bs->slayer_tile[i]) slayer_id[i] = wbot_goal_id(g, &n, bs->slayer_tile[i], 0);
    for (int i = 0; i < bs->n_farm; i++) farm_id[i] = wbot_goal_id(g, &n, osrs_world_pack_tile((uint32_t)bs->farm[i].x, (uint32_t)bs->farm[i].y, 0), 3);
    turael_id = wbot_goal_id(g, &n, bs->turael_tile, 3);
    sarim_id = wbot_goal_id(g, &n, bs->sarim_tile, 3);
    musa_id = wbot_goal_id(g, &n, bs->musa_tile, 3);
    sgate_id = wbot_goal_id(g, &n, bs->shantay_gate_tile, 2);
    swift_id = wbot_goal_id(g, &n, bs->swift_tile, 3);
    warb_id = wbot_goal_id(g, &n, bs->warbler_tile, 3);
    estate_id = wbot_goal_id(g, &n, bs->estate_tile, 3);
    rimm_id = wbot_goal_id(g, &n, bs->rimm_portal_tile, 3);
    tav_id = wbot_goal_id(g, &n, bs->tav_exit_tile, 2);
    ak_id = wbot_goal_id(g, &n, bs->alkharid_detour_tile, 1);
    bs->fields = (WbotField*)calloc(n, sizeof(WbotField));
    bs->n_fields = n;
    for (uint32_t i = 0; i < n; i++) wbot_field_layers(bs, &bs->fields[i], g[i].tile), wbot_field_areas(bs, &bs->fields[i]);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < (int)n; i++) wbot_field_build(bs, &bs->fields[i], g[i].tile, g[i].r);
    uint32_t spawn = osrs_world_pack_tile(WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y, 0);
    bs->exit.n = 0, bs->exit.cap = WBOT_EXIT_LAYERS;
    wbot_layer_add(&bs->exit, spawn, WBOT_FIELD_R + 2 * WBOT_AREA_R);
    for (uint32_t a = 0; a < bs->n_areas; a++) bs->exit.l[bs->exit.n++] = bs->areas[a];
    for (uint32_t e = 0; e < bs->n_exits; e++) wbot_exit_box(bs, bs->edges[bs->exits[e]].dest);
    for (uint32_t p = 0; p < bs->n_portals; p++) wbot_exit_box(bs, bs->portals[p]);
    wbot_field_dial(bs, &bs->exit, spawn, 3, 3);
    for (int k = 0; k < WBOT_KINDS; k++) {
        for (uint32_t i = 0; i < bs->n_work[k]; i++) bs->work_field[k][i] = &bs->fields[work_id[k][i]];
        for (int t = 0; t < WSITE_KINDS; t++)
            if (bs->service[k][t]) bs->service_field[k][t] = &bs->fields[service_id[k][t]];
    }
    for (int t = 0; t < WBOT_TOOLS; t++) bs->seller[t].field = &bs->fields[seller_id[t]];
    for (int qi = 0; qi < WBOT_QUESTS_ALL; qi++)
        for (int t = 0; t < bs->n_qtrig[qi]; t++) bs->qfield[qi][t] = bs->qt[qi][t].kind == WORLD_TARGET_HELD ? NULL : &bs->fields[quest_id[qi][t]];
    for (int k = 0; k < bs->n_ksrc; k++)
        for (int t = 0; t < bs->ksrc[k].n; t++) bs->ksrc[k].field[t] = &bs->fields[kill_id[k][t]];
    for (int i = 0; i < WBOT_SHOP_N; i++) bs->shops[i].field = &bs->fields[shop_id[i]];
    for (int c = 0; c < WBOT_COURSES; c++) bs->courses[c].start_field = &bs->fields[course_id[c]];
    for (int i = 0; i < WBOT_SLAYER_N; i++)
        if (bs->slayer_tile[i]) {
            const WbotField* sf = &bs->fields[slayer_id[i]];
            if (bs->slayer_karamja[i] || wbot_field_dist(sf, 2931, 3536, 0) != WBOT_INF || wbot_field_dist(sf, WORLD_ENV_SPAWN_X, WORLD_ENV_SPAWN_Y, 0) != WBOT_INF)
                bs->slayer_field[i] = sf;
        }
    for (int i = 0; i < bs->n_farm; i++) bs->farm[i].field = &bs->fields[farm_id[i]];
    bs->turael_field = &bs->fields[turael_id];
    bs->sarim_field = &bs->fields[sarim_id];
    bs->musa_field = &bs->fields[musa_id];
    bs->shantay_gate_field = &bs->fields[sgate_id];
    bs->swift_field = &bs->fields[swift_id];
    bs->warbler_field = &bs->fields[warb_id];
    bs->estate_field = &bs->fields[estate_id];
    bs->rimm_portal_field = &bs->fields[rimm_id];
    bs->tav_exit_field = &bs->fields[tav_id];
    bs->alkharid_detour_field = &bs->fields[ak_id];
    free(g);
}

/** The legal fine or far walk class whose tile lies furthest down the field's steepest descent from here over precomputed 4-bit direction
    nibbles (at most WOBS_FAR_R steps, through a door only as the first), its distance into best_out when non-NULL. 0 for none. */
static inline int wbot_walk_class(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* mask, uint32_t d0, uint32_t* best_out) {
    const uint8_t* m = mask + WMASK_PRIMARY;
    int x = v->x, y = v->y, p = v->plane, pick = 0;
    const WbotField* f = b->f;
    if (f) {
        uint32_t pos = osrs_world_pack_tile((uint32_t)x, (uint32_t)y, (uint32_t)p);
        if (b->walk_valid && b->walk_f == f && b->walk_pos == pos) {
            int pick_k = -1;
            for (int k = 0; k < b->walk_len; k++) {
                uint16_t c = b->walk_c[k];
                if (m[c]) pick = c, pick_k = k;
            }
            if (best_out) *best_out = pick_k >= 0 ? wbot_field_dist(f, x + b->walk_dx[pick_k], y + b->walk_dy[pick_k], p) : b->walk_d0;
            return pick;
        }
        b->walk_f = f, b->walk_pos = pos, b->walk_valid = 1, b->walk_d0 = d0;
        if (!d0 || d0 == WBOT_INF) {
            b->walk_len = 0;
            if (best_out) *best_out = d0;
            return 0;
        }
        int li = wbot_layer_at(f, x, y, p);
        if (li < 0) {
            b->walk_len = 0;
            if (best_out) *best_out = WBOT_INF;
            return 0;
        }
        const WbotLayer* l = &f->l[li];
        int bh = l->bh, lx = x - l->x, ly = y - l->y;
        int len = 0, pick_x = x, pick_y = y;
        const uint8_t* dir = l->dir;
        for (int k = 0; k < WOBS_FAR_R; k++) {
            size_t ti = wbot_tidx(lx, ly, bh);
            uint8_t code = (uint8_t)((dir[ti >> 1] >> ((ti & 1) << 2)) & 0xFu);
            if (code == WBOT_DIR_NONE || (code >= 8 && k)) break;
            x += WBOT_DIR_DX[code], y += WBOT_DIR_DY[code];
            lx += WBOT_DIR_DX[code], ly += WBOT_DIR_DY[code];
            if ((unsigned)lx >= (unsigned)l->w || (unsigned)ly >= (unsigned)l->h) {
                li = wbot_layer_at(f, x, y, p);
                if (li < 0) break;
                l = &f->l[li];
                bh = l->bh, dir = l->dir, lx = x - l->x, ly = y - l->y;
            }
            int dx = x - v->x, dy = y - v->y;
            uint16_t c = bs->far_class[dx + WOBS_FAR_R][dy + WOBS_FAR_R];
            if (c) {
                b->walk_c[len] = c, b->walk_dx[len] = (int8_t)dx, b->walk_dy[len] = (int8_t)dy, len++;
                if (m[c]) pick = c, pick_x = x, pick_y = y;
            }
        }
        b->walk_len = (uint8_t)len;
        if (best_out) *best_out = pick ? wbot_field_dist(f, pick_x, pick_y, p) : d0;
        return pick;
    }
    uint32_t d = (uint32_t)wbot_cheb(x, y, b->gx, b->gy);
    if (best_out) *best_out = d;
    for (int k = 0; k < WOBS_FAR_R && d && d != WBOT_INF; k++) {
        int nx = x, ny = y, door = 0;
        uint32_t nd = d;
        uint8_t step = osrs_world_step(bs->s, (uint32_t)x, (uint32_t)y, (uint32_t)p);
        int cur_door = (step & 0x5Au) != 0x5Au ? wbot_door_at(bs, x, y, p) : 0;
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++) {
                if (!dx && !dy) continue;
                int open = (step & world_step_bit(dx, dy)) != 0,
                    through = !open && !(dx && dy) && (cur_door || wbot_door_at(bs, x + dx, y + dy, p));
                uint32_t e = open || through ? (uint32_t)wbot_cheb(x + dx, y + dy, b->gx, b->gy) : WBOT_INF;
                if (e < nd) nd = e, nx = x + dx, ny = y + dy, door = through;
            }
        if (nd == d || (door && k)) break;
        x = nx, y = ny, d = nd;
        uint16_t c = bs->far_class[x - v->x + WOBS_FAR_R][y - v->y + WOBS_FAR_R];
        if (c && m[c]) {
            pick = c;
            if (best_out) *best_out = d;
        }
    }
    return pick;
}

/** The legal op class of a loc in view whose edge leaves from a tile a step from the bot by the field for a tile it puts nearer the goal
    than here and no farther than best, 0 for none. */
static inline int wbot_edge_class(const WbotStatic* bs, const WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, uint32_t here,
                                  uint32_t best) {
    if (!b->f) return 0;
    for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) {
            uint32_t tile = osrs_world_pack_tile((uint32_t)(v->x + dx), (uint32_t)(v->y + dy), (uint32_t)v->plane), od = wbot_dist(b, v->x + dx, v->y + dy, v->plane);
            if (od == WBOT_INF || here > od + 1) continue;
            for (uint32_t i = wbot_edge_at(bs, tile); i < bs->n_edges && bs->edges[i].origin == tile; i++) {
                const WbotEdge* e = &bs->edges[i];
                uint32_t d = wbot_dist(b, (int)osrs_world_tile_x(e->dest), (int)osrs_world_tile_y(e->dest), (int)osrs_world_tile_plane(e->dest));
                if (d >= here || d > best) continue;
                for (int k = 0; k < WOBS_LOCS; k++) {
                    const uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
                    uint32_t id = wbot_rec_id(r);
                    if (!id) break;
                    int c = WACT_LOC + k * WOBS_OPS + e->op - 1;
                    if (id - 1 == e->shown && osrs_world_pack_tile((uint32_t)(v->x + wobs_off_decode(r[2])), (uint32_t)(v->y + wobs_off_decode(r[3])), (uint32_t)v->plane) == e->loc &&
                        mask[WMASK_PRIMARY + c])
                        return c;
                }
            }
        }
    return 0;
}

/** The nearest closed door or gate in view with a legal op 1 (on_way: within a tile of the bot on a tile the field puts nearer the goal
    than here), 0 for none. */
static inline int wbot_door_class(const WbotStatic* bs, const WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int on_way) {
    uint32_t here = 0;
    int have_here = 0;
    for (int k = 0; k < WOBS_LOCS; k++) {
        const uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
        uint32_t id = wbot_rec_id(r);
        if (!id) break;
        if (!bs->shown_door[id - 1] || !mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS]) continue;
        if (on_way) {
            int dx = wobs_off_decode(r[2]), dy = wobs_off_decode(r[3]);
            if (wbot_cheb(dx, dy, 0, 0) > 1) continue;
            if (!dx && !dy) {
                int li = b->f ? wbot_layer_at(b->f, v->x, v->y, v->plane) : -1;
                if (li < 0) continue;
                const WbotLayer* l = &b->f->l[li];
                size_t ti = wbot_tidx(v->x - l->x, v->y - l->y, l->bh);
                uint8_t code = (uint8_t)((l->dir[ti >> 1] >> ((ti & 1) << 2)) & 0xFu);
                if (code < 8 || code == WBOT_DIR_NONE) continue;
            } else {
                if (!have_here) here = wbot_dist(b, v->x, v->y, v->plane), have_here = 1;
                if (wbot_dist(b, v->x + dx, v->y + dy, v->plane) >= here) continue;
            }
        }
        return WACT_LOC + k * WOBS_OPS;
    }
    return 0;
}

typedef enum { WBOT_GOING, WBOT_THERE, WBOT_STUCK, WBOT_FAR } WbotWalk;
#define WBOT_WALK_PATIENCE 50

/** Walks toward (gx, gy, gp) until within r on its plane down the goal's shared field (NULL: Chebyshev distance to the goal), clicks the
    furthest legal tile down the field (wbot_walk_class) when the last route ran out or took the agent further from the goal (a route
    that is not its own, a policy's on its states), takes an edge in view that leads nearer
    (wbot_edge_class: a stair, ladder or gate), opens a closed door beside it on the way or, when no walk class improves or the agent
    stands still, in view, gives up after 3 doors or WBOT_WALK_PATIENCE ticks moving without reaching a tile nearer the goal than the nearest
    so far (a step the field takes that an opened door's leaf walls: the route ends a tile back and the field sends it there again). It waits only on an interaction it started: one already running when its goal was
    set (a full miner's rock) it walks away from. Where the field has no distance (outside its layers or cut off in them) it walks the exit
    field (every known area, toward the Lumbridge spawn) instead; FAR, with no class and the bot blind for the tick, where
    neither has one. */
static inline WbotWalk wbot_walk(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int gx, int gy, int gp,
                                 int r, const WbotField* field, int act[WHEAD_N]) {
    if (v->modal != WORLD_MODAL_NONE) {
        b->ge_wait = 0;
        return WBOT_FAR;
    }
    if (v->plane == gp && wbot_cheb(v->x, v->y, gx, gy) <= r) return WBOT_THERE;
    if (v->plane == 0 && gp == 0 && v->coins < 9 && !v->interact && v->y >= 3117 && v->y < 3326 &&
        (v->x >= 3268 || (v->x >= 3266 && v->y >= 3236)) && v->x <= 3335 && gx < 3268) {
        gx = 3272, gy = 3328, r = 1, field = bs->alkharid_detour_field;
    }
    uint32_t d = field ? wbot_field_dist(field, v->x, v->y, v->plane) : (uint32_t)wbot_cheb(v->x, v->y, gx, gy);
    if (field && d == WBOT_INF) {
        d = wbot_field_dist(&bs->exit, v->x, v->y, v->plane);
        if (d == WBOT_INF) {
            b->blind = 1;
            return WBOT_FAR;
        }
        field = &bs->exit, gx = WORLD_ENV_SPAWN_X, gy = WORLD_ENV_SPAWN_Y, gp = 0, r = 3;
    }
    if (gx != b->gx || gy != b->gy || gp != b->gp || r != b->gr) {
        b->f = field, b->gx = gx, b->gy = gy, b->gp = gp, b->gr = r;
        b->ld = WBOT_INF, b->still = 0, b->doors_tried = 0, b->inherited_ix = v->interact != 0, b->best_d = WBOT_INF, b->since_best = 0;
    }
    b->inherited_ix &= v->interact != 0;
    int away = b->ld != WBOT_INF && d != WBOT_INF && d > b->ld;
    b->ld = d;
    b->still = v->x == b->lx && v->y == b->ly ? b->still + 1 : 0;
    b->lx = v->x, b->ly = v->y;
    b->since_best = d < b->best_d ? 0 : b->since_best + !b->still;
    b->best_d = d < b->best_d ? d : b->best_d;
    if (b->since_best > WBOT_WALK_PATIENCE) {
        wbot_event(b, v, "walk: WBOT_WALK_PATIENCE moving ticks no nearer the goal");
        b->gx = b->gy = -1;
        return WBOT_STUCK;
    }
    if (v->route && b->still < 4 && !away) return WBOT_GOING;
    if (v->interact && !b->inherited_ix && b->still < 8) return WBOT_GOING;
    uint64_t nz_door_mask = 0, nz_edge_mask = 0;
    if (b->f) {
        uint32_t key = ((uint32_t)v->plane << 24) | (((uint32_t)v->x >> 3) << 12) | ((uint32_t)v->y >> 3);
        uint32_t nmask = bs->near_zone_mask;
        uint32_t slot = ((key ^ (key >> 16)) * 0x9E3779B1u) & nmask;
        for (;;) {
            uint32_t k = bs->near_zones[slot].key;
            if (k == key) {
                nz_door_mask = bs->near_zones[slot].door_near_mask;
                nz_edge_mask = bs->near_zones[slot].edge_near_mask;
                break;
            }
            if (k == 0xFFFFFFFFu) break;
            slot = (slot + 1u) & nmask;
        }
    }
    uint64_t nbit = 1ull << ((((uint32_t)v->y & 7u) << 3) | ((uint32_t)v->x & 7u));
    int near_door = b->f && b->doors_tried < 3 && (nz_door_mask & nbit) != 0;
    int door = near_door ? wbot_door_class(bs, b, v, obs, mask, 1) : 0;
    if (door) {
        b->doors_tried++;
        act[WHEAD_PRIMARY] = door;
        return WBOT_GOING;
    }
    int near_edge = b->f && (nz_edge_mask & nbit) != 0;
    uint32_t best = 0;
    int c = b->still >= 6 ? 0 : wbot_walk_class(bs, b, v, mask, d, near_edge ? &best : NULL);
    int x = near_edge ? wbot_edge_class(bs, b, v, obs, mask, d, c ? best : WBOT_INF) : 0;
    if (x) {
        act[WHEAD_PRIMARY] = x;
        return WBOT_GOING;
    }
    if (!c) {
        door = wbot_door_class(bs, b, v, obs, mask, 0);
        if (!door || b->doors_tried >= 3 || b->still > 40) {
            wbot_event(b, v, "walk: no walk class improves and no door to open");
            b->gx = b->gy = -1;
            return WBOT_STUCK;
        }
        b->doors_tried++;
        b->still = 0;
        act[WHEAD_PRIMARY] = door;
        return WBOT_GOING;
    }
    act[WHEAD_PRIMARY] = c;
    return WBOT_GOING;
}

/* ---- entity classes from the obs records ---- */

/** Loc slot whose shown def opens the bank or is a facility in fac, its first legal op class, 0 for none. */
static inline int wbot_loc_class(const WbotStatic* bs, const uint8_t* obs, const uint8_t* mask, uint16_t fac, int bank) {
    for (int k = 0; k < WOBS_LOCS; k++) {
        uint32_t id = wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES);
        if (!id) break;
        if (bank && bs->shown_bank[id - 1] && mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + bs->shown_bank[id - 1] - 1])
            return WACT_LOC + k * WOBS_OPS + bs->shown_bank[id - 1] - 1;
        if (!(bs->shown_fac[id - 1] & fac) || (bs->shown_fac[id - 1] & SKILL_FACILITY_RANGE_LUMBRIDGE)) continue;
        for (int op = 0; op < WOBS_OPS; op++)
            if (mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + op]) return WACT_LOC + k * WOBS_OPS + op;
    }
    return 0;
}

/** Npc slot class with role (WE_ROLE_*, shop as wbot_npc_role_op) or, with role 0, the shrimp net op of a fishing spot. */
static inline int wbot_npc_class(const WbotStatic* bs, const uint8_t* obs, const uint8_t* mask, WeRole role, uint16_t shop) {
    for (int k = 0; k < WOBS_NPCS; k++) {
        uint32_t row = wbot_rec_id(obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES);
        if (!row) break;
        uint16_t npc = WORLD_ENV_NPC[row].npc;
        uint8_t op = role ? wbot_npc_role_op(npc, role, shop) : wbot_net_op(bs, npc);
        if (op && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + op - 1]) return WACT_NPC + k * WOBS_OPS + op - 1;
    }
    return 0;
}

/** IFACE class with COUNT amount amt, both checked against the mask (0 when either is masked). */
static inline int wbot_iface(const uint8_t* mask, int c, int amt, int act[WHEAD_N]) {
    if (!mask[WMASK_IFACE + c] || (amt >= 0 && !mask[WMASK_COUNT + amt + 1])) return 0;
    act[WHEAD_IFACE] = c;
    act[WHEAD_COUNT] = amt + 1;
    return 1;
}

/* ---- shared routines ---- */

/* First loss has no Close button. Follow only the displayed topics, never an ordinary reclaim slot. */
static inline int wbot_office_intro(const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (obs[WOBS_SELF_MODAL] != WOBS_MODAL_OFFICE) return 0;
    for (int k = 0; k <= WOBS_OFFICE_INTRO_LEAVE - WOBS_OFFICE_INTRO_FEE; k++)
        if (obs[WOBS_MH_AT + WOBS_OFFICE_INTRO_FEE + k] && wbot_iface(mask, WIF_WIN + k, -1, act)) return 1;
    return 0;
}

typedef int (*WbotKeep)(const WbotStatic* bs, uint16_t obj);

/** In the bank: deposits the first inventory slot whose obj keep refuses. 0 when nothing is left to deposit. */
static inline int wbot_deposit(const WbotStatic* bs, const WbotView* v, const uint8_t* mask, WbotKeep keep, int act[WHEAD_N]) {
    for (int i = 0; i < WOBS_INV; i++)
        if (v->inv[i] != OSRS_OBJ_NONE && !keep(bs, v->inv[i]) && wbot_iface(mask, WIF_INV + i, WE_AMT_ALL, act)) return 1;
    return 0;
}

/** Walks to the site of kind nearest the service anchor and clicks its bank, facility or role class once in view, opening a closed door
    in view when the last click could not reach it. */
static inline void wbot_open(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, WsiteKind kind,
                             int act[WHEAD_N]) {
    if (v->modal != WORLD_MODAL_NONE) return;
    const Wsite* s = bs->service[b->at][kind];
    int c = wbot_cheb(v->x, v->y, s->x, s->y) > 12 ? 0
            : kind == WSITE_BANK                  ? wbot_loc_class(bs, obs, mask, 0, 1)
            : kind == WSITE_FURNACE               ? wbot_loc_class(bs, obs, mask, SKILL_FACILITY_FURNACE, 0)
            : kind == WSITE_COOK                  ? wbot_loc_class(bs, obs, mask, SKILL_FACILITY_FIRE | SKILL_FACILITY_RANGE, 0)
            : kind == WSITE_ANVIL                 ? wbot_loc_class(bs, obs, mask, SKILL_FACILITY_ANVIL, 0)
            : kind == WSITE_WHEEL                 ? wbot_loc_class(bs, obs, mask, SKILL_FACILITY_SPINNING_WHEEL, 0)
                                                  : 0;
    if (!c && wbot_cheb(v->x, v->y, s->x, s->y) <= 12)
        c = kind == WSITE_BANK      ? wbot_npc_class(bs, obs, mask, WE_ROLE_BANK, 0)
            : kind == WSITE_GENERAL ? wbot_npc_class(bs, obs, mask, WE_ROLE_SHOP, WBOT_ANY_GENERAL)
            : kind == WSITE_GE      ? wbot_npc_class(bs, obs, mask, WE_ROLE_EXCHANGE, 0)
                                    : 0;
    if (c) {
        int door = obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT) ? wbot_door_class(bs, b, v, obs, mask, 0) : 0;
        if (door) act[WHEAD_PRIMARY] = door;
        else if (!v->interact && !v->route) act[WHEAD_PRIMARY] = c;
        return;
    }
    if (wbot_walk(bs, b, v, obs, mask, s->x, s->y, s->plane, 3, bs->service_field[b->at][kind], act) == WBOT_THERE && !c) {
        int door = wbot_door_class(bs, b, v, obs, mask, 0);
        if (door) act[WHEAD_PRIMARY] = door;
        else wbot_event(b, v, "at the site, no legal class for it in view");
    }
}

/** Gathers out at the nearest loc in view with a legal op that is an undepleted work site of the bot (one the engine could not reach
    is marked depleted for 500 ticks), else walks to the nearest site of kind not marked depleted; a site in plain view (Chebyshev 6)
    without its loc is marked depleted for 50 ticks. */
static inline void wbot_gather(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, WsiteKind kind,
                               uint16_t out, int act[WHEAD_N]) {
    if (v->modal != WORLD_MODAL_NONE || v->interact == WORLD_TARGET_LOC || v->route) return;
    for (int k = 0; k < WOBS_LOCS; k++) {
        const uint8_t* rec = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
        uint32_t id = wbot_rec_id(rec);
        if (!id) break;
        int x = v->x + wobs_off_decode(rec[2]), y = v->y + wobs_off_decode(rec[3]), site = 0;
        if (bs->shown_out[id - 1] != out || wbot_depleted(b, x, y)) continue;
        for (uint32_t i = 0; i < bs->n_work[b->at] && !site; i++) site = bs->work[b->at][i].x == x && bs->work[b->at][i].y == y;
        for (int op = 0; op < WOBS_OPS && site; op++) {
            if (!mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + op]) continue;
            if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) wbot_mark_depleted(b, x, y, 500);
            else act[WHEAD_PRIMARY] = WACT_LOC + k * WOBS_OPS + op;
            return;
        }
    }
    const Wsite* s = wbot_site_near(bs, b, kind, out, 0, v->x, v->y);
    if (!s) {
        wbot_event(b, v, "gather: no undepleted site near the anchor");
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        return;
    }
    if (wbot_cheb(v->x, v->y, s->x, s->y) <= 6) {
        wbot_mark_depleted(b, s->x, s->y, 50);
        return;
    }
    if (wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 4, bs->work_field[b->at][s - bs->work[b->at]], act) == WBOT_STUCK)
        wbot_mark_depleted(b, s->x, s->y, 500);
}

/* ---- kinds ---- */

static int wbot_keep_axe(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & WBOT_OBJ_AXE) != 0; }
static int wbot_keep_axe_coins(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & WBOT_OBJ_AXE) || obj == WORLD_ENV_COINS; }
static int wbot_keep_net(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & WBOT_OBJ_NET) != 0; }
static int wbot_keep_pickaxe(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & WBOT_OBJ_PICKAXE) != 0; }

/** The tree output the woodcutting level and skill's level (at least cap per tree) reach with an undepleted gather site of the bot,
    highest level first. */
static inline uint16_t wbot_tree(const WbotStatic* bs, const WbotState* b, const WbotView* v, int skill, const uint8_t cap[3]) {
    for (int i = 0; i < 3; i++)
        if (v->level[OSRS_SKILL_WOODCUTTING] >= bs->tree_level[i] && v->level[skill] >= cap[i] && wbot_site_near(bs, b, WSITE_TREE, bs->tree_out[i], 0, b->ax, b->ay))
            return bs->tree_out[i];
    return bs->tree_out[2];
}

static inline void wbot_woodcut(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (v->modal == WORLD_MODAL_BANK && wbot_deposit(bs, v, mask, wbot_keep_axe, act)) {
        b->doing = "bank: deposit";
        return;
    }
    if (v->used == WOBS_INV) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    b->doing = "chop";
    wbot_gather(bs, b, v, obs, mask, WSITE_TREE, wbot_tree(bs, b, v, OSRS_SKILL_WOODCUTTING, bs->tree_level), act);
}

static inline int wbot_raw(const WbotStatic* bs, const WbotView* v) {
    int n = 0;
    for (int i = 0; i < WOBS_INV; i++) n += v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & WBOT_OBJ_COOKABLE);
    return n;
}

static inline void wbot_fish_cook(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, WbotKeep keep,
                                  int act[WHEAD_N]) {
    int raw = wbot_raw(bs, v);
    if (v->modal == WORLD_MODAL_BANK && wbot_deposit(bs, v, mask, keep, act)) {
        b->doing = "bank: deposit";
        return;
    }
    if (v->modal == WORLD_MODAL_MAKE && wbot_iface(mask, WIF_WIN + 0, WE_AMT_ALL, act)) {
        b->doing = "cook: make all";
        b->cook_last = b->t, b->cook_raw = (uint32_t)raw;
        return;
    }
    if ((uint32_t)raw != b->cook_raw) b->cook_raw = (uint32_t)raw, b->cook_last = b->t;
    b->cooking = raw && (b->cooking || v->used == WOBS_INV);
    if (b->cooking) {
        b->doing = "cook";
        if (b->t - b->cook_last < 6 && v->modal == WORLD_MODAL_NONE && b->cook_last) return;
        wbot_open(bs, b, v, obs, mask, WSITE_COOK, act);
        if (act[WHEAD_PRIMARY] >= WACT_LOC) b->cook_last = b->t;
        return;
    }
    if (v->used == WOBS_INV) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    b->doing = "fish";
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    int c = wbot_npc_class(bs, obs, mask, (WeRole)0, 0);
    if (c) {
        act[WHEAD_PRIMARY] = c;
        return;
    }
    const Wsite* s = wbot_site_near(bs, b, WSITE_SPOT, 0, 0, v->x, v->y);
    if (!s) {
        wbot_event(b, v, "fish: no spot site near the anchor");
        return;
    }
    if (wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 3, bs->work_field[b->at][s - bs->work[b->at]], act) == WBOT_THERE)
        wbot_event(b, v, "fish: at the spot site, no spot in view");
}

static inline int wbot_selected_inv(const uint8_t* obs) {
    if (obs[WOBS_SEL_AT] == 128) {
        for (int i = 0; i < WOBS_INV; i++)
            if (obs[WOBS_INV_AT + i * WOBS_INV_BYTES + 3] == 255) return i;
        world_abort("world_bot: item selected without a selected inventory slot");
    }
    return -1;
}

static inline int wbot_inv_use(const uint8_t* mask, int slot, int act[WHEAD_N]) {
    int c = WACT_INV_USE + slot;
    if (!mask[WMASK_INV + c]) return 0;
    act[WHEAD_INV] = c;
    return 1;
}

static inline void wbot_select_inv(const uint8_t* obs, const uint8_t* mask, int slot, int act[WHEAD_N]) {
    int sel = wbot_selected_inv(obs);
    wbot_inv_use(mask, sel >= 0 ? sel : slot, act);
}

/* Selection masks all equipment. Reserve this tick for cancellation even on the first tick, when re-clicking the item is masked. */
static inline int wbot_equip(const uint8_t* obs, const uint8_t* mask, int action, int act[WHEAD_N]) {
    int sel = wbot_selected_inv(obs);
    if (sel >= 0) {
        wbot_inv_use(mask, sel, act);
        return 1;
    }
    if (!mask[WMASK_EQUIP + action]) return 0;
    act[WHEAD_EQUIP] = action;
    return 1;
}

static inline void wbot_mine_smelt(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int cu = wbot_count(v, bs->copper), sn = wbot_count(v, bs->tin);
    if (v->modal == WORLD_MODAL_SHOP) {
        b->doing = "shop: sell";
        for (int i = 0; i < WOBS_INV; i++)
            if (v->inv[i] != OSRS_OBJ_NONE && !wbot_keep_pickaxe(bs, v->inv[i]) && v->inv[i] != WORLD_ENV_COINS &&
                wbot_iface(mask, WIF_INV + i, WE_AMT_50, act))
                return;
    }
    if (v->modal == WORLD_MODAL_MAKE) {
        b->doing = "smelt: make all";
        for (int k = 0; k < WOBS_WIN; k++)
            if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) == (uint32_t)bs->bar + 1u && wbot_iface(mask, WIF_WIN + k, WE_AMT_ALL, act)) {
                b->cook_last = b->t;
                return;
            }
    }
    uint32_t pair = (uint32_t)(cu < sn ? cu : sn);
    if (pair != b->cook_raw) b->cook_raw = pair, b->cook_last = b->t;
    int was = b->cooking;
    b->cooking = pair && (b->cooking || v->used == WOBS_INV || (v->level[OSRS_SKILL_SMITHING] < 5 && pair >= 1));
    b->selling |= (was && !b->cooking) || b->t == 1;
    if (b->cooking) {
        b->doing = "smelt";
        if (b->t - b->cook_last < 8 && v->modal == WORLD_MODAL_NONE && b->cook_last) return;
        int fur = wbot_loc_class(bs, obs, mask, SKILL_FACILITY_FURNACE, 0);
        if (fur && !v->interact && !v->route && obs[WOBS_SEL_AT] != 128) {
            wbot_select_inv(obs, mask, wbot_slot(v, bs->copper), act);
            return;
        }
        wbot_open(bs, b, v, obs, mask, WSITE_FURNACE, act);
        if (act[WHEAD_PRIMARY] >= WACT_LOC) b->cook_last = b->t;
        return;
    }
    int junk = 0;
    for (int i = 0; i < WOBS_INV; i++)
        junk += v->inv[i] != OSRS_OBJ_NONE && !wbot_keep_pickaxe(bs, v->inv[i]) && v->inv[i] != WORLD_ENV_COINS && v->inv[i] != bs->copper &&
                v->inv[i] != bs->tin;
    b->selling = junk && (b->selling || v->used == WOBS_INV);
    if (b->selling) {
        b->doing = "shop: go";
        wbot_open(bs, b, v, obs, mask, WSITE_GENERAL, act);
        return;
    }
    b->doing = "mine";
    wbot_gather(bs, b, v, obs, mask, WSITE_ROCK, cu <= sn ? bs->copper : bs->tin, act);
}

/** The best axe the woodcutting level uses that is held, and the next one up the level reaches (OSRS_OBJ_NONE: none). */
static inline void wbot_axes(const WbotStatic* bs, const WbotView* v, int* held_level, uint16_t* next) {
    *held_level = -1, *next = OSRS_OBJ_NONE;
    for (int i = 0; i < bs->n_axe; i++)
        if ((v->weapon == bs->axe_obj[i] || wbot_count(v, bs->axe_obj[i])) && bs->axe_level[i] > *held_level) *held_level = bs->axe_level[i];
    int next_level = 1000;
    for (int i = 0; i < bs->n_axe; i++)
        if (bs->axe_level[i] > *held_level && bs->axe_level[i] <= v->level[OSRS_SKILL_WOODCUTTING] && bs->axe_level[i] < next_level &&
            wbot_ge_obj(bs->axe_obj[i]))
            next_level = bs->axe_level[i], *next = bs->axe_obj[i];
}

/** Collect fills and refunds before choosing another activity, even when escrow emptied the purse. */
static inline int wbot_ge_pending(WbotState* b, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int open = 0;
    for (int s = 0; s < WOBS_GE; s++) {
        if (!wbot_rec_id(obs + WOBS_GE_AT + s * WOBS_GE_BYTES)) continue;
        open = 1;
        if (wbot_iface(mask, WIF_GE + s * WOBS_GE_OPS + WOBS_GE_COLLECT_ITEMS, -1, act)) break;
    }
    if (!open) {
        b->ge_wait = 0;
        return 0;
    }
    if (act[WHEAD_IFACE] || wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_COLLECT_INV, -1, act) ||
        wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_COLLECT_BANK, -1, act)) {
        b->doing = "ge: collect";
        b->ge_wait = 0;
        return 1;
    }
    b->doing = "ge: wait";
    if (++b->ge_wait > WBOT_GE_WAIT) {
        for (int s = 0; s < WOBS_GE; s++)
            if (wbot_iface(mask, WIF_GE + s * WOBS_GE_OPS + WOBS_GE_ABORT, -1, act)) break;
        b->ge_wait = 0;
        b->ge_resume = b->t + WBOT_GE_PAUSE;
    }
    return 1;
}

/** Use the price shown in setup. With no trade yet, offer the largest entry up to the item's
    ordinary game value and, for a buy, the cash held. Neither price promises a fill. */
static inline void wbot_ge(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, uint16_t buy, int units,
                           WbotKeep keep, int act[WHEAD_N]) {
    const uint8_t* h = obs + WOBS_MH_AT;
    int setup = h[WOBS_MH_A + 1] != 0, side_sell = h[WOBS_MH_A + 2] != 0, chosen = wbot_rec_id(h + WOBS_MH_A + 3) != 0;
    if (setup && chosen) {
        uint16_t obj = (uint16_t)(wbot_rec_id(h + WOBS_MH_A + 3) - 1);
        if (side_sell ? keep(bs, obj) : obj != buy) {
            wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_BACK, -1, act);
            return;
        }
        if (!h[WOBS_MH_A + 6]) {
            int32_t value = osrs_obj_value(obj);
            for (int amt = WE_AMT_ALL - 1; value > 0 && amt >= 0; amt--)
                if (WE_AMOUNT_UNITS[amt] <= (uint32_t)value && (side_sell || WE_AMOUNT_UNITS[amt] <= v->coins) &&
                    wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_PRICE, amt, act)) return;
        } else {
            if (!side_sell && units == 10 && wbot_log_coins(h[WOBS_MH_A + 6]) > v->coins / 10u) units = 1;
            int qty = side_sell ? h[WOBS_MH_A + 5] != 0 : h[WOBS_MH_A + 5] == wobs_log8(units);
            if (!qty) {
                wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_QTY, side_sell ? WE_AMT_ALL : units == 1 ? WE_AMT_1 : WE_AMT_10, act);
                return;
            }
            if (wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_CONFIRM, -1, act)) return;
        }
        b->ge_resume = b->t + WBOT_GE_PAUSE;
        wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_BACK, -1, act);
        return;
    }
    if (setup && !chosen && buy == OSRS_OBJ_NONE) {
        wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_BACK, -1, act);
        return;
    }
    if (setup && !chosen) {
        int letter = wobs_letter(buy);
        if (h[WOBS_MH_A + 8] != letter + 1) {
            wbot_iface(mask, WIF_BTN + WOBS_BTN_LETTER + letter, -1, act);
            return;
        }
        for (int k = 0; k < WOBS_WIN; k++) {
            if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) != (uint32_t)buy + 1u) continue;
            if (wbot_iface(mask, WIF_WIN + k, -1, act)) return;
            b->ge_resume = b->t + WBOT_GE_PAUSE;
            wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_BACK, -1, act);
            return;
        }
        if (!wbot_iface(mask, WIF_BTN + WOBS_BTN_PAGE_DOWN, -1, act)) {
            wbot_event(b, v, "ge: buy item not in its letter's results");
            b->ge_resume = b->t + WBOT_GE_PAUSE;
            wbot_iface(mask, WIF_BTN + WOBS_BTN_GE_BACK, -1, act);
        }
        return;
    }
    for (int i = 0; i < WOBS_INV; i++)
        if (v->inv[i] != OSRS_OBJ_NONE && !keep(bs, v->inv[i]) && wbot_iface(mask, WIF_INV + i, -1, act)) return;
    if (buy != OSRS_OBJ_NONE)
        for (int s = 0; s < WOBS_GE; s++)
            if (wbot_iface(mask, WIF_GE + s * WOBS_GE_OPS + WOBS_GE_BUY, -1, act)) return;
}

static inline void wbot_ge_trade(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int held_level;
    uint16_t next;
    wbot_axes(bs, v, &held_level, &next);
    uint16_t buy = v->coins && v->used < WOBS_INV ? next : OSRS_OBJ_NONE;
    if (v->modal == WORLD_MODAL_BANK) {
        b->doing = "bank: deposit kit";
        if (wbot_deposit(bs, v, mask, wbot_keep_axe_coins, act)) return;
        b->banked_kit = 1;
    }
    if (v->modal == WORLD_MODAL_GE) {
        b->doing = buy != OSRS_OBJ_NONE ? "ge: buy axe" : "ge: sell";
        wbot_ge(bs, b, v, obs, mask, buy, 1, wbot_keep_axe_coins, act);
        return;
    }
    if (!b->banked_kit || (b->t < b->ge_resume && v->used == WOBS_INV)) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    if (b->t >= b->ge_resume && (v->used == WOBS_INV || buy != OSRS_OBJ_NONE || (v->level[OSRS_SKILL_WOODCUTTING] < 5 && wbot_count(v, bs->tree_out[2]) >= 4))) {
        b->doing = "ge: go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    b->doing = "chop";
    wbot_gather(bs, b, v, obs, mask, WSITE_TREE, wbot_tree(bs, b, v, OSRS_SKILL_WOODCUTTING, bs->tree_level), act);
}

/** Slot of the first inventory obj carrying flag, -1 for none. */
static inline int wbot_flag_slot(const WbotStatic* bs, const WbotView* v, uint8_t flag) {
    for (int i = 0; i < WOBS_INV; i++)
        if (v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & flag)) return i;
    return -1;
}

/** Slot of the last held tree output whose skill row the skill's level reaches (cap per tree), -1 for none; their count into n. */
static inline int wbot_log_slot(const WbotStatic* bs, const WbotView* v, int skill, const uint8_t cap[3], int* n) {
    int slot = -1;
    *n = 0;
    for (int i = 0; i < WOBS_INV; i++)
        for (int t = 0; t < 3; t++)
            if (v->inv[i] == bs->tree_out[t] && v->level[skill] >= cap[t]) slot = i, ++*n;
    return slot;
}

/** Uses the obj at slot tool on slot target through the INV Use classes: drops another item's selection, selects the tool, uses it.
    0 with a spell selected or the class masked. */
static inline int wbot_use(const uint8_t* obs, const uint8_t* mask, int tool, int target, int act[WHEAD_N]) {
    if (obs[WOBS_SEL_AT] == 255) return 0;
    int sel = wbot_selected_inv(obs);
    return wbot_inv_use(mask, sel == tool ? target : sel >= 0 ? sel : tool, act);
}

/** Drops the first held obj that is no tool, food or coins. 0 when there is none to drop. */
static inline int wbot_drop_junk(const WbotStatic* bs, const WbotView* v, const uint8_t* mask, int act[WHEAD_N]) {
    for (int i = 0; i < WOBS_INV; i++) {
        if (v->inv[i] == OSRS_OBJ_NONE || v->inv[i] == WORLD_ENV_COINS || (bs->obj[v->inv[i]] & (WBOT_OBJ_TOOLS | WBOT_OBJ_FOOD))) continue;
        int op = wobs_iop_with(v->inv[i], WORLD_ENV_OBJ_VERB_DROP), c = 1 + i * WOBS_OPS + op - 1;
        if (op && mask[WMASK_INV + c]) {
            act[WHEAD_INV] = c;
            return 1;
        }
    }
    return 0;
}

/** Pickpockets an npc in view whose pickpocket row has the highest level among the thieving sites the Thieving level reaches (one the
    engine could not reach is skipped for 20 ticks), else
    walks to the nearest such site (marked depleted for 50 ticks when in plain view without one); a full inventory drops junk first
    (wbot_drop_junk). Without food it rests from a third of its Hitpoints until they are full. Never at Hitpoints the target's max stun hit
    takes to 0: with food it waits for the eat (wbot_act), without it rests until full. */
static inline void wbot_pickpocket(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int food = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD) >= 0;
    b->resting = !food && (b->resting ? v->hp < v->hp_base : v->hp * 3 <= v->hp_base);
    b->doing = b->resting ? "thieve: rest" : "thieve";
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    for (int i = 0; i < WOBS_INV; i++) {
        int open = 1 + i * WOBS_OPS;
        if (mask[WMASK_INV + open] && wso_coin_pouch(v->inv[i])) {
            act[WHEAD_INV] = open;
            return;
        }
    }
    if (b->resting) return;
    if (v->used == WOBS_INV) {
        if (wbot_drop_junk(bs, v, mask, act)) {
            b->doing = "drop for a free slot";
            return;
        }
        int fs = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD);
        if (fs >= 0) {
            if (v->hp < v->hp_base && mask[WMASK_EAT + 1 + fs]) {
                b->doing = "eat for a free slot";
                act[WHEAD_EAT] = 1 + fs;
                return;
            }
            int op = wobs_iop_with(v->inv[fs], WORLD_ENV_OBJ_VERB_DROP), c = 1 + fs * WOBS_OPS + op - 1;
            if (op && mask[WMASK_INV + c]) {
                b->doing = "drop for a free slot";
                act[WHEAD_INV] = c;
                return;
            }
        }
    }
    const Wsite* sites = bs->work[WBOT_THIEVE];
    int tlvl = v->level[OSRS_SKILL_THIEVING];
    int want = bs->thieve_want[tlvl < 0 ? 0 : (tlvl > 255 ? 255 : tlvl)];
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int c = WACT_NPC + k * WOBS_OPS + bs->pick_op[row] - 1, x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (!bs->pick_op[row] || bs->pick_level[row] != want || !mask[WMASK_PRIMARY + c] || wbot_depleted(b, x, y)) continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        if (v->hp <= bs->pick_hit[row]) {
            b->resting = !food;
            b->doing = food ? "thieve: eat first" : "thieve: rest";
            return;
        }
        act[WHEAD_PRIMARY] = c;
        return;
    }
    const Wsite* s = NULL;
    for (uint32_t i = 0; i < bs->n_work[WBOT_THIEVE]; i++)
        if (sites[i].pad == want && !wbot_depleted(b, sites[i].x, sites[i].y) &&
            (!s || wbot_cheb(sites[i].x, sites[i].y, v->x, v->y) < wbot_cheb(s->x, s->y, v->x, v->y)))
            s = &sites[i];
    if (!s) {
        wbot_event(b, v, "thieve: no undepleted site of the level");
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        return;
    }
    if (wbot_cheb(v->x, v->y, s->x, s->y) <= 6) {
        wbot_mark_depleted(b, s->x, s->y, 50);
        return;
    }
    if (wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 4, bs->work_field[WBOT_THIEVE][s - sites], act) == WBOT_STUCK) wbot_mark_depleted(b, s->x, s->y, 500);
}

/** Buys the tool of the lowest missing flag at its seller, one unit with the coins held: pickpockets first while they fall short of
    5/4 of its price. */
static inline void wbot_buy(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, uint8_t missing, int act[WHEAD_N]) {
    const WbotSeller* s = &bs->seller[__builtin_ctz(missing) - 1];
    if (v->coins < s->price + s->price / 4 + 1) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        if (!b->resting) b->doing = "tool: pickpocket coins";
        return;
    }
    if (v->used == WOBS_INV) {
        if (v->modal == WORLD_MODAL_SHOP) return;
        if (v->modal == WORLD_MODAL_NONE) {
            if (wbot_drop_junk(bs, v, mask, act)) {
                b->doing = "drop for a free slot";
                return;
            }
            int fs = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD);
            if (fs >= 0) {
                int op = wobs_iop_with(v->inv[fs], WORLD_ENV_OBJ_VERB_DROP), c = 1 + fs * WOBS_OPS + op - 1;
                if (op && mask[WMASK_INV + c]) {
                    b->doing = "drop for a free slot";
                    act[WHEAD_INV] = c;
                    return;
                }
            }
        }
    }
    b->doing = "tool: buy";
    if (v->modal == WORLD_MODAL_SHOP) {
        for (int k = 0; k < WOBS_WIN; k++)
            if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) == (uint32_t)s->obj + 1u && wbot_iface(mask, WIF_WIN + k, WE_AMT_1, act)) return;
        return;
    }
    int c = wbot_cheb(v->x, v->y, s->x, s->y) <= 12 ? wbot_npc_class(bs, obs, mask, WE_ROLE_SHOP, s->shop) : 0;
    if (c) {
        if (!v->interact && !v->route) act[WHEAD_PRIMARY] = c;
        return;
    }
    if (wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 3, s->field, act) == WBOT_THERE && !c) wbot_event(b, v, "tool: at the seller, not in view");
}

static const uint8_t WBOT_TOOL[WBOT_KINDS] = {
    WBOT_OBJ_AXE, WBOT_OBJ_NET, WBOT_OBJ_PICKAXE, WBOT_OBJ_AXE, WBOT_OBJ_AXE | WBOT_OBJ_TINDERBOX, 0,
    WBOT_OBJ_AXE | WBOT_OBJ_KNIFE, 0, WBOT_OBJ_PICKAXE | WBOT_OBJ_HAMMER, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, WBOT_OBJ_AXE | WBOT_OBJ_HAMMER, 0};

/** The kind's tools. One a death took (gone on the tick the grave renewed) is in the grave until it is held again or the grave is gone:
    the grave class in view, else a walk to the grave the obs points at. Any other missing tool is bought. 1 while that takes the tick, 0
    with every tool held. */
static inline int wbot_tools(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    uint8_t need = WBOT_TOOL[b->kind];
    if (b->kind == WBOT_CONSTRUCTION && v->plane == WCN_PLANE && wcn_house_of(bs->s, (uint32_t)v->x, (uint32_t)v->y) >= 0)
        return 0; /* Leave via the portal before going shopping. */
    if (b->kind == WBOT_SMITH) {
        need = wbot_slot(v, bs->bar) >= 0 ? WBOT_OBJ_HAMMER : WBOT_OBJ_PICKAXE;
        if ((b->cooking || v->used == WOBS_INV || v->level[OSRS_SKILL_SMITHING] < 5) &&
            wbot_slot(v, bs->copper) >= 0 && wbot_slot(v, bs->tin) >= 0) need = 0;
    }
    uint8_t held = v->weapon == OSRS_OBJ_NONE ? 0 : bs->obj[v->weapon] & need;
    for (int i = 0; i < WOBS_INV; i++)
        if (v->inv[i] != OSRS_OBJ_NONE) held |= bs->obj[v->inv[i]] & need;
    uint8_t ticks = obs[WOBS_SELF_GRAVE] ? obs[WOBS_SELF_GRAVE_TICKS] : 0;
    if (!obs[WOBS_SELF_GRAVE]) b->grave_tools = 0;
    else if (ticks > b->grave_ticks) b->grave_tools |= b->held & ~held;
    b->grave_tools &= ~held;
    b->grave_ticks = ticks, b->held = held;
    uint8_t missing = need & ~held;
    if (!missing) return 0;
    if (v->interact == WORLD_TARGET_GRAVE || ((b->grave_tools & missing) && obs[WOBS_SELF_GRAVE] == 255)) {
        b->doing = "grave: loot";
        if (v->interact == WORLD_TARGET_GRAVE || v->route || v->modal != WORLD_MODAL_NONE) return 1;
        if (mask[WMASK_PRIMARY + WACT_GRAVE]) {
            act[WHEAD_PRIMARY] = WACT_GRAVE;
            return 1;
        }
        int gx = v->x + obs[WOBS_SELF_GRAVE_DX] - 128, gy = v->y + obs[WOBS_SELF_GRAVE_DY] - 128;
        wbot_walk(bs, b, v, obs, mask, gx, gy, v->plane, 2, NULL, act);
        return 1;
    }
    wbot_buy(bs, b, v, obs, mask, missing, act);
    return 1;
}

static int wbot_keep_net_food(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & (WBOT_OBJ_NET | WBOT_OBJ_FOOD)) || obj == WORLD_ENV_COINS; }

/** Drops the first held obj that keep refuses (coins always kept). 0 when none. */
static inline int wbot_drop_keep(const WbotStatic* bs, const WbotView* v, const uint8_t* mask, WbotKeep keep, int act[WHEAD_N]) {
    for (int i = 0; i < WOBS_INV; i++) {
        if (v->inv[i] == OSRS_OBJ_NONE || v->inv[i] == WORLD_ENV_COINS || keep(bs, v->inv[i])) continue;
        int op = wobs_iop_with(v->inv[i], WORLD_ENV_OBJ_VERB_DROP), c = 1 + i * WOBS_OPS + op - 1;
        if (op && mask[WMASK_INV + c]) {
            act[WHEAD_INV] = c;
            return 1;
        }
    }
    return 0;
}

/** Food: buys a net when it has none, then fishes and cooks at the fishing kind's sites, dropping burnt fish / junk instead of walking to Draynor Bank. */
static inline void wbot_forage(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (wbot_flag_slot(bs, v, WBOT_OBJ_NET) < 0) {
        wbot_buy(bs, b, v, obs, mask, WBOT_OBJ_NET, act);
        return;
    }
    b->at = WBOT_FISH_COOK;
    if (v->modal == WORLD_MODAL_NONE && !wbot_raw(bs, v) && v->used > WOBS_INV - 10 && wbot_drop_keep(bs, v, mask, wbot_keep_net_food, act)) {
        b->doing = "forage: drop junk";
        return;
    }
    if (v->modal == WORLD_MODAL_BANK) {
        if (wbot_deposit(bs, v, mask, wbot_keep_net_food, act)) {
            b->doing = "bank: deposit";
            return;
        }
        int food = 0, fslot = -1;
        for (int i = 0; i < WOBS_INV; i++)
            if (v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & WBOT_OBJ_FOOD)) food++, fslot = i;
        if (fslot >= 0 && (food > 16 || v->used > WOBS_INV - 4) && wbot_iface(mask, WIF_INV + fslot, WE_AMT_1, act)) {
            b->doing = "bank: deposit";
            return;
        }
    }
    wbot_fish_cook(bs, b, v, obs, mask, wbot_keep_net_food, act);
}

/** Pickpockets while it holds food. Out of food at a third of its Hitpoints it forages (wbot_forage) until no raw fish is left and 10
    foods are held. */
static inline void wbot_thieve(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int food = 0;
    for (int i = 0; i < WOBS_INV; i++) food += v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & WBOT_OBJ_FOOD);
    b->foraging = b->foraging ? wbot_raw(bs, v) || food < 10 : !food && v->hp * 3 <= v->hp_base;
    if (!b->foraging) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        return;
    }
    wbot_forage(bs, b, v, obs, mask, act);
}

static const int8_t WBOT_STEP_OFF[8][2] = {{-3, 0}, {3, 0}, {0, -3}, {0, 3}, {-3, -3}, {3, 3}, {-3, 3}, {3, -3}};

/** Chops until the inventory is full, then lights every log the Firemaking level burns (the tinderbox used on it), walking 3 tiles off
    a tile that refuses the fire; full with nothing to burn, drops junk. */
static inline void wbot_firemake(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int n, log = wbot_log_slot(bs, v, OSRS_SKILL_FIREMAKING, bs->tree_fire, &n);
    b->cooking = n && (b->cooking || v->used == WOBS_INV);
    if (!n && v->used == WOBS_INV && wbot_drop_junk(bs, v, mask, act)) {
        b->doing = "drop for a free slot";
        return;
    }
    if (!b->cooking) {
        b->doing = "chop";
        wbot_gather(bs, b, v, obs, mask, WSITE_TREE, wbot_tree(bs, b, v, OSRS_SKILL_FIREMAKING, bs->tree_fire), act);
        return;
    }
    b->doing = "fire: light";
    if (v->interact || v->route) return;
    if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_NOTHING_INTERESTING * (256 / WORLD_MSG_COUNT)) {
        for (int k = 0; k < 8; k++) {
            const int8_t* d = WBOT_STEP_OFF[(b->t + (uint32_t)k) % 8];
            int c = WACT_WALK + (d[0] + WOBS_GRID_R) * WOBS_GRID + d[1] + WOBS_GRID_R;
            if (mask[WMASK_PRIMARY + c]) {
                act[WHEAD_PRIMARY] = c;
                return;
            }
        }
    }
    wbot_use(obs, mask, wbot_flag_slot(bs, v, WBOT_OBJ_TINDERBOX), log, act);
}

static int wbot_keep_axe_knife(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & (WBOT_OBJ_AXE | WBOT_OBJ_KNIFE)) != 0; }

/** Woodcutting with a knife: a full inventory is fletched (the knife on a log, the make-X product of the highest level the Fletching
    level reaches, All), the products banked with the axe and knife kept. */
static inline void wbot_fletch(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (v->modal == WORLD_MODAL_BANK && wbot_deposit(bs, v, mask, wbot_keep_axe_knife, act)) {
        b->doing = "bank: deposit";
        return;
    }
    if (v->modal == WORLD_MODAL_MAKE) {
        b->doing = "fletch: make all";
        int pick = -1;
        for (int k = 0; k < WOBS_WIN; k++) {
            const uint8_t* r = obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
            if (mask[WMASK_IFACE + WIF_WIN + k] && (pick < 0 || r[3] > obs[WOBS_MREC_AT + pick * WOBS_MREC_BYTES + 3])) pick = k;
        }
        if (pick >= 0 && wbot_iface(mask, WIF_WIN + pick, WE_AMT_ALL, act)) {
            b->cook_last = b->t;
            return;
        }
    }
    int n, log = wbot_log_slot(bs, v, OSRS_SKILL_FLETCHING, bs->tree_fletch, &n);
    if ((uint32_t)n != b->cook_raw) b->cook_raw = (uint32_t)n, b->cook_last = b->t;
    b->cooking = n && (b->cooking || v->used == WOBS_INV);
    if (b->cooking) {
        b->doing = "fletch";
        if ((b->t - b->cook_last < 10 && v->modal == WORLD_MODAL_NONE && b->cook_last) || v->interact || v->route) return;
        if (wbot_use(obs, mask, wbot_flag_slot(bs, v, WBOT_OBJ_KNIFE), log, act) && act[WHEAD_INV] == WACT_INV_USE + log) b->cook_last = b->t;
        return;
    }
    if (v->used == WOBS_INV) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    b->doing = "chop";
    wbot_gather(bs, b, v, obs, mask, WSITE_TREE, wbot_tree(bs, b, v, OSRS_SKILL_FLETCHING, bs->tree_fletch), act);
}

/** The stance slot (0 accurate, 1 aggressive, 3 defensive: the unarmed tab) training the lowest of Attack, Strength and Defence, set
    through SIDE when the tick leaves the head free. */
static inline void wbot_stance(const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    static const uint8_t SKILL[3] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE}, SLOT[3] = {0, 1, 3};
    int want = 0, cur = 0;
    for (int k = 1; k < 3; k++)
        if (v->level[SKILL[k]] < v->level[SKILL[want]]) want = k;
    for (int k = 0; k < 3; k++)
        if (obs[WOBS_SIDE_AT + WOBS_PRAYERS + k] == 255) cur = k + 1;
    if (cur != SLOT[want] && !act[WHEAD_SIDE] && mask[WMASK_SIDE + WACT_SIDE_STYLE + SLOT[want]]) act[WHEAD_SIDE] = WACT_SIDE_STYLE + SLOT[want];
}

/** Kills the npcs of its sites of kind (kill: chickens; fight: those of combat level want) within its work radius that it reaches without a
    door (wbot_reaches) in the stance of wbot_stance (one the engine could not reach is skipped for 20 ticks), takes bones in view and buries them, dropping junk when full; at
    half Hitpoints with no food it starts no fight until three quarters are back; with nothing in view walks to the nearest such site
    (marked depleted for 50 ticks when in plain view without one). */
static inline void wbot_kill_bury(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, WsiteKind kind, uint8_t want,
                                  int act[WHEAD_N]) {
    wbot_stance(v, obs, mask, act);
    b->doing = "fight";
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    int food = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD) >= 0;
    b->resting = !food && (b->resting ? v->hp * 4 < v->hp_base * 3 : v->hp * 2 <= v->hp_base);
    int bone = wbot_slot(v, bs->bones);
    for (int op = 1; op <= WOBS_OPS && bone >= 0; op++) {
        int c = 1 + bone * WOBS_OPS + op - 1;
        if (wtab_kind(WORLD_ENV_OBJ_OPS[bs->bones], op - 1) == WORLD_ENV_OBJ_VERB_OTHER && mask[WMASK_INV + c]) {
            b->doing = "bury";
            act[WHEAD_INV] = c;
            return;
        }
    }
    if (v->used == WOBS_INV) {
        if (wbot_drop_junk(bs, v, mask, act)) {
            b->doing = "drop for a free slot";
            return;
        }
        int fs = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD);
        if (fs >= 0) {
            if (v->hp < v->hp_base && mask[WMASK_EAT + 1 + fs]) {
                b->doing = "eat for a free slot";
                act[WHEAD_EAT] = 1 + fs;
                return;
            }
            int op = wobs_iop_with(v->inv[fs], WORLD_ENV_OBJ_VERB_DROP), c = 1 + fs * WOBS_OPS + op - 1;
            if (op && mask[WMASK_INV + c]) {
                b->doing = "drop for a free slot";
                act[WHEAD_INV] = c;
                return;
            }
        }
    }
    for (int k = 0; k < WOBS_OBJS; k++) {
        uint32_t id = wbot_rec_id(obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES);
        if (!id) break;
        for (int op = 0; op < WOBS_OPS && id == (uint32_t)bs->bones + 1u; op++)
            if (mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + op]) {
                b->doing = "take bones";
                act[WHEAD_PRIMARY] = WACT_OBJ + k * WOBS_OPS + op;
                return;
            }
    }
    if (b->resting) {
        b->doing = "rest";
        return;
    }
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int c = WACT_NPC + k * WOBS_OPS + bs->attack_op[row] - 1, x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (!(kind == WSITE_KILL ? bs->kill[row] : bs->attack_op[row] && bs->npc_combat[row] == want) || !mask[WMASK_PRIMARY + c] ||
            wbot_cheb(x, y, b->ax, b->ay) > WBOT_WORK[b->kind][2] || wbot_depleted(b, x, y) || !wbot_reaches(bs, v->x, v->y, x, y, v->plane))
            continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        b->doing = "attack";
        act[WHEAD_PRIMARY] = c;
        return;
    }
    b->doing = "kill: walk";
    const Wsite* s = wbot_site_near(bs, b, kind, 0, want, v->x, v->y);
    if (!s) {
        wbot_event(b, v, "kill: no undepleted site");
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        return;
    }
    if (wbot_cheb(v->x, v->y, s->x, s->y) <= 6) {
        int other = 0;
        for (uint32_t i = 0; i < bs->n_work[b->at] && !other; i++) {
            const Wsite* o = &bs->work[b->at][i];
            other = o != s && o->kind == kind && (!want || o->pad == want);
        }
        if (other) wbot_mark_depleted(b, s->x, s->y, 50);
        else b->doing = "kill: wait";
        return;
    }
    if (wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 1, bs->work_field[b->at][s - bs->work[b->at]], act) == WBOT_STUCK) wbot_mark_depleted(b, s->x, s->y, 500);
}

/** Fights the npcs of its fight sites of the highest combat level at most 3/4 of its own (wbot_kill_bury) while it holds food; out of
    food it forages (wbot_forage) until no raw fish is left and 10 foods are held. */
static inline void wbot_combat(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int food = 0;
    for (int i = 0; i < WOBS_INV; i++) food += v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & WBOT_OBJ_FOOD);
    b->foraging = b->foraging ? wbot_raw(bs, v) || food < 10 : !food;
    if (b->foraging) {
        wbot_forage(bs, b, v, obs, mask, act);
        return;
    }
    int cb = v->combat;
    uint8_t want = bs->combat_want[cb < 0 ? 0 : (cb > 259 ? 259 : cb)];
    wbot_kill_bury(bs, b, v, obs, mask, WSITE_FIGHT, want, act);
}

static int wbot_keep_pickaxe_hammer(const WbotStatic* bs, uint16_t obj) { return (bs->obj[obj] & (WBOT_OBJ_PICKAXE | WBOT_OBJ_HAMMER)) != 0; }

/** Mines copper and tin to a full inventory, smelts every pair at the furnace, smiths the bars at the anvil into the make-X product of
    the highest level the Smithing level reaches (All), then banks all but the pickaxe and hammer. */
static inline void wbot_mine_smith(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int cu = wbot_count(v, bs->copper), sn = wbot_count(v, bs->tin), bars = wbot_count(v, bs->bar);
    if (v->modal == WORLD_MODAL_BANK && wbot_deposit(bs, v, mask, wbot_keep_pickaxe_hammer, act)) {
        b->doing = "bank: deposit";
        return;
    }
    if (v->modal == WORLD_MODAL_MAKE) {
        int pick = -1;
        for (int k = 0; k < WOBS_WIN; k++) {
            const uint8_t* r = obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
            uint32_t id = wbot_rec_id(r);
            if (!id) break;
            if (!mask[WMASK_IFACE + WIF_WIN + k]) continue;
            if (b->cooking ? id == (uint32_t)bs->bar + 1u
                           : pick < 0 || r[3] > obs[WOBS_MREC_AT + pick * WOBS_MREC_BYTES + 3])
                pick = k;
        }
        b->doing = b->cooking ? "smelt: make all" : "smith: make all";
        if (pick >= 0 && wbot_iface(mask, WIF_WIN + pick, WE_AMT_ALL, act)) {
            b->cook_last = b->t;
            return;
        }
    }
    uint32_t pair = (uint32_t)(cu < sn ? cu : sn);
    b->cooking = pair && (b->cooking || v->used == WOBS_INV || (v->level[OSRS_SKILL_SMITHING] < 5 && pair >= 1));
    uint32_t n = b->cooking ? pair : (uint32_t)bars;
    if (n != b->cook_raw) b->cook_raw = n, b->cook_last = b->t;
    if (b->cooking || bars) {
        b->doing = b->cooking ? "smelt" : "smith";
        if (b->t - b->cook_last < 8 && v->modal == WORLD_MODAL_NONE && b->cook_last) return;
        WsiteKind at = b->cooking ? WSITE_FURNACE : WSITE_ANVIL;
        int loc = wbot_loc_class(bs, obs, mask, b->cooking ? SKILL_FACILITY_FURNACE : SKILL_FACILITY_ANVIL, 0);
        if (loc && !v->interact && !v->route && obs[WOBS_SEL_AT] != 128) {
            wbot_select_inv(obs, mask, wbot_slot(v, b->cooking ? bs->copper : bs->bar), act);
            return;
        }
        wbot_open(bs, b, v, obs, mask, at, act);
        if (act[WHEAD_PRIMARY] >= WACT_LOC) b->cook_last = b->t;
        return;
    }
    if (v->used == WOBS_INV) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    b->doing = "mine";
    wbot_gather(bs, b, v, obs, mask, WSITE_ROCK, cu <= sn ? bs->copper : bs->tin, act);
}

static int wbot_keep_all(const WbotStatic* bs, uint16_t obj) { return bs && obj != OSRS_OBJ_NONE; }

static inline int wbot_ge_sellable(const WbotStatic* bs, const WbotView* v, WbotKeep keep) {
    for (int i = 0; i < WOBS_INV; i++) {
        uint16_t o = v->inv[i];
        if (o == OSRS_OBJ_NONE || keep(bs, o)) continue;
        if (wbot_ge_obj(o)) return 1;
    }
    return 0;
}

static int wbot_keep_runes(const WbotStatic* bs, uint16_t obj) {
    return obj == bs->talisman || obj == bs->pure || obj == bs->essence || obj == WORLD_ENV_COINS;
}

/** The class of a loc record in view whose shown def is shown, its first legal op; 0 for none. */
static inline int wbot_loc_shown_class(const uint8_t* obs, const uint8_t* mask, uint16_t shown) {
    for (int k = 0; k < WOBS_LOCS; k++) {
        uint32_t id = wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES);
        if (!id) break;
        for (int op = 0; op < WOBS_OPS && id - 1 == shown; op++)
            if (mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS + op]) return WACT_LOC + k * WOBS_OPS + op;
    }
    return 0;
}

/** Air runes: budget at least one coin per missing input. Only setup shows the actual offer price. */
static inline void wbot_runes(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int tali = wbot_slot(v, bs->talisman), ess = wbot_count(v, bs->pure) + wbot_count(v, bs->essence), junk = 0;
    if (v->plane == 0 && v->y >= 4800 && v->y < 6400) {
        int altar = ess ? wbot_loc_shown_class(obs, mask, bs->altar_shown) : 0;
        int c = altar ? altar : wbot_loc_shown_class(obs, mask, bs->portal_shown);
        if (c) {
            b->doing = altar ? "runes: craft" : "runes: portal";
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = c;
            return;
        }
    }
    for (int i = 0; i < WOBS_INV; i++) junk |= v->inv[i] != OSRS_OBJ_NONE && !wbot_keep_runes(bs, v->inv[i]);
    if (!junk) b->banked_kit = 1;
    int sellable = b->t >= b->ge_resume && wbot_ge_sellable(bs, v, wbot_keep_runes);
    int batch = v->level[OSRS_SKILL_RUNECRAFT] < 5 ? 2 : 10;
    uint16_t want = tali < 0 ? bs->talisman : bs->pure;
    int units = tali >= 0 && batch - ess >= 10 && v->used <= WOBS_INV - 10 && v->coins >= 10 ? 10 : 1;
    uint32_t missing = (uint32_t)(tali < 0) + (uint32_t)(ess < batch ? batch - ess : 0);
    int budget = v->coins >= missing;
    uint16_t buy = b->t >= b->ge_resume && missing && v->coins >= (uint32_t)units && v->used <= WOBS_INV - units &&
                   (v->modal == WORLD_MODAL_GE || budget) ? want : OSRS_OBJ_NONE;
    int sell_for_coins = !b->banked_kit && !(tali >= 0 && ess) && !budget && sellable;
    if (v->modal == WORLD_MODAL_BANK) {
        b->doing = "bank: deposit kit";
        if (wbot_deposit(bs, v, mask, wbot_keep_runes, act)) return;
        b->banked_kit = 1;
    }
    if (v->modal == WORLD_MODAL_GE) {
        int do_sell = b->banked_kit ? sellable : sell_for_coins;
        uint16_t ge_buy = b->banked_kit ? buy : OSRS_OBJ_NONE;
        b->doing = ge_buy != OSRS_OBJ_NONE ? "ge: buy rune inputs" : "ge: sell";
        wbot_ge(bs, b, v, obs, mask, ge_buy, units, do_sell ? wbot_keep_runes : wbot_keep_all, act);
        return;
    }
    if (sell_for_coins) {
        b->doing = "ge: go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    if ((!b->banked_kit && (budget || (tali >= 0 && ess))) || (b->banked_kit && junk && !sellable && v->used > WOBS_INV - units)) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    b->cooking = tali >= 0 && ess && (b->cooking || !b->banked_kit || buy == OSRS_OBJ_NONE);
    if (b->cooking) {
        b->doing = "runes: ruins";
        const Wsite* s = bs->service[b->at][WSITE_RUINS];
        int k = 0;
        while (k < WOBS_LOCS && wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES) && wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES) - 1 != bs->ruins_shown) k++;
        if (wbot_cheb(v->x, v->y, s->x, s->y) > 12 || k == WOBS_LOCS || !wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES)) {
            wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 3, bs->service_field[b->at][WSITE_RUINS], act);
            return;
        }
        if (v->interact || v->route) return;
        if (obs[WOBS_INV_AT + tali * WOBS_INV_BYTES + 3] != 255) wbot_select_inv(obs, mask, tali, act);
        else if (mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS]) act[WHEAD_PRIMARY] = WACT_LOC + k * WOBS_OPS;
        return;
    }
    if (b->banked_kit && (sellable || buy != OSRS_OBJ_NONE)) {
        b->doing = "ge: go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    wbot_pickpocket(bs, b, v, obs, mask, act);
    if (!b->resting) b->doing = "runes: pickpocket coins";
}

static int wbot_keep_glass_inputs(const WbotStatic* bs, uint16_t obj) { return obj == bs->sand || obj == bs->soda || obj == WORLD_ENV_COINS; }

/** Molten glass: offer for missing inputs and use any pairs already held. */
static inline void wbot_glass(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int sand = wbot_count(v, bs->sand), soda = wbot_count(v, bs->soda), pair = sand < soda ? sand : soda, junk = 0;
    for (int i = 0; i < WOBS_INV; i++) junk |= v->inv[i] != OSRS_OBJ_NONE && !wbot_keep_glass_inputs(bs, v->inv[i]);
    if (!junk) b->banked_kit = 1;
    int sellable = b->t >= b->ge_resume && wbot_ge_sellable(bs, v, wbot_keep_glass_inputs);
    int batch = v->level[OSRS_SKILL_CRAFTING] < 5 ? 2 : 10;
    uint16_t want = sand < batch ? bs->sand : soda < batch ? bs->soda : OSRS_OBJ_NONE;
    int units = batch - (want == bs->sand ? sand : soda) >= 10 && v->used <= WOBS_INV - 10 && v->coins >= 10 ? 10 : 1;
    uint32_t missing = (uint32_t)(sand < batch ? batch - sand : 0) + (uint32_t)(soda < batch ? batch - soda : 0);
    int budget = v->coins >= missing;
    uint16_t buy = b->t >= b->ge_resume && v->coins >= (uint32_t)units && v->used <= WOBS_INV - units && (v->modal == WORLD_MODAL_GE || budget)
                       ? want : OSRS_OBJ_NONE;
    int sell_for_coins = !b->banked_kit && !pair && !budget && sellable;
    if (v->modal == WORLD_MODAL_BANK) {
        b->doing = "bank: deposit kit";
        if (wbot_deposit(bs, v, mask, wbot_keep_glass_inputs, act)) return;
        b->banked_kit = 1;
    }
    if (v->modal == WORLD_MODAL_MAKE) {
        b->doing = "glass: make all";
        for (int k = 0; k < WOBS_WIN; k++)
            if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) == (uint32_t)bs->glass + 1u && wbot_iface(mask, WIF_WIN + k, WE_AMT_ALL, act)) {
                b->cook_last = b->t;
                return;
            }
    }
    if (v->modal == WORLD_MODAL_GE) {
        int do_sell = b->banked_kit ? sellable : sell_for_coins;
        uint16_t ge_buy = b->banked_kit ? buy : OSRS_OBJ_NONE;
        b->doing = ge_buy != OSRS_OBJ_NONE ? "ge: buy glass inputs" : "ge: sell";
        wbot_ge(bs, b, v, obs, mask, ge_buy, units, do_sell ? wbot_keep_glass_inputs : wbot_keep_all, act);
        return;
    }
    if (sell_for_coins) {
        b->doing = "ge: go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    if ((!b->banked_kit && (budget || pair)) || (b->banked_kit && junk && !sellable && v->used > WOBS_INV - units)) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    if ((uint32_t)pair != b->cook_raw) b->cook_raw = (uint32_t)pair, b->cook_last = b->t;
    b->cooking = pair && (b->cooking || !b->banked_kit || buy == OSRS_OBJ_NONE);
    if (b->cooking) {
        b->doing = "glass";
        if (b->t - b->cook_last < 8 && v->modal == WORLD_MODAL_NONE && b->cook_last) return;
        if (wbot_loc_class(bs, obs, mask, SKILL_FACILITY_FURNACE, 0) && !v->interact && !v->route && obs[WOBS_SEL_AT] != 128) {
            wbot_select_inv(obs, mask, wbot_slot(v, bs->soda), act);
            return;
        }
        wbot_open(bs, b, v, obs, mask, WSITE_FURNACE, act);
        if (act[WHEAD_PRIMARY] >= WACT_LOC) b->cook_last = b->t;
        return;
    }
    if (b->banked_kit && (sellable || buy != OSRS_OBJ_NONE)) {
        b->doing = "ge: go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    wbot_pickpocket(bs, b, v, obs, mask, act);
    if (!b->resting) b->doing = "glass: pickpocket coins";
}

static int wbot_keep_spin_inputs(const WbotStatic* bs, uint16_t obj) { return obj == bs->shears || obj == bs->wool || obj == WORLD_ENV_COINS; }

/** Lumbridge wool spinning: buys shears at Lumbridge General Store (pickpocketing 1 Man if broke), shears sheep until full, spins wool
    at Lumbridge Castle spinning wheel (plane 1), and banks balls of wool (and starter kit) at Lumbridge Castle bank (plane 2). */
static inline void wbot_spin(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int shears = wbot_slot(v, bs->shears), wool = wbot_count(v, bs->wool), ball = wbot_count(v, bs->ball);
    if (v->modal == WORLD_MODAL_BANK && wbot_deposit(bs, v, mask, wbot_keep_spin_inputs, act)) {
        b->doing = "bank: deposit";
        return;
    }
    if ((uint32_t)wool != b->cook_raw) b->cook_raw = (uint32_t)wool, b->cook_last = b->t;
    if (v->modal == WORLD_MODAL_MAKE) {
        b->doing = "spin: make all";
        for (int k = 0; k < WOBS_WIN; k++)
            if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) == (uint32_t)bs->ball + 1u && wbot_iface(mask, WIF_WIN + k, WE_AMT_ALL, act)) {
                b->cook_last = b->t;
                return;
            }
        return;
    }
    if (shears < 0 && !wool) {
        if (v->used == WOBS_INV && wbot_drop_junk(bs, v, mask, act)) {
            b->doing = "drop for a free slot";
            return;
        }
        if (v->coins < 2) {
            wbot_pickpocket(bs, b, v, obs, mask, act);
            if (!b->resting) b->doing = "spin: pickpocket coins";
            return;
        }
        b->doing = "spin: buy shears";
        if (v->modal == WORLD_MODAL_SHOP) {
            int has = 0;
            for (int k = 0; k < WOBS_WIN; k++)
                if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) == (uint32_t)bs->shears + 1u) {
                    has = 1;
                    if (wbot_iface(mask, WIF_WIN + k, WE_AMT_1, act)) return;
                }
            if (has) return;
        }
        wbot_open(bs, b, v, obs, mask, WSITE_GENERAL, act);
        return;
    }
    b->cooking = wool && (b->cooking || shears < 0 || v->used == WOBS_INV || (v->level[OSRS_SKILL_CRAFTING] < 5 && wool >= 2));
    if (b->cooking) {
        b->doing = "spin: wheel";
        if (b->t - b->cook_last >= 8) wbot_open(bs, b, v, obs, mask, WSITE_WHEEL, act);
        return;
    }
    if (ball || v->used == WOBS_INV) {
        b->doing = "bank: go";
        wbot_open(bs, b, v, obs, mask, WSITE_BANK, act);
        return;
    }
    b->doing = "spin: shear";
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (wso_shear_row(WORLD_ENV_NPC[row].npc) < 0 || wbot_depleted(b, x, y) || !wbot_reaches(bs, v->x, v->y, x, y, v->plane)) continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        if (v->interact || v->route) return;
        if (obs[WOBS_INV_AT + shears * WOBS_INV_BYTES + 3] != 255) wbot_select_inv(obs, mask, shears, act);
        else if (mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS]) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS;
        return;
    }
    const Wsite* sh = bs->service[b->at][WSITE_SHEEP];
    wbot_walk(bs, b, v, obs, mask, sh->x, sh->y, 0, 1, bs->service_field[b->at][WSITE_SHEEP], act);
}

/** Spin local wool when glass inputs are unavailable. */
static inline void wbot_craft(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (wbot_slot(v, bs->wool) >= 0 ||
        (b->t < b->ge_resume && (wbot_slot(v, bs->sand) < 0 || wbot_slot(v, bs->soda) < 0)) ||
        (!b->banked_kit && v->modal != WORLD_MODAL_GE && v->coins < 2 &&
         wbot_slot(v, bs->ball) < 0 && wbot_slot(v, bs->sand) < 0 && wbot_slot(v, bs->soda) < 0 && wbot_slot(v, bs->glass) < 0)) {
        b->at = WBOT_SPIN;
        wbot_spin(bs, b, v, obs, mask, act);
    } else wbot_glass(bs, b, v, obs, mask, act);
}

/** Flight from the nearest npc in view fighting the bot (NPC record byte 7) when it has at least the bot's combat level, or at least
    half of it while at most half Hitpoints are left and no food is held (a weaker one it fights on): walks to the legal walk tile
    farthest from where the npc was last seen until none has fought the bot for 5 ticks. 1 while fleeing. */
static inline int wbot_flee(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int k = -1, kd = 1 << 30;
    for (int j = 0; j < WOBS_NPCS; j++) {
        const uint8_t* r = obs + WOBS_NPC_AT + j * WOBS_NPC_BYTES;
        if (!wbot_rec_id(r)) break;
        int d = wbot_cheb(wobs_off_decode(r[2]), wobs_off_decode(r[3]), 0, 0);
        if (r[7] == 255 && d < kd) k = j, kd = d;
    }
    int has_food = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD) >= 0;
    if (k >= 0) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        b->fx = v->x + wobs_off_decode(r[2]), b->fy = v->y + wobs_off_decode(r[3]), b->flee_hit = b->t;
        int npc = bs->npc_combat[wbot_rec_id(r)];
        if (!b->fleeing && !(has_food && v->hp * 2 > v->hp_base) &&
            (npc >= v->combat || (npc * 2 >= v->combat && v->hp * 2 <= v->hp_base && !has_food))) {
            b->fleeing = 1;
            wbot_event(b, v, "flee");
        }
    }
    if (b->fleeing && (b->t - b->flee_hit >= 5 || (has_food && v->hp * 2 > v->hp_base))) b->fleeing = 0;
    if (!b->fleeing) return 0;
    b->doing = "flee";
    if (v->modal != WORLD_MODAL_NONE) {
        if (mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
        return 1;
    }
    if (v->route && k < 0) return 1;
    int x = v->x, y = v->y, p = v->plane, pick = 0;
    int start_far = wbot_cheb(x, y, b->fx, b->fy), far = start_far;
    int far_m = abs(x - b->fx) + abs(y - b->fy);
    for (int step_k = 0; step_k < WOBS_FAR_R; step_k++) {
        uint8_t sm = osrs_world_step(bs->s, (uint32_t)x, (uint32_t)y, (uint32_t)p);
        int nx = x, ny = y, nf = far, nm = far_m;
        for (int j = 0; j < 8; j++) {
            if (!(sm & WBOT_DIR_BIT[j])) continue;
            int tx = x + WBOT_DIR_DX[j], ty = y + WBOT_DIR_DY[j];
            int ef = wbot_cheb(tx, ty, b->fx, b->fy), em = abs(tx - b->fx) + abs(ty - b->fy);
            if (ef > nf || (ef == nf && em > nm)) nf = ef, nm = em, nx = tx, ny = ty;
        }
        if (nx == x && ny == y) break;
        x = nx, y = ny, far = nf, far_m = nm;
        uint16_t c = bs->far_class[x - v->x + WOBS_FAR_R][y - v->y + WOBS_FAR_R];
        if (c && mask[WMASK_PRIMARY + c]) pick = c;
    }
    if (pick && far >= start_far + 12) {
        act[WHEAD_PRIMARY] = pick;
        return 1;
    }
    int16_t cx[WOBS_GRID * WOBS_GRID + WOBS_FAR], cy[WOBS_GRID * WOBS_GRID + WOBS_FAR], cc[WOBS_GRID * WOBS_GRID + WOBS_FAR], ce[WOBS_GRID * WOBS_GRID + WOBS_FAR];
    int nc = 0;
    for (int f = 0; f < WOBS_FAR; f++) {
        int c = WACT_FAR + f;
        if (!mask[WMASK_PRIMARY + c]) continue;
        int nx = v->x + WORLD_ENV_FAR[f][0], ny = v->y + WORLD_ENV_FAR[f][1], e = wbot_cheb(nx, ny, b->fx, b->fy);
        if (e > start_far) cx[nc] = (int16_t)nx, cy[nc] = (int16_t)ny, cc[nc] = (int16_t)c, ce[nc] = (int16_t)e, nc++;
    }
    for (int dx = -WOBS_GRID_R; dx <= WOBS_GRID_R; dx++)
        for (int dy = -WOBS_GRID_R; dy <= WOBS_GRID_R; dy++) {
            int c = WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R;
            if (!mask[WMASK_PRIMARY + c]) continue;
            int nx = v->x + dx, ny = v->y + dy, e = wbot_cheb(nx, ny, b->fx, b->fy);
            if (e > start_far) cx[nc] = (int16_t)nx, cy[nc] = (int16_t)ny, cc[nc] = (int16_t)c, ce[nc] = (int16_t)e, nc++;
        }
    pick = 0;
    enum { R = 2 * WOBS_FAR_R + 7 };
    uint8_t seen[R * R];
    int bx = v->x - (WOBS_FAR_R + 3), by = v->y - (WOBS_FAR_R + 3), pruned = 0;
    while (nc > 0) {
        int best = 0;
        for (int i = 1; i < nc; i++)
            if (ce[i] > ce[best]) best = i;
        if ((!pruned || seen[(cx[best] - bx) * R + (cy[best] - by)]) &&
            wbot_reaches(bs, v->x, v->y, cx[best], cy[best], p)) {
            pick = cc[best];
            break;
        }
        nc--;
        cx[best] = cx[nc], cy[best] = cy[nc], cc[best] = cc[nc], ce[best] = ce[nc];
        if (!pruned && nc > 0) {
            pruned = 1;
            static const int8_t BDX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
            static const int8_t BDY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
            uint16_t q[R * R];
            memset(seen, 0, sizeof(seen));
            int n = 0, h = 0;
            q[n++] = (uint16_t)((WOBS_FAR_R + 3) * R + (WOBS_FAR_R + 3)), seen[q[0]] = 1;
            while (h < n) {
                int i = q[h++], lx = i / R, ly = i % R;
                uint8_t m = osrs_world_step(bs->s, (uint32_t)(bx + lx), (uint32_t)(by + ly), (uint32_t)p);
                while (m) {
                    int bit = __builtin_ctz(m);
                    m &= (uint8_t)(m - 1);
                    int nx = lx + BDX[bit], ny = ly + BDY[bit];
                    if ((unsigned)nx >= (unsigned)R || (unsigned)ny >= (unsigned)R) continue;
                    int j = nx * R + ny;
                    if (!seen[j]) seen[j] = 1, q[n++] = (uint16_t)j;
                }
            }
            int any_seen = 0;
            for (int i = 0; i < nc; i++)
                if (seen[(cx[i] - bx) * R + (cy[i] - by)]) { any_seen = 1; break; }
            if (!any_seen) break;
        }
    }
    act[WHEAD_PRIMARY] = pick;
    return 1;
}

/** Drops the first held obj quest qi does not need (coins kept). 0 when there is none to drop. */
static inline int wbot_qdrop(const WbotStatic* bs, const WbotView* v, const uint8_t* mask, int qi, int act[WHEAD_N]) {
    for (int i = 0; i < WOBS_INV; i++) {
        if (v->inv[i] == OSRS_OBJ_NONE || v->inv[i] == WORLD_ENV_COINS || bs->qobj[qi][v->inv[i]]) continue;
        int op = wobs_iop_with(v->inv[i], WORLD_ENV_OBJ_VERB_DROP), c = 1 + i * WOBS_OPS + op - 1;
        if (op && mask[WMASK_INV + c]) {
            act[WHEAD_INV] = c;
            return 1;
        }
    }
    return 0;
}

/** Obs slot of the first npc in view showing type, -1 for none. */
static inline int wbot_npc_slot(const WbotStatic* bs, const uint8_t* obs, uint16_t type) {
    for (int k = 0; k < WOBS_NPCS; k++) {
        uint32_t row = wbot_rec_id(obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES);
        if (!row) return -1;
        uint16_t npc = WORLD_ENV_NPC[row].npc;
        if (npc == type || (bs->npc_is_multi[row] && wbot_npc_shows(npc, type))) return k;
    }
    return -1;
}

/** Obs slot of the first loc in view whose view is the loc of cache id type, -1 for none. */
static inline int wbot_qloc_slot(const WbotStatic* bs, const uint8_t* obs, uint16_t type) {
    for (int k = 0; k < WOBS_LOCS; k++) {
        uint32_t id = wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES);
        if (!id) return -1;
        if (bs->s->loc_def_cache_id[id - 1] == type) return k;
    }
    return -1;
}

/** The quester's plan for quest qi at progress now: g[0] its next step, each further goal one lifting the first blocker of the goal before
    when no trigger meets it (wbot_qblocker; an owned npc to raise when the trigger meeting it is that npc out of view, its obj to hold
    for a use, all a delivery still takes before it delivers any); *tr the trigger meeting the last goal, -1 for none. Returns the goal
    count. */
static inline int wbot_qplan(const WbotStatic* bs, const World* w, uint32_t agent, const WbotView* v, const uint8_t* obs, int qi, uint32_t now,
                             WbotQgoal g[WBOT_QCHAIN], int* tr) {
    int n = 1;
    g[0] = (WbotQgoal){.a = OSRS_QE_COMPLETE, .b = WBOT_QUEST_LIST[qi], .c = (int32_t)now};
    /* The Cook sets each flag before testing whether all three are set. The
       dialogue graph reads the pre-click state, so target the hand-in itself. */
    if (WBOT_QUEST_LIST[qi] == OSRS_QUEST_COOKSASSISTANT && now) {
        const uint8_t* req = obs + WOBS_REQUIRE_AT;
        if (req[0] == WOBS_REQ_INTERACT) g[0] = (WbotQgoal){.a = OSRS_QE_INV_DEL, .b = WOBS_MILK};
        else if (req[2] == WOBS_REQ_INTERACT) g[0] = (WbotQgoal){.a = OSRS_QE_INV_DEL, .b = WOBS_FLOUR};
        else if (req[1] == WOBS_REQ_INTERACT) g[0] = (WbotQgoal){.a = OSRS_QE_INV_DEL, .b = WOBS_EGG};
    }
    for (;;) {
        WbotQgoal blk = {.a = WBOT_QG_NONE};
        for (int i = 0; i < bs->n_qtrig[qi]; i++) {
            const OsrsQuestTrigger* x = &OSRS_QUEST_TRIGGERS[bs->qtrig[qi][i]];
            int use = x->kind == OSRS_QT_USE_ON_NPC || x->kind == OSRS_QT_USE_ON_LOC || x->kind == OSRS_QT_USE_ON_HELD,
                r = wbot_qreach(w, agent, &bs->qt[qi][i], x->entry, OSRS_QUEST_NODE_END, &g[n - 1], 1, 0);
            if (r < 0) continue;
            const OsrsQuestNode* m = &OSRS_QUEST_NODES[r];
            int left = m->kind == OSRS_QN_EFFECT && m->a == OSRS_QE_DELIVER
                           ? (m->c >> 16) - (int)osrs_quest_var_get(w->agents[agent].quest, OSRS_QUEST_VAR_REFS[m->c & 0xFFFF])
                           : 0;
            if (wbot_count(v, m->b) < left) {
                if (blk.a == WBOT_QG_NONE) blk = (WbotQgoal){.a = OSRS_QE_INV_ADD, .b = m->b, .c = left};
                continue;
            }
            if ((use && !wbot_count(v, x->obj)) || (x->kind == OSRS_QT_USE_ON_HELD && !wbot_count(v, x->type))) {
                if (blk.a == WBOT_QG_NONE) blk = (WbotQgoal){.a = OSRS_QE_INV_ADD, .b = wbot_count(v, x->obj) ? x->type : x->obj, .c = 1};
                continue;
            }
            if (!bs->qown[qi][i] || wbot_npc_slot(bs, obs, x->type) >= 0) return *tr = i, n;
            if (blk.a == WBOT_QG_NONE) blk = (WbotQgoal){.a = OSRS_QE_SPAWN_OWNED, .b = x->type};
        }
        for (int i = 0; i < bs->n_qtrig[qi] && blk.a == WBOT_QG_NONE; i++) {
            const OsrsQuestTrigger* x = &OSRS_QUEST_TRIGGERS[bs->qtrig[qi][i]];
            int r = wbot_qreach(w, agent, &bs->qt[qi][i], x->entry, OSRS_QUEST_NODE_END, &g[n - 1], 1, 1);
            if (r >= 0) blk = wbot_qblocker(w, agent, &bs->qt[qi][i], x->entry, (uint16_t)r);
        }
        *tr = -1;
        if (blk.a == WBOT_QG_NONE || n == WBOT_QCHAIN) return n;
        if (blk.a == WBOT_QG_WEAR && !wbot_count(v, blk.b)) blk.a = OSRS_QE_INV_ADD;
        g[n++] = blk;
        if (blk.a == WBOT_QG_WEAR) return n;
    }
}

/** Quest trigger i of quest qi: one held obj used on the other (a use on held), else its target in view clicked on the trigger's op (its
    obj selected first for a use, its attack op for a kill), else a walk to its tile; a click the engine could not reach walks to within a
    tile of it for 30 ticks first. */
static inline void wbot_qtrigger(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int qi, int i,
                                 int act[WHEAD_N]) {
    const OsrsQuestTrigger* x = &OSRS_QUEST_TRIGGERS[bs->qtrig[qi][i]];
    if (x->kind == OSRS_QT_USE_ON_HELD) {
        b->doing = "quest: use";
        if (!v->interact && !v->route) wbot_use(obs, mask, wbot_slot(v, x->obj), wbot_slot(v, x->type), act);
        return;
    }
    int npc = x->kind == OSRS_QT_OPNPC || x->kind == OSRS_QT_USE_ON_NPC || x->kind == OSRS_QT_KILL, use = x->kind == OSRS_QT_USE_ON_NPC || x->kind == OSRS_QT_USE_ON_LOC;
    int k = npc ? wbot_npc_slot(bs, obs, x->type) : wbot_qloc_slot(bs, obs, x->type);
    int op = x->kind == OSRS_QT_KILL && k >= 0 ? bs->attack_op[wbot_rec_id(obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES)] : x->op & ~OSRS_QUEST_OP_AP;
    int c = (npc ? WACT_NPC : WACT_LOC) + k * WOBS_OPS + (use ? 0 : op - 1), s = use ? wbot_slot(v, x->obj) : -1;
    uint32_t t = bs->qt[qi][i].tile;
    int tx = (int)osrs_world_tile_x(t), ty = (int)osrs_world_tile_y(t), tp = (int)osrs_world_tile_plane(t);
    if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) wbot_mark_depleted(b, tx, ty, 30);
    uint32_t fd = !npc && bs->qfield[qi][i] ? wbot_field_dist(bs->qfield[qi][i], v->x, v->y, v->plane) : WBOT_INF;
    int far = (wbot_depleted(b, tx, ty) && (wbot_cheb(v->x, v->y, tx, ty) > 1 || v->plane != tp)) || (!npc && fd != WBOT_INF && fd > 4);
    if (k >= 0 && !far && ((use && obs[WOBS_INV_AT + s * WOBS_INV_BYTES + 3] != 255) || mask[WMASK_PRIMARY + c])) {
        b->doing = "quest: act";
        if (v->interact || v->route) return;
        if (use && obs[WOBS_INV_AT + s * WOBS_INV_BYTES + 3] != 255) wbot_select_inv(obs, mask, s, act);
        else if (mask[WMASK_PRIMARY + c]) act[WHEAD_PRIMARY] = c;
        return;
    }
    b->doing = "quest: go";
    wbot_walk(bs, b, v, obs, mask, tx, ty, tp, far ? 1 : 3, bs->qfield[qi][i], act);
}

/** n of obj for quest qi on the GE (10 at a time while 10 more are wanted): short of the room, drops
    what the quest does not need (wbot_qdrop); short of the coins, pickpockets. */
static inline void wbot_qbuy(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int qi, uint16_t obj, int n,
                             int act[WHEAD_N]) {
    int units = n - wbot_count(v, obj) >= 10 && v->coins >= 10 ? 10 : 1;
    if (v->used > WOBS_INV - units && wbot_qdrop(bs, v, mask, qi, act)) {
        b->doing = "quest: drop for room";
        return;
    }
    if (v->modal == WORLD_MODAL_GE && v->coins) {
        b->doing = "quest: ge buy";
        wbot_ge(bs, b, v, obs, mask, obj, units, wbot_keep_all, act);
        return;
    }
    if (!v->coins || b->t < b->ge_resume) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        if (!b->resting) b->doing = "quest: pickpocket coins";
        return;
    }
    b->doing = "quest: ge go";
    wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
}

/** n balls of wool for quest qi: spun at the wheel (All, then idle while the wool count moved in the last 8 ticks) once the wool for them or a full
    inventory is held, else shears used on an unsheared sheep in view (a walk to the sheep, what the quest does not need dropped for the
    wool's room first, shears bought when none are held). */
static inline void wbot_qwool(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int qi, int n, int act[WHEAD_N]) {
    int wool = wbot_count(v, bs->wool), want = n - wbot_count(v, bs->ball), shears = wbot_slot(v, bs->shears);
    if ((uint32_t)wool != b->cook_raw) b->cook_raw = (uint32_t)wool, b->cook_last = b->t;
    if (v->modal == WORLD_MODAL_MAKE) {
        b->doing = "quest: spin";
        for (int k = 0; k < WOBS_WIN; k++)
            if (wbot_rec_id(obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES) == (uint32_t)bs->ball + 1u && wbot_iface(mask, WIF_WIN + k, WE_AMT_ALL, act)) {
                b->cook_last = b->t;
                return;
            }
        return;
    }
    if (wool && (wool >= want || v->used == WOBS_INV)) {
        b->doing = "quest: spin";
        if (b->t - b->cook_last >= 8) wbot_open(bs, b, v, obs, mask, WSITE_WHEEL, act);
        return;
    }
    if (shears < 0) {
        b->at = WBOT_SPIN;
        wbot_spin(bs, b, v, obs, mask, act);
        return;
    }
    if (v->used + want - wool > WOBS_INV && wbot_qdrop(bs, v, mask, qi, act)) {
        b->doing = "quest: drop for room";
        return;
    }
    b->doing = "quest: shear";
    for (int k = 0; k < WOBS_NPCS; k++) {
        uint32_t row = wbot_rec_id(obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES);
        if (!row) break;
        if (wso_shear_row(WORLD_ENV_NPC[row].npc) < 0) continue;
        if (v->interact || v->route) return;
        if (obs[WOBS_INV_AT + shears * WOBS_INV_BYTES + 3] != 255) wbot_select_inv(obs, mask, shears, act);
        else if (mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS]) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS;
        return;
    }
    const Wsite* sh = bs->service[b->at][WSITE_SHEEP];
    wbot_walk(bs, b, v, obs, mask, sh->x, sh->y, 0, 1, bs->service_field[b->at][WSITE_SHEEP], act);
}

/** Burnt meat for quest qi: raw beef cooked at the cook site nearest the anchor (the make menu's first entry, All, then idle while the beef
    count moved in the last 8 ticks) until a piece burns, the beef bought on the GE one at a time. */
static inline void wbot_qburn(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int qi, int act[WHEAD_N]) {
    int raw = wbot_count(v, bs->beef);
    if ((uint32_t)raw != b->cook_raw) b->cook_raw = (uint32_t)raw, b->cook_last = b->t;
    if (v->modal == WORLD_MODAL_MAKE) {
        b->doing = "quest: cook";
        if (wbot_iface(mask, WIF_WIN + 0, WE_AMT_ALL, act)) b->cook_last = b->t;
        return;
    }
    if (!raw) {
        wbot_qbuy(bs, b, v, obs, mask, qi, bs->beef, 1, act);
        return;
    }
    b->doing = "quest: cook";
    if (b->t - b->cook_last >= 8) wbot_open(bs, b, v, obs, mask, WSITE_COOK, act);
}


/** obj for a quest from kills (wbot_kill_p) in the aggressive stance: a reachable npc in view that drops it attacked (one the engine
    could not reach skipped for 20 ticks), else a walk to the nearest of the source's spawns not marked depleted whose field reaches the
    bot (marked for 50 ticks once in plain view of it with no such npc in view). */
static inline void wbot_qkill(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, const WbotKillSrc* k,
                              int act[WHEAD_N]) {
    b->doing = "quest: fight";
    if (obs[WOBS_SIDE_AT + WOBS_PRAYERS + 1] != 255 && !act[WHEAD_SIDE] && mask[WMASK_SIDE + WACT_SIDE_STYLE + 1]) act[WHEAD_SIDE] = WACT_SIDE_STYLE + 1;
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    int food = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD) >= 0;
    b->resting = !food && (b->resting ? v->hp * 4 < v->hp_base * 3 : v->hp * 2 <= v->hp_base);
    if (b->resting) {
        b->doing = "quest: rest";
        return;
    }
    for (int i = 0; i < WOBS_NPCS; i++) {
        const uint8_t* r = obs + WOBS_NPC_AT + i * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int c = WACT_NPC + i * WOBS_OPS + bs->attack_op[row] - 1, x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (!bs->attack_op[row] || !mask[WMASK_PRIMARY + c] || wbot_kill_p(WORLD_ENV_NPC[row].npc, k->obj) <= 0 || wbot_depleted(b, x, y) ||
            !wbot_reaches(bs, v->x, v->y, x, y, v->plane))
            continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        return;
    }
    int site = -1;
    for (int t = 0; t < k->n; t++) {
        int x = (int)osrs_world_tile_x(k->tile[t]), y = (int)osrs_world_tile_y(k->tile[t]);
        if (!wbot_depleted(b, x, y) && wbot_layer_at(k->field[t], v->x, v->y, v->plane) >= 0 &&
            (site < 0 || wbot_cheb(x, y, v->x, v->y) < wbot_cheb((int)osrs_world_tile_x(k->tile[site]), (int)osrs_world_tile_y(k->tile[site]), v->x, v->y)))
            site = t;
    }
    if (site < 0) {
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        site = 0;
    }
    int x = (int)osrs_world_tile_x(k->tile[site]), y = (int)osrs_world_tile_y(k->tile[site]);
    if (wbot_cheb(v->x, v->y, x, y) <= 6) {
        wbot_mark_depleted(b, x, y, 50);
        return;
    }
    wbot_walk(bs, b, v, obs, mask, x, y, 0, 3, k->field[site], act);
}

/** Quests (WBOT_QUEST_LIST, the first not done) by wbot_qplan: in a dialogue menu, the first option reaching the plan's first goal it can,
    else one ending the dialogue, else the last; else a ground obj in view the quest needs more of taken (one the engine could not
    reach skipped for 50 ticks), else the trigger meeting the plan's last goal (wbot_qtrigger),
    the obj it must wear worn, burnt meat cooked (wbot_qburn), balls of wool spun (wbot_qwool), the obj it must hold killed for when it
    has a kill source (wbot_qkill), or another obj bought. */
static inline void wbot_quest_run(const WbotStatic* bs, WbotState* b, const World* w, uint32_t agent, const WbotView* v, const uint8_t* obs, const uint8_t* mask,
                                  int qi, int act[WHEAD_N]) {
    const WorldAgent* a = &w->agents[agent];
    int tr;
    WbotQgoal g[WBOT_QCHAIN + 1];
    int n;
    uint64_t own_mask = 0;
    for (int i = 0; i < bs->n_qtrig[qi]; i++)
        if (bs->qown[qi][i] && wbot_npc_slot(bs, obs, OSRS_QUEST_TRIGGERS[bs->qtrig[qi][i]].type) >= 0) own_mask |= 1ull << i;
    if (b->qplan_valid && b->qplan_qi == qi && b->qplan_qrev == a->quest->rev && b->qplan_irev == a->inv.rev &&
        b->qplan_wrev == a->worn.rev && b->qplan_xrev == a->p.xp_rev && b->qplan_bused == w->banks[agent].used &&
        b->qplan_bval == w->banks[agent].value && b->qplan_own_mask == own_mask) {
        n = b->qplan_n, tr = b->qplan_tr;
        memcpy(g, b->qplan_g, (size_t)n * sizeof(WbotQgoal));
    } else {
        wbot_qdyn = 0;
        n = wbot_qplan(bs, w, agent, v, obs, qi, osrs_quest_var_get(a->quest, OSRS_QUEST_DEFS[WBOT_QUEST_LIST[qi]].progress), g, &tr);
        b->qplan_valid = !wbot_qdyn;
        if (!wbot_qdyn) {
            b->qplan_qi = (int8_t)qi, b->qplan_n = (int8_t)n, b->qplan_tr = (int8_t)tr;
            b->qplan_qrev = a->quest->rev, b->qplan_irev = a->inv.rev, b->qplan_wrev = a->worn.rev, b->qplan_xrev = a->p.xp_rev;
            b->qplan_bused = w->banks[agent].used, b->qplan_bval = w->banks[agent].value, b->qplan_own_mask = own_mask;
            memcpy(b->qplan_g, g, (size_t)n * sizeof(WbotQgoal));
        }
    }
    if (v->modal == WORLD_MODAL_DIALOG) {
        b->doing = "quest: dialogue";
        uint16_t node = world_quest_dialog_node(w, agent);
        if (node == OSRS_QUEST_NODE_END || OSRS_QUEST_NODES[node].kind != OSRS_QN_MENU) return;
        const OsrsQuestNode* m = &OSRS_QUEST_NODES[node];
        int pick = -1;
        g[n++] = (WbotQgoal){.a = WBOT_QG_END};
        for (int j = 0; j < n && pick < 0; j++) {
            int best_d = 0x7FFFFFFF;
            for (int k = 0; k < m->a; k++) {
                int d = wbot_qdist(w, agent, &a->cold->modal_target, OSRS_QUEST_OPTIONS[m->b + k].target, g[j]);
                if (d < best_d) best_d = d, pick = k;
            }
        }
        if (pick < 0) pick = m->a - 1;
        if (mask[WMASK_IFACE + WIF_WIN + pick]) act[WHEAD_IFACE] = WIF_WIN + pick;
        return;
    }
    const WbotQgoal* last = &g[n - 1];
    const WbotKillSrc* ks = NULL;
    for (int k = 0; k < bs->n_ksrc && last->a == OSRS_QE_INV_ADD; k++)
        if (bs->ksrc[k].obj == last->b) ks = &bs->ksrc[k];
    int want = last->a == OSRS_QE_INV_ADD ? (bs->qobj[qi][last->b] > last->c ? bs->qobj[qi][last->b] : last->c) : 0;
    for (int k = 0; k < WOBS_OBJS; k++) {
        const uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
        uint32_t id = wbot_rec_id(r);
        if (!id) break;
        int x = v->x + wobs_off_decode(r[3]), y = v->y + wobs_off_decode(r[4]);
        if (!bs->qobj[qi][id - 1] || wbot_count(v, (uint16_t)(id - 1)) >= bs->qobj[qi][id - 1] ||
            v->used == WOBS_INV || wbot_depleted(b, x, y))
            continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 50);
            continue;
        }
        for (int op = 0; op < WOBS_OPS; op++)
            if (mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + op]) {
                b->doing = "quest: take";
                if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_OBJ + k * WOBS_OPS + op;
                return;
            }
    }
    if (WBOT_QUEST_LIST[qi] == OSRS_QUEST_COOKSASSISTANT) {
        static const uint16_t items[] = {WOBS_MILK, WOBS_EGG, WOBS_FLOUR};
        for (int i = 0; i < 3; i++)
            if (obs[WOBS_REQUIRE_AT + i] == WOBS_REQ_MISSING) {
                wbot_qbuy(bs, b, v, obs, mask, qi, items[i], 1, act);
                return;
            }
    }
    if (tr >= 0) {
        wbot_qtrigger(bs, b, v, obs, mask, qi, tr, act);
    } else if (last->a == WBOT_QG_WEAR) {
        b->doing = "quest: wear";
        int s = wbot_slot(v, last->b);
        wbot_equip(obs, mask, 1 + s, act);
    } else if (last->a == OSRS_QE_INV_ADD && last->b == bs->burnt) {
        wbot_qburn(bs, b, v, obs, mask, qi, act);
    } else if (last->a == OSRS_QE_INV_ADD && last->b == bs->ball) {
        wbot_qwool(bs, b, v, obs, mask, qi, last->c, act);
    } else if (ks) {
        wbot_qkill(bs, b, v, obs, mask, ks, act);
    } else if (last->a == OSRS_QE_INV_ADD && wbot_ge_obj(last->b)) {
        wbot_qbuy(bs, b, v, obs, mask, qi, last->b, want, act);
    } else {
        b->doing = "quest: no step";
        b->blind = 1;
    }
}

static inline void wbot_quest(const WbotStatic* bs, WbotState* b, const World* w, uint32_t agent, const WbotView* v, const uint8_t* obs, const uint8_t* mask,
                              int act[WHEAD_N]) {
    int qi = WBOT_QUESTS;
    for (int j = 0; j < WBOT_QUESTS; j++) {
        int i = j < WBOT_STARTERS ? (b->quest_start + j) % WBOT_STARTERS : j;
        if (osrs_quest_status(w->agents[agent].quest, WBOT_QUEST_LIST[i]) == OSRS_QUEST_DONE) continue;
        qi = i;
        break;
    }
    if (qi == WBOT_QUESTS) {
        b->doing = "quest: all done";
        b->blind = 1;
        return;
    }
    wbot_quest_run(bs, b, w, agent, v, obs, mask, qi, act);
}

/* ---- uncovered skill bots ---- */

/** Buys obj (amount amt) at shop id s: pickpockets if coins < need_coins, drops junk if full, walks to shop, opens and buys.
    Returns 1 if in stock or still walking/earning, 0 if open shop has 0 stock of obj. */
static inline int wbot_shop_buy(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, WbotShopId sid,
                                uint16_t obj, int amt, uint32_t need_coins, const char* label, int act[WHEAD_N]) {
    const WbotShopPt* s = &bs->shops[sid];
    if (v->coins < need_coins) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        if (!b->resting) b->doing = "shop: pickpocket coins";
        return 1;
    }
    if (v->used == WOBS_INV && (!osrs_obj_has(obj, OSRS_OBJ_STACKABLE) || wbot_slot(v, obj) < 0)) {
        if (v->modal == WORLD_MODAL_SHOP) return 0;
        if (v->modal == WORLD_MODAL_NONE) {
            for (int i = 0; i < WOBS_INV; i++) {
                uint16_t o = v->inv[i];
                if (o == OSRS_OBJ_NONE || o == WORLD_ENV_COINS || o == obj || o == bs->shantay_pass || (o >= 1823 && o <= 1829) ||
                    o == bs->rake || o == bs->dibber || o == bs->spade || o == bs->potato_seed || o == bs->saw || o == bs->nails ||
                    o == bs->plank || o == bs->bird_snare || o == bs->bronze_arrow || o == bs->shortbow || (bs->obj[o] & (WBOT_OBJ_TOOLS | WBOT_OBJ_FOOD)))
                    continue;
                int op = wobs_iop_with(o, WORLD_ENV_OBJ_VERB_DROP), c = 1 + i * WOBS_OPS + op - 1;
                if (op && mask[WMASK_INV + c]) {
                    b->doing = "drop for a free slot";
                    act[WHEAD_INV] = c;
                    return 1;
                }
            }
            int fs = wbot_flag_slot(bs, v, WBOT_OBJ_FOOD);
            if (fs >= 0) {
                int op = wobs_iop_with(v->inv[fs], WORLD_ENV_OBJ_VERB_DROP), c = 1 + fs * WOBS_OPS + op - 1;
                if (op && mask[WMASK_INV + c]) {
                    b->doing = "drop for a free slot";
                    act[WHEAD_INV] = c;
                    return 1;
                }
            }
        }
    }
    b->doing = label;
    if (v->modal == WORLD_MODAL_SHOP) {
        for (int k = 0; k < WOBS_WIN; k++) {
            const uint8_t* r = obs + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
            if (wbot_rec_id(r) == (uint32_t)obj + 1u) {
                if (!r[2]) return 0;
                if (wbot_iface(mask, WIF_WIN + k, amt, act)) return 1;
            }
        }
        return 0;
    }
    int c = wbot_cheb(v->x, v->y, s->x, s->y) <= 12 ? wbot_npc_class(bs, obs, mask, WE_ROLE_SHOP, s->shop) : 0;
    if (c) {
        int door = obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT) ? wbot_door_class(bs, b, v, obs, mask, 0) : 0;
        if (door) act[WHEAD_PRIMARY] = door;
        else if (!v->interact && !v->route) act[WHEAD_PRIMARY] = c;
        return 1;
    }
    wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 3, s->field, act);
    return 1;
}

static inline int wbot_is_log(const WbotStatic* bs, uint16_t obj) {
    return obj == bs->tree_out[0] || obj == bs->tree_out[1] || obj == bs->tree_out[2];
}

/** Offer spare items or logs, pickpocketing instead when an offer fails. */
static inline void wbot_ge_fund(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask,
                                WbotKeep keep_tools, WbotKeep keep_nonlogs, int act[WHEAD_N]) {
    if (b->t < b->ge_resume) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        return;
    }
    WbotKind prev_at = b->at;
    int32_t prev_ax = b->ax, prev_ay = b->ay;
    b->at = WBOT_GE_TRADE;
    b->ax = WBOT_WORK[WBOT_GE_TRADE][0], b->ay = WBOT_WORK[WBOT_GE_TRADE][1];
    int sell_any = wbot_ge_sellable(bs, v, keep_tools);
    int sell_kit = wbot_ge_sellable(bs, v, keep_nonlogs);
    if (v->modal == WORLD_MODAL_GE) {
        b->doing = "fund: ge sell";
        wbot_ge(bs, b, v, obs, mask, OSRS_OBJ_NONE, 1, keep_tools, act);
        goto done;
    }
    if (v->modal == WORLD_MODAL_NONE && v->used >= WOBS_INV - 4) {
        for (int i = 0; i < WOBS_INV; i++) {
            uint16_t o = v->inv[i];
            if (o == OSRS_OBJ_NONE || keep_tools(bs, o)) continue;
            if (wbot_ge_obj(o)) continue;
            int op = wobs_iop_with(o, WORLD_ENV_OBJ_VERB_DROP), c = 1 + i * WOBS_OPS + op - 1;
            if (op && mask[WMASK_INV + c]) {
                b->doing = "fund: drop";
                act[WHEAD_INV] = c;
                goto done;
            }
        }
    }
    if (sell_kit || (v->used >= WOBS_INV - 2 && sell_any)) {
        b->doing = "fund: ge go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        goto done;
    }
    if ((v->weapon == OSRS_OBJ_NONE || !(bs->obj[v->weapon] & WBOT_OBJ_AXE)) && wbot_flag_slot(bs, v, WBOT_OBJ_AXE) < 0) {
        wbot_buy(bs, b, v, obs, mask, WBOT_OBJ_AXE, act);
        goto done;
    }
    if (v->used == WOBS_INV && wbot_drop_keep(bs, v, mask, keep_tools, act)) {
        b->doing = "fund: drop";
        goto done;
    }
    b->doing = "fund: chop gp";
    wbot_gather(bs, b, v, obs, mask, WSITE_TREE, wbot_tree(bs, b, v, OSRS_SKILL_WOODCUTTING, bs->tree_level), act);
done:
    b->at = prev_at, b->ax = prev_ax, b->ay = prev_ay;
}

static int wbot_keep_magic_tools(const WbotStatic* bs, uint16_t obj) {
    return (bs->obj[obj] & WBOT_OBJ_AXE) || obj == bs->mindrune || obj == bs->airrune || obj == bs->staff_air || obj == WORLD_ENV_COINS;
}
static int wbot_keep_magic(const WbotStatic* bs, uint16_t obj) { return wbot_keep_magic_tools(bs, obj) || wbot_is_log(bs, obj); }

/** Casts Wind Strike on Lumbridge chickens with starter runes, then funds via GE and buys Mind/Air runes at Aubury (and Staff of Air at Zaff when affordable)
    and autocasts Wind Strike. */
static inline void wbot_magic(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int staff_worn = wbot_worn_obj(obs, GEAR_SLOT_WEAPON) == bs->staff_air;
    int staff_inv = wbot_slot(v, bs->staff_air);
    if (!staff_worn && staff_inv >= 0 && wbot_equip(obs, mask, 1 + staff_inv, act)) {
        b->doing = "magic: equip staff";
        return;
    }
    int mind = wbot_slot(v, bs->mindrune), air = wbot_slot(v, bs->airrune);
    int mind_q = mind >= 0 ? obs[WOBS_INV_AT + mind * WOBS_INV_BYTES + 2] : 0;
    int air_q = air >= 0 ? obs[WOBS_INV_AT + air * WOBS_INV_BYTES + 2] : 0;
    if (v->modal == WORLD_MODAL_GE) {
        int sell_any = wbot_ge_sellable(bs, v, wbot_keep_magic_tools);
        if (sell_any && v->coins < 1800) {
            wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_magic_tools, wbot_keep_magic, act);
            return;
        }
    }
    if (v->modal == WORLD_MODAL_SHOP) {
        if (wbot_cheb(v->x, v->y, bs->shops[WSHOP_AUBURY].x, bs->shops[WSHOP_AUBURY].y) <= 14) {
            if (mind_q < wobs_qty8(100) && v->coins >= 160 && wbot_shop_buy(bs, b, v, obs, mask, WSHOP_AUBURY, bs->mindrune, WE_AMT_50, 160, "magic: buy runes", act))
                return;
            if (!staff_worn && air_q < wobs_qty8(100) && v->coins >= 220 &&
                wbot_shop_buy(bs, b, v, obs, mask, WSHOP_AUBURY, bs->airrune, WE_AMT_50, 220, "magic: buy runes", act))
                return;
        }
    }
    if (!staff_worn && v->coins >= 1650 && !b->aux_flag) {
        if (!wbot_shop_buy(bs, b, v, obs, mask, WSHOP_ZAFF, bs->staff_air, WE_AMT_1, 1650, "magic: buy staff", act)) b->aux_flag = 1;
        else return;
    }
    if (mind < 0 || (!staff_worn && air < 0)) {
        uint32_t need = staff_worn ? 200u : 450u;
        if (v->coins < need) {
            wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_magic_tools, wbot_keep_magic, act);
            return;
        }
        if (mind < 0) wbot_shop_buy(bs, b, v, obs, mask, WSHOP_AUBURY, bs->mindrune, WE_AMT_50, 160, "magic: buy runes", act);
        else wbot_shop_buy(bs, b, v, obs, mask, WSHOP_AUBURY, bs->airrune, WE_AMT_50, 220, "magic: buy runes", act);
        return;
    }
    if (staff_worn && !obs[WOBS_SIDE_AUTOCAST] && v->modal == WORLD_MODAL_NONE) {
        b->doing = "magic: autocast";
        if (obs[WOBS_SIDE_CHOOSER]) {
            if (mask[WMASK_SPELL + 1 + bs->wind_strike_slot]) act[WHEAD_SPELL] = 1 + bs->wind_strike_slot;
        } else if (mask[WMASK_SIDE + WACT_SIDE_AUTOCAST]) {
            act[WHEAD_SIDE] = WACT_SIDE_AUTOCAST;
        }
        return;
    }
    b->doing = "magic: cast";
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    int auto_on = staff_worn && obs[WOBS_SIDE_AUTOCAST] != 0;
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (!bs->kill[row] || wbot_cheb(x, y, b->ax, b->ay) > WBOT_WORK[b->kind][2] || wbot_depleted(b, x, y)) continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        if (auto_on) {
            int c = WACT_NPC + k * WOBS_OPS + bs->attack_op[row] - 1;
            if (!mask[WMASK_PRIMARY + c]) continue;
            act[WHEAD_PRIMARY] = c;
            return;
        }
        if (obs[WOBS_SEL_AT] != 255 || obs[WOBS_SEL_AT + 1 + bs->wind_strike_slot] != 255) {
            if (mask[WMASK_SPELL + 1 + bs->wind_strike_slot]) act[WHEAD_SPELL] = 1 + bs->wind_strike_slot;
            return;
        }
        int c = WACT_NPC + k * WOBS_OPS;
        if (mask[WMASK_PRIMARY + c]) {
            act[WHEAD_PRIMARY] = c;
            return;
        }
    }
    const Wsite* s = wbot_site_near(bs, b, WSITE_KILL, 0, 0, v->x, v->y);
    if (!s) {
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        return;
    }
    wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 3, bs->work_field[b->at][s - bs->work[b->at]], act);
}

static int wbot_keep_ranged_tools(const WbotStatic* bs, uint16_t obj) {
    return (bs->obj[obj] & WBOT_OBJ_AXE) || obj == bs->shortbow || obj == bs->bronze_arrow || obj == WORLD_ENV_COINS;
}
static int wbot_keep_ranged(const WbotStatic* bs, uint16_t obj) { return wbot_keep_ranged_tools(bs, obj) || wbot_is_log(bs, obj); }

/** Equips shortbow and bronze arrows, shoots Lumbridge chickens, picks up arrows into quiver, and funds/restocks bronze arrows at Lowe. */
static inline void wbot_ranged(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (v->modal == WORLD_MODAL_GE) {
        int sell_any = wbot_ge_sellable(bs, v, wbot_keep_ranged_tools);
        if (sell_any && v->coins < 500) {
            wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_ranged_tools, wbot_keep_ranged, act);
            return;
        }
    }
    int bow_worn = v->weapon == bs->shortbow;
    int bow_inv = wbot_slot(v, bs->shortbow);
    if (!bow_worn) {
        if (bow_inv >= 0) {
            b->doing = "ranged: equip bow";
            if (!wbot_equip(obs, mask, 1 + bow_inv, act) && v->used == WOBS_INV) wbot_drop_keep(bs, v, mask, wbot_keep_ranged_tools, act);
            return;
        }
        if (v->coins < 60) {
            wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_ranged_tools, wbot_keep_ranged, act);
            return;
        }
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_LOWE, bs->shortbow, WE_AMT_1, 60, "ranged: buy bow", act);
        return;
    }
    int arr_worn = wbot_worn_obj(obs, GEAR_SLOT_AMMO) == bs->bronze_arrow;
    int arr_inv = wbot_slot(v, bs->bronze_arrow);
    int arr_q = arr_inv >= 0 ? obs[WOBS_INV_AT + arr_inv * WOBS_INV_BYTES + 2] : 0;
    if (v->modal == WORLD_MODAL_SHOP && arr_q < wobs_qty8(150) && v->coins >= 60) {
        if (wbot_shop_buy(bs, b, v, obs, mask, WSHOP_LOWE, bs->bronze_arrow, WE_AMT_50, 60, "ranged: buy arrows", act)) return;
    }
    if (arr_inv >= 0) {
        b->doing = "ranged: equip arrows";
        wbot_equip(obs, mask, 1 + arr_inv, act);
        return;
    }
    if (!arr_worn) {
        for (int k = 0; k < WOBS_OBJS; k++) {
            const uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
            if (wbot_rec_id(r) == (uint32_t)bs->bronze_arrow + 1u && mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2]) {
                b->doing = "ranged: take arrows";
                if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_OBJ + k * WOBS_OPS + 2;
                return;
            }
        }
        if (v->coins < 60) {
            wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_ranged_tools, wbot_keep_ranged, act);
            return;
        }
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_LOWE, bs->bronze_arrow, WE_AMT_50, 60, "ranged: buy arrows", act);
        return;
    }
    if (obs[WOBS_SIDE_AT + WOBS_PRAYERS + 0] != 255 && !act[WHEAD_SIDE] && mask[WMASK_SIDE + WACT_SIDE_STYLE + 1])
        act[WHEAD_SIDE] = WACT_SIDE_STYLE + 1;
    b->doing = "ranged: shoot";
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    if (v->used < WOBS_INV || wbot_worn_obj(obs, GEAR_SLOT_AMMO) == bs->bronze_arrow)
        for (int k = 0; k < WOBS_OBJS; k++) {
            const uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
            int x = v->x + wobs_off_decode(r[3]), y = v->y + wobs_off_decode(r[4]);
            if (wbot_rec_id(r) == (uint32_t)bs->bronze_arrow + 1u && !wbot_depleted(b, x, y) && wbot_reaches(bs, v->x, v->y, x, y, v->plane) &&
                mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2]) {
                b->doing = "ranged: take arrows";
                act[WHEAD_PRIMARY] = WACT_OBJ + k * WOBS_OPS + 2;
                return;
            }
        }
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int c = WACT_NPC + k * WOBS_OPS + bs->attack_op[row] - 1, x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (!bs->kill[row] || !mask[WMASK_PRIMARY + c] || wbot_cheb(x, y, b->ax, b->ay) > WBOT_WORK[b->kind][2] || wbot_depleted(b, x, y)) continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        return;
    }
    const Wsite* s = wbot_site_near(bs, b, WSITE_KILL, 0, 0, v->x, v->y);
    if (!s) {
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        return;
    }
    wbot_walk(bs, b, v, obs, mask, s->x, s->y, 0, 3, bs->work_field[b->at][s - bs->work[b->at]], act);
}

/** 1 when any steppable tile within 2 of (ox, oy) on plane is reachable from (px, py) on plane. */
static inline int wbot_roof_reaches(const WbotStatic* bs, int px, int py, int ox, int oy, int plane) {
    for (int dx = -2; dx <= 2; dx++)
        for (int dy = -2; dy <= 2; dy++) {
            int tx = ox + dx, ty = oy + dy;
            if (wbot_cheb(px, py, tx, ty) <= WOBS_FAR_R && osrs_world_step(bs->s, (uint32_t)tx, (uint32_t)ty, (uint32_t)plane) &&
                wbot_reaches(bs, px, py, tx, ty, plane))
                return 1;
        }
    return 0;
}

static inline void wbot_agility_roof(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask,
                                     int take_marks, int act[WHEAD_N]) {
    if (v->interact || v->route) {
        b->doing = take_marks ? "agility: roof" : "exit: roof";
        return;
    }
    if (take_marks) {
        for (int k = 0; k < WOBS_OBJS; k++) {
            const uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
            int x = v->x + wobs_off_decode(r[3]), y = v->y + wobs_off_decode(r[4]);
            if (wbot_rec_id(r) == (uint32_t)bs->mark_grace + 1u && wbot_reaches(bs, v->x, v->y, x, y, v->plane)) {
                if (v->used == WOBS_INV && wbot_slot(v, bs->mark_grace) < 0 && wbot_drop_junk(bs, v, mask, act)) {
                    b->doing = "drop for a free slot";
                    return;
                }
                if (mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2]) {
                    b->doing = "agility: mark";
                    act[WHEAD_PRIMARY] = WACT_OBJ + k * WOBS_OPS + 2;
                    return;
                }
            }
        }
    }
    b->doing = take_marks ? "agility: roof" : "exit: roof";
    int ci = -1, best_cd = 1 << 30;
    for (int c = 0; c < WBOT_COURSES; c++) {
        int d = wbot_cheb(v->x, v->y, bs->courses[c].s[0].x, bs->courses[c].s[0].y);
        if (d < best_cd) best_cd = d, ci = c;
    }
    const WbotCourse* co = &bs->courses[ci];
    int msg = obs[WOBS_SELF_MESSAGE];
    if ((msg == WORLD_MSG_NOTHING_INTERESTING * (256 / WORLD_MSG_COUNT) || msg == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) &&
        b->aux_cnt > 0 && b->aux_cnt < co->n)
        wbot_mark_depleted(b, co->s[b->aux_cnt].x, co->s[b->aux_cnt].y, 20);
    int si = -1, best_sd = 1 << 30;
    for (int i = 1; i < co->n; i++) {
        const WbotObs* ob = &co->s[i];
        if (ob->plane != v->plane || wbot_depleted(b, ob->x, ob->y)) continue;
        int d = wbot_cheb(v->x, v->y, ob->x, ob->y);
        if (wbot_roof_reaches(bs, v->x, v->y, ob->x, ob->y, v->plane) && d < best_sd) best_sd = d, si = i;
    }
    if (si < 0) {
        for (int i = 1; i < co->n; i++) {
            const WbotObs* ob = &co->s[i];
            if (ob->plane != v->plane || wbot_depleted(b, ob->x, ob->y)) continue;
            int d = wbot_cheb(v->x, v->y, ob->x, ob->y);
            if (d < best_sd) best_sd = d, si = i;
        }
    }
    if (si < 0) {
        memset(b->depl_until, 0, sizeof(b->depl_until)), b->depl_max = 0;
        return;
    }
    const WbotObs* ob = &co->s[si];
    b->aux_cnt = (uint8_t)si;
    for (int k = 0; k < WOBS_LOCS; k++) {
        const uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
        uint32_t id = wbot_rec_id(r);
        if (!id) break;
        int lx = v->x + wobs_off_decode(r[2]), ly = v->y + wobs_off_decode(r[3]);
        int c = WACT_LOC + k * WOBS_OPS + ob->op - 1;
        if (id - 1 == ob->shown && wbot_cheb(lx, ly, ob->x, ob->y) <= 3 && mask[WMASK_PRIMARY + c]) {
            act[WHEAD_PRIMARY] = c;
            return;
        }
    }
    wbot_walk(bs, b, v, obs, mask, ob->x, ob->y, v->plane, 2, NULL, act);
}

/** Draynor (lvl 1) -> Al Kharid (lvl 20) -> Varrock (lvl 30) rooftop courses, taking Marks of Grace on each roof. */
static inline void wbot_agility(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (v->plane > 0 && wbot_field_dist(&bs->exit, v->x, v->y, v->plane) == WBOT_INF) {
        wbot_agility_roof(bs, b, v, obs, mask, 1, act);
        return;
    }
    int c = v->level[OSRS_SKILL_AGILITY] >= 30 ? 2 : v->level[OSRS_SKILL_AGILITY] >= 20 ? 1 : 0;
    if (c == 1 && v->x < 3268 && v->coins < 25) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        if (!b->resting) b->doing = "agility: toll coins";
        return;
    }
    const WbotObs* s0 = &bs->courses[c].s[0];
    b->doing = "agility: start";
    if (wbot_cheb(v->x, v->y, s0->x, s0->y) <= 12) {
        for (int k = 0; k < WOBS_LOCS; k++) {
            const uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
            uint32_t id = wbot_rec_id(r);
            if (!id) break;
            int lx = v->x + wobs_off_decode(r[2]), ly = v->y + wobs_off_decode(r[3]);
            int cl = WACT_LOC + k * WOBS_OPS + s0->op - 1;
            if (id - 1 == s0->shown && wbot_cheb(lx, ly, s0->x, s0->y) <= 3 && mask[WMASK_PRIMARY + cl]) {
                if (!v->interact && !v->route) act[WHEAD_PRIMARY] = cl;
                return;
            }
        }
    }
    wbot_walk(bs, b, v, obs, mask, s0->x, s0->y, 0, 2, bs->courses[c].start_field, act);
}

/** Gets Slayer tasks from Turael (Burthorpe, op 3), sails Port Sarim <-> Karamja for Monkeys if needed, and kills task NPCs. */
static inline void wbot_slayer(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    int on_karamja = v->plane == 0 && v->x < 2965 && v->y <= 3210 && v->y >= 2880;
    uint32_t rep_row = wbot_rec_id(obs + WOBS_SLAYER_AT);
    if (!rep_row) {
        if (on_karamja) {
            b->doing = "slayer: sail back";
            int k = wbot_npc_slot(bs, obs, 14984);
            if (k >= 0 && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + 2]) {
                if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS + 2;
                return;
            }
            wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->musa_tile), (int)osrs_world_tile_y(bs->musa_tile), 0, 3, bs->musa_field, act);
            return;
        }
        b->doing = "slayer: turael";
        int k = wbot_npc_slot(bs, obs, 13618);
        if (k < 0) k = wbot_npc_slot(bs, obs, 13619);
        if (k >= 0 && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + 2]) {
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS + 2;
            return;
        }
        wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->turael_tile), (int)osrs_world_tile_y(bs->turael_tile), 0, 3, bs->turael_field, act);
        return;
    }
    int tid = 0;
    uint16_t rep_npc = WORLD_ENV_NPC[rep_row].npc;
    for (int t = 1; t < WBOT_SLAYER_N && t < WORLD_SLAYER_TASK_COUNT; t++)
        if (WORLD_SLAYER_TASKS[t].rep_npc == rep_npc) {
            tid = t;
            break;
        }
    int food = 0;
    for (int i = 0; i < WOBS_INV; i++) food += v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & WBOT_OBJ_FOOD);
    int need_food = tid != 0;
    b->foraging = !on_karamja && (b->foraging ? wbot_raw(bs, v) || food < 10 : need_food && !food);
    if (b->foraging) {
        wbot_forage(bs, b, v, obs, mask, act);
        return;
    }
    if (tid && bs->slayer_karamja[tid] && !on_karamja) {
        if (v->coins < 60) {
            wbot_pickpocket(bs, b, v, obs, mask, act);
            if (!b->resting) b->doing = "slayer: fare coins";
            return;
        }
        b->doing = "slayer: sail karamja";
        int k = wbot_npc_slot(bs, obs, 14978);
        if (k < 0) k = wbot_npc_slot(bs, obs, 14980);
        if (k < 0) k = wbot_npc_slot(bs, obs, 14982);
        if (k >= 0 && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + 2]) {
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS + 2;
            return;
        }
        wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->sarim_tile), (int)osrs_world_tile_y(bs->sarim_tile), 0, 3, bs->sarim_field, act);
        return;
    }
    wbot_stance(v, obs, mask, act);
    b->doing = "slayer: fight";
    if (v->interact == WORLD_TARGET_NPC || v->route) return;
    b->resting = !food && (b->resting ? v->hp * 4 < v->hp_base * 3 : v->hp * 2 <= v->hp_base);
    if (b->resting) {
        b->doing = "slayer: rest";
        return;
    }
    for (int k = 0; k < WOBS_NPCS; k++) {
        const uint8_t* r = obs + WOBS_NPC_AT + k * WOBS_NPC_BYTES;
        uint32_t row = wbot_rec_id(r);
        if (!row) break;
        int c = WACT_NPC + k * WOBS_OPS + bs->attack_op[row] - 1, x = v->x + wobs_off_decode(r[2]), y = v->y + wobs_off_decode(r[3]);
        if (r[6] != 255 || !bs->attack_op[row] || !mask[WMASK_PRIMARY + c] || wbot_depleted(b, x, y) || !wbot_reaches(bs, v->x, v->y, x, y, v->plane))
            continue;
        if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_CANT_REACH * (256 / WORLD_MSG_COUNT)) {
            wbot_mark_depleted(b, x, y, 20);
            continue;
        }
        act[WHEAD_PRIMARY] = c;
        return;
    }
    if (!tid || !bs->slayer_field[tid]) {
        b->doing = "slayer: turael";
        wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->turael_tile), (int)osrs_world_tile_y(bs->turael_tile), 0, 3, bs->turael_field, act);
        return;
    }
    int tx = (int)osrs_world_tile_x(bs->slayer_tile[tid]), ty = (int)osrs_world_tile_y(bs->slayer_tile[tid]);
    if (v->x == tx && v->y == ty) {
        b->doing = "slayer: wait";
        return;
    }
    b->doing = "slayer: walk";
    wbot_walk(bs, b, v, obs, mask, tx, ty, 0, 0, bs->slayer_field[tid], act);
}

static int wbot_keep_farm(const WbotStatic* bs, uint16_t obj) {
    return obj == bs->rake || obj == bs->dibber || obj == bs->spade || obj == bs->potato_seed || obj == WORLD_ENV_COINS;
}

/** Buys rake/dibber/spade at Sarah and potato seeds at Olivia, then cycles Falador/Lumbridge patches raking weeds, planting and harvesting potatoes. */
static inline void wbot_farming(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (wbot_slot(v, bs->rake) < 0) {
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SARAH, bs->rake, WE_AMT_1, 40, "farm: buy tools", act);
        return;
    }
    if (wbot_slot(v, bs->dibber) < 0) {
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SARAH, bs->dibber, WE_AMT_1, 20, "farm: buy tools", act);
        return;
    }
    if (wbot_slot(v, bs->spade) < 0) {
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SARAH, bs->spade, WE_AMT_1, 10, "farm: buy tools", act);
        return;
    }
    int pslot = wbot_slot(v, bs->potato_seed);
    if (pslot < 0 || obs[WOBS_INV_AT + pslot * WOBS_INV_BYTES + 2] < wobs_qty8(3)) {
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_OLIVIA, bs->potato_seed, WE_AMT_10, 25, "farm: buy seeds", act);
        return;
    }
    if (v->used >= WOBS_INV - 3 && wbot_drop_keep(bs, v, mask, wbot_keep_farm, act)) {
        b->doing = "farm: drop";
        return;
    }
    const WbotPatch* pt = &bs->farm[b->farm_i % bs->n_farm];
    if (v->interact || v->route) {
        b->doing = "farm: patch";
        return;
    }
    if ((uint32_t)v->used != b->cook_raw) b->cook_raw = (uint32_t)v->used, b->cook_last = b->t;
    if (wbot_cheb(v->x, v->y, pt->x, pt->y) <= 8) {
        int lk = -1, best_d = 1 << 30;
        for (int k = 0; k < WOBS_LOCS; k++) {
            const uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
            uint32_t id = wbot_rec_id(r);
            if (!id) break;
            int lx = v->x + wobs_off_decode(r[2]), ly = v->y + wobs_off_decode(r[3]), d = wbot_cheb(lx, ly, pt->x, pt->y);
            if (id - 1 == pt->shown && d <= 4 && d < best_d) best_d = d, lk = k;
        }
        if (lk >= 0) {
            int ss = wbot_slot(v, bs->potato_seed);
            int seed_sel = ss >= 0 && obs[WOBS_INV_AT + ss * WOBS_INV_BYTES + 3] == 255;
            if (seed_sel) {
                if (mask[WMASK_PRIMARY + WACT_LOC + lk * WOBS_OPS]) {
                    b->doing = "farm: plant";
                    act[WHEAD_PRIMARY] = WACT_LOC + lk * WOBS_OPS;
                    b->cook_last = b->t;
                } else wbot_select_inv(obs, mask, ss, act);
                return;
            }
            int state = obs[WOBS_LOC_AT + lk * WOBS_LOC_BYTES + 4];
            int op = WACT_LOC + lk * WOBS_OPS;
            if ((state >= 64 && state < 112) || state >= 208) {
                if (mask[WMASK_PRIMARY + op]) {
                    b->doing = state >= 240 ? "farm: harvest" : state == 208 ? "farm: clear" : "farm: rake";
                    if (b->cook_last && b->t - b->cook_last < 6) return;
                    act[WHEAD_PRIMARY] = op;
                    b->cook_last = b->t;
                    return;
                }
            }
            if (pt->allot && state < 64 && mask[WMASK_INV + WACT_INV_USE + ss]) {
                b->doing = "farm: plant";
                wbot_select_inv(obs, mask, ss, act);
                return;
            }
            b->farm_i = (uint8_t)((b->farm_i + 1) % bs->n_farm);
            b->cook_last = 0;
            return;
        }
    }
    b->doing = "farm: walk";
    b->cook_last = 0;
    wbot_walk(bs, b, v, obs, mask, pt->x, pt->y, 0, 3, pt->field, act);
}

static int wbot_keep_hunter(const WbotStatic* bs, uint16_t obj) {
    return obj == bs->bird_snare || obj == bs->shantay_pass || obj == WORLD_ENV_COINS || (obj >= 1823 && obj <= 1831);
}
static int wbot_keep_hunter_fund_tools(const WbotStatic* bs, uint16_t obj) {
    return wbot_keep_hunter(bs, obj) || (bs->obj[obj] & (WBOT_OBJ_AXE | WBOT_OBJ_NET | WBOT_OBJ_TINDERBOX | WBOT_OBJ_FOOD)) != 0;
}
static int wbot_keep_hunter_fund(const WbotStatic* bs, uint16_t obj) { return wbot_keep_hunter_fund_tools(bs, obj) || wbot_is_log(bs, obj); }

/** Buys Shantay pass + waterskins at Shantay, crosses into the desert, buys Bird Snares at Nardah, catches Crimson Swifts to lvl 5,
    then catches Golden Warblers at (3395,3143) outside desert heat. */
static inline void wbot_hunter(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (v->modal == WORLD_MODAL_DIALOG) {
        b->doing = "hunt: pass dialog";
        if (mask[WMASK_IFACE + WIF_WIN + 0]) act[WHEAD_IFACE] = WIF_WIN + 0;
        return;
    }
    int snares = wbot_slot(v, bs->bird_snare) >= 0;
    int north_of_pass = v->y >= 3117 && v->x < 3360;
    if (north_of_pass) {
        if (v->modal == WORLD_MODAL_GE) {
            int sell_any = wbot_ge_sellable(bs, v, wbot_keep_hunter_fund_tools);
            if (sell_any && v->coins < 400) {
                wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_hunter_fund_tools, wbot_keep_hunter_fund, act);
                return;
            }
        }
        int food = 0;
        for (int i = 0; i < WOBS_INV; i++) food += v->inv[i] != OSRS_OBJ_NONE && (bs->obj[v->inv[i]] & WBOT_OBJ_FOOD);
        b->foraging = v->x < 3268 && (b->foraging ? wbot_raw(bs, v) || food < 8 : food < 4);
        if (b->foraging) {
            wbot_forage(bs, b, v, obs, mask, act);
            return;
        }
        int skins = 0;
        for (int i = 0; i < WOBS_INV; i++) skins += v->inv[i] >= 1823 && v->inv[i] <= 1829;
        if (wbot_slot(v, bs->shantay_pass) < 0) {
            uint32_t need = 260u;
            if (v->coins < need) {
                wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_hunter_fund_tools, wbot_keep_hunter_fund, act);
                return;
            }
            wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SHANTAY, bs->shantay_pass, WE_AMT_1, 10, "hunt: buy pass", act);
            return;
        }
        if (skins < 5) {
            wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SHANTAY, bs->waterskin4, WE_AMT_1, 35, "hunt: buy water", act);
            return;
        }
        b->doing = "hunt: shantay pass";
        if (wbot_cheb(v->x, v->y, 3304, 3117) <= 10) {
            int c = wbot_loc_shown_class(obs, mask, bs->shantay_gate_shown);
            if (c && !v->interact && !v->route) {
                act[WHEAD_PRIMARY] = c;
                return;
            }
        }
        wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->shantay_gate_tile), (int)osrs_world_tile_y(bs->shantay_gate_tile), 0, 2, bs->shantay_gate_field, act);
        return;
    }
    if (!v->interact && !v->route && v->modal == WORLD_MODAL_NONE) {
        for (int k = 0; k < WOBS_OBJS; k++) {
            const uint8_t* r = obs + WOBS_OBJ_AT + k * WOBS_OBJ_BYTES;
            if (wbot_rec_id(r) == (uint32_t)bs->bird_snare + 1u && mask[WMASK_PRIMARY + WACT_OBJ + k * WOBS_OPS + 2]) {
                b->doing = "hunt: trap";
                act[WHEAD_PRIMARY] = WACT_OBJ + k * WOBS_OPS + 2;
                return;
            }
        }
    }
    int any_trap_view = 0;
    for (int k = 0; k < WOBS_LOCS; k++) {
        uint32_t id = wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES);
        if (!id) break;
        if (id - 1 == bs->trap_set_shown || id - 1 == bs->trap_caught_shown || id - 1 == bs->trap_failed_shown) any_trap_view = 1;
    }
    if (snares) b->hunt_nosnare = 0;
    else if (any_trap_view) b->hunt_nosnare++;
    if (!snares && (!any_trap_view || b->hunt_nosnare >= 350)) {
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_NARDAH, bs->bird_snare, WE_AMT_5, 40, "hunt: buy snare", act);
        return;
    }
    if (v->modal == WORLD_MODAL_SHOP) return;
    uint32_t goal = v->level[OSRS_SKILL_HUNTER] >= 5 ? bs->warbler_tile : bs->swift_tile;
    const WbotField* gf = v->level[OSRS_SKILL_HUNTER] >= 5 ? bs->warbler_field : bs->swift_field;
    int gx = (int)osrs_world_tile_x(goal), gy = (int)osrs_world_tile_y(goal);
    if (v->level[OSRS_SKILL_HUNTER] >= 5 && v->plane == 0 && wbot_field_dist(bs->warbler_field, v->x, v->y, 0) == WBOT_INF) {
        b->doing = "hunt: walk";
        wbot_walk(bs, b, v, obs, mask, bs->shops[WSHOP_NARDAH].x, bs->shops[WSHOP_NARDAH].y, 0, 3, bs->shops[WSHOP_NARDAH].field, act);
        return;
    }
    if (!any_trap_view && wbot_cheb(v->x, v->y, gx, gy) > WHT_SEEK_RANGE) {
        b->doing = "hunt: walk";
        wbot_walk(bs, b, v, obs, mask, gx, gy, 0, WHT_SEEK_RANGE, gf, act);
        return;
    }
    if (v->used >= WOBS_INV - 3 && wbot_drop_keep(bs, v, mask, wbot_keep_hunter, act)) {
        b->doing = "hunt: drop";
        return;
    }
    b->doing = "hunt: trap";
    if (v->interact || v->route) return;
    for (int k = 0; k < WOBS_LOCS; k++) {
        const uint8_t* r = obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES;
        uint32_t id = wbot_rec_id(r);
        if (!id) break;
        int lx = v->x + wobs_off_decode(r[2]), ly = v->y + wobs_off_decode(r[3]);
        if ((id - 1 == bs->trap_caught_shown || id - 1 == bs->trap_failed_shown) && !wbot_depleted(b, lx, ly) &&
            mask[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS]) {
            if (obs[WOBS_SELF_MESSAGE] == WORLD_MSG_NOTHING_INTERESTING * (256 / WORLD_MSG_COUNT)) {
                wbot_mark_depleted(b, lx, ly, 20);
                continue;
            }
            act[WHEAD_PRIMARY] = WACT_LOC + k * WOBS_OPS;
            return;
        }
    }
    int sn = wbot_slot(v, bs->bird_snare);
    if (sn < 0) return;
    int lay = 1 + sn * WOBS_OPS;
    if (mask[WMASK_INV + lay]) act[WHEAD_INV] = lay;
    else if (!any_trap_view) {
        /* A blocked tile masks Lay before it can produce a refusal message. */
        for (int k = 0; k < 8; k++) {
            const int8_t* d = WBOT_STEP_OFF[(b->t + (uint32_t)k) % 8];
            int c = WACT_WALK + (d[0] + WOBS_GRID_R) * WOBS_GRID + d[1] + WOBS_GRID_R;
            if (mask[WMASK_PRIMARY + c]) {
                act[WHEAD_PRIMARY] = c;
                return;
            }
        }
    }
}

static int wbot_keep_con(const WbotStatic* bs, uint16_t obj) {
    return (bs->obj[obj] & (WBOT_OBJ_AXE | WBOT_OBJ_HAMMER)) || obj == bs->saw || obj == bs->nails || obj == bs->plank || obj == bs->tree_out[2] || obj == WORLD_ENV_COINS;
}

static int wbot_keep_con_tools(const WbotStatic* bs, uint16_t obj) {
    return (bs->obj[obj] & (WBOT_OBJ_AXE | WBOT_OBJ_HAMMER)) || obj == bs->saw || obj == bs->nails || obj == bs->plank || obj == WORLD_ENV_COINS;
}

/** Funds Construction via GE: sells starter kit immediately, else chops logs near Sawmill and sells full loads on GE. */
static inline void wbot_con_fund(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (b->t < b->ge_resume) {
        wbot_pickpocket(bs, b, v, obs, mask, act);
        return;
    }
    int sell_any = wbot_ge_sellable(bs, v, wbot_keep_con_tools);
    int sell_kit = wbot_ge_sellable(bs, v, wbot_keep_con);
    if (v->modal == WORLD_MODAL_GE) {
        b->doing = "con: ge sell";
        wbot_ge(bs, b, v, obs, mask, OSRS_OBJ_NONE, 1, wbot_keep_con_tools, act);
        return;
    }
    if (sell_kit || (v->used == WOBS_INV && sell_any)) {
        b->doing = "con: ge go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    if (v->used == WOBS_INV && wbot_drop_keep(bs, v, mask, wbot_keep_con_tools, act)) {
        b->doing = "con: drop";
        return;
    }
    b->doing = "con: chop gp";
    wbot_gather(bs, b, v, obs, mask, WSITE_TREE, wbot_tree(bs, b, v, OSRS_SKILL_WOODCUTTING, bs->tree_level), act);
}

/** Walks inside a dynamic POH instance using the live walk mask toward (tx, ty). */
static inline void wbot_poh_step(const WbotView* v, const uint8_t* mask, int tx, int ty, int act[WHEAD_N]) {
    int pick = 0, best = wbot_cheb(v->x, v->y, tx, ty);
    for (int dx = -WOBS_GRID_R; dx <= WOBS_GRID_R; dx++)
        for (int dy = -WOBS_GRID_R; dy <= WOBS_GRID_R; dy++) {
            int c = WACT_WALK + (dx + WOBS_GRID_R) * WOBS_GRID + dy + WOBS_GRID_R;
            int d = wbot_cheb(v->x + dx, v->y + dy, tx, ty);
            if (mask[WMASK_PRIMARY + c] && d < best) best = d, pick = c;
        }
    if (pick) act[WHEAD_PRIMARY] = pick;
}

/** Buys a house at Varrock Estate Agent, buys Saw + Bronze Nails and converts chopped logs to Planks at the Sawmill, then enters
    Rimmington POH in Build mode to build & remove Parlour chairs. */
static inline void wbot_construction(const WbotStatic* bs, WbotState* b, const World* w, uint32_t agent, const WbotView* v, const uint8_t* obs,
                                     const uint8_t* mask, int act[WHEAD_N]) {
    int in_poh = v->plane == WCN_PLANE && wcn_house_of(bs->s, (uint32_t)v->x, (uint32_t)v->y) == (int)agent;
    int planks = wbot_count(v, bs->plank);
    int ns = wbot_slot(v, bs->nails), nail_q = ns >= 0 ? obs[WOBS_INV_AT + ns * WOBS_INV_BYTES + 2] : 0;
    if (in_poh) {
        int can_chair = obs[WOBS_EXT_FLAGS + 1] && planks >= 2 && nail_q >= wobs_qty8(2) &&
                        wbot_slot(v, bs->saw) >= 0 && wbot_flag_slot(bs, v, WBOT_OBJ_HAMMER) >= 0;
        if (v->modal == WORLD_MODAL_BUILD) {
            b->doing = "con: build menu";
            if (can_chair) wbot_iface(mask, WIF_WIN + 0, -1, act);
            return;
        }
        if (v->interact || v->route) {
            b->doing = "con: poh";
            return;
        }
        if (can_chair) {
            b->doing = "con: chair";
            for (int k = 0; k < WOBS_LOCS; k++) {
                uint32_t id = wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES);
                if (!id) break;
                uint16_t def = (uint16_t)(id - 1);
                int is_chair = def == bs->chair_shown[0] || def == bs->chair_shown[1] || def == bs->chair_shown[2];
                int is_furn = def != bs->con_exit_shown && w->con->ix->role[def] == WCN_ROLE_FURNITURE;
                int c = WACT_LOC + k * WOBS_OPS + 4;
                if ((is_chair || is_furn) && mask[WMASK_PRIMARY + c]) {
                    act[WHEAD_PRIMARY] = c;
                    return;
                }
            }
            int py = (int)(wcn_origin_y(agent) + (WCN_START_Y + 1) * 8 + 4);
            int px = (int)(wcn_origin_x(agent) + WCN_START_X * 8 + 4);
            wbot_poh_step(v, mask, px, py, act);
            return;
        }
        b->doing = "con: exit poh";
        int c = wbot_loc_shown_class(obs, mask, bs->con_exit_shown);
        if (c) act[WHEAD_PRIMARY] = c;
        else {
            int py = (int)(wcn_origin_y(agent) + WCN_START_Y * 8 + 4);
            int px = (int)(wcn_origin_x(agent) + WCN_START_X * 8 + 4);
            wbot_poh_step(v, mask, px, py, act);
        }
        return;
    }
    if (v->modal == WORLD_MODAL_DIALOG) {
        b->doing = "con: buy house";
        if (mask[WMASK_IFACE + WIF_WIN + 0]) act[WHEAD_IFACE] = WIF_WIN + 0;
        return;
    }
    if (v->modal == WORLD_MODAL_GE) {
        int sell_any = wbot_ge_sellable(bs, v, wbot_keep_con_tools);
        if (sell_any && v->coins < 2600) {
            b->doing = "con: ge sell";
            wbot_ge(bs, b, v, obs, mask, OSRS_OBJ_NONE, 1, wbot_keep_con_tools, act);
            return;
        }
    }
    if (!obs[WOBS_EXT_FLAGS]) {
        if (v->coins < 1050) {
            wbot_con_fund(bs, b, v, obs, mask, act);
            return;
        }
        b->doing = "con: estate agent";
        int k = wbot_npc_slot(bs, obs, 3097);
        if (k >= 0 && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS]) {
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS;
            return;
        }
        wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->estate_tile), (int)osrs_world_tile_y(bs->estate_tile), 0, 3, bs->estate_field, act);
        return;
    }
    if (wbot_slot(v, bs->saw) < 0) {
        if (v->coins < 30) {
            wbot_con_fund(bs, b, v, obs, mask, act);
            return;
        }
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SAWMILL, bs->saw, WE_AMT_1, 30, "con: buy saw", act);
        return;
    }
    int low_con = v->level[OSRS_SKILL_CONSTRUCTION] < 5;
    if (nail_q < wobs_qty8(low_con ? 2 : 50)) {
        uint32_t ncost = low_con ? 10 : 120;
        if (v->coins < ncost) {
            wbot_con_fund(bs, b, v, obs, mask, act);
            return;
        }
        wbot_shop_buy(bs, b, v, obs, mask, WSHOP_SAWMILL, bs->nails, low_con ? WE_AMT_5 : WE_AMT_50, ncost, "con: buy nails", act);
        return;
    }
    int logs = wbot_count(v, bs->tree_out[2]);
    if (v->modal == WORLD_MODAL_BUILD) {
        b->doing = "con: buy planks";
        wbot_iface(mask, WIF_WIN + 0, WE_AMT_ALL, act);
        return;
    }
    if (v->used - logs - planks > WOBS_INV - 10 && wbot_drop_keep(bs, v, mask, wbot_keep_con, act)) {
        b->doing = "con: drop";
        return;
    }
    int batch = low_con ? 2 : 14;
    if (planks < batch && !logs && v->coins < (uint32_t)batch * 100u + 50u) {
        wbot_con_fund(bs, b, v, obs, mask, act);
        return;
    }
    if (planks < batch && logs + planks < batch) {
        b->doing = "con: chop logs";
        wbot_gather(bs, b, v, obs, mask, WSITE_TREE, bs->tree_out[2], act);
        return;
    }
    if (logs > 0) {
        uint32_t cost = (uint32_t)logs * 100u;
        if (v->coins < cost) {
            wbot_con_fund(bs, b, v, obs, mask, act);
            return;
        }
        b->doing = "con: sawmill";
        int k = wbot_npc_slot(bs, obs, WCN_NPC_SAWMILL);
        if (k >= 0 && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + 2]) {
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS + 2;
            return;
        }
        wbot_walk(bs, b, v, obs, mask, bs->shops[WSHOP_SAWMILL].x, bs->shops[WSHOP_SAWMILL].y, 0, 3, bs->shops[WSHOP_SAWMILL].field, act);
        return;
    }
    b->doing = "con: enter poh";
    if (wbot_cheb(v->x, v->y, (int)osrs_world_tile_x(bs->rimm_portal_tile), (int)osrs_world_tile_y(bs->rimm_portal_tile)) <= 12) {
        for (int k = 0; k < WOBS_LOCS; k++) {
            uint32_t id = wbot_rec_id(obs + WOBS_LOC_AT + k * WOBS_LOC_BYTES);
            if (!id) break;
            int c = WACT_LOC + k * WOBS_OPS + 2;
            if (id - 1 == bs->con_portal_shown && mask[WMASK_PRIMARY + c]) {
                if (!v->interact && !v->route) act[WHEAD_PRIMARY] = c;
                return;
            }
        }
    }
    wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->rimm_portal_tile), (int)osrs_world_tile_y(bs->rimm_portal_tile), 0, 3, bs->rimm_portal_field, act);
}

static int wbot_keep_herb(const WbotStatic* bs, uint16_t obj) { return obj == bs->grimy_guam || obj == WORLD_ENV_COINS; }
static int wbot_keep_herb_tools(const WbotStatic* bs, uint16_t obj) { return wbot_keep_herb(bs, obj) || (bs->obj[obj] & WBOT_OBJ_AXE) != 0; }
static int wbot_keep_herb_logs(const WbotStatic* bs, uint16_t obj) { return wbot_keep_herb_tools(bs, obj) || wbot_is_log(bs, obj); }
static const uint16_t WBOT_MEAT[4][2] = {{2132, 522}, {2134, 523}, {2136, 524}, {2138, 525}};
static int wbot_keep_herb_quest_tools(const WbotStatic* bs, uint16_t obj) {
    for (int i = 0; i < 4; i++)
        if (obj == WBOT_MEAT[i][0] || obj == WBOT_MEAT[i][1]) return 1;
    return wbot_keep_herb_tools(bs, obj) || obj == bs->trout;
}
static int wbot_keep_herb_quest(const WbotStatic* bs, uint16_t obj) { return wbot_keep_herb_quest_tools(bs, obj) || wbot_is_log(bs, obj); }

/** Count missing supplies before the trip to Taverley. An enchanted meat already satisfies its ingredient. */
static inline int wbot_herb_stock(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    uint16_t want = OSRS_OBJ_NONE;
    uint32_t missing = 0;
    for (int i = 0; i < 4; i++) {
        if (wbot_slot(v, WBOT_MEAT[i][0]) >= 0 || wbot_slot(v, WBOT_MEAT[i][1]) >= 0) continue;
        want = WBOT_MEAT[i][0];
        missing++;
    }
    int trout = wbot_count(v, bs->trout);
    if (trout < 6) {
        want = bs->trout;
        missing += (uint32_t)(6 - trout);
    }
    if (wbot_slot(v, bs->grimy_guam) < 0) {
        want = bs->grimy_guam;
        missing++;
    }
    if (want == OSRS_OBJ_NONE) return 0;
    if (v->coins < missing) {
        wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_herb_quest_tools, wbot_keep_herb_quest, act);
    } else if (v->used == WOBS_INV) {
        b->doing = "herb: make room";
        wbot_drop_keep(bs, v, mask, wbot_keep_herb_quest_tools, act);
    } else if (v->modal == WORLD_MODAL_GE) {
        b->doing = "herb: buy supplies";
        wbot_ge(bs, b, v, obs, mask, want, 1, wbot_keep_all, act);
    } else {
        b->doing = "herb: ge go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
    }
    return 1;
}

/** Completes Druidic Ritual via the quest solver, then buys Grimy Guam on GE, cleans it, and sells Clean Guam back. */
static inline void wbot_herblore(const WbotStatic* bs, WbotState* b, const World* w, uint32_t agent, const WbotView* v, const uint8_t* obs,
                                 const uint8_t* mask, int act[WHEAD_N]) {
    if (osrs_quest_status(w->agents[agent].quest, OSRS_QUEST_DRUIDICRITUAL) != OSRS_QUEST_DONE) {
        uint32_t prog = osrs_quest_var_get(w->agents[agent].quest, OSRS_QUEST_DEFS[OSRS_QUEST_DRUIDICRITUAL].progress);
        if (prog <= 2 && v->modal != WORLD_MODAL_DIALOG && v->plane == 0 && v->y < 6400) {
            int missing = 0;
            for (int i = 0; i < 4; i++)
                missing |= wbot_slot(v, WBOT_MEAT[i][0]) < 0 && wbot_slot(v, WBOT_MEAT[i][1]) < 0;
            if (b->t >= b->ge_resume && (!prog || missing) && wbot_herb_stock(bs, b, v, obs, mask, act)) return;
        }
        if (prog == 2) {
            int any_raw = 0;
            for (int i = 0; i < 4; i++) any_raw |= wbot_slot(v, WBOT_MEAT[i][0]) >= 0;
            if (v->y >= 6400 && !any_raw) {
                b->doing = "herb: exit dungeon";
                if (wbot_cheb(v->x, v->y, 2884, 9798) <= 6) {
                    int c = wbot_loc_shown_class(obs, mask, bs->tav_ladder_shown);
                    if (c && !v->interact && !v->route) {
                        act[WHEAD_PRIMARY] = c;
                        return;
                    }
                }
                wbot_walk(bs, b, v, obs, mask, 2884, 9798, 0, 2, bs->tav_exit_field, act);
                return;
            }
        }
        wbot_quest_run(bs, b, w, agent, v, obs, mask, WBOT_QUESTS, act);
        return;
    }
    int grimy = wbot_slot(v, bs->grimy_guam);
    if (grimy >= 0 && v->modal == WORLD_MODAL_NONE) {
        b->doing = "herb: clean";
        int c = 1 + grimy * WOBS_OPS;
        if (mask[WMASK_INV + c]) act[WHEAD_INV] = c;
        return;
    }
    int sellable = wbot_ge_sellable(bs, v, wbot_keep_herb);
    int units = v->coins >= 10 && v->used <= WOBS_INV - 10 ? 10 : 1;
    uint16_t buy = grimy < 0 && v->coins && v->used <= WOBS_INV - units ? bs->grimy_guam : OSRS_OBJ_NONE;
    if (v->modal == WORLD_MODAL_GE) {
        b->doing = buy != OSRS_OBJ_NONE ? "herb: ge buy" : "herb: ge sell";
        wbot_ge(bs, b, v, obs, mask, buy, units, sellable ? wbot_keep_herb : wbot_keep_all, act);
        return;
    }
    if (v->used > WOBS_INV - units && !sellable && wbot_drop_keep(bs, v, mask, wbot_keep_herb, act)) {
        b->doing = "herb: drop";
        return;
    }
    if (b->t >= b->ge_resume && (sellable || buy != OSRS_OBJ_NONE)) {
        b->doing = "herb: ge go";
        wbot_open(bs, b, v, obs, mask, WSITE_GE, act);
        return;
    }
    wbot_ge_fund(bs, b, v, obs, mask, wbot_keep_herb_tools, wbot_keep_herb_logs, act);
}

/* ---- universal zone exit ---- */

/** Exits POH, Karamja, deep desert (y < 2834), and agility rooftops when b->kind is not the owning bot, BEFORE wbot_tools or kind dispatch.
    Returns 1 if this tick was handled by an exit routine. */
static inline int wbot_exit_zone(const WbotStatic* bs, WbotState* b, const WbotView* v, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    if (b->kind != WBOT_RUNES && v->plane == 0 && v->y >= 4800 && v->y < 6400) {
        int portal = wbot_loc_shown_class(obs, mask, bs->portal_shown);
        if (portal) {
            b->doing = "exit: altar";
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = portal;
            return 1;
        }
    }
    if (v->plane == WCN_PLANE) {
        int h = wcn_house_of(bs->s, (uint32_t)v->x, (uint32_t)v->y);
        if (h >= 0) {
            if (b->kind == WBOT_CONSTRUCTION) return 0;
            if (v->modal != WORLD_MODAL_NONE) { b->doing = "exit: poh modal"; return 1; }
            b->doing = "exit: poh";
            if (v->interact || v->route) return 1;
            int c = wbot_loc_shown_class(obs, mask, bs->con_exit_shown);
            if (c) act[WHEAD_PRIMARY] = c;
            else {
                int px = (int)(wcn_origin_x((uint32_t)h) + WCN_START_X * 8 + 4);
                int py = (int)(wcn_origin_y((uint32_t)h) + WCN_START_Y * 8 + 4);
                wbot_poh_step(v, mask, px, py, act);
            }
            return 1;
        }
    }
    if (wbot_field_dist(&bs->exit, v->x, v->y, v->plane) != WBOT_INF) return 0;
    if (v->plane == 0 && wbot_field_dist(bs->musa_field, v->x, v->y, 0) != WBOT_INF) {
        if (b->kind == WBOT_SLAYER) return 0;
        if (v->modal != WORLD_MODAL_NONE) { b->doing = "exit: karamja modal"; return 1; }
        if (v->coins < 30) {
            b->doing = "exit: karamja home";
            if (!v->interact && !v->route && !obs[WOBS_SELF_HOME_CHANNEL] && mask[WMASK_SPELL + 1]) act[WHEAD_SPELL] = 1;
            return 1;
        }
        b->doing = "exit: karamja";
        int k = wbot_npc_slot(bs, obs, 14984);
        if (k >= 0 && mask[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + 2]) {
            if (!v->interact && !v->route) act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS + 2;
            return 1;
        }
        wbot_walk(bs, b, v, obs, mask, (int)osrs_world_tile_x(bs->musa_tile), (int)osrs_world_tile_y(bs->musa_tile), 0, 3, bs->musa_field, act);
        return 1;
    }
    if (v->plane == 0 && wbot_field_dist(bs->tav_exit_field, v->x, v->y, 0) != WBOT_INF) {
        if (b->kind == WBOT_HERBLORE || b->kind == WBOT_SLAYER) return 0;
        if (v->modal != WORLD_MODAL_NONE) { b->doing = "exit: taverley modal"; return 1; }
        b->doing = "exit: taverley";
        if (wbot_cheb(v->x, v->y, 2884, 9798) <= 6) {
            int c = wbot_loc_shown_class(obs, mask, bs->tav_ladder_shown);
            if (c && !v->interact && !v->route) { act[WHEAD_PRIMARY] = c; return 1; }
        }
        wbot_walk(bs, b, v, obs, mask, 2884, 9798, 0, 2, bs->tav_exit_field, act);
        return 1;
    }
    if (v->plane == 0 && v->y < 2834 && v->x >= 3130) {
        if (b->kind == WBOT_HUNTER) return 0;
        if (v->modal != WORLD_MODAL_NONE) { b->doing = "exit: desert modal"; return 1; }
        b->doing = "exit: desert";
        wbot_walk(bs, b, v, obs, mask, bs->shops[WSHOP_NARDAH].x, bs->shops[WSHOP_NARDAH].y, 0, 3, bs->shops[WSHOP_NARDAH].field, act);
        return 1;
    }
    if (v->plane > 0 && b->kind != WBOT_AGILITY) {
        for (int c = 0; c < WBOT_COURSES; c++)
            if (wbot_cheb(v->x, v->y, bs->courses[c].s[0].x, bs->courses[c].s[0].y) <= 60) {
                if (v->modal != WORLD_MODAL_NONE) { b->doing = "exit: roof modal"; return 1; }
                wbot_agility_roof(bs, b, v, obs, mask, 0, act);
                return 1;
            }
    }
    return 0;
}

/* ---- the policy ---- */

/** One tick of bot b: run above 30% energy, eat at half Hitpoints or less unless Hitpoints rose in the last 2 ticks.
    After delays, flee before changing equipment, leaving a zone, fetching tools or running the kind's script. */
static inline void wbot_act(const WbotStatic* bs, WbotState* b, const World* w, uint32_t agent, const uint8_t* obs, const uint8_t* mask, int act[WHEAD_N]) {
    memset(act, 0, sizeof(int) * WHEAD_N);
    b->blind = 0;
    WbotView v;
    wbot_view(&v, obs);
    b->t++;
    if (!v.run_on && v.run_pct >= 30 && mask[WMASK_SIDE + WACT_SIDE_RUN]) act[WHEAD_SIDE] = WACT_SIDE_RUN;
    if (v.hp > b->hp) b->hp_rose = b->t;
    if (v.hp * 2 <= v.hp_base && b->t - b->hp_rose >= 2)
        for (int i = 0; i < WOBS_INV; i++)
            if (mask[WMASK_EAT + 1 + i]) {
                act[WHEAD_EAT] = 1 + i;
                break;
            }
    b->hp = v.hp;
    b->at = b->kind;
    if (v.delayed) b->doing = "delayed";
    else if (wbot_office_intro(obs, mask, act)) b->doing = "first loss";
    else if (v.modal == WORLD_MODAL_TRADE) {
        b->blind = 1;
        b->doing = "trade";
    } else if (!wbot_flee(bs, b, &v, obs, mask, act)) {
        if ((b->kind == WBOT_COMBAT || b->kind == WBOT_SLAYER || b->kind == WBOT_PRAYER) &&
            v.weapon == bs->shortbow && v.modal == WORLD_MODAL_NONE) {
            b->doing = "melee: remove bow";
            if (!wbot_equip(obs, mask, WACT_SLOT + GEAR_SLOT_WEAPON, act) && v.used == WOBS_INV) wbot_drop_junk(bs, &v, mask, act);
        } else if (obs[WOBS_JOB_AT] && v.modal == WORLD_MODAL_NONE) {
            /* Reclicking the wheel restarts a queued single-item job. */
            b->doing = "producing";
        } else if (v.modal == WORLD_MODAL_GE && (wbot_ge_pending(b, obs, mask, act) || b->t < b->ge_resume)) {
            if (!b->ge_wait && !act[WHEAD_IFACE]) b->doing = "ge: leave";
        } else if (!wbot_exit_zone(bs, b, &v, obs, mask, act) && !wbot_tools(bs, b, &v, obs, mask, act)) switch (b->kind) {
        case WBOT_WOODCUT: wbot_woodcut(bs, b, &v, obs, mask, act); break;
        case WBOT_FISH_COOK: wbot_fish_cook(bs, b, &v, obs, mask, wbot_keep_net, act); break;
        case WBOT_MINE_SMELT: wbot_mine_smelt(bs, b, &v, obs, mask, act); break;
        case WBOT_GE_TRADE: wbot_ge_trade(bs, b, &v, obs, mask, act); break;
        case WBOT_FIREMAKE: wbot_firemake(bs, b, &v, obs, mask, act); break;
        case WBOT_THIEVE: wbot_thieve(bs, b, &v, obs, mask, act); break;
        case WBOT_FLETCH: wbot_fletch(bs, b, &v, obs, mask, act); break;
        case WBOT_PRAYER: wbot_kill_bury(bs, b, &v, obs, mask, WSITE_KILL, 0, act); break;
        case WBOT_SMITH: wbot_mine_smith(bs, b, &v, obs, mask, act); break;
        case WBOT_CRAFT: wbot_craft(bs, b, &v, obs, mask, act); break;
        case WBOT_COMBAT: wbot_combat(bs, b, &v, obs, mask, act); break;
        case WBOT_RUNES: wbot_runes(bs, b, &v, obs, mask, act); break;
        case WBOT_QUEST: wbot_quest(bs, b, w, agent, &v, obs, mask, act); break;
        case WBOT_SPIN: wbot_spin(bs, b, &v, obs, mask, act); break;
        case WBOT_MAGIC: wbot_magic(bs, b, &v, obs, mask, act); break;
        case WBOT_RANGED: wbot_ranged(bs, b, &v, obs, mask, act); break;
        case WBOT_AGILITY: wbot_agility(bs, b, &v, obs, mask, act); break;
        case WBOT_SLAYER: wbot_slayer(bs, b, &v, obs, mask, act); break;
        case WBOT_FARMING: wbot_farming(bs, b, &v, obs, mask, act); break;
        case WBOT_HUNTER: wbot_hunter(bs, b, &v, obs, mask, act); break;
        case WBOT_CONSTRUCTION: wbot_construction(bs, b, w, agent, &v, obs, mask, act); break;
        case WBOT_HERBLORE: wbot_herblore(bs, b, w, agent, &v, obs, mask, act); break;
        default: world_abort("world_bot: unknown kind");
        }
    }
    if (!v.delayed && v.modal != WORLD_MODAL_NONE && v.modal != WORLD_MODAL_TRADE && v.modal != WORLD_MODAL_DIALOG && !act[WHEAD_IFACE] &&
        !(v.modal == WORLD_MODAL_GE && b->ge_wait) &&
        mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) {
        act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
    }
    for (int h = 0; h < WHEAD_N; h++)
        if (!mask[WMASK_AT[h] + act[h]]) {
            fprintf(stderr, "world_bot: %s head %d class %d masked (%s)\n", WBOT_KIND_NAME[b->kind], h, act[h], b->doing);
            abort();
        }
}

#endif
