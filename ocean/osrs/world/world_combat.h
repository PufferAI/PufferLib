#ifndef OSRS_WORLD_COMBAT_H
#define OSRS_WORLD_COMBAT_H

#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/gen/skill_tables_generated.h"
#include "ocean/osrs/osrs_bolt_procs.h"
#include "ocean/osrs/osrs_combat.h"
#include "ocean/osrs/osrs_encounter.h"
static inline void world_damage_player(WorldPlayer* p, int damage) { encounter_damage_hp(&p->current[OSRS_SKILL_HITPOINTS], damage); }
static inline int world_drain_prayer_points(WorldPlayer* p, int total, int prayer_bonus) {
    return encounter_drain_prayer_points_raw(&p->current[OSRS_SKILL_PRAYER], &p->prayer_drain_counter, total, prayer_bonus);
}
static inline void world_tick_stat_clocks(WorldPlayer* p, EncounterStatClocks* c, int boost_period, int restore_period, int heal_period) {
    encounter_tick_stat_clocks_raw(p->base, p->current, c, boost_period, restore_period, heal_period);
}
#include "ocean/osrs/osrs_item_effects.h"
#include "ocean/osrs/osrs_consumables.h"
#include "ocean/osrs/osrs_prayers.h"
#include "ocean/osrs/osrs_special_attacks.h"
static inline void world_soul_attacked(WorldAgent* a, int behead) {
    a->p.soul_stacks = behead ? 0 : (uint8_t)(a->p.soul_stacks < OSRS_SOUL_STACKS_MAX ? a->p.soul_stacks + 1 : OSRS_SOUL_STACKS_MAX);
    a->c.q->soul_decay_ticks = OSRS_SOUL_DECAY_TICKS;
}
static inline void world_soul_tick(WorldAgent* a) {
    if (a->p.soul_stacks > 0) {
        if (a->c.q->soul_decay_ticks <= 1) {
            a->p.soul_stacks--;
            a->c.q->soul_decay_ticks = OSRS_SOUL_DECAY_TICKS;
        } else {
            a->c.q->soul_decay_ticks--;
        }
    }
}
#include "ocean/osrs/world/gen/combat_anims_generated.h"
#include "ocean/osrs/world/gen/combat_data_generated.h"
#include "ocean/osrs/world/gen/combat_gfx_generated.h"
#include "ocean/osrs/world/world_death.h"
#include "ocean/osrs/world/world_drops.h"
#include "ocean/osrs/world/world_charge_ops.h"
#include "ocean/osrs/world/world_toxin.h"
#include "ocean/osrs/world/world_combat_gear.h"

#define WORLD_NPC_REGEN_TICKS 100u
#define WORLD_NPC_TOXIN_IDLE 90u
#define WORLD_PLAYER_ATTACK_OP 2
#define WORLD_UNARMED_SPEED 4
#define WORLD_DROP_CAP 64
/* wiki Auto Retaliate: after 20 minutes without input the player stops retaliating. */
#define WORLD_RETALIATE_IDLE_TICKS 2000u
/* wiki Grave (oldid=15352580): idle for more than 10 seconds. At 600 ms per tick, 16 is 9.6 s and 17 is 10.2 s. */
#define WORLD_GRAVE_IDLE_TICKS 17u
/* wiki Ava's device: 20% of fired ammunition breaks on impact, the rest drops under the target unless a device recovers it. */
#define WORLD_AMMO_DROP_PCT 80u
/* rsmod PlayerCommons MAX_ATTACK_RANGE. */
#define WORLD_MAX_ATTACK_RANGE 10

/* Desert Treasure I guardians (npc gamevals fd_damis_tougher, firediamond_firewarrior, icediamond_icewarrior, blooddiamond_vampirewarrior;
   ice_gloves obj). Numbers: wiki Fareed (37 with ice gloves, magic around 20), wiki Kamil (5x2 magic), wiki Dessous (bats 5 magic + 5
   ranged, teleports, bored after three), second-form Damis drains 5% + 1 of current Prayer every tick in melee distance (wiki Desert Treasure I, Defeating Damis), KamilBehavior (ice 1 in 3 in melee,
   7-tick freeze), DessousBehavior (teleport at distance 5). */
enum { WORLD_NPC_DAMIS_TOUGHER = 683, WORLD_NPC_FAREED = 3456, WORLD_NPC_KAMIL = 3458, WORLD_NPC_DESSOUS = 3459, WORLD_OBJ_ICE_GLOVES = 1580 };
/* The Barrows brothers (barrows_ahrim .. barrows_verac) and their set effects (wiki <brother> pages, Barrows/Strategies): Dharok's max
   hit WORLD_DHAROK_MAX + 1% of it per missing hitpoint (29 full, 57 at 1); Verac 1 in 4 attacks past accuracy and protection, up to 23
   (15 through Protect from Melee); Guthan heals 1 in 4 landed hits by their damage; Karil takes 20% of Agility, Torag 20% of run energy
   on 1 in 4 landed hits, Torag hitting twice an attack (6 August 2025); Ahrim takes 5 Strength on 1 in 5 landed hits. Not built: Ahrim's
   Confuse, Weaken and Curse casts. */
enum { WORLD_NPC_AHRIM = 1672, WORLD_NPC_DHAROK, WORLD_NPC_GUTHAN, WORLD_NPC_KARIL, WORLD_NPC_TORAG, WORLD_NPC_VERAC, WORLD_DHAROK_MAX = 29,
       WORLD_VERAC_MAX = 23, WORLD_VERAC_PRAYED_MAX = 15 };
enum { WORLD_KAMIL_ICE_CHANCE = 3, WORLD_KAMIL_ICE_HIT = 5, WORLD_KAMIL_FREEZE_TICKS = 7, WORLD_FAREED_GLOVED_MAX = 37,
       WORLD_FAREED_MAGIC_MAX = 20, WORLD_DESSOUS_BAT_HIT = 5, WORLD_DESSOUS_TELEPORT_DISTANCE = 5, WORLD_DESSOUS_BORED = 3 };
enum { WORLD_NPC_TREUS_DAYTH = 3616, WORLD_TREUS_MELEE_MAX = 8, WORLD_TREUS_PICKAXE_MAX = 15, WORLD_TREUS_CRANE_MAX = 10,
       WORLD_TREUS_CART_MAX = 9 };
enum { WORLD_NPC_TARN_ARMOUR = 6438, WORLD_NPC_TARN_GHOST = 6476, WORLD_NPC_MUTANT_TARN = 6477 };
enum { WORLD_NPC_MOSS_GUARDIAN = 891, WORLD_NPC_AGRITH_NAAR = 911, WORLD_NPC_SLUG_PRINCE = 4797 };
enum { WORLD_NPC_GORAK_PLANE = 1834, WORLD_NPC_GORAK_GWD = 3141 };
enum { WORLD_NPC_SARACHNIS = 8713, WORLD_NPC_CALLISTO = 6609, WORLD_NPC_ARTIO = 11992, WORLD_NPC_VENENATIS = 6610, WORLD_NPC_SPINDEL = 11998,
       WORLD_OBJ_ARANEA_BOOTS = 29806 };
enum { WORLD_NPC_ZOGRE_FIRST = 866, WORLD_NPC_ZOGRE_LAST = 879, WORLD_NPC_BRENTLE_VAHN = 880, WORLD_NPC_SLASH_BASH = 882 };
enum { WORLD_NPC_FEVER_SPIDER = 626, WORLD_FEVER_SPIDER_GLOVED_MAX = 4, WORLD_FEVER_SPIDER_DISEASE = 40, WORLD_OBJ_SLAYER_GLOVES = 6720,
       WORLD_OBJ_HOLY_WRENCH = 6714 };
enum { WORLD_NPC_ICE_TROLL_KING = 5822, WORLD_NPC_ICE_TROLL_F1 = 1876, WORLD_NPC_ICE_TROLL_F2 = 5825, WORLD_NPC_ICE_TROLL_F3 = 5830,
       WORLD_OBJ_NEITIZNOT_SHIELD = 10826, WORLD_ITK_MELEE_MAX = 21, WORLD_ITK_SPEC_MAX = 16, WORLD_ITK_MAGIC_MAX = 11,
       WORLD_ITK_RANGE_MAX = 7, WORLD_ITK_FREEZE_TICKS = 7 };
enum { WORLD_OBJ_GADDERHAMMER = 7668, WORLD_OBJ_VAMPYRE_RING = 21140,
       WORLD_OBJ_SILVER_BOLTS = 9145, WORLD_OBJ_SILVER_BOLTS_P = 9292, WORLD_OBJ_SILVER_BOLTS_PP = 9299, WORLD_OBJ_SILVER_BOLTS_PPP = 9306 };
enum { WORLD_NPC_VAMP_JUVE_FIRST = 4427, WORLD_NPC_VAMP_JUVE_LAST = 4430, WORLD_NPC_VAMP_JUVE_HELD = 4432,
       WORLD_NPC_VAMP_JUV_FIRST = 4436, WORLD_NPC_VAMP_JUV_LAST = 4438, WORLD_NPC_VAMP_JUV_HELD = 4439 };
enum { WORLD_NPC_CORPOREAL_BEAST = 319, WORLD_NPC_DARK_ENERGY_CORE = 320, WORLD_NPC_DAGANNOTH_SUPREME = 2265,
       WORLD_NPC_DAGANNOTH_PRIME = 2266, WORLD_NPC_DAGANNOTH_REX = 2267, WORLD_NPC_SPINOLYP_1 = 5947,
       WORLD_NPC_SPINOLYP_2 = 5961, WORLD_NPC_SPINOLYP_3 = 5963, WORLD_NPC_WB_DOOR_SOUTH = 2250,
       WORLD_NPC_WB_DOOR_WEST = 2253, WORLD_NPC_WB_DOOR_NORTH = 2256 };
enum { WORLD_OBJ_RUNE_THROWNAXE = 805, WORLD_OBJ_BONE_SPEAR = 5016, WORLD_OBJ_ELYSIAN_SIGIL = 12819,
       WORLD_OBJ_SPECTRAL_SPIRIT_SHIELD = 12821, WORLD_OBJ_SPECTRAL_SIGIL = 12823, WORLD_OBJ_ARCANE_SIGIL = 12827,
       WORLD_OBJ_OSMUMTENS_FANG = 26219, WORLD_OBJ_OSMUMTENS_FANG_OR = 27246, WORLD_LOC_WB_INVIS_BLOCK = 8967 };
enum { WORLD_CORP_MELEE_MAX = 33, WORLD_CORP_MAGIC_MAX = 65, WORLD_CORP_DRAIN_MAX = 55, WORLD_CORP_SPLASH_MAIN_MAX = 40,
       WORLD_CORP_SPLASH_MAIN_ADJ = 30, WORLD_CORP_SPLASH_SUB_MAX = 30, WORLD_CORP_SPLASH_SUB_ADJ = 20,
       WORLD_CORP_STOMP_MIN = 30, WORLD_CORP_STOMP_MAX = 51, WORLD_CORP_CORE_HIT_MIN = 32, WORLD_CORP_CORE_MIN = 5,
       WORLD_CORP_CORE_MAX = 13, WORLD_CORP_ROOM_X = 2974 };
enum {
    WORLD_NPC_ZILYANA = 2205, WORLD_NPC_STARLIGHT = 2206, WORLD_NPC_GROWLER = 2207, WORLD_NPC_BREE = 2208,
    WORLD_NPC_GRAARDOR = 2215, WORLD_NPC_STRONGSTACK = 2216, WORLD_NPC_STEELWILL = 2217, WORLD_NPC_GRIMSPIKE = 2218,
    WORLD_NPC_KRIL = 3129, WORLD_NPC_TSTANON = 3130, WORLD_NPC_ZAKLN = 3131, WORLD_NPC_BALFRUG = 3132,
    WORLD_NPC_KREE_ARRA = 3162, WORLD_NPC_SKREE = 3163, WORLD_NPC_GEERIN = 3164, WORLD_NPC_KILISA = 3165,
    WORLD_GRAARDOR_MELEE_MAX = 60, WORLD_GRAARDOR_RANGED_MIN = 15, WORLD_GRAARDOR_RANGED_MAX = 35,
    WORLD_ZILYANA_MELEE_MAX = 27, WORLD_ZILYANA_MAGIC_MIN = 10, WORLD_ZILYANA_MAGIC_MAX = 20,
    WORLD_KREE_MELEE_MAX = 26, WORLD_KREE_RANGED_MAX = 71, WORLD_KREE_MAGIC_MAX = 21,
    WORLD_KRIL_MELEE_MAX = 47, WORLD_KRIL_SLAM_MIN = 35, WORLD_KRIL_SLAM_MAX = 49,
    WORLD_KRIL_MAGIC_MIN = 10, WORLD_KRIL_MAGIC_MAX = 30,
    WORLD_LOC_GWD_ALTAR_FIRST = 26363, WORLD_LOC_GWD_ALTAR_LAST = 26366, WORLD_GWD_ALTAR_COOLDOWN = 1000,
};

typedef enum { WORLD_GWD_NONE = -1, WORLD_GWD_SARADOMIN, WORLD_GWD_BANDOS, WORLD_GWD_ZAMORAK, WORLD_GWD_ARMADYL } WorldGwdRoomId;

typedef struct {
    uint16_t x0, y0, x1, y1;
    uint8_t plane;
} WorldGwdRoom;

static const WorldGwdRoom WORLD_GWD_ROOMS[4] = {
    {2889, 5258, 2907, 5275, 0},
    {2864, 5351, 2876, 5369, 2},
    {2918, 5318, 2936, 5331, 2},
    {2824, 5296, 2842, 5308, 2},
};

static inline WorldGwdRoomId world_gwd_boss_room(uint16_t npc) {
    if (npc < WORLD_NPC_ZILYANA || npc > WORLD_NPC_KREE_ARRA) return WORLD_GWD_NONE;
    switch (npc) {
        case WORLD_NPC_ZILYANA: return WORLD_GWD_SARADOMIN;
        case WORLD_NPC_GRAARDOR: return WORLD_GWD_BANDOS;
        case WORLD_NPC_KRIL: return WORLD_GWD_ZAMORAK;
        case WORLD_NPC_KREE_ARRA: return WORLD_GWD_ARMADYL;
        default: return WORLD_GWD_NONE;
    }
}

static inline WorldGwdRoomId world_gwd_npc_room(uint16_t npc) {
    if (npc < WORLD_NPC_ZILYANA || npc > WORLD_NPC_KILISA) return WORLD_GWD_NONE;
    if (npc <= WORLD_NPC_BREE) return WORLD_GWD_SARADOMIN;
    if (npc >= WORLD_NPC_GRAARDOR && npc <= WORLD_NPC_GRIMSPIKE) return WORLD_GWD_BANDOS;
    if (npc >= WORLD_NPC_KRIL && npc <= WORLD_NPC_BALFRUG) return WORLD_GWD_ZAMORAK;
    if (npc >= WORLD_NPC_KREE_ARRA) return WORLD_GWD_ARMADYL;
    return WORLD_GWD_NONE;
}

static inline int world_gwd_in_room(WorldGwdRoomId room, int x, int y, int plane) {
    const WorldGwdRoom* r = &WORLD_GWD_ROOMS[room];
    return plane == r->plane && x >= r->x0 && x <= r->x1 && y >= r->y0 && y <= r->y1;
}

static inline int world_npc_is_flying_armadyl(uint16_t npc) {
    return (unsigned)(npc - WORLD_NPC_KREE_ARRA) <= (unsigned)(WORLD_NPC_KILISA - WORLD_NPC_KREE_ARRA);
}

enum { WORLD_NPC_KBD = 239, WORLD_NPC_KQ_P1 = 963, WORLD_NPC_KQ_P2 = 965, WORLD_NPC_GIANT_MOLE = 5779 };
enum { WORLD_KQ_MORPH_TICKS = 20, WORLD_KQ_MAX_HIT = 31, WORLD_KQ_CHAIN_RANGE = 4, WORLD_KQ_RANGED_REACH = 24, WORLD_MOLE_BURROW_CHANCE = 4 };
enum { WORLD_KBD_MELEE_MAX = 25, WORLD_KBD_FIRE_MAX = 65, WORLD_KBD_SPECIAL_MAX = 50, WORLD_KBD_POISON = 8, WORLD_KBD_FREEZE_TICKS = 5,
       WORLD_KBD_SHOCK_DRAIN = 2 };
enum { WORLD_NPC_CHAOS_ELEMENTAL = 2054, WORLD_NPC_SCORPIA = 6615, WORLD_NPC_CRAZY_ARCH = 6618, WORLD_NPC_CHAOS_FANATIC = 6619,
       WORLD_NPC_DERANGED_ARCH = 7806, WORLD_CRAZY_MELEE_MAX = 15, WORLD_CRAZY_RANGED_MAX = 23, WORLD_CRAZY_BLAST_MAX = 24,
       WORLD_DERANGED_STD_MAX = 28, WORLD_DERANGED_BLAST_MAX = 56, WORLD_FANATIC_MAX = 31, WORLD_BOSS_BLAST_DELAY = 3,
       WORLD_BOSS_BOUNCE_DELAY = 2, WORLD_BOSS_SPECIAL_EVERY = 5, WORLD_SCORPIA_PRAYER_DRAIN = 2, WORLD_SCORPIA_GUARDIAN_HEAL = 8,
       WORLD_SCORPIA_GUARDIAN_PERIOD = 3, WORLD_SCORPIA_GUARDIAN_DESPAWN = 25, WORLD_SCORPIA_GUARDIAN_RANGE = 3 };

enum { WORLD_RNG_COMBAT = 0x10000, WORLD_RNG_HUNT = 0x10010, WORLD_RNG_CONSUME = 0x10020, WORLD_RNG_AMMO = 0x10030, WORLD_RNG_SCALE = 0x10031,
       WORLD_RNG_STEP_OUT = 0x10034,
       WORLD_RNG_TOXIN = 0x10032, WORLD_RNG_DISEASE = 0x10033, WORLD_RNG_HEAT = 0x10040, WORLD_RNG_PYRAMID = 0x10050, WORLD_RNG_BOSS = 0x10060,
       WORLD_RNG_DROP = 0x10200, WORLD_RNG_CORP = 0x10300 };

enum { WORLD_NPC_VORKATH_SLEEPING = 8059, WORLD_NPC_VORKATH_AWAKE = 8061, WORLD_NPC_ZOMBIFIED_SPAWN = 8063,
       WORLD_NPC_TORFINN_RELLEKKA = 7504, WORLD_NPC_TORFINN_UNGAEL = 7505,
       WORLD_LOC_UNGAEL_BOAT_RELLEKKA = 29917, WORLD_LOC_UNGAEL_BOAT = 31989, WORLD_LOC_VORKATH_ICE_CHUNKS = 31990,
       WORLD_OBJ_DRAGON_HUNTER_XBOW = 21012, WORLD_OBJ_DRAGON_HUNTER_XBOW_T = 25916,
       WORLD_OBJ_DRAGON_HUNTER_XBOW_B = 25918, WORLD_OBJ_DRAGON_HUNTER_LANCE = 22978,
       WORLD_VORKATH_LOOT_DESPAWN = 18000 };

enum { WORLD_NPC_ZULRAH_GREEN = 2042, WORLD_NPC_ZULRAH_RED = 2043, WORLD_NPC_ZULRAH_BLUE = 2044,
       WORLD_NPC_SNAKELING_MELEE = 2045, WORLD_NPC_SNAKELING_MAGIC = 2046, WORLD_NPC_ZULRAH_PRIESTESS = 2124,
       WORLD_LOC_ZULRAH_BOAT = 10068, WORLD_OBJ_ZUL_ANDRA_TELEPORT = 12938, WORLD_ZULRAH_LOOT_DESPAWN = 18000 };

static inline int world_npc_is_zulrah(uint16_t npc) {
    return npc >= WORLD_NPC_ZULRAH_GREEN && npc <= WORLD_NPC_ZULRAH_BLUE;
}

__attribute__((cold, noinline)) static void world_boss_reset(World* w, uint32_t i, uint16_t npc_id);
__attribute__((cold, noinline)) static void world_boss_hazards_expire(World* w);
__attribute__((cold, noinline)) static int world_boss_fight(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_boss_agent_hazards(World* w, uint32_t agent, int moved);
__attribute__((cold, noinline)) static void world_vorkath_boat(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_vorkath_ice_chunks(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_vorkath_poke(World* w, uint32_t agent, const WorldTarget* t);
__attribute__((cold, noinline)) static void world_vorkath_tick(World* w);
__attribute__((cold, noinline)) static void world_vorkath_fight(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_vorkath_spawn_turn(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_vorkath_agent_turn(World* w, uint32_t agent);
__attribute__((cold, noinline)) static void world_vorkath_npc_dying(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_vorkath_npc_die(World* w, uint32_t i, uint32_t owner);
__attribute__((cold, noinline)) static int world_vorkath_damage_mod(const World* w, uint32_t i, int damage);
__attribute__((cold, noinline)) static uint32_t world_vorkath_drop_tile(const World* w, uint32_t i, uint32_t hero);
__attribute__((cold, noinline)) static void world_zulrah_tick(World* w);
__attribute__((cold, noinline)) static void world_zulrah_snakeling_turn(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_zulrah_agent_turn(World* w, uint32_t agent);
__attribute__((cold, noinline)) static void world_zulrah_npc_dying(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_zulrah_npc_die(World* w, uint32_t i, uint32_t owner);
__attribute__((cold, noinline)) static int world_zulrah_is_diving(const World* w, uint32_t i);
__attribute__((cold, noinline)) static int world_zulrah_damage_mod(const World* w, uint32_t i, int damage, int hit_idx);
__attribute__((cold, noinline)) static uint32_t world_zulrah_drop_tile(const World* w, uint32_t i, uint32_t hero);
static inline int world_slayer_boss_owns_npc(const World* w, uint32_t i);
static inline int world_sb_is_def_boss(uint16_t nid);
static inline int world_sb_is_custom_static_npc(const World* w, uint32_t i);
__attribute__((cold, noinline)) static const OsrsNpcCombat* world_slayer_boss_npc_combat(const World* w, uint32_t i);
__attribute__((cold, noinline)) static uint8_t world_slayer_boss_attack_op(const World* w, uint32_t i);
__attribute__((cold, noinline)) static int world_slayer_boss_attackable(const World* w, uint32_t agent, uint32_t i);
__attribute__((cold, noinline)) static void world_slayer_boss_on_engage(World* w, uint32_t agent, uint32_t i);
__attribute__((cold, noinline)) static void world_slayer_boss_refuse_msg(World* w, uint32_t agent, uint32_t i);
__attribute__((cold, noinline)) static int world_slayer_boss_boost(const World* w, const WorldAgent* a, uint32_t i);
__attribute__((cold, noinline)) static int world_slayer_boss_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage);
__attribute__((cold, noinline)) static void world_slayer_boss_on_shadow_spell(World* w, uint32_t agent, uint32_t i);
__attribute__((cold, noinline)) static void world_slayer_boss_land_hit(World* w, uint32_t agent, const WorldHitOut* hit);
__attribute__((cold, noinline)) static void world_slayer_boss_on_hit(World* w, uint32_t agent, uint32_t i, uint16_t old_hp, uint16_t new_hp);
__attribute__((cold, noinline)) static void world_slayer_boss_npc_dying(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_slayer_boss_npc_die(World* w, uint32_t i, uint32_t owner);
__attribute__((cold, noinline)) static uint32_t world_slayer_boss_drop_tile(const World* w, uint32_t i, uint32_t hero);
__attribute__((cold, noinline)) static int world_slayer_boss_fight(World* w, uint32_t i, uint16_t npc_id);
__attribute__((cold, noinline)) static void world_slayer_boss_tick(World* w);
__attribute__((cold, noinline)) static void world_slayer_boss_agent_turn(World* w, uint32_t agent);
__attribute__((cold, noinline)) static int world_slayer_boss_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger);
__attribute__((cold, noinline)) static void world_slayer_boss_script(World* w, uint32_t agent, const WorldTarget* t);

static inline int world_npc_is_zogre(uint16_t npc) {
    return (npc >= WORLD_NPC_ZOGRE_FIRST && npc <= WORLD_NPC_ZOGRE_LAST) || npc == WORLD_NPC_SLASH_BASH;
}

static inline int world_npc_is_spinolyp(uint16_t npc) {
    return npc == WORLD_NPC_SPINOLYP_1 || npc == WORLD_NPC_SPINOLYP_2 || npc == WORLD_NPC_SPINOLYP_3;
}

static inline int world_obj_is_brutal(uint16_t obj) {
    return obj == 4773 || obj == 4778 || obj == 4783 || obj == 4788 || obj == 4793 || obj == 4798 || obj == 4803;
}

static inline const OsrsNpcCombat* world_cox_npc_combat(const World* w, uint32_t i);
static inline int world_cox_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_cox_npc_attack_op(const World* w, uint32_t i);
static inline int world_cox_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage);
static inline void world_cox_land_hit(World* w, uint32_t agent, uint32_t i, int damage);
static inline const OsrsNpcCombat* world_toa_npc_combat(const World* w, uint32_t i);
static inline int world_toa_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_toa_npc_attack_op(const World* w, uint32_t i);
static inline int world_toa_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
static inline void world_toa_land_hit(World* w, uint32_t agent, uint32_t i, int damage);
static inline void world_toa_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage);
static inline int world_toa_spec_cost(const World* w, uint32_t agent, int cost);
static inline int world_toa_blocks_consume(const World* w, uint32_t agent, uint8_t kind);
static inline int world_toa_def_roll_scale(const World* w, uint32_t i);
static inline void world_toa_clamp_def_drain(World* w, uint32_t i);
static inline const OsrsNpcCombat* world_tzhaar_npc_combat(const World* w, uint32_t i);
static inline int world_tzhaar_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_tzhaar_npc_attack_op(const World* w, uint32_t i);
static inline int world_tzhaar_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage);
static inline void world_tzhaar_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit);
static inline void world_tzhaar_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage);
static inline const OsrsNpcCombat* world_nex_moons_npc_combat(const World* w, uint32_t i);
static inline int world_nex_moons_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_nex_moons_npc_attack_op(const World* w, uint32_t i);
static inline uint32_t world_nex_moons_attack_delay_extra(const World* w, uint32_t agent);
static inline int world_nex_moons_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
static inline void world_nex_moons_land_hit(World* w, uint32_t agent, uint32_t i, int damage);
static inline void world_nex_moons_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage);
static inline void world_nex_moons_on_zaros_kill(World* w, uint32_t hero, uint16_t npc_id);
static inline const OsrsNpcCombat* world_tob_npc_combat(const World* w, uint32_t i);
static inline int world_tob_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_tob_npc_attack_op(const World* w, uint32_t i);
static inline int world_tob_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
static inline void world_tob_land_hit(World* w, uint32_t agent, uint32_t i, int damage, uint8_t freeze, uint8_t poison);
static inline void world_tob_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage);
static inline const OsrsNpcCombat* world_gc_npc_combat(const World* w, uint32_t i);
static inline int world_gc_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_gc_npc_attack_op(const World* w, uint32_t i);
static inline int world_gc_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
static inline void world_gc_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit);
static inline void world_gc_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage);
static inline int world_gc_attack_range(const World* w, uint32_t agent, int range);
static inline const OsrsNpcCombat* world_skilling_boss_npc_combat(const World* w, uint32_t i);
static inline int world_skilling_boss_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_skilling_boss_npc_attack_op(const World* w, uint32_t i);
static inline void world_skilling_boss_land_hit(World* w, uint32_t agent, uint32_t i, int damage);
static inline const OsrsNpcCombat* world_dt2_nm_npc_combat(const World* w, uint32_t i);
static inline int world_dt2_nm_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_dt2_nm_npc_attack_op(const World* w, uint32_t i);
static inline int world_dt2_nm_is_leviathan(const World* w, uint32_t i);
static inline uint32_t world_dt2_nm_attack_delay_extra(const World* w, uint32_t agent);
static inline void world_dt2_nm_on_consume(World* w, uint32_t agent, uint16_t obj);
static inline int world_dt2_nm_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
static inline void world_dt2_nm_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit);
static inline void world_dt2_nm_on_npc_hit_agent(World* w, uint32_t agent, uint32_t source, int damage);
static inline const OsrsNpcCombat* world_minigames_bis_npc_combat(const World* w, uint32_t i);
static inline int world_minigames_bis_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_minigames_bis_npc_attack_op(const World* w, uint32_t i);
static inline int world_minigames_bis_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
__attribute__((cold, noinline)) static void world_minigames_bis_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit);
__attribute__((cold, noinline)) static void world_minigames_bis_on_cyclops_kill(World* w, uint32_t hero, uint32_t i, uint16_t npc_id);
static inline int world_minigames_bis_try_god_spell(World* w, uint32_t agent, uint32_t npc_idx);
static inline const OsrsNpcCombat* world_midgame_npc_combat(const World* w, uint32_t i);
static inline int world_midgame_npc_attackable(const World* w, uint32_t agent, uint32_t i);
static inline uint8_t world_midgame_npc_attack_op(const World* w, uint32_t i);
static inline int world_midgame_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit);
static inline void world_midgame_land_hit(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit);

/* Moons and skilling bosses can take over static spawns, which have no owned-slot tag. */
static inline uint8_t world_combat_boss_kind(const World* w, uint32_t i) {
    uint8_t kind = world_boss_owned_kind(w, i);
    if (kind != WBOSS_NONE) return kind;
    if (__builtin_expect(w->nex_moons != NULL, 0) && world_nex_moons_owns_npc(w, i)) return WBOSS_NEX_MOONS;
    if (__builtin_expect(w->skilling_boss != NULL, 0) && world_skilling_boss_owns_npc(w, i)) return WBOSS_SKILLING;
    return WBOSS_NONE;
}

static inline const OsrsNpcCombat* world_boss_dispatch_npc_combat(const World* w, uint32_t i) {
    switch (world_combat_boss_kind(w, i)) {
        case WBOSS_COX:           return world_cox_npc_combat(w, i);
        case WBOSS_TOA:           return world_toa_npc_combat(w, i);
        case WBOSS_TZHAAR:        return world_tzhaar_npc_combat(w, i);
        case WBOSS_NEX_MOONS:     return world_nex_moons_npc_combat(w, i);
        case WBOSS_TOB:           return world_tob_npc_combat(w, i);
        case WBOSS_GAUNTLET_COLO: return world_gc_npc_combat(w, i);
        case WBOSS_SKILLING:      return world_skilling_boss_npc_combat(w, i);
        case WBOSS_DT2_NM:        return world_dt2_nm_npc_combat(w, i);
        case WBOSS_MINIGAMES_BIS: return world_minigames_bis_npc_combat(w, i);
        case WBOSS_MIDGAME:       return world_midgame_npc_combat(w, i);
        default:                  return world_slayer_boss_npc_combat(w, i);
    }
}

static inline int world_boss_dispatch_attackable(const World* w, uint32_t agent, uint32_t i) {
    switch (world_combat_boss_kind(w, i)) {
        case WBOSS_COX:           return world_cox_npc_attackable(w, agent, i);
        case WBOSS_TOA:           return world_toa_npc_attackable(w, agent, i);
        case WBOSS_ZULRAH:        return world_zulrah_is_diving(w, i) ? 0 : -1;
        case WBOSS_TZHAAR:        return world_tzhaar_npc_attackable(w, agent, i);
        case WBOSS_NEX_MOONS:     return world_nex_moons_npc_attackable(w, agent, i);
        case WBOSS_TOB:           return world_tob_npc_attackable(w, agent, i);
        case WBOSS_GAUNTLET_COLO: return world_gc_npc_attackable(w, agent, i);
        case WBOSS_SKILLING:      return world_skilling_boss_npc_attackable(w, agent, i);
        case WBOSS_DT2_NM:        return world_dt2_nm_npc_attackable(w, agent, i);
        case WBOSS_MINIGAMES_BIS: return world_minigames_bis_npc_attackable(w, agent, i);
        case WBOSS_MIDGAME:       return world_midgame_npc_attackable(w, agent, i);
        default:                  return -1;
    }
}

static inline int world_boss_dispatch_modify_hit(World* w, uint32_t agent, uint32_t i, int style, int damage, int max_hit, int hit_idx) {
    switch (world_boss_owned_kind(w, i)) {
        case WBOSS_VORKATH:       return world_vorkath_damage_mod(w, i, damage);
        case WBOSS_ZULRAH:        return world_zulrah_damage_mod(w, i, damage, hit_idx);
        case WBOSS_SLAYER:        return world_slayer_boss_modify_hit(w, agent, i, style, damage);
        case WBOSS_COX:           return world_cox_modify_hit(w, agent, i, style, damage);
        case WBOSS_TOA:           return world_toa_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_TZHAAR:        return world_tzhaar_modify_hit(w, agent, i, style, damage);
        case WBOSS_NEX_MOONS:     return world_nex_moons_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_TOB:           return world_tob_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_GAUNTLET_COLO: return world_gc_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_DT2_NM:        return world_dt2_nm_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_MINIGAMES_BIS: return world_minigames_bis_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_MIDGAME:       return world_midgame_modify_hit(w, agent, i, style, damage, max_hit);
        case WBOSS_NONE:
            if (__builtin_expect(w->combat.slayer_boss_n != 0, 0))
                damage = world_slayer_boss_modify_hit(w, agent, i, style, damage);
            if (__builtin_expect(w->nex_moons != NULL, 0) && world_nex_moons_owns_npc(w, i))
                damage = world_nex_moons_modify_hit(w, agent, i, style, damage, max_hit);
            return damage;
        default:
            return damage;
    }
}

static inline int world_boss_dispatch_land_hit(World* w, uint32_t attacker, const WorldHitOut* hit) {
    uint32_t target = hit->target;
    switch (world_combat_boss_kind(w, target)) {
        case WBOSS_ZULRAH:
            if (hit->recoil && world_zulrah_is_diving(w, target)) return 1;
            return 0;
        case WBOSS_COX:           world_cox_land_hit(w, attacker, target, hit->damage); return 1;
        case WBOSS_TOA:           world_toa_land_hit(w, attacker, target, hit->damage); return 1;
        case WBOSS_TZHAAR:        world_tzhaar_land_hit(w, attacker, target, hit); return 1;
        case WBOSS_NEX_MOONS:     world_nex_moons_land_hit(w, attacker, target, hit->damage); return 1;
        case WBOSS_TOB:           world_tob_land_hit(w, attacker, target, hit->damage, hit->freeze, hit->poison); return 1;
        case WBOSS_GAUNTLET_COLO: world_gc_land_hit(w, attacker, target, hit); return 1;
        case WBOSS_SKILLING:      world_skilling_boss_land_hit(w, attacker, target, hit->damage); return 1;
        case WBOSS_DT2_NM:        world_dt2_nm_land_hit(w, attacker, target, hit); return 1;
        case WBOSS_MINIGAMES_BIS: world_minigames_bis_land_hit(w, attacker, target, hit); return 1;
        case WBOSS_MIDGAME:       world_midgame_land_hit(w, attacker, target, hit); return 1;
        case WBOSS_SLAYER:
        case WBOSS_NONE:
            if (__builtin_expect(w->combat.slayer_boss_n != 0, 0) && w->combat.npc[target].def == WORLD_NONE16 &&
                world_slayer_boss_owns_npc(w, target)) {
                world_slayer_boss_land_hit(w, attacker, hit);
                return 1;
            }
            return 0;
        default:
            return 0;
    }
}

static inline uint8_t world_npc_attack_op(const World* w, uint32_t i) {
    const WorldNpcCombat* c = &w->combat.npc[i];
    if (c->def != WORLD_NONE16) {
        uint8_t aop = OSRS_NPC_DEFS[c->def].attack_op;
        if (aop) return aop;
        if (__builtin_expect(w->combat.zulrah_n != 0, 0) &&
            OSRS_NPC_DEFS[c->def].npc_id >= WORLD_NPC_ZULRAH_GREEN && OSRS_NPC_DEFS[c->def].npc_id <= WORLD_NPC_SNAKELING_MAGIC)
            return 2;
        return 0;
    }
    switch (world_combat_boss_kind(w, i)) {
        case WBOSS_COX:           return world_cox_npc_attack_op(w, i);
        case WBOSS_TOA:           return world_toa_npc_attack_op(w, i);
        case WBOSS_TZHAAR:        return world_tzhaar_npc_attack_op(w, i);
        case WBOSS_NEX_MOONS:     return world_nex_moons_npc_attack_op(w, i);
        case WBOSS_TOB:           return world_tob_npc_attack_op(w, i);
        case WBOSS_GAUNTLET_COLO: return world_gc_npc_attack_op(w, i);
        case WBOSS_SKILLING:      return world_skilling_boss_npc_attack_op(w, i);
        case WBOSS_DT2_NM:        return world_dt2_nm_npc_attack_op(w, i);
        case WBOSS_MINIGAMES_BIS: return world_minigames_bis_npc_attack_op(w, i);
        case WBOSS_MIDGAME:       return world_midgame_npc_attack_op(w, i);
        default:                  return world_slayer_boss_attack_op(w, i);
    }
}

static inline int world_can_melee_zulrah(const WorldAgent* a) {
    return world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND) == WGF_NOXIOUS_HALBERD;
}

static inline int world_boss_immune(uint16_t def, int style) {
    if (def == WORLD_NONE16) return 0;
    uint16_t id = OSRS_NPC_DEFS[def].npc_id;
    return id == WORLD_NPC_KQ_P1 ? style != ATTACK_STYLE_MELEE : (id == WORLD_NPC_KQ_P2 || world_npc_is_zulrah(id)) ? style == ATTACK_STYLE_MELEE : 0;
}

static inline int world_boss_immune_agent(const WorldAgent* a, uint16_t def, int style) {
    if (def == WORLD_NONE16) return 0;
    uint16_t id = OSRS_NPC_DEFS[def].npc_id;
    if (style == ATTACK_STYLE_MELEE && world_npc_is_zulrah(id) && world_can_melee_zulrah(a)) return 0;
    return world_boss_immune(def, style);
}

static inline int world_antifire_shield(const WorldAgent* a) {
    uint16_t s = a->worn.obj[OSRS_WEARPOS_LEFT_HAND];
    return s == 1540 || s == 11283 || s == 11284 || s == 21633 || s == 21634 || s == 22002 || s == 22003;
}

static inline int world_obj_is_silver_weapon(uint16_t obj) {
    return world_gear_is_silver_weapon(obj);
}

static inline int world_obj_is_silver_bolts(uint16_t obj) {
    return obj == WORLD_OBJ_SILVER_BOLTS || obj == WORLD_OBJ_SILVER_BOLTS_P || obj == WORLD_OBJ_SILVER_BOLTS_PP ||
           obj == WORLD_OBJ_SILVER_BOLTS_PPP;
}

static inline int world_vampyre2_immune(const WorldAgent* a, uint16_t def, int style) {
    if (def == WORLD_NONE16 || !(OSRS_NPC_DEFS[def].flags & OSRS_NPC_VAMPYRE2)) return 0;
    if (a->worn.obj[OSRS_WEARPOS_RING] == WORLD_OBJ_VAMPYRE_RING) return 0;
    if (style == OSRS_QUEST_HIT_MELEE) return !world_obj_is_silver_weapon(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
    if (style == OSRS_QUEST_HIT_RANGED) return !world_obj_is_silver_bolts(a->worn.obj[OSRS_WEARPOS_QUIVER]);
    return 1;
}

/* ---- data views ---- */

static inline const OsrsNpcDef* world_npc_def(const World* w, uint32_t i) { return &OSRS_NPC_DEFS[w->combat.npc[i].def]; }

static inline uint16_t world_npc_def_id(const World* w, uint32_t i) {
    uint16_t def = w->combat.npc[i].def;
    return def == WORLD_NONE16 ? 0u : OSRS_NPC_DEFS[def].npc_id;
}

static inline const OsrsNpcCombat* world_npc_combat_stats(const World* w, uint32_t i) {
    if (__builtin_expect(world_npc_type(w, i) == 5891, 0)) return world_slayer_boss_npc_combat(w, i);
    uint16_t def = w->combat.npc[i].def;
    if (def != WORLD_NONE16) return &OSRS_NPC_COMBAT[def];
    return world_boss_dispatch_npc_combat(w, i);
}

static inline uint32_t world_area_at(const World* w, uint32_t x, uint32_t y, uint32_t plane) { return osrs_world_area(w->s, x, y, plane); }

static inline uint32_t world_agent_area(const World* w, const WorldAgent* a) { return world_area_at(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane); }

static inline int world_cheb(int ax, int ay, int bx, int by) {
    int dx = abs(ax - bx), dy = abs(ay - by);
    return dx > dy ? dx : dy;
}

/** The OSRS_RANGED_OBJS row of obj, NULL when it has none. */
static inline const OsrsRangedObj* world_ranged_row(uint16_t obj) {
    int lo = 0, hi = OSRS_RANGED_OBJ_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (OSRS_RANGED_OBJS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    if (lo < OSRS_RANGED_OBJ_COUNT && OSRS_RANGED_OBJS[lo].obj == obj) return &OSRS_RANGED_OBJS[lo];
    return world_gear_extra_ranged_row(obj);
}

/** The row of the worn obj at wearpos when it is of kind, NULL otherwise. */
static inline const OsrsRangedObj* world_ranged_worn(const WorldAgent* a, int wearpos, OsrsRangedKind kind) {
    uint16_t obj = a->worn.obj[wearpos];
    const OsrsRangedObj* r = obj == OSRS_OBJ_NONE ? NULL : world_ranged_row(obj);
    return r && r->kind == kind ? r : NULL;
}

/* The loaded toxic blowpipe fires its darts as a thrown weapon (wiki Toxic blowpipe; wiki Hit delay: the thrown delay; light ranged
   defence). */
static const OsrsRangedObj WORLD_BLOWPIPE_RANGED = {WORLD_BLOWPIPE_OBJ, 0, 0, OSRS_RANGED_THROWN, 0, 0, WORLD_BLOWPIPE_RANGE, 0};

/** The ranged weapon row the world fires, NULL for none: the loaded blowpipe's, a charged venator bow fires as its
    uncharged bow. */
static inline const OsrsRangedObj* world_ranged_weapon_obj(uint16_t obj) {
    if (obj == WORLD_BLOWPIPE_OBJ) return &WORLD_BLOWPIPE_RANGED;
    if (obj == OSRS_OBJ_NONE) return NULL;
    const OsrsRangedObj* r = world_ranged_row(obj);
    if (!r) {
        const WorldChargeObj* c = world_charge_obj(obj);
        if (c && c->form == WORLD_CHARGE_FORM_CHARGED) r = world_ranged_row(world_charge_row(c)->uncharged);
    }
    return r && r->kind <= OSRS_RANGED_CHINCHOMPA ? r : NULL;
}

static inline const OsrsRangedObj* world_ranged_weapon(const WorldAgent* a) {
    return world_ranged_weapon_obj(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
}

/** A weapon of ammo category 0 fires itself, not quiver ammunition: a thrown weapon or chinchompa, or a crystal bow (wiki Crystal bow, Bow
    of Faerdhinen: it generates its own arrows). */
static inline int world_ranged_self_fired(const OsrsRangedObj* weapon) { return !weapon->needs; }

/* ---- shared ITEM rows (the shared special, bolt and item effect owners key on ITEM_DATABASE rows, the world on cache objs) ---- */

typedef struct {
    uint16_t obj, item;
} WorldItem;

/* Objs the world fires through the shared owners, sorted by obj, with their shared row: the row's own cache id and the variants that
   share it (wiki: poisoned dragon daggers, godsword and claw/warhammer/elder maul ornaments, granite clamp with and without the ornate
   handle, painted and Last Man Standing dark bows, the light and ornament heavy ballistae's Power Shot, the Last Man Standing Zaryte
   crossbow, ruby and opal bolts (e) with the effects of their dragon bolts, poisoned dragon arrows). Rows: specials, enchanted bolts,
   the twisted bow and dragon arrows (the dark bow's Descent of Dragons), the charged toxic blowpipe (Toxic Siphon) and the charged
   powered staves with a shared row (their built-in spell and effects; the (e) trident of the swamp shares the trident's). */
static const WorldItem WORLD_ITEMS[] = {
    {1215, ITEM_DRAGON_DAGGER}, {1231, ITEM_DRAGON_DAGGER}, {4153, ITEM_GRANITE_MAUL}, {5680, ITEM_DRAGON_DAGGER},
    {5698, ITEM_DRAGON_DAGGER}, {9236, ITEM_OPAL_DRAGON_BOLTS}, {9242, ITEM_RUBY_DRAGON_BOLTS_E}, {9243, ITEM_DIAMOND_BOLTS_E},
    {11212, ITEM_DRAGON_ARROWS}, {11227, ITEM_DRAGON_ARROWS}, {11228, ITEM_DRAGON_ARROWS}, {11229, ITEM_DRAGON_ARROWS},
    {11235, ITEM_DARK_BOW}, {11785, ITEM_ARMADYL_CROSSBOW}, {11802, ITEM_AGS}, {11804, ITEM_BGS}, {11806, ITEM_SGS}, {11808, ITEM_ZGS},
    {11838, ITEM_SARADOMIN_SWORD}, {12765, ITEM_DARK_BOW}, {12766, ITEM_DARK_BOW}, {12767, ITEM_DARK_BOW}, {12768, ITEM_DARK_BOW},
    {12788, ITEM_MAGIC_SHORTBOW_I}, {12848, ITEM_GRANITE_MAUL}, {12899, ITEM_TRIDENT_OF_SWAMP}, {12926, ITEM_TOXIC_BLOWPIPE},
    {13576, ITEM_DRAGON_WARHAMMER}, {13652, ITEM_DRAGON_CLAWS},
    {19478, ITEM_HEAVY_BALLISTA}, {19481, ITEM_HEAVY_BALLISTA}, {20368, ITEM_AGS}, {20370, ITEM_BGS}, {20372, ITEM_SGS}, {20374, ITEM_ZGS},
    {20408, ITEM_DARK_BOW}, {20997, ITEM_TWISTED_BOW}, {21003, ITEM_ELDER_MAUL}, {21932, ITEM_OPAL_DRAGON_BOLTS},
    {21944, ITEM_RUBY_DRAGON_BOLTS_E}, {21946, ITEM_DIAMOND_DRAGON_BOLTS_E}, {22292, ITEM_TRIDENT_OF_SWAMP}, {22323, ITEM_SANGUINESTI_STAFF},
    {22481, ITEM_SANGUINESTI_STAFF}, {22613, ITEM_VESTAS}, {22622, ITEM_STATIUS_WARHAMMER},
    {23630, ITEM_HEAVY_BALLISTA}, {24225, ITEM_GRANITE_MAUL_ORNATE}, {24227, ITEM_GRANITE_MAUL_ORNATE}, {24617, ITEM_VESTAS_BLIGHTED},
    {25731, ITEM_SANGUINESTI_STAFF},
    {26233, ITEM_ANCIENT_GS}, {26374, ITEM_ZARYTE_CROSSBOW}, {26708, ITEM_DRAGON_CLAWS}, {26710, ITEM_DRAGON_WARHAMMER},
    {26712, ITEM_HEAVY_BALLISTA}, {27100, ITEM_ELDER_MAUL}, {27186, ITEM_ZARYTE_CROSSBOW}, {27188, ITEM_HEAVY_BALLISTA}, {27275, ITEM_TUMEKENS_SHADOW},
    {27690, ITEM_VOIDWAKER}, {27857, ITEM_DRAGON_MACE_BH}, {27861, ITEM_ABYSSAL_DAGGER_BH}, {27867, ITEM_ABYSSAL_DAGGER_BH_P_PLUS_PLUS},
};

#define WORLD_ITEM_COUNT ((int)(sizeof(WORLD_ITEMS) / sizeof(WORLD_ITEMS[0])))

/** The shared ITEM row obj fires through, ITEM_NONE when the world bridges none. */
static inline int world_item(uint16_t obj) {
    int lo = 0, hi = WORLD_ITEM_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (WORLD_ITEMS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < WORLD_ITEM_COUNT && WORLD_ITEMS[lo].obj == obj ? WORLD_ITEMS[lo].item : ITEM_NONE;
}

typedef struct {
    int b[OSRS_OBJ_BONUS_COUNT];
    int speed;
} WorldWorn;

/** Summed worn bonuses; speed from the weapon, unarmed 4. A weapon that fires itself: the quiver adds no ranged attack or strength (wiki
    Ranged, Stats; osrs-dps-calc ammoApplicability: the crystal bows' quiver is ALLOWED, not INCLUDED). The loaded blowpipe adds its darts' ranged strength (wiki Toxic blowpipe). */
static inline WorldWorn world_worn(const WorldAgent* a) {
    WorldWorn r = {{0}, WORLD_UNARMED_SPEED};
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) {
        if (a->worn.obj[s] == OSRS_OBJ_NONE) continue;
        const OsrsObjEquip* e = osrs_obj_equip(a->worn.obj[s]);
        for (int k = 0; k < OSRS_OBJ_BONUS_COUNT; k++) r.b[k] += e->bonus[k];
        if (s == OSRS_WEARPOS_RIGHT_HAND) r.speed = e->attack_speed;
    }
    uint32_t bp = a->worn.vars[OSRS_WEARPOS_RIGHT_HAND];
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WORLD_BLOWPIPE_OBJ && world_bp_type(bp))
        r.b[OSRS_OBJ_BONUS_RANGED_STRENGTH] += osrs_obj_equip(world_bp_dart(bp))->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH];
    if (a->worn.obj[OSRS_WEARPOS_QUIVER] == OSRS_OBJ_NONE) return r;
    const OsrsRangedObj* weapon = world_ranged_weapon(a);
    if (!weapon || !world_ranged_self_fired(weapon)) return r;
    const OsrsObjEquip* q = osrs_obj_equip(a->worn.obj[OSRS_WEARPOS_QUIVER]);
    r.b[OSRS_OBJ_BONUS_ATTACK_RANGED] -= q->bonus[OSRS_OBJ_BONUS_ATTACK_RANGED];
    r.b[OSRS_OBJ_BONUS_RANGED_STRENGTH] -= q->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH];
    return r;
}

/* ---- combat options (rsmod api/combat-weapon StyleEnums weapon_attack_styles and TypeEnums weapon_attack_types, CombatTabScript) ---- */

#define WORLD_STANCES 4
#define WORLD_WEAPON_CATEGORIES 29
enum { WORLD_STANCE_NONE = 0xFF };
enum { WORLD_TYPE_RANGED = 3, WORLD_TYPE_MAGIC = 4, WORLD_TYPE_NONE = 0xFF };

/* SIDE panel buttons (WORLD_IF_BUTTON ids, WorldInput.button): special bar, auto retaliate, combat stances 0..3, the prayers in
   OsrsPrayer order, then the autocast and defensive autocast buttons. Button 0 is never sent (run is engine-owned). */
enum {
    WORLD_BUTTON_SPECIAL = 1,
    WORLD_BUTTON_RETALIATE,
    WORLD_BUTTON_STANCE,
    WORLD_BUTTON_PRAYER = WORLD_BUTTON_STANCE + WORLD_STANCES,
    WORLD_BUTTON_AUTOCAST = WORLD_BUTTON_PRAYER + OSRS_PRAYER_COUNT,
    WORLD_BUTTON_AUTOCAST_DEFENSIVE,
    WORLD_BUTTONS,
};

/* Per rsmod WeaponCategory id: the FightStyle and attack type of combat stances 0..3 (com_mode), NONE where the tab has no button.
   UNSOURCED: ids the generator never emits (test_world_combat holds OSRS_WEAPON_CATEGORY to sourced rows). */
typedef struct {
    uint8_t stance[WORLD_STANCES], type[WORLD_STANCES];
} WorldWeaponStyles;

#define WS_ACC FIGHT_STYLE_ACCURATE
#define WS_AGG FIGHT_STYLE_AGGRESSIVE
#define WS_CTL FIGHT_STYLE_CONTROLLED
#define WS_DEF FIGHT_STYLE_DEFENSIVE
#define WS_RAP FIGHT_STYLE_RAPID
#define WS_LNG FIGHT_STYLE_LONGRANGE
#define WS__ WORLD_STANCE_NONE
#define WT_ST MELEE_STYLE_STAB
#define WT_SL MELEE_STYLE_SLASH
#define WT_CR MELEE_STYLE_CRUSH
#define WT_RA WORLD_TYPE_RANGED
#define WT_MA WORLD_TYPE_MAGIC
#define WT__ WORLD_TYPE_NONE
#define WS_THREE(t0, t1, t3) {{WS_ACC, WS_AGG, WS__, WS_DEF}, {t0, t1, WT__, t3}}
#define WS_FOUR(t0, t1, t2, t3) {{WS_ACC, WS_AGG, WS_AGG, WS_DEF}, {t0, t1, t2, t3}}
#define WS_MISSILE {{WS_ACC, WS_RAP, WS__, WS_LNG}, {WT_RA, WT_RA, WT__, WT_RA}}
#define WS_UNSOURCED {{WS__, WS__, WS__, WS__}, {WT__, WT__, WT__, WT__}}

static const WorldWeaponStyles WORLD_WEAPON_STYLES[WORLD_WEAPON_CATEGORIES] = {
    WS_THREE(WT_CR, WT_CR, WT_CR),
    WS_FOUR(WT_SL, WT_SL, WT_CR, WT_SL),
    WS_THREE(WT_CR, WT_CR, WT_CR),
    WS_MISSILE,
    {{WS_ACC, WS_AGG, WS_CTL, WS_DEF}, {WT_SL, WT_SL, WT_ST, WT_SL}},
    WS_MISSILE,
    {{WS_AGG, WS_RAP, WS_DEF, WS__}, {WT_SL, WT_RA, WT_MA, WT__}},
    WS_MISSILE,
    {{WS__, WS_AGG, WS__, WS__}, {WT__, WT_CR, WT__, WT__}},
    {{WS_ACC, WS_AGG, WS_CTL, WS_DEF}, {WT_SL, WT_SL, WT_ST, WT_SL}},
    WS_FOUR(WT_SL, WT_SL, WT_CR, WT_SL),
    WS_FOUR(WT_ST, WT_ST, WT_CR, WT_ST),
    {{WS_CTL, WS_AGG, WS__, WS_DEF}, {WT_ST, WT_SL, WT__, WT_ST}},
    WS_THREE(WT_CR, WT_CR, WT_CR),
    WS_FOUR(WT_SL, WT_SL, WT_CR, WT_SL),
    {{WS_CTL, WS_CTL, WS_CTL, WS_DEF}, {WT_ST, WT_SL, WT_CR, WT_ST}},
    {{WS_ACC, WS_AGG, WS_CTL, WS_DEF}, {WT_CR, WT_CR, WT_ST, WT_CR}},
    WS_FOUR(WT_ST, WT_ST, WT_SL, WT_ST),
    WS_THREE(WT_CR, WT_CR, WT_CR),
    WS_MISSILE,
    {{WS_ACC, WS_CTL, WS__, WS_DEF}, {WT_SL, WT_SL, WT__, WT_SL}},
    WS_THREE(WT_ST, WT_SL, WT_CR),
    WS_FOUR(WT_SL, WT_SL, WT_CR, WT_SL),
    WS_FOUR(WT_SL, WT_SL, WT_CR, WT_SL),
    {{WS_ACC, WS_ACC, WS__, WS_LNG}, {WT_MA, WT_MA, WT__, WT_MA}},
    WS_UNSOURCED,
    WS_UNSOURCED,
    {{WS_AGG, WS_AGG, WS__, WS_AGG}, {WT_CR, WT_CR, WT__, WT_CR}},
    {{WS_ACC, WS__, WS__, WS_AGG}, {WT_CR, WT__, WT__, WT__}},
};

static inline uint32_t world_weapon_category(const WorldAgent* a) {
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    return wpn == OSRS_OBJ_NONE ? 0 : wpn == 31113 ? 24u : OSRS_WEAPON_CATEGORY[wpn];
}

/** The combat stance (rsmod com_mode): the one saved for the wielded weapon's category, the first when that one has no button
    (rsmod loadSavedWeaponStance + validateStanceStyle). */
static inline int world_stance_slot(const WorldAgent* a) {
    uint32_t cat = world_weapon_category(a);
    int slot = (int)(a->c.stances >> (2 * cat) & 3);
    return WORLD_WEAPON_STYLES[cat].stance[slot] == WORLD_STANCE_NONE ? 0 : slot;
}

typedef struct {
    FightStyle stance;
    int type;
} WorldStyle;

/* rsmod WeaponCategory ids whose combat tab has the autocast buttons (OpenRune AutocastWeapons.getVarBits). */
enum { WORLD_CATEGORY_HALBERD = 12, WORLD_CATEGORY_SPEAR = 15, WORLD_CATEGORY_STAFF = 18, WORLD_CATEGORY_BLADED_STAFF = 21 };

static inline int world_obj_is_corpbane(uint16_t wpn) {
    if (wpn == OSRS_OBJ_NONE) return 0;
    uint8_t cat = OSRS_WEAPON_CATEGORY[wpn];
    if (cat == WORLD_CATEGORY_HALBERD) return 1;
    if (cat == WORLD_CATEGORY_SPEAR && osrs_obj_equip(wpn)->wearpos[1] == OSRS_WEARPOS_LEFT_HAND) return 1;
    return wpn == WORLD_OBJ_BONE_SPEAR || wpn == WORLD_OBJ_OSMUMTENS_FANG || wpn == WORLD_OBJ_OSMUMTENS_FANG_OR;
}

static inline int world_corp_full_melee(const WorldAgent* a, int melee_type) {
    return melee_type == MELEE_STYLE_STAB && world_obj_is_corpbane(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
}

/** The agent's spellbook, the cache varbit spellbook. */
static inline SkillBook world_book(const WorldAgent* a) { return (SkillBook)osrs_quest_var_get(a->quest, OSRS_QUEST_VAR_SPELLBOOK); }

/** The wielded weapon autocasts from spellbook book (OpenRune AutocastWeapons.canAutocastSpellbook): a staff or bladed staff, an Ancient
    autocast weapon (osrs_obj_ancient_autocast) for the Ancient Magicks, never another book. */
static inline int world_autocast_book(const WorldAgent* a, SkillBook book) {
    uint32_t cat = world_weapon_category(a);
    return (cat == WORLD_CATEGORY_STAFF || cat == WORLD_CATEGORY_BLADED_STAFF) &&
           (book == SKILL_BOOK_STANDARD || (book == SKILL_BOOK_ANCIENT && osrs_obj_ancient_autocast(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND])));
}

/** Spell row may be autocast now (wiki Autocast): an elemental standard spell or an Ancient Magicks combat spell of the agent's spellbook,
    which the wielded weapon autocasts. Level and runes are checked at the cast, not at the pick (wiki Autocast, 9 April 2025). */
static inline int world_autocastable(const WorldAgent* a, uint16_t row) {
    const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[row].aux];
    return sp->type == SKILL_SPELL_COMBAT && (sp->element != SKILL_NONE8 || sp->ancient != SKILL_NONE8) && sp->book == world_book(a) &&
           world_autocast_book(a, (SkillBook)sp->book);
}

/** The spell row the agent's attacks cast: its autocast setting while world_autocastable, else WORLD_NONE16. */
static inline uint16_t world_autocast(const WorldAgent* a) {
    return a->c.autocast != WORLD_CAST_MANUAL && world_autocastable(a, a->c.autocast_row) ? a->c.autocast_row : WORLD_NONE16;
}

/** The attack style: an autocast (no invisible bonus, wiki Combat Options) while world_autocast, else the stance of the weapon's tab. */
static inline WorldStyle world_style(const WorldAgent* a) {
    if (world_autocast(a) != WORLD_NONE16)
        return (WorldStyle){a->c.autocast == WORLD_CAST_DEFENSIVE ? FIGHT_STYLE_DEFENSIVE_AUTOCAST : FIGHT_STYLE_AUTOCAST, WORLD_TYPE_MAGIC};
    const WorldWeaponStyles* s = &WORLD_WEAPON_STYLES[world_weapon_category(a)];
    int slot = world_stance_slot(a);
    return (WorldStyle){(FightStyle)s->stance[slot], s->type[slot]};
}

/** The charged family of the wielded powered staff with charges left (its built-in spell), NULL for none. */
static inline const WorldChargeObj* world_powered_staff(const WorldAgent* a) {
    uint16_t obj = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    const WorldChargeObj* c = obj == OSRS_OBJ_NONE ? NULL : world_charge_obj(obj);
    return c && c->form != WORLD_CHARGE_FORM_UNCHARGED && world_charge_row(c)->spell != WORLD_CHARGE_SPELL_NONE ? c : NULL;
}

static inline int world_has_powered_staff(const WorldAgent* a) {
    return world_powered_staff(a) != NULL || world_gear_extra_powered_base(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND], 99, NULL) > 0;
}

/** The bar is on while the weapon it was turned on with is wielded (wiki: switching weapons turns it off). */
static inline int world_spec_on(const WorldAgent* a) {
    return a->c.spec_obj != OSRS_OBJ_NONE && a->c.spec_obj == a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
}

static inline OsrsSpecKind world_spec_kind_armed(const WorldAgent* a) {
    return world_spec_on(a) ? world_gear_spec_kind(a->c.spec_obj) : OSRS_SPEC_NONE;
}

static inline int world_style_autocasts(WorldStyle s) { return s.stance >= FIGHT_STYLE_AUTOCAST; }

/** The stance attacks: a stab, slash or crush stance, a ranged stance of a weapon the world fires, an autocast, a magic stance of a
    powered staff, or an armed magic special attack. */
static inline int world_style_attacks(const WorldAgent* a, WorldStyle s) {
    return s.type <= MELEE_STYLE_CRUSH || (s.type == WORLD_TYPE_RANGED && world_ranged_weapon(a)) || world_style_autocasts(s) ||
           (s.type == WORLD_TYPE_MAGIC && world_has_powered_staff(a)) || osrs_spec_kind_is_magic(world_spec_kind_armed(a));
}

/** The stance attacks a player: a powered staff's built-in spell attacks NPCs only (wiki Trident of the seas); armed magic specials hit players. */
static inline int world_style_attacks_player(const WorldAgent* a, WorldStyle s) {
    if (osrs_spec_kind_is_magic(world_spec_kind_armed(a))) return 1;
    return (s.type != WORLD_TYPE_MAGIC || world_style_autocasts(s)) && world_style_attacks(a, s);
}

/** Attack clock of a normal attack: the weapon's speed, a tick faster on rapid (wiki Ranged, Weapons). */
static inline uint32_t world_attack_speed(const WorldWorn* worn, WorldStyle s) { return (uint32_t)(worn->speed + osrs_stance_speed_mod(s.stance)); }

static inline uint32_t world_consume_speed_cut(WorldAgent* a, uint32_t speed) {
    if (!a->c.q->speed_cut) return speed;
    uint32_t cut = a->c.q->speed_cut;
    a->c.q->speed_cut = 0;
    return speed > cut ? speed - cut : 1u;
}

/** Chebyshev reach of an attack (rsmod PlayerCommons attackRange): 10 for an autocast or magic special, the ranged weapon's or built-in
    spell's attack range, +2 on longrange, at most 10; 2 for halberds, 1 for other melee. */
static inline int world_attack_range(const WorldAgent* a, WorldStyle s) {
    if (world_style_autocasts(s)) return WORLD_MAX_ATTACK_RANGE;
    if (osrs_spec_kind_is_magic(world_spec_kind_armed(a)))
        return a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 31113 ? 8 : WORLD_MAX_ATTACK_RANGE;
    if (s.type != WORLD_TYPE_RANGED && s.type != WORLD_TYPE_MAGIC)
        return world_weapon_category(a) == WORLD_CATEGORY_HALBERD ? 2 : 1;
    int base = 0;
    if (s.type == WORLD_TYPE_RANGED) {
        base = world_ranged_weapon(a)->range;
    } else {
        const WorldChargeObj* pc = world_powered_staff(a);
        if (pc) base = world_charge_row(pc)->range;
        else world_gear_extra_powered_base(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND], 99, &base);
    }
    int r = base + osrs_stance_range_mod(s.stance);
    return r < WORLD_MAX_ATTACK_RANGE ? r : WORLD_MAX_ATTACK_RANGE;
}

static inline int world_attack_ap_range(const World* w, uint32_t agent, WorldStyle style) {
    int range = world_attack_range(&w->agents[agent], style);
    return __builtin_expect(w->gauntlet_colo != NULL, 0) ? world_gc_attack_range(w, agent, range) : range;
}

/** Saves stance slot for the wielded weapon's category (rsmod CombatTabScript.setStance + saveCurrentStanceStyle). */
static inline void world_set_stance(WorldAgent* a, int slot) {
    uint32_t cat = world_weapon_category(a);
    a->c.stances = (a->c.stances & ~(3ull << (2 * cat))) | (uint64_t)slot << (2 * cat);
}

static inline uint32_t world_combat_seed(const World* w, uint32_t entity, uint32_t purpose) {
    return (uint32_t)world_rng(w->seed, w->tick, entity, purpose) | 1u;
}

/** The agent's toxin proc roll this tick, uniform in [0, 24) (world_toxin_hit_npc_ex). */
static inline uint32_t world_toxin_roll(const World* w, uint32_t agent) { return world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_TOXIN), 24); }

/** Player defence roll against an incoming style: current Defence plus the stance bonus (and Magic for magic). */
static inline int world_player_def_roll(const WorldAgent* a, const WorldWorn* worn, int style, int melee_type) {
    int bonus = style == ATTACK_STYLE_RANGED ? worn->b[OSRS_OBJ_BONUS_DEFENCE_RANGED]
              : style == ATTACK_STYLE_MAGIC  ? worn->b[OSRS_OBJ_BONUS_DEFENCE_MAGIC]
                                             : worn->b[OSRS_OBJ_BONUS_DEFENCE_STAB + melee_type];
    int def = osrs_prayer_level(a->p.current[OSRS_SKILL_DEFENCE], OSRS_PRAYER_PCT(a->c.prayers_on, def)) + osrs_stance_def_bonus(world_style(a).stance);
    int magic = osrs_prayer_level(a->p.current[OSRS_SKILL_MAGIC], OSRS_PRAYER_PCT(a->c.prayers_on, mag));
    return osrs_player_def_roll_vs_npc(def, magic, bonus, style);
}

/* ---- tolerance (wiki Tolerance: two 21x21 regions, leaving both re-centres the first and restarts the timer) ---- */

static inline int world_tolerance_holds(uint32_t centre, uint32_t x, uint32_t y, uint32_t plane) {
    return osrs_world_tile_plane(centre) == plane &&
           world_cheb((int)osrs_world_tile_x(centre), (int)osrs_world_tile_y(centre), (int)x, (int)y) <= OSRS_NPC_TOLERANCE_REGION_RADIUS;
}

static inline void world_tolerance_update(World* w, WorldAgent* a) {
    uint32_t x = (uint32_t)a->p.x, y = (uint32_t)a->p.y, tile = osrs_world_pack_tile(x, y, a->plane);
    if (!a->c.tol_r1) {
        a->c.tol_r1 = a->c.tol_r2 = tile;
        a->c.tol_start = w->tick;
        return;
    }
    if (world_tolerance_holds(a->c.tol_r1, x, y, a->plane) || world_tolerance_holds(a->c.tol_r2, x, y, a->plane)) return;
    a->c.tol_r2 = a->c.tol_r1;
    a->c.tol_r1 = tile;
    a->c.tol_start = w->tick;
}

static inline int world_tolerant(const World* w, const WorldAgent* a, const OsrsNpcDef* d) {
    return d->tolerance_ticks != OSRS_NPC_TOLERANCE_NEVER && w->tick - a->c.tol_start >= d->tolerance_ticks;
}

/* ---- NPC hitpoints and hero points ---- */

static inline void world_hero_release(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (!(c->flags & WORLD_NPC_HERO)) return;
    w->combat.heroes[c->hero].next = w->combat.hero_free;
    w->combat.hero_free = c->hero;
    c->hero = WORLD_NONE16;
    c->flags &= (uint8_t)~WORLD_NPC_HERO;
}

/** The regeneration clock runs while hitpoints, Defence, Attack or Magic are below the def's. */
static inline int world_npc_regen_idle(const WorldNpcCombat* c) {
    return c->def == WORLD_NONE16 || (c->hp >= OSRS_NPC_DEFS[c->def].hp && !c->def_drain && !c->att_drain && !c->magic_def_drain);
}

/** Hitpoints and drained Defence, Attack and Magic with lazy regeneration of 1 each per 100 ticks (LostCity NpcType regenrate: every stat steps toward
    its base on the same clock); hero points reset at full health. */
static inline uint16_t world_npc_hp(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (c->def == WORLD_NONE16) return c->hp;
    uint16_t max = OSRS_NPC_DEFS[c->def].hp;
    if (world_npc_regen_idle(c)) return c->hp;
    uint32_t n = (w->tick - c->hp_tick) / WORLD_NPC_REGEN_TICKS;
    if (!n) return c->hp;
    c->hp_tick += n * WORLD_NPC_REGEN_TICKS;
    c->hp = (uint16_t)(c->hp + n >= max ? max : c->hp + n);
    if (c->hp >= max) world_npc_damaged_clear(w, i);
    c->def_drain = (uint16_t)(c->def_drain > n ? c->def_drain - n : 0);
    c->att_drain = (uint16_t)(c->att_drain > n ? c->att_drain - n : 0);
    c->magic_def_drain = (uint16_t)(c->magic_def_drain > n ? c->magic_def_drain - n : 0);
    if (c->hp == max && OSRS_NPC_DEFS[c->def].npc_id != WORLD_NPC_KQ_P2) world_hero_release(w, i);
    return c->hp;
}

static inline int world_npc_att_level(const WorldNpcCombat* c) { return OSRS_NPC_COMBAT[c->def].att_level - c->att_drain; }

/** Use the resolved stats: custom bosses have no static combat row. */
static inline int world_npc_def_level(const WorldNpcCombat* c, const OsrsNpcCombat* nc) {
    return nc->def_level > c->def_drain ? nc->def_level - c->def_drain : 0;
}

static inline int world_npc_magic_level(const WorldNpcCombat* c, const OsrsNpcCombat* nc) {
    return nc->magic_level > c->magic_def_drain ? nc->magic_level - c->magic_def_drain : 0;
}

/** Frees the slots of NPCs that are dormant at full health (their regeneration ran while nobody watched). */
static inline void world_hero_sweep(World* w) {
    for (uint32_t s = 0; s < w->combat.hero_used; s++) {
        uint32_t i = w->combat.heroes[s].npc;
        WorldNpcCombat* c = &w->combat.npc[i];
        if (c->hero == s && (c->flags & WORLD_NPC_HERO) && !world_npc_active(w, i)) world_npc_hp(w, i);
    }
}

/** LostCity HeroPoints(16): the first 16 attackers accumulate damage, later ones are not counted. */
static inline void world_hero_add(World* w, uint32_t i, uint32_t agent, int points) {
    if (points <= 0) return;
    WorldNpcCombat* c = &w->combat.npc[i];
    if (!(c->flags & WORLD_NPC_HERO)) {
        uint16_t s;
        if (w->combat.hero_free != WORLD_NONE16) {
            s = w->combat.hero_free;
            w->combat.hero_free = w->combat.heroes[s].next;
        } else if (w->combat.hero_used < w->combat.hero_cap) {
            s = w->combat.hero_used++;
        } else if (w->combat.hero_cap < w->hero_max) {
            uint32_t ncap = (uint32_t)w->combat.hero_cap * 2;
            if (ncap > w->hero_max) ncap = w->hero_max;
            WorldHero* p = (WorldHero*)realloc(w->combat.heroes, (size_t)ncap * sizeof(WorldHero));
            if (!p) world_abort("hero pool grow failed");
            memset(p + w->combat.hero_cap, 0, (size_t)(ncap - w->combat.hero_cap) * sizeof(WorldHero));
            w->combat.heroes = p;
            w->combat.hero_cap = (uint16_t)ncap;
            s = w->combat.hero_used++;
        } else {
            world_hero_sweep(w);
            if (w->combat.hero_free == WORLD_NONE16) world_abort("hero pool full");
            s = w->combat.hero_free;
            w->combat.hero_free = w->combat.heroes[s].next;
        }
        WorldHero* h = &w->combat.heroes[s];
        for (int k = 0; k < WORLD_HERO_COUNT; k++) h->agent[k] = WORLD_NO_AGENT;
        memset(h->dmg, 0, sizeof(h->dmg));
        h->npc = i;
        c->hero = s;
        c->flags |= WORLD_NPC_HERO;
        world_npc_combat_activate(w, i);
    }
    WorldHero* h = &w->combat.heroes[c->hero];
    uint32_t pts = (uint32_t)points;
    for (int k = 0; k < WORLD_HERO_COUNT; k++) {
        if (h->agent[k] == agent) {
            h->dmg[k] = pts > UINT32_MAX - h->dmg[k] ? UINT32_MAX : h->dmg[k] + pts;
            return;
        }
        if (h->agent[k] == WORLD_NO_AGENT) {
            h->agent[k] = agent;
            h->dmg[k] = pts;
            return;
        }
    }
}

/* XP uses the roll. Loot uses only HP actually removed by the direct attack,
   never a queued hit on an already defeated target or the overkill portion. */
static inline void world_hero_land(World* w, uint32_t agent, const WorldHitOut* hit, uint16_t hp_before, uint16_t hp_after) {
    if (!hit->recoil && !hit->finish && !(hit->flags & WORLD_HIT_F_BLOOD_FOLLOWUP))
        world_hero_add(w, hit->target, agent, hp_before - hp_after);
}

static inline uint32_t world_hero(const World* w, uint32_t i) {
    const WorldNpcCombat* c = &w->combat.npc[i];
    if (!(c->flags & WORLD_NPC_HERO)) return WORLD_NO_AGENT;
    const WorldHero* h = &w->combat.heroes[c->hero];
    uint32_t best = WORLD_NO_AGENT, most = 0;
    for (int k = 0; k < WORLD_HERO_COUNT && h->agent[k] != WORLD_NO_AGENT; k++)
        if (h->dmg[k] > most) best = h->agent[k], most = h->dmg[k];
    return best;
}

static inline void world_hero_scrub_agent(World* w, uint32_t agent) {
    for (uint32_t s = 0; s < w->combat.hero_used; s++) {
        WorldHero* h = &w->combat.heroes[s];
        uint32_t i = h->npc;
        WorldNpcCombat* c = &w->combat.npc[i];
        if (c->hero != s || !(c->flags & WORLD_NPC_HERO)) continue;
        int n = 0;
        while (n < WORLD_HERO_COUNT && h->agent[n] != WORLD_NO_AGENT) n++;
        for (int k = 0; k < n; k++) {
            if (h->agent[k] != agent) continue;
            for (int j = k; j + 1 < n; j++) h->agent[j] = h->agent[j + 1], h->dmg[j] = h->dmg[j + 1];
            h->agent[n - 1] = WORLD_NO_AGENT, h->dmg[n - 1] = 0;
            if (n == 1) world_hero_release(w, i);
            break;
        }
    }
}

/* ---- experience (rsmod PlayerAttackManager.giveCombatXp: rolled damage capped by the target's hitpoints at the roll) ---- */

/** Melee xp in tenths with multiplier mult_milli (1000 = 1.0): 4 per damage to the stance's skill, 1.33 to each of
    attack/strength/defence when controlled, 1.33 to hitpoints. */
static inline void world_melee_xp(World* w, uint32_t agent, FightStyle stance, int damage, uint32_t mult_milli) {
    if (damage <= 0) return;
    uint32_t four = (uint32_t)damage * 40u * mult_milli / 1000u, third = (uint32_t)damage * 133u * mult_milli / 10000u;
    switch (stance) {
        case FIGHT_STYLE_AGGRESSIVE: w_stat_advance(w, agent, OSRS_SKILL_STRENGTH, four); break;
        case FIGHT_STYLE_DEFENSIVE: w_stat_advance(w, agent, OSRS_SKILL_DEFENCE, four); break;
        case FIGHT_STYLE_CONTROLLED:
            w_stat_advance(w, agent, OSRS_SKILL_ATTACK, third);
            w_stat_advance(w, agent, OSRS_SKILL_STRENGTH, third);
            w_stat_advance(w, agent, OSRS_SKILL_DEFENCE, third);
            break;
        default: w_stat_advance(w, agent, OSRS_SKILL_ATTACK, four); break;
    }
    w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, third);
}

/** Ranged xp in tenths (wiki Ranged, Weapons): 4 per damage to Ranged, longrange 2 to Ranged and 2 to Defence, 1.33 to hitpoints. */
static inline void world_ranged_xp(World* w, uint32_t agent, FightStyle stance, int damage, uint32_t mult_milli) {
    if (damage <= 0) return;
    uint32_t four = (uint32_t)damage * 40u * mult_milli / 1000u, two = (uint32_t)damage * 20u * mult_milli / 1000u;
    if (stance == FIGHT_STYLE_LONGRANGE) {
        w_stat_advance(w, agent, OSRS_SKILL_RANGED, two);
        w_stat_advance(w, agent, OSRS_SKILL_DEFENCE, two);
    } else {
        w_stat_advance(w, agent, OSRS_SKILL_RANGED, four);
    }
    w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, (uint32_t)damage * 133u * mult_milli / 10000u);
}

/** PvP multiplier, rsmod Player.resolveCombatXpMultiplier: min(1.125, 1 + 0.025 * floor(cb / 20)). */
static inline uint32_t world_pvp_xp_milli(const WorldPlayer* target) {
    uint32_t m = 1000u + 25u * (uint32_t)(world_combat_level(target) / 20);
    return m < 1125u ? m : 1125u;
}

/* ---- player melee roll (shared formulas; damage drawn before accuracy, the canonical encounter order) ---- */

/* An attack roll and max hit; type: the melee type (stab, slash, crush), or for ranged the NPC ranged defence bonus it rolls into. */
typedef struct {
    int att_roll, max_hit, type;
} WorldRoll;

/** Effective levels: the prayer-boosted level (floor(level * (100 + pct) / 100)) plus the stance bonus plus 8. */
static inline WorldRoll world_player_melee(const WorldAgent* a, const WorldWorn* worn, WorldStyle style) {
    int att = osrs_prayer_level(a->p.current[OSRS_SKILL_ATTACK], OSRS_PRAYER_PCT(a->c.prayers_on, att));
    int str = osrs_prayer_level(a->p.current[OSRS_SKILL_STRENGTH], OSRS_PRAYER_PCT(a->c.prayers_on, str));
    int eff_att = osrs_player_eff_level(att, 1.0f, osrs_stance_att_bonus(style.stance, ATTACK_STYLE_MELEE));
    int eff_str = osrs_player_eff_level(str, 1.0f, osrs_stance_str_bonus(style.stance));
    return (WorldRoll){
        osrs_player_att_roll(eff_att, worn->b[OSRS_OBJ_BONUS_ATTACK_STAB + style.type]),
        osrs_player_melee_max_hit(eff_str, worn->b[OSRS_OBJ_BONUS_MELEE_STRENGTH]),
        style.type,
    };
}

typedef enum { WORLD_RANGED_DEF_LIGHT, WORLD_RANGED_DEF_STANDARD, WORLD_RANGED_DEF_HEAVY } WorldRangedDef;

/** The NPC's ranged defence bonus against ammunition class type. */
static inline int world_npc_ranged_bonus(const OsrsNpcCombat* nc, int type) {
    return type == WORLD_RANGED_DEF_LIGHT ? nc->def_light : type == WORLD_RANGED_DEF_STANDARD ? nc->def_standard : nc->def_heavy;
}

/** Type selects the melee defence or ranged ammunition class. Magic rolls against the target's drained Magic level. */
static inline int world_npc_def_roll(const World* w, uint32_t i, const OsrsNpcCombat* nc, AttackStyle style, int type) {
    const WorldNpcCombat* c = &w->combat.npc[i];
    int def_roll = encounter_npc_target_def_roll(world_npc_def_level(c, nc), world_npc_magic_level(c, nc),
                                                  nc->def_stab, nc->def_slash, nc->def_crush, nc->def_magic,
                                                  world_npc_ranged_bonus(nc, type), style, type);
    if (__builtin_expect(world_boss_owned_kind(w, i) == WBOSS_TOA, 0))
        def_roll = (int)((int64_t)def_roll * world_toa_def_roll_scale(w, i) / 250);
    return def_roll;
}

/** Twisted bow accuracy and damage using exact osrs-dps-calc integer truncations and configurable cap (350 in CoX, 250 elsewhere). */
static inline WorldRoll world_ranged_effects_cap(int item, WorldRoll roll, int magic, int magic_attack, int cap) {
    if (item != ITEM_TWISTED_BOW) return roll;
    int m = magic > magic_attack ? magic : magic_attack;
    roll.att_roll = (int)((int64_t)roll.att_roll * osrs_tbow_acc_pct_cap(m, cap) / 100);
    roll.max_hit = (int)((int64_t)roll.max_hit * osrs_tbow_dmg_pct_cap(m, cap) / 100);
    return roll;
}

#define WORLD_HIT_F_SMITE (1u << 10)

/** Deactivates all prayers when prayer points hit 0, resetting Rapid Heal/Restore/Preserve timers. */
static inline void world_prayers_zero_out(WorldAgent* a) {
    uint32_t prev = a->c.prayers;
    if (prev & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_HEAL)) a->c.clocks.heal = 0;
    if (prev & OSRS_PRAYER_BIT(OSRS_PRAYER_PRESERVE)) a->c.clocks.boost = 0, a->c.q->preserve_ready_tick = 0;
    if (prev & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_RESTORE)) a->c.q->rapid_restore_clock = 0;
    a->c.prayers = a->c.prayers_new = a->c.prayers_on = 0;
    a->p.prayer = PRAYER_NONE;
}

/** Wiki Smite: the target loses a quarter of the damage dealt in prayer points; hitting 0 deactivates all prayers at once. */
static inline void world_smite(WorldAgent* b, int damage) {
    int left = b->p.current[OSRS_SKILL_PRAYER] - damage / 4;
    b->p.current[OSRS_SKILL_PRAYER] = (int16_t)(left > 0 ? left : 0);
    if (b->p.current[OSRS_SKILL_PRAYER] == 0) world_prayers_zero_out(b);
}

/** Ticks from hitpoints 0 to the despawn of NPC id npc: its death seq's duration, the death_anim param default's without data. */
static inline uint32_t osrs_npc_death_ticks(uint32_t npc) {
    const OsrsNpcCombatAnims* a = osrs_npc_combat_anims(npc);
    return a ? a->death_ticks : OSRS_NPC_DEFAULT_DEATH_TICKS;
}

static inline uint8_t world_style_cue(int style) {
    if (style == ATTACK_STYLE_MELEE) return WORLD_CUE_MELEE;
    if (style == ATTACK_STYLE_RANGED) return WORLD_CUE_RANGED;
    if (style == ATTACK_STYLE_MAGIC) return WORLD_CUE_MAGIC;
    return WORLD_CUE_SPECIAL;
}

static inline void world_combat_event(World* w, WorldCombatEventKind kind, uint32_t src, uint32_t dst, int damage, WorldSwing swing, uint32_t arg,
                                      int stance) {
    if (w->combat_event_n == w->combat_event_cap) {
        /* Attacks, multi-hits and self damage can all land in one tick. */
        uint64_t ncap = (uint64_t)w->combat_event_cap * 2;
        if (ncap > UINT32_MAX || ncap > SIZE_MAX / sizeof(WorldCombatEvent)) world_abort("combat event list too large");
        WorldCombatEvent* p = (WorldCombatEvent*)realloc(w->combat_events, (size_t)ncap * sizeof(WorldCombatEvent));
        if (!p) world_abort("combat event list grow failed");
        w->combat_events = p;
        w->combat_event_cap = (uint32_t)ncap;
    }
    uint8_t cue = WORLD_CUE_NONE;
    if (kind == WORLD_EVENT_ATTACK) {
        if (src & WORLD_ENTITY_NPC) {
            cue = WORLD_CUE_GENERIC;
        } else {
            switch (swing) {
                case WORLD_SWING_WEAPON: cue = WORLD_CUE_MELEE; break;
                case WORLD_SWING_RANGED: cue = WORLD_CUE_RANGED; break;
                case WORLD_SWING_SPELL:
                case WORLD_SWING_SPLASH: cue = WORLD_CUE_MAGIC; break;
                case WORLD_SWING_SPEC:   cue = WORLD_CUE_SPECIAL; break;
                default:                 cue = WORLD_CUE_GENERIC; break;
            }
        }
    }
    WorldCombatEvent ev;
    ev.src = src;
    ev.dst = dst;
    ev.damage = (int16_t)damage;
    ev.arg = (uint16_t)arg;
    ev.kind = (uint8_t)kind;
    ev.swing = (uint8_t)swing;
    ev.stance = (uint8_t)((uint32_t)stance & 0x0Fu);
    ev.cue = (uint8_t)(cue & 0x0Fu);
    ev.delay = 0;
    ev.is_max = 0;
    w->combat_events[w->combat_event_n++] = ev;
}

static inline void world_combat_event_hit(World* w, uint32_t src, uint32_t dst, int damage, WorldSwing swing, int is_max) {
    world_combat_event(w, WORLD_EVENT_HIT, src, dst, damage, swing, 0, 0);
    if (is_max && damage > 0) w->combat_events[w->combat_event_n - 1].is_max = 1;
}

/** The attack event of a spell, ranged shot or NPC attack whose hit lands on tick land. */
static inline void world_combat_event_landing(World* w, uint32_t src, uint32_t dst, WorldSwing swing, uint32_t arg, int stance, uint32_t land) {
    world_combat_event(w, WORLD_EVENT_ATTACK, src, dst, 0, swing, arg, stance);
    w->combat_events[w->combat_event_n - 1].delay = (uint8_t)((land - w->tick) & 0x7Fu);
}

static inline void world_combat_event_landing_cue(World* w, uint32_t src, uint32_t dst, WorldSwing swing, uint32_t arg, int stance, uint32_t land,
                                                  uint8_t cue) {
    world_combat_event_landing(w, src, dst, swing, arg, stance, land);
    w->combat_events[w->combat_event_n - 1].cue = (uint8_t)(cue & 0x0Fu);
}

static inline void world_out_hit_mark_max(World* w, uint32_t agent, int is_max) {
    if (is_max) w->combat.hit_max_mask[agent] |= 1ull << (w->agents[agent].c.out_n - 1);
}

static inline void world_in_hit_mark_max(World* w, uint32_t agent, int is_max) {
    if (is_max) w->combat.hit_max_mask[agent] |= 1ull << (32 + w->agents[agent].c.in_n - 1);
}

static inline int world_spec_max_hit(OsrsSpecKind kind, int max_hit) {
    switch (kind) {
        case OSRS_SPEC_THE_JUDGEMENT: return max_hit * 11 / 8;
        case OSRS_SPEC_WARSTRIKE: return max_hit * 121 / 100;
        case OSRS_SPEC_HEALING_BLADE:
        case OSRS_SPEC_ICE_CLEAVE:
        case OSRS_SPEC_BLOOD_SACRIFICE:
        case OSRS_SPEC_SWEEP: return max_hit * 11 / 10;
        case OSRS_SPEC_SMASH_DWH:
        case OSRS_SPEC_DISRUPT:
        case OSRS_SPEC_TOXIC_SIPHON: return max_hit * 3 / 2;
        case OSRS_SPEC_DESCENT_OF_DARKNESS: return max_hit * 13 / 10;
        case OSRS_SPEC_CONCENTRATED_SHOT:
        case OSRS_SPEC_SMASH_STATIUS: return max_hit * 5 / 4;
        case OSRS_SPEC_FEINT: return max_hit * 6 / 5;
        case OSRS_SPEC_PUNCTURE: return max_hit * 23 / 20;
        case OSRS_SPEC_ABYSSAL_PUNCTURE_BH: return max_hit * 19 / 20;
        default: return max_hit;
    }
}

/** Queues a hit on the attacker (no ammo drop, no freeze); returns it for the caller to add them. */
static inline WorldHitOut* world_out_hit(World* w, uint32_t agent, WorldHitTarget kind, uint32_t target, uint32_t tick, int damage) {
    WorldCombatAgent* c = &w->agents[agent].c;
    if (c->out_n == WORLD_HITS_OUT) world_abort("outbound hit queue full");
    w->combat.hit_max_mask[agent] &= ~(1ull << c->out_n);
    WorldHitOut h = {0};
    h.tick = tick, h.target = target, h.damage = (int16_t)damage, h.kind = (uint8_t)kind, h.drop = OSRS_OBJ_NONE;
    c->q->out[c->out_n] = h;
    if (kind == WORLD_HIT_PLAYER) {
        w->combat.pvp_hits++;
        WorldCombatAgent* tc = &w->agents[target].c;
        tc->pvp_in_count++;
        if (!world_aset_add(&tc->q->pvp_from, agent)) tc->pvp_from_overflow = 1;
    } else if (kind == WORLD_HIT_NPC) {
        w->combat.out_npc_hits++;
    }
    return &c->q->out[c->out_n++];
}

/* ---- ranged ammunition (OpenRune PvNCombat attackRanged, RangedAmmunition, RangedAmmoManager) ---- */

/** Quiver ammo requirements for both held and worn items. */
static inline WorldMessage world_ranged_ammo_refusal(const OsrsRangedObj* weapon, const OsrsRangedObj* ammo) {
    if (!ammo || ammo->kind != OSRS_RANGED_AMMO || world_ranged_self_fired(weapon) ||
        (ammo->category != weapon->needs && ammo->needs != weapon->needs) || (ammo->bone && !weapon->bone))
        return WORLD_MSG_TOOL_REQUIRED;
    return ammo->level > weapon->level ? WORLD_MSG_LEVEL_TOO_LOW : WORLD_MSG_NONE;
}

/** The obj the wielded weapon fires (OpenRune RangedAmmunition.attemptAmmoUsage): a weapon that fires itself; else the quiver ammo when its
    category is the one the weapon fires (dragon arrows fit wherever arrows do), bone bolts only from a bone crossbow, and its
    levelrequire within the weapon's. A refusal returns OSRS_OBJ_NONE with the message: no ammo or ammo of the wrong kind
    WORLD_MSG_TOOL_REQUIRED ("There is no ammo left in your quiver.", "You can't use that ammo with your bow."), ammo above the weapon
    WORLD_MSG_LEVEL_TOO_LOW ("Your bow isn't powerful enough for those arrows."). */
static inline uint16_t world_ranged_ammo(World* w, uint32_t agent, const OsrsRangedObj* weapon) {
    const WorldAgent* a = &w->agents[agent];
    if (weapon == &WORLD_BLOWPIPE_RANGED) {
        uint32_t bp = a->worn.vars[OSRS_WEARPOS_RIGHT_HAND];
        if (world_bp_darts(bp) && world_bp_scales(bp)) return world_bp_dart(bp);
        w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
        return OSRS_OBJ_NONE;
    }
    if (world_ranged_self_fired(weapon)) return a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    const OsrsRangedObj* ammo = world_ranged_worn(a, OSRS_WEARPOS_QUIVER, OSRS_RANGED_AMMO);
    WorldMessage refusal = world_ranged_ammo_refusal(weapon, ammo);
    if (refusal != WORLD_MSG_NONE) {
        w_message(w, agent, refusal);
        return OSRS_OBJ_NONE;
    }
    return ammo->obj;
}

/** Spends one shot of weapon (OpenRune RangedAmmoManager.useAmmo; rates wiki Ava's device): a chinchompa is gone (wiki Chinchompa: no
    drop, no device return), a crystal bow spends nothing; else a worn Ava's device without a metal torso keeps it at its recovery percent, else it leaves the slot
    (the hand for a thrown weapon, the quiver) and drops under the target with WORLD_AMMO_DROP_PCT, the rest breaks. Returns the obj to
    drop when the hit lands, OSRS_OBJ_NONE when it was kept or gone. The blowpipe spends a scale two shots in three and its dart like
    a thrown one (wiki Toxic blowpipe); out of both it is the empty blowpipe. */
static inline uint16_t world_ranged_spend(World* w, uint32_t agent, const OsrsRangedObj* weapon) {
    WorldAgent* a = &w->agents[agent];
    if (weapon->kind == OSRS_RANGED_BOW && world_ranged_self_fired(weapon)) return OSRS_OBJ_NONE;
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 28919 || a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 28922) return OSRS_OBJ_NONE;
    int wearpos = world_ranged_self_fired(weapon) ? OSRS_WEARPOS_RIGHT_HAND : OSRS_WEARPOS_QUIVER;
    uint16_t obj = a->worn.obj[wearpos];
    if (weapon->kind == OSRS_RANGED_CHINCHOMPA) {
        if (!--a->worn.count[wearpos]) a->worn.obj[wearpos] = OSRS_OBJ_NONE;
        a->worn.rev = osrs_rev_next(a->worn.rev);
        return OSRS_OBJ_NONE;
    }
    const OsrsRangedObj* device = world_ranged_worn(a, OSRS_WEARPOS_BACK, OSRS_RANGED_CAPE);
    uint32_t keep = device && !world_ranged_worn(a, OSRS_WEARPOS_TORSO, OSRS_RANGED_METAL) ? device->recovery : 0;
    uint32_t u = world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_AMMO), 100);
    if (weapon == &WORLD_BLOWPIPE_RANGED) {
        uint32_t bp = a->worn.vars[wearpos], darts = world_bp_darts(bp) - (u >= keep);
        uint32_t scales = world_bp_scales(bp) - (world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_SCALE), 3) != 0);
        uint16_t dart = world_bp_dart(bp);
        a->worn.vars[wearpos] = world_bp_vars(darts ? world_bp_type(bp) : 0, darts, scales);
        if (!darts && !scales) a->worn.obj[wearpos] = world_charge_row(world_charge_obj(obj))->uncharged;
        a->worn.rev = osrs_rev_next(a->worn.rev);
        return u >= keep && u < WORLD_AMMO_DROP_PCT ? dart : OSRS_OBJ_NONE;
    }
    if (u < keep) return OSRS_OBJ_NONE;
    if (!--a->worn.count[wearpos]) a->worn.obj[wearpos] = OSRS_OBJ_NONE;
    a->worn.rev = osrs_rev_next(a->worn.rev);
    return u < WORLD_AMMO_DROP_PCT ? obj : OSRS_OBJ_NONE;
}

/** Fired ammo landing on (x, y, plane) for owner: on the floor unless the tile blocks walking (OpenRune attemptAmmoDrop), private for
    WORLD_LOOT_REVEAL_TICKS and gone after WORLD_LOOT_DESPAWN_TICKS (rsmod ObjRepository reveal 100, DEFAULT_AMMO_DROP_DURATION 200). */
static inline void world_ammo_drop(World* w, uint16_t obj, uint32_t owner, uint32_t x, uint32_t y, uint32_t plane) {
    if (world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED) return;
    world_obj_add(w, obj, 1, osrs_world_pack_tile(x, y, plane), owner, WORLD_LOOT_REVEAL_TICKS, WORLD_LOOT_DESPAWN_TICKS);
}

/** Hit delay kind of a ranged weapon (wiki Hit delay): bows and crossbows, thrown weapons and chinchompas, ballistae. */
static inline EncounterProjectileDelayKind world_ranged_delay(const OsrsRangedObj* weapon) {
    return weapon->kind == OSRS_RANGED_THROWN || weapon->kind == OSRS_RANGED_CHINCHOMPA ? ENCOUNTER_PROJECTILE_DELAY_THROWN
         : weapon->kind == OSRS_RANGED_BALLISTA ? ENCOUNTER_PROJECTILE_DELAY_BALLISTA
                                                : ENCOUNTER_PROJECTILE_DELAY_RANGED;
}

/* ---- freezes (wiki Freeze; OpenRune CombatEffects.freeze for NPCs) ---- */

/** A freeze of ticks from now holds unless the target is still frozen or immune; the immunity runs OSRS_FREEZE_IMMUNE_TICKS past the end.
    Returns whether it held. */
static inline int world_freeze(uint32_t now, uint32_t ticks, uint32_t* frozen_until, uint32_t* immune_until) {
    if (now < *immune_until) return 0;
    *frozen_until = now + ticks;
    *immune_until = *frozen_until + OSRS_FREEZE_IMMUNE_TICKS;
    return 1;
}

static inline void world_npc_freeze(World* w, uint32_t i, uint32_t ticks) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (world_freeze(w->tick, ticks, &c->frozen_until, &c->immune_until)) w->npcs[i].flags |= WORLD_NPC_FROZEN;
}

/** Freezes the agent for ticks, by agent freezer (world_freeze_holds releases it past OSRS_PVP_FREEZE_RANGE). */
static inline void world_agent_freeze(World* w, uint32_t agent, uint32_t ticks, uint32_t freezer) {
    WorldAgent* a = &w->agents[agent];
    if (world_freeze(w->tick, ticks, &a->frozen_until, &a->c.q->freeze_immune_until)) a->c.q->freezer = freezer + 1;
}

static inline void world_attack_stop(World* w, uint32_t agent) { w->agents[agent].ix.kind = WORLD_TARGET_NONE; }

static inline void world_npc_disengage(World* w, uint32_t i, WorldNpcMode mode) {
    w->combat.npc[i].target = WORLD_NO_AGENT;
    w->npcs[i].mode = (uint8_t)mode;
    w->npcs[i].dest_x = w->npcs[i].x, w->npcs[i].dest_y = w->npcs[i].y;
    world_npc_turn_wake(w, i);
}

static inline int world_in_multi(const World* w, const WorldAgent* a) { return (world_agent_area(w, a) & OSRS_WORLD_AREA_MULTI) != 0; }

/** Wiki PJ timer: a player hit by another player within the PvP PJ window may only hit that player. */
static inline int world_pvp_restricted(const WorldAgent* a, uint32_t target, uint32_t now) {
    return a->c.last_pvp_hit && a->c.last_pvp_hit + OSRS_WILDY_PJ_TICKS_PVP > now && a->c.pvp_hitter != WORLD_NO_AGENT &&
           a->c.pvp_hitter != target;
}

/** rsmod PvNCombatScript canAttack before its single-way part: NPC not under a singles-plus lock, its owner's if owned, one the agent's
    Slayer level wounds. A quest harm row (world_quest_harms) refuses agents without its worn obj. */
static inline int world_npc_attackable_at(const World* w, uint32_t agent, uint32_t i, uint32_t now) {
    int br = world_boss_dispatch_attackable(w, agent, i);
    if (br >= 0) return br;
    const WorldNpcCombat* c = &w->combat.npc[i];
    if (__builtin_expect(c->def == WORLD_NONE16, 0)) {
        if (world_slayer_boss_owns_npc(w, i) || world_sb_is_custom_static_npc(w, i))
            return world_slayer_boss_attackable(w, agent, i);
    } else if (__builtin_expect(WORLD_SLAYER_DEF_LEVEL[c->def] >= 85 && world_sb_is_def_boss(OSRS_NPC_DEFS[c->def].npc_id), 0)) {
        if (!world_slayer_boss_attackable(w, agent, i)) return 0;
    }
    return c->lock_until <= now && world_npc_for(w, i, agent) && world_quest_harms(w, agent, i) && world_slayer_wounds(&w->agents[agent], c->def);
}

static inline int world_npc_attackable(const World* w, uint32_t agent, uint32_t i) {
    return world_npc_attackable_at(w, agent, i, w->tick);
}

/** rsmod PvNCombatScript canAttack, single-way part (always 1 in multi): agent not held by a player's hit, not under attack by another
    NPC, NPC not fought by another player within the active-combat window. */
static inline int world_singles_free(const World* w, uint32_t agent, uint32_t i, uint32_t now) {
    if (__builtin_expect(world_combat_boss_kind(w, i) != WBOSS_NONE, 0)) return 1;
    const WorldAgent* a = &w->agents[agent];
    const WorldNpcCombat* c = &w->combat.npc[i];
    if (world_in_multi(w, a)) return 1;
    if (__builtin_expect(w->combat.slayer_boss_n != 0, 0) &&
        (world_slayer_boss_owns_npc(w, i) || (c->def != WORLD_NONE16 && world_sb_is_def_boss(OSRS_NPC_DEFS[c->def].npc_id))))
        return 1;
    if (world_pvp_restricted(a, WORLD_NO_AGENT, now)) return 0;
    if (a->c.pvn_last && a->c.pvn_last + OSRS_PJ_TICKS_NPC > now && a->c.aggr_npc != i) return 0;
    return !(c->last_combat && c->last_combat + OSRS_PJ_TICKS_NPC > now && c->aggr_agent != agent);
}

static inline int world_can_attack_npc_at(const World* w, uint32_t agent, uint32_t i, uint32_t now) {
    return world_npc_attackable_at(w, agent, i, now) && world_singles_free(w, agent, i, now);
}

static inline int world_can_attack_npc(const World* w, uint32_t agent, uint32_t i) {
    return world_can_attack_npc_at(w, agent, i, w->tick);
}

/** 1 when the attack agent rolls on npc i in style (and elemental spell, WorldQuestHit) is gated to 0 by i's HIT_NPC trigger (world_quest_hit);
    a flag test for every npc no quest hooks. */
static inline int world_npc_hit_gated(World* w, uint32_t agent, uint32_t i, int style, int spell) {
    int q = (w->npcs[i].flags & WORLD_NPC_QUEST_HIT) && world_quest_hit(w, agent, i, style, spell);
    return q || world_vampyre2_immune(&w->agents[agent], w->combat.npc[i].def, style);
}

/** Check once per target, not once per splat: the quest hit trigger may change the NPC. */
static inline int world_npc_damage_blocked(World* w, uint32_t agent, uint32_t i, int style, int spell) {
    const WorldAgent* a = &w->agents[agent];
    const WorldNpcCombat* c = &w->combat.npc[i];
    int quest_style = style == ATTACK_STYLE_MELEE ? OSRS_QUEST_HIT_MELEE :
                      style == ATTACK_STYLE_RANGED ? OSRS_QUEST_HIT_RANGED : OSRS_QUEST_HIT_MAGIC;
    return world_boss_immune_agent(a, c->def, style) || world_npc_hit_gated(w, agent, i, quest_style, spell) ||
           world_gear_leafy_immune(a, c->def, style, 0);
}

static inline void world_npc_modify_spec_hits(World* w, uint32_t agent, uint32_t i, int style, int max_hit, SpecResult* r) {
    if (world_npc_damage_blocked(w, agent, i, style, 0)) memset(r->damage, 0, sizeof(r->damage));
    r->total_damage = 0;
    for (int k = 0; k < r->num_hits; k++) {
        r->damage[k] = world_boss_dispatch_modify_hit(w, agent, i, style, r->damage[k], max_hit, k);
        r->total_damage += r->damage[k];
    }
}

/** world_can_attack_npc for an attack the agent starts: a monster beyond its Slayer level prints "You need a higher Slayer level to know
    how to wound this monster.", a single-way refusal "I'm already under attack." or "Someone else is fighting that." (WORLD_MSG_IN_COMBAT). */
static inline int world_npc_attack_ok(World* w, uint32_t agent, uint32_t i) {
    if (!world_slayer_wounds(&w->agents[agent], w->combat.npc[i].def)) w_message(w, agent, WORLD_MSG_LEVEL_TOO_LOW);
    if (!world_npc_attackable(w, agent, i)) {
        if (w->agents[agent].message == WORLD_MSG_NONE) world_slayer_boss_refuse_msg(w, agent, i);
        return 0;
    }
    if (world_singles_free(w, agent, i, w->tick)) {
        uint16_t nid = world_npc_type(w, i);
        if (__builtin_expect(nid == 5863 || nid == 5886, 0)) world_slayer_boss_on_engage(w, agent, i);
        return 1;
    }
    w_message(w, agent, WORLD_MSG_IN_COMBAT);
    return 0;
}

/** Standard and custom NPCs report the same mask tier: none, melee only, or imbued. */
static inline WorldGearBoost world_slayer_mask_boost(const World* w, const WorldAgent* a, uint32_t i, uint32_t def, int style) {
    int tier;
    if (def != WORLD_NONE16) tier = w ? world_slayer_boost_npc(w, a, i, def) : world_slayer_boost(a, def);
    else if (w && __builtin_expect(w->combat.slayer_boss_n != 0, 0)) tier = world_slayer_boss_boost(w, a, i);
    else return WGB_NONE;
    if (style == ATTACK_STYLE_MELEE) return tier ? WGB_SIXTH : WGB_NONE;
    return tier >= 2 ? WGB_FIFTEEN_PERCENT : WGB_NONE;
}

static inline WorldGearBoost world_slayer_salve_for_npc(const World* w, const WorldAgent* a, uint32_t i, uint32_t def, int style) {
    int sv = world_gear_salve_tier(a, def);
    if (sv && (style == ATTACK_STYLE_MELEE || sv >= 3)) {
        if (sv == 2 || sv == 4) return WGB_FIFTH;
        return style == ATTACK_STYLE_MAGIC ? WGB_FIFTEEN_PERCENT : WGB_SIXTH;
    }
    return world_slayer_mask_boost(w, a, i, def, style);
}

/** Standalone Salve/Slayer/Silverlight roll helper (used by unit tests). */
static inline void world_slayer_roll(const WorldAgent* a, uint32_t def, int style, int* att_roll, int* max_hit) {
    if (def == WORLD_NONE16) return;
    world_gear_apply_slayer_salve(world_slayer_salve_for_npc(NULL, a, 0, def, style), att_roll, max_hit);
    if (style == ATTACK_STYLE_MELEE && world_npc_is_demon_def((uint16_t)def)) {
        uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
        if (wpn == WORLD_OBJ_SILVERLIGHT || wpn == WORLD_OBJ_SILVERLIGHT_DYED || wpn == WORLD_OBJ_DARKLIGHT)
            *att_roll = *att_roll * 8 / 5, *max_hit = *max_hit * 8 / 5;
    }
    if (style == ATTACK_STYLE_MELEE && (OSRS_NPC_DEFS[def].flags & OSRS_NPC_VAMPYRE) &&
        world_obj_is_silver_weapon(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]))
        *max_hit = *max_hit * 11 / 10;
}

/* ---- special attacks (rolls owned by osrs_special_attacks.h; bar and energy after wiki Special attacks) ---- */

typedef enum { WORLD_AOE_CHINCHOMPA, WORLD_AOE_ANCIENT } WorldAoeRule;

/** NPC i and, in multi-way combat at its tile, the active NPCs agent may attack whose footprint touches the 3x3 around i's south-west
    tile (osrs_aoe_touches), in spawn order, at most cap, into who; returns the count. */
static inline int world_aoe_npcs(const World* w, uint32_t agent, uint32_t i, int cap, WorldAoeRule rule, uint32_t* who) {
    const WorldNpc* n = &w->npcs[i];
    int count = 0;
    who[count++] = i;
    if (!(world_area_at(w, n->x, n->y, n->plane) & OSRS_WORLD_AREA_MULTI)) return count;
    for (uint32_t idx = 0; idx < w->active_npc_count && count < cap; idx++) {
        uint32_t j = w->active_npc_list[idx];
        const WorldNpc* m = &w->npcs[j];
        uint8_t aop = world_npc_attack_op(w, j);
        if (j == i || m->plane != n->plane || !osrs_aoe_touches(n->x, n->y, m->x, m->y, m->size) || !world_npc_targetable(m) ||
            !aop || !world_can_attack_npc(w, agent, j))
            continue;
        if (rule == WORLD_AOE_ANCIENT && (!(world_area_at(w, m->x, m->y, m->plane) & OSRS_WORLD_AREA_MULTI) ||
                                          !world_line_of_sight(w, n->plane, n->x, n->y, m->x, m->y, m->size, m->size)))
            continue;
        who[count++] = j;
    }
    return count;
}

static inline void world_npc_apply_drains(World* w, uint32_t i, int def_drain, int att_drain, int magic_drain) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (def_drain <= 0 && att_drain <= 0 && magic_drain <= 0) return;
    const OsrsNpcCombat* nc = world_npc_combat_stats(w, i);
    if (world_npc_regen_idle(c)) c->hp_tick = w->tick;
    if (def_drain > 0) {
        int cur = world_npc_def_level(c, nc);
        c->def_drain = (uint16_t)(c->def_drain + (def_drain < cur ? def_drain : cur));
        if (__builtin_expect(world_boss_owned_kind(w, i) == WBOSS_TOA, 0))
            world_toa_clamp_def_drain(w, i);
    }
    if (att_drain > 0) {
        int cur = nc->att_level > c->att_drain ? nc->att_level - c->att_drain : 0;
        c->att_drain = (uint16_t)(c->att_drain + (att_drain < cur ? att_drain : cur));
    }
    if (magic_drain > 0) {
        int cur = world_npc_magic_level(c, nc);
        c->magic_def_drain = (uint16_t)(c->magic_def_drain + (magic_drain < cur ? magic_drain : cur));
    }
}

/** The shared ITEM row whose special weapon obj fires, ITEM_NONE when the world has none for it. */
static inline int world_spec_item(uint16_t obj) {
    int item = world_item(obj);
    return osrs_spec_cost(item) ? item : ITEM_NONE;
}

/** Specials handled by content scripts rather than the gear table. */
static inline int world_script_spec_cost(uint16_t wpn) {
    if (world_obj_is_rod_of_ivandis(wpn)) return 10;
    if (wpn == 22516) return 35; /* Dawnbringer */
    return 0;
}

/** A bar click does something: turns the bar off, or on when the wielded weapon has a special and the energy/state covers it. */
static inline int world_spec_clickable(const WorldAgent* a) {
    if (world_spec_on(a)) return 1;
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    int cost = world_script_spec_cost(wpn);
    return cost ? a->p.special_energy >= cost : world_gear_spec_can_arm(a, world_gear_spec_kind(wpn));
}

static inline void world_spec_click(WorldAgent* a) {
    if (world_spec_on(a)) {
        a->c.spec_obj = OSRS_OBJ_NONE;
        return;
    }
    if (!world_spec_clickable(a)) world_abort("special bar clicked without a special or energy, its SIDE class must stay masked");
    a->c.spec_obj = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
}

static inline int world_gmaul_is_spec(OsrsSpecKind kind) {
    return kind == OSRS_SPEC_QUICK_SMASH || kind == OSRS_SPEC_QUICK_SMASH_ORNATE;
}

static inline OsrsGraniteMaulState* world_gmaul_state(WorldAgent* a) {
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (!a->c.q->gmaul_inited) {
        a->c.q->gmaul = osrs_granite_maul_init();
        a->c.q->gmaul_inited = 1;
        a->c.q->gmaul_target_kind = 0;
        a->c.q->gmaul_last_wpn = wpn;
    } else if (a->c.q->gmaul_last_wpn != wpn) {
        a->c.q->gmaul = osrs_granite_maul_weapon_changed(a->c.q->gmaul);
        a->c.q->gmaul_last_wpn = wpn;
    }
    return &a->c.q->gmaul;
}

static inline void world_gmaul_record_attack(WorldAgent* a, uint32_t tick, uint8_t target_kind, uint32_t target) {
    OsrsGraniteMaulState* gm = world_gmaul_state(a);
    *gm = osrs_granite_maul_record_attack(*gm, (int)tick, (int)target);
    a->c.q->gmaul_target_kind = target_kind;
}

static inline int world_gmaul_target_ready(const World* w, uint32_t agent, uint8_t target_kind, uint32_t target);
static inline void world_gmaul_fire_hit(World* w, uint32_t agent, OsrsSpecKind kind, uint8_t target_kind, uint32_t target);

static inline void world_spec_click_w(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    OsrsSpecKind kind = world_gear_spec_kind(wpn);
    if (world_gmaul_is_spec(kind)) {
        if (!world_spec_on(a) && !world_spec_clickable(a))
            world_abort("special bar clicked without a special or energy, its SIDE class must stay masked");
        OsrsGraniteMaulState* gm = world_gmaul_state(a);
        uint8_t tkind = a->c.q->gmaul_target_kind;
        if (gm->last_attack_target < 0 && (a->ix.kind == WORLD_TARGET_NPC || a->ix.kind == WORLD_TARGET_PLAYER)) {
            *gm = osrs_granite_maul_record_attack(*gm, (int)w->tick, (int)a->ix.handle);
            tkind = a->c.q->gmaul_target_kind = a->ix.kind;
        }
        int adjacent = gm->last_attack_target >= 0 && tkind != 0 &&
                       world_gmaul_target_ready(w, agent, tkind, (uint32_t)gm->last_attack_target);
        *gm = osrs_granite_maul_special_click(*gm, (int)w->tick);
        OsrsGraniteMaulResolution res = osrs_granite_maul_finish_inputs(*gm, (int)w->tick, adjacent);
        *gm = res.state;
        if (res.requested_hits > 0 && res.target >= 0) {
            int cost = osrs_spec_kind_cost(kind);
            for (int h = 0; h < res.requested_hits && a->p.special_energy >= cost; h++) {
                if (!world_gmaul_target_ready(w, agent, tkind, (uint32_t)res.target)) break;
                *gm = osrs_granite_maul_record_special(*gm, (int)w->tick);
                world_gmaul_fire_hit(w, agent, kind, tkind, (uint32_t)res.target);
            }
            a->c.spec_obj = OSRS_OBJ_NONE;
            return;
        }
        a->c.spec_obj = gm->preparation == OSRS_GRANITE_MAUL_SELECTED ? wpn : OSRS_OBJ_NONE;
        return;
    }
    if (world_spec_on(a)) {
        a->c.spec_obj = OSRS_OBJ_NONE;
        return;
    }
    if (!world_spec_clickable(a)) world_abort("special bar clicked without a special or energy, its SIDE class must stay masked");
    if (world_gear_spec_activate_self(w, agent, kind)) return;
    a->c.spec_obj = wpn;
}

/** Resolve a prepared maul click before the cooldown check; fire it only after target-specific checks. */
static inline OsrsSpecKind world_attack_spec(WorldAgent* a, uint32_t tick, uint32_t target, int* gmaul_hits) {
    OsrsSpecKind kind = world_gear_spec_kind(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
    *gmaul_hits = 0;
    if (world_gmaul_is_spec(kind)) {
        OsrsGraniteMaulState* gm = world_gmaul_state(a);
        *gm = osrs_granite_maul_expire(*gm, (int)tick);
        if (gm->prepared_hits > 0 && a->p.special_energy >= osrs_spec_kind_cost(kind)) {
            OsrsGraniteMaulResolution res = osrs_granite_maul_target_click(*gm, (int)tick, (int)target);
            *gm = res.state;
            *gmaul_hits = res.requested_hits;
            return kind;
        }
    }
    return world_spec_on(a) ? kind : OSRS_SPEC_NONE;
}

static inline void world_gmaul_fire_prepared(World* w, uint32_t agent, OsrsSpecKind kind, uint8_t target_kind, uint32_t target, int hits) {
    WorldAgent* a = &w->agents[agent];
    int cost = osrs_spec_kind_cost(kind);
    OsrsGraniteMaulState* gm = world_gmaul_state(a);
    for (int h = 0; h < hits && a->p.special_energy >= cost; h++) {
        *gm = osrs_granite_maul_record_special(*gm, (int)w->tick);
        world_gmaul_fire_hit(w, agent, kind, target_kind, target);
    }
    a->c.spec_obj = OSRS_OBJ_NONE;
}

/** The special the next attack fires, ITEM_NONE for a normal attack. */
static inline int world_spec_armed(const WorldAgent* a) { return world_spec_on(a) ? world_spec_item(a->c.spec_obj) : ITEM_NONE; }

typedef struct {
    WorldRoll roll;
    int def_type;
} WorldSpecSetup;

/** The attack roll with the special's attack bonus type and the defence type it rolls against (osrs_spec_accuracy; -1 keeps the
    stance's type). */
static inline WorldSpecSetup world_spec_setup(const WorldAgent* a, const WorldWorn* worn, WorldStyle style, int item) {
    OsrsSpecAccuracy acc = osrs_spec_accuracy(item);
    if (acc.attack_type >= 0) style.type = acc.attack_type;
    return (WorldSpecSetup){world_player_melee(a, worn, style), acc.defence_type >= 0 ? acc.defence_type : style.type};
}

/** Spends the energy, turns the bar off and sets the attack clock to the special's speed or speed (instant specs: at least the next tick,
    never shortened). */
static inline void world_spec_spend_kind(World* w, uint32_t agent, const SpecResult* r, OsrsSpecKind kind, uint32_t speed) {
    WorldAgent* a = &w->agents[agent];
    int cost = r->spec_cost;
    if (__builtin_expect(w->toa != NULL, 0)) cost = world_toa_spec_cost(w, agent, cost);
    else if (a->p.special_energy < cost) world_abort("special fired without the energy for it");
    if (a->p.special_energy < cost) cost = a->p.special_energy;
    a->p.special_energy -= cost;
    a->c.spec_obj = OSRS_OBJ_NONE;
    if (r->self_hp_cost > 0) {
        int nhp = a->p.current[OSRS_SKILL_HITPOINTS] - r->self_hp_cost;
        a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(nhp > 1 ? nhp : 1);
    }
    if (!osrs_spec_kind_is_instant(kind)) {
        int eff = r->attack_speed_override ? r->attack_speed_override : (int)speed + r->speed_delta;
        if (r->speed_cut && eff > 1) eff -= r->speed_cut;
        if (eff < 1) eff = 1;
        w_set_action_delay(w, agent, (uint32_t)eff);
        return;
    }
    uint32_t min_d = r->attack_speed_override ? (uint32_t)r->attack_speed_override : 1u;
    if (a->action_delay < w->tick + min_d) a->action_delay = w->tick + min_d;
}

/** Heal and prayer restore of the attacker (overcap 0: base, 1: base+restore Ancient mace, 2: 120 Eldritch). */
static inline void world_spec_restore(WorldAgent* a, const SpecResult* r) {
    WorldPlayer* p = &a->p;
    if (r->heal > 0) world_gear_agent_heal(a, r->heal, 0);
    if (r->prayer_restore > 0) {
        int cap = r->prayer_overcap == 2 ? 120
                : r->prayer_overcap == 1 ? p->base[OSRS_SKILL_PRAYER] + r->prayer_restore
                                         : p->base[OSRS_SKILL_PRAYER];
        if (p->current[OSRS_SKILL_PRAYER] < cap) {
            int pr = p->current[OSRS_SKILL_PRAYER] + r->prayer_restore;
            p->current[OSRS_SKILL_PRAYER] = (int16_t)(pr < cap ? pr : cap);
        }
    }
}

/** Landing tick of hit k: Dragon claws and Burning claws land hits 3+ a tick after hits 1 and 2. */
static inline uint32_t world_spec_hit_tick_kind(OsrsSpecKind kind, int k, uint32_t tick) {
    return tick + ((kind == OSRS_SPEC_SLICE_AND_DICE || kind == OSRS_SPEC_BURNING_BARRAGE) && k >= 2);
}

/** An attack by agent on NPC i whose hit lands on hit_tick: the NPC retaliates then, its active-combat window and aggressor, the
    regeneration clock restarts when it was idle, and the agent is in combat (world_charge_combat). */
static inline void world_npc_engaged(World* w, uint32_t agent, uint32_t i, int idle, uint32_t hit_tick) {
    WorldNpcCombat* c = &w->combat.npc[i];
    world_charge_combat(w, agent);
    c->retal_tick = hit_tick;
    c->aggr_agent = agent;
    c->last_combat = w->tick;
    if (idle) c->hp_tick = w->tick;
    world_npc_combat_activate(w, i);
}

static inline OsrsSpecContext world_melee_spec_context(const WorldPlayer* p) {
    OsrsSpecContext ctx = {0};
    ctx.attacker_missing_prayer = p->base[OSRS_SKILL_PRAYER] - p->current[OSRS_SKILL_PRAYER];
    if (ctx.attacker_missing_prayer < 0) ctx.attacker_missing_prayer = 0;
    ctx.attacker_hp = p->current[OSRS_SKILL_HITPOINTS];
    ctx.attacker_magic_level = p->current[OSRS_SKILL_MAGIC];
    ctx.attacker_ranged_level = p->current[OSRS_SKILL_RANGED];
    ctx.attacker_spec_energy = p->special_energy;
    ctx.attacker_soul_stacks = p->soul_stacks;
    return ctx;
}

static inline void world_melee_spec_spend(World* w, uint32_t agent, OsrsSpecKind kind, const SpecResult* r, uint32_t speed) {
    world_spec_spend_kind(w, agent, r, kind, world_consume_speed_cut(&w->agents[agent], speed));
    if (r->landed) {
        uint32_t bf_hits = 0;
        for (int k = 0; k < r->num_hits; k++) bf_hits += (uint32_t)(k == 0 || r->damage[k] > 0);
        world_charge_blood_fury(w, agent, bf_hits);
    }
}

static inline int world_melee_spec_magic_hit(OsrsSpecKind kind, const SpecResult* r, int k) {
    return (r->flags & OSRS_SPEC_F_MAGIC_HIT) || (kind == OSRS_SPEC_SARADOMINS_LIGHTNING && k == 1);
}

static inline void world_queue_melee_spec(World* w, uint32_t agent, WorldHitTarget type, uint32_t target, uint32_t land,
                                          OsrsSpecKind kind, const SpecResult* r, int max_hit) {
    WorldAgent* a = &w->agents[agent];
    int smite = type == WORLD_HIT_PLAYER && (a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE));
    int spec_max = world_spec_max_hit(kind, max_hit);
    for (int k = 0; k < r->num_hits; k++) {
        WorldHitOut* out = world_out_hit(w, agent, type, target, world_spec_hit_tick_kind(kind, k, land), r->damage[k]);
        world_out_hit_mark_max(w, agent, r->damage[k] > 0 && r->damage[k] == spec_max);
        if (smite) out->flags |= WORLD_HIT_F_SMITE;
        if (type == WORLD_HIT_PLAYER && world_melee_spec_magic_hit(kind, r, k)) out->flags |= WORLD_HIT_F_NONMELEE;
        if (k == 0) {
            if (type == WORLD_HIT_NPC && r->burn > 0) out->burn = (uint8_t)(r->burn > 255 ? 255 : r->burn);
            if (r->poison_severity > 0) out->poison = (uint8_t)r->poison_severity;
            if ((r->flags & OSRS_SPEC_F_BLOOD_SACRIFICE) && r->landed) out->flags |= WORLD_HIT_F_BLOOD_SACRIFICE;
        }
    }
    world_spec_restore(a, r);
}

/** Special on NPC i: the shared roll against its current Defence, drains/burns/effects at the roll, the hits queued like a melee hit. */
static inline void world_spec_npc(World* w, uint32_t agent, uint32_t i, OsrsSpecKind kind, WorldStyle style, const WorldWorn* worn, uint16_t hp) {
    WorldAgent* a = &w->agents[agent];
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcCombat* nc = world_npc_combat_stats(w, i);
    int def = world_npc_def_level(c, nc);
    int mag = world_npc_magic_level(c, nc);
    OsrsSpecAccuracy acc = osrs_spec_kind_accuracy(kind);
    if (acc.attack_type >= 0) style.type = acc.attack_type;
    int def_type = acc.defence_type >= 0 ? acc.defence_type : style.type;
    WorldGearBoost boost = world_slayer_salve_for_npc(w, a, i, c->def, ATTACK_STYLE_MELEE);
    WorldGearRollMod gm = world_gear_melee_mod_ex(w, a, worn->b, style.stance, style.type, c->def, n->size, 1, 1, i, boost);
    int def_roll = world_npc_def_roll(w, i, nc, ATTACK_STYLE_MELEE, def_type);
    OsrsSpecContext ctx = world_melee_spec_context(&a->p);
    ctx.target_def_level = def;
    ctx.target_base_att = nc->att_level;
    ctx.target_base_str = nc->str_level;
    ctx.target_base_def = nc->def_level;
    ctx.target_magic_level = mag;
    ctx.target_def_bonus = nc->def_standard;
    ctx.target_size = n->size;
    ctx.target_is_demon = world_npc_is_demon_def(c->def);
    ctx.target_bound_ticks = c->frozen_until > w->tick ? (int)(c->frozen_until - w->tick) : 0;
    ctx.target_burn = c->burn_remaining;
    ctx.target_undamaged = (c->last_combat == 0);
    ctx.target_in_multi = (world_area_at(w, n->x, n->y, n->plane) & OSRS_WORLD_AREA_MULTI) != 0;
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    SpecResult r = osrs_resolve_spec_kind(kind, gm.att_roll, gm.max_hit, def_roll, &ctx, &st);
    if (kind == OSRS_SPEC_BEHEAD) world_soul_attacked(a, 1);
    uint16_t tid = world_npc_def_id(w, i);
    if (world_npc_is_zogre(tid)) {
        for (int k = 0; k < r.num_hits; k++) r.damage[k] /= 4;
    } else if (tid == WORLD_NPC_CORPOREAL_BEAST && !world_corp_full_melee(a, def_type)) {
        for (int k = 0; k < r.num_hits; k++) r.damage[k] /= 2;
    }
    world_npc_modify_spec_hits(w, agent, i, ATTACK_STYLE_MELEE, gm.max_hit, &r);
    int capped = r.total_damage < hp ? r.total_damage : hp;
    world_melee_spec_spend(w, agent, kind, &r, world_attack_speed(worn, style));
    world_melee_xp(w, agent, style.stance, capped, (uint32_t)(1000 + nc->xp_bonus_tenths));
    world_toxin_hit_npc(w, agent, i, r.total_damage, world_toxin_roll(w, agent));
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_NPC, i);
    world_queue_melee_spec(w, agent, WORLD_HIT_NPC, i, w->tick + 1, kind, &r, gm.max_hit);
    world_npc_apply_drains(w, i, r.def_drain, r.att_drain + ((r.flags & OSRS_SPEC_F_DRAIN_OFFENSIVE) ? nc->att_level / 20 : 0),
                           r.magic_def_drain + r.magic_drain);
    if (r.freeze_ticks) world_npc_freeze(w, i, (uint32_t)r.freeze_ticks);
    if (kind == OSRS_SPEC_BREAK_SHACKLES && r.landed) {
        c->frozen_until = 0;
        w->npcs[i].flags &= (uint8_t)~WORLD_NPC_FROZEN;
    }
    if (r.flags & OSRS_SPEC_F_WRATH_MARK) {
        a->c.q->wrath_target = i + 1u;
        a->c.q->wrath_until = w->tick + 10u;
    }
    if (r.flags & OSRS_SPEC_F_SPEAR_IMMUNE) a->c.q->spear_immune_until = w->tick + 8u;
    if (r.flags & OSRS_SPEC_F_LIQUIFY_BOOST) {
        world_gear_skill_boost(&a->p, OSRS_SKILL_ATTACK, r.damage[0]);
        world_gear_skill_boost(&a->p, OSRS_SKILL_STRENGTH, r.damage[0]);
        world_gear_skill_boost(&a->p, OSRS_SKILL_DEFENCE, r.damage[0]);
    }
    if ((r.flags & OSRS_SPEC_F_SPLASH_MULTI) && ctx.target_in_multi) {
        int cap = kind == OSRS_SPEC_SPEAR_WALL || kind == OSRS_SPEC_SPEAR_WALL_BH ? 16 : kind == OSRS_SPEC_POWERSTAB ? 14 : 10;
        uint32_t who[16];
        int cnt = world_aoe_npcs(w, agent, i, cap, WORLD_AOE_CHINCHOMPA, who);
        for (int k = 1; k < cnt; k++) {
            uint32_t j = who[k];
            WorldNpcCombat* cj = &w->combat.npc[j];
            const OsrsNpcCombat* ncj = world_npc_combat_stats(w, j);
            uint16_t hpj = world_npc_hp(w, j);
            int idlej = world_npc_regen_idle(cj);
            int drj = world_npc_def_roll(w, j, ncj, ATTACK_STYLE_MELEE, def_type);
            int hitj = 0;
            int smax = kind == OSRS_SPEC_SWEEP ? gm.max_hit * 11 / 10 : gm.max_hit;
            int satt = kind == OSRS_SPEC_SHIELD_BASH ? gm.att_roll * 6 / 5 : gm.att_roll;
            int dmgj = encounter_npc_roll_attack_ex(satt, drj, smax, 0, &st, &hitj);
            if (kind == OSRS_SPEC_SPEAR_WALL) dmgj /= 2;
            if (world_npc_damage_blocked(w, agent, j, ATTACK_STYLE_MELEE, 0)) dmgj = 0;
            dmgj = world_boss_dispatch_modify_hit(w, agent, j, ATTACK_STYLE_MELEE, dmgj, smax, k);
            int cj_cap = dmgj < hpj ? dmgj : hpj;
            world_melee_xp(w, agent, style.stance, cj_cap, (uint32_t)(1000 + ncj->xp_bonus_tenths));
            world_out_hit(w, agent, WORLD_HIT_NPC, j, w->tick + 1, dmgj);
            if (hitj && (r.flags & OSRS_SPEC_F_DRAIN_OFFENSIVE)) world_npc_apply_drains(w, j, 0, ncj->att_level / 20, 0);
            world_npc_engaged(w, agent, j, idlej, w->tick + 1);
        }
    }
}

/** Powered staves and magic specials use the weapon stance; spellbook casts use a stance with no accuracy bonus. */
static inline int world_magic_att_roll(const WorldAgent* a, FightStyle stance, int bonus) {
    int magic = osrs_prayer_level(a->p.current[OSRS_SKILL_MAGIC], OSRS_PRAYER_PCT(a->c.prayers_on, mag));
    return osrs_player_att_roll(osrs_magic_effective_attack_level(magic, 1.0f, stance), bonus);
}

static inline uint32_t world_magic_weapon_land(const World* w, uint16_t weapon, int distance, int npc) {
    EncounterProjectileDelayKind kind = weapon == 31113 ? ENCOUNTER_PROJECTILE_DELAY_EYE_OF_AYAK : ENCOUNTER_PROJECTILE_DELAY_MAGIC;
    return w->tick + (uint32_t)encounter_projectile_base_hit_delay(distance, npc, kind);
}

/** Magic special attacks on NPC i (Volatile Immolate, Eldritch Invocate, Accursed Condemn, Eye of Ayak Soul Rend, Purging Scatter Ashes). */
static inline void world_magic_spec_npc(World* w, uint32_t agent, uint32_t i, OsrsSpecKind kind, WorldStyle style, const WorldWorn* worn) {
    WorldAgent* a = &w->agents[agent];
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcCombat* nc = world_npc_combat_stats(w, i);
    int def = world_npc_def_level(c, nc);
    int mag = world_npc_magic_level(c, nc);
    int def_roll = world_npc_def_roll(w, i, nc, ATTACK_STYLE_MAGIC, 0);
    uint16_t hp = world_npc_hp(w, i);
    int idle = world_npc_regen_idle(c);
    int level = a->p.current[OSRS_SKILL_MAGIC];
    int att_roll = world_magic_att_roll(a, style.stance, worn->b[OSRS_OBJ_BONUS_ATTACK_MAGIC]);
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    int base = kind == OSRS_SPEC_SCATTER_ASHES ? 30 : world_gear_extra_powered_base(wpn, level, NULL);
    if (base <= 0) base = level / 3 - 6;
    if (base < 1) base = 1;
    int amulet_pct = world_gear_magic_amulet_pct(a, c->def);
    int total_md = world_gear_magic_dmg_tenths(a, worn->b[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS], 0, 0, 1, amulet_pct);
    int max_hit = base * (1000 + total_md) / 1000;
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    int dbl = 0;
    world_gear_magic_mod(w, a, c->def, 1, i, 0, 0, 0xFF, 0, amulet_pct, &att_roll, &max_hit, &def_roll, &dbl, &st, NULL);
    if (!amulet_pct) world_gear_apply_slayer_salve(world_slayer_mask_boost(w, a, i, c->def, ATTACK_STYLE_MAGIC), &att_roll, &max_hit);
    OsrsSpecContext ctx = {0};
    ctx.target_def_level = def;
    ctx.target_magic_level = mag;
    ctx.target_is_demon = world_npc_is_demon_def(c->def);
    ctx.attacker_magic_level = level;
    ctx.magic_dmg_tenths = total_md;
    SpecResult r = osrs_resolve_spec_kind(kind, att_roll, max_hit, def_roll, &ctx, &st);
    world_gear_confliction_after(a, i, dbl, r.landed);
    if (world_npc_is_zogre(world_npc_def_id(w, i))) r.damage[0] /= 4;
    if (world_npc_damage_blocked(w, agent, i, ATTACK_STYLE_MAGIC, 0)) r.damage[0] = 0;
    r.damage[0] = world_boss_dispatch_modify_hit(w, agent, i, ATTACK_STYLE_MAGIC, r.damage[0], max_hit, 0);
    r.total_damage = r.damage[0];
    int capped = r.total_damage < hp ? r.total_damage : hp;
    uint32_t base_speed = world_consume_speed_cut(a, world_attack_speed(worn, style));
    world_spec_spend_kind(w, agent, &r, kind, base_speed);
    if (world_powered_staff(a)) world_charge_spend_worn(&a->worn, OSRS_WEARPOS_RIGHT_HAND, 1);
    uint32_t mult = (uint32_t)(1000 + nc->xp_bonus_tenths);
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, (uint32_t)capped * 20u * mult / 1000u);
    if (capped) w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, (uint32_t)capped * 133u * mult / 10000u);
    int dist = encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size);
    uint32_t land = world_magic_weapon_land(w, wpn, dist, 1);
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_NPC, i);
    world_combat_event_landing(w, agent, WORLD_ENTITY_NPC | i, WORLD_SWING_SPEC, (uint32_t)kind, world_stance_slot(a), land);
    WorldHitOut* out = world_out_hit(w, agent, WORLD_HIT_NPC, i, land, r.damage[0]);
    world_out_hit_mark_max(w, agent, r.damage[0] > 0 && r.damage[0] == world_spec_max_hit(kind, max_hit));
    if (kind == OSRS_SPEC_SCATTER_ASHES && ctx.target_is_demon) out->flags |= WORLD_HIT_F_PURGING_KILL;
    world_spec_restore(a, &r);
    if (r.flags & OSRS_SPEC_F_CONDEMN_DRAIN) world_npc_apply_drains(w, i, nc->def_level * 3 / 20, 0, nc->magic_level * 3 / 20);
    if (r.magic_def_drain) world_npc_apply_drains(w, i, 0, 0, r.magic_def_drain);
    world_npc_engaged(w, agent, i, idle, land);
}

/* What a ranged attack rolls against: the defence roll of its ammunition class, and what a special or bolt effect reads of the target
   (Defence and Magic levels and the ranged defence bonus for Division, hitpoints for ruby bolts, NPC or player for the effect rates). */
typedef struct {
    int def_roll, def_level, magic_level, def_bonus, hp, vs_npc;
    uint16_t npc_def;
    int target_burn, target_undamaged, target_in_multi, target_is_demon;
} WorldShotTarget;

/* A ranged attack's hits and bolt/special side effects. */
typedef struct {
    SpecResult r;
    OsrsBoltProcAllResult bolt;
} WorldShot;

/** Arrows a bow/thrown attack looses: Dark bow, Snapshot and Duality two, else one. */
static inline uint32_t world_ranged_arrows(int item, OsrsSpecKind spec, uint32_t held) {
    if (spec == OSRS_SPEC_DESCENT_OF_DARKNESS || spec == OSRS_SPEC_SNAPSHOT || spec == OSRS_SPEC_SNAPSHOT_MSB || spec == OSRS_SPEC_DUALITY) return 2;
    return item == ITEM_DARK_BOW && held >= 2 ? 2 : 1;
}

/** The hits of a ranged attack with the wielded weapon (shared row item) armed with special spec (OSRS_SPEC_NONE: none): resolves all
    ranged specials through osrs_resolve_spec_kind and all 10 enchanted bolts through world_gear_bolt_proc (preserving exact legacy RNG). */
static inline WorldShot world_ranged_shot(const WorldAgent* a, const OsrsRangedObj* weapon, int item, OsrsSpecKind spec, uint32_t arrows, WorldRoll roll,
                                          const WorldShotTarget* t, uint32_t* st) {
    WorldShot s = {0};
    uint16_t ammo_obj = a->worn.obj[OSRS_WEARPOS_QUIVER];
    int ranged = a->p.current[OSRS_SKILL_RANGED];
    if (spec != OSRS_SPEC_NONE) {
        OsrsSpecContext ctx = {0};
        ctx.target_def_level = t->def_level;
        ctx.target_magic_level = t->magic_level;
        ctx.target_def_bonus = t->def_bonus;
        ctx.target_is_demon = t->target_is_demon;
        ctx.target_burn = t->target_burn;
        ctx.target_undamaged = t->target_undamaged;
        ctx.target_in_multi = t->target_in_multi;
        ctx.attacker_ranged_level = ranged;
        ctx.ammo_ranged_str = ammo_obj != OSRS_OBJ_NONE ? osrs_obj_equip(ammo_obj)->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH]
                                                        : osrs_obj_equip(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND])->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH];
        ctx.is_dragon_arrows = world_item(ammo_obj) == ITEM_DRAGON_ARROWS;
        s.r = osrs_resolve_spec_kind(spec, roll.att_roll, roll.max_hit, t->def_roll, &ctx, st);
    } else {
        s.r.num_hits = (int)arrows;
        for (uint32_t k = 0; k < arrows; k++) {
            int hit;
            s.r.damage[k] = encounter_npc_roll_attack_ex(roll.att_roll, t->def_roll, roll.max_hit, 0, st, &hit);
            if (hit) s.r.landed = 1;
            s.r.total_damage += s.r.damage[k];
        }
    }
    /* Crossbows fire one bolt. Only bows roll multiple arrows. */
    if (weapon->kind == OSRS_RANGED_CROSSBOW && ammo_obj != OSRS_OBJ_NONE && !(s.r.flags & OSRS_SPEC_F_NO_BOLT_PROC)) {
        int acb = (s.r.flags & OSRS_SPEC_F_ARMADYL_EYE) != 0;
        int guar = (s.r.flags & OSRS_SPEC_F_EVOKE) != 0;
        int zcb = item == ITEM_ZARYTE_CROSSBOW || world_gear_spec_kind(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]) == OSRS_SPEC_EVOKE;
        s.bolt = world_gear_bolt_proc(ammo_obj, s.r.damage[0], s.r.landed, roll.max_hit, ranged, t->hp, a->p.current[OSRS_SKILL_HITPOINTS],
                                      t->npc_def, zcb || guar, acb, guar, t->vs_npc, st);
        if (s.bolt.proc_triggered) s.r.damage[0] = s.r.total_damage = s.bolt.modified_damage;
    }
    return s;
}

/** Karil's extra hit isn't another projectile. Count the visible shots before adding it. */
static inline void world_karil_extra_hit(const WorldAgent* a, OsrsSpecKind spec, SpecResult* r, uint32_t* st) {
    if (spec == OSRS_SPEC_NONE && world_gear_karil_damned(a) && r->damage[0] > 0 && encounter_rand_int(st, 4) == 0) {
        int extra = r->damage[0] / 2;
        r->damage[r->num_hits++] = extra;
        r->total_damage += extra;
    }
}

static inline void world_shot_carry(WorldHitOut* out, const WorldShot* s) {
    if (s->bolt.freeze > 0) out->freeze = (uint8_t)s->bolt.freeze;
    if (s->r.freeze_ticks > out->freeze) out->freeze = (uint8_t)s->r.freeze_ticks;
    if (s->bolt.poison > 0) out->poison = (uint8_t)s->bolt.poison;
}

/** Landing tick of hit k of a ranged attack from distance: the weapon's hit delay (wiki Hit delay, +1 on an NPC), a dark bow's second
    arrow on its own (osrs_combat.h ENCOUNTER_PROJECTILE_DELAY_DARK_BOW_SECOND). */
static inline uint32_t world_ranged_land(const World* w, const OsrsRangedObj* weapon, int item, int k, int distance, int npc) {
    EncounterProjectileDelayKind kind = item == ITEM_DARK_BOW && k == 1 ? ENCOUNTER_PROJECTILE_DELAY_DARK_BOW_SECOND : world_ranged_delay(weapon);
    return w->tick + (uint32_t)encounter_projectile_base_hit_delay(distance, npc, kind);
}

/** The ammo the attack needs is there: the arrows it looses (a refusal: WORLD_MSG_TOOL_REQUIRED, the interaction ends). */
static inline int world_ranged_arrows_held(World* w, uint32_t agent, const OsrsRangedObj* weapon, uint32_t arrows) {
    const WorldAgent* a = &w->agents[agent];
    if (a->worn.count[world_ranged_self_fired(weapon) ? OSRS_WEARPOS_RIGHT_HAND : OSRS_WEARPOS_QUIVER] >= arrows) return 1;
    w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
    world_attack_stop(w, agent);
    return 0;
}

/* wiki Chinchompa (Mod Ash 6 May 2018): accuracy in percent by fuse (short, medium, long: the accurate, rapid and longrange stances)
   and distance to the target's nearest tile (0-3, 4-6, 7+). */
static const uint8_t WORLD_CHINCHOMPA_FUSE[3][3] = {{100, 75, 50}, {75, 100, 75}, {50, 75, 100}};

/** A chinchompa attack roll: the fuse percent of the stance at distance applied to roll's attack roll. */
static inline WorldRoll world_chinchompa_fuse(WorldRoll roll, FightStyle stance, int distance) {
    int fuse = stance == FIGHT_STYLE_RAPID ? 1 : stance == FIGHT_STYLE_LONGRANGE ? 2 : 0;
    roll.att_roll = roll.att_roll * WORLD_CHINCHOMPA_FUSE[fuse][distance <= 3 ? 0 : distance <= 6 ? 1 : 2] / 100;
    return roll;
}

/** Chinchompa on NPC i (wiki Chinchompa): one thrown and gone, in multi-way combat (by the target's tile) the active NPCs within a tile
    of it this agent may attack join, at most CHINCHOMPA_MAX_HITS_NPC (osrs_aoe_resolve: the target's accuracy roll against its heavy
    ranged defence decides every target, damage rolls per target), every hit landing on the thrown delay of the target's distance with
    xp, hero points and retaliation per target. */
static inline void world_chinchompa_npc(World* w, uint32_t agent, uint32_t i, WorldStyle style, WorldRoll roll, uint16_t fired, int distance) {
    WorldAgent* a = &w->agents[agent];
    const OsrsRangedObj* weapon = world_ranged_weapon(a);
    OsrsAoeTarget tg[CHINCHOMPA_MAX_HITS_NPC];
    uint32_t who[CHINCHOMPA_MAX_HITS_NPC];
    uint16_t hp[CHINCHOMPA_MAX_HITS_NPC];
    int idle[CHINCHOMPA_MAX_HITS_NPC], count = world_aoe_npcs(w, agent, i, CHINCHOMPA_MAX_HITS_NPC, WORLD_AOE_CHINCHOMPA, who);
    for (int k = 0; k < count; k++) {
        const WorldNpc* m = &w->npcs[who[k]];
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, who[k]);
        hp[k] = world_npc_hp(w, who[k]), idle[k] = world_npc_regen_idle(&w->combat.npc[who[k]]);
        tg[k] = (OsrsAoeTarget){.active = 1, .x = m->x, .y = m->y, .size = m->size,
                                .def_roll = world_npc_def_roll(w, who[k], nc, ATTACK_STYLE_RANGED, roll.type)};
    }
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    osrs_aoe_resolve(tg, count, roll.att_roll, roll.max_hit, CHINCHOMPA_MAX_HITS_NPC, OSRS_AOE_ACCURACY_PRIMARY, &st, ENCOUNTER_SPELL_NONE, 0);
    uint32_t land = world_ranged_land(w, weapon, ITEM_NONE, 0, distance, 1);
    world_combat_event_landing(w, agent, WORLD_ENTITY_NPC | i, WORLD_SWING_RANGED, fired, world_stance_slot(a), land);
    world_ranged_spend(w, agent, weapon);
    for (int k = 0; k < count; k++) {
        uint16_t tid = world_npc_def_id(w, who[k]);
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, who[k]);
        if (world_npc_is_zogre(tid)) tg[k].damage /= 4;
        else if (tid == WORLD_NPC_CORPOREAL_BEAST) tg[k].damage /= 2;
        if (world_npc_damage_blocked(w, agent, who[k], ATTACK_STYLE_RANGED, 0)) tg[k].damage = 0;
        tg[k].damage = world_boss_dispatch_modify_hit(w, agent, who[k], ATTACK_STYLE_RANGED, tg[k].damage, roll.max_hit, k);
        int capped = tg[k].damage < hp[k] ? tg[k].damage : hp[k];
        world_ranged_xp(w, agent, style.stance, capped, (uint32_t)(1000 + nc->xp_bonus_tenths));
        world_out_hit(w, agent, WORLD_HIT_NPC, who[k], land, tg[k].damage);
        world_out_hit_mark_max(w, agent, tg[k].damage > 0 && tg[k].damage == roll.max_hit);
        world_toxin_hit_npc(w, agent, who[k], tg[k].damage, world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_TOXIN + (uint32_t)k), 24));
        world_npc_engaged(w, agent, who[k], idle[k], land);
    }
}

#define WORLD_VENATOR_CANDIDATES 32

/** The wielded bow is a charged venator bow (27610). */
static inline int world_venator_charged(const WorldAgent* a) {
    return a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == 27610u;
}

/** Charged venator bow on NPC i in multi-way combat (wiki Venator bow): the arrow bounces onto the active NPCs this agent may attack
    near the target by the shared bounce rules (osrs_venator_resolve_chain), every hit rolling its own accuracy, the bounces at two
    thirds of the max hit (osrs_venator_roll_chain_damage), each landing a tick after the one before (as colosseum), with xp, hero
    points and retaliation per hit; the arrow drops under the first target. */
static inline void world_venator_npc(World* w, uint32_t agent, uint32_t i, WorldStyle style, WorldRoll roll, uint16_t fired, int distance) {
    WorldAgent* a = &w->agents[agent];
    const WorldNpc* n = &w->npcs[i];
    const OsrsRangedObj* weapon = world_ranged_weapon(a);
    OsrsVenatorMonster cand[WORLD_VENATOR_CANDIDATES];
    int count = 0;
    for (uint32_t idx = 0; idx < w->active_npc_count; idx++) {
        uint32_t j = w->active_npc_list[idx];
        const WorldNpc* m = &w->npcs[j];
        const WorldNpcCombat* c = &w->combat.npc[j];
        int reach = OSRS_VENATOR_BOUNCE_RADIUS + n->size + m->size;
        if (j == i || m->plane != n->plane || abs(m->x - n->x) > reach || abs(m->y - n->y) > reach || !world_npc_targetable(m) ||
            c->def == WORLD_NONE16 || !OSRS_NPC_DEFS[c->def].attack_op || !world_can_attack_npc(w, agent, j))
            continue;
        if (count == WORLD_VENATOR_CANDIDATES) world_abort("venator bounce candidates past WORLD_VENATOR_CANDIDATES");
        cand[count++] = osrs_venator_monster((int)j, m->x, m->y, m->size, OSRS_VENATOR_MONSTER_ALIVE);
    }
    OsrsVenatorChain chain = osrs_venator_resolve_chain(osrs_venator_monster((int)i, n->x, n->y, n->size, OSRS_VENATOR_MONSTER_ALIVE), cand, count);
    int def[OSRS_VENATOR_MAX_CHAIN_HITS], hp[OSRS_VENATOR_MAX_CHAIN_HITS], idle[OSRS_VENATOR_MAX_CHAIN_HITS];
    for (int k = 0; k < (int)chain.length; k++) {
        uint32_t j = (uint32_t)chain.hits[k].slot;
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, j);
        def[k] = world_npc_def_roll(w, j, nc, ATTACK_STYLE_RANGED, roll.type);
        hp[k] = world_npc_hp(w, j), idle[k] = world_npc_regen_idle(&w->combat.npc[j]);
    }
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    OsrsVenatorDamageResult r = osrs_venator_roll_chain_damage(&chain, def, roll.att_roll, roll.max_hit, &st);
    uint32_t land = world_ranged_land(w, weapon, ITEM_NONE, 0, distance, 1);
    world_combat_event_landing(w, agent, WORLD_ENTITY_NPC | i, WORLD_SWING_RANGED, fired, world_stance_slot(a), land);
    uint16_t drop = world_ranged_spend(w, agent, weapon);
    int capped[OSRS_VENATOR_MAX_CHAIN_HITS];
    for (int k = 0; k < (int)chain.length; k++) {
        uint32_t j = (uint32_t)chain.hits[k].slot;
        for (int e = 0; e < k; e++) hp[k] -= chain.hits[e].slot == (int)j ? capped[e] : 0;
        uint16_t tid = world_npc_def_id(w, j);
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, j);
        if (world_npc_is_zogre(tid)) r.hits[k].damage /= 4;
        else if (tid == WORLD_NPC_CORPOREAL_BEAST) r.hits[k].damage /= 2;
        if (world_npc_damage_blocked(w, agent, j, ATTACK_STYLE_RANGED, 0)) r.hits[k].damage = 0;
        r.hits[k].damage = world_boss_dispatch_modify_hit(w, agent, j, ATTACK_STYLE_RANGED, r.hits[k].damage, roll.max_hit, k);
        capped[k] = r.hits[k].damage < hp[k] ? r.hits[k].damage : hp[k];
        world_ranged_xp(w, agent, style.stance, capped[k], (uint32_t)(1000 + nc->xp_bonus_tenths));
        world_out_hit(w, agent, WORLD_HIT_NPC, j, land + (uint32_t)k, r.hits[k].damage)->drop = k ? OSRS_OBJ_NONE : drop;
        int vmax = k == 0 ? roll.max_hit : roll.max_hit * 2 / 3;
        world_out_hit_mark_max(w, agent, r.hits[k].damage > 0 && r.hits[k].damage == vmax);
        world_toxin_hit_npc_ex(w, agent, j, r.hits[k].damage, world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_TOXIN + (uint32_t)k), 24), 1);
        world_npc_engaged(w, agent, j, idle[k], land + (uint32_t)k);
    }
}

/** Ranged attack on NPC i (OpenRune PvNCombat.attackRanged): the attack clock (before the ammo check, as OpenRune), the ammo check
    (a refusal ends the interaction), the roll against the NPC's ranged Defence of the ammo's class with the twisted bow's effect,
    a chinchompa's area throw, a special or the normal arrows (world_ranged_shot), xp at the roll, the ammo spent per arrow, the hits
    landing after the hit delay with the dropped ammo, a ruby bolt's hitpoint cost, retaliation then, re-op unless the last thrown
    weapon left the hand ("That was your last one!"). */
static inline void world_ranged_npc(World* w, uint32_t agent, const WorldTarget* t, WorldStyle style, const WorldWorn* worn, OsrsSpecKind spec) {
    WorldAgent* a = &w->agents[agent];
    uint32_t i = t->handle;
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcCombat* nc = world_npc_combat_stats(w, i);
    const OsrsRangedObj* weapon = world_ranged_weapon(a);
    uint32_t speed = world_consume_speed_cut(a, world_attack_speed(worn, style));
    if (__builtin_expect(w->nex_moons != NULL, 0)) speed += world_nex_moons_attack_delay_extra(w, agent);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) speed += world_dt2_nm_attack_delay_extra(w, agent);
    if (!osrs_spec_kind_is_instant(spec)) w_set_action_delay(w, agent, speed);
    uint16_t fired = world_ranged_ammo(w, agent, weapon);
    if (fired == OSRS_OBJ_NONE) {
        world_attack_stop(w, agent);
        return;
    }
    int item = world_item(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
    uint32_t arrows = world_ranged_arrows(item, spec, a->worn.count[OSRS_WEARPOS_QUIVER]);
    if (!world_ranged_arrows_held(w, agent, weapon, arrows)) return;
    int distance = encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size);
    int ss_style = world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND) == WGF_ECLIPSE_ATLATL ? ATTACK_STYLE_MELEE : ATTACK_STYLE_RANGED;
    WorldGearBoost boost = world_slayer_salve_for_npc(w, a, i, c->def, ss_style);
    WorldGearRollMod gm = world_gear_ranged_mod_ex(w, a, worn->b, style.stance, world_ranged_self_fired(weapon), c->def, 1, i, boost);
    WorldRoll base_roll = {gm.att_roll, gm.max_hit,
                           weapon->kind == OSRS_RANGED_THROWN ? WORLD_RANGED_DEF_LIGHT : weapon->kind == OSRS_RANGED_BOW ? WORLD_RANGED_DEF_STANDARD : WORLD_RANGED_DEF_HEAVY};
    int mag_lvl = world_npc_magic_level(c, nc);
    int tbow_cap = world_boss_owned_kind(w, i) == WBOSS_COX ? 350 : 250;
    WorldRoll roll = world_ranged_effects_cap(item, base_roll, mag_lvl, nc->att_bonus_magic, tbow_cap);
    int venator = world_venator_charged(a);
    world_charge_ranged(w, agent);
    if (weapon->kind == OSRS_RANGED_CHINCHOMPA) {
        world_chinchompa_npc(w, agent, i, style, world_chinchompa_fuse(roll, style.stance, distance), fired, distance);
    } else if (venator && (world_area_at(w, n->x, n->y, n->plane) & OSRS_WORLD_AREA_MULTI)) {
        world_venator_npc(w, agent, i, style, roll, fired, distance);
    } else {
        uint16_t hp = world_npc_hp(w, i);
        int idle = world_npc_regen_idle(c);
        int in_multi = (world_area_at(w, n->x, n->y, n->plane) & OSRS_WORLD_AREA_MULTI) != 0;
        int def_lvl = world_npc_def_level(c, nc);
        WorldShotTarget target = {world_npc_def_roll(w, i, nc, ATTACK_STYLE_RANGED, roll.type), def_lvl, mag_lvl, world_npc_ranged_bonus(nc, roll.type),
                                  hp, 1, c->def, c->burn_remaining, c->last_combat == 0, in_multi, world_npc_is_demon_def(c->def)};
        uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
        WorldShot s = world_ranged_shot(a, weapon, item, spec, arrows, roll, &target, &st);
        world_karil_extra_hit(a, spec, &s.r, &st);
        int eclipse_burn = spec == OSRS_SPEC_NONE && s.r.landed &&
                           world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND) == WGF_ECLIPSE_ATLATL &&
                           world_gear_eclipse_moon_armour(a) && encounter_rand_int(&st, 5) == 0;
        if (spec != OSRS_SPEC_NONE) {
            world_spec_spend_kind(w, agent, &s.r, spec, speed);
            world_spec_restore(a, &s.r);
            if (spec == OSRS_SPEC_ECLIPSE && s.r.landed) c->burn_remaining = 0;
        }
        if (s.bolt.heal > 0) world_gear_agent_heal(a, s.bolt.heal, 0);
        uint16_t tid = world_npc_def_id(w, i);
        if (world_npc_is_zogre(tid) && !world_obj_is_brutal(fired)) {
            for (int k = 0; k < s.r.num_hits; k++) s.r.damage[k] /= 4;
        } else if (tid == WORLD_NPC_CORPOREAL_BEAST && !(s.bolt.proc_triggered && world_gear_row(fired)->family == WGF_RUBY_BOLTS_E)) {
            for (int k = 0; k < s.r.num_hits; k++) s.r.damage[k] /= 2;
        }
        world_npc_modify_spec_hits(w, agent, i, ATTACK_STYLE_RANGED, roll.max_hit, &s.r);
        int capped = s.r.total_damage < hp ? s.r.total_damage : hp;
        world_ranged_xp(w, agent, style.stance, capped, (uint32_t)(1000 + nc->xp_bonus_tenths));
        world_toxin_hit_npc_ex(w, agent, i, s.r.total_damage, world_toxin_roll(w, agent), !world_ranged_self_fired(weapon));
        uint32_t land = world_ranged_land(w, weapon, item, 0, distance, 1);
        world_combat_event_landing(w, agent, WORLD_ENTITY_NPC | i, spec != OSRS_SPEC_NONE ? WORLD_SWING_SPEC : WORLD_SWING_RANGED, fired,
                                   world_stance_slot(a), land);
        int rmax = spec != OSRS_SPEC_NONE ? world_spec_max_hit(spec, roll.max_hit) : roll.max_hit;
        for (int k = 0; k < s.r.num_hits; k++) {
            uint32_t hland = world_ranged_land(w, weapon, item, k, distance, 1);
            WorldHitOut* out = world_out_hit(w, agent, WORLD_HIT_NPC, i, hland, s.r.damage[k]);
            world_out_hit_mark_max(w, agent, s.r.damage[k] > 0 && s.r.damage[k] == rmax);
            if (k < (int)arrows || spec == OSRS_SPEC_DUALITY) out->drop = world_ranged_spend(w, agent, weapon);
            if (k == 0) {
                if (s.r.burn > 0) out->burn = (uint8_t)(s.r.burn > 255 ? 255 : s.r.burn);
                if (eclipse_burn) out->flags |= WORLD_HIT_F_ECLIPSE_BURN;
                world_shot_carry(out, &s);
            }
        }
        if (s.r.def_drain || s.r.magic_drain || s.bolt.magic_drain)
            world_npc_apply_drains(w, i, s.r.def_drain, 0, s.r.magic_drain + s.bolt.magic_drain);
        a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(a->p.current[OSRS_SKILL_HITPOINTS] - s.bolt.attacker_hp_cost);
        world_npc_engaged(w, agent, i, idle, land);
        if (in_multi && ((s.r.flags & OSRS_SPEC_F_SPLASH_MULTI) || ((s.r.flags & OSRS_SPEC_F_CHAINHIT) && s.r.landed))) {
            int cap = (s.r.flags & OSRS_SPEC_F_CHAINHIT) ? 5 : 9;
            uint32_t who[9];
            int cnt = world_aoe_npcs(w, agent, i, cap, WORLD_AOE_CHINCHOMPA, who);
            int smax = (s.r.flags & OSRS_SPEC_F_CHAINHIT) ? roll.max_hit : roll.max_hit * 4 / 5;
            for (int k = 1; k < cnt; k++) {
                uint32_t j = who[k];
                WorldNpcCombat* cj = &w->combat.npc[j];
                const OsrsNpcCombat* ncj = world_npc_combat_stats(w, j);
                uint16_t hpj = world_npc_hp(w, j);
                int idlej = world_npc_regen_idle(cj);
                int hitj = 0;
                int drj = world_npc_def_roll(w, j, ncj, ATTACK_STYLE_RANGED, roll.type);
                int dmgj = encounter_npc_roll_attack_ex(roll.att_roll, drj, smax, 0, &st, &hitj);
                if (world_npc_damage_blocked(w, agent, j, ATTACK_STYLE_RANGED, 0)) dmgj = 0;
                dmgj = world_boss_dispatch_modify_hit(w, agent, j, ATTACK_STYLE_RANGED, dmgj, smax, k);
                int cj_cap = dmgj < hpj ? dmgj : hpj;
                world_ranged_xp(w, agent, style.stance, cj_cap, (uint32_t)(1000 + ncj->xp_bonus_tenths));
                world_out_hit(w, agent, WORLD_HIT_NPC, j, land + (uint32_t)((s.r.flags & OSRS_SPEC_F_CHAINHIT) ? k : 0), dmgj);
                world_npc_engaged(w, agent, j, idlej, land);
            }
        }
    }
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_NPC, i);
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) {
        world_spec_bar_check(a);
        world_attack_stop(w, agent);
        return;
    }
    w_reop(w, agent, t, t->op);
}

/** Powered staff attack on NPC i (Trident of the seas/swamp, Sanguinesti, Tumeken's shadow, Thammaron's/Accursed sceptre, Eye of Ayak). */
static inline void world_powered_npc(World* w, uint32_t agent, uint32_t i, WorldStyle style, const WorldWorn* worn) {
    WorldAgent* a = &w->agents[agent];
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcCombat* nc = world_npc_combat_stats(w, i);
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    int item = world_item(wpn);
    uint16_t hp = world_npc_hp(w, i);
    int idle = world_npc_regen_idle(c);
    w_set_action_delay(w, agent, world_consume_speed_cut(a, world_attack_speed(worn, style)));
    if (world_powered_staff(a)) world_charge_spend_worn(&a->worn, OSRS_WEARPOS_RIGHT_HAND, 1);
    int level = a->p.current[OSRS_SKILL_MAGIC];
    int shadow_mult = item == ITEM_TUMEKENS_SHADOW ? (world_boss_owned_kind(w, i) == WBOSS_TOA ? 4 : OSRS_TUMEKENS_SHADOW_MULTIPLIER) : 1;
    int att_roll = world_magic_att_roll(a, style.stance, worn->b[OSRS_OBJ_BONUS_ATTACK_MAGIC] * shadow_mult);
    int def_roll = world_npc_def_roll(w, i, nc, ATTACK_STYLE_MAGIC, 0);
    int amulet_pct = world_gear_magic_amulet_pct(a, c->def);
    int damage_tenths = world_gear_magic_dmg_tenths(a, worn->b[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS], 0, 0, shadow_mult, amulet_pct);
    int extra_base = world_gear_extra_powered_base(wpn, level, NULL);
    int base = extra_base > 0 ? extra_base
             : item == ITEM_NONE ? osrs_trident_of_the_seas_base_damage(level)
                                 : osrs_powered_staff_base_damage((uint16_t)item, level);
    int max_hit = base * (1000 + damage_tenths) / 1000;
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    int dbl = 0;
    world_gear_magic_mod(w, a, c->def, 1, i, 0, 0, 0xFF, 0, amulet_pct, &att_roll, &max_hit, &def_roll, &dbl, &st, NULL);
    if (!amulet_pct) world_gear_apply_slayer_salve(world_slayer_mask_boost(w, a, i, c->def, ATTACK_STYLE_MAGIC), &att_roll, &max_hit);
    int hit = 0, damage = 0;
    if (dbl) {
        hit = encounter_roll_hit_chance_double(&st, att_roll, def_roll);
        if (hit) damage = encounter_rand_int(&st, max_hit + 1);
    } else {
        damage = encounter_npc_roll_attack_ex(att_roll, def_roll, max_hit, 0, &st, &hit);
    }
    world_gear_confliction_after(a, i, dbl, hit);
    if (hit && item == ITEM_SANGUINESTI_STAFF && encounter_rand_int(&st, OSRS_SANGUINESTI_LEECH_CHANCE) == 0) {
        damage += OSRS_SANGUINESTI_LEECH_DAMAGE;
        int now = a->p.current[OSRS_SKILL_HITPOINTS], top = a->p.base[OSRS_SKILL_HITPOINTS];
        if (now < top) a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(now + damage / 2 < top ? now + damage / 2 : top);
    }
    if (world_npc_is_zogre(world_npc_def_id(w, i))) damage /= 4;
    if (world_npc_damage_blocked(w, agent, i, ATTACK_STYLE_MAGIC, 0)) damage = 0;
    damage = world_boss_dispatch_modify_hit(w, agent, i, ATTACK_STYLE_MAGIC, damage, max_hit, 0);
    int capped = damage < hp ? damage : hp;
    uint32_t mult = (uint32_t)(1000 + nc->xp_bonus_tenths);
    int longrange = style.stance == FIGHT_STYLE_LONGRANGE;
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, (uint32_t)capped * (longrange ? 10u : 20u) * mult / 1000u);
    if (longrange) w_stat_advance(w, agent, OSRS_SKILL_DEFENCE, (uint32_t)capped * 10u * mult / 1000u);
    if (capped) w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, (uint32_t)capped * 133u * mult / 10000u);
    int dist = encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size);
    uint32_t land = world_magic_weapon_land(w, wpn, dist, 1);
    world_combat_event_landing(w, agent, WORLD_ENTITY_NPC | i, WORLD_SWING_WEAPON, 0, world_stance_slot(a), land);
    world_out_hit(w, agent, WORLD_HIT_NPC, i, land, damage);
    world_out_hit_mark_max(w, agent, damage > 0 && damage == max_hit);
    world_toxin_hit_npc(w, agent, i, damage, world_toxin_roll(w, agent));
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_NPC, i);
    world_npc_engaged(w, agent, i, idle, land);
}

typedef struct {
    int damage[3], hit[3], max_hit[3];
    int count, verac;
} WorldMeleeHits;

/** Normal swings share a roll stream through the weapon's speed proc. Apply target mitigation before rolling healing effects. */
static inline WorldMeleeHits world_roll_melee(World* w, uint32_t agent, const WorldGearRow* wr, const WorldGearRollMod* gm,
                                              int def_roll, int target_size, uint32_t speed, uint32_t* st) {
    WorldAgent* a = &w->agents[agent];
    WorldGearFamily wfam = (WorldGearFamily)wr->family;
    WorldMeleeHits m = {.max_hit = {gm->max_hit}, .count = 1};
    if (world_gear_verac_set(a) && encounter_rand_int(st, 4) == 0) {
        m.verac = m.hit[0] = 1;
        m.damage[0] = 1 + encounter_rand_int(st, gm->max_hit + 1);
        m.max_hit[0]++;
    } else if (wfam == WGF_SCYTHE_OF_VITUR && target_size > 1) {
        m.count = target_size >= 3 ? 3 : 2;
        for (int k = 0; k < m.count; k++) {
            m.max_hit[k] = gm->max_hit / (1 << k);
            m.damage[k] = encounter_npc_roll_attack_ex(gm->att_roll, def_roll, m.max_hit[k], 0, st, &m.hit[k]);
        }
    } else if (wfam == WGF_DUAL_MACUAHUITL || (wr->flags & WGF_F_TWO_HIT)) {
        m.count = 2;
        m.max_hit[0] = gm->max_hit / 2;
        m.max_hit[1] = gm->max_hit - m.max_hit[0];
        m.damage[0] = encounter_npc_roll_attack_ex(gm->att_roll, def_roll, m.max_hit[0], 0, st, &m.hit[0]);
        if (wfam != WGF_DUAL_MACUAHUITL || m.hit[0])
            m.damage[1] = encounter_npc_roll_attack_ex(gm->att_roll, def_roll, m.max_hit[1], 0, st, &m.hit[1]);
    } else {
        if (gm->double_acc) m.hit[0] = encounter_roll_hit_chance_double(st, gm->att_roll, def_roll);
        else m.damage[0] = encounter_npc_roll_attack_ex(gm->att_roll, def_roll, gm->max_hit, 0, st, &m.hit[0]);
        if (m.hit[0] && (gm->double_acc || gm->min_hit > 0))
            m.damage[0] = gm->min_hit + encounter_rand_int(st, gm->max_hit > gm->min_hit ? gm->max_hit - gm->min_hit + 1 : 1);
    }
    if (wfam == WGF_NOXIOUS_HALBERD) a->c.q->next_dmg_bonus = 0;
    if (wfam == WGF_SOULREAPER_AXE) world_soul_attacked(a, 0);
    if (wfam == WGF_DUAL_MACUAHUITL && world_gear_blood_moon_armour(a)) {
        int cut = 0;
        for (int k = 0; k < m.count && m.hit[k] && !cut; k++) cut = encounter_rand_int(st, 100) < 33;
        if (cut && speed > 1u) speed--;
    } else if (wfam == WGF_BLUE_MOON_SPEAR && world_gear_blue_moon_armour(a) && m.hit[0] && encounter_rand_int(st, 5) == 0) {
        if (speed > 1u) speed--;
    }
    if (__builtin_expect(w->nex_moons != NULL, 0)) speed += world_nex_moons_attack_delay_extra(w, agent);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) speed += world_dt2_nm_attack_delay_extra(w, agent);
    w_set_action_delay(w, agent, speed);
    return m;
}

static inline void world_queue_melee(World* w, uint32_t agent, WorldHitTarget type, uint32_t target, uint32_t land,
                                     const WorldMeleeHits* m, uint32_t* st) {
    WorldAgent* a = &w->agents[agent];
    int smite = type == WORLD_HIT_PLAYER && (a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE));
    int blood_fury = world_gear_fam(a, OSRS_WEARPOS_FRONT) == WGF_AMULET_OF_BLOOD_FURY;
    int guthan = world_gear_guthan_set(a);
    uint32_t bf_hits = 0;
    for (int k = 0; k < m->count; k++) {
        WorldHitOut* out = world_out_hit(w, agent, type, target, land, m->damage[k]);
        world_out_hit_mark_max(w, agent, m->damage[k] > 0 && m->damage[k] == m->max_hit[k]);
        if (smite) out->flags |= WORLD_HIT_F_SMITE;
        if (blood_fury && m->hit[k]) bf_hits++;
        if (blood_fury && m->damage[k] > 0 && encounter_rand_int(st, 5) == 0) out->flags |= WORLD_HIT_F_BLOOD_FURY;
        if (k == 0 && guthan && m->damage[0] > 0 && encounter_rand_int(st, 4) == 0)
            out->flags |= world_gear_fam(a, OSRS_WEARPOS_FRONT) == WGF_AMULET_OF_THE_DAMNED ? WORLD_HIT_F_GUTHAN_DAMNED : WORLD_HIT_F_GUTHAN;
    }
    if (bf_hits) world_charge_blood_fury(w, agent, bf_hits);
}

/** Melee/ranged/magic-spec attack on NPC i. */
static inline void world_attack_npc(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    uint32_t i = t->handle;
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldStyle style = world_style(a);
    if (!world_style_attacks(a, style) || !world_npc_attack_ok(w, agent, i)) {
        world_attack_stop(w, agent);
        return;
    }
    int gmaul_hits;
    OsrsSpecKind spec = world_attack_spec(a, w->tick, i, &gmaul_hits);
    if (a->action_delay > w->tick && !osrs_spec_kind_is_instant(spec)) {
        w_reop(w, agent, t, t->op);
        return;
    }
    if (__builtin_expect(w->minigames_bis != NULL, 0) && world_minigames_bis_try_god_spell(w, agent, i)) {
        w_reop(w, agent, t, t->op);
        return;
    }
    WorldWorn worn = world_worn(a);
    if (world_spec_on(a) && world_obj_is_rod_of_ivandis(a->c.spec_obj)) {
        a->c.spec_obj = OSRS_OBJ_NONE;
        uint16_t nid = world_npc_type(w, i);
        uint16_t held = (nid >= WORLD_NPC_VAMP_JUVE_FIRST && nid <= WORLD_NPC_VAMP_JUVE_LAST) ? WORLD_NPC_VAMP_JUVE_HELD
                      : (nid >= WORLD_NPC_VAMP_JUV_FIRST && nid <= WORLD_NPC_VAMP_JUV_LAST)   ? WORLD_NPC_VAMP_JUV_HELD
                                                                                              : 0;
        if (!held || world_npc_hp(w, i) * 2 >= OSRS_NPC_DEFS[c->def].hp) {
            w_message(w, agent, WORLD_MSG_CANT_NOW);
            world_attack_stop(w, agent);
            return;
        }
        a->p.special_energy -= 10;
        uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
        if (wpn < WORLD_OBJ_ROD_IVANDIS_1) {
            a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = (uint16_t)(wpn + 1);
        } else {
            a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
            if (osrs_obj_inv_free_slots(&a->inv)) w_inv_add(w, agent, WORLD_OBJ_ROD_IVANDIS_DUST, 1);
        }
        a->worn.rev = osrs_rev_next(a->worn.rev);
        world_spec_bar_check(a);
        world_npc_change_type(w, i, held, 50);
        c->frozen_until = w->tick + 50;
        w->npcs[i].flags |= WORLD_NPC_FROZEN;
        c->action_clock = w->tick + 50;
        c->retal_tick = 0;
        w_set_action_delay(w, agent, world_attack_speed(&worn, style));
        world_attack_stop(w, agent);
        return;
    }
    if (osrs_spec_kind_is_magic(spec)) {
        world_magic_spec_npc(w, agent, i, spec, style, &worn);
        w_reop(w, agent, t, t->op);
        return;
    }
    if (style.type == WORLD_TYPE_RANGED) {
        world_ranged_npc(w, agent, t, style, &worn, spec);
        return;
    }
    if (style.type == WORLD_TYPE_MAGIC) {
        world_powered_npc(w, agent, i, style, &worn);
        w_reop(w, agent, t, t->op);
        return;
    }
    if (world_npc_is_flying_armadyl(world_npc_def_id(w, i)) ||
        (world_npc_is_zulrah(world_npc_def_id(w, i)) && !world_can_melee_zulrah(a))) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        world_attack_stop(w, agent);
        return;
    }
    if (gmaul_hits > 0) {
        world_gmaul_fire_prepared(w, agent, spec, WORLD_TARGET_NPC, i, gmaul_hits);
        w_reop(w, agent, t, t->op);
        return;
    }
    uint16_t hp = world_npc_hp(w, i);
    int idle = world_npc_regen_idle(c);
    world_combat_event(w, WORLD_EVENT_ATTACK, agent, WORLD_ENTITY_NPC | i, 0, spec != OSRS_SPEC_NONE ? WORLD_SWING_SPEC : WORLD_SWING_WEAPON,
                       (uint32_t)(spec != OSRS_SPEC_NONE ? world_spec_item(a->c.spec_obj) : ITEM_NONE), world_stance_slot(a));
    world_charge_melee(w, agent);
    if (spec != OSRS_SPEC_NONE) {
        world_spec_npc(w, agent, i, spec, style, &worn, hp);
    } else {
        const WorldNpc* n = &w->npcs[i];
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, i);
        uint32_t speed = world_consume_speed_cut(a, world_attack_speed(&worn, style));
        WorldGearBoost boost = world_slayer_salve_for_npc(w, a, i, c->def, ATTACK_STYLE_MELEE);
        WorldGearRollMod gm = world_gear_melee_mod_ex(w, a, worn.b, style.stance, style.type, c->def, n->size, 0, 1, i, boost);
        const WorldGearRow* wr = world_gear_row(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
        WorldGearFamily wfam = (WorldGearFamily)wr->family;
        int def_roll = world_npc_def_roll(w, i, nc, ATTACK_STYLE_MELEE, style.type);
        uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
        WorldMeleeHits m = world_roll_melee(w, agent, wr, &gm, def_roll, n->size, speed, &st);
        if ((wfam == WGF_KERIS || wfam == WGF_KERIS_BREACHING || wfam == WGF_KERIS_AMASCUT) && m.hit[0] &&
            (world_npc_def_extra_attrs(c->def) & WORLD_NPC_ATTR_KALPHITE) && encounter_rand_int(&st, 51) == 0)
            m.damage[0] *= 3;
        if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WORLD_OBJ_GADDERHAMMER && (world_npc_def_flags(c->def) & OSRS_NPC_SHADE))
            m.damage[0] = world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_COMBAT + 1), 20) == 0 ? m.damage[0] * 2 : m.damage[0] * 5 / 4;
        uint16_t tid = world_npc_def_id(w, i);
        int total = 0;
        int blocked = world_npc_damage_blocked(w, agent, i, ATTACK_STYLE_MELEE, 0);
        for (int k = 0; k < m.count; k++) {
            if (world_npc_is_zogre(tid)) m.damage[k] /= 4;
            else if (tid == WORLD_NPC_CORPOREAL_BEAST && !world_corp_full_melee(a, style.type)) m.damage[k] /= 2;
            if (blocked) m.damage[k] = 0;
            m.damage[k] = world_boss_dispatch_modify_hit(w, agent, i, ATTACK_STYLE_MELEE, m.damage[k], gm.max_hit, k);
            total += m.damage[k];
        }
        int capped = total < hp ? total : hp;
        world_melee_xp(w, agent, style.stance, capped, (uint32_t)(1000 + nc->xp_bonus_tenths));
        world_queue_melee(w, agent, WORLD_HIT_NPC, i, w->tick + 1, &m, &st);
        world_toxin_hit_npc(w, agent, i, total, world_toxin_roll(w, agent));
        world_gmaul_record_attack(a, w->tick, WORLD_TARGET_NPC, i);
    }
    world_npc_engaged(w, agent, i, idle, w->tick + 1);
    w_reop(w, agent, t, t->op);
}

/* ---- combat spells (wiki Combat spells, Autocast; OpenRune SpellAttackManager, MagicRuneManager) ---- */

/** The wielded staff supplies unlimited rune (SKILL_RUNE_STAVES). */
static inline int world_staff_supplies(const World* w, uint32_t agent, uint16_t rune) {
    uint16_t staff = w->agents[agent].worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    uint32_t lo = 0, hi = sizeof(SKILL_RUNE_STAVES) / sizeof(SKILL_RUNE_STAVES[0]);
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (SKILL_RUNE_STAVES[mid].obj < staff) lo = mid + 1;
        else hi = mid;
    }
    if (lo == sizeof(SKILL_RUNE_STAVES) / sizeof(SKILL_RUNE_STAVES[0]) || SKILL_RUNE_STAVES[lo].obj != staff) return 0;
    return SKILL_RUNE_STAVES[lo].rune_a == rune || SKILL_RUNE_STAVES[lo].rune_b == rune;
}

/** Every input of spell row is held or supplied by the staff. */
static inline int world_runes_held(const World* w, uint32_t agent, const SkillRow* row) {
    for (int i = 0; i < row->in_count; i++) {
        const SkillIo* io = &SKILL_IO[row->io_first + i];
        if (w_inv_count(w, agent, io->obj) < io->qty_min && !world_staff_supplies(w, agent, io->obj)) return 0;
    }
    return 1;
}

static inline void world_runes_del(World* w, uint32_t agent, const SkillRow* row) {
    for (int i = 0; i < row->in_count; i++) {
        const SkillIo* io = &SKILL_IO[row->io_first + i];
        if (!world_staff_supplies(w, agent, io->obj)) w_inv_del(w, agent, io->obj, io->qty_min);
    }
}

/** Base max hit of a standard combat spell of tier at Magic level magic: the max hit of the highest-level spell of the tier the level unlocks
    (wiki Wind Strike, Project Rebalance 29 May 2024). */
static inline int world_spell_max(int magic, uint8_t tier) {
    int best = 0;
    for (int k = 0; k < SKILL_BOOK_COUNTS[SKILL_BOOK_STANDARD]; k++) {
        uint16_t r = SKILL_BOOKS[SKILL_BOOK_STANDARD][k];
        if (r == SKILL_NONE16 || SKILL_ROWS[r].level > magic) continue;
        const SkillSpell* sp = &SKILL_SPELL[SKILL_ROWS[r].aux];
        if (sp->type == SKILL_SPELL_COMBAT && sp->tier == tier && sp->max_hit > best) best = sp->max_hit;
    }
    return best;
}

/** A combat spell cast: its SKILL_ROWS row, base max hit (world_spell_max, an Ancient Magicks spell's own), xp of a hit before the
    damage xp and of a splash, cast speed, the ticks a curse spell's hit freezes, its OsrsAncientSpell and its SkillSpellElement
    (SKILL_NONE8 none), and its WorldCastMode. */
typedef struct {
    uint32_t row, xp_tenths, splash_tenths, speed, freeze;
    int base_max;
    uint8_t ancient, element, mode;
} WorldSpellCast;

/** Xp in tenths of one target of a cast with multiplier mult_milli: cast_xp plus, per damage (capped by the target's hitpoints), 2 Magic, or
    1.33 Magic and 1 Defence on a defensive autocast, and 1.33 Hitpoints (wiki Combat Options, Autocast). */
static inline void world_spell_xp(World* w, uint32_t agent, const WorldSpellCast* s, uint32_t cast_xp, int damage, uint32_t mult_milli) {
    uint32_t d = (uint32_t)damage;
    int defensive = s->mode == WORLD_CAST_DEFENSIVE;
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, cast_xp + (defensive ? d * 133u * mult_milli / 10000u : d * 20u * mult_milli / 1000u));
    if (!d) return;
    if (defensive) w_stat_advance(w, agent, OSRS_SKILL_DEFENCE, d * 10u * mult_milli / 1000u);
    w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, d * 133u * mult_milli / 10000u);
}

/** What a spell that hit carries to its landing: the freeze of a curse or an ice spell, the Ancient spell (its effect lands with it,
    OpenRune AncientSpells queues it on the hit delay), a smoke poison with chance 1 in OSRS_ANCIENT_SMOKE_POISON_CHANCE drawn now. */
static inline void world_spell_carry(WorldHitOut* out, const WorldSpellCast* s, uint32_t* st) {
    const OsrsAncientSpellDef* ad = s->ancient != SKILL_NONE8 ? &OSRS_ANCIENT_SPELLS[s->ancient] : NULL;
    out->freeze = (uint8_t)(ad && ad->element == OSRS_ANCIENT_ICE ? ad->effect : s->freeze);
    out->ancient = (uint8_t)(ad ? s->ancient + 1 : 0);
    out->poison = (uint8_t)(ad && ad->element == OSRS_ANCIENT_SMOKE && !encounter_rand_int(st, OSRS_ANCIENT_SMOKE_POISON_CHANCE) ? ad->effect : 0);
}

/** A standard spellbook Strike to Surge cast s on an npc of combat stats nc weak to its element (wiki Elemental weakness):
    adds floor(base_att_roll * weak_pct / 100) to attack roll and floor(base_max * weak_pct / 100) to max hit. */
static inline void world_spell_weakness_ex(const OsrsNpcCombat* nc, const WorldSpellCast* s, int base_att_roll, int* att_roll, int* max_hit) {
    if (!nc->weak_pct || nc->weak_element != s->element || s->ancient != SKILL_NONE8 || SKILL_SPELL[SKILL_ROWS[s->row].aux].tier > SKILL_SURGE_TIER) return;
    *att_roll += base_att_roll * nc->weak_pct / 100;
    *max_hit += s->base_max * nc->weak_pct / 100;
}

static inline void world_spell_weakness(const OsrsNpcCombat* nc, const WorldSpellCast* s, int* att_roll, int* max_hit) {
    world_spell_weakness_ex(nc, s, *att_roll, att_roll, max_hit);
}

static inline void world_roll_spell(OsrsAoeTarget* tg, int count, int ancient, int att_roll, int max_hit, int dbl, uint32_t* st) {
    if (ancient) {
        osrs_aoe_resolve(tg, count, att_roll, max_hit, OSRS_ANCIENT_AOE_TARGETS, OSRS_AOE_ACCURACY_EACH, st, ENCOUNTER_SPELL_NONE, dbl);
    } else if (dbl) {
        tg[0].hit = encounter_roll_hit_chance_double(st, att_roll, tg[0].def_roll);
        tg[0].damage = tg[0].hit ? encounter_rand_int(st, max_hit + 1) : 0;
    } else {
        tg[0].damage = encounter_npc_roll_attack_ex(att_roll, tg[0].def_roll, max_hit, 0, st, &tg[0].hit);
    }
}

/** Magic attack on NPC i (rsmod PvNCombat magic, wiki Combat spells): the attack clock set to the cast speed, world_magic_att_roll against
    the NPC's Magic defence, the max hit raised by the worn magic damage bonus, world_spell_xp at the roll (a splash its splash xp), the
    hit landing after the magic hit delay (wiki Hit delay, +1 on an NPC) with what world_spell_carry carries, retaliation like melee. An
    Ancient Magicks burst or barrage also hits the NPCs world_aoe_npcs takes (osrs_aoe_resolve, each target its own accuracy roll), each
    landing with the target's (OpenRune AncientSpells: the primary projectile's delay) with its damage xp (the cast xp once, OpenRune
    SpellAttackManager.giveCastXp). */
static inline void world_magic_npc(World* w, uint32_t agent, uint32_t i, const WorldSpellCast* s) {
    WorldAgent* a = &w->agents[agent];
    WorldWorn worn = world_worn(a);
    w_set_action_delay(w, agent, world_consume_speed_cut(a, s->speed));
    int att_roll = world_magic_att_roll(a, FIGHT_STYLE_AGGRESSIVE, worn.b[OSRS_OBJ_BONUS_ATTACK_MAGIC]);
    int ancient = s->ancient != SKILL_NONE8;
    int is_demonbane = SKILL_SPELL[SKILL_ROWS[s->row].aux].book == SKILL_BOOK_ARCEUUS;
    int is_standard = !ancient && !is_demonbane;
    if (is_standard) world_charge_tome(w, agent, s->element, s->freeze != 0);
    int amulet_pct = world_gear_magic_amulet_pct(a, w->combat.npc[i].def);
    int total_md = world_gear_magic_dmg_tenths(a, worn.b[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS], is_standard, ancient, 1, amulet_pct);
    int max_hit = s->base_max * (1000 + total_md) / 1000;
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    int dbl = 0;
    uint32_t who[OSRS_ANCIENT_AOE_TARGETS];
    int count = world_aoe_npcs(w, agent, i, ancient && osrs_ancient_multi((OsrsAncientSpell)s->ancient) ? OSRS_ANCIENT_AOE_TARGETS : 1,
                               WORLD_AOE_ANCIENT, who);
    OsrsAoeTarget tg[OSRS_ANCIENT_AOE_TARGETS];
    uint16_t hp[OSRS_ANCIENT_AOE_TARGETS];
    int idle[OSRS_ANCIENT_AOE_TARGETS];
    for (int k = 0; k < count; k++) {
        const WorldNpc* m = &w->npcs[who[k]];
        const WorldNpcCombat* c = &w->combat.npc[who[k]];
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, who[k]);
        tg[k] = (OsrsAoeTarget){.active = 1, .x = m->x, .y = m->y, .size = m->size,
                                .def_roll = world_npc_def_roll(w, who[k], nc, ATTACK_STYLE_MAGIC, 0)};
        hp[k] = world_npc_hp(w, who[k]), idle[k] = world_npc_regen_idle(c);
    }
    int base_att_roll = att_roll;
    world_gear_magic_mod(w, a, w->combat.npc[i].def, 1, i, is_standard, is_demonbane, s->element, s->freeze != 0, amulet_pct,
                         &att_roll, &max_hit, &tg[0].def_roll, &dbl, &st, &base_att_roll);
    if (!amulet_pct) world_gear_apply_slayer_salve(world_slayer_mask_boost(w, a, i, w->combat.npc[i].def, ATTACK_STYLE_MAGIC), &att_roll, &max_hit);
    if (w->combat.npc[i].def != WORLD_NONE16) world_spell_weakness_ex(&OSRS_NPC_COMBAT[w->combat.npc[i].def], s, base_att_roll, &att_roll, &max_hit);
    if (world_gear_ahrim_damned(a) && encounter_rand_int(&st, 4) == 0) max_hit = max_hit * 13 / 10;
    const WorldNpc* n = &w->npcs[i];
    uint32_t land = w->tick + (uint32_t)encounter_magic_hit_delay(encounter_dist_to_npc(a->p.x, a->p.y, n->x, n->y, n->size), 1);
    world_roll_spell(tg, count, ancient, att_roll, max_hit, dbl, &st);
    uint8_t tier = SKILL_SPELL[SKILL_ROWS[s->row].aux].tier;
    if (tier == SKILL_CRUMBLE_UNDEAD_TIER &&
        world_npc_def_id(w, i) == WORLD_NPC_ZOMBIFIED_SPAWN &&
        worn.b[OSRS_OBJ_BONUS_ATTACK_MAGIC] > -64)
        tg[0].hit = 1, tg[0].damage = hp[0];
    if (ancient && OSRS_ANCIENT_SPELLS[s->ancient].element == OSRS_ANCIENT_SHADOW &&
        (world_npc_def_id(w, i) == 5886 || (__builtin_expect(w->dt2_nm != NULL, 0) && world_dt2_nm_is_leviathan(w, i))))
        tg[0].hit = 1;
    world_gear_confliction_after(a, i, dbl, tg[0].hit);
    int twinflame = !ancient && tier >= 1 && tier <= 3 && world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND) == WGF_TWINFLAME_STAFF;
    for (int k = 0; k < count; k++) {
        const WorldNpcCombat* c = &w->combat.npc[who[k]];
        const OsrsNpcCombat* nc = world_npc_combat_stats(w, who[k]);
        if (c->def != WORLD_NONE16) {
            const OsrsNpcDef* bd = &OSRS_NPC_DEFS[c->def];
            if (__builtin_expect((bd->flags & OSRS_NPC_BOSS) != 0, 0) &&
                (bd->npc_id == WORLD_NPC_CALLISTO || bd->npc_id == WORLD_NPC_ARTIO) && !(w->npcs[who[k]].flags & WORLD_NPC_FROZEN) &&
                w->tick >= c->immune_until && worn.b[OSRS_OBJ_BONUS_ATTACK_MAGIC] > 0 &&
                (s->freeze || (ancient && OSRS_ANCIENT_SPELLS[s->ancient].element == OSRS_ANCIENT_ICE)) && !tg[k].hit) {
                tg[k].hit = 1;
                tg[k].damage = encounter_rand_int(&st, max_hit + 1);
            }
        }
        int spell = s->element == SKILL_NONE8 ? 0 : 1 + s->element * 8 + tier;
        int hit = tg[k].hit, hurts = !hit || !world_npc_damage_blocked(w, agent, who[k], ATTACK_STYLE_MAGIC, spell);
        int damage = hurts ? tg[k].damage : 0;
        if (world_npc_is_zogre(world_npc_def_id(w, who[k]))) damage /= 4;
        damage = world_boss_dispatch_modify_hit(w, agent, who[k], ATTACK_STYLE_MAGIC, damage, max_hit, k);
        int echo = twinflame && hit && hurts ? damage * 2 / 5 : 0;
        int total_d = damage + echo;
        int capped = total_d < hp[k] ? total_d : hp[k];
        world_spell_xp(w, agent, s, k ? 0 : hit ? s->xp_tenths : s->splash_tenths, hit ? capped : 0, (uint32_t)(1000 + nc->xp_bonus_tenths));
        world_combat_event_landing(w, agent, WORLD_ENTITY_NPC | who[k], hit ? WORLD_SWING_SPELL : WORLD_SWING_SPLASH, s->row, 0, land);
        WorldHitOut* out = world_out_hit(w, agent, WORLD_HIT_NPC, who[k], land, damage);
        world_out_hit_mark_max(w, agent, damage > 0 && damage == max_hit);
        if (hit && hurts) world_spell_carry(out, s, &st);
        if (echo > 0) world_out_hit(w, agent, WORLD_HIT_NPC, who[k], land, echo);
        world_toxin_hit_npc(w, agent, who[k], total_d, world_toxin_roll(w, agent));
        world_npc_engaged(w, agent, who[k], idle[k], land);
    }
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_NPC, i);
}

/** A blood spell's hit landing heals the caster 25% of the damage rolled up to its base Hitpoints (OpenRune AncientSpellEffects). */
static inline void world_blood_heal(WorldAgent* a, const WorldHitOut* hit) {
    OsrsAncientSpell spell = (OsrsAncientSpell)(hit->ancient - 1);
    if (OSRS_ANCIENT_SPELLS[spell].element != OSRS_ANCIENT_BLOOD || a->c.life != WORLD_LIFE_ALIVE) return;
    int healed = a->p.current[OSRS_SKILL_HITPOINTS] + osrs_ancient_blood_heal(spell, hit->damage);
    a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(healed < a->p.base[OSRS_SKILL_HITPOINTS] ? healed : a->p.base[OSRS_SKILL_HITPOINTS]);
}

/** An Ancient Magicks spell's effect as its hit (damage as rolled, before the hitpoints cap) lands on NPC i for agent (OpenRune
    AncientSpellEffects): world_blood_heal, shadow drains an undrained Attack, smoke poisons (world_toxin_poison_npc). Ice holds through
    the hit's freeze. */
static inline void world_ancient_land(World* w, uint32_t agent, uint32_t i, const WorldHitOut* hit) {
    OsrsAncientSpell spell = (OsrsAncientSpell)(hit->ancient - 1);
    WorldNpcCombat* c = &w->combat.npc[i];
    world_blood_heal(&w->agents[agent], hit);
    if (!c->hp) return;
    int drain = OSRS_ANCIENT_SPELLS[spell].element == OSRS_ANCIENT_SHADOW
                    ? osrs_ancient_shadow_drain(spell, OSRS_NPC_COMBAT[c->def].att_level, world_npc_att_level(c))
                    : 0;
    if (OSRS_ANCIENT_SPELLS[spell].element == OSRS_ANCIENT_SHADOW && world_npc_def_id(w, i) == 5886)
        world_slayer_boss_on_shadow_spell(w, agent, i);
    if (drain) {
        if (world_npc_regen_idle(c)) c->hp_tick = w->tick;
        c->att_drain = (uint16_t)(c->att_drain + drain);
    }
    if (hit->poison) world_toxin_poison_npc(w, i, hit->poison);
}

/* ---- PvP (wiki Wilderness, PJ timer, Skull (status)) ---- */

/** Both in the Wilderness, combat levels within each one's Wilderness level. Single-way (wiki PJ timer): the attacker is
    held to whoever hit it within the window, an attacker under NPC attack may not attack a player outside singles-plus (OpenRune
    PvPCombatScript.canAttack), the target is protected while in an exchange with someone else, and outside singles-plus a
    target under NPC attack is protected. */
static inline int world_can_attack_player_at(const World* w, uint32_t agent, uint32_t aa, int ca, uint32_t target, uint32_t ba, int cb, uint32_t now) {
    const WorldAgent* a = &w->agents[agent];
    const WorldAgent* b = &w->agents[target];
    if (!(aa & OSRS_WORLD_AREA_WILDERNESS) || !(ba & OSRS_WORLD_AREA_WILDERNESS) || b->c.life != WORLD_LIFE_ALIVE) return 0;
    int diff = abs(ca - cb);
    int la = (int)(aa & OSRS_WORLD_AREA_WILDY_LEVEL), lb = (int)(ba & OSRS_WORLD_AREA_WILDY_LEVEL);
    if (diff > la * OSRS_WILDY_COMBAT_RANGE_PER_LEVEL || diff > lb * OSRS_WILDY_COMBAT_RANGE_PER_LEVEL) return 0;
    if ((aa & OSRS_WORLD_AREA_MULTI) && (ba & OSRS_WORLD_AREA_MULTI)) return 1;
    if (world_pvp_restricted(a, target, now)) return 0;
    if (!(aa & OSRS_WORLD_AREA_SINGLES_PLUS) && a->c.pvn_last && a->c.pvn_last + OSRS_PJ_TICKS_NPC > now) return 0;
    if (b->c.pvp_last && b->c.pvp_last + OSRS_WILDY_PJ_TICKS_PVP > now && b->c.pvp_with != agent) return 0;
    if (ba & OSRS_WORLD_AREA_SINGLES_PLUS) return 1;
    return !(b->c.pvn_last && b->c.pvn_last + OSRS_PJ_TICKS_NPC > now);
}

static inline int world_can_attack_player(const World* w, uint32_t agent, uint32_t target) {
    const WorldAgent* a = &w->agents[agent];
    const WorldAgent* b = &w->agents[target];
    return world_can_attack_player_at(w, agent, world_agent_area(w, a), world_combat_level(&a->p), target, world_agent_area(w, b),
                                      world_combat_level(&b->p), w->tick);
}

static inline uint32_t world_pid_index(const World* w, uint32_t agent) {
    for (uint32_t k = 0; k < w->agent_count; k++)
        if (w->pid_order[k] == agent) return k;
    world_abort("agent missing from the PID order");
    return 0;
}

/** Wiki PJ timer, singles-plus: a player attacked while fighting an NPC frees it, and the NPC stops and can neither attack
    nor be attacked for the lock window. The NPC is the one attacking the player within the NPC PJ window, or its target. */
static inline void world_singles_plus_lock(World* w, uint32_t target) {
    WorldAgent* b = &w->agents[target];
    uint32_t npcs[2] = {b->c.pvn_last && b->c.pvn_last + OSRS_PJ_TICKS_NPC > w->tick ? b->c.aggr_npc : WORLD_NONE32,
                        b->ix.kind == WORLD_TARGET_NPC ? b->ix.handle : WORLD_NONE32};
    for (int k = 0; k < 2; k++) {
        if (npcs[k] == WORLD_NONE32) continue;
        w->combat.npc[npcs[k]].lock_until = w->tick + OSRS_WILDY_SINGLES_PLUS_NPC_LOCK_TICKS;
        w->combat.npc[npcs[k]].retal_tick = 0;
        if (w->npcs[npcs[k]].mode == WORLD_NPC_COMBAT) world_npc_disengage(w, npcs[k], WORLD_NPC_WANDER);
        world_npc_combat_activate(w, npcs[k]);
    }
}

/** The attack on target opens (wiki PJ timer, Skull (status)): a single-way singles-plus target's NPC is locked out, the attacker skulls
    unless it retaliates, and both enter combat for their charged gear. */
static inline void world_pvp_open(World* w, uint32_t agent, uint32_t target) {
    WorldAgent* a = &w->agents[agent];
    WorldAgent* b = &w->agents[target];
    uint32_t ba = world_agent_area(w, b);
    if ((ba & OSRS_WORLD_AREA_SINGLES_PLUS) && !(ba & OSRS_WORLD_AREA_MULTI)) world_singles_plus_lock(w, target);
    if (!world_aset_has(&a->c.q->attacked_by, target)) {
        a->c.skull_until = w->tick + OSRS_WILDY_SKULL_TICKS;
        world_aset_add(&b->c.q->attacked_by, agent);
    }
    world_charge_combat(w, agent);
    world_charge_combat(w, target);
}

/** The attack on target whose hit lands on tick land closes: PJ timers both ways, the target retaliates when it lands. */
static inline void world_pvp_close(World* w, uint32_t agent, uint32_t target, uint32_t land) {
    WorldAgent* a = &w->agents[agent];
    WorldAgent* b = &w->agents[target];
    a->c.pvp_last = b->c.pvp_last = w->tick;
    a->c.pvp_with = target, b->c.pvp_with = agent;
    b->c.retal_tick = land > w->tick ? land : w->tick + 1;
    b->c.retal_kind = WORLD_HIT_PLAYER;
    b->c.retal_source = agent;
}

/** A hit on target lands a tick later when the target comes first in PID order (it lands in the target's turn). */
static inline uint32_t world_pvp_pid(const World* w, uint32_t agent, uint32_t target) {
    return world_pid_index(w, target) > world_pid_index(w, agent) ? 0u : 1u;
}

/** Special on a player: the shared roll against the target's Defence, protection prayers at the roll, drains/freeze/effects. */
static inline void world_spec_player(World* w, uint32_t agent, uint32_t target, OsrsSpecKind kind, WorldStyle style, const WorldWorn* worn,
                                     const WorldWorn* bworn, uint32_t land) {
    WorldAgent* a = &w->agents[agent];
    WorldAgent* b = &w->agents[target];
    OsrsSpecAccuracy acc = osrs_spec_kind_accuracy(kind);
    if (acc.attack_type >= 0) style.type = acc.attack_type;
    int def_type = acc.defence_type >= 0 ? acc.defence_type : style.type;
    WorldGearRollMod gm = world_gear_melee_mod(w, a, worn->b, style.stance, style.type, 0, 1, 1, 0, target);
    int def = b->p.current[OSRS_SKILL_DEFENCE];
    OsrsSpecContext ctx = world_melee_spec_context(&a->p);
    ctx.target_def_level = def;
    ctx.target_base_att = b->p.base[OSRS_SKILL_ATTACK];
    ctx.target_base_str = b->p.base[OSRS_SKILL_STRENGTH];
    ctx.target_base_def = b->p.base[OSRS_SKILL_DEFENCE];
    ctx.target_magic_level = b->p.current[OSRS_SKILL_MAGIC];
    ctx.target_size = 1;
    ctx.target_bound_ticks = b->frozen_until > w->tick ? (int)(b->frozen_until - w->tick) : 0;
    ctx.target_in_multi = world_in_multi(w, b);
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    SpecResult r = osrs_resolve_spec_kind(kind, gm.att_roll, gm.max_hit, world_player_def_roll(b, bworn, ATTACK_STYLE_MELEE, def_type), &ctx, &st);
    if (kind == OSRS_SPEC_BEHEAD) world_soul_attacked(a, 1);
    OverheadPrayer over = osrs_prayer_overhead(b->c.prayers_on);
    if (kind == OSRS_SPEC_SARADOMINS_LIGHTNING && over == PRAYER_PROTECT_MAGIC) r.damage[1] = 0;
    int pierce = (r.flags & OSRS_SPEC_F_PIERCE_MELEE) != 0;
    int total = 0;
    for (int k = 0; k < r.num_hits; k++) {
        int hit_style = world_melee_spec_magic_hit(kind, &r, k) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_MELEE;
        if (!(pierce && hit_style == ATTACK_STYLE_MELEE))
            r.damage[k] = osrs_prayer_reduce_damage(r.damage[k], over, hit_style, 1);
        total += r.damage[k];
    }
    int hp = b->p.current[OSRS_SKILL_HITPOINTS];
    world_melee_spec_spend(w, agent, kind, &r, world_attack_speed(worn, style));
    world_melee_xp(w, agent, style.stance, total < hp ? total : hp, world_pvp_xp_milli(&b->p));
    world_toxin_hit_player(w, agent, target, total, world_toxin_roll(w, agent));
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_PLAYER, target);
    world_queue_melee_spec(w, agent, WORLD_HIT_PLAYER, target, land, kind, &r, gm.max_hit);
    if (r.def_drain > 0) b->p.current[OSRS_SKILL_DEFENCE] = (int16_t)(def > r.def_drain ? def - r.def_drain : 0);
    if (r.att_drain > 0) {
        int cur = b->p.current[OSRS_SKILL_ATTACK];
        b->p.current[OSRS_SKILL_ATTACK] = (int16_t)(cur > r.att_drain ? cur - r.att_drain : 0);
    }
    if (r.str_drain > 0) {
        int cur = b->p.current[OSRS_SKILL_STRENGTH];
        b->p.current[OSRS_SKILL_STRENGTH] = (int16_t)(cur > r.str_drain ? cur - r.str_drain : 0);
    }
    if (r.magic_drain > 0) {
        int cur = b->p.current[OSRS_SKILL_MAGIC];
        b->p.current[OSRS_SKILL_MAGIC] = (int16_t)(cur > r.magic_drain ? cur - r.magic_drain : 0);
    }
    if (r.flags & OSRS_SPEC_F_SEVER_PRAYER) {
        uint32_t ov = OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MAGIC) | OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MISSILES) |
                      OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE) | OSRS_PRAYER_BIT(OSRS_PRAYER_RETRIBUTION) |
                      OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION) | OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE);
        b->c.prayers &= ~ov;
        b->c.prayers_on &= ~ov;
        b->p.prayer = PRAYER_NONE;
    }
    if (r.flags & OSRS_SPEC_F_ENERGY_STEAL) {
        int steal = b->p.run_energy / 10;
        b->p.run_energy -= steal;
        a->p.run_energy = a->p.run_energy + steal > OSRS_RUN_ENERGY_FULL ? OSRS_RUN_ENERGY_FULL : a->p.run_energy + steal;
    }
    if (r.flags & OSRS_SPEC_F_SPEAR_IMMUNE) a->c.q->spear_immune_until = w->tick + 8u;
    if (r.flags & OSRS_SPEC_F_LIQUIFY_BOOST) {
        world_gear_skill_boost(&a->p, OSRS_SKILL_ATTACK, r.damage[0]);
        world_gear_skill_boost(&a->p, OSRS_SKILL_STRENGTH, r.damage[0]);
        world_gear_skill_boost(&a->p, OSRS_SKILL_DEFENCE, r.damage[0]);
    }
    if (r.freeze_ticks) world_agent_freeze(w, target, (uint32_t)r.freeze_ticks, agent);
    if (kind == OSRS_SPEC_BREAK_SHACKLES && r.landed) b->frozen_until = 0;
}

/** Magic special attacks on a player (Volatile Immolate, Eldritch Invocate, Accursed Condemn, Eye of Ayak Soul Rend, Purging). */
static inline void world_magic_spec_player(World* w, uint32_t agent, uint32_t target, OsrsSpecKind kind, WorldStyle style, const WorldWorn* worn,
                                           const WorldWorn* bworn, uint32_t land) {
    WorldAgent* a = &w->agents[agent];
    WorldAgent* b = &w->agents[target];
    int level = a->p.current[OSRS_SKILL_MAGIC];
    int att_roll = world_magic_att_roll(a, style.stance, worn->b[OSRS_OBJ_BONUS_ATTACK_MAGIC]);
    int def_roll = world_player_def_roll(b, bworn, ATTACK_STYLE_MAGIC, 0);
    int base = kind == OSRS_SPEC_SCATTER_ASHES ? 30 : world_gear_extra_powered_base(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND], level, NULL);
    if (base <= 0) base = level / 3 - 6;
    if (base < 1) base = 1;
    int total_md = world_gear_magic_dmg_tenths(a, worn->b[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS], 0, 0, 1, 0);
    int max_hit = base * (1000 + total_md) / 1000;
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    int dbl = 0;
    world_gear_magic_mod(w, a, 0, 0, target, 0, 0, 0xFF, 0, 0, &att_roll, &max_hit, &def_roll, &dbl, &st, NULL);
    OsrsSpecContext ctx = {0};
    ctx.target_def_level = b->p.current[OSRS_SKILL_DEFENCE];
    ctx.target_magic_level = b->p.current[OSRS_SKILL_MAGIC];
    ctx.attacker_magic_level = level;
    ctx.magic_dmg_tenths = total_md;
    SpecResult r = osrs_resolve_spec_kind(kind, att_roll, max_hit, def_roll, &ctx, &st);
    world_gear_confliction_after(a, target, dbl, r.landed);
    int damage = osrs_prayer_reduce_damage(r.damage[0], osrs_prayer_overhead(b->c.prayers_on), ATTACK_STYLE_MAGIC, 1);
    int hp = b->p.current[OSRS_SKILL_HITPOINTS];
    world_spec_spend_kind(w, agent, &r, kind, world_consume_speed_cut(a, world_attack_speed(worn, style)));
    if (world_powered_staff(a)) world_charge_spend_worn(&a->worn, OSRS_WEARPOS_RIGHT_HAND, 1);
    uint32_t mult = world_pvp_xp_milli(&b->p);
    int capped = damage < hp ? damage : hp;
    w_stat_advance(w, agent, OSRS_SKILL_MAGIC, (uint32_t)capped * 20u * mult / 1000u);
    if (capped) w_stat_advance(w, agent, OSRS_SKILL_HITPOINTS, (uint32_t)capped * 133u * mult / 10000u);
    world_combat_event_landing(w, agent, target, WORLD_SWING_SPEC, (uint32_t)kind, world_stance_slot(a), land);
    WorldHitOut* out = world_out_hit(w, agent, WORLD_HIT_PLAYER, target, land, damage);
    out->flags |= WORLD_HIT_F_NONMELEE | ((a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE)) ? WORLD_HIT_F_SMITE : 0);
    if (out->tick > w->tick) out->vis_cue = WORLD_CUE_SPECIAL;
    world_out_hit_mark_max(w, agent, damage > 0 && damage == world_spec_max_hit(kind, max_hit));
    world_spec_restore(a, &r);
    if (r.flags & OSRS_SPEC_F_CONDEMN_DRAIN) {
        int d = b->p.current[OSRS_SKILL_DEFENCE], m = b->p.current[OSRS_SKILL_MAGIC];
        b->p.current[OSRS_SKILL_DEFENCE] = (int16_t)(d - b->p.base[OSRS_SKILL_DEFENCE] * 3 / 20 > 0 ? d - b->p.base[OSRS_SKILL_DEFENCE] * 3 / 20 : 0);
        b->p.current[OSRS_SKILL_MAGIC] = (int16_t)(m - b->p.base[OSRS_SKILL_MAGIC] * 3 / 20 > 0 ? m - b->p.base[OSRS_SKILL_MAGIC] * 3 / 20 : 0);
    }
    if (r.magic_def_drain > 0) {
        int m = b->p.current[OSRS_SKILL_MAGIC];
        b->p.current[OSRS_SKILL_MAGIC] = (int16_t)(m > r.magic_def_drain ? m - r.magic_def_drain : 0);
    }
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_PLAYER, target);
}

/** Attack on a player: skull unless retaliating, PJ timers both ways, xp at the roll with the PvP multiplier, the 40% protection
    reduction at the roll, the hit landing in the target's turn after the hit delay. */
static inline void world_attack_player(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    uint32_t target = t->handle;
    WorldAgent* b = &w->agents[target];
    WorldStyle style = world_style(a);
    if (!world_style_attacks_player(a, style) || !world_can_attack_player(w, agent, target)) {
        world_attack_stop(w, agent);
        return;
    }
    int gmaul_hits;
    OsrsSpecKind spec = world_attack_spec(a, w->tick, target, &gmaul_hits);
    if (a->action_delay > w->tick && !osrs_spec_kind_is_instant(spec)) {
        w_reop(w, agent, t, t->op);
        return;
    }
    if (gmaul_hits > 0) {
        world_gmaul_fire_prepared(w, agent, spec, WORLD_TARGET_PLAYER, target, gmaul_hits);
        w_reop(w, agent, t, t->op);
        return;
    }
    WorldWorn worn = world_worn(a), bworn = world_worn(b);
    int magic_spec = osrs_spec_kind_is_magic(spec);
    const OsrsRangedObj* weapon = !magic_spec && style.type == WORLD_TYPE_RANGED ? world_ranged_weapon(a) : NULL;
    uint16_t fired = OSRS_OBJ_NONE;
    uint32_t speed = world_consume_speed_cut(a, world_attack_speed(&worn, style) + (weapon == &WORLD_BLOWPIPE_RANGED)), arrows = 0;
    int item = ITEM_NONE;
    if (weapon) {
        if (!osrs_spec_kind_is_instant(spec)) w_set_action_delay(w, agent, speed);
        fired = world_ranged_ammo(w, agent, weapon);
        if (fired == OSRS_OBJ_NONE) {
            world_attack_stop(w, agent);
            return;
        }
        item = world_item(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
        arrows = world_ranged_arrows(item, spec, a->worn.count[OSRS_WEARPOS_QUIVER]);
        if (!world_ranged_arrows_held(w, agent, weapon, arrows)) return;
    }
    world_pvp_open(w, agent, target);
    int distance = world_cheb(a->p.x, a->p.y, b->p.x, b->p.y);
    uint32_t pid = world_pvp_pid(w, agent, target);
    uint32_t land = (magic_spec ? world_magic_weapon_land(w, a->worn.obj[OSRS_WEARPOS_RIGHT_HAND], distance, 0)
                    : weapon    ? world_ranged_land(w, weapon, item, 0, distance, 0)
                                : w->tick) + pid;
    int hp = b->p.current[OSRS_SKILL_HITPOINTS];
    if (magic_spec) {
        world_magic_spec_player(w, agent, target, spec, style, &worn, &bworn, land);
    } else if (weapon) {
        uint8_t rcue = spec != OSRS_SPEC_NONE ? WORLD_CUE_SPECIAL : WORLD_CUE_RANGED;
        world_combat_event_landing_cue(w, agent, target, WORLD_SWING_RANGED, fired, world_stance_slot(a), land, rcue);
        WorldGearRollMod gm = world_gear_ranged_mod(w, a, worn.b, style.stance, world_ranged_self_fired(weapon), 0, 0, target);
        WorldRoll base_roll = {gm.att_roll, gm.max_hit,
                               weapon->kind == OSRS_RANGED_THROWN ? WORLD_RANGED_DEF_LIGHT : weapon->kind == OSRS_RANGED_BOW ? WORLD_RANGED_DEF_STANDARD : WORLD_RANGED_DEF_HEAVY};
        WorldRoll roll = world_ranged_effects_cap(item, base_roll, b->p.current[OSRS_SKILL_MAGIC], bworn.b[OSRS_OBJ_BONUS_ATTACK_MAGIC], 250);
        if (weapon->kind == OSRS_RANGED_CHINCHOMPA) roll = world_chinchompa_fuse(roll, style.stance, distance);
        WorldShotTarget shot = {world_player_def_roll(b, &bworn, ATTACK_STYLE_RANGED, 0), b->p.current[OSRS_SKILL_DEFENCE], b->p.current[OSRS_SKILL_MAGIC],
                                bworn.b[OSRS_OBJ_BONUS_DEFENCE_RANGED], hp, 0, 0, 0, 0, world_in_multi(w, b), 0};
        uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
        WorldShot s = world_ranged_shot(a, weapon, item, spec, arrows, roll, &shot, &st);
        int vis_hits = s.r.num_hits;
        world_karil_extra_hit(a, spec, &s.r, &st);
        if (spec != OSRS_SPEC_NONE) {
            world_spec_spend_kind(w, agent, &s.r, spec, speed);
            world_spec_restore(a, &s.r);
        }
        if (s.bolt.heal > 0) world_gear_agent_heal(a, s.bolt.heal, 0);
        world_charge_ranged(w, agent);
        int total = 0;
        int rmax = spec != OSRS_SPEC_NONE ? world_spec_max_hit(spec, roll.max_hit) : roll.max_hit;
        for (int k = 0; k < s.r.num_hits; k++) {
            int damage = osrs_prayer_reduce_damage(s.r.damage[k], osrs_prayer_overhead(b->c.prayers_on), ATTACK_STYLE_RANGED, 1);
            total += damage;
            WorldHitOut* out = world_out_hit(w, agent, WORLD_HIT_PLAYER, target, world_ranged_land(w, weapon, item, k, distance, 0) + pid, damage);
            world_out_hit_mark_max(w, agent, damage > 0 && damage == rmax);
            out->flags |= WORLD_HIT_F_NONMELEE | ((a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE)) ? WORLD_HIT_F_SMITE : 0);
            if (k < vis_hits && out->tick > w->tick) out->vis_cue = rcue;
            if (k < (int)arrows || spec == OSRS_SPEC_DUALITY) out->drop = world_ranged_spend(w, agent, weapon);
            if (k == 0) world_shot_carry(out, &s);
        }
        if (s.bolt.prayer_drain > 0) {
            int pr = b->p.current[OSRS_SKILL_PRAYER] - s.bolt.prayer_drain;
            b->p.current[OSRS_SKILL_PRAYER] = (int16_t)(pr > 0 ? pr : 0);
            if (b->p.current[OSRS_SKILL_PRAYER] == 0) world_prayers_zero_out(b);
        }
        if (s.bolt.prayer_restore > 0) {
            int cap = a->p.base[OSRS_SKILL_PRAYER];
            if (a->p.current[OSRS_SKILL_PRAYER] < cap) {
                int pr = a->p.current[OSRS_SKILL_PRAYER] + s.bolt.prayer_restore;
                a->p.current[OSRS_SKILL_PRAYER] = (int16_t)(pr < cap ? pr : cap);
            }
        }
        int md = s.r.magic_drain + s.bolt.magic_drain;
        if (md > 0) {
            int cm = b->p.current[OSRS_SKILL_MAGIC];
            b->p.current[OSRS_SKILL_MAGIC] = (int16_t)(cm > md ? cm - md : 0);
        }
        if (s.r.def_drain > 0) {
            int cd = b->p.current[OSRS_SKILL_DEFENCE];
            b->p.current[OSRS_SKILL_DEFENCE] = (int16_t)(cd > s.r.def_drain ? cd - s.r.def_drain : 0);
        }
        a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(a->p.current[OSRS_SKILL_HITPOINTS] - s.bolt.attacker_hp_cost);
        world_toxin_hit_player_ex(w, agent, target, total, world_toxin_roll(w, agent), !world_ranged_self_fired(weapon));
        world_gmaul_record_attack(a, w->tick, WORLD_TARGET_PLAYER, target);
        world_ranged_xp(w, agent, style.stance, total < hp ? total : hp, world_pvp_xp_milli(&b->p));
    } else if (spec != OSRS_SPEC_NONE) {
        world_combat_event(w, WORLD_EVENT_ATTACK, agent, target, 0, WORLD_SWING_SPEC, (uint32_t)world_spec_item(a->c.spec_obj), world_stance_slot(a));
        world_charge_melee(w, agent);
        world_spec_player(w, agent, target, spec, style, &worn, &bworn, land);
    } else {
        world_combat_event(w, WORLD_EVENT_ATTACK, agent, target, 0, WORLD_SWING_WEAPON, (uint32_t)ITEM_NONE, world_stance_slot(a));
        WorldGearRollMod gm = world_gear_melee_mod(w, a, worn.b, style.stance, style.type, 0, 1, 0, 0, target);
        const WorldGearRow* wr = world_gear_row(a->worn.obj[OSRS_WEARPOS_RIGHT_HAND]);
        int def_roll = world_player_def_roll(b, &bworn, ATTACK_STYLE_MELEE, style.type);
        uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
        WorldMeleeHits m = world_roll_melee(w, agent, wr, &gm, def_roll, 1, speed, &st);
        int total = 0;
        OverheadPrayer over = osrs_prayer_overhead(b->c.prayers_on);
        for (int k = 0; k < m.count; k++) {
            if (!m.verac) m.damage[k] = osrs_prayer_reduce_damage(m.damage[k], over, ATTACK_STYLE_MELEE, 1);
            total += m.damage[k];
        }
        world_charge_melee(w, agent);
        world_toxin_hit_player(w, agent, target, total, world_toxin_roll(w, agent));
        world_gmaul_record_attack(a, w->tick, WORLD_TARGET_PLAYER, target);
        world_melee_xp(w, agent, style.stance, total < hp ? total : hp, world_pvp_xp_milli(&b->p));
        world_queue_melee(w, agent, WORLD_HIT_PLAYER, target, land, &m, &st);
    }
    world_pvp_close(w, agent, target, land);
    if (a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && weapon) {
        world_spec_bar_check(a);
        world_attack_stop(w, agent);
        return;
    }
    w_reop(w, agent, t, t->op);
}

/** The players a burst or barrage on player target takes (OpenRune AncientSpells.collectTargets): target and, when it stands in multi-way
    combat, the other players in the 3x3 around it that stand in multi-way combat, in sight of the target, and that agent may attack, in
    agent order, at most cap, into who; returns the count. */
static inline int world_aoe_players(const World* w, uint32_t agent, uint32_t target, int cap, uint32_t* who) {
    const WorldAgent* t = &w->agents[target];
    int count = 0;
    who[count++] = target;
    if (!world_in_multi(w, t)) return count;
    for (uint32_t k = 0; k < w->agent_count && count < cap; k++) {
        const WorldAgent* b = &w->agents[k];
        if (k == agent || k == target || !b->placed || b->plane != t->plane || !osrs_aoe_touches(t->p.x, t->p.y, b->p.x, b->p.y, 1) ||
            !world_in_multi(w, b) || !world_line_of_sight(w, t->plane, t->p.x, t->p.y, b->p.x, b->p.y, 1, 1) || !world_can_attack_player(w, agent, k))
            continue;
        who[count++] = k;
    }
    return count;
}

/** Magic attack on player target (no Twinflame echo in PvP). */
static inline void world_magic_player(World* w, uint32_t agent, uint32_t target, const WorldSpellCast* s) {
    WorldAgent* a = &w->agents[agent];
    WorldWorn worn = world_worn(a);
    w_set_action_delay(w, agent, world_consume_speed_cut(a, s->speed));
    int att_roll = world_magic_att_roll(a, FIGHT_STYLE_AGGRESSIVE, worn.b[OSRS_OBJ_BONUS_ATTACK_MAGIC]);
    int ancient = s->ancient != SKILL_NONE8;
    if (!ancient && SKILL_SPELL[SKILL_ROWS[s->row].aux].book == SKILL_BOOK_STANDARD)
        world_charge_tome(w, agent, s->element, s->freeze != 0);
    int total_md = world_gear_magic_dmg_tenths(a, worn.b[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS], !ancient, ancient, 1, 0);
    int max_hit = s->base_max * (1000 + total_md) / 1000;
    uint32_t who[OSRS_ANCIENT_AOE_TARGETS];
    int count = world_aoe_players(w, agent, target, ancient && osrs_ancient_multi((OsrsAncientSpell)s->ancient) ? OSRS_ANCIENT_AOE_TARGETS : 1, who);
    OsrsAoeTarget tg[OSRS_ANCIENT_AOE_TARGETS];
    for (int k = 0; k < count; k++) {
        const WorldAgent* b = &w->agents[who[k]];
        WorldWorn bworn = world_worn(b);
        tg[k] = (OsrsAoeTarget){.active = 1, .x = b->p.x, .y = b->p.y, .size = 1, .def_roll = world_player_def_roll(b, &bworn, ATTACK_STYLE_MAGIC, 0)};
    }
    const WorldAgent* p = &w->agents[target];
    uint32_t delay = (uint32_t)encounter_magic_hit_delay(world_cheb(a->p.x, a->p.y, p->p.x, p->p.y), 0);
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT);
    int dbl = 0;
    world_gear_magic_mod(w, a, 0, 0, target, !ancient, 0, s->element, s->freeze != 0, 0, &att_roll, &max_hit, &tg[0].def_roll, &dbl, &st, NULL);
    if (world_gear_ahrim_damned(a) && encounter_rand_int(&st, 4) == 0) max_hit = max_hit * 13 / 10;
    world_roll_spell(tg, count, ancient, att_roll, max_hit, dbl, &st);
    world_gear_confliction_after(a, target, dbl, tg[0].hit);
    uint8_t tier = SKILL_SPELL[SKILL_ROWS[s->row].aux].tier;
    for (int k = 0; k < count; k++) {
        WorldAgent* b = &w->agents[who[k]];
        int hit = tg[k].hit, hp = b->p.current[OSRS_SKILL_HITPOINTS];
        int damage = osrs_prayer_reduce_damage(tg[k].damage, osrs_prayer_overhead(b->c.prayers_on), ATTACK_STYLE_MAGIC, 1);
        uint32_t land = w->tick + delay + world_pvp_pid(w, agent, who[k]);
        world_pvp_open(w, agent, who[k]);
        world_spell_xp(w, agent, s, k ? 0 : hit ? s->xp_tenths : s->splash_tenths, hit ? (damage < hp ? damage : hp) : 0, world_pvp_xp_milli(&b->p));
        world_combat_event_landing(w, agent, who[k], hit ? WORLD_SWING_SPELL : WORLD_SWING_SPLASH, s->row, 0, land);
        uint16_t smite_flag = (a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_SMITE)) ? WORLD_HIT_F_SMITE : 0;
        WorldHitOut* out = world_out_hit(w, agent, WORLD_HIT_PLAYER, who[k], land, damage);
        world_out_hit_mark_max(w, agent, damage > 0 && damage == max_hit);
        out->flags |= WORLD_HIT_F_NONMELEE | smite_flag;
        if (out->tick > w->tick) out->vis_cue = WORLD_CUE_MAGIC;
        if (hit) world_spell_carry(out, s, &st);
        if (hit && tier == SKILL_TELE_BLOCK_TIER)
            out->teleblock = (uint8_t)(osrs_prayer_overhead(b->c.prayers_on) == PRAYER_PROTECT_MAGIC ? 1 : 2);
        world_toxin_hit_player(w, agent, who[k], damage, world_toxin_roll(w, agent));
        world_pvp_close(w, agent, who[k], land);
    }
    world_gmaul_record_attack(a, w->tick, WORLD_TARGET_PLAYER, target);
}

/** A spell/proc hit from caster landing on agent target. */
static inline void world_spell_land_player(World* w, uint32_t caster, uint32_t target, const WorldHitOut* hit) {
    WorldAgent* ca = &w->agents[caster];
    WorldPlayer* b = &w->agents[target].p;
    if (hit->ancient) world_blood_heal(ca, hit);
    if (hit->flags & WORLD_HIT_F_BLOOD_FURY) world_gear_agent_heal(ca, hit->damage * 3 / 10, 0);
    if (hit->flags & WORLD_HIT_F_GUTHAN) world_gear_agent_heal(ca, hit->damage, 0);
    if (hit->flags & WORLD_HIT_F_GUTHAN_DAMNED) world_gear_agent_heal(ca, hit->damage, 10);
    if (hit->flags & WORLD_HIT_F_BLOOD_FOLLOWUP) world_gear_agent_heal(ca, 25, 0);
    if (!b->current[OSRS_SKILL_HITPOINTS]) return;
    if (hit->flags & WORLD_HIT_F_BLOOD_SACRIFICE) {
        WorldHitOut* f = world_out_hit(w, caster, WORLD_HIT_PLAYER, target, w->tick + 8u, 25);
        f->flags |= WORLD_HIT_F_BLOOD_FOLLOWUP;
        f->vis_cue = WORLD_CUE_SPECIAL;
    }
    if (hit->freeze) world_agent_freeze(w, target, hit->freeze, caster);
    WorldCombatAgent* tc = &w->agents[target].c;
    if (hit->teleblock && w->tick >= tc->teleblock_end)
        tc->teleblock_end = w->tick + hit->teleblock * WORLD_TELE_BLOCK_HALF + WORLD_TELE_BLOCK_IMMUNE, tc->q->teleblocker = 1 + caster;
    if (hit->poison) world_toxin_poison_agent(w, target, hit->poison);
    if (!hit->ancient) return;
    OsrsAncientSpell spell = (OsrsAncientSpell)(hit->ancient - 1);
    if (OSRS_ANCIENT_SPELLS[spell].element == OSRS_ANCIENT_SHADOW)
        b->current[OSRS_SKILL_ATTACK] = (int16_t)(b->current[OSRS_SKILL_ATTACK] -
                                                 osrs_ancient_shadow_drain(spell, b->base[OSRS_SKILL_ATTACK], b->current[OSRS_SKILL_ATTACK]));
}

/** Base max hit of combat spell sp cast by a: an Ancient Magicks spell's own, else its tier's (world_spell_max), +3 on a bolt spell with
    chaos gauntlets worn (wiki Chaos gauntlets). */
static inline int world_cast_max(const WorldAgent* a, const SkillSpell* sp) {
    if (sp->ancient != SKILL_NONE8) return OSRS_ANCIENT_SPELLS[sp->ancient].max_hit;
    if (sp->tier == SKILL_CRUMBLE_UNDEAD_TIER) return sp->max_hit;
    return world_spell_max(a->p.current[OSRS_SKILL_MAGIC], sp->tier) +
           (sp->tier == 1 && a->worn.obj[OSRS_WEARPOS_HANDS] == SKILL_CHAOS_GAUNTLETS_OBJ ? SKILL_CHAOS_BOLT_BONUS : 0);
}

/** Combat spell row cast on target t, an NPC or a player, in mode (wiki Combat spells, Autocast; OpenRune PvNCombatScript and PvPCombatScript
    attemptCombatSpell, SpellAttackManager): the target must be attackable (else the interaction ends), the attack clock must have run out
    (else wait and re-op), the Magic level (WORLD_MSG_LEVEL_TOO_LOW) and the runes (WORLD_MSG_TOOL_REQUIRED, "You do not have enough runes to
    cast this spell.") must be there, else the interaction ends; a curse spell's target must be neither held nor immune (LostCity
    pvm_freeze_allowed, wiki Snare: "Your target is already held by a magical force.", "The target is currently immune to that spell.", both
    WORLD_MSG_CANT_NOW, nothing spent), a Tele Block's neither blocked nor immune (wiki Tele Block, WORLD_MSG_CANT_NOW, nothing spent). Then the runes go and the magic attack rolls. A manual cast ends the interaction, an autocast re-ops. */
static inline void world_cast(World* w, uint32_t agent, const WorldTarget* t, uint16_t row, WorldCastMode mode) {
    const SkillRow* r = &SKILL_ROWS[row];
    const SkillSpell* sp = &SKILL_SPELL[r->aux];
    WorldAgent* a = &w->agents[agent];
    int npc = t->kind == WORLD_TARGET_NPC;
    if (npc ? !world_npc_attack_ok(w, agent, t->handle) : !world_can_attack_player(w, agent, t->handle)) {
        world_attack_stop(w, agent);
        return;
    }
    if (w_action_clock(w, agent) == WORLD_ACTION_PENDING) {
        w_reop(w, agent, t, t->op);
        return;
    }
    if (mode == WORLD_CAST_MANUAL) world_attack_stop(w, agent);
    WorldMessage refused = a->p.current[OSRS_SKILL_MAGIC] < r->level ? WORLD_MSG_LEVEL_TOO_LOW
                         : !world_runes_held(w, agent, r)            ? WORLD_MSG_TOOL_REQUIRED
                                                                     : WORLD_MSG_NONE;
    if (refused) {
        w_message(w, agent, refused);
        world_attack_stop(w, agent);
        return;
    }
    if ((sp->freeze && w->tick < (npc ? w->combat.npc[t->handle].immune_until : w->agents[t->handle].c.q->freeze_immune_until)) ||
        (sp->tier == SKILL_TELE_BLOCK_TIER && w->tick < w->agents[t->handle].c.teleblock_end) ||
        (sp->tier == SKILL_CRUMBLE_UNDEAD_TIER && (!npc || w->combat.npc[t->handle].def == WORLD_NONE16 || !(OSRS_NPC_DEFS[w->combat.npc[t->handle].def].flags & OSRS_NPC_UNDEAD)))) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    world_runes_del(w, agent, r);
    w->tally[agent].casts++;
    uint32_t cast_speed = r->ticks;
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (world_gear_fam(a, OSRS_WEARPOS_RIGHT_HAND) == WGF_TWINFLAME_STAFF) cast_speed = 6u;
    else if (wpn == 24423 && sp->book == SKILL_BOOK_STANDARD) cast_speed = 4u;
    WorldSpellCast cast = {row, r->xp_tenths, sp->splash_tenths, cast_speed, sp->freeze, world_cast_max(a, sp), sp->ancient, sp->element, (uint8_t)mode};
    if (npc) world_magic_npc(w, agent, t->handle, &cast);
    else world_magic_player(w, agent, t->handle, &cast);
    if (mode != WORLD_CAST_MANUAL) w_reop(w, agent, t, t->op);
}

/** A spell picked in the open autocast chooser (OpenRune CombatTabScript.selectAutocastSpell): the chooser closes, and a spell the wielded
    weapon autocasts in the agent's spellbook becomes its autocast setting in the chooser's mode. */
static inline void world_autocast_pick(World* w, uint32_t agent, uint16_t row) {
    WorldAgent* a = &w->agents[agent];
    uint8_t mode = a->c.autocast_pick;
    if (mode == WORLD_CAST_MANUAL) return;
    a->c.autocast_pick = WORLD_CAST_MANUAL;
    if (!world_autocastable(a, row)) return;
    const uint16_t* book = SKILL_BOOKS[SKILL_SPELL[SKILL_ROWS[row].aux].book];
    int k = 0;
    while (book[k] != row) k++;
    a->c.autocast = mode, a->c.autocast_row = row, a->c.autocast_class = (uint8_t)k;
}

/* ---- side panel: prayers, combat options (rsmod CombatTabScript; wiki Prayer) ---- */

/** wiki Prayer: a prayer turns on when the base Prayer level allows it, prayer points remain and it is unlocked (Knight Waves,
    raid scrolls and the horn of bran do not exist in the world, so none is). */
static inline int world_prayer_usable(const WorldAgent* a, OsrsPrayer p) {
    const OsrsPrayerDef* d = &OSRS_PRAYER_DEFS[p];
    return !d->unlock && a->p.base[OSRS_SKILL_PRAYER] >= d->level && a->p.current[OSRS_SKILL_PRAYER] > 0;
}

/** Copies active prayers into prayers_on for all live agents at tick start (called by world_step after world_agent_input, before NPC turns). */
static inline void world_prayers_sync_start(World* w) {
    for (uint32_t k = 0; k < w->agent_count; k++) {
        WorldAgent* a = &w->agents[k];
        if (a->c.life == WORLD_LIFE_ALIVE) a->c.prayers_on = a->c.prayers;
    }
}

static inline void world_prayers_set(WorldAgent* a, uint32_t prayers) {
    uint32_t prev = a->c.prayers;
    if ((prev & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_HEAL)) && !(prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_HEAL)))
        a->c.clocks.heal = 0;
    if ((prev & OSRS_PRAYER_BIT(OSRS_PRAYER_PRESERVE)) && !(prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PRESERVE)))
        a->c.clocks.boost = 0, a->c.q->preserve_ready_tick = 0;
    if ((prev & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_RESTORE)) && !(prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_RESTORE)))
        a->c.q->rapid_restore_clock = 0;
    a->c.prayers_new = (a->c.prayers_new | (prayers & ~prev)) & prayers;
    a->c.prayers = prayers;
    a->p.prayer = osrs_prayer_overhead(prayers);
}

/** A prayer click: off when on, else on with its conflicts off. Rapid Heal resets clocks.heal on both ON and OFF, Preserve
    starts its 25-tick warmup on ON and resets clocks.boost on OFF, Rapid Restore resets its separate timer. */
static inline void world_prayer_click_at(WorldAgent* a, OsrsPrayer p, uint32_t tick) {
    int on = (a->c.prayers & OSRS_PRAYER_BIT(p)) != 0;
    if (!on && !world_prayer_usable(a, p)) return;
    world_prayers_set(a, osrs_prayer_toggle(a->c.prayers, p));
    if (p == OSRS_PRAYER_RAPID_HEAL) a->c.clocks.heal = 0;
    else if (!on && p == OSRS_PRAYER_PRESERVE) a->c.q->preserve_ready_tick = tick + 25u;
    else if (!on && p == OSRS_PRAYER_RAPID_RESTORE) a->c.q->rapid_restore_clock = 0;
}

static inline void world_prayer_click(WorldAgent* a, OsrsPrayer p) {
    world_prayer_click_at(a, p, 0);
}

/** SIDE button: prayers at once; the special bar, auto retaliate, stances and the autocast buttons close the open modal first (ifClose), a
    retaliate click while delayed or special bar click while delayed is discarded, a stance picked while delayed waits for the delay to end
    (rsmod queues attackstyle_change) and turns autocast off at once (com_mode 0..3, cs2 combat_interface_setbuttons). An autocast button
    opens the spell chooser for its mode when the weapon autocasts from the agent's spellbook (OpenRune CombatTabScript.openAutocastSelection);
    with the chooser open either is its Cancel (autocast off). */
static inline void world_side_button(World* w, uint32_t agent, uint32_t button) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE) return;
    if (button >= WORLD_BUTTON_AUTOCAST) {
        if (a->c.autocast_pick != WORLD_CAST_MANUAL) {
            a->c.autocast_pick = a->c.autocast = WORLD_CAST_MANUAL;
            return;
        }
        if (!world_autocast_book(a, world_book(a))) return;
        w_close_modal(w, agent);
        a->c.autocast_pick = (uint8_t)(button == WORLD_BUTTON_AUTOCAST ? WORLD_CAST_AUTO : WORLD_CAST_DEFENSIVE);
        return;
    }
    if (button >= WORLD_BUTTON_PRAYER) {
        world_prayer_click_at(a, (OsrsPrayer)(button - WORLD_BUTTON_PRAYER), w->tick);
        return;
    }
    w_close_modal(w, agent);
    int delayed = a->delay_state == WORLD_DELAY_ACTIVE;
    if (button == WORLD_BUTTON_SPECIAL) {
        if (!delayed) world_spec_click_w(w, agent);
        return;
    }
    if (button == WORLD_BUTTON_RETALIATE) {
        if (!delayed) a->c.auto_retaliate ^= 1;
        return;
    }
    int slot = (int)button - WORLD_BUTTON_STANCE;
    a->c.autocast = WORLD_CAST_MANUAL;
    if (delayed) a->c.stance_pending = (uint8_t)(1 + slot);
    else world_set_stance(a, slot);
}

/** A stance pick is legal when the wielded weapon's tab has that button. */
static inline int world_stance_legal(const WorldAgent* a, int slot) {
    return WORLD_WEAPON_STYLES[world_weapon_category(a)].stance[slot] != WORLD_STANCE_NONE;
}

static const int WORLD_DIVINE_SKILLS[5] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_RANGED, OSRS_SKILL_MAGIC};

/** Divine potion floors & per-skill expiry: every skill of WORLD_DIVINE_SKILLS a BOOST row under effect row raises gets its
    own floor and independent `expiry` tick (sipping a new divine potion never extends older divine boosts). */
static inline void world_divine_floors(const WorldPlayer* p, int row, int16_t floor[5], uint32_t until[5], uint32_t expiry) {
    const OsrsPotionEffect* e = &OSRS_POTION_EFFECTS[row];
    if (e->kind == OSRS_POTION_COMPOUND) {
        for (int k = 0; k < 2 && e->sub[k] != 0xFF; k++) world_divine_floors(p, e->sub[k], floor, until, expiry);
        return;
    }
    if (e->kind != OSRS_POTION_BOOST) world_abort("divine potion over a non-boost effect");
    for (int k = 0; k < 5; k++) {
        int s = WORLD_DIVINE_SKILLS[k], held = p->base[s] + e->base + p->base[s] * e->percent / 100;
        if (e->skills >> s & 1) {
            if (!until[k] || held > floor[k]) floor[k] = (int16_t)held;
            until[k] = expiry;
        }
    }
}

/** Called after the stat clocks with each held skill's level from before them (per-skill divine expiry). */
static inline void world_divine_tick(WorldPlayer* p, WorldCombatAgent* c, uint32_t tick, const int16_t before[5]) {
    if (!c->divine_until) return;
    uint32_t max_u = 0;
    for (int k = 0; k < 5; k++) {
        uint32_t u = c->q->divine_until[k];
        if (!u) continue;
        int s = WORLD_DIVINE_SKILLS[k];
        if (tick >= u) {
            if (c->q->divine_floor[k] && p->current[s] > p->base[s]) p->current[s] = p->base[s];
            c->q->divine_floor[k] = 0;
            c->q->divine_until[k] = 0;
        } else {
            if (c->q->divine_floor[k] && p->current[s] < before[k] && before[k] <= c->q->divine_floor[k])
                p->current[s] = before[k];
            if (u > max_u) max_u = u;
        }
    }
    c->divine_until = max_u;
}

/* ---- consumables (rows from OpenRune consumables) ---- */

static inline int world_low_hp(const WorldAgent* a) {
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    return a->c.life == WORLD_LIFE_ALIVE && hp > 0 && 3 * hp <= a->p.base[OSRS_SKILL_HITPOINTS];
}

/* Wine and barbarian mixes use the food clock but are drunk, not eaten. */
static inline int world_is_food(const OsrsConsumable* c) {
    return world_iop_verb(c->obj, c->op) == WORLD_ENV_OBJ_VERB_EAT;
}

static inline void world_apply_brew(WorldPlayer* p) {
    BrewResult brew = osrs_brew_effect(p->base[OSRS_SKILL_HITPOINTS], p->base[OSRS_SKILL_DEFENCE],
                                       p->current[OSRS_SKILL_ATTACK], p->current[OSRS_SKILL_STRENGTH],
                                       p->current[OSRS_SKILL_RANGED], p->current[OSRS_SKILL_MAGIC]);

    int hp = p->current[OSRS_SKILL_HITPOINTS], base = p->base[OSRS_SKILL_HITPOINTS];
    if (hp < base + brew.hp_healed) p->current[OSRS_SKILL_HITPOINTS] = (hp < base ? hp : base) + brew.hp_healed;
    p->current[OSRS_SKILL_ATTACK] -= brew.att_drain;
    if (p->current[OSRS_SKILL_ATTACK] < 0) p->current[OSRS_SKILL_ATTACK] = 0;
    p->current[OSRS_SKILL_STRENGTH] -= brew.str_drain;
    if (p->current[OSRS_SKILL_STRENGTH] < 0) p->current[OSRS_SKILL_STRENGTH] = 0;
    p->current[OSRS_SKILL_RANGED] -= brew.range_drain;
    if (p->current[OSRS_SKILL_RANGED] < 0) p->current[OSRS_SKILL_RANGED] = 0;
    p->current[OSRS_SKILL_MAGIC] -= brew.magic_drain;
    if (p->current[OSRS_SKILL_MAGIC] < 0) p->current[OSRS_SKILL_MAGIC] = 0;

    int def_cap = p->base[OSRS_SKILL_DEFENCE] + brew.def_boost;
    if (p->current[OSRS_SKILL_DEFENCE] < def_cap) {
        p->current[OSRS_SKILL_DEFENCE] += brew.def_boost;
        if (p->current[OSRS_SKILL_DEFENCE] > def_cap) p->current[OSRS_SKILL_DEFENCE] = def_cap;
    }
}

/** OpenRune statBoost (wiki Temporary skill boost): amount = base + base level * percent / 100; the level rises to at most base
    level + amount and is never lowered. */
static inline void world_boost_stat(WorldPlayer* p, int s, int base, int percent) {
    int amount = base + p->base[s] * percent / 100, cap = p->base[s] + amount, up = p->current[s] + amount;
    int next = up < cap ? up : cap;
    if (next > p->current[s]) p->current[s] = (int16_t)next;
}

/** OpenRune statHeal on a drained skill: up by base + base level * percent / 100, at most to its base level. */
static inline void world_restore_stat(WorldPlayer* p, int s, int base, int percent) {
    if (p->current[s] >= p->base[s]) return;
    int next = p->current[s] + base + p->base[s] * percent / 100;
    p->current[s] = (int16_t)(next < p->base[s] ? next : p->base[s]);
}

/** A divine effect needs more hitpoints than its damage (OpenRune PotionEffectService.canApply). */
static inline int world_potion_effect_allowed(const WorldPlayer* p, const OsrsPotionEffect* table, int row) {
    const OsrsPotionEffect* e = &table[row];
    if (e->kind == OSRS_POTION_DIVINE) return p->current[OSRS_SKILL_HITPOINTS] > e->damage;
    if (e->kind == OSRS_POTION_COMPOUND)
        for (int k = 0; k < 2 && e->sub[k] != 0xFF; k++)
            if (!world_potion_effect_allowed(p, table, e->sub[k])) return 0;
    return 1;
}

/** Applies potion effect row of table to p. prayer_bonus_pct adds to OSRS_SKILL_PRAYER restore percent (2 with Holy wrench). Returns stamina ticks (0 none). */
static inline int world_apply_potion_effect(WorldPlayer* p, const OsrsPotionEffect* table, int row, int prayer_bonus_pct) {
    const OsrsPotionEffect* e = &table[row];
    int stamina = 0;
    switch ((OsrsPotionKind)e->kind) {
        case OSRS_POTION_NO_WORLD_EFFECT:
        case OSRS_POTION_POISON_CURE:
        case OSRS_POTION_VENOM_CURE:
        case OSRS_POTION_DISEASE_CURE:
        case OSRS_POTION_ANTIFIRE: return 0;
        case OSRS_POTION_BOOST:
            for (int s = 0; s < OSRS_SKILL_COUNT; s++)
                if (e->skills >> s & 1) world_boost_stat(p, s, e->base, e->percent);
            return 0;
        case OSRS_POTION_RESTORE:
            for (int s = 0; s < OSRS_SKILL_COUNT; s++)
                if (e->skills >> s & 1) world_restore_stat(p, s, e->base, e->percent + (s == OSRS_SKILL_PRAYER ? prayer_bonus_pct : 0));
            return 0;
        case OSRS_POTION_RUN_ENERGY:
            p->run_energy += e->base * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
            if (p->run_energy > OSRS_RUN_ENERGY_FULL) p->run_energy = OSRS_RUN_ENERGY_FULL;
            return 0;
        case OSRS_POTION_COMPOUND:
            for (int k = 0; k < 2 && e->sub[k] != 0xFF; k++) {
                int t = world_apply_potion_effect(p, table, e->sub[k], prayer_bonus_pct);
                if (t > stamina) stamina = t;
            }
            return e->stamina_ticks > stamina ? e->stamina_ticks : stamina;
        case OSRS_POTION_DIVINE:
            stamina = world_apply_potion_effect(p, table, e->sub[0], prayer_bonus_pct);
            world_damage_player(p, e->damage);
            return stamina;
        case OSRS_POTION_SARADOMIN_BREW:
            world_apply_brew(p);
            return 0;
        case OSRS_POTION_DRAIN:
            for (int s = 0; s < OSRS_SKILL_COUNT; s++)
                if (e->skills >> s & 1) {
                    int next = p->current[s] - e->base - p->base[s] * e->percent / 100;
                    p->current[s] = (int16_t)(next > 0 ? next : 0);
                }
            return 0;
    }
    abort();
}

static inline int world_consume_ready(const WorldPlayer* p, int kind) {
    return (kind == OSRS_CONSUMABLE_POTION ? p->potion_timer : kind == OSRS_CONSUMABLE_COMBO ? p->karambwan_timer : p->food_timer) <= 0;
}

/* OpenRune PotionData.kt (db69cb0): raid-only rows use the default drinkDelay. */
enum { WORLD_RAID_DRINK_DELAY = 3 };

static inline int world_start_potion(WorldPlayer* p, int delay) {
    if (!world_consume_ready(p, OSRS_CONSUMABLE_POTION)) return 0;
    p->potion_timer = delay;
    return 1;
}

/** Eat or drink held slot t->handle (OpenRune ConsumeFoodScript / ConsumePotionScript): food and mixes on the food clock, combo food
    on the karambwan clock, potions on the potion clock (each refused while its clock runs), the bite or dose, a stack losing one or
    the slot replaced by the next stage, the effect, and the attack delay added to the attack clock through the shared continuous-clock rule. A bite at
    full hitpoints is still eaten. Overheal food (anglerfish, haddock) does not overheal within 16 ticks of a player hit (shared
    OSRS_PVP_OVERHEAL_BLOCK_TICKS) nor in the Wilderness while in NPC combat (wiki Wilderness, Item behaviour). Blighted rows only
    in the Wilderness. */
static inline void world_consume(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    const OsrsConsumable* c = world_consumable(t->type);
    if (__builtin_expect(w->toa != NULL, 0) && world_toa_blocks_consume(w, agent, c->kind)) return;
    if ((c->flags & OSRS_CONSUMABLE_WILDERNESS_ONLY) && !(world_agent_area(w, a) & OSRS_WORLD_AREA_WILDERNESS)) return;
    WorldPlayer* p = &a->p;
    if (c->effect != 0xFF && !world_potion_effect_allowed(p, OSRS_POTION_EFFECTS, c->effect)) return;
    if (c->kind == OSRS_CONSUMABLE_POTION) {
        if (!world_start_potion(p, c->eat_delay)) return;
    } else {
        int pvp = a->c.last_pvp_hit && w->tick - a->c.last_pvp_hit < OSRS_PVP_OVERHEAL_BLOCK_TICKS;
        int pvn = a->c.pvn_last && a->c.pvn_last + OSRS_PJ_TICKS_NPC > w->tick && (world_agent_area(w, a) & OSRS_WORLD_AREA_WILDERNESS);
        int heal = c->flags & OSRS_CONSUMABLE_HEAL_ANGLERFISH ? osrs_anglerfish_heal_amount(p->base[OSRS_SKILL_HITPOINTS])
                   : c->flags & OSRS_CONSUMABLE_HEAL_RANDOM ? 1 + (int)world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_CONSUME), c->heal)
                   : c->heal;
        int combo = c->kind == OSRS_CONSUMABLE_COMBO;
        EatResult bite = osrs_eat_heal(heal, c->flags & OSRS_CONSUMABLE_OVERHEAL ? OSRS_FOOD_HEAL_OVERHEAL : OSRS_FOOD_HEAL_CAPPED,
                                       1, p->current[OSRS_SKILL_HITPOINTS], p->base[OSRS_SKILL_HITPOINTS],
                                       combo ? p->karambwan_timer : p->food_timer, pvp || pvn);
        if (!bite.consumed) return;
        if (world_is_food(c) && world_low_hp(a)) w->tally[agent].low_hp_eats++;
        p->pvp_overheal_block = (uint8_t)(pvp || pvn);
        p->food_timer = c->eat_delay;
        if (combo) p->karambwan_timer = p->potion_timer = c->eat_delay;
        p->current[OSRS_SKILL_HITPOINTS] += bite.hp_healed;
    }
    w_inv_consume(&a->inv, t->handle, c->next);
    if (c->effect != 0xFF) {
        int wrench = osrs_obj_inv_count(&a->inv, WORLD_OBJ_HOLY_WRENCH) > 0;
        uint32_t stamina = (uint32_t)world_apply_potion_effect(p, OSRS_POTION_EFFECTS, c->effect, wrench ? 2 : 0);
        world_toxin_cure(w, &a->c, c->effect);
        if (stamina && w->tick + stamina > a->stamina_until) a->stamina_until = w->tick + stamina;
        if (OSRS_POTION_EFFECTS[c->effect].kind == OSRS_POTION_DIVINE) {
            for (int k = 0; k < 5; k++)
                if (w->tick >= a->c.q->divine_until[k]) a->c.q->divine_floor[k] = 0, a->c.q->divine_until[k] = 0;
            uint32_t expiry = w->tick + ENCOUNTER_DIVINE_POTION_TICKS;
            world_divine_floors(&a->p, OSRS_POTION_EFFECTS[c->effect].sub[0], a->c.q->divine_floor, a->c.q->divine_until, expiry);
            uint32_t max_u = 0;
            for (int k = 0; k < 5; k++) if (a->c.q->divine_until[k] > max_u) max_u = a->c.q->divine_until[k];
            a->c.divine_until = max_u;
        }
        if (OSRS_POTION_EFFECTS[c->effect].kind == OSRS_POTION_ANTIFIRE) {
            uint32_t until = w->tick + OSRS_POTION_EFFECTS[c->effect].stamina_ticks;
            uint32_t* dst = OSRS_POTION_EFFECTS[c->effect].base ? &a->c.q->super_antifire_until : &a->c.q->antifire_until;
            if (until > *dst) *dst = until;
        }
    }
    p->xp_rev = osrs_rev16_next(p->xp_rev);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) world_dt2_nm_on_consume(w, agent, t->type);
    if (a->action_delay) a->action_delay += c->attack_delay;
}

/** Wiki Looting bag: only one in the player's possession, including the bank. Ground drops are not owned yet. */
static inline int world_duplicate_looting_bag(const World* w, uint32_t agent, uint16_t obj) {
    if (obj != WORLD_OBJ_LOOTING_BAG && obj != WORLD_OBJ_LOOTING_BAG_OPEN) return 0;
    const OsrsObjInventory* inv = &w->agents[agent].inv;
    const WorldBank* bank = &w->banks[agent];
    return osrs_obj_inv_count(inv, WORLD_OBJ_LOOTING_BAG) || osrs_obj_inv_count(inv, WORLD_OBJ_LOOTING_BAG_OPEN) ||
           wb_count(bank, WORLD_OBJ_LOOTING_BAG) || wb_count(bank, WORLD_OBJ_LOOTING_BAG_OPEN);
}

/** wiki Wilderness, Dropping items: no food or potion pickup within 15 ticks of combat in the Wilderness (combat: the agent was hit by
    an NPC or a player, or hit a player). */
static inline int world_combat_take_locked(const World* w, uint32_t agent, uint16_t obj) {
    if (world_duplicate_looting_bag(w, agent, obj)) return 1;
    const WorldAgent* a = &w->agents[agent];
    if (!world_consumable(obj) || !(world_agent_area(w, a) & OSRS_WORLD_AREA_WILDERNESS)) return 0;
    uint32_t last = a->c.pvn_last > a->c.pvp_last ? a->c.pvn_last : a->c.pvp_last;
    return last && last + OSRS_WILDY_FOOD_PICKUP_COMBAT_TICKS > w->tick;
}

/* ---- engine hooks: scripts ---- */

__attribute__((cold, noinline)) static void world_gwd_altar(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.pvn_last && a->c.pvn_last + OSRS_PJ_TICKS_NPC > w->tick) {
        w_message(w, agent, WORLD_MSG_IN_COMBAT);
        return;
    }
    if (a->c.q->gwd_altar_until > w->tick) {
        w_message(w, agent, WORLD_MSG_COOLDOWN);
        return;
    }
    if (a->p.current[OSRS_SKILL_PRAYER] >= a->p.base[OSRS_SKILL_PRAYER]) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        return;
    }
    a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];
    a->p.prayer_drain_counter = 0;
    a->c.q->gwd_altar_until = w->tick + WORLD_GWD_ALTAR_COOLDOWN;
}

static inline uint16_t world_combat_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_IF && t->type == WORLD_MODAL_NONE) return trigger == WORLD_TRIGGER_OP ? WORLD_SCRIPT_SIDE_BUTTON : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_GRAVE || (t->kind == WORLD_TARGET_IF && t->type == WORLD_MODAL_GRAVE && trigger == WORLD_TRIGGER_OP))
        return WORLD_SCRIPT_GRAVE_LOOT;
    if (t->kind == WORLD_TARGET_LOC && trigger == WORLD_TRIGGER_OP) {
        uint32_t cid = w->s->loc_def_cache_id[t->type];
        if (cid == 537 || cid == 538 || cid == 27056 || cid == 27057 || cid == 34553 || cid == 34554) {
            if (world_slayer_boss_target_script(w, t, trigger)) return WORLD_SCRIPT_SLAYER_BOSS;
        }
        if (cid == WORLD_LOC_ZULRAH_BOAT && (t->op == 1 || t->op == 2)) return WORLD_SCRIPT_ZULRAH;
        if (t->op == 1) {
            if (cid >= WORLD_LOC_GWD_ALTAR_FIRST && cid <= WORLD_LOC_GWD_ALTAR_LAST) return WORLD_SCRIPT_GWD_ALTAR;
            if (cid == WORLD_LOC_UNGAEL_BOAT_RELLEKKA || cid == WORLD_LOC_UNGAEL_BOAT) return WORLD_SCRIPT_VORKATH_BOAT;
            if (cid == WORLD_LOC_VORKATH_ICE_CHUNKS) return WORLD_SCRIPT_VORKATH_ICE;
        }
    }
    if (t->kind == WORLD_TARGET_NPC && (t->type == 496 || t->type == 5534 || t->type == 8608) && world_slayer_boss_target_script(w, t, trigger))
        return WORLD_SCRIPT_SLAYER_BOSS;
    if (t->kind == WORLD_TARGET_NPC && trigger == WORLD_TRIGGER_OP) {
        if (t->type == WORLD_NPC_VORKATH_SLEEPING && t->op == 1) return WORLD_SCRIPT_VORKATH_POKE;
        if ((t->type == WORLD_NPC_TORFINN_RELLEKKA || t->type == WORLD_NPC_TORFINN_UNGAEL) && (t->op == 1 || t->op == 3 || t->op == 4))
            return WORLD_SCRIPT_VORKATH_BOAT;
        if (t->type == WORLD_NPC_ZULRAH_PRIESTESS && (t->op == 1 || t->op == 3) &&
            world_quest_target_script(w, t, trigger) == WORLD_SCRIPT_NONE)
            return WORLD_SCRIPT_ZULRAH;
    }
    if (t->kind == WORLD_TARGET_NPC && t->type == WORLD_REPAIR_NPC && t->op == WORLD_REPAIR_OP) return trigger == WORLD_TRIGGER_OP ? WORLD_SCRIPT_CHARGE : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_HELD) {
        if (trigger == WORLD_TRIGGER_OP && t->type == WORLD_OBJ_ZUL_ANDRA_TELEPORT && t->op == 1) return WORLD_SCRIPT_ZULRAH;
        if (trigger == WORLD_TRIGGER_OP && world_charge_slot(t) >= 0) return WORLD_SCRIPT_CHARGE;
        const OsrsConsumable* c = world_consumable(t->type);
        return trigger == WORLD_TRIGGER_OP && c && c->op == t->op ? WORLD_SCRIPT_CONSUME : WORLD_SCRIPT_NONE;
    }
    int attack = 0;
    if (t->kind == WORLD_TARGET_NPC) {
        uint8_t aop = world_npc_attack_op(w, t->handle);
        attack = aop && t->op == aop;
    } else if (t->kind == WORLD_TARGET_PLAYER) {
        attack = t->op == WORLD_PLAYER_ATTACK_OP;
    }
    if (!attack || (t->kind == WORLD_TARGET_NPC && world_quest_target_script(w, t, trigger) != WORLD_SCRIPT_NONE)) return WORLD_SCRIPT_NONE;
    return trigger == WORLD_TRIGGER_OP ? WORLD_SCRIPT_ATTACK_OP : WORLD_SCRIPT_ATTACK_AP;
}

/** Attack op: an autocast casts its spell (world_cast), else the weapon attacks (armed magic specials override autocast). */
static inline void world_attack(World* w, uint32_t agent, const WorldTarget* t) {
    const WorldAgent* a = &w->agents[agent];
    uint16_t row = osrs_spec_kind_is_magic(world_spec_kind_armed(a)) ? WORLD_NONE16 : world_autocast(a);
    if (row != WORLD_NONE16) world_cast(w, agent, t, row, (WorldCastMode)a->c.autocast);
    else if (t->kind == WORLD_TARGET_NPC) world_attack_npc(w, agent, t);
    else world_attack_player(w, agent, t);
}

/** Attack ap trigger (rsmod PvNCombatScript attemptCombatAp): standard melee walks on into op range; halberds (range 2), ranged
    stances, powered staves, magic specials and autocasts attack within their attack range of the target's footprint. */
static inline void world_attack_ap(World* w, uint32_t agent, const WorldTarget* t) {
    const WorldAgent* a = &w->agents[agent];
    WorldStyle style = world_style(a);
    int is_halberd = style.type <= MELEE_STYLE_CRUSH && world_weapon_category(a) == WORLD_CATEGORY_HALBERD;
    if (!is_halberd && (style.type != WORLD_TYPE_RANGED || !world_ranged_weapon(a)) && (style.type != WORLD_TYPE_MAGIC || !world_has_powered_staff(a)) &&
        !world_style_autocasts(style) && !osrs_spec_kind_is_magic(world_spec_kind_armed(a))) {
        if (t->kind == WORLD_TARGET_NPC && __builtin_expect(w->minigames_bis != NULL, 0)) {
            uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
            if ((wpn == 2415 || wpn == 2416 || wpn == 2417) && world_can_attack_npc(w, agent, t->handle) &&
                world_minigames_bis_try_god_spell(w, agent, t->handle)) {
                w_reop(w, agent, t, t->op);
                return;
            }
        }
        if (t->kind == WORLD_TARGET_NPC && (world_npc_is_flying_armadyl(world_npc_def_id(w, t->handle)) || world_npc_is_zulrah(world_npc_def_id(w, t->handle)))) {
            w_message(w, agent, WORLD_MSG_CANT_NOW);
            world_attack_stop(w, agent);
            return;
        }
        w_aprange(w, agent, -1);
        return;
    }
    if (is_halberd && t->kind == WORLD_TARGET_NPC &&
        (world_npc_is_flying_armadyl(world_npc_def_id(w, t->handle)) ||
         (world_npc_is_zulrah(world_npc_def_id(w, t->handle)) && !world_can_melee_zulrah(a)))) {
        w_message(w, agent, WORLD_MSG_CANT_NOW);
        world_attack_stop(w, agent);
        return;
    }
    int range = world_attack_ap_range(w, agent, style);
    WorldRect r = world_target_rect(w, t);
    if (encounter_rect_distance(a->p.x, a->p.y, 1, r.x, r.y, r.w) > range) {
        w_aprange(w, agent, (int8_t)range);
        return;
    }
    world_attack(w, agent, t);
}

static inline void world_combat_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t) {
    switch (script) {
        case WORLD_SCRIPT_ATTACK_OP: world_attack(w, agent, t); return;
        case WORLD_SCRIPT_ATTACK_AP: world_attack_ap(w, agent, t); return;
        case WORLD_SCRIPT_DEATH_FALL: world_death_fall(w, agent); return;
        case WORLD_SCRIPT_DEATH_RESPAWN: world_death_respawn(w, agent); return;
        case WORLD_SCRIPT_SIDE_BUTTON: world_side_button(w, agent, t->handle); return;
        case WORLD_SCRIPT_CONSUME: world_consume(w, agent, t); return;
        case WORLD_SCRIPT_GRAVE_LOOT:
            if (t->kind == WORLD_TARGET_IF) {
                if (t->op == 1) w_grave_loot_slot(w, agent, (uint16_t)t->handle);
                else if (t->op == 2) w_grave_loot(w, agent);
            } else if (t->op == 2) w_grave_check(w, agent);
            else w_grave_loot(w, agent);
            return;
        case WORLD_SCRIPT_CHARGE: world_charge_script(w, agent, t); return;
        case WORLD_SCRIPT_GWD_ALTAR: world_gwd_altar(w, agent); return;
        case WORLD_SCRIPT_VORKATH_BOAT: world_vorkath_boat(w, agent, t); return;
        case WORLD_SCRIPT_VORKATH_ICE: world_vorkath_ice_chunks(w, agent, t); return;
        case WORLD_SCRIPT_VORKATH_POKE: world_vorkath_poke(w, agent, t); return;
    }
    world_abort("unknown engine script");
}

/* ---- NPC death ---- */

__attribute__((cold, noinline)) static void world_wildy_boss_die(World* w, uint16_t npc_id);
__attribute__((cold, noinline)) static void world_scorpia_summon(World* w, uint32_t i);
__attribute__((cold, noinline)) static void world_boss_blasts_tick(World* w);

/** Hitpoints reached 0 (rsmod NpcDeath.death): the NPC stops where it stands, ends the single-combat lock of the agents it fought,
    takes no ops, hits or turns and plays its death seq; world_combat_npc_turn drops, credits and despawns it when the seq ends. */
static inline void world_npc_dying(World* w, uint32_t i) {
    WorldNpc* n = &w->npcs[i];
    n->mode = WORLD_NPC_DYING;
    n->dest_x = n->x, n->dest_y = n->y;
    uint16_t id = OSRS_NPC_DEFS[w->combat.npc[i].def].npc_id;
    n->respawn_tick = w->tick + (id == WORLD_NPC_KQ_P1 ? WORLD_KQ_MORPH_TICKS : osrs_npc_death_ticks(world_npc_type(w, i)));
    world_npc_combat_activate(w, i);
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[w->combat.npc[i].def];
    if (__builtin_expect((d->flags & OSRS_NPC_BOSS) != 0, 0)) world_boss_reset(w, i, d->npc_id);
    if (__builtin_expect(w->combat.vorkath_n != 0, 0)) world_vorkath_npc_dying(w, i);
    if (__builtin_expect(w->combat.zulrah_n != 0, 0)) world_zulrah_npc_dying(w, i);
    if (__builtin_expect(w->combat.slayer_boss_n != 0, 0)) world_slayer_boss_npc_dying(w, i);
    if (w->agent_count <= WORLD_MAX_AGENTS) {
        for (uint32_t k = 0; k < w->agent_count; k++)
            if (w->agents[k].c.aggr_npc == i && w->agents[k].c.pvn_last) w->agents[k].c.pvn_last = 0;
    } else {
        const WorldNpcCombat* c = &w->combat.npc[i];
        if (c->target != WORLD_NO_AGENT && w->agents[c->target].c.aggr_npc == i) w->agents[c->target].c.pvn_last = 0;
        if (c->aggr_agent != WORLD_NO_AGENT && w->agents[c->aggr_agent].c.aggr_npc == i) w->agents[c->aggr_agent].c.pvn_last = 0;
        if (c->flags & WORLD_NPC_HERO) {
            const WorldHero* h = &w->combat.heroes[c->hero];
            for (int k = 0; k < WORLD_HERO_COUNT && h->agent[k] != WORLD_NO_AGENT; k++)
                if (w->agents[h->agent[k]].c.aggr_npc == i) w->agents[h->agent[k]].c.pvn_last = 0;
        }
    }
}

static inline void world_kq_morph(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    uint16_t p2 = (uint16_t)osrs_npc_def_index(WORLD_NPC_KQ_P2);
    c->def = p2;
    c->hp = OSRS_NPC_DEFS[p2].hp;
    world_npc_damaged_clear(w, i);
    c->hp_tick = w->tick;
    c->action_clock = w->tick;
    world_npc_show(w, i, WORLD_NPC_KQ_P2);
    n->mode = c->target != WORLD_NO_AGENT ? WORLD_NPC_COMBAT : WORLD_NPC_WANDER;
    world_npc_combat_activate(w, i);
    world_npc_turn_wake(w, i);
}

static inline void world_npc_owned_leave(World* w, uint32_t i);
static inline void world_npc_hit_in(WorldAgent* a, uint32_t i, uint32_t land, int damage, int style, int freeze);

/** Waterbirth Island Dungeon door-support knock-down (wiki Waterbirth Island Dungeon): requires a ranged or magic weapon; a rune
    thrownaxe on the west support with >= 10% special energy spends 10% energy and 1 axe to bounce and knock down all three supports
    for 55 ticks, clearing their dagcave_invisibleblocking tiles. */
__attribute__((cold, noinline)) static void world_wb_support_drop(World* w, uint32_t npc_i) {
    WorldNpc* n = &w->npcs[npc_i];
    uint16_t base = world_npc_spawn(w, npc_i)->npc;
    world_npc_change_type(w, npc_i, (uint16_t)(base + 2), 55);
    uint16_t blk = osrs_world_def_of_cache_id(w->s, WORLD_LOC_WB_INVIS_BLOCK);
    uint32_t tile = osrs_world_pack_tile(n->x, n->y, n->plane);
    for (uint8_t sa = 0; sa < 23 << 2; sa++) {
        WorldLoc l = world_loc_find(w, tile, blk, sa);
        if (l.src != WORLD_NONE32) {
            world_loc_change(w, l.src, WORLD_NONE16, l.tile, l.shape_angle, 55);
            return;
        }
    }
}

__attribute__((cold, noinline)) static void world_wb_support_run(World* w, uint32_t agent, const WorldTarget* t) {
    WorldAgent* a = &w->agents[agent];
    uint16_t wpn = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    uint32_t cat = world_weapon_category(a);
    int ranged = world_ranged_weapon(a) != NULL;
    int magic = world_autocast(a) != WORLD_NONE16 || world_powered_staff(a) != NULL || cat == WORLD_CATEGORY_STAFF || cat == WORLD_CATEGORY_BLADED_STAFF;
    if (!ranged && !magic) {
        w_message(w, agent, WORLD_MSG_TOOL_REQUIRED);
        return;
    }
    uint16_t target_npc = world_npc_spawn(w, t->handle)->npc;
    if (target_npc == WORLD_NPC_WB_DOOR_WEST && wpn == WORLD_OBJ_RUNE_THROWNAXE && a->p.special_energy >= 10) {
        a->p.special_energy -= 10;
        if (!--a->worn.count[OSRS_WEARPOS_RIGHT_HAND]) {
            a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE;
            world_spec_bar_check(a);
        }
        a->worn.rev = osrs_rev_next(a->worn.rev);
        for (uint32_t j = 0; j < w->s->npc_spawn_count; j++) {
            uint16_t id = w->s->npc_spawns[j].npc;
            if (id == WORLD_NPC_WB_DOOR_SOUTH || id == WORLD_NPC_WB_DOOR_WEST || id == WORLD_NPC_WB_DOOR_NORTH)
                world_wb_support_drop(w, j);
        }
        return;
    }
    world_wb_support_drop(w, t->handle);
}

static inline void world_wb_support(World* w, uint32_t agent, const WorldTarget* t) { world_wb_support_run(w, agent, t); }

static inline int world_corp_in_room(const World* w, uint32_t boss_i, const WorldAgent* a) {
    const WorldNpc* n = &w->npcs[boss_i];
    int sy = (int)osrs_world_tile_y(world_npc_spawn(w, boss_i)->tile);
    return a->placed && a->c.life == WORLD_LIFE_ALIVE && a->plane == n->plane && a->p.x >= WORLD_CORP_ROOM_X && abs(a->p.y - sy) <= 20;
}

__attribute__((cold, noinline)) static void world_corp_try_core(World* w, uint32_t boss_i, uint32_t agent) {
    if (w->combat.corp_core.npc != WORLD_NONE32) return;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | boss_i, WORLD_RNG_CORP + 2);
    if (encounter_rand_int(&st, 8)) return;
    uint32_t free_k = 0;
    while (free_k < w->owned_cap && w->owned_by[free_k] != WORLD_NO_AGENT) free_k++;
    if (free_k == w->owned_cap) return;
    const WorldAgent* a = &w->agents[agent];
    uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    uint32_t core = world_npc_spawn_owned(w, agent, WORLD_NPC_DARK_ENERGY_CORE, tile);
    w->combat.npc[core].flags &= (uint8_t)~WORLD_NPC_CAN_ATTACK;
    w->npcs[core].mode = WORLD_NPC_WANDER;
    w->combat.corp_core = (WorldCorpCore){.npc = core, .boss = boss_i, .next_tick = w->tick + 2};
    w->combat.npc[boss_i].action_clock = w->tick + OSRS_NPC_DEFS[w->combat.npc[boss_i].def].attack_speed;
}

/** Dark energy core turn (wiki Dark energy core): drains 5-13 HP from every alive player in a 3x3 around it every 2 ticks (slowed to
    20 ticks while poisoned and adjacent) and heals Corporeal Beast by half the damage dealt (floored); when nobody is adjacent it leaps
    to the northernmost (tie-break easternmost) alive player in the boss chamber. */
__attribute__((cold, noinline)) static void world_corp_core_turn(World* w, uint32_t i) {
    WorldCorpCore* core = &w->combat.corp_core;
    uint32_t boss = core->boss;
    if (boss == WORLD_NONE32 || !world_npc_targetable(&w->npcs[boss])) {
        world_npc_owned_leave(w, i);
        return;
    }
    WorldNpc* n = &w->npcs[i];
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpcCombat* bc = &w->combat.npc[boss];
    uint16_t bmax = OSRS_NPC_DEFS[bc->def].hp;
    int adj = 0;
    uint32_t jump_pick = WORLD_NO_AGENT;
    int best_y = -1, best_x = -1;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        const WorldAgent* a = &w->agents[k];
        if (!world_corp_in_room(w, boss, a)) continue;
        if (world_cheb(n->x, n->y, a->p.x, a->p.y) <= 1) adj = 1;
        if (a->p.y > best_y || (a->p.y == best_y && a->p.x > best_x)) best_y = a->p.y, best_x = a->p.x, jump_pick = k;
    }
    if (jump_pick == WORLD_NO_AGENT) {
        world_npc_owned_leave(w, i);
        return;
    }
    if (w->tick < core->next_tick) return;
    if (adj) {
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_CORP + 3);
        for (uint32_t k = 0; k < w->agent_count; k++) {
            WorldAgent* a = &w->agents[k];
            if (!world_corp_in_room(w, boss, a) || world_cheb(n->x, n->y, a->p.x, a->p.y) > 1) continue;
            int dmg = WORLD_CORP_CORE_MIN + (int)encounter_rand_int(&st, WORLD_CORP_CORE_MAX - WORLD_CORP_CORE_MIN + 1);
            int hp = a->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            world_npc_hit_in(a, i, w->tick + 1, dmg, ATTACK_STYLE_MAGIC, 0);
            int heal = dmg / 2;
            if (heal > 0) {
                uint16_t bhp = world_npc_hp(w, boss);
                bc->hp = (uint16_t)(bhp + heal < bmax ? bhp + heal : bmax);
                world_npc_damaged_sync(w, boss);
            }
        }
        int slowed = c->toxin != 0;
        if (slowed) core->stunned = 1;
        core->next_tick = w->tick + (slowed ? 20u : 2u);
    } else {
        const WorldAgent* dst = &w->agents[jump_pick];
        world_npc_move_to(w, n, (uint32_t)dst->p.x, (uint32_t)dst->p.y, dst->plane);
        core->stunned = 0;
        core->next_tick = w->tick + 2u;
    }
}

/** Corporeal Beast periodic tick (wiki Corporeal Beast/Strategies): every 20 ticks drained stats restore by 1; every 7 ticks stomps any
    alive player standing underneath for 30-51 typeless damage (bypasses protection prayers), heals 5*count HP with 8+ players inside,
    or heals 75 HP and restores drained stats (releasing hero points at full HP and despawning the dark core) when the chamber is empty. */
__attribute__((cold, noinline)) static void world_corp_tick(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    if (w->tick % 20 == 0) {
        if (c->def_drain) c->def_drain--;
        if (c->att_drain) c->att_drain--;
    }
    if (w->tick % 7 != 0) return;
    uint32_t inside = 0;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_CORP + 4);
    for (uint32_t k = 0; k < w->agent_count; k++) {
        WorldAgent* a = &w->agents[k];
        if (!world_corp_in_room(w, i, a)) continue;
        inside++;
        if (a->p.x >= n->x && a->p.x < n->x + n->size && a->p.y >= n->y && a->p.y < n->y + n->size) {
            int dmg = WORLD_CORP_STOMP_MIN + (int)encounter_rand_int(&st, WORLD_CORP_STOMP_MAX - WORLD_CORP_STOMP_MIN + 1);
            int hp = a->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            world_npc_hit_in(a, i, w->tick + 1, dmg, ATTACK_STYLE_MELEE, 0);
        }
    }
    if (!inside) {
        if (w->combat.corp_core.boss == i && w->combat.corp_core.npc != WORLD_NONE32) world_npc_owned_leave(w, w->combat.corp_core.npc);
        uint16_t hp = world_npc_hp(w, i);
        c->hp = (uint16_t)(hp + 75u >= d->hp ? d->hp : hp + 75u);
        world_npc_damaged_sync(w, i);
        c->def_drain = c->def_drain > 10 ? (uint16_t)(c->def_drain - 10) : 0;
        c->att_drain = c->att_drain > 10 ? (uint16_t)(c->att_drain - 10) : 0;
        if (c->hp == d->hp) {
            c->def_drain = c->att_drain = 0;
            world_hero_release(w, i);
        }
    } else if (inside >= 8) {
        uint16_t hp = world_npc_hp(w, i);
        uint32_t heal = 5u * inside;
        c->hp = (uint16_t)(hp + heal >= d->hp ? d->hp : hp + heal);
        world_npc_damaged_sync(w, i);
    }
}

/** The end of the death seq (rsmod NpcDeath.deathWithDrops): drops from the def's table at the NPC's tile for its hero, the hero's
    quest kill trigger, and the spawn despawns until its respawn tick. Loot follows rsmod/LostCity lootdrop_duration: tradeables
    reveal at 100, everything despawns at 200, untradeables never reveal. */
__attribute__((noinline)) static void world_npc_die(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    uint32_t hero = world_hero(w, i);
    if (i == w->combat.corp_core.npc) w->combat.corp_core = (WorldCorpCore){.npc = WORLD_NONE32, .boss = WORLD_NONE32};
    if (d->npc_id == WORLD_NPC_CORPOREAL_BEAST && w->combat.corp_core.boss == i && w->combat.corp_core.npc != WORLD_NONE32)
        world_npc_owned_leave(w, w->combat.corp_core.npc);
    if (hero != WORLD_NO_AGENT && d->drop_table != OSRS_DROP_TABLE_NONE) {
        int is_vorkath = d->npc_id == WORLD_NPC_VORKATH_AWAKE;
        int is_zulrah = world_npc_is_zulrah(d->npc_id);
        int is_hydra = d->npc_id == 8615;
        int is_instanced = is_vorkath || is_zulrah || is_hydra;
        uint32_t tile = is_vorkath ? world_vorkath_drop_tile(w, i, hero)
                      : is_zulrah  ? world_zulrah_drop_tile(w, i, hero)
                      : is_hydra   ? world_slayer_boss_drop_tile(w, i, hero)
                                   : osrs_world_pack_tile(n->x, n->y, n->plane);
        int sigil_dropped = 0;
        if (d->npc_id == WORLD_NPC_CORPOREAL_BEAST && !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_CORP), 585)) {
            uint32_t pick = world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_CORP + 1), 7);
            uint16_t sigil = pick < 3 ? WORLD_OBJ_SPECTRAL_SIGIL : pick < 6 ? WORLD_OBJ_ARCANE_SIGIL : WORLD_OBJ_ELYSIAN_SIGIL;
            world_obj_add(w, sigil, 1, tile, hero, WORLD_LOOT_REVEAL_TICKS, WORLD_LOOT_DESPAWN_TICKS);
            sigil_dropped = 1;
        }
        if (!sigil_dropped) {
            WorldDrop drops[WORLD_DROP_CAP];
            uint32_t area = world_area_at(w, n->x, n->y, n->plane);
            const OsrsQuestVars* q = w->agents[hero].quest;
            uint16_t ring = w->agents[hero].worn.obj[OSRS_WEARPOS_RING];
            uint8_t row_worn = (uint8_t)(ring == 2572u || (ring >= 11980u && ring <= 11988u && !(ring & 1u)) ||
                                         ring == 12785u || (ring >= 20786u && ring <= 20790u));
            WorldDropWhere where = {(area & OSRS_WORLD_AREA_WILDERNESS) != 0, (uint8_t)world_in_catacombs(n->x, n->y),
                                    (uint8_t)world_in_chaos_talisman_area(n->x, n->y), osrs_quest_status(q, OSRS_QUEST_LEGENDS) == OSRS_QUEST_DONE,
                                    osrs_quest_status(q, OSRS_QUEST_TAIBWOWANNAITRIO) != OSRS_QUEST_NOT_STARTED, row_worn};

            WorldDropRng r = {w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_DROP, 0};
            int k = world_drop_table(d->drop_table, where, &r, drops, 0, WORLD_DROP_CAP, 0);
            uint32_t despawn = is_vorkath || is_hydra ? WORLD_VORKATH_LOOT_DESPAWN
                             : is_zulrah              ? WORLD_ZULRAH_LOOT_DESPAWN
                                                      : WORLD_LOOT_DESPAWN_TICKS;
            for (int j = 0; j < k; j++) {
                uint16_t obj = (d->npc_id == 499 && drops[j].obj == 2513) ? 3140u : drops[j].obj;
                world_obj_add(w, obj, drops[j].count, tile, hero,
                              !is_instanced && osrs_obj_has(obj, OSRS_OBJ_TRADEABLE) ? WORLD_LOOT_REVEAL_TICKS : WORLD_NONE32, despawn);
            }
        }
    }
    if (hero != WORLD_NO_AGENT) {
        w->tally[hero].kills++;
        world_quest_kill(w, hero, i);
        world_slayer_kill(w, hero, i, c->def);
    }
    world_hero_release(w, i);
    if (d->npc_id == WORLD_NPC_KQ_P2) {
        c->def = (uint16_t)osrs_npc_def_index(WORLD_NPC_KQ_P1);
        d = &OSRS_NPC_DEFS[c->def];
        world_npc_show(w, i, WORLD_NPC_KQ_P1);
    }
    c->hp = d->hp;
    world_npc_damaged_clear(w, i);
    c->def_drain = c->att_drain = c->magic_def_drain = c->burn_remaining = 0;
    c->burn_tick = 0;
    c->target = c->aggr_agent = WORLD_NO_AGENT;
    c->retal_tick = c->last_combat = c->action_clock = c->lock_until = c->frozen_until = c->immune_until = 0;
    c->toxin = 0, c->toxin_level = 0;
    if (__builtin_expect(d->flags & OSRS_NPC_BOSS, 0)) world_wildy_boss_die(w, d->npc_id);
    w->npcs[i].flags &= (uint8_t)~WORLD_NPC_FROZEN;
    if (__builtin_expect((d->flags & OSRS_NPC_BOSS) != 0, 0)) world_boss_reset(w, i, d->npc_id);
    /* Despawn releases the instance owner, who need not be the loot hero. */
    uint32_t owner = world_npc_owner(w, i);
    world_npc_despawn(w, i);
    if (__builtin_expect(d->npc_id == WORLD_NPC_VORKATH_AWAKE, 0)) world_vorkath_npc_die(w, i, owner);
    if (__builtin_expect(world_npc_is_zulrah(d->npc_id), 0)) world_zulrah_npc_die(w, i, owner);
    if (__builtin_expect(w->combat.slayer_boss_n != 0, 0)) world_slayer_boss_npc_die(w, i, owner);
    if (__builtin_expect(d->npc_id >= 11290 && d->npc_id <= 11293 && hero != WORLD_NO_AGENT, 0))
        world_nex_moons_on_zaros_kill(w, hero, d->npc_id);
    if (__builtin_expect(w->minigames_bis != NULL && hero != WORLD_NO_AGENT &&
                         ((d->npc_id >= 2463 && d->npc_id <= 2468) || (d->npc_id >= 2137 && d->npc_id <= 2142)), 0))
        world_minigames_bis_on_cyclops_kill(w, hero, i, d->npc_id);
}

/** An owned spawn whose owner left it (world_npc_owned_lost): gone without loot or a kill, its fight forgotten. */
static inline void world_npc_owned_leave(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (i == w->combat.corp_core.npc) w->combat.corp_core = (WorldCorpCore){.npc = WORLD_NONE32, .boss = WORLD_NONE32};
    uint32_t owner = w->owned_by[i - w->s->npc_spawn_count];
    if (owner != WORLD_NO_AGENT && w->agents[owner].c.aggr_npc == i && w->agents[owner].c.pvn_last) w->agents[owner].c.pvn_last = 0;
    world_hero_release(w, i);
    c->target = c->aggr_agent = WORLD_NO_AGENT;
    world_npc_despawn(w, i);
}

/** Treus Dayth teleports across his room when struck (1 in 3, 1 in 2 at half HP or below; immune to freeze; wiki Treus Dayth). */
static inline void world_treus_hit(World* w, uint32_t i) {
    static const uint16_t SPOT[][2] = {
        {2780, 4462}, {2787, 4462}, {2795, 4462}, {2781, 4460}, {2784, 4457}, {2793, 4457}, {2783, 4454}, {2790, 4454},
        {2794, 4454}, {2786, 4452}, {2790, 4452}, {2784, 4449}, {2790, 4449}, {2784, 4447}, {2792, 4447}, {2786, 4445}, {2790, 4445},
    };
    WorldNpc* n = &w->npcs[i];
    const WorldNpcCombat* c = &w->combat.npc[i];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    if (encounter_rand_int(&st, c->hp * 2 <= OSRS_NPC_DEFS[c->def].hp ? 2 : 3)) return;
    int k = (int)encounter_rand_int(&st, (int)(sizeof(SPOT) / sizeof(SPOT[0])));
    if (SPOT[k][0] == n->x && SPOT[k][1] == n->y) k = (k + 1) % (int)(sizeof(SPOT) / sizeof(SPOT[0]));
    world_npc_move_to(w, n, SPOT[k][0], SPOT[k][1], n->plane);
}

static inline void world_mole_hit(World* w, uint32_t i, int damage) {
    static const uint16_t SPOT[12][2] = {
        {1760, 5183}, {1736, 5223}, {1777, 5235}, {1739, 5150}, {1769, 5148}, {1750, 5195},
        {1778, 5207}, {1774, 5173}, {1760, 5162}, {1753, 5151}, {1746, 5171}, {1741, 5206},
    };
    WorldNpcCombat* c = &w->combat.npc[i];
    if (damage <= 0 || c->hp * 2 > OSRS_NPC_DEFS[c->def].hp) return;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    if (encounter_rand_int(&st, WORLD_MOLE_BURROW_CHANCE)) return;
    WorldNpc* n = &w->npcs[i];
    int k = (int)encounter_rand_int(&st, 12);
    if (world_cheb(n->x, n->y, SPOT[k][0], SPOT[k][1]) <= 4) k = (k + 1) % 12;
    world_npc_move_to(w, n, SPOT[k][0], SPOT[k][1], n->plane);
    world_npc_disengage(w, i, WORLD_NPC_WANDER);
    c->retal_tick = 0;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        if (w->agents[a].ix.kind == WORLD_TARGET_NPC && w->agents[a].ix.handle == i) w->agents[a].ix.kind = WORLD_TARGET_NONE;
        if (w->agents[a].c.aggr_npc == i && w->agents[a].c.pvn_last) w->agents[a].c.pvn_last = 0;
    }
}

static inline void world_hunt_grid_insert_tag(World* w, uint32_t k, uint32_t tag) {
    for (uint32_t s = ((tag >> 8) * 0x9E3779B1u) >> 23;; s = (s + 1) & WORLD_HUNT_MASK) {
        uint32_t v = w->hunt_slot[s];
        if (!v) {
            w->hunt_slot[s] = tag | (k + 1u);
            w->hunt_next[k] = WORLD_HUNT_SMALL_END;
            w->hunt_used[w->hunt_used_n++] = (uint16_t)s;
            return;
        }
        if ((v & ~0xFFu) == tag) {
            w->hunt_next[k] = (uint8_t)((v & 0xFFu) - 1u);
            w->hunt_slot[s] = tag | (k + 1u);
            return;
        }
    }
}

static inline uint32_t world_hunt_grid_key(uint32_t cx, uint32_t cy, uint32_t plane) {
    return ((plane << 22) | ((cx & 0x7FFu) << 11) | (cy & 0x7FFu)) + 1u;
}

static inline void world_hunt_grid_grow(World* w) {
    uint32_t old_bits = w->combat.hunt_bits, new_bits = old_bits + 1;
    uint32_t new_cap = 1u << new_bits, mask = new_cap - 1;
    uint32_t* nk = (uint32_t*)calloc(new_cap, sizeof(uint32_t));
    uint32_t* nh = (uint32_t*)malloc(new_cap * sizeof(uint32_t));
    uint32_t* nu = (uint32_t*)malloc(new_cap * sizeof(uint32_t));
    if (!nk || !nh || !nu) world_abort("hunt grid grow failed");
    uint32_t un = 0;
    for (uint32_t i = 0; i < w->combat.hunt_used_n; i++) {
        uint32_t os = w->combat.hunt_cell_used[i];
        uint32_t key = w->combat.hunt_cell_key[os];
        uint32_t j = (key * 0x9E3779B1u) >> (32 - new_bits);
        while (nk[j]) j = (j + 1) & mask;
        nk[j] = key;
        nh[j] = w->combat.hunt_cell_head[os];
        nu[un++] = j;
    }
    free(w->combat.hunt_cell_key);
    free(w->combat.hunt_cell_head);
    free(w->combat.hunt_cell_used);
    w->combat.hunt_cell_key = nk;
    w->combat.hunt_cell_head = nh;
    w->combat.hunt_cell_used = nu;
    w->combat.hunt_bits = new_bits;
    w->combat.hunt_used_n = un;
}

static inline void world_hunt_grid_build(World* w) {
    if (!w->combat.hunt_cell_key) return;
    for (uint32_t i = 0; i < w->combat.hunt_used_n; i++) w->combat.hunt_cell_key[w->combat.hunt_cell_used[i]] = 0;
    w->combat.hunt_used_n = 0;
    const WorldHuntPos* hp = w->combat.hunt_pos;
    for (uint32_t r = w->agent_count; r > 0; r--) {
        uint32_t k = r - 1;
        int32_t hx = hp[k].hx;
        if (hx == WORLD_HUNT_NOWHERE) continue;
        uint32_t x = (uint32_t)hx & 0x7FFFu, plane = (uint32_t)hx >> 15, y = (uint32_t)hp[k].hy;
        uint32_t key = world_hunt_grid_key(x >> 3, y >> 3, plane);
        for (;;) {
            uint32_t mask = (1u << w->combat.hunt_bits) - 1;
            uint32_t j = (key * 0x9E3779B1u) >> (32 - w->combat.hunt_bits);
            for (;; j = (j + 1) & mask) {
                if (w->combat.hunt_cell_key[j] == key) {
                    w->combat.hunt_agent_next[k] = w->combat.hunt_cell_head[j];
                    w->combat.hunt_cell_head[j] = k;
                    goto inserted;
                }
                if (!w->combat.hunt_cell_key[j]) {
                    if (w->combat.hunt_used_n + 1 > (1u << w->combat.hunt_bits) / 4 * 3) {
                        world_hunt_grid_grow(w);
                        break;
                    }
                    w->combat.hunt_cell_key[j] = key;
                    w->combat.hunt_cell_head[j] = k;
                    w->combat.hunt_agent_next[k] = WORLD_NO_AGENT;
                    w->combat.hunt_cell_used[w->combat.hunt_used_n++] = j;
                    goto inserted;
                }
            }
        }
    inserted:;
    }
    w->combat.hunt_dirty = 0;
}

static inline uint32_t world_hunt_grid_head(const World* w, uint32_t cx, uint32_t cy, uint32_t plane) {
    uint32_t key = world_hunt_grid_key(cx, cy, plane);
    uint32_t mask = (1u << w->combat.hunt_bits) - 1;
    for (uint32_t j = (key * 0x9E3779B1u) >> (32 - w->combat.hunt_bits);; j = (j + 1) & mask) {
        if (w->combat.hunt_cell_key[j] == key) return w->combat.hunt_cell_head[j];
        if (!w->combat.hunt_cell_key[j]) return WORLD_NO_AGENT;
    }
}

static inline void world_hunt_grid_rebuild(World* w) {
    if (w->combat.hunt_cell_key) {
        for (uint32_t k = 0; k < w->agent_count; k++) world_agent_hunt_sync(w, k);
        w->combat.hunt_dirty = 1;
        return;
    }
    for (uint32_t u = 0; u < w->hunt_used_n; u++) w->hunt_slot[w->hunt_used[u]] = 0;
    w->hunt_used_n = 0;
    for (uint32_t k = w->agent_count; k-- > 0;) {
        world_agent_hunt_sync(w, k);
        if (w->hunt_tag[k] != WORLD_NONE32) world_hunt_grid_insert_tag(w, k, w->hunt_tag[k]);
    }
    w->combat.hunt_dirty = 0;
}

/** Refreshes the small hunt grid when dirty, expires boss hazards/blasts, and lands player hits due this tick on NPCs,
    attackers in PID order. */
static inline void world_combat_npc_phase(World* w) {
    if (__builtin_expect(w->combat.boss_hazards_n != 0, 0)) world_boss_hazards_expire(w);
    if (__builtin_expect(w->combat.vorkath_n != 0, 0)) world_vorkath_tick(w);
    if (__builtin_expect(w->combat.zulrah_n != 0, 0)) world_zulrah_tick(w);
    if (__builtin_expect(w->combat.slayer_boss_n != 0, 0)) world_slayer_boss_tick(w);
    if (!w->combat.hunt_cell_key && w->combat.hunt_dirty) {
        for (uint32_t u = 0; u < w->hunt_used_n; u++) w->hunt_slot[w->hunt_used[u]] = 0;
        w->hunt_used_n = 0;
        for (uint32_t k = w->agent_count; k-- > 0;)
            if (w->hunt_tag[k] != WORLD_NONE32) world_hunt_grid_insert_tag(w, k, w->hunt_tag[k]);
        w->combat.hunt_dirty = 0;
    }
    if (__builtin_expect(w->combat.boss_blast_n, 0)) world_boss_blasts_tick(w);
    if (!w->combat.out_npc_hits) return;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        WorldCombatAgent* a = &w->agents[w->pid_order[k]].c;
        for (int h = 0; h < a->out_n;) {
            WorldHitOut hit = a->q->out[h];
            if (hit.kind != WORLD_HIT_NPC || hit.tick > w->tick) {
                h++;
                continue;
            }
            a->q->out[h] = a->q->out[--a->out_n];
            int hit_is_max = world_hit_max_pop(&w->combat.hit_max_mask[w->pid_order[k]], h, a->out_n);
            w->combat.out_npc_hits--;
            const WorldNpc* n = &w->npcs[hit.target];
            if (hit.drop != OSRS_OBJ_NONE) world_ammo_drop(w, hit.drop, w->pid_order[k], n->x, n->y, n->plane);
            if (!world_npc_targetable(n)) continue;
            if (world_boss_dispatch_land_hit(w, w->pid_order[k], &hit)) continue;
            WorldNpcCombat* c = &w->combat.npc[hit.target];
            world_npc_combat_activate(w, hit.target);
            uint16_t hp = world_npc_hp(w, hit.target);
            uint32_t attacker = w->pid_order[k];
            c->hp = world_slayer_land(w, attacker, c->def, hp, hit.damage, hit.finish);
            world_hero_land(w, attacker, &hit, hp, c->hp);
            world_npc_damaged_sync(w, hit.target);
            if (__builtin_expect(w->combat.slayer_boss_n != 0, 0)) world_slayer_boss_on_hit(w, attacker, hit.target, hp, c->hp);
            world_combat_event_hit(w, attacker, WORLD_ENTITY_NPC | hit.target, hit.finish ? hp : hit.damage, WORLD_SWING_WEAPON, hit_is_max && !hit.finish);
            if (hit.ancient) world_ancient_land(w, attacker, hit.target, &hit);
            if (__builtin_expect(hit.flags | hit.burn | (!hit.ancient ? hit.poison : 0), 0)) {
                WorldAgent* att = &w->agents[attacker];
                if (hit.flags & WORLD_HIT_F_BLOOD_FURY) world_gear_agent_heal(att, hit.damage * 3 / 10, 0);
                if (hit.flags & WORLD_HIT_F_GUTHAN) world_gear_agent_heal(att, hit.damage, 0);
                if (hit.flags & WORLD_HIT_F_GUTHAN_DAMNED) world_gear_agent_heal(att, hit.damage, 10);
                if (hit.flags & WORLD_HIT_F_BLOOD_FOLLOWUP) world_gear_agent_heal(att, 25, 0);
                if (!c->hp && (hit.flags & WORLD_HIT_F_PURGING_KILL)) {
                    att->p.special_energy += 25;
                    if (att->p.special_energy > 100) att->p.special_energy = 100;
                }
                if (c->hp) {
                    if (hit.burn) world_gear_npc_burn_apply(w, hit.target, hit.burn);
                    if (hit.flags & WORLD_HIT_F_ECLIPSE_BURN) world_gear_npc_burn_apply(w, hit.target, 10);
                    if (!hit.ancient && hit.poison) world_toxin_poison_npc(w, hit.target, hit.poison);
                    if (hit.flags & WORLD_HIT_F_BLOOD_SACRIFICE) {
                        WorldHitOut* f = world_out_hit(w, attacker, WORLD_HIT_NPC, hit.target, w->tick + 8u, 25);
                        f->flags |= WORLD_HIT_F_BLOOD_FOLLOWUP;
                    }
                }
            }
            if (c->hp) world_slayer_auto_finish(w, attacker, hit.target, c->def, c->hp);
            if (!c->hp && (n->flags & WORLD_NPC_QUEST_DEATH)) world_quest_npc_death(w, attacker, hit.target);
            if (!c->hp) world_npc_dying(w, hit.target);
            else if (OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_TREUS_DAYTH) world_treus_hit(w, hit.target);
            else {
                if (hit.freeze) world_npc_freeze(w, hit.target, hit.freeze);
                if (OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_GIANT_MOLE) world_mole_hit(w, hit.target, hit.damage);
                if (__builtin_expect(OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_SCORPIA, 0) &&
                    c->hp * 2 < OSRS_NPC_DEFS[c->def].hp && !w->combat.scorpia.summoned)
                    world_scorpia_summon(w, hit.target);
                if (__builtin_expect(OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_CORPOREAL_BEAST, 0) && hit.damage >= WORLD_CORP_CORE_HIT_MIN)
                    world_corp_try_core(w, hit.target, w->pid_order[k]);
            }
        }
    }
}

/* ---- NPC combat AI ---- */

static inline int world_npc_style(uint8_t styles) {
    return styles & OSRS_NPC_STYLE_MAGIC ? ATTACK_STYLE_MAGIC : styles & OSRS_NPC_STYLE_RANGED ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MELEE;
}

static inline int world_npc_melee_type(uint8_t styles) {
    return styles & OSRS_NPC_STYLE_STAB ? MELEE_STYLE_STAB : styles & OSRS_NPC_STYLE_SLASH ? MELEE_STYLE_SLASH : MELEE_STYLE_CRUSH;
}

/** NPC attack reach: melee is the op rectangle (cardinal, walls block), ranged and magic are attack range with sight. */
static inline int world_npc_reaches(const World* w, const WorldNpc* n, const WorldAgent* a, int style, int range) {
    if (style == ATTACK_STYLE_MELEE) {
        if ((int)a->p.x < (int)n->x - 1 || (int)a->p.x > (int)n->x + (int)n->size ||
            (int)a->p.y < (int)n->y - 1 || (int)a->p.y > (int)n->y + (int)n->size)
            return 0;
        OsrsLocReach entity = {OSRS_REACH_SHAPE_ENTITY, 0, n->size, n->size, 0};
        return osrs_reach_size1(world_flags(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), a->p.x, a->p.y, n->x, n->y, &entity);
    }
    int d = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    return d >= 1 && d <= range && world_line_of_sight(w, a->plane, a->p.x, a->p.y, n->x, n->y, n->size, n->size);
}

/** Ticks from an NPC's projectile launch to its hit on a player distance tiles away: the projanim's flight in client cycles
    (delay + length + step * distance) over 30, floored (OpenRune NvPCombat queues 1 + cycles / 30 on the player's strong queue, which
    counts its first tick down the tick it is added; LostCity npc_combat_magic.rs2 queues duration / 30). */
static inline int world_projanim_ticks(const OsrsProjAnim* p, int distance) { return (p->delay + p->length + p->step * distance) / 30; }

/** The style NPC i attacks agent a with this turn: the def's (world_npc_style), but Kamil and Fareed melee where melee reaches and cast
    elsewhere, and Dessous sends his bats (magic) at a target praying Protect from Melee, else melee. */
static inline int world_npc_fight_style(const World* w, const WorldNpc* n, const WorldAgent* a, const OsrsNpcDef* d) {
    switch (d->npc_id) {
        case WORLD_NPC_FAREED:
        case WORLD_NPC_KAMIL:
        case WORLD_NPC_MUTANT_TARN:
        case WORLD_NPC_CORPOREAL_BEAST: return world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) ? ATTACK_STYLE_MELEE : ATTACK_STYLE_MAGIC;
        case WORLD_NPC_DESSOUS: return osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MELEE ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_MELEE;
        case WORLD_NPC_TREUS_DAYTH: return world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) && !(w->tick & 3) ? ATTACK_STYLE_MELEE : ATTACK_STYLE_RANGED;
        case WORLD_NPC_MOSS_GUARDIAN: return ATTACK_STYLE_MELEE;
        case WORLD_NPC_SLASH_BASH:
        case WORLD_NPC_CRAZY_ARCH:
        case WORLD_NPC_DERANGED_ARCH: return world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) ? ATTACK_STYLE_MELEE : ATTACK_STYLE_RANGED;
        case WORLD_NPC_AGRITH_NAAR:
            return world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) && osrs_prayer_overhead(a->c.prayers_on) != PRAYER_PROTECT_MELEE
                       ? ATTACK_STYLE_MELEE
                       : ATTACK_STYLE_MAGIC;
        case WORLD_NPC_KQ_P1:
        case WORLD_NPC_KQ_P2:
        case WORLD_NPC_KBD: return ATTACK_STYLE_MAGIC;
        case WORLD_NPC_ICE_TROLL_KING:
            if (!world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1)) return ATTACK_STYLE_RANGED;
            if (osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MELEE) return ATTACK_STYLE_MELEE;
            return (w->tick & 3) == 2 ? ATTACK_STYLE_MAGIC : (w->tick & 3) == 3 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MELEE;
        default: return world_npc_style(d->styles);
    }
}

static inline void world_npc_hit_in_ex_cue(WorldAgent* a, uint32_t i, uint32_t land, int damage, int style, int melee_type, int freeze, uint8_t vis_cue) {
    if (a->c.in_n == WORLD_HITS_IN) world_abort("inbound hit queue full");
    WorldHitIn h;
    h.tick = land;
    h.source = i;
    h.damage = (int16_t)damage;
    h.style = (uint8_t)style;
    h.freeze = (uint8_t)freeze;
    h.melee_type = (uint8_t)melee_type;
    h.vis_cue = vis_cue;
    h.pad1 = 0;
    h.pad2 = 0;
    a->c.q->in[a->c.in_n++] = h;
}

static inline void world_npc_hit_in_ex(WorldAgent* a, uint32_t i, uint32_t land, int damage, int style, int melee_type, int freeze) {
    world_npc_hit_in_ex_cue(a, i, land, damage, style, melee_type, freeze, WORLD_CUE_NONE);
}

static inline void world_npc_hit_in_cue(WorldAgent* a, uint32_t i, uint32_t land, int damage, int style, int freeze, uint8_t vis_cue) {
    world_npc_hit_in_ex_cue(a, i, land, damage, style, MELEE_STYLE_SLASH, freeze, vis_cue);
}

static inline void world_npc_hit_in(WorldAgent* a, uint32_t i, uint32_t land, int damage, int style, int freeze) {
    world_npc_hit_in_ex_cue(a, i, land, damage, style, MELEE_STYLE_SLASH, freeze, WORLD_CUE_NONE);
}

static inline int world_gmaul_target_ready(const World* w, uint32_t agent, uint8_t target_kind, uint32_t target) {
    const WorldAgent* a = &w->agents[agent];
    if (target_kind == WORLD_TARGET_NPC) {
        if (target >= w->npc_count) return 0;
        const WorldNpc* n = &w->npcs[target];
        if (!world_npc_targetable(n) || !world_npc_attack_op(w, target) || !world_can_attack_npc(w, agent, target)) return 0;
        if (world_npc_is_flying_armadyl(world_npc_def_id(w, target)) || world_npc_is_zulrah(world_npc_def_id(w, target))) return 0;
        return world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1);
    }
    if (target_kind == WORLD_TARGET_PLAYER) {
        if (target >= w->agent_count || target == agent) return 0;
        const WorldAgent* b = &w->agents[target];
        if (!b->placed || b->c.life != WORLD_LIFE_ALIVE || b->plane != a->plane || !world_can_attack_player(w, agent, target)) return 0;
        OsrsLocReach entity = {OSRS_REACH_SHAPE_ENTITY, 0, 1, 1, 0};
        return osrs_reach_size1(world_flags(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), a->p.x, a->p.y, b->p.x, b->p.y, &entity);
    }
    return 0;
}

static inline void world_gmaul_fire_hit(World* w, uint32_t agent, OsrsSpecKind kind, uint8_t target_kind, uint32_t target) {
    WorldAgent* a = &w->agents[agent];
    WorldStyle style = world_style(a);
    WorldWorn worn = world_worn(a);
    a->c.spec_obj = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    if (target_kind == WORLD_TARGET_NPC) {
        WorldNpcCombat* c = &w->combat.npc[target];
        uint16_t hp = world_npc_hp(w, target);
        int idle = world_npc_regen_idle(c);
        world_combat_event(w, WORLD_EVENT_ATTACK, agent, WORLD_ENTITY_NPC | target, 0, WORLD_SWING_SPEC,
                           (uint32_t)world_spec_item(a->c.spec_obj), world_stance_slot(a));
        world_charge_melee(w, agent);
        world_spec_npc(w, agent, target, kind, style, &worn, hp);
        world_npc_engaged(w, agent, target, idle, w->tick + 1);
    } else if (target_kind == WORLD_TARGET_PLAYER) {
        const WorldAgent* b = &w->agents[target];
        WorldWorn bworn = world_worn(b);
        world_pvp_open(w, agent, target);
        uint32_t land = w->tick + world_pvp_pid(w, agent, target);
        world_combat_event(w, WORLD_EVENT_ATTACK, agent, target, 0, WORLD_SWING_SPEC,
                           (uint32_t)world_spec_item(a->c.spec_obj), world_stance_slot(a));
        world_spec_player(w, agent, target, kind, style, &worn, &bworn, land);
        world_pvp_close(w, agent, target, land);
    }
}

static inline uint32_t world_gwd_pick_target(const World* w, uint32_t i, WorldGwdRoomId room) {
    uint32_t pick = WORLD_NO_AGENT, seen = 0;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        const WorldAgent* a = &w->agents[k];
        if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_gwd_in_room(room, a->p.x, a->p.y, a->plane)) continue;
        if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = k;
    }
    return pick;
}

static inline void world_gwd_kree_knockback(World* w, const WorldNpc* n, uint32_t agent) {
    WorldAgent* b = &w->agents[agent];
    int cx = n->x + n->size / 2, cy = n->y + n->size / 2;
    int dx = (b->p.x > cx) - (b->p.x < cx), dy = (b->p.y > cy) - (b->p.y < cy);
    if (!dx && !dy) dx = 1;
    int cand[3][2] = {{dx, dy}, {dx, 0}, {0, dy}};
    uint8_t mask = world_step_mask(w, (uint32_t)b->p.x, (uint32_t)b->p.y, b->plane);
    for (int k = 0; k < 3; k++) {
        int sx = cand[k][0], sy = cand[k][1];
        if ((!sx && !sy) || !(mask & world_step_bit(sx, sy))) continue;
        int nx = b->p.x + sx, ny = b->p.y + sy;
        if (!world_gwd_in_room(WORLD_GWD_ARMADYL, nx, ny, b->plane)) continue;
        int ox = b->p.x, oy = b->p.y;
        world_agent_place(w, agent, (uint32_t)nx, (uint32_t)ny, b->plane);
        w->combat.hunt_pos[agent].tile = osrs_world_pack_tile((uint32_t)nx, (uint32_t)ny, b->plane);
        w->combat.hunt_pos[agent].area = world_agent_area(w, b);
        w->combat.hunt_pos[agent].hx = nx | b->plane << 15;
        w->combat.hunt_pos[agent].hy = ny;
        if ((ox >> 3) != (nx >> 3) || (oy >> 3) != (ny >> 3)) world_hunt_grid_rebuild(w);
        return;
    }
}

static inline void world_gwd_aoe(World* w, uint32_t i, WorldGwdRoomId room, int att_roll, int att_style, int def_style, int min_hit, int max_hit,
                                 int knockback, uint32_t* st) {
    const WorldNpc* n = &w->npcs[i];
    for (uint32_t k = 0; k < w->agent_count; k++) {
        WorldAgent* b = &w->agents[k];
        if (!b->placed || b->c.life != WORLD_LIFE_ALIVE || !world_gwd_in_room(room, b->p.x, b->p.y, b->plane)) continue;
        world_charge_combat(w, k);
        WorldWorn bworn = world_worn(b);
        int def_roll = world_player_def_roll(b, &bworn, def_style, 0);
        int raw = min_hit + encounter_rand_int(st, max_hit - min_hit + 1);
        int hit = encounter_roll_hit_chance(st, att_roll, def_roll);
        int damage = hit ? raw : 0;
        damage = encounter_resolve_protect_at_throw(damage, osrs_prayer_overhead(b->c.prayers_on), att_style).frozen_damage;
        int hp = b->p.current[OSRS_SKILL_HITPOINTS];
        if (damage > hp) damage = hp;
        int distance = encounter_rect_distance(n->x, n->y, n->size, b->p.x, b->p.y, 1);
        uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(distance, 0, encounter_projectile_delay_kind_for_style((AttackStyle)att_style));
        uint8_t atk_cue = world_style_cue(att_style);
        world_npc_hit_in_cue(b, i, land, damage, att_style, 0, (att_style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, k, att_style == ATTACK_STYLE_MAGIC && !hit ? WORLD_SWING_SPLASH : WORLD_SWING_NPC, 0, 0, land, atk_cue);
        b->c.pvn_last = w->tick;
        b->c.aggr_npc = i;
        b->c.retal_tick = land > w->tick ? land : w->tick + 1;
        b->c.retal_kind = WORLD_HIT_NPC;
        b->c.retal_source = i;
        if (knockback) world_gwd_kree_knockback(w, n, k);
    }
}

__attribute__((cold, noinline)) static void world_gwd_attack(World* w, uint32_t i, uint32_t agent, WorldGwdRoomId room, int style) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    if (style != ATTACK_STYLE_MELEE) {
        if (room == WORLD_GWD_BANDOS)
            world_gwd_aoe(w, i, room, osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged), ATTACK_STYLE_RANGED, ATTACK_STYLE_RANGED,
                          WORLD_GRAARDOR_RANGED_MIN, WORLD_GRAARDOR_RANGED_MAX, 0, &st);
        else if (room == WORLD_GWD_SARADOMIN)
            world_gwd_aoe(w, i, room, osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic), ATTACK_STYLE_MAGIC, ATTACK_STYLE_MAGIC,
                          WORLD_ZILYANA_MAGIC_MIN, WORLD_ZILYANA_MAGIC_MAX, 0, &st);
        else if (room == WORLD_GWD_ZAMORAK)
            world_gwd_aoe(w, i, room, osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic), ATTACK_STYLE_MAGIC, ATTACK_STYLE_MAGIC,
                          WORLD_KRIL_MAGIC_MIN, WORLD_KRIL_MAGIC_MAX, 0, &st);
        else if (style == ATTACK_STYLE_MAGIC)
            world_gwd_aoe(w, i, room, osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic), ATTACK_STYLE_MAGIC, ATTACK_STYLE_RANGED,
                          0, WORLD_KREE_MAGIC_MAX, 1, &st);
        else
            world_gwd_aoe(w, i, room, osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged), ATTACK_STYLE_RANGED, ATTACK_STYLE_RANGED,
                          0, WORLD_KREE_RANGED_MAX, 1, &st);
        c->action_clock = w->tick + d->attack_speed;
        return;
    }
    WorldAgent* a = &w->agents[agent];
    world_charge_combat(w, agent);
    WorldWorn worn = world_worn(a);
    OverheadPrayer over = osrs_prayer_overhead(a->c.prayers_on);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS], damage = 0, hit = 1;
    int slam = room == WORLD_GWD_ZAMORAK && over == PRAYER_PROTECT_MELEE && !encounter_rand_int(&st, 3);
    if (slam) {
        damage = WORLD_KRIL_SLAM_MIN + encounter_rand_int(&st, WORLD_KRIL_SLAM_MAX - WORLD_KRIL_SLAM_MIN + 1);
        int16_t* pr = &a->p.current[OSRS_SKILL_PRAYER];
        *pr = (int16_t)(*pr - *pr / 2);
        if (!*pr) world_prayers_zero_out(a);
    } else {
        int max_hit = room == WORLD_GWD_BANDOS    ? WORLD_GRAARDOR_MELEE_MAX
                    : room == WORLD_GWD_SARADOMIN ? WORLD_ZILYANA_MELEE_MAX
                    : room == WORLD_GWD_ARMADYL   ? WORLD_KREE_MELEE_MAX
                                                  : WORLD_KRIL_MELEE_MAX;
        int att_roll = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        int def_roll = room == WORLD_GWD_ARMADYL ? world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0)
                                                 : world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, world_npc_melee_type(d->styles));
        damage = encounter_npc_roll_attack_ex(att_roll, def_roll, max_hit, 0, &st, &hit);
        damage = encounter_resolve_protect_at_throw(damage, over, ATTACK_STYLE_MELEE).frozen_damage;
    }
    if (room == WORLD_GWD_ZAMORAK && damage > 0 && d->poison) world_toxin_poison_agent(w, agent, osrs_poison_severity(d->poison));
    if (damage > hp) damage = hp;
    uint32_t land = w->tick + 1;
    world_npc_hit_in_ex(a, i, land, damage, ATTACK_STYLE_MELEE, world_npc_melee_type(d->styles), 0);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, land, slam ? WORLD_CUE_SPECIAL : WORLD_CUE_MELEE);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

static inline void world_kq_attack(World* w, uint32_t i, uint32_t agent) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    int in_melee = world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1);
    int pick = (int)encounter_rand_int(&st, in_melee ? 3 : 2);
    if (pick == 2) {
        WorldWorn worn = world_worn(a);
        int att_roll = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        int damage = encounter_npc_roll_attack(att_roll, world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB), WORLD_KQ_MAX_HIT, &st);
        damage = encounter_resolve_protect_at_throw(damage, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MELEE).frozen_damage;
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (damage > hp) damage = hp;
        world_charge_combat(w, agent);
        world_npc_hit_in_ex(a, i, w->tick + 1, damage, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB, 0);
        world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, w->tick + 1, WORLD_CUE_MELEE);
        a->c.pvn_last = w->tick, a->c.aggr_npc = i, a->c.retal_tick = w->tick + 1, a->c.retal_kind = WORLD_HIT_NPC, a->c.retal_source = i;
    } else if (pick == 0) {
        for (uint32_t k = 0; k < w->agent_count; k++) {
            WorldAgent* b = &w->agents[k];
            if (k != agent) {
                if (!b->placed || b->c.life != WORLD_LIFE_ALIVE || b->plane != n->plane || !(w->combat.hunt_pos[k].area & OSRS_WORLD_AREA_MULTI)) continue;
                if (encounter_rect_distance(n->x, n->y, n->size, b->p.x, b->p.y, 1) > WORLD_KQ_RANGED_REACH) continue;
                if (!world_line_of_sight(w, n->plane, b->p.x, b->p.y, n->x, n->y, n->size, n->size)) continue;
            }
            int dist = encounter_rect_distance(n->x, n->y, n->size, b->p.x, b->p.y, 1);
            uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_RANGED);
            int damage = (int)encounter_rand_int(&st, WORLD_KQ_MAX_HIT + 1);
            damage = encounter_resolve_protect_at_throw(damage, osrs_prayer_overhead(b->c.prayers_on), ATTACK_STYLE_RANGED).frozen_damage;
            int hp = b->p.current[OSRS_SKILL_HITPOINTS];
            if (damage > hp) damage = hp;
            if (damage > 0 && b->p.current[OSRS_SKILL_PRAYER] > 0) {
                b->p.current[OSRS_SKILL_PRAYER]--;
                if (!b->p.current[OSRS_SKILL_PRAYER]) world_prayers_zero_out(b);
            }
            world_charge_combat(w, k);
            world_npc_hit_in_cue(b, i, land, damage, ATTACK_STYLE_RANGED, 0, land > w->tick ? WORLD_CUE_RANGED : WORLD_CUE_NONE);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, k, WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_RANGED);
            b->c.pvn_last = w->tick, b->c.aggr_npc = i;
            if (k == agent) b->c.retal_tick = w->tick + 1, b->c.retal_kind = WORLD_HIT_NPC, b->c.retal_source = i;
        }
    } else {
        WorldAgentSet hit_set = {{0}};
        uint32_t cur = agent;
        int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
        uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
        for (;;) {
            WorldAgent* b = &w->agents[cur];
            world_set_add(&hit_set, cur);
            int damage = (int)encounter_rand_int(&st, WORLD_KQ_MAX_HIT + 1);
            damage = encounter_resolve_protect_at_throw(damage, osrs_prayer_overhead(b->c.prayers_on), ATTACK_STYLE_MAGIC).frozen_damage;
            int hp = b->p.current[OSRS_SKILL_HITPOINTS];
            if (damage > hp) damage = hp;
            world_charge_combat(w, cur);
            world_npc_hit_in_cue(b, i, land, damage, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, cur, WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_MAGIC);
            b->c.pvn_last = w->tick, b->c.aggr_npc = i;
            if (cur == agent) b->c.retal_tick = w->tick + 1, b->c.retal_kind = WORLD_HIT_NPC, b->c.retal_source = i;
            if (!(w->combat.hunt_pos[cur].area & OSRS_WORLD_AREA_MULTI)) break;
            uint32_t next = WORLD_NO_AGENT;
            for (uint32_t k = 0; k < w->agent_count; k++) {
                if (world_set_has(&hit_set, k)) continue;
                const WorldAgent* o = &w->agents[k];
                if (!o->placed || o->c.life != WORLD_LIFE_ALIVE || o->plane != n->plane || !(w->combat.hunt_pos[k].area & OSRS_WORLD_AREA_MULTI)) continue;
                if (world_cheb(b->p.x, b->p.y, o->p.x, o->p.y) > WORLD_KQ_CHAIN_RANGE) continue;
                if (!world_line_of_sight(w, n->plane, b->p.x, b->p.y, o->p.x, o->p.y, 1, 1)) continue;
                next = k;
                break;
            }
            if (next == WORLD_NO_AGENT) break;
            cur = next;
            land++;
        }
    }
    c->action_clock = w->tick + d->attack_speed;
}

static inline int world_kbd_breath_max(const WorldAgent* a, uint32_t tick, int special) {
    int shield = world_antifire_shield(a);
    int prot = osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MAGIC;
    int anti = tick < a->c.q->antifire_until;
    int super = tick < a->c.q->super_antifire_until;
    if (special) return shield ? 10 : prot ? 15 : WORLD_KBD_SPECIAL_MAX;
    if (super || (shield && anti)) return 0;
    if (shield) return 15;
    if (prot && anti) return 5;
    if (prot) return 20;
    if (anti) return 50;
    return WORLD_KBD_FIRE_MAX;
}

static inline void world_kbd_attack(World* w, uint32_t i, uint32_t agent) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    int in_melee = world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1);
    int pick = in_melee ? (int)encounter_rand_int(&st, 9) : 3 + (int)encounter_rand_int(&st, 6);
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    world_charge_combat(w, agent);
    uint32_t land;
    uint8_t atk_cue = pick < 3 ? WORLD_CUE_MELEE : pick >= 6 ? WORLD_CUE_SPECIAL : WORLD_CUE_MAGIC;
    if (pick < 3) {
        WorldWorn worn = world_worn(a);
        int att_roll = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        int damage = encounter_npc_roll_attack(att_roll, world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB), WORLD_KBD_MELEE_MAX, &st);
        damage = encounter_resolve_protect_at_throw(damage, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MELEE).frozen_damage;
        if (damage > hp) damage = hp;
        land = w->tick + 1;
        world_npc_hit_in_ex(a, i, land, damage, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB, 0);
    } else {
        int max_hit = world_kbd_breath_max(a, w->tick, pick >= 6);
        int damage = max_hit ? (int)encounter_rand_int(&st, max_hit + 1) : 0;
        if (damage > hp) damage = hp;
        int dist = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
        land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(dist, 0, ENCOUNTER_PROJECTILE_DELAY_MAGIC);
        int freeze = 0;
        if (pick == 6 && !encounter_rand_int(&st, 3)) world_toxin_poison_agent(w, agent, osrs_poison_severity(WORLD_KBD_POISON));
        else if (pick == 7 && !encounter_rand_int(&st, 3)) {
            for (int k = 0; k < 5; k++) {
                int16_t* cur = &a->p.current[WORLD_DIVINE_SKILLS[k]];
                *cur = (int16_t)(*cur > WORLD_KBD_SHOCK_DRAIN ? *cur - WORLD_KBD_SHOCK_DRAIN : 0);
            }
        } else if (pick == 8 && !encounter_rand_int(&st, 3)) {
            freeze = WORLD_KBD_FREEZE_TICKS;
        }
        world_npc_hit_in_cue(a, i, land, damage, ATTACK_STYLE_MAGIC, freeze, land > w->tick ? atk_cue : WORLD_CUE_NONE);
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, WORLD_SWING_NPC, 0, 0, land, atk_cue);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick, a->c.aggr_npc = i;
    a->c.retal_tick = land > w->tick ? land : w->tick + 1, a->c.retal_kind = WORLD_HIT_NPC, a->c.retal_source = i;
}

/* ---- Wilderness and Fossil Island bosses (cold helpers; non-boss NPCs pay one flag test) ---- */

static inline int world_boss_walkable(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return !(world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED) && world_step_mask(w, x, y, plane) != 0;
}

__attribute__((cold, noinline)) static int world_boss_disarm(WorldAgent* a, uint32_t* st) {
    if (!osrs_obj_inv_free_slots(&a->inv)) return 0;
    uint8_t worn[OSRS_WORN_SLOTS];
    int n = 0;
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] != OSRS_OBJ_NONE) worn[n++] = (uint8_t)s;
    if (!n) return 0;
    uint8_t slot = worn[encounter_rand_int(st, n)];
    if (!osrs_obj_worn_take_off(&a->inv, &a->worn, slot, -1)) return 0;
    world_spec_bar_check(a);
    return 1;
}

static inline void world_boss_blast_push(World* w, WorldBossBlast b) {
    if (w->combat.boss_blast_n == WORLD_BOSS_BLASTS) world_abort("boss blast queue full");
    w->combat.boss_blasts[w->combat.boss_blast_n++] = b;
}

__attribute__((cold, noinline)) static void world_boss_scatter_blasts(World* w, uint32_t source, uint16_t npc_id, uint32_t cx, uint32_t cy,
                                                                      uint32_t plane, uint32_t land, uint8_t max_hit, int extra, int include_center,
                                                                      uint8_t bounce_center, uint32_t* st) {
    if (include_center)
        world_boss_blast_push(w, (WorldBossBlast){land, source, osrs_world_pack_tile(cx, cy, plane), npc_id, max_hit, bounce_center});
    uint32_t cand[24];
    int cn = 0;
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++)
            if ((dx || dy) && world_boss_walkable(w, (uint32_t)((int)cx + dx), (uint32_t)((int)cy + dy), plane))
                cand[cn++] = osrs_world_pack_tile((uint32_t)((int)cx + dx), (uint32_t)((int)cy + dy), plane);
    for (int k = 0; k < extra && cn > 0; k++) {
        int pick = (int)encounter_rand_int(st, cn);
        world_boss_blast_push(w, (WorldBossBlast){land, source, cand[pick], npc_id, max_hit, 0});
        cand[pick] = cand[--cn];
    }
}

__attribute__((cold, noinline)) static void world_boss_blasts_tick(World* w) {
    for (int h = 0; h < w->combat.boss_blast_n;) {
        WorldBossBlast b = w->combat.boss_blasts[h];
        if (b.tick > w->tick) {
            h++;
            continue;
        }
        w->combat.boss_blasts[h] = w->combat.boss_blasts[--w->combat.boss_blast_n];
        uint32_t bx = osrs_world_tile_x(b.tile), by = osrs_world_tile_y(b.tile), bp = osrs_world_tile_plane(b.tile);
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | b.source, WORLD_RNG_BOSS + (b.tile & 0xFFFFu));
        for (uint32_t k = 0; k < w->agent_count; k++) {
            WorldAgent* a = &w->agents[k];
            if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != bp || a->p.x != (int)bx || a->p.y != (int)by) continue;
            int dmg = 1 + (int)encounter_rand_int(&st, b.max_hit);
            int hp = a->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            world_npc_hit_in(a, b.source, w->tick, dmg, ATTACK_STYLE_NONE, 0);
        }
        if (b.bounce)
            world_boss_scatter_blasts(w, b.source, b.npc_id, bx, by, bp, w->tick + WORLD_BOSS_BOUNCE_DELAY, b.max_hit, 2, 0, 0, &st);
    }
}

__attribute__((cold, noinline)) static void world_scorpia_summon(World* w, uint32_t i) {
    const WorldNpc* n = &w->npcs[i];
    WorldScorpiaState* sc = &w->combat.scorpia;
    sc->summoned = 1;
    sc->active = 0;
    int cand[4][2] = {{n->x - 1, n->y + n->size / 2}, {n->x + n->size, n->y + n->size / 2},
                      {n->x + n->size / 2, n->y - 1}, {n->x + n->size / 2, n->y + n->size}};
    int placed = 0;
    for (int k = 0; k < 4 && placed < 2; k++) {
        if (!world_boss_walkable(w, (uint32_t)cand[k][0], (uint32_t)cand[k][1], n->plane)) continue;
        sc->gx[placed] = (uint16_t)cand[k][0], sc->gy[placed] = (uint16_t)cand[k][1];
        sc->next_heal[placed] = w->tick + WORLD_SCORPIA_GUARDIAN_PERIOD;
        sc->last_heal[placed] = w->tick;
        sc->active |= (uint8_t)(1u << placed);
        placed++;
    }
    for (int dy = -2; dy <= n->size + 1 && placed < 2; dy++)
        for (int dx = -2; dx <= n->size + 1 && placed < 2; dx++) {
            uint32_t tx = (uint32_t)((int)n->x + dx), ty = (uint32_t)((int)n->y + dy);
            if (encounter_rect_distance(n->x, n->y, n->size, (int)tx, (int)ty, 1) != 1) continue;
            if (!world_boss_walkable(w, tx, ty, n->plane)) continue;
            if (placed == 1 && sc->gx[0] == tx && sc->gy[0] == ty) continue;
            sc->gx[placed] = (uint16_t)tx, sc->gy[placed] = (uint16_t)ty;
            sc->next_heal[placed] = w->tick + WORLD_SCORPIA_GUARDIAN_PERIOD;
            sc->last_heal[placed] = w->tick;
            sc->active |= (uint8_t)(1u << placed);
            placed++;
        }
    if (sc->active) world_npc_combat_activate(w, i);
}

__attribute__((cold, noinline)) static void world_scorpia_guardians_tick(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const WorldNpc* n = &w->npcs[i];
    WorldScorpiaState* sc = &w->combat.scorpia;
    uint16_t max_hp = OSRS_NPC_DEFS[c->def].hp;
    for (int k = 0; k < 2; k++) {
        if (!((sc->active >> k) & 1)) continue;
        if (w->tick >= sc->last_heal[k] + WORLD_SCORPIA_GUARDIAN_DESPAWN) {
            sc->active &= (uint8_t)~(1u << k);
            continue;
        }
        if (w->tick < sc->next_heal[k]) continue;
        sc->next_heal[k] = w->tick + WORLD_SCORPIA_GUARDIAN_PERIOD;
        int dist = encounter_rect_distance(n->x, n->y, n->size, sc->gx[k], sc->gy[k], 1);
        if (dist >= 1 && dist <= WORLD_SCORPIA_GUARDIAN_RANGE) {
            uint16_t hp = world_npc_hp(w, i);
            c->hp = (uint16_t)(hp + WORLD_SCORPIA_GUARDIAN_HEAL < max_hp ? hp + WORLD_SCORPIA_GUARDIAN_HEAL : max_hp);
            sc->last_heal[k] = w->tick;
        }
    }
}

__attribute__((cold, noinline)) static void world_wildy_boss_die(World* w, uint16_t npc_id) {
    if (npc_id == WORLD_NPC_SCORPIA) w->combat.scorpia = (WorldScorpiaState){0};
    else if (npc_id == WORLD_NPC_CHAOS_FANATIC) w->combat.boss_attacks[0] = 0;
    else if (npc_id == WORLD_NPC_CRAZY_ARCH) w->combat.boss_attacks[1] = 0;
    else if (npc_id == WORLD_NPC_DERANGED_ARCH) w->combat.boss_attacks[2] = 0;
}

__attribute__((cold, noinline)) static int world_wildy_boss_attack(World* w, uint32_t i, uint32_t agent, int style) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    OverheadPrayer over = osrs_prayer_overhead(a->c.prayers_on);
    if (d->npc_id == WORLD_NPC_SCORPIA) {
        if (over == PRAYER_PROTECT_MELEE) {
            int16_t* pr = &a->p.current[OSRS_SKILL_PRAYER];
            *pr = (int16_t)(*pr > WORLD_SCORPIA_PRAYER_DRAIN ? *pr - WORLD_SCORPIA_PRAYER_DRAIN : 0);
            if (!*pr) world_prayers_zero_out(a);
        }
        return 0;
    }
    if (d->npc_id != WORLD_NPC_CHAOS_ELEMENTAL && d->npc_id != WORLD_NPC_CHAOS_FANATIC &&
        d->npc_id != WORLD_NPC_CRAZY_ARCH && d->npc_id != WORLD_NPC_DERANGED_ARCH)
        return 0;

    int hp = a->p.current[OSRS_SKILL_HITPOINTS], hit = 1, retal = 1;
    world_charge_combat(w, agent);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    int distance = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(distance, 0, encounter_projectile_delay_kind_for_style((AttackStyle)style));
    WorldWorn worn = world_worn(a);
    int swing_style = style;
    uint8_t atk_cue = WORLD_CUE_GENERIC;

    if (d->npc_id == WORLD_NPC_CHAOS_ELEMENTAL) {
        uint32_t act = encounter_rand_int(&st, 8);
        if (act == 0) {
            atk_cue = WORLD_CUE_SPECIAL;
            int cx = n->x + n->size / 2, cy = n->y + n->size / 2;
            for (int tries = 0; tries < 32; tries++) {
                int dx = (int)encounter_rand_int(&st, 21) - 10, dy = (int)encounter_rand_int(&st, 21) - 10;
                uint32_t tx = (uint32_t)(cx + dx), ty = (uint32_t)(cy + dy);
                if (world_cheb(cx, cy, (int)tx, (int)ty) < 4 || ((int)tx == a->p.x && (int)ty == a->p.y)) continue;
                if (!world_boss_walkable(w, tx, ty, n->plane)) continue;
                if (!world_line_of_sight(w, n->plane, (int)tx, (int)ty, n->x, n->y, n->size, n->size)) continue;
                int ox = a->p.x, oy = a->p.y;
                a->ix.kind = WORLD_TARGET_NONE;
                world_agent_place(w, agent, tx, ty, n->plane);
                w->combat.hunt_pos[agent].tile = osrs_world_pack_tile(tx, ty, n->plane);
                w->combat.hunt_pos[agent].area = world_agent_area(w, a);
                w->combat.hunt_pos[agent].hx = (int32_t)(tx | n->plane << 15);
                w->combat.hunt_pos[agent].hy = (int32_t)ty;
                if ((ox >> 3) != ((int)tx >> 3) || (oy >> 3) != ((int)ty >> 3)) world_hunt_grid_rebuild(w);
                break;
            }
            retal = 0;
        } else if (act == 1) {
            atk_cue = WORLD_CUE_SPECIAL;
            world_boss_disarm(a, &st);
        } else {
            atk_cue = WORLD_CUE_GENERIC;
            uint32_t r3 = encounter_rand_int(&st, 3);
            swing_style = r3 == 0 ? ATTACK_STYLE_MELEE : r3 == 1 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;
            int att_roll = swing_style == ATTACK_STYLE_MAGIC  ? osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic)
                         : swing_style == ATTACK_STYLE_RANGED ? osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged)
                                                              : osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
            int damage = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, swing_style, MELEE_STYLE_CRUSH), d->max_hit, 0, &st, &hit);
            damage = encounter_resolve_protect_at_throw(damage, over, swing_style).frozen_damage;
            if (damage > hp) damage = hp;
            world_npc_hit_in_cue(a, i, land, damage, swing_style, 0, land > w->tick ? WORLD_CUE_GENERIC : WORLD_CUE_NONE);
        }
    } else if (d->npc_id == WORLD_NPC_CHAOS_FANATIC) {
        uint8_t cnt = ++w->combat.boss_attacks[0];
        if (cnt % WORLD_BOSS_SPECIAL_EVERY == 0) {
            atk_cue = WORLD_CUE_SPECIAL;
            world_boss_scatter_blasts(w, i, WORLD_NPC_CHAOS_FANATIC, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane,
                                      w->tick + WORLD_BOSS_BLAST_DELAY, WORLD_FANATIC_MAX, 2, 1, 0, &st);
        } else if (!encounter_rand_int(&st, 8)) {
            atk_cue = WORLD_CUE_SPECIAL;
            world_boss_disarm(a, &st);
        } else {
            atk_cue = WORLD_CUE_MAGIC;
            int att_roll = osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic);
            int damage = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, MELEE_STYLE_CRUSH),
                                                      WORLD_FANATIC_MAX, 0, &st, &hit);
            damage = encounter_resolve_protect_at_throw(damage, over, ATTACK_STYLE_MAGIC).frozen_damage;
            if (damage > hp) damage = hp;
            world_npc_hit_in_cue(a, i, land, damage, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
        }
    } else {
        int deranged = d->npc_id == WORLD_NPC_DERANGED_ARCH;
        uint8_t cnt = ++w->combat.boss_attacks[deranged ? 2 : 1];
        if (cnt % WORLD_BOSS_SPECIAL_EVERY == 0) {
            atk_cue = WORLD_CUE_SPECIAL;
            uint8_t bmax = deranged ? WORLD_DERANGED_BLAST_MAX : WORLD_CRAZY_BLAST_MAX;
            world_boss_scatter_blasts(w, i, d->npc_id, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane,
                                      w->tick + WORLD_BOSS_BLAST_DELAY, bmax, 2, 1, 1, &st);
        } else {
            atk_cue = world_style_cue(style);
            int max_hit = deranged ? WORLD_DERANGED_STD_MAX : (style == ATTACK_STYLE_MELEE ? WORLD_CRAZY_MELEE_MAX : WORLD_CRAZY_RANGED_MAX);
            int att_roll = style == ATTACK_STYLE_MELEE ? osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee)
                                                       : osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
            int damage = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, style, MELEE_STYLE_CRUSH), max_hit, 0, &st, &hit);
            damage = encounter_resolve_protect_at_throw(damage, over, style).frozen_damage;
            if (damage > hp) damage = hp;
            world_npc_hit_in_cue(a, i, land, damage, style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
        }
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, swing_style == ATTACK_STYLE_MAGIC && !hit ? WORLD_SWING_SPLASH : WORLD_SWING_NPC, 0, 0, land, atk_cue);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    if (retal) {
        a->c.retal_tick = land > w->tick ? land : w->tick + 1;
        a->c.retal_kind = WORLD_HIT_NPC;
        a->c.retal_source = i;
    }
    return 1;
}

/** Corporeal Beast attack (wiki Corporeal Beast/Strategies): in melee reach 40% crush melee (max 33, blocked by Protect from Melee),
    20% high magic (max 65), 20% stat-drain magic (max 55, drains Magic or Prayer 1-2 on hit and heals Corp by damage/2), 20% AoE
    splash magic (primary 40 direct / 30 adjacent, 6 splash tiles in 7x7 hitting 30 direct / 20 adjacent 2t later); outside melee reach
    1/3 each magic. Protect from Magic reduces all magic damage by 1/3. Below 1000 HP has 1/8 chance to summon Dark energy core. */
__attribute__((cold, noinline)) static void world_corp_attack(World* w, uint32_t i, uint32_t agent) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    world_charge_combat(w, agent);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    int in_melee = world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1);
    int kind;
    if (in_melee) {
        int r = (int)encounter_rand_int(&st, 5);
        kind = r < 2 ? 0 : r - 1;
    } else {
        kind = 1 + (int)encounter_rand_int(&st, 3);
    }
    int distance = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    int style = kind == 0 ? ATTACK_STYLE_MELEE : ATTACK_STYLE_MAGIC;
    uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(distance, 0, encounter_projectile_delay_kind_for_style((AttackStyle)style));
    uint8_t atk_cue = kind == 0 ? WORLD_CUE_MELEE : kind == 3 ? WORLD_CUE_SPECIAL : WORLD_CUE_MAGIC;
    int hit = 1;
    int mag_att = osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic);
    if (kind == 0) {
        WorldWorn worn = world_worn(a);
        int att = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        int dmg = encounter_npc_roll_attack_ex(att, world_player_def_roll(a, &worn, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH), WORLD_CORP_MELEE_MAX, 0, &st, &hit);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), ATTACK_STYLE_MELEE).frozen_damage;
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        world_npc_hit_in_ex(a, i, land, dmg, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, 0);
    } else if (kind == 1 || kind == 2) {
        WorldWorn worn = world_worn(a);
        int max = kind == 1 ? WORLD_CORP_MAGIC_MAX : WORLD_CORP_DRAIN_MAX;
        int dmg = encounter_npc_roll_attack_ex(mag_att, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, 0), max, 0, &st, &hit);
        if (osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MAGIC) dmg = dmg * 2 / 3;
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        world_npc_hit_in_cue(a, i, land, dmg, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
        if (kind == 2 && hit) {
            int drain = 1 + (int)encounter_rand_int(&st, 2);
            int skill = encounter_rand_int(&st, 2) ? OSRS_SKILL_MAGIC : OSRS_SKILL_PRAYER;
            int16_t* cur = &a->p.current[skill];
            *cur = (int16_t)(*cur > drain ? *cur - drain : 0);
            if (skill == OSRS_SKILL_PRAYER && !*cur) world_prayers_zero_out(a);
            int heal = dmg / 2;
            if (heal > 0) {
                uint16_t bhp = world_npc_hp(w, i);
                c->hp = (uint16_t)(bhp + heal < d->hp ? bhp + heal : d->hp);
                world_npc_damaged_sync(w, i);
            }
        }
    } else {
        int tx = a->p.x, ty = a->p.y;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            WorldAgent* b = &w->agents[k];
            if (!world_corp_in_room(w, i, b)) continue;
            int dist = world_cheb(b->p.x, b->p.y, tx, ty);
            if (dist > 1) continue;
            WorldWorn bworn = world_worn(b);
            int max = dist == 0 ? WORLD_CORP_SPLASH_MAIN_MAX : WORLD_CORP_SPLASH_MAIN_ADJ;
            int bh = 0;
            int dmg = encounter_npc_roll_attack_ex(mag_att, world_player_def_roll(b, &bworn, ATTACK_STYLE_MAGIC, 0), max, 0, &st, &bh);
            if (osrs_prayer_overhead(b->c.prayers_on) == PRAYER_PROTECT_MAGIC) dmg = dmg * 2 / 3;
            int hp = b->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            world_npc_hit_in_cue(b, i, land, dmg, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_SPECIAL : WORLD_CUE_NONE);
            if (k == agent) hit = bh;
        }
        uint16_t sx[6], sy[6];
        for (int s = 0; s < 6; s++) {
            int px = tx - 3 + (int)encounter_rand_int(&st, 7);
            int py = ty - 3 + (int)encounter_rand_int(&st, 7);
            if (px < WORLD_CORP_ROOM_X) px = WORLD_CORP_ROOM_X;
            sx[s] = (uint16_t)px, sy[s] = (uint16_t)py;
        }
        for (uint32_t k = 0; k < w->agent_count; k++) {
            WorldAgent* b = &w->agents[k];
            if (!world_corp_in_room(w, i, b)) continue;
            WorldWorn bworn = world_worn(b);
            int bdef = world_player_def_roll(b, &bworn, ATTACK_STYLE_MAGIC, 0);
            int prayed = osrs_prayer_overhead(b->c.prayers_on) == PRAYER_PROTECT_MAGIC;
            int hp = b->p.current[OSRS_SKILL_HITPOINTS];
            for (int s = 0; s < 6 && b->c.in_n < WORLD_HITS_IN; s++) {
                int dist = world_cheb(b->p.x, b->p.y, sx[s], sy[s]);
                if (dist > 1) continue;
                int max = dist == 0 ? WORLD_CORP_SPLASH_SUB_MAX : WORLD_CORP_SPLASH_SUB_ADJ;
                int bh = 0;
                int dmg = encounter_npc_roll_attack_ex(mag_att, bdef, max, 0, &st, &bh);
                if (prayed) dmg = dmg * 2 / 3;
                if (dmg > hp) dmg = hp;
                hp -= dmg;
                world_npc_hit_in_cue(b, i, land + 2u, dmg, ATTACK_STYLE_MAGIC, 0, WORLD_CUE_SPECIAL);
            }
        }
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, style == ATTACK_STYLE_MAGIC && !hit ? WORLD_SWING_SPLASH : WORLD_SWING_NPC, 0, 0, land, atk_cue);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = land > w->tick ? land : w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
    if (world_npc_hp(w, i) < 1000) world_corp_try_core(w, i, agent);
    if (!encounter_rand_int(&st, 4)) {
        uint32_t pick = agent, seen = 0;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (!world_corp_in_room(w, i, &w->agents[k])) continue;
            seen++;
            if (!encounter_rand_int(&st, (int)seen)) pick = k;
        }
        c->target = pick;
    }
}

/** Spinolyp attack (wiki Spinolyp, Mod Ash): 50/50 Magic or Ranged, both rolling Spinolyp's Ranged accuracy against the player's
    Ranged defence. Magic deals magic damage (blocked by Protect from Magic) and drains 1 prayer point on a successful hit (50% chance
    with Spectral spirit shield); Ranged deals ranged damage (blocked by Protect from Missiles) and poisons (severity 6) on hit. */
__attribute__((cold, noinline)) static void world_spinolyp_attack(World* w, uint32_t i, uint32_t agent) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    world_charge_combat(w, agent);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    int style = encounter_rand_int(&st, 2) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_RANGED;
    int distance = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    uint32_t land = w->tick + (uint32_t)encounter_projectile_base_hit_delay(distance, 0, encounter_projectile_delay_kind_for_style((AttackStyle)style));
    WorldWorn worn = world_worn(a);
    int att_roll = osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
    int hit = 0;
    int dmg = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, ATTACK_STYLE_RANGED, 0), d->max_hit, 0, &st, &hit);
    dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(a->c.prayers_on), style).frozen_damage;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (dmg > hp) dmg = hp;
    world_npc_hit_in_cue(a, i, land, dmg, style, 0, land > w->tick ? WORLD_CUE_GENERIC : WORLD_CUE_NONE);
    if (hit) {
        if (style == ATTACK_STYLE_MAGIC) {
            int spectral = a->worn.obj[OSRS_WEARPOS_LEFT_HAND] == WORLD_OBJ_SPECTRAL_SPIRIT_SHIELD;
            if (!spectral || !encounter_rand_int(&st, 2)) {
                int16_t* pr = &a->p.current[OSRS_SKILL_PRAYER];
                if (*pr > 0) (*pr)--;
                if (!*pr) world_prayers_zero_out(a);
            }
        } else if (d->poison) {
            world_toxin_poison_agent(w, agent, osrs_poison_severity(d->poison));
        }
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, style == ATTACK_STYLE_MAGIC && !hit ? WORLD_SWING_SPLASH : WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_GENERIC);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = land > w->tick ? land : w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

/** Dagannoth Prime (3x3 magic splash around target) and Dagannoth Supreme (6x6 ranged multi-target around target) extra hits on other
    alive agents standing near the primary target (wiki Dagannoth Prime, Dagannoth Supreme). */
__attribute__((cold, noinline)) static void world_dk_aoe_extra(World* w, uint32_t i, uint32_t agent, int style, uint32_t land) {
    const WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    const WorldAgent* a = &w->agents[agent];
    int radius = d->npc_id == WORLD_NPC_DAGANNOTH_PRIME ? 1 : 3;
    int att_roll = style == ATTACK_STYLE_MAGIC ? osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic)
                                               : osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_CORP + 5);
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (k == agent) continue;
        WorldAgent* b = &w->agents[k];
        if (!b->placed || b->c.life != WORLD_LIFE_ALIVE || b->plane != a->plane) continue;
        if (world_cheb(b->p.x, b->p.y, a->p.x, a->p.y) > radius) continue;
        if (!world_line_of_sight(w, n->plane, b->p.x, b->p.y, n->x, n->y, n->size, n->size)) continue;
        WorldWorn bworn = world_worn(b);
        int bh = 0;
        int dmg = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(b, &bworn, style, 0), d->max_hit, 0, &st, &bh);
        dmg = encounter_resolve_protect_at_throw(dmg, osrs_prayer_overhead(b->c.prayers_on), style).frozen_damage;
        int hp = b->p.current[OSRS_SKILL_HITPOINTS];
        if (dmg > hp) dmg = hp;
        uint8_t dk_cue = world_style_cue(style);
        world_npc_hit_in_cue(b, i, land, dmg, style, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? dk_cue : WORLD_CUE_NONE);
        if (bh && d->poison) world_toxin_poison_agent(w, k, osrs_poison_severity(d->poison));
    }
}

/** rsmod NvPCombat: the attack clock, the roll (damage then accuracy), protection resolved at the roll, damage capped by
    the target's hitpoints at the roll (wiki Tick eating), the hit queued on the target after its projectile's flight
    (world_projanim_ticks) when the NPC has projectile data, else the shared hit delay of its style. The DT guardians: Kamil's ice (in
    melee 1 in WORLD_KAMIL_ICE_CHANCE) and Dessous's bats are two fixed hits, Kamil's both magic and freezing as they land, the bats
    magic and ranged; Fareed hits up to WORLD_FAREED_GLOVED_MAX in melee against ice gloves and WORLD_FAREED_MAGIC_MAX with magic, and
    his melee attack takes the weapon off a target without ice gloves. */
static inline void world_npc_attack(World* w, uint32_t i, uint32_t agent, int style) {
    WorldNpcCombat* c = &w->combat.npc[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    WorldGwdRoomId gwd = world_gwd_boss_room(d->npc_id);
    if (gwd != WORLD_GWD_NONE) {
        world_gwd_attack(w, i, agent, gwd, style);
        return;
    }
    if (d->npc_id == WORLD_NPC_KQ_P1 || d->npc_id == WORLD_NPC_KQ_P2) {
        world_kq_attack(w, i, agent);
        return;
    }
    if (d->npc_id == WORLD_NPC_KBD) {
        world_kbd_attack(w, i, agent);
        return;
    }
    if (__builtin_expect(d->flags & OSRS_NPC_BOSS, 0) && world_wildy_boss_attack(w, i, agent, style)) return;
    if (__builtin_expect(d->npc_id == WORLD_NPC_CORPOREAL_BEAST, 0)) {
        world_corp_attack(w, i, agent);
        return;
    }
    if (__builtin_expect(world_npc_is_spinolyp(d->npc_id), 0)) {
        world_spinolyp_attack(w, i, agent);
        return;
    }
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    const WorldNpc* n = &w->npcs[i];
    WorldAgent* a = &w->agents[agent];
    int type = world_npc_melee_type(d->styles), hp = a->p.current[OSRS_SKILL_HITPOINTS], hit = 1;
    world_charge_combat(w, agent);
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT);
    if (d->npc_id == WORLD_NPC_KAMIL && style == ATTACK_STYLE_MELEE && !encounter_rand_int(&st, WORLD_KAMIL_ICE_CHANCE)) style = ATTACK_STYLE_MAGIC;
    int distance = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    const OsrsNpcAttackGfx* g = style == ATTACK_STYLE_MELEE ? NULL : osrs_npc_attack_gfx(world_npc_type(w, i));
    uint32_t land = w->tick + (uint32_t)(g ? world_projanim_ticks(&g->proj, distance)
                                           : encounter_projectile_base_hit_delay(distance, 0, encounter_projectile_delay_kind_for_style((AttackStyle)style)));
    uint8_t nm_styles = (uint8_t)(d->styles & (OSRS_NPC_STYLE_MAGIC | OSRS_NPC_STYLE_RANGED));
    int distinct_style = (nm_styles == OSRS_NPC_STYLE_MAGIC || nm_styles == OSRS_NPC_STYLE_RANGED);
    uint8_t atk_cue = style == ATTACK_STYLE_MELEE ? WORLD_CUE_MELEE
                    : (distinct_style || g != NULL) ? world_style_cue(style)
                    : WORLD_CUE_GENERIC;
    uint8_t vis_cue = (style != ATTACK_STYLE_MELEE && land > w->tick && g != NULL) ? atk_cue : WORLD_CUE_NONE;
    OverheadPrayer over = osrs_prayer_overhead(a->c.prayers_on);
    if (style == ATTACK_STYLE_MAGIC && (d->npc_id == WORLD_NPC_KAMIL || d->npc_id == WORLD_NPC_DESSOUS)) {
        int kamil = d->npc_id == WORLD_NPC_KAMIL;
        for (int k = 0; k < 2; k++) {
            int s = k && !kamil ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;
            int damage = encounter_resolve_protect_at_throw(kamil ? WORLD_KAMIL_ICE_HIT : WORLD_DESSOUS_BAT_HIT, over, s).frozen_damage;
            damage = damage < hp ? damage : hp;
            hp -= damage;
            world_npc_hit_in_cue(a, i, land, damage, s, kamil && !k ? WORLD_KAMIL_FREEZE_TICKS : 0, vis_cue);
        }
    } else {
        int att_roll = style == ATTACK_STYLE_MAGIC  ? osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic)
                     : style == ATTACK_STYLE_RANGED ? osrs_npc_attack_roll(d->npc_id == WORLD_NPC_TREUS_DAYTH ? nc->att_level : nc->ranged_level, nc->att_bonus_ranged)
                                                    : osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        WorldWorn worn = world_worn(a);
        WorldSlayerRule rule = world_slayer_npc_rule(a, i, c->def, w->tick);
        int gloves = a->worn.obj[OSRS_WEARPOS_HANDS] == WORLD_OBJ_ICE_GLOVES;
        int slayer_gloves = a->worn.obj[OSRS_WEARPOS_HANDS] == WORLD_OBJ_SLAYER_GLOVES;
        int max_hit = rule.max_hit ? rule.max_hit : d->max_hit;
        if (d->npc_id == WORLD_NPC_FAREED) max_hit = style == ATTACK_STYLE_MAGIC ? WORLD_FAREED_MAGIC_MAX : gloves ? WORLD_FAREED_GLOVED_MAX : max_hit;
        if (d->npc_id == WORLD_NPC_FEVER_SPIDER) {
            if (slayer_gloves) max_hit = WORLD_FEVER_SPIDER_GLOVED_MAX;
            else rule.fixed = a->p.base[OSRS_SKILL_HITPOINTS] / 8, rule.guaranteed = 1;
        }
        if (d->npc_id == WORLD_NPC_TREUS_DAYTH) max_hit = style == ATTACK_STYLE_MELEE ? WORLD_TREUS_MELEE_MAX : WORLD_TREUS_PICKAXE_MAX;
        if (d->npc_id == WORLD_NPC_DHAROK) max_hit = WORLD_DHAROK_MAX * (100 + d->hp - world_npc_hp(w, i)) / 100;
        int itk_freeze = 0;
        if (d->npc_id == WORLD_NPC_ICE_TROLL_KING) {
            if (style == ATTACK_STYLE_MELEE && over == PRAYER_PROTECT_MELEE) max_hit = WORLD_ITK_SPEC_MAX, rule.pierce = 1;
            else max_hit = style == ATTACK_STYLE_MELEE ? WORLD_ITK_MELEE_MAX : style == ATTACK_STYLE_MAGIC ? WORLD_ITK_MAGIC_MAX : WORLD_ITK_RANGE_MAX;
            if (style == ATTACK_STYLE_MAGIC) itk_freeze = WORLD_ITK_FREEZE_TICKS;
        }
        if (style == ATTACK_STYLE_RANGED && a->worn.obj[OSRS_WEARPOS_LEFT_HAND] == WORLD_OBJ_NEITIZNOT_SHIELD &&
            (d->npc_id == WORLD_NPC_ICE_TROLL_KING || d->npc_id == WORLD_NPC_ICE_TROLL_F1 || d->npc_id == WORLD_NPC_ICE_TROLL_F2 ||
             d->npc_id == WORLD_NPC_ICE_TROLL_F3))
            max_hit = 2;
        for (int swing = 0; swing < 1 + (d->npc_id == WORLD_NPC_TORAG); swing++) {
            int verac = d->npc_id == WORLD_NPC_VERAC && !encounter_rand_int(&st, 4);
            int gorak = d->npc_id == WORLD_NPC_GORAK_PLANE || d->npc_id == WORLD_NPC_GORAK_GWD;
            int treus_ranged = d->npc_id == WORLD_NPC_TREUS_DAYTH && style == ATTACK_STYLE_RANGED;
            int damage = verac ? encounter_rand_int(&st, (over == PRAYER_PROTECT_MELEE ? WORLD_VERAC_PRAYED_MAX : WORLD_VERAC_MAX) + 1)
                         : rule.guaranteed
                             ? encounter_rand_int(&st, max_hit + 1)
                             : encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, style, type), max_hit, 0, &st, &hit);
            int moss_magic = 0;
            if (d->npc_id == WORLD_NPC_MOSS_GUARDIAN && !hit) {
                damage = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, ATTACK_STYLE_MAGIC, type), max_hit, 0, &st, &hit);
                moss_magic = 1;
            }
            if (rule.fixed >= 0) damage = rule.fixed;
            if (treus_ranged) damage = over == PRAYER_PROTECT_RANGED ? damage * 2 / 3 : damage;
            else if (!rule.pierce && !verac && !moss_magic && !gorak) damage = encounter_resolve_protect_at_throw(damage, over, style).frozen_damage;
            int hit_max = verac ? (over == PRAYER_PROTECT_MELEE ? WORLD_VERAC_PRAYED_MAX : WORLD_VERAC_MAX) : max_hit;
            int raw_damage = damage;
            damage = damage < hp ? damage : hp;
            hp -= damage;
            world_npc_hit_in_ex_cue(a, i, land, damage, moss_magic ? ATTACK_STYLE_MAGIC : style, type, itk_freeze && hit && damage > 0 ? itk_freeze : 0, vis_cue);
            world_in_hit_mark_max(w, agent, rule.fixed < 0 && damage > 0 && raw_damage == hit_max && damage == hit_max);
            if (!hit) continue;
            int16_t* cur = a->p.current;
            if (gorak) {
                int s = encounter_rand_int(&st, OSRS_SKILL_COUNT - 1);
                if (s >= OSRS_SKILL_HITPOINTS) s++;
                int drain = 1 + encounter_rand_int(&st, 4);
                cur[s] = (int16_t)(cur[s] > drain ? cur[s] - drain : 0);
            }
            if (d->npc_id == WORLD_NPC_AHRIM && !encounter_rand_int(&st, 5)) cur[OSRS_SKILL_STRENGTH] = (int16_t)(cur[OSRS_SKILL_STRENGTH] > 5 ? cur[OSRS_SKILL_STRENGTH] - 5 : 0);
            if (d->npc_id == WORLD_NPC_GUTHAN && !encounter_rand_int(&st, 4)) c->hp = (uint16_t)(world_npc_hp(w, i) + damage < d->hp ? c->hp + damage : d->hp), world_npc_damaged_sync(w, i);
            if (d->npc_id == WORLD_NPC_KARIL && !encounter_rand_int(&st, 4)) cur[OSRS_SKILL_AGILITY] = (int16_t)(cur[OSRS_SKILL_AGILITY] - cur[OSRS_SKILL_AGILITY] / 5);
            if (d->npc_id == WORLD_NPC_TORAG && !encounter_rand_int(&st, 4)) a->p.run_energy -= a->p.run_energy / 5;
            if (d->npc_id == WORLD_NPC_SLUG_PRINCE && damage > 0) {
                cur[OSRS_SKILL_PRAYER] = (int16_t)(cur[OSRS_SKILL_PRAYER] > damage ? cur[OSRS_SKILL_PRAYER] - damage : 0);
                if (!cur[OSRS_SKILL_PRAYER]) world_prayers_zero_out(a);
            }
        }
        if (hit && (d->flags & OSRS_NPC_VENOMOUS)) world_toxin_venom_agent(w, agent);
        else if (hit && d->poison) world_toxin_poison_agent(w, agent, osrs_poison_severity(d->poison));
        if (hit && (world_npc_is_zogre(d->npc_id) || d->npc_id == WORLD_NPC_BRENTLE_VAHN))
            world_toxin_disease_agent(w, agent, d->npc_id == WORLD_NPC_SLASH_BASH ? 75 : 50);
        if (d->npc_id == WORLD_NPC_FEVER_SPIDER && !slayer_gloves) world_toxin_disease_agent(w, agent, WORLD_FEVER_SPIDER_DISEASE);
        if (d->npc_id == WORLD_NPC_SLASH_BASH &&
            ((style == ATTACK_STYLE_MELEE && over == PRAYER_PROTECT_MELEE) || (style == ATTACK_STYLE_RANGED && over == PRAYER_PROTECT_RANGED)) &&
            !encounter_rand_int(&st, 4)) {
            int drain = 1 + encounter_rand_int(&st, 4);
            int16_t* pr = &a->p.current[OSRS_SKILL_PRAYER];
            *pr = (int16_t)(*pr > drain ? *pr - drain : 0);
            if (!*pr) world_prayers_zero_out(a);
        }
        if (d->npc_id == WORLD_NPC_FAREED && style == ATTACK_STYLE_MELEE && !gloves && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] != OSRS_OBJ_NONE &&
            osrs_obj_worn_take_off(&a->inv, &a->worn, OSRS_WEARPOS_RIGHT_HAND, -1))
            world_spec_bar_check(a);
    }
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, style == ATTACK_STYLE_MAGIC && !hit ? WORLD_SWING_SPLASH : WORLD_SWING_NPC, 0, 0, land, atk_cue);
    if (__builtin_expect(d->npc_id == WORLD_NPC_DAGANNOTH_PRIME || d->npc_id == WORLD_NPC_DAGANNOTH_SUPREME, 0))
        world_dk_aoe_extra(w, i, agent, style, land);
    c->action_clock = w->tick + d->attack_speed;
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = land > w->tick ? land : w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
}

/** OpenRune NvPCombatScript.canAttack: in single-way combat (by the NPC's tile) the target may be in no PvP exchange and under attack
    by no other NPC. */
static inline int world_npc_can_attack(const World* w, uint32_t i, uint32_t agent) {
    const WorldNpc* n = &w->npcs[i];
    const WorldAgent* a = &w->agents[agent];
    if (world_area_at(w, n->x, n->y, n->plane) & OSRS_WORLD_AREA_MULTI) return 1;
    if (a->c.pvp_last && a->c.pvp_last + OSRS_WILDY_PJ_TICKS_PVP > w->tick) return 0;
    return !(a->c.pvn_last && a->c.pvn_last + OSRS_PJ_TICKS_NPC > w->tick && a->c.aggr_npc != i);
}

#define WORLD_NPC_ESCAPE_DISTANCE 25
#define WORLD_NPC_ESCAPE_STUCK_TICKS 3
#define WORLD_NPC_LOW_HP_RETREAT 1

/** Retreat mode away from agent (OpenRune playerEscape): the NPC keeps the agent as the one it flees. */
static inline void world_npc_escape_from(World* w, uint32_t i, uint32_t agent) {
    world_npc_disengage(w, i, WORLD_NPC_RETREAT);
    w->combat.npc[i].target = agent;
    world_npc_combat_activate(w, i);
}

/** OpenRune NpcPlayerEscapeModeProcessor: away from the fled agent along the opposite diagonal, one step clamped to the max range
    square around the spawn; standing on that clamp is staying. The escape ends (wander) when the agent is gone, more than 25
    tiles away, or the NPC has not moved for more than 3 ticks. */
__attribute__((noinline)) static void world_npc_escape(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    const WorldAgent* a = c->target == WORLD_NO_AGENT ? NULL : &w->agents[c->target];
    if (!a || !a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != n->plane || world_cheb(n->x, n->y, a->p.x, a->p.y) > WORLD_NPC_ESCAPE_DISTANCE) {
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    const OsrsWorldNpcSpawn* s = world_npc_spawn(w, i);
    int sx = (int)osrs_world_tile_x(s->tile), sy = (int)osrs_world_tile_y(s->tile), r = OSRS_NPC_DEFS[c->def].max_range;
    int dx = n->x <= a->p.x ? -1 : 1, dy = n->y <= a->p.y ? -1 : 1;
    int x = n->x + dx, y = n->y + dy;
    x = x < sx - r ? sx - r : x > sx + r ? sx + r : x;
    y = y < sy - r ? sy - r : y > sy + r ? sy + r : y;
    if (x == n->x && y == n->y) return;
    n->dest_x = (uint16_t)x, n->dest_y = (uint16_t)y;
    if (world_npc_step_toward(w, n)) n->last_move = w->tick;
    else if (w->tick - n->last_move > WORLD_NPC_ESCAPE_STUCK_TICKS) world_npc_disengage(w, i, WORLD_NPC_WANDER);
}

/** wiki Aggressiveness: the aggression range is the max range square around the spawn, grown by the NPC's size, plus its
    attack range from that footprint; plus-shaped (no corners) for melee, square for ranged and magic. */
static inline int world_npc_in_aggression(const OsrsNpcDef* d, const OsrsWorldNpcSpawn* s, int size, int x, int y) {
    int sx = (int)osrs_world_tile_x(s->tile), sy = (int)osrs_world_tile_y(s->tile), m = d->max_range;
    int x0 = sx - m, x1 = sx + size - 1 + m, y0 = sy - m, y1 = sy + size - 1 + m;
    int dx = x < x0 ? x0 - x : x > x1 ? x - x1 : 0, dy = y < y0 ? y0 - y : y > y1 ? y - y1 : 0;
    if (world_npc_style(d->styles) == ATTACK_STYLE_MELEE && d->npc_id != WORLD_NPC_KBD) return (!dx || !dy) && dx + dy <= 1;
    return (dx > dy ? dx : dy) <= d->attack_range;
}

/** Dessous out of reach at WORLD_DESSOUS_TELEPORT_DISTANCE or more: he teleports to the first cardinal tile the agent can step onto
    (west, east, south, north; none: he stays); the WORLD_DESSOUS_BORED-th time he is bored and returns to his grave (gone, the fight
    over). */
static inline void world_dessous_teleport(World* w, uint32_t i, const WorldAgent* a) {
    WorldNpc* n = &w->npcs[i];
    if ((n->flags & WORLD_NPC_TELEPORTS) == (WORLD_DESSOUS_BORED - 1) * WORLD_NPC_TELEPORT) {
        world_npc_owned_leave(w, i);
        return;
    }
    static const int8_t STEP[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    uint8_t mask = world_step_mask(w, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    for (int k = 0; k < 4; k++) {
        if (!(mask & world_step_bit(STEP[k][0], STEP[k][1]))) continue;
        world_npc_move_to(w, n, (uint32_t)(a->p.x + STEP[k][0]), (uint32_t)(a->p.y + STEP[k][1]), a->plane);
        n->flags = (uint8_t)(n->flags + WORLD_NPC_TELEPORT);
        n->last_move = w->tick;
        return;
    }
}

/** Possessed cranes and mine carts in Treus Dayth's chamber damage an agent fighting him inside the room; returns 1 when an obstacle
    struck (wiki Treus Dayth: pickaxes fire when the player is not struck by an obstacle). */
static inline int world_treus_hazards(World* w, uint32_t i, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    int x = a->p.x, y = a->p.y;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_HEAT);
    if (w->tick % 3 == 0) {
        static const uint16_t CRANE[4][2] = {{2782, 4458}, {2787, 4446}, {2787, 4451}, {2793, 4458}};
        for (int k = 0; k < 4; k++)
            if (encounter_rect_distance(x, y, 1, CRANE[k][0], CRANE[k][1], 3) <= 1) {
                int max = osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MELEE ? WORLD_TREUS_CRANE_MAX / 2 : WORLD_TREUS_CRANE_MAX;
                int dmg = (int)encounter_rand_int(&st, max + 1);
                if (dmg > hp) dmg = hp;
                world_npc_hit_in(a, i, w->tick + 1, dmg, ATTACK_STYLE_MELEE, 0);
                return 1;
            }
    }
    if (((y == 4462 && x >= 2781 && x <= 2795) || (y == 4456 && ((x >= 2782 && x <= 2785) || (x >= 2791 && x <= 2794))) ||
         (x == 2783 && y >= 4446 && y <= 4453) || (x == 2785 && y >= 4447 && y <= 4453) || (x == 2791 && y >= 4447 && y <= 4454) ||
         (x == 2793 && y >= 4446 && y <= 4454)) &&
        !encounter_rand_int(&st, 4)) {
        int dmg = (int)encounter_rand_int(&st, WORLD_TREUS_CART_MAX + 1);
        if (dmg > hp) dmg = hp;
        world_npc_hit_in(a, i, w->tick + 1, dmg, ATTACK_STYLE_RANGED, 0);
        return 1;
    }
    return 0;
}

static inline int world_npc_chase_unleashed(World* w, uint32_t i, const WorldAgent* a) {
    WorldNpc* n = &w->npcs[i];
    if (encounter_entity_footprints_overlap(a->p.x, a->p.y, 1, n->x, n->y, n->size)) {
        uint32_t start = world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_STEP_OUT), 4);
        return world_npc_step_out(w, n, world_npc_spawn(w, i)->move, start, -1, 0, 0);
    }
    n->dest_x = (uint16_t)a->p.x, n->dest_y = (uint16_t)a->p.y;
    return world_npc_step_toward(w, n);
}

__attribute__((cold, noinline)) static void world_gwd_fight(World* w, uint32_t i, WorldGwdRoomId room) {
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    WorldGwdRoomId boss = world_gwd_boss_room(d->npc_id);
    uint32_t agent = c->target;
    const WorldAgent* a = agent == WORLD_NO_AGENT ? NULL : &w->agents[agent];
    if (!a || !a->placed || a->c.life != WORLD_LIFE_ALIVE || !world_gwd_in_room(room, a->p.x, a->p.y, a->plane)) {
        uint32_t next = world_gwd_pick_target(w, i, room);
        if (next == WORLD_NO_AGENT) {
            world_npc_disengage(w, i, WORLD_NPC_WANDER);
            if (boss != WORLD_GWD_NONE) c->hp = d->hp, world_npc_damaged_clear(w, i), c->def_drain = c->att_drain = 0, world_hero_release(w, i);
            return;
        }
        c->target = next, agent = next, a = &w->agents[agent];
    }
    if (boss == WORLD_GWD_NONE) {
        int style = world_npc_style(d->styles);
        int reaches = world_npc_reaches(w, n, a, style, d->attack_range);
        if (!reaches && w->tick >= c->action_clock &&
            c->aggr_agent != agent && c->aggr_agent != WORLD_NO_AGENT && c->last_combat + 3 >= w->tick) {
            const WorldAgent* alt = &w->agents[c->aggr_agent];
            if (alt->placed && alt->c.life == WORLD_LIFE_ALIVE && world_gwd_in_room(room, alt->p.x, alt->p.y, alt->plane)) {
                c->target = c->aggr_agent, agent = c->target, a = alt;
                reaches = world_npc_reaches(w, n, a, style, d->attack_range);
            }
        }
        if (reaches) {
            if (w->tick >= c->action_clock) world_npc_attack(w, i, agent, style);
            return;
        }
        if (world_npc_chase_unleashed(w, i, a)) n->last_move = w->tick;
        return;
    }
    if (!world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) && w->tick >= c->action_clock &&
        c->aggr_agent != agent && c->aggr_agent != WORLD_NO_AGENT && c->last_combat + 3 >= w->tick) {
        const WorldAgent* alt = &w->agents[c->aggr_agent];
        if (alt->placed && alt->c.life == WORLD_LIFE_ALIVE && world_gwd_in_room(room, alt->p.x, alt->p.y, alt->plane))
            c->target = c->aggr_agent, agent = c->target, a = alt;
    }
    if (boss == WORLD_GWD_ARMADYL) {
        if (!(a->ix.kind == WORLD_TARGET_NPC && a->ix.handle == i)) {
            if (world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1)) {
                if (w->tick >= c->action_clock) world_gwd_attack(w, i, agent, room, ATTACK_STYLE_MELEE);
                return;
            }
            if (world_npc_chase_unleashed(w, i, a)) n->last_move = w->tick;
            return;
        }
        if (w->tick < c->action_clock) return;
        uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT + 1);
        world_gwd_attack(w, i, agent, room, encounter_rand_int(&st, 2) ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC);
        return;
    }
    int melee = world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1);
    if (boss == WORLD_GWD_BANDOS) {
        if (w->tick >= c->action_clock) {
            uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT + 1);
            world_gwd_attack(w, i, agent, room, melee && encounter_rand_int(&st, 3) ? ATTACK_STYLE_MELEE : ATTACK_STYLE_RANGED);
            return;
        }
        if (!melee && world_npc_chase_unleashed(w, i, a)) n->last_move = w->tick;
        return;
    }
    if (!melee) {
        if (world_npc_chase_unleashed(w, i, a)) n->last_move = w->tick;
        return;
    }
    if (w->tick < c->action_clock) return;
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_COMBAT + 1);
    world_gwd_attack(w, i, agent, room, !encounter_rand_int(&st, 3) ? ATTACK_STYLE_MAGIC : ATTACK_STYLE_MELEE);
}

/** One combat tick: drop a lost target, retreat past the aggression range (world_npc_in_aggression), attack in reach when the clock allows, else a naive step toward the target that stays inside the
    max range square. */
__attribute__((noinline)) static void world_npc_fight(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    WorldGwdRoomId gwd = world_gwd_npc_room(d->npc_id);
    if (gwd != WORLD_GWD_NONE) {
        world_gwd_fight(w, i, gwd);
        return;
    }
    if (__builtin_expect((d->flags & OSRS_NPC_BOSS) != 0, 0) && world_boss_fight(w, i)) return;
    uint32_t agent = c->target;
    if (agent == WORLD_NO_AGENT) {
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    const WorldAgent* a = &w->agents[agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != n->plane) {
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    if (d->npc_id == WORLD_NPC_TREUS_DAYTH) {
        if (a->p.x < 2778 || a->p.x > 2798 || a->p.y < 4443 || a->p.y > 4463) return;
        if (world_treus_hazards(w, i, agent)) return;
    }
    if (__builtin_expect(d->npc_id == WORLD_NPC_CORPOREAL_BEAST, 0) && !world_corp_in_room(w, i, a)) {
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    const OsrsWorldNpcSpawn* s = world_npc_spawn(w, i);
    int sx = (int)osrs_world_tile_x(s->tile), sy = (int)osrs_world_tile_y(s->tile);
    if (s->wander && d->npc_id != WORLD_NPC_GIANT_MOLE && !world_npc_in_aggression(d, s, n->size, a->p.x, a->p.y)) {
        world_npc_escape_from(w, i, agent);
        return;
    }
    if (d->npc_id == 3518 && a->modal == WORLD_MODAL_DIALOG) return;
    int style = world_npc_fight_style(w, n, a, d);
    if (d->npc_id == WORLD_NPC_AGRITH_NAAR && !world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) &&
        osrs_prayer_overhead(a->c.prayers_on) == PRAYER_PROTECT_MAGIC && world_npc_reaches(w, n, a, ATTACK_STYLE_MAGIC, d->attack_range)) {
        if (w->tick < c->action_clock) return;
        int mid = n->size / 2;
        int pull[4][2] = {{n->x - 1, n->y + mid}, {n->x + n->size, n->y + mid}, {n->x + mid, n->y - 1}, {n->x + mid, n->y + n->size}};
        for (int k = 0; k < 4; k++) {
            if (osrs_world_flags(w->s, (uint32_t)pull[k][0], (uint32_t)pull[k][1], n->plane) & OSRS_WORLD_FLOOR_BLOCKED) continue;
            world_agent_place(w, agent, (uint32_t)pull[k][0], (uint32_t)pull[k][1], n->plane);
            c->action_clock = w->tick + d->attack_speed;
            return;
        }
    }
    if (d->npc_id == WORLD_NPC_TREUS_DAYTH || world_npc_reaches(w, n, a, style, d->attack_range)) {
        if (d->npc_id == WORLD_NPC_DAMIS_TOUGHER) {
            int16_t* pr = &w->agents[agent].p.current[OSRS_SKILL_PRAYER];
            *pr = (int16_t)(*pr > *pr / 20 + 1 ? *pr - *pr / 20 - 1 : 0);
        }
        if (w->tick < c->action_clock) return;
        if (world_npc_can_attack(w, i, agent)) world_npc_attack(w, i, agent, style);
        else world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    if (d->npc_id == WORLD_NPC_AGRITH_NAAR) return;
    if (d->npc_id == WORLD_NPC_DESSOUS && world_cheb(n->x, n->y, a->p.x, a->p.y) >= WORLD_DESSOUS_TELEPORT_DISTANCE) {
        world_dessous_teleport(w, i, a);
        return;
    }
    if (encounter_entity_footprints_overlap(a->p.x, a->p.y, 1, n->x, n->y, n->size)) {
        uint32_t start = world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_STEP_OUT), 4);
        if (world_npc_step_out(w, n, s->move, start, d->npc_id == WORLD_NPC_GIANT_MOLE ? -1 : (int)d->max_range, sx, sy))
            n->last_move = w->tick;
        return;
    }
    uint16_t x = n->x, y = n->y;
    n->dest_x = (uint16_t)a->p.x, n->dest_y = (uint16_t)a->p.y;
    if (!world_npc_step_toward(w, n)) return;
    if (d->npc_id != WORLD_NPC_GIANT_MOLE && world_cheb(n->x, n->y, sx, sy) > d->max_range) world_npc_move_to(w, n, x, y, n->plane);
    else n->last_move = w->tick;
}

/** rsmod NpcExtensions.combatDefaultRetaliate: retaliates when not already fighting (or idle past the active-combat window),
    attack clock ceil(rate / 2) away (wiki Attack speed: retaliates ceil(rate / 2 + 1) ticks after the attack, the hit lands a tick after it; rsmod floors); escapes when the attacker is outside its aggression range. A low-hitpoints retreater escapes
    at 1 hitpoint or less first, even mid-fight (LostCity npc_combat.rs2 checks npc_param(retreat) before the retaliation clock;
    retreat = 1 is the chicken value, the only one in its configs). */
__attribute__((noinline)) static void world_npc_retaliate(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    c->retal_tick = 0;
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    WorldNpc* n = &w->npcs[i];
    if (!(c->flags & WORLD_NPC_CAN_ATTACK) || c->aggr_agent == WORLD_NO_AGENT) return;
    const WorldAgent* a = &w->agents[c->aggr_agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE || a->plane != n->plane) return;
    if (d->retreat == OSRS_NPC_RETREAT_LOW_HP && world_npc_hp(w, i) <= WORLD_NPC_LOW_HP_RETREAT) {
        world_npc_escape_from(w, i, c->aggr_agent);
        return;
    }
    if (n->mode == WORLD_NPC_COMBAT && c->action_clock + OSRS_PJ_TICKS_NPC >= w->tick) return;
    WorldGwdRoomId gwd = world_gwd_npc_room(d->npc_id);
    if (gwd != WORLD_GWD_NONE) {
        if (!world_gwd_in_room(gwd, a->p.x, a->p.y, a->plane)) return;
        c->target = c->aggr_agent;
        c->action_clock = w->tick + (d->attack_speed + 1u) / 2u;
        n->mode = WORLD_NPC_COMBAT;
        return;
    }
    const OsrsWorldNpcSpawn* s = world_npc_spawn(w, i);
    if (d->retreat == OSRS_NPC_RETREAT_ALWAYS ||
        (s->wander && d->npc_id != WORLD_NPC_GIANT_MOLE && !world_npc_in_aggression(d, s, n->size, a->p.x, a->p.y))) {
        world_npc_escape_from(w, i, c->aggr_agent);
        return;
    }
    c->target = c->aggr_agent;
    c->action_clock = w->tick + (d->attack_speed + 1u) / 2u;
    n->mode = WORLD_NPC_COMBAT;
}

/** Combat gear, excluding cosmetics and items with only penalties. */
static inline int world_weapon_obj(uint16_t obj) {
    const OsrsObjEquip* e = obj == OSRS_OBJ_NONE ? NULL : osrs_obj_equip(obj);
    if (!e || e->wearpos[0] != OSRS_WEARPOS_RIGHT_HAND) return 0;
    for (int b = OSRS_OBJ_BONUS_ATTACK_STAB; b <= OSRS_OBJ_BONUS_ATTACK_RANGED; b++)
        if (e->bonus[b] > 0) return 1;
    return e->bonus[OSRS_OBJ_BONUS_MELEE_STRENGTH] > 0 || e->bonus[OSRS_OBJ_BONUS_RANGED_STRENGTH] > 0 ||
           e->bonus[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS] > 0;
}

static inline int world_armor_obj(uint16_t obj) {
    const OsrsObjEquip* e = obj == OSRS_OBJ_NONE ? NULL : osrs_obj_equip(obj);
    if (!e) return 0;
    int pos = e->wearpos[0];
    if (pos != OSRS_WEARPOS_HAT && pos != OSRS_WEARPOS_TORSO && pos != OSRS_WEARPOS_LEGS && pos != OSRS_WEARPOS_LEFT_HAND) return 0;
    for (int b = OSRS_OBJ_BONUS_DEFENCE_STAB; b <= OSRS_OBJ_BONUS_DEFENCE_RANGED; b++)
        if (e->bonus[b] > 0) return 1;
    return 0;
}

static inline int world_agent_armored(const WorldAgent* a) {
    return world_armor_obj(a->worn.obj[OSRS_WEARPOS_TORSO]) || world_armor_obj(a->worn.obj[OSRS_WEARPOS_LEGS]) ||
           world_armor_obj(a->worn.obj[OSRS_WEARPOS_HAT]) || world_armor_obj(a->worn.obj[OSRS_WEARPOS_LEFT_HAND]);
}

/** A worn weapon or armour (world_armed_obj). */
static inline int world_agent_armed(const WorldAgent* a) {
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (world_armed_obj(a->worn.obj[s])) return 1;
    return 0;
}

static inline uint8_t world_hunt_cell_head(const World* w, uint32_t plane, uint32_t cx, uint32_t cy) {
    uint32_t tag = (plane << 22 | cx << 11 | cy) << 8;
    for (uint32_t s = ((tag >> 8) * 0x9E3779B1u) >> 23;; s = (s + 1) & WORLD_HUNT_MASK) {
        uint32_t v = w->hunt_slot[s];
        if (!v) return WORLD_HUNT_SMALL_END;
        if ((v & ~0xFFu) == tag) return (uint8_t)((v & 0xFFu) - 1u);
    }
}

static inline int world_npc_hunt_ok(const World* w, uint32_t i, const WorldNpc* n, const OsrsNpcDef* d, uint32_t k) {
    const WorldAgent* a = &w->agents[k];
    uint32_t area = w->combat.hunt_pos[k].area;
    if (!(area & OSRS_WORLD_AREA_MULTI) && ((a->c.pvn_last && a->c.pvn_last + OSRS_PJ_TICKS_NPC > w->tick && a->c.aggr_npc != i) ||
                                            (a->c.pvp_last && a->c.pvp_last + OSRS_WILDY_PJ_TICKS_PVP > w->tick)))
        return 0;
    if (d->hunt_mode != OSRS_NPC_HUNT_ALWAYS && d->combat_level < OSRS_NPC_AGGRESSION_ALWAYS_COMBAT &&
        !(area & OSRS_WORLD_AREA_WILDERNESS) && world_combat_level(&a->p) > OSRS_NPC_AGGRESSION_LEVEL_MULTIPLIER * d->combat_level)
        return 0;
    if (d->hunt_mode == OSRS_NPC_HUNT_WEAPON && a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE) return 0;
    if (d->hunt_mode == OSRS_NPC_HUNT_ARMED && !world_agent_armed(a)) return 0;
    if (world_tolerant(w, a, d)) return 0;
    return world_line_of_sight(w, n->plane, a->p.x, a->p.y, n->x, n->y, n->size, n->size);
}

/** OpenRune NpcPlayerHuntProcessor: a reservoir pick among agents within hunt range of the NPC's south-west tile, in sight,
    not tolerant, inside the level gate (twice the NPC's level, skipped from level 63 and in the Wilderness), armed for a WEAPON or
    ARMED hunter, and not locked in single-way combat. */
#ifdef __cplusplus
static_assert(sizeof(WorldHuntPos) == 16 && offsetof(WorldHuntPos, hx) == 8 && offsetof(WorldHuntPos, hy) == 12,
              "WorldHuntPos SIMD layout");
#else
_Static_assert(sizeof(WorldHuntPos) == 16 && offsetof(WorldHuntPos, hx) == 8 && offsetof(WorldHuntPos, hy) == 12,
               "WorldHuntPos SIMD layout");
#endif

static inline uint32_t world_npc_hunt(World* w, uint32_t i) {
    const WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = world_npc_def(w, i);
    WorldGwdRoomId gwd = world_gwd_npc_room(d->npc_id);
    if (gwd != WORLD_GWD_NONE) return (w->hunt_gwd_mask & (1u << gwd)) ? world_gwd_pick_target(w, i, gwd) : WORLD_NO_AGENT;
    int32_t r = d->hunt_range, x = n->x | n->plane << 15, y = n->y;
    uint32_t pick = WORLD_NO_AGENT, seen = 0;
    if (w->combat.hunt_cell_key) {
        if (w->combat.hunt_dirty) world_hunt_grid_build(w);
        if (!w->combat.hunt_used_n) return WORLD_NO_AGENT;
        uint32_t x0 = n->x > (uint32_t)r ? (uint32_t)(n->x - r) >> 3 : 0, x1 = (uint32_t)(n->x + r) >> 3;
        uint32_t y0 = n->y > (uint32_t)r ? (uint32_t)(n->y - r) >> 3 : 0, y1 = (uint32_t)(n->y + r) >> 3;
        for (uint32_t cx = x0; cx <= x1; cx++)
            for (uint32_t cy = y0; cy <= y1; cy++)
                for (uint32_t k = world_hunt_grid_head(w, cx, cy, n->plane); k != WORLD_NO_AGENT; k = w->combat.hunt_agent_next[k]) {
                    int32_t dx = w->combat.hunt_pos[k].hx - x, dy = w->combat.hunt_pos[k].hy - y;
                    if ((dx < 0 ? -dx : dx) > r || (dy < 0 ? -dy : dy) > r || !world_npc_hunt_ok(w, i, n, d, k)) continue;
                    if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = k;
                }
        return pick;
    }
    if (!w->hunt_used_n) return WORLD_NO_AGENT;
    if (w->agent_count > 16 || w->combat.hunt_dirty) {
        uint32_t x0 = n->x > (uint32_t)r ? (uint32_t)(n->x - r) >> 3 : 0, x1 = (uint32_t)(n->x + r) >> 3;
        uint32_t y0 = n->y > (uint32_t)r ? (uint32_t)(n->y - r) >> 3 : 0, y1 = (uint32_t)(n->y + r) >> 3;
        if (x0 == x1 && y0 == y1) {
            for (uint8_t k = world_hunt_cell_head(w, n->plane, x0, y0); k != WORLD_HUNT_SMALL_END; k = w->hunt_next[k]) {
                int32_t dx = w->combat.hunt_pos[k].hx - x, dy = w->combat.hunt_pos[k].hy - y;
                if ((dx < 0 ? -dx : dx) > r || (dy < 0 ? -dy : dy) > r || !world_npc_hunt_ok(w, i, n, d, k)) continue;
                if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = k;
            }
            return pick;
        }
        if ((x1 - x0 + 1) * (y1 - y0 + 1) <= 16) {
            uint8_t first = WORLD_HUNT_SMALL_END;
            int cells = 0;
            uint64_t cands[4] = {0};
            for (uint32_t cx = x0; cx <= x1; cx++)
                for (uint32_t cy = y0; cy <= y1; cy++) {
                    uint8_t h = world_hunt_cell_head(w, n->plane, cx, cy);
                    if (h == WORLD_HUNT_SMALL_END) continue;
                    if (!cells) {
                        first = h;
                        cells = 1;
                    } else {
                        if (cells == 1) {
                            for (uint8_t k = first; k != WORLD_HUNT_SMALL_END; k = w->hunt_next[k]) {
                                int32_t dx = w->combat.hunt_pos[k].hx - x, dy = w->combat.hunt_pos[k].hy - y;
                                if ((dx < 0 ? -dx : dx) <= r && (dy < 0 ? -dy : dy) <= r) cands[k >> 6] |= 1ull << (k & 63);
                            }
                            cells = 2;
                        }
                        for (uint8_t k = h; k != WORLD_HUNT_SMALL_END; k = w->hunt_next[k]) {
                            int32_t dx = w->combat.hunt_pos[k].hx - x, dy = w->combat.hunt_pos[k].hy - y;
                            if ((dx < 0 ? -dx : dx) <= r && (dy < 0 ? -dy : dy) <= r) cands[k >> 6] |= 1ull << (k & 63);
                        }
                    }
                }
            if (!cells) return WORLD_NO_AGENT;
            if (cells == 1) {
                for (uint8_t k = first; k != WORLD_HUNT_SMALL_END; k = w->hunt_next[k]) {
                    int32_t dx = w->combat.hunt_pos[k].hx - x, dy = w->combat.hunt_pos[k].hy - y;
                    if ((dx < 0 ? -dx : dx) > r || (dy < 0 ? -dy : dy) > r || !world_npc_hunt_ok(w, i, n, d, k)) continue;
                    if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = k;
                }
                return pick;
            }
            for (uint32_t word = 0; word <= (uint32_t)(w->agent_count - 1) / 64; word++)
                for (uint64_t bits = cands[word]; bits; bits &= bits - 1) {
                    uint32_t k = word * 64 + (uint32_t)__builtin_ctzll(bits);
                    if (!world_npc_hunt_ok(w, i, n, d, k)) continue;
                    if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = k;
                }
            return pick;
        }
    }
    const WorldHuntPos* hp = w->combat.hunt_pos;
    uint32_t n_ag = w->agent_count, k = 0;
#if defined(__aarch64__)
    int32x4_t vx = vdupq_n_s32(x), vy = vdupq_n_s32(y), vr = vdupq_n_s32(r);
    for (; k + 8 <= n_ag; k += 8) {
        int32x4x4_t g0 = vld4q_s32((const int32_t*)(hp + k));
        int32x4x4_t g1 = vld4q_s32((const int32_t*)(hp + k + 4));
        uint32x4_t m0 = vandq_u32(vcleq_s32(vabdq_s32(g0.val[2], vx), vr), vcleq_s32(vabdq_s32(g0.val[3], vy), vr));
        uint32x4_t m1 = vandq_u32(vcleq_s32(vabdq_s32(g1.val[2], vx), vr), vcleq_s32(vabdq_s32(g1.val[3], vy), vr));
        uint16x8_t m8 = vuzp1q_u16(vreinterpretq_u16_u32(m0), vreinterpretq_u16_u32(m1));
        if (__builtin_expect(vmaxvq_u16(m8) != 0, 0)) {
            static const uint16_t kBits8[8] = {1, 2, 4, 8, 16, 32, 64, 128};
            uint32_t mask = (uint32_t)vaddvq_u16(vandq_u16(m8, vld1q_u16(kBits8)));
            for (; mask; mask &= mask - 1u) {
                uint32_t idx = k + (uint32_t)__builtin_ctz(mask);
                if (!world_npc_hunt_ok(w, i, n, d, idx)) continue;
                if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = idx;
            }
        }
    }
    for (; k + 4 <= n_ag; k += 4) {
        int32x4x4_t g0 = vld4q_s32((const int32_t*)(hp + k));
        uint32x4_t m0 = vandq_u32(vcleq_s32(vabdq_s32(g0.val[2], vx), vr), vcleq_s32(vabdq_s32(g0.val[3], vy), vr));
        if (__builtin_expect(vmaxvq_u32(m0) != 0, 0)) {
            static const uint32_t kBits4[4] = {1, 2, 4, 8};
            uint32_t mask = vaddvq_u32(vandq_u32(m0, vld1q_u32(kBits4)));
            for (; mask; mask &= mask - 1u) {
                uint32_t idx = k + (uint32_t)__builtin_ctz(mask);
                if (!world_npc_hunt_ok(w, i, n, d, idx)) continue;
                if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = idx;
            }
        }
    }
#elif defined(__AVX2__)
    __m256i vxy = _mm256_setr_epi32(x, y, x, y, x, y, x, y);
    __m256i vr = _mm256_set1_epi32(r);
    __m256i vzero = _mm256_setzero_si256();
    for (; k + 8 <= n_ag; k += 8) {
        __m256i p0 = _mm256_unpackhi_epi64(_mm256_loadu_si256((const __m256i*)(hp + k)),
                                           _mm256_loadu_si256((const __m256i*)(hp + k + 2)));
        __m256i p1 = _mm256_unpackhi_epi64(_mm256_loadu_si256((const __m256i*)(hp + k + 4)),
                                           _mm256_loadu_si256((const __m256i*)(hp + k + 6)));
        __m256i gt0 = _mm256_cmpgt_epi32(_mm256_abs_epi32(_mm256_sub_epi32(p0, vxy)), vr);
        __m256i gt1 = _mm256_cmpgt_epi32(_mm256_abs_epi32(_mm256_sub_epi32(p1, vxy)), vr);
        uint32_t m0 = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(gt0, vzero)));
        uint32_t m1 = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(gt1, vzero)));
        if (__builtin_expect((m0 | m1) != 0, 0)) {
            uint32_t mask = ((m0 & 9u) | ((m0 & 2u) << 1) | ((m0 & 4u) >> 1)) |
                            (((m1 & 9u) | ((m1 & 2u) << 1) | ((m1 & 4u) >> 1)) << 4);
            for (; mask; mask &= mask - 1u) {
                uint32_t idx = k + (uint32_t)__builtin_ctz(mask);
                if (!world_npc_hunt_ok(w, i, n, d, idx)) continue;
                if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = idx;
            }
        }
    }
    for (; k + 4 <= n_ag; k += 4) {
        __m256i p0 = _mm256_unpackhi_epi64(_mm256_loadu_si256((const __m256i*)(hp + k)),
                                           _mm256_loadu_si256((const __m256i*)(hp + k + 2)));
        __m256i gt0 = _mm256_cmpgt_epi32(_mm256_abs_epi32(_mm256_sub_epi32(p0, vxy)), vr);
        uint32_t m0 = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(gt0, vzero)));
        if (__builtin_expect(m0 != 0, 0)) {
            uint32_t mask = (m0 & 9u) | ((m0 & 2u) << 1) | ((m0 & 4u) >> 1);
            for (; mask; mask &= mask - 1u) {
                uint32_t idx = k + (uint32_t)__builtin_ctz(mask);
                if (!world_npc_hunt_ok(w, i, n, d, idx)) continue;
                if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = idx;
            }
        }
    }
#endif
    for (; k < n_ag; k++) {
        int32_t dx = hp[k].hx - x, dy = hp[k].hy - y;
        if ((dx < 0 ? -dx : dx) > r || (dy < 0 ? -dy : dy) > r || !world_npc_hunt_ok(w, i, n, d, k)) continue;
        if (++seen == 1 || !world_rng_below(world_rng(w->seed, w->tick, WORLD_ENTITY_NPC | i, WORLD_RNG_HUNT + seen), seen)) pick = k;
    }
    return pick;
}

static inline int world_npc_dot_death(World* w, uint32_t i) {
    if (w->combat.npc[i].hp) return 0;
    if (w->npcs[i].flags & WORLD_NPC_QUEST_DEATH) {
        uint32_t hero = world_hero(w, i);
        if (hero != WORLD_NO_AGENT) world_quest_npc_death(w, hero, i);
        if (w->combat.npc[i].hp) return 0;
    }
    world_npc_dying(w, i);
    return 1;
}

/** A due toxin pulse on NPC i (OpenRune NpcPoison.onPoisonTimerTick): out of combat for WORLD_NPC_TOXIN_IDLE ticks the toxin wears off
    (wiki Poison, 15 March 2023: 54 seconds), else the pulse hits, credited to nobody. Returns 1 when it killed the NPC. */
static inline int world_npc_toxin(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    if (w->npcs[i].mode != WORLD_NPC_COMBAT && w->tick >= c->last_combat + WORLD_NPC_TOXIN_IDLE) {
        c->toxin = 0, c->toxin_level = 0;
        return 0;
    }
    int damage = world_toxin_pulse(&c->toxin, &c->toxin_level, &c->toxin_tick, w->tick);
    uint16_t hp = world_npc_hp(w, i);
    c->hp = world_slayer_land(w, WORLD_NO_AGENT, c->def, hp, damage, 0);
    world_npc_damaged_sync(w, i);
    world_combat_event(w, WORLD_EVENT_HIT, WORLD_ENTITY_NPC | i, WORLD_ENTITY_NPC | i, damage, WORLD_SWING_NPC, 0, 0);
    return world_npc_dot_death(w, i);
}

static inline int world_npc_burn(World* w, uint32_t i) {
    WorldNpcCombat* c = &w->combat.npc[i];
    c->burn_remaining--;
    c->burn_tick = w->tick + 4u;
    int hp = world_npc_hp(w, i);
    c->hp = (uint16_t)(hp > 1 ? hp - 1 : 0);
    world_npc_damaged_sync(w, i);
    world_combat_event(w, WORLD_EVENT_HIT, WORLD_ENTITY_NPC | i, WORLD_ENTITY_NPC | i, 1, WORLD_SWING_NPC, 0, 0);
    return world_npc_dot_death(w, i);
}

/** NPC turn for combat-capable spawns. Returns 1 when it consumed the turn (the engine's wander turn is skipped). */
static inline int world_combat_npc_turn(World* w, uint32_t i) {
    switch (world_combat_boss_kind(w, i)) {
        case WBOSS_COX:
        case WBOSS_TOA:
        case WBOSS_TZHAAR:
        case WBOSS_NEX_MOONS:
        case WBOSS_TOB:
        case WBOSS_GAUNTLET_COLO:
        case WBOSS_SKILLING:
        case WBOSS_DT2_NM:
        case WBOSS_MINIGAMES_BIS:
        case WBOSS_MIDGAME:
            return 1;
        case WBOSS_SLAYER:
        case WBOSS_NONE:
            if (__builtin_expect(w->combat.slayer_boss_n != 0, 0) && world_slayer_boss_owns_npc(w, i)) return 1;
            break;
        default:
            break;
    }
    WorldNpcCombat* c = &w->combat.npc[i];
    if (c->def == WORLD_NONE16) {
        if (i < w->s->npc_spawn_count) w->npc_combat_active[i >> 6] &= ~(1ull << (i & 63));
        return 0;
    }
    WorldNpc* n = &w->npcs[i];
    if (n->mode == WORLD_NPC_DEAD) {
        if (i < w->s->npc_spawn_count) w->npc_combat_active[i >> 6] &= ~(1ull << (i & 63));
        return 0;
    }
    if (n->mode == WORLD_NPC_DYING) {
        if (w->tick >= n->respawn_tick) {
            if (OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_KQ_P1) world_kq_morph(w, i);
            else world_npc_die(w, i);
        }
        return 1;
    }
    if (c->lock_until > w->tick) {
        c->retal_tick = 0;
        return 0;
    }
    if (c->flags & WORLD_NPC_HERO) world_npc_hp(w, i);
    if (c->toxin && w->tick >= c->toxin_tick && world_npc_toxin(w, i)) return 1;
    if (__builtin_expect(c->burn_remaining && w->tick >= c->burn_tick, 0) && world_npc_burn(w, i)) return 1;
    uint16_t nid = OSRS_NPC_DEFS[c->def].npc_id;
    if (__builtin_expect(w->combat.scorpia.active, 0) && nid == WORLD_NPC_SCORPIA)
        world_scorpia_guardians_tick(w, i);
    if (__builtin_expect(nid == WORLD_NPC_DARK_ENERGY_CORE, 0)) {
        world_corp_core_turn(w, i);
        return 1;
    }
    if (__builtin_expect(nid == WORLD_NPC_ZOMBIFIED_SPAWN, 0)) {
        world_vorkath_spawn_turn(w, i);
        return 1;
    }
    if (__builtin_expect(nid == WORLD_NPC_SNAKELING_MELEE || nid == WORLD_NPC_SNAKELING_MAGIC, 0)) {
        world_zulrah_snakeling_turn(w, i);
        return 1;
    }
    if (__builtin_expect(nid == WORLD_NPC_CORPOREAL_BEAST, 0)) world_corp_tick(w, i);
    if (c->retal_tick && w->tick >= c->retal_tick) world_npc_retaliate(w, i);
    if (n->mode == WORLD_NPC_RETREAT) {
        world_npc_escape(w, i);
        return 1;
    }
    if (n->mode == WORLD_NPC_WANDER && (c->flags & WORLD_NPC_HUNTS)) {
        uint32_t k = world_npc_hunt(w, i);
        if (k != WORLD_NO_AGENT) {
            c->target = k;
            n->mode = WORLD_NPC_COMBAT;
        }
    }
    if (n->mode != WORLD_NPC_COMBAT) {
        if (i < w->s->npc_spawn_count && !(c->flags & (WORLD_NPC_HUNTS | WORLD_NPC_HERO)) && !c->toxin && !c->burn_remaining && !c->retal_tick && c->lock_until <= w->tick &&
            !(w->combat.scorpia.active && OSRS_NPC_DEFS[c->def].npc_id == WORLD_NPC_SCORPIA))
            w->npc_combat_active[i >> 6] &= ~(1ull << (i & 63));
        return 0;
    }
    world_npc_fight(w, i);
    return 1;
}

/* ---- agent turn: incoming hits, death, auto-retaliate, tolerance, grave expiry, upkeep ---- */

/* osrs-dumps rev 241 symbols/obj.sym 11090 jewl_necklace_of_phoenix. */
#define WORLD_PHOENIX_NECKLACE_OBJ 11090

/** wiki Phoenix necklace: the wearer heals 30% of its maximum Hitpoints, the necklace is destroyed and the hits on their way to the
    wearer (its queued NPC hits, other agents' pending hits on it) are cleared. */
__attribute__((cold, noinline)) static void world_phoenix_save(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    a->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(a->p.current[OSRS_SKILL_HITPOINTS] + a->p.base[OSRS_SKILL_HITPOINTS] * 3 / 10);
    a->worn.obj[OSRS_WEARPOS_FRONT] = OSRS_OBJ_NONE, a->worn.count[OSRS_WEARPOS_FRONT] = 0;
    a->worn.rev = osrs_rev_next(a->worn.rev);
    a->c.in_n = 0;
    w->combat.hit_max_mask[agent] &= 0xFFFFFFFFull;
    if (!a->c.pvp_in_count) return;
    if (!a->c.pvp_from_overflow) {
        for (uint8_t s = 0; s < a->c.q->pvp_from.n; s++) {
            uint32_t sid = a->c.q->pvp_from.id[s];
            WorldCombatAgent* o = &w->agents[sid].c;
            for (int h = 0; h < o->out_n;)
                if (o->q->out[h].kind == WORLD_HIT_PLAYER && o->q->out[h].target == agent)
                    o->q->out[h] = o->q->out[--o->out_n], world_hit_max_pop(&w->combat.hit_max_mask[sid], h, o->out_n), w->combat.pvp_hits--, a->c.pvp_in_count--;
                else h++;
        }
    } else {
        for (uint32_t k = 0; a->c.pvp_in_count && k < w->agent_count; k++) {
            WorldCombatAgent* o = &w->agents[k].c;
            for (int h = 0; h < o->out_n;)
                if (o->q->out[h].kind == WORLD_HIT_PLAYER && o->q->out[h].target == agent)
                    o->q->out[h] = o->q->out[--o->out_n], world_hit_max_pop(&w->combat.hit_max_mask[k], h, o->out_n), w->combat.pvp_hits--, a->c.pvp_in_count--;
                else h++;
        }
    }
    world_aset_clear(&a->c.q->pvp_from);
    a->c.pvp_from_overflow = 0;
}

/** A hit left the wearer of the phoenix necklace alive at 20% of its Hitpoints or less: world_phoenix_save, before Redemption and the
    ring of life. */
static inline void world_phoenix(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (a->worn.obj[OSRS_WEARPOS_FRONT] == WORLD_PHOENIX_NECKLACE_OBJ && hp > 0 && hp * 5 <= a->p.base[OSRS_SKILL_HITPOINTS]) world_phoenix_save(w, agent);
}

/** The worn ring's low Hitpoints trigger, WORLD_TARGET_WORN op 0 (wiki Ring of life). */
__attribute__((cold, noinline)) static void world_ring_trigger(World* w, uint32_t agent) {
    const WorldTarget t = {.handle = OSRS_WEARPOS_RING, .type = w->agents[agent].worn.obj[OSRS_WEARPOS_RING], .kind = WORLD_TARGET_WORN};
    uint16_t script = world_target_script(w, &t, WORLD_TRIGGER_OP);
    if (script) world_run_script(w, agent, script, &t, 0);
}

/** A hit left the agent alive at 10% of its Hitpoints or less wearing a ring: world_ring_trigger. */
static inline void world_worn_low_hp(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (a->worn.obj[OSRS_WEARPOS_RING] != OSRS_OBJ_NONE && hp > 0 && hp * 10 <= a->p.base[OSRS_SKILL_HITPOINTS]) world_ring_trigger(w, agent);
}

/** wiki Redemption: a hit leaving the agent alive below 10% of its hitpoints heals a quarter of its base Prayer and drains every
    prayer point. */
static inline void world_redemption(WorldAgent* a) {
    WorldPlayer* p = &a->p;
    int hp = p->current[OSRS_SKILL_HITPOINTS];
    if (!(a->c.prayers_on & OSRS_PRAYER_BIT(OSRS_PRAYER_REDEMPTION)) || hp <= 0 || hp * 10 >= p->base[OSRS_SKILL_HITPOINTS]) return;
    p->current[OSRS_SKILL_HITPOINTS] = (int16_t)(hp + p->base[OSRS_SKILL_PRAYER] / 4);
    p->current[OSRS_SKILL_PRAYER] = 0;
    world_prayers_set(a, 0);
    a->c.prayers_on = 0;
}

/** wiki Retribution: deals 0..floor(base_prayer * 0.25) typeless AoE damage to attackable targets (NPCs/players)
    in the 3x3 around the dying agent. */
static inline void world_retribution_aoe(World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    int max_hit = a->p.base[OSRS_SKILL_PRAYER] / 4;
    if (max_hit <= 0) return;
    int multi = world_in_multi(w, a);
    int hits = 0;
    uint32_t st = world_combat_seed(w, agent, WORLD_RNG_COMBAT + 7);
    for (uint32_t idx = 0; idx < w->active_npc_count; idx++) {
        uint32_t j = w->active_npc_list[idx];
        const WorldNpc* m = &w->npcs[j];
        if (m->plane != a->plane || !osrs_aoe_touches(a->p.x, a->p.y, m->x, m->y, m->size) || !world_npc_targetable(m)) continue;
        if (!world_npc_attack_op(w, j) || !world_can_attack_npc(w, agent, j)) continue;
        int dmg = encounter_rand_int(&st, max_hit + 1);
        WorldHitOut h = {0};
        h.tick = w->tick, h.target = j, h.damage = (int16_t)dmg, h.kind = WORLD_HIT_NPC, h.drop = OSRS_OBJ_NONE, h.recoil = 1;
        if (!world_boss_dispatch_land_hit(w, agent, &h)) {
            WorldNpcCombat* nc = &w->combat.npc[j];
            if (nc->def != WORLD_NONE16) {
                world_npc_combat_activate(w, j);
                uint16_t hp = world_npc_hp(w, j);
                nc->hp = world_slayer_land(w, agent, nc->def, hp, dmg, 0);
                world_hero_add(w, j, agent, hp - nc->hp);
                world_npc_damaged_sync(w, j);
                world_combat_event_hit(w, agent, WORLD_ENTITY_NPC | j, dmg, WORLD_SWING_WEAPON, dmg > 0 && dmg == max_hit);
                if (!nc->hp) {
                    if (m->flags & WORLD_NPC_QUEST_DEATH) world_quest_npc_death(w, agent, j);
                    world_npc_dying(w, j);
                }
            }
        }
        hits++;
        if (!multi) return;
    }
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (k == agent) continue;
        WorldAgent* b = &w->agents[k];
        if (!b->placed || b->c.life != WORLD_LIFE_ALIVE || b->plane != a->plane) continue;
        if (!osrs_aoe_touches(a->p.x, a->p.y, b->p.x, b->p.y, 1)) continue;
        if (!world_can_attack_player(w, agent, k)) continue;
        int dmg = encounter_rand_int(&st, max_hit + 1);
        int before = b->p.current[OSRS_SKILL_HITPOINTS];
        world_damage_player(&b->p, dmg);
        int taken = before - b->p.current[OSRS_SKILL_HITPOINTS];
        world_combat_event_hit(w, agent, k, dmg, WORLD_SWING_WEAPON, dmg > 0 && dmg == max_hit);
        if (taken > 0) world_pvp_damage_add(w, k, agent, (uint32_t)taken);
        world_phoenix(w, k);
        world_redemption(b);
        world_worn_low_hp(w, k);
        if (!b->p.current[OSRS_SKILL_HITPOINTS]) world_death_begin_from(w, k, taken ? WORLD_DEATH_PVP : WORLD_DEATH_OTHER);
        hits++;
        if (!multi) return;
    }
    (void)hits;
}

/** Per tick: consumable clocks count down, active prayers drain (not on activation tick), stat clocks run (Preserve 150 after
    25t warmup, separate Rapid Restore 50t timer, Rapid Heal / HP cape / Max cape 50t non-stacking, Regen bracelet +2 HP/cycle),
    and queued stances land. Prayer activation sync happens at tick start in world_prayers_sync_start. */
static inline void world_agent_upkeep(WorldAgent* a, uint32_t tick) {
    WorldPlayer* p = &a->p;
    WorldCombatAgent* c = &a->c;
    if (__builtin_expect((p->food_timer | p->potion_timer | p->karambwan_timer) != 0, 0)) {
        p->food_timer -= p->food_timer > 0;
        p->potion_timer -= p->potion_timer > 0;
        p->karambwan_timer -= p->karambwan_timer > 0;
    }
    if (__builtin_expect(c->prayers != 0, 0)) {
        if (world_drain_prayer_points(p, osrs_prayer_drain_effect(c->prayers & ~c->prayers_new), world_worn(a).b[OSRS_OBJ_BONUS_PRAYER]))
            world_prayers_set(a, 0);
        if (__builtin_expect(c->prayers_new != 0, 0)) c->prayers_new = 0;
    }
    if (__builtin_expect(p->special_energy < 100 || p->item_effect_state.special_regen_ticks != 0, 0))
        osrs_special_regen_step(&p->special_energy, &p->item_effect_state.special_regen_ticks,
                                a->worn.obj[OSRS_WEARPOS_RING] == ITEM_DATABASE[ITEM_LIGHTBEARER].item_id ? OSRS_SPEC_REGEN_MODE_LIGHTBEARER
                                                                                                        : OSRS_SPEC_REGEN_MODE_NORMAL);
    if (__builtin_expect(p->soul_stacks > 0, 0)) world_soul_tick(a);
    uint16_t back = a->worn.obj[OSRS_WEARPOS_BACK];
    int hp_cape = back == 9768 || back == 9769 || back == 13280;
    int regen_bracelet = a->worn.obj[OSRS_WEARPOS_HANDS] == 11133;
    if (__builtin_expect(!c->divine_until && !c->prayers && !hp_cape && !regen_bracelet &&
                         c->clocks.boost < 99 && c->clocks.restore < 99 && c->clocks.heal < 99, 1)) {
        c->clocks.boost++;
        c->clocks.restore++;
        c->clocks.heal++;
    } else {
        int16_t before[5];
        if (c->divine_until)
            for (int k = 0; k < 5; k++) before[k] = p->current[WORLD_DIVINE_SKILLS[k]];
        int preserve = (c->prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PRESERVE)) != 0;
        if (preserve && !c->q->preserve_ready_tick) c->q->preserve_ready_tick = tick + 24u;
        int boost_period = preserve && tick >= c->q->preserve_ready_tick ? 150 : 100;
        if (++c->clocks.boost >= boost_period) {
            c->clocks.boost = 0;
            for (int k = 0; k < OSRS_SKILL_COUNT; k++)
                if (k != OSRS_SKILL_PRAYER && p->current[k] > p->base[k]) p->current[k]--;
        }
        if (c->prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_RESTORE)) {
            if (++c->q->rapid_restore_clock >= 50) {
                c->q->rapid_restore_clock = 0;
                c->clocks.restore = 0;
                for (int k = 0; k < OSRS_SKILL_COUNT; k++)
                    if (k != OSRS_SKILL_PRAYER && k != OSRS_SKILL_HITPOINTS && p->current[k] < p->base[k]) p->current[k]++;
            }
        } else {
            c->q->rapid_restore_clock = 0;
            if (++c->clocks.restore >= 100) {
                c->clocks.restore = 0;
                for (int k = 0; k < OSRS_SKILL_COUNT; k++)
                    if (k != OSRS_SKILL_PRAYER && k != OSRS_SKILL_HITPOINTS && p->current[k] < p->base[k]) p->current[k]++;
            }
        }
        int heal_period = ((c->prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_RAPID_HEAL)) || hp_cape) ? 50 : 100;
        if (++c->clocks.heal >= heal_period) {
            c->clocks.heal = 0;
            if (p->current[OSRS_SKILL_HITPOINTS] > 0 && p->current[OSRS_SKILL_HITPOINTS] < p->base[OSRS_SKILL_HITPOINTS]) {
                int nhp = p->current[OSRS_SKILL_HITPOINTS] + (regen_bracelet ? 2 : 1);
                p->current[OSRS_SKILL_HITPOINTS] = (int16_t)(nhp < p->base[OSRS_SKILL_HITPOINTS] ? nhp : p->base[OSRS_SKILL_HITPOINTS]);
            }
        }
        if (c->divine_until) world_divine_tick(p, c, tick, before);
    }
    if (__builtin_expect(c->stance_pending != 0, 0) && w_can_access(a)) {
        world_set_stance(a, c->stance_pending - 1);
        c->stance_pending = 0;
    }
}

static inline void world_agent_land_pvp_from(World* w, uint32_t agent, uint32_t k) {
    WorldAgent* a = &w->agents[agent];
    WorldCombatAgent* c = &a->c;
    WorldCombatAgent* o = &w->agents[k].c;
    int left = 0;
    for (int h = 0; h < o->out_n;) {
        WorldHitOut hit = o->q->out[h];
        if (hit.kind != WORLD_HIT_PLAYER || hit.target != agent) {
            h++;
            continue;
        }
        if (hit.tick > w->tick) {
            left = 1;
            h++;
            continue;
        }
        o->q->out[h] = o->q->out[--o->out_n];
        int hit_is_max = world_hit_max_pop(&w->combat.hit_max_mask[k], h, o->out_n);
        w->combat.pvp_hits--;
        c->pvp_in_count--;
        if (hit.drop != OSRS_OBJ_NONE) world_ammo_drop(w, hit.drop, k, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
        int16_t raw_dmg = hit.damage;
        if (__builtin_expect(hit.damage > 0 && !hit.recoil && world_gear_has_incoming_mod(w, a), 0)) {
            WorldWorn aworn = world_worn(a);
            uint32_t dst = world_combat_seed(w, agent, WORLD_RNG_COMBAT + 3);
            int hstyle = (hit.flags & WORLD_HIT_F_NONMELEE) ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MELEE;
            hit.damage = (int16_t)world_gear_incoming_damage(w, a, aworn.b, world_stance_slot(a), hstyle, hit.damage, 0, &dst);
        }
        int before = a->p.current[OSRS_SKILL_HITPOINTS];
        world_damage_player(&a->p, hit.damage);
        int taken = before - a->p.current[OSRS_SKILL_HITPOINTS];
        if (taken < 0) taken = 0;
        if ((hit.flags & WORLD_HIT_F_SMITE) && taken > 0) world_smite(a, taken);
        world_combat_event_hit(w, k, agent, hit.damage, WORLD_SWING_WEAPON, hit_is_max && hit.damage == raw_dmg);
        if (hit.freeze | hit.ancient | hit.teleblock | hit.poison | (hit.flags & ~(WORLD_HIT_F_NONMELEE | WORLD_HIT_F_SMITE)))
            world_spell_land_player(w, k, agent, &hit);
        world_phoenix(w, agent);
        world_redemption(a);
        world_worn_low_hp(w, agent);
        world_pvp_damage_add(w, agent, k, (uint32_t)taken);
        int recoil = hit.recoil ? 0 : world_recoil(a, taken);
        if (__builtin_expect(!hit.recoil && taken > 0 && world_gear_fam(a, OSRS_WEARPOS_FEET) == WGF_ECHO_BOOTS, 0))
            recoil += world_gear_echo_recoil(a, taken, world_cheb(a->p.x, a->p.y, w->agents[k].p.x, w->agents[k].p.y));
        if (recoil) world_out_hit(w, agent, WORLD_HIT_PLAYER, k, w->tick + 1, recoil)->recoil = 1;
        c->last_pvp_hit = w->tick;
        c->pvp_hitter = k;
    }
    if (!left) world_aset_del(&c->q->pvp_from, k);
}

/** Incoming hits due this tick: NPC hits, then player hits in attacker order, each recoiling onto its source (world_recoil) with the
    source's next turn. Keep the first lethal source even when both queues land on the same tick. */
static inline WorldDeathCause world_agent_hits(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    WorldCombatAgent* c = &a->c;
    int hp_before = a->p.current[OSRS_SKILL_HITPOINTS];
    for (int h = 0; h < c->in_n;) {
        if (c->q->in[h].tick > w->tick) {
            h++;
            continue;
        }
        WorldHitIn hit = c->q->in[h];
        c->q->in[h] = c->q->in[--c->in_n];
        int hit_is_max = world_hit_max_pop(&w->combat.hit_max_mask[agent], 32 + h, 32 + c->in_n);
        int16_t raw_dmg = hit.damage;
        if (__builtin_expect(hit.damage > 0 && world_gear_has_incoming_mod(w, a), 0)) {
            WorldWorn aworn = world_worn(a);
            uint32_t dst = world_combat_seed(w, agent, WORLD_RNG_COMBAT + 2);
            hit.damage = (int16_t)world_gear_incoming_damage_ex(w, a, aworn.b, world_stance_slot(a), hit.style, hit.melee_type, hit.damage, 1, &dst);
        }
        int before = a->p.current[OSRS_SKILL_HITPOINTS];
        if (hit.damage >= before && (w->npcs[hit.source].flags & WORLD_NPC_QUEST_KILLS) && world_quest_agent_death(w, agent, hit.source)) continue;
        world_damage_player(&a->p, hit.damage);
        switch (world_boss_owned_kind(w, hit.source)) {
            case WBOSS_TOA:           world_toa_on_npc_hit_agent(w, agent, hit.source, hit.damage); break;
            case WBOSS_TZHAAR:        world_tzhaar_on_npc_hit_agent(w, agent, hit.source, hit.damage); break;
            case WBOSS_NEX_MOONS:     world_nex_moons_on_npc_hit_agent(w, agent, hit.source, hit.damage); break;
            case WBOSS_TOB:           world_tob_on_npc_hit_agent(w, agent, hit.source, hit.damage); break;
            case WBOSS_GAUNTLET_COLO: world_gc_on_npc_hit_agent(w, agent, hit.source, hit.damage); break;
            case WBOSS_DT2_NM:        world_dt2_nm_on_npc_hit_agent(w, agent, hit.source, hit.damage); break;
            case WBOSS_NONE:
                if (__builtin_expect(w->nex_moons != NULL, 0) && world_nex_moons_owns_npc(w, hit.source))
                    world_nex_moons_on_npc_hit_agent(w, agent, hit.source, hit.damage);
                break;
            default: break;
        }
        world_combat_event_hit(w, WORLD_ENTITY_NPC | hit.source, agent, hit.damage, WORLD_SWING_NPC, hit_is_max && hit.damage == raw_dmg);
        if (hit.freeze && world_freeze(w->tick, hit.freeze, &a->frozen_until, &c->q->freeze_immune_until)) c->q->freezer = 0;
        int taken = before - a->p.current[OSRS_SKILL_HITPOINTS];
        int zulrah_diving = __builtin_expect(world_boss_owned_kind(w, hit.source) == WBOSS_ZULRAH, 0) &&
                            world_zulrah_is_diving(w, hit.source);
        if (!zulrah_diving) {
            int recoil = world_recoil(a, taken);
            if (__builtin_expect(taken > 0 && world_gear_fam(a, OSRS_WEARPOS_FEET) == WGF_ECHO_BOOTS, 0)) {
                const WorldNpc* sn = &w->npcs[hit.source];
                recoil += world_gear_echo_recoil(a, taken, encounter_dist_to_npc(a->p.x, a->p.y, sn->x, sn->y, sn->size));
            }
            if (recoil && world_npc_def_id(w, hit.source) != WORLD_NPC_SLUG_PRINCE)
                world_out_hit(w, agent, WORLD_HIT_NPC, hit.source, w->tick + 1, recoil)->recoil = 1;
        }
        world_phoenix(w, agent);
        world_redemption(a);
        world_worn_low_hp(w, agent);
    }
    int hp_after_npc = a->p.current[OSRS_SKILL_HITPOINTS];
    WorldDeathCause cause = hp_before && !hp_after_npc ? WORLD_DEATH_NPC : WORLD_DEATH_OTHER;
    if (!c->pvp_in_count) return cause;
    if (!c->pvp_from_overflow) {
        uint32_t ids[WORLD_ATTACKER_SLOTS];
        uint8_t n = c->q->pvp_from.n;
        for (uint8_t i = 0; i < n; i++) ids[i] = c->q->pvp_from.id[i];
        for (uint8_t i = 1; i < n; i++) {
            uint32_t v = ids[i];
            uint8_t j = i;
            while (j && ids[j - 1] > v) ids[j] = ids[j - 1], j--;
            ids[j] = v;
        }
        for (uint8_t i = 0; i < n && c->pvp_in_count; i++) world_agent_land_pvp_from(w, agent, ids[i]);
    } else {
        for (uint32_t k = 0; c->pvp_in_count && k < w->agent_count; k++) world_agent_land_pvp_from(w, agent, k);
    }
    if (!c->pvp_in_count) {
        world_aset_clear(&c->q->pvp_from);
        c->pvp_from_overflow = 0;
    }
    return hp_after_npc && !a->p.current[OSRS_SKILL_HITPOINTS] ? WORLD_DEATH_PVP : cause;
}

/** rsmod PlayerRetaliateScript: when auto-retaliate is on, the agent sent input within the last 20 minutes (wiki Auto Retaliate)
    and it is not busy (rsmod isBusy2: an interaction or a route still to walk), it attacks back the tick after it was attacked. Its attack clock is set to ceil(weapon speed / 2) from the
    attacked tick (wiki Auto Retaliate) but never shortened (osrs-engine-quirks section 6: 232 measured attacks while being hit
    never undercut the weapon speed). */
static inline void world_agent_retaliate(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    WorldCombatAgent* c = &a->c;
    uint32_t attacked = c->retal_tick - 1;
    c->retal_tick = 0;
    int walking = a->route_i < a->route_n && (a->p.x != a->route_xy[a->route_n - 1][0] || a->p.y != a->route_xy[a->route_n - 1][1]);
    if (!c->auto_retaliate || w->tick - c->input_tick >= WORLD_RETALIATE_IDLE_TICKS || a->ix.kind != WORLD_TARGET_NONE || walking ||
        !w_can_access(a))
        return;
    WorldTarget t = {.handle = c->retal_source, .ap_range = WORLD_DEFAULT_AP_RANGE};
    if (c->retal_kind == WORLD_HIT_NPC) {
        uint8_t aop = world_npc_attack_op(w, c->retal_source);
        if (!world_npc_targetable(&w->npcs[c->retal_source]) || !aop) return;
        t.kind = WORLD_TARGET_NPC, t.type = world_npc_type(w, c->retal_source), t.op = aop;
    } else {
        if (w->agents[c->retal_source].c.life != WORLD_LIFE_ALIVE) return;
        t.kind = WORLD_TARGET_PLAYER, t.op = WORLD_PLAYER_ATTACK_OP;
    }
    WorldWorn worn = world_worn(a);
    uint32_t flinch = attacked + (world_attack_speed(&worn, world_style(a)) + 1u) / 2u;
    if (a->action_delay < flinch) a->action_delay = flinch;
    a->ix = t;
    a->route_n = a->route_i = 0;
}

/** A hit on its way to the agent (queued by an NPC or player attack, not yet landed): the server's strong hit queue. */
static inline int world_agent_struck(const World* w, uint32_t agent) {
    return w->agents[agent].c.in_n || w->agents[agent].c.pvp_in_count;
}

/** A due toxin pulse hits the agent when it is free (wiki Poison: no damage while an interface is open, the pulse lands once it closes). */
static inline void world_agent_toxin(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    WorldCombatAgent* c = &a->c;
    if (!w_can_access(a)) return;
    if (c->toxin && w->tick >= c->q->toxin_tick) {
        int damage = world_toxin_pulse(&c->toxin, &c->toxin_level, &c->q->toxin_tick, w->tick);
        world_damage_player(&a->p, damage);
        world_combat_event(w, WORLD_EVENT_HIT, agent, agent, damage, WORLD_SWING_NPC, 0, 0);
        world_phoenix(w, agent);
        world_worn_low_hp(w, agent);
    }
    if (c->disease_level && w->tick >= c->q->disease_tick) {
        int drain = osrs_poison_damage(c->disease_level);
        c->disease_level--;
        c->q->disease_tick = w->tick + OSRS_POISON_PERIOD;
        int pick = (int)world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_DISEASE), OSRS_SKILL_COUNT - 2);
        int s = pick + (pick >= OSRS_SKILL_HITPOINTS) + (pick >= OSRS_SKILL_PRAYER - 1);
        if (a->p.current[s] >= 2) {
            a->p.current[s] = (int16_t)(a->p.current[s] - drain > 1 ? a->p.current[s] - drain : 1);
        } else {
            world_damage_player(&a->p, drain);
            world_combat_event(w, WORLD_EVENT_HIT, agent, agent, drain, WORLD_SWING_NPC, 0, 0);
            world_phoenix(w, agent);
            world_worn_low_hp(w, agent);
        }
    }
}

/* ---- desert heat (wiki Desert heat; lostcity desert_heat.rs2) ---- */

/** lostcity calculate_desertheat_timer with the wiki's per slot ticks: 150 plus every worn obj's heat ticks. */
static inline uint32_t world_heat_interval(const WorldAgent* a) {
    int t = WORLD_ENV_HEAT_BASE;
    for (int s = 0; s < OSRS_WORN_SLOTS; s++)
        if (a->worn.obj[s] != OSRS_OBJ_NONE) t += world_heat_obj(a->worn.obj[s]);
    return (uint32_t)t;
}

static inline int world_heat_box(const uint16_t* b, int x, int y) { return x >= b[0] && y >= b[1] && x <= b[2] && y <= b[3]; }

/** A plane-0 tile the desert heat reaches: inside a hot box and no cool box. */
static inline int world_desert_hot(int x, int y, int plane) {
    if (plane || x < WORLD_ENV_HOT_X0 || x > WORLD_ENV_HOT_X1 || y < WORLD_ENV_HOT_Y0 || y > WORLD_ENV_HOT_Y1) return 0;
    for (int i = 0; i < WORLD_ENV_COOL_COUNT; i++)
        if (world_heat_box(WORLD_ENV_COOL[i], x, y)) return 0;
    for (int i = 0; i < WORLD_ENV_HOT_COUNT; i++)
        if (world_heat_box(WORLD_ENV_HOT[i], x, y)) return 1;
    return 0;
}

/** Per tick: entering the heat starts the timer from the worn gear, leaving clears it. When it is due and the agent is free (no modal or
    delay, wiki: not while a dialogue box is open), one of each water container evaporates, then the emptiest filled waterskin loses a dose,
    else the agent takes 1..10 thirst damage; the timer restarts from the gear worn then. */
static inline void world_desert_heat(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (!world_desert_hot(a->p.x, a->p.y, a->plane)) {
        if (__builtin_expect(a->heat_at != 0, 0)) a->heat_at = 0;
        return;
    }
    if (!a->heat_at) {
        a->heat_at = w->tick + world_heat_interval(a);
        return;
    }
    if (w->tick < a->heat_at || !w_can_access(a)) return;
    a->heat_at = w->tick + world_heat_interval(a);
    for (int e = 0; e < WORLD_ENV_EVAPORATE_COUNT; e++)
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (a->inv.obj[s] == WORLD_ENV_EVAPORATE[e][0]) {
                a->inv.obj[s] = WORLD_ENV_EVAPORATE[e][1];
                a->inv.rev = osrs_rev_next(a->inv.rev);
                break;
            }
    for (int d = 1; d <= 4; d++)
        for (int s = 0; s < OSRS_INVENTORY_SIZE; s++)
            if (a->inv.obj[s] == WORLD_ENV_WATERSKIN[d]) {
                a->inv.obj[s] = WORLD_ENV_WATERSKIN[d - 1];
                a->inv.rev = osrs_rev_next(a->inv.rev);
                return;
            }
    int damage = 1 + (int)w_random(w, agent, WORLD_RNG_HEAT, 10);
    world_damage_player(&a->p, damage);
    world_combat_event(w, WORLD_EVENT_HIT, agent, agent, damage, WORLD_SWING_NPC, 0, 0);
}

/* ---- chill and smoke (wiki Chill, wiki Smoke (game mechanic)) ---- */

typedef enum { WORLD_FX_NONE, WORLD_FX_CHILL, WORLD_FX_SMOKE, WORLD_FX_BARROWS, WORLD_FX_TARN } WorldFx;

/* Boxes (kind, x0, y0, x1, y1, every plane): the Ice Path's 16x16 grids of the wiki Chill map (the tiles beside the ice gate fall
   outside them), the Smoke Dungeon (Void smoke_dungeon area 3200..3327, 9344..9407, west to the dust devil task area of the wiki
   Dust devil pins), the Barrows crypts and tunnels (map square 14231, every plane), and Tarn's boss/terror dog chambers
   (3136..3199, 4608..4671, drains 1 prayer every 6 ticks, 2009scape LairOfTarnPrayerDrainZone and wiki Tarn). Pulses: chill every
   10 ticks, smoke 10 damage every 20 ticks (wiki Smoke (game mechanic) and 2009scape SmokeDungeon; wiki Smoke Dungeon says 20),
   protected by a facemask, a gas mask or any slayer helmet (objs slayer_facemask, gasmask); the Barrows 8 + brothers killed prayer
   every 30 ticks (wiki Barrows/Strategies), none with Ghommal's hilt 2 or better or a Ghommal avernic defender in the shield slot. */
static const uint16_t WORLD_FX_BOXES[6][5] = {{WORLD_FX_CHILL, 2848, 3712, 2943, 3743},
                                              {WORLD_FX_CHILL, 2816, 3744, 2943, 3775},
                                              {WORLD_FX_CHILL, 2816, 3776, 2879, 3839},
                                              {WORLD_FX_SMOKE, 3168, 9344, 3327, 9407},
                                              {WORLD_FX_BARROWS, 3520, 9664, 3583, 9727},
                                              {WORLD_FX_TARN, 3136, 4608, 3199, 4671}};
enum { WORLD_CHILL_TICKS = 10, WORLD_SMOKE_TICKS = 20, WORLD_SMOKE_HIT = 10, WORLD_OBJ_FACEMASK = 4164, WORLD_OBJ_GASMASK = 1506,
       WORLD_BARROWS_TICKS = 30, WORLD_TARN_TICKS = 6 };
static const uint16_t WORLD_BARROWS_HILTS[9] = {25928, 25930, 25932, 25934, 25936, 27550, 27551, 27552, 27553};

static inline uint32_t world_fx_ticks(WorldFx fx) {
    return fx == WORLD_FX_CHILL ? WORLD_CHILL_TICKS : fx == WORLD_FX_SMOKE ? WORLD_SMOKE_TICKS : fx == WORLD_FX_TARN ? WORLD_TARN_TICKS : WORLD_BARROWS_TICKS;
}

static inline WorldFx world_fx_at(int x, int y) {
    if (y < 3712) return WORLD_FX_NONE;
    for (int k = 0; k < 6; k++)
        if (x >= WORLD_FX_BOXES[k][1] && y >= WORLD_FX_BOXES[k][2] && x <= WORLD_FX_BOXES[k][3] && y <= WORLD_FX_BOXES[k][4]) return (WorldFx)WORLD_FX_BOXES[k][0];
    return WORLD_FX_NONE;
}

/** Per tick: entering an effect area starts its clock, leaving clears it. A due pulse waits while the agent is not free (wiki Chill:
    an open interface holds it). Chill lowers every stat above 1 by one level, its first pulse of a stay also empties run and special
    energy; smoke hits an unprotected agent for WORLD_SMOKE_HIT, never below 1 hitpoint. */
static inline void world_area_fx(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    WorldFx fx = world_fx_at(a->p.x, a->p.y);
    if (fx != a->fx) {
        a->fx = (uint8_t)fx, a->cold->fx_first = 1;
        a->cold->fx_at = w->tick + world_fx_ticks(fx);
        return;
    }
    if (fx == WORLD_FX_NONE || w->tick < a->cold->fx_at || !w_can_access(a)) return;
    WorldPlayer* p = &a->p;
    if (fx == WORLD_FX_TARN) {
        a->cold->fx_at = w->tick + WORLD_TARN_TICKS;
        if (p->current[OSRS_SKILL_PRAYER] > 0) p->current[OSRS_SKILL_PRAYER]--;
        return;
    }
    if (fx == WORLD_FX_BARROWS) {
        a->cold->fx_at = w->tick + WORLD_BARROWS_TICKS;
        if (world_slayer_in(WORLD_BARROWS_HILTS, 9, a->worn.obj[OSRS_WEARPOS_LEFT_HAND])) return;
        int drain = 8 + (int)wbr_killed_count(w, agent);
        p->current[OSRS_SKILL_PRAYER] = (int16_t)(p->current[OSRS_SKILL_PRAYER] > drain ? p->current[OSRS_SKILL_PRAYER] - drain : 0);
        return;
    }
    if (fx == WORLD_FX_CHILL) {
        a->cold->fx_at = w->tick + WORLD_CHILL_TICKS;
        for (int s = 0; s < OSRS_SKILL_COUNT; s++) p->current[s] -= p->current[s] > 1;
        if (a->cold->fx_first) p->run_energy = p->special_energy = 0, a->move_speed = WORLD_MOVE_WALK;
        a->cold->fx_first = 0;
        return;
    }
    a->cold->fx_at = w->tick + WORLD_SMOKE_TICKS;
    uint16_t head = a->worn.obj[OSRS_WEARPOS_HAT];
    if (head == WORLD_OBJ_FACEMASK || head == WORLD_OBJ_GASMASK || world_slayer_in(WORLD_SLAYER_HELM_OBJS, WORLD_SLAYER_HELM_OBJS_COUNT, head)) return;
    int hp = p->current[OSRS_SKILL_HITPOINTS], damage = hp - 1 < WORLD_SMOKE_HIT ? hp - 1 : WORLD_SMOKE_HIT;
    world_damage_player(p, damage);
    world_combat_event(w, WORLD_EVENT_HIT, agent, agent, damage, WORLD_SWING_NPC, 0, 0);
}

/* ---- Ancient Pyramid trapdoors (wiki Ancient Pyramid: levels 1-3, Agility and Thieving checked, Mod Ash; 2009scape PyramidArea) ---- */

/* Levels 1-3 are the 64-tile columns from x 2752 at planes 1, 2, 3 (level 3 to 1), y 4928..4991. Each tile stepped while free (an open
   interface holds them, wiki) springs a trapdoor 1 in 128 when a roll in [0, 99.5) beats the mean of current Agility and Thieving; the
   agent lands outside the south side, busy 8 ticks. */
enum { WORLD_PYRAMID_X0 = 2752, WORLD_PYRAMID_Y0 = 4928, WORLD_PYRAMID_TRAP_CHANCE = 128, WORLD_PYRAMID_TRAP_ROLL = 199, WORLD_PYRAMID_OUT_X = 3233,
       WORLD_PYRAMID_OUT_Y = 2887, WORLD_PYRAMID_TRAP_BUSY = 7 };

/** Tarn's Lair floor spike traps (7-8 damage when armed), plane-2 trapdoors (drop to plane 0 spikes for 8 damage), plane-1 receding push
    walls (knock to plane 0 for 5 damage on push ticks), and Tarn's boss room animated steel armour piles (animate when approached during
    the fight; wiki Tarn's Lair, Animated steel armour (Tarn's Lair)). */
static inline void world_tarn_moved(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (a->p.x < 3136 || a->p.x > 3199 || a->p.y < 4544 || a->p.y > 4639 || !w_can_access(a)) return;
    if (a->p.y <= 4607) {
        if (a->plane <= 1) {
            uint16_t def = osrs_world_def_of_cache_id(w->s, a->plane ? 20584u : 20583u);
            uint32_t tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
            for (uint8_t rot = 0; rot < 4; rot++)
                if (world_loc_find(w, tile, def, (uint8_t)(22u << 2 | rot)).src != WORLD_NONE32) {
                    int dmg = 7 + (int)w_random(w, agent, WORLD_RNG_PYRAMID + 8, 2);
                    world_damage_player(&a->p, dmg);
                    world_combat_event(w, WORLD_EVENT_HIT, agent, agent, dmg, WORLD_SWING_NPC, 0, 0);
                    return;
                }
        }
        if (a->plane == 1 && a->p.y == 4600 && (w->tick & 7) == 0 &&
            (a->p.x == 3162 || a->p.x == 3164 || a->p.x == 3171 || a->p.x == 3173)) {
            a->ix.kind = WORLD_TARGET_NONE;
            w_teleport(w, agent, osrs_world_pack_tile((uint32_t)a->p.x, 4598, 0));
            world_damage_player(&a->p, 5);
            world_combat_event(w, WORLD_EVENT_HIT, agent, agent, 5, WORLD_SWING_NPC, 0, 0);
            return;
        }
        if (a->plane == 2) {
            static const uint16_t TD[8][2] = {{3139, 4556}, {3139, 4558}, {3141, 4558}, {3143, 4556},
                                              {3143, 4558}, {3157, 4569}, {3183, 4577}, {3185, 4577}};
            for (int k = 0; k < 8; k++)
                if (a->p.x == TD[k][0] && a->p.y == TD[k][1]) {
                    a->ix.kind = WORLD_TARGET_NONE;
                    w_teleport(w, agent, osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, 0));
                    world_damage_player(&a->p, 8);
                    world_combat_event(w, WORLD_EVENT_HIT, agent, agent, 8, WORLD_SWING_NPC, 0, 0);
                    return;
                }
        }
        return;
    }
    if (a->plane != 0 || a->p.x < 3179 || a->p.x > 3193 || a->p.y < 4612 || a->p.y > 4626) return;
    if (world_quest_owned(w, agent, WORLD_NPC_MUTANT_TARN) == WORLD_NONE32 &&
        world_quest_owned(w, agent, WORLD_NPC_TARN_GHOST) == WORLD_NONE32) return;
    static const uint16_t PILE[3][2] = {{3185, 4618}, {3185, 4621}, {3189, 4619}};
    for (int k = 0; k < 3; k++) {
        uint32_t ptile = osrs_world_pack_tile(PILE[k][0], PILE[k][1], 0);
        if (world_cheb(a->p.x, a->p.y, PILE[k][0], PILE[k][1]) <= 1 &&
            world_quest_owned_at(w, agent, WORLD_NPC_TARN_ARMOUR, ptile) == WORLD_NONE32)
            world_npc_spawn_owned(w, agent, WORLD_NPC_TARN_ARMOUR, ptile);
    }
}

/* ---- world bosses: Sarachnis, Callisto & Artio, Venenatis & Spindel ---- */

static inline int world_boss_slot(uint16_t npc_id) {
    switch (npc_id) {
        case WORLD_NPC_SARACHNIS: return WORLD_BOSS_SARACHNIS;
        case WORLD_NPC_CALLISTO: return WORLD_BOSS_CALLISTO;
        case WORLD_NPC_ARTIO: return WORLD_BOSS_ARTIO;
        case WORLD_NPC_VENENATIS: return WORLD_BOSS_VENENATIS;
        case WORLD_NPC_SPINDEL: return WORLD_BOSS_SPINDEL;
        default: return -1;
    }
}

static int world_boss_in_box(const WorldAgent* a, int x0, int x1, int y0, int y1, uint8_t plane) {
    return a->placed && a->c.life == WORLD_LIFE_ALIVE && a->plane == plane && a->p.x >= x0 && a->p.x <= x1 && a->p.y >= y0 && a->p.y <= y1;
}

static void world_boss_drain_prayer(WorldAgent* a, int drain) {
    int16_t* pr = &a->p.current[OSRS_SKILL_PRAYER];
    *pr = (int16_t)(*pr > drain ? *pr - drain : 0);
    if (!*pr) world_prayers_zero_out(a);
}

static void world_boss_hazard_remove(World* w, uint32_t idx) {
    uint32_t last = --w->combat.boss_hazards_n;
    if (idx != last) w->combat.boss_hazards[idx] = w->combat.boss_hazards[last];
    w->combat.boss_hazards[last] = (WorldBossHazard){0};
}

static void world_boss_hazard_add(World* w, uint16_t source, uint16_t x, uint16_t y, uint8_t plane, uint8_t kind, uint8_t rx, uint8_t ry,
                                  uint32_t ticks) {
    if (w->combat.boss_hazards_n == WORLD_BOSS_HAZARDS) {
        uint32_t evict = 0;
        for (uint32_t k = 0; k < w->combat.boss_hazards_n; k++)
            if (w->combat.boss_hazards[k].source == source) {
                evict = k;
                break;
            }
        world_boss_hazard_remove(w, evict);
    }
    w->combat.boss_hazards[w->combat.boss_hazards_n++] = (WorldBossHazard){
        .expire_tick = w->tick + ticks, .x = x, .y = y, .source = source, .plane = plane, .kind = kind, .rx = rx, .ry = ry};
}

static int world_boss_trap_at(const World* w, int x, int y, uint8_t plane) {
    for (uint32_t k = 0; k < w->combat.boss_hazards_n; k++) {
        const WorldBossHazard* hz = &w->combat.boss_hazards[k];
        if (hz->kind == WORLD_HAZARD_BEAR_TRAP && hz->plane == plane && hz->x == (uint16_t)x && hz->y == (uint16_t)y) return 1;
    }
    return 0;
}

__attribute__((cold, noinline)) static void world_boss_hazards_expire(World* w) {
    for (uint32_t k = 0; k < w->combat.boss_hazards_n;)
        if (w->tick >= w->combat.boss_hazards[k].expire_tick) world_boss_hazard_remove(w, k);
        else k++;
}

__attribute__((cold, noinline)) static void world_boss_reset(World* w, uint32_t i, uint16_t npc_id) {
    int slot = world_boss_slot(npc_id);
    if (slot >= 0) w->combat.boss[slot] = (WorldBossState){0};
    for (uint32_t k = 0; k < w->combat.boss_hazards_n;)
        if (w->combat.boss_hazards[k].source == i) world_boss_hazard_remove(w, k);
        else k++;
}

static uint32_t world_boss_pick_target(const World* w, uint32_t i, int x0, int x1, int y0, int y1, uint8_t plane, uint32_t* st) {
    uint32_t cur = w->combat.npc[i].target;
    if (cur != WORLD_NO_AGENT && world_boss_in_box(&w->agents[cur], x0, x1, y0, y1, plane) && world_npc_can_attack(w, i, cur)) return cur;
    uint32_t pick = WORLD_NO_AGENT, seen = 0;
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (!world_boss_in_box(&w->agents[k], x0, x1, y0, y1, plane) || !world_npc_can_attack(w, i, k)) continue;
        seen++;
        if (!encounter_rand_int(st, (int)seen)) pick = k;
    }
    return pick;
}

static uint32_t world_boss_proj_land(const World* w, uint32_t i, const WorldNpc* n, const WorldAgent* a, int style) {
    int distance = encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1);
    const OsrsNpcAttackGfx* g = style == ATTACK_STYLE_MELEE ? NULL : osrs_npc_attack_gfx(world_npc_type(w, i));
    return w->tick + (uint32_t)(g ? world_projanim_ticks(&g->proj, distance)
                                  : encounter_projectile_base_hit_delay(distance, 0, encounter_projectile_delay_kind_for_style((AttackStyle)style)));
}

static int world_boss_roll_hit(World* w, uint32_t i, uint32_t agent, int style, int melee_type, int att_roll, int min_hit, int max_hit,
                               int pray_pct, uint32_t land, uint32_t* st, int* out_hit) {
    WorldAgent* a = &w->agents[agent];
    world_charge_combat(w, agent);
    WorldWorn worn = world_worn(a);
    int hit = 0;
    int damage = encounter_npc_roll_attack_ex(att_roll, world_player_def_roll(a, &worn, style, melee_type), max_hit, 0, st, &hit);
    if (hit && min_hit > 0) damage = min_hit + (int)encounter_rand_int(st, max_hit - min_hit + 1);
    OverheadPrayer over = osrs_prayer_overhead(a->c.prayers_on);
    int prayed = (style == ATTACK_STYLE_MELEE && over == PRAYER_PROTECT_MELEE) ||
                 (style == ATTACK_STYLE_RANGED && over == PRAYER_PROTECT_RANGED) ||
                 (style == ATTACK_STYLE_MAGIC && over == PRAYER_PROTECT_MAGIC);
    if (prayed) damage = damage * pray_pct / 100;
    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
    if (damage > hp) damage = hp;
    uint8_t atk_cue = world_style_cue(style);
    world_npc_hit_in_ex_cue(a, i, land, damage, style, melee_type, 0, (style != ATTACK_STYLE_MELEE && land > w->tick) ? atk_cue : WORLD_CUE_NONE);
    world_in_hit_mark_max(w, agent, damage > 0 && damage == max_hit);
    world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, agent, style == ATTACK_STYLE_MAGIC && !hit ? WORLD_SWING_SPLASH : WORLD_SWING_NPC, 0, 0, land, atk_cue);
    a->c.pvn_last = w->tick;
    a->c.aggr_npc = i;
    a->c.retal_tick = land > w->tick ? land : w->tick + 1;
    a->c.retal_kind = WORLD_HIT_NPC;
    a->c.retal_source = i;
    if (out_hit) *out_hit = hit;
    return prayed;
}

static void world_boss_sarachnis_fight(World* w, uint32_t i) {
    static const uint16_t CORNERS[4][2] = {{1834, 9904}, {1845, 9904}, {1834, 9895}, {1845, 9895}};
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    WorldBossState* b = &w->combat.boss[WORLD_BOSS_SARACHNIS];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_BOSS);
    uint32_t target = world_boss_pick_target(w, i, 1830, 1853, 9891, 9911, 0, &st);
    if (target == WORLD_NO_AGENT) {
        world_boss_reset(w, i, WORLD_NPC_SARACHNIS);
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    c->target = target;
    uint16_t hp = world_npc_hp(w, i);
    if (!(b->phase & 1) && hp * 3u <= d->hp * 2u) {
        b->phase |= 1;
        b->minions++;
        if (!b->minion_tick) b->minion_tick = w->tick + 4;
    }
    if (!(b->phase & 2) && hp * 3u <= d->hp) {
        b->phase |= 2;
        b->minions++;
        if (!b->minion_tick) b->minion_tick = w->tick + 4;
    }
    if (b->minions && w->tick >= b->minion_tick) {
        b->minion_tick = w->tick + 4;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (!world_boss_in_box(&w->agents[k], 1830, 1853, 9891, 9911, 0)) continue;
            for (uint8_t m = 0; m < b->minions; m++) {
                world_boss_roll_hit(w, i, k, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, osrs_npc_attack_roll(95, 0), 0, 13, 0, w->tick + 1, &st, NULL);
                world_boss_roll_hit(w, i, k, ATTACK_STYLE_MAGIC, MELEE_STYLE_CRUSH, osrs_npc_attack_roll(80, 0), 0, 11, 0, w->tick + 2, &st, NULL);
            }
        }
    }
    if (w->tick < c->action_clock) return;
    if (b->attacks >= 4) {
        b->attacks = 0;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (!world_boss_in_box(&w->agents[k], 1830, 1853, 9891, 9911, 0)) continue;
            WorldAgent* ag = &w->agents[k];
            if (ag->worn.obj[OSRS_WEARPOS_FEET] == WORLD_OBJ_ARANEA_BOOTS) continue;
            ag->frozen_until = w->tick + 6;
            ag->c.q->freezer = 0;
            ag->route_n = ag->route_i = 0;
        }
        uint32_t next = (b->corner + 1u + (uint32_t)encounter_rand_int(&st, 3)) & 3u;
        b->corner = (uint8_t)next;
        world_npc_move_to(w, n, CORNERS[next][0], CORNERS[next][1], 0);
        c->action_clock = w->tick + d->attack_speed;
        return;
    }
    b->attacks++;
    const WorldAgent* a = &w->agents[target];
    if (world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1)) {
        int hit = 0;
        int prayed = world_boss_roll_hit(w, i, target, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH,
                                         osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee), 0, 31, 0, w->tick + 1, &st, &hit);
        if (hit && !prayed) {
            uint16_t cur = world_npc_hp(w, i);
            c->hp = (uint16_t)(cur + 5 > d->hp ? d->hp : cur + 5);
            world_npc_damaged_sync(w, i);
        }
    } else {
        int att_roll = osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (!world_boss_in_box(&w->agents[k], 1830, 1853, 9891, 9911, 0)) continue;
            int hit = 0;
            uint32_t land = world_boss_proj_land(w, i, n, &w->agents[k], ATTACK_STYLE_RANGED);
            int prayed = world_boss_roll_hit(w, i, k, ATTACK_STYLE_RANGED, MELEE_STYLE_CRUSH, att_roll, 0, 31, 0, land, &st, &hit);
            if (hit && !prayed) {
                uint16_t cur = world_npc_hp(w, i);
                c->hp = (uint16_t)(cur + 10 > d->hp ? d->hp : cur + 10);
                world_npc_damaged_sync(w, i);
            }
        }
    }
    c->action_clock = w->tick + d->attack_speed;
}

static void world_boss_callisto_traps(World* w, uint32_t i, int cx, int cy, int x0, int x1, int y0, int y1, int count, uint32_t* st) {
    static const int8_t OFF[16][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
                                      {-2, 0}, {2, 0}, {0, -2}, {0, 2}, {-2, -1}, {2, 1}, {-1, 2}, {1, -2}};
    uint32_t start = (uint32_t)encounter_rand_int(st, 16);
    int placed = 0;
    for (uint32_t t = 0; t < 16 && placed < count; t++) {
        uint32_t idx = (start + t) & 15u;
        int tx = cx + OFF[idx][0], ty = cy + OFF[idx][1];
        if (tx < x0 || tx > x1 || ty < y0 || ty > y1) continue;
        if (osrs_world_flags(w->s, (uint32_t)tx, (uint32_t)ty, 0) & OSRS_WORLD_FLOOR_BLOCKED) continue;
        if (world_boss_trap_at(w, tx, ty, 0)) continue;
        int busy = 0;
        for (uint32_t k = 0; k < w->agent_count; k++)
            if (world_boss_in_box(&w->agents[k], x0, x1, y0, y1, 0) && w->agents[k].p.x == tx && w->agents[k].p.y == ty) {
                busy = 1;
                break;
            }
        if (busy) continue;
        world_boss_hazard_add(w, (uint16_t)i, (uint16_t)tx, (uint16_t)ty, 0, WORLD_HAZARD_BEAR_TRAP, 0, 0, 20);
        placed++;
    }
}

static void world_boss_callisto_fight(World* w, uint32_t i, int is_artio) {
    int x0 = is_artio ? 1751 : 3351, x1 = is_artio ? 1767 : 3367;
    int y0 = is_artio ? 11533 : 10317, y1 = is_artio ? 11552 : 10336;
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    WorldBossState* b = &w->combat.boss[is_artio ? WORLD_BOSS_ARTIO : WORLD_BOSS_CALLISTO];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_BOSS);
    uint32_t target = world_boss_pick_target(w, i, x0, x1, y0, y1, 0, &st);
    if (target == WORLD_NO_AGENT) {
        world_boss_reset(w, i, d->npc_id);
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    c->target = target;
    const WorldAgent* a = &w->agents[target];
    uint16_t hp = world_npc_hp(w, i);
    if (!(b->phase & 1) && hp * 3u <= d->hp * 2u) {
        b->phase |= 1;
        c->frozen_until = 0;
        n->flags &= (uint8_t)~WORLD_NPC_FROZEN;
        world_boss_callisto_traps(w, i, a->p.x, a->p.y, x0, x1, y0, y1, 4, &st);
    }
    if (!(b->phase & 2) && hp * 3u <= d->hp) {
        b->phase |= 2;
        c->frozen_until = 0;
        n->flags &= (uint8_t)~WORLD_NPC_FROZEN;
        world_boss_callisto_traps(w, i, a->p.x, a->p.y, x0, x1, y0, y1, 4, &st);
    }
    int in_melee = world_npc_reaches(w, n, a, ATTACK_STYLE_MELEE, 1) || encounter_rect_distance(n->x, n->y, n->size, a->p.x, a->p.y, 1) <= 1;
    if (w->tick < c->action_clock) {
        if (!in_melee) {
            uint16_t ox = n->x, oy = n->y;
            n->dest_x = (uint16_t)a->p.x, n->dest_y = (uint16_t)a->p.y;
            if (world_npc_step_toward(w, n)) {
                if (n->x < x0 || n->x + n->size - 1 > x1 || n->y < y0 || n->y + n->size - 1 > y1) world_npc_move_to(w, n, ox, oy, 0);
                else n->last_move = w->tick;
            }
        }
        return;
    }
    if ((b->phase & 2) && (b->attacks & 1)) world_boss_callisto_traps(w, i, a->p.x, a->p.y, x0, x1, y0, y1, 1, &st);
    if ((b->attacks & 3u) == 3u) {
        b->attacks++;
        int tx = a->p.x, ty = a->p.y;
        int cx = n->x + n->size / 2, cy = n->y + n->size / 2;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (k != target && (is_artio || !world_boss_in_box(&w->agents[k], x0, x1, y0, y1, 0) ||
                                world_cheb(w->agents[k].p.x, w->agents[k].p.y, tx, ty) > 1))
                continue;
            WorldAgent* ag = &w->agents[k];
            uint32_t land = w->tick + 1;
            int dmg = 0;
            if (osrs_prayer_overhead(ag->c.prayers_on) != PRAYER_PROTECT_MAGIC) {
                int dx = (ag->p.x > cx) - (ag->p.x < cx), dy = (ag->p.y > cy) - (ag->p.y < cy);
                if (!dx && !dy) dy = 1;
                int px = ag->p.x, py = ag->p.y, pushed = 0;
                for (int step = 0; step < 3; step++) {
                    int nx2 = px + dx, ny2 = py + dy;
                    if (!(world_step_mask(w, (uint32_t)px, (uint32_t)py, 0) & world_step_bit(dx, dy))) break;
                    if (osrs_world_flags(w->s, (uint32_t)nx2, (uint32_t)ny2, 0) & OSRS_WORLD_FLOOR_BLOCKED) break;
                    if (world_boss_trap_at(w, nx2, ny2, 0)) break;
                    px = nx2, py = ny2, pushed++;
                }
                if (pushed > 0) {
                    int ox = ag->p.x, oy = ag->p.y;
                    world_agent_place(w, k, (uint32_t)px, (uint32_t)py, 0);
                    w->combat.hunt_pos[k].tile = osrs_world_pack_tile((uint32_t)px, (uint32_t)py, 0);
                    w->combat.hunt_pos[k].area = world_agent_area(w, ag);
                    w->combat.hunt_pos[k].hx = px;
                    w->combat.hunt_pos[k].hy = py;
                    if ((ox >> 3) != (px >> 3) || (oy >> 3) != (py >> 3)) world_hunt_grid_rebuild(w);
                }
                ag->ix.kind = WORLD_TARGET_NONE;
                ag->route_n = ag->route_i = 0;
                ag->frozen_until = w->tick + 3;
                ag->c.q->freezer = 0;
                dmg = 5 + 15 * (3 - pushed);
                int hp_ag = ag->p.current[OSRS_SKILL_HITPOINTS];
                if (dmg > hp_ag) dmg = hp_ag;
            }
            world_npc_hit_in_cue(ag, i, land, dmg, ATTACK_STYLE_MAGIC, 0, land > w->tick ? WORLD_CUE_MAGIC : WORLD_CUE_NONE);
            world_combat_event_landing_cue(w, WORLD_ENTITY_NPC | i, k, WORLD_SWING_NPC, 0, 0, land, WORLD_CUE_MAGIC);
            ag->c.pvn_last = w->tick;
            ag->c.aggr_npc = i;
            if (osrs_prayer_overhead(ag->c.prayers_on) == PRAYER_PROTECT_MAGIC) {
                ag->c.retal_tick = w->tick + 1;
                ag->c.retal_kind = WORLD_HIT_NPC;
                ag->c.retal_source = i;
            } else {
                ag->c.retal_tick = 0;
            }
        }
        c->action_clock = w->tick + d->attack_speed;
        return;
    }
    b->attacks++;
    if (in_melee) {
        int att_roll = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
        int min_h = is_artio ? 15 : 35, max_h = is_artio ? 35 : 55;
        int tx = a->p.x, ty = a->p.y;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (k != target && (is_artio || !world_boss_in_box(&w->agents[k], x0, x1, y0, y1, 0) ||
                                world_cheb(w->agents[k].p.x, w->agents[k].p.y, tx, ty) > 1))
                continue;
            world_boss_roll_hit(w, i, k, ATTACK_STYLE_MELEE, MELEE_STYLE_CRUSH, att_roll, min_h, max_h, 50, w->tick + 1, &st, NULL);
        }
    } else {
        int att_roll = osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged);
        int max_h = is_artio ? 17 : 31;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (k != target && (is_artio || !world_boss_in_box(&w->agents[k], x0, x1, y0, y1, 0))) continue;
            uint32_t land = world_boss_proj_land(w, i, n, &w->agents[k], ATTACK_STYLE_RANGED);
            world_boss_roll_hit(w, i, k, ATTACK_STYLE_RANGED, MELEE_STYLE_CRUSH, att_roll, 0, max_h, 0, land, &st, NULL);
        }
    }
    c->action_clock = w->tick + d->attack_speed;
}

static void world_boss_venenatis_fight(World* w, uint32_t i, int is_spindel) {
    static const uint16_t V_CORNERS[4][2] = {{3417, 10208}, {3426, 10208}, {3417, 10197}, {3426, 10197}};
    static const uint16_t S_CORNERS[4][2] = {{1625, 11552}, {1634, 11552}, {1625, 11541}, {1634, 11541}};
    int x0 = is_spindel ? 1623 : 3415, x1 = is_spindel ? 1639 : 3431;
    int y0 = is_spindel ? 11528 : 10184, y1 = is_spindel ? 11557 : 10213;
    WorldNpcCombat* c = &w->combat.npc[i];
    WorldNpc* n = &w->npcs[i];
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
    const OsrsNpcCombat* nc = &OSRS_NPC_COMBAT[c->def];
    WorldBossState* b = &w->combat.boss[is_spindel ? WORLD_BOSS_SPINDEL : WORLD_BOSS_VENENATIS];
    uint32_t st = world_combat_seed(w, WORLD_ENTITY_NPC | i, WORLD_RNG_BOSS);
    uint32_t target = world_boss_pick_target(w, i, x0, x1, y0, y1, 2, &st);
    if (target == WORLD_NO_AGENT) {
        world_boss_reset(w, i, d->npc_id);
        world_npc_disengage(w, i, WORLD_NPC_WANDER);
        return;
    }
    c->target = target;
    if (b->minions && w->tick >= b->minion_tick) {
        b->minion_tick = w->tick + 4;
        for (uint32_t k = 0; k < w->agent_count; k++) {
            if (k != target && (is_spindel || !world_boss_in_box(&w->agents[k], x0, x1, y0, y1, 2))) continue;
            world_boss_drain_prayer(&w->agents[k], b->minions);
        }
        if (b->phase > 0 && --b->phase == 0) b->minions = 0;
    }
    if (w->tick < c->action_clock) return;
    uint32_t cycle = b->attacks % 16u;
    if (cycle == 0) {
        b->minions = 2;
        b->phase = 4;
        b->minion_tick = w->tick + 4;
    }
    if (b->attacks > 0 && (cycle & 3u) == 0) {
        uint32_t next = (b->corner + 1u + (uint32_t)encounter_rand_int(&st, 3)) & 3u;
        b->corner = (uint8_t)next;
        const uint16_t (*corners)[2] = is_spindel ? S_CORNERS : V_CORNERS;
        world_npc_move_to(w, n, corners[next][0], corners[next][1], 2);
    }
    const WorldAgent* a = &w->agents[target];
    if (cycle == 10) world_boss_hazard_add(w, (uint16_t)i, (uint16_t)a->p.x, (uint16_t)a->p.y, 2, WORLD_HAZARD_STICKY_WEB, 3, 2, 20);
    int range_style = cycle < 8 ? ATTACK_STYLE_RANGED : ATTACK_STYLE_MAGIC;
    int pray_pct = b->minions ? 20 : 0;
    int att_melee = osrs_npc_attack_roll(world_npc_att_level(c), nc->att_bonus_melee);
    int att_far = range_style == ATTACK_STYLE_RANGED ? osrs_npc_attack_roll(nc->ranged_level, nc->att_bonus_ranged)
                                                     : osrs_npc_attack_roll(nc->magic_level, nc->att_bonus_magic);
    int max_melee = is_spindel ? 14 : 21;
    int max_far = range_style == ATTACK_STYLE_RANGED ? (is_spindel ? 31 : 35) : (is_spindel ? 24 : 30);
    for (uint32_t k = 0; k < w->agent_count; k++) {
        if (k != target && (is_spindel || !world_boss_in_box(&w->agents[k], x0, x1, y0, y1, 2))) continue;
        const WorldAgent* ag = &w->agents[k];
        if (world_npc_reaches(w, n, ag, ATTACK_STYLE_MELEE, 1)) {
            int hit = 0;
            int prayed = world_boss_roll_hit(w, i, k, ATTACK_STYLE_MELEE, MELEE_STYLE_STAB, att_melee, 0, max_melee, pray_pct, w->tick + 1, &st, &hit);
            if (hit && !prayed) world_toxin_poison_agent(w, k, osrs_poison_severity(8));
        } else {
            uint32_t land = world_boss_proj_land(w, i, n, ag, range_style);
            world_boss_roll_hit(w, i, k, range_style, MELEE_STYLE_STAB, att_far, 0, max_far, pray_pct, land, &st, NULL);
        }
    }
    b->attacks++;
    c->action_clock = w->tick + d->attack_speed;
}

__attribute__((cold, noinline)) static int world_boss_fight(World* w, uint32_t i) {
    uint16_t npc_id = OSRS_NPC_DEFS[w->combat.npc[i].def].npc_id;
    switch (npc_id) {
        case WORLD_NPC_SARACHNIS: world_boss_sarachnis_fight(w, i); return 1;
        case WORLD_NPC_CALLISTO: world_boss_callisto_fight(w, i, 0); return 1;
        case WORLD_NPC_ARTIO: world_boss_callisto_fight(w, i, 1); return 1;
        case WORLD_NPC_VENENATIS: world_boss_venenatis_fight(w, i, 0); return 1;
        case WORLD_NPC_SPINDEL: world_boss_venenatis_fight(w, i, 1); return 1;
        case WORLD_NPC_VORKATH_AWAKE: world_vorkath_fight(w, i); return 1;
        case WORLD_NPC_ZULRAH_GREEN:
        case WORLD_NPC_ZULRAH_RED:
        case WORLD_NPC_ZULRAH_BLUE: return 1;
        case 5886:
        case 499:
        case 8615: return world_slayer_boss_fight(w, i, npc_id);
        default: return 0;
    }
}

__attribute__((cold, noinline)) static void world_boss_agent_hazards(World* w, uint32_t agent, int moved) {
    WorldAgent* a = &w->agents[agent];
    if (!a->placed || a->c.life != WORLD_LIFE_ALIVE) return;
    for (uint32_t h = 0; h < w->combat.boss_hazards_n;) {
        WorldBossHazard hz = w->combat.boss_hazards[h];
        if (hz.plane != a->plane || w->tick >= hz.expire_tick) {
            h++;
            continue;
        }
        if (hz.kind == WORLD_HAZARD_BEAR_TRAP) {
            if (a->p.x != (int)hz.x || a->p.y != (int)hz.y) {
                h++;
                continue;
            }
            const WorldNpcCombat* nc = &w->combat.npc[hz.source];
            int is_artio = nc->def != WORLD_NONE16 && OSRS_NPC_DEFS[nc->def].npc_id == WORLD_NPC_ARTIO;
            uint32_t st = world_combat_seed(w, agent, WORLD_RNG_BOSS + h);
            int dmg = 1 + (int)encounter_rand_int(&st, is_artio ? 10 : 15);
            int hp = a->p.current[OSRS_SKILL_HITPOINTS];
            if (dmg > hp) dmg = hp;
            world_damage_player(&a->p, dmg);
            world_combat_event(w, WORLD_EVENT_HIT, WORLD_ENTITY_NPC | hz.source, agent, dmg, WORLD_SWING_NPC, 0, 0);
            a->frozen_until = w->tick + 3;
            a->c.q->freezer = 0;
            a->route_n = a->route_i = 0;
            world_phoenix(w, agent);
            world_redemption(a);
            world_worn_low_hp(w, agent);
            world_boss_hazard_remove(w, h);
            if (moved && !a->p.current[OSRS_SKILL_HITPOINTS]) {
                world_death_begin_from(w, agent, hp ? WORLD_DEATH_NPC : WORLD_DEATH_OTHER);
                return;
            }
        } else if (!moved && hz.kind == WORLD_HAZARD_STICKY_WEB) {
            if (abs(a->p.x - (int)hz.x) <= hz.rx && abs(a->p.y - (int)hz.y) <= hz.ry) {
                uint32_t age = w->tick - (hz.expire_tick - 20u);
                if ((age & 1u) == 0 && !(age == 0 && a->worn.obj[OSRS_WEARPOS_FEET] == WORLD_OBJ_ARANEA_BOOTS)) {
                    int hp = a->p.current[OSRS_SKILL_HITPOINTS];
                    int dmg = hp < 3 ? hp : 3;
                    world_damage_player(&a->p, dmg);
                    world_combat_event(w, WORLD_EVENT_HIT, WORLD_ENTITY_NPC | hz.source, agent, dmg, WORLD_SWING_NPC, 0, 0);
                    world_boss_drain_prayer(a, 3);
                    int e = a->p.run_energy - 10 * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
                    a->p.run_energy = e > 0 ? e : 0;
                    if (!a->p.run_energy) a->move_speed = WORLD_MOVE_WALK;
                    world_phoenix(w, agent);
                    world_redemption(a);
                    world_worn_low_hp(w, agent);
                }
            }
            h++;
        } else {
            h++;
        }
    }
}

static inline void world_combat_moved(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    world_tarn_moved(w, agent);
    if (__builtin_expect(w->combat.boss_hazards_n != 0, 0)) world_boss_agent_hazards(w, agent, 1);
    int x = a->p.x - WORLD_PYRAMID_X0, y = a->p.y - WORLD_PYRAMID_Y0;
    if (x < 0 || y < 0 || y >= 64 || x / 64 != a->plane - 1 || !w_can_access(a)) return;
    for (int k = 0; k < a->steps_taken; k++) {
        if (w_random(w, agent, WORLD_RNG_PYRAMID + 2 * (uint32_t)k, WORLD_PYRAMID_TRAP_CHANCE) ||
            (int)w_random(w, agent, WORLD_RNG_PYRAMID + 2 * (uint32_t)k + 1, WORLD_PYRAMID_TRAP_ROLL) <=
                a->p.current[OSRS_SKILL_AGILITY] + a->p.current[OSRS_SKILL_THIEVING])
            continue;
        a->ix.kind = WORLD_TARGET_NONE;
        w_teleport(w, agent, osrs_world_pack_tile(WORLD_PYRAMID_OUT_X, WORLD_PYRAMID_OUT_Y, 0));
        w_delay(w, agent, WORLD_PYRAMID_TRAP_BUSY, WORLD_SCRIPT_NONE, &WORLD_NO_TARGET, 0);
        return;
    }
}

/** rsmod PlayerQueueProcessor: while a hit is queued on the agent (a strong queue entry from the attack to the landing) its modal closes and
    its weak queue clears every tick (ifClose), before the hit lands. */
static inline void world_combat_agent_turn(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    if (!a->placed) return;
    world_tolerance_update(w, a);
    if (__builtin_expect(world_grave_active(w, agent), 0)) {
        WorldGrave* g = &w->combat.graves[agent];
        uint32_t last = a->c.input_tick > g->started_tick ? a->c.input_tick : g->started_tick;
        if (a->modal == WORLD_MODAL_GRAVE && !world_grave_in_reach(w, agent)) w_close_modal(w, agent);
        /* Idle, first-loss introduction and grave inspection can overlap. Pause at most once per tick. */
        if (w->tick - last >= WORLD_GRAVE_IDLE_TICKS || world_death_intro_active(a) || a->modal == WORLD_MODAL_GRAVE) g->expire_tick++;
        world_grave_expire(w, agent);
    }
    if (a->c.life != WORLD_LIFE_ALIVE) return;
    WorldDeathCause cause = WORLD_DEATH_OTHER;
    if (__builtin_expect(a->c.in_n != 0 || (w->combat.pvp_hits && a->c.pvp_in_count), 0)) {
        w_close_modal(w, agent);
        cause = world_agent_hits(w, agent);
    }
    world_desert_heat(w, agent);
    world_area_fx(w, agent);
    if (__builtin_expect((a->c.toxin | a->c.disease_level) != 0, 0)) world_agent_toxin(w, agent);
    if (__builtin_expect(w->combat.boss_hazards_n != 0, 0)) {
        int hp = a->p.current[OSRS_SKILL_HITPOINTS];
        world_boss_agent_hazards(w, agent, 0);
        if (hp && !a->p.current[OSRS_SKILL_HITPOINTS]) cause = WORLD_DEATH_NPC;
    }
    if (__builtin_expect(w->combat.vorkath_n != 0, 0)) world_vorkath_agent_turn(w, agent);
    if (__builtin_expect(w->combat.zulrah_n != 0, 0)) world_zulrah_agent_turn(w, agent);
    if (__builtin_expect(w->combat.slayer_boss_n != 0, 0)) world_slayer_boss_agent_turn(w, agent);
    if (__builtin_expect(!a->p.current[OSRS_SKILL_HITPOINTS], 0)) {
        /* Direct boss damage starts its own death sequence. */
        if (a->c.life == WORLD_LIFE_ALIVE) world_death_begin_from(w, agent, cause);
        return;
    }
    if (__builtin_expect(a->c.retal_tick != 0, 0) && w->tick >= a->c.retal_tick) world_agent_retaliate(w, agent);
    if (__builtin_expect(a->c.teleblock_end > w->tick, 0) && !(world_agent_area(w, a) & OSRS_WORLD_AREA_WILDERNESS)) a->c.teleblock_end = 0;
    world_agent_upkeep(a, w->tick);
}

static inline int world_agent_turn_fast(World* w, uint32_t agent) {
#ifdef __cplusplus
    static_assert(WORLD_LIFE_ALIVE == 0 && WORLD_DELAY_NONE == 0 && WORLD_TARGET_NONE == 0 && WORLD_FX_NONE == 0,
                  "fast turn zero-check requires NONE/ALIVE enums to be 0");
#else
    _Static_assert(WORLD_LIFE_ALIVE == 0 && WORLD_DELAY_NONE == 0 && WORLD_TARGET_NONE == 0 && WORLD_FX_NONE == 0,
                   "fast turn zero-check requires NONE/ALIVE enums to be 0");
#endif
    WorldAgent* a = &w->agents[agent];
    uint32_t tick = w->tick;
    uint32_t any_slow =
        a->c.prayers | a->c.prayers_on | a->c.divine_until | a->c.retal_tick | a->c.disease_level |
        a->c.life | a->c.in_n | a->c.toxin | a->c.stance_pending |
        a->heat_at | a->fx | a->delay_state | a->queue_n | a->timer_n | a->ix.kind |
        (uint32_t)(uint16_t)a->p.food_timer | (uint32_t)(uint16_t)a->p.potion_timer | (uint32_t)(uint16_t)a->p.karambwan_timer |
        a->p.soul_stacks | (uint32_t)a->p.item_effect_state.special_regen_ticks |
        w->combat.pvp_hits | w->combat.boss_hazards_n | w->combat.vorkath_n | w->combat.zulrah_n | w->combat.slayer_boss_n;
    if (__builtin_expect(
            any_slow || !a->placed || world_grave_active(w, agent) || a->p.current[OSRS_SKILL_HITPOINTS] <= 0 || a->p.special_energy != 100 ||
            a->c.teleblock_end > tick || !a->c.tol_r1 ||
            !(world_tolerance_holds(a->c.tol_r1, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) ||
              world_tolerance_holds(a->c.tol_r2, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane)) ||
            a->c.clocks.boost >= 99 || a->c.clocks.restore >= 99 || a->c.clocks.heal >= 99 ||
            (a->c.clocks.heal >= 49 && (a->worn.obj[OSRS_WEARPOS_BACK] == 9768 || a->worn.obj[OSRS_WEARPOS_BACK] == 9769 || a->worn.obj[OSRS_WEARPOS_BACK] == 13280)) ||
            a->p.y >= 3712 || world_desert_hot(a->p.x, a->p.y, a->plane),
            0))
        return 0;
    a->steps_taken = 0;
    a->ix_flags = 0;
    a->c.clocks.boost++;
    a->c.clocks.restore++;
    a->c.clocks.heal++;
    a->queues_run_tick = tick;
    a->follow_x = a->last_step_x;
    a->follow_y = a->last_step_y;
    if (a->route_i < a->route_n || tick < a->frozen_until) world_agent_move(w, agent);
    if (__builtin_expect(a->steps_taken >= 2 || a->p.run_energy < OSRS_RUN_ENERGY_FULL, 0)) world_agent_energy(w, agent);
    return 1;
}

#include "ocean/osrs/world/world_boss_vorkath.h"
#include "ocean/osrs/world/world_boss_zulrah.h"
#include "ocean/osrs/world/world_boss_slayer.h"

#endif
