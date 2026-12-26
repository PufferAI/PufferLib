#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "raylib.h"
typedef float obs_t;
#define PUF_HAS_BOT_POLICY
#include "pufferenv.h"

#define ACT_SIZES {PZL_RL_NUM_ACTIONS}
#define OBS_SIZE PZL_RL_OBS_SIZE
#define NUM_ATNS 1
#define PUF_STEPS_PER_SEC 4

#define PZL_MAX_CARDS 120
#define PZL_MAX_PILES 16
#define PZL_MAX_BOARD_SLOTS 18
#define PZL_MAX_FRAMES 16
#define PZL_MAX_EFFECTS 32
#define PZL_MAX_EVENTS 32
#define PZL_SCRATCH_BYTES 128
#define PZL_MAX_ACTIONS 256
#define PZL_MAX_CARD_DEFS 64
#define PZL_NONE_U8 255u
#define PZL_NO_PROGRAM 0xFFFFu

#define PZL_COND_ASLEEP (1u << 0)
#define PZL_COND_BURNED (1u << 1)
#define PZL_COND_CONFUSED (1u << 2)
#define PZL_COND_PARALYZED (1u << 3)
#define PZL_COND_POISONED (1u << 4)
#define PZL_COND_POISON_HEAVY (1u << 5)
#define PZL_COND_ROTATION_MASK (PZL_COND_ASLEEP | PZL_COND_CONFUSED | PZL_COND_PARALYZED)

#define PZL_SEAT_FLAG_ENERGY_ATTACHED (1u << 0)
#define PZL_SEAT_FLAG_SUPPORTER_PLAYED (1u << 1)
#define PZL_SEAT_FLAG_RETREATED (1u << 2)
#define PZL_SEAT_FLAG_STADIUM_PLAYED (1u << 3)
#define PZL_SEAT_FLAG_KO_DURING_OPP_LAST (1u << 4)
#define PZL_SEAT_FLAG_KO_BY_OPP_THIS_TURN (1u << 5)
#define PZL_SEAT_FLAG_STADIUM_ABILITY_USED (1u << 6)
#define PZL_SEAT_FLAG_PRIZE_REDUCTION_USED (1u << 7)

#define PZL_SLOT_KO_BY_ATTACK_DAMAGE (1u << 1)
#define PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE (1u << 2)
#define PZL_SLOT_CANT_EVOLVE_THIS_TURN (1u << 3)
#define PZL_SLOT_EFFECT_KO (1u << 4)
#define PZL_SLOT_MOVED_TO_ACTIVE (1u << 5)
#define PZL_SLOT_KO_TRIGGER_QUEUED (1u << 6)
#define PZL_SLOT_EVOLVED_THIS_TURN (1u << 7)

#define PZL_REVEAL_P0 (1u << 0)
#define PZL_REVEAL_P1 (1u << 1)
#define PZL_REVEAL_PUBLIC (1u << 2)
#define PZL_REVEAL_TEMPORARY (1u << 3)
#define PZL_REVEAL_KNOWN_NOT_PRIZE (1u << 4)
#define PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE (1u << 5)
#define PZL_REVEAL_OWNER_GROUP_UNKNOWN (1u << 7)
#define PZL_REVEAL_ALL (PZL_REVEAL_PUBLIC | PZL_REVEAL_P0 | PZL_REVEAL_P1)

#define PZL_BOTTOM_GROUP_ID_MASK 0x1Fu
#define PZL_BOTTOM_GROUP_MEMBER_PUBLIC (1u << 6)
#define PZL_BOTTOM_GROUP_PUBLIC (1u << 7)

#define PZL_SCRATCH_TRIGGER_LEN 0
#define PZL_SCRATCH_LIMIT_CODE 1
#define PZL_SCRATCH_HIDDEN_COND_READ 2
#define PZL_SCRATCH_BENCH_PRIORITY 3
#define PZL_SCRATCH_SECOND_INC_LO (PZL_SCRATCH_BYTES - 4)
#define PZL_SCRATCH_SECOND_INC_HI (PZL_SCRATCH_BYTES - 3)
#define PZL_SCRATCH_SECOND_STATE (PZL_SCRATCH_BYTES - 2)
#define PZL_SCRATCH_DECK_MULTISET (PZL_SCRATCH_BYTES - 1)

#define PZL_LIMIT_NONE 0u
#define PZL_LIMIT_VM_STEPS 1u
#define PZL_LIMIT_TRIGGERS 2u
#define PZL_LIMIT_EFFECTS 3u

#define PZL_DISCARD_RETURN_TO_ATTACKER 1u
#define PZL_PUB_EVENT_SEARCH_REVEAL 1u
#define PZL_PUB_EVENT_MULLIGAN_REVEAL 2u

#define PZL_MAX_TOTAL_VM_STEPS 256
#define PZL_VM_FLAG_OPP_REVEAL (1u << 7)
#define PZL_VM_DISCARD_OPP (1u << 6)
#define PZL_VM_RECENT_DISCARD (1u << 5)
#define PZL_VM_CTX_MASK 0x0Fu
#define PZL_DEFERRED_ENTRY_BYTES 5
#define PZL_MAX_DEFERRED_TRIGGERS ((PZL_SCRATCH_BYTES - 4) / PZL_DEFERRED_ENTRY_BYTES)
#define PZL_TRIGGER_SOURCE_HOST (PZL_NONE_U8 - 1u)

#define PZL_RL_MAX_OPTS 64
#define PZL_RL_PASS_ACTION 64
#define PZL_RL_NUM_ACTIONS 65
#define PZL_RL_GLOBAL_DIM 48
#define PZL_RL_BOARD_SLOTS 12
#define PZL_RL_SLOT_DIM 16
#define PZL_RL_HIST_DEFS 44
#define PZL_RL_OPT_DIM 12
#define PZL_RL_OBS_SIZE (48 + 12 * 16 + 3 * 44 + 64 * 12)

enum { PZL_SEAT_P0 = 0, PZL_SEAT_P1 = 1 };
enum { PZL_VM_CTX_MAIN = 0, PZL_VM_CTX_ATTACK = 1, PZL_VM_CTX_END_TURN = 2 };
enum { PZL_REL_ACTOR = 0, PZL_REL_OPPONENT = 1 };
enum { PZL_PICK_DECK = 0, PZL_PICK_HAND = 1, PZL_PICK_DISCARD = 2 };
enum { PZL_KO_MAIN = 0, PZL_KO_ATTACK = 1, PZL_KO_CHECKUP = 2 };
enum { PZL_STEP_DECISION = 0, PZL_STEP_CHANCE = 1, PZL_STEP_TERMINAL = 2 };
enum { PZL_SUPERTYPE_CREATURE = 0, PZL_SUPERTYPE_TRAINER = 1, PZL_SUPERTYPE_ENERGY = 2 };
enum { PZL_STAGE_NONE = 255, PZL_STAGE_BASIC = 0, PZL_STAGE_STAGE1 = 1, PZL_STAGE_STAGE2 = 2 };
enum { PZL_ENERGY_NONE = 255, PZL_ENERGY_BASIC = 0, PZL_ENERGY_SPECIAL = 1 };

enum {
    PZL_ZONE_DECK = 0, PZL_ZONE_HAND = 1, PZL_ZONE_DISCARD = 2, PZL_ZONE_PRIZES = 3,
    PZL_ZONE_LOST = 4, PZL_ZONE_BOARD_ROOT = 5, PZL_ZONE_ATTACHED_EVO = 6,
    PZL_ZONE_ATTACHED_ENERGY = 7, PZL_ZONE_ATTACHED_TOOL = 8, PZL_ZONE_STADIUM = 9,
    PZL_ZONE_TEMP_REVEAL = 10, PZL_ZONE_RESOLVING = 11
};

enum {
    PZL_PHASE_SETUP_OPENING = 0, PZL_PHASE_SETUP_CHOOSE_ACTIVE = 1,
    PZL_PHASE_SETUP_CHOOSE_BENCH = 2, PZL_PHASE_SETUP_DEAL_PRIZES = 3,
    PZL_PHASE_TURN_START_DRAW = 4, PZL_PHASE_MAIN = 5, PZL_PHASE_AWAIT_PROMPT = 6,
    PZL_PHASE_AWAIT_CHANCE = 7, PZL_PHASE_CHECKUP = 8, PZL_PHASE_TERMINAL = 9
};

enum {
    PZL_PROMPT_NONE = 0, PZL_PROMPT_SETUP_ACTIVE = 1, PZL_PROMPT_SETUP_BENCH = 2,
    PZL_PROMPT_MAIN_ACTION = 3, PZL_PROMPT_PROMOTE_BENCHED = 4,
    PZL_PROMPT_CHOOSE_OPP_BENCH_SWITCH = 5, PZL_PROMPT_CHOOSE_OWN_BENCH_SWITCH = 6,
    PZL_PROMPT_CHOOSE_DECK_SEARCH_CARD = 7, PZL_PROMPT_CHOOSE_TOP_DECK_KEEP = 8,
    PZL_PROMPT_CHOOSE_BENCH_SNIPE_TARGET = 9, PZL_PROMPT_CHOOSE_BENCH_COUNTER_TARGET = 10,
    PZL_PROMPT_CHOOSE_OPP_ENERGY_DISCARD = 11, PZL_PROMPT_CHOOSE_OPP_ENERGY_CARD = 12,
    PZL_PROMPT_CHOOSE_RETREAT_ENERGY = 13, PZL_PROMPT_CHOOSE_MULLIGAN_DRAW_COUNT = 14,
    PZL_PROMPT_CHOOSE_PRIZE_SLOT = 15, PZL_PROMPT_VM_CHOOSE_SLOT = 16,
    PZL_PROMPT_VM_CHOOSE_CARD_DEF = 17, PZL_PROMPT_VM_CHOOSE_COUNT = 18,
    PZL_PROMPT_VM_CONFIRM_TRIGGER = 19, PZL_PROMPT_DISCARD_EXCESS_BENCH = 20,
    PZL_PROMPT_CHOOSE_END_EFFECT = 21, PZL_PROMPT_CHOOSE_TRIGGER = 22
};

enum {
    PZL_CHANCE_NONE = 0, PZL_CHANCE_SETUP_SHUFFLE_AND_DEAL = 1,
    PZL_CHANCE_COIN_ATTACK_BONUS = 2, PZL_CHANCE_COIN_CONFUSED_ATTACK = 3,
    PZL_CHANCE_COIN_HAMMER = 4, PZL_CHANCE_SHUFFLE_DECK = 5,
    PZL_CHANCE_CHECKUP_BURN_FLIP = 6, PZL_CHANCE_CHECKUP_SLEEP_FLIP = 7,
    PZL_CHANCE_VM_COIN_FLIP = 8, PZL_CHANCE_SHUFFLE_HAND_TO_BOTTOM = 9,
    PZL_CHANCE_VM_RANDOM_HAND_DISCARD = 10, PZL_CHANCE_SHUFFLE_PRIZES_TO_BOTTOM = 11,
    PZL_CHANCE_SETUP_REDRAW = 12, PZL_CHANCE_DAMAGE_PREVENT_COIN = 13,
    PZL_CHANCE_KO_SURVIVE_COIN = 14, PZL_CHANCE_TARGET_HIT_COIN = 15
};

enum {
    PZL_EFFECT_NONE = 0, PZL_EFFECT_ITEM_LOCK = 1, PZL_EFFECT_ACE_SPEC_LOCK = 2,
    PZL_EFFECT_PREVENT_DAMAGE_AND_EFFECTS_HOST = 3, PZL_EFFECT_CANT_ATTACK = 4,
    PZL_EFFECT_CANT_USE_ATTACK_SLOT = 5, PZL_EFFECT_CANT_RETREAT = 6,
    PZL_EFFECT_TURN_DAMAGE_BOOST = 7, PZL_EFFECT_EXTRA_PRIZE_TERA = 8,
    PZL_EFFECT_REDUCE_DAMAGE_TAKEN_HOST = 9, PZL_EFFECT_OUTGOING_DAMAGE_PENALTY = 10,
    PZL_EFFECT_PREVENT_DAMAGE_FROM_BASIC = 11, PZL_EFFECT_PREVENT_DAMAGE_FROM_EVO = 12,
    PZL_EFFECT_NO_WEAKNESS = 13, PZL_EFFECT_INCREASE_DAMAGE_TAKEN = 14,
    PZL_EFFECT_PREVENT_FROM_FILTER = 15, PZL_EFFECT_ATTACK_HISTORY = 16,
    PZL_EFFECT_EVOLVE_FROM_HAND_LOCK = 17, PZL_EFFECT_POISONED_CANT_RETREAT = 18,
    PZL_EFFECT_RETALIATE_COUNTERS = 19, PZL_EFFECT_ABILITY_HISTORY = 20
};

enum {
    PZL_RESUME_NONE = 0, PZL_RESUME_AFTER_ATTACK = 1, PZL_RESUME_ATTACK_CONFUSED_FLIP = 2,
    PZL_RESUME_ATTACK_BONUS_FLIP = 3, PZL_RESUME_ATTACK_BENCH_SNIPE = 4,
    PZL_RESUME_ATTACK_BENCH_COUNTERS = 5, PZL_RESUME_ATTACK_SWITCH_SELF = 6,
    PZL_RESUME_TRAINER_SWITCH_OPP = 7, PZL_RESUME_TRAINER_HAMMER_FLIP = 8,
    PZL_RESUME_TRAINER_HAMMER_DISCARD_SLOT = 9,
    PZL_RESUME_TRAINER_HAMMER_DISCARD_CARD = 10, PZL_RESUME_DECK_SEARCH_HAND = 11,
    PZL_RESUME_DECK_SEARCH_BENCH = 12, PZL_RESUME_TOP_DECK_SPLIT = 13,
    PZL_RESUME_AFTER_CHECKUP_PROMOTE = 14, PZL_RESUME_AFTER_MAIN_PROMOTE = 15,
    PZL_RESUME_RETREAT_PAY_ENERGY = 16, PZL_RESUME_SHUFFLE_THEN_DRAW = 17,
    PZL_RESUME_SHUFFLE_THEN_MAIN = 18, PZL_RESUME_VM_EXEC = 19,
    PZL_RESUME_VM_CONFIRM_TRIGGER = 20, PZL_RESUME_ATTACK_DAMAGE = 21,
    PZL_RESUME_END_TRIGGER_SET = 22, PZL_RESUME_END_DISCARD_SET = 23,
    PZL_RESUME_AFTER_END_EFFECT = 24, PZL_RESUME_PRIVATE_SELECTION = 25,
    PZL_RESUME_TRIGGER_ORDER = 26, PZL_RESUME_ATTACK_PAYMENT = 27
};

enum {
    PZL_RNG_SETUP_SHUFFLE = 1, PZL_RNG_DECK_SHUFFLE = 2, PZL_RNG_COIN_FLIP = 3,
    PZL_RNG_RANDOM_DISCARD = 4, PZL_RNG_OPENING_SEAT = 5, PZL_RNG_DRAW_CHOICE = 6
};

enum {
    PZL_TRAINER_NONE = 255, PZL_TRAINER_ITEM = 0, PZL_TRAINER_SUPPORTER = 1,
    PZL_TRAINER_STADIUM = 2, PZL_TRAINER_TOOL = 3
};

enum {
    PZL_ELEM_COLORLESS = 0, PZL_ELEM_GRASS = 1, PZL_ELEM_FIRE = 2, PZL_ELEM_WATER = 3,
    PZL_ELEM_LIGHTNING = 4, PZL_ELEM_PSYCHIC = 5, PZL_ELEM_FIGHTING = 6,
    PZL_ELEM_DARKNESS = 7, PZL_ELEM_METAL = 8, PZL_ELEM_DRAGON = 9,
    PZL_ELEM_COUNT = 10, PZL_ELEM_NONE = 255
};

enum {
    PZL_PASSIVE_NONE = 0, PZL_PASSIVE_PREVENT_BENCH_ATTACK_NON_RULE_BOX = 1,
    PZL_PASSIVE_RETREAT_COST_REDUCTION = 2, PZL_PASSIVE_PREVENT_BENCH_COUNTERS_STADIUM = 3,
    PZL_PASSIVE_LOCK_OPP_ACE_SPEC_WHILE_TOOL = 4
};

enum {
    PZL_ACT_SETUP_PLACE_ACTIVE = 0, PZL_ACT_SETUP_PLACE_BENCH = 1, PZL_ACT_DONE = 2,
    PZL_ACT_PLAY_BASIC_TO_BENCH = 3, PZL_ACT_EVOLVE = 4, PZL_ACT_ATTACH_ENERGY = 5,
    PZL_ACT_ATTACH_TOOL = 6, PZL_ACT_PLAY_TRAINER = 7, PZL_ACT_USE_ABILITY = 8,
    PZL_ACT_RETREAT = 9, PZL_ACT_ATTACK = 10, PZL_ACT_END_TURN = 11,
    PZL_ACT_CHOOSE_SLOT = 12, PZL_ACT_CHOOSE_CARD_DEF = 13, PZL_ACT_CHOOSE_COUNT = 14,
    PZL_ACT_CHOOSE_PRIZE_INDEX = 15, PZL_ACT_GUESS_HP = 16, PZL_ACT_MULLIGAN = 17,
    PZL_ACT_RESOLVE_TRIGGER = 18, PZL_ACT_RESOLVE_END_EFFECT = 19
};

enum {
    PZL_OUTCOME_NONE = 0, PZL_OUTCOME_P0 = 1, PZL_OUTCOME_P1 = 2,
    PZL_OUTCOME_DRAW = 3, PZL_OUTCOME_SUDDEN_DEATH = 4
};

// Live W26 bytecode enums (numeric values match prizeline-core)
enum {
    PZL_DEST_ACTOR_HAND = 0, PZL_DEST_ACTOR_BENCH = 1, PZL_DEST_ACTOR_DECK = 4,
    PZL_DEST_ACTOR_DISCARD = 6, PZL_DEST_ZONE_OWNER_DISCARD = 7,
    PZL_DEST_ATTACH_TO_SELECTED_SLOT = 10, PZL_DEST_SPLIT_HAND_AND_ATTACH = 13
};

enum {
    PZL_CF_ANY = 0, PZL_CF_ANY_CREATURE = 1, PZL_CF_BASIC_CREATURE = 2,
    PZL_CF_BASIC_CREATURE_OF_ELEMENT = 3, PZL_CF_STAGE_CREATURE = 4,
    PZL_CF_EVOLUTION_CREATURE = 5, PZL_CF_NON_RULE_BOX_CREATURE = 6,
    PZL_CF_NON_RULE_BOX_OR_BASIC_ENERGY = 7, PZL_CF_CREATURE_OR_BASIC_ENERGY = 8,
    PZL_CF_ANY_TRAINER = 9, PZL_CF_ITEM = 10, PZL_CF_SUPPORTER = 11,
    PZL_CF_BASIC_ENERGY = 12, PZL_CF_ANY_ENERGY = 13
};

enum {
    PZL_BF_ANY = 0, PZL_BF_DAMAGED = 3, PZL_BF_STAGE2 = 10, PZL_BF_HAS_ATTACHED_ENERGY = 13
};

enum {
    PZL_COND_DECK_NON_EMPTY = 1, PZL_COND_HAND_NON_EMPTY = 2,
    PZL_COND_HAS_BENCH_SPACE = 3, PZL_COND_HAS_BENCH_CREATURE = 4,
    PZL_COND_OWN_PRIZES_EQUAL = 5, PZL_COND_OPP_PRIZES_AT_MOST = 7,
    PZL_COND_MORE_PRIZES_THAN_OPP = 8, PZL_COND_OPP_KO_LAST_TURN = 9,
    PZL_COND_HAS_ZONE_MATCHING = 10, PZL_COND_HAS_BOARD_MATCHING = 11,
    PZL_COND_HOST_HAS_ELEMENT = 18, PZL_COND_HOST_HAS_ENERGY = 19,
    PZL_COND_LAST_COUNT_POSITIVE = 25, PZL_COND_HAS_HAND_DISCARDABLE = 27,
    PZL_COND_CAN_EVOLUTION_SKIP = 40
};

enum {
    PZL_TRIG_NONE = 0, PZL_TRIG_ON_BENCH_FROM_HAND = 1, PZL_TRIG_ON_EVOLVE_FROM_HAND = 2,
    PZL_TRIG_ON_ATTACH_FROM_HAND = 3, PZL_TRIG_ON_ACTIVE_DAMAGED_BY_OPP_ATTACK = 4,
    PZL_TRIG_ON_BASIC_NON_DARKNESS_BENCHED_DURING_TURN = 5
};

enum {
    PZL_OP_HALT = 1, PZL_OP_JUMP = 2, PZL_OP_JUMP_IF = 3, PZL_OP_FLIP_COIN_JUMP = 4,
    PZL_OP_DRAW = 5, PZL_OP_SHUFFLE_HAND_INTO_DECK = 6,
    PZL_OP_SHUFFLE_HAND_TO_BOTTOM_DECK = 7, PZL_OP_SHUFFLE_DECK = 8,
    PZL_OP_TOP_DECK_SPLIT = 9, PZL_OP_REVEAL_OPP_HAND = 10,
    PZL_OP_CHOOSE_BOARD_SLOT = 11, PZL_OP_PICK_FROM_ZONE = 12,
    PZL_OP_DEAL_ACTIVE_DAMAGE = 13, PZL_OP_BENCH_SNIPE_DAMAGE = 14,
    PZL_OP_PLACE_ACTIVE_COUNTERS_PER_HAND = 15, PZL_OP_DISTRIBUTE_BENCH_COUNTERS = 16,
    PZL_OP_MOVE_DAMAGE_COUNTERS = 17, PZL_OP_PLACE_COUNTERS_ON_SELECTED_SLOT = 18,
    PZL_OP_SWITCH_ACTIVE = 19, PZL_OP_BOUNCE_OR_SHUFFLE_HOST = 20,
    PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2 = 21, PZL_OP_DISCARD_OPP_ENERGY = 22,
    PZL_OP_APPLY_CONDITION = 23, PZL_OP_ADD_SEAT_LOCK = 24
};

// Exact Rust #[repr(C)] ABI-identical 2,808-byte PzlMatchState
typedef struct {
    uint64_t run_seed, episode_id, rng_counter;
    uint16_t ruleset, turn, next_incarnation, chance_outcomes;
    uint8_t ko_by_attack[2], end_turn_after_effect, reserved;
    uint16_t turn_limit;
    uint8_t active_seat, phase, chooser, outcome;
    uint8_t flags[2], bench_limit[2], mulligan_count[2];
    uint8_t mulligan_draws_pending, stadium_card, stadium_owner;
    uint8_t frame_len, effect_len, event_len, prompt_kind, chance_kind;
    uint8_t card_count, deck_size_per_seat, prizes_per_seat, first_seat;
    uint8_t setup_done_mask, pending_promote_mask, checkup_stage, setup_mulligan_phase;
} PzlHeader64;

typedef struct {
    uint8_t owner, zone, host, prev, next, reveal_mask, flags, board_zone;
} PzlCardRow8;

typedef struct { uint8_t head, tail, len, flags; } PzlPile4;

typedef struct {
    uint16_t incarnation, damage, turn_entered;
    uint8_t root_card, evo_head, attach_head, special_conditions;
    uint8_t ability_used_mask, flags, owner, lethal_prize_reduction;
    uint16_t lethal_attacker;
} PzlInPlay16;

typedef struct {
    uint16_t program_id, pc, actor_incarnation, fuel, regs[6];
    uint8_t actor_seat, source_card, resume_tag, stage, flags[8];
} PzlFrame32;

typedef struct {
    uint16_t subject_incarnation, expiry_turn, param;
    uint8_t source_card, kind, subject_seat, expiry_phase, flags, reserved[5];
} PzlEffect16;

typedef struct { uint16_t amount, flags; uint8_t kind, seat, slot, card; } PzlEvent8;

typedef struct {
    PzlHeader64 header;
    PzlCardRow8 cards[PZL_MAX_CARDS];
    PzlPile4 piles[PZL_MAX_PILES];
    PzlInPlay16 board[PZL_MAX_BOARD_SLOTS];
    PzlFrame32 frames[PZL_MAX_FRAMES];
    PzlEffect16 effects[PZL_MAX_EFFECTS];
    PzlEvent8 events[PZL_MAX_EVENTS];
    uint8_t scratch[PZL_SCRATCH_BYTES];
    uint32_t ability_group_used[2], ko_traits[2], ko_attack_traits[2];
} PzlMatchState;

typedef struct { uint8_t kind, elem, stage; uint16_t max_hp; } PzlCardFilter;
typedef struct { uint8_t kind, flag; } PzlBoardFilter;

typedef struct {
    uint8_t kind, seat, zone, u8_param;
    PzlCardFilter card_filter;
    PzlBoardFilter board_filter;
} PzlCondition;

typedef struct {
    uint8_t op, a, b, c, d, e, f;
    uint16_t imm;
    PzlCardFilter cf;
    PzlBoardFilter bf;
    PzlCondition cond;
} PzlInstr;

typedef struct {
    const PzlCondition* preconditions;
    uint8_t n_preconditions;
    const PzlCondition* any_preconditions;
    uint8_t n_any_preconditions;
    const PzlInstr* instrs;
    uint16_t n_instrs, max_fuel;
} PzlCompiledProgram;

typedef struct { uint8_t kind, optional, named_group_bit; uint16_t program_id; } PzlTriggerDef;
typedef struct { uint8_t total, spec_elem[3], spec_count[3]; } PzlEnergyCost;

typedef struct {
    uint8_t present, usable_turn_one_going_first;
    PzlEnergyCost cost;
    uint16_t base_damage, program_id;
} PzlAttackDef;

typedef struct {
    uint8_t present, unlimited_per_turn, requires_opp_ko_last_turn, named_group_bit;
    uint16_t program_id;
} PzlAbilityDef;

typedef struct {
    uint16_t id, species_id, evolves_from_species;
    uint8_t supertype, stage, trainer_kind, energy_kind, element;
    uint16_t hp;
    uint8_t weakness, resistance, retreat_cost, prize_value;
    uint8_t has_rule_box, is_tera, is_ace_spec, enter_only_via_effect;
    uint8_t setup_place_active, allow_turn_one_first_supporter;
    uint8_t energy_provides, energy_amount, passive_kind;
    uint16_t passive_param;
    uint32_t trait_mask;
    PzlAttackDef attacks[2];
    PzlAbilityDef ability;
    PzlTriggerDef trigger;
    uint16_t trainer_program_id;
} PzlCardDef;

typedef struct {
    uint16_t ruleset;
    uint8_t deck_size_per_seat, opening_hand_size, prizes_per_seat, bench_limit;
    uint16_t turn_limit;
    uint8_t allow_turn1_supporter, allow_turn1_attack;
} PzlFormatConfig;

typedef struct {
    PzlFormatConfig format;
    uint16_t n_defs;
    uint8_t card_count;
    PzlCardDef defs[PZL_MAX_CARD_DEFS];
    uint16_t card_to_def[PZL_MAX_CARDS];
    const PzlCompiledProgram* programs;
    uint16_t n_programs;
} PzlMatchSpec;

typedef struct { uint8_t kind, slot; uint16_t a; uint8_t b; } PzlAction;
typedef struct { PzlAction items[PZL_MAX_ACTIONS]; int len; } PzlActionList;
typedef struct { uint8_t kind, chooser, outcome; uint16_t chance_outcomes; } PzlStepOutcome;
typedef struct { int32_t occupied, def_id, hp, damage, energy, stage, conditions; } PzlRenderSlot;

typedef struct {
    int32_t turn, phase, chooser, active_seat, terminal, winner;
    int32_t prizes[2], hand[2], deck[2], discard[2], legal_count;
    PzlRenderSlot slots[12];
} PzlRenderState;

// Index, pile, and card helpers
#define pzl_deck_pile(s) ((s) * 5)
#define pzl_hand_pile(s) ((s) * 5 + 1)
#define pzl_discard_pile(s) ((s) * 5 + 2)
#define pzl_prize_pile(s) ((s) * 5 + 3)
#define pzl_reveal_pile(s) (10 + (s))
#define pzl_shuffle_buf_pile(s) (12 + (s))
#define pzl_resolving_pile(s) (14 + (s))
#define pzl_active_slot(s) ((s) * 9)
#define pzl_bench_slot(s, b) ((s) * 9 + 1 + (b))
#define pzl_slot_owner(slot) ((uint8_t)((slot) >= 9))
#define pzl_is_active_slot(slot) ((slot) == 0 || (slot) == 9)
#define pzl_opp(s) ((uint8_t)(1u - (s)))
#define pzl_reveal_bit(s) ((uint8_t)(1u << (s)))
#define pzl_vm_ctx(v) ((uint8_t)((v) & PZL_VM_CTX_MASK))

const PzlCardDef* pzl_def_of(const PzlMatchSpec* spec, uint8_t cid) {
    return &spec->defs[spec->card_to_def[cid]];
}
bool pzl_is_basic_creature(const PzlCardDef* d) {
    return d->supertype == PZL_SUPERTYPE_CREATURE && d->stage == PZL_STAGE_BASIC;
}
bool pzl_can_start_active(const PzlCardDef* d) {
    return (pzl_is_basic_creature(d) && !d->enter_only_via_effect) || d->setup_place_active;
}
uint8_t pzl_resolve_seat(uint8_t actor, uint8_t rel) {
    return rel == PZL_REL_ACTOR ? actor : pzl_opp(actor);
}
int pzl_pick_zone_pile(uint8_t seat, uint8_t zone) {
    if (zone == PZL_PICK_DECK) {
        return pzl_deck_pile(seat);
    }
    if (zone == PZL_PICK_HAND) {
        return pzl_hand_pile(seat);
    }
    return pzl_discard_pile(seat);
}
uint16_t pzl_read_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
const PzlCompiledProgram* pzl_prog(const PzlMatchSpec* spec, uint16_t pid) {
    assert(spec->programs != NULL && pid < spec->n_programs);
    return &spec->programs[pid];
}

// Deterministic counter-based RNG (exact rng.rs port)
uint64_t pzl_splitmix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t pzl_keyed_u64(uint64_t seed, uint64_t ep, uint8_t domain, uint64_t counter) {
    uint64_t h = pzl_splitmix64(seed ^ 0xA0761D6478BD642FULL);
    h = pzl_splitmix64(h ^ (ep * 0xE7037ED1A0B428DBULL));
    return pzl_splitmix64(pzl_splitmix64(h ^ (((uint64_t)domain << 56) ^ counter)));
}

// Frame stack
void pzl_push_frame(PzlMatchState* st, PzlFrame32 f) {
    int idx = st->header.frame_len;
    assert(idx < PZL_MAX_FRAMES);
    st->frames[idx] = f;
    st->header.frame_len = (uint8_t)(idx + 1);
}

PzlFrame32 pzl_pop_frame(PzlMatchState* st) {
    assert(st->header.frame_len > 0);
    int idx = --st->header.frame_len;
    PzlFrame32 f = st->frames[idx];
    memset(&st->frames[idx], 0, sizeof(PzlFrame32));
    return f;
}

const PzlFrame32* pzl_top_frame(const PzlMatchState* st) {
    return st->header.frame_len == 0 ? NULL : &st->frames[st->header.frame_len - 1];
}
PzlFrame32* pzl_top_frame_mut(PzlMatchState* st) {
    return st->header.frame_len == 0 ? NULL : &st->frames[st->header.frame_len - 1];
}
void pzl_await_prompt(PzlMatchState* st, uint8_t chooser, uint8_t prompt) {
    st->header.chooser = chooser;
    st->header.prompt_kind = prompt;
    st->header.phase = PZL_PHASE_AWAIT_PROMPT;
}
void pzl_await_chance(PzlMatchState* st, uint8_t kind, uint16_t outcomes) {
    st->header.phase = PZL_PHASE_AWAIT_CHANCE;
    st->header.prompt_kind = PZL_PROMPT_NONE;
    st->header.chance_kind = kind;
    st->header.chance_outcomes = outcomes;
}
void pzl_set_terminal(PzlMatchState* st, uint8_t outcome) {
    st->header.outcome = outcome;
    st->header.phase = PZL_PHASE_TERMINAL;
    st->header.prompt_kind = PZL_PROMPT_NONE;
    st->header.chance_kind = PZL_CHANCE_NONE;
}

// Ordered pile primitives
void pzl_push_pile_back(PzlMatchState* st, int pile_idx, uint8_t cid,
        uint8_t zone, uint8_t reveal_mask) {
    uint8_t prev = st->piles[pile_idx].tail;
    PzlCardRow8* row = &st->cards[cid];
    if (zone == PZL_ZONE_DECK || zone == PZL_ZONE_HAND || zone == PZL_ZONE_TEMP_REVEAL) {
        if (st->header.turn > 0) {
            if (row->reveal_mask & (PZL_REVEAL_PUBLIC | PZL_REVEAL_KNOWN_NOT_PRIZE)) {
                reveal_mask |= PZL_REVEAL_KNOWN_NOT_PRIZE;
            }
            if (row->reveal_mask & PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE) {
                reveal_mask |= PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE;
            }
        }
    } else if (zone == PZL_ZONE_PRIZES) {
        reveal_mask &= (uint8_t)~(PZL_REVEAL_KNOWN_NOT_PRIZE | PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE);
    }
    row->reveal_mask = reveal_mask;
    row->zone = zone;
    row->prev = prev;
    row->host = row->next = PZL_NONE_U8;
    if (zone != PZL_ZONE_DECK) {
        row->flags = 0;
    }
    if (prev != PZL_NONE_U8) {
        st->cards[prev].next = cid;
    } else {
        st->piles[pile_idx].head = cid;
    }
    st->piles[pile_idx].tail = cid;
    st->piles[pile_idx].len++;
}

void pzl_remove_from_pile(PzlMatchState* st, int pile_idx, uint8_t cid) {
    PzlCardRow8* row = &st->cards[cid];
    if (row->zone == PZL_ZONE_DISCARD) {
        row->flags = 0;
    }
    uint8_t prev = row->prev, next = row->next;
    if (prev != PZL_NONE_U8) {
        st->cards[prev].next = next;
    } else {
        st->piles[pile_idx].head = next;
    }
    if (next != PZL_NONE_U8) {
        st->cards[next].prev = prev;
    } else {
        st->piles[pile_idx].tail = prev;
    }
    row->prev = row->next = PZL_NONE_U8;
    st->piles[pile_idx].len--;
}

uint8_t pzl_pop_pile_front(PzlMatchState* st, int pile_idx) {
    uint8_t head = st->piles[pile_idx].head;
    if (head != PZL_NONE_U8) {
        pzl_remove_from_pile(st, pile_idx, head);
    }
    return head;
}

void pzl_push_discard(PzlMatchState* st, uint8_t seat, uint8_t cid) {
    pzl_push_pile_back(st, pzl_discard_pile(seat), cid, PZL_ZONE_DISCARD, PZL_REVEAL_ALL);
}
void pzl_play_trainer_to_resolution(PzlMatchState* st, uint8_t seat, uint8_t cid) {
    pzl_push_pile_back(st, pzl_resolving_pile(seat), cid, PZL_ZONE_RESOLVING, PZL_REVEAL_ALL);
}
void pzl_commit_resolving_trainer(PzlMatchState* st) {
    for (uint8_t seat = 0; seat < 2; seat++) {
        uint8_t cid = pzl_pop_pile_front(st, pzl_resolving_pile(seat));
        if (cid != PZL_NONE_U8) {
            pzl_push_discard(st, seat, cid);
        }
    }
}

void pzl_record_public_event(PzlMatchState* st, uint8_t kind, uint8_t seat, uint16_t def_id) {
    PzlEvent8 ev = {def_id, 0, kind, seat, 0, 0};
    if (st->header.event_len < PZL_MAX_EVENTS) {
        st->events[st->header.event_len++] = ev;
        return;
    }
    memmove(&st->events[0], &st->events[1], (PZL_MAX_EVENTS - 1) * sizeof(PzlEvent8));
    st->events[PZL_MAX_EVENTS - 1] = ev;
}

void pzl_consume_starred_duplicate(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, uint16_t target_def) {
    uint8_t pub_bits = (uint8_t)(PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(seat)));
    int piles[2] = {pzl_hand_pile(seat), pzl_deck_pile(seat)};
    for (int p = 0; p < 2; p++) {
        uint8_t cur = st->piles[piles[p]].head;
        while (cur != PZL_NONE_U8) {
            PzlCardRow8* row = &st->cards[cur];
            if ((row->flags & (PZL_BOTTOM_GROUP_PUBLIC | PZL_BOTTOM_GROUP_MEMBER_PUBLIC)) == 0
                    && (row->reveal_mask & pub_bits) == 0
                    && (row->reveal_mask & PZL_REVEAL_KNOWN_NOT_PRIZE) != 0
                    && spec->card_to_def[cur] == target_def) {
                row->reveal_mask &= (uint8_t)~PZL_REVEAL_KNOWN_NOT_PRIZE;
                return;
            }
            cur = row->next;
        }
    }
}

void pzl_on_public_hand_pop(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, uint8_t cid) {
    uint8_t popped_mask = st->cards[cid].reveal_mask;
    uint8_t pub_bits = (uint8_t)(PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(seat)));
    if ((popped_mask & pub_bits) != 0) {
        return;
    }
    uint8_t popped_np = (uint8_t)(popped_mask & PZL_REVEAL_KNOWN_NOT_PRIZE);
    uint16_t target_def = spec->card_to_def[cid];
    uint8_t cur = st->piles[pzl_hand_pile(seat)].head;
    while (cur != PZL_NONE_U8) {
        PzlCardRow8* row = &st->cards[cur];
        if ((row->reveal_mask & pub_bits) != 0 && spec->card_to_def[cur] == target_def) {
            row->reveal_mask &= (uint8_t)~pub_bits;
            row->reveal_mask = (uint8_t)((row->reveal_mask & ~PZL_REVEAL_KNOWN_NOT_PRIZE)
                | popped_np);
            return;
        }
        cur = row->next;
    }
    if (popped_np == 0) {
        pzl_consume_starred_duplicate(st, spec, seat, target_def);
    }
}

void pzl_on_public_deck_pop(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, uint8_t cid) {
    uint8_t flags = st->cards[cid].flags;
    uint8_t popped_mask = st->cards[cid].reveal_mask;
    uint8_t gid = (uint8_t)(flags & PZL_BOTTOM_GROUP_ID_MASK);
    uint8_t popped_np = (uint8_t)(popped_mask & PZL_REVEAL_KNOWN_NOT_PRIZE);
    uint16_t target_def = spec->card_to_def[cid];
    uint8_t pub_flags = (uint8_t)(PZL_BOTTOM_GROUP_PUBLIC | PZL_BOTTOM_GROUP_MEMBER_PUBLIC);
    if (gid != 0) {
        bool need_unk = (popped_mask & PZL_REVEAL_OWNER_GROUP_UNKNOWN) != 0;
        bool need_pub = (flags & pub_flags) == 0;
        bool consumed = false;
        uint8_t cur = st->piles[pzl_deck_pile(seat)].head;
        while (cur != PZL_NONE_U8 && (need_unk || need_pub)) {
            PzlCardRow8* row = &st->cards[cur];
            if ((row->flags & PZL_BOTTOM_GROUP_ID_MASK) == gid
                    && spec->card_to_def[cur] == target_def) {
                if (need_unk && (row->reveal_mask & PZL_REVEAL_OWNER_GROUP_UNKNOWN) == 0) {
                    row->reveal_mask |= PZL_REVEAL_OWNER_GROUP_UNKNOWN;
                    need_unk = false;
                }
                if (need_pub && (row->flags & PZL_BOTTOM_GROUP_MEMBER_PUBLIC) != 0) {
                    row->flags &= (uint8_t)~PZL_BOTTOM_GROUP_MEMBER_PUBLIC;
                    row->reveal_mask = (uint8_t)((row->reveal_mask & ~PZL_REVEAL_KNOWN_NOT_PRIZE)
                        | popped_np);
                    need_pub = false;
                    consumed = true;
                }
            }
            cur = row->next;
        }
        if (consumed) {
            return;
        }
    }
    uint8_t pub_bits = (uint8_t)(PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(seat)));
    if ((flags & pub_flags) == 0 && (popped_mask & pub_bits) == 0 && popped_np == 0) {
        pzl_consume_starred_duplicate(st, spec, seat, target_def);
    }
}

uint8_t pzl_det_deck_pop_public(const PzlMatchState* st, uint8_t seat, uint8_t cid) {
    const PzlCardRow8* row = &st->cards[cid];
    uint8_t gid = (uint8_t)(row->flags & PZL_BOTTOM_GROUP_ID_MASK);
    if (gid == 0) {
        return (uint8_t)(row->reveal_mask & PZL_REVEAL_PUBLIC);
    }
    if ((row->flags & PZL_BOTTOM_GROUP_PUBLIC) == 0) {
        return 0;
    }
    uint8_t cur = st->piles[pzl_deck_pile(seat)].head;
    while (cur != PZL_NONE_U8) {
        if ((st->cards[cur].flags & PZL_BOTTOM_GROUP_ID_MASK) == gid) {
            return 0;
        }
        cur = st->cards[cur].next;
    }
    return PZL_REVEAL_PUBLIC;
}

void pzl_on_private_group_pop(PzlMatchState* st, int pile_idx, uint8_t cid) {
    uint8_t flags = st->cards[cid].flags;
    uint8_t mask = st->cards[cid].reveal_mask;
    uint8_t gid = (uint8_t)(flags & PZL_BOTTOM_GROUP_ID_MASK);
    if (gid == 0) {
        return;
    }
    uint8_t pub_flags = (uint8_t)(PZL_BOTTOM_GROUP_PUBLIC | PZL_BOTTOM_GROUP_MEMBER_PUBLIC);
    bool owner_member = (mask & PZL_REVEAL_OWNER_GROUP_UNKNOWN) == 0;
    st->cards[cid].reveal_mask &= (uint8_t)~PZL_REVEAL_OWNER_GROUP_UNKNOWN;
    if (pile_idx != pzl_prize_pile(0) && pile_idx != pzl_prize_pile(1)
            && owner_member && (flags & pub_flags) && st->header.turn > 0) {
        st->cards[cid].reveal_mask |= PZL_REVEAL_KNOWN_NOT_PRIZE;
    }
    uint8_t cur = st->piles[pile_idx].head;
    while (cur != PZL_NONE_U8) {
        PzlCardRow8* row = &st->cards[cur];
        if ((row->flags & PZL_BOTTOM_GROUP_ID_MASK) == gid && (row->flags & pub_flags)) {
            row->flags &= (uint8_t)~pub_flags;
            if (st->header.turn > 0 && row->zone != PZL_ZONE_PRIZES
                    && (row->reveal_mask & PZL_REVEAL_OWNER_GROUP_UNKNOWN) == 0) {
                row->reveal_mask |= PZL_REVEAL_KNOWN_NOT_PRIZE;
            }
        }
        cur = row->next;
    }
}

void pzl_conceal_opp_deck_positions(PzlMatchState* st, uint8_t deck_owner) {
    uint8_t opp_bit = pzl_reveal_bit(pzl_opp(deck_owner));
    uint8_t pub_flags = (uint8_t)(PZL_BOTTOM_GROUP_PUBLIC | PZL_BOTTOM_GROUP_MEMBER_PUBLIC);
    uint8_t cur = st->piles[pzl_deck_pile(deck_owner)].head;
    while (cur != PZL_NONE_U8) {
        PzlCardRow8* row = &st->cards[cur];
        if (row->reveal_mask & (PZL_REVEAL_PUBLIC | opp_bit)) {
            bool was_pub = (row->reveal_mask & PZL_REVEAL_PUBLIC) != 0;
            row->reveal_mask &= (uint8_t)~(PZL_REVEAL_PUBLIC | opp_bit);
            if (was_pub && st->header.turn > 0) {
                row->reveal_mask |= PZL_REVEAL_KNOWN_NOT_PRIZE;
            }
        }
        if (row->flags & pub_flags) {
            row->flags &= (uint8_t)~pub_flags;
            if (st->header.turn > 0 && (row->reveal_mask & PZL_REVEAL_OWNER_GROUP_UNKNOWN) == 0) {
                row->reveal_mask |= PZL_REVEAL_KNOWN_NOT_PRIZE;
            }
        }
        cur = row->next;
    }
}

void pzl_conceal_public_in_pile(PzlMatchState* st, int pile_idx) {
    uint8_t cur = st->piles[pile_idx].head;
    while (cur != PZL_NONE_U8) {
        PzlCardRow8* row = &st->cards[cur];
        uint8_t pub_bits = (uint8_t)(PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(row->owner)));
        if (row->reveal_mask & pub_bits) {
            row->reveal_mask &= (uint8_t)~pub_bits;
            if (st->header.turn > 0) {
                row->reveal_mask |= PZL_REVEAL_KNOWN_NOT_PRIZE;
            }
        }
        cur = row->next;
    }
}

void pzl_shuffle_pile(PzlMatchState* st, int pile_idx, uint8_t zone, uint8_t domain) {
    if (st->piles[pile_idx].len <= 1) {
        uint8_t cid = pzl_pop_pile_front(st, pile_idx);
        if (cid == PZL_NONE_U8) {
            return;
        }
        uint8_t keep = 0;
        if (zone == PZL_ZONE_DECK) {
            PzlCardRow8* row = &st->cards[cid];
            uint8_t old_flags = row->flags, old_mask = row->reveal_mask, owner = row->owner;
            row->flags = 0;
            keep = (uint8_t)(old_mask & (PZL_REVEAL_PUBLIC | PZL_REVEAL_P0 | PZL_REVEAL_P1
                | PZL_REVEAL_KNOWN_NOT_PRIZE | PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE));
            if ((old_flags & PZL_BOTTOM_GROUP_ID_MASK) != 0
                    && (old_mask & PZL_REVEAL_OWNER_GROUP_UNKNOWN) == 0) {
                keep |= pzl_reveal_bit(owner);
            }
            if (old_flags & (PZL_BOTTOM_GROUP_PUBLIC | PZL_BOTTOM_GROUP_MEMBER_PUBLIC)) {
                keep |= (keep & pzl_reveal_bit(owner))
                    ? PZL_REVEAL_PUBLIC : pzl_reveal_bit(pzl_opp(owner));
            }
        }
        pzl_push_pile_back(st, pile_idx, cid, zone, keep);
        return;
    }
    uint8_t buf[PZL_MAX_CARDS];
    int n = 0;
    uint8_t cid;
    while ((cid = pzl_pop_pile_front(st, pile_idx)) != PZL_NONE_U8) {
        if (zone == PZL_ZONE_DECK) {
            st->cards[cid].flags = 0;
            st->cards[cid].reveal_mask &= (uint8_t)~PZL_REVEAL_OWNER_GROUP_UNKNOWN;
        }
        buf[n++] = cid;
    }
    for (int i = n - 1; i >= 1; i--) {
        uint64_t bound = (uint64_t)(i + 1);
        uint64_t threshold = (0ULL - bound) % bound;
        uint64_t r;
        do {
            r = pzl_keyed_u64(st->header.run_seed, st->header.episode_id,
                domain, st->header.rng_counter++);
        } while (r < threshold);
        int j = (int)(r % bound);
        uint8_t tmp = buf[i];
        buf[i] = buf[j];
        buf[j] = tmp;
    }
    for (int i = 0; i < n; i++) {
        pzl_push_pile_back(st, pile_idx, buf[i], zone, 0);
    }
}

uint8_t pzl_find_first_in_pile_by_def(const PzlMatchState* st, const PzlMatchSpec* spec,
        int pile_idx, uint16_t def_id) {
    uint8_t fallback = PZL_NONE_U8;
    uint8_t cur = st->piles[pile_idx].head;
    while (cur != PZL_NONE_U8) {
        if (spec->card_to_def[cur] == def_id) {
            if (st->cards[cur].reveal_mask & PZL_REVEAL_PUBLIC) {
                return cur;
            }
            if (fallback == PZL_NONE_U8) {
                fallback = cur;
            }
        }
        cur = st->cards[cur].next;
    }
    return fallback;
}

int pzl_collect_distinct_pile_defs(const PzlMatchState* st, const PzlMatchSpec* spec,
        int pile_idx, uint16_t* out) {
    uint64_t seen[16] = {0};
    int len = 0;
    uint8_t cur = st->piles[pile_idx].head;
    while (cur != PZL_NONE_U8) {
        uint16_t id = spec->card_to_def[cur];
        int word = id >> 6;
        bool fresh = true;
        if (word < 16) {
            uint64_t bit = 1ULL << (id & 63u);
            fresh = (seen[word] & bit) == 0;
            seen[word] |= bit;
        } else {
            for (int i = 0; i < len; i++) {
                if (out[i] == id) {
                    fresh = false;
                    break;
                }
            }
        }
        if (fresh) {
            out[len++] = id;
        }
        cur = st->cards[cur].next;
    }
    return len;
}

int pzl_draw_cards(PzlMatchState* st, uint8_t seat, int count) {
    int drawn = 0;
    for (int i = 0; i < count; i++) {
        uint8_t cid = pzl_pop_pile_front(st, pzl_deck_pile(seat));
        if (cid == PZL_NONE_U8) {
            break;
        }
        uint8_t keep_pub = pzl_det_deck_pop_public(st, seat, cid);
        pzl_on_private_group_pop(st, pzl_deck_pile(seat), cid);
        pzl_push_pile_back(st, pzl_hand_pile(seat), cid, PZL_ZONE_HAND,
            (uint8_t)(pzl_reveal_bit(seat) | keep_pub));
        drawn++;
    }
    return drawn;
}

// Board, lasting effects, energy, and passives
bool pzl_has_lasting_effect(const PzlMatchState* st, uint8_t kind, uint8_t seat, uint16_t inc) {
    for (int i = 0; i < st->header.effect_len; i++) {
        const PzlEffect16* e = &st->effects[i];
        if (e->kind == kind && e->subject_seat == seat
                && (e->subject_incarnation == 0 || e->subject_incarnation == inc)) {
            return true;
        }
    }
    return false;
}

void pzl_push_effect(PzlMatchState* st, PzlEffect16 e) {
    if (st->header.effect_len >= PZL_MAX_EFFECTS) {
        st->scratch[PZL_SCRATCH_LIMIT_CODE] = PZL_LIMIT_EFFECTS;
        return;
    }
    st->effects[st->header.effect_len++] = e;
}

void pzl_prune_incarnation_effects(PzlMatchState* st, uint16_t inc, bool on_switch) {
    if (inc == 0) {
        return;
    }
    int len = st->header.effect_len, w = 0;
    for (int r = 0; r < len; r++) {
        PzlEffect16 e = st->effects[r];
        bool keep = e.kind == PZL_EFFECT_ABILITY_HISTORY
            || (e.kind == PZL_EFFECT_PREVENT_FROM_FILTER && (e.flags & 1u));
        if (e.subject_incarnation != inc || (on_switch && keep)) {
            st->effects[w++] = e;
        }
    }
    if (w < len) {
        memset(&st->effects[w], 0, (size_t)(len - w) * sizeof(PzlEffect16));
    }
    st->header.effect_len = (uint8_t)w;
}

void pzl_expire_effects(PzlMatchState* st, uint16_t turn, uint8_t phase) {
    int len = st->header.effect_len, w = 0;
    for (int r = 0; r < len; r++) {
        PzlEffect16 e = st->effects[r];
        if (e.expiry_turn > turn || (e.expiry_turn == turn && e.expiry_phase != phase)) {
            st->effects[w++] = e;
        }
    }
    if (w < len) {
        memset(&st->effects[w], 0, (size_t)(len - w) * sizeof(PzlEffect16));
    }
    st->header.effect_len = (uint8_t)w;
}

int pzl_first_empty_bench_slot(const PzlMatchState* st, uint8_t seat) {
    for (int b = 0; b < st->header.bench_limit[seat]; b++) {
        int s = pzl_bench_slot(seat, b);
        if (st->board[s].incarnation == 0) {
            return s;
        }
    }
    return -1;
}

int pzl_bench_count(const PzlMatchState* st, uint8_t seat) {
    int n = 0;
    for (int b = 0; b < st->header.bench_limit[seat]; b++) {
        if (st->board[pzl_bench_slot(seat, b)].incarnation != 0) {
            n++;
        }
    }
    return n;
}

bool pzl_seat_has_occupied_slot(const PzlMatchState* st, uint8_t seat) {
    int base = pzl_active_slot(seat);
    for (int s = base; s < base + 9; s++) {
        if (st->board[s].incarnation != 0) {
            return true;
        }
    }
    return false;
}

bool pzl_slot_has_tool(const PzlMatchState* st, int slot) {
    uint8_t cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        if (st->cards[cur].zone == PZL_ZONE_ATTACHED_TOOL) {
            return true;
        }
        cur = st->cards[cur].next;
    }
    return false;
}

uint8_t pzl_find_attached_energy_filtered(const PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, bool special_only) {
    uint8_t cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        if (st->cards[cur].zone == PZL_ZONE_ATTACHED_ENERGY
                && (!special_only || pzl_def_of(spec, cur)->energy_kind == PZL_ENERGY_SPECIAL)) {
            return cur;
        }
        cur = st->cards[cur].next;
    }
    return PZL_NONE_U8;
}

uint8_t pzl_find_attached_energy_by_def(const PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, uint16_t def_id) {
    uint8_t cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        if (st->cards[cur].zone == PZL_ZONE_ATTACHED_ENERGY && spec->card_to_def[cur] == def_id) {
            return cur;
        }
        cur = st->cards[cur].next;
    }
    return PZL_NONE_U8;
}

int pzl_distinct_attached_energy_defs_filtered(const PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, bool special_only, uint16_t* out) {
    int n = 0;
    uint8_t cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        if (st->cards[cur].zone == PZL_ZONE_ATTACHED_ENERGY
                && (!special_only || pzl_def_of(spec, cur)->energy_kind == PZL_ENERGY_SPECIAL)) {
            uint16_t d = spec->card_to_def[cur];
            bool dup = false;
            for (int i = 0; i < n; i++) {
                if (out[i] == d) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out[n++] = d;
            }
        }
        cur = st->cards[cur].next;
    }
    for (int i = 1; i < n; i++) {
        uint16_t k = out[i];
        int j = i - 1;
        while (j >= 0 && out[j] > k) {
            out[j + 1] = out[j];
            j--;
        }
        out[j + 1] = k;
    }
    return n;
}

void pzl_place_basic_on_slot(PzlMatchState* st, int slot, uint8_t cid, bool face_down) {
    uint16_t inc = st->header.next_incarnation++;
    uint8_t owner = pzl_slot_owner(slot);
    PzlInPlay16 b = {
        inc, 0, st->header.turn, cid, PZL_NONE_U8, PZL_NONE_U8, 0, 0, 0, owner, 0, 0
    };
    st->board[slot] = b;
    PzlCardRow8* row = &st->cards[cid];
    row->zone = PZL_ZONE_BOARD_ROOT;
    row->host = (uint8_t)slot;
    row->prev = row->next = PZL_NONE_U8;
    row->flags = 0;
    row->reveal_mask = face_down ? pzl_reveal_bit(owner) : PZL_REVEAL_ALL;
}

void pzl_reveal_all_board_slots(PzlMatchState* st) {
    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        if (st->board[s].incarnation != 0) {
            st->cards[st->board[s].root_card].reveal_mask = PZL_REVEAL_ALL;
        }
    }
}

void pzl_evolve_slot(PzlMatchState* st, int slot, uint8_t evo_cid) {
    PzlInPlay16* b = &st->board[slot];
    pzl_prune_incarnation_effects(st, b->incarnation, false);
    uint8_t prev_root = b->root_card, old_evo = b->evo_head;
    PzlCardRow8* pr = &st->cards[prev_root];
    pr->zone = PZL_ZONE_ATTACHED_EVO;
    pr->host = (uint8_t)slot;
    pr->prev = PZL_NONE_U8;
    pr->next = old_evo;
    pr->reveal_mask = PZL_REVEAL_ALL;
    if (old_evo != PZL_NONE_U8) {
        st->cards[old_evo].prev = prev_root;
    }
    b->evo_head = prev_root;
    PzlCardRow8* er = &st->cards[evo_cid];
    er->zone = PZL_ZONE_BOARD_ROOT;
    er->host = (uint8_t)slot;
    er->prev = er->next = PZL_NONE_U8;
    er->flags = 0;
    er->reveal_mask = PZL_REVEAL_ALL;
    b->root_card = evo_cid;
    b->turn_entered = st->header.turn;
    b->special_conditions = 0;
    b->ability_used_mask = 0;
    b->flags |= PZL_SLOT_EVOLVED_THIS_TURN;
}

void pzl_attach_card_to_slot(PzlMatchState* st, int slot, uint8_t cid, uint8_t zone) {
    uint8_t old_head = st->board[slot].attach_head;
    PzlCardRow8* r = &st->cards[cid];
    r->zone = zone;
    r->host = (uint8_t)slot;
    r->prev = PZL_NONE_U8;
    r->next = old_head;
    r->flags = 0;
    r->reveal_mask = PZL_REVEAL_ALL;
    if (old_head != PZL_NONE_U8) {
        st->cards[old_head].prev = cid;
    }
    st->board[slot].attach_head = cid;
}

void pzl_detach_card_from_slot(PzlMatchState* st, int slot, uint8_t cid) {
    PzlCardRow8* r = &st->cards[cid];
    uint8_t prev = r->prev, next = r->next;
    if (prev != PZL_NONE_U8) {
        st->cards[prev].next = next;
    } else {
        st->board[slot].attach_head = next;
    }
    if (next != PZL_NONE_U8) {
        st->cards[next].prev = prev;
    }
    r->prev = r->next = r->host = PZL_NONE_U8;
}

uint8_t pzl_next_deck_bottom_group_id(const PzlMatchState* st, uint8_t seat) {
    bool used[32] = {0};
    int piles[2] = {pzl_deck_pile(seat), pzl_prize_pile(seat)};
    for (int p = 0; p < 2; p++) {
        uint8_t cur = st->piles[piles[p]].head;
        while (cur != PZL_NONE_U8) {
            used[st->cards[cur].flags & PZL_BOTTOM_GROUP_ID_MASK] = true;
            cur = st->cards[cur].next;
        }
    }
    for (uint8_t id = 1; id <= PZL_BOTTOM_GROUP_ID_MASK; id++) {
        if (!used[id]) {
            return id;
        }
    }
    return 1;
}

bool pzl_is_ace_spec_locked(const PzlMatchState* st, const PzlMatchSpec* spec, uint8_t seat) {
    if (pzl_has_lasting_effect(st, PZL_EFFECT_ACE_SPEC_LOCK, seat, 0)) {
        return true;
    }
    int base = pzl_active_slot(pzl_opp(seat));
    for (int s = base; s < base + 9; s++) {
        if (st->board[s].incarnation != 0 && pzl_slot_has_tool(st, s)
                && pzl_def_of(spec, st->board[s].root_card)->passive_kind
                    == PZL_PASSIVE_LOCK_OPP_ACE_SPEC_WHILE_TOOL) {
            return true;
        }
    }
    return false;
}

void pzl_clear_slot_to_pile(PzlMatchState* st, int slot, int dst_pile,
        uint8_t dst_zone, uint8_t reveal_mask) {
    pzl_prune_incarnation_effects(st, st->board[slot].incarnation, false);
    uint8_t heads[3] = {
        st->board[slot].root_card, st->board[slot].evo_head, st->board[slot].attach_head
    };
    uint8_t owner = st->board[slot].owner;
    PzlInPlay16 empty = {0, 0, 0, PZL_NONE_U8, PZL_NONE_U8, PZL_NONE_U8, 0, 0, 0, owner, 0, 0};
    st->board[slot] = empty;
    for (int h = 0; h < 3; h++) {
        uint8_t c = heads[h];
        while (c != PZL_NONE_U8) {
            uint8_t next = h == 0 ? PZL_NONE_U8 : st->cards[c].next;
            uint8_t co = st->cards[c].owner;
            int dp = dst_zone == PZL_ZONE_DISCARD ? pzl_discard_pile(co)
                : dst_zone == PZL_ZONE_HAND ? pzl_hand_pile(co)
                : dst_zone == PZL_ZONE_DECK ? pzl_deck_pile(co)
                : dst_pile;
            pzl_push_pile_back(st, dp, c, dst_zone, reveal_mask);
            c = next;
        }
    }
}

void pzl_clear_slot_to_discard(PzlMatchState* st, int slot) {
    pzl_clear_slot_to_pile(st, slot, 0, PZL_ZONE_DISCARD, PZL_REVEAL_ALL);
}

void pzl_rebind_slot_hosts(PzlMatchState* st, int slot) {
    if (st->board[slot].incarnation == 0) {
        return;
    }
    st->cards[st->board[slot].root_card].host = (uint8_t)slot;
    uint8_t cur = st->board[slot].evo_head;
    while (cur != PZL_NONE_U8) {
        st->cards[cur].host = (uint8_t)slot;
        cur = st->cards[cur].next;
    }
    cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        st->cards[cur].host = (uint8_t)slot;
        cur = st->cards[cur].next;
    }
}

void pzl_swap_active_with_bench(PzlMatchState* st, uint8_t seat, int bslot) {
    int act = pzl_active_slot(seat);
    if (st->board[act].incarnation != 0) {
        pzl_prune_incarnation_effects(st, st->board[act].incarnation, true);
        st->board[act].special_conditions = 0;
    }
    PzlInPlay16 tmp = st->board[act];
    st->board[act] = st->board[bslot];
    st->board[bslot] = tmp;
    st->board[act].flags |= PZL_SLOT_MOVED_TO_ACTIVE;
    pzl_rebind_slot_hosts(st, act);
    pzl_rebind_slot_hosts(st, bslot);
}

void pzl_play_stadium(PzlMatchState* st, uint8_t owner, uint8_t cid) {
    uint8_t cur = st->header.stadium_card;
    while (cur != PZL_NONE_U8) {
        uint8_t next = st->cards[cur].next;
        pzl_push_discard(st, st->cards[cur].owner, cur);
        cur = next;
    }
    st->header.flags[0] &= (uint8_t)~PZL_SEAT_FLAG_STADIUM_ABILITY_USED;
    st->header.flags[1] &= (uint8_t)~PZL_SEAT_FLAG_STADIUM_ABILITY_USED;
    st->header.stadium_card = cid;
    st->header.stadium_owner = owner;
    PzlCardRow8* r = &st->cards[cid];
    r->zone = PZL_ZONE_STADIUM;
    r->host = r->prev = r->next = PZL_NONE_U8;
    r->flags = 0;
    r->reveal_mask = PZL_REVEAL_ALL;
}

uint16_t pzl_effective_hp(const PzlMatchState* st, const PzlMatchSpec* spec, int slot) {
    return pzl_def_of(spec, st->board[slot].root_card)->hp;
}

void pzl_add_slot_damage(PzlMatchState* st, const PzlMatchSpec* spec, int slot, uint16_t amt) {
    PzlInPlay16* b = &st->board[slot];
    if (b->incarnation != 0 && b->damage < pzl_effective_hp(st, spec, slot)) {
        b->lethal_prize_reduction = 0;
        b->lethal_attacker = 0;
        b->flags &= (uint8_t)~(PZL_SLOT_KO_BY_ATTACK_DAMAGE
            | PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE | PZL_SLOT_KO_TRIGGER_QUEUED);
    }
    uint32_t sum = (uint32_t)b->damage + amt;
    b->damage = sum > 65535u ? 65535u : (uint16_t)sum;
}

void pzl_reduce_slot_damage(PzlMatchState* st, int slot, uint16_t amt) {
    if (st->board[slot].incarnation == 0) {
        return;
    }
    st->board[slot].damage = st->board[slot].damage > amt
        ? (uint16_t)(st->board[slot].damage - amt) : 0u;
}

void pzl_clear_stale_ko_markers(PzlMatchState* st, const PzlMatchSpec* spec) {
    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        PzlInPlay16* b = &st->board[s];
        if ((b->flags & PZL_SLOT_KO_BY_ATTACK_DAMAGE) != 0
                && (b->incarnation == 0 || b->damage < pzl_effective_hp(st, spec, s))) {
            b->lethal_prize_reduction = 0;
            b->lethal_attacker = 0;
            b->flags &= (uint8_t)~(PZL_SLOT_KO_BY_ATTACK_DAMAGE
                | PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE | PZL_SLOT_KO_TRIGGER_QUEUED);
        }
    }
}

void pzl_apply_special_condition(PzlMatchState* st, int slot, uint8_t cond) {
    PzlInPlay16* b = &st->board[slot];
    if (b->incarnation == 0) {
        return;
    }
    if (cond & PZL_COND_ROTATION_MASK) {
        b->special_conditions &= (uint8_t)~PZL_COND_ROTATION_MASK;
    }
    if (cond & PZL_COND_POISONED) {
        b->special_conditions &= (uint8_t)~PZL_COND_POISON_HEAVY;
    }
    b->special_conditions |= cond;
}

void pzl_attached_energy_pool(const PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, uint8_t pool[PZL_ELEM_COUNT]) {
    memset(pool, 0, PZL_ELEM_COUNT);
    uint8_t cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        if (st->cards[cur].zone == PZL_ZONE_ATTACHED_ENERGY) {
            const PzlCardDef* d = pzl_def_of(spec, cur);
            uint32_t v = (uint32_t)pool[d->energy_provides] + d->energy_amount;
            pool[d->energy_provides] = v > 255u ? 255u : (uint8_t)v;
        }
        cur = st->cards[cur].next;
    }
}

bool pzl_cost_satisfied(const PzlEnergyCost* c, const uint8_t pool[PZL_ELEM_COUNT]) {
    uint32_t sum = 0;
    for (int i = 0; i < PZL_ELEM_COUNT; i++) {
        sum += pool[i];
    }
    if (sum < c->total) {
        return false;
    }
    uint8_t req[PZL_ELEM_COUNT] = {0};
    for (int i = 0; i < 3; i++) {
        if (c->spec_count[i] > 0 && c->spec_elem[i] != PZL_ELEM_COLORLESS) {
            req[c->spec_elem[i]] = (uint8_t)(req[c->spec_elem[i]] + c->spec_count[i]);
        }
    }
    for (int i = 1; i < PZL_ELEM_COUNT; i++) {
        if (pool[i] < req[i]) {
            return false;
        }
    }
    return true;
}

uint8_t pzl_effective_retreat_cost(const PzlMatchState* st, const PzlMatchSpec* spec, int slot) {
    if (st->board[slot].incarnation == 0) {
        return 0;
    }
    const PzlCardDef* root = pzl_def_of(spec, st->board[slot].root_card);
    uint32_t red = root->passive_kind == PZL_PASSIVE_RETREAT_COST_REDUCTION
        ? root->passive_param : 0u;
    uint8_t cur = st->board[slot].attach_head;
    while (cur != PZL_NONE_U8) {
        const PzlCardDef* ad = pzl_def_of(spec, cur);
        if (ad->passive_kind == PZL_PASSIVE_RETREAT_COST_REDUCTION) {
            red += ad->passive_param;
        }
        cur = st->cards[cur].next;
    }
    return red >= root->retreat_cost ? 0 : (uint8_t)(root->retreat_cost - red);
}

bool pzl_stadium_blocks_bench_counters(const PzlMatchState* st, const PzlMatchSpec* spec) {
    return st->header.stadium_card != PZL_NONE_U8
        && pzl_def_of(spec, st->header.stadium_card)->passive_kind
            == PZL_PASSIVE_PREVENT_BENCH_COUNTERS_STADIUM;
}

bool pzl_is_bench_attack_damage_prevented(const PzlMatchState* st, const PzlMatchSpec* spec,
        int target) {
    if (pzl_is_active_slot(target) || st->board[target].incarnation == 0) {
        return false;
    }
    const PzlCardDef* tdef = pzl_def_of(spec, st->board[target].root_card);
    if (tdef->is_tera) {
        return true;
    }
    int base = pzl_active_slot(pzl_slot_owner(target));
    for (int s = base; s < base + 9; s++) {
        if (st->board[s].incarnation == 0
                || (st->cards[st->board[s].root_card].reveal_mask & PZL_REVEAL_PUBLIC) == 0) {
            continue;
        }
        if (pzl_def_of(spec, st->board[s].root_card)->passive_kind
                == PZL_PASSIVE_PREVENT_BENCH_ATTACK_NON_RULE_BOX && !tdef->has_rule_box) {
            return true;
        }
    }
    return false;
}

// Canonical action list helpers
int pzl_action_cmp(const PzlAction* x, const PzlAction* y) {
    if (x->kind != y->kind) {
        return x->kind - y->kind;
    }
    switch (x->kind) {
        case PZL_ACT_SETUP_PLACE_ACTIVE: case PZL_ACT_SETUP_PLACE_BENCH:
        case PZL_ACT_PLAY_BASIC_TO_BENCH: case PZL_ACT_PLAY_TRAINER:
        case PZL_ACT_CHOOSE_CARD_DEF: case PZL_ACT_GUESS_HP:
            return x->a - y->a;
        case PZL_ACT_EVOLVE: case PZL_ACT_ATTACH_ENERGY: case PZL_ACT_ATTACH_TOOL:
            return x->a != y->a ? x->a - y->a : x->slot - y->slot;
        case PZL_ACT_USE_ABILITY: case PZL_ACT_CHOOSE_SLOT:
            return x->slot - y->slot;
        case PZL_ACT_RETREAT: case PZL_ACT_ATTACK:
        case PZL_ACT_CHOOSE_COUNT: case PZL_ACT_CHOOSE_PRIZE_INDEX:
            return x->b - y->b;
        case PZL_ACT_RESOLVE_TRIGGER: case PZL_ACT_RESOLVE_END_EFFECT:
            if (x->slot != y->slot) {
                return x->slot - y->slot;
            }
            return x->a != y->a ? x->a - y->a : x->b - y->b;
        default:
            return 0;
    }
}

bool pzl_action_eq(PzlAction x, PzlAction y) {
    return x.kind == y.kind && x.slot == y.slot && x.a == y.a && x.b == y.b;
}
void pzl_action_push(PzlActionList* list, PzlAction a) {
    if (list->len < PZL_MAX_ACTIONS) {
        list->items[list->len++] = a;
    }
}
void pzl_action_canonicalize(PzlActionList* list) {
    for (int i = 1; i < list->len; i++) {
        PzlAction key = list->items[i];
        int j = i - 1;
        while (j >= 0 && pzl_action_cmp(&list->items[j], &key) > 0) {
            list->items[j + 1] = list->items[j];
            j--;
        }
        list->items[j + 1] = key;
    }
    if (list->len <= 1) {
        return;
    }
    int w = 1;
    for (int r = 1; r < list->len; r++) {
        if (pzl_action_cmp(&list->items[r], &list->items[w - 1]) != 0) {
            list->items[w++] = list->items[r];
        }
    }
    list->len = w;
}
// VM mutual recursion entry points
void pzl_vm_run_loop(PzlMatchState* st, const PzlMatchSpec* spec);
void pzl_vm_finish_or_triggers(PzlMatchState* st, const PzlMatchSpec* spec, uint8_t context);

// VM host, filter, condition, and trigger FIFO helpers
int pzl_find_slot_by_incarnation(const PzlMatchState* st, uint16_t inc) {
    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        if (st->board[s].incarnation != 0 && st->board[s].incarnation == inc) {
            return s;
        }
    }
    return -1;
}

int pzl_vm_source_host(const PzlMatchState* st, uint8_t card) {
    if (card >= st->header.card_count) {
        return -1;
    }
    uint8_t z = st->cards[card].zone;
    if (z == PZL_ZONE_BOARD_ROOT || z == PZL_ZONE_ATTACHED_ENERGY || z == PZL_ZONE_ATTACHED_TOOL) {
        return (int)st->cards[card].host;
    }
    return -1;
}

int pzl_vm_resolve_host_slot(const PzlMatchState* st, const PzlFrame32* frame) {
    if (frame->flags[0] == PZL_TRIGGER_SOURCE_HOST) {
        return pzl_vm_source_host(st, frame->source_card);
    }
    if (frame->flags[0] == PZL_NONE_U8) {
        return -1;
    }
    if (frame->actor_incarnation != 0) {
        return pzl_find_slot_by_incarnation(st, frame->actor_incarnation);
    }
    int s = frame->flags[0];
    return (s < PZL_MAX_BOARD_SLOTS && st->board[s].incarnation != 0) ? s : -1;
}

void pzl_vm_note_hidden_cond(PzlMatchState* st, const PzlCondition* cond) {
    if ((cond->kind == PZL_COND_HAS_ZONE_MATCHING
            && (cond->zone == PZL_PICK_HAND || cond->zone == PZL_PICK_DECK))
            || cond->kind == PZL_COND_CAN_EVOLUTION_SKIP) {
        st->scratch[PZL_SCRATCH_HIDDEN_COND_READ] = 1;
    }
}

void pzl_vm_note_prog_hidden(PzlMatchState* st, const PzlCompiledProgram* prog) {
    for (int i = 0; i < prog->n_preconditions; i++) {
        pzl_vm_note_hidden_cond(st, &prog->preconditions[i]);
    }
    for (int i = 0; i < prog->n_any_preconditions; i++) {
        pzl_vm_note_hidden_cond(st, &prog->any_preconditions[i]);
    }
}

bool pzl_vm_card_matches_filter(const PzlCardDef* d, const PzlCardFilter* f) {
    switch (f->kind) {
    case PZL_CF_ANY: return true;
    case PZL_CF_ANY_CREATURE: return d->supertype == PZL_SUPERTYPE_CREATURE;
    case PZL_CF_BASIC_CREATURE:
        return pzl_is_basic_creature(d) && (f->max_hp == 0 || d->hp <= f->max_hp);
    case PZL_CF_BASIC_CREATURE_OF_ELEMENT:
        return pzl_is_basic_creature(d) && d->element == f->elem;
    case PZL_CF_STAGE_CREATURE:
        return d->supertype == PZL_SUPERTYPE_CREATURE && d->stage == f->stage;
    case PZL_CF_EVOLUTION_CREATURE:
        return d->supertype == PZL_SUPERTYPE_CREATURE
            && (d->stage == PZL_STAGE_STAGE1 || d->stage == PZL_STAGE_STAGE2);
    case PZL_CF_NON_RULE_BOX_CREATURE:
        return d->supertype == PZL_SUPERTYPE_CREATURE && !d->has_rule_box;
    case PZL_CF_NON_RULE_BOX_OR_BASIC_ENERGY:
        return (d->supertype == PZL_SUPERTYPE_CREATURE && !d->has_rule_box)
            || d->energy_kind == PZL_ENERGY_BASIC;
    case PZL_CF_CREATURE_OR_BASIC_ENERGY:
        return d->supertype == PZL_SUPERTYPE_CREATURE || d->energy_kind == PZL_ENERGY_BASIC;
    case PZL_CF_ANY_TRAINER: return d->supertype == PZL_SUPERTYPE_TRAINER;
    case PZL_CF_ITEM: return d->trainer_kind == PZL_TRAINER_ITEM;
    case PZL_CF_SUPPORTER: return d->trainer_kind == PZL_TRAINER_SUPPORTER;
    case PZL_CF_BASIC_ENERGY: return d->energy_kind == PZL_ENERGY_BASIC;
    case PZL_CF_ANY_ENERGY: return d->supertype == PZL_SUPERTYPE_ENERGY;
    default: return false;
    }
}

bool pzl_vm_slot_matches_board_filter(const PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, const PzlBoardFilter* f) {
    if (slot < 0 || slot >= PZL_MAX_BOARD_SLOTS || st->board[slot].incarnation == 0) {
        return false;
    }
    const PzlInPlay16* b = &st->board[slot];
    switch (f->kind) {
    case PZL_BF_ANY: return true;
    case PZL_BF_DAMAGED: return b->damage > 0;
    case PZL_BF_STAGE2: return pzl_def_of(spec, b->root_card)->stage == PZL_STAGE_STAGE2;
    case PZL_BF_HAS_ATTACHED_ENERGY:
        return pzl_find_attached_energy_filtered(st, spec, slot, f->flag != 0) != PZL_NONE_U8;
    default: return false;
    }
}

bool pzl_vm_stage2_can_skip_onto_basic(const PzlMatchSpec* spec,
        const PzlCardDef* basic_def, const PzlCardDef* s2_def) {
    uint16_t s1_species = s2_def->evolves_from_species;
    if (!pzl_is_basic_creature(basic_def) || s2_def->enter_only_via_effect
            || s2_def->supertype != PZL_SUPERTYPE_CREATURE
            || s2_def->stage != PZL_STAGE_STAGE2 || s1_species == 0) {
        return false;
    }
    if (s1_species == basic_def->species_id) {
        return true;
    }
    for (uint16_t i = 0; i < spec->n_defs; i++) {
        const PzlCardDef* d = &spec->defs[i];
        if (d->supertype == PZL_SUPERTYPE_CREATURE && d->stage == PZL_STAGE_STAGE1
                && d->species_id == s1_species
                && d->evolves_from_species == basic_def->species_id) {
            return true;
        }
    }
    return false;
}

bool pzl_vm_slot_has_evolution_skip_target(const PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, int slot) {
    assert(slot >= 0 && slot < PZL_MAX_BOARD_SLOTS);
    const PzlInPlay16* s = &st->board[slot];
    if (s->incarnation == 0 || s->turn_entered >= st->header.turn) {
        return false;
    }
    const PzlCardDef* basic_def = pzl_def_of(spec, s->root_card);
    if (!pzl_is_basic_creature(basic_def)) {
        return false;
    }
    for (uint8_t cur = st->piles[pzl_hand_pile(seat)].head; cur != PZL_NONE_U8;
            cur = st->cards[cur].next) {
        if (pzl_vm_stage2_can_skip_onto_basic(spec, basic_def, pzl_def_of(spec, cur))) {
            return true;
        }
    }
    return false;
}

bool pzl_vm_eval_condition(const PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, int host_slot, uint8_t last_count, uint8_t exclude_hand_card,
        const PzlCondition* c) {
    switch (c->kind) {
    case PZL_COND_DECK_NON_EMPTY:
        return st->piles[pzl_deck_pile(pzl_resolve_seat(seat, c->seat))].len > 0;
    case PZL_COND_HAND_NON_EMPTY:
    case PZL_COND_HAS_HAND_DISCARDABLE: {
        uint8_t target = c->kind == PZL_COND_HAND_NON_EMPTY
            ? pzl_resolve_seat(seat, c->seat) : seat;
        uint8_t avail = st->piles[pzl_hand_pile(target)].len;
        if (exclude_hand_card < st->header.card_count
                && st->cards[exclude_hand_card].zone == PZL_ZONE_HAND
                && st->cards[exclude_hand_card].owner == target && avail > 0) {
            avail--;
        }
        return c->kind == PZL_COND_HAND_NON_EMPTY ? avail > 0 : avail >= c->u8_param;
    }
    case PZL_COND_HAS_BENCH_SPACE:
        return pzl_first_empty_bench_slot(st, pzl_resolve_seat(seat, c->seat)) >= 0;
    case PZL_COND_HAS_BENCH_CREATURE:
        return pzl_bench_count(st, pzl_resolve_seat(seat, c->seat)) > 0;
    case PZL_COND_OWN_PRIZES_EQUAL: return st->piles[pzl_prize_pile(seat)].len == c->u8_param;
    case PZL_COND_OPP_PRIZES_AT_MOST:
        return st->piles[pzl_prize_pile(pzl_opp(seat))].len <= c->u8_param;
    case PZL_COND_MORE_PRIZES_THAN_OPP:
        return st->piles[pzl_prize_pile(seat)].len > st->piles[pzl_prize_pile(pzl_opp(seat))].len;
    case PZL_COND_OPP_KO_LAST_TURN:
        return (st->header.flags[seat] & PZL_SEAT_FLAG_KO_DURING_OPP_LAST) != 0;
    case PZL_COND_HAS_ZONE_MATCHING: {
        int pile = pzl_pick_zone_pile(pzl_resolve_seat(seat, c->seat), c->zone);
        uint8_t matched = 0;
        for (uint8_t cur = st->piles[pile].head; cur != PZL_NONE_U8; cur = st->cards[cur].next) {
            if (cur != exclude_hand_card
                    && pzl_vm_card_matches_filter(pzl_def_of(spec, cur), &c->card_filter)) {
                if (matched < 255u) {
                    matched++;
                }
                if (matched >= c->u8_param) {
                    return true;
                }
            }
        }
        return matched >= c->u8_param;
    }
    case PZL_COND_HAS_BOARD_MATCHING: {
        int base = pzl_active_slot(pzl_resolve_seat(seat, c->seat));
        for (int s = base; s < base + 9; s++) {
            if (pzl_vm_slot_matches_board_filter(st, spec, s, &c->board_filter)) {
                return true;
            }
        }
        return false;
    }
    case PZL_COND_HOST_HAS_ELEMENT:
        return host_slot >= 0 && st->board[host_slot].incarnation != 0
            && pzl_def_of(spec, st->board[host_slot].root_card)->element == c->u8_param;
    case PZL_COND_HOST_HAS_ENERGY: {
        if (host_slot < 0 || st->board[host_slot].incarnation == 0) {
            return false;
        }
        uint8_t pool[PZL_ELEM_COUNT];
        pzl_attached_energy_pool(st, spec, host_slot, pool);
        if (c->u8_param != PZL_ELEM_COLORLESS) {
            return pool[c->u8_param] > 0;
        }
        for (int e = 0; e < PZL_ELEM_COUNT; e++) {
            if (pool[e] > 0) {
                return true;
            }
        }
        return false;
    }
    case PZL_COND_LAST_COUNT_POSITIVE: return last_count > 0;
    case PZL_COND_CAN_EVOLUTION_SKIP: {
        if (st->header.turn <= 2) {
            return false;
        }
        int base = pzl_active_slot(seat);
        for (int s = base; s < base + 9; s++) {
            if (pzl_vm_slot_has_evolution_skip_target(st, spec, seat, s)) {
                return true;
            }
        }
        return false;
    }
    default: return false;
    }
}

bool pzl_vm_eval_program_preconditions(const PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, int host_slot, uint8_t source_card, uint16_t pid) {
    if (source_card == PZL_NONE_U8 && host_slot >= 0 && st->board[host_slot].incarnation != 0) {
        source_card = st->board[host_slot].root_card;
    }
    uint8_t ex = (source_card < st->header.card_count
        && st->cards[source_card].zone == PZL_ZONE_HAND) ? source_card : PZL_NONE_U8;
    const PzlCompiledProgram* prog = pzl_prog(spec, pid);
    for (int i = 0; i < prog->n_preconditions; i++) {
        if (!pzl_vm_eval_condition(st, spec, seat, host_slot, 0, ex, &prog->preconditions[i])) {
            return false;
        }
    }
    if (prog->n_any_preconditions == 0) {
        return true;
    }
    for (int i = 0; i < prog->n_any_preconditions; i++) {
        if (pzl_vm_eval_condition(st, spec, seat, host_slot, 0, ex, &prog->any_preconditions[i])) {
            return true;
        }
    }
    return false;
}

void pzl_vm_advance_pc(PzlMatchState* st) {
    PzlFrame32* top = pzl_top_frame_mut(st);
    assert(top != NULL);
    if (top->pc < 0xFFFFu) {
        top->pc++;
    }
    top->stage = 0;
}

void pzl_vm_set_pc(PzlMatchState* st, uint16_t target_pc) {
    PzlFrame32* top = pzl_top_frame_mut(st);
    assert(top != NULL);
    top->pc = target_pc;
    top->stage = 0;
}

void pzl_vm_prompt(PzlMatchState* st, uint8_t actor, uint8_t prompt, uint8_t stage) {
    PzlFrame32* top = pzl_top_frame_mut(st);
    assert(top != NULL);
    top->stage = stage;
    pzl_await_prompt(st, actor, prompt);
}

void pzl_vm_await_chance(PzlMatchState* st, uint8_t kind, uint16_t outcomes, uint8_t stage) {
    PzlFrame32* top = pzl_top_frame_mut(st);
    assert(top != NULL);
    top->stage = stage;
    pzl_await_chance(st, kind, outcomes);
}

void pzl_vm_set_opp_hand_reveal(PzlMatchState* st, uint8_t actor, bool active) {
    uint8_t actor_bit = pzl_reveal_bit(actor);
    for (uint8_t cur = st->piles[pzl_hand_pile(pzl_opp(actor))].head; cur != PZL_NONE_U8;
            cur = st->cards[cur].next) {
        PzlCardRow8* row = &st->cards[cur];
        if (active && (row->reveal_mask & (actor_bit | PZL_REVEAL_PUBLIC)) == 0) {
            row->reveal_mask |= (uint8_t)(actor_bit | PZL_REVEAL_TEMPORARY);
        } else if (!active && (row->reveal_mask & PZL_REVEAL_TEMPORARY) != 0) {
            row->reveal_mask &= (uint8_t)~(actor_bit | PZL_REVEAL_TEMPORARY);
        }
    }
}

bool pzl_vm_effect_blocked(const PzlMatchState* st, int slot) {
    const PzlFrame32* f = pzl_top_frame(st);
    assert(f != NULL);
    if (slot < 0 || slot >= PZL_MAX_BOARD_SLOTS || st->board[slot].incarnation == 0
            || pzl_slot_owner(slot) == f->actor_seat || f->flags[7] == 0) {
        return false;
    }
    return pzl_has_lasting_effect(st, PZL_EFFECT_PREVENT_DAMAGE_AND_EFFECTS_HOST,
        pzl_slot_owner(slot), st->board[slot].incarnation);
}

void pzl_vm_push_program(PzlMatchState* st, const PzlMatchSpec* spec,
        uint16_t pid, uint8_t actor, uint8_t host_slot, uint8_t selected_slot,
        uint16_t actor_incarnation, uint8_t source_card, uint8_t context) {
    PzlFrame32 f = {pid, 0, actor_incarnation, pzl_prog(spec, pid)->max_fuel, {0},
        actor, source_card, PZL_RESUME_VM_EXEC, 0, {host_slot, selected_slot, 0, context}};
    pzl_push_frame(st, f);
}

void pzl_vm_start_program(PzlMatchState* st, const PzlMatchSpec* spec,
        uint16_t pid, uint8_t actor, uint8_t host_slot, uint8_t selected_slot,
        uint16_t actor_incarnation, uint8_t source_card, uint8_t context) {
    pzl_vm_note_prog_hidden(st, pzl_prog(spec, pid));
    pzl_vm_push_program(st, spec, pid, actor, host_slot, selected_slot,
        actor_incarnation, source_card, context);
    pzl_vm_run_loop(st, spec);
}

void pzl_vm_run_next(PzlMatchState* st, const PzlMatchSpec* spec) {
    pzl_vm_advance_pc(st);
    pzl_vm_run_loop(st, spec);
}

void pzl_push_act(PzlActionList* list, uint8_t kind, uint8_t slot, uint16_t a, uint8_t b) {
    PzlAction act = {kind, slot, a, b};
    pzl_action_push(list, act);
}

int pzl_vm_emit_op_slots(const PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t actor, const PzlInstr* ins, uint8_t stage, PzlActionList* list) {
    if (ins->op == PZL_OP_MOVE_DAMAGE_COUNTERS && stage != 1 && stage != 2) {
        return 0;
    }
    if (ins->op == PZL_OP_PICK_FROM_ZONE && (ins->f != PZL_DEST_SPLIT_HAND_AND_ATTACH
            || st->piles[pzl_reveal_pile(actor)].head == PZL_NONE_U8)) {
        return 0;
    }
    uint8_t tseat = pzl_opp(actor);
    if (ins->op == PZL_OP_CHOOSE_BOARD_SLOT || ins->op == PZL_OP_SWITCH_ACTIVE) {
        tseat = pzl_resolve_seat(actor, ins->a);
    } else if (ins->op == PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2
            || ins->op == PZL_OP_PICK_FROM_ZONE
            || (ins->op == PZL_OP_MOVE_DAMAGE_COUNTERS && stage == 1)) {
        tseat = actor;
    }
    int lo = pzl_active_slot(tseat);
    int hi = lo + 9;
    if (ins->op == PZL_OP_DISTRIBUTE_BENCH_COUNTERS || ins->op == PZL_OP_SWITCH_ACTIVE) {
        lo++;
        hi = lo + st->header.bench_limit[tseat];
    }
    int found = 0;
    for (int s = lo; s < hi; s++) {
        bool ok = st->board[s].incarnation != 0;
        if (ok && ins->op == PZL_OP_CHOOSE_BOARD_SLOT) {
            ok = pzl_vm_slot_matches_board_filter(st, spec, s, &ins->bf);
        } else if (ok && ins->op == PZL_OP_MOVE_DAMAGE_COUNTERS && stage == 1) {
            ok = st->board[s].damage >= 10;
        } else if (ok && ins->op == PZL_OP_DISCARD_OPP_ENERGY) {
            ok = !pzl_vm_effect_blocked(st, s)
                && pzl_find_attached_energy_filtered(st, spec, s, ins->a != 0) != PZL_NONE_U8;
        } else if (ok && ins->op == PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2) {
            ok = pzl_vm_slot_has_evolution_skip_target(st, spec, actor, s);
        }
        if (!ok) {
            continue;
        }
        found++;
        if (!list) {
            return 1;
        }
        pzl_push_act(list, PZL_ACT_CHOOSE_SLOT, (uint8_t)s, 0, 0);
    }
    return found;
}

// Deferred trigger FIFO queue in scratch[128]
int pzl_vm_deferred_trigger_len(const PzlMatchState* st) {
    return (int)st->scratch[PZL_SCRATCH_TRIGGER_LEN];
}

void pzl_vm_queue_card_trigger(PzlMatchState* st, uint8_t actor, uint8_t slot,
        uint8_t card, uint16_t incarnation) {
    int len = pzl_vm_deferred_trigger_len(st);
    if (len >= PZL_MAX_DEFERRED_TRIGGERS) {
        st->scratch[PZL_SCRATCH_LIMIT_CODE] = PZL_LIMIT_TRIGGERS;
        return;
    }
    int base = 4 + len * PZL_DEFERRED_ENTRY_BYTES;
    st->scratch[base + 0] = actor;
    st->scratch[base + 1] = slot;
    st->scratch[base + 2] = card;
    st->scratch[base + 3] = (uint8_t)(incarnation & 0xFFu);
    st->scratch[base + 4] = (uint8_t)(incarnation >> 8);
    st->scratch[PZL_SCRATCH_TRIGGER_LEN] = (uint8_t)(len + 1);
}

int pzl_vm_simultaneous_trigger_count(const PzlMatchState* st) {
    int len = pzl_vm_deferred_trigger_len(st);
    int count = 1;
    for (int i = 1; i < len; i++) {
        if ((st->scratch[4 + i * PZL_DEFERRED_ENTRY_BYTES] & 0x80u) == 0u) {
            break;
        }
        count++;
    }
    return count;
}

PzlAction pzl_trigger_choice(const PzlMatchState* st, const PzlMatchSpec* spec, int index) {
    const uint8_t* row = &st->scratch[4 + index * PZL_DEFERRED_ENTRY_BYTES];
    uint8_t card = row[2];
    int host = pzl_vm_source_host(st, card);
    int subj = pzl_find_slot_by_incarnation(st, pzl_read_u16_le(&row[3]));
    PzlAction act = {PZL_ACT_RESOLVE_TRIGGER, host >= 0 ? (uint8_t)host : row[1],
        spec->card_to_def[card], subj >= 0 ? (uint8_t)subj : (uint8_t)PZL_NONE_U8};
    return act;
}

void pzl_vm_collect_trigger_choices(const PzlMatchState* st, const PzlMatchSpec* spec,
        PzlActionList* list) {
    int count = pzl_vm_simultaneous_trigger_count(st);
    for (int i = 0; i < count; i++) {
        pzl_action_push(list, pzl_trigger_choice(st, spec, i));
    }
}

void pzl_vm_resolve_trigger_choice(PzlMatchState* st, const PzlMatchSpec* spec, PzlAction action) {
    int count = pzl_vm_simultaneous_trigger_count(st);
    int pos = -1;
    for (int i = 0; i < count; i++) {
        if (pzl_action_eq(pzl_trigger_choice(st, spec, i), action)) {
            pos = i;
            break;
        }
    }
    assert(pos >= 0);
    if (pos > 0) {
        uint8_t chosen[PZL_DEFERRED_ENTRY_BYTES];
        memcpy(chosen, &st->scratch[4 + pos * PZL_DEFERRED_ENTRY_BYTES], PZL_DEFERRED_ENTRY_BYTES);
        memmove(&st->scratch[4 + PZL_DEFERRED_ENTRY_BYTES], &st->scratch[4],
            (size_t)(pos * PZL_DEFERRED_ENTRY_BYTES));
        memcpy(&st->scratch[4], chosen, PZL_DEFERRED_ENTRY_BYTES);
    }
    st->scratch[4] &= 1u;
    st->scratch[4 + PZL_DEFERRED_ENTRY_BYTES] &= 1u;
    PzlFrame32 frame = pzl_pop_frame(st);
    pzl_vm_finish_or_triggers(st, spec, pzl_vm_ctx(frame.flags[3]));
}

void pzl_vm_queue_hand_trigger(PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, uint8_t card, uint8_t trig_kind) {
    if (trig_kind != PZL_TRIG_NONE && pzl_def_of(spec, card)->trigger.kind == trig_kind) {
        pzl_vm_queue_card_trigger(
            st, pzl_slot_owner(slot), (uint8_t)slot, card, st->board[slot].incarnation);
    }
}

void pzl_vm_switch_in_play(PzlMatchState* st, uint8_t seat, int bench_slot) {
    pzl_swap_active_with_bench(st, seat, bench_slot);
}

void pzl_vm_bench_from_zone(PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, uint8_t card, uint8_t src_zone) {
    pzl_place_basic_on_slot(st, slot, card, false);
    if (src_zone == PZL_PICK_HAND) {
        pzl_vm_queue_hand_trigger(st, spec, slot, card, PZL_TRIG_ON_BENCH_FROM_HAND);
    }
    if (st->header.turn == 0 || pzl_slot_owner(slot) != st->header.active_seat
            || st->header.stadium_card == PZL_NONE_U8) {
        return;
    }
    const PzlCardDef* stad_def = pzl_def_of(spec, st->header.stadium_card);
    const PzlCardDef* card_def = pzl_def_of(spec, card);
    if (stad_def->trigger.kind == PZL_TRIG_ON_BASIC_NON_DARKNESS_BENCHED_DURING_TURN
            && pzl_is_basic_creature(card_def) && card_def->element != PZL_ELEM_DARKNESS) {
        pzl_vm_queue_card_trigger(st, (uint8_t)(st->header.stadium_owner & 1u),
            (uint8_t)slot, st->header.stadium_card, st->board[slot].incarnation);
    }
}

void pzl_vm_attach_energy_from_zone(PzlMatchState* st, const PzlMatchSpec* spec,
        int slot, uint8_t card, uint8_t src_zone) {
    pzl_attach_card_to_slot(st, slot, card, PZL_ZONE_ATTACHED_ENERGY);
    if (src_zone != PZL_PICK_HAND) {
        return;
    }
    int first = pzl_vm_deferred_trigger_len(st);
    pzl_vm_queue_hand_trigger(st, spec, slot, card, PZL_TRIG_ON_ATTACH_FROM_HAND);
    int len = pzl_vm_deferred_trigger_len(st);
    for (int index = first + 1; index < len; index++) {
        st->scratch[4 + index * PZL_DEFERRED_ENTRY_BYTES] |= 0x80u;
    }
}

// PickFromZone helpers
uint8_t pzl_vm_pick_dest_capacity(const PzlMatchState* st, uint8_t actor,
        uint8_t selected_slot, uint8_t dest) {
    switch (dest) {
    case PZL_DEST_ACTOR_HAND:
    case PZL_DEST_ACTOR_DECK:
    case PZL_DEST_ACTOR_DISCARD:
    case PZL_DEST_ZONE_OWNER_DISCARD: return 255u;
    case PZL_DEST_ACTOR_BENCH: {
        int diff = st->header.bench_limit[actor] - pzl_bench_count(st, actor);
        return diff > 0 ? (uint8_t)diff : 0u;
    }
    case PZL_DEST_ATTACH_TO_SELECTED_SLOT:
        return (selected_slot != PZL_NONE_U8 && st->board[selected_slot].incarnation != 0)
            ? 255u : 0u;
    case PZL_DEST_SPLIT_HAND_AND_ATTACH: return pzl_seat_has_occupied_slot(st, actor) ? 255u : 1u;
    default: return 0u;
    }
}

bool pzl_vm_pick_card_has_dest(uint8_t dest, const PzlCardDef* d) {
    return dest != PZL_DEST_ACTOR_BENCH
        || (pzl_is_basic_creature(d) && !d->enter_only_via_effect);
}

void pzl_vm_finish_or_continue_pick(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t actor, uint8_t zone_owner, uint8_t src, uint8_t dest,
        uint8_t picked, uint8_t eff_max) {
    int src_pile = pzl_pick_zone_pile(pzl_resolve_seat(actor, zone_owner), src);
    const PzlFrame32* f = pzl_top_frame(st);
    assert(f != NULL);
    bool has_dest = pzl_vm_pick_dest_capacity(st, actor, f->flags[1], dest) > 0;
    if (picked < eff_max && has_dest && st->piles[src_pile].len > 0) {
        pzl_vm_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_CARD_DEF, 1);
    } else {
        pzl_top_frame_mut(st)->flags[2] = picked;
        pzl_vm_run_next(st, spec);
    }
}

// Combat, knockouts, promotions, and turn lifecycle
void pzl_finish_attack_to_checkup(PzlMatchState* st) {
    st->scratch[PZL_SCRATCH_SECOND_STATE] = 0;
    st->scratch[PZL_SCRATCH_SECOND_INC_LO] = 0;
    st->scratch[PZL_SCRATCH_SECOND_INC_HI] = 0;
    st->header.checkup_stage = 0;
    st->header.phase = PZL_PHASE_CHECKUP;
}

void pzl_advance_to_next_turn(PzlMatchState* st) {
    st->scratch[PZL_SCRATCH_SECOND_STATE] = 0;
    st->scratch[PZL_SCRATCH_SECOND_INC_LO] = 0;
    st->scratch[PZL_SCRATCH_SECOND_INC_HI] = 0;
    uint8_t ending = st->header.active_seat;
    uint8_t next = pzl_opp(ending);
    bool opp_kod = (st->header.flags[next] & PZL_SEAT_FLAG_KO_BY_OPP_THIS_TURN) != 0;
    st->header.flags[next] &= (uint8_t)~(PZL_SEAT_FLAG_KO_BY_OPP_THIS_TURN
        | PZL_SEAT_FLAG_KO_DURING_OPP_LAST);
    if (opp_kod) {
        st->header.flags[next] |= PZL_SEAT_FLAG_KO_DURING_OPP_LAST;
    }
    st->header.ko_by_attack[ending] = 0;
    st->ko_traits[ending] = 0;
    st->ko_attack_traits[ending] = 0;
    st->header.flags[ending] &= (uint8_t)~(PZL_SEAT_FLAG_KO_BY_OPP_THIS_TURN
        | PZL_SEAT_FLAG_KO_DURING_OPP_LAST);
    if (st->header.turn_limit > 0 && st->header.turn >= st->header.turn_limit) {
        pzl_set_terminal(st, PZL_OUTCOME_DRAW);
        return;
    }
    for (int i = 0; i < 4; i++) {
        st->piles[i].flags = 0;
    }
    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        st->board[s].flags &= (uint8_t)~(PZL_SLOT_CANT_EVOLVE_THIS_TURN
            | PZL_SLOT_EVOLVED_THIS_TURN | PZL_SLOT_MOVED_TO_ACTIVE);
    }
    st->header.turn++;
    st->header.active_seat = next;
    st->header.chooser = next;
    st->header.phase = PZL_PHASE_TURN_START_DRAW;
}

void pzl_continue_promotions(PzlMatchState* st, const PzlMatchSpec* spec) {
    const PzlFrame32* top = pzl_top_frame(st);
    uint8_t first = top ? top->flags[0] : st->header.active_seat;
    uint8_t second = pzl_opp(first);
    if (st->header.pending_promote_mask & (1u << first)) {
        pzl_await_prompt(st, first, PZL_PROMPT_PROMOTE_BENCHED);
    } else if (st->header.pending_promote_mask & (1u << second)) {
        pzl_await_prompt(st, second, PZL_PROMPT_PROMOTE_BENCHED);
    } else {
        PzlFrame32 f = pzl_pop_frame(st);
        if (f.resume_tag == PZL_RESUME_AFTER_ATTACK) {
            pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_ATTACK);
        } else if (f.resume_tag == PZL_RESUME_AFTER_CHECKUP_PROMOTE) {
            pzl_advance_to_next_turn(st);
        } else if (f.resume_tag == PZL_RESUME_AFTER_MAIN_PROMOTE) {
            pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_MAIN);
        } else {
            st->header.checkup_stage = 0;
            st->header.phase = PZL_PHASE_CHECKUP;
        }
    }
}

bool pzl_resolve_victory_or_promotions(PzlMatchState* st, const PzlMatchSpec* spec,
        int window, uint8_t resume_tag, const bool prize_wins[2]) {
    bool no_board[2] = {
        st->board[pzl_active_slot(0)].incarnation == 0 && pzl_bench_count(st, 0) == 0,
        st->board[pzl_active_slot(1)].incarnation == 0 && pzl_bench_count(st, 1) == 0
    };
    int p0_wins = (int)prize_wins[0] + (int)no_board[1];
    int p1_wins = (int)prize_wins[1] + (int)no_board[0];
    if (p0_wins > 0 || p1_wins > 0) {
        uint8_t out = p0_wins > p1_wins ? PZL_OUTCOME_P0
            : p1_wins > p0_wins ? PZL_OUTCOME_P1
            : (st->header.turn_limit == 0 ? PZL_OUTCOME_SUDDEN_DEATH : PZL_OUTCOME_DRAW);
        pzl_set_terminal(st, out);
        return true;
    }
    uint8_t mask = 0;
    for (uint8_t s = 0; s < 2; s++) {
        if (st->board[pzl_active_slot(s)].incarnation == 0 && pzl_bench_count(st, s) > 0) {
            mask |= (uint8_t)(1u << s);
        }
    }
    if (mask == 0) {
        return false;
    }
    uint8_t first = (window == PZL_KO_MAIN)
        ? st->header.active_seat : pzl_opp(st->header.active_seat);
    st->header.pending_promote_mask = mask;
    PzlFrame32 f = {0, 0, 0, 0, {0}, first, 0, resume_tag, 0, {first}};
    pzl_push_frame(st, f);
    pzl_continue_promotions(st, spec);
    return true;
}

bool pzl_resolve_knockouts(PzlMatchState* st, const PzlMatchSpec* spec,
        int window, uint8_t resume_tag) {
    uint8_t ko_slots[18];
    uint8_t ko_owners[18];
    uint8_t ko_prizes[18];
    int ko_len = 0;
    bool attack_ko[2] = {false, false};
    uint32_t attack_ko_traits[2] = {0, 0};

    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        if (st->board[s].incarnation == 0) {
            continue;
        }
        const PzlCardDef* def = pzl_def_of(spec, st->board[s].root_card);
        if (st->board[s].damage >= pzl_effective_hp(st, spec, s)
                || (st->board[s].flags & PZL_SLOT_EFFECT_KO)) {
            uint8_t owner = pzl_slot_owner(s);
            ko_slots[ko_len] = (uint8_t)s;
            ko_owners[ko_len] = owner;
            if (window != PZL_KO_CHECKUP && owner == pzl_opp(st->header.active_seat)
                    && (st->board[s].flags & PZL_SLOT_KO_BY_ATTACK_DAMAGE)) {
                attack_ko[owner] = true;
                attack_ko_traits[owner] |= def->trait_mask;
            }
            uint8_t pz = def->prize_value;
            ko_prizes[ko_len++] = st->board[s].lethal_prize_reduction < pz
                ? (uint8_t)(pz - st->board[s].lethal_prize_reduction) : 0;
        }
    }
    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        st->board[s].lethal_prize_reduction = 0;
        st->board[s].lethal_attacker = 0;
        st->board[s].flags &= (uint8_t)~(PZL_SLOT_KO_TRIGGER_QUEUED
            | PZL_SLOT_KO_BY_ATTACK_DAMAGE | PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE);
    }
    if (ko_len == 0) {
        return false;
    }

    uint8_t active = st->header.active_seat;
    for (int i = 0; i < ko_len; i++) {
        int slot = ko_slots[i];
        uint8_t owner = ko_owners[i];
        if (window != PZL_KO_CHECKUP && owner == pzl_opp(active)) {
            st->header.flags[owner] |= PZL_SEAT_FLAG_KO_BY_OPP_THIS_TURN;
            if (attack_ko[owner]) {
                st->header.ko_by_attack[owner] = 1;
            }
            st->ko_attack_traits[owner] |= attack_ko_traits[owner];
            st->ko_traits[owner] |= pzl_def_of(spec, st->board[slot].root_card)->trait_mask;
        }
        pzl_clear_slot_to_discard(st, slot);
    }
    for (int i = 0; i < ko_len; i++) {
        uint8_t opp = pzl_opp(ko_owners[i]);
        int pz_pile = pzl_prize_pile(opp);
        int take = ko_prizes[i] < st->piles[pz_pile].len
            ? ko_prizes[i] : st->piles[pz_pile].len;
        for (int k = 0; k < take; k++) {
            uint8_t pcid = pzl_pop_pile_front(st, pz_pile);
            if (pcid != PZL_NONE_U8) {
                pzl_on_private_group_pop(st, pz_pile, pcid);
                uint8_t vis = (uint8_t)(st->cards[pcid].reveal_mask | pzl_reveal_bit(opp));
                pzl_push_pile_back(st, pzl_hand_pile(opp), pcid, PZL_ZONE_HAND, vis);
            }
        }
    }
    bool prize_wins[2] = {
        st->piles[pzl_prize_pile(0)].len == 0,
        st->piles[pzl_prize_pile(1)].len == 0
    };
    return pzl_resolve_victory_or_promotions(st, spec, window, resume_tag, prize_wins);
}

void pzl_finish_checkpoint(PzlMatchState* st, const PzlMatchSpec* spec, bool is_attack) {
    int win = is_attack ? PZL_KO_ATTACK : PZL_KO_MAIN;
    uint8_t tag = is_attack ? PZL_RESUME_AFTER_ATTACK : PZL_RESUME_AFTER_MAIN_PROMOTE;
    bool no_prize[2] = {false, false};
    if (pzl_resolve_knockouts(st, spec, win, tag)
            || pzl_resolve_victory_or_promotions(st, spec, win, tag, no_prize)) {
        return;
    }
    if (is_attack) {
        pzl_finish_attack_to_checkup(st);
    } else {
        st->header.phase = PZL_PHASE_MAIN;
        st->header.chooser = st->header.active_seat;
        st->header.prompt_kind = PZL_PROMPT_MAIN_ACTION;
    }
}

void pzl_deal_attack_damage(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t actor, int target, uint16_t base) {
    int source = pzl_active_slot(actor);
    const PzlFrame32* top = pzl_top_frame(st);
    if (top && top->resume_tag == PZL_RESUME_VM_EXEC && top->flags[7] != 0) {
        source = pzl_vm_resolve_host_slot(st, top);
        if (source < 0) {
            return;
        }
    }
    if (base == 0 || st->board[source].incarnation == 0 || st->board[target].incarnation == 0
            || pzl_is_bench_attack_damage_prevented(st, spec, target)) {
        return;
    }
    const PzlCardDef* atk = pzl_def_of(spec, st->board[source].root_card);
    const PzlCardDef* def = pzl_def_of(spec, st->board[target].root_card);
    uint16_t dmg = base;
    if (pzl_is_active_slot(target)) {
        if (def->weakness == atk->element && def->weakness != PZL_ELEM_NONE) {
            uint32_t d2 = (uint32_t)dmg * 2u;
            dmg = d2 > 65535u ? 65535u : (uint16_t)d2;
        }
        if (def->resistance == atk->element && def->resistance != PZL_ELEM_NONE) {
            dmg = dmg > 30u ? (uint16_t)(dmg - 30u) : 0u;
        }
    }
    if (dmg == 0) {
        return;
    }
    uint16_t hp = pzl_effective_hp(st, spec, target);
    uint16_t prior = st->board[target].damage;
    uint32_t sum = (uint32_t)prior + dmg;
    st->board[target].damage = sum > 65535u ? 65535u : (uint16_t)sum;
    if (prior < hp && (st->board[target].flags & PZL_SLOT_EFFECT_KO) == 0) {
        st->board[target].lethal_prize_reduction = 0;
        if (st->board[target].damage >= hp) {
            st->board[target].lethal_attacker = st->board[source].incarnation;
            st->board[target].flags |= PZL_SLOT_KO_BY_ATTACK_DAMAGE;
            if (atk->is_tera) {
                st->board[target].flags |= PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE;
            } else {
                st->board[target].flags &= (uint8_t)~PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE;
            }
        } else {
            st->board[target].lethal_attacker = 0;
            st->board[target].flags &= (uint8_t)~(PZL_SLOT_KO_TRIGGER_QUEUED
                | PZL_SLOT_KO_BY_ATTACK_DAMAGE | PZL_SLOT_KO_BY_TERA_ATTACK_DAMAGE);
        }
    }
    if (!pzl_is_active_slot(target) || pzl_slot_owner(source) == pzl_slot_owner(target)) {
        return;
    }
    uint16_t atk_inc = st->board[source].incarnation;
    uint8_t owner = pzl_slot_owner(target);
    uint8_t root = st->board[target].root_card;
    if (pzl_def_of(spec, root)->trigger.kind == PZL_TRIG_ON_ACTIVE_DAMAGED_BY_OPP_ATTACK) {
        pzl_vm_queue_card_trigger(st, owner, (uint8_t)target, root, atk_inc);
    }
    for (uint8_t cur = st->board[target].attach_head; cur != PZL_NONE_U8;
            cur = st->cards[cur].next) {
        uint8_t z = st->cards[cur].zone;
        if ((z == PZL_ZONE_ATTACHED_ENERGY || z == PZL_ZONE_ATTACHED_TOOL)
                && pzl_def_of(spec, cur)->trigger.kind
                    == PZL_TRIG_ON_ACTIVE_DAMAGED_BY_OPP_ATTACK) {
            pzl_vm_queue_card_trigger(st, owner, (uint8_t)target, cur, atk_inc);
        }
    }
}

// VM execution loop, prompts, and chance handling
bool pzl_vm_schedule_next(PzlMatchState* st, const PzlMatchSpec* spec, uint8_t context) {
    const PzlFrame32* top = pzl_top_frame(st);
    if (top && top->resume_tag == PZL_RESUME_VM_EXEC) {
        return true;
    }
    if (st->header.frame_len == 0) {
        pzl_commit_resolving_trainer(st);
    }
    while (pzl_vm_deferred_trigger_len(st) > 0) {
        if (pzl_vm_simultaneous_trigger_count(st) > 1) {
            PzlFrame32 f = {0, 0, 0, 0, {0}, 0, 0, PZL_RESUME_TRIGGER_ORDER, 0, {0, 0, 0, context}};
            pzl_push_frame(st, f);
            pzl_await_prompt(st, st->header.active_seat, PZL_PROMPT_CHOOSE_TRIGGER);
            return false;
        }
        int len = pzl_vm_deferred_trigger_len(st);
        uint8_t actor_seat = (uint8_t)(st->scratch[4] & 1u);
        uint8_t host_slot = st->scratch[5];
        uint8_t source_card = st->scratch[6];
        uint16_t host_inc = pzl_read_u16_le(&st->scratch[7]);
        int end = 4 + len * PZL_DEFERRED_ENTRY_BYTES;
        int tail = end - 4 - PZL_DEFERRED_ENTRY_BYTES;
        if (tail > 0) {
            memmove(&st->scratch[4], &st->scratch[4 + PZL_DEFERRED_ENTRY_BYTES], (size_t)tail);
        }
        memset(&st->scratch[end - PZL_DEFERRED_ENTRY_BYTES], 0, PZL_DEFERRED_ENTRY_BYTES);
        st->scratch[PZL_SCRATCH_TRIGGER_LEN] = (uint8_t)(len - 1);

        const PzlTriggerDef* def = &pzl_def_of(spec, source_card)->trigger;
        assert(def->kind != PZL_TRIG_NONE && spec->programs != NULL
            && def->program_id < spec->n_programs);
        if (def->named_group_bit != PZL_NONE_U8
                && (st->ability_group_used[actor_seat] & (1u << def->named_group_bit)) != 0u) {
            continue;
        }
        bool dmg_trig = def->kind == PZL_TRIG_ON_ACTIVE_DAMAGED_BY_OPP_ATTACK;
        int subj = pzl_find_slot_by_incarnation(st, host_inc);
        int host_opt = dmg_trig ? pzl_vm_source_host(st, source_card)
            : host_inc != 0 ? subj : host_slot != PZL_NONE_U8 ? (int)host_slot : -1;
        if (!dmg_trig && host_opt < 0 && host_inc != 0) {
            continue;
        }
        uint8_t res_slot = dmg_trig ? PZL_TRIGGER_SOURCE_HOST
            : (host_opt >= 0 ? (uint8_t)host_opt : PZL_NONE_U8);
        uint8_t sel_slot = dmg_trig ? (subj >= 0 ? (uint8_t)subj : PZL_NONE_U8) : res_slot;

        pzl_vm_note_prog_hidden(st, &spec->programs[def->program_id]);
        if (!pzl_vm_eval_program_preconditions(st, spec, actor_seat, host_opt,
                source_card, def->program_id)) {
            continue;
        }
        if (def->optional) {
            PzlFrame32 f = {def->program_id, 0, host_inc, 0, {0}, actor_seat, source_card,
                PZL_RESUME_VM_CONFIRM_TRIGGER, 0,
                {res_slot, sel_slot, def->named_group_bit, context}};
            pzl_push_frame(st, f);
            pzl_await_prompt(st, actor_seat, PZL_PROMPT_VM_CONFIRM_TRIGGER);
            return false;
        }
        if (def->named_group_bit != PZL_NONE_U8) {
            st->ability_group_used[actor_seat] |= (1u << def->named_group_bit);
        }
        pzl_vm_push_program(st, spec, def->program_id, actor_seat,
            res_slot, sel_slot, host_inc, source_card, context);
        return true;
    }
    if (context == PZL_VM_CTX_MAIN) {
        pzl_finish_checkpoint(st, spec, false);
        if (st->header.phase == PZL_PHASE_MAIN && st->header.end_turn_after_effect) {
            st->header.end_turn_after_effect = 0;
            st->header.prompt_kind = PZL_PROMPT_NONE;
            pzl_finish_attack_to_checkup(st);
        }
    } else if (context == PZL_VM_CTX_ATTACK) {
        pzl_finish_checkpoint(st, spec, true);
    }
    return false;
}

void pzl_vm_finish_or_triggers(PzlMatchState* st, const PzlMatchSpec* spec, uint8_t context) {
    if (pzl_vm_schedule_next(st, spec, context)) {
        pzl_vm_run_loop(st, spec);
    }
}

void pzl_vm_run_loop(PzlMatchState* st, const PzlMatchSpec* spec) {
    int steps_left = PZL_MAX_TOTAL_VM_STEPS;
    for (;;) {
        const PzlFrame32* top_ptr = pzl_top_frame(st);
        if (!top_ptr || top_ptr->resume_tag != PZL_RESUME_VM_EXEC
                || st->scratch[PZL_SCRATCH_LIMIT_CODE] != 0) {
            return;
        }
        if (steps_left-- == 0) {
            st->scratch[PZL_SCRATCH_LIMIT_CODE] = PZL_LIMIT_VM_STEPS;
            return;
        }
        pzl_clear_stale_ko_markers(st, spec);

        PzlFrame32* top = pzl_top_frame_mut(st);
        if (top->stage == 0) {
            assert(top->fuel > 0);
            top->fuel--;
            top->flags[4] = 0;
            top->flags[5] = 0;
            top->flags[6] = 0;
            memset(top->regs, 0, sizeof(top->regs));
        }
        PzlFrame32 frame = *top;
        const PzlCompiledProgram* prog = pzl_prog(spec, frame.program_id);
        assert(frame.pc < prog->n_instrs);
        const PzlInstr* ins = &prog->instrs[frame.pc];
        top->flags[3] &= (uint8_t)~(PZL_VM_RECENT_DISCARD | PZL_VM_DISCARD_OPP);

        uint8_t actor = frame.actor_seat;
        int host_slot = pzl_vm_resolve_host_slot(st, &frame);
        uint8_t selected_slot = frame.flags[1];
        uint8_t context = pzl_vm_ctx(frame.flags[3]);

        switch (ins->op) {
        case PZL_OP_HALT: {
            PzlFrame32 done = pzl_pop_frame(st);
            const PzlFrame32* next_top = pzl_top_frame(st);
            if (done.flags[7] != 0 && !(next_top && next_top->flags[7] != 0)) {
                int host = pzl_vm_resolve_host_slot(st, &done);
                for (uint8_t owner = 0; owner < 2; owner++) {
                    int pile = pzl_discard_pile(owner);
                    for (uint8_t card = st->piles[pile].head, next; card != PZL_NONE_U8;
                            card = next) {
                        next = st->cards[card].next;
                        if (st->cards[card].flags != PZL_DISCARD_RETURN_TO_ATTACKER) {
                            continue;
                        }
                        st->cards[card].flags = 0;
                        if (host >= 0) {
                            pzl_remove_from_pile(st, pile, card);
                            pzl_attach_card_to_slot(st, host, card, PZL_ZONE_ATTACHED_ENERGY);
                        }
                    }
                }
            }
            if (done.flags[3] & PZL_VM_FLAG_OPP_REVEAL) {
                pzl_vm_set_opp_hand_reveal(st, done.actor_seat, false);
            }
            if (!pzl_vm_schedule_next(st, spec, context)) {
                return;
            }
            continue;
        }
        case PZL_OP_JUMP:
            pzl_vm_set_pc(st, ins->imm);
            continue;
        case PZL_OP_JUMP_IF:
            pzl_vm_note_hidden_cond(st, &ins->cond);
            if (pzl_vm_eval_condition(st, spec, actor, host_slot, frame.flags[2],
                    PZL_NONE_U8, &ins->cond)) {
                pzl_vm_set_pc(st, ins->imm);
                continue;
            }
            break;
        case PZL_OP_FLIP_COIN_JUMP:
            pzl_vm_await_chance(st, PZL_CHANCE_VM_COIN_FLIP, 2, 1);
            return;
        case PZL_OP_DRAW:
            top->flags[2] = (uint8_t)pzl_draw_cards(st, pzl_resolve_seat(actor, ins->a), ins->b);
            break;
        case PZL_OP_SHUFFLE_HAND_INTO_DECK:
        case PZL_OP_SHUFFLE_HAND_TO_BOTTOM_DECK: {
            bool to_bot = ins->op == PZL_OP_SHUFFLE_HAND_TO_BOTTOM_DECK;
            uint8_t target = pzl_resolve_seat(actor, ins->a);
            uint8_t opp_known = (uint8_t)(PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(target)));
            uint8_t moved = 0;
            uint8_t cid;
            while ((cid = pzl_pop_pile_front(st, pzl_hand_pile(target))) != PZL_NONE_U8) {
                uint8_t mask = !to_bot ? 0u : (uint8_t)(PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE
                    | ((st->cards[cid].reveal_mask & opp_known) != 0 ? PZL_REVEAL_PUBLIC : 0u));
                pzl_push_pile_back(st,
                    to_bot ? pzl_shuffle_buf_pile(target) : pzl_deck_pile(target),
                    cid, to_bot ? PZL_ZONE_TEMP_REVEAL : PZL_ZONE_DECK, mask);
                if (moved < 255u) {
                    moved++;
                }
            }
            top->flags[2] = moved;
            top->flags[4] = target;
            pzl_vm_await_chance(st,
                to_bot ? PZL_CHANCE_SHUFFLE_HAND_TO_BOTTOM : PZL_CHANCE_SHUFFLE_DECK, 1, 1);
            return;
        }
        case PZL_OP_SHUFFLE_DECK:
            top->flags[4] = pzl_resolve_seat(actor, ins->a);
            pzl_vm_await_chance(st, PZL_CHANCE_SHUFFLE_DECK, 1, 1);
            return;
        case PZL_OP_TOP_DECK_SPLIT: {
            int moved = 0;
            for (int i = 0; i < (int)ins->a; i++) {
                uint8_t cid = pzl_pop_pile_front(st, pzl_deck_pile(actor));
                if (cid == PZL_NONE_U8) {
                    break;
                }
                uint8_t pub = pzl_det_deck_pop_public(st, actor, cid);
                pzl_on_private_group_pop(st, pzl_deck_pile(actor), cid);
                pzl_push_pile_back(st, pzl_reveal_pile(actor), cid, PZL_ZONE_TEMP_REVEAL,
                    (uint8_t)(pzl_reveal_bit(actor) | pub));
                moved++;
            }
            if (moved > 1) {
                pzl_conceal_public_in_pile(st, pzl_reveal_pile(actor));
                pzl_vm_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_CARD_DEF, 1);
                return;
            }
            if (moved == 1) {
                uint8_t cid = pzl_pop_pile_front(st, pzl_reveal_pile(actor));
                uint8_t pub = (uint8_t)(st->cards[cid].reveal_mask & PZL_REVEAL_PUBLIC);
                pzl_push_pile_back(st, pzl_hand_pile(actor), cid, PZL_ZONE_HAND,
                    (uint8_t)(pzl_reveal_bit(actor) | pub));
            }
            break;
        }
        case PZL_OP_REVEAL_OPP_HAND: {
            bool active = ins->a != 0;
            pzl_vm_set_opp_hand_reveal(st, actor, active);
            if (active) {
                top->flags[3] |= PZL_VM_FLAG_OPP_REVEAL;
            } else {
                top->flags[3] &= (uint8_t)~PZL_VM_FLAG_OPP_REVEAL;
            }
            break;
        }
        case PZL_OP_CHOOSE_BOARD_SLOT:
        case PZL_OP_BENCH_SNIPE_DAMAGE:
        case PZL_OP_DISCARD_OPP_ENERGY:
        case PZL_OP_MOVE_DAMAGE_COUNTERS:
        case PZL_OP_DISTRIBUTE_BENCH_COUNTERS:
        case PZL_OP_SWITCH_ACTIVE:
        case PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2: {
            bool ok = true;
            if (ins->op == PZL_OP_MOVE_DAMAGE_COUNTERS) {
                ok = ins->a != 0 && pzl_seat_has_occupied_slot(st, pzl_opp(actor));
            } else if (ins->op == PZL_OP_DISTRIBUTE_BENCH_COUNTERS) {
                ok = ins->a != 0 && !pzl_stadium_blocks_bench_counters(st, spec);
            } else if (ins->op == PZL_OP_SWITCH_ACTIVE) {
                ok = !pzl_vm_effect_blocked(st, pzl_active_slot(pzl_resolve_seat(actor, ins->a)));
            } else if (ins->op == PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2) {
                ok = st->header.turn > 2;
            }
            if (ok && pzl_vm_emit_op_slots(st, spec, actor, ins, 1, NULL) > 0) {
                if (ins->op == PZL_OP_DISTRIBUTE_BENCH_COUNTERS) {
                    top->flags[4] = ins->a;
                }
                pzl_vm_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_SLOT, 1);
                return;
            }
            if (ins->op == PZL_OP_CHOOSE_BOARD_SLOT) {
                top->flags[1] = PZL_NONE_U8;
            }
            break;
        }
        case PZL_OP_PICK_FROM_ZONE: {
            uint8_t zone_owner = ins->a;
            uint8_t src = ins->b;
            uint8_t min_p = ins->c;
            uint8_t dest = ins->f;
            uint8_t src_seat = pzl_resolve_seat(actor, zone_owner);
            int src_pile = pzl_pick_zone_pile(src_seat, src);
            uint8_t dest_cap = pzl_vm_pick_dest_capacity(st, actor, selected_slot, dest);
            bool obs_hand = zone_owner == PZL_REL_OPPONENT && src == PZL_PICK_HAND
                && (frame.flags[3] & PZL_VM_FLAG_OPP_REVEAL) != 0;
            if (st->piles[src_pile].len == 0 || (dest_cap == 0 && !obs_hand)) {
                top->flags[2] = 0;
                break;
            }
            if (src == PZL_PICK_DECK) {
                st->scratch[PZL_SCRATCH_DECK_MULTISET] |= (uint8_t)(1u << src_seat);
            }
            uint8_t eff_max = ins->d < dest_cap ? ins->d : dest_cap;
            uint8_t plen = st->piles[src_pile].len;
            uint8_t eff_min;
            if (src == PZL_PICK_DECK || (src == PZL_PICK_HAND && zone_owner == PZL_REL_ACTOR
                    && min_p == 0)) {
                eff_max = plen < eff_max ? plen : eff_max;
                eff_min = min_p < eff_max ? min_p : eff_max;
            } else {
                uint16_t emask = 0;
                uint8_t avail = 0;
                for (uint8_t cur = st->piles[src_pile].head; cur != PZL_NONE_U8;
                        cur = st->cards[cur].next) {
                    const PzlCardDef* d = pzl_def_of(spec, cur);
                    if (!pzl_vm_card_matches_filter(d, &ins->cf)
                            || !pzl_vm_pick_card_has_dest(dest, d)) {
                        continue;
                    }
                    if (ins->e != 0) {
                        uint16_t bit = (uint16_t)(1u << d->element);
                        if ((emask & bit) != 0) {
                            continue;
                        }
                        emask |= bit;
                    }
                    if (avail < 255u) {
                        avail++;
                    }
                }
                if (src == PZL_PICK_HAND && zone_owner == PZL_REL_ACTOR) {
                    eff_max = avail == 0 ? 0 : (plen < eff_max ? plen : eff_max);
                    eff_min = avail == 0 ? 0 : (min_p < avail ? min_p : avail);
                    eff_min = eff_max < eff_min ? eff_max : eff_min;
                } else {
                    eff_max = avail < eff_max ? avail : eff_max;
                    eff_min = min_p < eff_max ? min_p : eff_max;
                }
            }
            if (eff_max == 0 && !obs_hand) {
                top->flags[2] = 0;
                break;
            }
            top->flags[4] = 0;
            top->flags[5] = eff_min;
            top->flags[6] = eff_max;
            top->regs[0] = 0;
            pzl_vm_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_CARD_DEF, 1);
            return;
        }
        case PZL_OP_DEAL_ACTIVE_DAMAGE:
            pzl_deal_attack_damage(st, spec, actor, pzl_active_slot(pzl_opp(actor)), ins->imm);
            break;
        case PZL_OP_PLACE_ACTIVE_COUNTERS_PER_HAND: {
            int opp_act = pzl_active_slot(pzl_opp(actor));
            if (st->board[opp_act].incarnation != 0 && !pzl_vm_effect_blocked(st, opp_act)) {
                uint32_t d = (uint32_t)st->piles[pzl_hand_pile(actor)].len * ins->a * 10u;
                uint16_t dmg = d > UINT16_MAX ? UINT16_MAX : (uint16_t)d;
                pzl_add_slot_damage(st, spec, opp_act, dmg);
            }
            break;
        }
        case PZL_OP_PLACE_COUNTERS_ON_SELECTED_SLOT:
            if (selected_slot != PZL_NONE_U8 && selected_slot < PZL_MAX_BOARD_SLOTS
                    && st->board[selected_slot].incarnation != 0
                    && !pzl_vm_effect_blocked(st, selected_slot)) {
                pzl_add_slot_damage(st, spec, selected_slot, (uint16_t)((uint32_t)ins->a * 10u));
            }
            break;
        case PZL_OP_BOUNCE_OR_SHUFFLE_HOST:
            if (host_slot >= 0 && host_slot < PZL_MAX_BOARD_SLOTS
                    && st->board[host_slot].incarnation != 0) {
                uint8_t owner = pzl_slot_owner(host_slot);
                pzl_clear_slot_to_pile(st, host_slot,
                    ins->a != 0 ? pzl_deck_pile(owner) : pzl_hand_pile(owner),
                    ins->a != 0 ? PZL_ZONE_DECK : PZL_ZONE_HAND,
                    ins->a != 0 ? 0u : pzl_reveal_bit(owner));
                top->flags[0] = PZL_NONE_U8;
                if (context == PZL_VM_CTX_ATTACK && owner == st->header.active_seat
                        && pzl_is_active_slot(host_slot) && pzl_bench_count(st, owner) > 0) {
                    pzl_vm_advance_pc(st);
                    pzl_await_prompt(st, owner, PZL_PROMPT_PROMOTE_BENCHED);
                    return;
                }
            }
            break;
        case PZL_OP_APPLY_CONDITION: {
            int act = pzl_active_slot(pzl_resolve_seat(actor, ins->a));
            if (!pzl_vm_effect_blocked(st, act)) {
                pzl_apply_special_condition(st, act, ins->b);
            }
            break;
        }
        case PZL_OP_ADD_SEAT_LOCK: {
            uint8_t tseat = (ins->a == PZL_EFFECT_EXTRA_PRIZE_TERA) ? actor : pzl_opp(actor);
            uint8_t src = host_slot >= 0 ? st->board[host_slot].root_card : frame.source_card;
            uint32_t exp = (uint32_t)st->header.turn + ins->b;
            PzlEffect16 eff = {0, exp > 65535u ? (uint16_t)65535u : (uint16_t)exp, 0, src,
                ins->a, tseat, PZL_PHASE_TURN_START_DRAW, 0, {0}};
            pzl_push_effect(st, eff);
            break;
        }
        default:
            assert(0 && "unimplemented VM opcode");
            return;
        }
        pzl_vm_advance_pc(st);
    }
}

void pzl_vm_collect_prompt_legal(const PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t prompt, PzlActionList* list) {
    const PzlFrame32* frame = pzl_top_frame(st);
    if (!frame) {
        return;
    }
    if (prompt == PZL_PROMPT_VM_CONFIRM_TRIGGER) {
        pzl_push_act(list, PZL_ACT_CHOOSE_COUNT, 0, 0, 0);
        pzl_push_act(list, PZL_ACT_CHOOSE_COUNT, 0, 0, 1);
        return;
    }
    assert(frame->resume_tag == PZL_RESUME_VM_EXEC);
    uint8_t actor = frame->actor_seat;
    const PzlInstr* ins = &pzl_prog(spec, frame->program_id)->instrs[frame->pc];
    uint16_t defs[PZL_MAX_CARDS];

    if (prompt == PZL_PROMPT_VM_CHOOSE_SLOT) {
        switch (ins->op) {
        case PZL_OP_CHOOSE_BOARD_SLOT:
        case PZL_OP_BENCH_SNIPE_DAMAGE:
        case PZL_OP_MOVE_DAMAGE_COUNTERS:
        case PZL_OP_DISTRIBUTE_BENCH_COUNTERS:
        case PZL_OP_SWITCH_ACTIVE:
        case PZL_OP_DISCARD_OPP_ENERGY:
        case PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2:
            pzl_vm_emit_op_slots(st, spec, actor, ins, frame->stage, list);
            return;
        case PZL_OP_PICK_FROM_ZONE:
            if (ins->f == PZL_DEST_SPLIT_HAND_AND_ATTACH) {
                pzl_vm_emit_op_slots(st, spec, actor, ins, frame->stage, list);
                return;
            }
            break;
        default:
            break;
        }
    } else if (prompt == PZL_PROMPT_VM_CHOOSE_CARD_DEF) {
        int n;
        switch (ins->op) {
        case PZL_OP_DISCARD_OPP_ENERGY:
        case PZL_OP_TOP_DECK_SPLIT:
            n = ins->op == PZL_OP_DISCARD_OPP_ENERGY
                ? pzl_distinct_attached_energy_defs_filtered(
                    st, spec, frame->flags[4], ins->a != 0, defs)
                : pzl_collect_distinct_pile_defs(st, spec, pzl_reveal_pile(actor), defs);
            for (int i = 0; i < n; i++) {
                pzl_push_act(list, PZL_ACT_CHOOSE_CARD_DEF, 0, defs[i], 0);
            }
            return;
        case PZL_OP_PICK_FROM_ZONE: {
            uint8_t picked = frame->flags[4];
            if (picked == frame->flags[6]) {
                pzl_push_act(list, PZL_ACT_DONE, 0, 0, 0);
                return;
            }
            int src_pile = pzl_pick_zone_pile(pzl_resolve_seat(actor, ins->a), ins->b);
            n = pzl_collect_distinct_pile_defs(st, spec, src_pile, defs);
            for (int i = 0; i < n; i++) {
                const PzlCardDef* d = &spec->defs[defs[i]];
                if (pzl_vm_card_matches_filter(d, &ins->cf)
                        && pzl_vm_pick_card_has_dest(ins->f, d)
                        && (ins->e == 0 || (frame->regs[0] & (1u << d->element)) == 0)) {
                    pzl_push_act(list, PZL_ACT_CHOOSE_CARD_DEF, 0, defs[i], 0);
                }
            }
            if (picked >= frame->flags[5] || list->len == 0) {
                pzl_push_act(list, PZL_ACT_DONE, 0, 0, 0);
            }
            return;
        }
        case PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2: {
            const PzlCardDef* basic_def = pzl_def_of(spec, st->board[frame->flags[4]].root_card);
            n = pzl_collect_distinct_pile_defs(st, spec, pzl_hand_pile(actor), defs);
            for (int i = 0; i < n; i++) {
                if (pzl_vm_stage2_can_skip_onto_basic(spec, basic_def, &spec->defs[defs[i]])) {
                    pzl_push_act(list, PZL_ACT_CHOOSE_CARD_DEF, 0, defs[i], 0);
                }
            }
            return;
        }
        default:
            break;
        }
    } else if (prompt == PZL_PROMPT_VM_CHOOSE_COUNT && ins->op == PZL_OP_MOVE_DAMAGE_COUNTERS) {
        uint16_t src_u16 = (uint16_t)(st->board[frame->flags[4]].damage / 10u);
        uint8_t src_cnt = src_u16 > 255u ? 255u : (uint8_t)src_u16;
        uint8_t max_move = ins->a < src_cnt ? ins->a : src_cnt;
        for (unsigned count = 1u; count <= (unsigned)max_move; count++) {
            pzl_push_act(list, PZL_ACT_CHOOSE_COUNT, 0, 0, (uint8_t)count);
        }
        return;
    }
    assert(0 && "unhandled VM prompt in legal actions");
}

void pzl_vm_apply_prompt_action(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t prompt, PzlAction action) {
    if (prompt == PZL_PROMPT_VM_CONFIRM_TRIGGER) {
        PzlFrame32 frame = pzl_pop_frame(st);
        uint8_t ctx = pzl_vm_ctx(frame.flags[3]);
        uint8_t chooser = (uint8_t)(frame.actor_seat & 1u);
        if (action.kind == PZL_ACT_CHOOSE_COUNT && action.b == 1) {
            if (frame.flags[2] != PZL_NONE_U8) {
                st->ability_group_used[chooser] |= (1u << frame.flags[2]);
            }
            pzl_vm_start_program(st, spec, frame.program_id, chooser, frame.flags[0],
                frame.flags[1], frame.actor_incarnation, frame.source_card, ctx);
        } else {
            pzl_vm_finish_or_triggers(st, spec, ctx);
        }
        return;
    }
    const PzlFrame32* top_ptr = pzl_top_frame(st);
    assert(top_ptr != NULL && top_ptr->resume_tag == PZL_RESUME_VM_EXEC);
    PzlFrame32 frame = *top_ptr;
    uint8_t actor = frame.actor_seat;
    const PzlInstr* ins = &pzl_prog(spec, frame.program_id)->instrs[frame.pc];

    switch (ins->op) {
    case PZL_OP_MOVE_DAMAGE_COUNTERS:
        if (prompt == PZL_PROMPT_VM_CHOOSE_SLOT) {
            if (frame.stage == 1 && action.kind == PZL_ACT_CHOOSE_SLOT) {
                PzlFrame32* top = pzl_top_frame_mut(st);
                top->flags[4] = action.slot;
                top->stage = 2;
                pzl_await_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_SLOT);
            } else if (frame.stage == 2 && action.kind == PZL_ACT_CHOOSE_SLOT) {
                uint16_t src_u16 = (uint16_t)(st->board[frame.flags[4]].damage / 10u);
                if (ins->a == 0 || src_u16 == 0) {
                    break;
                }
                PzlFrame32* top = pzl_top_frame_mut(st);
                top->flags[5] = action.slot;
                top->stage = 3;
                pzl_await_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_COUNT);
            }
            return;
        }
        assert(prompt == PZL_PROMPT_VM_CHOOSE_COUNT);
        if (action.kind == PZL_ACT_CHOOSE_COUNT) {
            int dst = frame.flags[5];
            uint16_t dmg = (uint16_t)((uint32_t)action.b * 10u);
            pzl_reduce_slot_damage(st, frame.flags[4], dmg);
            if (!pzl_vm_effect_blocked(st, dst) && (pzl_is_active_slot(dst)
                    || !pzl_stadium_blocks_bench_counters(st, spec))) {
                pzl_add_slot_damage(st, spec, dst, dmg);
            }
        }
        break;
    case PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2:
        if (prompt == PZL_PROMPT_VM_CHOOSE_SLOT) {
            if (action.kind == PZL_ACT_CHOOSE_SLOT) {
                PzlFrame32* top = pzl_top_frame_mut(st);
                top->flags[4] = action.slot;
                top->stage = 2;
                pzl_await_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_CARD_DEF);
            }
            return;
        }
        assert(prompt == PZL_PROMPT_VM_CHOOSE_CARD_DEF);
        if (action.kind == PZL_ACT_CHOOSE_CARD_DEF) {
            uint8_t cid = pzl_find_first_in_pile_by_def(st, spec, pzl_hand_pile(actor), action.a);
            if (cid != PZL_NONE_U8) {
                pzl_remove_from_pile(st, pzl_hand_pile(actor), cid);
                pzl_on_public_hand_pop(st, spec, actor, cid);
                pzl_evolve_slot(st, frame.flags[4], cid);
                pzl_vm_queue_hand_trigger(
                    st, spec, frame.flags[4], cid, PZL_TRIG_ON_EVOLVE_FROM_HAND);
            }
        }
        break;
    case PZL_OP_CHOOSE_BOARD_SLOT:
        assert(prompt == PZL_PROMPT_VM_CHOOSE_SLOT);
        if (action.kind == PZL_ACT_CHOOSE_SLOT) {
            pzl_top_frame_mut(st)->flags[1] = action.slot;
        }
        break;
    case PZL_OP_BENCH_SNIPE_DAMAGE:
        assert(prompt == PZL_PROMPT_VM_CHOOSE_SLOT);
        if (action.kind == PZL_ACT_CHOOSE_SLOT) {
            pzl_deal_attack_damage(st, spec, actor, action.slot, ins->imm);
        }
        break;
    case PZL_OP_DISTRIBUTE_BENCH_COUNTERS: {
        assert(prompt == PZL_PROMPT_VM_CHOOSE_SLOT);
        if (action.kind == PZL_ACT_CHOOSE_SLOT && action.slot < PZL_MAX_BOARD_SLOTS
                && st->board[action.slot].incarnation != 0
                && !pzl_vm_effect_blocked(st, action.slot)
                && (pzl_is_active_slot(action.slot)
                    || !pzl_stadium_blocks_bench_counters(st, spec))) {
            pzl_add_slot_damage(st, spec, action.slot, 10u);
        }
        PzlFrame32* top = pzl_top_frame_mut(st);
        if (top->flags[4] > 0) {
            top->flags[4]--;
        }
        if (top->flags[4] > 0) {
            pzl_await_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_SLOT);
            return;
        }
        break;
    }
    case PZL_OP_SWITCH_ACTIVE:
        assert(prompt == PZL_PROMPT_VM_CHOOSE_SLOT);
        if (action.kind == PZL_ACT_CHOOSE_SLOT && !pzl_vm_effect_blocked(st, action.slot)) {
            pzl_vm_switch_in_play(st, pzl_resolve_seat(actor, ins->a), action.slot);
            if (ins->a == PZL_REL_ACTOR) {
                pzl_top_frame_mut(st)->flags[1] = action.slot;
            }
        }
        break;
    case PZL_OP_DISCARD_OPP_ENERGY: {
        assert(prompt == PZL_PROMPT_VM_CHOOSE_SLOT || prompt == PZL_PROMPT_VM_CHOOSE_CARD_DEF);
        int target = -1;
        uint16_t def_id = 0;
        if (prompt == PZL_PROMPT_VM_CHOOSE_SLOT && action.kind == PZL_ACT_CHOOSE_SLOT) {
            uint16_t defs[PZL_MAX_CARDS];
            int n = pzl_distinct_attached_energy_defs_filtered(
                st, spec, action.slot, ins->a != 0, defs);
            if (n > 1) {
                pzl_top_frame_mut(st)->flags[4] = action.slot;
                pzl_vm_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_CARD_DEF, 2);
                return;
            }
            if (n == 1) {
                target = action.slot;
                def_id = defs[0];
            }
        } else if (prompt == PZL_PROMPT_VM_CHOOSE_CARD_DEF
                && action.kind == PZL_ACT_CHOOSE_CARD_DEF) {
            target = frame.flags[4];
            def_id = action.a;
        }
        if (target >= 0) {
            uint8_t ecid = pzl_find_attached_energy_by_def(st, spec, target, def_id);
            if (ecid != PZL_NONE_U8) {
                pzl_detach_card_from_slot(st, target, ecid);
                pzl_push_discard(st, st->cards[ecid].owner, ecid);
            }
        }
        break;
    }
    case PZL_OP_TOP_DECK_SPLIT: {
        assert(prompt == PZL_PROMPT_VM_CHOOSE_CARD_DEF);
        if (action.kind == PZL_ACT_CHOOSE_CARD_DEF) {
            uint8_t cid = pzl_find_first_in_pile_by_def(
                st, spec, pzl_reveal_pile(actor), action.a);
            if (cid != PZL_NONE_U8) {
                pzl_remove_from_pile(st, pzl_reveal_pile(actor), cid);
                pzl_push_pile_back(
                    st, pzl_hand_pile(actor), cid, PZL_ZONE_HAND, pzl_reveal_bit(actor));
            }
        }
        uint8_t rem;
        while ((rem = pzl_pop_pile_front(st, pzl_reveal_pile(actor))) != PZL_NONE_U8) {
            pzl_push_pile_back(
                st, pzl_deck_pile(actor), rem, PZL_ZONE_DECK, pzl_reveal_bit(actor));
        }
        break;
    }
    case PZL_OP_PICK_FROM_ZONE: {
        uint8_t src = ins->b;
        uint8_t dest = ins->f;
        if (prompt == PZL_PROMPT_VM_CHOOSE_SLOT && dest == PZL_DEST_SPLIT_HAND_AND_ATTACH) {
            if (action.kind == PZL_ACT_CHOOSE_SLOT) {
                uint8_t card = pzl_pop_pile_front(st, pzl_reveal_pile(actor));
                assert(card != PZL_NONE_U8);
                pzl_vm_attach_energy_from_zone(st, spec, action.slot, card, src);
                pzl_top_frame_mut(st)->regs[2] = (uint16_t)action.slot + 1u;
            }
            PzlFrame32* top = pzl_top_frame_mut(st);
            if (top->flags[4] < 255u) {
                top->flags[4]++;
            }
            pzl_vm_finish_or_continue_pick(
                st, spec, actor, ins->a, src, dest, top->flags[4], frame.flags[6]);
            return;
        }
        assert(prompt == PZL_PROMPT_VM_CHOOSE_CARD_DEF);
        uint8_t picked = frame.flags[4];
        uint8_t selected_slot = frame.flags[1];
        uint8_t src_seat = pzl_resolve_seat(actor, ins->a);
        int src_pile = pzl_pick_zone_pile(src_seat, src);
        if (action.kind == PZL_ACT_DONE) {
            pzl_top_frame_mut(st)->flags[2] = picked;
            break;
        }
        assert(action.kind == PZL_ACT_CHOOSE_CARD_DEF);
        uint8_t cid = pzl_find_first_in_pile_by_def(st, spec, src_pile, action.a);
        if (cid == PZL_NONE_U8) {
            pzl_top_frame_mut(st)->flags[2] = picked;
            break;
        }
        bool reveal_public = ins->imm != 0;
        bool cid_was_pub = (st->cards[cid].reveal_mask
            & (PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(src_seat)))) != 0;
        pzl_remove_from_pile(st, src_pile, cid);
        bool public_dest = reveal_public || dest == PZL_DEST_ACTOR_BENCH
            || dest == PZL_DEST_ACTOR_DISCARD || dest == PZL_DEST_ZONE_OWNER_DISCARD
            || dest == PZL_DEST_ATTACH_TO_SELECTED_SLOT;
        if (src == PZL_PICK_DECK) {
            if (public_dest) {
                pzl_on_public_deck_pop(st, spec, src_seat, cid);
            } else {
                pzl_on_private_group_pop(st, pzl_deck_pile(src_seat), cid);
            }
            pzl_conceal_opp_deck_positions(st, src_seat);
            st->cards[cid].flags = 0;
        }
        bool preserve_sole_pub = false;
        if (src == PZL_PICK_HAND) {
            if (public_dest) {
                pzl_on_public_hand_pop(st, spec, src_seat, cid);
            } else if (picked == 0 && st->piles[src_pile].len == 0) {
                preserve_sole_pub = cid_was_pub;
            } else {
                pzl_conceal_public_in_pile(st, src_pile);
            }
        }
        if (reveal_public) {
            pzl_record_public_event(st, PZL_PUB_EVENT_SEARCH_REVEAL, actor, action.a);
        }
        if (ins->e != 0) {
            pzl_top_frame_mut(st)->regs[0] |= (uint16_t)(1u << spec->defs[action.a].element);
        }
        uint8_t visible = (uint8_t)(pzl_reveal_bit(actor)
            | ((reveal_public || preserve_sole_pub) ? PZL_REVEAL_PUBLIC : 0u));
        bool to_hand = false;
        switch (dest) {
        case PZL_DEST_ACTOR_HAND:
            to_hand = true;
            break;
        case PZL_DEST_ACTOR_BENCH: {
            int slot = pzl_first_empty_bench_slot(st, actor);
            if (slot >= 0) {
                pzl_vm_bench_from_zone(st, spec, slot, cid, src);
            } else {
                to_hand = true;
            }
            break;
        }
        case PZL_DEST_ACTOR_DECK:
            pzl_push_pile_back(st, pzl_deck_pile(actor), cid, PZL_ZONE_DECK, visible);
            break;
        case PZL_DEST_ACTOR_DISCARD:
        case PZL_DEST_ZONE_OWNER_DISCARD:
            pzl_push_discard(
                st, dest == PZL_DEST_ACTOR_DISCARD ? actor : st->cards[cid].owner, cid);
            break;
        case PZL_DEST_ATTACH_TO_SELECTED_SLOT:
            if (selected_slot != PZL_NONE_U8 && st->board[selected_slot].incarnation != 0) {
                pzl_vm_attach_energy_from_zone(st, spec, selected_slot, cid, src);
            } else {
                pzl_push_discard(st, st->cards[cid].owner, cid);
            }
            break;
        case PZL_DEST_SPLIT_HAND_AND_ATTACH:
            if (picked > 0 && selected_slot != PZL_NONE_U8 && selected_slot < PZL_MAX_BOARD_SLOTS
                    && st->board[selected_slot].incarnation != 0
                    && pzl_slot_owner(selected_slot) == actor) {
                pzl_vm_attach_energy_from_zone(st, spec, selected_slot, cid, src);
            } else if (picked > 0 && pzl_seat_has_occupied_slot(st, actor)) {
                pzl_push_pile_back(st, pzl_reveal_pile(actor), cid, PZL_ZONE_TEMP_REVEAL, visible);
                pzl_vm_prompt(st, actor, PZL_PROMPT_VM_CHOOSE_SLOT, 2);
                return;
            } else {
                to_hand = true;
            }
            break;
        default:
            assert(0 && "unhandled PickDest");
            break;
        }
        if (to_hand) {
            pzl_push_pile_back(st, pzl_hand_pile(actor), cid, PZL_ZONE_HAND, visible);
        }
        PzlFrame32* top = pzl_top_frame_mut(st);
        if (top->flags[4] < 255u) {
            top->flags[4]++;
        }
        pzl_vm_finish_or_continue_pick(
            st, spec, actor, ins->a, src, dest, top->flags[4], frame.flags[6]);
        return;
    }
    default:
        assert(0 && "unhandled VM prompt action");
        return;
    }
    pzl_vm_run_next(st, spec);
}

void pzl_vm_apply_chance(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t kind, uint16_t outcome_idx) {
    const PzlFrame32* top_ptr = pzl_top_frame(st);
    assert(top_ptr != NULL && top_ptr->resume_tag == PZL_RESUME_VM_EXEC);
    PzlFrame32 frame = *top_ptr;
    const PzlInstr* ins = &pzl_prog(spec, frame.program_id)->instrs[frame.pc];

    switch (kind) {
    case PZL_CHANCE_VM_COIN_FLIP:
        st->header.rng_counter++;
        assert(ins->op == PZL_OP_FLIP_COIN_JUMP);
        if (outcome_idx == 0) {
            pzl_vm_set_pc(st, ins->imm);
        } else {
            pzl_vm_advance_pc(st);
        }
        pzl_vm_run_loop(st, spec);
        return;
    case PZL_CHANCE_SHUFFLE_DECK:
        pzl_shuffle_pile(st, pzl_deck_pile(frame.flags[4]), PZL_ZONE_DECK, PZL_RNG_DECK_SHUFFLE);
        break;
    case PZL_CHANCE_SHUFFLE_HAND_TO_BOTTOM: {
        uint8_t target = frame.flags[4];
        int buf = pzl_shuffle_buf_pile(target);
        uint8_t buf_len = st->piles[buf].len;
        uint8_t opp_known = (uint8_t)(PZL_REVEAL_PUBLIC | pzl_reveal_bit(pzl_opp(target)));
        bool opp_known_card[PZL_MAX_CARDS];
        memset(opp_known_card, 0, sizeof(opp_known_card));
        uint8_t opp_known_count = 0;
        for (uint8_t scan = st->piles[buf].head; scan != PZL_NONE_U8;
                scan = st->cards[scan].next) {
            assert(scan < PZL_MAX_CARDS);
            if ((st->cards[scan].reveal_mask & opp_known) != 0) {
                opp_known_card[scan] = true;
                if (opp_known_count < 255u) {
                    opp_known_count++;
                }
            }
        }
        if (buf_len > 1) {
            pzl_shuffle_pile(st, buf, PZL_ZONE_TEMP_REVEAL, PZL_RNG_DECK_SHUFFLE);
        }
        uint8_t gid = buf_len > 1 ? pzl_next_deck_bottom_group_id(st, target) : 0u;
        bool all_known = buf_len > 0 && opp_known_count == buf_len;
        uint8_t cid;
        while ((cid = pzl_pop_pile_front(st, buf)) != PZL_NONE_U8) {
            assert(cid < PZL_MAX_CARDS);
            uint8_t out_mask = PZL_REVEAL_OWNER_KNOWN_NOT_PRIZE;
            uint8_t out_flags = buf_len == 1 ? 0u
                : all_known ? (uint8_t)(gid | PZL_BOTTOM_GROUP_PUBLIC)
                : opp_known_card[cid] ? (uint8_t)(gid | PZL_BOTTOM_GROUP_MEMBER_PUBLIC) : gid;
            if (buf_len == 1) {
                out_mask |= pzl_reveal_bit(target);
                if (opp_known_card[cid] || (st->cards[cid].reveal_mask & PZL_REVEAL_PUBLIC) != 0) {
                    out_mask |= PZL_REVEAL_PUBLIC;
                }
            }
            st->cards[cid].flags = out_flags;
            pzl_push_pile_back(st, pzl_deck_pile(target), cid, PZL_ZONE_DECK, out_mask);
        }
        break;
    }
    default:
        assert(0 && "unhandled VM chance kind");
        return;
    }
    pzl_vm_run_next(st, spec);
}

// Match setup, turn start, checkup, and public kernel API
void pzl_begin_attack_execution(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, int attack_idx) {
    int act = pzl_active_slot(seat);
    uint8_t card = st->board[act].root_card;
    const PzlAttackDef* atk = &pzl_def_of(spec, card)->attacks[attack_idx];
    assert(atk->program_id != PZL_NO_PROGRAM);
    pzl_vm_push_program(st, spec, atk->program_id, seat, (uint8_t)act, PZL_NONE_U8,
        st->board[act].incarnation, card, PZL_VM_CTX_ATTACK);
    st->frames[st->header.frame_len - 1].flags[7] = (uint8_t)(attack_idx + 1);
    pzl_vm_run_loop(st, spec);
}

void pzl_return_mulligan_hand(PzlMatchState* st, const PzlMatchSpec* spec, uint8_t seat) {
    if (st->header.mulligan_count[seat] < 255u) {
        st->header.mulligan_count[seat]++;
    }
    uint8_t cid;
    while ((cid = pzl_pop_pile_front(st, pzl_hand_pile(seat))) != PZL_NONE_U8) {
        pzl_record_public_event(st, PZL_PUB_EVENT_MULLIGAN_REVEAL, seat, spec->card_to_def[cid]);
        pzl_push_pile_back(st, pzl_deck_pile(seat), cid, PZL_ZONE_DECK, 0);
    }
}

void pzl_deal_opening_hand(PzlMatchState* st, const PzlMatchSpec* spec, uint8_t seat) {
    int hand_size = spec->format.opening_hand_size;
    for (;;) {
        pzl_shuffle_pile(st, pzl_deck_pile(seat), PZL_ZONE_DECK, PZL_RNG_SETUP_SHUFFLE);
        bool has_basic = false;
        for (int i = 0; i < hand_size; i++) {
            uint8_t cid = pzl_pop_pile_front(st, pzl_deck_pile(seat));
            if (cid != PZL_NONE_U8) {
                if (pzl_can_start_active(pzl_def_of(spec, cid))) {
                    has_basic = true;
                }
                pzl_push_pile_back(st, pzl_hand_pile(seat), cid, PZL_ZONE_HAND,
                    pzl_reveal_bit(seat));
            }
        }
        if (has_basic) {
            break;
        }
        pzl_return_mulligan_hand(st, spec, seat);
    }
}

void pzl_finish_setup_into_turn_one(PzlMatchState* st) {
    pzl_reveal_all_board_slots(st);
    st->header.turn = 1;
    st->header.active_seat = st->header.first_seat;
    st->header.chooser = st->header.first_seat;
    st->header.phase = PZL_PHASE_TURN_START_DRAW;
}

bool pzl_deal_prizes_and_mulligan(PzlMatchState* st, const PzlMatchSpec* spec) {
    int prizes = spec->format.prizes_per_seat;
    for (uint8_t s = 0; s < 2; s++) {
        for (int i = 0; i < prizes; i++) {
            uint8_t cid = pzl_pop_pile_front(st, pzl_deck_pile(s));
            if (cid != PZL_NONE_U8) {
                pzl_push_pile_back(st, pzl_prize_pile(s), cid, PZL_ZONE_PRIZES, 0);
            }
        }
    }
    st->scratch[PZL_SCRATCH_DECK_MULTISET] = 0;
    uint8_t m0 = st->header.mulligan_count[0];
    uint8_t m1 = st->header.mulligan_count[1];
    if (m0 == m1) {
        return false;
    }
    uint8_t ben = m0 > m1 ? 1 : 0;
    uint8_t diff = m0 > m1 ? (uint8_t)(m0 - m1) : (uint8_t)(m1 - m0);
    uint8_t deck_len = st->piles[pzl_deck_pile(ben)].len;
    uint8_t max_draw = diff < deck_len ? diff : deck_len;
    if (max_draw == 0) {
        return false;
    }
    st->header.mulligan_draws_pending = max_draw;
    pzl_await_prompt(st, ben, PZL_PROMPT_CHOOSE_MULLIGAN_DRAW_COUNT);
    return true;
}

void pzl_start_turn_and_draw(PzlMatchState* st) {
    uint8_t seat = st->header.active_seat;
    pzl_expire_effects(st, st->header.turn, PZL_PHASE_TURN_START_DRAW);
    st->header.flags[seat] = (uint8_t)(st->header.flags[seat]
        & (PZL_SEAT_FLAG_KO_DURING_OPP_LAST | PZL_SEAT_FLAG_PRIZE_REDUCTION_USED));
    st->ability_group_used[seat] = 0;
    int base = pzl_active_slot(seat);
    for (int s = base; s < base + 9; s++) {
        st->board[s].ability_used_mask = 0;
        st->board[s].flags &= (uint8_t)~(PZL_SLOT_CANT_EVOLVE_THIS_TURN
            | PZL_SLOT_EVOLVED_THIS_TURN);
    }
    if (pzl_draw_cards(st, seat, 1) > 0) {
        st->header.phase = PZL_PHASE_MAIN;
        st->header.chooser = seat;
        st->header.prompt_kind = PZL_PROMPT_MAIN_ACTION;
    } else {
        pzl_set_terminal(st, pzl_opp(seat) == 0 ? PZL_OUTCOME_P0 : PZL_OUTCOME_P1);
    }
}

void pzl_run_checkup(PzlMatchState* st, const PzlMatchSpec* spec) {
    uint8_t act_seat = st->header.active_seat;
    uint8_t order[2] = {act_seat, pzl_opp(act_seat)};
    for (;;) {
        switch (st->header.checkup_stage) {
        case 0:
            st->header.checkup_stage = 7;
            break;
        case 7:
            for (int i = 0; i < 2; i++) {
                int slot = pzl_active_slot(order[i]);
                if (st->board[slot].incarnation != 0
                        && (st->board[slot].special_conditions & PZL_COND_POISONED)) {
                    uint16_t base = (st->board[slot].special_conditions
                        & PZL_COND_POISON_HEAVY) ? 16 : 1;
                    pzl_add_slot_damage(st, spec, slot, (uint16_t)(10 * base));
                }
            }
            st->header.checkup_stage = 1;
            break;
        case 1:
        case 2:
        case 3:
        case 4: {
            bool is_burn = st->header.checkup_stage <= 2;
            uint8_t seat = order[st->header.checkup_stage - (is_burn ? 1 : 3)];
            int slot = pzl_active_slot(seat);
            st->header.checkup_stage++;
            uint8_t cond = is_burn ? PZL_COND_BURNED : PZL_COND_ASLEEP;
            if (st->board[slot].incarnation != 0 && (st->board[slot].special_conditions & cond)) {
                if (is_burn) {
                    pzl_add_slot_damage(st, spec, slot, 20);
                }
                PzlFrame32 f = {0, 0, 0, 0, {0}, seat, 0, 0, 0, {(uint8_t)slot}};
                pzl_push_frame(st, f);
                pzl_await_chance(st,
                    is_burn ? PZL_CHANCE_CHECKUP_BURN_FLIP : PZL_CHANCE_CHECKUP_SLEEP_FLIP, 2);
                return;
            }
            break;
        }
        case 5: {
            int act_slot = pzl_active_slot(act_seat);
            if (st->board[act_slot].incarnation != 0) {
                st->board[act_slot].special_conditions &= (uint8_t)~PZL_COND_PARALYZED;
            }
            st->header.checkup_stage = 6;
            break;
        }
        default:
            st->header.checkup_stage = 0;
            if (pzl_resolve_knockouts(
                    st, spec, PZL_KO_CHECKUP, PZL_RESUME_AFTER_CHECKUP_PROMOTE)) {
                return;
            }
            pzl_advance_to_next_turn(st);
            return;
        }
    }
}
void pzl_state_init(PzlMatchState* st, const PzlMatchSpec* spec,
        uint64_t seed, uint64_t episode_id, uint8_t first_seat) {
    memset(st, 0, sizeof(*st));
    st->header.run_seed = seed;
    st->header.episode_id = episode_id;
    st->header.ruleset = spec->format.ruleset;
    st->header.next_incarnation = 1;
    st->header.turn_limit = spec->format.turn_limit;
    st->header.active_seat = first_seat;
    st->header.phase = PZL_PHASE_SETUP_OPENING;
    st->header.chooser = first_seat;
    st->header.bench_limit[0] = spec->format.bench_limit;
    st->header.bench_limit[1] = spec->format.bench_limit;
    st->header.stadium_card = PZL_NONE_U8;
    st->header.stadium_owner = PZL_NONE_U8;
    st->header.prompt_kind = PZL_PROMPT_NONE;
    st->header.chance_kind = PZL_CHANCE_SETUP_SHUFFLE_AND_DEAL;
    st->header.card_count = spec->card_count;
    st->header.deck_size_per_seat = spec->format.deck_size_per_seat;
    st->header.prizes_per_seat = spec->format.prizes_per_seat;
    st->header.first_seat = first_seat;

    for (int i = 0; i < PZL_MAX_CARDS; i++) {
        st->cards[i].zone = PZL_ZONE_DECK;
        st->cards[i].host = PZL_NONE_U8;
        st->cards[i].prev = PZL_NONE_U8;
        st->cards[i].next = PZL_NONE_U8;
        st->cards[i].board_zone = PZL_NONE_U8;
    }
    for (int i = 0; i < PZL_MAX_PILES; i++) {
        st->piles[i].head = PZL_NONE_U8;
        st->piles[i].tail = PZL_NONE_U8;
    }
    for (int s = 0; s < PZL_MAX_BOARD_SLOTS; s++) {
        st->board[s].root_card = PZL_NONE_U8;
        st->board[s].evo_head = PZL_NONE_U8;
        st->board[s].attach_head = PZL_NONE_U8;
        st->board[s].owner = pzl_slot_owner(s);
    }
    for (int id = 0; id < spec->card_count; id++) {
        const PzlCardDef* d = pzl_def_of(spec, id);
        if (d->supertype == PZL_SUPERTYPE_CREATURE) {
            st->cards[id].board_zone = PZL_ZONE_BOARD_ROOT;
        } else if (d->supertype == PZL_SUPERTYPE_ENERGY) {
            st->cards[id].board_zone = PZL_ZONE_ATTACHED_ENERGY;
        } else if (d->trainer_kind == PZL_TRAINER_TOOL) {
            st->cards[id].board_zone = PZL_ZONE_ATTACHED_TOOL;
        }
    }
    int per_seat = spec->format.deck_size_per_seat;
    for (int seat = 0; seat < 2; seat++) {
        int pile = pzl_deck_pile(seat);
        for (int i = 0; i < per_seat; i++) {
            int id = seat * per_seat + i;
            st->cards[id].owner = seat;
            pzl_push_pile_back(st, pile, id, PZL_ZONE_DECK, 0);
        }
    }
}

PzlStepOutcome pzl_advance(PzlMatchState* st, const PzlMatchSpec* spec) {
    PzlStepOutcome out = {0};
    for (;;) {
        uint8_t phase = st->header.phase;
        if (phase != PZL_PHASE_AWAIT_PROMPT && phase != PZL_PHASE_AWAIT_CHANCE) {
            pzl_commit_resolving_trainer(st);
        }
        switch (phase) {
            case PZL_PHASE_TERMINAL:
                out.kind = PZL_STEP_TERMINAL;
                out.outcome = st->header.outcome;
                return out;
            case PZL_PHASE_SETUP_OPENING:
                pzl_await_chance(st, PZL_CHANCE_SETUP_SHUFFLE_AND_DEAL, 1);
                out.kind = PZL_STEP_CHANCE;
                out.chance_outcomes = 1;
                return out;
            case PZL_PHASE_SETUP_CHOOSE_ACTIVE:
            case PZL_PHASE_SETUP_CHOOSE_BENCH:
                st->header.prompt_kind = phase == PZL_PHASE_SETUP_CHOOSE_ACTIVE
                    ? PZL_PROMPT_SETUP_ACTIVE : PZL_PROMPT_SETUP_BENCH;
                out.kind = PZL_STEP_DECISION;
                out.chooser = st->header.chooser;
                return out;
            case PZL_PHASE_SETUP_DEAL_PRIZES:
                if (pzl_deal_prizes_and_mulligan(st, spec)) {
                    out.kind = PZL_STEP_DECISION;
                    out.chooser = st->header.chooser;
                    return out;
                }
                pzl_finish_setup_into_turn_one(st);
                break;
            case PZL_PHASE_TURN_START_DRAW:
                pzl_start_turn_and_draw(st);
                break;
            case PZL_PHASE_MAIN:
                st->header.prompt_kind = PZL_PROMPT_MAIN_ACTION;
                st->header.chooser = st->header.active_seat;
                out.kind = PZL_STEP_DECISION;
                out.chooser = st->header.active_seat;
                return out;
            case PZL_PHASE_AWAIT_PROMPT:
                out.kind = PZL_STEP_DECISION;
                out.chooser = st->header.chooser;
                return out;
            case PZL_PHASE_AWAIT_CHANCE:
                st->header.prompt_kind = PZL_PROMPT_NONE;
                out.kind = PZL_STEP_CHANCE;
                out.chance_outcomes = st->header.chance_outcomes;
                return out;
            case PZL_PHASE_CHECKUP:
                pzl_run_checkup(st, spec);
                break;
            default:
                out.kind = PZL_STEP_TERMINAL;
                out.outcome = PZL_OUTCOME_DRAW;
                return out;
        }
    }
}

void pzl_fill_legal_actions(const PzlMatchState* st, const PzlMatchSpec* spec,
        PzlActionList* list) {
    list->len = 0;
    uint8_t chooser = st->header.chooser;
    uint8_t phase = st->header.phase;
    uint16_t defs[PZL_MAX_CARDS];

    if (phase == PZL_PHASE_SETUP_CHOOSE_ACTIVE) {
        int n = pzl_collect_distinct_pile_defs(st, spec, pzl_hand_pile(chooser), defs);
        bool any_basic = false;
        for (int i = 0; i < n; i++) {
            const PzlCardDef* d = &spec->defs[defs[i]];
            if (pzl_is_basic_creature(d) && !d->enter_only_via_effect) {
                any_basic = true;
            }
            if (pzl_can_start_active(d)) {
                PzlAction a = {PZL_ACT_SETUP_PLACE_ACTIVE, 0, defs[i], 0};
                pzl_action_push(list, a);
            }
        }
        if (!any_basic) {
            PzlAction a = {PZL_ACT_MULLIGAN, 0, 0, 0};
            pzl_action_push(list, a);
        }
    } else if (phase == PZL_PHASE_SETUP_CHOOSE_BENCH) {
        PzlAction done = {PZL_ACT_DONE, 0, 0, 0};
        pzl_action_push(list, done);
        if (pzl_first_empty_bench_slot(st, chooser) >= 0) {
            int n = pzl_collect_distinct_pile_defs(st, spec, pzl_hand_pile(chooser), defs);
            for (int i = 0; i < n; i++) {
                const PzlCardDef* d = &spec->defs[defs[i]];
                if (pzl_is_basic_creature(d) && !d->enter_only_via_effect) {
                    PzlAction a = {PZL_ACT_SETUP_PLACE_BENCH, 0, defs[i], 0};
                    pzl_action_push(list, a);
                }
            }
        }
    } else if (phase == PZL_PHASE_MAIN) {
        uint8_t flags = st->header.flags[chooser];
        uint16_t turn = st->header.turn;
        bool can_energy = !(flags & PZL_SEAT_FLAG_ENERGY_ATTACHED);
        bool can_supp = !(flags & PZL_SEAT_FLAG_SUPPORTER_PLAYED);
        bool can_stad = !(flags & PZL_SEAT_FLAG_STADIUM_PLAYED);
        bool item_locked = pzl_has_lasting_effect(st, PZL_EFFECT_ITEM_LOCK, chooser, 0);
        bool ace_locked = pzl_is_ace_spec_locked(st, spec, chooser);
        bool has_bench = pzl_first_empty_bench_slot(st, chooser) >= 0;
        int seat_base = pzl_active_slot(chooser);
        int hpile = pzl_hand_pile(chooser);

        int hand_n = pzl_collect_distinct_pile_defs(st, spec, hpile, defs);
        for (int i = 0; i < hand_n; i++) {
            uint16_t did = defs[i];
            const PzlCardDef* d = &spec->defs[did];
            if (d->supertype == PZL_SUPERTYPE_CREATURE) {
                if (d->enter_only_via_effect) {
                    continue;
                }
                if (d->stage == PZL_STAGE_BASIC) {
                    if (has_bench) {
                        PzlAction a = {PZL_ACT_PLAY_BASIC_TO_BENCH, 0, did, 0};
                        pzl_action_push(list, a);
                    }
                    continue;
                }
                if ((d->stage == PZL_STAGE_STAGE1 || d->stage == PZL_STAGE_STAGE2)
                        && d->evolves_from_species && turn > 2) {
                    for (int s = seat_base; s < seat_base + 9; s++) {
                        if (st->board[s].incarnation
                                && !(st->board[s].flags & PZL_SLOT_CANT_EVOLVE_THIS_TURN)
                                && st->board[s].turn_entered < turn
                                && pzl_def_of(spec, st->board[s].root_card)->species_id
                                    == d->evolves_from_species) {
                            PzlAction a = {PZL_ACT_EVOLVE, s, did, 0};
                            pzl_action_push(list, a);
                        }
                    }
                }
            } else if (d->supertype == PZL_SUPERTYPE_ENERGY) {
                if (!can_energy || (d->is_ace_spec && ace_locked)) {
                    continue;
                }
                for (int s = seat_base; s < seat_base + 9; s++) {
                    if (st->board[s].incarnation) {
                        PzlAction a = {PZL_ACT_ATTACH_ENERGY, s, did, 0};
                        pzl_action_push(list, a);
                    }
                }
            } else if (d->supertype == PZL_SUPERTYPE_TRAINER) {
                if (d->is_ace_spec && ace_locked) {
                    continue;
                }
                if (d->trainer_kind == PZL_TRAINER_TOOL) {
                    for (int s = seat_base; s < seat_base + 9; s++) {
                        if (st->board[s].incarnation && !pzl_slot_has_tool(st, s)) {
                            PzlAction a = {PZL_ACT_ATTACH_TOOL, s, did, 0};
                            pzl_action_push(list, a);
                        }
                    }
                } else if (d->trainer_kind == PZL_TRAINER_STADIUM) {
                    bool same = st->header.stadium_card != PZL_NONE_U8
                        && pzl_def_of(spec, st->header.stadium_card)->species_id == d->species_id;
                    if (can_stad && !same) {
                        PzlAction a = {PZL_ACT_PLAY_TRAINER, 0, did, 0};
                        pzl_action_push(list, a);
                    }
                } else if (d->trainer_kind == PZL_TRAINER_ITEM
                        || d->trainer_kind == PZL_TRAINER_SUPPORTER) {
                    bool ok = d->trainer_kind == PZL_TRAINER_ITEM
                        ? !item_locked
                        : can_supp && (turn > 1 || spec->format.allow_turn1_supporter
                            || d->allow_turn_one_first_supporter);
                    if (ok && d->trainer_program_id != PZL_NO_PROGRAM
                            && pzl_vm_eval_program_preconditions(st, spec, chooser, -1,
                                pzl_find_first_in_pile_by_def(st, spec, hpile, did),
                                d->trainer_program_id)) {
                        PzlAction a = {PZL_ACT_PLAY_TRAINER, 0, did, 0};
                        pzl_action_push(list, a);
                    }
                }
            }
        }

        for (int s = seat_base; s < seat_base + 9; s++) {
            if (!st->board[s].incarnation) {
                continue;
            }
            const PzlCardDef* d = pzl_def_of(spec, st->board[s].root_card);
            if (!d->ability.present || d->ability.program_id == PZL_NO_PROGRAM) {
                continue;
            }
            bool not_used = d->ability.named_group_bit != 255
                ? !(st->ability_group_used[chooser] & (1u << d->ability.named_group_bit))
                : d->ability.unlimited_per_turn || !(st->board[s].ability_used_mask & 1u);
            bool ko_ok = !d->ability.requires_opp_ko_last_turn
                || (flags & PZL_SEAT_FLAG_KO_DURING_OPP_LAST);
            if (not_used && ko_ok && pzl_vm_eval_program_preconditions(
                    st, spec, chooser, s, PZL_NONE_U8, d->ability.program_id)) {
                PzlAction a = {PZL_ACT_USE_ABILITY, s, 0, 0};
                pzl_action_push(list, a);
            }
        }

        int act = seat_base;
        uint8_t pool[PZL_ELEM_COUNT];
        bool have_pool = false;
        if (st->board[act].incarnation
                && !(st->board[act].special_conditions
                    & (PZL_COND_ASLEEP | PZL_COND_PARALYZED))) {
            if (!(flags & PZL_SEAT_FLAG_RETREATED)
                    && !pzl_has_lasting_effect(
                        st, PZL_EFFECT_CANT_RETREAT, chooser, st->board[act].incarnation)) {
                uint8_t rcost = pzl_effective_retreat_cost(st, spec, act);
                pzl_attached_energy_pool(st, spec, act, pool);
                have_pool = true;
                uint32_t total_e = 0;
                for (int e = 0; e < PZL_ELEM_COUNT; e++) {
                    total_e += pool[e];
                }
                if (total_e >= rcost) {
                    int lim = st->header.bench_limit[chooser];
                    for (int b = 0; b < lim; b++) {
                        int bs = pzl_bench_slot(chooser, b);
                        if (st->board[bs].incarnation) {
                            PzlAction a = {PZL_ACT_RETREAT, 0, 0, bs};
                            pzl_action_push(list, a);
                        }
                    }
                }
            }
            if (!pzl_has_lasting_effect(
                    st, PZL_EFFECT_CANT_ATTACK, chooser, st->board[act].incarnation)) {
                if (!have_pool) {
                    pzl_attached_energy_pool(st, spec, act, pool);
                }
                const PzlCardDef* adef = pzl_def_of(spec, st->board[act].root_card);
                for (int i = 0; i < 2; i++) {
                    if (!adef->attacks[i].present) {
                        continue;
                    }
                    if (turn <= 1 && !spec->format.allow_turn1_attack
                            && !adef->attacks[i].usable_turn_one_going_first) {
                        continue;
                    }
                    if (pzl_cost_satisfied(&adef->attacks[i].cost, pool)
                            && (adef->attacks[i].program_id == PZL_NO_PROGRAM
                                || pzl_vm_eval_program_preconditions(st, spec, chooser, act,
                                    st->board[act].root_card, adef->attacks[i].program_id))) {
                        PzlAction a = {PZL_ACT_ATTACK, 0, 0, i};
                        pzl_action_push(list, a);
                    }
                }
            }
        }
        PzlAction end = {PZL_ACT_END_TURN, 0, 0, 0};
        pzl_action_push(list, end);
    } else if (phase == PZL_PHASE_AWAIT_PROMPT) {
        switch (st->header.prompt_kind) {
            case PZL_PROMPT_CHOOSE_MULLIGAN_DRAW_COUNT: {
                uint8_t dlen = st->piles[pzl_deck_pile(chooser)].len;
                uint8_t m = st->header.mulligan_draws_pending;
                if (dlen < m) {
                    m = dlen;
                }
                for (uint8_t c = 0; c <= m; c++) {
                    PzlAction a = {PZL_ACT_CHOOSE_COUNT, 0, 0, c};
                    pzl_action_push(list, a);
                }
                break;
            }
            case PZL_PROMPT_PROMOTE_BENCHED:
            case PZL_PROMPT_DISCARD_EXCESS_BENCH: {
                int lim = st->header.bench_limit[chooser];
                for (int b = 0; b < lim; b++) {
                    int s = pzl_bench_slot(chooser, b);
                    if (st->board[s].incarnation) {
                        PzlAction a = {PZL_ACT_CHOOSE_SLOT, s, 0, 0};
                        pzl_action_push(list, a);
                    }
                }
                break;
            }
            case PZL_PROMPT_CHOOSE_RETREAT_ENERGY: {
                int n = pzl_distinct_attached_energy_defs_filtered(
                    st, spec, pzl_active_slot(chooser), false, defs);
                for (int i = 0; i < n; i++) {
                    PzlAction a = {PZL_ACT_CHOOSE_CARD_DEF, 0, defs[i], 0};
                    pzl_action_push(list, a);
                }
                break;
            }
            case PZL_PROMPT_CHOOSE_TRIGGER:
                pzl_vm_collect_trigger_choices(st, spec, list);
                break;
            case PZL_PROMPT_VM_CHOOSE_SLOT:
            case PZL_PROMPT_VM_CHOOSE_CARD_DEF:
            case PZL_PROMPT_VM_CHOOSE_COUNT:
            case PZL_PROMPT_VM_CONFIRM_TRIGGER:
                pzl_vm_collect_prompt_legal(st, spec, st->header.prompt_kind, list);
                break;
            default:
                break;
        }
    }
    pzl_action_canonicalize(list);
}

void pzl_begin_retreat_payment(PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, uint8_t bslot, uint8_t remaining) {
    int act = pzl_active_slot(seat);
    uint16_t defs[PZL_MAX_CARDS];
    while (remaining > 0) {
        int n = pzl_distinct_attached_energy_defs_filtered(st, spec, act, false, defs);
        if (n == 0) {
            break;
        }
        if (n > 1) {
            PzlFrame32 f = {0};
            f.actor_seat = seat;
            f.resume_tag = PZL_RESUME_RETREAT_PAY_ENERGY;
            f.flags[0] = bslot;
            f.flags[1] = remaining;
            pzl_push_frame(st, f);
            pzl_await_prompt(st, seat, PZL_PROMPT_CHOOSE_RETREAT_ENERGY);
            return;
        }
        uint8_t ecid = pzl_find_attached_energy_by_def(st, spec, act, defs[0]);
        uint8_t amt = pzl_def_of(spec, ecid)->energy_amount;
        pzl_detach_card_from_slot(st, act, ecid);
        pzl_push_discard(st, st->cards[ecid].owner, ecid);
        remaining = remaining > amt ? remaining - amt : 0;
    }
    pzl_vm_switch_in_play(st, seat, bslot);
    st->header.flags[seat] |= PZL_SEAT_FLAG_RETREATED;
    pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_MAIN);
}

PzlStepOutcome pzl_apply_action(PzlMatchState* st, const PzlMatchSpec* spec, PzlAction action) {
    st->scratch[PZL_SCRATCH_HIDDEN_COND_READ] = 0;
    uint8_t chooser = st->header.chooser;
    uint8_t phase = st->header.phase;

    if (phase == PZL_PHASE_SETUP_CHOOSE_ACTIVE) {
        if (action.kind == PZL_ACT_MULLIGAN) {
            pzl_return_mulligan_hand(st, spec, chooser);
            st->header.phase = PZL_PHASE_AWAIT_CHANCE;
            st->header.chance_kind = PZL_CHANCE_SETUP_REDRAW;
            st->header.chance_outcomes = 1;
        } else if (action.kind == PZL_ACT_SETUP_PLACE_ACTIVE) {
            uint8_t cid = pzl_find_first_in_pile_by_def(
                st, spec, pzl_hand_pile(chooser), action.a);
            pzl_remove_from_pile(st, pzl_hand_pile(chooser), cid);
            pzl_place_basic_on_slot(st, pzl_active_slot(chooser), cid, true);
            st->header.phase = PZL_PHASE_SETUP_CHOOSE_BENCH;
        }
    } else if (phase == PZL_PHASE_SETUP_CHOOSE_BENCH) {
        if (action.kind == PZL_ACT_SETUP_PLACE_BENCH) {
            uint8_t cid = pzl_find_first_in_pile_by_def(
                st, spec, pzl_hand_pile(chooser), action.a);
            int slot = pzl_first_empty_bench_slot(st, chooser);
            pzl_remove_from_pile(st, pzl_hand_pile(chooser), cid);
            pzl_place_basic_on_slot(st, slot, cid, true);
        } else if (action.kind == PZL_ACT_DONE) {
            if (st->header.setup_mulligan_phase == 1) {
                st->header.setup_mulligan_phase = 0;
                pzl_finish_setup_into_turn_one(st);
            } else {
                st->header.setup_done_mask |= 1u << chooser;
                uint8_t opp = pzl_opp(chooser);
                if (!(st->header.setup_done_mask & (1u << opp))) {
                    st->header.chooser = opp;
                    st->header.phase = PZL_PHASE_SETUP_CHOOSE_ACTIVE;
                } else {
                    st->header.phase = PZL_PHASE_SETUP_DEAL_PRIZES;
                }
            }
        }
    } else if (phase == PZL_PHASE_MAIN) {
        uint8_t cid = PZL_NONE_U8;
        if (action.kind >= PZL_ACT_PLAY_BASIC_TO_BENCH
                && action.kind <= PZL_ACT_PLAY_TRAINER) {
            int hpile = pzl_hand_pile(chooser);
            cid = pzl_find_first_in_pile_by_def(st, spec, hpile, action.a);
            pzl_remove_from_pile(st, hpile, cid);
            pzl_on_public_hand_pop(st, spec, chooser, cid);
        }
        switch (action.kind) {
            case PZL_ACT_PLAY_BASIC_TO_BENCH:
                pzl_vm_bench_from_zone(
                    st, spec, pzl_first_empty_bench_slot(st, chooser), cid, PZL_PICK_HAND);
                if (pzl_vm_deferred_trigger_len(st) > 0) {
                    pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_MAIN);
                }
                break;
            case PZL_ACT_EVOLVE:
                pzl_evolve_slot(st, action.slot, cid);
                pzl_vm_queue_hand_trigger(
                    st, spec, action.slot, cid, PZL_TRIG_ON_EVOLVE_FROM_HAND);
                pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_MAIN);
                break;
            case PZL_ACT_ATTACH_ENERGY:
                pzl_vm_attach_energy_from_zone(st, spec, action.slot, cid, PZL_PICK_HAND);
                st->header.flags[chooser] |= PZL_SEAT_FLAG_ENERGY_ATTACHED;
                if (pzl_vm_deferred_trigger_len(st) > 0) {
                    pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_MAIN);
                }
                break;
            case PZL_ACT_ATTACH_TOOL:
                pzl_attach_card_to_slot(st, action.slot, cid, PZL_ZONE_ATTACHED_TOOL);
                break;
            case PZL_ACT_PLAY_TRAINER: {
                const PzlCardDef* d = pzl_def_of(spec, cid);
                if (d->trainer_kind == PZL_TRAINER_STADIUM) {
                    st->header.flags[chooser] |= PZL_SEAT_FLAG_STADIUM_PLAYED;
                    pzl_play_stadium(st, chooser, cid);
                    pzl_vm_finish_or_triggers(st, spec, PZL_VM_CTX_MAIN);
                } else if (d->trainer_kind == PZL_TRAINER_SUPPORTER
                        || d->trainer_kind == PZL_TRAINER_ITEM) {
                    if (d->trainer_kind == PZL_TRAINER_SUPPORTER) {
                        st->header.flags[chooser] |= PZL_SEAT_FLAG_SUPPORTER_PLAYED;
                        for (int i = 0; i < 4; i++) {
                            st->piles[i].flags = (d->trait_mask >> (8 * i)) & 0xFFu;
                        }
                    }
                    pzl_play_trainer_to_resolution(st, chooser, cid);
                    pzl_vm_start_program(st, spec, d->trainer_program_id, chooser,
                        PZL_NONE_U8, PZL_NONE_U8, 0, cid, PZL_VM_CTX_MAIN);
                }
                break;
            }
            case PZL_ACT_USE_ABILITY: {
                PzlInPlay16* host = &st->board[action.slot];
                const PzlCardDef* d = pzl_def_of(spec, host->root_card);
                uint8_t root_card = host->root_card;
                uint16_t inc = host->incarnation;
                if (d->ability.named_group_bit != 255) {
                    st->ability_group_used[chooser] |= 1u << d->ability.named_group_bit;
                } else if (!d->ability.unlimited_per_turn) {
                    host->ability_used_mask |= 1u;
                }
                pzl_vm_start_program(st, spec, d->ability.program_id, chooser,
                    action.slot, PZL_NONE_U8, inc, root_card, PZL_VM_CTX_MAIN);
                break;
            }
            case PZL_ACT_RETREAT:
                pzl_begin_retreat_payment(st, spec, chooser, action.b,
                    pzl_effective_retreat_cost(st, spec, pzl_active_slot(chooser)));
                break;
            case PZL_ACT_ATTACK:
                if (st->board[pzl_active_slot(chooser)].special_conditions & PZL_COND_CONFUSED) {
                    PzlFrame32 f = {0};
                    f.actor_seat = chooser;
                    f.resume_tag = PZL_RESUME_ATTACK_CONFUSED_FLIP;
                    f.flags[0] = action.b;
                    pzl_push_frame(st, f);
                    pzl_await_chance(st, PZL_CHANCE_COIN_CONFUSED_ATTACK, 2);
                } else {
                    pzl_begin_attack_execution(st, spec, chooser, action.b);
                }
                break;
            case PZL_ACT_END_TURN:
                st->header.end_turn_after_effect = 0;
                st->header.prompt_kind = PZL_PROMPT_NONE;
                pzl_finish_attack_to_checkup(st);
                break;
            default:
                break;
        }
    } else if (phase == PZL_PHASE_AWAIT_PROMPT) {
        uint8_t prompt = st->header.prompt_kind;
        st->header.prompt_kind = PZL_PROMPT_NONE;
        switch (prompt) {
            case PZL_PROMPT_CHOOSE_MULLIGAN_DRAW_COUNT: {
                st->header.mulligan_draws_pending = 0;
                int drawn = pzl_draw_cards(st, chooser, action.b);
                bool has_basic = false;
                uint8_t cur = st->piles[pzl_hand_pile(chooser)].head;
                while (cur != PZL_NONE_U8) {
                    if (pzl_is_basic_creature(pzl_def_of(spec, cur))) {
                        has_basic = true;
                        break;
                    }
                    cur = st->cards[cur].next;
                }
                if (drawn > 0 && has_basic && pzl_first_empty_bench_slot(st, chooser) >= 0) {
                    st->header.setup_mulligan_phase = 1;
                    st->header.chooser = chooser;
                    st->header.phase = PZL_PHASE_SETUP_CHOOSE_BENCH;
                } else {
                    pzl_finish_setup_into_turn_one(st);
                }
                break;
            }
            case PZL_PROMPT_CHOOSE_TRIGGER:
                pzl_vm_resolve_trigger_choice(st, spec, action);
                break;
            case PZL_PROMPT_PROMOTE_BENCHED: {
                pzl_vm_switch_in_play(st, chooser, action.slot);
                const PzlFrame32* top = pzl_top_frame(st);
                if (top && top->resume_tag == PZL_RESUME_VM_EXEC) {
                    pzl_vm_run_loop(st, spec);
                } else {
                    st->header.pending_promote_mask &= ~(1u << chooser);
                    pzl_continue_promotions(st, spec);
                }
                break;
            }
            case PZL_PROMPT_CHOOSE_RETREAT_ENERGY: {
                PzlFrame32 f = pzl_pop_frame(st);
                uint8_t rem = f.flags[1];
                int act = pzl_active_slot(chooser);
                uint8_t ecid = pzl_find_attached_energy_by_def(st, spec, act, action.a);
                if (ecid != PZL_NONE_U8) {
                    uint8_t amt = pzl_def_of(spec, ecid)->energy_amount;
                    pzl_detach_card_from_slot(st, act, ecid);
                    pzl_push_discard(st, st->cards[ecid].owner, ecid);
                    rem = rem > amt ? rem - amt : 0;
                }
                pzl_begin_retreat_payment(st, spec, chooser, f.flags[0], rem);
                break;
            }
            case PZL_PROMPT_VM_CHOOSE_SLOT:
            case PZL_PROMPT_VM_CHOOSE_CARD_DEF:
            case PZL_PROMPT_VM_CHOOSE_COUNT:
            case PZL_PROMPT_VM_CONFIRM_TRIGGER:
                pzl_vm_apply_prompt_action(st, spec, prompt, action);
                break;
            default:
                break;
        }
    }
    return pzl_advance(st, spec);
}

PzlStepOutcome pzl_apply_chance(PzlMatchState* st, const PzlMatchSpec* spec,
        uint16_t outcome_idx) {
    st->scratch[PZL_SCRATCH_HIDDEN_COND_READ] = 0;
    uint8_t kind = st->header.chance_kind;
    st->header.chance_kind = PZL_CHANCE_NONE;
    st->header.chance_outcomes = 0;

    switch (kind) {
        case PZL_CHANCE_SETUP_SHUFFLE_AND_DEAL:
            pzl_deal_opening_hand(st, spec, 0);
            pzl_deal_opening_hand(st, spec, 1);
            st->header.chooser = st->header.first_seat;
            st->header.phase = PZL_PHASE_SETUP_CHOOSE_ACTIVE;
            break;
        case PZL_CHANCE_SETUP_REDRAW:
            pzl_deal_opening_hand(st, spec, st->header.chooser);
            st->header.phase = PZL_PHASE_SETUP_CHOOSE_ACTIVE;
            break;
        case PZL_CHANCE_COIN_CONFUSED_ATTACK: {
            st->header.rng_counter++;
            PzlFrame32 f = pzl_pop_frame(st);
            if (outcome_idx == 1) {
                pzl_begin_attack_execution(st, spec, f.actor_seat, f.flags[0]);
            } else {
                pzl_add_slot_damage(st, spec, pzl_active_slot(f.actor_seat), 30);
                pzl_finish_checkpoint(st, spec, true);
            }
            break;
        }
        case PZL_CHANCE_SHUFFLE_DECK:
        case PZL_CHANCE_VM_COIN_FLIP:
        case PZL_CHANCE_SHUFFLE_HAND_TO_BOTTOM:
            pzl_vm_apply_chance(st, spec, kind, outcome_idx);
            break;
        case PZL_CHANCE_CHECKUP_BURN_FLIP:
        case PZL_CHANCE_CHECKUP_SLEEP_FLIP: {
            st->header.rng_counter++;
            PzlFrame32 f = pzl_pop_frame(st);
            uint8_t bit = kind == PZL_CHANCE_CHECKUP_BURN_FLIP
                ? PZL_COND_BURNED : PZL_COND_ASLEEP;
            if (outcome_idx == 1 && st->board[f.flags[0]].incarnation) {
                st->board[f.flags[0]].special_conditions &= ~bit;
            }
            st->header.phase = PZL_PHASE_CHECKUP;
            break;
        }
        default:
            break;
    }
    return pzl_advance(st, spec);
}

PzlStepOutcome pzl_sample_chance(PzlMatchState* st, const PzlMatchSpec* spec, uint16_t* out_idx) {
    uint16_t n = st->header.chance_outcomes;
    uint16_t idx = 0;
    if (n >= 2) {
        uint64_t r = pzl_keyed_u64(st->header.run_seed, st->header.episode_id,
            PZL_RNG_COIN_FLIP, st->header.rng_counter);
        idx = n == 2 ? (r & 1ULL) : (r % n);
    }
    if (out_idx) {
        *out_idx = idx;
    }
    return pzl_apply_chance(st, spec, idx);
}

// Worlds 2026 Finals spec: Hedrick Dragapult ex vs Cassiraga Alakazam/Dudunsparce
static const PzlCondition W26_CONDS[] = {
    {PZL_COND_MORE_PRIZES_THAN_OPP, 0, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_BOARD_MATCHING, PZL_REL_ACTOR, 0, 0, {0, 0, 0, 0}, {PZL_BF_STAGE2, 0}},
    {PZL_COND_HAS_ZONE_MATCHING, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1,
        {PZL_CF_BASIC_ENERGY, 0, 0, 0}, {0, 0}},
    {PZL_COND_HOST_HAS_ENERGY, 0, 0, PZL_ELEM_DARKNESS, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_BOARD_MATCHING, PZL_REL_ACTOR, 0, 0, {0, 0, 0, 0}, {PZL_BF_DAMAGED, 0}},
    {PZL_COND_DECK_NON_EMPTY, PZL_REL_ACTOR, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_BENCH_SPACE, PZL_REL_ACTOR, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_HAND_DISCARDABLE, 0, 0, 2, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_DECK_NON_EMPTY, PZL_REL_ACTOR, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_OPP_PRIZES_AT_MOST, 0, 0, 3, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAND_NON_EMPTY, PZL_REL_OPPONENT, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_BENCH_CREATURE, PZL_REL_OPPONENT, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_ZONE_MATCHING, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1,
        {PZL_CF_NON_RULE_BOX_OR_BASIC_ENERGY, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_BOARD_MATCHING, PZL_REL_OPPONENT, 0, 0, {0, 0, 0, 0},
        {PZL_BF_HAS_ATTACHED_ENERGY, 0}},
    {PZL_COND_HAS_ZONE_MATCHING, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1,
        {PZL_CF_CREATURE_OR_BASIC_ENERGY, 0, 0, 0}, {0, 0}},
    {PZL_COND_OPP_KO_LAST_TURN, 0, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_CAN_EVOLUTION_SKIP, 0, 0, 0, {0, 0, 0, 0}, {0, 0}},
    {PZL_COND_HAS_BOARD_MATCHING, PZL_REL_OPPONENT, 0, 0, {0, 0, 0, 0},
        {PZL_BF_HAS_ATTACHED_ENERGY, 1}},
    {PZL_COND_HAS_ZONE_MATCHING, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1,
        {PZL_CF_ANY_CREATURE, 0, 0, 0}, {0, 0}},
};
static const PzlInstr W26_INS[] = {
    {PZL_OP_JUMP_IF, 0, 0, 0, 0, 0, 0, 2, {0}, {0},
        {PZL_COND_HOST_HAS_ELEMENT, 0, 0, PZL_ELEM_PSYCHIC, {0, 0, 0, 0}, {0, 0}}},
    {PZL_OP_JUMP, 0, 0, 0, 0, 0, 0, 6, {0}, {0}, {0}},
    {PZL_OP_JUMP_IF, 0, 0, 0, 0, 0, 0, 4, {0}, {0},
        {PZL_COND_HAS_BENCH_SPACE, PZL_REL_ACTOR, 0, 0, {0, 0, 0, 0}, {0, 0}}},
    {PZL_OP_JUMP, 0, 0, 0, 0, 0, 0, 6, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 2, 0, PZL_DEST_ACTOR_BENCH, 0,
        {PZL_CF_BASIC_CREATURE_OF_ELEMENT, PZL_ELEM_PSYCHIC, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 3, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_JUMP_IF, 0, 0, 0, 0, 0, 0, 3, {0}, {0},
        {PZL_COND_LAST_COUNT_POSITIVE, 0, 0, 0, {0, 0, 0, 0}, {0, 0}}},
    {PZL_OP_JUMP, 0, 0, 0, 0, 0, 0, 5, {0}, {0}, {0}},
    {PZL_OP_BOUNCE_OR_SHUFFLE_HOST, 1, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_SHUFFLE_HAND_INTO_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_JUMP_IF, 0, 0, 0, 0, 0, 0, 4, {0}, {0},
        {PZL_COND_OWN_PRIZES_EQUAL, 0, 0, 6, {0, 0, 0, 0}, {0, 0}}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 6, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_JUMP, 0, 0, 0, 0, 0, 0, 5, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 8, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_STAGE_CREATURE, 0, PZL_STAGE_BASIC, 0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_STAGE_CREATURE, 0, PZL_STAGE_STAGE1, 0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_STAGE_CREATURE, 0, PZL_STAGE_STAGE2, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_SHUFFLE_HAND_INTO_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_SHUFFLE_HAND_INTO_DECK, PZL_REL_OPPONENT, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 5, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_OPPONENT, 2, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_SHUFFLE_HAND_TO_BOTTOM_DECK, PZL_REL_OPPONENT, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_JUMP_IF, 0, 0, 0, 0, 0, 0, 3, {0}, {0},
        {PZL_COND_LAST_COUNT_POSITIVE, 0, 0, 0, {0, 0, 0, 0}, {0, 0}}},
    {PZL_OP_JUMP, 0, 0, 0, 0, 0, 0, 4, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_OPPONENT, 3, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_JUMP_IF, 0, 0, 0, 0, 0, 0, 2, {0}, {0},
        {PZL_COND_HAS_ZONE_MATCHING, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1,
            {PZL_CF_ANY_TRAINER, 0, 0, 0}, {0, 0}}},
    {PZL_OP_JUMP, 0, 0, 0, 0, 0, 0, 3, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_ANY_TRAINER, 0, 0, 0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_EVOLUTION_CREATURE, 0, 0, 0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_ANY_ENERGY, 0, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_REVEAL_OPP_HAND, 1, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_OPPONENT, PZL_PICK_HAND, 1, 2, 0, PZL_DEST_ZONE_OWNER_DISCARD,
        1, {PZL_CF_ITEM, 0, 0, 0}, {0}, {0}},
    {PZL_OP_REVEAL_OPP_HAND, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_HAND, 2, 2, 0, PZL_DEST_ACTOR_DISCARD, 0,
        {PZL_CF_ANY, 0, 0, 0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_ANY_CREATURE, 0, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 200, {0}, {0}, {0}},
    {PZL_OP_DISTRIBUTE_BENCH_COUNTERS, 6, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 60, {0}, {0}, {0}},
    {PZL_OP_APPLY_CONDITION, PZL_REL_OPPONENT, 4, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 10, {0}, {0}, {0}},
    {PZL_OP_ADD_SEAT_LOCK, PZL_EFFECT_ITEM_LOCK, 2, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 60, {0}, {0}, {0}},
    {PZL_OP_BOUNCE_OR_SHUFFLE_HOST, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_SUPPORTER, 0, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 10, {0}, {0}, {0}},
    {PZL_OP_SWITCH_ACTIVE, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 2, 1, PZL_DEST_SPLIT_HAND_AND_ATTACH,
        1, {PZL_CF_BASIC_ENERGY, 0, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_CHOOSE_BOARD_SLOT, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {PZL_BF_STAGE2, 0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1, 2, 0,
        PZL_DEST_ATTACH_TO_SELECTED_SLOT, 1, {PZL_CF_BASIC_ENERGY, 0, 0, 0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_NON_RULE_BOX_CREATURE, 0, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_FLIP_COIN_JUMP, 0, 0, 0, 0, 0, 0, 2, {0}, {0}, {0}},
    {PZL_OP_DISCARD_OPP_ENERGY, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DECK, 0, 2, 0, PZL_DEST_ACTOR_BENCH, 0,
        {PZL_CF_BASIC_CREATURE, 0, 0, 70}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1, 5, 0, PZL_DEST_ACTOR_DECK, 1,
        {PZL_CF_ANY_CREATURE, 0, 0, 0}, {0}, {0}},
    {PZL_OP_SHUFFLE_DECK, PZL_REL_ACTOR, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 10, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 40, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_TOP_DECK_SPLIT, 2, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 70, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_MOVE_DAMAGE_COUNTERS, 3, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 20, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 90, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 3, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_BENCH_SNIPE_DAMAGE, 0, 0, 0, 0, 0, 0, 100, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 30, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 2, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PLACE_ACTIVE_COUNTERS_PER_HAND, 2, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DEAL_ACTIVE_DAMAGE, 0, 0, 0, 0, 0, 0, 100, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_SWITCH_ACTIVE, PZL_REL_OPPONENT, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1, 3, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_NON_RULE_BOX_OR_BASIC_ENERGY, 0, 0, 0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PICK_FROM_ZONE, PZL_REL_ACTOR, PZL_PICK_DISCARD, 1, 1, 0, PZL_DEST_ACTOR_HAND, 1,
        {PZL_CF_CREATURE_OR_BASIC_ENERGY, 0, 0, 0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_EVOLUTION_SKIP_BASIC_TO_STAGE2, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DISCARD_OPP_ENERGY, 1, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_PLACE_COUNTERS_ON_SELECTED_SLOT, 2, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_DRAW, PZL_REL_ACTOR, 4, 0, 0, 0, 0, 0, {0}, {0}, {0}},
    {PZL_OP_HALT, 0, 0, 0, 0, 0, 0, 0, {0}, {0}, {0}},
};
static const PzlCompiledProgram W26_PROGS[48] = {
    {NULL, 0, NULL, 0, &W26_INS[86], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[88], 2, 6},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[90], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[92], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[92], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[50], 3, 7},
    {&W26_CONDS[3], 2, NULL, 0, &W26_INS[94], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[53], 3, 7},
    {NULL, 0, NULL, 0, &W26_INS[56], 3, 7},
    {NULL, 0, NULL, 0, &W26_INS[66], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[96], 2, 6},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[7], 6, 10},
    {NULL, 0, NULL, 0, &W26_INS[98], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[59], 3, 7},
    {NULL, 0, NULL, 0, &W26_INS[62], 3, 7},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[100], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[102], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[65], 3, 7},
    {NULL, 0, NULL, 0, &W26_INS[104], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[106], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[108], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[100], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[110], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[34], 4, 8},
    {NULL, 0, NULL, 0, &W26_INS[104], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[104], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[13], 6, 10},
    {&W26_CONDS[11], 1, NULL, 0, &W26_INS[112], 2, 6},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[68], 3, 7},
    {&W26_CONDS[0], 3, NULL, 0, &W26_INS[71], 3, 7},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[19], 5, 9},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[38], 4, 8},
    {&W26_CONDS[12], 1, NULL, 0, &W26_INS[114], 2, 6},
    {&W26_CONDS[10], 1, NULL, 0, &W26_INS[42], 4, 8},
    {&W26_CONDS[5], 1, NULL, 0, &W26_INS[74], 3, 7},
    {&W26_CONDS[13], 1, NULL, 0, &W26_INS[77], 3, 7},
    {&W26_CONDS[5], 2, NULL, 0, &W26_INS[80], 3, 7},
    {&W26_CONDS[14], 1, NULL, 0, &W26_INS[116], 2, 6},
    {&W26_CONDS[7], 2, NULL, 0, &W26_INS[46], 4, 8},
    {&W26_CONDS[15], 1, NULL, 0, &W26_INS[24], 5, 9},
    {&W26_CONDS[9], 2, NULL, 0, &W26_INS[29], 5, 9},
    {&W26_CONDS[16], 1, NULL, 0, &W26_INS[118], 2, 6},
    {&W26_CONDS[17], 1, NULL, 0, &W26_INS[120], 2, 6},
    {&W26_CONDS[18], 1, NULL, 0, &W26_INS[83], 3, 7},
    {NULL, 0, NULL, 0, &W26_INS[106], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[122], 2, 6},
    {NULL, 0, NULL, 0, &W26_INS[0], 7, 11},
    {NULL, 0, NULL, 0, &W26_INS[124], 2, 6},
};
#define W26_NO_ATK {0, 0, {0, {0, 0, 0}, {0, 0, 0}}, 0, PZL_NO_PROGRAM}
#define W26_NO_AB {0, 0, 0, 255, PZL_NO_PROGRAM}
#define W26_NO_TR {0, 0, 255, PZL_NO_PROGRAM}
#define W26_NO_ATKS {W26_NO_ATK, W26_NO_ATK}
// Fields: id,sp,evo,sup,stg,tk,ek,el,hp,wk,res,ret,prz,rb,tera,ace,eonly,
// sp_act,t1s,eprov,eamt,pk,pp,tmask, atk[2], abil, trig, tprog
static const PzlCardDef W26_DEFS[42] = {
    {0,1,0,0,0,255,255,9,70,255,255,1,1,0,0,0,0,0,0,9,0,0,0,0,
        {{1,0,{1,{5,0,0},{1,0,0}},10,0},{1,0,{2,{2,5,0},{1,1,0}},40,1}},
        W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {1,2,1,0,1,255,255,9,90,255,255,1,1,0,0,0,0,0,0,9,0,0,0,0,
        {{1,0,{2,{2,5,0},{1,1,0}},70,3},W26_NO_ATK},{1,0,0,255,2},W26_NO_TR,PZL_NO_PROGRAM},
    {2,3,2,0,2,255,255,9,320,255,255,1,2,1,1,0,0,0,0,9,0,0,0,8,
        {{1,0,{1,{0,0,0},{0,0,0}},70,4},{1,0,{2,{2,5,0},{1,1,0}},200,5}},
        W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {3,4,0,0,0,255,255,5,110,7,6,1,1,0,0,0,0,0,0,5,0,0,0,0,
        {{1,0,{2,{5,0,0},{1,0,0}},60,7},W26_NO_ATK},{1,0,0,255,6},W26_NO_TR,PZL_NO_PROGRAM},
    {4,5,0,0,0,255,255,1,30,2,255,0,1,0,0,0,0,0,0,1,0,0,0,0,
        {{1,0,{0,{0,0,0},{0,0,0}},10,8},W26_NO_ATK},W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {5,6,0,0,0,255,255,0,70,6,255,1,1,0,0,0,0,0,0,0,0,0,0,0,
        {{1,0,{1,{0,0,0},{0,0,0}},0,9},{1,0,{2,{0,0,0},{0,0,0}},20,10}},
        W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {6,7,6,0,1,255,255,0,140,6,255,3,1,0,0,0,0,0,0,0,0,0,0,0,
        {{1,0,{3,{0,0,0},{0,0,0}},90,12},W26_NO_ATK},{1,0,0,255,11},W26_NO_TR,PZL_NO_PROGRAM},
    {7,8,0,0,0,255,255,0,170,6,255,1,2,1,0,0,0,0,0,0,0,0,0,0,
        {{1,0,{3,{0,0,0},{0,0,0}},60,13},W26_NO_ATK},W26_NO_AB,{1,1,1,14},PZL_NO_PROGRAM},
    {8,9,0,0,0,255,255,7,210,6,255,1,2,1,0,0,0,0,0,7,0,0,0,0,
        {{1,0,{3,{0,0,0},{0,0,0}},0,16},W26_NO_ATK},{1,0,1,0,15},W26_NO_TR,PZL_NO_PROGRAM},
    {9,10,0,0,0,255,255,5,50,7,6,1,1,0,0,0,0,0,0,5,0,0,0,0,
        {{1,0,{1,{5,0,0},{1,0,0}},10,17},W26_NO_ATK},W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {10,11,10,0,1,255,255,5,80,7,6,1,1,0,0,0,0,0,0,5,0,0,0,0,
        {{1,0,{1,{5,0,0},{1,0,0}},30,18},W26_NO_ATK},W26_NO_AB,{2,1,255,19},PZL_NO_PROGRAM},
    {11,12,11,0,2,255,255,5,140,7,6,1,1,0,0,0,0,0,0,5,0,0,0,0,
        {{1,0,{1,{5,0,0},{1,0,0}},0,20},W26_NO_ATK},W26_NO_AB,{2,1,255,21},PZL_NO_PROGRAM},
    {12,13,0,0,0,255,255,8,110,2,1,1,1,0,0,0,0,0,0,8,0,4,0,0,
        {{1,0,{3,{8,0,0},{1,0,0}},100,22},W26_NO_ATK},W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {13,14,0,0,0,255,255,5,70,8,255,1,1,0,0,0,0,0,0,5,0,0,0,0,
        {{1,0,{1,{0,0,0},{0,0,0}},0,23},{1,0,{1,{5,0,0},{1,0,0}},30,24}},
        W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {14,15,0,0,0,255,255,1,80,2,255,1,1,0,0,0,0,0,0,1,0,1,0,0,
        {{1,0,{2,{0,0,0},{0,0,0}},30,25},W26_NO_ATK},W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {15,16,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,26},
    {16,17,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,27},
    {17,18,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,28},
    {18,19,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,29},
    {19,20,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,30},
    {20,21,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,31},
    {21,22,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,32},
    {22,23,0,1,255,1,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,33},
    {23,24,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,34},
    {24,25,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,35},
    {25,26,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,36},
    {26,27,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,37},
    {27,28,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,38},
    {28,29,0,1,255,0,255,0,0,255,255,0,1,0,0,1,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,39},
    {29,30,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,40},
    {30,31,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,41},
    {31,32,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,42},
    {32,33,0,1,255,0,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,43},
    {33,34,0,1,255,3,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,2,2,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {34,35,0,1,255,3,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,{4,0,255,44},PZL_NO_PROGRAM},
    {35,36,0,1,255,2,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,0,0,0,
        W26_NO_ATKS,W26_NO_AB,{5,0,255,45},PZL_NO_PROGRAM},
    {36,37,0,1,255,2,255,0,0,255,255,0,1,0,0,0,0,0,0,0,0,3,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {37,38,0,2,255,255,0,2,0,255,255,0,1,0,0,0,0,0,0,2,1,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {38,39,0,2,255,255,0,7,0,255,255,0,1,0,0,0,0,0,0,7,1,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {39,40,0,2,255,255,0,5,0,255,255,0,1,0,0,0,0,0,0,5,1,0,0,0,
        W26_NO_ATKS,W26_NO_AB,W26_NO_TR,PZL_NO_PROGRAM},
    {40,41,0,2,255,255,1,5,0,255,255,0,1,0,0,0,0,0,0,5,1,0,0,0,
        W26_NO_ATKS,W26_NO_AB,{3,0,255,46},PZL_NO_PROGRAM},
    {41,42,0,2,255,255,1,0,0,255,255,0,1,0,0,1,0,0,0,0,1,0,0,0,
        W26_NO_ATKS,W26_NO_AB,{3,0,255,47},PZL_NO_PROGRAM},
};
static const uint16_t W26_CARD_TO_DEF[120] = {
     0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  3,
     3,  4,  4,  5,  6,  7,  8, 15, 15, 15, 15, 16,
    16, 16, 17, 17, 18, 23, 23, 23, 23, 24, 24, 24,
    24, 25, 25, 25, 25, 26, 26, 26, 27, 27, 27, 28,
    29, 35, 35, 37, 37, 37, 38, 38, 38, 39, 39, 39,
     9,  9,  9,  9, 10, 10, 10, 10, 11, 11, 11,  5,
     5,  5,  6,  6,  6, 12, 12, 13,  8, 14, 19, 19,
    19, 19, 20, 20, 20, 16, 16, 21, 22, 25, 25, 25,
    25, 23, 23, 23, 23, 30, 30, 30, 31, 31, 32, 33,
    33, 34, 36, 36, 36, 36, 40, 40, 40, 40, 39, 41
};

void pzl_w26_finals_spec_init(PzlMatchSpec* spec) {
    memset(spec, 0, sizeof(*spec));
    spec->format.ruleset = 1;
    spec->format.deck_size_per_seat = 60;
    spec->format.opening_hand_size = 7;
    spec->format.prizes_per_seat = 6;
    spec->format.bench_limit = 5;
    spec->n_defs = 42;
    spec->card_count = 120;
    spec->programs = W26_PROGS;
    spec->n_programs = 48;
    memcpy(spec->defs, W26_DEFS, sizeof(W26_DEFS));
    memcpy(spec->card_to_def, W26_CARD_TO_DEF, sizeof(W26_CARD_TO_DEF));
}
// Redacted RL observation, heuristic bot, and render state
int pzl_attack_dmg_hint(const PzlMatchState* st, const PzlMatchSpec* spec,
        uint8_t seat, uint8_t attack_idx) {
    int slot = pzl_active_slot(seat);
    if (!st->board[slot].incarnation || attack_idx >= 2) {
        return 0;
    }
    const PzlCardDef* d = pzl_def_of(spec, st->board[slot].root_card);
    return d->attacks[attack_idx].present ? d->attacks[attack_idx].base_damage : 0;
}

void pzl_encode_obs(const PzlMatchState* st, const PzlMatchSpec* spec,
        const PzlActionList* legal, uint8_t viewer, int decisions,
        int decision_limit, float* obs, uint8_t* mask) {
    memset(obs, 0, PZL_RL_OBS_SIZE * sizeof(float));
    memset(mask, 0, PZL_RL_NUM_ACTIONS);

    uint8_t opp = pzl_opp(viewer);
    bool acting = st->header.phase != PZL_PHASE_TERMINAL && st->header.chooser == viewer;
    float n_defs = spec->n_defs > 0 ? spec->n_defs : 1.0f;
    float max_prizes = spec->format.prizes_per_seat > 0 ? spec->format.prizes_per_seat : 1.0f;
    float max_deck = spec->format.deck_size_per_seat > 0 ? spec->format.deck_size_per_seat : 1.0f;
    float dlim = decision_limit > 0 ? decision_limit : 256.0f;
    float oh = st->piles[pzl_hand_pile(viewer)].len / 15.0f;
    float eh = st->piles[pzl_hand_pile(opp)].len / 15.0f;

    obs[0] = acting ? 1.0f : 0.0f;
    obs[1] = st->header.active_seat == viewer ? 1.0f : 0.0f;
    obs[2] = st->header.turn < 50 ? st->header.turn / 50.0f : 1.0f;
    obs[3] = decisions < decision_limit ? decisions / dlim : 1.0f;
    obs[4] = st->piles[pzl_prize_pile(viewer)].len / max_prizes;
    obs[5] = st->piles[pzl_prize_pile(opp)].len / max_prizes;
    obs[6] = st->piles[pzl_deck_pile(viewer)].len / max_deck;
    obs[7] = st->piles[pzl_deck_pile(opp)].len / max_deck;
    obs[8] = oh < 1.0f ? oh : 1.0f;
    obs[9] = eh < 1.0f ? eh : 1.0f;
    obs[10] = st->piles[pzl_discard_pile(viewer)].len / max_deck;
    obs[11] = st->piles[pzl_discard_pile(opp)].len / max_deck;

    for (int bit = 0; bit < 5; bit++) {
        obs[12 + bit] = (st->header.flags[viewer] & (1u << bit)) ? 1.0f : 0.0f;
        obs[17 + bit] = (st->header.flags[opp] & (1u << bit)) ? 1.0f : 0.0f;
    }
    if (st->header.stadium_card != PZL_NONE_U8) {
        obs[22] = 1.0f;
        obs[23] = st->header.stadium_owner == viewer ? 1.0f : -1.0f;
        obs[24] = (spec->card_to_def[st->header.stadium_card] + 1) / n_defs;
    }
    int legal_n = (acting && legal)
        ? (legal->len < PZL_RL_MAX_OPTS ? legal->len : PZL_RL_MAX_OPTS) : 0;
    obs[25] = legal_n / (float)PZL_RL_MAX_OPTS;
    obs[26 + (st->header.phase < 10 ? st->header.phase : 9)] = 1.0f;
    static const uint8_t p_bucket[21] = {
        0, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 9, 10, 10, 11, 9
    };
    int pk = st->header.prompt_kind;
    obs[36 + (pk < 21 ? p_bucket[pk] : 11)] = 1.0f;

    int vbase = pzl_active_slot(viewer);
    int obase_s = pzl_active_slot(opp);
    int rel_slots[12] = {
        vbase, vbase + 1, vbase + 2, vbase + 3, vbase + 4, vbase + 5,
        obase_s, obase_s + 1, obase_s + 2, obase_s + 3, obase_s + 4, obase_s + 5
    };
    uint8_t vis_mask = PZL_REVEAL_PUBLIC | pzl_reveal_bit(viewer);
    for (int i = 0; i < 12; i++) {
        int s = rel_slots[i];
        int base = PZL_RL_GLOBAL_DIM + i * PZL_RL_SLOT_DIM;
        if (!st->board[s].incarnation) {
            continue;
        }
        obs[base] = 1.0f;
        uint8_t rcid = st->board[s].root_card;
        if (!(st->cards[rcid].reveal_mask & vis_mask)) {
            obs[base + 1] = 1.0f;
            continue;
        }
        const PzlCardDef* d = pzl_def_of(spec, rcid);
        float max_hp = d->hp > 0 ? d->hp : 1.0f;
        float dmg = st->board[s].damage;
        float hp_rem = max_hp > dmg ? max_hp - dmg : 0.0f;
        obs[base + 2] = (d->id + 1) / n_defs;
        obs[base + 3] = hp_rem < 340.0f ? hp_rem / 340.0f : 1.0f;
        obs[base + 4] = dmg < 340.0f ? dmg / 340.0f : 1.0f;
        obs[base + 5] = max_hp < 340.0f ? max_hp / 340.0f : 1.0f;
        obs[base + 6] = d->stage == PZL_STAGE_STAGE2 ? 1.0f
            : (d->stage == PZL_STAGE_STAGE1 ? 0.5f : 0.0f);
        obs[base + 7] = d->element == PZL_ELEM_COLORLESS ? 1.0f : d->element / 10.0f;
        obs[base + 8] = d->retreat_cost < 4 ? d->retreat_cost / 4.0f : 1.0f;
        obs[base + 9] = d->prize_value < 3 ? d->prize_value / 3.0f : 1.0f;
        int n_ene = 0;
        int n_tool = 0;
        for (uint8_t cur = st->board[s].attach_head; cur != PZL_NONE_U8;
                cur = st->cards[cur].next) {
            n_ene += st->cards[cur].zone == PZL_ZONE_ATTACHED_ENERGY;
            n_tool += st->cards[cur].zone == PZL_ZONE_ATTACHED_TOOL;
        }
        obs[base + 10] = n_ene < 6 ? n_ene / 6.0f : 1.0f;
        obs[base + 11] = n_tool < 2 ? n_tool / 2.0f : 1.0f;
        uint8_t sc = st->board[s].special_conditions;
        obs[base + 12] = sc ? 1.0f : 0.0f;
        obs[base + 13] = (sc & (PZL_COND_ASLEEP | PZL_COND_PARALYZED)) ? 1.0f : 0.0f;
        obs[base + 14] = (sc & (PZL_COND_CONFUSED | PZL_COND_BURNED | PZL_COND_POISONED))
            ? 1.0f : 0.0f;
        obs[base + 15] = (st->board[s].ability_used_mask ? 0.5f : 0.0f)
            + ((st->board[s].flags & PZL_SLOT_CANT_EVOLVE_THIS_TURN) ? 0.5f : 0.0f);
    }

    int hbase = PZL_RL_GLOBAL_DIM + PZL_RL_BOARD_SLOTS * PZL_RL_SLOT_DIM;
    int hpiles[3] = {pzl_hand_pile(viewer), pzl_discard_pile(viewer), pzl_discard_pile(opp)};
    for (int p = 0; p < 3; p++) {
        for (uint8_t cur = st->piles[hpiles[p]].head; cur != PZL_NONE_U8;
                cur = st->cards[cur].next) {
            int b = spec->card_to_def[cur];
            if (b >= PZL_RL_HIST_DEFS) {
                b = PZL_RL_HIST_DEFS - 1;
            }
            obs[hbase + p * PZL_RL_HIST_DEFS + b] += 0.25f;
        }
    }

    if (!acting || legal_n <= 0) {
        mask[PZL_RL_PASS_ACTION] = 1;
        return;
    }
    int obase = hbase + 3 * PZL_RL_HIST_DEFS;
    for (int i = 0; i < legal_n; i++) {
        mask[i] = 1;
        PzlAction act = legal->items[i];
        uint32_t kb = act.kind < 32 ? (1u << act.kind) : 0u;
        float* row = &obs[obase + i * PZL_RL_OPT_DIM];
        row[0] = 1.0f;
        row[1] = (act.kind + 1) / 20.0f;
        row[2] = act.kind == PZL_ACT_ATTACK ? 1.0f : 0.0f;
        row[3] = (act.kind >= PZL_ACT_EVOLVE && act.kind <= PZL_ACT_ATTACH_TOOL) ? 1.0f : 0.0f;
        row[4] = (kb & ((1u << PZL_ACT_SETUP_PLACE_ACTIVE) | (1u << PZL_ACT_SETUP_PLACE_BENCH)
            | (1u << PZL_ACT_PLAY_BASIC_TO_BENCH) | (1u << PZL_ACT_PLAY_TRAINER))) ? 1.0f : 0.0f;
        row[5] = (kb & ((1u << PZL_ACT_DONE) | (1u << PZL_ACT_END_TURN)
            | (1u << PZL_ACT_MULLIGAN))) ? 1.0f : 0.0f;
        bool has_def = (kb & ((1u << PZL_ACT_SETUP_PLACE_ACTIVE)
            | (1u << PZL_ACT_SETUP_PLACE_BENCH) | (1u << PZL_ACT_PLAY_BASIC_TO_BENCH)
            | (1u << PZL_ACT_EVOLVE) | (1u << PZL_ACT_ATTACH_ENERGY)
            | (1u << PZL_ACT_ATTACH_TOOL) | (1u << PZL_ACT_PLAY_TRAINER)
            | (1u << PZL_ACT_CHOOSE_CARD_DEF))) != 0;
        if (has_def && act.a < spec->n_defs) {
            const PzlCardDef* d = &spec->defs[act.a];
            row[6] = (act.a + 1) / n_defs;
            row[10] = (d->supertype + 1) / 3.0f;
            row[11] = d->supertype == PZL_SUPERTYPE_CREATURE
                ? (d->hp < 340 ? d->hp / 340.0f : 1.0f)
                : (d->supertype == PZL_SUPERTYPE_ENERGY ? 1.0f : 0.5f);
        }
        int abs_slot = (kb & ((1u << PZL_ACT_EVOLVE) | (1u << PZL_ACT_ATTACH_ENERGY)
            | (1u << PZL_ACT_ATTACH_TOOL) | (1u << PZL_ACT_USE_ABILITY)
            | (1u << PZL_ACT_CHOOSE_SLOT))) ? act.slot
            : act.kind == PZL_ACT_RETREAT ? act.b
            : act.kind == PZL_ACT_ATTACK ? vbase : -1;
        if (abs_slot >= 0) {
            for (int r = 0; r < 12; r++) {
                if (rel_slots[r] == abs_slot) {
                    row[7] = (r + 1) / 12.0f;
                    break;
                }
            }
        }
        int sub = (kb & ((1u << PZL_ACT_ATTACK) | (1u << PZL_ACT_RETREAT)
            | (1u << PZL_ACT_CHOOSE_COUNT) | (1u << PZL_ACT_CHOOSE_PRIZE_INDEX))) ? act.b : 0;
        row[8] = sub < 6 ? sub / 6.0f : 1.0f;
        if (act.kind == PZL_ACT_ATTACK) {
            int dmg = pzl_attack_dmg_hint(st, spec, viewer, act.b);
            row[9] = dmg < 200 ? dmg / 200.0f : 1.0f;
        }
    }
}

uint64_t pzl_xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

int pzl_pick_bot_action(const PzlMatchState* st, const PzlMatchSpec* spec,
        const PzlActionList* legal, int opponent_kind, uint64_t* bot_rng) {
    int n = legal->len < PZL_RL_MAX_OPTS ? legal->len : PZL_RL_MAX_OPTS;
    if (n <= 1) {
        return 0;
    }
    if (opponent_kind != 1) {
        return pzl_xorshift64(bot_rng) % (uint64_t)n;
    }
    static const int scores[20] = {
        450, 420, 50, 650, 800, 700, 600, 550, 500, 150,
        1000, 10, 300, 300, 300, 300, 100, 10, 100, 100
    };
    int best_s = -1000000;
    int best_idx = 0;
    int ties = 0;
    for (int i = 0; i < n; i++) {
        PzlAction a = legal->items[i];
        int s = a.kind < 20 ? scores[a.kind] : 100;
        if (a.kind == PZL_ACT_ATTACK) {
            s += pzl_attack_dmg_hint(st, spec, st->header.chooser, a.b);
        }
        if (s > best_s) {
            best_s = s;
            best_idx = i;
            ties = 1;
        } else if (s == best_s) {
            ties++;
            if ((int)(pzl_xorshift64(bot_rng) % (uint64_t)ties) == 0) {
                best_idx = i;
            }
        }
    }
    return best_idx;
}

void pzl_extract_render_state(const PzlMatchState* st, const PzlMatchSpec* spec,
        int legal_count, PzlRenderState* out) {
    memset(out, 0, sizeof(*out));
    out->turn = st->header.turn;
    out->phase = st->header.phase;
    out->terminal = st->header.phase == PZL_PHASE_TERMINAL;
    out->chooser = out->terminal ? -1 : st->header.chooser;
    out->active_seat = st->header.active_seat;
    out->winner = st->header.outcome == PZL_OUTCOME_P0 ? 0
        : (st->header.outcome == PZL_OUTCOME_P1 ? 1 : -1);
    out->legal_count = out->terminal ? 0 : legal_count;
    for (uint8_t s = 0; s < 2; s++) {
        out->prizes[s] = st->piles[pzl_prize_pile(s)].len;
        out->hand[s] = st->piles[pzl_hand_pile(s)].len;
        out->deck[s] = st->piles[pzl_deck_pile(s)].len;
        out->discard[s] = st->piles[pzl_discard_pile(s)].len;
    }
    for (int i = 0; i < 12; i++) {
        int s = (i < 6 ? 0 : 9) + (i % 6);
        if (!st->board[s].incarnation) {
            continue;
        }
        const PzlCardDef* d = pzl_def_of(spec, st->board[s].root_card);
        int ene = 0;
        for (uint8_t cur = st->board[s].attach_head; cur != PZL_NONE_U8;
                cur = st->cards[cur].next) {
            ene += st->cards[cur].zone == PZL_ZONE_ATTACHED_ENERGY;
        }
        out->slots[i].occupied = 1;
        out->slots[i].def_id = d->id;
        out->slots[i].hp = d->hp;
        out->slots[i].damage = st->board[s].damage;
        out->slots[i].energy = ene;
        out->slots[i].stage = d->stage == PZL_STAGE_STAGE2 ? 2
            : (d->stage == PZL_STAGE_STAGE1 ? 1 : 0);
        out->slots[i].conditions = st->board[s].special_conditions;
    }
}

// Deutan-safe high-contrast palette: blue vs amber paired with text labels.
Color PZL_BG = {16, 22, 30, 255};
Color PZL_PANEL = {26, 35, 46, 255};
Color PZL_CARD = {230, 237, 243, 255};
Color PZL_INK = {18, 24, 32, 255};
Color PZL_P0 = {78, 161, 243, 255};
Color PZL_P1 = {245, 176, 65, 255};
Color PZL_MUTED = {160, 176, 192, 255};

PzlMatchSpec g_pzl_w26_spec;
int g_pzl_spec_ready = 0;

struct Log {
    float perf;
    float score;
    float policy_0_score;
    float draw_rate;
    float episode_return;
    float episode_length;
    float decisions;
    float prizes_taken;
    float truncated;
    float n;
};

struct Env {
    Log log;
    Agent agents[2];
    int tag;
    int boundary_reached;
    int num_agents;

    const PzlMatchSpec* spec;
    PzlMatchState state;
    PzlActionList legal;
    int selfplay;
    int side;
    int opponent;
    int decision_limit;
    float prize_reward;

    int learner_seat;
    int slot_for_seat[2];
    int decisions;
    int terminal;
    int truncated;
    int winner;
    int last_prizes[2];
    int tick;
    float ep_return[2];
    uint64_t episode_seq;
    uint64_t bot_rng;
    int pending_reset;
    int have_window;

    unsigned int rng;
};

void puf_set_bot_policy(Env* env, int bot_policy) {
    env->opponent = bot_policy;
}

uint32_t pzl_rng(Env* env) {
    uint32_t x = env->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    env->rng = x;
    return x;
}

int pzl_actor_slot(Env* env) {
    return env->selfplay ? env->slot_for_seat[env->state.header.chooser == 1] : 0;
}

void pzl_settle(Env* env, PzlStepOutcome out) {
    int guard = 0;
    while (out.kind == PZL_STEP_CHANCE && guard < 4096) {
        out = pzl_sample_chance(&env->state, env->spec, NULL);
        guard++;
    }
    assert(guard < 4096);
    if (out.kind == PZL_STEP_TERMINAL) {
        env->terminal = 1;
        env->truncated = 0;
        env->winner = out.outcome == PZL_OUTCOME_P0 ? 0
            : out.outcome == PZL_OUTCOME_P1 ? 1 : -1;
        env->legal.len = 0;
        return;
    }
    pzl_fill_legal_actions(&env->state, env->spec, &env->legal);
    assert(env->legal.len > 0);
}

void pzl_apply_idx(Env* env, int action_idx) {
    assert(env->legal.len > 0);
    if (action_idx < 0) {
        action_idx = 0;
    }
    if (action_idx >= env->legal.len) {
        action_idx = env->legal.len - 1;
    }
    PzlStepOutcome out = pzl_apply_action(
        &env->state, env->spec, env->legal.items[action_idx]);
    env->decisions++;
    if (out.kind != PZL_STEP_TERMINAL && env->decisions >= env->decision_limit) {
        env->terminal = 1;
        env->truncated = 1;
        env->winner = -1;
        env->legal.len = 0;
        return;
    }
    pzl_settle(env, out);
}

void pzl_run_bot_turns(Env* env) {
    if (env->selfplay) {
        return;
    }
    int bot_seat = 1 - env->learner_seat;
    while (!env->terminal && env->state.header.chooser == bot_seat) {
        pzl_apply_idx(env, pzl_pick_bot_action(
            &env->state, env->spec, &env->legal, env->opponent, &env->bot_rng));
    }
}

void pzl_prizes_taken(Env* env, int out[2]) {
    int init = env->spec->format.prizes_per_seat;
    int p0 = init - env->state.piles[3].len;
    int p1 = init - env->state.piles[8].len;
    out[0] = p0 > 0 ? p0 : 0;
    out[1] = p1 > 0 ? p1 : 0;
}

void pzl_encode_all(Env* env) {
    if (!env->selfplay) {
        pzl_encode_obs(&env->state, env->spec, &env->legal, env->learner_seat,
            env->decisions, env->decision_limit,
            env->agents[0].observations, env->agents[0].action_mask);
        return;
    }
    for (int seat = 0; seat < 2; seat++) {
        int slot = env->slot_for_seat[seat];
        pzl_encode_obs(&env->state, env->spec, &env->legal, seat,
            env->decisions, env->decision_limit,
            env->agents[slot].observations, env->agents[slot].action_mask);
    }
}

void puf_init(Env* env, Dict* kwargs) {
    env->rng = env->rng * 2654435761u + 12345u;
    if (!env->rng) {
        env->rng = 1u;
    }
    if (!g_pzl_spec_ready) {
        pzl_w26_finals_spec_init(&g_pzl_w26_spec);
        g_pzl_spec_ready = 1;
    }
    env->spec = &g_pzl_w26_spec;
    env->selfplay = dict_get(kwargs, "selfplay");
    env->side = dict_get(kwargs, "side");
    env->opponent = dict_get(kwargs, "opponent");
    env->decision_limit = dict_get(kwargs, "decision_limit");
    assert(env->decision_limit >= 16);
    env->prize_reward = dict_get(kwargs, "prize_reward");
    env->num_agents = env->selfplay ? 2 : 1;
    env->agents[0].policy = 0;
    if (env->num_agents > 1) {
        env->agents[1].policy = 1;
    }
    env->episode_seq = 0;
    env->pending_reset = 0;
    env->have_window = 0;
}

void puf_reset(Env* env) {
    for (int s = 0; s < env->num_agents; s++) {
        *env->agents[s].rewards = 0.0f;
        *env->agents[s].terminals = 0.0f;
        env->ep_return[s] = 0.0f;
    }
    int side = env->side == 1 ? 0 : env->side == 2 ? 1 : (pzl_rng(env) & 1);
    env->learner_seat = side;
    if (env->selfplay) {
        env->slot_for_seat[0] = side;
        env->slot_for_seat[1] = 1 - side;
    } else {
        env->slot_for_seat[side] = 0;
        env->slot_for_seat[1 - side] = 0;
    }
    for (int tries = 0; tries < 8; tries++) {
        uint8_t first = pzl_rng(env) & 1;
        uint64_t hi = pzl_rng(env);
        uint64_t lo = pzl_rng(env);
        uint64_t seed = (hi << 32) ^ lo ^ 0x9E3779B97F4A7C15ULL;
        if (!seed) {
            seed = 1ULL;
        }
        uint64_t ep = env->episode_seq++;
        pzl_state_init(&env->state, env->spec, seed, ep, first);
        env->decisions = 0;
        env->terminal = 0;
        env->truncated = 0;
        env->winner = -1;
        env->legal.len = 0;
        uint64_t mix = seed ^ (ep * 0x9E3779B97F4A7C15ULL) ^ 0xA0761D6478BD642FULL;
        env->bot_rng = mix ? mix : 1ULL;
        pzl_settle(env, pzl_advance(&env->state, env->spec));
        pzl_run_bot_turns(env);
        if (!env->terminal) {
            break;
        }
    }
    pzl_prizes_taken(env, env->last_prizes);
    env->tick = 0;
    env->pending_reset = 0;
    pzl_encode_all(env);
}

void puf_step(Env* env) {
    if (env->pending_reset) {
        puf_reset(env);
        return;
    }
    for (int s = 0; s < env->num_agents; s++) {
        *env->agents[s].rewards = 0.0f;
        *env->agents[s].terminals = 0.0f;
    }
    int action = env->agents[pzl_actor_slot(env)].actions[0];
    if (action < 0) {
        return;
    }
    if (action >= PZL_RL_MAX_OPTS) {
        action = 0;
    }
    if (!env->terminal) {
        pzl_apply_idx(env, action);
        pzl_run_bot_turns(env);
    }
    env->tick++;

    int cur_prizes[2];
    pzl_prizes_taken(env, cur_prizes);
    int dp0 = cur_prizes[0] - env->last_prizes[0];
    int dp1 = cur_prizes[1] - env->last_prizes[1];
    env->last_prizes[0] = cur_prizes[0];
    env->last_prizes[1] = cur_prizes[1];

    if (env->prize_reward != 0.0f && (dp0 || dp1)) {
        if (env->selfplay) {
            float r0 = env->prize_reward * (dp0 - dp1);
            *env->agents[env->slot_for_seat[0]].rewards += r0;
            *env->agents[env->slot_for_seat[1]].rewards -= r0;
        } else {
            int d_own = env->learner_seat == 0 ? (dp0 - dp1) : (dp1 - dp0);
            *env->agents[0].rewards += env->prize_reward * d_own;
        }
    }
    if (!env->terminal) {
        for (int s = 0; s < env->num_agents; s++) {
            env->ep_return[s] += *env->agents[s].rewards;
        }
        pzl_encode_all(env);
        return;
    }

    float perf = 0.5f;
    float score = 0.0f;
    if (env->winner == 0 || env->winner == 1) {
        if (env->selfplay) {
            int wslot = env->slot_for_seat[env->winner];
            *env->agents[wslot].rewards += 1.0f;
            *env->agents[1 - wslot].rewards -= 1.0f;
            perf = wslot == 0 ? 1.0f : 0.0f;
            score = wslot == 0 ? 1.0f : -1.0f;
        } else {
            bool won = env->winner == env->learner_seat;
            *env->agents[0].rewards += won ? 1.0f : -1.0f;
            perf = won ? 1.0f : 0.0f;
            score = won ? 1.0f : -1.0f;
        }
    }
    for (int s = 0; s < env->num_agents; s++) {
        *env->agents[s].terminals = 1.0f;
        env->ep_return[s] += *env->agents[s].rewards;
    }
    env->log.perf += perf;
    env->log.score += score;
    env->log.policy_0_score += perf;
    env->log.draw_rate += (env->winner != 0 && env->winner != 1);
    env->log.episode_return += env->ep_return[0];
    env->log.episode_length += env->tick;
    env->log.decisions += env->decisions;
    env->log.prizes_taken += cur_prizes[env->learner_seat == 0 ? 0 : 1];
    env->log.truncated += env->truncated;
    env->log.n += 1.0f;

    if (env->have_window) {
        env->pending_reset = 1;
        pzl_encode_all(env);
        return;
    }
    float saved_r[2] = {0.0f, 0.0f};
    float saved_t[2] = {0.0f, 0.0f};
    for (int s = 0; s < env->num_agents; s++) {
        saved_r[s] = *env->agents[s].rewards;
        saved_t[s] = *env->agents[s].terminals;
    }
    puf_reset(env);
    for (int s = 0; s < env->num_agents; s++) {
        *env->agents[s].rewards = saved_r[s];
        *env->agents[s].terminals = saved_t[s];
    }
}

const char* pzl_card_name(int def_id) {
    static const char* w26[42] = {
        "Dreepy", "Drakloak", "Dragapult ex", "Munkidori", "Budew",
        "Dunsparce", "Dudunsparce", "Meowth ex", "Fezandipiti ex", "Abra",
        "Kadabra", "Alakazam", "Genesect", "Dedenne", "Shaymin",
        "Lillie's Determination", "Boss's Orders", "Crispin",
        "Rosa's Encouragement", "Dawn", "Hilda", "Lana's Aid", "Eri",
        "Poke Pad", "Crushing Hammer", "Buddy-Buddy Poffin",
        "Night Stretcher", "Ultra Ball", "Unfair Stamp", "Special Red Card",
        "Rare Candy", "Enhanced Hammer", "Sacred Ash", "Air Balloon",
        "Lucky Helmet", "Risky Ruins", "Battle Cage", "Fire Energy",
        "Darkness Energy", "Psychic Energy", "Telepathic Psychic Energy",
        "Enriching Energy"
    };
    return (def_id >= 0 && def_id < 42) ? w26[def_id] : TextFormat("#%d", def_id);
}

void puf_render(Env* env) {
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    if (!IsWindowReady()) {
        InitWindow(960, 620, "PufferLib Prizeline");
#ifndef PLATFORM_WEB
        SetTargetFPS(60);
#endif
        env->have_window = 1;
    }
    PzlRenderState st;
    pzl_extract_render_state(&env->state, env->spec, env->legal.len, &st);

    const char* phase_name = st.phase <= PZL_PHASE_SETUP_DEAL_PRIZES ? "SETUP"
        : st.phase == PZL_PHASE_MAIN ? "MAIN"
        : st.phase == PZL_PHASE_AWAIT_PROMPT ? "PROMPT"
        : st.phase == PZL_PHASE_TERMINAL ? "DONE" : "WAIT";
    int shown = st.legal_count < 9 ? st.legal_count : 9;
    int human = IsKeyDown(KEY_LEFT_SHIFT);
    int chosen = -1;
    Vector2 mouse = GetMousePosition();
    if (human && !st.terminal) {
        for (int i = 0; i < shown; i++) {
            if (IsKeyPressed(KEY_ONE + i)) {
                chosen = i;
            }
        }
    }

    BeginDrawing();
    ClearBackground(PZL_BG);
    DrawText(TextFormat("PRIZELINE (worlds2026)  turn=%d  %s  chooser=P%d  legal=%d",
        st.turn, phase_name, st.chooser, st.legal_count), 20, 14, 18, PZL_CARD);
    if (env->state.header.stadium_card != PZL_NONE_U8) {
        int sdef = env->spec->card_to_def[env->state.header.stadium_card];
        DrawText(TextFormat("STADIUM: %.18s", pzl_card_name(sdef)), 690, 16, 15, PZL_MUTED);
    }

    for (int row = 0; row < 2; row++) {
        int seat = row == 0 ? 1 : 0;
        Color accent = seat == 0 ? PZL_P0 : PZL_P1;
        int acting = !st.terminal && st.chooser == seat;
        int sy = row == 0 ? 74 : 274;
        DrawText(TextFormat("P%d%s  prizes=%d  hand=%d  deck=%d  disc=%d",
            seat, acting ? " [ACTING]" : "", st.prizes[seat], st.hand[seat],
            st.deck[seat], st.discard[seat]), 20, sy - 26, 16, accent);
        for (int i = 0; i < 6; i++) {
            PzlRenderSlot* s = &st.slots[seat * 6 + i];
            Rectangle card = {20.0f + i * 154, (float)sy, 144.0f, 124.0f};
            DrawRectangleRec(card, s->occupied ? PZL_CARD : PZL_PANEL);
            DrawRectangleLinesEx(card, acting && i == 0 ? 4.0f : 2.0f, accent);
            const char* tag = i == 0
                ? (seat == 0 ? "P0 ACTIVE" : "P1 ACTIVE")
                : TextFormat("P%d B%d", seat, i);
            DrawText(tag, card.x + 6, card.y + 6, 13, s->occupied ? PZL_INK : PZL_MUTED);
            if (!s->occupied) {
                DrawText("--", card.x + 64, card.y + 54, 16, PZL_MUTED);
                continue;
            }
            int hp_rem = s->hp > s->damage ? s->hp - s->damage : 0;
            DrawText(TextFormat("%.16s", pzl_card_name(s->def_id)),
                card.x + 6, card.y + 26, 13, PZL_INK);
            DrawText(TextFormat("HP %d/%d", hp_rem, s->hp),
                card.x + 6, card.y + 48, 13, PZL_INK);
            DrawText(TextFormat("ENE %d  STG %d", s->energy, s->stage),
                card.x + 6, card.y + 68, 12, PZL_INK);
            if (acting && i == 0) {
                DrawText("[ACTING]", card.x + 6, card.y + 88, 11, PZL_INK);
            }
            float frac = s->hp > 0 ? (float)hp_rem / s->hp : 0.0f;
            DrawRectangle(card.x + 6, card.y + 110, 132, 8, PZL_PANEL);
            DrawRectangle(card.x + 6, card.y + 110, 132 * frac, 8, accent);
        }
    }
    if (st.terminal) {
        const char* msg = st.winner == 0 ? "WINNER: P0"
            : st.winner == 1 ? "WINNER: P1" : "DRAW / LIMIT";
        DrawText(msg, 380, 208, 28, PZL_CARD);
    }

    DrawText(human ? "ACTIONS (SHIFT HELD: 1-9 or click)"
        : "ACTIONS (hold Shift + 1-9 or click)",
        20, 418, 15, human ? PZL_P0 : PZL_MUTED);
    static const char* card_verbs[20] = {
        "Active", "Bench", NULL, "Play", "Evolve", "Attach", "Tool",
        "Trainer", NULL, NULL, NULL, NULL, NULL, "Pick",
        NULL, NULL, NULL, NULL, NULL, NULL
    };
    for (int i = 0; i < shown; i++) {
        Rectangle btn = {20.0f + (i % 3) * 310, 442.0f + (i / 3) * 56, 300.0f, 48.0f};
        int hover = human && CheckCollisionPointRec(mouse, btn);
        if (hover && !st.terminal && IsMouseButtonPressed(MOUSE_LEFT_BUTTON)) {
            chosen = i;
        }
        PzlAction a = env->legal.items[i];
        char label[48];
        if (a.kind < 20 && card_verbs[a.kind]) {
            snprintf(label, sizeof(label), "%d: %s %.16s", i + 1,
                card_verbs[a.kind], pzl_card_name(a.a));
        } else if (a.kind == PZL_ACT_ATTACK) {
            snprintf(label, sizeof(label), "%d: Attack %d", i + 1, a.b + 1);
        } else if (a.kind == PZL_ACT_USE_ABILITY) {
            snprintf(label, sizeof(label), "%d: Ability S%d", i + 1, a.slot);
        } else if (a.kind == PZL_ACT_RETREAT) {
            snprintf(label, sizeof(label), "%d: Retreat B%d", i + 1, a.b);
        } else if (a.kind == PZL_ACT_CHOOSE_SLOT) {
            snprintf(label, sizeof(label), "%d: Slot %d", i + 1, a.slot);
        } else if (a.kind == PZL_ACT_CHOOSE_COUNT) {
            snprintf(label, sizeof(label), "%d: Count %d", i + 1, a.b);
        } else if (a.kind == PZL_ACT_CHOOSE_PRIZE_INDEX) {
            snprintf(label, sizeof(label), "%d: Prize %d", i + 1, a.b + 1);
        } else if (a.kind == PZL_ACT_GUESS_HP) {
            snprintf(label, sizeof(label), "%d: Guess %d HP", i + 1, a.a);
        } else {
            const char* fixed = a.kind == PZL_ACT_END_TURN ? "End Turn"
                : a.kind == PZL_ACT_DONE ? "Done"
                : a.kind == PZL_ACT_MULLIGAN ? "Mulligan"
                : a.kind == PZL_ACT_RESOLVE_TRIGGER ? "Trigger"
                : a.kind == PZL_ACT_RESOLVE_END_EFFECT ? "End Effect" : "Action";
            snprintf(label, sizeof(label), "%d: %s", i + 1, fixed);
        }
        DrawRectangleRec(btn, hover ? PZL_CARD : PZL_PANEL);
        DrawRectangleLinesEx(btn, hover ? 3.0f : 1.5f, st.chooser == 0 ? PZL_P0 : PZL_P1);
        DrawText(label, btn.x + 10, btn.y + 15, 16, hover ? PZL_INK : PZL_CARD);
    }
    if (human && !st.terminal) {
        env->agents[pzl_actor_slot(env)].actions[0] = chosen;
    }
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env* env) {
    if (env->have_window && IsWindowReady()) {
        CloseWindow();
        env->have_window = 0;
    }
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "policy_0_score", log->policy_0_score);
    dict_set(out, "draw_rate", log->draw_rate);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "decisions", log->decisions);
    dict_set(out, "prizes_taken", log->prizes_taken);
    dict_set(out, "truncated", log->truncated);
    dict_set(out, "n", log->n);
}
