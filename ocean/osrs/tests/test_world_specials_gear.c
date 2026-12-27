#include "ocean/osrs/tests/world_engine_only.h"
#include "ocean/osrs/osrs_obj_names_generated.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"
#include "ocean/osrs/tests/osrs_test_check.h"

static const OsrsWorldStatic* S;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

static void step(World* w) {
    world_step(w, SC, IN);
    memset(IN, 0, sizeof(IN));
}

static uint32_t spawn_named(const char* name, uint32_t x, uint32_t y, uint32_t plane) {
    uint32_t best = WORLD_NONE32, best_d = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* s = &S->npc_spawns[i];
        if (osrs_world_tile_plane(s->tile) != plane || !osrs_npc_has_def(s->npc) ||
            strcmp(OSRS_NPC_DEF_NAMES[osrs_npc_def_index(s->npc)][0], name))
            continue;
        uint32_t d = (uint32_t)world_cheb((int)osrs_world_tile_x(s->tile), (int)osrs_world_tile_y(s->tile), (int)x, (int)y);
        if (d < best_d) best = i, best_d = d;
    }
    if (best == WORLD_NONE32) abort();
    return best;
}

static uint32_t spawn_with_id(uint16_t npc_id) {
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == npc_id) return i;
    abort();
}

static int open_tile(const World* w, uint32_t x, uint32_t y, uint32_t plane) {
    return world_step_mask(w, x, y, plane) != 0 && !(world_flags(w, x, y, plane) & OSRS_WORLD_FLOOR_BLOCKED) && !world_occupied(w, x, y, plane);
}

static void place_beside(World* w, uint32_t agent, uint32_t npc) {
    const WorldNpc* n = &w->npcs[npc];
    int s = n->size;
    int cand[4][2] = {{n->x - 1, n->y}, {n->x, n->y - 1}, {n->x + s, n->y}, {n->x, n->y + s}};
    for (int k = 0; k < 4; k++)
        if (open_tile(w, (uint32_t)cand[k][0], (uint32_t)cand[k][1], n->plane)) {
            world_agent_place(w, agent, (uint32_t)cand[k][0], (uint32_t)cand[k][1], n->plane);
            return;
        }
    abort();
}

static void max_stats(World* w, uint32_t agent) {
    WorldPlayer* p = &w->agents[agent].p;
    int skills[] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_HITPOINTS,
                    OSRS_SKILL_RANGED, OSRS_SKILL_PRAYER, OSRS_SKILL_MAGIC, OSRS_SKILL_WOODCUTTING,
                    OSRS_SKILL_MINING, OSRS_SKILL_FISHING};
    for (int k = 0; k < (int)(sizeof(skills) / sizeof(skills[0])); k++) world_skill_set_level(p, skills[k], 99);
    p->special_energy = 100;
}

static void wear(World* w, uint32_t agent, int slot, uint16_t obj, uint32_t count) {
    w->agents[agent].worn.obj[slot] = obj;
    w->agents[agent].worn.count[slot] = count;
    w->agents[agent].worn.vars[slot] = 0;
}

static void clear_worn(World* w, uint32_t agent) {
    for (int s = 0; s < OSRS_WORN_SLOTS; s++) wear(w, agent, s, OSRS_OBJ_NONE, 0);
    w->agents[agent].c.spec_obj = OSRS_OBJ_NONE;
}

static WorldInput click_npc(const World* w, uint32_t npc) {
    return (WorldInput){.handle = npc, .click = WORLD_CLICK_NPC, .op = OSRS_NPC_DEFS[w->combat.npc[npc].def].attack_op};
}

static WorldInput click_player(uint32_t target) {
    return (WorldInput){.handle = target, .click = WORLD_CLICK_PLAYER, .op = WORLD_PLAYER_ATTACK_OP};
}

static WorldInput side_btn(uint32_t button) {
    return (WorldInput){.if_op = WORLD_IF_BUTTON, .button = button};
}

static void test_tables_and_attrs(void) {
    int sorted = 1;
    for (int k = 1; k < WORLD_GEAR_ROW_COUNT; k++)
        if (WORLD_GEAR_ROWS[k].obj <= WORLD_GEAR_ROWS[k - 1].obj) sorted = 0;
    CHECK("WORLD_GEAR_ROWS strictly sorted", sorted);

    sorted = 1;
    for (int k = 1; k < WORLD_NPC_EXTRA_ATTR_COUNT; k++)
        if (WORLD_NPC_EXTRA_ATTRS[k].npc_id <= WORLD_NPC_EXTRA_ATTRS[k - 1].npc_id) sorted = 0;
    CHECK("WORLD_NPC_EXTRA_ATTRS strictly sorted", sorted);

    sorted = 1;
    for (int k = 1; k < WORLD_EXTRA_RANGED_OBJ_COUNT; k++)
        if (WORLD_EXTRA_RANGED_OBJS[k].obj <= WORLD_EXTRA_RANGED_OBJS[k - 1].obj) sorted = 0;
    CHECK("WORLD_EXTRA_RANGED_OBJS strictly sorted", sorted);

    CHECK("Burning claws 29577 -> BURNING_BARRAGE cost 35",
          world_gear_spec_kind(29577) == OSRS_SPEC_BURNING_BARRAGE && osrs_spec_kind_cost(OSRS_SPEC_BURNING_BARRAGE) == 35);
    CHECK("Emberlight 29589 & Arclight 19675 specs",
          world_gear_spec_kind(29589) == OSRS_SPEC_WEAKEN_EMBERLIGHT && world_gear_spec_kind(19675) == OSRS_SPEC_WEAKEN);
    CHECK("Scorching bow 29591 -> SCORCHING_SHACKLES cost 25",
          world_gear_spec_kind(29591) == OSRS_SPEC_SCORCHING_SHACKLES && osrs_spec_kind_cost(OSRS_SPEC_SCORCHING_SHACKLES) == 25);
    CHECK("Purging staff 29594 -> SCATTER_ASHES cost 25",
          world_gear_spec_kind(29594) == OSRS_SPEC_SCATTER_ASHES && osrs_spec_kind_cost(OSRS_SPEC_SCATTER_ASHES) == 25);
    CHECK("Soulreaper axe 28338 -> BEHEAD cost 0",
          world_gear_spec_kind(28338) == OSRS_SPEC_BEHEAD && osrs_spec_kind_cost(OSRS_SPEC_BEHEAD) == 0);
    CHECK("Osmumten's fang 26219 & ornament 27246 -> EVISCERATE cost 25",
          world_gear_spec_kind(26219) == OSRS_SPEC_EVISCERATE && world_gear_spec_kind(27246) == OSRS_SPEC_EVISCERATE);
    CHECK("Webweaver 27655, Ursine 27660, Accursed 27665/27679 specs",
          world_gear_spec_kind(27655) == OSRS_SPEC_SWARM && world_gear_spec_kind(27660) == OSRS_SPEC_BEAR_DOWN &&
          world_gear_spec_kind(27665) == OSRS_SPEC_CONDEMN && world_gear_spec_kind(27679) == OSRS_SPEC_CONDEMN);
    CHECK("Perilous Moons weapons map to specs",
          world_gear_spec_kind(28997) == OSRS_SPEC_BLOOD_INFUSION &&
          world_gear_spec_kind(28988) == OSRS_SPEC_BREAK_SHACKLES &&
          world_gear_spec_kind(29000) == OSRS_SPEC_ECLIPSE);
    CHECK("Dragon/Abyssal/Staff/Ranged classic specs mapped",
          world_gear_spec_kind(4587) == OSRS_SPEC_SEVER && world_gear_spec_kind(1434) == OSRS_SPEC_SHATTER &&
          world_gear_spec_kind(1305) == OSRS_SPEC_CLEAVE && world_gear_spec_kind(3204) == OSRS_SPEC_SWEEP &&
          world_gear_spec_kind(1249) == OSRS_SPEC_SHOVE && world_gear_spec_kind(1377) == OSRS_SPEC_RAMPAGE &&
          world_gear_spec_kind(21902) == OSRS_SPEC_ANNIHILATE && world_gear_spec_kind(22804) == OSRS_SPEC_DUALITY &&
          world_gear_spec_kind(20849) == OSRS_SPEC_MOMENTUM_THROW && world_gear_spec_kind(4151) == OSRS_SPEC_ENERGY_DRAIN &&
          world_gear_spec_kind(12006) == OSRS_SPEC_BINDING_TENTACLE && world_gear_spec_kind(13263) == OSRS_SPEC_PENANCE &&
          world_gear_spec_kind(13265) == OSRS_SPEC_ABYSSAL_PUNCTURE && world_gear_spec_kind(24425) == OSRS_SPEC_INVOCATE &&
          world_gear_spec_kind(11791) == OSRS_SPEC_POWER_OF_DEATH && world_gear_spec_kind(35) == OSRS_SPEC_SANCTUARY &&
          world_gear_spec_kind(21015) == OSRS_SPEC_SHIELD_BASH && world_gear_spec_kind(10887) == OSRS_SPEC_SUNDER &&
          world_gear_spec_kind(8872) == OSRS_SPEC_BACKSTAB && world_gear_spec_kind(23987) == OSRS_SPEC_SWEEP &&
          world_gear_spec_kind(859) == OSRS_SPEC_POWERSHOT && world_gear_spec_kind(6724) == OSRS_SPEC_SOULSHOT &&
          world_gear_spec_kind(805) == OSRS_SPEC_CHAINHIT);

    CHECK("NPC extra attrs: KBD is dragon, KQ is kalphite, Imp 16650 is demon",
          (world_npc_extra_attrs(239) & WORLD_NPC_ATTR_DRAGON) != 0 &&
          (world_npc_extra_attrs(963) & WORLD_NPC_ATTR_KALPHITE) != 0 &&
          world_npc_is_demon_def((uint16_t)osrs_npc_def_index(16650)));
    CHECK("Dizana's quiver 28951 has 80% Ava recovery",
          world_ranged_row(28951) != NULL && world_ranged_row(28951)->kind == OSRS_RANGED_CAPE &&
          world_ranged_row(28951)->recovery == 80);
}

static void test_self_buff_specs(void) {
    World* w = world_create(S, 77, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    WorldAgent* a = &w->agents[0];
    max_stats(w, 0);

    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 1377, 1); /* Dragon battleaxe */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Dragon battleaxe Rampage spends 100%, drains Att/Def, boosts Str",
          a->p.special_energy == 0 && a->p.current[OSRS_SKILL_ATTACK] < 99 &&
          a->p.current[OSRS_SKILL_DEFENCE] < 99 && a->p.current[OSRS_SKILL_STRENGTH] > 99);

    max_stats(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 35, 1); /* Excalibur */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Excalibur Sanctuary boosts Defence by 8",
          a->p.special_energy == 0 && a->p.current[OSRS_SKILL_DEFENCE] == 107);

    max_stats(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 6739, 1); /* Dragon axe */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Dragon axe Lumber Up boosts Woodcutting by 3", a->p.current[OSRS_SKILL_WOODCUTTING] == 102);

    max_stats(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 11920, 1); /* Dragon pickaxe */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Dragon pickaxe Rock Knocker boosts Mining by 3", a->p.current[OSRS_SKILL_MINING] == 102);

    max_stats(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 21028, 1); /* Dragon harpoon */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Dragon harpoon Fishstabber boosts Fishing by 3", a->p.current[OSRS_SKILL_FISHING] == 102);

    max_stats(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 11791, 1); /* Staff of the dead */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Staff of the Dead Power of Death activates 100t melee ward",
          a->p.special_energy == 0 && a->c.q->melee_ward_until == w->tick + 100u);

    max_stats(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 29796, 1); /* Noxious halberd */
    CHECK("Noxious halberd Virulence requires toxin", !world_spec_clickable(a));
    a->c.toxin = WORLD_TOXIN_POISON;
    a->c.toxin_level = 20;
    CHECK("Noxious halberd Virulence clickable when poisoned", world_spec_clickable(a));
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Virulence spends 50%, cures toxin, primes next_dmg_bonus",
          a->p.special_energy == 50 && a->c.toxin == 0 && a->c.q->next_dmg_bonus > 0);

    max_stats(w, 0);
    a->p.current[OSRS_SKILL_HITPOINTS] = 20;
    a->c.toxin = WORLD_TOXIN_POISON;
    a->c.toxin_level = 15;
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 27291, 1); /* Keris partisan of the sun */
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    CHECK("Tumeken's Light costs 75% spec + 50 prayer, heals to base and cures toxin",
          a->p.special_energy == 25 && a->p.current[OSRS_SKILL_PRAYER] == 49 &&
          a->p.current[OSRS_SKILL_HITPOINTS] == 99 && a->c.toxin == 0);

    world_destroy(w);
}

static void test_melee_specials_and_burn(void) {
    World* w = world_create(S, 12345, 1);
    uint32_t demon = spawn_named("Lesser demon", 2838, 9558, 0);
    WorldAgent* a = &w->agents[0];
    max_stats(w, 0);
    place_beside(w, 0, demon);

    /* Burning claws: 35% spec, 3 hits (3rd staggered), applies burn DoT that ticks down */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 29577, 1);
    int burned = 0, three_hits = 0, staggered = 0;
    for (int tries = 0; tries < 25 && (!burned || !three_hits); tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        w->combat.npc[demon].hp = OSRS_NPC_DEFS[w->combat.npc[demon].def].hp;
        w->combat.npc[demon].burn_remaining = 0;
        a->c.out_n = 0;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, demon);
        step(w);
        if (a->p.special_energy == 65 && a->c.out_n == 3) {
            three_hits = 1;
            if (a->c.q->out[2].tick == a->c.q->out[0].tick + 1) staggered = 1;
        }
        step(w);
        if (w->combat.npc[demon].burn_remaining > 0) burned = 1;
    }
    CHECK("Burning claws costs 35%, queues 3 staggered hits, applies burn", three_hits && staggered && burned);
    uint16_t b0 = w->combat.npc[demon].burn_remaining;
    uint16_t hp_before_burn = w->combat.npc[demon].hp;
    a->ix.kind = WORLD_TARGET_NONE;
    for (int t = 0; t < 6; t++) step(w);
    CHECK("Burn DoT ticks down after 4 ticks and damages NPC",
          w->combat.npc[demon].burn_remaining < b0 && w->combat.npc[demon].hp < hp_before_burn);

    /* Emberlight vs demon: 50% spec, drains Att & Def */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 29589, 1);
    int drained = 0;
    for (int tries = 0; tries < 20 && !drained; tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        w->combat.npc[demon].hp = OSRS_NPC_DEFS[w->combat.npc[demon].def].hp;
        w->combat.npc[demon].def_drain = w->combat.npc[demon].att_drain = 0;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, demon);
        step(w);
        if (w->combat.npc[demon].def_drain > 0 && w->combat.npc[demon].att_drain > 0) drained = 1;
    }
    CHECK("Emberlight Weaken costs 50% and drains demon Att & Def", a->p.special_energy == 50 && drained);

    /* Soulreaper axe: builds soul stacks on normal attacks, 0%-energy Behead consumes & heals */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 28338, 1);
    a->p.soul_stacks = 0;
    a->p.special_energy = 0;
    CHECK("Soulreaper Behead unclickable at 0 stacks", !world_spec_clickable(a));
    for (int k = 0; k < 3; k++) {
        a->action_delay = 0;
        w->combat.npc[demon].hp = OSRS_NPC_DEFS[w->combat.npc[demon].def].hp;
        IN[0] = click_npc(w, demon);
        step(w);
    }
    CHECK("Soulreaper builds 3 soul stacks across 3 normal attacks", a->p.soul_stacks == 3);
    CHECK("Soulreaper Behead clickable at 0% spec energy with stacks", world_spec_clickable(a));
    WorldWorn srw = world_worn(a);
    WorldGearRollMod sr_normal = world_gear_melee_mod(w, a, srw.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_SLASH, w->combat.npc[demon].def, 1, 0, 1, demon);
    WorldGearRollMod sr_spec = world_gear_melee_mod(w, a, srw.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_SLASH, w->combat.npc[demon].def, 1, 1, 1, demon);
    CHECK("Soulreaper stacks boost normal max hit (+6%/stack) vs unstacked base", sr_normal.max_hit > sr_spec.max_hit);
    a->action_delay = 0;
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    IN[0] = click_npc(w, demon);
    step(w);
    CHECK("Soulreaper Behead consumes all stacks for 0% spec energy", a->p.soul_stacks == 0 && a->p.special_energy == 0);

    /* Osmumten's fang passive [15%, 85%] & double accuracy vs Eviscerate uncapped */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 26219, 1);
    WorldWorn fw = world_worn(a);
    WorldGearRollMod fn = world_gear_melee_mod(w, a, fw.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_STAB, w->combat.npc[demon].def, 1, 0, 1, demon);
    WorldGearRollMod fs = world_gear_melee_mod(w, a, fw.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_STAB, w->combat.npc[demon].def, 1, 1, 1, demon);
    CHECK("Osmumten's fang stab rerolls accuracy; Eviscerate keeps the 15% floor but lifts the ceiling",
          fn.double_acc == 1 && fn.min_hit > 0 && fn.min_hit == fs.max_hit * 3 / 20 &&
          fs.min_hit == fn.min_hit && fn.max_hit == fs.max_hit - fn.min_hit);

    /* Blood Moon + Dual macuahuitl: requires full Blood Moon armour for Blood Infusion */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 28997, 1);
    a->p.special_energy = 100;
    CHECK("Blood Infusion requires Blood Moon armour", !world_spec_clickable(a));
    wear(w, 0, OSRS_WEARPOS_HAT, 29028, 1);
    wear(w, 0, OSRS_WEARPOS_TORSO, 29022, 1);
    wear(w, 0, OSRS_WEARPOS_LEGS, 29025, 1);
    CHECK("Blood Infusion clickable with Blood Moon set", world_spec_clickable(a));
    a->p.current[OSRS_SKILL_HITPOINTS] = 80;
    a->action_delay = 0;
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    IN[0] = click_npc(w, demon);
    step(w);
    CHECK("Blood Infusion costs 25% spec and 25% HP", a->p.special_energy == 75 && a->p.current[OSRS_SKILL_HITPOINTS] <= 60);

    /* Dragon halberd Sweep hits 2x2+ NPC twice */
    uint32_t cow = spawn_named("Giant rat", 3230, 3198, 0);
    (void)cow;
    uint32_t kbd = spawn_with_id(WORLD_NPC_KBD);
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 3204, 1); /* Dragon halberd */
    place_beside(w, 0, kbd);
    a->p.special_energy = 100;
    a->action_delay = 0;
    a->c.out_n = 0;
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    IN[0] = click_npc(w, kbd);
    step(w);
    CHECK("Dragon halberd Sweep hits large NPC (KBD) twice for 30% spec", a->p.special_energy == 70 && a->c.out_n == 2);

    world_destroy(w);
}

static void test_ranged_and_magic_specials(void) {
    World* w = world_create(S, 54321, 1);
    uint32_t demon = spawn_named("Lesser demon", 2838, 9558, 0);
    WorldAgent* a = &w->agents[0];
    max_stats(w, 0);
    place_beside(w, 0, demon);

    /* Scorching bow: 25% Shackles binds demon for 20t + 5 burn */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 29591, 1);
    wear(w, 0, OSRS_WEARPOS_QUIVER, 892, 100); /* Rune arrows */
    int shackled = 0;
    for (int tries = 0; tries < 20 && !shackled; tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        w->combat.npc[demon].hp = OSRS_NPC_DEFS[w->combat.npc[demon].def].hp;
        w->combat.npc[demon].frozen_until = w->combat.npc[demon].immune_until = 0;
        w->combat.npc[demon].burn_remaining = 0;
        w->npcs[demon].flags &= (uint8_t)~WORLD_NPC_FROZEN;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, demon);
        step(w);
        for (int t = 0; t < 3; t++) step(w);
        if (w->combat.npc[demon].frozen_until > w->tick && w->combat.npc[demon].burn_remaining > 0) shackled = 1;
    }
    CHECK("Scorching bow Shackles binds demon and applies burn", shackled);

    /* Webweaver bow: 50% Swarm fires 4 hits */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 27655, 1);
    a->p.special_energy = 100;
    a->action_delay = 0;
    a->c.out_n = 0;
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    IN[0] = click_npc(w, demon);
    step(w);
    CHECK("Webweaver bow Swarm spends 50% and queues 4 hits", a->p.special_energy == 50 && a->c.out_n == 4);

    /* Dragon thrownaxe: 25% Momentum Throw fires instantly off cooldown */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 20849, 10);
    a->p.special_energy = 100;
    a->action_delay = w->tick + 10u;
    a->c.out_n = 0;
    IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
    step(w);
    IN[0] = click_npc(w, demon);
    step(w);
    CHECK("Dragon thrownaxe Momentum Throw fires instantly off cooldown for 25%",
          a->p.special_energy == 75 && a->c.out_n == 1);

    /* Eclipse atlatl + Eclipse Moon: Eclipse consumes target burn_remaining */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 29000, 1);
    wear(w, 0, OSRS_WEARPOS_QUIVER, 28991, 100); /* Atlatl darts */
    wear(w, 0, OSRS_WEARPOS_HAT, 29010, 1);
    wear(w, 0, OSRS_WEARPOS_TORSO, 29004, 1);
    wear(w, 0, OSRS_WEARPOS_LEGS, 29007, 1);
    int consumed = 0;
    for (int tries = 0; tries < 20 && !consumed; tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        w->combat.npc[demon].hp = OSRS_NPC_DEFS[w->combat.npc[demon].def].hp;
        w->combat.npc[demon].burn_remaining = 30;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, demon);
        step(w);
        if (w->combat.npc[demon].burn_remaining == 0) consumed = 1;
    }
    CHECK("Eclipse atlatl spec consumes target burn stacks", consumed);

    /* Eldritch nightmare staff: 55% Invocate restores prayer above 99 (up to 120) */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 24425, 1);
    int overcapped = 0;
    for (int tries = 0; tries < 20 && !overcapped; tries++) {
        a->p.special_energy = 100;
        a->p.current[OSRS_SKILL_PRAYER] = 99;
        a->action_delay = 0;
        w->combat.npc[demon].hp = OSRS_NPC_DEFS[w->combat.npc[demon].def].hp;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, demon);
        step(w);
        if (a->p.current[OSRS_SKILL_PRAYER] > 99 && a->p.current[OSRS_SKILL_PRAYER] <= 120) overcapped = 1;
    }
    CHECK("Eldritch Invocate costs 55% and overcaps Prayer above 99", a->p.special_energy == 45 && overcapped);

    /* Accursed sceptre: 50% Condemn drains target Def & Magic */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 27665, 1);
    uint32_t kbd = spawn_with_id(WORLD_NPC_KBD);
    place_beside(w, 0, kbd);
    int condemned = 0;
    for (int tries = 0; tries < 20 && !condemned; tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        w->combat.npc[kbd].hp = OSRS_NPC_DEFS[w->combat.npc[kbd].def].hp;
        w->combat.npc[kbd].def_drain = w->combat.npc[kbd].magic_def_drain = 0;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, kbd);
        step(w);
        if (w->combat.npc[kbd].def_drain > 0 && w->combat.npc[kbd].magic_def_drain > 0) condemned = 1;
    }
    CHECK("Accursed sceptre Condemn drains target Def and Magic", condemned);

    /* Purging staff: 25% Scatter Ashes refunds +25% spec energy on demon kill */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 29594, 1);
    place_beside(w, 0, demon);
    int refunded = 0;
    for (int tries = 0; tries < 25 && !refunded; tries++) {
        a->p.special_energy = 50;
        a->action_delay = 0;
        w->combat.npc[demon].hp = 1;
        w->npcs[demon].mode = WORLD_NPC_WANDER;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_npc(w, demon);
        step(w);
        for (int t = 0; t < 4; t++) step(w);
        if (a->p.special_energy == 50) refunded = 1;
    }
    CHECK("Purging staff Scatter Ashes refunds 25% spec on demon kill", refunded);

    world_destroy(w);
}

static void test_pvp_specials_and_defensive_gear(void) {
    World* w = world_create(S, 999, 2);
    world_agent_place(w, 0, 3100, 3530, 0); /* Wilderness */
    world_agent_place(w, 1, 3101, 3530, 0);
    max_stats(w, 0);
    max_stats(w, 1);
    WorldAgent* a = &w->agents[0];
    WorldAgent* b = &w->agents[1];

    /* Dragon scimitar Sever strips Protect from Melee */
    clear_worn(w, 0);
    clear_worn(w, 1);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 4587, 1);
    int severed = 0;
    for (int tries = 0; tries < 25 && !severed; tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        b->p.current[OSRS_SKILL_HITPOINTS] = 99;
        world_prayers_set(b, OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_FROM_MELEE));
        b->c.prayers_on = b->c.prayers;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_player(1);
        step(w);
        if (osrs_prayer_overhead(b->c.prayers) == PRAYER_NONE) severed = 1;
    }
    CHECK("Dragon scimitar Sever disables PvP opponent Protect from Melee", severed);

    /* Abyssal whip Energy Drain steals 10% run energy */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 4151, 1);
    int drained_run = 0;
    for (int tries = 0; tries < 25 && !drained_run; tries++) {
        a->p.special_energy = 100;
        a->action_delay = 0;
        a->p.run_energy = 5000;
        b->p.run_energy = 10000;
        b->p.current[OSRS_SKILL_HITPOINTS] = 99;
        IN[0] = side_btn(WORLD_BUTTON_SPECIAL);
        step(w);
        IN[0] = click_player(1);
        step(w);
        if (b->p.run_energy < 10000 && a->p.run_energy > 5000) drained_run = 1;
    }
    CHECK("Abyssal whip Energy Drain transfers run energy in PvP", drained_run);

    /* Defensive mitigation: Elysian, Dinh's Block, Justiciar, SotD ward, Echo boots */
    clear_worn(w, 1);
    int def_b[OSRS_OBJ_BONUS_COUNT] = {0};
    def_b[OSRS_OBJ_BONUS_DEFENCE_SLASH] = 300;
    wear(w, 1, OSRS_WEARPOS_LEFT_HAND, 12817, 1); /* Elysian spirit shield */
    int ely_procs = 0;
    uint32_t st = 1337;
    for (int k = 0; k < 200; k++)
        if (world_gear_incoming_damage(w, b, def_b, 0, ATTACK_STYLE_MELEE, 40, 1, &st) == 30) ely_procs++;
    CHECK("Elysian reduces incoming damage by 25% ~70% of the time", ely_procs > 115 && ely_procs < 165);

    clear_worn(w, 1);
    wear(w, 1, OSRS_WEARPOS_RIGHT_HAND, 21015, 1); /* Dinh's bulwark */
    CHECK("Dinh's bulwark Block stance reduces damage by 20%, Pummel does not",
          world_gear_incoming_damage(w, b, def_b, 3, ATTACK_STYLE_MELEE, 50, 1, &st) == 40 &&
          world_gear_incoming_damage(w, b, def_b, 0, ATTACK_STYLE_MELEE, 50, 1, &st) == 50);

    clear_worn(w, 1);
    wear(w, 1, OSRS_WEARPOS_HAT, 22326, 1);
    wear(w, 1, OSRS_WEARPOS_TORSO, 22327, 1);
    wear(w, 1, OSRS_WEARPOS_LEGS, 22328, 1);
    CHECK("Justiciar reduces PvM damage by def/3000, not PvP",
          world_gear_incoming_damage(w, b, def_b, 0, ATTACK_STYLE_MELEE, 100, 1, &st) == 90 &&
          world_gear_incoming_damage(w, b, def_b, 0, ATTACK_STYLE_MELEE, 100, 0, &st) == 100);

    clear_worn(w, 1);
    wear(w, 1, OSRS_WEARPOS_RIGHT_HAND, 11791, 1);
    b->c.q->melee_ward_until = w->tick + 50u;
    CHECK("SotD Power of Death halves melee damage, not ranged/magic",
          world_gear_incoming_damage(w, b, def_b, 0, ATTACK_STYLE_MELEE, 40, 0, &st) == 20 &&
          world_gear_incoming_damage(w, b, def_b, 0, ATTACK_STYLE_RANGED, 40, 0, &st) == 40);

    clear_worn(w, 1);
    wear(w, 1, OSRS_WEARPOS_FEET, 28945, 1); /* Echo boots */
    CHECK("Echo boots recoil 1 at melee range, 0 at distance 2",
          world_gear_echo_recoil(b, 10, 1) == 1 && world_gear_echo_recoil(b, 10, 2) == 0);

    world_destroy(w);
}

static void test_gear_sets_and_bolts(void) {
    World* w = world_create(S, 2025, 1);
    world_agent_place(w, 0, 3222, 3218, 0);
    WorldAgent* a = &w->agents[0];
    max_stats(w, 0);
    uint16_t kbd_def = (uint16_t)osrs_npc_def_index(WORLD_NPC_KBD);
    uint16_t kq_def = (uint16_t)osrs_npc_def_index(WORLD_NPC_KQ_P1);

    /* Void melee */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 4151, 1);
    WorldWorn base_w = world_worn(a);
    WorldGearRollMod plain = world_gear_melee_mod(w, a, base_w.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_SLASH, kbd_def, 1, 0, 1, 0);
    wear(w, 0, OSRS_WEARPOS_HAT, 11665, 1);
    wear(w, 0, OSRS_WEARPOS_TORSO, 8839, 1);
    wear(w, 0, OSRS_WEARPOS_LEGS, 8840, 1);
    wear(w, 0, OSRS_WEARPOS_HANDS, 8842, 1);
    WorldGearRollMod voidm = world_gear_melee_mod(w, a, base_w.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_SLASH, kbd_def, 1, 0, 1, 0);
    CHECK("Void melee boosts accuracy & max hit by ~10%", voidm.att_roll > plain.att_roll && voidm.max_hit > plain.max_hit);

    /* Obsidian set + Berserker necklace with Tzhaar-ket-om */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 6528, 1);
    WorldWorn ob_w = world_worn(a);
    WorldGearRollMod ob0 = world_gear_melee_mod(w, a, ob_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_CRUSH, kq_def, 1, 0, 1, 0);
    wear(w, 0, OSRS_WEARPOS_HAT, 21298, 1);
    wear(w, 0, OSRS_WEARPOS_TORSO, 21301, 1);
    wear(w, 0, OSRS_WEARPOS_LEGS, 21304, 1);
    wear(w, 0, OSRS_WEARPOS_FRONT, 11128, 1);
    WorldGearRollMod ob1 = world_gear_melee_mod(w, a, ob_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_CRUSH, kq_def, 1, 0, 1, 0);
    CHECK("Obsidian set + Berserker necklace boosts TzHaar weapon", ob1.att_roll > ob0.att_roll && ob1.max_hit > ob0.max_hit * 12 / 10);

    /* Inquisitor's armour: crush only (+2.5% full set) */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 24417, 1);
    WorldWorn inq_w = world_worn(a);
    inq_w.b[OSRS_OBJ_BONUS_MELEE_STRENGTH] = 180;
    WorldGearRollMod cr0 = world_gear_melee_mod(w, a, inq_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_CRUSH, kq_def, 1, 0, 1, 0);
    wear(w, 0, OSRS_WEARPOS_HAT, 24419, 1);
    wear(w, 0, OSRS_WEARPOS_TORSO, 24420, 1);
    wear(w, 0, OSRS_WEARPOS_LEGS, 24421, 1);
    WorldGearRollMod cr1 = world_gear_melee_mod(w, a, inq_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_CRUSH, kq_def, 1, 0, 1, 0);
    WorldGearRollMod sl0 = world_gear_melee_mod(w, a, inq_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_SLASH, kq_def, 1, 0, 1, 0);
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 24417, 1);
    WorldGearRollMod sl_plain = world_gear_melee_mod(w, a, inq_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_SLASH, kq_def, 1, 0, 1, 0);
    CHECK("Inquisitor boosts Crush (+2.5% att & max) and not Slash",
          cr1.att_roll > cr0.att_roll && cr1.max_hit > cr0.max_hit && sl0.att_roll == sl_plain.att_roll && sl0.max_hit == sl_plain.max_hit);

    /* Dragon hunter lance / crossbow / wand vs KBD vs KQ */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 22978, 1);
    WorldWorn dhl_w = world_worn(a);
    WorldGearRollMod dhl_drg = world_gear_melee_mod(w, a, dhl_w.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_STAB, kbd_def, 5, 0, 1, 0);
    WorldGearRollMod dhl_kq = world_gear_melee_mod(w, a, dhl_w.b, FIGHT_STYLE_ACCURATE, MELEE_STYLE_STAB, kq_def, 5, 0, 1, 0);
    CHECK("Dragon hunter lance +20% vs dragons, not non-dragons", dhl_drg.max_hit == dhl_kq.max_hit * 6 / 5);

    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 21012, 1);
    wear(w, 0, OSRS_WEARPOS_QUIVER, 21944, 100);
    WorldWorn dhcb_w = world_worn(a);
    WorldGearRollMod dhcb_drg = world_gear_ranged_mod(w, a, dhcb_w.b, FIGHT_STYLE_RAPID, 0, kbd_def, 1, 0);
    WorldGearRollMod dhcb_kq = world_gear_ranged_mod(w, a, dhcb_w.b, FIGHT_STYLE_RAPID, 0, kq_def, 1, 0);
    CHECK("Dragon hunter crossbow +30% acc / +25% max vs dragons",
          dhcb_drg.att_roll == dhcb_kq.att_roll * 13 / 10 && dhcb_drg.max_hit == dhcb_kq.max_hit * 5 / 4);

    /* Colossal blade scales with target size up to +10 */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 27021, 1);
    WorldWorn cb_w = world_worn(a);
    WorldGearRollMod cb1 = world_gear_melee_mod(w, a, cb_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_SLASH, kq_def, 1, 0, 1, 0);
    WorldGearRollMod cb5 = world_gear_melee_mod(w, a, cb_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_SLASH, kq_def, 5, 0, 1, 0);
    CHECK("Colossal blade adds +2*size (capped at +10)", cb5.max_hit - cb1.max_hit == 8);

    /* Dizana's quiver adds +10 ranged att & +1 ranged str when not self-fired */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 20997, 1);
    wear(w, 0, OSRS_WEARPOS_QUIVER, 11212, 100);
    WorldWorn q_w = world_worn(a);
    WorldGearRollMod q0 = world_gear_ranged_mod(w, a, q_w.b, FIGHT_STYLE_RAPID, 0, kq_def, 1, 0);
    wear(w, 0, OSRS_WEARPOS_BACK, 28951, 1);
    WorldGearRollMod q1 = world_gear_ranged_mod(w, a, q_w.b, FIGHT_STYLE_RAPID, 0, kq_def, 1, 0);
    CHECK("Dizana's quiver boosts ranged att & max hit", q1.att_roll > q0.att_roll && q1.max_hit >= q0.max_hit);

    /* Revenant weapon +50% in Wilderness vs outside */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 27660, 1);
    WorldWorn rev_w = world_worn(a);
    WorldGearRollMod rev_out = world_gear_melee_mod(w, a, rev_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_CRUSH, kq_def, 1, 0, 1, 0);
    world_agent_place(w, 0, 3100, 3530, 0);
    WorldGearRollMod rev_wild = world_gear_melee_mod(w, a, rev_w.b, FIGHT_STYLE_AGGRESSIVE, MELEE_STYLE_CRUSH, kq_def, 1, 0, 1, 0);
    CHECK("Ursine chainmace +50% acc & max hit in Wilderness",
          rev_wild.att_roll == rev_out.att_roll * 3 / 2 && rev_wild.max_hit == rev_out.max_hit * 3 / 2);

    /* Confliction gauntlets + Brimstone ring + DHW */
    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 30070, 1); /* Dragon hunter wand */
    wear(w, 0, OSRS_WEARPOS_HANDS, 31106, 1);      /* Confliction gauntlets */
    wear(w, 0, OSRS_WEARPOS_RING, 22975, 1);       /* Brimstone ring */
    uint32_t st = 42;
    int att_d = 10000, max_d = 30, def_d = 10000, dbl = 0;
    world_gear_magic_mod(w, a, kbd_def, 1, 5, 1, 0, 3, 0, 0, &att_d, &max_d, &def_d, &dbl, &st, NULL);
    CHECK("DHW +75% magic att and +40% magic max vs dragon", att_d == 17500 && max_d == 42);
    world_gear_confliction_after(a, 5, 0, 0);
    CHECK("Confliction gauntlets prime double_acc after miss on 1H weapon", a->c.q->confliction_primed == 1);
    dbl = 0;
    world_gear_magic_mod(w, a, kq_def, 1, 5, 1, 0, 3, 0, 0, &att_d, &max_d, &def_d, &dbl, &st, NULL);
    CHECK("Confliction gauntlets trigger double_acc on next attack vs same target", dbl == 1);
    world_gear_confliction_after(a, 5, 1, 1);
    CHECK("Confliction gauntlets reset after double_acc consumed", a->c.q->confliction_primed == 0);

    int brim_procs = 0;
    for (int k = 0; k < 200; k++) {
        int a0 = 1000, m0 = 20, d0 = 10000, db0 = 0;
        world_gear_magic_mod(w, a, kq_def, 1, 9, 1, 0, 3, 0, 0, &a0, &m0, &d0, &db0, &st, NULL);
        if (d0 == 9000) brim_procs++;
    }
    CHECK("Brimstone ring reduces magic def by 10% ~25% of the time", brim_procs > 30 && brim_procs < 75);

    clear_worn(w, 0);
    wear(w, 0, OSRS_WEARPOS_RIGHT_HAND, 11998, 1); /* Smoke battlestaff */
    wear(w, 0, OSRS_WEARPOS_FRONT, WORLD_OBJ_SALVE_EI, 1);
    uint16_t undead = (uint16_t)osrs_npc_def_index(3616);
    int amulet = world_gear_magic_amulet_pct(a, undead);
    int md = world_gear_magic_dmg_tenths(a, 0, 1, 0, 1, amulet);
    int att = 10000, max = 40 * (1000 + md) / 1000;
    world_gear_magic_mod(w, a, undead, 1, 5, 1, 0, 3, 0, amulet, &att, &max, &def_d, &dbl, &st, NULL);
    CHECK("Smoke and Salve (ei) add 30% to standard spell accuracy and damage exactly once", att == 13000 && max == 52);

    uint16_t cow_def = (uint16_t)osrs_npc_def_index(2790);
    OsrsBoltProcAllResult onyx = world_gear_bolt_proc(9245, 20, 1, 40, 99, 100, 99, cow_def, 0, 0, 1, 1, &st);
    CHECK("Onyx bolts (e) heal 25% of damage on living NPC", onyx.proc_triggered && onyx.heal == onyx.modified_damage / 4);
    OsrsBoltProcAllResult dstone_cow = world_gear_bolt_proc(9244, 20, 1, 40, 99, 100, 99, cow_def, 0, 0, 1, 1, &st);
    OsrsBoltProcAllResult dstone_drg = world_gear_bolt_proc(9244, 20, 1, 40, 99, 100, 99, kbd_def, 0, 0, 1, 1, &st);
    CHECK("Dragonstone bolts (e) bonus on non-dragon, blocked on dragon",
          dstone_cow.proc_triggered && dstone_cow.modified_damage > 20 && !dstone_drg.proc_triggered && dstone_drg.modified_damage == 20);
    OsrsBoltProcAllResult em = world_gear_bolt_proc(9241, 10, 1, 40, 99, 100, 99, cow_def, 0, 0, 1, 1, &st);
    CHECK("Emerald bolts (e) apply poison severity 25", em.proc_triggered && em.poison == 25);
    OsrsBoltProcAllResult jd = world_gear_bolt_proc(9237, 10, 1, 40, 99, 100, 99, cow_def, 0, 0, 1, 1, &st);
    CHECK("Jade bolts (e) apply 8-tick bind", jd.proc_triggered && jd.freeze == 8);
    OsrsBoltProcAllResult sap = world_gear_bolt_proc(9240, 10, 1, 40, 99, 99, 99, 0, 0, 0, 1, 0, &st);
    CHECK("Sapphire bolts (e) drain & restore prayer in PvP", sap.proc_triggered && sap.prayer_drain >= 4 && sap.prayer_restore >= 2);
    OsrsBoltProcAllResult rub = world_gear_bolt_proc(9242, 10, 1, 40, 99, 500, 99, kbd_def, 1, 0, 1, 1, &st);
    CHECK("Ruby bolts (e) with ZCB deal 110 capped and cost 9 HP", rub.proc_triggered && rub.modified_damage == 110 && rub.attacker_hp_cost == 9);
    OsrsBoltProcAllResult low = world_gear_bolt_proc(21944, 10, 1, 40, 99, 500, 9, kbd_def, 1, 0, 1, 1, &st);
    CHECK("Evoke with ruby dragon bolts at 9 HP keeps the original hit and costs nothing",
          !low.proc_triggered && low.modified_damage == 10 && !low.attacker_hp_cost);

    world_destroy(w);
}

int main(void) {
    OsrsWorldStatic ws = osrs_world_open(osrs_world_bin_path());
    S = &ws;
    SC = world_scratch_create();
    test_tables_and_attrs();
    test_self_buff_specs();
    test_melee_specials_and_burn();
    test_ranged_and_magic_specials();
    test_pvp_specials_and_defensive_gear();
    test_gear_sets_and_bolts();
    world_scratch_destroy(SC);
    osrs_world_close(&ws);
    return osrs_test_summary();
}
