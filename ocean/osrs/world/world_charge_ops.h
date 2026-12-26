#ifndef OSRS_WORLD_CHARGE_OPS_H
#define OSRS_WORLD_CHARGE_OPS_H

/* Charged obj ops (WORLD_SCRIPT_CHARGE) and charge spending (world_charges.h holds the obj state). A count dialog charges the most
   the inventory pays for and a repair dialog repairs everything the coins pay for (DEVIATIONS). */

#include "ocean/osrs/osrs_damage.h"
#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/world_charges.h"

/* osrs-dumps rev 241 [bob] (Lumbridge axe shop) op4=Repair: the repairer of degraded objs in the world (wiki Barrows equipment). */
#define WORLD_REPAIR_NPC 10619
#define WORLD_REPAIR_OP 4
/* osrs-dumps rev 241 [ring_of_recoil] iop4=Break. */
#define WORLD_RECOIL_BREAK_OP 4
#define WORLD_RECOIL_MAX 40

/** Whether obj charges row r when used on it: one of its materials, noted or not (wiki Trident of the Seas: the runes or the coins;
    wiki Ring of suffering: noted rings of recoil), a dart for the blowpipe. */
static inline int world_charge_material(const WorldChargeRow* r, uint16_t obj) {
    if (r->use == WORLD_CHARGE_BLOWPIPE && world_bp_dart_type(obj)) return 1;
    for (int k = 0; k < r->n_mat; k++)
        if (r->mat[k] == obj || r->mat[k] == osrs_obj_uncert(obj)) return 1;
    return 0;
}

/** The inventory slot of t a charge use or op acts on, -1 when t is no charge action. */
static inline int world_charge_slot(const WorldTarget* t) {
    const WorldChargeObj* c = world_charge_obj(t->type);
    if (t->op != WORLD_OP_USE) {
        if (t->type == WORLD_RING_OF_RECOIL_OBJ && t->op == WORLD_RECOIL_BREAK_OP) return (int)t->handle;
        return c && t->op >= 1 && t->op <= 5 && world_charge_act(c, t->op) != WORLD_CHARGE_ACT_NONE ? (int)t->handle : -1;
    }
    if (c && world_charge_material(world_charge_row(c), t->use_obj)) return (int)t->handle;
    const WorldChargeObj* u = world_charge_obj(t->use_obj);
    return u && world_charge_material(world_charge_row(u), t->type) ? t->use_slot : -1;
}

/** Marks every obj some charged family takes by use (the family's objs, their materials noted or not, the blowpipe's darts) in use_src. */
static inline void world_charge_use_objs(uint8_t* use_src) {
    for (int i = 0; i < WORLD_CHARGE_OBJ_COUNT; i++) use_src[WORLD_CHARGE_OBJS[i].obj] |= 1u << WORLD_TARGET_HELD;
    for (int i = 0; i < WORLD_CHARGE_ROW_COUNT; i++)
        for (int k = 0; k < WORLD_CHARGE_ROWS[i].n_mat; k++) {
            uint16_t m = WORLD_CHARGE_ROWS[i].mat[k];
            use_src[m] |= 1u << WORLD_TARGET_HELD;
            if (osrs_obj_cert_link(m) != OSRS_OBJ_NONE) use_src[osrs_obj_cert_link(m)] |= 1u << WORLD_TARGET_HELD;
        }
    for (int k = 0; k < WORLD_BLOWPIPE_DART_COUNT; k++) use_src[WORLD_BLOWPIPE_DARTS[k]] |= 1u << WORLD_TARGET_HELD;
}

/** Adds the parts to inv after slot turned into obj with vars, all or nothing. */
static inline int world_charge_commit(OsrsObjInventory* inv, int slot, uint16_t obj, uint32_t vars, const WorldChargeParts* p, int first) {
    OsrsObjInventory sim = *inv;
    sim.obj[slot] = obj, sim.count[slot] = obj == OSRS_OBJ_NONE ? 0 : 1, sim.vars[slot] = vars;
    for (int k = first; k < p->n; k++)
        if (!osrs_obj_inv_add(&sim, p->obj[k], p->count[k])) return 0;
    sim.rev = osrs_rev_next(sim.rev);
    *inv = sim;
    return 1;
}

/** Charges slot from the inventory (ObjChargeManager.addCharges): a blowpipe takes all the scales or darts used on it (a new dart type
    swaps the loaded darts out first), any other family as many charges as every material pays for, up to its maximum (a material that
    gives several charges only in whole objs, the used obj noted or not). Rings of recoil charging a ring of suffering also reset the
    account's recoil count (wiki Ring of recoil). */
static inline void world_charge_add(World* w, uint32_t agent, int slot, uint16_t used) {
    OsrsObjInventory* inv = &w->agents[agent].inv;
    const WorldChargeObj* c = world_charge_obj(inv->obj[slot]);
    const WorldChargeRow* r = world_charge_row(c);
    uint32_t have = world_charges(c, inv->vars[slot]);
    if (r->use == WORLD_CHARGE_BLOWPIPE) {
        uint32_t vars = c->form == WORLD_CHARGE_FORM_UNCHARGED ? 0 : inv->vars[slot], type = world_bp_dart_type(used);
        uint32_t scales = world_bp_scales(vars), darts = world_bp_darts(vars);
        if (type && darts && type != world_bp_type(vars)) {
            if (!osrs_obj_inv_add(inv, world_bp_dart(vars), darts)) {
                w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
                return;
            }
            darts = 0;
        }
        uint32_t room = r->max - (type ? darts : scales), held = w_inv_count(w, agent, used), n = held < room ? held : room;
        if (!n) return;
        osrs_obj_inv_del(inv, used, n);
        vars = type ? world_bp_vars(type, darts + n, scales) : world_bp_vars(world_bp_type(vars), darts, scales + n);
        inv->obj[slot] = r->charged, inv->vars[slot] = vars, inv->rev = osrs_rev_next(inv->rev);
        return;
    }
    uint16_t mat[WORLD_CHARGE_MATS];
    for (int k = 0; k < r->n_mat; k++) mat[k] = osrs_obj_uncert(used) == r->mat[k] ? used : r->mat[k];
    int unnoted_recoil = r->n_mat == 1 && r->mat[0] == WORLD_RING_OF_RECOIL_OBJ && mat[0] == WORLD_RING_OF_RECOIL_OBJ;
    uint32_t recoil_first = unnoted_recoil ? (uint32_t)(WORLD_RECOIL_MAX - w->agents[agent].c.recoil_used) : r->gain;
    uint32_t room = r->max - have;
    uint32_t n = unnoted_recoil ? (room >= recoil_first ? 1u + (room - recoil_first) / r->gain : 0u) : room / r->gain;
    for (int k = 0; k < r->n_mat; k++) {
        uint32_t afford = w_inv_count(w, agent, mat[k]) / r->per[k];
        n = afford < n ? afford : n;
    }
    if (!n) {
        w_message(w, agent, have == r->max ? WORLD_MSG_NOTHING_INTERESTING : WORLD_MSG_TOOL_REQUIRED);
        return;
    }
    for (int k = 0; k < r->n_mat; k++) osrs_obj_inv_del(inv, mat[k], n * r->per[k]);
    uint32_t added = unnoted_recoil ? recoil_first + (n - 1u) * r->gain : n * r->gain;
    if (unnoted_recoil) w->agents[agent].c.recoil_used = 0;
    uint32_t next = have + added;
    uint16_t out = world_charge_form_obj(r, next);
    inv->obj[slot] = out, inv->vars[slot] = out == r->full ? 0 : next, inv->rev = osrs_rev_next(inv->rev);
}

/** Repair price of the obj in slot (wiki Barrows equipment: the points lost of 1,000 times the family's coins per point), 0 for an obj
    no repairer takes. */
static inline uint32_t world_repair_price(const OsrsObjInventory* inv, int slot) {
    const WorldChargeObj* c = inv->obj[slot] == OSRS_OBJ_NONE ? NULL : world_charge_obj(inv->obj[slot]);
    if (!c || c->form == WORLD_CHARGE_FORM_FULL || !world_charge_row(c)->repair) return 0;
    return (world_charge_row(c)->max - world_charges(c, inv->vars[slot])) * world_charge_row(c)->repair;
}

/** Repair at the repairer (Bob's Repair): every degraded or broken obj in the inventory the coins pay for, in slot order, becomes its
    full obj. */
static inline void world_charge_repair(World* w, uint32_t agent) {
    OsrsObjInventory* inv = &w->agents[agent].inv;
    int repaired = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) {
        uint32_t price = world_repair_price(inv, s);
        if (!price || w_inv_count(w, agent, WORLD_ENV_COINS) < price) continue;
        osrs_obj_inv_del(inv, WORLD_ENV_COINS, price);
        inv->obj[s] = world_charge_row(world_charge_obj(inv->obj[s]))->full, inv->vars[s] = 0, inv->rev = osrs_rev_next(inv->rev);
        repaired++;
    }
    if (!repaired) w_message(w, agent, WORLD_MSG_NOTHING_INTERESTING);
}

/** Runs the charge use or op t on the agent's inventory, or the repairer's Repair. A ring of recoil's Break shatters it and resets the
    account's recoil count (wiki Ring of recoil). */
static inline void world_charge_script(World* w, uint32_t agent, const WorldTarget* t) {
    OsrsObjInventory* inv = &w->agents[agent].inv;
    if (t->kind == WORLD_TARGET_NPC) {
        world_charge_repair(w, agent);
        return;
    }
    int slot = world_charge_slot(t);
    if (t->op == WORLD_OP_USE) {
        world_charge_add(w, agent, slot, inv->obj[slot] == t->type ? t->use_obj : t->type);
        return;
    }
    if (inv->obj[slot] == WORLD_RING_OF_RECOIL_OBJ) {
        inv->obj[slot] = OSRS_OBJ_NONE, inv->count[slot] = 0, inv->rev = osrs_rev_next(inv->rev);
        w->agents[agent].c.recoil_used = 0;
        return;
    }
    const WorldChargeObj* c = world_charge_obj(inv->obj[slot]);
    const WorldChargeRow* r = world_charge_row(c);
    uint32_t vars = inv->vars[slot];
    WorldChargeParts p = {0};
    switch (world_charge_act(c, t->op)) {
        case WORLD_CHARGE_ACT_CHARGE: world_charge_add(w, agent, slot, r->mat[0]); return;
        case WORLD_CHARGE_ACT_UNCHARGE:
            p = world_charge_parts(c, vars);
            if (!world_charge_commit(inv, slot, r->uncharged, 0, &p, 1)) w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
            return;
        case WORLD_CHARGE_ACT_UNLOAD:
            p = (WorldChargeParts){1, {world_bp_dart(vars)}, {world_bp_darts(vars)}};
            if (!world_bp_darts(vars)) return;
            if (!world_charge_commit(inv, slot, world_bp_scales(vars) ? r->charged : r->uncharged, world_bp_vars(0, 0, world_bp_scales(vars)), &p, 0))
                w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
            return;
        case WORLD_CHARGE_ACT_DISMANTLE:
            p.n = r->n_dismantle;
            for (int k = 0; k < p.n; k++) p.obj[k] = r->dismantle[k], p.count[k] = r->dismantle_n[k];
            if (!world_charge_commit(inv, slot, OSRS_OBJ_NONE, 0, &p, 0)) w_message(w, agent, WORLD_MSG_INVENTORY_FULL);
            return;
        case WORLD_CHARGE_ACT_REFUSE: w_message(w, agent, WORLD_MSG_TOOL_REQUIRED); return;
        case WORLD_CHARGE_ACT_CHECK:
        case WORLD_CHARGE_ACT_NONE: return;
    }
}

/** Spends n charges of the charged or full obj worn at wearpos (ObjChargeManager.reduceWornCharges): it shows its degradation stage, the
    last charge turns it into its uncharged obj. Leaves zero-vars charged fixtures untouched so tests poking worn.obj directly keep firing. */
static inline void world_charge_spend_worn(OsrsObjWorn* worn, int wearpos, uint32_t n) {
    const WorldChargeObj* c = world_charge_obj(worn->obj[wearpos]);
    const WorldChargeRow* r = world_charge_row(c);
    uint32_t left = world_charges(c, worn->vars[wearpos]);
    if (!left) return;
    left = left > n ? left - n : 0;
    worn->obj[wearpos] = world_charge_form_obj(r, left), worn->vars[wearpos] = left;
    worn->rev = osrs_rev_next(worn->rev);
}

/** Moves a depleted uncharged obj that cannot stay worn (kraken tentacle, broken Perilous Moons armour) into the inventory or under the agent. */
static inline void world_charge_unequip_if_broken(World* w, uint32_t agent, int wearpos, uint16_t uncharged) {
    WorldAgent* a = &w->agents[agent];
    uint16_t left = a->worn.obj[wearpos];
    if (left != uncharged || osrs_obj_equip(left)) return;
    a->worn.obj[wearpos] = OSRS_OBJ_NONE, a->worn.count[wearpos] = 0, a->worn.vars[wearpos] = 0;
    a->worn.rev = osrs_rev_next(a->worn.rev);
    if (!osrs_obj_inv_add(&a->inv, left, 1))
        world_obj_drop_at(w, left, 1, osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane), agent);
}

/* The worn slots of the COMBAT families (helms, weapons, Barrows/Moons bodies and legs) and their clocks in WorldCombatQueues. */
static const uint8_t WORLD_CHARGE_COMBAT_WEARPOS[4] = {OSRS_WEARPOS_HAT, OSRS_WEARPOS_RIGHT_HAND, OSRS_WEARPOS_TORSO, OSRS_WEARPOS_LEGS};

/** The agent is in combat this tick (an attack it made or took): a worn COMBAT obj with charges spends them when its clock has run out
    (wiki Serpentine helm: on entering combat, and again each period ticks while still in it; wiki Barrows/Moons equipment: a fully
    repaired piece too, into its first degraded stage) and restarts the clock. Swapping to another family in the same wearpos resets its clock. */
static inline void world_charge_combat(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    for (int k = 0; k < 4; k++) {
        int wearpos = WORLD_CHARGE_COMBAT_WEARPOS[k];
        const WorldChargeObj* c = a->worn.obj[wearpos] == OSRS_OBJ_NONE ? NULL : world_charge_obj(a->worn.obj[wearpos]);
        if (!c || c->form == WORLD_CHARGE_FORM_UNCHARGED || world_charge_row(c)->use != WORLD_CHARGE_COMBAT) {
            a->c.q->charge_row[k] = 0;
            a->c.q->charge_clock[k] = 0;
            continue;
        }
        uint8_t tag = (uint8_t)(c->row + 1u);
        if (a->c.q->charge_row[k] != tag) {
            a->c.q->charge_row[k] = tag;
            a->c.q->charge_clock[k] = 0;
        }
        if (w->tick < a->c.q->charge_clock[k]) continue;
        const WorldChargeRow* r = world_charge_row(c);
        world_charge_spend_worn(&a->worn, wearpos, r->spend);
        world_charge_unequip_if_broken(w, agent, wearpos, r->uncharged);
        a->c.q->charge_clock[k] = w->tick + r->period;
    }
}

/** A melee attack spends one charge of a wielded charged melee family (Abyssal tentacle, Scythe of Vitur, Arclight, Wilderness chainmaces). */
static inline void world_charge_melee(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    uint16_t obj = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    const WorldChargeObj* c = obj == OSRS_OBJ_NONE ? NULL : world_charge_obj(obj);
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED || world_charge_row(c)->use != WORLD_CHARGE_MELEE) return;
    world_charge_spend_worn(&a->worn, OSRS_WEARPOS_RIGHT_HAND, 1);
    world_charge_unequip_if_broken(w, agent, OSRS_WEARPOS_RIGHT_HAND, world_charge_row(c)->uncharged);
}

/** A ranged attack spends one charge of a wielded charged ranged weapon (Venator bow, Bow of Faerdhinen, Craw's/Webweaver bow). */
static inline void world_charge_ranged(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    uint16_t obj = a->worn.obj[OSRS_WEARPOS_RIGHT_HAND];
    const WorldChargeObj* c = obj == OSRS_OBJ_NONE ? NULL : world_charge_obj(obj);
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED || world_charge_row(c)->use != WORLD_CHARGE_ATTACK) return;
    world_charge_spend_worn(&a->worn, OSRS_WEARPOS_RIGHT_HAND, 1);
    world_charge_unequip_if_broken(w, agent, OSRS_WEARPOS_RIGHT_HAND, world_charge_row(c)->uncharged);
}

/** Successful melee hits spend charges of a worn Amulet of blood fury (reverts to Amulet of fury when depleted). */
static inline void world_charge_blood_fury(World* w, uint32_t agent, uint32_t hits) {
    if (!hits) return;
    WorldAgent* a = &w->agents[agent];
    uint16_t obj = a->worn.obj[OSRS_WEARPOS_FRONT];
    const WorldChargeObj* c = obj == OSRS_OBJ_NONE ? NULL : world_charge_obj(obj);
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED || world_charge_row(c)->use != WORLD_CHARGE_MELEE) return;
    world_charge_spend_worn(&a->worn, OSRS_WEARPOS_FRONT, hits);
}

/** A standard elemental combat or bind spell spends one charge of a matching charged off-hand Tome of fire/water/earth. */
static inline void world_charge_tome(World* w, uint32_t agent, uint8_t element, int is_bind) {
    WorldAgent* a = &w->agents[agent];
    uint16_t shield = a->worn.obj[OSRS_WEARPOS_LEFT_HAND];
    if (!((shield == 20714u && element == 3) || (shield == 25574u && (element == 1 || is_bind)) || (shield == 30064u && element == 2))) return;
    const WorldChargeObj* c = world_charge_obj(shield);
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED) return;
    world_charge_spend_worn(&a->worn, OSRS_WEARPOS_LEFT_HAND, 1);
}


/** Recoil of a hit that took taken hitpoints from the agent (wiki Ring of recoil: 10% + 1 onto the attacker): a worn ring of recoil deals
    at most what the account's 40 points have left and shatters at the last, a charged ring of suffering spends a charge per point.
    Returns the recoil to deal. */
static inline int world_recoil(WorldAgent* a, int taken) {
    uint16_t ring = a->worn.obj[OSRS_WEARPOS_RING];
    int recoil = osrs_recoil_damage(taken);
    if (ring == WORLD_RING_OF_RECOIL_OBJ) {
        int left = WORLD_RECOIL_MAX - a->c.recoil_used;
        recoil = recoil < left ? recoil : left;
        a->c.recoil_used = (uint8_t)(a->c.recoil_used + recoil);
        if (a->c.recoil_used == WORLD_RECOIL_MAX)
            a->worn.obj[OSRS_WEARPOS_RING] = OSRS_OBJ_NONE, a->worn.count[OSRS_WEARPOS_RING] = 0, a->worn.rev = osrs_rev_next(a->worn.rev), a->c.recoil_used = 0;
        return recoil;
    }
    const WorldChargeObj* c = ring == OSRS_OBJ_NONE ? NULL : world_charge_obj(ring);
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED || world_charge_row(c)->use != WORLD_CHARGE_RECOIL) return 0;
    uint32_t left = world_charges(c, a->worn.vars[OSRS_WEARPOS_RING]);
    recoil = (uint32_t)recoil < left ? recoil : (int)left;
    world_charge_spend_worn(&a->worn, OSRS_WEARPOS_RING, (uint32_t)recoil);
    return recoil;
}

#endif
