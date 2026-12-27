#ifndef OSRS_WORLD_CHARGES_H
#define OSRS_WORLD_CHARGES_H

/* Charged objs (charged_objs.tsv). Charges live on the obj as its 32-bit vars (rsmod InvObj.vars, ObjChargeManager): every
   container slot carries them, an obj with vars never stacks or notes, the charged form is a distinct obj (cache param 2257 links
   it to its charges row) that turns back into the uncharged obj when its last charge goes. */

#include "ocean/osrs/osrs_inventory_obj.h"
#include "ocean/osrs/world/world_market.h"
#include "ocean/osrs/world/gen/charges_generated.h"

static inline uint32_t world_bp_type(uint32_t vars) { return vars & 0xF; }
static inline uint32_t world_bp_darts(uint32_t vars) { return vars >> 4 & 0x3FFF; }
static inline uint32_t world_bp_scales(uint32_t vars) { return vars >> 18; }
static inline uint32_t world_bp_vars(uint32_t type, uint32_t darts, uint32_t scales) { return type | darts << 4 | scales << 18; }
static inline uint16_t world_bp_dart(uint32_t vars) { return world_bp_type(vars) ? WORLD_BLOWPIPE_DARTS[world_bp_type(vars) - 1] : OSRS_OBJ_NONE; }

/** The blowpipe dart type of obj (index + 1 into WORLD_BLOWPIPE_DARTS), 0 when the blowpipe does not load it. */
static inline uint32_t world_bp_dart_type(uint16_t obj) {
    for (uint32_t k = 0; k < WORLD_BLOWPIPE_DART_COUNT; k++)
        if (WORLD_BLOWPIPE_DARTS[k] == obj) return k + 1;
    return 0;
}

/** The WORLD_CHARGE_OBJS entry of obj, NULL when obj belongs to no charged family. */
static inline const WorldChargeObj* world_charge_obj(uint16_t obj) {
    int lo = 0, hi = WORLD_CHARGE_OBJ_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (WORLD_CHARGE_OBJS[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < WORLD_CHARGE_OBJ_COUNT && WORLD_CHARGE_OBJS[lo].obj == obj ? &WORLD_CHARGE_OBJS[lo] : NULL;
}

static inline const WorldChargeRow* world_charge_row(const WorldChargeObj* c) { return &WORLD_CHARGE_ROWS[c->row]; }

static inline WorldChargeAct world_charge_act(const WorldChargeObj* c, uint8_t op) { return (WorldChargeAct)(c->ops >> (3 * (op - 1)) & 7); }

/** Charges held: the full obj its maximum, a blowpipe its scales, an uncharged obj none, else vars. */
static inline uint32_t world_charges(const WorldChargeObj* c, uint32_t vars) {
    const WorldChargeRow* r = world_charge_row(c);
    if (c->form == WORLD_CHARGE_FORM_FULL) return r->max;
    return c->form == WORLD_CHARGE_FORM_UNCHARGED ? 0 : r->use == WORLD_CHARGE_BLOWPIPE ? world_bp_scales(vars) : vars;
}

/** The obj of row r holding n charges: the uncharged obj at 0, else the degradation stage of its quarter (wiki Barrows equipment: 100, 75,
    50, 25 down to 0), the charged obj for a family without stages. */
static inline uint16_t world_charge_form_obj(const WorldChargeRow* r, uint32_t n) {
    if (!n) return r->uncharged;
    if (n == r->max && r->full != OSRS_OBJ_NONE) return r->full;
    return r->stage[(r->max - n) * r->n_stage / r->max];
}

/** Charges of a charged-family obj with vars, 0 for any other obj. */
static inline uint32_t world_obj_charges(uint16_t obj, uint32_t vars) {
    const WorldChargeObj* c = obj == OSRS_OBJ_NONE ? NULL : world_charge_obj(obj);
    return c ? world_charges(c, vars) : 0;
}

/** Charges the client shows on obj with vars (the item charge overlay): a loaded blowpipe the fewer of its scales and darts. */
static inline uint32_t world_obj_shown_charges(uint16_t obj, uint32_t vars) {
    uint32_t n = world_obj_charges(obj, vars);
    return obj == WORLD_BLOWPIPE_OBJ && world_bp_darts(vars) < n ? world_bp_darts(vars) : n;
}

typedef struct {
    int n;
    uint16_t obj[2 + WORLD_CHARGE_MATS];
    uint32_t count[2 + WORLD_CHARGE_MATS];
} WorldChargeParts;

/** What Uncharge leaves of a charged or full obj with vars: the uncharged obj, the materials of its charges Uncharge returns and a
    blowpipe's darts. */
static inline WorldChargeParts world_charge_parts(const WorldChargeObj* c, uint32_t vars) {
    const WorldChargeRow* r = world_charge_row(c);
    WorldChargeParts p = {1, {r->uncharged}, {1}};
    uint32_t n = world_charges(c, vars);
    for (int k = 0; k < r->n_mat && n; k++) {
        if (r->keep >> k & 1) continue;
        uint32_t ret = (uint32_t)((uint64_t)n * r->per[k] / r->gain);
        if (ret) p.obj[p.n] = r->mat[k], p.count[p.n++] = ret;
    }
    if (r->use == WORLD_CHARGE_BLOWPIPE && world_bp_darts(vars)) p.obj[p.n] = world_bp_dart(vars), p.count[p.n++] = world_bp_darts(vars);
    return p;
}

/** Liquidation value V of one obj with vars: a charged obj (untradeable, never without vars) is worth what Uncharge leaves of it plus the
    share of a material that gives several charges its charges still hold; a degraded obj the full obj less its repair, at least the
    uncharged obj. */
static inline uint64_t world_obj_value(uint16_t obj, uint32_t vars) {
    const WorldChargeObj* c = vars ? world_charge_obj(obj) : NULL;
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED) return wm_liquidation_value(obj);
    const WorldChargeRow* r = world_charge_row(c);
    uint32_t n = world_charges(c, vars);
    if (r->repair) {
        int64_t v = (int64_t)wm_liquidation_value(r->full) - (int64_t)(r->max - n) * r->repair, floor = (int64_t)wm_liquidation_value(r->uncharged);
        return (uint64_t)(v > floor ? v : floor);
    }
    WorldChargeParts p = world_charge_parts(c, vars);
    uint64_t v = 0;
    if (r->gain > 1)
        for (int k = 0; k < r->n_mat; k++)
            if (r->keep >> k & 1) v += (uint64_t)wm_liquidation_value(r->mat[k]) * n * r->per[k] / r->gain;
    for (int k = 0; k < p.n; k++) v += (uint64_t)wm_liquidation_value(p.obj[k]) * p.count[k];
    return v;

}

#endif
