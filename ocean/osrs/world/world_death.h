#ifndef OSRS_WORLD_DEATH_H
#define OSRS_WORLD_DEATH_H

#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/world_market.h"
#include "ocean/osrs/world/world_charges.h"
#include "ocean/osrs/osrs_prayers.h"
#include "ocean/osrs/osrs_consumables.h"
#include "ocean/osrs/world/gen/combat_anims_generated.h"
#include "ocean/osrs/world/gen/combat_data_generated.h"

#define WORLD_DEATH_FALL_DELAY 1
#define WORLD_DEATH_RESPAWN_DELAY 3
#define WORLD_RESPAWN_X 3221u
#define WORLD_RESPAWN_Y 3219u
#define WORLD_RESPAWN_FALADOR_X 2970u
#define WORLD_RESPAWN_FALADOR_Y 3342u
#define WORLD_RESPAWN_RADIUS 3u
#define WORLD_GRAVE_TICKS 1500u
#define WORLD_PVP_DEATH_TICKS 50u
#define WORLD_KEPT_ITEMS 3
#define WORLD_FEE_FREE_BELOW 100000u
#define WORLD_GRAVE_FEE_CAP 500000u
#define WORLD_PVP_LOOT_DESPAWN (OSRS_WILDY_PVP_LOOT_PRIVATE_TICKS + OSRS_WILDY_PVP_LOOT_PUBLIC_TICKS)
#define WORLD_GRAVE_UNSTACKABLE_KEEP 28
#define WORLD_GRAVE_SUPPLY_DESPAWN 6000u
#define WORLD_REV_CAVES_DESPAWN 6000u

enum { WORLD_RNG_RESPAWN = 0x10100 };

static inline const OsrsConsumable* world_consumable(uint16_t obj) {
    int lo = 0, hi = OSRS_CONSUMABLE_COUNT;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (OSRS_CONSUMABLES[mid].obj < obj) lo = mid + 1;
        else hi = mid;
    }
    return lo < OSRS_CONSUMABLE_COUNT && OSRS_CONSUMABLES[lo].obj == obj ? &OSRS_CONSUMABLES[lo] : NULL;
}

static inline int world_obj_is_combo_food(uint16_t obj) {
    const OsrsConsumable* c = world_consumable(obj);
    return c != NULL && c->kind == OSRS_CONSUMABLE_COMBO;
}

/** Grave (wiki rev 15352580): the Wilderness rule also deletes phoenix necklaces. */
static inline int world_death_supply(uint16_t obj) { return world_consumable(obj) != NULL || obj == OSRS_OBJ_PHOENIX_NECKLACE; }

/** OpenRune area.revenant_caves (revenant_caves.toml): (3136, 10048)..(3263, 10239), every plane. */
static inline int world_in_revenant_caves(uint32_t x, uint32_t y) { return x >= 3136 && x <= 3263 && y >= 10048 && y <= 10239; }

/** Items Kept on Death value: the higher of the GE guide price (wm_guide_price) and the high alchemy value. */
static inline uint32_t world_death_value(uint16_t obj) {
    uint16_t item = wm_item_of_obj(obj);
    uint32_t ge = item == WM_NO_ITEM ? 0 : wm_guide_price(item);
    int32_t alch = osrs_obj_high_alch(osrs_obj_uncert(obj));
    return ge > (int64_t)alch ? ge : (uint32_t)alch;
}

/** Items Kept on Death value of obj with vars: degraded Barrows/degradable items keep their full-item protection value;
    other charged objs are worth what Uncharge leaves of them. */
static inline uint64_t world_death_value_vars(uint16_t obj, uint32_t vars) {
    obj = osrs_obj_uncert(obj);
    const WorldChargeObj* c = world_charge_obj(obj);
    if (!c) return world_death_value(obj);
    const WorldChargeRow* r = world_charge_row(c);
    if (r->repair && r->full != OSRS_OBJ_NONE) return world_death_value(r->full);
    if (!vars || c->form != WORLD_CHARGE_FORM_CHARGED) return world_death_value(obj);
    WorldChargeParts p = world_charge_parts(c, vars);
    uint64_t v = 0;
    for (int k = 0; k < p.n; k++) v += (uint64_t)world_death_value(p.obj[k]) * p.count[k];
    return v;
}

/** Grave reclaim fee of one item (wiki Death/Item Recovery Fees > From a grave). */
static inline uint32_t world_grave_fee_item(uint64_t value) {
    return value < WORLD_FEE_FREE_BELOW ? 0 : value < 1000000u ? 1000u : value < 10000000u ? 10000u : 100000u;
}

/** Death's Office reclaim fee of one item: 5% for items worth 100k or more. */
static inline uint64_t world_office_fee_item(uint64_t value) { return value < WORLD_FEE_FREE_BELOW ? 0 : value / 20; }

/** Items Kept on Death rev 15433911: amulet of glory(6) notes are priced as a stack. */
static inline int world_office_glory_note(uint16_t obj) { return obj == osrs_obj_cert_link(11978); }

static inline uint64_t world_office_fee_entry(uint16_t obj, uint32_t count, uint32_t vars) {
    uint64_t unit = world_death_value_vars(obj, vars);
    if (world_office_glory_note(obj) && unit * count > WORLD_FEE_FREE_BELOW) return unit * count / 10;
    return world_office_fee_item(unit) * count;
}

/** Returns the receiving slot or -1 if full. Only combine units with the same reclaim rate. */
static inline int world_store_add(uint16_t* objs, uint32_t* counts, uint32_t* vars, uint16_t* n, int cap, uint16_t obj,
                                  uint32_t count, uint32_t item_vars, const uint8_t* discounts, uint8_t discount) {
    if (!item_vars && osrs_obj_has(obj, OSRS_OBJ_STACKABLE))
        for (int i = 0; i < *n; i++)
            if (objs[i] == obj && !vars[i] && (!discounts || discounts[i] == discount) && count <= OSRS_OBJ_STACK_LIMIT - counts[i]) {
                counts[i] += count;
                return i;
            }
    if (*n == cap) return -1;
    int slot = (*n)++;
    objs[slot] = obj, counts[slot] = count, vars[slot] = item_vars;
    return slot;
}

/** Death's Office holds 120 entries; overflow is deleted (wiki Death's Office rev 15394837). */
static inline int world_office_store(WorldOffice* o, uint16_t obj, uint32_t count, uint32_t vars) {
    return world_store_add(o->obj, o->count, o->vars, &o->n, WORLD_OFFICE_SLOTS, obj, count, vars, NULL, 0) >= 0;
}

static inline void world_office_add(World* w, uint32_t agent, uint16_t obj, uint32_t count, uint32_t vars) {
    w->combat.has_office = 1;
    world_office_store(&w->combat.offices[agent], obj, count, vars);
}

typedef enum { WORLD_DEATH_SAFE, WORLD_DEATH_WILDERNESS, WORLD_DEATH_REV_CAVES } WorldDeathArea;

typedef struct {
    uint32_t killer, tile;
    WorldDeathArea area;
    uint8_t discount, added, chargeable;
} WorldGraveLoss;

/** Record only losses that actually reach the grave, including merges into an existing stack. */
static inline void world_grave_add(World* w, uint32_t agent, WorldGraveLoss* loss, uint16_t obj, uint32_t count, uint32_t vars, uint8_t inv_slot) {
    WorldGrave* g = &w->combat.graves[agent];
    int chargeable = world_death_value_vars(obj, vars) >= WORLD_FEE_FREE_BELOW;
    uint8_t discount = loss->discount && chargeable;
    int before = g->n;
    int slot = world_store_add(g->obj, g->count, g->vars, &g->n, WORLD_GRAVE_SLOTS, obj, count, vars, g->discount_quarter, discount);
    if (slot < 0) {
        world_office_add(w, agent, obj, count, vars);
        return;
    }
    w->combat.has_grave = 1;
    if (slot == before || inv_slot) g->inv_slot[slot] = inv_slot;
    g->discount_quarter[slot] = discount;
    loss->added = 1;
    loss->chargeable |= chargeable;
}

static inline int world_grave_active(const World* w, uint32_t agent) { return w->combat.has_grave && w->combat.graves[agent].n > 0; }

/** Tombs of Amascut uses the same item tiers and cap as an undiscounted grave. */
static inline uint32_t world_grave_fee_add(uint32_t fee, uint32_t cap, uint16_t obj, uint32_t count, uint32_t vars, int discounted) {
    uint64_t unit = world_grave_fee_item(world_death_value_vars(obj, vars));
    if (discounted) unit /= 4;
    uint64_t total = fee + unit * count;
    return total < cap ? (uint32_t)total : cap;
}

/** Grave (wiki rev 15352580): one cap across all visits, with a 75% reduction for eligible learning deaths. */
static inline uint64_t world_grave_fee(const WorldGrave* g, const uint8_t* moved) {
    uint32_t cap = g->discounted_cap ? WORLD_GRAVE_FEE_CAP / 4 : WORLD_GRAVE_FEE_CAP;
    uint32_t remaining = cap - g->paid;
    uint32_t fee = 0;
    for (int i = 0; i < g->n && fee < remaining; i++)
        if (!moved || moved[i]) fee = world_grave_fee_add(fee, remaining, g->obj[i], g->count[i], g->vars[i], g->discount_quarter[i]);
    return fee;
}

/** Death's Office fee of the entries with moved[i] set (all when moved is NULL). */
static inline uint64_t world_office_fee(const WorldOffice* o, const uint8_t* moved) {
    uint64_t fee = 0;
    for (int i = 0; i < o->n; i++)
        if (!moved || moved[i]) fee += world_office_fee_entry(o->obj[i], o->count[i], o->vars[i]);
    return fee;
}

/** Any death store is worth its liquidation value less the outstanding fee, or zero if better abandoned. */
static inline uint64_t world_store_value(const uint16_t* obj, const uint32_t* count, const uint32_t* vars, int n, uint64_t fee) {
    uint64_t gross = 0;
    for (int i = 0; i < n; i++) gross += world_obj_value(obj[i], vars[i]) * count[i];
    return gross > fee ? gross - fee : 0;
}

static inline void world_store_revalue(World* w, uint32_t agent) {
    WorldGrave* g = &w->combat.graves[agent];
    WorldOffice* o = &w->combat.offices[agent];
    g->value = world_store_value(g->obj, g->count, g->vars, g->n, world_grave_fee(g, NULL));
    o->value = world_store_value(o->obj, o->count, o->vars, o->n, world_office_fee(o, NULL));
}

/** A merge changes the Office even if its slot count stays fixed. Discarded overflow does not. */
static inline int world_grave_to_office(const WorldGrave* g, WorldOffice* o) {
    int changed = 0;
    for (int i = 0; i < g->n; i++) changed |= world_office_store(o, g->obj[i], g->count[i], g->vars[i]);
    return changed;
}

/** Simulate only when capacity can discard entries or merging can reprice an existing stack. */
static inline uint64_t world_grave_transfer_fee(const World* w, uint32_t agent) {
    const WorldGrave* g = &w->combat.graves[agent];
    const WorldOffice* o = &w->combat.offices[agent];
    int simulate = g->n + o->n > WORLD_OFFICE_SLOTS;
    for (int i = 0; !simulate && i < g->n; i++) simulate = world_office_glory_note(g->obj[i]);
    if (simulate) {
        WorldOffice sim = *o;
        world_grave_to_office(g, &sim);
        return world_office_fee(&sim, NULL) - world_office_fee(o, NULL);
    }
    uint64_t fee = 0;
    for (int i = 0; i < g->n; i++) fee += world_office_fee_entry(g->obj[i], g->count[i], g->vars[i]);
    return fee;
}

/** Expiry and a voluntary early transfer have identical storage and wealth effects. */
static inline int world_grave_transfer(World* w, uint32_t agent) {
    WorldGrave* g = &w->combat.graves[agent];
    if (w->agents[agent].modal == WORLD_MODAL_GRAVE) w_close_modal(w, agent);
    if (g->n) w->combat.has_office = 1;
    int changed = world_grave_to_office(g, &w->combat.offices[agent]);
    g->n = 0;
    g->paid = g->started_tick = g->expire_tick = g->discounted_cap = 0;
    world_store_revalue(w, agent);
    return changed;
}

/** Returns whether expiry changed the Office contents, not whether the grave expired. */
static inline int world_grave_expire(World* w, uint32_t agent) {
    if (!world_grave_active(w, agent) || w->tick < w->combat.graves[agent].expire_tick) return 0;
    w->tally[agent].grave_expiries++;
    return world_grave_transfer(w, agent);
}

static inline int world_death_keep_count(const World* w, uint32_t agent) {
    const WorldCombatAgent* c = &w->agents[agent].c;
    int protect = c->protect_item || (c->prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_PROTECT_ITEM));
    return (c->skull_until > w->tick ? OSRS_WILDY_KEPT_ITEMS_SKULLED : WORLD_KEPT_ITEMS) + (protect ? OSRS_WILDY_PROTECT_ITEM_EXTRA : 0);
}

typedef enum { WORLD_KEEP_PVM, WORLD_KEEP_PVP, WORLD_KEEP_RETRIEVAL } WorldKeepMode;

static inline WorldKeepMode world_death_mode(const WorldAgent* a, uint32_t killer) {
    return killer != WORLD_NO_AGENT || world_in_revenant_caves(a->p.x, a->p.y) ? WORLD_KEEP_PVP : WORLD_KEEP_PVM;
}

/** Items Kept on Death, Never kept (rev 15383328); item forms from tools/skill_data/wiki_item_ids.tsv.
    These cannot win protection or generate a grave entry, service entry or killer drop. */
static inline int world_death_destroyed(uint16_t obj, WorldKeepMode mode) {
    switch (osrs_obj_uncert(obj)) {
        case 12791: case 9433: /* unlocked rune pouch, bolt pouch */
            return mode == WORLD_KEEP_PVP;
        case WORLD_OBJ_LOOTING_BAG: case WORLD_OBJ_LOOTING_BAG_OPEN:
        case 12789: case 13660: /* clue box, Chronicle */
        case 10146: case 10147: case 10148: case 10149: case 28831: case 28834: /* salamanders */
        case 12854: case 4202: case 6465: /* Flamtaer bag, rings of Charos */
        case 9084: case 9096: case 9097: case 9098: case 9099: case 9100: case 9101: case 9102: case 9104: /* lunar gear */
        case 775: case 776: case 777: case 778: /* steel gauntlets and enchantments */
        case 11258: case 11259: case 12853: /* jar generator, magic net, used amulet of the damned */
        case 24372: case 24374: case 24376: case 24378: case 24380: case 24382: case 24384: /* league trophies */
        case 25042: case 25044: case 25046: case 25048: case 25050: case 25052: case 25054:
        case 26503: case 26505: case 26507: case 26509: case 26511: case 26513: case 26515:
        case 28751: case 28753: case 28755: case 28757: case 28759: case 28761: case 28763:
        case 30465: case 30467: case 30469: case 30471: case 30473: case 30475: case 30477:
        case 33345: case 33347: case 33349: case 33351: case 33353: case 33355: case 33357:
            return 1;
        default: return 0;
    }
}

/** Items Kept on Death, Always kept. Both ordinary death types exempt these from value ranking. */
static inline int world_death_always_kept(uint16_t obj) {
    switch (obj) {
        case 33716: /* blisterwood stake */
        case 26914: case 26990: case 26992: case 26994: /* amulet of the Eye */
        case 29914: case 29915: case 29916: case 29918: /* butler's uniform */
        case 28577: case 2409: /* crystal chime, Witch's House door key */
        case 29566: case 29568: case 29570: /* dark squall */
        case 29868: case 29870: case 29872: case 29874: /* emissary */
        case 30637: case 30638: case 13190: case 13192: /* Giantsoul amulet, bond */
        case 4700: case 4701: case 4702: /* sapphire lantern */
        case 2376: case 4446: case 24738: /* Skavid map, steel key ring, used strange old lockpick */
        case 31985: case 31986: case 31803: case 31807: case 31805: /* captain's log, spyglass, crowbar, current duck */
        case 31992: case 34024: /* full boat bottle, jeweller's chisel */
            return 1;
        default: return 0;
    }
}

static inline int world_death_pvm_keep(uint16_t obj) { return obj == 25781 || obj == 13116; } /* ash sanctifier, bonecrusher */

/** Rank individual units across inventory then worn slots, ties to the earlier slot. Conditional exemptions
    can still win a ranked slot (Items Kept on Death, Protected Items); retrieval services grant no extras. */
static inline void world_death_kept(const WorldAgent* a, int keep, WorldKeepMode mode,
                                    uint32_t kept_inv[OSRS_INVENTORY_SIZE], uint32_t kept_worn[OSRS_WORN_SLOTS]) {
    memset(kept_inv, 0, sizeof(uint32_t) * OSRS_INVENTORY_SIZE);
    memset(kept_worn, 0, sizeof(uint32_t) * OSRS_WORN_SLOTS);
    for (int k = 0; k < keep; k++) {
        int best = -1;
        uint64_t best_value = 0;
        for (int i = 0; i < OSRS_INVENTORY_SIZE + OSRS_WORN_SLOTS; i++) {
            int inv = i < OSRS_INVENTORY_SIZE;
            uint16_t obj = inv ? a->inv.obj[i] : a->worn.obj[i - OSRS_INVENTORY_SIZE];
            uint32_t have = inv ? a->inv.count[i] : a->worn.count[i - OSRS_INVENTORY_SIZE], taken = inv ? kept_inv[i] : kept_worn[i - OSRS_INVENTORY_SIZE];
            if (obj == OSRS_OBJ_NONE || taken >= have || world_death_destroyed(obj, mode)) continue;
            if (mode != WORLD_KEEP_RETRIEVAL && world_death_always_kept(obj)) continue;
            uint64_t v = world_death_value_vars(obj, inv ? a->inv.vars[i] : a->worn.vars[i - OSRS_INVENTORY_SIZE]);
            if (best < 0 || v > best_value) best = i, best_value = v;
        }
        if (best < 0) break;
        if (best < OSRS_INVENTORY_SIZE) kept_inv[best]++;
        else kept_worn[best - OSRS_INVENTORY_SIZE]++;
    }
    if (mode == WORLD_KEEP_RETRIEVAL) return;
    for (int i = 0; i < OSRS_INVENTORY_SIZE + OSRS_WORN_SLOTS; i++) {
        int inv = i < OSRS_INVENTORY_SIZE;
        uint16_t obj = inv ? a->inv.obj[i] : a->worn.obj[i - OSRS_INVENTORY_SIZE];
        if (obj == OSRS_OBJ_NONE) continue;
        int max_cape = obj == 13280 || obj == 13342 || obj == 20760; /* standard or Ardougne */
        if (!world_death_always_kept(obj) && !(mode == WORLD_KEEP_PVM ? world_death_pvm_keep(obj) : max_cape)) continue;
        if (inv) kept_inv[i] = a->inv.count[i];
        else kept_worn[i - OSRS_INVENTORY_SIZE] = a->worn.count[i - OSRS_INVENTORY_SIZE];
    }
}

/** Items Kept on Death rev 15383328: the 30 seconds end at death, not respawn. Wilderness rev 15387534:
    most damage wins. Keep using the damage ledger so vacating an attacker's slot removes its claim. */
static inline uint32_t world_pvp_killer(const World* w, uint32_t agent) {
    const WorldCombatAgent* c = &w->agents[agent].c;
    if (!w->combat.pvp_damage) return WORLD_NO_AGENT;
    if (c->life == WORLD_LIFE_ALIVE && (!c->last_pvp_hit || w->tick - c->last_pvp_hit > WORLD_PVP_DEATH_TICKS)) return WORLD_NO_AGENT;
    return world_pvp_dmg_best(&w->combat.pvp_damage[agent]);
}

/** One lost item: in the Wilderness supplies are deleted (wiki Grave > Supplies); PvP tradeables go to the killer (private, then
    public); a Revenant Caves PvM death drops tradeables public at once for 60 minutes (wiki Items Kept on Death, PvM death inside
    the Wilderness); everything else to the grave. */
static inline void world_death_lose(World* w, uint32_t agent, WorldGraveLoss* loss, uint16_t obj, uint32_t count, uint8_t inv_slot) {
    uint32_t killer = loss->killer, tile = loss->tile;
    WorldDeathArea area = loss->area;
    if (area != WORLD_DEATH_SAFE && world_death_supply(obj)) return;
    int tradeable = obj == WORLD_OBJ_COINS || obj == 13204u || osrs_obj_has(obj, OSRS_OBJ_TRADEABLE);
    if (killer != WORLD_NO_AGENT) {
        if (tradeable) {
            world_obj_add(w, obj, count, tile, killer, OSRS_WILDY_PVP_LOOT_PRIVATE_TICKS, WORLD_PVP_LOOT_DESPAWN);
            return;
        }
        uint32_t wild_level = osrs_world_area(w->s, osrs_world_tile_x(tile), osrs_world_tile_y(tile), osrs_world_tile_plane(tile)) & OSRS_WORLD_AREA_WILDY_LEVEL;
        if (area == WORLD_DEATH_REV_CAVES || wild_level > OSRS_WILDY_PVP_GRAVE_MAX_LEVEL) {
            uint64_t coins = (uint64_t)osrs_obj_high_alch(osrs_obj_uncert(obj)) * count;
            if (coins > 0) {
                uint32_t drop = coins > UINT32_MAX ? UINT32_MAX : (uint32_t)coins;
                world_obj_add(w, WORLD_OBJ_COINS, drop, tile, killer, OSRS_WILDY_PVP_LOOT_PRIVATE_TICKS, WORLD_PVP_LOOT_DESPAWN);
            }
            return;
        }
    }
    if (area == WORLD_DEATH_REV_CAVES && tradeable) {
        world_obj_add(w, obj, count, tile, agent, 0, WORLD_REV_CAVES_DESPAWN);
        return;
    }
    world_grave_add(w, agent, loss, obj, count, 0, inv_slot);
}

/** Ordinary Wilderness PvM uses normal PvM charge handling (Items Kept on Death rev 15433911, Scenarios).
    PvP and Revenant Caves losses instead split charged gear into its tradeable parts. */
static inline void world_death_lose_vars(World* w, uint32_t agent, WorldGraveLoss* loss, uint16_t obj, uint32_t count, uint32_t vars, uint8_t inv_slot) {
    if (world_death_pvm_keep(obj)) {
        world_grave_add(w, agent, loss, obj, count, vars, inv_slot);
        return;
    }
    if (loss->killer == WORLD_NO_AGENT && loss->area != WORLD_DEATH_REV_CAVES) {
        if (loss->area == WORLD_DEATH_WILDERNESS && world_death_supply(obj)) return;
        world_grave_add(w, agent, loss, obj, count, vars, inv_slot);
        return;
    }
    const WorldChargeObj* c = vars ? world_charge_obj(obj) : NULL;
    if (!c || c->form != WORLD_CHARGE_FORM_CHARGED) {
        world_death_lose(w, agent, loss, obj, count, inv_slot);
        return;
    }
    WorldChargeParts p = world_charge_parts(c, vars);
    for (int k = 0; k < p.n; k++) world_death_lose(w, agent, loss, p.obj[k], p.count[k], 0);
}

/** Wiki Item Retrieval Service: only one service can hold items; another unsafe death destroys them. */
static inline void world_retrieval_clear(World* w, uint32_t agent) {
    if (!w->combat.retrieval) return;
    WorldRetrieval* r = &w->combat.retrieval[agent];
    r->n = 0;
    r->service = WORLD_RETRIEVAL_NONE;
    r->fee = 0;
    r->value = 0;
}

/** One intact entry per lost source slot, not a merged stack. Allocate only on the first storable loss. */
static inline void world_retrieval_add(World* w, uint32_t agent, uint16_t obj, uint32_t count, uint32_t vars) {
    if (!w->combat.retrieval) {
        w->combat.retrieval = (WorldRetrieval*)calloc(w->agent_count, sizeof(WorldRetrieval));
        if (!w->combat.retrieval) world_abort("world retrieval allocation failed");
    }
    WorldRetrieval* r = &w->combat.retrieval[agent];
    int i = r->n++;
    r->obj[i] = obj, r->count[i] = count, r->vars[i] = vars;
}

/** Apply protection once, inventory before worn. A retrieval service replaces all ordinary drops, not destruction. */
static inline int world_death_take_items(World* w, uint32_t agent, WorldGraveLoss* grave) {
    WorldAgent* a = &w->agents[agent];
    WorldKeepMode mode = grave ? world_death_mode(a, grave->killer) : WORLD_KEEP_RETRIEVAL;
    uint32_t kept_inv[OSRS_INVENTORY_SIZE], kept_worn[OSRS_WORN_SLOTS];
    world_death_kept(a, world_death_keep_count(w, agent), mode, kept_inv, kept_worn);
    int changed = 0;
    for (int worn = 0; worn < 2; worn++) {
        uint16_t* obj = worn ? a->worn.obj : a->inv.obj;
        uint32_t* count = worn ? a->worn.count : a->inv.count;
        uint32_t* vars = worn ? a->worn.vars : a->inv.vars;
        const uint32_t* kept = worn ? kept_worn : kept_inv;
        int slots = worn ? OSRS_WORN_SLOTS : OSRS_INVENTORY_SIZE;
        int lost = 0;
        for (int i = 0; i < slots; i++) {
            if (obj[i] == OSRS_OBJ_NONE || count[i] == kept[i]) continue;
            if (!world_death_destroyed(obj[i], mode)) {
                uint32_t n = count[i] - kept[i];
                if (grave) world_death_lose_vars(w, agent, grave, obj[i], n, vars[i], worn ? 0 : (uint8_t)(i + 1));
                else world_retrieval_add(w, agent, obj[i], n, vars[i]);
            }
            count[i] = kept[i];
            if (!kept[i]) obj[i] = OSRS_OBJ_NONE, vars[i] = 0;
            lost = 1;
        }
        if (lost) {
            uint32_t* rev = worn ? &a->worn.rev : &a->inv.rev;
            *rev = osrs_rev_next(*rev);
            changed = 1;
        }
    }
    return changed;
}

static inline void world_retrieval_store(World* w, uint32_t agent, uint8_t service, uint32_t fee) {
    world_retrieval_clear(w, agent);
    world_death_take_items(w, agent, NULL);
    if (!w->combat.retrieval) return;
    WorldRetrieval* r = &w->combat.retrieval[agent];
    if (!r->n) return;
    if (service == WORLD_RETRIEVAL_TOA)
        for (int i = 0; i < r->n && fee < WORLD_GRAVE_FEE_CAP; i++)
            fee = world_grave_fee_add(fee, WORLD_GRAVE_FEE_CAP, r->obj[i], r->count[i], r->vars[i], 0);
    r->service = service;
    r->fee = fee;
    r->value = world_store_value(r->obj, r->count, r->vars, r->n, fee);
}

/** Grave rev 15352580, Resources. Raw unnoted gameval ids from osrs_obj_names_generated.h and the
    Bury (not Scatter) inputs in skill_tables_generated.h; notes are separate stackable ids. */
static inline int world_grave_resource(uint16_t obj) {
    switch (obj) {
        case 567: case 7936: /* unpowered orb, pure essence */
        case 960: case 8778: case 8780: case 8782: case 31432: case 31435: case 31438: /* planks */
        case 436: case 438: case 440: case 442: case SKILL_GOLD_ORE_OBJ: case SKILL_PERFECT_GOLD_ORE_OBJ:
        case 447: case 449: case 451: case 453: case 668: case 2892: case 9076: case 9632: case 13356:
        case 31716: case 31719: case 33777: /* ores and coal */
        case 526: case 528: case 530: case 532: case 534: case 536: case 2859: case 3123: case 3125:
        case 3127: case 3128: case 3130: case 3179: case 3180: case 3181: case 3182: case 3183:
        case 3185: case 3186: case 3187: case 4812: case 4830: case 4832: case 4834: case 6729:
        case 6812: case 10976: case 10977: case 11943: case 22124: case 22780: case 22783: case 22786:
        case 25422: case 28899: case 30973: case 31726: case 31729: /* bones */
            return 1;
        default: return 0;
    }
}

/** Settlement and partial collection must keep both the price and the original position with the item. */
static inline void world_grave_retain(WorldGrave* g, int to, int from) {
    if (to == from) return;
    g->obj[to] = g->obj[from], g->count[to] = g->count[from], g->vars[to] = g->vars[from];
    g->inv_slot[to] = g->inv_slot[from], g->discount_quarter[to] = g->discount_quarter[from];
}

/** Settle the prior contents before adding new losses. Supplies form a private hour-long pile on the old tile. */
static inline void world_grave_settle(World* w, uint32_t agent) {
    if (!w->combat.has_grave) return;
    WorldGrave* g = &w->combat.graves[agent];
    int n = 0;
    for (int i = 0; i < g->n; i++) {
        uint16_t obj = g->obj[i];
        if (world_consumable(obj)) {
            world_obj_add(w, obj, g->count[i], g->tile, agent, WORLD_NONE32, WORLD_GRAVE_SUPPLY_DESPAWN);
            continue;
        }
        if (!osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
            int excess = world_grave_resource(obj);
            if (!excess && n >= WORLD_GRAVE_UNSTACKABLE_KEEP) {
                int seen = 0;
                for (int j = 0; j < n; j++) seen += g->obj[j] == obj;
                excess = seen >= WORLD_GRAVE_UNSTACKABLE_KEEP;
            }
            if (excess) {
                world_office_add(w, agent, obj, g->count[i], g->vars[i]);
                continue;
            }
        }
        world_grave_retain(g, n++, i);
    }
    g->n = (uint16_t)n;
}

/** Bounds of the walkable island and its dungeon from the wiki music areas Background (rev 15341463)
    and Underground (rev 15383234), including the ferry dock and ladder in the Entrana quest scripts. */
static inline int world_grave_on_entrana(uint32_t tile) {
    uint32_t x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile);
    return (x >= 2801 && x < 2879 && y >= 3328 && y < 3394) || (x >= 2816 && x < 2880 && y >= 9728 && y < 9792);
}

/** Random walkable tile of the agent's respawn square (Lumbridge (3221, 3219) or Falador (2970, 3342), r = 3). */
static inline void world_respawn_tile(const World* w, uint32_t agent, uint32_t* x, uint32_t* y) {
    int falador = (int)osrs_quest_var_get(w->agents[agent].quest, OSRS_QUEST_VAR_FALADOR_SPAWN);
    uint32_t rx = falador ? WORLD_RESPAWN_FALADOR_X : WORLD_RESPAWN_X, ry = falador ? WORLD_RESPAWN_FALADOR_Y : WORLD_RESPAWN_Y;
    const uint32_t side = 2 * WORLD_RESPAWN_RADIUS + 1;
    uint32_t start = world_rng_below(world_rng(w->seed, w->tick, agent, WORLD_RNG_RESPAWN), side * side);
    for (uint32_t k = 0; k < side * side; k++) {
        uint32_t c = (start + k) % (side * side);
        *x = rx - WORLD_RESPAWN_RADIUS + c / side, *y = ry - WORLD_RESPAWN_RADIUS + c % side;
        if (!(world_flags(w, *x, *y, 0) & OSRS_WORLD_FLOOR_BLOCKED)) return;
    }
    world_abort("no walkable respawn tile");
}

/** The agent stops being anyone's PvP aggressor and every combat clock of its life is cleared. */
static inline void world_death_clear_combat(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    WorldCombatAgent* c = &a->c;
    int any_pvp = w->combat.pvp_damage != NULL || w->combat.pvp_hits || c->pvp_with != WORLD_NO_AGENT || c->pvp_hitter != WORLD_NO_AGENT ||
                  c->q->attacked_by.n || c->pvp_in_count || c->skull_until;
    if (any_pvp) {
        for (uint32_t k = 0; k < w->agent_count; k++) {
            world_aset_del(&w->agents[k].c.q->attacked_by, agent);
            if (w->combat.pvp_damage) world_pvp_dmg_clear_attacker(&w->combat.pvp_damage[k], agent);
            WorldCombatAgent* o = &w->agents[k].c;
            for (int i = 0; i < o->out_n;)
                if (o->q->out[i].kind == WORLD_HIT_PLAYER && o->q->out[i].target == agent) {
                    o->q->out[i] = o->q->out[--o->out_n];
                    world_hit_max_pop(&w->combat.hit_max_mask[k], i, o->out_n);
                    w->combat.pvp_hits--;
                    c->pvp_in_count--;
                } else {
                    i++;
                }
        }
        if (w->combat.pvp_damage) world_pvp_dmg_clear_victim(&w->combat.pvp_damage[agent]);
    }
    for (int i = 0; i < c->out_n; i++) {
        if (c->q->out[i].kind == WORLD_HIT_PLAYER) {
            w->combat.pvp_hits--;
            w->agents[c->q->out[i].target].c.pvp_in_count--;
        } else if (c->q->out[i].kind == WORLD_HIT_NPC) {
            w->combat.out_npc_hits--;
        }
    }
    c->out_n = c->in_n = 0;
    w->combat.hit_max_mask[agent] = 0;
    c->pvp_in_count = 0;
    c->pvp_from_overflow = 0;
    world_aset_clear(&c->q->pvp_from);
    world_aset_clear(&c->q->attacked_by);
    c->pvn_last = c->pvp_last = c->skull_until = c->last_pvp_hit = c->retal_tick = 0;
    c->pvp_with = WORLD_NO_AGENT;
    c->pvp_hitter = WORLD_NO_AGENT;
    c->aggr_npc = WORLD_NONE32;
    c->protect_item = 0;
    c->q->retribution = 0;
    c->spec_obj = OSRS_OBJ_NONE;
    c->divine_until = 0;
    memset(c->q->divine_until, 0, sizeof(c->q->divine_until));
    memset(c->q->divine_floor, 0, sizeof(c->q->divine_floor));
    memset(c->q->charge_clock, 0, sizeof(c->q->charge_clock));
    memset(c->q->charge_row, 0, sizeof(c->q->charge_row));
    c->q->preserve_ready_tick = 0;
    c->q->rapid_restore_clock = 0;
    c->q->gmaul = osrs_granite_maul_init();
    c->q->gmaul_inited = 1;
    c->q->gmaul_target_kind = 0;
    c->toxin = 0, c->toxin_level = 0, c->q->toxin_tick = c->q->poison_immune_until = c->q->venom_immune_until = 0;
    c->disease_level = 0, c->q->disease_tick = c->q->disease_immune_until = 0;
    c->q->antifire_until = c->q->super_antifire_until = 0;
    c->teleblock_end = c->q->teleblocker = 0;
    a->frozen_until = 0;
    c->q->freezer = 0;
    c->q->freeze_immune_until = 0;
}

/** Death sequence after rsmod PlayerDeath: delay(2), death animation, delay(4), respawn. Whoever was in a PvP exchange
    with the agent gets a fresh PJ timer against everyone and is no longer held to it (wiki PJ timer); a killer held by the agent's Tele
    Block is freed (wiki Tele Block: "Your Tele Block has been removed because you killed"). */
static inline void world_death_begin_from(World* w, uint32_t agent, WorldDeathCause cause) {
    WorldAgent* a = &w->agents[agent];
    /* PvP loot credit can outlive the fight. Classify by the damage that actually took HP to zero. */
    WorldTally* tally = &w->tally[agent];
    switch (cause) {
        case WORLD_DEATH_NPC: tally->deaths_npc++; break;
        case WORLD_DEATH_PVP: tally->deaths_pvp++; break;
        case WORLD_DEATH_PICKPOCKET: tally->deaths_pickpocket++; break;
        case WORLD_DEATH_OTHER: tally->deaths_other++; break;
        default: world_abort("world_death_begin_from: invalid death cause");
    }
    uint32_t killer = world_pvp_killer(w, agent);
    if (killer != WORLD_NO_AGENT) {
        if (w->agents[killer].c.q->teleblocker == 1 + agent) w->agents[killer].c.teleblock_end = 0;
    } else if (w->combat.pvp_damage) {
        world_pvp_dmg_clear_victim(&w->combat.pvp_damage[agent]);
    }
    if (w->combat.pvp_damage || w->combat.pvp_hits || a->c.pvp_with != WORLD_NO_AGENT || a->c.pvp_hitter != WORLD_NO_AGENT) {
        for (uint32_t k = 0; k < w->agent_count; k++) {
            WorldCombatAgent* o = &w->agents[k].c;
            if (k == agent) continue;
            if (o->pvp_hitter == agent) o->pvp_hitter = WORLD_NO_AGENT;
            if (o->pvp_with == agent && o->pvp_last + OSRS_WILDY_PJ_TICKS_PVP > w->tick) o->pvp_last = w->tick, o->pvp_with = WORLD_NO_AGENT;
        }
    }
    a->c.life = WORLD_LIFE_DYING;
    world_agent_hunt_sync(w, agent);
    tally->deaths++;
    /* Sample protection at the lethal hit, not six ticks later. Each w_delay resumes after ticks + 1;
       the skull is cleared on respawn, but must still be active while settling that tick. */
    uint32_t respawn = w->tick + WORLD_DEATH_FALL_DELAY + 1 + WORLD_DEATH_RESPAWN_DELAY + 1;
    if (a->c.skull_until > w->tick && a->c.skull_until <= respawn) a->c.skull_until = respawn + 1;
    a->c.protect_item = (uint8_t)(a->c.prayers >> OSRS_PRAYER_PROTECT_ITEM & 1);
    a->c.q->retribution = (uint8_t)(a->c.prayers >> OSRS_PRAYER_RETRIBUTION & 1);
    a->c.prayers = a->c.prayers_new = a->c.prayers_on = 0;
    a->p.prayer = PRAYER_NONE;
    a->c.in_n = 0;
    w->combat.hit_max_mask[agent] &= 0xFFFFFFFFull;
    a->ix.kind = WORLD_TARGET_NONE;
    a->route_n = a->route_i = 0;
    a->queue_n = 0;
    w_close_modal(w, agent);
    w_delay(w, agent, WORLD_DEATH_FALL_DELAY, WORLD_SCRIPT_DEATH_FALL, &WORLD_NO_TARGET, 0);
}

static inline void world_death_begin(World* w, uint32_t agent) {
    world_death_begin_from(w, agent, WORLD_DEATH_OTHER);
}

static inline void world_death_fall(World* w, uint32_t agent) {
    w_anim(w, agent, OSRS_SEQ_HUMAN_DEATH);
    w_delay(w, agent, WORLD_DEATH_RESPAWN_DELAY, WORLD_SCRIPT_DEATH_RESPAWN, &WORLD_NO_TARGET, 0);
}

/** Item loss, grave, stat and run energy restore (wiki Energy: death restores it fully) and respawn with the anim reset (rsmod
    PlayerDeath: telejump then resetAnim, which ends the held last frame of human_death). Kept: 3 unskulled, 0 skulled, +1 with Protect Item. A PvM death puts the
    rest in the grave (a living grave takes them and refreshes; a Wilderness death moves a grave from outside it). A PvP
    death drops tradeables for the killer. */
static inline int world_cox_on_agent_death(World* w, uint32_t agent);
static inline int world_toa_on_agent_death(World* w, uint32_t agent);
__attribute__((cold, noinline)) static int world_vorkath_on_agent_death(World* w, uint32_t agent, uint32_t* grave_tile);
__attribute__((cold, noinline)) static int world_zulrah_on_agent_death(World* w, uint32_t agent, uint32_t* grave_tile);
__attribute__((cold, noinline)) static int world_slayer_boss_on_agent_death(World* w, uint32_t agent, uint32_t* grave_tile);
static inline int world_gc_grave_discount(const World* w, uint32_t agent);
static inline int world_dt2_grave_discount(const World* w, uint32_t agent);
static inline int world_tzhaar_on_agent_death(World* w, uint32_t agent);
static inline int world_nex_moons_on_agent_death(World* w, uint32_t agent);
static inline int world_tob_on_agent_death(World* w, uint32_t agent);
static inline int world_gc_on_agent_death(World* w, uint32_t agent);
static inline void world_skilling_boss_on_agent_death(World* w, uint32_t agent);
static inline int world_dt2_nm_grave_tile(const World* w, uint32_t agent, uint32_t* grave_tile);
static inline int world_dt2_nm_on_agent_death(World* w, uint32_t agent);
__attribute__((cold, noinline)) static int world_minigames_bis_on_agent_death(World* w, uint32_t agent);
static inline int world_midgame_grave_tile(const World* w, uint32_t agent, uint32_t* grave_tile);
static inline void world_midgame_on_agent_death(World* w, uint32_t agent);
static inline void world_retribution_aoe(World* w, uint32_t agent);

static inline void world_death_respawn(World* w, uint32_t agent) {
    WorldAgent* a = &w->agents[agent];
    /* Upkeep skips dying agents. The six-tick death sequence outlasts every consumable delay. */
    a->p.food_timer = a->p.karambwan_timer = a->p.potion_timer = 0;
    if (__builtin_expect(a->c.q->retribution != 0, 0)) {
        a->c.q->retribution = 0;
        world_retribution_aoe(w, agent);
    }
    if (__builtin_expect(w->cox != NULL, 0) && world_cox_on_agent_death(w, agent)) return;

    if (__builtin_expect(w->toa != NULL, 0) && world_toa_on_agent_death(w, agent)) return;
    if (__builtin_expect(w->tzhaar != NULL, 0) && world_tzhaar_on_agent_death(w, agent)) return;
    if (__builtin_expect(w->tob != NULL, 0) && world_tob_on_agent_death(w, agent)) return;
    WorldGraveLoss loss = {0};
    if (__builtin_expect(w->gauntlet_colo != NULL, 0)) {
        loss.discount = world_gc_grave_discount(w, agent);
        if (world_gc_on_agent_death(w, agent)) return;
    }
    if (__builtin_expect(w->minigames_bis != NULL, 0) && world_minigames_bis_on_agent_death(w, agent)) return;
    world_retrieval_clear(w, agent);
    WorldCombatAgent* c = &a->c;
    loss.tile = osrs_world_pack_tile((uint32_t)a->p.x, (uint32_t)a->p.y, a->plane);
    /* A service owns item loss even if every item was protected. Never settle an older grave a second time. */
    int handled = __builtin_expect(w->nex_moons != NULL, 0) && world_nex_moons_on_agent_death(w, agent);
    if (__builtin_expect(w->skilling_boss != NULL, 0)) world_skilling_boss_on_agent_death(w, agent);
    if (__builtin_expect(w->dt2_nm != NULL, 0)) {
        loss.discount |= world_dt2_grave_discount(w, agent);
        world_dt2_nm_grave_tile(w, agent, &loss.tile);
        handled |= world_dt2_nm_on_agent_death(w, agent);
    }
    if (__builtin_expect(w->midgame_boss != NULL, 0)) {
        world_midgame_grave_tile(w, agent, &loss.tile);
        world_midgame_on_agent_death(w, agent);
    }
    if (__builtin_expect(w->combat.vorkath != NULL, 0)) handled |= world_vorkath_on_agent_death(w, agent, &loss.tile);
    if (__builtin_expect(w->combat.slayer_boss != NULL, 0)) handled |= world_slayer_boss_on_agent_death(w, agent, &loss.tile);
    if (__builtin_expect(w->combat.zulrah != NULL || (a->plane == 0 && a->p.x >= 2256 && a->p.x <= 2283 && a->p.y >= 3061 && a->p.y <= 3088), 0))
        handled |= world_zulrah_on_agent_death(w, agent, &loss.tile);
    if (!handled) {
        int wild = (osrs_world_area(w->s, (uint32_t)a->p.x, (uint32_t)a->p.y, a->plane) & OSRS_WORLD_AREA_WILDERNESS) != 0;
        loss.area = world_in_revenant_caves((uint32_t)a->p.x, (uint32_t)a->p.y) ? WORLD_DEATH_REV_CAVES : wild ? WORLD_DEATH_WILDERNESS : WORLD_DEATH_SAFE;
        loss.killer = world_pvp_killer(w, agent);
        if (loss.killer != WORLD_NO_AGENT) w->tally[loss.killer].pks++;
        WorldQuestDeath extra = {.n = 0};
        const WorldTarget died = {.tile = loss.tile, .handle = loss.killer, .kind = loss.killer != WORLD_NO_AGENT ? WORLD_TARGET_PLAYER : WORLD_TARGET_NONE};
        w->quest_death = &extra;
        world_quest_run(w, agent, osrs_quest_trigger_entry(OSRS_QT_AGENT_DIED, 0, OSRS_QUEST_NONE, 0, OSRS_QUEST_ANY_TILE), &died);
        w->quest_death = NULL;
        world_grave_expire(w, agent);
        WorldGrave* g = &w->combat.graves[agent];
        uint16_t before = g->n;
        world_grave_settle(w, agent);
        int removed = g->n != before;
        if (!g->n) g->discounted_cap = loss.discount;
        int lost = world_death_take_items(w, agent, &loss);
        for (int k = 0; k < extra.n; k++) world_death_lose(w, agent, &loss, extra.obj[k], extra.count[k], 0);
        if (!g->n) {
            g->paid = g->started_tick = g->expire_tick = g->discounted_cap = 0;
        } else if (loss.added || removed) {
            if (!before || world_grave_on_entrana(g->tile) ||
                (loss.area == WORLD_DEATH_WILDERNESS && loss.killer == WORLD_NO_AGENT &&
                 !(osrs_world_area(w->s, osrs_world_tile_x(g->tile), osrs_world_tile_y(g->tile), osrs_world_tile_plane(g->tile)) & OSRS_WORLD_AREA_WILDERNESS)))
                g->tile = loss.tile;
            g->started_tick = w->tick;
            g->expire_tick = w->tick + WORLD_GRAVE_TICKS;
            if (loss.added) g->paid = 0;
            if (loss.chargeable) {
                w->tally[agent].grave_chargeable++;
                if (!loss.discount) g->discounted_cap = 0;
            }
        }
        if (removed || lost || extra.n) world_store_revalue(w, agent);
    }
    for (int s = 0; s < OSRS_SKILL_COUNT; s++) a->p.current[s] = a->p.base[s];
    a->p.run_energy = OSRS_RUN_ENERGY_FULL;
    a->p.special_energy = 100;
    a->p.item_effect_state.special_regen_ticks = 0;
    a->p.prayer_drain_counter = 0;
    a->p.prayer = PRAYER_NONE;
    a->p.offensive_prayer = OFFENSIVE_PRAYER_NONE;
    world_death_clear_combat(w, agent);
    uint32_t x, y;
    world_respawn_tile(w, agent, &x, &y);
    world_agent_place(w, agent, x, y, 0);
    w_anim(w, agent, WORLD_ANIM_RESET);
    c->tol_r1 = c->tol_r2 = osrs_world_pack_tile(x, y, 0);
    c->tol_start = w->tick;
    c->life = WORLD_LIFE_ALIVE;
    world_agent_hunt_sync(w, agent);
    if (loss.added && a->cold->death_intro == WORLD_DEATH_INTRO_PENDING) {
        a->cold->death_intro = WORLD_DEATH_INTRO_TOPICS;
        w_open_modal(w, agent, WORLD_MODAL_OFFICE);
    }
}

#include "world_reclaim.h"

#endif
