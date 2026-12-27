/* Economy content bound into the engine (w->econ is the world's WorldEcon), a starting endowment and a counter-based random
   policy over the bank, shop, GE and trade modals for the econ tests and bench. */
#ifndef OSRS_WORLD_ECON_FIXTURE_H
#define OSRS_WORLD_ECON_FIXTURE_H

#include "ocean/osrs/world/world_econ.h"

static uint16_t world_content_target_script(const World* w, const WorldTarget* t, WorldTrigger trigger) {
    (void)w;
    return world_econ_target_script(t, trigger);
}

static void world_content_script(World* w, uint32_t agent, uint16_t script, const WorldTarget* t, int32_t arg) {
    (void)arg;
    world_econ_script(w->econ, w, agent, script, t);
}

#define EF_LOBSTER 379u
#define EF_IRON_ORE 440u
#define EF_RUNE_SCIMITAR 1333u
#define EF_AIR_RUNE 556u
#define EF_BRONZE_BAR 2349u
#define EF_STEEL_AXE 1353u
#define EF_GE_X 3165u
#define EF_GE_Y 3490u

static const uint16_t EF_GOODS[] = {EF_LOBSTER, EF_IRON_ORE, EF_RUNE_SCIMITAR, EF_AIR_RUNE, EF_BRONZE_BAR, EF_STEEL_AXE};
#define EF_GOOD_COUNT (int)(sizeof(EF_GOODS) / sizeof(EF_GOODS[0]))

/** One shopkeeper binding of the shop named name (aborts if the shop has no trader). */
static const WeBinding* ef_shop_binding(const char* name) {
    for (int i = 0; i < WE_NPC_BINDING_COUNT; i++)
        if (WE_NPC_BINDINGS[i].role == WE_ROLE_SHOP && !strcmp(WS_SHOP_NAMES[WE_NPC_BINDINGS[i].shop], name)) return &WE_NPC_BINDINGS[i];
    world_abort("fixture: shop without a trader");
    return NULL;
}

/** Inventory: cash, a lobster stack as notes, loose lobsters, ore, a scimitar, runes. Bank: cash and goods. */
static void ef_endow(World* w, WorldEcon* e, uint32_t agent, uint64_t seed) {
    OsrsObjInventory* inv = &w->agents[agent].inv;
    uint32_t r = (uint32_t)world_rng(seed, 0, agent, 77);
    osrs_obj_inv_add(inv, WE_OBJ_COINS, 20000 + r % 200000);
    osrs_obj_inv_add(inv, osrs_obj_cert_link(EF_LOBSTER), 50 + r % 300);
    osrs_obj_inv_add(inv, EF_LOBSTER, 3);
    osrs_obj_inv_add(inv, EF_IRON_ORE, 4);
    osrs_obj_inv_add(inv, EF_RUNE_SCIMITAR, 1);
    osrs_obj_inv_add(inv, EF_AIR_RUNE, 500 + r % 5000);
    WorldBank* b = &e->banks[agent];
    wb_put(b, WE_OBJ_COINS, 100000 + r % 1000000);
    wb_put(b, EF_IRON_ORE, 200 + r % 500);
    wb_put(b, EF_BRONZE_BAR, 40);
    wb_put(b, EF_STEEL_AXE, 3);
}

static inline uint32_t ef_draw(const World* w, uint32_t agent, uint32_t purpose, uint32_t bound) {
    return world_rng_below(world_rng(w->seed, w->tick + 1, agent, 1000 + purpose), bound);
}

enum { EF_BANK = 1, EF_GE = 2, EF_TRADE = 4, EF_SHOP = 8 };

/** Opens a modal for an idle agent as its op would, one of kinds: bank, GE, a trade with a random idle partner, the shop. */
static void ef_open(World* w, WorldEcon* e, uint32_t agent, const WeBinding* shop, uint32_t kinds) {
    WorldTarget t = WORLD_NO_TARGET;
    uint32_t pick = ef_draw(w, agent, 0, (uint32_t)__builtin_popcount(kinds)), kind = 0;
    for (uint32_t k = 0; k < 4; k++)
        if (kinds >> k & 1 && pick-- == 0) kind = k;
    switch (kind) {
        case 0: world_econ_script(e, w, agent, WE_SCRIPT_BANK, &t); return;
        case 1: world_econ_script(e, w, agent, WE_SCRIPT_EXCHANGE, &t); return;
        case 2: {
            uint32_t b = ef_draw(w, agent, 1, w->agent_count);
            if (b == agent || w->agents[b].modal != WORLD_MODAL_NONE) return;
            t.kind = WORLD_TARGET_PLAYER, t.handle = b, t.op = WE_PLAYER_TRADE_OP;
            world_econ_script(e, w, agent, WE_SCRIPT_TRADE, &t);
            t.handle = agent;
            world_econ_script(e, w, b, WE_SCRIPT_TRADE, &t);
            return;
        }
        default:
            t.kind = WORLD_TARGET_NPC, t.type = shop->key, t.op = shop->op;
            world_econ_script(e, w, agent, WE_SCRIPT_SHOP, &t);
            return;
    }
}

static uint32_t ef_inv_slot(const World* w, uint32_t agent, uint32_t purpose) {
    const OsrsObjInventory* inv = &w->agents[agent].inv;
    uint32_t s = ef_draw(w, agent, purpose, OSRS_INVENTORY_SIZE);
    for (uint32_t k = 0; k < OSRS_INVENTORY_SIZE; k++)
        if (inv->obj[(s + k) % OSRS_INVENTORY_SIZE] != OSRS_OBJ_NONE) return (s + k) % OSRS_INVENTORY_SIZE;
    return s;
}

/** A random button of the agent's open modal, or a close. */
static void ef_modal_input(const World* w, const WorldEcon* e, uint32_t agent, WorldInput* in) {
    const WorldAgent* a = &w->agents[agent];
    if (ef_draw(w, agent, 2, 24) == 0) {
        in->if_op = WORLD_IF_CLOSE_MODAL;
        return;
    }
    uint32_t amount = ef_draw(w, agent, 3, WE_AMT_COUNT);
    switch (a->modal) {
        case WORLD_MODAL_BANK: {
            const WorldBank* b = &e->banks[agent];
            uint32_t k = ef_draw(w, agent, 4, 9);
            if (k < 3 && b->used) *in = (WorldInput){.modal_op = k == 2 ? WE_BANK_PLACEHOLDER : WE_BANK_WITHDRAW, .modal_slot = (uint16_t)ef_draw(w, agent, 5, b->used), .modal_value = amount};
            else if (k < 6) *in = (WorldInput){.modal_op = WE_BANK_DEPOSIT, .modal_slot = (uint16_t)ef_inv_slot(w, agent, 6), .modal_value = amount};
            else if (k == 6) *in = (WorldInput){.modal_op = WE_BANK_DEPOSIT_INV};
            else if (k == 7) *in = (WorldInput){.modal_op = WE_BANK_NOTE, .modal_value = ef_draw(w, agent, 7, 2)};
            else *in = (WorldInput){.modal_op = WE_BANK_ALWAYS_PLACEHOLDER, .modal_value = ef_draw(w, agent, 7, 2)};
            return;
        }
        case WORLD_MODAL_SHOP:
            *in = (WorldInput){.modal_op = ef_draw(w, agent, 4, 2) ? WE_SHOP_BUY : WE_SHOP_SELL, .modal_value = ef_draw(w, agent, 3, WE_AMT_50 + 1)};
            if (in->modal_op == WE_SHOP_BUY) {
                WsView lines[WE_SHOP_LINES];
                uint32_t n = ws_lines(&e->shops, e->agents[agent].shop, lines, WE_SHOP_LINES);
                if (!n) in->modal_op = WE_OP_NONE;
                else in->modal_slot = lines[ef_draw(w, agent, 5, n)].obj;
            } else in->modal_slot = (uint16_t)ef_inv_slot(w, agent, 6);
            return;
        case WORLD_MODAL_GE: {
            const WeAgent* ea = &e->agents[agent];
            uint32_t k = ef_draw(w, agent, 4, 12);
            uint16_t slot = (uint16_t)ef_draw(w, agent, 5, WM_SLOTS);
            if (ea->setup_slot == WE_NONE8) {
                if (k < 4) *in = (WorldInput){.modal_op = WE_GE_OPEN_BUY, .modal_slot = slot};
                else if (k < 7) *in = (WorldInput){.modal_op = WE_GE_OPEN_SELL, .modal_slot = (uint16_t)ef_inv_slot(w, agent, 6)};
                else if (k < 9) *in = (WorldInput){.modal_op = WE_GE_COLLECT, .modal_slot = slot, .modal_value = ef_draw(w, agent, 7, 3)};
                else if (k < 10) *in = (WorldInput){.modal_op = WE_GE_COLLECT_ALL, .modal_value = ef_draw(w, agent, 7, 3)};
                else *in = (WorldInput){.modal_op = WE_GE_ABORT, .modal_slot = slot};
                if (in->modal_op == WE_GE_OPEN_SELL && w->agents[agent].inv.obj[in->modal_slot] != OSRS_OBJ_NONE &&
                    wm_item_of_obj(w->agents[agent].inv.obj[in->modal_slot]) == WM_NO_ITEM)
                    in->modal_op = WE_GE_BACK;
                return;
            }
            if (ea->setup_obj == OSRS_OBJ_NONE) *in = (WorldInput){.modal_op = WE_GE_SEARCH, .modal_value = EF_GOODS[ef_draw(w, agent, 8, EF_GOOD_COUNT)]};
            else if (!ea->setup_price || k == 0) *in = (WorldInput){.modal_op = WE_GE_PRICE, .modal_value = 50 + ef_draw(w, agent, 8, 200)};
            else if (k < 3) *in = (WorldInput){.modal_op = WE_GE_QTY, .modal_value = 1 + ef_draw(w, agent, 8, 60)};
            else if (k < 6) *in = (WorldInput){.modal_op = WE_GE_PRICE_PCT, .modal_value = (uint32_t)(int32_t)((int)ef_draw(w, agent, 8, 41) - 20)};
            else if (k < 7) *in = (WorldInput){.modal_op = WE_GE_PRICE_GUIDE};
            else if (k < 11) *in = (WorldInput){.modal_op = WE_GE_CONFIRM};
            else *in = (WorldInput){.modal_op = WE_GE_BACK};
            return;
        }
        case WORLD_MODAL_TRADE: {
            const WeAgent* ea = &e->agents[agent];
            if (ea->trade_partner == WORLD_NO_AGENT) return;
            const WtSession* t = &e->trades[agent < ea->trade_partner ? agent : ea->trade_partner];
            int side = agent > ea->trade_partner;
            uint32_t k = ef_draw(w, agent, 4, 10);
            if (k < 4 && t->stage == WT_SCREEN1) {
                uint16_t s = (uint16_t)ef_inv_slot(w, agent, 6);
                uint16_t obj = w->agents[agent].inv.obj[s];
                if (obj != OSRS_OBJ_NONE && osrs_obj_has(obj, OSRS_OBJ_TRADEABLE)) *in = (WorldInput){.modal_op = WE_TRADE_OFFER, .modal_slot = s, .modal_value = amount};
            } else if (k < 6 && t->stage == WT_SCREEN1 && t->n[side]) {
                *in = (WorldInput){.modal_op = WE_TRADE_REMOVE, .modal_slot = (uint16_t)ef_draw(w, agent, 5, t->n[side]), .modal_value = amount};
            } else if (k < 9) {
                *in = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
            } else {
                *in = (WorldInput){.modal_op = WE_TRADE_DECLINE};
            }
            return;
        }
        default: return;
    }
}

/** One tick of the random economy policy for every agent: idle agents open a modal 1 in open_period ticks, open ones press buttons. */
static void ef_policy(World* w, WorldEcon* e, const WeBinding* shop, uint32_t kinds, uint32_t open_period, WorldInput* in) {
    for (uint32_t a = 0; a < w->agent_count; a++) {
        in[a] = (WorldInput){0};
        if (w->agents[a].modal == WORLD_MODAL_NONE) {
            if (ef_draw(w, a, 9, open_period) == 0) ef_open(w, e, a, shop, kinds);
            continue;
        }
        ef_modal_input(w, e, a, &in[a]);
    }
}

/** Places agents on free walkable tiles nearest (cx, cy) on plane 0. */
static void ef_place_at(World* w, uint32_t first, uint32_t n, uint32_t cx, uint32_t cy) {
    uint32_t placed = 0;
    for (int r = 0; r < 12 && placed < n; r++)
        for (int dx = -r; dx <= r && placed < n; dx++)
            for (int dy = -r; dy <= r && placed < n; dy++) {
                if ((dx > -r && dx < r) && (dy > -r && dy < r)) continue;
                uint32_t x = cx + (uint32_t)dx, y = cy + (uint32_t)dy;
                if (!world_step_mask(w, x, y, 0) || (world_flags(w, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED) || world_occupied(w, x, y, 0)) continue;
                world_agent_place(w, first + placed++, x, y, 0);
            }
    if (placed < n) world_abort("fixture: no room to place agents");
}

static void ef_place(World* w, uint32_t first, uint32_t n) { ef_place_at(w, first, n, EF_GE_X, EF_GE_Y); }

#endif
