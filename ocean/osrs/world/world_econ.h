#ifndef OSRS_WORLD_ECON_H
#define OSRS_WORLD_ECON_H

#include "ocean/osrs/world/world_bank.h"
#include "ocean/osrs/world/world_engine.h"
#include "ocean/osrs/world/world_shop.h"
#include "ocean/osrs/world/world_trade.h"

enum {
    WE_SCRIPT_FIRST = 0x400,
    WE_SCRIPT_BANK = WE_SCRIPT_FIRST,
    WE_SCRIPT_COLLECT,
    WE_SCRIPT_EXCHANGE,
    WE_SCRIPT_SHOP,
    WE_SCRIPT_DEATH_OFFICE,
    WE_SCRIPT_TRADE,
    WE_SCRIPT_MODAL,
    WE_SCRIPT_TRADE_CLOSE,
    WE_SCRIPT_END,
};

/** Economy modal buttons (WorldInput.modal_op, a WORLD_TARGET_IF). modal_slot and modal_value per op:
    BANK_WITHDRAW: bank slot, WeAmount. BANK_PLACEHOLDER: bank slot, entire stack. BANK_DEPOSIT: inventory slot, WeAmount. BANK_NOTE /
    BANK_ALWAYS_PLACEHOLDER: value 0 or 1. BANK_TAB: value tab (0 main, 1..9). SHOP_BUY: observed obj id (not line index),
    WeAmount up to WE_AMT_50. SHOP_SELL: inventory slot, WeAmount up to WE_AMT_50. GE_OPEN_BUY / GE_ABORT: GE slot.
    GE_SEARCH: value obj. GE_OPEN_SELL: inventory slot. GE_QTY / GE_QTY_ADD / GE_PRICE: value. GE_PRICE_PCT: value as
    int32 percent. GE_COLLECT: GE slot, WeCollect. GE_COLLECT_ALL: WeCollect. TRADE_OFFER: inventory slot, WeAmount.
    TRADE_REMOVE: offer index, WeAmount. OFFICE_TAKE: absolute Office slot. OFFICE_OFFER: inventory slot, one unit.
    OFFICE_INTRO: slot 0..2 acknowledges fee, duration or item protection; 3 leaves. */
typedef enum {
    WE_OP_NONE = 0,
    WE_BANK_WITHDRAW,
    WE_BANK_PLACEHOLDER,
    WE_BANK_DEPOSIT,
    WE_BANK_DEPOSIT_INV,
    WE_BANK_DEPOSIT_WORN,
    WE_BANK_NOTE,
    WE_BANK_ALWAYS_PLACEHOLDER,
    WE_BANK_TAB,
    WE_SHOP_BUY,
    WE_SHOP_SELL,
    WE_GE_OPEN_BUY,
    WE_GE_SEARCH,
    WE_GE_OPEN_SELL,
    WE_GE_QTY,
    WE_GE_QTY_ADD,
    WE_GE_PRICE,
    WE_GE_PRICE_PCT,
    WE_GE_PRICE_GUIDE,
    WE_GE_CONFIRM,
    WE_GE_BACK,
    WE_GE_ABORT,
    WE_GE_COLLECT,
    WE_GE_COLLECT_ALL,
    WE_TRADE_OFFER,
    WE_TRADE_REMOVE,
    WE_TRADE_ACCEPT,
    WE_TRADE_DECLINE,
    WE_OFFICE_ALL,
    WE_OFFICE_TRANSFER,
    WE_OFFICE_TAKE,
    WE_OFFICE_OFFER,
    WE_OFFICE_INTRO,
    WE_OP_COUNT,
} WeOp;

/** One modal button press: WeOp, WorldInput.modal_slot, WorldInput.modal_value. */
typedef struct {
    uint8_t op;
    uint16_t slot;
    uint32_t value;
} WeButton;

/** Discrete quantity head: fixed amounts, then All and All-but-one of what the source holds. */
typedef enum {
    WE_AMT_1,
    WE_AMT_5,
    WE_AMT_10,
    WE_AMT_50,
    WE_AMT_100,
    WE_AMT_1K,
    WE_AMT_10K,
    WE_AMT_100K,
    WE_AMT_1M,
    WE_AMT_ALL,
    WE_AMT_ALL_BUT_ONE,
    WE_AMT_COUNT,
} WeAmount;

static const uint32_t WE_AMOUNT_UNITS[WE_AMT_ALL] = {1, 5, 10, 50, 100, 1000, 10000, 100000, 1000000};

typedef enum { WE_COLLECT_ITEMS, WE_COLLECT_NOTES, WE_COLLECT_BANK } WeCollect;
typedef enum { WE_GE_VIEW_OFFERS, WE_GE_VIEW_COLLECT } WeGeView;

typedef enum {
    WE_MSG_NONE,
    WE_MSG_BANK_FULL,
    WE_MSG_STACK_FULL,
    WE_MSG_NO_BANK,
    WE_MSG_INV_FULL,
    WE_MSG_NOT_NOTEABLE,
    WE_MSG_NO_COINS,
    WE_MSG_SHOP_REFUSES,
    WE_MSG_SHOP_EMPTY,
    WE_MSG_BUSY,
    WE_MSG_TRADE_SENT,
    WE_MSG_TRADE_NO_SPACE,
    WE_MSG_UNTRADEABLE,
    WE_MSG_GE_LIMIT,
    WE_MSG_GE_NO_SLOT,
} WeMessage;

#define WE_NONE8 0xFFu

/** One agent's economy state. trade_requests: bit b set when agent b asked this agent to trade. setup_*: the GE offer being
    set up (setup_slot WE_NONE8 when none). message: this tick's economy chat message. */
typedef struct {
    WorldAgentSet trade_requests;
    uint32_t setup_qty;
    uint32_t setup_price;
    uint32_t trade_partner;
    uint16_t shop;
    uint16_t setup_obj;
    uint8_t ge_view;
    uint8_t setup_slot;
    uint8_t setup_side;
    uint8_t message;
} WeAgent;

/** The held container revisions as last valued, so an unchanged inventory and worn set reuse their value. */
typedef struct {
    uint32_t inv_rev, worn_rev;
    uint64_t value;
} WeHeldValue;

/** Sparse, per-life moving-average cost by unnoted object. Only paid units still held have an entry. */
typedef struct {
    WmBasis paid;
    uint16_t obj;
} WePosition;

typedef struct {
    WePosition* rows;
    uint32_t n, cap;
    uint32_t inv_rev, worn_rev, bank_rev;
    uint16_t grave_n;
    uint8_t retrieval_n;
} WeBook;

/** Per-world economy: the world's GE side of the buffer market, shop stock, banks, trade sessions (at the lower agent index). */
typedef struct WorldEcon {
    WmWorld ge;
    WsWorld shops;
    WorldMarket* market;
    WorldBank* banks;
    WtSession* trades;
    WeHeldValue* held;
    WeBook* books;
    const World* world;
    uint8_t* ge_mask;
    WeAgent* agents;
    uint32_t agent_count;
    WorldAgentSet shop_open;
} WorldEcon;

/** Once per process: the generated bindings were built against this world.bin. */
static inline void world_econ_check_static(const OsrsWorldStatic* s) {
    osrs_world_require_hash(s, WE_WORLD_CONTENT_HASH, "world_econ_generated.h");
}

static inline void world_econ_agent_init(WorldEcon* e, uint32_t agent) {
    e->agents[agent] = (WeAgent){.trade_partner = WORLD_NO_AGENT, .shop = WS_NIL, .setup_obj = OSRS_OBJ_NONE, .setup_slot = WE_NONE8};
    e->ge_mask[agent] = 0;
    WorldBank* b = &e->banks[agent];
    if (b->used || b->value || b->coins_count || b->plat_count || b->view_tab || b->withdraw_note || b->always_placeholder) wb_clear(b);
    e->held[agent] = (WeHeldValue){0, 0, 0};
    e->books[agent].n = 0;
}

/** An eval reset replaces the world, including its banks and life tallies, but reuses the economy. */
static inline void world_econ_bind(WorldEcon* e, const World* w) {
    e->world = w;
    e->banks = w->banks;
}

static inline void world_econ_init(WorldEcon* e, const World* w, WorldMarket* m, uint32_t world_index, uint16_t shop_cap) {
    if (w->agent_count > WORLD_MEGA_MAX_AGENTS) world_abort("world_econ_init: agent_count exceeds WORLD_MEGA_MAX_AGENTS");
    if (m->agents < w->agent_count) world_abort("world has more agents than its market stride");
    memset(e, 0, sizeof(*e));
    e->market = m;
    world_econ_bind(e, w);
    e->agent_count = w->agent_count;
    wm_world_init(&e->ge, m, world_index);
    ws_world_init(&e->shops, shop_cap);
    uint32_t an = w->agent_count ? w->agent_count : 1;
    e->trades = (WtSession*)calloc(an, sizeof(WtSession));
    e->held = (WeHeldValue*)calloc(an, sizeof(WeHeldValue));
    e->books = (WeBook*)calloc(an, sizeof(WeBook));
    e->ge_mask = (uint8_t*)calloc(an, sizeof(uint8_t));
    e->agents = (WeAgent*)calloc(an, sizeof(WeAgent));
    if (!e->trades || !e->held || !e->books || !e->ge_mask || !e->agents) world_abort("econ allocation failed");
    for (uint32_t a = 0; a < w->agent_count; a++) world_econ_agent_init(e, a);
}

/** Eval restart: every agent's economy state and bank empty, shop stock and this world's GE side back to their start. */
static inline void world_econ_reset(WorldEcon* e) {
    wm_world_reset(&e->ge);
    ws_world_reset(&e->shops);
    memset(&e->shop_open, 0, sizeof(e->shop_open));
    memset(e->trades, 0, sizeof(WtSession) * e->agent_count);
    for (uint32_t a = 0; a < e->agent_count; a++) world_econ_agent_init(e, a);
}

static inline void world_econ_free(WorldEcon* e) {
    wm_world_free(&e->ge);
    ws_world_free(&e->shops);
    free(e->trades);
    free(e->held);
    for (uint32_t a = 0; a < e->agent_count; a++) free(e->books[a].rows);
    free(e->books);
    free(e->ge_mask);
    free(e->agents);
}

/* ---- content hooks ---- */

static inline int world_econ_owns(uint16_t script) {
    return (script >= WE_SCRIPT_FIRST && script < WE_SCRIPT_END) || script == WORLD_SCRIPT_BANK_ALL ||
           script == WORLD_SCRIPT_OPEN_SHOP || script == WORLD_SCRIPT_OPEN_BANK || script == WORLD_SCRIPT_OPEN_COLLECT;
}

static inline const WeBinding* we_binding(const WeBinding* rows, int n, uint32_t key, uint8_t op) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (rows[mid].key < key || (rows[mid].key == key && rows[mid].op < op)) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && rows[lo].key == key && rows[lo].op == op ? &rows[lo] : NULL;
}

static inline const WeBinding* we_target_binding(const WorldTarget* t) {
    if (t->kind == WORLD_TARGET_LOC) return we_binding(WE_LOC_BINDINGS, WE_LOC_BINDING_COUNT, t->type, t->op);
    if (t->kind == WORLD_TARGET_NPC) return we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, t->type, t->op);
    return NULL;
}

/** Script of a bank, collection box, GE clerk, shopkeeper, Death's Domain entrance or Trade with op, WORLD_SCRIPT_NONE otherwise. An npc binding with an ap range
    serves across its counter: an ap script too (LostCity banker.rs2 [apnpc3,_bank_teller], OpenRune CounterNpcs.kt onApNpc3). */
static inline uint16_t world_econ_target_script(const WorldTarget* t, WorldTrigger trigger) {
    if (t->kind == WORLD_TARGET_IF)
        return t->type == WORLD_MODAL_BANK || t->type == WORLD_MODAL_SHOP || t->type == WORLD_MODAL_GE ||
                       t->type == WORLD_MODAL_TRADE || t->type == WORLD_MODAL_OFFICE ? WE_SCRIPT_MODAL : WORLD_SCRIPT_NONE;
    if (t->kind == WORLD_TARGET_PLAYER) return trigger == WORLD_TRIGGER_OP && t->op == WE_PLAYER_TRADE_OP ? WE_SCRIPT_TRADE : WORLD_SCRIPT_NONE;
    const WeBinding* b = we_target_binding(t);
    if (!b || (trigger == WORLD_TRIGGER_AP && !b->ap_range)) return WORLD_SCRIPT_NONE;
    return (uint16_t)(WE_SCRIPT_FIRST + b->role - WE_ROLE_BANK);
}

static inline int we_server_far(World* w, uint32_t agent, const WorldTarget* t) {
    return t->kind == WORLD_TARGET_NPC && w_ap_far(w, agent, t, we_target_binding(t)->ap_range);
}

static inline int we_side(uint32_t agent, uint32_t partner) { return agent > partner; }
static inline WtSession* we_session(WorldEcon* e, uint32_t agent) {
    uint32_t p = e->agents[agent].trade_partner;
    return &e->trades[agent < p ? agent : p];
}

static inline void we_trade_open(WorldEcon* e, World* w, uint32_t a, uint32_t b) {
    world_set_del(&e->agents[a].trade_requests, b);
    world_set_del(&e->agents[b].trade_requests, a);
    e->agents[a].trade_partner = b;
    e->agents[b].trade_partner = a;
    wt_open(we_session(e, a));
    w_open_modal(w, a, WORLD_MODAL_TRADE);
    w_open_modal(w, b, WORLD_MODAL_TRADE);
    w_on_close(w, a, WE_SCRIPT_TRADE_CLOSE);
    w_on_close(w, b, WE_SCRIPT_TRADE_CLOSE);
}

static inline void we_trade_end(WorldEcon* e, World* w, uint32_t agent, int complete);

static inline int we_trade_available(const WorldEcon* e, const World* w, uint32_t b) {
    const WorldAgent* pb = &w->agents[b];
    return pb->modal == WORLD_MODAL_NONE && pb->delay_state != WORLD_DELAY_ACTIVE && pb->c.life == WORLD_LIFE_ALIVE &&
           e->agents[b].trade_partner == WORLD_NO_AGENT;
}

/** Alter TradingPlugin.kt "Trade with": a busy partner refuses, a partner who asked first opens the trade, otherwise a request. */
static inline void we_trade_with(WorldEcon* e, World* w, uint32_t a, uint32_t b) {
    if (!we_trade_available(e, w, b) || world_set_has(&e->agents[b].trade_requests, a)) {
        e->agents[a].message = WE_MSG_BUSY;
        return;
    }
    if (world_set_has(&e->agents[a].trade_requests, b)) {
        we_trade_open(e, w, a, b);
        return;
    }
    world_set_add(&e->agents[b].trade_requests, a);
    e->agents[a].message = WE_MSG_TRADE_SENT;
}

static inline void world_econ_modal(WorldEcon* e, World* w, uint32_t agent, const WeButton* in);

/** Commit a preflighted debit. A short removal would credit the counterparty for units never paid. */
static inline void we_inv_debit(OsrsObjInventory* inv, uint16_t obj, uint32_t count) {
    if (osrs_obj_inv_del(inv, obj, count) != count) world_abort("economy: short inventory debit");
}

static inline void world_econ_script(WorldEcon* e, World* w, uint32_t agent, uint16_t script, const WorldTarget* t) {
    if (script == WE_SCRIPT_MODAL) {
        const WeButton b = {t->op, (uint16_t)t->handle, t->tile};
        world_econ_modal(e, w, agent, &b);
        return;
    }
    if (script == WE_SCRIPT_TRADE_CLOSE) {
        we_trade_end(e, w, agent, 0);
        return;
    }
    if (script == WORLD_SCRIPT_BANK_ALL) {
        uint32_t inv_rev = w->agents[agent].inv.rev, worn_rev = w->agents[agent].worn.rev;
        wb_deposit_inventory(&e->banks[agent], &w->agents[agent].inv);
        wb_deposit_worn(&e->banks[agent], &w->agents[agent].worn);
        if (w->agents[agent].inv.rev != inv_rev || w->agents[agent].worn.rev != worn_rev) w->tally[agent].bank_moves++;
        world_spec_bar_check(&w->agents[agent]);
        return;
    }
    WeAgent* ea = &e->agents[agent];
    if (script == WORLD_SCRIPT_OPEN_BANK) {
        w_open_modal(w, agent, WORLD_MODAL_BANK);
        return;
    }
    if (script == WORLD_SCRIPT_OPEN_COLLECT) {
        ea->ge_view = WE_GE_VIEW_COLLECT;
        ea->setup_slot = WE_NONE8;
        w_open_modal(w, agent, WORLD_MODAL_GE);
        return;
    }
    if (script == WORLD_SCRIPT_OPEN_SHOP && !we_target_binding(t)) world_abort("openshop on an npc op with no shop binding");
    if (script == WORLD_SCRIPT_OPEN_SHOP) script = WE_SCRIPT_SHOP;
    if (script != WE_SCRIPT_TRADE && we_server_far(w, agent, t)) return;
    if (t->kind == WORLD_TARGET_NPC && t->type == 8133 && (script == WE_SCRIPT_BANK || script == WE_SCRIPT_COLLECT)) {
        if (w_inv_count(w, agent, WE_OBJ_COINS) < 100) {
            ea->message = WE_MSG_NO_COINS;
            return;
        }
        we_inv_debit(&w->agents[agent].inv, WE_OBJ_COINS, 100);
    }
    switch (script) {
        case WE_SCRIPT_BANK: w_open_modal(w, agent, WORLD_MODAL_BANK); return;
        case WE_SCRIPT_COLLECT:
        case WE_SCRIPT_EXCHANGE:
            ea->ge_view = script == WE_SCRIPT_COLLECT ? WE_GE_VIEW_COLLECT : WE_GE_VIEW_OFFERS;
            ea->setup_slot = WE_NONE8;
            w_open_modal(w, agent, WORLD_MODAL_GE);
            return;
        case WE_SCRIPT_SHOP:
            ea->shop = we_target_binding(t)->shop;
            w_open_modal(w, agent, WORLD_MODAL_SHOP);
            world_set_add(&e->shop_open, agent);
            return;
        case WE_SCRIPT_DEATH_OFFICE: w_open_modal(w, agent, WORLD_MODAL_OFFICE); return;
        case WE_SCRIPT_TRADE: we_trade_with(e, w, agent, t->handle); return;
        default: world_abort("world_econ_script: not an economy script");
    }
}

/* ---- coins ---- */

static inline uint32_t we_amount(uint32_t value, uint32_t held) {
    if (value >= WE_AMT_COUNT) world_abort("we_amount: not a WeAmount");
    if (value == WE_AMT_ALL) return held;
    if (value == WE_AMT_ALL_BUT_ONE) return held ? held - 1 : 0;
    return WE_AMOUNT_UNITS[value] < held ? WE_AMOUNT_UNITS[value] : held;
}

static inline uint64_t we_inv_cash(const OsrsObjInventory* inv) {
    return osrs_obj_inv_count(inv, WE_OBJ_COINS) + (uint64_t)WE_PLATINUM_COINS * osrs_obj_inv_count(inv, WE_OBJ_PLATINUM);
}

static inline uint64_t we_bank_cash(const WorldBank* b) {
    return (uint64_t)b->coins_count + (uint64_t)WE_PLATINUM_COINS * b->plat_count;
}

/** Splits coins into (coins, platinum) to land on a coin stack of held: all coins while the stack stays under the cap, else
    whole thousands as platinum tokens (wiki Update:GE Improvements: Beyond Max Cash). Returns 0 when the coin part overflows. */
static inline int we_cash_split(uint64_t coins, uint32_t held, uint32_t* as_coins, uint32_t* as_platinum) {
    if (coins + held <= OSRS_OBJ_STACK_LIMIT) {
        *as_coins = (uint32_t)coins, *as_platinum = 0;
        return 1;
    }
    *as_platinum = (uint32_t)(coins / WE_PLATINUM_COINS);
    *as_coins = (uint32_t)(coins % WE_PLATINUM_COINS);
    return (uint64_t)*as_coins + held <= OSRS_OBJ_STACK_LIMIT && coins / WE_PLATINUM_COINS <= OSRS_OBJ_STACK_LIMIT;
}

/** Stage both denominations together. Only commit the result if both fit. */
static inline int we_inv_cash_room(const OsrsObjInventory* inv, uint64_t coins, OsrsObjInventory* paid) {
    uint32_t c, p;
    if (!we_cash_split(coins, osrs_obj_inv_count(inv, WE_OBJ_COINS), &c, &p)) return 0;
    *paid = *inv;
    return (!c || osrs_obj_inv_add(paid, WE_OBJ_COINS, c)) && (!p || osrs_obj_inv_add(paid, WE_OBJ_PLATINUM, p));
}

static inline int we_inv_add_cash(OsrsObjInventory* inv, uint64_t coins) {
    if (!coins) return 1;
    OsrsObjInventory paid;
    if (!we_inv_cash_room(inv, coins, &paid)) return 0;
    *inv = paid;
    return 1;
}

/** Check both stacks together: two new denominations require two free slots. */
static inline int we_bank_cash_room(const WorldBank* b, uint64_t coins, uint32_t* c, uint32_t* p) {
    if (!we_cash_split(coins, b->coins_count, c, p)) return 0;
    if (*c && *p && b->used + 2 - (wb_find(b, WE_OBJ_COINS) >= 0) - (wb_find(b, WE_OBJ_PLATINUM) >= 0) > WB_CAPACITY) return 0;
    return (!*c || wb_can_deposit(b, WE_OBJ_COINS, *c) == WB_OK) && (!*p || wb_can_deposit(b, WE_OBJ_PLATINUM, *p) == WB_OK);
}

/** Banks cash as coins and platinum, all or nothing. */
static inline int we_bank_add_cash(WorldBank* b, uint64_t coins) {
    if (!coins) return 1;
    uint32_t c, p;
    if (!we_bank_cash_room(b, coins, &c, &p)) return 0;
    if ((c && wb_put(b, WE_OBJ_COINS, c) != WB_OK) || (p && wb_put(b, WE_OBJ_PLATINUM, p) != WB_OK))
        world_abort("GE: bank rejected preflighted cash");
    return 1;
}

typedef struct {
    uint32_t coins, tokens, change;
} WeTender;

static inline uint64_t we_tender(WeTender* t, uint64_t amount, uint32_t coins, uint32_t tokens) {
    t->coins = amount < coins ? (uint32_t)amount : coins;
    amount -= t->coins;
    uint64_t needed = (amount + WE_PLATINUM_COINS - 1) / WE_PLATINUM_COINS;
    t->tokens = needed < tokens ? (uint32_t)needed : tokens;
    uint64_t paid = (uint64_t)t->tokens * WE_PLATINUM_COINS;
    t->change = paid > amount ? (uint32_t)(paid - amount) : 0;
    return amount > paid ? amount - paid : 0;
}

/** Plan the escrow for both the mask and the click. Inventory first, then bank (wiki Changes 14 Jun 2023).
    Token change returns to its source, or to the bank if the inventory has no room. */
static inline WeMessage we_payment(const OsrsObjInventory* inv, const WorldBank* b, uint64_t amount, WeTender* held, WeTender* bank) {
    uint32_t tokens = osrs_obj_inv_count(inv, WE_OBJ_PLATINUM);
    amount = we_tender(held, amount, osrs_obj_inv_count(inv, WE_OBJ_COINS), tokens);
    if (we_tender(bank, amount, b->coins_count, b->plat_count)) return WE_MSG_NO_COINS;
    if (held->change && !held->coins && held->tokens < tokens && !osrs_obj_inv_free_slots(inv)) {
        uint32_t c, p;
        if (!we_bank_cash_room(b, held->change, &c, &p)) return WE_MSG_INV_FULL;
        bank->change = held->change;
        held->change = 0;
    } else if (bank->change && !bank->coins && b->used == WB_CAPACITY && wb_find(b, WE_OBJ_COINS) < 0) {
        if (bank->tokens < b->plat_count || (b->always_placeholder && osrs_obj_placeholder_link(WE_OBJ_PLATINUM) != OSRS_OBJ_NONE))
            return WE_MSG_BANK_FULL;
    }
    return WE_MSG_NONE;
}

static inline void we_pay(OsrsObjInventory* inv, WorldBank* b, WeTender held, WeTender bank) {
    if (held.coins) we_inv_debit(inv, WE_OBJ_COINS, held.coins);
    if (held.tokens) we_inv_debit(inv, WE_OBJ_PLATINUM, held.tokens);
    if (bank.coins) wb_take(b, wb_find(b, WE_OBJ_COINS), bank.coins, b->always_placeholder);
    if (bank.tokens) wb_take(b, wb_find(b, WE_OBJ_PLATINUM), bank.tokens, b->always_placeholder);
    if (!we_inv_add_cash(inv, held.change) || !we_bank_add_cash(b, bank.change)) world_abort("GE: no room for preflighted change");
}

/* ---- bank modal ---- */

static inline uint8_t we_bank_message(WbResult r) {
    switch (r) {
        case WB_BANK_FULL: return WE_MSG_BANK_FULL;
        case WB_STACK_FULL: return WE_MSG_STACK_FULL;
        case WB_NO_BANK: return WE_MSG_NO_BANK;
        case WB_INV_FULL: return WE_MSG_INV_FULL;
        case WB_NOT_NOTEABLE: return WE_MSG_NOT_NOTEABLE;
        default: return WE_MSG_NONE;
    }
}

static inline void we_bank_op(WorldEcon* e, World* w, uint32_t agent, const WeButton* in) {
    WorldBank* b = &e->banks[agent];
    WorldAgent* a = &w->agents[agent];
    uint32_t inv_rev = a->inv.rev, worn_rev = a->worn.rev;
    WbResult r = WB_OK;
    switch (in->op) {
        case WE_BANK_WITHDRAW:
        case WE_BANK_PLACEHOLDER: {
            if (in->slot >= b->used) world_abort("bank withdraw: slot past the used slots");
            int ph = in->op == WE_BANK_PLACEHOLDER;
            uint32_t n = ph ? b->count[in->slot] : we_amount(in->value, b->count[in->slot]);
            r = wb_withdraw(b, &a->inv, in->slot, n, b->withdraw_note, ph);
            break;
        }
        case WE_BANK_DEPOSIT: {
            if (in->slot >= OSRS_INVENTORY_SIZE) world_abort("bank deposit: not an inventory slot");
            uint16_t obj = a->inv.obj[in->slot];
            if (obj == OSRS_OBJ_NONE) return;
            r = wb_deposit(b, &a->inv, in->slot, we_amount(in->value, we_bank_deposit_count(&a->inv, in->slot)));
            break;
        }
        case WE_BANK_DEPOSIT_INV: r = wb_deposit_inventory(b, &a->inv); break;
        case WE_BANK_DEPOSIT_WORN:
            r = wb_deposit_worn(b, &a->worn);
            world_spec_bar_check(a);
            break;
        case WE_BANK_NOTE: b->withdraw_note = (uint8_t)(in->value & 1); return;
        case WE_BANK_ALWAYS_PLACEHOLDER: b->always_placeholder = (uint8_t)(in->value & 1); return;
        case WE_BANK_TAB:
            if (in->value >= WB_TABS || (in->value > 1 && !b->tab_size[in->value - 2])) world_abort("bank tab: no such tab");
            b->view_tab = (uint8_t)in->value;
            return;
        default: return;
    }
    w->tally[agent].bank_moves += a->inv.rev != inv_rev || a->worn.rev != worn_rev;
    e->agents[agent].message = we_bank_message(r);
}

/* ---- matched trading profit ---- */

/** Split at the average unit price. Leave fractional GP in the remainder so the final sale accounts for every coin. */
static inline uint64_t we_share(uint64_t coins, uint64_t units, uint64_t part) {
    return part == units ? coins : (uint64_t)((unsigned __int128)coins * part / units);
}

static inline WmBasis we_split(WmBasis* paid, uint64_t units) {
    uint64_t n = units < paid->units ? units : paid->units;
    WmBasis out = {n, we_share(paid->cost, paid->units, n)};
    paid->units -= n;
    paid->cost -= out.cost;
    return out;
}

static inline void we_book_add(WeBook* book, uint16_t obj, WmBasis paid) {
    for (uint32_t i = 0; i < book->n; i++) {
        WePosition* p = &book->rows[i];
        if (p->obj != obj) continue;
        p->paid.units += paid.units;
        p->paid.cost += paid.cost;
        return;
    }
    if (book->n == book->cap) {
        uint32_t cap = book->cap ? book->cap * 2 : 4;
        WePosition* rows = (WePosition*)realloc(book->rows, cap * sizeof(*rows));
        if (!rows) world_abort("economy cost basis allocation failed");
        book->rows = rows;
        book->cap = cap;
    }
    book->rows[book->n++] = (WePosition){paid, obj};
}

static inline WmBasis we_book_take(WeBook* book, uint16_t obj, uint64_t units) {
    for (uint32_t i = 0; i < book->n; i++) {
        WePosition* p = &book->rows[i];
        if (p->obj != obj) continue;
        WmBasis out = we_split(&p->paid, units);
        if (!p->paid.units) *p = book->rows[--book->n];
        return out;
    }
    return (WmBasis){0, 0};
}

static inline void we_realize(WorldTally* y, WmBasis paid, uint64_t units, uint64_t net) {
    if (paid.units) y->realized_profit += (int64_t)we_share(net, units, paid.units) - (int64_t)paid.cost;
}

/** Consumption, transformations and drops remove basis without realizing a sale. GE escrow has its own basis;
    a direct trade temporarily holds its owner's inventory until the swap or decline. */
static inline void we_book_reconcile(WorldEcon* e, uint32_t agent) {
    WeBook* book = &e->books[agent];
    if (!book->n || e->agents[agent].trade_partner != WORLD_NO_AGENT) return;
    const WorldAgent* a = &e->world->agents[agent];
    const WorldBank* bank = &e->banks[agent];
    /* Expiry into a full Office and a second unsafe death can destroy stored items without changing held containers. */
    const WorldGrave* g = &e->world->combat.graves[agent];
    const WorldRetrieval* r = e->world->combat.retrieval ? &e->world->combat.retrieval[agent] : NULL;
    uint8_t retrieval_n = r ? r->n : 0;
    if (book->inv_rev == a->inv.rev && book->worn_rev == a->worn.rev && book->bank_rev == bank->rev &&
        book->grave_n == g->n && book->retrieval_n == retrieval_n) return;
    book->inv_rev = a->inv.rev;
    book->worn_rev = a->worn.rev;
    book->bank_rev = bank->rev;
    book->grave_n = g->n;
    book->retrieval_n = retrieval_n;
    const WorldOffice* o = &e->world->combat.offices[agent];
    for (uint32_t i = book->n; i-- > 0;) {
        WePosition* p = &book->rows[i];
        uint16_t obj = p->obj, note = osrs_obj_cert_link(obj);
        uint64_t held = osrs_obj_inv_count(&a->inv, obj);
        if (note != OSRS_OBJ_NONE) held += osrs_obj_inv_count(&a->inv, note);
        if (held >= p->paid.units) continue;
        held += wb_count(bank, obj);
        for (int j = 0; j < OSRS_WORN_SLOTS; j++) if (a->worn.obj[j] == obj) held += a->worn.count[j];
        for (int j = 0; j < g->n; j++) if (g->obj[j] == obj || (note != OSRS_OBJ_NONE && g->obj[j] == note)) held += g->count[j];
        for (int j = 0; j < o->n; j++) if (o->obj[j] == obj || (note != OSRS_OBJ_NONE && o->obj[j] == note)) held += o->count[j];
        for (int j = 0; j < retrieval_n; j++) if (r->obj[j] == obj || (note != OSRS_OBJ_NONE && r->obj[j] == note)) held += r->count[j];
        if (!held) *p = book->rows[--book->n];
        else if (held < p->paid.units) we_split(&p->paid, p->paid.units - held);
    }
}

/* ---- shop modal ---- */

#define WE_SHOP_LINES (WS_MAX_SHOP_ROWS + WS_INV_SIZE)

static inline int we_cash_obj(uint16_t obj) { return obj == WE_OBJ_COINS || obj == WE_OBJ_PLATINUM; }

/** Without a currency slot the sale itself must empty the clicked stack. */
static inline uint32_t we_shop_min_sale(uint32_t slot_count, int has_currency_slot) {
    return has_currency_slot ? 1u : slot_count;
}

/** Unit payouts never increase as stock grows. Price the batch only near the currency limit. */
static inline uint32_t we_shop_max_sale(const WsWorld* shops, uint16_t shop, uint16_t obj, uint32_t tick, uint32_t price, uint32_t currency) {
    uint32_t room = OSRS_OBJ_STACK_LIMIT - currency;
    if ((uint64_t)price * WS_MAX_BATCH <= room) return WS_MAX_BATCH;
    if (price > room) return 0;
    uint16_t row = ws_row_of(shop, obj);
    const WsLive* line = ws_find(shops, shop, obj);
    int32_t count = line ? ws_count_at(line, tick) : ws_target(row);
    return ws_sale_batch(shop, obj, row, count, WS_MAX_BATCH, room).units;
}

static inline void we_shop_op(WorldEcon* e, World* w, uint32_t agent, const WeButton* in) {
    WeAgent* ea = &e->agents[agent];
    OsrsObjInventory* inv = &w->agents[agent].inv;
    if (in->op != WE_SHOP_BUY && in->op != WE_SHOP_SELL) return;
    if (in->value > WE_AMT_50) world_abort("shop: batch is 1, 5, 10 or 50");
    uint32_t batch = WE_AMOUNT_UNITS[in->value];
    uint16_t currency = ws_shop_currency(ea->shop);
    if (in->op == WE_SHOP_BUY) {
        uint16_t obj = in->slot;
        uint32_t room;
        if (osrs_obj_has(obj, OSRS_OBJ_STACKABLE)) {
            uint32_t held = osrs_obj_inv_count(inv, obj);
            room = held || osrs_obj_inv_free_slots(inv) ? OSRS_OBJ_STACK_LIMIT - held : 0;
        } else room = (uint32_t)osrs_obj_inv_free_slots(inv);
        if (!room) {
            ea->message = WE_MSG_INV_FULL;
            return;
        }
        WsDeal d = ws_buy(&e->shops, ea->shop, obj, batch < room ? batch : room, osrs_obj_inv_count(inv, currency), w->tick);
        if (!d.units) {
            const WsLive* live = ws_find(&e->shops, ea->shop, obj);
            uint16_t row = ws_row_of(ea->shop, obj);
            int stocked = live ? live->count > 0 : row != WS_NIL && (WS_ROWS[row].stock > 0 || (WS_ROWS[row].flags & WS_ROW_INFINITE));
            ea->message = stocked ? WE_MSG_NO_COINS : WE_MSG_SHOP_EMPTY;
            return;
        }
        we_inv_debit(inv, currency, (uint32_t)d.coins);
        if (!osrs_obj_inv_add(inv, obj, d.units)) world_abort("shop buy: bought units do not fit");
        w->tally[agent].shop_buys++;
        if (currency == WE_OBJ_COINS) {
            w->tally[agent].shop_spent += d.coins;
            we_book_add(&e->books[agent], osrs_obj_uncert(obj), (WmBasis){d.units, d.coins});
        } else we_book_take(&e->books[agent], currency, d.coins);
        return;
    }
    if (in->slot >= OSRS_INVENTORY_SIZE) world_abort("shop sell: not an inventory slot");
    uint16_t obj = inv->obj[in->slot];
    if (obj == OSRS_OBJ_NONE) return;
    uint16_t base = osrs_obj_uncert(obj);
    uint32_t price;
    if (we_cash_obj(base) || base == currency || !ws_quote_sale(&e->shops, ea->shop, base, w->tick, &price)) {
        ea->message = WE_MSG_SHOP_REFUSES;
        return;
    }
    uint32_t held = osrs_obj_inv_count(inv, obj), units = batch < held ? batch : held;
    uint32_t curr_held = osrs_obj_inv_count(inv, currency);
    if (units > we_shop_max_sale(&e->shops, ea->shop, base, w->tick, price, curr_held) ||
        units < we_shop_min_sale(inv->count[in->slot], curr_held || osrs_obj_inv_free_slots(inv))) {
        ea->message = WE_MSG_INV_FULL;
        return;
    }
    WsDeal d = ws_sell(&e->shops, ea->shop, base, units, w->tick);
    if (!d.units) {
        ea->message = WE_MSG_SHOP_REFUSES;
        return;
    }
    we_inv_debit(inv, obj, d.units);
    if (d.coins && !osrs_obj_inv_add(inv, currency, (uint32_t)d.coins)) world_abort("shop sell: currency does not fit");
    w->tally[agent].shop_sells++;
    WmBasis paid = we_book_take(&e->books[agent], base, d.units);
    if (currency == WE_OBJ_COINS) {
        w->tally[agent].coins_shop += d.coins;
        we_realize(&w->tally[agent], paid, d.units, d.coins);
    }
}

/* ---- GE modal ---- */

/** The guide is public trade history, never a peek at pending bids or asks. */
static inline uint32_t we_ge_default_price(const WorldMarket* market, uint16_t item) {
    return market->flow[item].last_price;
}

static inline uint32_t we_held_both(const OsrsObjInventory* inv, uint16_t base) {
    uint16_t cert = osrs_obj_cert_link(base);
    uint64_t n = (uint64_t)osrs_obj_inv_count(inv, base) + (cert != OSRS_OBJ_NONE ? osrs_obj_inv_count(inv, cert) : 0);
    return n < WM_MAX_QTY ? (uint32_t)n : WM_MAX_QTY;
}

/** An escrow paid from two containers, or proceeds from multiple buyers, can exceed even one
    full platinum stack. Leave the excess in the slot for the next collection. */
static inline uint64_t we_ge_cash(const WmSlot* s) {
    const uint64_t stack = (uint64_t)OSRS_OBJ_STACK_LIMIT * WE_PLATINUM_COINS;
    return s->collect_coins >= stack + WE_PLATINUM_COINS ? stack : s->collect_coins;
}

/** ge_collect_drawitem: Collect-note leaves stackables and items with no note unchanged. */
static inline uint16_t we_ge_note(uint16_t obj) {
    uint16_t cert = osrs_obj_cert_link(obj);
    return cert != OSRS_OBJ_NONE && !osrs_obj_has(obj, OSRS_OBJ_STACKABLE) ? cert : obj;
}

/** Only loose items can be collected in part. Stack insertion itself checks the entire quantity. */
static inline uint32_t we_ge_loose_items(const OsrsObjInventory* inv, uint32_t items) {
    uint32_t room = (uint32_t)osrs_obj_inv_free_slots(inv);
    return items < room ? items : room;
}

typedef struct {
    uint8_t items, notes, bank;
} WeCollectRoom;

/** A click can make progress if any items fit, or if the cash fits without them. */
static inline WeCollectRoom we_ge_collect_room(const OsrsObjInventory* inv, const WorldBank* bank, const WmSlot* s) {
    WeCollectRoom room = {0};
    OsrsObjInventory probe;
    if (s->collect_items) {
        uint16_t obj = WM_ITEMS[s->item].obj, note = we_ge_note(obj);
        if (osrs_obj_has(note, OSRS_OBJ_STACKABLE)) {
            probe = *inv;
            room.notes = osrs_obj_inv_add(&probe, note, s->collect_items);
        } else room.notes = we_ge_loose_items(inv, s->collect_items) != 0;
        room.items = note == obj ? room.notes : we_ge_loose_items(inv, s->collect_items) != 0;
        room.bank = wb_can_deposit(bank, obj, s->collect_items) == WB_OK;
    }
    if (s->collect_coins) {
        uint64_t cash = we_ge_cash(s);
        if ((!room.items || !room.notes) && we_inv_cash_room(inv, cash, &probe)) room.items = room.notes = 1;
        uint32_t coins, tokens;
        if (!room.bank) room.bank = we_bank_cash_room(bank, cash, &coins, &tokens);
    }
    return room;
}

/** Items have first claim on free slots. The cash payout then moves all or nothing. */
static inline void we_ge_collect(WorldEcon* e, World* w, uint32_t agent, uint32_t slot, uint32_t form) {
    WmSlot* s = wm_slot(&e->ge, agent, slot);
    if (s->state == WM_SLOT_EMPTY || (!s->collect_coins && !s->collect_items)) return;
    OsrsObjInventory* inv = &w->agents[agent].inv;
    WorldBank* b = &e->banks[agent];
    uint16_t obj = WM_ITEMS[s->item].obj;
    uint64_t coins = we_ge_cash(s);
    uint32_t items = s->collect_items, got = 0;
    int coins_ok;
    if (form == WE_COLLECT_BANK) {
        got = items && wb_put(b, obj, items) == WB_OK ? items : 0;
        coins_ok = we_bank_add_cash(b, coins);
    } else {
        if (items) {
            uint16_t out = form == WE_COLLECT_NOTES ? we_ge_note(obj) : obj;
            if (osrs_obj_has(out, OSRS_OBJ_STACKABLE)) got = osrs_obj_inv_add(inv, out, items) ? items : 0;
            else {
                got = we_ge_loose_items(inv, items);
                if (got && !osrs_obj_inv_add(inv, out, got)) world_abort("GE: preflighted items do not fit");
            }
        }
        coins_ok = we_inv_add_cash(inv, coins);
    }
    if (got < items || !coins_ok) e->agents[agent].message = form == WE_COLLECT_BANK ? WE_MSG_BANK_FULL : WE_MSG_INV_FULL;
    if (got || (coins && coins_ok)) w->tally[agent].ge_collects++;
    if (s->state == WM_SLOT_SELL && coins_ok) w->tally[agent].coins_ge += coins;
    if (got && s->basis.units) we_book_add(&e->books[agent], obj, we_split(&s->basis, got));
    wm_take(&e->ge, agent, slot, coins_ok ? coins : 0, got);
    if (s->state == WM_SLOT_EMPTY) e->ge_mask[agent] &= (uint8_t)~(1u << slot);
}

static inline void we_ge_confirm(WorldEcon* e, World* w, uint32_t agent) {
    WeAgent* ea = &e->agents[agent];
    if (ea->setup_obj == OSRS_OBJ_NONE || !ea->setup_qty || !ea->setup_price) return;
    OsrsObjInventory* inv = &w->agents[agent].inv;
    WorldBank* b = &e->banks[agent];
    uint16_t item = wm_item_of_obj(ea->setup_obj);
    if (ea->setup_side == WM_BUY) {
        if (!wm_buy_admissible(e->market, &e->ge, agent, item, w->tick)) {
            ea->message = WE_MSG_GE_LIMIT;
            return;
        }
        WeTender held, bank;
        WeMessage result = we_payment(inv, b, wm_buy_escrow(ea->setup_price, ea->setup_qty), &held, &bank);
        if (result != WE_MSG_NONE) {
            ea->message = result;
            return;
        }
        we_pay(inv, b, held, bank);
    } else {
        uint32_t held = we_held_both(inv, ea->setup_obj);
        if (ea->setup_qty > held) ea->setup_qty = held;
        if (!ea->setup_qty) return;
        uint32_t taken = osrs_obj_inv_del(inv, ea->setup_obj, ea->setup_qty);
        if (taken < ea->setup_qty) we_inv_debit(inv, osrs_obj_cert_link(ea->setup_obj), ea->setup_qty - taken);
    }
    wm_place(&e->ge, agent, ea->setup_slot, (WmSide)ea->setup_side, item, ea->setup_price, ea->setup_qty);
    if (ea->setup_side == WM_SELL)
        wm_slot(&e->ge, agent, ea->setup_slot)->basis = we_book_take(&e->books[agent], ea->setup_obj, ea->setup_qty);
    e->ge_mask[agent] |= (uint8_t)(1u << ea->setup_slot);
    w->tally[agent].ge_offers++;
    ea->setup_slot = WE_NONE8;
}

static inline void we_ge_op(WorldEcon* e, World* w, uint32_t agent, const WeButton* in) {
    WeAgent* ea = &e->agents[agent];
    OsrsObjInventory* inv = &w->agents[agent].inv;
    int setup = ea->setup_slot != WE_NONE8;
    switch (in->op) {
        case WE_GE_COLLECT:
            if (in->slot >= WM_SLOTS || in->value > WE_COLLECT_BANK) world_abort("ge collect: not a slot or not a WeCollect");
            we_ge_collect(e, w, agent, in->slot, in->value);
            return;
        case WE_GE_COLLECT_ALL:
            if (in->value > WE_COLLECT_BANK) world_abort("ge collect all: not a WeCollect");
            for (uint32_t s = 0; s < WM_SLOTS; s++) we_ge_collect(e, w, agent, s, in->value);
            return;
        default: break;
    }
    if (ea->ge_view != WE_GE_VIEW_OFFERS) return;
    switch (in->op) {
        case WE_GE_OPEN_BUY:
            if (in->slot >= WM_SLOTS) world_abort("ge open buy: not a slot");
            if (setup || wm_slot(&e->ge, agent, in->slot)->state != WM_SLOT_EMPTY) return;
            ea->setup_slot = (uint8_t)in->slot, ea->setup_side = WM_BUY;
            ea->setup_obj = OSRS_OBJ_NONE, ea->setup_qty = 1, ea->setup_price = 0;
            return;
        case WE_GE_SEARCH: {
            if (!setup || ea->setup_side != WM_BUY) return;
            uint16_t obj = (uint16_t)in->value;
            if (in->value >= OSRS_OBJ_COUNT || osrs_obj_form(obj) != OSRS_OBJ_FORM_NORMAL || wm_item_of_obj(obj) == WM_NO_ITEM)
                world_abort("ge search: not a GE item");
            ea->setup_obj = obj;
            ea->setup_price = we_ge_default_price(e->market, wm_item_of_obj(obj));
            return;
        }
        case WE_GE_OPEN_SELL: {
            if (in->slot >= OSRS_INVENTORY_SIZE) world_abort("ge sell: not an inventory slot");
            uint16_t obj = inv->obj[in->slot];
            if (setup || obj == OSRS_OBJ_NONE) return;
            uint16_t item = wm_item_of_obj(obj);
            if (item == WM_NO_ITEM) {
                ea->message = WE_MSG_UNTRADEABLE;
                return;
            }
            uint32_t s = 0;
            while (s < WM_SLOTS && wm_slot(&e->ge, agent, s)->state != WM_SLOT_EMPTY) s++;
            if (s == WM_SLOTS) {
                ea->message = WE_MSG_GE_NO_SLOT;
                return;
            }
            ea->setup_slot = (uint8_t)s, ea->setup_side = WM_SELL;
            ea->setup_obj = osrs_obj_uncert(obj);
            ea->setup_qty = we_held_both(inv, ea->setup_obj);
            ea->setup_price = we_ge_default_price(e->market, item);
            return;
        }
        case WE_GE_ABORT: {
            if (in->slot >= WM_SLOTS) world_abort("ge abort: not a slot");
            const WmSlot* s = wm_slot(&e->ge, agent, in->slot);
            if (s->state != WM_SLOT_EMPTY && s->done < s->qty) wm_abort(&e->ge, agent, in->slot);
            return;
        }
        default: break;
    }
    if (!setup) return;
    switch (in->op) {
        case WE_GE_QTY: ea->setup_qty = in->value < WM_MAX_QTY ? in->value : WM_MAX_QTY; return;
        case WE_GE_QTY_ADD: {
            uint64_t q = (uint64_t)ea->setup_qty + in->value;
            ea->setup_qty = q < WM_MAX_QTY ? (uint32_t)q : WM_MAX_QTY;
            return;
        }
        case WE_GE_PRICE: ea->setup_price = in->value < WM_MAX_PRICE ? in->value : WM_MAX_PRICE; return;
        case WE_GE_PRICE_PCT: {
            int32_t pct = (int32_t)in->value;
            if (!pct) return;
            int64_t p = (int64_t)ea->setup_price * (100 + pct) / 100;
            if (p == ea->setup_price) p += pct > 0 ? 1 : -1;
            ea->setup_price = p < 1 ? 1 : p > WM_MAX_PRICE ? WM_MAX_PRICE : (uint32_t)p;
            return;
        }
        case WE_GE_PRICE_GUIDE:
            if (ea->setup_obj != OSRS_OBJ_NONE) {
                uint32_t price = we_ge_default_price(e->market, wm_item_of_obj(ea->setup_obj));
                if (price) ea->setup_price = price;
            }
            return;
        case WE_GE_CONFIRM: we_ge_confirm(e, w, agent); return;
        case WE_GE_BACK: ea->setup_slot = WE_NONE8; return;
        default: return;
    }
}

/* ---- trade modal ---- */

/** Cancel reciprocal units before counting transfers or realizing a sale. Notes and loose items
    are distinct transfers but share a cost basis. Coins and tokens are distinct transfers too. */
static inline void we_trade_account(WorldEcon* e, const WtSession* t, const uint32_t agents[2]) {
    struct Balance { uint16_t obj; int64_t qty[2]; } balance[2 * WT_INV_SLOTS];
    int n = 0;
    for (int side = 0; side < 2; side++) {
        for (int i = 0; i < t->n[side]; i++) {
            const WtStack* line = &t->offer[side][i];
            uint16_t obj = osrs_obj_uncert(line->obj);
            int k = 0;
            while (k < n && balance[k].obj != obj) k++;
            if (k == n) balance[n++] = (struct Balance){obj, {0, 0}};
            balance[k].qty[line->obj != obj] += side ? -(int64_t)line->qty : (int64_t)line->qty;
        }
    }
    uint64_t gp[2] = {0, 0}, units[2] = {0, 0};
    WmBasis paid = {0, 0};
    uint16_t item = OSRS_OBJ_NONE;
    int mixed = 0, gives[2] = {0, 0};
    for (int k = 0; k < n; k++) {
        const struct Balance* b = &balance[k];
        gives[0] |= b->qty[0] > 0 || b->qty[1] > 0;
        gives[1] |= b->qty[0] < 0 || b->qty[1] < 0;
        int64_t delta = b->qty[0] + b->qty[1];
        if (!delta) continue;
        int side = delta < 0;
        uint64_t qty = (uint64_t)(side ? -delta : delta);
        if (we_cash_obj(b->obj)) {
            gp[side] += qty * (b->obj == WE_OBJ_COINS ? 1u : WE_PLATINUM_COINS);
            continue;
        }
        mixed |= item != OSRS_OBJ_NONE;
        item = b->obj;
        units[side] += qty;
        WmBasis part = we_book_take(&e->books[agents[side]], item, qty);
        paid.units += part.units;
        paid.cost += part.cost;
    }
    for (int side = 0; side < 2; side++) {
        WorldTally* y = &e->world->tally[agents[side]];
        if (!gives[0] && !gives[1]) {
            if (n) y->neutral_trades++;
            else y->empty_trades++;
            continue;
        }
        y->trades++;
        y->trade_gifts += !gives[0] || !gives[1];
        y->trade_gp_in += gp[1 - side];
        y->trade_gp_out += gp[side];
        if (!units[side] || units[1 - side] || gp[1 - side] <= gp[side]) continue;
        uint64_t net = gp[1 - side] - gp[side];
        if (!mixed || paid.units == units[side]) we_realize(y, paid, units[side], net);
        if (!mixed) we_book_add(&e->books[agents[1 - side]], item, (WmBasis){units[side], net});
    }
}

/** Ends agent's trade: completed trades swap the offers, others return them (Alter TradeSession decline). Both modals close. A trade
    lives exactly as long as both trade modals: the first to close ends it (WE_SCRIPT_TRADE_CLOSE, Void TradeRequest interfaceClosed),
    so no inventory changes between an offer and its return or the swap. */
static inline void we_trade_end(WorldEcon* e, World* w, uint32_t agent, int complete) {
    uint32_t p = e->agents[agent].trade_partner;
    uint32_t side_agent[2] = {agent < p ? agent : p, agent < p ? p : agent};
    WtSession* t = we_session(e, agent);
    if (complete) we_trade_account(e, t, side_agent);
    else wt_decline(t);
    for (int side = 0; side < 2; side++) {
        OsrsObjInventory* to = &w->agents[side_agent[complete ? 1 - side : side]].inv;
        for (int i = 0; i < t->n[side]; i++)
            if (!osrs_obj_inv_add(to, t->offer[side][i].obj, t->offer[side][i].qty)) world_abort("trade: offer does not fit back");
        t->n[side] = 0;
    }
    for (int side = 0; side < 2; side++) {
        e->agents[side_agent[side]].trade_partner = WORLD_NO_AGENT;
        w_on_close(w, side_agent[side], WORLD_SCRIPT_NONE);
        if (w->agents[side_agent[side]].modal == WORLD_MODAL_TRADE) w_close_modal(w, side_agent[side]);
    }
}

static inline void we_trade_op(WorldEcon* e, World* w, uint32_t agent, const WeButton* in) {
    WeAgent* ea = &e->agents[agent];
    if (ea->trade_partner == WORLD_NO_AGENT) return;
    uint32_t p = ea->trade_partner;
    int side = we_side(agent, p);
    WtSession* t = we_session(e, agent);
    OsrsObjInventory* inv = &w->agents[agent].inv;
    switch (in->op) {
        case WE_TRADE_OFFER: {
            if (in->slot >= OSRS_INVENTORY_SIZE) world_abort("trade offer: not an inventory slot");
            uint16_t obj = inv->obj[in->slot];
            if (t->stage != WT_SCREEN1 || obj == OSRS_OBJ_NONE) return;
            if (!osrs_obj_has(obj, OSRS_OBJ_TRADEABLE)) {
                ea->message = WE_MSG_UNTRADEABLE;
                return;
            }
            uint32_t n = we_amount(in->value, osrs_obj_inv_count(inv, obj));
            if (!n) return;
            we_inv_debit(inv, obj, n);
            wt_offer(t, side, obj, n);
            return;
        }
        case WE_TRADE_REMOVE: {
            if (t->stage != WT_SCREEN1 || in->slot >= t->n[side]) return;
            uint16_t obj = t->offer[side][in->slot].obj;
            uint32_t n = we_amount(in->value, t->offer[side][in->slot].qty);
            if (!n) return;
            uint32_t back = wt_remove(t, side, in->slot, n);
            if (!osrs_obj_inv_add(inv, obj, back)) world_abort("trade remove: units do not fit back");
            return;
        }
        case WE_TRADE_ACCEPT: {
            uint32_t lo = agent < p ? agent : p, hi = agent < p ? p : agent;
            WtAccept r = wt_accept(t, side, &w->agents[lo].inv, &w->agents[hi].inv);
            if (r == WT_COMPLETE) we_trade_end(e, w, agent, 1);
            if (r == WT_NO_SPACE) ea->message = e->agents[p].message = WE_MSG_TRADE_NO_SPACE;
            return;
        }
        case WE_TRADE_DECLINE: we_trade_end(e, w, agent, 0); return;
        default: return;
    }
}

/* ---- Death's Office ---- */

/** Wiki Death's Coffer: the threshold and credit cap apply to one item, not the stack. */
static inline uint32_t we_office_credit(uint32_t guide) {
    if (guide < 10000) return 0;
    uint64_t credit = (uint64_t)guide * 105 / 100;
    return credit > 2100000000u ? 2100000000u : (uint32_t)credit;
}

static inline uint32_t we_office_offer_value(const World* w, uint32_t agent, uint16_t slot) {
    const WorldAgent* a = &w->agents[agent];
    if (slot >= OSRS_INVENTORY_SIZE || a->c.life != WORLD_LIFE_ALIVE || a->delay_state == WORLD_DELAY_ACTIVE) return 0;
    uint16_t obj = a->inv.obj[slot];
    if (obj == OSRS_OBJ_NONE || !osrs_obj_has(obj, OSRS_OBJ_TRADEABLE)) return 0;
    uint16_t base = osrs_obj_uncert(obj);
    /* Old school bond and the Grid Master shop (tabards through torch scroll). */
    if (base == 13190 || (base >= 31181 && base <= 31208)) return 0;
    uint16_t item = wm_item_of_obj(base);
    if (item == WM_NO_ITEM) return 0;
    uint32_t credit = we_office_credit(wm_guide_price(item));
    return credit <= INT32_MAX - w->combat.offices[agent].coffer ? credit : 0;
}

static inline void we_office_op(WorldEcon* e, World* w, uint32_t agent, const WeButton* in) {
    WorldAgent* a = &w->agents[agent];
    if (a->c.life != WORLD_LIFE_ALIVE || a->delay_state == WORLD_DELAY_ACTIVE) return;
    if (world_death_intro_active(a)) {
        if (in->op != WE_OFFICE_INTRO) return;
        uint8_t remaining = a->cold->death_intro;
        if (in->slot < 3 && (remaining & (1u << in->slot))) {
            remaining &= ~(1u << in->slot);
            a->cold->death_intro = remaining ? remaining : WORLD_DEATH_INTRO_LEAVE;
        } else if (in->slot == 3 && remaining == WORLD_DEATH_INTRO_LEAVE) {
            a->cold->death_intro = 0;
            WorldGrave* g = &w->combat.graves[agent];
            g->started_tick = w->tick;
            g->expire_tick = w->tick + WORLD_GRAVE_TICKS;
            w_close_modal(w, agent);
        }
        return;
    }
    WorldReclaim result;
    switch (in->op) {
        case WE_OFFICE_TRANSFER:
            if (world_grave_active(w, agent)) {
                world_grave_transfer(w, agent);
                w->tally[agent].grave_transfers++;
            }
            return;
        case WE_OFFICE_ALL: result = w_office_reclaim(w, agent); break;
        case WE_OFFICE_TAKE:
            if (in->slot >= w->combat.offices[agent].n) return;
            result = w_office_reclaim_slot(w, agent, in->slot);
            break;
        case WE_OFFICE_OFFER: {
            uint16_t slot = in->slot;
            uint32_t credit = we_office_offer_value(w, agent, slot);
            if (!credit) return;
            OsrsObjInventory* inv = &a->inv;
            if (!--inv->count[slot]) inv->obj[slot] = OSRS_OBJ_NONE, inv->vars[slot] = 0;
            inv->rev = osrs_rev_next(inv->rev);
            w->combat.offices[agent].coffer += credit;
            w->combat.has_office = 1;
            return;
        }
        default: return;
    }
    if (result == WORLD_RECLAIM_CANNOT_PAY) e->agents[agent].message = WE_MSG_NO_COINS;
}

/** A button of the current economy modal (WE_SCRIPT_MODAL). */
static inline void world_econ_modal(WorldEcon* e, World* w, uint32_t agent, const WeButton* in) {
    WorldModal m = (WorldModal)w->agents[agent].modal;
    if (m != WORLD_MODAL_BANK && m != WORLD_MODAL_SHOP && m != WORLD_MODAL_GE && m != WORLD_MODAL_TRADE && m != WORLD_MODAL_OFFICE) return;
    if (in->op >= WE_OP_COUNT) world_abort("world_econ_modal: not an economy op");
    switch (m) {
        case WORLD_MODAL_BANK: we_bank_op(e, w, agent, in); return;
        case WORLD_MODAL_SHOP: we_shop_op(e, w, agent, in); return;
        case WORLD_MODAL_GE: we_ge_op(e, w, agent, in); return;
        case WORLD_MODAL_TRADE: we_trade_op(e, w, agent, in); return;
        case WORLD_MODAL_OFFICE: we_office_op(e, w, agent, in); return;
        default: return;
    }
}

/* ---- tick boundary ---- */

/** Before world_step: the previous tick's GE fills land in the slots, messages reset. */
static inline void world_econ_tick_begin(WorldEcon* e) {
    for (uint32_t i = 0; i < e->ge.n_in; i++) {
        const WmFill* f = &e->ge.inbox[i];
        WmSlot* s = wm_apply_fill(&e->ge, f);
        WorldTally* y = &e->world->tally[f->agent];
        if (s->state == WM_SLOT_BUY) {
            uint64_t spent = wm_buy_escrow(s->price, f->units) - f->coins;
            y->ge_spent += spent;
            y->ge_units_bought += f->units;
            s->basis.units += f->units;
            s->basis.cost += spent;
        } else {
            y->ge_proceeds += f->coins;
            y->ge_units_sold += f->units;
            y->ge_tax += f->tax;
            we_realize(y, we_split(&s->basis, f->units), f->units, f->coins);
        }
    }
    e->ge.n_in = 0;
    for (uint32_t a = 0; a < e->agent_count; a++) {
        e->agents[a].message = WE_MSG_NONE;
        we_book_reconcile(e, a);
    }
}

/** Settle open shops before observation. The shared GE must wait until all readers finish. */
static inline void world_econ_settle_shops(WorldEcon* e, World* w) {
    uint32_t nw = (e->agent_count + 63u) >> 6;
    for (uint32_t k = 0; k < nw; k++) {
        uint64_t bits = e->shop_open.w[k], keep = 0;
        for (; bits; bits &= bits - 1) {
            uint32_t bit = (uint32_t)__builtin_ctzll(bits), a = k * 64 + bit;
            if (w->agents[a].modal == WORLD_MODAL_SHOP) ws_settle(&e->shops, e->agents[a].shop, w->tick), keep |= 1ull << bit;
        }
        e->shop_open.w[k] = keep;
    }
}

static inline int world_econ_tick_end(WorldEcon* e, World* w) {
    world_econ_settle_shops(e, w);
    return wm_world_done(e->market, w->tick);
}

/** Only closed collection boxes follow the account. The market serial and live offer belong to the old seat. */
typedef struct {
    WmCollected pending;
    uint32_t price, done;
    uint8_t state;
} WeGeClaim;

typedef struct {
    WeGeClaim slot[WM_SLOTS];
} WeGeClaims;

/** Decline trades, cancel offers and return uncollected claims with the account.
    Leave the seat empty and clear its buy limits at this tick's clearing. */
static inline WeGeClaims world_econ_agent_retire(WorldEcon* e, World* w, uint32_t agent) {
    WeGeClaims claims = {0};
    if (e->agents[agent].trade_partner != WORLD_NO_AGENT) we_trade_end(e, w, agent, 0);
    for (uint32_t s = 0; s < WM_SLOTS; s++) {
        const WmSlot* sl = wm_slot(&e->ge, agent, s);
        if (sl->state == WM_SLOT_EMPTY) continue;
        if (sl->done < sl->qty) wm_abort(&e->ge, agent, s);
        we_ge_collect(e, w, agent, s, WE_COLLECT_BANK);
        if (sl->state != WM_SLOT_EMPTY) we_ge_collect(e, w, agent, s, WE_COLLECT_NOTES);
        if (sl->state != WM_SLOT_EMPTY) we_ge_collect(e, w, agent, s, WE_COLLECT_ITEMS);
        if (sl->state != WM_SLOT_EMPTY) {
            WeGeClaim* claim = &claims.slot[s];
            claim->price = sl->price;
            claim->done = sl->done;
            claim->state = sl->state;
            claim->pending = wm_collect(&e->ge, agent, s);
            e->ge_mask[agent] &= (uint8_t)~(1u << s);
        }
    }
    wm_reset_limits(&e->ge, agent);
    for (uint32_t a = 0; a < e->agent_count; a++) world_set_del(&e->agents[a].trade_requests, agent);
    e->agents[agent] = (WeAgent){.trade_partner = WORLD_NO_AGENT, .shop = WS_NIL, .setup_obj = OSRS_OBJ_NONE, .setup_slot = WE_NONE8};
    if (w->agents[agent].modal == WORLD_MODAL_BANK || w->agents[agent].modal == WORLD_MODAL_SHOP || w->agents[agent].modal == WORLD_MODAL_GE)
        w_close_modal(w, agent);
    return claims;
}

static inline void world_econ_restore_claims(WorldEcon* e, uint32_t agent, const WeGeClaims* claims) {
    for (uint32_t s = 0; s < WM_SLOTS; s++) {
        const WeGeClaim* claim = &claims->slot[s];
        if (claim->state == WM_SLOT_EMPTY) continue;
        *wm_slot(&e->ge, agent, s) = (WmSlot){.collect_coins = claim->pending.coins, .price = claim->price, .qty = claim->done,
            .done = claim->done, .collect_items = claim->pending.items, .item = claim->pending.item, .state = claim->state};
        e->ge_mask[agent] |= (uint8_t)(1u << s);
    }
}

/* ---- wealth ---- */

static inline uint64_t world_econ_container_value(const uint16_t* obj, const uint32_t* count, const uint32_t* vars, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++)
        if (obj[i] != OSRS_OBJ_NONE) v += world_obj_value(obj[i], vars[i]) * count[i];
    return v;
}

static inline uint64_t we_ge_value(const WorldEcon* e, uint32_t agent) {
    uint32_t mask = e->ge_mask[agent];
    if (!mask) return 0;
    uint64_t v = 0;
    for (; mask; mask &= mask - 1) {
        uint32_t s = (uint32_t)__builtin_ctz(mask);
        const WmSlot* sl = &e->ge.slots[agent * WM_SLOTS + s];
        uint64_t unit = wm_liquidation_value(WM_ITEMS[sl->item].obj), open = sl->qty - sl->done;
        v += sl->collect_coins + unit * sl->collect_items + (sl->state == WM_SLOT_BUY ? (uint64_t)sl->price * open : unit * open);
    }
    return v;
}

/** Inventory, worn, bank, GE escrow and collection boxes, and own trade offer at static liquidation prices.
    Revalue the held part only when the inventory or worn set changes. */
static inline uint64_t world_econ_available_wealth(WorldEcon* e, const World* w, uint32_t agent) {
    const WorldAgent* a = &w->agents[agent];
    WeHeldValue* h = &e->held[agent];
    if (h->inv_rev != a->inv.rev || h->worn_rev != a->worn.rev) {
        h->inv_rev = a->inv.rev, h->worn_rev = a->worn.rev;
        h->value = world_econ_container_value(a->inv.obj, a->inv.count, a->inv.vars, OSRS_INVENTORY_SIZE) +
            world_econ_container_value(a->worn.obj, a->worn.count, a->worn.vars, OSRS_WORN_SLOTS);
    }
    uint64_t v = h->value + e->banks[agent].value + we_ge_value(e, agent);
    const WeAgent* ea = &e->agents[agent];
    if (ea->trade_partner != WORLD_NO_AGENT) {
        const WtSession* t = we_session(e, agent);
        int side = we_side(agent, ea->trade_partner);
        for (int i = 0; i < t->n[side]; i++) v += (uint64_t)wm_liquidation_value(t->offer[side][i].obj) * t->offer[side][i].qty;
    }
    return v;
}

/** Full wealth includes all recoverable stores net of reclaim fees. */
static inline uint64_t world_econ_wealth(WorldEcon* e, const World* w, uint32_t agent) {
    return world_econ_available_wealth(e, w, agent) + w->combat.graves[agent].value + w->combat.offices[agent].value +
        (w->combat.retrieval ? w->combat.retrieval[agent].value : 0);
}

/** FNV over the economy state of a world (banks, agents, trades, GE slots, live shop lines). */
static inline uint64_t world_econ_hash(const WorldEcon* e) {
    uint64_t h = OSRS_WORLD_FNV_SEED;
    for (uint32_t a = 0; a < e->agent_count; a++) {
        const WorldBank* b = &e->banks[a];
        h = osrs_world_fnv(h, &b->value, sizeof(b->value));
        h = osrs_world_fnv(h, b->tab_size, sizeof(b->tab_size));
        h = osrs_world_fnv(h, &b->used, sizeof(b->used));
        h = osrs_world_fnv(h, &b->view_tab, 3);
        if (b->used) {
            h = osrs_world_fnv(h, b->obj, sizeof(b->obj[0]) * b->used);
            h = osrs_world_fnv(h, b->count, sizeof(b->count[0]) * b->used);
            h = osrs_world_fnv(h, b->vars, sizeof(b->vars[0]) * b->used);
        }
    }
    h = osrs_world_fnv(h, e->agents, sizeof(WeAgent) * e->agent_count);
    h = osrs_world_fnv(h, e->trades, sizeof(WtSession) * e->agent_count);
    h = osrs_world_fnv(h, e->ge.slots, sizeof(WmSlot) * WM_SLOTS * e->agent_count);
    h = osrs_world_fnv(h, e->shops.live, sizeof(WsLive) * e->shops.cap);
    return osrs_world_fnv(h, e->shops.head, sizeof(uint16_t) * WS_SHOP_COUNT);
}

#endif
