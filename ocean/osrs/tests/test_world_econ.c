/* Economy modals on the real world.bin (OSRS_WORLD_BIN): bank, shop, GE and trade flows at
   tick level, conservation of coins and items over random action streams, wealth, determinism.
   Sources: rsmod content/interfaces/bank BankInvScript.kt (deposit onto the stack or its placeholder, deposits uncert, noted
   withdraw, non-certable withdraws unnoted, partial withdraw into a full inventory, a placeholder withdraw clears the slot) and
   BankTab.kt (tabs 1..9 laid out before the main tab); wiki Bank (members space 900, "A magical force prevents you from banking
   this item", Changes 28 Feb 2024: a full stack refuses the deposit); wiki Grand Exchange § Operation (crossing offers fill at the
   resting offer's price, the buyer gets the difference back), § Convenience fee (2% floored per item, paid by the seller), Changes
   14 Jun 2023 (buy offers pay from the inventory first, then the bank); Update:GE Improvements: Beyond Max Cash (stacks stay capped at
   2,147,483,647, the excess is paid in platinum tokens); osrs-dumps ge_collect_drawitem.cs2 (Collect-item / Collect-note / Bank);
   Alter TradingPlugin.kt (Trade with: busy partner refuses, a partner who asked first opens the trade, else a request) and
   TradeSession.kt (any offer change clears both accepts, screen 2 needs room for the partner's offer); wiki Trading (screen 1 then
   screen 2, decline closes both and returns the offers); wiki Shop § Stock (batches of 1, 5, 10, 50; stock restocks one unit per
   restock period); LostCity Player.ts clearPendingAction (a new click closes the open modal). */
#include "ocean/osrs/tests/world_econ_fixture.h"
#include "ocean/osrs/tests/osrs_test_check.h"

static const OsrsWorldStatic* S;
static WorldScratch* SC;
static WorldInput IN[WORLD_MAX_AGENTS];

typedef struct {
    WorldMarket* m;
    World* w;
    WorldEcon e;
} Sim;

static Sim* sim_new(uint32_t agents, uint64_t seed) {
    Sim* s = (Sim*)calloc(1, sizeof(Sim));
    s->m = wm_market_create(1, agents, seed);
    s->w = world_create(S, seed, agents);
    world_econ_init(&s->e, s->w, s->m, 0, 512);
    s->w->econ = &s->e;
    return s;
}

static void sim_free(Sim* s) {
    world_econ_free(&s->e);
    world_destroy(s->w);
    wm_market_free(s->m);
    free(s);
}

static void step(Sim* s) {
    world_econ_tick_begin(&s->e);
    world_step(s->w, SC, IN);
    world_econ_tick_end(&s->e, s->w);
    memset(IN, 0, sizeof(IN));
}

static void steps(Sim* s, int n) {
    for (int i = 0; i < n; i++) step(s);
}

static void modal(Sim* s, uint32_t agent, uint8_t op, uint16_t slot, uint32_t value) {
    IN[agent] = (WorldInput){.modal_op = op, .modal_slot = slot, .modal_value = value};
    step(s);
}

static int inv_slot_of(const World* w, uint32_t agent, uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (w->agents[agent].inv.obj[i] == obj) return i;
    return -1;
}

static uint64_t bank_recount(const WorldBank* b) {
    uint64_t v = 0;
    for (int i = 0; i < b->used; i++) v += (uint64_t)wm_liquidation_value(b->obj[i]) * b->count[i];
    return v;
}


static int cheb(int ax, int ay, int bx, int by) {
    int dx = ax > bx ? ax - bx : bx - ax, dy = ay > by ? ay - by : by - ay;
    return dx > dy ? dx : dy;
}

/* Nearest live loc around the GE whose op opens role. */
static WorldLoc ge_loc(const World* w, uint8_t role, uint8_t* op) {
    WorldLoc best = {.src = WORLD_NONE32};
    int best_d = 1 << 30;
    for (int zx = -3; zx <= 3; zx++)
        for (int zy = -3; zy <= 3; zy++) {
            WorldLoc locs[256];
            int n = world_zone_locs(w, osrs_world_zone(S, EF_GE_X + (uint32_t)(zx * 8), EF_GE_Y + (uint32_t)(zy * 8), 0), locs, 256);
            for (int i = 0; i < n; i++)
                for (uint8_t k = 1; k <= 5; k++) {
                    const WeBinding* b = we_binding(WE_LOC_BINDINGS, WE_LOC_BINDING_COUNT, locs[i].def, k);
                    int d = cheb((int)osrs_world_tile_x(locs[i].tile), (int)osrs_world_tile_y(locs[i].tile), EF_GE_X, EF_GE_Y);
                    if (b && b->role == role && d < best_d) best = locs[i], best_d = d, *op = k;
                }
        }
    return best;
}

/* Spawn index of an npc with a binding of role (and shop, when role is WE_ROLE_SHOP) nearest (x, y). */
static uint32_t npc_near(uint32_t x, uint32_t y, uint8_t role, uint16_t shop, uint8_t* op) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &S->npc_spawns[i];
        if (osrs_world_tile_plane(sp->tile)) continue;
        int d = cheb((int)osrs_world_tile_x(sp->tile), (int)osrs_world_tile_y(sp->tile), (int)x, (int)y);
        if (d >= best_d) continue;
        for (uint8_t k = 1; k <= 5; k++) {
            const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, k);
            if (b && b->role == role && (role != WE_ROLE_SHOP || b->shop == shop)) best = i, best_d = d, *op = k;
        }
    }
    return best;
}

/* Clicks until the modal opens; returns the ticks taken, -1 if it never opened. Checks op reach on the opening tick. */
static int click_until_modal(Sim* s, uint32_t agent, WorldInput click, WorldModal want, const char* label) {
    IN[agent] = click;
    for (int t = 1; t <= 40; t++) {
        step(s);
        if (s->w->agents[agent].modal == want) {
            const WorldAgent* a = &s->w->agents[agent];
            WorldTarget tg = {.tile = click.tile, .handle = click.handle, .type = click.type, .op = click.op, .shape_angle = click.shape_angle};
            tg.kind = click.click == WORLD_CLICK_LOC ? WORLD_TARGET_LOC : click.click == WORLD_CLICK_NPC ? WORLD_TARGET_NPC : WORLD_TARGET_PLAYER;
            if (tg.kind == WORLD_TARGET_NPC) tg.type = S->npc_spawns[click.handle].npc;
            WorldRect r = world_target_rect(s->w, &tg);
            int d = cheb(a->p.x, a->p.y, r.x, r.y);
            uint8_t ap = tg.kind == WORLD_TARGET_NPC ? we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, tg.type, tg.op)->ap_range : 0;
            CHECK(label, ap ? d <= ap : world_target_op_reach(s->w, a, &tg));
            return t;
        }
    }
    CHECK(label, 0);
    return -1;
}

static void open_office(Sim* s) {
    for (int i = 0; i < WE_LOC_BINDING_COUNT; i++) {
        const WeBinding* b = &WE_LOC_BINDINGS[i];
        if (b->role != WE_ROLE_DEATH_OFFICE) continue;
        WorldTarget t = {.type = b->key, .kind = WORLD_TARGET_LOC, .op = b->op};
        world_econ_script(&s->e, s->w, 0, world_econ_target_script(&t, WORLD_TRIGGER_OP), &t);
        CHECK("Death's Domain opens the Office", s->w->agents[0].modal == WORLD_MODAL_OFFICE);
        return;
    }
    world_abort("no Death's Domain binding");
}

static void test_office_intro(void) {
    Sim* s = sim_new(1, 44);
    World* w = s->w;
    ef_place(w, 0, 1);
    WorldAgent* a = &w->agents[0];
    WorldGrave* g = &w->combat.graves[0];
    WorldOffice* o = &w->combat.offices[0];
    WorldGraveLoss loss = {0};
    world_grave_add(w, 0, &loss, 4151, 1, 0, 0);
    world_office_add(w, 0, EF_LOBSTER, 1, 0);
    world_store_revalue(w, 0);
    uint64_t fee = world_grave_fee(g, NULL);
    CHECK("chargeable grave and offerable inventory", fee && w_inv_add(w, 0, EF_RUNE_SCIMITAR, 1));
    uint8_t slot = (uint8_t)inv_slot_of(w, 0, EF_RUNE_SCIMITAR);
    uint32_t rev = a->inv.rev;
    a->cold->death_intro = WORLD_DEATH_INTRO_TOPICS;
    open_office(s);
    g->started_tick = w->tick;
    g->expire_tick = w->tick + WORLD_GRAVE_TICKS;
    uint32_t started = g->started_tick;
    modal(s, 0, WORLD_MODAL_OP_CLOSE, 0, 0);
    modal(s, 0, WE_OFFICE_TRANSFER, 0, 0);
    modal(s, 0, WE_OFFICE_ALL, 0, 0);
    modal(s, 0, WE_OFFICE_OFFER, slot, 0);
    modal(s, 0, WE_OFFICE_INTRO, 3, 0);
    modal(s, 0, WE_OFFICE_INTRO, UINT16_MAX, 0);
    CHECK("only unresolved topics are available", world_death_intro_active(a) && a->cold->death_intro == WORLD_DEATH_INTRO_TOPICS);
    modal(s, 0, WE_OFFICE_INTRO, 2, 0);
    modal(s, 0, WE_OFFICE_INTRO, 2, 0);
    CHECK("duplicate protection acknowledgement leaves both other topics", a->cold->death_intro == 3);
    modal(s, 0, WE_OFFICE_INTRO, 0, 0);
    modal(s, 0, WE_OFFICE_INTRO, 3, 0);
    CHECK("duration still required", a->cold->death_intro == 2);
    modal(s, 0, WE_OFFICE_INTRO, 1, 0);
    modal(s, 0, WE_OFFICE_INTRO, 1, 0);
    CHECK("only explicit leave starts the timer", a->cold->death_intro == WORLD_DEATH_INTRO_LEAVE &&
          g->started_tick == started && g->expire_tick == w->tick + WORLD_GRAVE_TICKS);
    int x = a->p.x, y = a->p.y;
    WorldInput bypass = {.click = WORLD_CLICK_WALK, .tile = osrs_world_pack_tile(x + 1, y, 0), .if_op = WORLD_IF_CLOSE_MODAL,
                         .inv_op = WORLD_INV_DROP, .inv_slot = slot, .held_slot = {slot}, .held_iop = {world_obj_drop_iop(EF_RUNE_SCIMITAR)}};
    IN[0] = bypass;
    step(s);
    CHECK("side close, walk and item actions cannot skip leave", world_death_intro_active(a) && a->inv.rev == rev && a->p.x == x && a->p.y == y);
    IN[0] = bypass;
    IN[0].modal_op = WE_OFFICE_INTRO;
    IN[0].modal_slot = 3;
    step(s);
    CHECK("leaving consumes the input and starts a full timer", !a->cold->death_intro && a->modal == WORLD_MODAL_NONE &&
          a->inv.rev == rev && a->p.x == x && a->p.y == y && g->started_tick == w->tick && g->expire_tick == w->tick + WORLD_GRAVE_TICKS);
    started = g->started_tick;
    open_office(s);
    modal(s, 0, WE_OFFICE_INTRO, 3, 0);
    CHECK("stale leave cannot close ordinary Office, reset time or change losses", a->modal == WORLD_MODAL_OFFICE &&
          g->started_tick == started && g->expire_tick == started + WORLD_GRAVE_TICKS && g->n == 1 && g->obj[0] == 4151 &&
          world_grave_fee(g, NULL) == fee && o->n == 1 && o->obj[0] == EF_LOBSTER && !o->coffer && !w->tally[0].office_fees);
    sim_free(s);
}

static void test_office_flow(void) {
    Sim* s = sim_new(1, 41);
    World* w = s->w;
    ef_place(w, 0, 1);
    WorldOffice* o = &w->combat.offices[0];
    WorldGrave* g = &w->combat.graves[0];
    WorldBank* bank = &w->banks[0];
    const uint16_t whip = 4151;
    world_office_add(w, 0, EF_LOBSTER, 1, 0);
    world_office_add(w, 0, whip, 1, 0);
    WorldGraveLoss loss = {0};
    world_grave_add(w, 0, &loss, EF_BRONZE_BAR, 1, 0, 0);
    g->expire_tick = w->tick + 100;
    world_store_revalue(w, 0);
    uint32_t fee = (uint32_t)world_office_fee(o, NULL);
    CHECK("chargeable Office item", fee > 500);
    o->coffer = 300;
    CHECK("mixed funds", w_inv_add(w, 0, WE_OBJ_COINS, 200) && wb_put(bank, WE_OBJ_COINS, fee - 501) == WB_OK);
    open_office(s);
    CHECK("opening does not collect or transfer", o->n == 2 && g->n == 1 && o->coffer == 300 && !w_inv_count(w, 0, EF_LOBSTER));
    modal(s, 0, WE_OFFICE_TAKE, 1, 0);
    CHECK("one GP short preserves all sources and items", s->e.agents[0].message == WE_MSG_NO_COINS && o->n == 2 &&
          o->coffer == 300 && w_inv_count(w, 0, WE_OBJ_COINS) == 200 && bank->coins_count == fee - 501 && !w_inv_count(w, 0, whip));
    CHECK("top up with change", wb_put(bank, WE_OBJ_COINS, 11) == WB_OK);
    modal(s, 0, WE_OFFICE_TAKE, 1, 0);
    CHECK("take just the chosen item, coffer then inventory then bank", o->n == 1 && o->obj[0] == EF_LOBSTER &&
          w_inv_count(w, 0, whip) == 1 && !o->coffer && !w_inv_count(w, 0, WE_OBJ_COINS) && bank->coins_count == 10 &&
          bank_recount(bank) == bank->value && w->tally[0].office_fees == fee && w->tally[0].coffer_spent == 300);
    modal(s, 0, WE_OFFICE_TAKE, 1, 0);
    CHECK("stale index cannot take another item", o->n == 1 && !w_inv_count(w, 0, EF_LOBSTER));
    modal(s, 0, WE_OFFICE_ALL, 0, 0);
    CHECK("collect stored leaves the grave alone", !o->n && g->n == 1 && w_inv_count(w, 0, EF_LOBSTER) == 1 && w->tally[0].reclaims == 1);
    modal(s, 0, WORLD_MODAL_OP_CLOSE, 0, 0);
    modal(s, 0, WE_OFFICE_TRANSFER, 0, 0);
    CHECK("closed window ignores transfer", w->agents[0].modal == WORLD_MODAL_NONE && g->n == 1 && !w->tally[0].grave_transfers);
    open_office(s);
    modal(s, 0, WE_OFFICE_TRANSFER, 0, 0);
    modal(s, 0, WE_OFFICE_TRANSFER, 0, 0);
    CHECK("only explicit nonempty transfer moves and counts the grave", !g->n && o->n == 1 && o->obj[0] == EF_BRONZE_BAR &&
          !w_inv_count(w, 0, EF_BRONZE_BAR) && w->tally[0].grave_transfers == 1 && !w->tally[0].grave_expiries);
    sim_free(s);
}

static void test_office_offers(void) {
    Sim* s = sim_new(1, 42);
    World* w = s->w;
    ef_place(w, 0, 1);
    WorldOffice* o = &w->combat.offices[0];
    OsrsObjInventory* inv = &w->agents[0].inv;
    uint16_t note = osrs_obj_cert_link(EF_RUNE_SCIMITAR);
    CHECK("individual minimum and wide arithmetic", !we_office_credit(9999) && we_office_credit(10000) == 10500 &&
          we_office_credit(INT32_MAX) == 2100000000u);
    CHECK("mixed inventory", w_inv_add(w, 0, WE_OBJ_COINS, 90000) && w_inv_add(w, 0, EF_AIR_RUNE, 50000) &&
          w_inv_add(w, 0, 13190, 1) && w_inv_add(w, 0, 31181, 1) && w_inv_add(w, 0, 6570, 1) && w_inv_add(w, 0, note, 2));
    uint16_t slot = (uint16_t)inv_slot_of(w, 0, note);
    uint32_t credit = wm_guide_price(wm_item_of_obj(EF_RUNE_SCIMITAR)) * 105 / 100;
    uint32_t rev = inv->rev;
    w_open_modal(w, 0, WORLD_MODAL_BANK);
    modal(s, 0, WE_OFFICE_OFFER, slot, 0);
    CHECK("another window cannot sacrifice", inv->rev == rev && !o->coffer);
    modal(s, 0, WORLD_MODAL_OP_CLOSE, 0, 0);
    open_office(s);
    for (uint16_t k = 0; k < slot; k++) modal(s, 0, WE_OFFICE_OFFER, k, 0);
    modal(s, 0, WE_OFFICE_OFFER, OSRS_INVENTORY_SIZE, 0);
    CHECK("cash, cheap stack, bond, Grid reward, untradeable and invalid slot refused", inv->rev == rev && !o->coffer);
    CHECK("noted item valued per unit", credit && we_office_offer_value(w, 0, slot) == credit);
    we_book_add(&s->e.books[0], EF_RUNE_SCIMITAR, (WmBasis){2, 40000});
    uint64_t wealth = world_econ_available_wealth(&s->e, w, 0);
    modal(s, 0, WE_OFFICE_OFFER, slot, 0);
    step(s);
    CHECK("one unit becomes noncash credit, not a sale", w->combat.has_office && o->coffer == credit && inv->count[slot] == 1 &&
          we_inv_cash(inv) == 90000 && !we_bank_cash(&w->banks[0]) && world_econ_wealth(&s->e, w, 0) < wealth &&
          s->e.books[0].n == 1 && s->e.books[0].rows[0].paid.units == 1 && !w->tally[0].realized_profit);
    o->coffer = INT32_MAX - credit + 1;
    modal(s, 0, WE_OFFICE_OFFER, slot, 0);
    CHECK("overflow refuses the whole unit", o->coffer == INT32_MAX - credit + 1 && inv->count[slot] == 1);
    o->coffer--;
    modal(s, 0, WE_OFFICE_OFFER, slot, 0);
    CHECK("exact limit consumes the last unit", o->coffer == INT32_MAX && inv->obj[slot] == OSRS_OBJ_NONE);
    o->coffer = 0;
    modal(s, 0, WE_OFFICE_OFFER, slot, 0);
    CHECK("repeating the empty slot cannot duplicate credit", !o->coffer && !s->e.books[0].n);
    sim_free(s);
}

static void test_office_overflow_basis(void) {
    Sim* s = sim_new(1, 43);
    World* w = s->w;
    ef_place(w, 0, 1);
    for (int i = 0; i < WORLD_OFFICE_SLOTS; i++) world_office_add(w, 0, EF_LOBSTER, 1, 0);
    WorldGraveLoss loss = {0};
    world_grave_add(w, 0, &loss, EF_RUNE_SCIMITAR, 1, 0, 0);
    w->combat.graves[0].expire_tick = w->tick + 2;
    WeBook* book = &s->e.books[0];
    we_book_add(book, EF_RUNE_SCIMITAR, (WmBasis){1, 20000});
    step(s);
    CHECK("paid grave item retains its basis", book->n == 1);
    steps(s, 2);
    CHECK("expiry loss removes basis even without a bag or bank change",
          !book->n && !w->combat.graves[0].n && w->combat.offices[0].n == WORLD_OFFICE_SLOTS && !w->tally[0].realized_profit);
    sim_free(s);
}

static void test_bank_flow(void) {
    printf("bank flow\n");
    Sim* s = sim_new(2, 11);
    World* w = s->w;
    ef_place(w, 0, 1);
    uint8_t op = 0;
    WorldLoc booth = ge_loc(w, WE_ROLE_BANK, &op);
    CHECK("a GE bank booth is bound", booth.src != WORLD_NONE32);
    WorldInput click = {.tile = booth.tile, .type = booth.def, .click = WORLD_CLICK_LOC, .op = op, .shape_angle = booth.shape_angle};
    click_until_modal(s, 0, click, WORLD_MODAL_BANK, "bank booth op opens the bank in op reach");

    OsrsObjInventory* inv = &w->agents[0].inv;
    WorldBank* b = &s->e.banks[0];
    uint16_t lobster_note = osrs_obj_cert_link(EF_LOBSTER);
    uint32_t rev = b->rev;
    CHECK("zero and oversized credits cannot create a bank slot",
          wb_put(b, lobster_note, 0) == WB_NOTHING && wb_put(b, lobster_note, OSRS_OBJ_STACK_LIMIT + 1) == WB_STACK_FULL &&
          !b->used && b->rev == rev && !b->value);
    osrs_obj_inv_add(inv, lobster_note, 120);
    osrs_obj_inv_add(inv, EF_LOBSTER, 2);
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, lobster_note), WE_AMT_ALL);
    CHECK("noted deposit lands unnoted", wb_count(b, EF_LOBSTER) == 120 && !osrs_obj_inv_count(inv, lobster_note));
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, EF_LOBSTER), WE_AMT_ALL);
    CHECK("deposit joins the existing stack", wb_count(b, EF_LOBSTER) == 122 && b->used == 1);

    int slot = wb_find(b, EF_LOBSTER);
    for (int i = 0; i < 25; i++) osrs_obj_inv_add(inv, EF_BRONZE_BAR, 1);
    modal(s, 0, WE_BANK_WITHDRAW, (uint16_t)slot, WE_AMT_10);
    CHECK("withdraw into a full inventory stops at the free slots", osrs_obj_inv_count(inv, EF_LOBSTER) == 3 && wb_count(b, EF_LOBSTER) == 119);
    ASSERT_INT_EQ("partial withdraw message", s->e.agents[0].message, WE_MSG_INV_FULL);
    modal(s, 0, WE_BANK_DEPOSIT_INV, 0, 0);
    CHECK("deposit inventory empties it", osrs_obj_inv_free_slots(inv) == OSRS_INVENTORY_SIZE);
    modal(s, 0, WE_BANK_NOTE, 0, 1);
    modal(s, 0, WE_BANK_WITHDRAW, (uint16_t)wb_find(b, EF_LOBSTER), WE_AMT_ALL_BUT_ONE);
    CHECK("noted withdraw of all but one", osrs_obj_inv_count(inv, lobster_note) == 121 && wb_count(b, EF_LOBSTER) == 1);

    uint16_t plain = OSRS_OBJ_NONE, nobank = OSRS_OBJ_NONE;
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT && (plain == OSRS_OBJ_NONE || nobank == OSRS_OBJ_NONE); o++) {
        if (OSRS_OBJ_FORM[o] != OSRS_OBJ_FORM_NORMAL) continue;
        if (nobank == OSRS_OBJ_NONE && osrs_obj_has(o, OSRS_OBJ_NO_BANK)) nobank = (uint16_t)o;
        if (plain == OSRS_OBJ_NONE && !osrs_obj_has(o, OSRS_OBJ_STACKABLE) && !osrs_obj_has(o, OSRS_OBJ_NO_BANK) && osrs_obj_cert_link(o) == OSRS_OBJ_NONE &&
            osrs_obj_placeholder_link(o) != OSRS_OBJ_NONE)
            plain = (uint16_t)o;
    }
    wb_put(b, plain, 2);
    modal(s, 0, WE_BANK_WITHDRAW, (uint16_t)wb_find(b, plain), WE_AMT_ALL);
    CHECK("noted withdraw of a non-certable obj comes out unnoted", osrs_obj_inv_count(inv, plain) == 2);
    ASSERT_INT_EQ("non-certable message", s->e.agents[0].message, WE_MSG_NOT_NOTEABLE);
    osrs_obj_inv_add(inv, nobank, 1);
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, nobank), WE_AMT_1);
    CHECK("no-bank obj refused", osrs_obj_inv_count(inv, nobank) == 1 && s->e.agents[0].message == WE_MSG_NO_BANK);

    modal(s, 0, WE_BANK_NOTE, 0, 0);
    slot = wb_find(b, EF_LOBSTER);
    modal(s, 0, WE_BANK_PLACEHOLDER, (uint16_t)slot, 0);
    CHECK("placeholder withdraw leaves the placeholder in the slot", b->obj[slot] == osrs_obj_placeholder_link(EF_LOBSTER) && b->count[slot] == 0);
    rev = b->rev;
    CHECK("an oversized credit cannot consume a placeholder",
          wb_can_deposit(b, lobster_note, UINT32_MAX) == WB_STACK_FULL && wb_put(b, lobster_note, UINT32_MAX) == WB_STACK_FULL &&
          b->obj[slot] == osrs_obj_placeholder_link(EF_LOBSTER) && !b->count[slot] && b->rev == rev);
    osrs_obj_inv_add(inv, EF_LOBSTER, 1);
    uint16_t used = b->used;
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, EF_LOBSTER), WE_AMT_1);
    CHECK("deposit fills its placeholder", b->obj[slot] == EF_LOBSTER && b->count[slot] == 1 && b->used == used);
    modal(s, 0, WE_BANK_ALWAYS_PLACEHOLDER, 0, 1);
    modal(s, 0, WE_BANK_WITHDRAW, (uint16_t)slot, WE_AMT_1);
    CHECK("always-placeholder keeps the slot", b->obj[slot] == osrs_obj_placeholder_link(EF_LOBSTER));
    modal(s, 0, WE_BANK_WITHDRAW, (uint16_t)slot, WE_AMT_1);
    CHECK("withdrawing a placeholder clears it", b->used == used - 1 && wb_find(b, EF_LOBSTER) < 0);
    modal(s, 0, WE_BANK_ALWAYS_PLACEHOLDER, 0, 0);

    uint16_t main_first = b->obj[0];
    modal(s, 0, WE_BANK_TAB, 0, 1);
    osrs_obj_inv_add(inv, EF_STEEL_AXE, 1);
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, EF_STEEL_AXE), WE_AMT_1);
    CHECK("a deposit into tab 1 lands before the main tab", b->obj[0] == EF_STEEL_AXE && b->tab_size[0] == 1 && b->obj[1] == main_first);
    modal(s, 0, WE_BANK_WITHDRAW, 0, WE_AMT_ALL);
    CHECK("emptying tab 1 collapses it", b->tab_size[0] == 0 && b->view_tab == WB_MAIN_TAB && b->obj[0] == main_first);

    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = EF_RUNE_SCIMITAR, w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1, w->agents[0].worn.rev = osrs_rev_next(w->agents[0].worn.rev);
    w->agents[0].c.spec_obj = EF_RUNE_SCIMITAR;
    modal(s, 0, WE_BANK_DEPOSIT_WORN, 0, 0);
    CHECK("deposit worn", w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE && wb_count(b, EF_RUNE_SCIMITAR) == 1);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = EF_RUNE_SCIMITAR, w->agents[0].worn.rev = osrs_rev_next(w->agents[0].worn.rev);
    CHECK("deposit worn turns the special bar off for good", !world_spec_on(&w->agents[0]));
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = OSRS_OBJ_NONE, w->agents[0].worn.rev = osrs_rev_next(w->agents[0].worn.rev);

    wb_put(b, EF_AIR_RUNE, OSRS_OBJ_STACK_LIMIT - 5);
    osrs_obj_inv_add(inv, EF_AIR_RUNE, 10);
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, EF_AIR_RUNE), WE_AMT_ALL);
    CHECK("near-limit deposit tops up to stack limit", osrs_obj_inv_count(inv, EF_AIR_RUNE) == 5 && wb_count(b, EF_AIR_RUNE) == OSRS_OBJ_STACK_LIMIT && s->e.agents[0].message == WE_MSG_STACK_FULL);
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, EF_AIR_RUNE), WE_AMT_ALL);
    CHECK("a full stack refuses further deposit", osrs_obj_inv_count(inv, EF_AIR_RUNE) == 5 && s->e.agents[0].message == WE_MSG_STACK_FULL);
    osrs_obj_inv_clear(inv);
    CHECK("seed a near-full bank stack and two inventory stacks",
          wb_put(b, WE_OBJ_COINS, OSRS_OBJ_STACK_LIMIT - 3) == WB_OK && osrs_obj_inv_add(inv, WE_OBJ_COINS, 7) &&
          osrs_obj_inv_add(inv, lobster_note, 4));
    rev = b->rev;
    CHECK("an exact credit cannot partly consume the remaining space",
          wb_put(b, WE_OBJ_COINS, 7) == WB_STACK_FULL && b->coins_count == OSRS_OBJ_STACK_LIMIT - 3 && b->rev == rev);
    uint32_t moves = w->tally[0].bank_moves;
    modal(s, 0, WE_BANK_DEPOSIT_INV, 0, 0);
    CHECK("bulk deposit tops up, continues with notes and reports the first refusal",
          b->coins_count == OSRS_OBJ_STACK_LIMIT && osrs_obj_inv_count(inv, WE_OBJ_COINS) == 4 &&
          wb_count(b, EF_LOBSTER) == 4 && !osrs_obj_inv_count(inv, lobster_note) &&
          s->e.agents[0].message == WE_MSG_STACK_FULL && w->tally[0].bank_moves == moves + 1);
    rev = b->rev;
    modal(s, 0, WE_BANK_DEPOSIT_INV, 0, 0);
    CHECK("retrying only the refused remainder moves nothing",
          b->rev == rev && osrs_obj_inv_count(inv, WE_OBJ_COINS) == 4 && w->tally[0].bank_moves == moves + 1);
    CHECK("bank value is the sum of count x V", b->value == bank_recount(b));

    for (uint32_t o = 0; o < OSRS_OBJ_COUNT && b->used < WB_CAPACITY; o++)
        if (OSRS_OBJ_FORM[o] == OSRS_OBJ_FORM_NORMAL && !osrs_obj_has(o, OSRS_OBJ_NO_BANK) && wb_find(b, (uint16_t)o) < 0 && o != EF_IRON_ORE)
            wb_put(b, (uint16_t)o, 1);
    ASSERT_INT_EQ("bank space is 900", b->used, 900);
    osrs_obj_inv_add(inv, EF_IRON_ORE, 1);
    modal(s, 0, WE_BANK_DEPOSIT, (uint16_t)inv_slot_of(w, 0, EF_IRON_ORE), WE_AMT_1);
    CHECK("a full bank refuses a new obj", osrs_obj_inv_count(inv, EF_IRON_ORE) == 1 && s->e.agents[0].message == WE_MSG_BANK_FULL);

    IN[0] = (WorldInput){.tile = osrs_world_pack_tile((uint32_t)w->agents[0].p.x + 1, (uint32_t)w->agents[0].p.y, 0), .click = WORLD_CLICK_WALK};
    step(s);
    ASSERT_INT_EQ("a walk click closes the bank", w->agents[0].modal, WORLD_MODAL_NONE);
    modal(s, 0, WE_BANK_DEPOSIT_INV, 0, 0);
    CHECK("bank buttons do nothing with the bank closed", osrs_obj_inv_count(inv, EF_IRON_ORE) == 1);

    uint32_t odo = WORLD_NONE32;
    for (uint32_t i = 0; i < S->npc_spawn_count; i++)
        if (S->npc_spawns[i].npc == 8133) { odo = i; break; }
    CHECK("Odovacar spawn present", odo != WORLD_NONE32);
    osrs_obj_inv_clear(inv);
    world_agent_place(w, 0, 3194, 4568, 0);
    IN[0] = (WorldInput){.handle = odo, .click = WORLD_CLICK_NPC, .op = 3};
    for (int t = 0; t < 10 && s->e.agents[0].message != WE_MSG_NO_COINS; t++) step(s);
    CHECK("Odovacar refuses banking without 100 coins", w->agents[0].modal == WORLD_MODAL_NONE && s->e.agents[0].message == WE_MSG_NO_COINS);
    osrs_obj_inv_add(inv, WE_OBJ_COINS, 250);
    click_until_modal(s, 0, (WorldInput){.handle = odo, .click = WORLD_CLICK_NPC, .op = 3}, WORLD_MODAL_BANK, "Odovacar opens bank for 100 coins");
    CHECK("Odovacar takes 100 coins fee", osrs_obj_inv_count(inv, WE_OBJ_COINS) == 150);
    sim_free(s);
}

static uint32_t shop_line(Sim* s, uint16_t shop, uint16_t obj, WsView* out) {
    WsView lines[WE_SHOP_LINES];
    uint32_t n = ws_view(&s->e.shops, shop, s->w->tick + 1, lines, WE_SHOP_LINES);
    for (uint32_t i = 0; i < n; i++)
        if (lines[i].obj == obj) {
            *out = lines[i];
            return i;
        }
    return WORLD_NONE32;
}

static void test_shop_flow(void) {
    printf("shop flow\n");
    Sim* s = sim_new(1, 12);
    World* w = s->w;
    const WeBinding* bob = ef_shop_binding("Bob's Brilliant Axes.");
    uint8_t op = 0;
    uint32_t npc = npc_near(3230, 3203, WE_ROLE_SHOP, bob->shop, &op);
    CHECK("Bob spawns near Lumbridge", npc != WORLD_NONE32);
    const OsrsWorldNpcSpawn* sp = &S->npc_spawns[npc];
    ef_place_at(w, 0, 1, osrs_world_tile_x(sp->tile) + 2, osrs_world_tile_y(sp->tile));
    OsrsObjInventory* inv = &w->agents[0].inv;
    osrs_obj_inv_add(inv, WE_OBJ_COINS, 5000);
    osrs_obj_inv_add(inv, EF_LOBSTER, 1);
    WorldInput click = {.handle = npc, .click = WORLD_CLICK_NPC, .op = op};
    click_until_modal(s, 0, click, WORLD_MODAL_SHOP, "shopkeeper Trade op opens the shop in op reach");
    ASSERT_INT_EQ("the shop is Bob's", s->e.agents[0].shop, bob->shop);

    WsView before, after;
    uint32_t line = shop_line(s, bob->shop, EF_STEEL_AXE, &before);
    CHECK("Bob sells steel axes", line != WORLD_NONE32 && before.count > 0);
    modal(s, 0, WE_SHOP_BUY, before.obj, WE_AMT_1);
    shop_line(s, bob->shop, EF_STEEL_AXE, &after);
    CHECK("buy 1 pays the shown price and takes one from stock",
        osrs_obj_inv_count(inv, WE_OBJ_COINS) == 5000 - before.buy_price && after.count == before.count - 1 && osrs_obj_inv_count(inv, EF_STEEL_AXE) == 1);
    CHECK("buy 1 is spending, not income", w->tally[0].shop_spent == before.buy_price && !w->tally[0].coins_shop);
    uint32_t coins = osrs_obj_inv_count(inv, WE_OBJ_COINS);
    modal(s, 0, WE_SHOP_SELL, (uint16_t)inv_slot_of(w, 0, EF_STEEL_AXE), WE_AMT_1);
    CHECK("selling it back pays the shown price and restores stock", osrs_obj_inv_count(inv, WE_OBJ_COINS) == coins + after.sell_price);
    CHECK("sell 1 records receipts and the matched round-trip margin",
        w->tally[0].coins_shop == after.sell_price && w->tally[0].realized_profit == (int64_t)after.sell_price - before.buy_price);
    CHECK("a buy-then-sell round trip never profits", osrs_obj_inv_count(inv, WE_OBJ_COINS) <= 5000);
    modal(s, 0, WE_SHOP_SELL, (uint16_t)inv_slot_of(w, 0, EF_LOBSTER), WE_AMT_1);
    CHECK("a specialty shop refuses other objs", osrs_obj_inv_count(inv, EF_LOBSTER) == 1 && s->e.agents[0].message == WE_MSG_SHOP_REFUSES);

    int free_slots = osrs_obj_inv_free_slots(inv);
    for (int i = 0; i < free_slots - 2; i++) osrs_obj_inv_add(inv, EF_BRONZE_BAR, 1);
    shop_line(s, bob->shop, EF_STEEL_AXE, &before);
    modal(s, 0, WE_SHOP_BUY, before.obj, WE_AMT_10);
    shop_line(s, bob->shop, EF_STEEL_AXE, &after);
    uint32_t got = osrs_obj_inv_count(inv, EF_STEEL_AXE);
    CHECK("a batch stops at the free slots", got == (uint32_t)(before.count < 2 ? before.count : 2) && after.count == before.count - (int32_t)got);
    uint32_t r = WS_ROWS[ws_row_of(bob->shop, EF_STEEL_AXE)].restock_ticks;
    int32_t target = WS_ROWS[ws_row_of(bob->shop, EF_STEEL_AXE)].stock;
    steps(s, (int)(r * (uint32_t)(target - after.count + 1)));
    shop_line(s, bob->shop, EF_STEEL_AXE, &after);
    ASSERT_INT_EQ("stock restocks to its default one unit per period", after.count, target);
    osrs_obj_inv_del(inv, WE_OBJ_COINS, osrs_obj_inv_count(inv, WE_OBJ_COINS));
    osrs_obj_inv_del(inv, EF_STEEL_AXE, 2);
    modal(s, 0, WE_SHOP_BUY, before.obj, WE_AMT_1);
    CHECK("no coins, no axe", !osrs_obj_inv_count(inv, EF_STEEL_AXE) && s->e.agents[0].message == WE_MSG_NO_COINS);
    sim_free(s);
}

static void test_trade_flow(void) {
    printf("trade flow\n");
    Sim* s = sim_new(3, 13);
    World* w = s->w;
    ef_place(w, 0, 3);
    OsrsObjInventory *ia = &w->agents[0].inv, *ib = &w->agents[1].inv;
    osrs_obj_inv_add(ia, WE_OBJ_COINS, 1000);
    osrs_obj_inv_add(ib, EF_IRON_ORE, 3);
    uint64_t wealth = world_econ_wealth(&s->e, w, 0) + world_econ_wealth(&s->e, w, 1);

    IN[0] = (WorldInput){.handle = 1, .click = WORLD_CLICK_PLAYER, .op = WE_PLAYER_TRADE_OP};
    for (int t = 0; t < 40 && !(world_set_has(&s->e.agents[1].trade_requests, 0)); t++) step(s);
    CHECK("Trade with sends a request", (world_set_has(&s->e.agents[1].trade_requests, 0)) && w->agents[1].modal == WORLD_MODAL_NONE);
    click_until_modal(s, 1, (WorldInput){.handle = 0, .click = WORLD_CLICK_PLAYER, .op = WE_PLAYER_TRADE_OP}, WORLD_MODAL_TRADE,
                      "trading the requester back opens the trade in op reach");
    CHECK("both sides are in the trade", w->agents[0].modal == WORLD_MODAL_TRADE && s->e.agents[0].trade_partner == 1 && !world_set_has(&s->e.agents[1].trade_requests, 0));

    IN[2] = (WorldInput){.handle = 0, .click = WORLD_CLICK_PLAYER, .op = WE_PLAYER_TRADE_OP};
    for (int t = 0; t < 40 && s->e.agents[2].message != WE_MSG_BUSY; t++) step(s);
    ASSERT_INT_EQ("a third player finds the trader busy", s->e.agents[2].message, WE_MSG_BUSY);

    WtSession* t = &s->e.trades[0];
    modal(s, 0, WE_TRADE_OFFER, (uint16_t)inv_slot_of(w, 0, WE_OBJ_COINS), WE_AMT_1K);
    IN[1] = (WorldInput){.modal_op = WE_TRADE_OFFER, .modal_slot = (uint16_t)inv_slot_of(w, 1, EF_IRON_ORE), .modal_value = WE_AMT_1};
    step(s);
    modal(s, 0, WE_TRADE_ACCEPT, 0, 0);
    CHECK("one accept waits", t->accepted == 1 && t->stage == WT_SCREEN1);
    modal(s, 1, WE_TRADE_OFFER, (uint16_t)inv_slot_of(w, 1, EF_IRON_ORE), WE_AMT_1);
    CHECK("an offer change clears the accepts", t->accepted == 0 && t->n[1] == 2);
    modal(s, 1, WE_TRADE_REMOVE, 1, WE_AMT_1);
    CHECK("remove puts the unit back", t->n[1] == 1 && osrs_obj_inv_count(ib, EF_IRON_ORE) == 2);
    CHECK("offers count in wealth", world_econ_wealth(&s->e, w, 0) + world_econ_wealth(&s->e, w, 1) == wealth);
    IN[0] = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
    IN[1] = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
    step(s);
    ASSERT_INT_EQ("both accepts move to screen 2", t->stage, WT_SCREEN2);
    IN[0] = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
    IN[1] = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
    step(s);
    CHECK("both accepts on screen 2 swap", osrs_obj_inv_count(ia, EF_IRON_ORE) == 1 && osrs_obj_inv_count(ib, WE_OBJ_COINS) == 1000 &&
        !osrs_obj_inv_count(ia, WE_OBJ_COINS) && w->agents[0].modal == WORLD_MODAL_NONE && w->agents[1].modal == WORLD_MODAL_NONE);
    CHECK("trade conserves wealth", world_econ_wealth(&s->e, w, 0) + world_econ_wealth(&s->e, w, 1) == wealth);

    WorldTarget tg = {.kind = WORLD_TARGET_PLAYER, .op = WE_PLAYER_TRADE_OP, .handle = 1};
    world_econ_script(&s->e, w, 0, WE_SCRIPT_TRADE, &tg);
    tg.handle = 0;
    world_econ_script(&s->e, w, 1, WE_SCRIPT_TRADE, &tg);
    modal(s, 1, WE_TRADE_OFFER, (uint16_t)inv_slot_of(w, 1, WE_OBJ_COINS), WE_AMT_ALL);
    IN[0] = (WorldInput){.tile = osrs_world_pack_tile((uint32_t)w->agents[0].p.x, (uint32_t)w->agents[0].p.y + 1, 0), .click = WORLD_CLICK_WALK};
    step(s);
    CHECK("walking away cancels the trade and returns the offer", w->agents[1].modal == WORLD_MODAL_NONE && osrs_obj_inv_count(ib, WE_OBJ_COINS) == 1000 &&
        s->e.agents[1].trade_partner == WORLD_NO_AGENT);

    tg.handle = 1;
    world_econ_script(&s->e, w, 0, WE_SCRIPT_TRADE, &tg);
    tg.handle = 0;
    world_econ_script(&s->e, w, 1, WE_SCRIPT_TRADE, &tg);
    while (osrs_obj_inv_free_slots(ib)) osrs_obj_inv_add(ib, EF_STEEL_AXE, 1);
    osrs_obj_inv_add(ia, EF_BRONZE_BAR, 1);
    modal(s, 0, WE_TRADE_OFFER, (uint16_t)inv_slot_of(w, 0, EF_BRONZE_BAR), WE_AMT_1);
    IN[0] = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
    IN[1] = (WorldInput){.modal_op = WE_TRADE_ACCEPT};
    step(s);
    CHECK("no room for the partner's offer stays on screen 1", t->stage == WT_SCREEN1 && s->e.agents[1].message == WE_MSG_TRADE_NO_SPACE);
    modal(s, 1, WE_TRADE_DECLINE, 0, 0);
    CHECK("decline returns the offers and closes both", osrs_obj_inv_count(ia, EF_BRONZE_BAR) == 1 && w->agents[0].modal == WORLD_MODAL_NONE);

    tg.handle = 0;
    world_econ_script(&s->e, w, 2, WE_SCRIPT_TRADE, &tg);
    tg.handle = 1;
    world_econ_script(&s->e, w, 0, WE_SCRIPT_TRADE, &tg);
    tg.handle = 0;
    world_econ_script(&s->e, w, 1, WE_SCRIPT_TRADE, &tg);
    modal(s, 0, WE_TRADE_OFFER, (uint16_t)inv_slot_of(w, 0, EF_BRONZE_BAR), WE_AMT_1);
    click_until_modal(s, 0, (WorldInput){.handle = 2, .click = WORLD_CLICK_PLAYER, .op = WE_PLAYER_TRADE_OP}, WORLD_MODAL_TRADE,
                      "trading a requester from inside a trade reaches it");
    CHECK("trading a requester from inside a trade declines the old one first",
          s->e.agents[0].trade_partner == 2 && s->e.agents[1].trade_partner == WORLD_NO_AGENT && osrs_obj_inv_count(ia, EF_BRONZE_BAR) == 1 &&
              w->agents[1].modal == WORLD_MODAL_NONE);
    modal(s, 2, WE_TRADE_DECLINE, 0, 0);
    CHECK("the new trade declines cleanly", s->e.agents[0].trade_partner == WORLD_NO_AGENT && s->e.agents[2].trade_partner == WORLD_NO_AGENT);
    sim_free(s);
}

/* An action that closes the trade and fills the inventory in the same tick: the close declines the trade first (Void TradeRequest
   interfaceClosed, Alter onInterfaceClose), so the offer is back before the action runs and nothing is lost or duplicated. */
static void test_trade_close_then_fill(void) {
    printf("trade close then fill\n");
    Sim* s = sim_new(2, 17);
    World* w = s->w;
    ef_place(w, 0, 2);
    OsrsObjInventory* ia = &w->agents[0].inv;
    while (osrs_obj_inv_free_slots(ia) > 1) osrs_obj_inv_add(ia, EF_STEEL_AXE, 1);
    osrs_obj_inv_add(ia, EF_BRONZE_BAR, 1);
    w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] = EF_RUNE_SCIMITAR, w->agents[0].worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1, w->agents[0].worn.rev = osrs_rev_next(w->agents[0].worn.rev);
    WorldTarget tg = {.kind = WORLD_TARGET_PLAYER, .op = WE_PLAYER_TRADE_OP, .handle = 1};
    world_econ_script(&s->e, w, 0, WE_SCRIPT_TRADE, &tg);
    tg.handle = 0;
    world_econ_script(&s->e, w, 1, WE_SCRIPT_TRADE, &tg);
    modal(s, 0, WE_TRADE_OFFER, (uint16_t)inv_slot_of(w, 0, EF_BRONZE_BAR), WE_AMT_1);
    CHECK("the offer frees the only slot", osrs_obj_inv_free_slots(ia) == 1 && s->e.trades[0].n[0] == 1);
    IN[0] = (WorldInput){.worn = 1 + OSRS_WEARPOS_RIGHT_HAND};
    step(s);
    CHECK("unequipping in a trade declines it before the worn item moves", s->e.agents[0].trade_partner == WORLD_NO_AGENT &&
          s->e.agents[1].trade_partner == WORLD_NO_AGENT && w->agents[1].modal == WORLD_MODAL_NONE && osrs_obj_inv_count(ia, EF_BRONZE_BAR) == 1 &&
          w->agents[0].worn.obj[OSRS_WEARPOS_RIGHT_HAND] == EF_RUNE_SCIMITAR && !osrs_obj_inv_free_slots(ia));
    sim_free(s);
}

static void ge_offer(Sim* s, uint32_t agent, int buy, uint16_t obj, uint32_t qty, uint32_t price) {
    if (buy) {
        modal(s, agent, WE_GE_OPEN_BUY, 0, 0);
        modal(s, agent, WE_GE_SEARCH, 0, obj);
    } else {
        int slot = inv_slot_of(s->w, agent, obj);
        if (slot < 0) slot = inv_slot_of(s->w, agent, osrs_obj_cert_link(obj));
        modal(s, agent, WE_GE_OPEN_SELL, (uint16_t)slot, 0);
    }
    modal(s, agent, WE_GE_QTY, 0, qty);
    modal(s, agent, WE_GE_PRICE, 0, price);
    IN[agent] = (WorldInput){.modal_op = WE_GE_CONFIRM};
}

static void test_ge_flow(void) {
    printf("ge flow\n");
    Sim* s = sim_new(2, 14);
    World* w = s->w;
    ef_place(w, 0, 2);
    uint8_t op = 0;
    uint32_t clerk = npc_near(EF_GE_X, EF_GE_Y, WE_ROLE_EXCHANGE, 0, &op);
    CHECK("a GE clerk spawns at the GE", clerk != WORLD_NONE32);
    click_until_modal(s, 0, (WorldInput){.handle = clerk, .click = WORLD_CLICK_NPC, .op = op}, WORLD_MODAL_GE, "clerk Exchange opens the GE in op reach");
    WorldTarget none = WORLD_NO_TARGET;
    world_econ_script(&s->e, w, 1, WE_SCRIPT_EXCHANGE, &none);

    uint16_t item = wm_item_of_obj(EF_IRON_ORE);
    uint16_t note = osrs_obj_cert_link(EF_IRON_ORE);
    OsrsObjInventory* inv = &w->agents[0].inv;
    OsrsObjInventory* peer = &w->agents[1].inv;
    WorldBank* b = &s->e.banks[0];
    const WmSlot* sl = wm_slot(&s->e.ge, 0, 0);
    const WmSlot* other = wm_slot(&s->e.ge, 1, 0);
    osrs_obj_inv_add(inv, WE_OBJ_COINS, 5);
    wb_put(b, WE_OBJ_COINS, 1000);
    osrs_obj_inv_add(peer, WE_OBJ_COINS, 10000);
    osrs_obj_inv_add(peer, EF_IRON_ORE, 2);
    ge_offer(s, 1, 0, EF_IRON_ORE, 2, 149);
    steps(s, 2);
    CHECK("a resting sell locks the ore but sets no guide price",
        !osrs_obj_inv_count(peer, EF_IRON_ORE) && other->state == WM_SLOT_SELL && !other->done && !we_ge_default_price(s->m, item));

    ge_offer(s, 0, 1, EF_IRON_ORE, 2, 159);
    step(s);
    CHECK("buy escrow comes from the inventory first, then the bank",
        !osrs_obj_inv_count(inv, WE_OBJ_COINS) && wb_count(b, WE_OBJ_COINS) == 1000 - (2 * 159 - 5) && sl->state == WM_SLOT_BUY && sl->done == 0);
    step(s);
    CHECK("the resting ask fills on the next tick, refunding the difference",
        sl->done == 2 && sl->collect_items == 2 && sl->collect_coins == 20 && we_ge_default_price(s->m, item) == 149);
    CHECK("tax floors per item, not per order", other->done == 2 && other->collect_coins == 294 && w->tally[1].ge_tax == 4);
    modal(s, 0, WE_GE_COLLECT, 0, WE_COLLECT_NOTES);
    modal(s, 1, WE_GE_COLLECT_ALL, 0, WE_COLLECT_ITEMS);
    CHECK("Collect-note pays noted items and the refund", osrs_obj_inv_count(inv, note) == 2 &&
        osrs_obj_inv_count(inv, WE_OBJ_COINS) == 20 && sl->state == WM_SLOT_EMPTY && osrs_obj_inv_count(peer, WE_OBJ_COINS) == 10294);

    ge_offer(s, 1, 1, EF_IRON_ORE, 2, 199);
    step(s);
    CHECK("an open bid does not replace the last sale", we_ge_default_price(s->m, item) == 149);
    ge_offer(s, 0, 0, EF_IRON_ORE, 2, 150);
    step(s);
    CHECK("a sell takes the noted items as escrow", !osrs_obj_inv_count(inv, note));
    step(s);
    CHECK("the resting bid sets the new price and the seller pays the fee",
        sl->done == 2 && sl->collect_coins == 392 && other->collect_items == 2 && !other->collect_coins &&
        we_ge_default_price(s->m, item) == 199 && w->tally[0].ge_tax == 6 && w->tally[0].realized_profit == 392 - 2 * 149);
    uint32_t bank_before = wb_count(b, WE_OBJ_COINS);
    modal(s, 0, WE_GE_COLLECT, 0, WE_COLLECT_BANK);
    modal(s, 1, WE_GE_COLLECT_ALL, 0, WE_COLLECT_ITEMS);
    CHECK("collect to bank and collect unnoted ore", sl->state == WM_SLOT_EMPTY && wb_count(b, WE_OBJ_COINS) == bank_before + 392 &&
        osrs_obj_inv_count(inv, WE_OBJ_COINS) == 20 && osrs_obj_inv_count(peer, EF_IRON_ORE) == 2);

    osrs_obj_inv_add(inv, WE_OBJ_COINS, 100);
    ge_offer(s, 0, 1, EF_IRON_ORE, 100, 1);
    step(s);
    modal(s, 0, WE_GE_ABORT, 0, 0);
    CHECK("abort moves the unfilled escrow to collect at once", sl->qty == sl->done && sl->collect_coins == 100);
    modal(s, 0, WE_GE_COLLECT, 0, WE_COLLECT_ITEMS);

    osrs_obj_inv_del(inv, WE_OBJ_COINS, osrs_obj_inv_count(inv, WE_OBJ_COINS));
    osrs_obj_inv_add(inv, WE_OBJ_COINS, OSRS_OBJ_STACK_LIMIT - 2000);
    osrs_obj_inv_add(inv, note, 50);
    ge_offer(s, 0, 0, EF_IRON_ORE, 50, 149);
    step(s);
    ge_offer(s, 1, 1, EF_IRON_ORE, 50, 150);
    steps(s, 2);
    uint64_t proceeds = sl->collect_coins;
    CHECK("the sale is large enough to pass max cash", proceeds == 50 * 147 && sl->done == 50 && other->collect_items == 50);
    uint64_t cash = we_inv_cash(inv);
    modal(s, 0, WE_GE_COLLECT, 0, WE_COLLECT_ITEMS);
    CHECK("cash past max coins pays out in platinum tokens", osrs_obj_inv_count(inv, WE_OBJ_PLATINUM) == proceeds / 1000 &&
        we_inv_cash(inv) == cash + proceeds && osrs_obj_inv_count(inv, WE_OBJ_COINS) <= OSRS_OBJ_STACK_LIMIT);
    sim_free(s);
}

/* A buy paid with a broken platinum token whose change fits neither the full inventory nor the full coinless bank is refused. */
static void test_ge_change_room(void) {
    printf("ge change room\n");
    Sim* s = sim_new(1, 15);
    World* w = s->w;
    ef_place(w, 0, 1);
    WorldTarget none = WORLD_NO_TARGET;
    world_econ_script(&s->e, w, 0, WE_SCRIPT_EXCHANGE, &none);
    OsrsObjInventory* inv = &w->agents[0].inv;
    WorldBank* b = &s->e.banks[0];
    osrs_obj_inv_add(inv, WE_OBJ_PLATINUM, 5);
    while (osrs_obj_inv_free_slots(inv)) osrs_obj_inv_add(inv, EF_LOBSTER, 1);
    for (uint32_t o = 0; o < OSRS_OBJ_COUNT && b->used < WB_CAPACITY; o++)
        if (OSRS_OBJ_FORM[o] == OSRS_OBJ_FORM_NORMAL && !osrs_obj_has(o, OSRS_OBJ_NO_BANK) && !we_cash_obj((uint16_t)o) && wb_find(b, (uint16_t)o) < 0)
            wb_put(b, (uint16_t)o, 1);
    OsrsObjInventory inv0 = *inv;
    uint64_t bank_value = b->value;
    ge_offer(s, 0, 1, EF_LOBSTER, 1, 150);
    step(s);
    CHECK("a buy whose token change has no room is refused", wm_slot(&s->e.ge, 0, 0)->state == WM_SLOT_EMPTY && !memcmp(&inv0, inv, sizeof(inv0)) &&
        b->value == bank_value && s->e.agents[0].message == WE_MSG_INV_FULL);
    wb_take(b, b->used - 1, 1, 0);
    IN[0] = (WorldInput){.modal_op = WE_GE_CONFIRM};
    step(s);
    CHECK("with a free bank slot the change is banked", wm_slot(&s->e.ge, 0, 0)->state == WM_SLOT_BUY && osrs_obj_inv_count(inv, WE_OBJ_PLATINUM) == 4 &&
        wb_count(b, WE_OBJ_COINS) == 850);
    sim_free(s);
}

/* Every plane-0 spawn of a banker, GE clerk or shopkeeper: an agent on a free tile 3 to 7 tiles away in line of sight of the spawn
   (up to four sides; 2 or 1 away when the room is smaller) clicks the bound Bank, Exchange or Trade op and waits 40 ticks for the modal.
   Clerks must all serve, the spawns no side reached must be exactly the pinned list. The agent is maxed in combat so no
   aggressive NPC (Ape Atoll monkeys) hunts it while it waits (wiki Aggressiveness: twice its level). */
static void test_reachability_census(void) {
    printf("reachability census\n");
    Sim* s = sim_new(1, 16);
    World* w = s->w;
    for (int k = OSRS_SKILL_ATTACK; k <= OSRS_SKILL_MAGIC; k++) world_skill_set_level(&w->agents[0].p, (OsrsSkill)k, 99);
    osrs_obj_inv_add(&w->agents[0].inv, WE_OBJ_COINS, 10000);
    static const uint8_t roles[3] = {WE_ROLE_BANK, WE_ROLE_EXCHANGE, WE_ROLE_SHOP};
    static const uint8_t modals[3] = {WORLD_MODAL_BANK, WORLD_MODAL_GE, WORLD_MODAL_SHOP};
    static const char* const names[3] = {"banker", "clerk", "shop"};
    int tried[3] = {0}, opened[3] = {0}, unserved = 0, unserved_known = 0;
    FILE* f = fopen("ocean/osrs/tools/world_econ/unserved_spawns.tsv", "rb");
    if (!f) world_abort("census: cannot read ocean/osrs/tools/world_econ/unserved_spawns.tsv (run from the repo root)");
    char* pin = (char*)calloc(1 << 16, 1);
    pin[0] = '\n';
    size_t got = fread(pin + 1, 1, (1 << 16) - 2, f);
    fclose(f);
    if (got == (1 << 16) - 2) world_abort("census: unserved_spawns.tsv too large");
    for (uint32_t i = 0; i < S->npc_spawn_count; i++) {
        const OsrsWorldNpcSpawn* sp = &S->npc_spawns[i];
        if (osrs_world_tile_plane(sp->tile)) continue;
        int kind = -1;
        uint8_t op = 0;
        for (int k = 0; k < 3 && kind < 0; k++)
            for (uint8_t o = 1; o <= 5; o++) {
                const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, sp->npc, o);
                if (b && b->role == roles[k]) kind = k, op = o;
            }
        if (kind < 0) continue;
        int sx = (int)osrs_world_tile_x(sp->tile), sy = (int)osrs_world_tile_y(sp->tile), cand[4][2], n_cand = 0, filled[4] = {0};
        static const int rings[7] = {3, 4, 5, 6, 7, 2, 1};
        for (int ri = 0; ri < 7 && n_cand < (ri < 5 ? 4 : 1); ri++)
            for (int r = rings[ri], dx = -r; dx <= r; dx++)
                for (int dy = -r; dy <= r; dy++) {
                    if (dx > -r && dx < r && dy > -r && dy < r) continue;
                    uint32_t x = (uint32_t)(sx + dx), y = (uint32_t)(sy + dy);
                    if (!world_step_mask(w, x, y, 0) || (world_flags(w, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED) ||
                        !world_line_of_sight(w, 0, (int)x, (int)y, sx, sy, 1, 1))
                        continue;
                    int side = dx == r ? 0 : dx == -r ? 1 : dy == r ? 2 : 3;
                    if (filled[side]) continue;
                    filled[side] = 1, cand[n_cand][0] = (int)x, cand[n_cand][1] = (int)y, n_cand++;
                }
        int ok = 0;
        for (int c = 0; c < n_cand && !ok; c++) {
            if (w->agents[0].modal != WORLD_MODAL_NONE) w_close_modal(w, 0);
            world_agent_place(w, 0, (uint32_t)cand[c][0], (uint32_t)cand[c][1], 0);
            IN[0] = (WorldInput){.handle = i, .click = WORLD_CLICK_NPC, .op = op};
            for (int t = 0; t < 40 && !ok; t++) {
                step(s);
                ok = w->agents[0].modal == modals[kind];
            }
        }
        tried[kind]++, opened[kind] += ok;
        char head[96];
        snprintf(head, sizeof(head), "\n%s\t%u\t%d\t%d\t", names[kind], sp->npc, sx, sy);
        if (ok && strstr(pin, head)) printf("  served, still in unserved_spawns.tsv:%s\n", head);
        if (ok) continue;
        const WorldNpc* n = &w->npcs[i];
        int in_sight = 0;
        for (int dx = -2; dx <= n->size + 1; dx++)
            for (int dy = -2; dy <= n->size + 1; dy++) {
                uint32_t x = (uint32_t)(n->x + dx), y = (uint32_t)(n->y + dy);
                if ((dx >= 0 && dx < n->size && dy >= 0 && dy < n->size) || !world_step_mask(w, x, y, 0) || (world_flags(w, x, y, 0) & OSRS_WORLD_FLOOR_BLOCKED)) continue;
                in_sight += world_line_of_sight(w, 0, (int)x, (int)y, n->x, n->y, n->size, n->size);
            }
        char line[160];
        snprintf(line, sizeof(line), "\n%s\t%u\t%d\t%d\t%s\n", names[kind], sp->npc, sx, sy, in_sight ? "route never brings the agent into serving range" : "no walkable tile within 2 in line of sight");
        int known = strstr(pin, line) != NULL;
        unserved++, unserved_known += known;
        if (!known) printf("  unserved, not in unserved_spawns.tsv:%s", line);
    }
    int pinned = 0;
    for (const char* c = pin; *c; c++) pinned += *c == '\n' && c[1] && c[1] != '#';
    printf("  bankers %d/%d, clerks %d/%d, shopkeepers %d/%d serve; %d unserved, %d pinned\n", opened[0], tried[0], opened[1], tried[1], opened[2], tried[2],
           unserved, pinned);
    CHECK("the unserved economy spawns are exactly ocean/osrs/tools/world_econ/unserved_spawns.tsv", unserved == unserved_known && unserved == pinned);
    CHECK("every plane-0 GE clerk serves", tried[1] >= 4 && opened[1] == tried[1]);
    CHECK("the census saw the bankers and shopkeepers", tried[0] > 100 && tried[2] > 300);
    free(pin);
    sim_free(s);
}

/* ---- conservation over random streams ---- */

typedef struct {
    int64_t cash;
    int64_t* units;
} Tally;

static void tally_add(Tally* t, uint16_t obj, int64_t n) {
    if (obj == OSRS_OBJ_NONE || !n) return;
    if (obj == WE_OBJ_COINS) t->cash += n;
    else if (obj == WE_OBJ_PLATINUM) t->cash += n * WE_PLATINUM_COINS;
    else if (osrs_obj_form(obj) != OSRS_OBJ_FORM_PLACEHOLDER) t->units[osrs_obj_uncert(obj)] += n;
}

/* Every coin and unit players own, including escrow, plus the tax removed on sales. */
static void tally(const Sim* s, Tally* t) {
    t->cash = 0;
    memset(t->units, 0, sizeof(int64_t) * OSRS_OBJ_COUNT);
    const World* w = s->w;
    const WorldEcon* e = &s->e;
    for (uint32_t a = 0; a < w->agent_count; a++) {
        t->cash += (int64_t)w->tally[a].ge_tax;
        for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) tally_add(t, w->agents[a].inv.obj[i], w->agents[a].inv.count[i]);
        for (int i = 0; i < OSRS_WORN_SLOTS; i++) tally_add(t, w->agents[a].worn.obj[i], w->agents[a].worn.count[i]);
        for (int i = 0; i < e->banks[a].used; i++) tally_add(t, e->banks[a].obj[i], e->banks[a].count[i]);
        for (uint32_t k = 0; k < WM_SLOTS; k++) {
            const WmSlot* sl = &e->ge.slots[a * WM_SLOTS + k];
            if (sl->state == WM_SLOT_EMPTY) continue;
            uint16_t obj = WM_ITEMS[sl->item].obj;
            t->cash += (int64_t)sl->collect_coins;
            tally_add(t, obj, sl->collect_items);
            if (sl->state == WM_SLOT_BUY) t->cash += (int64_t)sl->price * (sl->qty - sl->done);
            else tally_add(t, obj, sl->qty - sl->done);
        }
        if (e->agents[a].trade_partner != WORLD_NO_AGENT && a < e->agents[a].trade_partner)
            for (int side = 0; side < 2; side++)
                for (int i = 0; i < e->trades[a].n[side]; i++) tally_add(t, e->trades[a].offer[side][i].obj, e->trades[a].offer[side][i].qty);
    }
}

static int tally_equal(const Tally* a, const Tally* b) {
    return a->cash == b->cash && !memcmp(a->units, b->units, sizeof(int64_t) * OSRS_OBJ_COUNT);
}

static uint64_t total_wealth(Sim* s) {
    uint64_t v = 0;
    for (uint32_t a = 0; a < s->w->agent_count; a++) v += world_econ_wealth(&s->e, s->w, a);
    return v;
}

static Sim* stream_sim(uint32_t agents, uint64_t seed) {
    Sim* s = sim_new(agents, seed);
    ef_place(s->w, 0, agents);
    for (uint32_t a = 0; a < agents; a++) ef_endow(s->w, &s->e, a, seed);
    return s;
}

static void stream_tick(Sim* s, uint32_t kinds, const WeBinding* shop) {
    world_econ_tick_begin(&s->e);
    ef_policy(s->w, &s->e, shop, kinds, 4, IN);
    world_step(s->w, SC, IN);
    world_econ_tick_end(&s->e, s->w);
}

static void test_conservation(void) {
    printf("conservation\n");
    Tally t0 = {0, calloc(OSRS_OBJ_COUNT, sizeof(int64_t))}, t1 = {0, calloc(OSRS_OBJ_COUNT, sizeof(int64_t))};

    Sim* s = stream_sim(16, 21);
    uint64_t w0 = total_wealth(s);
    tally(s, &t0);
    int wealth_ok = 1, units_ok = 1, trades = 0, banked = 0;
    for (int tick = 0; tick < 3000; tick++) {
        stream_tick(s, EF_BANK | EF_TRADE, NULL);
        wealth_ok &= total_wealth(s) == w0;
        tally(s, &t1);
        units_ok &= tally_equal(&t0, &t1);
        for (uint32_t a = 0; a < 16; a++) trades += s->w->agents[a].modal == WORLD_MODAL_TRADE, banked += s->e.banks[a].used > 4;
        for (uint32_t a = 0; a < 16; a++) wealth_ok &= s->e.banks[a].value == bank_recount(&s->e.banks[a]);
    }
    CHECK("bank and trade streams conserve every coin and unit", units_ok);
    CHECK("bank and trade streams conserve total wealth exactly", wealth_ok);
    CHECK("the bank and trade stream exercised trades and banks", trades > 1000 && banked > 1000);
    sim_free(s);

    s = stream_sim(16, 22);
    tally(s, &t0);
    units_ok = 1;
    int retired_ok = 1;
    uint64_t placed = 0;
    for (int tick = 0; tick < 3000; tick++) {
        stream_tick(s, EF_BANK | EF_TRADE | EF_GE, NULL);
        world_econ_tick_begin(&s->e);
        if (tick % 250 == 249) {
            uint32_t a = (uint32_t)(tick / 250) % 16;
            world_econ_agent_retire(&s->e, s->w, a);
            for (uint32_t k = 0; k < WM_SLOTS; k++) retired_ok &= s->e.ge.slots[a * WM_SLOTS + k].state == WM_SLOT_EMPTY;
            retired_ok &= s->e.agents[a].trade_partner == WORLD_NO_AGENT && s->w->agents[a].modal == WORLD_MODAL_NONE;
        }
        tally(s, &t1);
        units_ok &= tally_equal(&t0, &t1);
        for (uint32_t k = 0; k < 16 * WM_SLOTS; k++) placed += s->e.ge.slots[k].state != WM_SLOT_EMPTY;
    }
    CHECK("retirement empties the GE slots into the bank and leaves no trade or modal", retired_ok);
    uint64_t bought = 0, sold = 0, spent = 0, proceeds = 0, tax = 0;
    for (uint32_t a = 0; a < s->w->agent_count; a++) {
        const WorldTally* y = &s->w->tally[a];
        bought += y->ge_units_bought;
        sold += y->ge_units_sold;
        spent += y->ge_spent;
        proceeds += y->ge_proceeds;
        tax += y->ge_tax;
    }
    CHECK("GE streams conserve coins including tax and every item", units_ok);
    CHECK("every purchase matches a player sale net of tax", bought == sold && spent == proceeds + tax);
    CHECK("the GE stream exercised taxable trades and open orders", bought > 0 && tax > 0 && placed > 1000);
    printf("  GE stream: %llu units sold, %llu tax coins\n", (unsigned long long)sold, (unsigned long long)tax);
    sim_free(s);

    s = stream_sim(8, 23);
    const WeBinding* shop = ef_shop_binding("Lumbridge General Store");
    int shop_ok = 1, deals = 0;
    for (int tick = 0; tick < 3000; tick++) {
        WsView before[WE_SHOP_LINES], after[WE_SHOP_LINES];
        uint32_t nb = ws_view(&s->e.shops, shop->shop, s->w->tick + 1, before, WE_SHOP_LINES);
        tally(s, &t0);
        stream_tick(s, EF_SHOP | EF_BANK, shop);
        uint32_t na = ws_view(&s->e.shops, shop->shop, s->w->tick, after, WE_SHOP_LINES);
        tally(s, &t1);
        for (uint32_t i = 0; i < nb; i++) t0.units[before[i].obj] += before[i].count;
        for (uint32_t i = 0; i < na; i++) t1.units[after[i].obj] += after[i].count;
        t0.cash = t1.cash = 0;
        int same = tally_equal(&t0, &t1);
        shop_ok &= same;
        deals += na != nb || memcmp(before, after, sizeof(WsView) * na);
    }
    CHECK("shop streams move units between agents and stock one for one", shop_ok);
    CHECK("the shop stream traded", deals > 100);
    sim_free(s);
    free(t0.units), free(t1.units);
}

static void test_determinism(void) {
    printf("determinism\n");
    uint64_t h[2], g[2];
    for (int run = 0; run < 2; run++) {
        Sim* s = stream_sim(16, 31);
        for (int tick = 0; tick < 1500; tick++) stream_tick(s, EF_BANK | EF_TRADE | EF_GE, NULL);
        h[run] = world_econ_hash(&s->e) ^ world_hash(s->w);
        sim_free(s);
    }
    CHECK("same seed, same economy", h[0] == h[1]);

    for (int order = 0; order < 2; order++) {
        WorldMarket* m = wm_market_create(2, 8, 41);
        World* w[2];
        WorldEcon* e = calloc(2, sizeof(WorldEcon));
        for (int i = 0; i < 2; i++) {
            w[i] = world_create(S, 50 + (uint64_t)i, 8);
            world_econ_init(&e[i], w[i], m, (uint32_t)i, 512);
            w[i]->econ = &e[i];
            ef_place(w[i], 0, 8);
            for (uint32_t a = 0; a < 8; a++) ef_endow(w[i], &e[i], a, 60 + (uint64_t)i);
        }
        WorldInput in[2][WORLD_MAX_AGENTS];
        for (int tick = 0; tick < 1500; tick++) {
            for (int k = 0; k < 2; k++) {
                int i = order ? 1 - k : k;
                world_econ_tick_begin(&e[i]);
                ef_policy(w[i], &e[i], NULL, EF_BANK | EF_TRADE | EF_GE, 4, in[i]);
                world_step(w[i], SC, in[i]);
            }
            for (int k = 0; k < 2; k++) {
                int i = order ? 1 - k : k;
                world_econ_tick_end(&e[i], w[i]);
            }
        }
        for (int i = 0; i < 2; i++) world_econ_tick_begin(&e[i]);
        g[order] = world_econ_hash(&e[0]) ^ (world_econ_hash(&e[1]) * 3);
        for (uint16_t item = 0; item < WM_ITEM_COUNT; item++) g[order] = wm_mix(g[order] ^ m->flow[item].last_price);
        for (int i = 0; i < 2; i++) world_econ_free(&e[i]), world_destroy(w[i]);
        free(e);
        wm_market_free(m);
    }
    CHECK("world order inside a buffer does not change the shared market", g[0] == g[1]);
}

static void test_mega_2048_shared_ge_and_trade(void) {
    printf("mega 2048 shared global GE & high-ID P2P trade\n");
    const uint32_t N = WORLD_MEGA_MAX_AGENTS;
    WorldMarket* m = wm_market_create(2, N, 777);
    World* w[2];
    WorldEcon* e = (WorldEcon*)calloc(2, sizeof(WorldEcon));
    WorldInput* in = (WorldInput*)calloc(N, sizeof(WorldInput));
    for (int i = 0; i < 2; i++) {
        w[i] = world_create(S, 100 + (uint64_t)i, N);
        world_econ_init(&e[i], w[i], m, (uint32_t)i, 1024);
        w[i]->econ = &e[i];
    }
    uint16_t obj = EF_IRON_ORE;
    uint16_t item = wm_item_of_obj(obj);
    uint32_t price = 199;
    uint32_t buyer = 1999, seller = 1998;
    world_agent_place(w[0], buyer, 3164, 3487, 0);
    world_agent_place(w[1], seller, 3164, 3487, 0);
    osrs_obj_inv_add(&w[0]->agents[buyer].inv, WE_OBJ_COINS, price * 5);
    osrs_obj_inv_add(&w[1]->agents[seller].inv, obj, 5);

    /* World 0 bids above the price that world 1 will accept next tick. */
    w_open_modal(w[0], buyer, WORLD_MODAL_GE);
    we_ge_op(&e[0], w[0], buyer, &(WeButton){WE_GE_OPEN_BUY, 0, 0});
    we_ge_op(&e[0], w[0], buyer, &(WeButton){WE_GE_SEARCH, 0, obj});
    we_ge_op(&e[0], w[0], buyer, &(WeButton){WE_GE_QTY, 0, 5});
    we_ge_op(&e[0], w[0], buyer, &(WeButton){WE_GE_PRICE, 0, price});
    we_ge_op(&e[0], w[0], buyer, &(WeButton){WE_GE_CONFIRM, 0, 0});

    /* Tick 1: only World 0 has submitted -> 1 active resting offer in global market. */
    for (int i = 0; i < 2; i++) { world_econ_tick_begin(&e[i]); world_step(w[i], SC, in); }
    for (int i = 0; i < 2; i++) world_econ_tick_end(&e[i], w[i]);
    CHECK("world 0's bid rests without publishing a price", wm_active_offer_count(m) == 1 && !we_ge_default_price(m, item));

    /* Tick 2: World 1 agent 1998 submits crossing Sell 5 -> cross-world match clears both sides. */
    w_open_modal(w[1], seller, WORLD_MODAL_GE);
    int sslot = inv_slot_of(w[1], seller, obj);
    we_ge_op(&e[1], w[1], seller, &(WeButton){WE_GE_OPEN_SELL, (uint16_t)sslot, 0});
    we_ge_op(&e[1], w[1], seller, &(WeButton){WE_GE_QTY, 0, 5});
    we_ge_op(&e[1], w[1], seller, &(WeButton){WE_GE_PRICE, 0, 150});
    we_ge_op(&e[1], w[1], seller, &(WeButton){WE_GE_CONFIRM, 0, 0});
    for (int i = 0; i < 2; i++) { world_econ_tick_begin(&e[i]); world_step(w[i], SC, in); }
    for (int i = 0; i < 2; i++) world_econ_tick_end(&e[i], w[i]);
    for (int i = 0; i < 2; i++) world_econ_tick_begin(&e[i]);
    const WmSlot* bid = wm_slot(&e[0].ge, buyer, 0);
    const WmSlot* ask = wm_slot(&e[1].ge, seller, 0);
    CHECK("cross-world match clears both offers at the resting bid",
          wm_active_offer_count(m) == 0 && bid->done == 5 && ask->done == 5 && bid->collect_items == 5 && !bid->collect_coins &&
          we_ge_default_price(e[0].market, item) == price && we_ge_default_price(e[1].market, item) == price);
    CHECK("the world 1 seller receives the world 0 buyer's spend less the per-item fee",
          w[0]->tally[buyer].ge_spent == 995 && ask->collect_coins == 980 && w[1]->tally[seller].ge_tax == 15);

    /* Direct P2P trade between high-ID agents 1000 and 1999 in World 0 (tests WorldAgentSet > 255 & uint32_t trade_partner). */
    uint32_t a0 = 1000, a1 = 1999;
    world_agent_place(w[0], a0, 3222, 3218, 0);
    world_agent_place(w[0], a1, 3223, 3218, 0);
    w_close_modal(w[0], a1);
    WorldTarget tg = {.kind = WORLD_TARGET_PLAYER, .op = WE_PLAYER_TRADE_OP, .handle = a1};
    world_econ_script(&e[0], w[0], a0, WE_SCRIPT_TRADE, &tg);
    CHECK("high-ID trade request sets WorldAgentSet bit 1000 on agent 1999",
          world_set_has(&e[0].agents[a1].trade_requests, a0) && world_set_any_n(&e[0].agents[a1].trade_requests, N));
    tg.handle = a0;
    world_econ_script(&e[0], w[0], a1, WE_SCRIPT_TRADE, &tg);
    CHECK("high-ID P2P trade opens cleanly between agent 1000 and agent 1999",
          e[0].agents[a0].trade_partner == a1 && e[0].agents[a1].trade_partner == a0 &&
          w[0]->agents[a0].modal == WORLD_MODAL_TRADE && w[0]->agents[a1].modal == WORLD_MODAL_TRADE);

    free(in);
    for (int i = 0; i < 2; i++) { world_econ_free(&e[i]); world_destroy(w[i]); }
    free(e);
    wm_market_free(m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    static OsrsWorldStatic s;
    s = osrs_world_open(osrs_world_bin_path());
    S = &s;
    world_econ_check_static(S);
    SC = world_scratch_create();
    printf("sizeof WorldEcon %zu, WorldBank %zu, WeAgent %zu, WtSession %zu, WorldInput %zu\n", sizeof(WorldEcon), sizeof(WorldBank),
           sizeof(WeAgent), sizeof(WtSession), sizeof(WorldInput));
    test_bank_flow();
    test_office_intro();
    test_office_flow();
    test_office_offers();
    test_office_overflow_basis();
    test_shop_flow();
    test_trade_flow();
    test_trade_close_then_fill();
    test_ge_flow();
    test_ge_change_room();
    test_reachability_census();
    test_conservation();
    test_determinism();
    test_mega_2048_shared_ge_and_trade();
    world_scratch_destroy(SC);
    return osrs_test_summary();
}
