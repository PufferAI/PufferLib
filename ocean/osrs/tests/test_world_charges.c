/* Charged objs end to end through the osrs_world env's heads (masked classes only, puf_step). Agent 0 is seeded with 99 combat
   stats, coins, an empty toxic blowpipe and an uncharged trident of the seas; agent 1 offers the charge materials on the GE:
   - buys trident runes, charges the trident by Use (the coins are a material too), fights low-level NPCs until it is the uncharged
     trident in the hand and the attack stops, buys runes again and recharges it
   - buys Zulrah's scales and adamant darts, loads the blowpipe, fights until the darts run out (the attack is refused with scales
     left), Uncharges it through the INV head (scales back), recharges it with scales
   - buys ancient essence and scales, charges a (seeded) venator bow and serpentine helm, shoots in multi-way combat (bounces onto a
     second NPC) until the bow is the uncharged bow (which keeps firing arrows) while the helm spends 10 scales per 90 ticks of combat
   - banks the charged blowpipe and withdraws it in note mode: one slot, its charges kept, unnoted
   - dies: unprotected PvM leaves the uncharged trident and its runes (no coins) in the grave, a protected charged trident stays
     charged, a PvP death drops the uncharged trident and its runes for the killer
   - teleport jewellery (seeded glory, ring of dueling, ring of wealth): Rub opens the destination menu, a pick spends one charge and
     lands there, the ring of dueling refuses above level 20 Wilderness and the glory above 30, a locked destination refuses, the last
     dueling charge crumbles, the Fountain of Rune charges the ring of wealth (no quest) and the carried and worn glories (Heroes' Quest);
     worn, the glory's four destinations are EQUIP classes, the ring of dueling's three open ones (masked past level 20 Wilderness), its
     last charge crumbles it off the ring slot; the burning amulet's picked destination waits on a Wilderness warning (No spends
     nothing, Yes teleports), worn as well, its worn ops masked past level 20; the ring of returning teleports to the respawn point at
     once from Rub and its worn op; the ring of life spends itself when a hit leaves 10% Hitpoints or less, not past level 30; the
     phoenix necklace (a GE item, a Lvl-4 Enchant recipe) heals 30% and crumbles when a hit leaves 20% or less, clears the pending
     hits and keeps a worn ring of life from firing
   - abyssal tentacle: a kraken tentacle used on a whip makes it (10,000 charges, wealth kept), attacks spend it to the kraken tentacle
   - Barrows (Dharok's): entering combat takes each undamaged piece to its 100 stage, 90 ticks of combat a point each, the 25 stage and
     0 worn, Bob's Repair at the points-lost price, a dropped degraded piece lands as its 0
   - ring of recoil (two recoils from 38 points shatter it, Break resets the count), ring of suffering (r) charged by noted and unnoted
     rings of recoil, a charge per recoil point
   - poison and venom: the blowpipe with the helm envenoms an NPC (6 then 8), a poisonous NPC poisons the agent, antipoison cures with
     immunity, the agent's venom pulses 6 then 8, a superantipoison turns it into poison, an anti-venom cures it, the helm keeps both off;
     the self toxin obs bytes read the next pulse and the ticks to it.
   Charging moves wealth from the materials into the item, it never creates or destroys it (blowpipe scales). */
#include "ocean/osrs/tests/world_ge_fixture.h"

static int fails, checks;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        checks++;                                               \
        if (!(cond)) {                                          \
            fails++;                                            \
            fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                       \
            fputc('\n', stderr);                                \
        }                                                       \
    } while (0)

#define GE_X 3165
#define GE_Y 3490
#define COWS_X 3258
#define COWS_Y 3272

static Env* E;
static World* W;
static WorldAgent* AG;
static const WobsAgent* OA;
static int act[WHEAD_N];
static int illegal;

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_NORMAL && !strcmp(osrs_obj_gameval_name((uint16_t)id), name)) return (uint16_t)id;
    world_abort("charges: no obj of that name");
    return OSRS_OBJ_NONE;
}

static const unsigned char* mask(void) { return E->agents[0].action_mask; }
static const uint8_t* obs(void) { return E->agents[0].observations; }

static void tick(void) {
    for (int h = 0; h < WHEAD_N; h++) {
        if (!mask()[WMASK_AT[h] + act[h]]) {
            illegal++;
            fprintf(stderr, "head %d class %d is masked\n", h, act[h]);
            act[h] = 0;
        }
        E->agents[0].actions[h] = (float)act[h];
        E->agents[1].actions[h] = 0.0f;
    }
    puf_step(E);
    memset(act, 0, sizeof(act));
}

static void iface(int c, int amt) {
    act[WHEAD_IFACE] = c;
    act[WHEAD_COUNT] = amt + 1;
    tick();
}

static void button(WobsButton b) { iface(WIF_BTN + b, -1); }

static int slot_of(uint16_t obj) {
    for (int i = 0; i < OSRS_INVENTORY_SIZE; i++)
        if (AG->inv.obj[i] == obj) return i;
    return -1;
}

/** Places agent 0 on the walkable tile nearest (x, y) on plane 0. */
static void place(int x, int y) {
    for (int r = 0; r < 16; r++)
        for (int dx = -r; dx <= r; dx++)
            for (int dy = -r; dy <= r; dy++)
                if (!(world_flags(W, (uint32_t)(x + dx), (uint32_t)(y + dy), 0) & OSRS_WORLD_FLOOR_BLOCKED)) {
                    world_agent_place(W, 0, (uint32_t)(x + dx), (uint32_t)(y + dy), 0);
                    tick();
                    return;
                }
    world_abort("charges: no walkable tile");
}

/** Clicks the nearest NPC in view whose op opens role until its modal opens. */
static int open_role(uint8_t role, WorldModal modal) {
    for (int t = 0; t < 60 && AG->modal != modal; t++) {
        for (int k = 0; k < OA->n_npc && AG->ix.kind == WORLD_TARGET_NONE; k++)
            for (uint8_t op = 1; op <= 5; op++) {
                const WeBinding* b = we_binding(WE_NPC_BINDINGS, WE_NPC_BINDING_COUNT, world_npc_type(W, OA->npc[k].idx), op);
                int c = WACT_NPC + k * WOBS_OPS + op - 1;
                if (b && b->role == role && mask()[WMASK_PRIMARY + c]) act[WHEAD_PRIMARY] = c;
            }
        tick();
    }
    return AG->modal == modal;
}

/** Window slot whose modal record shows obj, -1 when none on this page. */
static int window_slot(uint16_t obj) {
    for (int k = 0; k < WOBS_WIN; k++) {
        const uint8_t* r = obs() + WOBS_MREC_AT + k * WOBS_MREC_BYTES;
        if (r[0] + 256 * r[1] == obj + 1) return k;
    }
    return -1;
}

/** Buy from the standing 10 gp supply through the item search in slot 0, then collect into inventory. */
static int ge_buy(uint16_t obj, int amount, uint32_t qty) {
    uint32_t before = osrs_obj_inv_count(&AG->inv, obj);
    iface(WIF_GE + WOBS_GE_BUY, -1);
    button((WobsButton)(WOBS_BTN_LETTER + wobs_letter(obj)));
    int k = window_slot(obj);
    for (int page = 0; k < 0 && mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_PAGE_DOWN] && page < 64; page++) {
        button(WOBS_BTN_PAGE_DOWN);
        k = window_slot(obj);
    }
    if (k < 0) return 0;
    iface(WIF_WIN + k, -1);
    iface(WIF_BTN + WOBS_BTN_GE_QTY, amount);
    iface(WIF_BTN + WOBS_BTN_GE_PRICE, WE_AMT_10);
    button(WOBS_BTN_GE_CONFIRM);
    for (int t = 0; t < 3; t++) tick();
    iface(WIF_GE + WOBS_GE_COLLECT_ITEMS, -1);
    return osrs_obj_inv_count(&AG->inv, obj) == before + qty;
}

/** Walks a legal step so the open modal closes. */
static void close_modal(void) {
    for (int t = 0; t < 10 && AG->modal != WORLD_MODAL_NONE; t++) {
        if (mask()[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
        tick();
    }
}

/** Selects from, then uses it on to (INV Use classes). */
static int use_on(uint16_t from, uint16_t to) {
    int s = slot_of(from);
    if (s < 0 || !mask()[WMASK_INV + WACT_INV_USE + s]) return 0;
    act[WHEAD_INV] = WACT_INV_USE + s;
    tick();
    int d = slot_of(to);
    if (d < 0 || !mask()[WMASK_INV + WACT_INV_USE + d]) return 0;
    act[WHEAD_INV] = WACT_INV_USE + d;
    tick();
    return 1;
}

/** INV class of iop op on the slot holding obj, 0 when masked. */
static int inv_op(uint16_t obj, int op) {
    int s = slot_of(obj), c = 1 + s * WOBS_OPS + op - 1;
    if (s < 0 || !mask()[WMASK_INV + c]) return 0;
    act[WHEAD_INV] = c;
    tick();
    return 1;
}

/** Remove of the worn weapon through the EQUIP head's worn slot classes. */
static int unwield(void) {
    for (int s = 0; s < WOBS_WORN; s++)
        if (WORLD_GEAR_WEARPOS[s] == OSRS_WEARPOS_RIGHT_HAND && mask()[WMASK_EQUIP + WACT_SLOT + s]) {
            act[WHEAD_EQUIP] = WACT_SLOT + s;
            tick();
            return AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE;
        }
    return 0;
}

static int equip(uint16_t obj, int wearpos) {
    int s = slot_of(obj);
    if (s < 0 || !mask()[WMASK_EQUIP + 1 + s]) return 0;
    act[WHEAD_EQUIP] = 1 + s;
    tick();
    return AG->worn.obj[wearpos] == obj;
}

static int wield(uint16_t obj) { return equip(obj, OSRS_WEARPOS_RIGHT_HAND); }

#define UNREACHABLE 64

static int MAX_LEVEL = 5, MULTI_HITS;

/** Attacks the nearest NPC in view of combat level MAX_LEVEL or less whenever the agent is idle (skipping the ones it could not reach),
    until done() or max ticks; returns the attacks started. MULTI_HITS counts ticks whose outbound hits target two NPCs. */
static int fight(int (*done)(void), int max) {
    static uint32_t unreachable[UNREACHABLE];
    static int n_unreachable, last = -1;
    int started = 0;
    for (int t = 0; t < max && !done(); t++) {
        if (AG->message == WORLD_MSG_CANT_REACH && last >= 0 && n_unreachable < UNREACHABLE) unreachable[n_unreachable++] = (uint32_t)last;
        int best = 1 << 30;
        for (int k = 0; k < OA->n_npc && AG->ix.kind == WORLD_TARGET_NONE; k++) {
            uint32_t i = OA->npc[k].idx;
            const WorldNpcCombat* c = &W->combat.npc[i];
            int skip = c->def == WORLD_NONE16 || !OSRS_NPC_DEFS[c->def].attack_op || OSRS_NPC_DEFS[c->def].combat_level > MAX_LEVEL;
            for (int u = 0; u < n_unreachable && !skip; u++) skip = unreachable[u] == i;
            if (skip) continue;
            int d = abs(W->npcs[i].x - AG->p.x) + abs(W->npcs[i].y - AG->p.y), cls = WACT_NPC + k * WOBS_OPS + OSRS_NPC_DEFS[c->def].attack_op - 1;
            if (mask()[WMASK_PRIMARY + cls] && d < best) best = d, act[WHEAD_PRIMARY] = cls, last = (int)i;
        }
        started += act[WHEAD_PRIMARY] != 0;
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        tick();
        int two = 0;
        for (int h = 1; h < AG->c.out_n; h++) two |= AG->c.q->out[h].kind == WORLD_HIT_NPC && AG->c.q->out[h].target != AG->c.q->out[0].target;
        MULTI_HITS += two;
    }
    return started;
}

/** A multi-way plane 0 spawn of an attackable NPC of combat level 60 or less with the most such spawns within 3 tiles. */
static uint32_t multi_cluster(void) {
    static uint32_t m[32768];
    uint32_t n = 0, best = WORLD_NONE32;
    int most = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && n < 32768; i++) {
        const WorldNpcCombat* c = &W->combat.npc[i];
        uint32_t t = W->s->npc_spawns[i].tile;
        if (c->def != WORLD_NONE16 && OSRS_NPC_DEFS[c->def].attack_op && OSRS_NPC_DEFS[c->def].combat_level <= 60 && !osrs_world_tile_plane(t) &&
            (world_area_at(W, osrs_world_tile_x(t), osrs_world_tile_y(t), 0) & OSRS_WORLD_AREA_MULTI) &&
            !(world_area_at(W, osrs_world_tile_x(t), osrs_world_tile_y(t), 0) & OSRS_WORLD_AREA_WILDERNESS))
            m[n++] = i;
    }
    for (uint32_t a = 0; a < n; a++) {
        uint32_t ta = W->s->npc_spawns[m[a]].tile;
        int near = 0;
        for (uint32_t b = 0; b < n; b++) {
            uint32_t tb = W->s->npc_spawns[m[b]].tile;
            near += abs((int)osrs_world_tile_x(ta) - (int)osrs_world_tile_x(tb)) <= 3 && abs((int)osrs_world_tile_y(ta) - (int)osrs_world_tile_y(tb)) <= 3;
        }
        if (near > most) most = near, best = m[a];
    }
    printf("  multi cluster: spawn %u with %d spawns within 3 tiles\n", best, most);
    return best;
}

static WorldMessage RUB_MSG;

/** Rubs the held obj (INV, its family's menu iop) and picks destination k on the menu (RUB_MSG: the pick's message), then waits out the landing;
    returns the option count the dialog header showed. */
static int rub(uint16_t obj, int k) {
    if (!inv_op(obj, WORLD_JEWEL_FAMILIES[wso_jewel(obj)->family].op) || AG->modal != WORLD_MODAL_DIALOG) return 0;
    int n = obs()[WOBS_MH_AT + WOBS_MH_A];
    if (k >= n || !mask()[WMASK_IFACE + WIF_WIN + k]) {
        close_modal();
        RUB_MSG = WORLD_MSG_NONE;
        return -n;
    }
    iface(WIF_WIN + k, -1);
    RUB_MSG = (WorldMessage)AG->message;
    for (int t = 0; t < 4; t++) tick();
    return n;
}

/** The legal worn op classes of worn record s, bit k for worn op k + 1. */
static int worn_ops(int s) {
    int m = 0;
    for (int k = 0; k < WOBS_WORN_OPS; k++) m |= mask()[WMASK_EQUIP + WACT_WORN_OP + s * WOBS_WORN_OPS + k] << k;
    return m;
}

/** Worn op k + 1 of worn record s through the EQUIP head once legal (the skilling clock may run), then the landing waited out. */
static int worn_op(int s, int k) {
    for (int t = 0; t < 8 && !(worn_ops(s) >> k & 1); t++) tick();
    if (!(worn_ops(s) >> k & 1)) return 0;
    act[WHEAD_EQUIP] = WACT_WORN_OP + s * WOBS_WORN_OPS + k;
    for (int t = 0; t < 5; t++) tick();
    return 1;
}

static uint16_t charged(const char* family, int n) {
    char name[64];
    snprintf(name, sizeof(name), "%s_%d", family, n);
    return obj_named(name);
}

static int at(int x, int y, int r) { return abs(AG->p.x - x) <= r && abs(AG->p.y - y) <= r; }

/** Uses obj on the nearest loc in view of cache id loc (INV Use select, then the PRIMARY loc class), walking up to 40 ticks. */
static int use_on_loc(uint16_t obj, uint32_t loc) {
    int s = slot_of(obj);
    if (s < 0 || !mask()[WMASK_INV + WACT_INV_USE + s]) return 0;
    act[WHEAD_INV] = WACT_INV_USE + s;
    tick();
    for (int k = 0; k < OA->n_loc; k++)
        if (W->s->loc_def_cache_id[OA->loc[k].def] == loc && mask()[WMASK_PRIMARY + WACT_LOC + k * WOBS_OPS]) {
            act[WHEAD_PRIMARY] = WACT_LOC + k * WOBS_OPS;
            for (int t = 0; t < 40 && slot_of(obj) >= 0; t++) tick();
            return 1;
        }
    return 0;
}

static uint16_t TOTS_UNCHARGED, TOTS_CHARGED, BLOWPIPE_EMPTY, SCALES, DARTS, DEATH, CHAOS, FIRE, VENATOR, ESSENCE, HELM, HELM_CHARGED;

static int never(void) { return 0; }
static int trident_dry(void) { return AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == TOTS_UNCHARGED; }
static int venator_dry(void) { return AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == VENATOR; }
static int blowpipe_dry(void) { return !world_bp_darts(AG->worn.vars[OSRS_WEARPOS_RIGHT_HAND]); }

static uint8_t worn_charges_byte(void) {
    for (int s = 0; s < WOBS_WORN; s++)
        if (WORLD_GEAR_WEARPOS[s] == OSRS_WEARPOS_RIGHT_HAND) return obs()[WOBS_WORN_AT + s * WOBS_WORN_BYTES + 3];
    return 0;
}

static void go_ge(void) {
    place(GE_X, GE_Y - 4);
    CHECK(open_role(WE_ROLE_EXCHANGE, WORLD_MODAL_GE), "GE opened");
}

static int buy_runes(void) {
    return ge_buy(DEATH, WE_AMT_10, 10) && ge_buy(CHAOS, WE_AMT_10, 10) && ge_buy(FIRE, WE_AMT_50, 50);
}

/** Dies where the agent stands and ticks until it has respawned. */
static void die(void) {
    world_death_begin(W, 0);
    for (int t = 0; t < 20 && AG->c.life != WORLD_LIFE_ALIVE; t++) tick();
    for (int t = 0; t < 2; t++) tick();
}

static uint16_t KRAKEN, DHAROK[4], DHAROK_BROKEN[4];
static const int DHAROK_WEARPOS[4] = {OSRS_WEARPOS_HAT, OSRS_WEARPOS_TORSO, OSRS_WEARPOS_LEGS, OSRS_WEARPOS_RIGHT_HAND};

static int tentacle_dry(void) { return AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == OSRS_OBJ_NONE; }
static int ring_gone(void) { return AG->worn.obj[OSRS_WEARPOS_RING] == OSRS_OBJ_NONE; }
static int helm_broken(void) { return AG->worn.obj[OSRS_WEARPOS_HAT] == DHAROK_BROKEN[0]; }
static int helm_quarter(void) { return AG->worn.vars[OSRS_WEARPOS_HAT] <= 250; }

static int recoils_queued(void) {
    int n = 0;
    for (int h = 0; h < AG->c.out_n; h++) n += AG->c.q->out[h].recoil;
    return n;
}

/** Hit events of the tick from src to dst. */
static int hit_damage(uint32_t src, uint32_t dst) {
    int d = -1;
    for (int k = 0; k < W->combat_event_n; k++)
        if (W->combat_events[k].kind == WORLD_EVENT_HIT && W->combat_events[k].src == src && W->combat_events[k].dst == dst) d = W->combat_events[k].damage;
    return d;
}

static void attack_if_available(uint32_t spawn) {
    for (int k = 0; k < OA->n_npc && AG->ix.kind == WORLD_TARGET_NONE; k++) {
        if (OA->npc[k].idx != spawn) continue;
        int cls = WACT_NPC + k * WOBS_OPS + OSRS_NPC_DEFS[W->combat.npc[spawn].def].attack_op - 1;
        if (mask()[WMASK_PRIMARY + cls]) act[WHEAD_PRIMARY] = cls;
        return;
    }
}

/** Clicks op of the nearest NPC of cache type in view until done() or 40 ticks. */
static int npc_op(uint16_t type, int op, int (*done)(void)) {
    for (int t = 0; t < 40 && !done(); t++) {
        for (int k = 0; k < OA->n_npc && AG->ix.kind == WORLD_TARGET_NONE; k++)
            if (world_npc_type(W, OA->npc[k].idx) == type && mask()[WMASK_PRIMARY + WACT_NPC + k * WOBS_OPS + op - 1])
                act[WHEAD_PRIMARY] = WACT_NPC + k * WOBS_OPS + op - 1;
        tick();
    }
    return done();
}

static int all_repaired(void) {
    for (int k = 0; k < 4; k++)
        if (slot_of(DHAROK[k]) < 0) return 0;
    return 1;
}

/** Drinks the held potion obj through the DRINK head. */
static int drink(uint16_t obj) {
    int s = slot_of(obj);
    if (s < 0 || !mask()[WMASK_DRINK + 1 + s]) return 0;
    act[WHEAD_DRINK] = 1 + s;
    tick();
    return 1;
}

static int helm_used(void) { return AG->worn.vars[OSRS_WEARPOS_HAT] != 0; }

static uint32_t grave_count(uint16_t obj) {
    const WorldGrave* g = &W->combat.graves[0];
    uint32_t n = 0;
    for (int i = 0; i < g->n; i++) n += g->obj[i] == obj ? g->count[i] : 0;
    return n;
}

static uint32_t ground_count(uint16_t obj, uint32_t owner) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < W->obj_used; i++)
        if (W->objs[i].obj == obj && W->objs[i].owner == owner && W->objs[i].count) n += W->objs[i].count;
    return n;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* over[] = {"env.life_mean_ticks=1000000000", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 2, 1, over, 2);
    E = &v.envs[0], W = E->world, AG = &W->agents[0], OA = &E->obs->agents[0];
    AG->cold->death_intro = 0; /* Already onboarded before the repeated death scenarios. */
    TOTS_UNCHARGED = obj_named("tots_uncharged"), TOTS_CHARGED = obj_named("tots_charged"), BLOWPIPE_EMPTY = obj_named("toxic_blowpipe");
    SCALES = obj_named("snakeboss_scale"), DARTS = obj_named("adamant_dart");
    DEATH = obj_named("deathrune"), CHAOS = obj_named("chaosrune"), FIRE = obj_named("firerune");
    VENATOR = obj_named("venator_bow_uncharged"), ESSENCE = obj_named("ancient_essence"), HELM = obj_named("serpentine_helm");
    HELM_CHARGED = obj_named("serpentine_helm_charged");
    static const OsrsSkill COMBAT[] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_HITPOINTS, OSRS_SKILL_RANGED,
                                       OSRS_SKILL_MAGIC};
    for (int k = 0; k < 6; k++) world_skill_set_level(&AG->p, COMBAT[k], 99);
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 10000000);
    osrs_obj_inv_add(&AG->inv, TOTS_UNCHARGED, 1);
    osrs_obj_inv_add(&AG->inv, BLOWPIPE_EMPTY, 1);
    seed_ge_offer(E, 0, WM_SELL, DEATH, 20, 10);
    seed_ge_offer(E, 1, WM_SELL, CHAOS, 20, 10);
    seed_ge_offer(E, 2, WM_SELL, FIRE, 100, 10);
    seed_ge_offer(E, 3, WM_SELL, SCALES, 100, 10);
    seed_ge_offer(E, 4, WM_SELL, DARTS, 10, 10);
    seed_ge_offer(E, 5, WM_SELL, ESSENCE, 10, 10);
    tick();

    printf("trident of the seas\n");
    go_ge();
    CHECK(buy_runes(), "10 death, 10 chaos and 50 fire runes bought on the GE");
    close_modal();
    uint32_t coins = osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS);
    CHECK(use_on(DEATH, TOTS_UNCHARGED), "death runes used on the uncharged trident");
    int t = slot_of(TOTS_CHARGED);
    CHECK(t >= 0 && AG->inv.vars[t] == 10 && !osrs_obj_inv_count(&AG->inv, DEATH) && osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS) == coins - 100,
          "10 charges for 10 death, 10 chaos, 50 fire runes and 100 coins (vars %u)", t >= 0 ? AG->inv.vars[t] : 0);
    CHECK(t >= 0 && obs()[WOBS_INV_AT + t * WOBS_INV_BYTES + 4] == wobs_qty8(10), "the inventory record shows its 10 charges");
    CHECK(wield(TOTS_CHARGED), "charged trident wielded");
    place(COWS_X, COWS_Y);
    CHECK(worn_charges_byte() == wobs_qty8(10), "the worn record shows 10 charges");
    uint32_t magic_xp = AG->p.xp_tenths[OSRS_SKILL_MAGIC];
    fight(trident_dry, 600);
    CHECK(trident_dry() && AG->worn.vars[OSRS_WEARPOS_RIGHT_HAND] == 0 && worn_charges_byte() == 0, "the trident ran dry into the uncharged trident in the hand");
    CHECK(AG->p.xp_tenths[OSRS_SKILL_MAGIC] > magic_xp, "its built-in spell earned Magic xp");
    magic_xp = AG->p.xp_tenths[OSRS_SKILL_MAGIC];
    CHECK(fight(never, 8) == 0 && AG->ix.kind == WORLD_TARGET_NONE && AG->p.xp_tenths[OSRS_SKILL_MAGIC] == magic_xp,
          "Attack with the uncharged trident is masked and starts no attack");
    go_ge();
    CHECK(buy_runes(), "runes bought again");
    close_modal();
    CHECK(unwield(), "trident removed");
    CHECK(use_on(FIRE, TOTS_UNCHARGED) && slot_of(TOTS_CHARGED) >= 0 && AG->inv.vars[slot_of(TOTS_CHARGED)] == 10, "recharged to 10 by fire runes");

    printf("toxic blowpipe\n");
    go_ge();
    CHECK(ge_buy(SCALES, WE_AMT_50, 50) && ge_buy(DARTS, WE_AMT_10, 10), "50 Zulrah's scales and 10 adamant darts bought on the GE");
    close_modal();
    uint64_t wealth = world_econ_wealth(&E->econ, W, 0);
    CHECK(use_on(SCALES, BLOWPIPE_EMPTY), "scales used on the empty blowpipe");
    CHECK(world_econ_wealth(&E->econ, W, 0) == wealth, "charging keeps wealth (%llu -> %llu)", (unsigned long long)wealth,
          (unsigned long long)world_econ_wealth(&E->econ, W, 0));
    CHECK(use_on(DARTS, WORLD_BLOWPIPE_OBJ), "darts used on the loaded blowpipe");
    int b = slot_of(WORLD_BLOWPIPE_OBJ);
    CHECK(b >= 0 && world_bp_scales(AG->inv.vars[b]) == 50 && world_bp_darts(AG->inv.vars[b]) == 10 && world_bp_dart(AG->inv.vars[b]) == DARTS,
          "the blowpipe holds 50 scales and 10 adamant darts");
    CHECK(wield(WORLD_BLOWPIPE_OBJ), "blowpipe wielded");
    place(COWS_X, COWS_Y);
    uint32_t ranged_xp = AG->p.xp_tenths[OSRS_SKILL_RANGED];
    fight(blowpipe_dry, 400);
    uint32_t vars = AG->worn.vars[OSRS_WEARPOS_RIGHT_HAND], left = world_bp_scales(vars);
    CHECK(blowpipe_dry() && AG->worn.obj[OSRS_WEARPOS_RIGHT_HAND] == WORLD_BLOWPIPE_OBJ && left < 50 && left >= 50 - 10,
          "10 darts fired for %u scales (each shot spends at most one)", 50 - left);
    CHECK(AG->p.xp_tenths[OSRS_SKILL_RANGED] > ranged_xp, "the blowpipe earned Ranged xp");
    ranged_xp = AG->p.xp_tenths[OSRS_SKILL_RANGED];
    int started_dry = fight(never, 2);
    int refused = AG->message == WORLD_MSG_TOOL_REQUIRED;
    uint32_t dry_target = WORLD_NONE32;
    for (int k = 0; k < OA->n_npc && dry_target == WORLD_NONE32; k++) {
        uint32_t i = OA->npc[k].idx;
        const WorldNpcCombat* c = &W->combat.npc[i];
        if (W->npcs[i].mode != WORLD_NPC_DEAD && W->npcs[i].mode != WORLD_NPC_DYING && c->def != WORLD_NONE16 &&
            OSRS_NPC_DEFS[c->def].attack_op && OSRS_NPC_DEFS[c->def].combat_level <= MAX_LEVEL)
            dry_target = i;
    }
    if (dry_target != WORLD_NONE32 && !refused) {
        place(W->npcs[dry_target].x, W->npcs[dry_target].y);
        WorldInput direct[2] = {0};
        direct[0] = (WorldInput){.click = WORLD_CLICK_NPC, .handle = dry_target, .op = OSRS_NPC_DEFS[W->combat.npc[dry_target].def].attack_op};
        for (int k = 0; k < 12 && !refused; k++) {
            world_step(W, E->scratch[0], direct);
            direct[0] = (WorldInput){0};
            refused |= AG->message == WORLD_MSG_TOOL_REQUIRED;
        }
        wobs_index(W, E->obs);
        wobs_invalidate(E->obs, 0);
        tick();
    }
    CHECK(!started_dry && refused && AG->p.xp_tenths[OSRS_SKILL_RANGED] == ranged_xp, "out of darts the attack is masked and refused (\"no ammo\")");
    CHECK(unwield(), "blowpipe removed");
    uint32_t scales = osrs_obj_inv_count(&AG->inv, SCALES);
    CHECK(inv_op(WORLD_BLOWPIPE_OBJ, 5) && slot_of(BLOWPIPE_EMPTY) >= 0 && osrs_obj_inv_count(&AG->inv, SCALES) == scales + left,
          "Uncharge (iop 5) leaves the empty blowpipe and returns %u scales", left);
    CHECK(use_on(SCALES, BLOWPIPE_EMPTY) && slot_of(WORLD_BLOWPIPE_OBJ) >= 0, "recharged with scales");

    printf("venator bow and serpentine helm\n");
    go_ge();
    CHECK(ge_buy(ESSENCE, WE_AMT_10, 10) && ge_buy(SCALES, WE_AMT_50, 50), "10 ancient essence and 50 scales bought on the GE");
    for (int s = 0; s < 6; s++) {
        const WmSlot* ask = wm_slot(&E->econ.ge, 1, s);
        CHECK(ask->done == ask->qty && ask->collect_coins == ask->qty * ask->price, "agent 1 sold the full charge supply in slot %d", s);
    }
    close_modal();
    osrs_obj_inv_add(&AG->inv, VENATOR, 1);
    osrs_obj_inv_add(&AG->inv, HELM, 1);
    AG->worn.obj[OSRS_WEARPOS_QUIVER] = obj_named("rune_arrow"), AG->worn.count[OSRS_WEARPOS_QUIVER] = 200, AG->worn.vars[OSRS_WEARPOS_QUIVER] = 0, AG->worn.rev = osrs_rev_next(AG->worn.rev);
    tick();
    CHECK(use_on(ESSENCE, VENATOR) && slot_of(obj_named("venator_bow")) >= 0 && AG->inv.vars[slot_of(obj_named("venator_bow"))] == 10,
          "10 essence charge the venator bow 10 times");
    CHECK(use_on(SCALES, HELM) && slot_of(HELM_CHARGED) >= 0 && AG->inv.vars[slot_of(HELM_CHARGED)] == 50, "50 scales charge the helm");
    CHECK(wield(obj_named("venator_bow")) && equip(HELM_CHARGED, OSRS_WEARPOS_HAT), "charged venator bow and helm worn");
    uint32_t cluster = multi_cluster();
    place((int)osrs_world_tile_x(W->s->npc_spawns[cluster].tile), (int)osrs_world_tile_y(W->s->npc_spawns[cluster].tile));
    MAX_LEVEL = 60, MULTI_HITS = 0;
    fight(venator_dry, 600);
    CHECK(venator_dry() && !AG->worn.vars[OSRS_WEARPOS_RIGHT_HAND], "10 shots took the venator bow back to the uncharged bow in the hand");
    CHECK(MULTI_HITS > 0, "in multi-way combat its arrows bounced onto a second NPC (%d ticks)", MULTI_HITS);
    ranged_xp = AG->p.xp_tenths[OSRS_SKILL_RANGED];
    fight(never, 40);
    CHECK(AG->p.xp_tenths[OSRS_SKILL_RANGED] > ranged_xp, "the uncharged venator bow keeps firing arrows");
    uint32_t helm = AG->worn.vars[OSRS_WEARPOS_HAT];
    CHECK(AG->worn.obj[OSRS_WEARPOS_HAT] == HELM_CHARGED && helm < 50 && (50 - helm) % 10 == 0,
          "the helm spends 10 scales on entering combat and per 90 ticks of it (%u spent)", 50 - helm);

    printf("bank\n");
    place(GE_X, GE_Y - 4);
    CHECK(open_role(WE_ROLE_BANK, WORLD_MODAL_BANK), "bank opened");
    const WorldBank* bank = &E->econ.banks[0];
    vars = AG->inv.vars[slot_of(WORLD_BLOWPIPE_OBJ)];
    iface(WIF_INV + slot_of(WORLD_BLOWPIPE_OBJ), WE_AMT_ALL);
    int bs = -1;
    for (int i = 0; i < bank->used; i++)
        if (bank->obj[i] == WORLD_BLOWPIPE_OBJ) bs = i;
    CHECK(bs >= 0 && bank->vars[bs] == vars && bank->count[bs] == 1 && slot_of(WORLD_BLOWPIPE_OBJ) < 0, "the charged blowpipe banked with its charges");
    if (!bank->withdraw_note) button(WOBS_BTN_NOTE);
    int k = window_slot(WORLD_BLOWPIPE_OBJ);
    CHECK(k >= 0, "the bank window shows the blowpipe");
    if (k >= 0) iface(WIF_WIN + k, WE_AMT_ALL);
    b = slot_of(WORLD_BLOWPIPE_OBJ);
    CHECK(b >= 0 && AG->inv.vars[b] == vars && AG->inv.count[b] == 1, "withdrawn in note mode: unnoted, charges kept");
    close_modal();

    printf("death\n");
    place(3222, 3230);
    uint32_t charges = AG->inv.vars[slot_of(TOTS_CHARGED)];
    osrs_obj_inv_del(&AG->inv, WE_OBJ_COINS, osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS));
    AG->c.skull_until = W->tick + 1000;
    die();
    const WorldGrave* g = &W->combat.graves[0];
    int gi = -1;
    for (int i = 0; i < g->n; i++)
        if (g->obj[i] == TOTS_CHARGED) { gi = i; break; }
    CHECK(grave_count(TOTS_CHARGED) == 1 && gi >= 0 && g->vars[gi] == charges && !grave_count(TOTS_UNCHARGED) &&
              !grave_count(DEATH) && !grave_count(FIRE) && !grave_count(WE_OBJ_COINS),
          "PvM: the grave preserves the charged trident with %u charges, no dismantle or coins", charges);

    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_put(&AG->inv, TOTS_CHARGED, 7);
    die();
    CHECK(AG->inv.obj[0] == TOTS_CHARGED && AG->inv.vars[0] == 7, "protected: the charged trident is kept with its charges");
    place(3093, 3540);
    CHECK(world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDERNESS, "in the Wilderness");
    AG->c.skull_until = W->tick + 1000;
    AG->c.last_pvp_hit = W->tick;
    world_pvp_damage_add(W, 0, 1, 10);
    die();
    CHECK(ground_count(TOTS_UNCHARGED, 1) == 1 && ground_count(DEATH, 1) == 7 && ground_count(FIRE, 1) == 35 && !ground_count(TOTS_CHARGED, 1),
          "PvP: the uncharged trident and its runes drop for the killer");

    printf("teleport jewellery\n");
    for (int i = 0; i < WORLD_JEWEL_DEST_COUNT; i++) {
        const WorldJewelDest* d = &WORLD_JEWEL_DESTS[i];
        int open = 0;
        for (int dx = -d->radius - 2; dx <= d->radius + 2; dx++)
            for (int dy = -d->radius - 2; dy <= d->radius + 2; dy++)
                open |= !(osrs_world_walk_flags(world_flags(W, (uint32_t)(d->x + dx), (uint32_t)(d->y + dy), d->plane)) & COLLISION_BLOCKED);
        printf("  dest %d (%d, %d, %d): %s\n", i, d->x, d->y, d->plane, open ? "walkable" : "BLOCKED");
        CHECK(open, "jewellery destination %d (%d, %d) lands on a walkable tile", i, d->x, d->y);
    }
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    uint16_t imbued = obj_named("ring_of_wealth_i2");
    osrs_obj_inv_add(&AG->inv, imbued, 1);
    place(3222, 3218);
    CHECK(rub(imbued, 0) == -4 && slot_of(imbued) >= 0 && at(3222, 3218, 0),
          "imbued ring of wealth: Miscellania masked without Throne of Miscellania, both charges kept");
    CHECK(rub(imbued, 2) == 4 && slot_of(obj_named("ring_of_wealth_i1")) >= 0 && at(2995, 3375, 0),
          "imbued ring of wealth: Falador spends one charge and keeps the imbue");
    uint16_t glory = obj_named("amulet_of_glory_4"), rod = obj_named("ring_of_dueling_8"), row0 = obj_named("ring_of_wealth");
    printf("  fountain of rune def %u, fountain of heroes def %u\n", osrs_world_def_of_cache_id(W->s, WORLD_JEWEL_FOUNTAIN_OF_RUNE),
           osrs_world_def_of_cache_id(W->s, WORLD_JEWEL_FOUNTAIN_OF_HEROES));
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    osrs_obj_inv_add(&AG->inv, glory, 1);
    osrs_obj_inv_add(&AG->inv, rod, 1);
    place(3222, 3218);
    CHECK(rub(glory, 2) == 4 && at(3105, 3251, 0) && slot_of(charged("amulet_of_glory", 3)) >= 0,
          "Rub glory(4): a 4-option menu, Draynor Village, glory(3) left (at %d, %d)", AG->p.x, AG->p.y);
    CHECK(rub(rod, 1) == 4 && at(2440, 3090, 0) && slot_of(charged("ring_of_dueling", 7)) >= 0, "Rub ring of dueling(8): Castle Wars, (7) left");
    uint16_t r7 = charged("ring_of_dueling", 7);
    int r7_ret = rub(r7, 3);
    CHECK(r7_ret < 0 && slot_of(r7) >= 0, "Fortis Colosseum is locked (masked in dialog), no charge spent");
    place(3100, 3716);
    uint32_t wild = world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL;
    rub(r7, 0);
    CHECK(wild > 20 && wild <= 30 && RUB_MSG == WORLD_MSG_CANT_NOW && slot_of(r7) >= 0, "level %u Wilderness: the ring of dueling refuses", wild);
    CHECK(rub(charged("amulet_of_glory", 3), 0) && at(3087, 3496, 0) && slot_of(charged("amulet_of_glory", 2)) >= 0,
          "level %u Wilderness: the glory teleports to Edgeville", wild);
    place(3100, 3790);
    wild = world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL;
    rub(charged("amulet_of_glory", 2), 0);
    CHECK(wild > 30 && RUB_MSG == WORLD_MSG_CANT_NOW && slot_of(charged("amulet_of_glory", 2)) >= 0, "level %u Wilderness: the glory refuses", wild);
    place(3222, 3218);
    for (int k = 7; k > 1; k--) rub(charged("ring_of_dueling", k), 2);
    CHECK(slot_of(charged("ring_of_dueling", 1)) >= 0 && at(3151, 3635, 2), "six more charges spent to Ferox Enclave");
    rub(charged("ring_of_dueling", 1), 0);
    CHECK(at(3315, 3235, 2) && slot_of(charged("ring_of_dueling", 1)) < 0 && osrs_obj_inv_free_slots(&AG->inv) == 27,
          "the last charge crumbles the ring");
    uint16_t g2 = charged("amulet_of_glory", 2);
    CHECK(equip(g2, OSRS_WEARPOS_FRONT), "glory(2) worn");
    osrs_obj_inv_add(&AG->inv, row0, 1);
    osrs_obj_inv_add(&AG->inv, charged("amulet_of_glory", 1), 1);
    tick();
    CHECK(inv_op(row0, WORLD_JEWEL_FAMILIES[wso_jewel(row0)->family].op) && AG->modal == WORLD_MODAL_NONE && AG->message == WORLD_MSG_NOTHING_INTERESTING,
          "Rub of the uncharged ring opens no menu");
    place(3374, 3888);
    CHECK(use_on_loc(row0, WORLD_JEWEL_FOUNTAIN_OF_RUNE) && slot_of(charged("ring_of_wealth", 5)) >= 0 &&
              slot_of(charged("amulet_of_glory", 1)) >= 0 && AG->worn.obj[OSRS_WEARPOS_FRONT] == g2,
          "Fountain of Rune: the ring of wealth charges to 5, the glories stay without Heroes' Quest");
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_HEROES].progress, OSRS_QUEST_DEFS[OSRS_QUEST_HEROES].endstate);
    CHECK(use_on_loc(charged("amulet_of_glory", 1), WORLD_JEWEL_FOUNTAIN_OF_RUNE) && slot_of(charged("amulet_of_glory", 6)) >= 0 &&
              AG->worn.obj[OSRS_WEARPOS_FRONT] == charged("amulet_of_glory", 6),
          "with Heroes' Quest the carried and the worn glory charge to 6");
    rub(charged("ring_of_wealth", 5), 1);
    CHECK(RUB_MSG == WORLD_MSG_CANT_NOW, "level %u Wilderness: the ring of wealth refuses", world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL);
    place(3222, 3218);
    CHECK(rub(charged("ring_of_wealth", 5), 1) && at(3163, 3478, 2) && slot_of(charged("ring_of_wealth", 4)) >= 0, "Rub ring of wealth(5): Grand Exchange");
    int neck = 0, ring = 0;
    while (WORLD_GEAR_WEARPOS[neck] != OSRS_WEARPOS_FRONT) neck++;
    while (WORLD_GEAR_WEARPOS[ring] != OSRS_WEARPOS_RING) ring++;
    for (int t = 0; t < 6; t++) tick();
    CHECK(worn_ops(neck) == 0xF, "the worn glory(6) offers its four destinations as EQUIP classes (%x)", worn_ops(neck));
    CHECK(worn_op(neck, 3) && at(3293, 3163, 0) && AG->worn.obj[OSRS_WEARPOS_FRONT] == charged("amulet_of_glory", 5),
          "the worn glory's Al Kharid op lands there, glory(5) worn (at %d, %d)", AG->p.x, AG->p.y);
    osrs_obj_inv_add(&AG->inv, charged("ring_of_dueling", 1), 1);
    for (int t = 0; t < 6; t++) tick();
    CHECK(equip(charged("ring_of_dueling", 1), OSRS_WEARPOS_RING) && worn_ops(ring) == 0x7,
          "the worn ring of dueling(1) offers three destinations, locked Fortis Colosseum masked (%x)", worn_ops(ring));
    place(3100, 3716);
    CHECK(!worn_ops(ring) && worn_ops(neck) == 0xF, "level %u Wilderness: the ring's worn ops masked, the glory's open",
          world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL);
    place(3222, 3218);
    CHECK(worn_op(ring, 1) && at(2440, 3090, 0) && AG->worn.obj[OSRS_WEARPOS_RING] == OSRS_OBJ_NONE && !AG->worn.count[OSRS_WEARPOS_RING] &&
              !worn_ops(ring),
          "the worn ring's last charge lands at Castle Wars and crumbles it");

    printf("burning amulet, ring of returning, ring of life\n");
    uint16_t burn = charged("burning_amulet", 5);
    osrs_obj_inv_add(&AG->inv, burn, 1);
    place(3222, 3218);
    for (int t = 0; t < 6; t++) tick();
    CHECK(inv_op(burn, WORLD_JEWEL_FAMILIES[wso_jewel(burn)->family].op) && AG->modal == WORLD_MODAL_DIALOG && obs()[WOBS_MH_AT + WOBS_MH_A] == 3, "Rub burning amulet(5): a 3-option menu");
    iface(WIF_WIN, -1);
    CHECK(AG->modal == WORLD_MODAL_DIALOG && obs()[WOBS_MH_AT + WOBS_MH_A] == 2 && slot_of(burn) >= 0, "Chaos Temple picked: the Wilderness warning, nothing spent");
    iface(WIF_WIN + 1, -1);
    for (int t = 0; t < 4; t++) tick();
    CHECK(AG->modal == WORLD_MODAL_NONE && at(3222, 3218, 1) && slot_of(burn) >= 0, "No: the warning closes, no teleport");
    inv_op(burn, WORLD_JEWEL_FAMILIES[wso_jewel(burn)->family].op);
    iface(WIF_WIN, -1);
    iface(WIF_WIN, -1);
    for (int t = 0; t < 4; t++) tick();
    CHECK(at(3234, 3634, 0) && slot_of(charged("burning_amulet", 4)) >= 0, "Yes: the Chaos Temple (level %u Wilderness), burning amulet(4) left",
          world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL);
    for (int t = 0; t < 6; t++) tick();
    CHECK(equip(charged("burning_amulet", 4), OSRS_WEARPOS_FRONT) && worn_ops(neck) == 0x7, "worn at level 15: its three destinations (%x)", worn_ops(neck));
    act[WHEAD_EQUIP] = WACT_WORN_OP + neck * WOBS_WORN_OPS + 1;
    tick();
    CHECK(AG->modal == WORLD_MODAL_DIALOG && obs()[WOBS_MH_AT + WOBS_MH_A] == 2, "the worn Bandit Camp op warns too");
    iface(WIF_WIN, -1);
    for (int t = 0; t < 4; t++) tick();
    CHECK(at(3038, 3651, 2) && AG->worn.obj[OSRS_WEARPOS_FRONT] == charged("burning_amulet", 3), "Yes: Bandit Camp, burning amulet(3) worn");
    place(3100, 3716);
    CHECK(!worn_ops(neck), "level %u Wilderness: its worn ops masked", world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL);
    uint16_t ret1 = charged("ring_of_returning", 1), ret2 = charged("ring_of_returning", 2), life = obj_named("ring_of_life");
    osrs_obj_inv_add(&AG->inv, ret1, 1);
    osrs_obj_inv_add(&AG->inv, ret2, 1);
    osrs_obj_inv_add(&AG->inv, life, 1);
    osrs_obj_inv_add(&AG->inv, life, 1);
    place(2965, 3380);
    CHECK(inv_op(ret1, WORLD_JEWEL_FAMILIES[wso_jewel(ret1)->family].op) && AG->modal == WORLD_MODAL_NONE, "Rub ring of returning(1): no menu");
    for (int t = 0; t < 4; t++) tick();
    CHECK(at(3221, 3219, 2) && slot_of(ret1) < 0, "it lands at the respawn point and crumbles (at %d, %d)", AG->p.x, AG->p.y);
    place(2965, 3380);
    CHECK(equip(ret2, OSRS_WEARPOS_RING) && worn_op(ring, 0) && at(3221, 3219, 2) && AG->worn.obj[OSRS_WEARPOS_RING] == ret1,
          "worn ring of returning(2): its Rub worn op lands at the respawn point, (1) worn");
    place(2965, 3380);
    CHECK(equip(life, OSRS_WEARPOS_RING) && !worn_ops(ring), "ring of life worn: no worn op");
    int hp99 = AG->p.base[OSRS_SKILL_HITPOINTS];
    AG->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(hp99 / 10 + 7);
    world_toxin_poison_agent(W, 0, osrs_poison_severity(6));
    for (int t = 0; t < 5 && AG->p.current[OSRS_SKILL_HITPOINTS] == hp99 / 10 + 7; t++) tick();
    CHECK(AG->p.current[OSRS_SKILL_HITPOINTS] * 10 > hp99 && AG->worn.obj[OSRS_WEARPOS_RING] == life,
          "a pulse to %d of %d Hitpoints leaves the ring of life", AG->p.current[OSRS_SKILL_HITPOINTS], hp99);
    for (int t = 0; t < 32 && AG->worn.obj[OSRS_WEARPOS_RING] == life; t++) tick();
    int saved_hp = AG->p.current[OSRS_SKILL_HITPOINTS];
    for (int t = 0; t < 4; t++) tick();
    CHECK(AG->worn.obj[OSRS_WEARPOS_RING] == OSRS_OBJ_NONE && saved_hp > 0 && saved_hp * 10 <= hp99 && at(3221, 3219, 2),
          "the next pulse, to %d, spends the ring and lands at the respawn point", saved_hp);
    AG->c.toxin = WORLD_TOXIN_NONE;
    CHECK(equip(life, OSRS_WEARPOS_RING), "a second ring of life worn");
    place(3100, 3790);
    AG->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)(hp99 / 10 + 5);
    world_toxin_poison_agent(W, 0, osrs_poison_severity(6));
    for (int t = 0; t < 5 && AG->p.current[OSRS_SKILL_HITPOINTS] == hp99 / 10 + 5; t++) tick();
    CHECK(AG->worn.obj[OSRS_WEARPOS_RING] == life && AG->p.current[OSRS_SKILL_HITPOINTS] * 10 <= hp99,
          "level %u Wilderness: past 30 the ring of life stays", world_agent_area(W, AG) & OSRS_WORLD_AREA_WILDY_LEVEL);
    AG->c.toxin = WORLD_TOXIN_NONE;
    AG->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)hp99;
    uint16_t phoenix = obj_named("jewl_necklace_of_phoenix");
    int enchant = 0;
    for (int r = 0; r < SKILL_ROW_COUNT; r++)
        enchant |= SKILL_ROWS[r].kind == SKILL_ROW_SPELL && SKILL_ROWS[r].out_count && SKILL_IO[SKILL_ROWS[r].io_first + SKILL_ROWS[r].in_count].obj == phoenix;
    CHECK(wm_item_of_obj(phoenix) != WM_NO_ITEM && enchant, "the phoenix necklace is on the GE and a recipe spell makes it");
    osrs_obj_inv_add(&AG->inv, phoenix, 1);
    place(2965, 3380);
    CHECK(equip(phoenix, OSRS_WEARPOS_FRONT) && AG->worn.obj[OSRS_WEARPOS_RING] == life, "phoenix necklace worn with the ring of life");
    int hp_before = hp99 / 5 + 12;
    AG->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)hp_before;
    AG->c.q->in[AG->c.in_n++] = (WorldHitIn){W->tick + 50, 0, 30, 0, 0};
    world_toxin_poison_agent(W, 0, osrs_poison_severity(12));
    for (int t = 0; t < 5 && AG->p.current[OSRS_SKILL_HITPOINTS] == hp_before; t++) tick();
    int healed = AG->p.current[OSRS_SKILL_HITPOINTS] - (hp_before - 12);
    CHECK(AG->worn.obj[OSRS_WEARPOS_FRONT] == OSRS_OBJ_NONE && healed >= hp99 * 3 / 10 && healed <= hp99 * 3 / 10 + 1 && AG->c.in_n == 0 &&
              AG->worn.obj[OSRS_WEARPOS_RING] == life,
          "a pulse of 12 to %d of %d: the necklace heals %d and crumbles, the pending hit is cleared, the ring of life stays", hp_before - 12, hp99, healed);
    AG->c.toxin = WORLD_TOXIN_NONE;
    AG->p.current[OSRS_SKILL_HITPOINTS] = (int16_t)hp99;

    printf("abyssal tentacle\n");
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    KRAKEN = obj_named("kraken_tentacle");
    uint16_t whip = obj_named("abyssal_whip"), tentacle = obj_named("abyssal_tentacle");
    osrs_obj_inv_add(&AG->inv, KRAKEN, 1);
    osrs_obj_inv_add(&AG->inv, whip, 1);
    tick();
    wealth = world_econ_wealth(&E->econ, W, 0);
    CHECK(use_on(KRAKEN, whip) && slot_of(tentacle) >= 0 && AG->inv.vars[slot_of(tentacle)] == 10000 && slot_of(whip) < 0 && slot_of(KRAKEN) < 0,
          "the kraken tentacle used on the abyssal whip makes an abyssal tentacle of 10,000 charges");
    CHECK(world_econ_wealth(&E->econ, W, 0) == wealth, "the tentacle is worth the kraken tentacle and its whip");
    AG->inv.vars[slot_of(tentacle)] = 3, AG->inv.rev = osrs_rev_next(AG->inv.rev);
    CHECK(wield(tentacle), "abyssal tentacle wielded");
    place(COWS_X, COWS_Y);
    MAX_LEVEL = 5;
    fight(tentacle_dry, 200);
    CHECK(tentacle_dry() && slot_of(KRAKEN) >= 0, "three attacks spend it: the kraken tentacle in the inventory, the hand empty");

    printf("barrows equipment\n");
    static const char* PIECE[4] = {"head", "body", "legs", "weapon"};
    static const uint32_t RATE[4] = {60, 90, 80, 100};
    char name[64];
    osrs_obj_inv_clear(&AG->inv);
    for (int k = 0; k < 4; k++) {
        snprintf(name, sizeof(name), "barrows_dharok_%s", PIECE[k]);
        DHAROK[k] = obj_named(name);
        snprintf(name, sizeof(name), "barrows_dharok_%s_broken", PIECE[k]);
        DHAROK_BROKEN[k] = obj_named(name);
        osrs_obj_inv_add(&AG->inv, DHAROK[k], 1);
    }
    place(3222, 3218);
    for (int k = 0; k < 4; k++) CHECK(equip(DHAROK[k], DHAROK_WEARPOS[k]), "undamaged Dharok's %s worn", PIECE[k]);
    place(COWS_X, COWS_Y);
    fight(helm_used, 100);
    for (int k = 0; k < 4; k++) {
        snprintf(name, sizeof(name), "barrows_dharok_%s_100", PIECE[k]);
        CHECK(AG->worn.obj[DHAROK_WEARPOS[k]] == obj_named(name) && AG->worn.vars[DHAROK_WEARPOS[k]] == 999,
              "entering combat takes Dharok's %s to its 100 stage with 999 of 1,000 points (vars %u)", PIECE[k], AG->worn.vars[DHAROK_WEARPOS[k]]);
    }
    CHECK(world_obj_value(AG->worn.obj[OSRS_WEARPOS_TORSO], 999) + 90 == wm_liquidation_value(DHAROK[1]),
          "a 100 stage body is worth the repaired body less its 90 coin repair");
    AG->worn.obj[OSRS_WEARPOS_HAT] = obj_named("barrows_dharok_head_50"), AG->worn.vars[OSRS_WEARPOS_HAT] = 251, AG->worn.rev = osrs_rev_next(AG->worn.rev);
    fight(helm_quarter, 200);
    CHECK(AG->worn.vars[OSRS_WEARPOS_HAT] == 250 && AG->worn.obj[OSRS_WEARPOS_HAT] == obj_named("barrows_dharok_head_25"),
          "90 ticks of combat later the helm spends a point: 251 -> 250 is the 25 stage");
    AG->worn.vars[OSRS_WEARPOS_HAT] = 1, AG->worn.rev = osrs_rev_next(AG->worn.rev);
    fight(helm_broken, 200);
    CHECK(helm_broken() && !AG->worn.vars[OSRS_WEARPOS_HAT], "its last point leaves Dharok's helm 0 worn");
    CHECK(osrs_obj_equip(DHAROK_BROKEN[0])->bonus[OSRS_OBJ_BONUS_DEFENCE_STAB] == 0, "Dharok's helm 0 has no bonuses");
    uint32_t expect = 0;
    for (int k = 0; k < 4; k++) {
        expect += (1000 - AG->worn.vars[DHAROK_WEARPOS[k]]) * RATE[k];
        int s = -1;
        for (int i = 0; i < WOBS_WORN; i++)
            if (WORLD_GEAR_WEARPOS[i] == DHAROK_WEARPOS[k]) s = i;
        act[WHEAD_EQUIP] = WACT_SLOT + s;
        tick();
    }
    uint32_t price = 0;
    for (int s = 0; s < OSRS_INVENTORY_SIZE; s++) price += world_repair_price(&AG->inv, s);
    CHECK(price == expect, "repair price %u: points lost times 60, 90, 80 and 100 coins (the broken helm 60,000)", price);
    osrs_obj_inv_add(&AG->inv, WE_OBJ_COINS, 1000000);
    coins = osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS);
    uint32_t bob = WORLD_NONE32;
    for (uint32_t i = 0; i < W->s->npc_spawn_count && bob == WORLD_NONE32; i++)
        if (world_npc_type(W, i) == WORLD_REPAIR_NPC) bob = i;
    CHECK(bob != WORLD_NONE32, "Bob spawns in the world");
    if (bob != WORLD_NONE32) place(W->npcs[bob].x + 1, W->npcs[bob].y);
    CHECK(npc_op(WORLD_REPAIR_NPC, WORLD_REPAIR_OP, all_repaired) && coins - osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS) == price,
          "Bob's Repair restores all four for %u coins", coins - osrs_obj_inv_count(&AG->inv, WE_OBJ_COINS));
    int body = slot_of(DHAROK[1]);
    AG->inv.obj[body] = obj_named("barrows_dharok_body_75"), AG->inv.vars[body] = 600, AG->inv.rev = osrs_rev_next(AG->inv.rev);
    tick();
    CHECK(inv_op(obj_named("barrows_dharok_body_75"), 5) && ground_count(DHAROK_BROKEN[1], 0) == 1, "a dropped 75 body lands as Dharok's platebody 0");

    printf("ring of recoil and ring of suffering\n");
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    osrs_obj_inv_add(&AG->inv, WORLD_RING_OF_RECOIL_OBJ, 1);
    tick();
    CHECK(equip(WORLD_RING_OF_RECOIL_OBJ, OSRS_WEARPOS_RING), "ring of recoil worn");
    AG->c.recoil_used = 38;
    place(COWS_X, COWS_Y);
    int recoils = 0;
    for (int t = 0; t < 600 && !ring_gone(); t++) {
        AG->p.current[OSRS_SKILL_DEFENCE] = 1;
        fight(never, 1);
        recoils += recoils_queued();
    }
    CHECK(ring_gone() && recoils == 2 && !AG->c.recoil_used, "with 38 points spent two recoils shatter the ring (%d recoils)", recoils);
    osrs_obj_inv_add(&AG->inv, WORLD_RING_OF_RECOIL_OBJ, 1);
    AG->c.recoil_used = 10;
    tick();
    CHECK(inv_op(WORLD_RING_OF_RECOIL_OBJ, WORLD_RECOIL_BREAK_OP) && slot_of(WORLD_RING_OF_RECOIL_OBJ) < 0 && !AG->c.recoil_used,
          "Break shatters a ring and the next one has its 40 points");
    uint16_t suffering = obj_named("zenyte_ring_enchanted"), suffering_r = obj_named("zenyte_ring_enchanted_recoil");
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_inv_add(&AG->inv, suffering, 1);
    osrs_obj_inv_add(&AG->inv, osrs_obj_cert_link(WORLD_RING_OF_RECOIL_OBJ), 3);
    osrs_obj_inv_add(&AG->inv, WORLD_RING_OF_RECOIL_OBJ, 2);
    AG->c.recoil_used = 5;
    tick();
    CHECK(use_on(osrs_obj_cert_link(WORLD_RING_OF_RECOIL_OBJ), suffering) && slot_of(suffering_r) >= 0 && AG->inv.vars[slot_of(suffering_r)] == 120 &&
              AG->c.recoil_used == 5,
          "3 noted rings of recoil charge the ring of suffering (r) to 120 without touching recoil_used");
    CHECK(use_on(WORLD_RING_OF_RECOIL_OBJ, suffering_r) && AG->inv.vars[slot_of(suffering_r)] == 195 && slot_of(WORLD_RING_OF_RECOIL_OBJ) < 0 &&
              !AG->c.recoil_used,
          "2 unnoted rings with recoil_used == 5 add 35 + 40 = 75 -> 195 charges and reset recoil_used");
    osrs_obj_inv_add(&AG->inv, WORLD_RING_OF_RECOIL_OBJ, 1);
    AG->c.recoil_used = 39;
    tick();
    CHECK(use_on(WORLD_RING_OF_RECOIL_OBJ, suffering_r) && AG->inv.vars[slot_of(suffering_r)] == 196 && slot_of(WORLD_RING_OF_RECOIL_OBJ) < 0 &&
              !AG->c.recoil_used,
          "1 unnoted ring with recoil_used == 39 adds +1 charge -> 196 and resets recoil_used");
    CHECK(equip(suffering_r, OSRS_WEARPOS_RING), "ring of suffering (r) worn");
    recoils = 0;
    for (int t = 0; t < 600 && recoils < 3; t++) {
        AG->p.current[OSRS_SKILL_DEFENCE] = 1;
        fight(never, 1);
        recoils += recoils_queued();
    }
    CHECK(recoils >= 3 && AG->worn.vars[OSRS_WEARPOS_RING] == 196u - (uint32_t)recoils && !AG->c.recoil_used,
          "each recoil spends one of its charges (%d recoils, %u left)", recoils, AG->worn.vars[OSRS_WEARPOS_RING]);


    printf("poison and venom\n");
    AG->p.current[OSRS_SKILL_DEFENCE] = 99;
    osrs_obj_inv_clear(&AG->inv);
    osrs_obj_worn_clear(&AG->worn);
    osrs_obj_inv_put(&AG->inv, WORLD_BLOWPIPE_OBJ, world_bp_vars(world_bp_dart_type(DARTS), 500, 500));
    osrs_obj_inv_put(&AG->inv, HELM_CHARGED, 5000);
    tick();
    CHECK(wield(WORLD_BLOWPIPE_OBJ) && equip(HELM_CHARGED, OSRS_WEARPOS_HAT), "loaded blowpipe and charged serpentine helm worn");
    uint32_t prey = WORLD_NONE32, poisoner = WORLD_NONE32;
    int best_prey = 1 << 30, best_poisoner = 1 << 30, venomous = 0;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        const WorldNpcCombat* c = &W->combat.npc[i];
        uint32_t tile = W->s->npc_spawns[i].tile, x = osrs_world_tile_x(tile), y = osrs_world_tile_y(tile);
        if (c->def == WORLD_NONE16 || !OSRS_NPC_DEFS[c->def].attack_op || osrs_world_tile_plane(tile) ||
            (world_area_at(W, x, y, 0) & OSRS_WORLD_AREA_WILDERNESS))
            continue;
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[c->def];
        venomous += (d->flags & OSRS_NPC_VENOMOUS) != 0;
        int dist = abs((int)x - 3222) + abs((int)y - 3218);
        if (!(d->flags & (OSRS_NPC_IMMUNE_VENOM | OSRS_NPC_IMMUNE_POISON)) && d->hp >= 120 && d->combat_level <= 120 && dist < best_prey) best_prey = dist, prey = i;
        if (d->poison && dist < best_poisoner) best_poisoner = dist, poisoner = i;
    }
    printf("  prey spawn %u (npc %u), poisoner spawn %u (npc %u), %d venomous spawns on the surface\n", prey, world_npc_type(W, prey), poisoner,
           world_npc_type(W, poisoner), venomous);
    place(W->npcs[prey].x + 3, W->npcs[prey].y);
    for (int t = 0; t < 60 && W->combat.npc[prey].toxin != WORLD_TOXIN_VENOM; t++) {
        attack_if_available(prey);
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        tick();
    }
    CHECK(W->combat.npc[prey].toxin == WORLD_TOXIN_VENOM, "a damaging blowpipe hit with the helm worn envenoms the NPC");
    world_attack_stop(W, 0);
    AG->c.auto_retaliate = 0;
    int pulses[2] = {-1, -1};
    for (int t = 0, k = 0; t < 70 && k < 2 && world_npc_targetable(&W->npcs[prey]); t++) {
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        tick();
        int d = hit_damage(WORLD_ENTITY_NPC | prey, WORLD_ENTITY_NPC | prey);
        if (d >= 0) pulses[k++] = d;
    }
    CHECK(pulses[0] == 6 && pulses[1] == 8, "its venom pulses 6 then 8 (%d, %d)", pulses[0], pulses[1]);

    osrs_obj_worn_clear(&AG->worn);
    osrs_obj_inv_clear(&AG->inv);
    AG->p.current[OSRS_SKILL_DEFENCE] = 1;
    const OsrsNpcDef* pd = &OSRS_NPC_DEFS[W->combat.npc[poisoner].def];
    place(W->npcs[poisoner].x + 1, W->npcs[poisoner].y);
    for (int t = 0; t < 200 && AG->c.toxin != WORLD_TOXIN_POISON; t++) {
        attack_if_available(poisoner);
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        tick();
    }
    CHECK(AG->c.toxin == WORLD_TOXIN_POISON && AG->c.toxin_level == osrs_poison_severity(pd->poison) - 1,
          "an accurate hit of a poisonous NPC (first pulse %d) poisons the agent, its first pulse at once (severity %u)", pd->poison, AG->c.toxin_level);
    world_attack_stop(W, 0);
    place(3222, 3218);
    int pulse = -1;
    for (int t = 0; t < 31 && pulse < 0; t++) {
        tick();
        pulse = hit_damage(0, 0);
    }
    CHECK(pulse == osrs_poison_damage(osrs_poison_severity(pd->poison) - 1), "the next pulse comes a period later (%d)", pulse);
    CHECK(obs()[WOBS_SELF_TOXIN] == 6 * osrs_poison_damage(AG->c.toxin_level) && obs()[WOBS_SELF_TOXIN_TICKS] == 8 * (AG->c.q->toxin_tick - W->tick),
          "the toxin bytes read the poison's next pulse x6 and the ticks to it x8 (%u, %u)", obs()[WOBS_SELF_TOXIN], obs()[WOBS_SELF_TOXIN_TICKS]);
    osrs_obj_inv_add(&AG->inv, obj_named("4doseantipoison"), 1);
    tick();
    CHECK(drink(obj_named("4doseantipoison")) && AG->c.toxin == WORLD_TOXIN_NONE && AG->c.q->poison_immune_until == W->tick + 150,
          "an antipoison cures it with 90 seconds of immunity");
    world_toxin_poison_agent(W, 0, 30);
    CHECK(AG->c.toxin == WORLD_TOXIN_NONE, "no poison while immune");
    AG->c.q->poison_immune_until = 0;
    world_toxin_venom_agent(W, 0);
    for (int t = 0, k = 0; t < 62 && k < 2; t++) {
        tick();
        int d = hit_damage(0, 0);
        if (d >= 0) pulses[k++] = d;
    }
    CHECK(pulses[0] == 6 && pulses[1] == 8 && AG->c.toxin_level == 2, "the agent's venom pulses 6 then 8");
    CHECK(obs()[WOBS_SELF_TOXIN] == 128 + 6 * 10 && obs()[WOBS_SELF_TOXIN_TICKS] == 8 * (AG->c.q->toxin_tick - W->tick),
          "the toxin bytes read venom's next pulse, 10, x6 + 128 (%u, %u)", obs()[WOBS_SELF_TOXIN], obs()[WOBS_SELF_TOXIN_TICKS]);
    osrs_obj_inv_add(&AG->inv, obj_named("4dose2antipoison"), 1);
    osrs_obj_inv_add(&AG->inv, obj_named("antivenom4"), 1);
    for (int t = 0; t < 3; t++) tick();
    CHECK(drink(obj_named("4dose2antipoison")) && AG->c.toxin == WORLD_TOXIN_POISON && AG->c.toxin_level == osrs_poison_severity(8) &&
              AG->c.q->poison_immune_until <= W->tick,
          "a superantipoison only turns the venom into poison of its last pulse, 8");
    for (int t = 0; t < 3; t++) tick();
    CHECK(drink(obj_named("antivenom4")) && AG->c.toxin == WORLD_TOXIN_NONE && AG->c.q->venom_immune_until == W->tick + 60,
          "an anti-venom cures it with 36 seconds of venom immunity");
    CHECK(!obs()[WOBS_SELF_TOXIN] && !obs()[WOBS_SELF_TOXIN_TICKS], "cured, the toxin bytes read 0");
    world_toxin_venom_agent(W, 0);
    CHECK(AG->c.toxin == WORLD_TOXIN_NONE, "no venom while immune");
    AG->c.q->venom_immune_until = AG->c.q->poison_immune_until = 0;
    osrs_obj_inv_put(&AG->inv, HELM_CHARGED, 100);
    tick();
    CHECK(equip(HELM_CHARGED, OSRS_WEARPOS_HAT), "charged serpentine helm worn");
    world_toxin_venom_agent(W, 0);
    world_toxin_poison_agent(W, 0, 30);
    CHECK(AG->c.toxin == WORLD_TOXIN_NONE, "the charged serpentine helm keeps poison and venom off");

    CHECK(!illegal, "%d masked classes were sent", illegal);
    wenv_free(&v);
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
