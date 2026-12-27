/* Scripted bots (ocean/osrs_world/world_bot.h) in one osrs_world world, driven through the action heads.
   run_world_bots [TICKS=20000] [PER_KIND=2] [SEED=73]: every agent a fresh account at the Lumbridge spawn, no retirement before TICKS.
   Per bot: levels and xp gained per skill, items gained outside the bank/shop/GE/trade windows, items entering and leaving inventory
   through the shop and GE (including escrow and refunds), econ tallies, deaths, food eaten, ticks per activity and stuck events.
   Ends with the bot and env time per step and a hash of every agent's
   xp, inventory and tallies. With TICKS >= 20000 it exits 1 when a bot's loop did not close (its skills gained no level, or it
   never banked, sold at the shop or posted its GE offer). GE fills require another player. At any length it fails when a bot not blind holds one activity
   STALL_TICKS with no xp, inventory or quest state change (a click loop: the quester cycling two dialogue menus). WBOT_TRACE=1 prints activity changes and stuck events as
   they happen, WBOT_WATCH=k agent k's sim state every 50 ticks, WBOT_DEATHS=1 prints every death with the nearest npc in combat, WBOT_STRIP=1 strips every account to (7 a) mod 26 coins: no kit, empty bank. */
#include "ocean/osrs/tests/world_bot_fixture.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"

#define MAX_TRACK 64
#define STALL_TICKS 3000

typedef struct {
    uint16_t obj[MAX_TRACK];
    int64_t n[MAX_TRACK];
    int used;
} Ledger;

static void ledger_add(Ledger* l, uint16_t obj, int64_t n) {
    for (int i = 0; i < l->used; i++)
        if (l->obj[i] == obj) {
            l->n[i] += n;
            return;
        }
    if (l->used == MAX_TRACK) world_abort("run_world_bots: ledger full");
    l->obj[l->used] = obj, l->n[l->used++] = n;
}

static void ledger_print(const char* what, const Ledger* l) {
    printf("    %s:", what);
    for (int i = 0; i < l->used; i++)
        if (l->n[i]) printf(" %s=%lld", l->obj[i] == WORLD_ENV_COINS ? "coins" : osrs_obj_gameval_name(l->obj[i]), (long long)l->n[i]);
    printf("\n");
}

#define MAX_DOING 32

typedef struct {
    const char* what[MAX_DOING];
    uint32_t ticks[MAX_DOING];
    int used;
} Doing;

static void doing_add(Doing* d, const char* what) {
    for (int i = 0; i < d->used; i++)
        if (d->what[i] == what) {
            d->ticks[i]++;
            return;
        }
    if (d->used == MAX_DOING) world_abort("run_world_bots: activity table full");
    d->what[d->used] = what, d->ticks[d->used++] = 1;
}

static uint32_t held(const OsrsObjInventory* inv, uint16_t obj) { return osrs_obj_inv_count(inv, obj); }

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

int main(int argc, char** argv) {
    int ticks = argc > 1 ? atoi(argv[1]) : 20000, per_kind = argc > 2 ? atoi(argv[2]) : 2;
    const char* seed = argc > 3 ? argv[3] : "73";
    if (per_kind < 1 || per_kind > WORLD_MAX_AGENTS / WBOT_KINDS) world_abort("run_world_bots: PER_KIND outside the diagnostic's agent capacity");
    int n = per_kind * WBOT_KINDS;
    char life[64], seed_kv[64];
    snprintf(life, sizeof(life), "env.life_ticks=%d", ticks + 10);
    snprintf(seed_kv, sizeof(seed_kv), "env.seed=%s", seed);
    const char* over[] = {life, seed_kv, "env.score_world_every=0"};
    WenvVec v = wenv_make(1, n, 1, over, 3);
    Env* env = &v.envs[0];
    World* w = env->world;
    WbotStatic* bs = wenv_bot_static();
    printf("sites %u, fields %u, axes %u, bronze %s + %s -> %s\n", bs->n_sites, bs->n_fields, bs->n_axe, osrs_obj_gameval_name(bs->copper), osrs_obj_gameval_name(bs->tin),
           osrs_obj_gameval_name(bs->bar));
    for (int i = 0; i < bs->n_axe; i++)
        printf("  axe %s wc %u: %s\n", osrs_obj_gameval_name(bs->axe_obj[i]), bs->axe_level[i], wbot_ge_obj(bs->axe_obj[i]) ? "listed" : "not on the GE");
    for (int t = 0; t < WBOT_TOOLS; t++)
        printf("  tool %s: shop %u at %d,%d, %u gp\n", osrs_obj_gameval_name(bs->seller[t].obj), bs->seller[t].shop, bs->seller[t].x, bs->seller[t].y, bs->seller[t].price);
    for (int k = 0; k < WBOT_KINDS; k++) printf("  %s: %u work sites\n", WBOT_KIND_NAME[k], bs->n_work[k]);
    WbotState* bots = (WbotState*)calloc((size_t)n, sizeof(WbotState));
    Ledger *gained = calloc((size_t)n, sizeof(Ledger)), *sold = calloc((size_t)n, sizeof(Ledger)), *bought = calloc((size_t)n, sizeof(Ledger));
    Doing *doing = calloc((size_t)n, sizeof(Doing)), *died = calloc((size_t)n, sizeof(Doing));
    uint32_t deaths[WORLD_MAX_AGENTS] = {0}, eats[WORLD_MAX_AGENTS] = {0}, quest_at[WORLD_MAX_AGENTS][WBOT_QUESTS] = {{0}}, quest_kills[WORLD_MAX_AGENTS][WBOT_QUESTS] = {{0}},
             first_xp[WORLD_MAX_AGENTS] = {0};
    uint32_t start_xp[WORLD_MAX_AGENTS][OSRS_SKILL_COUNT];
    for (int a = 0; a < n; a++) {
        if (getenv("WBOT_STRIP")) {
            osrs_obj_inv_clear(&w->agents[a].inv);
            wb_clear(&env->econ.banks[a]);
            if (a * 7 % 26) osrs_obj_inv_add(&w->agents[a].inv, WORLD_ENV_COINS, (uint32_t)(a * 7 % 26));
            wobs_invalidate(env->obs, (uint32_t)a);
            world_env_observe(env, (uint32_t)a);
        }
        wbot_init(bs, &bots[a], (WbotKind)(a % WBOT_KINDS));
        memcpy(start_xp[a], w->agents[a].p.xp_tenths, sizeof(start_xp[a]));
    }
    OsrsObjInventory before[WORLD_MAX_AGENTS];
    uint8_t modal_before[WORLD_MAX_AGENTS];
    uint8_t unfilled_buy[WORLD_MAX_AGENTS] = {0};
    uint32_t shown[WORLD_MAX_AGENTS] = {0};
    const char* last[WORLD_MAX_AGENTS] = {0};
    int fails = 0;
    uint64_t sig[WORLD_MAX_AGENTS] = {0};
    uint32_t since[WORLD_MAX_AGENTS] = {0};
    int trace = getenv("WBOT_TRACE") != NULL, watch = getenv("WBOT_WATCH") ? atoi(getenv("WBOT_WATCH")) : -1;
    uint64_t bot_ns = 0, env_ns = 0;
    for (int t = 0; t < ticks; t++) {
        for (int a = 0; a < n && trace; a++)
            for (; shown[a] < bots[a].n_ev; shown[a]++) {
                const WbotEvent* ev = &bots[a].ev[shown[a] % WBOT_EVENTS];
                printf("  [bot %d t=%u] at %d,%d: %s\n", a, ev->tick, ev->x, ev->y, ev->what);
            }
        int acts[WORLD_MAX_AGENTS][WHEAD_N];
        uint64_t t0 = now_ns();
        for (int a = 0; a < n; a++) wbot_act(bs, &bots[a], w, (uint32_t)a, env->agents[a].observations, env->agents[a].action_mask, acts[a]);
        uint64_t t1 = now_ns();
        bot_ns += t1 - t0;
        for (int a = 0; a < n; a++) {
            const int* act = acts[a];
            for (int h = 0; h < WHEAD_N; h++) env->agents[a].actions[h] = (float)act[h];
            if (trace && (last[a] != bots[a].doing || act[WHEAD_IFACE]))
                last[a] = bots[a].doing, printf("  [bot %d t=%d] at %d,%d %s iface %d count %d primary %d\n", a, t, w->agents[a].p.x, w->agents[a].p.y, bots[a].doing,
                       act[WHEAD_IFACE], act[WHEAD_COUNT], act[WHEAD_PRIMARY]);
            if (a == watch && t % 50 == 0) {
                const WorldAgent* ag = &w->agents[a];
                printf("  watch t=%d at %d,%d %s ix %u handle %u route %u/%u hp %d used %d modal %u msg %u act %d,%d,%d\n", t, ag->p.x, ag->p.y,
                       bots[a].doing, ag->ix.kind, ag->ix.handle, ag->route_i, ag->route_n, ag->p.current[OSRS_SKILL_HITPOINTS],
                       OSRS_INVENTORY_SIZE - osrs_obj_inv_free_slots(&ag->inv), ag->modal, ag->message, act[WHEAD_PRIMARY], act[WHEAD_INV], act[WHEAD_IFACE]);
            }
            doing_add(&doing[a], bots[a].doing);
            const WorldAgent* g = &w->agents[a];
            uint64_t sg = osrs_world_fnv(osrs_world_fnv(osrs_world_fnv(OSRS_WORLD_FNV_SEED, g->p.xp_tenths, sizeof(g->p.xp_tenths)), &g->inv, offsetof(OsrsObjInventory, rev)), g->quest, sizeof(*g->quest));
            if (sg != sig[a] || bots[a].blind) sig[a] = sg, since[a] = (uint32_t)t;
            else if (t - since[a] == STALL_TICKS)
                printf("STALL FAIL bot %d %s: [%s] %d ticks with no xp, inventory or quest change, at %d,%d,%d\n", a, WBOT_KIND_NAME[bots[a].kind], bots[a].doing,
                       STALL_TICKS, g->p.x, g->p.y, g->plane), fails++;
            before[a] = w->agents[a].inv;
            modal_before[a] = w->agents[a].modal;
            if (modal_before[a] == WORLD_MODAL_GE) {
                int ge = act[WHEAD_IFACE] - WIF_GE;
                if (ge >= 0 && ge < WOBS_GE * WOBS_GE_OPS && ge % WOBS_GE_OPS == WOBS_GE_ABORT) {
                    const uint8_t* slot = env->agents[a].observations + WOBS_GE_AT + (ge / WOBS_GE_OPS) * WOBS_GE_BYTES;
                    if (slot[2] == 128 && !slot[3]) unfilled_buy[a] = 1;
                }
            }
        }
        uint64_t t2 = now_ns();
        wenv_step(&v);
        env_ns += now_ns() - t2;
        for (int a = 0; a < n; a++) {
            if (w->tally[a].deaths != deaths[a] && getenv("WBOT_DEATHS")) {
                const WorldAgent* ag = &w->agents[a];
                uint32_t near = 0, nd = 1u << 30;
                for (uint32_t i = 0; i < w->s->npc_spawn_count; i++) {
                    uint32_t d = (uint32_t)wbot_cheb(w->npcs[i].x, w->npcs[i].y, ag->p.x, ag->p.y);
                    if (w->npcs[i].mode == WORLD_NPC_COMBAT && d < nd) nd = d, near = i;
                }
                uint16_t npc = w->s->npc_spawns[near].npc;
                printf("  [bot %d t=%d] %s died at %d,%d while %s, nearest npc in combat %s at %u\n", a, t, WBOT_KIND_NAME[bots[a].kind], ag->p.x, ag->p.y,
                       bots[a].doing, osrs_npc_has_def(npc) ? OSRS_NPC_DEF_NAMES[osrs_npc_def_index(npc)][0] : "?", nd);
            }
            if (w->tally[a].deaths != deaths[a]) deaths[a] = w->tally[a].deaths, doing_add(&died[a], bots[a].doing);
            if (!first_xp[a]) {
                int s0 = WBOT_KIND_SKILLS[bots[a].kind][0], s1 = WBOT_KIND_SKILLS[bots[a].kind][1];
                if (w->agents[a].p.xp_tenths[s0] > start_xp[a][s0] || w->agents[a].p.xp_tenths[s1] > start_xp[a][s1]) first_xp[a] = (uint32_t)t + 1;
            }
            for (int q = 0; q < WBOT_QUESTS; q++)
                if (!quest_at[a][q] && osrs_quest_status(w->agents[a].quest, WBOT_QUEST_LIST[q]) == OSRS_QUEST_DONE)
                    quest_at[a][q] = (uint32_t)t + 1, quest_kills[a][q] = w->tally[a].kills;
            const OsrsObjInventory* now = &w->agents[a].inv;
            int eat = acts[a][WHEAD_EAT] - 1;
            eats[a] += eat >= 0 && (now->obj[eat] != before[a].obj[eat] || now->count[eat] != before[a].count[eat]);
            uint16_t seen[OSRS_INVENTORY_SIZE * 2];
            int ns = 0;
            for (int i = 0; i < OSRS_INVENTORY_SIZE; i++) {
                if (now->obj[i] != OSRS_OBJ_NONE) seen[ns++] = now->obj[i];
                if (before[a].obj[i] != OSRS_OBJ_NONE) seen[ns++] = before[a].obj[i];
            }
            for (int i = 0; i < ns; i++) {
                int dup = 0;
                for (int j = 0; j < i; j++) dup |= seen[j] == seen[i];
                if (dup) continue;
                int64_t d = (int64_t)held(now, seen[i]) - (int64_t)held(&before[a], seen[i]);
                int m = modal_before[a];
                if (!d) continue;
                if (m == WORLD_MODAL_SHOP || m == WORLD_MODAL_GE) ledger_add(d < 0 ? &sold[a] : &bought[a], seen[i], d < 0 ? -d : d);
                else if (m != WORLD_MODAL_BANK && m != WORLD_MODAL_TRADE && d > 0) ledger_add(&gained[a], seen[i], d);
            }
        }
    }
    uint64_t hash = OSRS_WORLD_FNV_SEED;
    for (int a = 0; a < n; a++) {
        const WorldAgent* ag = &w->agents[a];
        const WorldTally* y = &w->tally[a];
        const WbotState* b = &bots[a];
        int levels = 0;
        for (int s = 0; s < OSRS_SKILL_COUNT; s++)
            levels += osrs_level_for_xp_tenths(ag->p.xp_tenths[s]) - osrs_level_for_xp_tenths(start_xp[a][s]);
        printf("bot %d %s: +%d levels, first_xp %u, at %d,%d,%d, deaths %u, eats %u, kills %u, quests %u\n", a, WBOT_KIND_NAME[b->kind], levels, first_xp[a], ag->p.x, ag->p.y, ag->plane, y->deaths, eats[a], y->kills,
               y->quests_done);
        for (int q = 0; q < WBOT_QUESTS && b->kind == WBOT_QUEST; q++)
            if (quest_at[a][q]) printf("    quest %u done at tick %u, %u kills by then\n", WBOT_QUEST_LIST[q], quest_at[a][q], quest_kills[a][q]);
        printf("    xp:");
        for (int s = 0; s < WTEL_SKILLS; s++) {
            uint32_t d = ag->p.xp_tenths[s] - start_xp[a][s];
            if (d) printf(" %s %d->%d (+%.1f)", WTEL_SKILL_NAME[s], osrs_level_for_xp_tenths(start_xp[a][s]), osrs_level_for_xp_tenths(ag->p.xp_tenths[s]), d / 10.0);
        }
        printf("\n");
        ledger_print("gained", &gained[a]);
        ledger_print("shop/GE out", &sold[a]);
        ledger_print("shop/GE in", &bought[a]);
        printf("    GE fills: units bought %llu sold %llu\n", (unsigned long long)y->ge_units_bought, (unsigned long long)y->ge_units_sold);
        printf("    econ: bank_opens %u bank_moves %u shop_opens %u shop_sells %u shop_buys %u coins_shop %llu ge_opens %u ge_offers %u ge_collects %u "
               "coins_ge %llu drops %u bank_used %u bank_value %llu\n",
               y->opens[WORLD_MODAL_BANK], y->bank_moves, y->opens[WORLD_MODAL_SHOP], y->shop_sells, y->shop_buys, (unsigned long long)y->coins_shop,
               y->opens[WORLD_MODAL_GE], y->ge_offers, y->ge_collects, (unsigned long long)y->coins_ge, y->drops, env->econ.banks[a].used,
               (unsigned long long)env->econ.banks[a].value);
        printf("    ticks:");
        for (int i = 0; i < doing[a].used; i++) printf(" [%s] %u", doing[a].what[i], doing[a].ticks[i]);
        printf("\n    deaths:");
        for (int i = 0; i < died[a].used; i++) printf(" [%s] %u", died[a].what[i], died[a].ticks[i]);
        printf("\n");
        for (uint32_t e = b->n_ev > WBOT_EVENTS ? b->n_ev - WBOT_EVENTS : 0; e < b->n_ev; e++) {
            const WbotEvent* ev = &b->ev[e % WBOT_EVENTS];
            printf("    stuck t=%u at %d,%d: %s\n", ev->tick, ev->x, ev->y, ev->what);
        }
        if (b->n_ev) printf("    stuck events total %u\n", b->n_ev);
        hash = osrs_world_fnv(hash, ag->p.xp_tenths, sizeof(ag->p.xp_tenths));
        hash = osrs_world_fnv(hash, &ag->inv, offsetof(OsrsObjInventory, rev));
        hash = osrs_world_fnv(hash, y, sizeof(*y));
        int gain[OSRS_SKILL_COUNT];
        for (int s = 0; s < OSRS_SKILL_COUNT; s++) gain[s] = osrs_level_for_xp_tenths(ag->p.xp_tenths[s]) - osrs_level_for_xp_tenths(start_xp[a][s]);
        const char* fail = b->kind == WBOT_WOODCUT     ? (!gain[OSRS_SKILL_WOODCUTTING] ? "no woodcutting level" : !y->bank_moves ? "nothing banked" : NULL)
                           : b->kind == WBOT_FISH_COOK ? (!gain[OSRS_SKILL_FISHING] ? "no fishing level" : !gain[OSRS_SKILL_COOKING] ? "no cooking level"
                                                          : !y->bank_moves          ? "nothing banked" : NULL)
                           : b->kind == WBOT_MINE_SMELT ? (!gain[OSRS_SKILL_MINING] ? "no mining level" : !gain[OSRS_SKILL_SMITHING] ? "no smithing level"
                                                           : !y->shop_sells        ? "nothing sold at the shop" : NULL)
                           : b->kind == WBOT_GE_TRADE ? (!gain[OSRS_SKILL_WOODCUTTING] ? "no woodcutting level" : !y->ge_offers ? "no GE offer" : NULL)
                           : b->kind == WBOT_FIREMAKE ? (!gain[OSRS_SKILL_FIREMAKING] ? "no firemaking level" : NULL)
                           : b->kind == WBOT_THIEVE   ? (!gain[OSRS_SKILL_THIEVING] ? "no thieving level" : NULL)
                           : b->kind == WBOT_PRAYER   ? (!gain[OSRS_SKILL_PRAYER] ? "no prayer level" : NULL)
                           : b->kind == WBOT_SMITH    ? (!gain[OSRS_SKILL_SMITHING] ? "no smithing level" : !y->bank_moves ? "nothing banked" : NULL)
                           : b->kind == WBOT_CRAFT    ? (!gain[OSRS_SKILL_CRAFTING] ? "no crafting level" : NULL)
                           : b->kind == WBOT_SPIN     ? (!gain[OSRS_SKILL_CRAFTING] ? "no crafting level" : !y->bank_moves ? "nothing banked" : NULL)
                           : b->kind == WBOT_QUEST    ? (!y->quests_done ? "no quest done" : NULL)
                           : b->kind == WBOT_RUNES    ? (!gain[OSRS_SKILL_RUNECRAFT] ? "no runecraft level" : NULL)
                           : b->kind == WBOT_COMBAT       ? (!gain[OSRS_SKILL_ATTACK] && !gain[OSRS_SKILL_STRENGTH] && !gain[OSRS_SKILL_DEFENCE] ? "no melee level"
                                                             : !eats[a]                ? "never ate" : NULL)
                           : b->kind == WBOT_FLETCH       ? (!gain[OSRS_SKILL_FLETCHING] ? "no fletching level" : !y->bank_moves ? "nothing banked" : NULL)
                           : b->kind == WBOT_MAGIC        ? (!gain[OSRS_SKILL_MAGIC] ? "no magic level" : NULL)
                           : b->kind == WBOT_RANGED       ? (!gain[OSRS_SKILL_RANGED] ? "no ranged level" : NULL)
                           : b->kind == WBOT_AGILITY      ? (!gain[OSRS_SKILL_AGILITY] ? "no agility level" : NULL)
                           : b->kind == WBOT_SLAYER       ? (!gain[OSRS_SKILL_SLAYER] ? "no slayer level" : NULL)
                           : b->kind == WBOT_FARMING      ? (!gain[OSRS_SKILL_FARMING] ? "no farming level" : NULL)
                           : b->kind == WBOT_HUNTER       ? (!gain[OSRS_SKILL_HUNTER] ? "no hunter level" : NULL)
                           : b->kind == WBOT_CONSTRUCTION ? (!gain[OSRS_SKILL_CONSTRUCTION] ? "no construction level" : NULL)
                                                          : (!gain[OSRS_SKILL_HERBLORE] ? "no herblore level" : NULL);
        if (fail && ticks >= 20000) {
            if ((b->kind == WBOT_RUNES || b->kind == WBOT_HERBLORE) && unfilled_buy[a] && y->ge_collects && !y->ge_units_bought)
                printf("NO GE PURCHASE bot %d %s: %s\n", a, WBOT_KIND_NAME[b->kind], fail);
            else printf("LOOP FAIL bot %d %s: %s\n", a, WBOT_KIND_NAME[b->kind], fail), fails++;
        }
    }
    printf("bot policy %.0f ns per bot-step, env step %.0f ns per agent-step (1 thread)\n", (double)bot_ns / ((double)ticks * n),
           (double)env_ns / ((double)ticks * n));
    printf("hash %016llx\n", (unsigned long long)hash);
    free(bots), free(gained), free(sold), free(bought), free(doing), free(died);
    wbot_static_free(bs);
    wenv_free(&v);
    return fails != 0;
}
