/* osrs_world env contracts on the real world.bin (OSRS_WORLD_BIN), driven as the trainer drives it:
   byte budget, masked-random fuzz (every record id inside its type table, every mask head with a legal noop), retirement and same-tick
   respawn, and byte-identical obs, mask, reward and terminal streams at 1 and 4 threads. Build with -fopenmp. */
#include "ocean/osrs/tests/world_env_fixture.h"
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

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

static int record_ids_in_tables(const uint8_t* obs) {
    static const struct {
        int at, n, bytes, rows;
    } blocks[] = {
        {WOBS_INV_AT, WOBS_INV, WOBS_INV_BYTES, WTAB_ITEM_ROWS},     {WOBS_WORN_AT, WOBS_WORN, WOBS_WORN_BYTES, WTAB_ITEM_ROWS},
        {WOBS_NPC_AT, WOBS_NPCS, WOBS_NPC_BYTES, WTAB_NPC_ROWS},      {WOBS_PLAYER_AT, WOBS_PLAYERS, WOBS_PLAYER_BYTES, WTAB_PLAYER_ROWS},
        {WOBS_LOC_AT, WOBS_LOCS, WOBS_LOC_BYTES, WTAB_LOC_ROWS},      {WOBS_OBJ_AT, WOBS_OBJS, WOBS_OBJ_BYTES, WTAB_ITEM_ROWS},
        {WOBS_GE_AT, WOBS_GE, WOBS_GE_BYTES, WTAB_ITEM_ROWS},         {WOBS_MREC_AT, WOBS_MREC, WOBS_MREC_BYTES, WTAB_ITEM_ROWS},
        {WOBS_SLAYER_AT, 1, WOBS_SLAYER_BYTES, WTAB_NPC_ROWS},
    };
    for (size_t b = 0; b < sizeof(blocks) / sizeof(blocks[0]); b++)
        for (int k = 0; k < blocks[b].n; k++) {
            const uint8_t* r = obs + blocks[b].at + k * blocks[b].bytes;
            if (r[0] + 256 * r[1] >= blocks[b].rows) return 0;
        }
    return 1;
}

/* Agent a's NPC records whose byte 7 disagrees with the world (255 exactly when that npc fights a: combat mode, a its target); the
   fought ones counted into n. */
static int npc_fights_bad(const Env* e, uint32_t a, const uint8_t* o, int* n) {
    const WobsAgent* oa = &e->obs->agents[a];
    int bad = 0;
    for (int j = 0; j < oa->n_npc; j++) {
        uint16_t i = oa->npc[j].idx;
        int fights = e->world->npcs[i].mode == WORLD_NPC_COMBAT && e->world->combat.npc[i].target == a;
        bad += o[WOBS_NPC_AT + j * WOBS_NPC_BYTES + 7] != (fights ? 255 : 0);
        *n += fights;
    }
    return bad;
}

/* Masked-random play for 600 ticks with short lives: records stay inside their tables, every head keeps its noop, a delayed agent
   offers nothing the engine drops (PRIMARY, EQUIP, EAT, DRINK, special bar, auto retaliate, INV classes past selecting or deselecting an
   item) and its EQUIP and EAT slots come back once the delay ends, NPC records mark exactly the npcs fighting the agent, and a retirement
   is a terminal whose next obs is the respawned account. */
static void test_fuzz_and_lifecycle(void) {
    const char* over[] = {"env.life_mean_ticks=150"};
    WenvVec v = wenv_make(4, 32, 2, over, 1);
    const WorldAccount fresh = world_account_fresh();
    int terminals = 0, bad_ids = 0, bad_noop = 0, bad_book = 0, iface = 0, respawn_ok = 0, respawns = 0, npcs = 0, locs = 0, objs = 0, moved = 0, ops = 0, selected = 0;
    int delayed = 0, bad_delayed = 0, freed = 0, bad_freed = 0, bad_fights = 0, fought = 0;
    uint8_t was_delayed[4 * 32] = {0};
    for (uint32_t t = 0; t < 600; t++) {
        wenv_policy(&v, 5, t, 0.5);
        for (int k = 0; k < v.n_agents; k++) iface += v.act[(size_t)k * NUM_ATNS + WHEAD_IFACE] != 0.0f;
        wenv_step(&v);
        for (int k = 0; k < v.n_agents; k++) {
            const uint8_t* o = v.obs + (size_t)k * OBS_SIZE;
            const uint8_t* m = v.mask + (size_t)k * WMASK_SIZE;
            bad_ids += !record_ids_in_tables(o);
            for (int h = 0; h < WHEAD_N; h++) bad_noop += m[WMASK_AT[h]] != 1;
            npcs += (o[WOBS_NPC_AT] | o[WOBS_NPC_AT + 1]) != 0;
            locs += (o[WOBS_LOC_AT] | o[WOBS_LOC_AT + 1]) != 0;
            objs += (o[WOBS_OBJ_AT] | o[WOBS_OBJ_AT + 1]) != 0;
            moved += o[WOBS_SELF_STEPS] != 0;
            selected += o[WOBS_SEL_AT] != 0;
            const Env* ek = &v.envs[k / 32];
            const WorldAgent* wa = &ek->world->agents[k % 32];
            bad_fights += npc_fights_bad(ek, (uint32_t)(k % 32), o, &fought);
            const WobsAgent* oa_k = &ek->obs->agents[k % 32];
            int free_h = wa->c.life == WORLD_LIFE_ALIVE && wa->delay_state != WORLD_DELAY_ACTIVE && wa->modal == WORLD_MODAL_NONE;
            for (int c = 0; c < WOBS_SPELLS; c++) {
                int bit = m[WMASK_SPELL + 1 + c];
                if (!free_h) bad_book += bit != 0;
                else if (oa_k->sel == WOBS_SEL_SPELL) bad_book += bit != (c == oa_k->sel_spell);
                else if (bit) bad_book += !wso_book_castable(ek->world, (uint32_t)(k % 32), c);
                else if (ek->world->skill->other->ix->book[oa_k->book][c] == WSO_BOOK_CAST) {
                    const SkillSpell* spell = &SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[oa_k->book][c]].aux];
                    if (spell->type == SKILL_SPELL_HOME) {
                        uint32_t dest = SKILL_DEST[spell->dest_first];
                        if (wa->plane == osrs_world_tile_plane(dest) &&
                            wobs_cheb(wa->p.x - (int)osrs_world_tile_x(dest), wa->p.y - (int)osrs_world_tile_y(dest)) <= 20) continue;
                    }
                    bad_book += wso_book_castable(ek->world, (uint32_t)(k % 32), c) != 0;
                }
            }
            ops += o[WOBS_SELF_MESSAGE] != 0;
            if (wa->delay_state == WORLD_DELAY_ACTIVE) {
                const WobsAgent* oa = &ek->obs->agents[k % 32];
                int open_classes = 0;
                for (int c = 1; c < WACT_SIDE; c++) open_classes += m[WMASK_SIDE + c];
                for (int c = 1; c < WMASK_SIDE; c++) {
                    int desel = oa->sel == WOBS_SEL_ITEM && wa->modal == WORLD_MODAL_NONE && c == WMASK_INV + WACT_INV_USE + oa->sel_slot;
                    open_classes += m[c] && !desel && c != WMASK_INV && c != WMASK_EQUIP && c != WMASK_EAT && c != WMASK_DRINK;
                }
                delayed++, bad_delayed += open_classes != 0;
            } else if (was_delayed[k] && ek->obs->agents[k % 32].sel == WOBS_SEL_NONE && wa->modal == WORLD_MODAL_NONE) {
                int in_wildy = (ek->obs->agent_rec[k % 32].area & OSRS_WORLD_AREA_WILDERNESS) != 0;
                for (int i = 0; i < WOBS_INV; i++) {
                    uint16_t obj = wa->inv.obj[i];
                    uint8_t want = obj == OSRS_OBJ_NONE ? 0 : ek->obs->st->inv_mask[obj];
                    int want_eq = (want >> WOBS_OPS & 1) && wobs_equip_req_met(wa, obj);
                    int want_eat = (want >> (WOBS_OPS + 1) & 1) && wobs_consume_ok(wa, obj, in_wildy);
                    bad_freed += m[WMASK_EQUIP + 1 + i] != want_eq || m[WMASK_EAT + 1 + i] != want_eat;
                }
                freed++;
            }
            was_delayed[k] = wa->delay_state == WORLD_DELAY_ACTIVE;
            if (!v.term[k]) continue;
            terminals++;
            const Env* env = &v.envs[k / 32];
            const WorldLife* l = &env->life[k % 32];
            const WorldAgent* a = &env->world->agents[k % 32];
            respawns++;
            respawn_ok += l->spawn_tick == env->world->tick && o[WOBS_SELF_X_COARSE] == (a->p.x - WOBS_MAP_X0) >> 4 && o[WOBS_SELF_X_FINE] == (a->p.x & 15) << 4 &&
                          o[WOBS_SELF_Y_COARSE] == (a->p.y - WOBS_MAP_Y0) >> 6 && o[WOBS_SELF_Y_FINE] == (a->p.y & 63) << 2 &&
                          a->p.x == WORLD_ENV_SPAWN_X && a->p.y == WORLD_ENV_SPAWN_Y && a->plane == WORLD_ENV_SPAWN_PLANE &&
                          !memcmp(a->p.xp_tenths, fresh.xp_tenths, sizeof(fresh.xp_tenths)) && l->ret == 0;
        }
    }
    float lives = 0;
    for (int e = 0; e < v.n_envs; e++) lives += v.envs[e].log.n;
    Log sum = {0};
    for (int e = 0; e < v.n_envs; e++)
        for (size_t j = 0; j < sizeof(Log) / sizeof(float); j++) ((float*)&sum)[j] += ((const float*)&v.envs[e].log)[j];
    float doms = sum.dom_none;
    for (int s = 0; s < WTEL_SKILLS; s++) doms += sum.dom[s];
    CHECK(doms == sum.n, "dominant skill shares sum to %.0f over %.0f lives", doms, sum.n);
    CHECK(sum.act[WTEL_IDLE] <= sum.episode_length && sum.drops <= sum.act[WTEL_DROP] && sum.takes <= sum.act[WTEL_OBJ] && sum.regions >= sum.n,
          "idle %.0f of %.0f ticks, drops %.0f of %.0f chosen, takes %.0f of %.0f obj clicks, regions %.0f over %.0f lives", sum.act[WTEL_IDLE],
          sum.episode_length, sum.drops, sum.act[WTEL_DROP], sum.takes, sum.act[WTEL_OBJ], sum.regions, sum.n);
    float opens = sum.bank_opens + sum.shop_opens + sum.ge_opens + sum.trade_opens + sum.dialog_opens + sum.make_opens;
    for (int e = 0; e < v.n_envs; e++)
        for (int a = 0; a < v.envs[e].num_agents; a++)
            for (int m = WORLD_MODAL_BANK; m <= WORLD_MODAL_MAKE; m++) opens += (float)v.envs[e].world->tally[a].opens[m];
    CHECK(sum.drops > 0 && sum.takes > 0 && sum.walked > 0 && opens > 0, "telemetry saw drops %.0f, takes %.0f, walking %.0f, modal opens %.0f",
          sum.drops, sum.takes, sum.walked, opens);
    CHECK(sum.casts <= sum.act[WTEL_CAST] && sum.act[WTEL_SELECT] > 0, "casts %.0f of %.0f submitted, selects %.0f, uses %.0f of %.0f chosen",
          sum.casts, sum.act[WTEL_CAST], sum.act[WTEL_SELECT], sum.uses, sum.act[WTEL_USE]);
    CHECK(!bad_ids, "%d obs with a record id outside its type table", bad_ids);
    CHECK(!bad_noop, "%d mask heads without a legal noop", bad_noop);
    CHECK(delayed > 0 && !bad_delayed, "%d of %d delayed agent-ticks offer a class the engine drops", bad_delayed, delayed);
    CHECK(freed > 0 && !bad_freed, "%d stale EQUIP or EAT slot bits over %d agent-ticks right after a delay", bad_freed, freed);
    CHECK(!bad_book, "%d SPELL mask bits disagree with wso_book_castable (cached level and rune bits)", bad_book);
    CHECK(fought > 0 && !bad_fights, "%d NPC record fight bytes disagree with the world over %d fought records", bad_fights, fought);
    CHECK(terminals > 100 && lives == (float)terminals, "terminals %d, logged lives %.0f", terminals, lives);
    CHECK(respawn_ok == respawns, "%d of %d respawn frames show the new account", respawn_ok, respawns);
    CHECK(npcs > 0 && locs > 0 && objs > 0 && moved > 0 && ops > 0 && selected > 0, "npcs %d locs %d objs %d moved %d ops %d iface %d selected %d",
          npcs, locs, objs, moved, ops, iface, selected);
    printf("fuzz over %d agent-ticks: %d terminals, npc in view %d, loc %d, ground obj %d, moved %d, op answered %d, modal buttons %d, selection shown %d\n",
           600 * v.n_agents, terminals, npcs, locs, objs, moved, ops, iface, selected);
    wenv_free(&v);
}

/* The same worlds stepped by 1 and by 4 threads give byte-identical obs, masks, rewards and terminals every tick. */
static void test_thread_determinism(void) {
    const char* over[] = {"env.life_mean_ticks=200", "env.score_world_every=8", "env.score_agents=1"};
    uint64_t trace[2] = {0, 0};
    int threads[2] = {1, 4};
    for (int r = 0; r < 2; r++) {
        WenvVec v = wenv_make(8, 32, threads[r], over, 3);
        uint64_t h = wenv_hash(&v);
        for (uint32_t t = 0; t < 400; t++) {
            wenv_policy(&v, 9, t, 0.3);
            wenv_step(&v);
            h = osrs_world_fnv(h, &(uint64_t){wenv_hash(&v)}, sizeof(uint64_t));
            for (int e = 0; e < v.n_envs; e++) h = osrs_world_fnv(h, &(uint64_t){wenv_world_hash(v.envs[e].world)}, sizeof(uint64_t));
        }
        trace[r] = h;
        wenv_free(&v);
    }
    CHECK(trace[0] == trace[1], "1 thread %016llx, 4 threads %016llx", (unsigned long long)trace[0], (unsigned long long)trace[1]);
}

static int legal_pick(const unsigned char* m, int lo, int hi, uint64_t r) {
    int legal = 0;
    for (int c = lo; c < hi; c++) legal += m[c];
    if (!legal) return 0;
    int nth = (int)world_rng_below(world_mix64(r), (uint32_t)legal);
    for (int c = lo; c < hi; c++)
        if (m[c] && nth-- == 0) return c;
    return 0;
}

/* Masked-random play that seeks modals (an entity op class 3 ticks in 4, an IFACE button every other tick): every decoded class is
   mask-legal, and buttons for a trade the partner closed earlier in the tick are dropped as stale. */
static void test_modal_fuzz(void) {
    const char* over[] = {"env.life_mean_ticks=2000"};
    WenvVec v = wenv_make(4, 32, 2, over, 1);
    int iface = 0, bad_ids = 0;
    for (uint32_t t = 0; t < 2000; t++) {
        wenv_policy(&v, 5, t, 0.5);
        for (int k = 0; k < v.n_agents; k++) {
            float* act = v.act + (size_t)k * NUM_ATNS;
            const unsigned char* m = v.mask + (size_t)k * WMASK_SIZE;
            uint64_t r = world_rng(77, t, (uint32_t)k, 99);
            int ent = legal_pick(m + WMASK_PRIMARY, WACT_NPC, WACT_PRIMARY, r);
            if (ent && (r & 3)) act[WHEAD_PRIMARY] = (float)ent;
            int button = legal_pick(m + WMASK_IFACE, 1, WACT_IFACE, r >> 7);
            if (button && (r >> 3 & 1)) act[WHEAD_IFACE] = (float)button;
            iface += act[WHEAD_IFACE] != 0.0f;
        }
        wenv_step(&v);
        for (int k = 0; k < v.n_agents; k++) bad_ids += !record_ids_in_tables(v.obs + (size_t)k * OBS_SIZE);
    }
    uint32_t trades = 0, shops = 0, stale = 0;
    for (int e = 0; e < v.n_envs; e++)
        for (int a = 0; a < v.envs[e].num_agents; a++) {
            const WorldTally* y = &v.envs[e].world->tally[a];
            trades += y->opens[WORLD_MODAL_TRADE], shops += y->opens[WORLD_MODAL_SHOP], stale += y->stale_buttons;
        }
    CHECK(!bad_ids, "%d obs with a record id outside its type table", bad_ids);
    CHECK(iface > 4000 && trades > 100 && shops > 0 && stale > 0, "iface clicks %d, trade opens %u, shop opens %u, stale buttons %u", iface,
          trades, shops, stale);
    printf("modal fuzz: %d iface clicks, %u trade opens, %u shop opens, %u stale buttons\n", iface, trades, shops, stale);
    wenv_free(&v);
}

/* A class the mask did not allow aborts in decode: an IFACE window button with no modal open, as in the dead training runs. Runs
   before any OpenMP use in this process (libgomp is not fork-safe). */
static void test_masked_class_aborts(void) {
    pid_t pid = fork();
    if (!pid) {
        WenvVec v = wenv_make(2, 32, 1, NULL, 0);
        v.act[WHEAD_IFACE] = (float)WIF_WIN;
        wenv_step(&v);
        _exit(0);
    }
    int status;
    waitpid(pid, &status, 0);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "a masked IFACE class did not abort (status %d)", status);
}

/* Earliest contact on open ground with the target stationary. Expand the player's reachable square one tick at a time:
   melee must reach a cardinal neighbor, other attacks need only reach the range square. The click itself costs one tick. */
static uint32_t player_contact_tick(const WorldAgent* a, const WorldAgent* b, uint32_t tick, int range) {
    int dx = abs(a->p.x - b->p.x), dy = abs(a->p.y - b->p.y);
    int speed = a->move_speed == WORLD_MOVE_RUN ? 2 : 1;
    do {
        tick++;
        dx = dx > speed ? dx - speed : 0;
        dy = dy > speed ? dy - speed : 0;
    } while (range == 1 ? dx + dy > 1 : dx > range || dy > range);
    return tick;
}

/* Compare every Attack or spell target with the engine's Wilderness and PJ checks at contact, using live areas and
   combat levels rather than the observation cache. With an item selected this class is Use, not Attack. */
static void test_player_attack_mask(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000"};
    WenvVec v = wenv_make(1, 16, 1, over, 1);
    World* w = v.envs[0].world;
    uint32_t placed = 0;
    for (uint32_t y = 3712; y < 3800 && placed < 16; y++)
        for (uint32_t x = 3090; x < 3200 && placed < 16; x++) {
            if (!(osrs_world_area(w->s, x, y, 0) & OSRS_WORLD_AREA_WILDERNESS) || !world_step_mask(w, x, y, 0) || world_occupied(w, x, y, 0)) continue;
            WorldPlayer* p = &w->agents[placed].p;
            for (int s = OSRS_SKILL_ATTACK; s <= OSRS_SKILL_HITPOINTS; s++) {
                int lvl = 1 + (int)world_rng_below(world_rng(17, placed, (uint32_t)s, 0), 99);
                world_skill_set_level(p, (OsrsSkill)s, s == OSRS_SKILL_HITPOINTS && lvl < 10 ? 10 : lvl);
            }
            world_agent_place(w, placed++, x, y, 0);
            x += 2;
        }
    CHECK(placed == 16, "placed %u agents in the Wilderness", placed);
    int legal = 0, refused_wild = 0, mismatch = 0;
    for (uint32_t t = 0; t < 400; t++) {
        wenv_policy(&v, 21, t, 0.6);
        wenv_step(&v);
        for (uint32_t k = 0; k < 16; k++) {
            const WobsAgent* oa = &v.envs[0].obs->agents[k];
            const uint8_t* m = v.mask + (size_t)k * WMASK_SIZE + WMASK_PRIMARY;
            const WorldAgent* a = &w->agents[k];
            if (oa->sel == WOBS_SEL_ITEM || !oa->n_player) continue;
            int range = 0;
            if (oa->sel == WOBS_SEL_SPELL) {
                WorldTarget player = {.kind = WORLD_TARGET_PLAYER, .use_obj = SKILL_BOOKS[oa->book][oa->sel_spell]};
                if (wso_cast_ok(w, &player)) range = WORLD_DEFAULT_AP_RANGE;
            } else {
                WorldStyle style = world_style(a);
                if (world_style_attacks_player(a, style) && wobs_ranged_ammo_ok(a) && wobs_magic_attack_ok(w, k))
                    range = world_attack_ap_range(w, k, style);
            }
            uint32_t area = world_agent_area(w, a);
            int level = world_combat_level(&a->p);
            for (int s = 0; s < oa->n_player; s++) {
                uint32_t b = oa->player[s];
                const WorldAgent* target = &w->agents[b];
                uint32_t other_area = world_agent_area(w, target);
                int engine = a->delay_state != WORLD_DELAY_ACTIVE && a->modal == WORLD_MODAL_NONE && range &&
                             world_can_attack_player_at(w, k, area, level, b, other_area, world_combat_level(&target->p),
                                                        player_contact_tick(a, target, w->tick, range));
                int mask = m[WACT_PLAYER + s * WOBS_PLAYER_OPS];
                mismatch += engine != mask;
                legal += mask;
                refused_wild += oa->sel == WOBS_SEL_NONE && !mask && (area & other_area & OSRS_WORLD_AREA_WILDERNESS) != 0;
            }
        }
    }
    CHECK(!mismatch, "%d player Attack mask bits disagree with world_attack_player", mismatch);
    CHECK(legal > 0 && refused_wild > 0, "legal %d, refused with both in the Wilderness %d", legal, refused_wild);
    printf("player attack mask: %d legal, %d refused with both in the Wilderness\n", legal, refused_wild);
    wenv_free(&v);
}

/* Headless evaluation accumulates every retired slot, not the number of worlds. */
static void test_headless_eval(void) {
    const char* over[] = {"env.life_ticks=20"};
    WenvVec v = wenv_make(1, 32, 1, over, 1);
    for (uint32_t t = 0; t < 20; t++) {
        wenv_policy(&v, 3, t, 0.3);
        wenv_step(&v);
    }
    CHECK(v.n_envs == 1 && v.envs->log.n == 32 && v.envs->log.episode_length == 32 * 20,
          "fixed evaluation logged %.0f lives, %.0f ticks", v.envs->log.n, v.envs->log.episode_length);
    /* vec_log normalizes every field (including n) before puf_log. */
    Log log = v.envs->log;
    for (size_t j = 0; j < sizeof(Log) / sizeof(float); j++) ((float*)&log)[j] /= v.envs->log.n;
    Dict out = {0};
    puf_log(&log, &out);
    CHECK(dict_get(&out, "episode_length") == 20 && dict_get(&out, "score") == v.envs->log.d_total_level / 32,
          "headless eval must expose undiluted life metrics");
    dict_clear(&out);
    wenv_free(&v);
}

/* The encoder's contract on the type tables (osrs_world_encoder.cu create_weights): row 0 is the empty slot, all zero, and every
   value is finite. */
/* The policy's Drop (an inventory class whose verb is Drop in WORLD_ENV_OBJ_OPS) and the engine's quest-trigger op for a drop
   (world_obj_drop_iop) name the same iop of every obj. */
static void test_drop_iop(void) {
    int n = 0, bad = 0;
    uint32_t first = 0;
    for (uint32_t o = 0; o < WORLD_ENV_OBJ_COUNT; o++)
        for (int k = 0; k < WOBS_OPS; k++) {
            if (wtab_kind(WORLD_ENV_OBJ_OPS[o], k) != WORLD_ENV_OBJ_VERB_DROP) continue;
            n++;
            if (world_obj_drop_iop((uint16_t)o) != k + 1) bad++, first = o;
        }
    CHECK(!bad, "%d of %d Drop verbs are not world_obj_drop_iop's (first obj %u)", bad, n, first);
}

typedef struct {
    uint64_t hash;
    int row;
} WtabHashRow;

static int wtab_hash_cmp(const void* a, const void* b) {
    const WtabHashRow *x = (const WtabHashRow*)a, *y = (const WtabHashRow*)b;
    return (x->hash > y->hash) - (x->hash < y->hash);
}

static uint16_t wtab_f32_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static int wtab_collisions(const float* rows, int n_rows, int cols, int bf16) {
    WtabHashRow* hr = (WtabHashRow*)malloc(sizeof(WtabHashRow) * (size_t)n_rows);
    for (int r = 1; r < n_rows; r++) {
        uint64_t h = 14695981039346656037ULL;
        const float* row = rows + (size_t)r * cols;
        for (int c = 0; c < cols; c++) {
            uint32_t v;
            if (bf16) v = wtab_f32_bf16(row[c]);
            else memcpy(&v, &row[c], 4);
            h = (h ^ v) * 1099511628211ULL;
        }
        hr[r - 1] = (WtabHashRow){h, r};
    }
    qsort(hr, (size_t)(n_rows - 1), sizeof(WtabHashRow), wtab_hash_cmp);
    int coll = 0;
    for (int i = 0; i + 1 < n_rows - 1; i++) {
        if (hr[i].hash != hr[i + 1].hash) continue;
        for (int j = i + 1; j < n_rows - 1 && hr[j].hash == hr[i].hash; j++) {
            const float *a = rows + (size_t)hr[i].row * cols, *b = rows + (size_t)hr[j].row * cols;
            int eq = 1;
            for (int c = 0; c < cols && eq; c++)
                eq = bf16 ? (wtab_f32_bf16(a[c]) == wtab_f32_bf16(b[c])) : (memcmp(&a[c], &b[c], 4) == 0);
            if (eq) { coll++; break; }
        }
    }
    free(hr);
    return coll;
}

static void test_type_tables(void) {
    static const struct {
        void (*build)(float*);
        int rows, cols, check_coll, max_bytes;
    } tables[] = {{wtab_items, WTAB_ITEM_ROWS, WTAB_ITEM_COLS, 1, WOBS_GE_BYTES},
                  {wtab_npcs, WTAB_NPC_ROWS, WTAB_NPC_COLS, 1, WOBS_NPC_BYTES},
                  {wtab_locs, WTAB_LOC_ROWS, WTAB_LOC_COLS, 1, WOBS_LOC_BYTES},
                  {wtab_players, WTAB_PLAYER_ROWS, WTAB_PLAYER_COLS, 0, WOBS_PLAYER_BYTES}};
    for (size_t t = 0; t < sizeof(tables) / sizeof(tables[0]); t++) {
        float* rows = (float*)malloc(sizeof(float) * (size_t)tables[t].rows * (size_t)tables[t].cols);
        tables[t].build(rows);
        int zero = 1, finite = 1;
        for (int c = 0; c < tables[t].cols; c++) zero &= rows[c] == 0.0f;
        for (size_t i = 0; i < (size_t)tables[t].rows * (size_t)tables[t].cols; i++) finite &= isfinite(rows[i]) != 0;
        CHECK(zero && finite, "table %zu: row 0 zero %d, finite %d", t, zero, finite);
        int feats = 1 + tables[t].cols + tables[t].max_bytes - 2;
        int kpad = (feats + 15) & ~15;
        CHECK(kpad <= 128, "table %zu: kpad %d > 128", t, kpad);
        if (tables[t].check_coll) {
            int c32 = wtab_collisions(rows, tables[t].rows, tables[t].cols, 0);
            int c16 = wtab_collisions(rows, tables[t].rows, tables[t].cols, 1);
            CHECK(!c32 && !c16, "table %zu collisions: fp32=%d bf16=%d", t, c32, c16);
        }
        free(rows);
    }
}

/* Absent or common is 0: a fresh account a few noop ticks into its life reads 0 in every scalar byte except its position, the
   terrain grid and what it holds (the tutorial kit's slots and wealth), so no constant input direction is shared by every agent; its
   NPC records read 0 in the fight byte unless that npc fights it. */
static void test_fresh_scalars_zero(void) {
    WenvVec v = wenv_make(1, 32, 1, NULL, 0);
    for (int t = 0; t < 3; t++) wenv_step(&v);
    int bad = 0, bad_fights = 0, fought = 0, seen[WOBS_SCALARS] = {0};
    for (int k = 0; k < v.n_agents; k++) {
        const uint8_t* o = v.obs + (size_t)k * OBS_SIZE;
        bad_fights += npc_fights_bad(&v.envs[0], (uint32_t)k, o, &fought);
        for (int i = 0; i < WOBS_SCALARS; i++) {
            int position = (i >= WOBS_SELF_X_COARSE && i <= WOBS_SELF_Y_FINE) ||
                           (i >= WOBS_EXT_POS && i < WOBS_EXT_FLAGS) || (i >= WOBS_EXT_COMPASS && i < WOBS_EXT_COMPASS + 18) ||
                           (i >= WOBS_EXT_COMPASS + 21 && i < WOBS_EXT_COMPASS + 24);
            int grid = i >= WOBS_GRID_AT && i < WOBS_MH_AT;
            int kit = i == WOBS_SELF_RUN_ON || i == WOBS_SELF_USED_SLOTS || i == WOBS_SELF_LOG_WEALTH || i == WOBS_SELF_BANK_LOG_COINS || i == WOBS_SELF_BANK_USED;
            if (position || grid || kit || (i >= WOBS_GEAR_AT && i < WOBS_CLUE_AT) || !o[i]) continue;
            if (i == WOBS_EXT_OVERFLOW && o[i] == wobs_log8_u64(v.envs[0].obs->st, v.envs[0].obs->agents[k].npc_overflow)) continue;
            if (i == WOBS_EXT_OVERFLOW + 1 && o[i] == wobs_log8_u64(v.envs[0].obs->st, v.n_agents - 1 - WOBS_PLAYERS)) continue;
            bad++;
            if (!seen[i]++) fprintf(stderr, "agent %d scalar byte %d = %u\n", k, i, o[i]);
        }
    }
    CHECK(!bad, "%d nonzero scalar bytes on fresh accounts", bad);
    CHECK(!bad_fights, "%d fresh NPC record fight bytes disagree with the world (%d fought)", bad_fights, fought);
    wenv_free(&v);
}

/* A quest var write with no xp, level or qp change still reaches the quest block: an in-progress quest reads 128 next tick. */
static void test_quest_progress_obs(void) {
    WenvVec v = wenv_make(1, 32, 1, NULL, 0);
    for (int t = 0; t < 3; t++) wenv_step(&v);
    int q = 0;
    while (OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[q]].endstate <= OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[q]].unstartedstate + 2) q++;
    const OsrsQuestDef* d = &OSRS_QUEST_DEFS[OSRS_QUEST_CONTENT_QUESTS[q]];
    uint8_t seen[3];
    const uint32_t at[3] = {d->unstartedstate + 1u, d->endstate - 1u, d->endstate};
    for (int k = 0; k < 3; k++) {
        osrs_quest_var_set(v.envs[0].world->agents[0].quest, d->progress, at[k]);
        wenv_step(&v);
        seen[k] = v.obs[WOBS_QUEST_AT + OSRS_QUEST_CONTENT_SLOTS[q]];
    }
    CHECK(seen[0] == 32 && seen[1] > seen[0] && seen[1] <= 254 && seen[2] == 255, "quest %d obs bytes %u %u %u at its first, last and end stage", q,
          seen[0], seen[1], seen[2]);
    wenv_free(&v);
}

/* Score chunks: chunk k is one when (k + 1) % score_world_every == 0 and splits into agents_per_world / score_agents worlds whose every
   life is fresh, lasts exactly score_ticks and is scored; a train world on its geometric lives scores none. */
static void test_score_worlds(void) {
    const char* over[] = {"env.score_world_every=2", "env.score_agents=32", "env.score_ticks=50", "env.life_mean_ticks=1000000000"};
    WenvVec v = wenv_make(2, 64, 1, over, 4);
    for (int t = 0; t < 120; t++) wenv_step(&v);
    CHECK(v.n_envs == 3 && v.envs[0].num_agents == 64 && v.envs[1].num_agents == 32 && v.envs[2].num_agents == 32, "%d worlds of %d %d %d",
          v.n_envs, v.envs[0].num_agents, v.envs[1].num_agents, v.envs[2].num_agents);
    CHECK(v.envs[0].kind == WENV_TRAIN && v.envs[1].kind == WENV_SCORE && v.envs[2].kind == WENV_SCORE, "world kinds %d %d %d", v.envs[0].kind,
          v.envs[1].kind, v.envs[2].kind);
    for (int e = 1; e < 3; e++) {
        const Log* score = &v.envs[e].log;
        CHECK(score->n == 64 && score->scored == 64 && score->fresh == 64 && score->episode_length == 64 * 50,
              "score world %d: %.0f lives, %.0f scored, %.0f fresh, %.0f ticks", e, score->n, score->scored, score->fresh, score->episode_length);
        for (int a = 0; a < v.envs[e].num_agents; a++) {
            const WorldLife* l = &v.envs[e].life[a];
            CHECK(l->spawn_tick == 100 && l->retire_tick == 150, "score world %d agent %d did not start its third fixed life", e, a);
        }
    }
    CHECK(v.envs[0].log.n == 0 && v.envs[0].log.scored == 0, "train world: %.0f lives, %.0f scored", v.envs[0].log.n, v.envs[0].log.scored);
    wenv_free(&v);
}

/* Capture the actual step, including LIFE and QUEST records at retirement. */
static FILE* score_step_records(WenvVec* v) {
    FILE* records = tmpfile();
    if (!records || fflush(stderr)) world_abort("cannot open score report capture");
    int saved = dup(STDERR_FILENO);
    if (saved < 0 || dup2(fileno(records), STDERR_FILENO) < 0) world_abort("cannot redirect score reports");
    wenv_step(v);
    int failed = fflush(stderr);
    if (dup2(saved, STDERR_FILENO) < 0 || close(saved) || failed || fseek(records, 0, SEEK_SET))
        world_abort("cannot finish score report capture");
    return records;
}

static void test_life_target_reuse(void) {
    const char* over[] = {"env.life_ticks=3", "env.life_report=1"};
    WenvVec v = wenv_make(1, 1, 1, over, 2);
    Env* e = v.envs;
    World* w = e->world;
    const WorldAgent* a = w->agents;
    uint32_t tile = osrs_world_pack_tile(a->p.x + 1, a->p.y, a->plane);
    uint32_t cook = world_npc_spawn_owned(w, 0, 4626, tile);
    wenv_step(&v);
    const WobsAgent* oa = e->obs->agents;
    int slot = 0;
    while (slot < oa->n_npc && oa->npc[slot].idx != cook) slot++;
    int click = WACT_NPC + slot * WOBS_OPS;
    if (slot == oa->n_npc || !v.mask[WMASK_PRIMARY + click]) world_abort("Cook's Talk-to unavailable");
    v.act[WHEAD_PRIMARY] = (float)click;
    wenv_step(&v);
    CHECK(a->modal == WORLD_MODAL_DIALOG, "Cook did not open his dialogue");
    v.act[WHEAD_PRIMARY] = 0;
    world_npc_owned_leave(w, cook);
    CHECK(world_npc_spawn_owned(w, 0, 732, tile) == cook, "Fred must reuse the Cook's slot");
    FILE* records = score_step_records(&v);
    char line[4096];
    int found = 0;
    while (fgets(line, sizeof(line), records))
        if (!strncmp(line, "LIFE ", 5) && strstr(line, " top_npc=4626:1:1 ")) found++;
    if (ferror(records) || fclose(records)) world_abort("cannot read LIFE records");
    CHECK(found == 1, "life report lost the original Cook click after slot reuse");
    wenv_free(&v);
}

/* Skip quiet intervals, not the steps that report, settle deaths, score and replace the cohort. */
static void test_long_score_progress(void) {
    const char* over[] = {"env.seed=810", "env.score_world_every=1", "env.score_agents=4", "env.score_ticks=5000000",
                          "env.life_report=1"};
    WenvVec v = wenv_make(1, 4, 1, over, sizeof(over) / sizeof(*over));
    Env* e = v.envs;
    World* w = e->world;
    uint64_t uid = w->uid;
    int start = e->life[0].start_total_level;
    world_skill_set_level(&w->agents[0].p, OSRS_SKILL_MINING, 3);
    world_skill_add_xp(&w->agents[0].p, OSRS_SKILL_FISHING, 1); /* XP without a level still counts as a skill. */
    int gained = 2;
    for (unsigned ticks = 500000; ticks <= 5000000; ticks += 500000) {
        int terminal = ticks == 5000000;
        w->tick = ticks - 3;
        if (terminal) {
            /* Force a last-tick death with Retribution, which can also kill the earlier slot during retirement. */
            world_agent_place(w, 3, 3154, 3924, 0);
            world_agent_place(w, 2, 3155, 3924, 0);
            world_skill_set_level(&w->agents[3].p, OSRS_SKILL_PRAYER, 99);
        }
        wenv_step(&v);
        if (terminal) e->agents[3].actions[WHEAD_SIDE] = WACT_SIDE_PRAYER + OSRS_PRAYER_RETRIBUTION;
        FILE* before = score_step_records(&v);
        CHECK(fgetc(before) == EOF && !ferror(before), "early report before %u", ticks);
        if (fclose(before)) world_abort("cannot close score report capture");
        CHECK(!e->log.n && !e->log.scored && !e->log.score && !v.term[0], "early retirement before %u", ticks);
        if (terminal) {
            e->agents[3].actions[WHEAD_SIDE] = 0;
            CHECK(w->agents[3].c.prayers & OSRS_PRAYER_BIT(OSRS_PRAYER_RETRIBUTION), "terminal prayer not active");
            w->agents[2].p.current[OSRS_SKILL_HITPOINTS] = 1;
            world_out_hit(w, 2, WORLD_HIT_PLAYER, 3, ticks, w->agents[3].p.current[OSRS_SKILL_HITPOINTS]);
        }
        FILE* records = score_step_records(&v);
        unsigned seen = 0, deaths = 0, lives = 0;
        char line[4096];
        while (fgets(line, sizeof(line), records)) {
            if (!strncmp(line, "LIFE ", 5)) {
                lives++;
                continue;
            }
            if (!strncmp(line, "QUEST ", 6)) continue;
            unsigned long long world;
            unsigned elapsed, quests, died;
            int a, policy, levels, skills, n = 0;
            if (sscanf(line, "PROGRESS world %llu agent %d ticks %u policy %d gained %d skills %d quests %u deaths %u%n",
                       &world, &a, &elapsed, &policy, &levels, &skills, &quests, &died, &n) != 8 ||
                strcmp(line + n, "\n") || a < 0 || a >= 4) {
                CHECK(0, "bad progress record: %s", line);
                continue;
            }
            CHECK(!(seen & (1u << a)) && world == uid && elapsed == ticks && policy == 0, "wrong cohort: %s", line);
            seen |= 1u << a;
            int completed = a == 0 && ticks > 500000;
            CHECK(levels == (a == 0 ? gained : a == 3 && terminal ? 98 : 0) &&
                  skills == (a == 0 ? 2 + completed : a == 3 && terminal) && quests == (unsigned)completed,
                  "wrong cumulative gains: %s", line);
            CHECK(died == (unsigned)(terminal && (a == 3 || (a == 2 && e->log.eval.deaths == 2))), "wrong deaths: %s", line);
            deaths += died;
        }
        if (ferror(records) || fclose(records)) world_abort("cannot read score reports");
        CHECK(seen == 15 && lives == (terminal ? 4u : 0u) && deaths == e->log.eval.deaths,
              "tick %u: agents %#x lives %u deaths %u", ticks, seen, lives, deaths);
        for (int a = 0; a < 4; a++) {
            CHECK(v.term[a] == terminal && e->life[a].spawn_tick == (terminal ? ticks : 0) &&
                  e->life[a].retire_tick == (terminal ? 10000000 : 5000000), "tick %u agent %d: wrong life boundary", ticks, a);
            if (terminal)
                CHECK(world_total_level(&w->agents[a].p) == start && !w->tally[a].deaths && !w->tally[a].quests_done &&
                      !memcmp(w->agents[a].p.xp_tenths, world_env_fresh.xp_tenths, sizeof(world_env_fresh.xp_tenths)),
                      "agent %d did not start fresh", a);
        }
        if (!terminal)
            CHECK(!e->log.n && !e->log.scored && !e->log.score && world_total_level(&w->agents[0].p) == start + gained,
                  "snapshot at %u scored or reset the cohort", ticks);
        if (ticks == 500000) {
            const OsrsQuestNode complete = {OSRS_QN_EFFECT, OSRS_QE_COMPLETE, OSRS_QUEST_COOKSASSISTANT, 0, 0};
            world_quest_effect(w, 0, &complete, NULL);
            gained += w->agents[0].p.base[OSRS_SKILL_COOKING] - 1;
        }
    }
    Dict out = {0};
    puf_log(&e->log, &out);
    CHECK(e->log.n == 4 && e->log.scored == 4 && e->log.dom_none == 2 && dict_get(&out, "episode_length") == 5000000 &&
          dict_get(&out, "score") == (gained + 98) / 4.0 && dict_get(&out, "eval_quests_done") == 0.25,
          "terminal score must include both zero-gain accounts");
    dict_clear(&out);
    wenv_free(&v);
}

/* Training-only runs report observed level gains over completed lives, not fixed evaluation events. */
static void test_observed_score(void) {
    const char* over[] = {"env.life_ticks=10", "env.score_world_every=0"};
    WenvVec v = wenv_make(1, 2, 1, over, 2);
    Env* e = v.envs;
    world_skill_set_level(&e->world->agents[0].p, OSRS_SKILL_MINING, 3);
    world_skill_set_level(&e->world->agents[1].p, OSRS_SKILL_MINING, 7);
    e->life[0].retire_tick = e->world->tick + 1;
    wenv_step(&v);
    Dict out = {0};
    puf_log(&e->log, &out);
    CHECK(e->kind == WENV_TRAIN && v.term[0] && !v.term[1] && dict_get(&out, "score") == 2,
          "observed score must include only the retired life");
    CHECK(!dict_get(&out, "scored") && !dict_find(&out, "eval_xp_mining"), "training lives cannot produce fixed evaluation metrics");
    dict_clear(&out);
    wenv_free(&v);
}

/* Training: a free grave and an early transfer. Exam: a paid grave and an expired grave. */
static void test_loss_exposure(void) {
    const char* over[] = {"env.life_ticks=2000", "env.score_world_every=2", "env.score_agents=2", "env.score_ticks=2000", "env.life_report=1"};
    WenvVec v = wenv_make(2, 2, 1, over, sizeof(over) / sizeof(*over));
    const uint16_t whip = 4151;
    uint64_t value = world_death_value_vars(whip, 0);
    uint32_t grave = world_grave_fee_item(value);
    uint64_t office = world_office_fee_item(value);
    if (!grave || office > UINT32_MAX) world_abort("expected a chargeable whip");
    for (int i = 0; i < 2; i++) {
        World* w = v.envs[i].world;
        for (int a = 0; a < 2; a++) {
            w->agents[a].cold->death_intro = 0;
            osrs_obj_inv_clear(&w->agents[a].inv);
            osrs_obj_worn_clear(&w->agents[a].worn);
            wb_clear(&w->banks[a]);
            if (!w_inv_add(w, a, i || a ? whip : 1351, 4)) world_abort("cannot seed grave items");
            world_death_begin(w, a);
        }
    }
    for (int t = 0; t < WORLD_DEATH_FALL_DELAY + WORLD_DEATH_RESPAWN_DELAY + 2; t++) wenv_step(&v);
    for (int i = 0; i < 2; i++) {
        Env* e = &v.envs[i];
        World* w = e->world;
        WorldGrave* g = w->combat.graves;
        if (!g[0].n || !g[1].n) world_abort("death did not create both graves");
        world_agent_place(w, 0, osrs_world_tile_x(g->tile), osrs_world_tile_y(g->tile), osrs_world_tile_plane(g->tile));
        if (i) {
            CHECK(w_grave_loot(w, 0) == WORLD_RECLAIM_CANNOT_PAY && !w->tally[0].grave_fees, "unfunded claim charged a fee");
            w->combat.offices[0].coffer = 1;
            if (wb_put(&w->banks[0], WORLD_OBJ_COINS, grave - 1) != WB_OK) world_abort("cannot fund grave");
        }
        CHECK(w_grave_loot(w, 0) == WORLD_RECLAIM_OK && !g[0].n && w->tally[0].reclaims == 1 &&
              w->tally[0].grave_chargeable == (unsigned)i && w->tally[0].grave_fees == (i ? grave : 0),
              "world %d: free and chargeable graves conflated", i);
        if (!i) we_office_op(&e->econ, w, 1, &(WeButton){.op = WE_OFFICE_TRANSFER});
        /* Skip the quiet interval; the exam's grave expires on access before the terminal step. */
        w->tick = e->cfg.score_ticks - 1;
        if (wb_put(&w->banks[1], WORLD_OBJ_COINS, (uint32_t)office) != WB_OK) world_abort("cannot fund Office");
        CHECK(w_office_reclaim(w, 1) == WORLD_RECLAIM_OK && w->tally[1].office_fees == office &&
              w->tally[1].grave_expiries == (unsigned)i && w->tally[1].grave_transfers == (unsigned)!i,
              "world %d: Office collection lost its transfer cause or fee", i);
    }
    FILE* records = score_step_records(&v);
    char line[4096], paid[64];
    snprintf(paid, sizeof(paid), " grave_fees=%u ", grave);
    int charged = 0;
    while (fgets(line, sizeof(line), records))
        if (!strncmp(line, "LIFE ", 5) && strstr(line, paid) && strstr(line, " coffer_spent=1 ") && strstr(line, " grave_chargeable=1 ")) charged++;
    if (ferror(records) || fclose(records)) world_abort("cannot read LIFE records");
    CHECK(charged == 1, "expected one paid grave in LIFE reports");
    Log sum = v.envs[0].log;
    for (size_t j = 0; j < sizeof(Log) / sizeof(float); j++) ((float*)&sum)[j] += ((const float*)&v.envs[1].log)[j];
    Dict out = {0};
    puf_log(&sum, &out);
    CHECK(sum.n == 4 && sum.scored == 2 && dict_get(&out, "score") == 0 && dict_get(&out, "reclaims") == 1,
          "reclaim events changed level score or omitted free collections");
    CHECK(dict_get(&out, "grave_chargeable") == 0.75 && dict_get(&out, "eval_grave_chargeable") == 1 &&
          dict_get(&out, "grave_fees") == grave / 4.0 && dict_get(&out, "eval_grave_fees") == grave / 2.0 &&
          dict_get(&out, "coffer_spent") == 0.25 && dict_get(&out, "eval_coffer_spent") == 0.5,
          "exam grave fees diluted by training lives");
    CHECK(dict_get(&out, "grave_expiries") == 0.25 && dict_get(&out, "eval_grave_expiries") == 0.5 &&
          dict_get(&out, "grave_transfers") == 0.25 && !dict_get(&out, "eval_grave_transfers") &&
          dict_get(&out, "office_fees") == office / 2.0 && dict_get(&out, "eval_office_fees") == office / 2.0,
          "Office charges or expiry counts crossed cohorts");
    for (int i = 0; i < 2; i++)
        for (int a = 0; a < 2; a++) {
            const WorldTally* t = &v.envs[i].world->tally[a];
            CHECK(!t->grave_chargeable && !t->grave_expiries && !t->grave_transfers && !t->grave_fees && !t->office_fees && !t->coffer_spent,
                  "world %d slot %d inherited loss counters", i, a);
        }
    dict_clear(&out);
    wenv_free(&v);
}

static void test_score_and_training_same_rollout(void) {
    const char* over[] = {"env.life_ticks=3", "env.score_world_every=2", "env.score_ticks=3"};
    WenvVec v = wenv_make(2, 1, 1, over, 3);
    v.envs[0].world->tally[0].realized_profit = 100;
    v.envs[1].world->tally[0].realized_profit = -10;
    v.envs[0].world->tally[0].opens[WORLD_MODAL_SHOP] = 4;
    v.envs[1].world->tally[0].opens[WORLD_MODAL_GE] = 7;
    v.envs[0].world->tally[0].ge_offers = 5;
    v.envs[1].world->tally[0].ge_offers = 1;
    v.envs[1].world->tally[0].coins_ge = UINT64_C(1) << 33;
    world_skill_set_level(&v.envs[0].world->agents[0].p, OSRS_SKILL_MINING, 6);
    world_skill_set_level(&v.envs[1].world->agents[0].p, OSRS_SKILL_MINING, 3);
    for (int t = 0; t < 3; t++) wenv_step(&v);
    Log sum = v.envs[0].log;
    for (size_t j = 0; j < sizeof(Log) / sizeof(float); j++) ((float*)&sum)[j] += ((const float*)&v.envs[1].log)[j];
    Dict out = {0};
    puf_log(&sum, &out);
    CHECK(sum.n == 2 && sum.scored == 1 && dict_get(&out, "realized_profit") == 45 && dict_get(&out, "eval_realized_profit") == -10,
          "unassisted losses must not include simultaneous training profits");
    CHECK(dict_get(&out, "score") == 2 && dict_get(&out, "d_total_level") == 3.5,
          "fixed score must exclude the training world's five levels");
    CHECK(dict_get(&out, "shop_opens") == 2 && dict_get(&out, "ge_opens") == 3.5 &&
          dict_get(&out, "ge_offers") == 3 && dict_get(&out, "eval_ge_offers") == 1 &&
          dict_get(&out, "coins_ge") == (UINT64_C(1) << 32) && dict_get(&out, "eval_coins_ge") == (UINT64_C(1) << 33),
          "modal opens, offers and 64-bit proceeds need the correct key and cohort");
    dict_clear(&out);
    wenv_free(&v);
}

/* An eval restart (puf_reset) builds a new world: the economy serves the new world's banks, so a deposit after it lands in the bank the
   world and its quest conditions count. */
static void test_reset_banks(void) {
    WenvVec v = wenv_make(1, 4, 1, NULL, 0);
    Env* e = &v.envs[0];
    puf_reset(e);
    osrs_obj_inv_add(&e->world->agents[0].inv, WE_OBJ_COINS, 7);
    uint32_t before = wb_count(&e->world->banks[0], WE_OBJ_COINS);
    world_content_script(e->world, 0, WORLD_SCRIPT_BANK_ALL, &WORLD_NO_TARGET, 0);
    CHECK(e->econ.banks == e->world->banks && wb_count(&e->world->banks[0], WE_OBJ_COINS) >= before + 7, "after puf_reset the economy's banks %s the world's",
          e->econ.banks == e->world->banks ? "are" : "are not");
    wenv_free(&v);
}

static WorldLoc find_static_loc(const World* w, uint32_t cache_id, uint32_t lx, uint32_t ly, uint32_t lp) {
    uint16_t def = osrs_world_def_of_cache_id(w->s, cache_id);
    uint32_t tile = osrs_world_pack_tile(lx, ly, lp);
    uint32_t rz = world_tile_zone(w->s, tile);
    for (uint32_t i = w->s->zone_loc_begin[rz]; i < w->s->zone_loc_begin[rz + 1]; i++) {
        const OsrsWorldLoc* l = &w->s->locs[i];
        if (l->def == def && l->tile == osrs_world_zone_tile(lx, ly))
            return (WorldLoc){.tile = tile, .src = i, .def = l->def, .shape_angle = l->shape_angle};
    }
    return (WorldLoc){.src = WORLD_NONE32};
}

static void test_pvp_retire_dying_event_pool_and_traps(void) {
    WenvVec v = wenv_make(1, 2, 1, NULL, 0);
    Env* e = &v.envs[0];
    World* w = e->world;
    WorldScratch* sc = world_scratch_create();
    WorldInput none[2] = {{0}, {0}};

    world_agent_place(w, 0, 3087, 3530, 0);
    world_agent_place(w, 1, 3088, 3530, 0);
    w->agents[0].c.pvp_with = 1;
    w->agents[0].c.pvp_hitter = 1;
    w->agents[1].c.pvp_with = 0;
    w->agents[1].c.pvp_hitter = 0;
    WorldHitOut h = {.tick = w->tick + 3, .target = 1, .damage = 5, .kind = WORLD_HIT_PLAYER};
    w->agents[0].c.q->out[w->agents[0].c.out_n++] = h;
    w->combat.pvp_hits++;
    w->agents[1].c.pvp_in_count++;

    uint32_t npc = WORLD_NONE32;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++)
        if (world_npc_active(w, i) && (w->combat.npc[i].flags & WORLD_NPC_CAN_ATTACK)) { npc = i; break; }
    CHECK(npc != WORLD_NONE32, "expected active attackable NPC near Edgeville Wilderness");
    w->npcs[npc].mode = WORLD_NPC_COMBAT;
    world_npc_combat_activate(w, npc);
    w->combat.npc[npc].target = 1;
    w->combat.npc[npc].aggr_agent = 1;

    WorldAccount fresh = world_account_fresh();
    world_account_login(w, 1, &fresh, &e->econ.banks[1]);
    CHECK(w->combat.pvp_hits == 0 && w->agents[0].c.out_n == 0 && w->agents[1].c.pvp_in_count == 0,
          "mid-PvP login leaked pvp_hits=%u out_n=%u pvp_in=%u", w->combat.pvp_hits, w->agents[0].c.out_n, w->agents[1].c.pvp_in_count);
    CHECK(w->agents[0].c.pvp_with == WORLD_NO_AGENT && w->agents[0].c.pvp_hitter == WORLD_NO_AGENT,
          "mid-PvP login left pvp_with=%u pvp_hitter=%u", w->agents[0].c.pvp_with, w->agents[0].c.pvp_hitter);
    CHECK(w->combat.npc[npc].target == WORLD_NO_AGENT && w->combat.npc[npc].aggr_agent == WORLD_NO_AGENT,
          "mid-PvP login left NPC targeting retired agent");

    osrs_obj_inv_clear(&w->agents[0].inv);
    osrs_obj_worn_clear(&w->agents[0].worn);
    for (int k = 0; k < 5; k++) osrs_obj_inv_add(&w->agents[0].inv, 1351, 1);
    world_agent_place(w, 0, 3087, 3530, 0);
    w->agents[0].c.life = WORLD_LIFE_DYING;
    w->agents[0].c.skull_until = 0;
    w->agents[0].c.protect_item = 0;
    WorldAccount snap = world_account_snapshot(w, 0, &e->econ.banks[0]);
    uint32_t kept = osrs_obj_inv_count(&snap.inv, 1351);
    CHECK(kept == WORLD_KEPT_ITEMS && snap.tile == osrs_world_pack_tile(WORLD_RESPAWN_X, WORLD_RESPAWN_Y, 0),
          "dying snapshot kept=%u tile=(%u,%u,%u)", kept, osrs_world_tile_x(snap.tile), osrs_world_tile_y(snap.tile), osrs_world_tile_plane(snap.tile));

    CHECK(w->event_max == 32768 && w->event_cap == 256, "event_max=%u event_cap=%u expected 32768/256", w->event_max, w->event_cap);
    uint32_t tile = osrs_world_pack_tile(3222, 3218, 0);
    uint32_t ev_before = w->event_used;
    world_obj_add(w, WE_OBJ_COINS, 1, tile, WORLD_NO_OWNER, 0, 200);
    uint32_t ev_after1 = w->event_used;
    for (int k = 0; k < 20; k++) world_obj_add(w, WE_OBJ_COINS, 1, tile, WORLD_NO_OWNER, 0, 200);
    CHECK(ev_after1 == ev_before + 1 && w->event_used == ev_after1, "same-tick stack merge grew events %u -> %u -> %u", ev_before, ev_after1, w->event_used);

    w->agents[0].c.life = WORLD_LIFE_ALIVE;
    WorldLoc l17028 = find_static_loc(w, 17028, 3154, 3743, 0);
    WorldLoc l29635 = find_static_loc(w, 29635, 2452, 3231, 0);
    WorldLoc l12349 = find_static_loc(w, 12349, 3213, 3221, 0);
    WorldLoc l245 = find_static_loc(w, 245, 3038, 3199, 1);
    WorldLoc l246 = find_static_loc(w, 246, 3038, 3199, 2);
    CHECK(l17028.src != WORLD_NONE32 && l29635.src != WORLD_NONE32 && l12349.src != WORLD_NONE32 && l245.src != WORLD_NONE32 && l246.src != WORLD_NONE32,
          "expected trap locs present");
    WorldTarget t17028 = {.tile = l17028.tile, .type = l17028.def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = l17028.shape_angle};
    WorldTarget t29635 = {.tile = l29635.tile, .type = l29635.def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = l29635.shape_angle};
    WorldTarget t12349 = {.tile = l12349.tile, .type = l12349.def, .kind = WORLD_TARGET_LOC, .op = 1, .shape_angle = l12349.shape_angle};
    CHECK(world_traverse_edge(w, &t17028, l17028.def, 3153, 3743, 0) == NULL, "loc 17028 trap blocked");
    CHECK(world_traverse_edge(w, &t29635, l29635.def, 2452, 3232, 0) == NULL, "loc 29635 trap blocked");
    const OsrsWorldEdge* e12349 = world_traverse_edge(w, &t12349, l12349.def, 3213, 3221, 0);
    CHECK(e12349 && e12349->dest == osrs_world_pack_tile(3212, 3221, 0), "loc 12349 goes to 3212,3221,0 not Stronghold");

    world_agent_place(w, 0, 3039, 3199, 1);
    WorldInput up[2] = {{.click = WORLD_CLICK_LOC, .tile = l245.tile, .type = l245.def, .shape_angle = l245.shape_angle, .op = 1}, {0}};
    world_step(w, sc, up);
    for (int k = 0; k < 4; k++) world_step(w, sc, none);
    CHECK(w->agents[0].p.x == 3037 && w->agents[0].p.y == 3199 && w->agents[0].plane == 2,
          "loc 245 climbed to (%d,%d,%u)", w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane);
    WorldInput dn[2] = {{.click = WORLD_CLICK_LOC, .tile = l246.tile, .type = l246.def, .shape_angle = l246.shape_angle, .op = 1}, {0}};
    world_step(w, sc, dn);
    for (int k = 0; k < 4; k++) world_step(w, sc, none);
    CHECK(w->agents[0].p.x == 3039 && w->agents[0].p.y == 3199 && w->agents[0].plane == 1,
          "loc 246 climbed down to (%d,%d,%u)", w->agents[0].p.x, w->agents[0].p.y, w->agents[0].plane);

    world_scratch_destroy(sc);
    wenv_free(&v);
}

static int head_noop_only(const uint8_t* m, int head) {
    static const int lens[WHEAD_N] = WORLD_ACT_SIZES;
    if (m[WMASK_AT[head]] != 1) return 0;
    for (int i = 1; i < lens[head]; i++)
        if (m[WMASK_AT[head] + i]) return 0;
    return 1;
}

static void test_v4_obs_and_masks(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000"};
    WenvVec v = wenv_make(1, 2, 1, over, 1);
    Env* e = &v.envs[0];
    World* w = e->world;
    WobsWorld* o = e->obs;
    WorldAgent* a = &w->agents[0];
    uint8_t* obs = v.obs;
    uint8_t* mask = v.mask;

    /* 1. st->inv_mask non-drop/equip/eat/drink ops match world_target_script exactly across all objects. */
    int inv_bad = 0;
    for (uint32_t obj = 0; obj < WORLD_ENV_OBJ_COUNT; obj++) {
        uint8_t want = o->st->inv_mask[obj];
        for (int k = 0; k < WOBS_OPS; k++) {
            uint8_t verb = wtab_kind(WORLD_ENV_OBJ_OPS[obj], k);
            int expected = verb == WORLD_ENV_OBJ_VERB_DROP;
            if (!expected && verb != WORLD_ENV_OBJ_VERB_EQUIP && verb != WORLD_ENV_OBJ_VERB_EAT && verb != WORLD_ENV_OBJ_VERB_DRINK)
                expected = world_target_script(w, &(WorldTarget){.type = (uint16_t)obj, .kind = WORLD_TARGET_HELD, .op = (uint8_t)(k + 1)},
                                               WORLD_TRIGGER_OP) != 0;
            inv_bad += ((want >> k) & 1) != expected;
        }
    }
    CHECK(!inv_bad, "st->inv_mask had %d mismatches against world_target_script", inv_bad);

    /* 2. Modal self-sabotage: open Bank masks INV/EQUIP/EAT/DRINK/SPELL to noop-only. */
    world_content_script(w, 0, WORLD_SCRIPT_OPEN_BANK, &WORLD_NO_TARGET, 0);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(a->modal == WORLD_MODAL_BANK && head_noop_only(mask, WHEAD_INV) && head_noop_only(mask, WHEAD_EQUIP) &&
          head_noop_only(mask, WHEAD_EAT) && head_noop_only(mask, WHEAD_DRINK) && head_noop_only(mask, WHEAD_SPELL),
          "open bank did not mask INV/EQUIP/EAT/DRINK/SPELL to noop-only");
    a->modal = WORLD_MODAL_NONE;

    /* 3. Quest dialog PAGE_* masks CLOSE and marks the visible page. */
    uint32_t cook = WORLD_NONE32;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++)
        if (w->s->npc_spawns[i].npc == 4626 && world_npc_active(w, i)) { cook = i; break; }
    CHECK(cook != WORLD_NONE32, "Lumbridge Cook spawn present");
    if (cook != WORLD_NONE32) {
        world_agent_place(w, 0, w->npcs[cook].x, w->npcs[cook].y, w->npcs[cook].plane);
        WorldTarget ct = {.tile = osrs_world_pack_tile(w->npcs[cook].x, w->npcs[cook].y, w->npcs[cook].plane),
                          .handle = cook,
                          .type = w->s->npc_spawns[cook].npc,
                          .kind = WORLD_TARGET_NPC,
                          .op = 1};
        world_content_script(w, 0, world_target_script(w, &ct, WORLD_TRIGGER_OP), &ct, 0);
        wobs_write(w, o, 0, 0, obs, mask);
        uint16_t node = world_quest_dialog_node(w, 0);
        const OsrsQuestNode* qn = node != OSRS_QUEST_NODE_END ? &OSRS_QUEST_NODES[node] : NULL;
        CHECK(a->modal == WORLD_MODAL_DIALOG && qn && qn->kind != OSRS_QN_MENU &&
              mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE] == 0 && obs[WOBS_MH_AT + WOBS_MH_A + 1] == 128,
              "quest PAGE dialog: modal=%d close=%u page=%u", a->modal, mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE],
              obs[WOBS_MH_AT + WOBS_MH_A + 1]);
        a->modal = WORLD_MODAL_NONE;
    }

    /* 4. Make-X default WHEAD_COUNT == 0 decodes to WSK_MAKE_ALL (from WE_AMT_ALL). */
    a->modal = WORLD_MODAL_MAKE;
    w->skill->agents[0].fac = (WorldTarget){.kind = WORLD_TARGET_NONE};
    w->skill->agents[0].menu_n = 1;
    w->skill->agents[0].menu[0] = 0;
    wobs_write(w, o, 0, 0, obs, mask);
    mask[WMASK_IFACE + WIF_WIN] = 1;
    int mact[WHEAD_N] = {0};
    mact[WHEAD_IFACE] = WIF_WIN;
    WorldInput min = {0};
    wobs_decode(w, o, 0, mact, mask, &min);
    CHECK(min.modal_op == 1 && min.modal_value == WSK_MAKE_ALL, "Make-X default modal_op=%u value=%u expected %u",
          min.modal_op, min.modal_value, WSK_MAKE_ALL);
    a->modal = WORLD_MODAL_NONE;
    w->skill->agents[0].menu_n = 0;

    /* 5. Equip OSRS_QUEST_WEAR, full-inv unequip + stackable quiver exception, food/karambwan/potion/wilderness masks. */
    uint16_t wild_pot = OSRS_OBJ_NONE;
    for (uint32_t obj = 0; obj < WORLD_ENV_OBJ_COUNT; obj++) {
        const OsrsConsumable* c = world_consumable((uint16_t)obj);
        if (c && (c->flags & OSRS_CONSUMABLE_WILDERNESS_ONLY) && (o->st->inv_mask[obj] >> (WOBS_OPS + 2) & 1)) {
            wild_pot = (uint16_t)obj;
            break;
        }
    }
    CHECK(wild_pot != OSRS_OBJ_NONE, "found wilderness-only drink consumable");
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_worn_clear(&a->worn);
    world_skill_set_level(&a->p, OSRS_SKILL_DEFENCE, 40);
    world_agent_place(w, 0, 3222, 3218, 0);
    osrs_obj_inv_add(&a->inv, 1127, 1);     /* slot 0: rune platebody (Dragon Slayer) */
    osrs_obj_inv_add(&a->inv, 315, 1);      /* slot 1: shrimps */
    osrs_obj_inv_add(&a->inv, 3144, 1);     /* slot 2: cooked karambwan */
    osrs_obj_inv_add(&a->inv, 2428, 1);     /* slot 3: attack potion(4) */
    osrs_obj_inv_add(&a->inv, wild_pot, 1); /* slot 4: wilderness-only potion */
    wobs_index(w, o);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_EAT + 1 + 1] == 0 && mask[WMASK_EAT + 1 + 2] == 0 && mask[WMASK_DRINK + 1 + 3] == 0,
          "pure-heal food masked at full HP and combat pot masked out of combat: shrimp=%u kw=%u pot=%u",
          mask[WMASK_EAT + 2], mask[WMASK_EAT + 3], mask[WMASK_DRINK + 4]);
    a->p.current[OSRS_SKILL_HITPOINTS] = a->p.base[OSRS_SKILL_HITPOINTS] - 1;
    a->p.current[OSRS_SKILL_PRAYER] = 0;
    a->c.in_n = 1;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_EQUIP + 1 + 0] == 0 && mask[WMASK_EAT + 1 + 1] == 1 && mask[WMASK_EAT + 1 + 2] == 1 &&
          mask[WMASK_DRINK + 1 + 3] == 1 && mask[WMASK_DRINK + 1 + 4] == 0,
          "req/wildy masks: plate=%u shrimp=%u kw=%u pot=%u blighted=%u", mask[WMASK_EQUIP + 1], mask[WMASK_EAT + 2],
          mask[WMASK_EAT + 3], mask[WMASK_DRINK + 4], mask[WMASK_DRINK + 5]);

    const OsrsQuestDef* ds1 = &OSRS_QUEST_DEFS[OSRS_QUEST_DRAGONSLAYER1];
    osrs_quest_var_set(a->quest, ds1->progress, ds1->endstate);
    a->p.food_timer = 3;
    a->p.potion_timer = 3;
    world_agent_place(w, 0, 3087, 3530, 0); /* Wilderness */
    wobs_index(w, o);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_EQUIP + 1 + 0] == 1 && mask[WMASK_EAT + 1 + 1] == 0 && mask[WMASK_EAT + 1 + 2] == 1 &&
          mask[WMASK_DRINK + 1 + 3] == 0 && mask[WMASK_DRINK + 1 + 4] == 0 &&
          obs[WOBS_SELF_FOOD_TIMER] > 0 && obs[WOBS_SELF_POTION_TIMER] > 0,
          "timer masks: plate=%u shrimp=%u kw=%u pot=%u blighted=%u obs_ft=%u obs_pt=%u", mask[WMASK_EQUIP + 1],
          mask[WMASK_EAT + 2], mask[WMASK_EAT + 3], mask[WMASK_DRINK + 4], mask[WMASK_DRINK + 5], obs[WOBS_SELF_FOOD_TIMER],
          obs[WOBS_SELF_POTION_TIMER]);

    a->p.food_timer = 0;
    a->p.karambwan_timer = 3;
    a->p.potion_timer = 0;
    wobs_index(w, o);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_EAT + 1 + 1] == 1 && mask[WMASK_EAT + 1 + 2] == 0 && mask[WMASK_DRINK + 1 + 4] == 1 &&
          mask[WMASK_DRINK + 1 + 3] == 1,
          "wildy+kw masks: shrimp=%u kw=%u blighted=%u pot=%u", mask[WMASK_EAT + 2], mask[WMASK_EAT + 3],
          mask[WMASK_DRINK + 5], mask[WMASK_DRINK + 4]);
    a->p.karambwan_timer = 0;
    a->c.in_n = 0;
    a->p.current[OSRS_SKILL_PRAYER] = a->p.base[OSRS_SKILL_PRAYER];

    /* Full-inv unequip masked except stackable quiver ammo already in inventory. */
    a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 1277;
    a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
    a->worn.obj[OSRS_WEARPOS_QUIVER] = 882;
    a->worn.count[OSRS_WEARPOS_QUIVER] = 10;
    a->worn.rev++;
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_inv_add(&a->inv, 882, 5);
    for (int i = 1; i < OSRS_INVENTORY_SIZE; i++) osrs_obj_inv_add(&a->inv, 315, 1);
    wobs_write(w, o, 0, 0, obs, mask);
    int wpn_slot = -1, ammo_slot = -1;
    for (int s = 0; s < WOBS_WORN; s++) {
        if (WORLD_GEAR_WEARPOS[s] == OSRS_WEARPOS_RIGHT_HAND) wpn_slot = s;
        if (WORLD_GEAR_WEARPOS[s] == OSRS_WEARPOS_QUIVER) ammo_slot = s;
    }
    CHECK(wpn_slot >= 0 && ammo_slot >= 0 && mask[WMASK_EQUIP + WACT_SLOT + wpn_slot] == 0 &&
          mask[WMASK_EQUIP + WACT_SLOT + ammo_slot] == 1,
          "full-inv unequip: weapon=%u ammo=%u", wpn_slot >= 0 ? mask[WMASK_EQUIP + WACT_SLOT + wpn_slot] : 99,
          ammo_slot >= 0 ? mask[WMASK_EQUIP + WACT_SLOT + ammo_slot] : 99);

    /* 6. GE collection space and player orders without a reference quote. */
    world_agent_place(w, 0, 3164, 3487, 0);
    w->econ->agents[0].ge_view = WE_GE_VIEW_OFFERS;
    w->econ->agents[0].setup_slot = WE_NONE8;
    a->modal = WORLD_MODAL_GE;
    WmSlot* gs = &w->econ->ge.slots[0];
    gs->state = WM_SLOT_BUY;
    gs->item = wm_item_of_obj(315);
    gs->collect_items = 1;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_ITEMS] == 0 && mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_NOTES] == 0 &&
          mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_BANK] == 1 && mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_INV] == 0 &&
          mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_BANK] == 1,
          "GE full-inv collect masks: items=%u notes=%u bank=%u btn_inv=%u btn_bank=%u",
          mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_ITEMS], mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_NOTES],
          mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_BANK], mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_INV],
          mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_BANK]);
    *gs = (WmSlot){0};
    uint16_t no_ask_obj = OSRS_OBJ_NONE, no_bid_obj = OSRS_OBJ_NONE;
    for (uint32_t i = 0; i < WM_ITEM_COUNT; i++) {
        if (no_ask_obj == OSRS_OBJ_NONE && (WM_ITEMS[i].flags & WM_ITEM_NO_ASK)) no_ask_obj = WM_ITEMS[i].obj;
        if (no_bid_obj == OSRS_OBJ_NONE && (WM_ITEMS[i].flags & WM_ITEM_NO_BID)) no_bid_obj = WM_ITEMS[i].obj;
    }
    CHECK(no_ask_obj != OSRS_OBJ_NONE && no_bid_obj != OSRS_OBJ_NONE, "found GE items missing a reference ask or bid");
    if (no_ask_obj != OSRS_OBJ_NONE && no_bid_obj != OSRS_OBJ_NONE) {
        osrs_obj_inv_clear(&a->inv);
        osrs_obj_inv_add(&a->inv, no_bid_obj, 1);
        osrs_obj_inv_add(&a->inv, WE_OBJ_COINS, 1000000);
        w->econ->agents[0].setup_slot = WE_NONE8;
        wobs_write(w, o, 0, 0, obs, mask);
        CHECK(mask[WMASK_IFACE + WIF_INV + 0] == 1, "GE P2P sell mask on WM_ITEM_NO_BID=%u", mask[WMASK_IFACE + WIF_INV + 0]);
        w->econ->agents[0].setup_slot = 0;
        w->econ->agents[0].setup_side = WM_BUY;
        w->econ->agents[0].setup_obj = no_ask_obj;
        w->econ->agents[0].setup_qty = 1;
        w->econ->agents[0].setup_price = 0;
        wobs_write(w, o, 0, 0, obs, mask);
        CHECK(!mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] && !mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_PRICE_GUIDE] &&
              mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_PRICE], "GE order without a player price must allow manual pricing only");
        w->econ->agents[0].setup_price = 1000;
        wobs_write(w, o, 0, 0, obs, mask);
        CHECK(mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM] == 1, "GE P2P buy confirm mask on WM_ITEM_NO_ASK=%u",
              mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_CONFIRM]);
        w->econ->agents[0].setup_slot = WE_NONE8;
    }
    a->modal = WORLD_MODAL_NONE;

    /* 7. Stance pending while delayed, WOBS_SELF_* timers/route/home/bank, WOBS_NPC hp/in_combat_other/dying + dying NPC guard. */
    world_agent_place(w, 0, 3222, 3218, 0);
    a->c.stance_pending = 2; /* 1 + style 1 */
    a->delay_state = WORLD_DELAY_ACTIVE;
    a->home_landed = w->tick;
    a->frozen_until = w->tick + 10;
    a->action_delay = w->tick + 4;
    a->route_n = 2;
    a->route_i = 0;
    a->route_xy[1][0] = 3226;
    a->route_xy[1][1] = 3214;
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_inv_add(&a->inv, WE_OBJ_COINS, 5000);
    wb_deposit(&w->banks[0], &a->inv, 0, 5000);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_STYLE + 0] == 0 && mask[WMASK_SIDE + WACT_SIDE_STYLE + 1] == 0,
          "delayed masks SIDE styles: style0=%u style1=%u", mask[WMASK_SIDE + WACT_SIDE_STYLE + 0],
          mask[WMASK_SIDE + WACT_SIDE_STYLE + 1]);
    a->delay_state = WORLD_DELAY_NONE;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_STYLE + 0] == 1 && mask[WMASK_SIDE + WACT_SIDE_STYLE + 1] == 0,
          "stance_pending mask: style0=%u style1=%u", mask[WMASK_SIDE + WACT_SIDE_STYLE + 0],
          mask[WMASK_SIDE + WACT_SIDE_STYLE + 1]);
    a->delay_state = WORLD_DELAY_ACTIVE;
    CHECK(obs[WOBS_SELF_HOME_COOLDOWN] > 0 && obs[WOBS_SELF_FROZEN] > 0 && obs[WOBS_SELF_ATTACK_TIMER] > 0 &&
          obs[WOBS_SELF_ROUTE_DX] > 128 && obs[WOBS_SELF_ROUTE_DY] < 128 &&
          obs[WOBS_SELF_BANK_LOG_COINS] > 0 && obs[WOBS_SELF_BANK_USED] > 0,
          "v4 self scalars: home_cd=%u frozen=%u atk=%u rdx=%u rdy=%u bcoins=%u bused=%u",
          obs[WOBS_SELF_HOME_COOLDOWN], obs[WOBS_SELF_FROZEN], obs[WOBS_SELF_ATTACK_TIMER], obs[WOBS_SELF_ROUTE_DX],
          obs[WOBS_SELF_ROUTE_DY], obs[WOBS_SELF_BANK_LOG_COINS], obs[WOBS_SELF_BANK_USED]);

    a->delay_state = WORLD_DELAY_NONE;
    a->c.stance_pending = 0;
    uint32_t npc = WORLD_NONE32;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++)
        if (world_npc_active(w, i) && (w->combat.npc[i].flags & WORLD_NPC_CAN_ATTACK) && w->combat.npc[i].hp >= 10) { npc = i; break; }
    CHECK(npc != WORLD_NONE32, "found attackable NPC for WOBS_NPC checks");
    if (npc != WORLD_NONE32) {
        world_agent_place(w, 0, w->npcs[npc].x, w->npcs[npc].y, w->npcs[npc].plane);
        w->combat.npc[npc].hp /= 2;
        world_npc_damaged_sync(w, npc);
        w->npcs[npc].mode = WORLD_NPC_COMBAT;
        w->combat.npc[npc].target = 1; /* fighting agent 1, not agent 0 */
        wobs_index(w, o);
        wobs_write(w, o, 0, 0, obs, mask);
        int slot = -1;
        for (int k = 0; k < o->agents[0].n_npc; k++)
            if (o->agents[0].npc[k].idx == npc) { slot = k; break; }
        CHECK(slot >= 0, "NPC visible in obs");
        if (slot >= 0) {
            const uint8_t* nr = obs + WOBS_NPC_AT + slot * WOBS_NPC_BYTES;
            CHECK(nr[8] > 100 && nr[8] < 160 && nr[9] == 255 && nr[10] == 0, "WOBS_NPC hp=%u other=%u dying=%u", nr[8], nr[9], nr[10]);
            w->npcs[npc].mode = WORLD_NPC_DYING;
            o->agents[0].sel = WOBS_SEL_ITEM;
            o->agents[0].sel_slot = 0;
            wobs_index(w, o);
            wobs_write(w, o, 0, 0, obs, mask);
            int slot2 = -1;
            for (int k = 0; k < o->agents[0].n_npc; k++)
                if (o->agents[0].npc[k].idx == npc) { slot2 = k; break; }
            CHECK(slot2 >= 0 && obs[WOBS_NPC_AT + slot2 * WOBS_NPC_BYTES + 10] == 255 &&
                  mask[WMASK_PRIMARY + WACT_NPC + slot2 * WOBS_OPS] == 0,
                  "dying NPC byte=%u sel_item mask=%u", slot2 >= 0 ? obs[WOBS_NPC_AT + slot2 * WOBS_NPC_BYTES + 10] : 0,
                  slot2 >= 0 ? mask[WMASK_PRIMARY + WACT_NPC + slot2 * WOBS_OPS] : 99);
        }
    }

    wenv_free(&v);
}

static void test_v5_masks_modals_and_cache(void) {
    const char* over[] = {"env.life_mean_ticks=1000000000"};
    WenvVec v = wenv_make(1, 2, 1, over, 1);
    World* w = v.envs[0].world;
    WobsWorld* o = v.envs[0].obs;
    WorldAgent* a = &w->agents[0];
    uint8_t* obs = v.obs;
    uint8_t* mask = v.mask;

    /* 1. GE Collect-All-to-Inventory noting when collect_items > 1 && !stackable && certable. */
    world_agent_place(w, 0, 3164, 3487, 0);
    w->econ->agents[0].ge_view = WE_GE_VIEW_OFFERS;
    w->econ->agents[0].setup_slot = WE_NONE8;
    a->modal = WORLD_MODAL_GE;
    osrs_obj_inv_clear(&a->inv);
    uint16_t shrimp_cert = osrs_obj_cert_link(315);
    osrs_obj_inv_add(&a->inv, shrimp_cert, 1);
    for (int i = 1; i < OSRS_INVENTORY_SIZE; i++) osrs_obj_inv_add(&a->inv, 1511, 1); /* full inv, holding noted shrimp */
    WmSlot* gs = &w->econ->ge.slots[0];
    *gs = (WmSlot){0};
    gs->state = WM_SLOT_BUY;
    gs->item = wm_item_of_obj(315);
    gs->collect_items = 5;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_ITEMS] == 0 && mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_NOTES] == 1 &&
          mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_INV] == 1,
          "GE collect-all note room check: items=%u notes=%u btn_inv=%u", mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_ITEMS],
          mask[WMASK_IFACE + WIF_GE + WOBS_GE_COLLECT_NOTES], mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_GE_COLLECT_INV]);
    int gact[WHEAD_N] = {0};
    gact[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_GE_COLLECT_INV;
    WorldInput gin = {0};
    wobs_decode(w, o, 0, gact, mask, &gin);
    CHECK(gin.modal_op == WE_GE_COLLECT_ALL && gin.modal_value == WE_COLLECT_NOTES,
          "GE collect-all decode: op=%u val=%u expected %u", gin.modal_op, gin.modal_value, WE_COLLECT_NOTES);
    *gs = (WmSlot){0};
    a->modal = WORLD_MODAL_NONE;

    /* 2. Colosseum draft/claim and Gauntlet singing bowl modals. */
    gc_ensure(w);
    WorldGcInst* gci = &w->gauntlet_colo->inst[0];
    gci->mode = GC_MODE_COLO;
    gci->wave = 0;
    gci->chest_n = 0;
    gci->draft_opt[0] = GC_MOD_RELENTLESS;
    gci->draft_opt[1] = GC_MOD_BLASPHEMY;
    gci->draft_opt[2] = GC_MOD_FRAILTY;
    gci->modal_kind = GC_MODAL_COLO_DRAFT;
    w_pause(w, 0, WORLD_MODAL_DIALOG, WORLD_SCRIPT_GAUNTLET_COLO, &WORLD_NO_TARGET, 0);
    wobs_write(w, o, 0, 0, obs, mask);
    int win_cnt = 0;
    for (int k = 0; k < WOBS_WIN; k++) win_cnt += mask[WMASK_IFACE + WIF_WIN + k];
    CHECK(win_cnt == 3 && mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE] == 0 && obs[WOBS_MH_AT + WOBS_MH_A + 1] == 64,
          "Colo initial draft: win_unmasked=%d close=%u tag=%u", win_cnt, mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE],
          obs[WOBS_MH_AT + WOBS_MH_A + 1]);
    gci->wave = 1;
    gci->chest_n = 1;
    gci->chest[0] = (WorldGcLoot){GC_OBJ_SUNFIRE_SPLINTERS, 0, 100};
    wobs_write(w, o, 0, 0, obs, mask);
    int win_cnt2 = 0;
    for (int k = 0; k < WOBS_WIN; k++) win_cnt2 += mask[WMASK_IFACE + WIF_WIN + k];
    CHECK(win_cnt2 == 4 && mask[WMASK_IFACE + WIF_WIN + 3] == 1, "Colo post-wave1 draft: win_unmasked=%d", win_cnt2);
    gci->modal_kind = GC_MODAL_COLO_CLAIM;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_IFACE + WIF_WIN] == 1 && mask[WMASK_IFACE + WIF_WIN + 1] == 0 && mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE] == 0,
          "Colo claim modal: win0=%u win1=%u close=%u", mask[WMASK_IFACE + WIF_WIN], mask[WMASK_IFACE + WIF_WIN + 1],
          mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]);
    gci->mode = GC_MODE_GAUNTLET;
    gci->modal_kind = GC_MODAL_SINGING_BOWL;
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_inv_add(&a->inv, GC_OBJ_G_SHARDS, 15);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_IFACE + WIF_WIN + (GC_BOWL_VIAL - 1)] == 1 && mask[WMASK_IFACE + WIF_WIN + (GC_BOWL_TELE - 1)] == 0 &&
          mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE] == 1,
          "Gauntlet bowl modal: vial=%u tele=%u close=%u", mask[WMASK_IFACE + WIF_WIN + (GC_BOWL_VIAL - 1)],
          mask[WMASK_IFACE + WIF_WIN + (GC_BOWL_TELE - 1)], mask[WMASK_IFACE + WIF_BTN + WOBS_BTN_CLOSE]);
    gci->mode = GC_MODE_NONE;
    gci->modal_kind = GC_MODAL_NONE;
    w_close_modal(w, 0);

    /* 3. WHEAD_PRIMARY + WHEAD_SPELL simultaneous selection skips conflicting non-walk primary click. */
    uint32_t atk_npc = WORLD_NONE32;
    for (uint32_t i = 0; i < w->s->npc_spawn_count; i++)
        if (world_npc_active(w, i) && (w->combat.npc[i].flags & WORLD_NPC_CAN_ATTACK)) { atk_npc = i; break; }
    CHECK(atk_npc != WORLD_NONE32, "found attackable NPC for PRIMARY+SPELL check");
    if (atk_npc != WORLD_NONE32) {
        world_agent_place(w, 0, w->npcs[atk_npc].x, w->npcs[atk_npc].y, w->npcs[atk_npc].plane);
        osrs_obj_inv_clear(&a->inv);
        osrs_obj_worn_clear(&a->worn);
        osrs_obj_inv_add(&a->inv, 556, 20); /* air runes */
        osrs_obj_inv_add(&a->inv, 558, 20); /* mind runes */
        wobs_index(w, o);
        wobs_write(w, o, 0, 0, obs, mask);
        int npc_slot = -1;
        for (int k = 0; k < o->agents[0].n_npc; k++)
            if (o->agents[0].npc[k].idx == atk_npc) { npc_slot = k; break; }
        int ws_class = -1;
        for (int k = 0; k < WOBS_SPELLS; k++)
            if (mask[WMASK_SPELL + 1 + k] && w->skill->other->ix->book[o->agents[0].book][k] == WSO_BOOK_ON_TARGET) { ws_class = 1 + k; break; }
        int aop = -1;
        for (int op = 0; op < WOBS_OPS && npc_slot >= 0; op++)
            if (mask[WMASK_PRIMARY + WACT_NPC + npc_slot * WOBS_OPS + op]) { aop = op; break; }
        CHECK(npc_slot >= 0 && ws_class > 0 && aop >= 0, "PRIMARY+SPELL setup: slot=%d ws=%d aop=%d", npc_slot, ws_class, aop);
        if (npc_slot >= 0 && ws_class > 0 && aop >= 0) {
            int sact[WHEAD_N] = {0};
            sact[WHEAD_PRIMARY] = WACT_NPC + npc_slot * WOBS_OPS + aop;
            sact[WHEAD_SPELL] = ws_class;
            WorldInput sin = {0};
            wobs_decode(w, o, 0, sact, mask, &sin);
            CHECK(o->agents[0].sel == WOBS_SEL_SPELL && sin.click == WORLD_CLICK_NONE,
                  "PRIMARY+SPELL simultaneous: sel=%u click=%u", o->agents[0].sel, sin.click);
            wobs_write(w, o, 0, 0, obs, mask);
            int sact2[WHEAD_N] = {0};
            sact2[WHEAD_PRIMARY] = WACT_NPC + npc_slot * WOBS_OPS;
            WorldInput sin2 = {0};
            wobs_decode(w, o, 0, sact2, mask, &sin2);
            CHECK(sin2.click == WORLD_CLICK_NPC && sin2.op == WORLD_OP_SPELL && sin2.spell != 0,
                  "PRIMARY+SPELL follow-up cast: click=%u op=%u spell=%u", sin2.click, sin2.op, sin2.spell);
        }
    }

    /* 4. WHEAD_SIDE cooldown (WOBS_SIDE_CD ticks) and run >= 10% hysteresis. */
    a->move_speed = WORLD_MOVE_WALK;
    a->p.run_energy = 5 * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_RUN] == 0, "run < 10%% masked when turning ON: %u", mask[WMASK_SIDE + WACT_SIDE_RUN]);
    a->p.run_energy = 15 * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_RUN] == 0, "run < 20%% masked when turning ON: %u", mask[WMASK_SIDE + WACT_SIDE_RUN]);
    a->p.run_energy = 25 * OSRS_RUN_ENERGY_UNITS_PER_PERCENT;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_RUN] == 1 && mask[WMASK_SIDE + WACT_SIDE_RETALIATE] == 1,
          "run >= 20%% and retaliate unmasked before cd: run=%u retal=%u", mask[WMASK_SIDE + WACT_SIDE_RUN],
          mask[WMASK_SIDE + WACT_SIDE_RETALIATE]);
    int ract[WHEAD_N] = {0};
    ract[WHEAD_SIDE] = WACT_SIDE_RETALIATE;
    WorldInput rin = {0};
    wobs_decode(w, o, 0, ract, mask, &rin);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_RETALIATE] == 0, "retaliate masked during cooldown: %u", mask[WMASK_SIDE + WACT_SIDE_RETALIATE]);
    w->tick += WOBS_SIDE_CD;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_SIDE + WACT_SIDE_RETALIATE] == 1, "retaliate unmasked after cooldown: %u", mask[WMASK_SIDE + WACT_SIDE_RETALIATE]);

    /* 5. Five trace mask leaks: Goblin Mail, bow quiver, facility inputs, gather tool, tinderbox->logs on fire. */
    CHECK((o->st->inv_mask[288] >> WOBS_OPS & 1) == 0 && (o->st->inv_mask[286] >> WOBS_OPS & 1) == 0 &&
          (o->st->inv_mask[287] >> WOBS_OPS & 1) == 0,
          "Goblin Mail masked out of WHEAD_EQUIP");
    if (atk_npc != WORLD_NONE32) {
        world_agent_place(w, 0, w->npcs[atk_npc].x, w->npcs[atk_npc].y, w->npcs[atk_npc].plane);
        osrs_obj_worn_clear(&a->worn);
        a->worn.obj[OSRS_WEARPOS_RIGHT_HAND] = 841; /* shortbow */
        a->worn.count[OSRS_WEARPOS_RIGHT_HAND] = 1;
        a->worn.rev++;
        wobs_index(w, o);
        wobs_write(w, o, 0, 0, obs, mask);
        int ns = -1;
        for (int k = 0; k < o->agents[0].n_npc; k++)
            if (o->agents[0].npc[k].idx == atk_npc) { ns = k; break; }
        uint8_t aops = ns >= 0 ? o->st->npc_attack_op[o->agents[0].npc[ns].row] : 0;
        int aop = aops ? __builtin_ctz(aops) : -1;
        CHECK(ns >= 0 && aop >= 0 && mask[WMASK_PRIMARY + WACT_NPC + ns * WOBS_OPS + aop] == 0,
              "shortbow with empty quiver masks NPC Attack: mask=%u", ns >= 0 && aop >= 0 ? mask[WMASK_PRIMARY + WACT_NPC + ns * WOBS_OPS + aop] : 99);
        a->worn.obj[OSRS_WEARPOS_QUIVER] = 877; /* bronze bolts (incompatible with shortbow) */
        a->worn.count[OSRS_WEARPOS_QUIVER] = 10;
        a->worn.rev++;
        wobs_write(w, o, 0, 0, obs, mask);
        CHECK(ns >= 0 && aop >= 0 && mask[WMASK_PRIMARY + WACT_NPC + ns * WOBS_OPS + aop] == 0,
              "shortbow with bolts masks NPC Attack: mask=%u", ns >= 0 && aop >= 0 ? mask[WMASK_PRIMARY + WACT_NPC + ns * WOBS_OPS + aop] : 99);
        a->worn.obj[OSRS_WEARPOS_QUIVER] = 882; /* bronze arrows */
        a->worn.rev++;
        wobs_write(w, o, 0, 0, obs, mask);
        CHECK(ns >= 0 && aop >= 0 && mask[WMASK_PRIMARY + WACT_NPC + ns * WOBS_OPS + aop] == 1,
              "shortbow with bronze arrows unmasks NPC Attack: mask=%u", ns >= 0 && aop >= 0 ? mask[WMASK_PRIMARY + WACT_NPC + ns * WOBS_OPS + aop] : 99);
        osrs_obj_worn_clear(&a->worn);
        a->worn.rev++;
    }
    /* Spinning wheel (Lumbridge castle 1st floor 3209,3213,1) without wool vs with wool. */
    world_agent_place(w, 0, 3209, 3213, 1);
    osrs_obj_inv_clear(&a->inv);
    wobs_index(w, o);
    wobs_write(w, o, 0, 0, obs, mask);
    int wheel_k = -1;
    for (int k = 0; k < o->agents[0].n_loc; k++)
        if (w->skill->ix->def_facility[o->agents[0].loc[k].shown] & SKILL_FACILITY_SPINNING_WHEEL) { wheel_k = k; break; }
    CHECK(wheel_k >= 0, "found spinning wheel at Lumbridge 3209,3213,1");
    if (wheel_k >= 0) {
        int any_w = 0;
        for (int op = 0; op < WOBS_OPS; op++) any_w |= mask[WMASK_PRIMARY + WACT_LOC + wheel_k * WOBS_OPS + op];
        CHECK(any_w == 0, "spinning wheel masked without wool: any=%d", any_w);
        osrs_obj_inv_add(&a->inv, 1737, 1); /* wool */
        wobs_write(w, o, 0, 0, obs, mask);
        int any_w2 = 0;
        for (int op = 0; op < WOBS_OPS; op++) any_w2 |= mask[WMASK_PRIMARY + WACT_LOC + wheel_k * WOBS_OPS + op];
        CHECK(any_w2 == 1, "spinning wheel unmasked with wool: any=%d", any_w2);
    }
    /* Tree gather without axe vs with Bronze axe (1351). */
    world_agent_place(w, 0, 3222, 3218, 0);
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_worn_clear(&a->worn);
    a->worn.rev++;
    wobs_index(w, o);
    wobs_write(w, o, 0, 0, obs, mask);
    int tree_k = -1;
    for (int k = 0; k < o->agents[0].n_loc; k++) {
        uint16_t gr = w->skill->ix->def_gather[o->agents[0].loc[k].def];
        if (gr != WORLD_NONE16 && SKILL_ROWS[gr].skill == OSRS_SKILL_WOODCUTTING && SKILL_ROWS[gr].level == 1) { tree_k = k; break; }
    }
    CHECK(tree_k >= 0, "found level 1 tree near Lumbridge spawn");
    if (tree_k >= 0) {
        int gop = w->skill->ix->def_gather_op[o->agents[0].loc[tree_k].def] - 1;
        CHECK(mask[WMASK_PRIMARY + WACT_LOC + tree_k * WOBS_OPS + gop] == 0,
              "tree masked without axe: mask=%u", mask[WMASK_PRIMARY + WACT_LOC + tree_k * WOBS_OPS + gop]);
        osrs_obj_inv_add(&a->inv, 1351, 1); /* bronze axe */
        wobs_write(w, o, 0, 0, obs, mask);
        CHECK(mask[WMASK_PRIMARY + WACT_LOC + tree_k * WOBS_OPS + gop] == 1,
              "tree unmasked with bronze axe: mask=%u", mask[WMASK_PRIMARY + WACT_LOC + tree_k * WOBS_OPS + gop]);
    }
    /* Tinderbox (590) -> Logs (1511) on open tile vs fire centrepiece tile. */
    world_agent_place(w, 0, 3222, 3218, 0);
    osrs_obj_inv_clear(&a->inv);
    osrs_obj_inv_add(&a->inv, 590, 1);
    osrs_obj_inv_add(&a->inv, 1511, 1);
    wobs_index(w, o);
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_INV + WACT_INV_USE + 0] == 1, "tinderbox Use unmasked on open tile");
    uint32_t ftile = osrs_world_pack_tile(3222, 3218, 0);
    w_loc_add(w, w->skill->ix->fire_def, ftile, w->skill->ix->fire_shape_angle, 50);
    wobs_write(w, o, 0, 0, obs, mask);
    o->agents[0].sel = WOBS_SEL_ITEM;
    o->agents[0].sel_slot = 0;
    o->agents[0].sel_obj = 590;
    wobs_write(w, o, 0, 0, obs, mask);
    CHECK(mask[WMASK_INV + WACT_INV_USE + 1] == 0, "tinderbox->logs masked on occupied fire tile: %u", mask[WMASK_INV + WACT_INV_USE + 1]);
    o->agents[0].sel = WOBS_SEL_NONE;
    wenv_free(&v);

    /* 6. Differential cache fuzzer: 16,000+ agent-ticks across 10 hubs, BOTH apw=1 and apw=4, 0 obs & 0 mask mismatches. */
    static const uint16_t HUBS[10][3] = {
        {3222, 3218, 0}, {3164, 3487, 0}, {3212, 3428, 0}, {3093, 3244, 0}, {2965, 3379, 0},
        {3293, 3180, 0}, {2662, 3305, 0}, {2757, 3477, 0}, {3087, 3530, 0}, {3209, 3213, 1},
    };
    int diff_obs_bad = 0, diff_mask_bad = 0, diff_ticks = 0;
    int apws[2] = {1, 4};
    for (int ai = 0; ai < 2; ai++) {
        int apw = apws[ai];
        int n_worlds = apw == 1 ? 10 : 5;
        int ticks = apw == 1 ? 800 : 400; /* 10*1*800 = 8000 + 5*4*400 = 8000 -> 16,000 agent-ticks */
        const char* ov2[] = {"env.life_mean_ticks=500"};
        WenvVec dv = wenv_make(n_worlds, apw, 1, ov2, 1);
        for (int e = 0; e < dv.n_envs; e++) {
            for (int ag = 0; ag < apw; ag++) {
                int h = (e * apw + ag) % 10;
                world_agent_place(dv.envs[e].world, (uint32_t)ag, HUBS[h][0], HUBS[h][1], HUBS[h][2]);
                wobs_invalidate(dv.envs[e].obs, (uint32_t)ag);
            }
            wobs_index(dv.envs[e].world, dv.envs[e].obs);
            for (int ag = 0; ag < apw; ag++)
                wobs_write(dv.envs[e].world, dv.envs[e].obs, (uint32_t)ag, dv.envs[e].life[ag].marks.wealth,
                           dv.envs[e].agents[ag].observations, dv.envs[e].agents[ag].action_mask);
        }
        uint8_t ref_obs[WOBS_SIZE], ref_mask[WMASK_SIZE];
        for (uint32_t t = 0; t < (uint32_t)ticks; t++) {
            wenv_policy(&dv, 1337u + (uint64_t)ai, t, 0.5);
            wenv_step(&dv);
            for (int e = 0; e < dv.n_envs; e++) {
                World* dw = dv.envs[e].world;
                WobsWorld* dobs = dv.envs[e].obs;
                for (int ag = 0; ag < apw; ag++) {
                    uint8_t* got_obs = dv.envs[e].agents[ag].observations;
                    uint8_t* got_mask = dv.envs[e].agents[ag].action_mask;
                    WobsAgent* oa = &dobs->agents[ag];
                    WobsAgent backup = *oa;
                    uint8_t saved_sel = oa->sel, saved_ss = oa->sel_slot, saved_sp = oa->sel_spell;
                    uint16_t saved_so = oa->sel_obj;
                    uint8_t saved_page = oa->page, saved_letter = oa->letter;
                    wobs_invalidate(dobs, (uint32_t)ag);
                    oa->sel = saved_sel, oa->sel_slot = saved_ss, oa->sel_spell = saved_sp, oa->sel_obj = saved_so;
                    oa->modal_seen = backup.modal_seen, oa->page = saved_page, oa->letter = saved_letter;
                    oa->side_style_cd = backup.side_style_cd, oa->side_retal_cd = backup.side_retal_cd, oa->side_run_cd = backup.side_run_cd;
                    oa->side_spec_cd = backup.side_spec_cd, oa->side_ac_cd = backup.side_ac_cd, oa->side_acd_cd = backup.side_acd_cd;
                    oa->side_prayer_cd = backup.side_prayer_cd;
                    memcpy(oa->unequip_cd, backup.unequip_cd, sizeof(oa->unequip_cd));
                    oa->unequip_cd_active = backup.unequip_cd_active;
                    memset(ref_obs, 0, sizeof(ref_obs));
                    memset(ref_mask, 0, sizeof(ref_mask));
                    wobs_write(dw, dobs, (uint32_t)ag, dv.envs[e].life[ag].marks.wealth, ref_obs, ref_mask);
                    /* WOBS_SELF_SEEN (4 bytes) is written by world_env_observe, not wobs_write. */
                    memcpy(ref_obs + WOBS_SELF_SEEN, got_obs + WOBS_SELF_SEEN, 4);
                    if (memcmp(got_obs, ref_obs, WOBS_SIZE) != 0) {
                        if (diff_obs_bad < 5) {
                            for (int bi = 0; bi < WOBS_SIZE; bi++)
                                if (got_obs[bi] != ref_obs[bi]) {
                                    fprintf(stderr, "DIFF OBS apw=%d e=%d ag=%d t=%u byte=%d got=%u ref=%u\n", apw, e, ag, t, bi, got_obs[bi], ref_obs[bi]);
                                    break;
                                }
                        }
                        diff_obs_bad++;
                    }
                    if (memcmp(got_mask, ref_mask, WMASK_SIZE) != 0) {
                        if (diff_mask_bad < 5) {
                            for (int bi = 0; bi < WMASK_SIZE; bi++)
                                if (got_mask[bi] != ref_mask[bi]) {
                                    fprintf(stderr, "DIFF MASK apw=%d e=%d ag=%d t=%u idx=%d got=%u ref=%u modal=%u sel=%u\n",
                                            apw, e, ag, t, bi, got_mask[bi], ref_mask[bi], dw->agents[ag].modal, backup.sel);
                                    break;
                                }
                        }
                        diff_mask_bad++;
                    }
                    WobsLoc* cb = oa->cand_big;
                    WobsXY8* cxy = oa->cand_xy_big;
                    *oa = backup;
                    if (!oa->cand_big) oa->cand_big = cb, oa->cand_xy_big = cxy;
                    diff_ticks++;
                }
            }
        }
        wenv_free(&dv);
    }
    CHECK(diff_ticks == 16000 && !diff_obs_bad && !diff_mask_bad,
          "differential cache fuzzer (%d agent-ticks): obs_bad=%d mask_bad=%d", diff_ticks, diff_obs_bad, diff_mask_bad);
    printf("v5 differential cache fuzzer: %d agent-ticks (apw=1 & apw=4 across 10 hubs), %d obs mismatches, %d mask mismatches\n",
           diff_ticks, diff_obs_bad, diff_mask_bad);
}

int main(void) {
    printf("obs %d B (scalars %d), mask %d B over %d heads\n", WOBS_SIZE, WOBS_SCALARS, WMASK_SIZE, WHEAD_N);
    CHECK(WOBS_SIZE <= 2048 && WMASK_SIZE <= 1188, "obs or mask over the byte budget");
    test_type_tables();
    test_drop_iop();
    test_fresh_scalars_zero();
    test_score_worlds();
    test_long_score_progress();
    test_life_target_reuse();
    test_observed_score();
    test_loss_exposure();
    test_score_and_training_same_rollout();
    test_quest_progress_obs();
    test_v4_obs_and_masks();
    test_v5_masks_modals_and_cache();
    test_masked_class_aborts();
    test_fuzz_and_lifecycle();
    test_thread_determinism();
    test_modal_fuzz();
    test_player_attack_mask();
    test_headless_eval();
    test_reset_banks();
    test_pvp_retire_dying_event_pool_and_traps();
    printf("%d/%d tests passed\n", checks - fails, checks);
    return fails != 0;
}
