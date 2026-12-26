/* Slayer round 2 end to end through the osrs_world env's action heads (every class checked against the mask). One account with the combat
   skills, Slayer and Crafting raised and points granted in setup (round 1 earns them through the heads); setup only places the agent and
   hands it items, every click is a head class chosen from the observation:
   - Nieve and Duradel (spawned multinpc bases) assign
   - a master's Rewards op opens the Slayer modal: header points, an entry per unlock, item, cancel, block and unblock slot
   - the helmet parts refuse to combine before Malevolent masquerade; bought, they make a Slayer helmet, which disassembles back
   - an item reward (slayer ring) costs its points; cancel ends a task for 30; block files it for 100 and unblock frees the slot
   - a rockslug floors at 1 hitpoint until a bag of salt finishes it; with Gargoyle Smasher a held rock hammer finishes a gargoyle itself
   - with Bigger and Badder, task kills of crawling hands raise a superior (1/200) that only the agent fights and whose kill gives its xp
   - the slayer ring and the enchanted gem have a Check op; the ring's Teleport menu masks the Slayer Tower until Priest in Peril is done,
     then lands there; its last charge leaves an enchanted gem; worn, its Check and Teleport (the same menu) work, Master, Partner and Log
     are masked
   - Konar binds her task to an area shown in the obs: kills there count and drop brimstone keys, kills outside count nothing; her areas are
     only ones the agent can enter (no quest-locked area without its quest), the Smoke Devil Dungeon among them
   - the brimstone chest refuses an Unlock without a key and opens with one: the key spent, its loot held */
#include "ocean/osrs/tests/world_heads_fixture.h"

/** The master row of the given combat level gate and kind. */
static int master_row(int combat, WorldSlayerKind kind) {
    for (int m = 0; m < WORLD_SLAYER_MASTER_COUNT; m++)
        if (WORLD_SLAYER_MASTERS[m].combat_level == combat && WORLD_SLAYER_MASTERS[m].kind == kind) return m;
    world_abort("slayer rewards e2e: no such master");
    return -1;
}

/** The op class of master m's op on its first spawn, after placing the agent by it. */
static int master_click(int m, int op) {
    uint32_t i = spawn_of(WORLD_SLAYER_MASTERS[m].npc[0]);
    place_by_npc(i);
    int c = npc_class(i, op);
    if (!c) return 0;
    act[WHEAD_PRIMARY] = c;
    tick();
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 20);
    tick();
    return 1;
}

static int assign_at(int m) {
    uint8_t before = AG->slayer.task;
    return master_click(m, WORLD_SLAYER_MASTERS[m].op) && AG->slayer.task && AG->slayer.task != before && AG->slayer.master == m + 1;
}

static int rewards_open(int m) { return master_click(m, WORLD_SLAYER_MASTERS[m].rewards_op) && AG->modal == WORLD_MODAL_SLAYER; }

static const uint8_t* entry_rec(int e) { return obs() + WOBS_MREC_AT + (e % WOBS_WIN) * WOBS_MREC_BYTES; }

/** Turns to entry e's page, then clicks its window with COUNT amt; 0 when the mask refused it. */
static int entry_click(int e, int amt) {
    for (int t = 0; t < 4 && OA->page != e / WOBS_WIN; t++) {
        act[WHEAD_IFACE] = WIF_BTN + (OA->page < e / WOBS_WIN ? WOBS_BTN_PAGE_DOWN : WOBS_BTN_PAGE_UP);
        tick();
    }
    int k = e % WOBS_WIN;
    if (OA->page != e / WOBS_WIN || !mask()[WMASK_IFACE + WIF_WIN + k]) return 0;
    act[WHEAD_IFACE] = WIF_WIN + k;
    act[WHEAD_COUNT] = amt + 1;
    tick();
    return 1;
}

static void close_modal(void) {
    if (AG->modal != WORLD_MODAL_NONE) act[WHEAD_IFACE] = WIF_BTN + WOBS_BTN_CLOSE;
    tick();
}

static int equip_click(int c) {
    if (!mask()[WMASK_EQUIP + c]) return 0;
    act[WHEAD_EQUIP] = c;
    tick();
    return 1;
}

enum { RING_CAVE, RING_TOWER, RING_DUNGEON };

/** A locked destination is still displayed. Check its record as well as the IFACE class so a missing menu cannot pass for a lock. */
static int ring_option(uint16_t ring, int k, int open) {
    const WorldJewelFamily* f = &WORLD_JEWEL_FAMILIES[wso_jewel(ring)->family];
    const uint8_t* r = entry_rec(k);
    return AG->modal == WORLD_MODAL_DIALOG && obs()[WOBS_MH_AT + WOBS_MH_A] == f->dest_n && obs()[WOBS_MH_AT + WOBS_MH_A + 1] == 128 &&
           r[0] + 256 * r[1] == ring + 1 && r[5] == (open ? 255 : 0) && mask()[WMASK_IFACE + WIF_WIN + k] == open;
}

/** Select a destination on the already open held or worn ring menu. */
static int ring_pick(uint16_t ring, int k, int x, int y) {
    if (!ring_option(ring, k, 1)) return 0;
    act[WHEAD_IFACE] = WIF_WIN + k;
    tick();
    ticks(SKILL_TELEPORT_ACTION_DELAY);
    return AG->modal == WORLD_MODAL_NONE && near_xy(x, y, 0, 1);
}

static int is_chest(uint32_t i, uint16_t def) { return (void)i, W->s->loc_def_cache_id[def] == WORLD_SLAYER_CHEST_LOC; }

static uint32_t loot_held(void) {
    uint32_t n = held(WORLD_SLAYER_CHEST_LURE.obj);
    for (int k = 0; k < WORLD_SLAYER_CHEST_PRE_ROWS_COUNT; k++) n += held(WORLD_SLAYER_CHEST_PRE_ROWS[k].obj);
    for (int k = 0; k < WORLD_SLAYER_CHEST_MAIN_COUNT; k++) n += WORLD_SLAYER_CHEST_MAIN[k].obj == WORLD_NONE16 ? 0 : held(WORLD_SLAYER_CHEST_MAIN[k].obj);
    for (int k = 0; k < WORLD_SLAYER_CHEST_FISH_COUNT; k++) n += held(WORLD_SLAYER_CHEST_FISH[k].obj);
    return n;
}

/** The nearest targetable static spawn whose def has finisher f, -1 for none. */
static uint32_t finisher_spawn(uint8_t f) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint16_t def = W->combat.npc[i].def;
        if (def == WORLD_NONE16 || WORLD_SLAYER_DEF_FINISH[def] != f || !world_npc_targetable(&W->npcs[i]) || !OSRS_NPC_DEFS[def].attack_op) continue;
        int d = cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y) + W->npcs[i].plane * 4096;
        if (d < best_d) best = i, best_d = d;
    }
    return best;
}

/** Owned slot index (npc index) of the agent's superior, WORLD_NONE32 for none. */
static uint32_t superior_out(void) {
    for (int k = 0; k < WORLD_OWNED_NPCS; k++)
        if (W->owned_by[k] == 0 && W->owned_until[k] != WORLD_NONE32) return W->s->npc_spawn_count + (uint32_t)k;
    return WORLD_NONE32;
}

/** The nearest targetable spawn that counts for the task, inside the Konar area or outside it (inside -1: either). */
static uint32_t skip[64];
static int n_skip;

static uint32_t task_spawn_in(int inside) {
    uint32_t best = WORLD_NONE32;
    int best_d = 1 << 30;
    for (uint32_t i = 0; i < W->s->npc_spawn_count; i++) {
        uint16_t def = W->combat.npc[i].def;
        if (def == WORLD_NONE16 || !OSRS_NPC_DEFS[def].attack_op || !world_npc_targetable(&W->npcs[i]) || !world_slayer_member(AG->slayer.task, def)) continue;
        if (inside >= 0 && world_slayer_in_area(W, &AG->slayer, i) != inside) continue;
        int skipped = 0;
        for (int k = 0; k < n_skip; k++) skipped |= skip[k] == i;
        if (skipped) continue;
        int d = cheb(W->npcs[i].x, W->npcs[i].y, AG->p.x, AG->p.y) + W->npcs[i].plane * 4096;
        if (d < best_d) best = i, best_d = d;
    }
    return best;
}

static uint32_t task_spawn(void) { return task_spawn_in(-1); }

static int key_seen(void) {
    for (int k = 0; k < OA->n_obj; k++)
        if (OA->obj[k].obj == WORLD_SLAYER_KEY_OBJ) return 1;
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    WenvVec v = heads_solo();
    const OsrsSkill raised[] = {OSRS_SKILL_ATTACK, OSRS_SKILL_STRENGTH, OSRS_SKILL_DEFENCE, OSRS_SKILL_HITPOINTS, OSRS_SKILL_PRAYER, OSRS_SKILL_SLAYER};
    for (int k = 0; k < 6; k++) world_skill_set_level(&AG->p, raised[k], 99);
    world_skill_set_level(&AG->p, OSRS_SKILL_CRAFTING, WORLD_SLAYER_HELM_LEVEL);
    tick();
    uint16_t scimitar = obj_named("rune_scimitar");
    CHECK(osrs_obj_inv_add(&AG->inv, scimitar, 1) && equip(scimitar), "rune scimitar wielded");
    osrs_obj_inv_clear(&AG->inv);
    AG->slayer.points = 3000;

    int nieve = master_row(85, WORLD_SLAYER_STANDARD), duradel = master_row(100, WORLD_SLAYER_STANDARD), turael = master_row(1, WORLD_SLAYER_TURAEL);
    int nieve_ok = assign_at(nieve);
    AG->slayer.task = AG->slayer.master = 0;
    int duradel_ok = assign_at(duradel);
    AG->slayer.task = AG->slayer.master = 0;
    report("Nieve, Duradel", nieve_ok && duradel_ok, "Assignment through the spawned multinpc bases: Nieve %d, Duradel %d", nieve_ok, duradel_ok);

    const uint16_t* parts = WORLD_SLAYER_HELM_PARTS;
    for (int k = 0; k < 6; k++) CHECK(osrs_obj_inv_add(&AG->inv, parts[k], 1), "held helmet part %s", osrs_obj_gameval_name(parts[k]));
    tick();
    int refused = use_on_item(parts[5], parts[0]) && AG->message == WORLD_MSG_QUEST_REQUIRED && !held(WORLD_SLAYER_HELM_OBJ);
    for (int k = 0; k < 6; k++) refused &= held(parts[k]) == 1;

    int opened = rewards_open(turael);
    uint8_t points_byte = obs()[WOBS_MH_AT + WOBS_MH_A];
    int header_ok = opened && obs()[WOBS_SELF_MODAL] == WORLD_MODAL_SLAYER * 28 && points_byte == wobs_log8(3000.0) &&
                    obs()[WOBS_MH_AT + WOBS_MH_COUNT_LO] + 256 * obs()[WOBS_MH_AT + WOBS_MH_COUNT_HI] == WORLD_SLAYER_ENTRIES;
    int helm_e = WORLD_SLAYER_UNLOCK_HELM, sup_e = WORLD_SLAYER_UNLOCK_SUPERIOR, smash_e = WORLD_SLAYER_FINISHERS[1].unlock;
    int bought = entry_click(helm_e, 0) && entry_click(sup_e, 0) && entry_click(smash_e, 0);
    uint32_t spent = WORLD_SLAYER_UNLOCKS[helm_e].cost + WORLD_SLAYER_UNLOCKS[sup_e].cost + WORLD_SLAYER_UNLOCKS[smash_e].cost;
    int owned_rec = entry_rec(helm_e)[3] == 255 && !mask()[WMASK_IFACE + WIF_WIN + helm_e % WOBS_WIN];
    report("rewards unlock", header_ok && bought && AG->slayer.points == 3000 - spent && owned_rec && world_slayer_has(&AG->slayer, (uint8_t)helm_e),
           "modal byte %u, %u entries; Malevolent masquerade %u, Bigger and Badder %u, Gargoyle Smasher %u bought: points %u, owned record %d",
           obs()[WOBS_SELF_MODAL], WORLD_SLAYER_ENTRIES, WORLD_SLAYER_UNLOCKS[helm_e].cost, WORLD_SLAYER_UNLOCKS[sup_e].cost,
           WORLD_SLAYER_UNLOCKS[smash_e].cost, AG->slayer.points, owned_rec);

    uint32_t p0 = AG->slayer.points;
    uint16_t ring = WORLD_SLAYER_ITEMS[0].obj;
    int ring_ok = entry_click(WORLD_SLAYER_E_ITEM, 0) && held(ring) == 1 && AG->slayer.points == p0 - WORLD_SLAYER_ITEMS[0].cost;
    report("item reward", ring_ok, "%s for %u points", osrs_obj_gameval_name(ring), WORLD_SLAYER_ITEMS[0].cost);
    close_modal();

    /* Finish the helmet before the last ring charge produces another enchanted gem. */
    uint32_t craft_xp = xp(OSRS_SKILL_CRAFTING);
    int made = use_on_item(parts[5], parts[0]) && held(WORLD_SLAYER_HELM_OBJ) == 1 && xp(OSRS_SKILL_CRAFTING) == craft_xp;
    for (int k = 0; k < 6; k++) made &= !held(parts[k]);
    int apart = inv_click(WORLD_SLAYER_HELM_OBJ, WORLD_SLAYER_HELM_DISASSEMBLE) && !held(WORLD_SLAYER_HELM_OBJ);
    for (int k = 0; k < 6; k++) apart &= held(parts[k]) == 1;
    report("helm assembly", refused && made && apart, "refused before the unlock %d, assembled %d, disassembled %d", refused, made, apart);
    for (int k = 0; k < 6; k++) take_all(parts[k]);

    uint16_t gem = obj_named("slayer_gem"), ring1 = obj_named("slayer_ring_1"), ring7 = obj_named("slayer_ring_7"), ring6 = obj_named("slayer_ring_6");
    int teleport = WORLD_JEWEL_FAMILIES[wso_jewel(ring)->family].op;
    int ring_check = inv_click(ring, 4) && AG->modal == WORLD_MODAL_NONE && held(ring) == 1;
    int menu = inv_click(ring, teleport);
    int tower_locked = menu && osrs_quest_status(AG->quest, OSRS_QUEST_PRIESTINPERIL) != OSRS_QUEST_DONE && ring_option(ring, RING_TOWER, 0) &&
                       held(ring) == 1 && !held(ring7);
    int to_cave = menu && ring_pick(ring, RING_CAVE, 2431, 3422) && !held(ring) && held(ring7) == 1;
    CHECK(osrs_obj_inv_add(&AG->inv, ring1, 1), "held a one-charge slayer ring");
    tick();
    int to_fremennik = !held(gem) && inv_click(ring1, teleport) && ring_pick(ring1, RING_DUNGEON, 2802, 9999) && !held(ring1) && held(gem) == 1;
    int gem_check = inv_click(gem, 2) && AG->modal == WORLD_MODAL_NONE && held(gem) == 1;
    report("slayer ring, gem", ring_check && tower_locked && to_cave && to_fremennik && gem_check,
           "ring Check %d; Teleport menu: Slayer Tower masked without Priest in Peril %d, Stronghold Slayer Cave %d, the last charge to the Fremennik "
           "Slayer Dungeon left an enchanted gem %d; gem Check %d",
           ring_check, tower_locked, to_cave, to_fremennik, gem_check);
    take_all(gem);

    int s = 0;
    while (WORLD_GEAR_WEARPOS[s] != OSRS_WEARPOS_RING) s++;
    int worn = equip(ring7), check = WACT_WORN_OP + s * WOBS_WORN_OPS, base = WMASK_EQUIP + check;
    int worn_absent = worn && !mask()[base + 2] && !mask()[base + 3] && !mask()[base + 4];
    int worn_check = worn && equip_click(check) && AG->modal == WORLD_MODAL_NONE && AG->worn.obj[OSRS_WEARPOS_RING] == ring7;
    int worn_menu = worn && equip_click(check + 1) && ring_pick(ring7, RING_CAVE, 2431, 3422) && AG->worn.obj[OSRS_WEARPOS_RING] == ring6;
    report("worn slayer ring", worn && worn_check && worn_absent && worn_menu,
           "equipped %d, Check %d; Master, Partner and Log masked %d; Teleport opened the menu and landed at the Stronghold Slayer Cave, ring (6) left worn %d",
           worn, worn_check, worn_absent, worn_menu);

    const OsrsQuestDef* priest = &OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL];
    uint32_t progress = osrs_quest_var_get(AG->quest, priest->progress);
    osrs_quest_var_set(AG->quest, priest->progress, priest->endstate);
    int removed = equip_click(WACT_SLOT + s) && held(ring6) == 1 && AG->worn.obj[OSRS_WEARPOS_RING] == OSRS_OBJ_NONE;
    uint16_t ring5 = obj_named("slayer_ring_5");
    int to_tower = removed && inv_click(ring6, teleport) && ring_pick(ring6, RING_TOWER, 3421, 3537) && !held(ring6) && held(ring5) == 1;
    report("Slayer Tower", to_tower, "removed ring (6) %d, Priest in Peril done: Tower selectable, landed with ring (5) %d", removed, to_tower);
    osrs_quest_var_set(AG->quest, priest->progress, progress);
    take_all(ring5);

    AG->quest->v[OSRS_QUEST_VARP_QP] = 50;
    int t1 = assign_at(turael);
    p0 = AG->slayer.points;
    int cancel = t1 && rewards_open(turael) && entry_click(WORLD_SLAYER_E_CANCEL, 0) && !AG->slayer.task && AG->slayer.points == p0 - WORLD_SLAYER_CANCEL_COST;
    close_modal();
    int t2 = assign_at(turael);
    uint8_t task = AG->slayer.task;
    p0 = AG->slayer.points;
    int block = t2 && rewards_open(turael) && entry_click(WORLD_SLAYER_E_BLOCK, 0) && !AG->slayer.task && AG->slayer.blocked[0] == task &&
                AG->slayer.points == p0 - WORLD_SLAYER_BLOCK_COST && entry_rec(WORLD_SLAYER_E_UNBLOCK)[3] == 255;
    int unblock = entry_click(WORLD_SLAYER_E_UNBLOCK, 0) && !AG->slayer.blocked[0];
    close_modal();
    report("cancel, block", cancel && block && unblock, "cancel %d, block (task %u into slot 0) %d, unblock %d", cancel, WORLD_SLAYER_TASKS[task].cache_id, block, unblock);

    uint16_t salt = obj_named("slayer_bag_of_salt"), hammer = obj_named("slayer_rock_hammer");
    uint32_t slug = finisher_spawn(2);
    place_by_npc(slug);
    uint32_t kills = W->tally[0].kills;
    int floor_held = 0;
    for (int t = 0; t < 200 && !floor_held; t++) {
        if (AG->ix.kind == WORLD_TARGET_NONE) act[WHEAD_PRIMARY] = npc_class(slug, OSRS_NPC_DEFS[W->combat.npc[slug].def].attack_op);
        tick();
        floor_held = world_npc_targetable(&W->npcs[slug]) && W->combat.npc[slug].hp == 1;
    }
    ticks(8);
    floor_held &= W->tally[0].kills == kills && W->combat.npc[slug].hp >= 1 && W->combat.npc[slug].hp <= WORLD_SLAYER_FINISHERS[2].threshold;
    osrs_obj_inv_add(&AG->inv, salt, 5);
    tick();
    int salted = 0;
    if (select_item(salt)) {
        act[WHEAD_PRIMARY] = npc_class(slug, 1);
        tick();
        UNTIL(W->tally[0].kills > kills, 20);
        salted = W->tally[0].kills == kills + 1 && held(salt) == 4;
    }
    report("finishing item", floor_held && salted, "rockslug held at 1..%u hitpoints by its floor %d, a bag of salt finished it %d (4 bags left: %u)",
           WORLD_SLAYER_FINISHERS[2].threshold, floor_held, salted, held(salt));
    take_all(salt);

    osrs_obj_inv_add(&AG->inv, hammer, 1);
    uint32_t garg = finisher_spawn(1);
    place_by_npc(garg);
    int smashed = kill_npc(garg, 600) && held(hammer) == 1;
    report("gargoyle smasher", smashed, "a gargoyle died to the held rock hammer on its own (Gargoyle Smasher), the hammer kept");
    take_all(hammer);

    uint32_t hand_def = WORLD_NONE32;
    for (uint32_t d = 0; d < OSRS_NPC_DEF_COUNT && hand_def == WORLD_NONE32; d++)
        if (WORLD_SLAYER_DEF_SUPERIOR[d].npc != WORLD_NONE16 && !strcmp(OSRS_NPC_DEF_NAMES[d][0], "Crawling Hand") && WORLD_SLAYER_DEF_TASK[d][0]) hand_def = d;
    AG->slayer.task = WORLD_SLAYER_DEF_TASK[hand_def][0], AG->slayer.master = (uint8_t)(turael + 1), AG->slayer.count = 2000;
    int hands = 0;
    uint32_t sup = WORLD_NONE32;
    while (sup == WORLD_NONE32 && hands < 1500) {
        uint32_t i = task_spawn();
        place_by_npc(i);
        hands += kill_npc(i, 200);
        tick();
        sup = superior_out();
    }
    int sup_ok = 0, sup_xp = 0, sup_row = 0;
    if (sup != WORLD_NONE32) {
        uint32_t def = W->combat.npc[sup].def, x0 = xp(OSRS_SKILL_SLAYER);
        uint16_t c0 = AG->slayer.count;
        for (int k = 0; k < OA->n_npc; k++)
            if (OA->npc[k].idx == sup) sup_row = obs()[WOBS_NPC_AT + k * WOBS_NPC_BYTES] + 256 * obs()[WOBS_NPC_AT + k * WOBS_NPC_BYTES + 1];
        sup_ok = W->npcs[sup].mode != WORLD_NPC_COMBAT && kill_npc(sup, 400);
        sup_xp = xp(OSRS_SKILL_SLAYER) - x0 == WORLD_SLAYER_DEF_XP[def] && AG->slayer.count == c0 - 1;
        printf("  superior %s after %d hands, %.1f xp\n", OSRS_NPC_DEF_NAMES[def][0], hands, WORLD_SLAYER_DEF_XP[def] / 10.0);
    }
    report("superior", sup_ok && sup_xp && sup_row == WORLD_ENV_NPC_ROW_OF_ID[WORLD_SLAYER_DEF_SUPERIOR[hand_def].npc],
           "after %d task kills a superior rose (passive, obs row %d), killed for its def xp and one off the count: %d %d", hands, sup_row, sup_ok, sup_xp);

    int konar = master_row(75, WORLD_SLAYER_KONAR);
    osrs_obj_inv_add(&AG->inv, WORLD_SLAYER_HELM_OBJ, 1);
    CHECK(equip(WORLD_SLAYER_HELM_OBJ), "slayer helmet worn for Konar's task gear rules");
    AG->slayer.task = AG->slayer.master = 0;
    int got = 0;
    for (int tries = 0; tries < 30 && !got; tries++) {
        AG->slayer.task = AG->slayer.master = AG->slayer.area = 0;
        got = assign_at(konar) && AG->slayer.area && task_spawn_in(1) != WORLD_NONE32 &&
              OSRS_NPC_DEFS[osrs_npc_def_index(WORLD_SLAYER_TASKS[AG->slayer.task].rep_npc)].combat_level < 100;
    }
    int area_obs = got && obs()[WOBS_SLAYER_AT + 5] == WORLD_SLAYER_AREAS[AG->slayer.area].area_id * 4;
    AG->slayer.count = 2000;
    uint32_t x0 = xp(OSRS_SKILL_SLAYER);
    int outside_ok = -1;
    for (uint32_t outside; outside_ok != 1 && n_skip < 8 && (outside = task_spawn_in(0)) != WORLD_NONE32;) {
        place_by_npc(outside);
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        if (!kill_npc(outside, 400)) {
            skip[n_skip++] = outside;
            continue;
        }
        outside_ok = AG->slayer.count == 2000 && xp(OSRS_SKILL_SLAYER) == x0;
        if (!outside_ok) break;
    }
    n_skip = 0;
    int inside_kills = 0, counted = 1, keys = 0;
    while (got && !keys && inside_kills < 600 && n_skip < 8) {
        uint32_t i = task_spawn_in(1);
        place_by_npc(i);
        uint16_t c0 = AG->slayer.count;
        AG->p.current[OSRS_SKILL_HITPOINTS] = AG->p.base[OSRS_SKILL_HITPOINTS];
        if (!kill_npc(i, 300)) {
            skip[n_skip++] = i;
            continue;
        }
        inside_kills++;
        tick();
        counted &= AG->slayer.count == c0 - 1;
        keys = key_seen();
    }
    report("konar", got && area_obs && outside_ok != 0 && counted && keys,
           "task %u bound to slayer_area %u (obs %u); a kill outside it counted nothing (%d, -1: no killable member outside); %d kills inside counted, a "
           "brimstone key after them %d",
           got ? WORLD_SLAYER_TASKS[AG->slayer.task].cache_id : 0, got ? WORLD_SLAYER_AREAS[AG->slayer.area].area_id : 0, obs()[WOBS_SLAYER_AT + 5],
           outside_ok, inside_kills, keys);

    WorldLoc chest = nearest_loc(1309, 3785, 0, is_chest);
    int key_class = obj_take_class(WORLD_SLAYER_KEY_OBJ);
    if (key_class) {
        act[WHEAD_PRIMARY] = key_class;
        tick();
        UNTIL(held(WORLD_SLAYER_KEY_OBJ), 20);
    }
    int keyed = held(WORLD_SLAYER_KEY_OBJ) == 1;
    take_all(WORLD_SLAYER_KEY_OBJ);
    int locked = place_by_loc(chest, 3) && loc_class(chest, WORLD_SLAYER_CHEST_UNLOCK);
    act[WHEAD_PRIMARY] = loc_class(chest, WORLD_SLAYER_CHEST_UNLOCK);
    tick();
    UNTIL(AG->ix.kind == WORLD_TARGET_NONE, 10);
    locked &= AG->message == WORLD_MSG_TOOL_REQUIRED && !loot_held();
    if (keyed) osrs_obj_inv_add(&AG->inv, WORLD_SLAYER_KEY_OBJ, 1);
    tick();
    int opened_chest = keyed && loc_class(chest, WORLD_SLAYER_CHEST_UNLOCK);
    act[WHEAD_PRIMARY] = loc_class(chest, WORLD_SLAYER_CHEST_UNLOCK);
    tick();
    UNTIL(!held(WORLD_SLAYER_KEY_OBJ), 10);
    opened_chest &= !held(WORLD_SLAYER_KEY_OBJ) && loot_held() > 0;
    report("brimstone chest", locked && opened_chest && loc_class(chest, WORLD_SLAYER_CHEST_CHECK) != 0,
           "Unlock without a key refused %d; the dropped key taken and spent for loot %d (held loot %u); Check allowed",
           locked, opened_chest, loot_held());

    int closed_area = 0, smoke = 0;
    for (int n = 0; n < 300; n++) {
        AG->slayer.task = AG->slayer.master = AG->slayer.area = 0;
        if (!assign_at(konar)) continue;
        closed_area += AG->slayer.area && !world_slayer_area_open(AG, AG->slayer.area);
        smoke += WORLD_SLAYER_AREAS[AG->slayer.area].area_id == 19;
    }
    report("konar areas", !closed_area && smoke, "300 assignments without quests: %d in an area the agent cannot enter, %d in the Smoke Devil Dungeon",
           closed_area, smoke);

    CHECK(!illegal, "%d head classes the mask did not allow", illegal);
    printf("\n%-18s %-5s evidence\n", "step", "works");
    for (int i = 0; i < n_rows; i++) printf("%-18s %-5s %s\n", rows[i].skill, rows[i].works ? "yes" : "NO", rows[i].note);
    wenv_free(&v);
    printf("%d/%d checks passed\n", checks - fails, checks);
    return fails != 0;
}
