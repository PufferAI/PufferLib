/* Achievability goals: walking, doors, stairs, members gates and the transports out of the F2P mainland, teleports. */

static int goal_castle_bank(void) { return go(3208, 3220, 2, 2); }
static int goal_varrock(void) { return go(3212, 3428, 0, 3); }
static int goal_falador(void) { return go(2965, 3380, 0, 3); }
static int goal_taverley(void) { return go(2895, 3445, 0, 3); }
static int goal_catherby(void) { return go(2809, 3436, 0, 4); }
static int goal_ardougne(void) { return go(2662, 3305, 0, 4); }
static int goal_draynor_manor(void) { return go(3109, 3358, 0, 2); }
static int goal_wizards_tower(void) { return go(3109, 3162, 0, 3); }
static int goal_edgeville_dungeon(void) { return go(3097, 9867, 0, 3); }
static int goal_al_kharid(void) { return go(3293, 3180, 0, 3); }
static int goal_camelot(void) { return go_npc(spawn_near(3531, 2763, 3513, 0)) && (npc_class(spawn_near(3531, 2763, 3513, 0), 1) || dv_fail("King Arthur's Talk-to not legal")); }

/** Shantay Pass (Buy-pass, the gate) and the Shantay rug to Pollnivneach, coins earned in Lumbridge. */
static int goal_carpet(void) {
    DV_TRY(earn(210));
    uint16_t pass = obj_named("shantay_pass");
    DV_TRY(NPC_OP(spawn_near(4642, 3304, 3124, 0), trigger_op(OSRS_QT_OPNPC, 4642, 1)));
    UNTIL(held(pass), 20);
    if (!held(pass)) return dv_fail("Buy-pass gave no pass (coins %u)", coins());
    DV_TRY(LOC_OP(loc_near(4031, 3304, 3116, 0), trigger_op(OSRS_QT_OPLOC, 4031, 0), "Yeah, that poster doesn't scare me!"));
    UNTIL(AG->p.y <= 3115, 10);
    if (AG->p.y > 3115) return dv_fail("Shantay gate did not let the agent through");
    DV_TRY(NPC_OP(spawn_near(17, 3311, 3109, 0), trigger_op(OSRS_QT_OPNPC, 17, 1), "I want to travel to Pollnivneach."));
    UNTIL(AG->p.y < 3020, 120);
    return AG->p.y < 3020 ? 1 : dv_fail("carpet did not fly");
}

static int goal_stronghold(void) { return go(1897, 5242, 0, 3); }
static int goal_karamja_planned(void) { return earn(60) && go(2915, 3160, 0, 4); }

/** Seaman Lorris's Travel to Musa Point, a walk into Karamja, the customs officer's Travel back to Port Sarim (30 coins each way). */
static int goal_karamja(void) {
    DV_TRY(earn(60));
    DV_TRY(npc_op(spawn_near(14980, 3028, 3218, 0), trigger_op(OSRS_QT_OPNPC, 14980, 1), NULL, 0));
    UNTIL(AG->p.x < 3000, 20);
    if (AG->p.x >= 3000) return dv_fail("the Musa Point ship did not sail (coins %u)", coins());
    DV_TRY(go(2924, 3155, 0, 6));
    DV_TRY(npc_op(spawn_near(14984, 2950, 3151, 0), trigger_op(OSRS_QT_OPNPC, 14984, 1), NULL, 0));
    UNTIL(AG->p.x > 3000, 20);
    return AG->p.x > 3000 ? 1 : dv_fail("the customs officer's ship did not sail");
}

static int goal_entrana(void) {
    uint32_t monk = spawn_near(1165, 3047, 3235, 0);
    DV_TRY(go_npc(monk));
    DV_TRY(disarm());
    DV_TRY(NPC_OP(monk, trigger_op(OSRS_QT_OPNPC, 1165, 1)));
    UNTIL(AG->p.x < 2900, 20);
    return AG->p.x < 2900 ? 1 : dv_fail("ferry did not sail");
}

static int spell_class(int type) {
    for (int b = 0; b < WOBS_SPELLS; b++)
        if (SKILL_BOOKS[SKILL_BOOK_STANDARD][b] != SKILL_NONE16 && SKILL_SPELL[SKILL_ROWS[SKILL_BOOKS[SKILL_BOOK_STANDARD][b]].aux].type == type) return b + 1;
    return 0;
}

static int goal_home_teleport(void) {
    DV_TRY(go(3164, 3487, 0, 3));
    wait_idle(30);
    int k = spell_class(SKILL_SPELL_HOME);
    if (!k || !mask()[WMASK_SPELL + k]) return dv_fail("Home Teleport class masked");
    act[WHEAD_SPELL] = k;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, 3221, 3218) <= 8, 40);
    return cheb(AG->p.x, AG->p.y, 3221, 3218) <= 8 ? 1 : dv_fail("Home Teleport did not land");
}

/** Worn op k + 1 of the obj worn at wearpos through the EQUIP head (the equipment tab), a Wilderness warning answered Yes, landing
    within r of (x, y). */
static int worn_teleport(int wearpos, int k, int x, int y, int r) {
    int s = 0;
    while (WORLD_GEAR_WEARPOS[s] != wearpos) s++;
    int c = WACT_WORN_OP + s * WOBS_WORN_OPS + k;
    wait_idle(20);
    UNTIL(mask()[WMASK_EQUIP + c], 10);
    if (!mask()[WMASK_EQUIP + c]) return dv_fail("worn op %d of %s masked", k + 1, osrs_obj_gameval_name(AG->worn.obj[wearpos]));
    act[WHEAD_EQUIP] = c;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, x, y) <= r || AG->modal == WORLD_MODAL_DIALOG, 20);
    if (AG->modal == WORLD_MODAL_DIALOG && mask()[WMASK_IFACE + WIF_WIN]) act[WHEAD_IFACE] = WIF_WIN, tick();
    UNTIL(cheb(AG->p.x, AG->p.y, x, y) <= r, 20);
    return cheb(AG->p.x, AG->p.y, x, y) <= r ? 1 : dv_fail("the worn op left the agent at %d,%d", AG->p.x, AG->p.y);
}

/** An amulet of glory(4) bought on the GE, worn, operated from the equipment tab to Edgeville: glory(3) left worn (wiki Amulet of glory). */
static int goal_glory_worn(void) {
    uint16_t glory = obj_named("amulet_of_glory_4");
    DV_TRY(get(glory, 1) && wear(glory));
    DV_TRY(worn_teleport(OSRS_WEARPOS_FRONT, 0, 3087, 3496, 0));
    return AG->worn.obj[OSRS_WEARPOS_FRONT] == obj_named("amulet_of_glory_3") ? 1 : dv_fail("%s worn", osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_FRONT]));
}

/** A ring of dueling(8) bought on the GE, worn, operated to Castle Wars: ring of dueling(7) left worn (wiki Ring of dueling). */
static int goal_dueling_worn(void) {
    uint16_t ring = obj_named("ring_of_dueling_8");
    DV_TRY(get(ring, 1) && wear(ring));
    DV_TRY(worn_teleport(OSRS_WEARPOS_RING, 1, 2440, 3090, 0));
    return AG->worn.obj[OSRS_WEARPOS_RING] == obj_named("ring_of_dueling_7") ? 1 : dv_fail("%s worn", osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_RING]));
}

/** A burning amulet(5) bought on the GE, worn, operated to the Chaos Temple through its Wilderness warning: burning amulet(4) left worn
    (wiki Burning amulet). */
static int goal_burning_worn(void) {
    uint16_t amulet = obj_named("burning_amulet_5");
    DV_TRY(get(amulet, 1) && wear(amulet));
    DV_TRY(worn_teleport(OSRS_WEARPOS_FRONT, 0, 3234, 3634, 0));
    return AG->worn.obj[OSRS_WEARPOS_FRONT] == obj_named("burning_amulet_4") ? 1 : dv_fail("%s worn", osrs_obj_gameval_name(AG->worn.obj[OSRS_WEARPOS_FRONT]));
}

/** The level 13 Wilderness obelisk south-east of the Ferox Enclave activated and its pad stood on until it goes: the agent on an obelisk
    pad (wiki Wilderness Obelisk; the destination may be the same pad). */
static int goal_obelisk(void) {
    int k = 14829 - WSO_OBELISK_LOC;
    uint32_t c = W->skill->other->ix->obelisk[k];
    int cx = tx(c), cy = ty(c);
    nv_wilderness = 1;
    DV_TRY(LOC_OP(loc_near(14829, cx + 2, cy + 2, 0), 1));
    if (!W->skill->other->obelisk_due[k]) return dv_fail("Activate started no pad");
    DV_TRY(go(cx, cy, 0, 1));
    UNTIL(!W->skill->other->obelisk_due[k], 12);
    for (int j = 0; j < WSO_OBELISKS; j++)
        if (cheb(AG->p.x, AG->p.y, tx(W->skill->other->ix->obelisk[j]), ty(W->skill->other->ix->obelisk[j])) <= 1 && !AG->plane) return 1;
    return dv_fail("the pad went, the agent at %d,%d", AG->p.x, AG->p.y);
}

/** Captain Barnaby's ship from the Ardougne docks to Brimhaven for 30 coins (wiki Captain Barnaby): his Brimhaven op (op 3), the fare
    paid. The coins are earned at the docks (a route there can spend its own fares). */
static int goal_barnaby(void) {
    DV_TRY(go(2683, 3271, 0, 3) && earn(60) && go(2683, 3271, 0, 3));
    uint32_t barnaby = spawn_near(3650, 2679, 3275, 0), c = coins();
    DV_TRY(go_npc(barnaby) && click(npc_class(barnaby, 3)));
    UNTIL(cheb(AG->p.x, AG->p.y, 2772, 3234) <= 1, 20);
    return cheb(AG->p.x, AG->p.y, 2772, 3234) <= 1 && coins() + 30 == c ? 1 : dv_fail("Barnaby left the agent at %d,%d,%d with %u of %u coins", AG->p.x, AG->p.y, AG->plane, coins(), c);
}

/** A charter ship from Port Sarim to Port Khazard for 1280 coins (shortest-path charter_ships.tsv): the crew's Charter op (op 4) opens its
    destination menu and the Port Khazard row sails; the coins are earned until the pier is reached holding the fare. */
static int goal_charter(void) {
    DV_TRY(go(3038, 3192, 0, 3));
    for (int tries = 0; tries < 4 && coins() < 1280; tries++) DV_TRY(earn(1400) && go(3038, 3192, 0, 3));
    uint32_t crew = spawn_near(1334, 3039, 3193, 0), c = coins();
    const WorldEnvNpcTravel* r = world_npc_travel(crew, 4);
    int k = 0;
    while (k < r->n && W->s->edges[WORLD_ENV_NPC_TRAVEL_OPT[r->first + k].edge].dest != tile_of(2674, 3144, 0)) k++;
    DV_TRY(go_npc(crew) && click(npc_class(crew, 4)));
    UNTIL(AG->modal == WORLD_MODAL_DIALOG, 20);
    if (!mask()[WMASK_IFACE + WIF_WIN + k]) return dv_fail("the Charter menu has no row %d (modal %u)", k, AG->modal);
    act[WHEAD_IFACE] = WIF_WIN + k;
    tick();
    UNTIL(cheb(AG->p.x, AG->p.y, 2674, 3144) <= 1, 20);
    return cheb(AG->p.x, AG->p.y, 2674, 3144) <= 1 && coins() + 1280 == c ? 1 : dv_fail("the charter left the agent at %d,%d,%d with %u of %u coins", AG->p.x, AG->p.y, AG->plane, coins(), c);
}

/** The Brimhaven Dungeon (wiki Dungeon entrance (Brimhaven Dungeon)): 875 coins held at the entrance, its Pay, then Enter. */
static int goal_brimhaven_dungeon(void) {
    DV_TRY(earn(1000) && go(2745, 3152, 0, 3));
    for (int tries = 0; tries < 4 && coins() < 875; tries++) DV_TRY(earn(1000) && go(2745, 3152, 0, 3));
    WorldLoc door = loc_near(20877, 2743, 3153, 0);
    uint32_t c = coins();
    DV_TRY(LOC_OP(door, 1) && coins() + 875 == c);
    DV_TRY(LOC_OP(door, 1));
    UNTIL(AG->p.y > 9000, 10);
    return cheb(AG->p.x, AG->p.y, 2713, 9564) <= 1 ? 1 : dv_fail("Enter left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

/** The H.A.M. Hideout (wiki Trapdoor (H.A.M. Hideout)): the trapdoor picked open, then Climb-down. */
static int goal_ham_hideout(void) {
    WorldLoc trapdoor = loc_near(5492, 3166, 3252, 0);
    for (int tries = 0; tries < 60 && world_quest_view(AG, OSRS_QUEST_MULTI_LOC, 5492) != 5491; tries++) DV_TRY(LOC_OP(trapdoor, 5));
    DV_TRY(LOC_OP(trapdoor, 1));
    UNTIL(AG->p.y > 9000, 10);
    return cheb(AG->p.x, AG->p.y, 3149, 9652) <= 1 ? 1 : dv_fail("Climb-down left the agent at %d,%d,%d", AG->p.x, AG->p.y, AG->plane);
}

static int q_x_marks_the_spot(void);
/** Konar on Mount Karuulm: Great Kourend opens with X Marks the Spot (Veos's voyages), then the travel graph. */
static int goal_konar(void) { return q_x_marks_the_spot() && go(1308, 3784, 0, 3); }

static const Goal ACHIEVE_TRAVEL[] = {
    {"travel: castle stairs to the bank", goal_castle_bank, 600, 1, NULL},
    {"travel: Varrock", goal_varrock, 1500, 1, NULL},
    {"travel: Falador", goal_falador, 1500, 1, NULL},
    {"travel: Taverley (members gate)", goal_taverley, 2500, 1, NULL},
    {"travel: Catherby", goal_catherby, 3000, 1, NULL},
    {"travel: Ardougne", goal_ardougne, 4000, 1, NULL},
    {"travel: Draynor Manor", goal_draynor_manor, 1500, 1, NULL},
    {"travel: Wizards' Tower", goal_wizards_tower, 1500, 1, NULL},
    {"travel: Edgeville Dungeon", goal_edgeville_dungeon, 2500, 1, NULL},
    {"transport: Karamja ship both ways", goal_karamja, 8000, 1, NULL},
    {"travel: Karamja banana plantation (planned)", goal_karamja_planned, 8000, 1, NULL},
    {"travel: Stronghold of Security (minotaurs)", goal_stronghold, 8000, 1, NULL},
    {"travel: Al Kharid", goal_al_kharid, 1500, 1, NULL},
    {"travel: Camelot hall (King Arthur)", goal_camelot, 3000, 1, NULL},
    {"transport: Shantay Pass and carpet", goal_carpet, 25000, 1, NULL},
    {"transport: Entrana ferry", goal_entrana, 2500, 1, NULL},
    {"teleport: Lumbridge Home Teleport", goal_home_teleport, 2000, 1, NULL},
    {"teleport: amulet of glory to Edgeville from the equipment tab", goal_glory_worn, 150000, 1, NULL},
    {"teleport: worn ring of dueling to Castle Wars", goal_dueling_worn, 40000, 1, NULL},
    {"travel: Konar on Mount Karuulm (after X Marks the Spot)", goal_konar, 150000, 1, NULL},
    {"teleport: worn burning amulet to the Chaos Temple (Wilderness warning)", goal_burning_worn, 40000, 1, NULL},
    {"teleport: the level 13 Wilderness obelisk", goal_obelisk, 20000, 1, NULL},
    {"travel: Captain Barnaby to Brimhaven", goal_barnaby, 60000, 1, NULL},
    {"travel: charter ship to Port Khazard", goal_charter, 400000, 1, NULL},
    {"travel: Brimhaven Dungeon (875 coins)", goal_brimhaven_dungeon, 400000, 1, NULL},
    {"travel: H.A.M. Hideout (trapdoor picked)", goal_ham_hideout, 20000, 1, NULL},
};
