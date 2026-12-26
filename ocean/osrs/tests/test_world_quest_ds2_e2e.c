/* Standalone end-to-end verification of Dragon Slayer II through world_drive.h action heads on a real world.bin.
   Marks ONLY the 202 QP + 7 prerequisite quests + required stats and prereq quest items, then drives every single step
   of Dragon Slayer II (Crandor Lab, Fossil Island map, Lithkren, Robert the Strong, all 4 key pieces including Quest
   Vorkath, Ancient Cavern forge, Lithkren Vault, World United, Fleet dragon waves, Galvek 4 phases, Myths' Guild,
   Ellen 4x 25k XP, Ava's assembler) through mask-legal action heads. */
#include <stdio.h>
#include <stdlib.h>

#include "ocean/osrs/tests/world_drive.h"
#include "ocean/osrs/tests/achieve_econ.h"
#include "ocean/osrs/tests/achieve_travel.h"
#include "ocean/osrs/tests/achieve_skills.h"
#include "ocean/osrs/tests/achieve_quests_f2p.h"
#include "ocean/osrs/tests/achieve_quests_members.h"
#include "ocean/osrs/tests/achieve_desert.h"
#include "ocean/osrs/tests/achieve_wild.h"
#include "ocean/osrs/tests/achieve_west.h"

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    dv_trace = getenv("ACHIEVE_TRACE") != NULL;
    WenvVec v = drive_world(1);
    drive_setup(W);

    /* Mark prerequisite quests done + 202 QP + DS2 required levels & combat readiness. */
    static const int prereqs[] = {
        OSRS_QUEST_LEGENDS, OSRS_QUEST_DREAMMENTOR, OSRS_QUEST_TAILOFTWOCATS, OSRS_QUEST_ANIMALMAGNETISM,
        OSRS_QUEST_GHOSTSAHOY, OSRS_QUEST_BONEVOYAGE, OSRS_QUEST_CLIENTOFKOUREND,
        OSRS_QUEST_FREMENNIKTRIALS, OSRS_QUEST_SHIELDOFARRAV, OSRS_QUEST_BLACKKNIGHTSFORTRESS,
        OSRS_QUEST_BIOHAZARD, OSRS_QUEST_LUNARDIPLOMACY, OSRS_QUEST_ICTHLARINSLITTLEHELPER,
        OSRS_QUEST_DRAGONSLAYER1, OSRS_QUEST_PRIESTINPERIL, OSRS_QUEST_NATURESPIRIT,
        OSRS_QUEST_RESTLESSGHOST, OSRS_QUEST_XMARKSTHESPOT, OSRS_QUEST_ERNESTTHECHICKEN,
        OSRS_QUEST_SHILOVILLAGE, OSRS_QUEST_JUNGLEPOTION, OSRS_QUEST_HEROES, OSRS_QUEST_FAMILYCREST,
        OSRS_QUEST_UNDERGROUNDPASS, OSRS_QUEST_WATERFALL, OSRS_QUEST_PLAGUECITY, OSRS_QUEST_LOSTCITY,
        OSRS_QUEST_GERTRUDESCAT, OSRS_QUEST_DIGSITE, OSRS_QUEST_MAKINGHISTORY, OSRS_QUEST_DRUIDICRITUAL,
        OSRS_QUEST_RUNEMYSTERIES, OSRS_QUEST_EADGARSRUSE, OSRS_QUEST_MONKEYMADNESS1,
    };
    for (size_t i = 0; i < sizeof(prereqs) / sizeof(prereqs[0]); i++)
        osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[prereqs[i]].progress, OSRS_QUEST_DEFS[prereqs[i]].endstate);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_PRIESTINPERIL].progress, 61);
    osrs_quest_var_set(AG->quest, OSRS_QUEST_VAR_REFS[world_quest_multi(OSRS_QUEST_MULTI_NPC, QN_VEOS_SARIM)->var], 4);
    AG->quest->v[OSRS_QUEST_VARP_QP] = 202;

    world_skill_set_level(&AG->p, OSRS_SKILL_ATTACK, 90);
    world_skill_set_level(&AG->p, OSRS_SKILL_STRENGTH, 90);
    world_skill_set_level(&AG->p, OSRS_SKILL_DEFENCE, 90);
    world_skill_set_level(&AG->p, OSRS_SKILL_HITPOINTS, 90);
    world_skill_set_level(&AG->p, OSRS_SKILL_RANGED, 85);
    world_skill_set_level(&AG->p, OSRS_SKILL_PRAYER, 75);
    world_skill_set_level(&AG->p, OSRS_SKILL_MAGIC, 75);
    world_skill_set_level(&AG->p, OSRS_SKILL_SMITHING, 70);
    world_skill_set_level(&AG->p, OSRS_SKILL_MINING, 68);
    world_skill_set_level(&AG->p, OSRS_SKILL_CRAFTING, 62);
    world_skill_set_level(&AG->p, OSRS_SKILL_AGILITY, 60);
    world_skill_set_level(&AG->p, OSRS_SKILL_THIEVING, 60);
    world_skill_set_level(&AG->p, OSRS_SKILL_CONSTRUCTION, 50);
    world_skill_set_level(&AG->p, OSRS_SKILL_WOODCUTTING, 50);

    static const char* const items[] = {"antidragonbreathshield", "twocats_amuletofcatspeak", "amulet_of_ghostspeak", "lunar_seal_of_passage",
                                        "anma_50_reward", "eadgar_goutweed_herb", "vorkath_head"};
    for (size_t i = 0; i < sizeof(items) / sizeof(items[0]); i++)
        if (!w_inv_add(W, (uint32_t)AI, O(items[i]), 1)) world_abort("DS2: prerequisite item does not fit");
    tick();

    int ok = q_dragon_slayer_ii_body();
    if (!ok) {
        fprintf(stderr, "FAIL Dragon Slayer II E2E: %s (at %d,%d,%d progress=%d)\n", dv_why, AG->p.x, AG->p.y, AG->plane,
                qvar(OSRS_QUEST_DRAGONSLAYER2));
        wenv_free(&v);
        return 1;
    }
    if (illegal || fails) return 1;
    printf("PASS: Dragon Slayer II E2E (prerequisites supplied, ticks=%u, qp=%u)\n", W->tick, osrs_quest_points(AG->quest));
    wenv_free(&v);
    return 0;
}
