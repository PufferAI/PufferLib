/* Earn Gertrude's Cat, supply Icthlarin's Little Helper and its reward, then play A Tail of Two Cats through action heads. */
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

    int ok = q_gertrudes_cat();
    if (!ok) {
        fprintf(stderr, "FAIL Gertrude's Cat: %s\n", dv_why);
        return 1;
    }
    osrs_quest_var_set(AG->quest, OSRS_QUEST_DEFS[OSRS_QUEST_ICTHLARINSLITTLEHELPER].progress,
                       OSRS_QUEST_DEFS[OSRS_QUEST_ICTHLARINSLITTLEHELPER].endstate);
    if (!w_inv_add(W, (uint32_t)AI, O("ics_little_amulet_of_catspeak"), 1)) world_abort("A Tail of Two Cats: Catspeak amulet does not fit");
    tick();

    ok = q_tail_of_two_cats_body();
    if (!ok) {
        fprintf(stderr, "FAIL A Tail of Two Cats: %s\n", dv_why);
        return 1;
    }
    ok = train(OSRS_SKILL_ATTACK, 30);
    if (!ok) {
        fprintf(stderr, "FAIL Attack 30 for lamp: %s\n", dv_why);
        return 1;
    }
    uint32_t att_before = AG->p.xp_tenths[OSRS_SKILL_ATTACK];
    ok = inv_op(O("twocats_rewardlamp"), 1) && qafter(QSEQ("Combat", "Attack"));
    if (!ok || AG->p.xp_tenths[OSRS_SKILL_ATTACK] < att_before + 25000u) {
        fprintf(stderr, "FAIL Antique lamp rub: %s\n", dv_why);
        return 1;
    }
    if (illegal || fails) return 1;
    printf("PASS: A Tail of Two Cats E2E (ILH supplied, ticks=%u, qp=%u, lamps_left=%u)\n", W->tick, osrs_quest_points(AG->quest),
           held(O("twocats_rewardlamp")));
    wenv_free(&v);
    return 0;
}
