/* Gates on the generated monster and drop data (ocean/osrs/world/gen): table structure and denominators, every dropped obj in the obj
 * table, wiki-cited Hill Giant and Cow values, and a report of every MONSTER_DATABASE row that disagrees with the wiki-generated def. */

#include "ocean/osrs/osrs_combat.h"
#include "ocean/osrs/osrs_monsters_generated.h"
#include "ocean/osrs/osrs_obj_table.h"
#include "ocean/osrs/tests/osrs_test_check.h"
#include "ocean/osrs/world/gen/npc_data.h"
#include "ocean/osrs/world/gen/npc_names_generated.h"
#include "ocean/osrs/world/world_drops.h"

static int def_of_page(const char* page) {
    for (int i = 0; i < OSRS_NPC_DEF_COUNT; i++)
        if (strcmp(OSRS_NPC_DEF_NAMES[i][1], page) == 0) return i;
    return -1;
}

static int obj_present(uint32_t id) {
    return id < OSRS_OBJ_COUNT && OSRS_OBJ_FORM[id] != OSRS_OBJ_FORM_ABSENT;
}

static int table_depth(uint32_t t, int depth) {
    if (depth > 8) return depth;
    const OsrsDropTable* d = &OSRS_DROP_TABLES[t];
    int deepest = depth;
    uint32_t spans[4][2] = {{d->always_first, d->always_n}, {d->preroll_first, d->preroll_n}, {d->main_first, d->main_n},
        {d->tert_first, d->tert_n}};
    for (int s = 0; s < 4; s++)
        for (uint32_t r = spans[s][0]; r < spans[s][0] + spans[s][1]; r++) {
            const OsrsDropRow* row = &OSRS_DROP_ROWS[r];
            if (row->kind == OSRS_DROP_TABLE) {
                int k = table_depth(row->ref, depth + 1);
                if (k > deepest) deepest = k;
            }
            if (row->cond != OSRS_DROP_COND_NONE && row->alt_kind == OSRS_DROP_TABLE) {
                int k = table_depth(row->alt_ref, depth + 1);
                if (k > deepest) deepest = k;
            }
        }
    return deepest;
}

static void test_tables(void) {
    int bad_sum = 0, bad_item = 0, bad_ref = 0, bad_chance = 0, bad_qty = 0, deep = 0, exceptions = 0, checked_rows = 0;
    uint32_t covered = 0;
    for (uint32_t t = 0; t < OSRS_DROP_TABLE_COUNT; t++) {
        const OsrsDropTable* d = &OSRS_DROP_TABLES[t];
        exceptions += d->gate == OSRS_DROP_GATE_EXCEPTION;
        uint64_t sum = 0;
        for (uint32_t r = d->main_first; r < d->main_first + d->main_n; r++) sum += OSRS_DROP_ROWS[r].num;
        bad_sum += sum != d->main_total;
        bad_sum += d->main_n > 0 && d->main_rolls == 0;
        uint32_t spans[4][2] = {{d->always_first, d->always_n}, {d->preroll_first, d->preroll_n}, {d->main_first, d->main_n},
            {d->tert_first, d->tert_n}};
        for (int s = 0; s < 4; s++) {
            if (spans[s][1]) {
                bad_ref += spans[s][0] != covered;
                covered = spans[s][0] + spans[s][1];
            }
            for (uint32_t r = spans[s][0]; r < spans[s][0] + spans[s][1]; r++) {
                const OsrsDropRow* row = &OSRS_DROP_ROWS[r];
                checked_rows++;
                if (row->kind == OSRS_DROP_ITEM) bad_item += !obj_present(row->ref);
                if (row->kind == OSRS_DROP_TABLE) bad_ref += row->ref >= OSRS_DROP_TABLE_COUNT;
                if (row->cond != OSRS_DROP_COND_NONE && row->alt_kind == OSRS_DROP_ITEM) bad_item += !obj_present(row->alt_ref);
                if (s == 2) bad_chance += row->num == 0 || row->den != 0;
                else bad_chance += row->den == 0 || row->num == 0 || row->num > row->den;
                bad_qty += row->kind == OSRS_DROP_ITEM && (row->qty_min == 0 || row->qty_min > row->qty_max);
            }
        }
        deep += table_depth(t, 0) > 4;
    }
    ASSERT_INT_EQ("every row belongs to exactly one table span, in order", (int)covered, OSRS_DROP_ROW_COUNT);
    ASSERT_INT_EQ("main rows sum to main_total", bad_sum, 0);
    ASSERT_INT_EQ("every dropped obj resolves in the obj table", bad_item, 0);
    ASSERT_INT_EQ("every sub-table reference is in range", bad_ref, 0);
    ASSERT_INT_EQ("independent chances in (0, 1], main weights positive", bad_chance, 0);
    ASSERT_INT_EQ("item quantities 1 <= min <= max", bad_qty, 0);
    ASSERT_INT_EQ("sub-table nesting at most 4 deep", deep, 0);
    printf("  %d tables, %d rows checked, %d listed in drops_exceptions.tsv\n", OSRS_DROP_TABLE_COUNT, checked_rows, exceptions);
}

static void test_defs(void) {
    int bad = 0, with_drops = 0;
    for (int i = 0; i < OSRS_NPC_DEF_COUNT; i++) {
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[i];
        bad += osrs_npc_def_index(d->npc_id) != (uint32_t)i;
        bad += d->drop_table != OSRS_DROP_TABLE_NONE && d->drop_table >= OSRS_DROP_TABLE_COUNT;
        bad += d->size == 0 || d->attack_speed == 0;
        with_drops += d->drop_table != OSRS_DROP_TABLE_NONE;
    }
    ASSERT_INT_EQ("defs index back to themselves, valid drop tables, size and speed set", bad, 0);
    printf("  %d defs, %d with a drop table\n", OSRS_NPC_DEF_COUNT, with_drops);
}

/* wiki Hill Giant (rev in npc_data/wiki_monster_pages.jsonl): hp 35, cb 28, str 22, strbns 16, max hit 4, speed 6, size 2, aggressive.
 * Drops: big bones always, giant key pre-roll 1/128 (2/128 in the Wilderness), main rows sum to 127. */
static void test_hill_giant(void) {
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[osrs_npc_def_index(2098)];
    const OsrsNpcCombat* c = &OSRS_NPC_COMBAT[osrs_npc_def_index(2098)];
    ASSERT_INT_EQ("hill giant hp", d->hp, 35);
    ASSERT_INT_EQ("hill giant combat", d->combat_level, 28);
    ASSERT_INT_EQ("hill giant max hit", d->max_hit, 4);
    ASSERT_INT_EQ("hill giant max hit = npc melee formula", osrs_npc_melee_max_hit(c->str_level, c->str_bonus_melee), d->max_hit);
    ASSERT_INT_EQ("hill giant speed", d->attack_speed, 6);
    ASSERT_INT_EQ("hill giant size", d->size, 2);
    CHECK("hill giant aggressive, crush", (d->flags & OSRS_NPC_AGGRESSIVE) && d->styles == OSRS_NPC_STYLE_CRUSH);
    const OsrsDropTable* t = &OSRS_DROP_TABLES[d->drop_table];
    ASSERT_INT_EQ("hill giant main table rolls over 127", (int)t->main_total, 127);
    ASSERT_INT_EQ("hill giant one always row", t->always_n, 1);
    ASSERT_INT_EQ("hill giant always row is big bones", OSRS_DROP_ROWS[t->always_first].ref, 532);
    ASSERT_INT_EQ("hill giant pre-roll rows", t->preroll_n, 2);
    const OsrsDropRow* key = &OSRS_DROP_ROWS[t->preroll_first];
    CHECK("giant key 1/128 outside, 2/128 inside the Wilderness",
        key[0].num * 128 == key[0].den && key[0].cond == OSRS_DROP_COND_NOT_WILDERNESS && key[1].num * 64 == key[1].den &&
            key[1].cond == OSRS_DROP_COND_WILDERNESS && key[0].ref == key[1].ref);
    int has_rdt = 0, has_gdt = 0;
    for (uint32_t r = t->main_first; r < t->main_first + t->main_n; r++)
        has_gdt += OSRS_DROP_ROWS[r].kind == OSRS_DROP_TABLE && OSRS_DROP_ROWS[r].ref == OSRS_DROP_TABLE_GEM_DROP_TABLE &&
            OSRS_DROP_ROWS[r].num == 3;
    for (uint32_t r = t->main_first; r < t->main_first + t->main_n; r++)
        has_rdt += OSRS_DROP_ROWS[r].kind == OSRS_DROP_TABLE && OSRS_DROP_ROWS[r].ref == OSRS_DROP_TABLE_RARE_DROP_TABLE;
    CHECK("hill giant gem drop table 3/128, no rare drop table", has_gdt == 1 && has_rdt == 0);
}

/* wiki Cow: cowhide, raw beef and bones always, not aggressive. */
static void test_cow(void) {
    int i = def_of_page("Cow");
    CHECK("cow has a def", i >= 0);
    if (i < 0) return;
    const OsrsNpcDef* d = &OSRS_NPC_DEFS[i];
    CHECK("cow passive", !(d->flags & OSRS_NPC_AGGRESSIVE) && d->hunt_mode == OSRS_NPC_HUNT_NONE);
    const OsrsDropTable* t = &OSRS_DROP_TABLES[d->drop_table];
    ASSERT_INT_EQ("cow three always rows", t->always_n, 3);
    ASSERT_INT_EQ("cow no main table", t->main_n, 0);
}

/* Monkey (monster), rev 15360419: starting Tai Bwo Wannai Trio swaps bones for a corpse. */
static void test_monkey_drops(void) {
    uint16_t table = OSRS_NPC_DEFS[osrs_npc_def_index(2848)].drop_table;
    CHECK("monkey has a drop table", table < OSRS_DROP_TABLE_COUNT);
    if (table >= OSRS_DROP_TABLE_COUNT) return;
    for (int started = 0; started <= 1; started++) {
        WorldDropRng rng = {0};
        WorldDrop drops[3];
        int n = world_drop_table(table, (WorldDropWhere){.tbwt = started}, &rng, drops, 0, 3, 0);
        int bones = 0, corpses = 0;
        for (int i = 0; i < n; i++) {
            if (drops[i].obj == 3183) bones += drops[i].count;
            if (drops[i].obj == 3166) corpses += drops[i].count;
        }
        ASSERT_INT_EQ("monkey bones only before Tai Bwo Wannai Trio", bones, !started);
        ASSERT_INT_EQ("monkey corpse only during and after Tai Bwo Wannai Trio", corpses, started);
    }
}

static int span_has(uint32_t first, uint32_t n, uint32_t obj, uint64_t num, uint64_t den) {
    int hits = 0;
    for (uint32_t r = first; r < first + n; r++)
        hits += OSRS_DROP_ROWS[r].kind == OSRS_DROP_ITEM && OSRS_DROP_ROWS[r].ref == obj && OSRS_DROP_ROWS[r].num * den == num * OSRS_DROP_ROWS[r].den;
    return hits;
}

/* wiki Abyssal demon (Standard), level-4 headings under level-3 version headings: the /128 rows sum to 128 and abyssal whip (4151) 1/512 and
 * abyssal dagger 1/32000 sit on top, so the main table rolls over 64127 of 64000 with the whip at weight 125. Ensouled abyssal head (13507)
 * 1/25 and abyssal head (7979) 1/6000 are tertiary, neither in the main table. */
static void test_abyssal_demon(void) {
    int i = def_of_page("Abyssal demon");
    CHECK("abyssal demon has a def", i >= 0);
    if (i < 0) return;
    const OsrsDropTable* t = &OSRS_DROP_TABLES[OSRS_NPC_DEFS[i].drop_table];
    int whip = 0, heads_in_main = 0;
    for (uint32_t r = t->main_first; r < t->main_first + t->main_n; r++) {
        const OsrsDropRow* row = &OSRS_DROP_ROWS[r];
        whip += row->kind == OSRS_DROP_ITEM && row->ref == 4151 && row->num == 125;
        heads_in_main += row->kind == OSRS_DROP_ITEM && (row->ref == 13507 || row->ref == 7979);
    }
    ASSERT_INT_EQ("abyssal demon main table rolls over 64127", (int)t->main_total, 64127);
    CHECK("abyssal whip weight 125 (1/512 of 64000)", whip == 1);
    ASSERT_INT_EQ("no head row in the abyssal demon main table", heads_in_main, 0);
    CHECK("ensouled abyssal head 1/25 tertiary", span_has(t->tert_first, t->tert_n, 13507, 1, 25) == 1);
    CHECK("abyssal head 1/6000 tertiary", span_has(t->tert_first, t->tert_n, 7979, 1, 6000) >= 1);
}

/* wiki Black dragon: the Dragon token (7478) pre-roll only drops during Recipe for Disaster, so no black dragon table carries it. */
static void test_black_dragon(void) {
    int i = def_of_page("Black dragon");
    CHECK("black dragon has a def", i >= 0);
    if (i < 0) return;
    const OsrsDropTable* t = &OSRS_DROP_TABLES[OSRS_NPC_DEFS[i].drop_table];
    uint32_t spans[4][2] = {{t->always_first, t->always_n}, {t->preroll_first, t->preroll_n}, {t->main_first, t->main_n},
        {t->tert_first, t->tert_n}};
    int tokens = 0;
    for (int s = 0; s < 4; s++)
        for (uint32_t r = spans[s][0]; r < spans[s][0] + spans[s][1]; r++)
            tokens += OSRS_DROP_ROWS[r].kind == OSRS_DROP_ITEM && OSRS_DROP_ROWS[r].ref == 7478;
    ASSERT_INT_EQ("no dragon token row", tokens, 0);
}

/* Shared tables: rare drop table and gem drop table rows sum to 128 (wiki Rare drop table, Gem drop table). */
static void test_shared(void) {
    ASSERT_INT_EQ("rare drop table /128", (int)OSRS_DROP_TABLES[OSRS_DROP_TABLE_RARE_DROP_TABLE].main_total, 128);
    ASSERT_INT_EQ("gem drop table /128", (int)OSRS_DROP_TABLES[OSRS_DROP_TABLE_GEM_DROP_TABLE].main_total, 128);
    ASSERT_INT_EQ("mega-rare drop table /128", (int)OSRS_DROP_TABLES[OSRS_DROP_TABLE_MEGA_RARE_DROP_TABLE].main_total, 128);
}

static void report_monster_database(void) {
    int rows = 0, absent = 0, disagree = 0;
    for (int m = 0; m < NUM_MONSTERS; m++) {
        const MonsterStats* s = &MONSTER_DATABASE[m];
        rows++;
        if (!osrs_npc_has_def(s->npc_id)) {
            absent++;
            printf("  MONSTER_DATABASE %s (npc %u): no generated def\n", s->name, s->npc_id);
            continue;
        }
        uint32_t i = osrs_npc_def_index(s->npc_id);
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[i];
        const OsrsNpcCombat* c = &OSRS_NPC_COMBAT[i];
        struct { const char* field; int db, gen; } f[] = {
            {"hp", s->hp, d->hp}, {"att", s->att_level, c->att_level}, {"str", s->str_level, c->str_level},
            {"def", s->def_level, c->def_level}, {"magic", s->magic_level, c->magic_level}, {"ranged", s->range_level, c->ranged_level},
            {"speed", s->attack_speed, d->attack_speed}, {"size", s->size, d->size}, {"max_hit", s->max_hit, d->max_hit},
            {"attbns", s->melee_att_bonus, c->att_bonus_melee}, {"strbns", s->melee_str_bonus, c->str_bonus_melee},
            {"amagic", s->magic_att_bonus, c->att_bonus_magic}, {"mbns", s->magic_str_bonus, c->magic_damage_pct},
            {"arange", s->range_att_bonus, c->att_bonus_ranged}, {"rngbns", s->ranged_str_bonus, c->str_bonus_ranged},
            {"dstab", s->stab_def, c->def_stab}, {"dslash", s->slash_def, c->def_slash}, {"dcrush", s->crush_def, c->def_crush},
            {"dmagic", s->magic_def, c->def_magic}, {"dstandard", s->ranged_def, c->def_standard},
        };
        for (size_t k = 0; k < sizeof(f) / sizeof(f[0]); k++)
            if (f[k].db != f[k].gen) {
                disagree++;
                printf("  MONSTER_DATABASE %s (npc %u, wiki %s) %s: database %d, wiki %d\n", s->name, s->npc_id, OSRS_NPC_DEF_NAMES[i][1],
                    f[k].field, f[k].db, f[k].gen);
            }
    }
    printf("  MONSTER_DATABASE: %d rows, %d without a generated def, %d field disagreements (report only, encounters unchanged)\n", rows, absent,
        disagree);
}

static void report_melee_formula(void) {
    int melee = 0, agree = 0;
    for (int i = 0; i < OSRS_NPC_DEF_COUNT; i++) {
        const OsrsNpcDef* d = &OSRS_NPC_DEFS[i];
        if (d->flags & OSRS_NPC_CACHE_ONLY || !d->styles || d->styles & ~(OSRS_NPC_STYLE_STAB | OSRS_NPC_STYLE_SLASH | OSRS_NPC_STYLE_CRUSH |
                                                                         OSRS_NPC_STYLE_MELEE))
            continue;
        const OsrsNpcCombat* c = &OSRS_NPC_COMBAT[i];
        melee++;
        agree += osrs_npc_melee_max_hit(c->str_level, c->str_bonus_melee) == d->max_hit;
    }
    printf("  melee-only defs whose wiki max hit equals osrs_npc_melee_max_hit: %d of %d\n", agree, melee);
}

int main(void) {
    printf("test_world_npc_data\n");
    test_tables();
    test_defs();
    test_hill_giant();
    test_cow();
    test_monkey_drops();
    test_abyssal_demon();
    test_black_dragon();
    test_shared();
    report_monster_database();
    report_melee_formula();
    printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_failed ? 1 : 0;
}
