#include <string.h>

#include "../osrs_obj_table.h"
#include "../osrs_obj_names_generated.h"
#include "osrs_test_check.h"

static uint16_t obj_named(const char* name) {
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++)
        if (strcmp(osrs_obj_gameval_name((uint16_t)id), name) == 0) return (uint16_t)id;
    fprintf(stderr, "no obj named %s\n", name);
    abort();
}

static void test_pairs_and_derived_columns(void) {
    printf("test_pairs_and_derived_columns\n");
    int bad_cert = 0, bad_placeholder = 0, bad_alch = 0, bad_weight = 0;
    for (uint32_t id = 0; id < OSRS_OBJ_COUNT; id++) {
        if (OSRS_OBJ_FORM[id] == OSRS_OBJ_FORM_ABSENT) continue;
        uint16_t cert = osrs_obj_cert_link(id);
        if (cert != OSRS_OBJ_NONE)
            bad_cert += osrs_obj_cert_link(cert) != id ||
                (osrs_obj_form(id) == OSRS_OBJ_FORM_CERT) == (osrs_obj_form(cert) == OSRS_OBJ_FORM_CERT);
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_CERT)
            bad_cert += !osrs_obj_has(id, OSRS_OBJ_STACKABLE) || osrs_obj_uncert(id) != cert;
        uint16_t placeholder = osrs_obj_placeholder_link(id);
        if (placeholder != OSRS_OBJ_NONE) bad_placeholder += osrs_obj_placeholder_link(placeholder) != id;
        if (osrs_obj_form(id) == OSRS_OBJ_FORM_PLACEHOLDER)
            bad_placeholder += osrs_obj_value(id) != 0 || osrs_obj_has(id, OSRS_OBJ_TRADEABLE) || osrs_obj_equip(id) != NULL;
        int64_t v = osrs_obj_value(id);
        bad_alch += osrs_obj_high_alch(id) != v * 6 / 10 || osrs_obj_low_alch(id) != v * 4 / 10;
        bad_weight += osrs_obj_has(id, OSRS_OBJ_STACKABLE) && osrs_obj_held_weight_g(id) != 0;
    }
    ASSERT_INT_EQ("cert links pair an item with its note", bad_cert, 0);
    ASSERT_INT_EQ("placeholder links pair, placeholders are worthless and unwearable", bad_placeholder, 0);
    ASSERT_INT_EQ("alchemy is floor(0.6 / 0.4 x value) (wiki Value)", bad_alch, 0);
    ASSERT_INT_EQ("stackables weigh nothing (wiki Weight)", bad_weight, 0);
}

static void test_wiki_values(void) {
    printf("test_wiki_values\n");
    /* wiki Abyssal whip: value 120,001, weight 0.453, members, tradeable, GE, 70 Attack, slash +82, str +82, 2.4 s. */
    uint16_t whip = obj_named("abyssal_whip");
    ASSERT_INT_EQ("whip id", whip, 4151);
    ASSERT_INT_EQ("whip value", osrs_obj_value(whip), 120001);
    ASSERT_INT_EQ("whip high alch", osrs_obj_high_alch(whip), 72000);
    ASSERT_INT_EQ("whip low alch", osrs_obj_low_alch(whip), 48000);
    ASSERT_INT_EQ("whip weight", osrs_obj_held_weight_g(whip), 453);
    CHECK("whip flags", osrs_obj_has(whip, OSRS_OBJ_MEMBERS) && osrs_obj_has(whip, OSRS_OBJ_TRADEABLE) &&
        osrs_obj_has(whip, OSRS_OBJ_GE_TRADEABLE) && !osrs_obj_has(whip, OSRS_OBJ_STACKABLE));
    const OsrsObjEquip* e = osrs_obj_equip(whip);
    CHECK("whip wields as a one-handed weapon",
        e && osrs_wearpos_equipment_slot(e->wearpos[0]) == SLOT_WEAPON && !osrs_obj_equip_two_handed(e));
    ASSERT_INT_EQ("whip slash", e->bonus[OSRS_OBJ_BONUS_ATTACK_SLASH], 82);
    ASSERT_INT_EQ("whip strength", e->bonus[OSRS_OBJ_BONUS_MELEE_STRENGTH], 82);
    ASSERT_INT_EQ("whip speed", e->attack_speed, 4);
    CHECK("whip needs 70 Attack (stat 0)", e->req_skill[0] == 0 && e->req_level[0] == 70);
    uint16_t note = osrs_obj_cert_link(whip);
    CHECK("whip note", note == 4152 && osrs_obj_form(note) == OSRS_OBJ_FORM_CERT && osrs_obj_held_weight_g(note) == 0 &&
        osrs_obj_has(note, OSRS_OBJ_TRADEABLE) && osrs_obj_has(note, OSRS_OBJ_MEMBERS));

    /* wiki Granite maul: two-handed. */
    CHECK("granite maul is two-handed", osrs_obj_equip_two_handed(osrs_obj_equip(obj_named("granite_maul"))));

    /* wiki Weight: coins are stackable and weigh 0 kg although the cache assigns 2 g. */
    CHECK("coins", osrs_obj_has(995, OSRS_OBJ_STACKABLE) && osrs_obj_held_weight_g(995) == 0 && osrs_obj_value(995) == 1);

    /* wiki Weight-reducing clothing: worn weights. Held weights from the cache (graceful top 900 g). */
    ASSERT_INT_EQ("graceful top held", osrs_obj_held_weight_g(obj_named("graceful_top")), 900);
    ASSERT_INT_EQ("graceful top worn", osrs_obj_equip(obj_named("graceful_top"))->worn_weight_g, -5000);
    ASSERT_INT_EQ("graceful legs worn", osrs_obj_equip(obj_named("graceful_legs"))->worn_weight_g, -6000);
    ASSERT_INT_EQ("boots of lightness worn", osrs_obj_equip(obj_named("ikov_bootsoflightness"))->worn_weight_g, -4535);
    ASSERT_INT_EQ("spottier cape worn", osrs_obj_equip(obj_named("hunting_lighter_cape"))->worn_weight_g, -4535);
    ASSERT_INT_EQ("polar camo legs worn", osrs_obj_equip(obj_named("hunting_trousers_polar"))->worn_weight_g, -2000);
    ASSERT_INT_EQ("max cape worn", osrs_obj_equip(obj_named("skillcape_max"))->worn_weight_g, -4000);
    ASSERT_INT_EQ("rune platebody worn = held", osrs_obj_equip(1127)->worn_weight_g, osrs_obj_held_weight_g(1127));

    /* wiki Occult necklace: +5% magic damage, param 299 = 50 in tenths. */
    ASSERT_INT_EQ("occult magic damage", osrs_obj_equip(12002)->bonus[OSRS_OBJ_BONUS_MAGIC_DAMAGE_TENTHS], 50);
}

/* Every encounter combat row names an obj the full table knows, in the same slot. Bonus disagreements with the cache are printed. */
static void test_encounter_item_mapping(void) {
    printf("test_encounter_item_mapping\n");
    int missing = 0, slot = 0, mismatched = 0, duplicates = 0, stat_mismatch = 0;
    for (int index = 0; index < OSRS_COMBAT_ITEM_COUNT; index++) {
        uint16_t obj = osrs_item_index_obj(index);
        for (int other = 0; other < index; other++) duplicates += osrs_item_index_obj(other) == obj;
        if (index >= NUM_ITEMS) {
            const OsrsObjEquip* e = osrs_obj_equip(obj);
            CHECK("special weapon maps to a wieldable cache obj", e && e->wearpos[0] == OSRS_WEARPOS_RIGHT_HAND);
            continue;
        }
        const Item* item = &ITEM_DATABASE[index];
        if (obj >= OSRS_OBJ_COUNT || OSRS_OBJ_FORM[obj] == OSRS_OBJ_FORM_ABSENT) {
            printf("  not in this cache: %s (%u)\n", item->name, obj);
            missing++;
            continue;
        }
        mismatched += obj != (index == ITEM_ZURIELS_STAFF ? obj_named("zuriels_staff") : item->item_id);
        const OsrsObjEquip* e = osrs_obj_equip(obj);
        if (!e || osrs_wearpos_equipment_slot(e->wearpos[0]) != item->slot) {
            printf("  slot: %s (%u)\n", item->name, item->item_id);
            slot++;
            continue;
        }
        int16_t want[OSRS_OBJ_BONUS_COUNT] = {item->attack_stab, item->attack_slash, item->attack_crush, item->attack_magic,
            item->attack_ranged, item->defence_stab, item->defence_slash, item->defence_crush, item->defence_magic, item->defence_ranged,
            item->melee_strength, item->prayer, item->ranged_strength, (int16_t)(item->magic_damage * 10)};
        int differs = memcmp(want, e->bonus, sizeof(want)) != 0 ||
            (item->slot == SLOT_WEAPON && (e->attack_speed != item->attack_speed || osrs_obj_equip_two_handed(e) != item->two_handed));
        if (differs) {
            printf("  stats: %s (%u) row/cache:", item->name, item->item_id);
            for (int b = 0; b < OSRS_OBJ_BONUS_COUNT; b++)
                if (want[b] != e->bonus[b]) printf(" b%d %d/%d", b, want[b], e->bonus[b]);
            if (item->slot == SLOT_WEAPON) printf(" speed %d/%d 2h %d/%d", item->attack_speed, e->attack_speed, item->two_handed,
                osrs_obj_equip_two_handed(e));
            printf("\n");
            stat_mismatch++;
        }
    }
    printf("  %d fixed rows: %d not in this cache, %d stat mismatches\n", NUM_ITEMS, missing, stat_mismatch);
    ASSERT_INT_EQ("all encounter rows resolve in the world cache", missing, 0);
    ASSERT_INT_EQ("encounter rows use their canonical cache ids", mismatched, 0);
    ASSERT_INT_EQ("each combat key has a distinct canonical obj", duplicates, 0);
    ASSERT_INT_EQ("every mapped row wears in its own slot", slot, 0);
}

static inline uint16_t osrs_test_bf16_bits(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

static inline float osrs_test_through_bf16(float v) {
    uint32_t bits = (uint32_t)osrs_test_bf16_bits(v) << 16;
    memcpy(&v, &bits, sizeof(v));
    return v;
}
static void test_obs_id_survives_bf16(void) {
    printf("test_obs_id_survives_bf16\n");
    int bad = 0;
    for (uint32_t id = 0; id <= OSRS_OBJ_NONE; id++) {
        float obs[2];
        osrs_obj_obs_encode((uint16_t)id, obs);
        obs[0] = osrs_test_through_bf16(obs[0]);
        obs[1] = osrs_test_through_bf16(obs[1]);
        bad += osrs_obj_obs_decode(obs) != id || obs[0] >= 1.0f || obs[1] >= 1.0f;
    }
    ASSERT_INT_EQ("every u16 obj id round-trips through bf16 inside [0, 1)", bad, 0);
}

int main(void) {
    test_pairs_and_derived_columns();
    test_wiki_values();
    test_encounter_item_mapping();
    test_obs_id_survives_bf16();
    return osrs_test_summary();
}
