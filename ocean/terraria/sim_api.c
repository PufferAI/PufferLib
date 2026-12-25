/* sim_api.c - Clean-room C11 Terraria 1.4.4.9 facade for PufferLib 5.0.
 *
 * Generates reset_pool_size 107-pass Terraria worlds purely in RAM (zero
 * external .wld/scenario/Town.json/sprite files), packs each world into a
 * memfd CoW base image, and exposes per-slot MAP_PRIVATE CoW clones for
 * PufferLib 5.0's OpenMP puf_step loop.
 */
#define _GNU_SOURCE

#include "sim_api.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "terraria/checkpoint.h"
#include "terraria/item/item.h"
#include "terraria/npc/npc.h"
#include "terraria/player/player.h"
#include "terraria/prog_env.h"
#include "terraria/tables/npc_sets.h"
#include "terraria/tables/proj_sets.h"
#include "terraria/tables/tile_sets.h"
#include "terraria/tables/wall_sets.h"
#include "terraria/tick_checkpoint.h"
#include "terraria/tick_sim.h"
#include "terraria/unified_random.h"
#include "terraria/world.h"
#include "terraria/worldgen_buried_chest.h"
#include "terraria/worldgen_driver.h"
#include "terraria/worldgen_sim.h"

#include "sim/collision/tile_solid.inc"
#include "sim/collision/tile_solid_top.inc"

/* Per-world memfd CoW region: holds lum_img_hdr_t + tr_tick_sim_t +
 * tr_tick_checkpoint_t + tile arrays + arena. 192 MiB virtual reservation,
 * only ~72 MiB touched on small (4200x1200) worlds. */
#define LUM_REG_BYTES ((size_t)192 * 1024 * 1024)
#define LUM_PAGE      ((size_t)4096)

typedef struct {
    tr_ck_arena_t arena;
    int32_t prog_max_ticks;
} lum_img_hdr_t;

typedef struct {
    int fd;
    uint8_t* base;
    size_t used;
    size_t* reloc;
    size_t n_reloc;
    int32_t seed;
} lum_world_img_t;

struct lum_bank {
    lum_world_img_t* imgs;
    int n_imgs;
    int client_mode;
    int skip_light;
    int skip_dust;
    int skip_dirty;
    int liquid_radius;
    int tile_updates;
    size_t off_sim;
    size_t off_ck;
    size_t off_arena;
};

struct lum_slot {
    lum_bank_t* bank;
    int slot_id;
    uint64_t rng;
    int cur_img;
    uint8_t* mem;
    tr_tick_sim_t* sim;
    tr_tick_checkpoint_t* ck;
    tr_prog_state_t prog;
    float ep_ret;
    int ep_len;
    int ep_err;
};

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void* arena_alloc_aligned(tr_ck_arena_t* a, size_t bytes, size_t align) {
    size_t off = align_up(a->used, align);
    if (off + bytes > a->cap) return NULL;
    void* p = a->base + off;
    a->used = off + bytes;
    return p;
}

static int32_t count_item_id(const tr_tick_player_t* pl, int32_t type) {
    int32_t total = 0;
    for (int i = 0; i < 58; i++) {
        if (pl->inventory[i].type == type && pl->inventory[i].stack > 0)
            total += pl->inventory[i].stack;
    }
    return total;
}

static void populate_starter_player(tr_tick_sim_t* sim, int32_t spawn_x, int32_t spawn_y) {
    tr_tick_player_t* p = &sim->players[0];
    memset(p, 0, sizeof(*p));
    p->active = 1;
    p->who_am_i = 0;
    p->width = 20;
    p->height = 42;
    p->direction = 1;
    p->grav_dir = 1.0f;
    p->stat_life = 100;
    p->stat_life_max = 100;
    p->stat_life_max2 = 100;
    p->stat_mana = 20;
    p->stat_mana_max = 20;
    p->stat_mana_max2 = 20;
    p->breath = 200;
    p->breath_max = 200;
    p->lava_max = 0;
    p->move_speed = 1.0f;
    p->max_run_speed = 3.0f;
    p->acc_run_speed = 3.0f;
    p->run_acceleration = 0.08f;
    p->max_fall_speed = 10.0f;
    p->step_speed = 1.0f;
    p->pick_speed = 1.0f;
    p->tile_speed = 1.0f;
    p->wall_speed = 1.0f;
    p->release_use_item = 1;
    p->chest = -1;
    p->sign = -1;
    p->spawn_x = -1;
    p->spawn_y = -1;
    p->selected_item = 0;

    /* Find first air tile above ground at spawn_x */
    int32_t sy = spawn_y;
    const tr_world_t* w = &sim->ck->world;
    if (sy < 10 || sy >= w->height - 10) sy = (int32_t)sim->world.world_surface;
    while (sy > 10) {
        size_t id = tr_tile_id(w, spawn_x, sy - 1);
        if ((w->state[id].bits & TR_STATE_ACTIVE) && tr_cq_tile_solid[w->tile_type[id] % 693]) {
            sy--;
        } else {
            break;
        }
    }
    p->position.x = (float)spawn_x * 16.0f + 8.0f - (float)p->width * 0.5f;
    p->position.y = (float)sy * 16.0f - (float)p->height;
    p->fall_start = (int32_t)(p->position.y / 16.0f);
    p->fall_start2 = p->fall_start;

    /* Terraria 1.4.4.9 classic starter kit: Copper Shortsword (3507), Copper Pickaxe (3509), Copper Axe (3506) */
    (void)tr_item_set_defaults(sim, &p->inventory[0], 3507);
    p->inventory[0].stack = 1;
    (void)tr_item_set_defaults(sim, &p->inventory[1], 3509);
    p->inventory[1].stack = 1;
    (void)tr_item_set_defaults(sim, &p->inventory[2], 3506);
    p->inventory[2].stack = 1;
}

/* Run 107-pass Terraria 1.4.4.9 worldgen once into wg + wg_world. */
static int run_worldgen_once(int32_t seed, tr_worldgen_sim_t** wg_out, tr_world_t* w_out) {
    tr_worldgen_identity_t id;
    tr_worldgen_identity_default(&id);
    id.effective_seed = seed;
    id.worldfile_seed = seed;
    id.max_tiles_x = 4200;
    id.max_tiles_y = 1200;
    id.evil = (seed & 1) ? 1 : 0;

    tr_worldgen_sim_t* wg = (tr_worldgen_sim_t*)calloc(1, sizeof(tr_worldgen_sim_t));
    if (!wg) return -1;
    if (tr_worldgen_sim_init(wg, &id) != TR_WG_OK) {
        free(wg);
        return -1;
    }
    wg->verify = false;
    for (int i = 0; i < 693 && i < wg->tile_solid_len; i++) {
        wg->tile_solid[i] = tr_cq_tile_solid[i];
        wg->tile_solid_top[i] = tr_cq_tile_solid_top[i];
    }
    if (tr_worldgen_sim_apply_prepare_defaults(wg) != TR_WG_OK) {
        tr_worldgen_sim_free(wg);
        free(wg);
        return -1;
    }
    wg->gen_rand_seed = seed;
    wg->last_seed = seed;
    memset(w_out, 0, sizeof(*w_out));
    if (tr_world_alloc(w_out, id.max_tiles_x, id.max_tiles_y) != 0) {
        tr_worldgen_sim_free(wg);
        free(wg);
        return -1;
    }
    tr_worldgen_sim_attach_world(wg, w_out);
    int rc = tr_worldgen_run_range(wg, 0, 107);
    if (rc != TR_WG_OK) {
        fprintf(stderr, "[luminite] worldgen failed seed=%d pass=%d rc=%d\n",
                (int)seed, (int)wg->last_pass_id, rc);
        tr_world_free(w_out);
        tr_worldgen_sim_free(wg);
        free(wg);
        return -1;
    }
    *wg_out = wg;
    return 0;
}

static int init_minimal_ck_statics(tr_tick_checkpoint_t* ck, tr_ck_arena_t* a) {
    static const char* const k_lists[4] = {
        "Terraria.GameContent.Events.MoonlordDeathDrama._pieces",
        "Terraria.GameContent.Events.MoonlordDeathDrama._explosions",
        "Terraria.GameContent.Events.MoonlordDeathDrama._lightSources",
        "Terraria.Collision._cacheForConveyorBelts",
    };
    static const char* const k_var_name = "_variations";
    static const char* const k_data_name = "_data";
    static const char* const k_rv_names[2] = { "_gameTime", "_markers" };
    static const char* const k_pylon_names[2] = { "_pylons", "_pylonsOld" };
    tr_ck_field_t* fields = (tr_ck_field_t*)arena_alloc_aligned(a, 11 * sizeof(tr_ck_field_t), 64);
    tr_ck_value_t* tt_field = (tr_ck_value_t*)arena_alloc_aligned(a, sizeof(tr_ck_value_t), 64);
    const char** tt_names = (const char**)arena_alloc_aligned(a, sizeof(const char*), 64);
    tr_ck_value_t* tt_vars = (tr_ck_value_t*)arena_alloc_aligned(a, 13 * sizeof(tr_ck_value_t), 64);
    tr_ck_value_t* pv_field = (tr_ck_value_t*)arena_alloc_aligned(a, sizeof(tr_ck_value_t), 64);
    const char** pv_names = (const char**)arena_alloc_aligned(a, sizeof(const char*), 64);
    tr_ck_value_t* rv_fields = (tr_ck_value_t*)arena_alloc_aligned(a, 2 * sizeof(tr_ck_value_t), 64);
    const char** rv_names = (const char**)arena_alloc_aligned(a, 2 * sizeof(const char*), 64);
    tr_ck_value_t* py_fields = (tr_ck_value_t*)arena_alloc_aligned(a, 2 * sizeof(tr_ck_value_t), 64);
    const char** py_names = (const char**)arena_alloc_aligned(a, 2 * sizeof(const char*), 64);
    if (!fields || !tt_field || !tt_names || !tt_vars || !pv_field || !pv_names
        || !rv_fields || !rv_names || !py_fields || !py_names) return -1;
    memset(fields, 0, 11 * sizeof(tr_ck_field_t));
    memset(tt_field, 0, sizeof(tr_ck_value_t));
    memset(tt_vars, 0, 13 * sizeof(tr_ck_value_t));
    memset(pv_field, 0, sizeof(tr_ck_value_t));
    memset(rv_fields, 0, 2 * sizeof(tr_ck_value_t));
    memset(py_fields, 0, 2 * sizeof(tr_ck_value_t));
    for (int i = 0; i < 4; i++) {
        fields[i].name = k_lists[i];
        fields[i].value.kind = TR_CK_KIND_LIST;
        fields[i].value.n = 0;
    }
    for (int i = 0; i < 13; i++) {
        tt_vars[i].kind = TR_CK_KIND_I32;
        tt_vars[i].u.i32 = 0;
    }
    tt_names[0] = k_var_name;
    tt_field->kind = TR_CK_KIND_ARRAY;
    tt_field->n = 13;
    tt_field->u.seq.items = tt_vars;
    fields[4].name = "WorldGen.TreeTops";
    fields[4].value.kind = TR_CK_KIND_OBJECT;
    fields[4].value.n = 1;
    fields[4].value.u.object.names = tt_names;
    fields[4].value.u.object.fields = tt_field;

    pv_names[0] = k_data_name;
    pv_field->kind = TR_CK_KIND_NULL;
    fields[5].name = "Terraria.TileObject.objectPreview";
    fields[5].value.kind = TR_CK_KIND_OBJECT;
    fields[5].value.n = 1;
    fields[5].value.u.object.names = pv_names;
    fields[5].value.u.object.fields = pv_field;

    rv_names[0] = k_rv_names[0];
    rv_names[1] = k_rv_names[1];
    rv_fields[0].kind = TR_CK_KIND_I32;
    rv_fields[0].u.i32 = 0;
    rv_fields[1].kind = TR_CK_KIND_LIST;
    rv_fields[1].n = 0;
    fields[6].name = "NPC.RevengeManager";
    fields[6].value.kind = TR_CK_KIND_OBJECT;
    fields[6].value.n = 2;
    fields[6].value.u.object.names = rv_names;
    fields[6].value.u.object.fields = rv_fields;

    py_names[0] = k_pylon_names[0];
    py_names[1] = k_pylon_names[1];
    py_fields[0].kind = TR_CK_KIND_LIST;
    py_fields[0].n = 0;
    py_fields[1].kind = TR_CK_KIND_LIST;
    py_fields[1].n = 0;
    fields[7].name = "Main.PylonSystem";
    fields[7].value.kind = TR_CK_KIND_OBJECT;
    fields[7].value.n = 2;
    fields[7].value.u.object.names = py_names;
    fields[7].value.u.object.fields = py_fields;

    fields[8].name = "Terraria.GameContent.Tile_Entities.TELogicSensor.playerBox";
    fields[8].value.kind = TR_CK_KIND_DICT;
    fields[8].value.n = 0;

    fields[9].name = "Terraria.GameContent.Tile_Entities.TETrainingDummy.playerBox";
    fields[9].value.kind = TR_CK_KIND_DICT;
    fields[9].value.n = 0;

    fields[10].name = "Terraria.Chest._chestInUse";
    fields[10].value.kind = TR_CK_KIND_HASHSET;
    fields[10].value.n = 0;

    ck->bin_section[0].fields = fields;
    ck->bin_section[0].field_count = 11;

    /* Minimal TileEntity section (bin_section[3]). */
    tr_ck_field_t* tefields = (tr_ck_field_t*)arena_alloc_aligned(a, 3 * sizeof(tr_ck_field_t), 64);
    if (!tefields) return -1;
    memset(tefields, 0, 3 * sizeof(tr_ck_field_t));
    tefields[0].name = "TileEntity.ByID";
    tefields[0].value.kind = TR_CK_KIND_DICT;
    tefields[0].value.n = 0;
    tefields[1].name = "TileEntity.ByPosition";
    tefields[1].value.kind = TR_CK_KIND_DICT;
    tefields[1].value.n = 0;
    tefields[2].name = "TileEntity.TileEntitiesNextID";
    tefields[2].value.kind = TR_CK_KIND_I32;
    tefields[2].value.u.i32 = 0;
    ck->bin_section[3].fields = tefields;
    ck->bin_section[3].field_count = 3;

    /* Minimal Liquid work section (bin_section[4], world_update_priv.h TR_WU_FLD_*). */
    tr_ck_field_t* wfields = (tr_ck_field_t*)arena_alloc_aligned(a, 19 * sizeof(tr_ck_field_t), 64);
    if (!wfields) return -1;
    memset(wfields, 0, 19 * sizeof(tr_ck_field_t));
    for (int i = 0; i < 19; i++) {
        wfields[i].name = "work";
        wfields[i].value.kind = TR_CK_KIND_I32;
    }
    wfields[2].value.u.i32 = 25000;  /* CUR_MAX */
    wfields[3].value.u.i32 = 10;     /* CYCLES */
    wfields[4].value.u.i32 = 25000;  /* MAX_LIQUID */
    wfields[5].name = "Liquid.numLiquid";
    wfields[7].value.kind  = TR_CK_KIND_BOOL; /* PANIC_MODE */
    wfields[9].value.kind  = TR_CK_KIND_BOOL; /* QUICK_FALL */
    wfields[10].value.kind = TR_CK_KIND_BOOL; /* QUICK_SETTLE */
    wfields[11].name = "Liquid.skipCount";
    wfields[12].value.kind = TR_CK_KIND_BOOL; /* STUCK */
    wfields[17].name = "Main.liquid";
    wfields[17].value.kind = TR_CK_KIND_ARRAY; /* MAIN_LIQUID */
    wfields[18].name = "Main.liquidBuffer";
    wfields[18].value.kind = TR_CK_KIND_ARRAY; /* MAIN_LIQUID_BUFFER */
    ck->bin_section[4].fields = wfields;
    ck->bin_section[4].field_count = 19;
    return 0;
}

/* Populate tr_tick_sim_t + arena tiles at BASE from an already-generated world. */
static int setup_tick_sim_at(lum_bank_t* bank, int32_t seed,
                             const tr_worldgen_sim_t* wg, const tr_world_t* wg_world,
                             uint8_t* base, size_t* end_out) {
    lum_img_hdr_t* h = (lum_img_hdr_t*)(void*)base;
    tr_tick_sim_t* sim = (tr_tick_sim_t*)(void*)(base + bank->off_sim);
    tr_tick_checkpoint_t* ck = (tr_tick_checkpoint_t*)(void*)(base + bank->off_ck);

    tr_ck_arena_init(&h->arena, base + bank->off_arena, LUM_REG_BYTES - bank->off_arena);
    tr_tick_checkpoint_init(ck);
    tr_tick_sim_init(sim);
    sim->ck = ck;
    sim->pool_arena = &h->arena;
    if (init_minimal_ck_statics(ck, &h->arena) != 0) return -1;

    size_t n = (size_t)wg_world->width * (size_t)wg_world->height;
    tr_world_t* w = &ck->world;
    memset(w, 0, sizeof(*w));
    w->width = wg_world->width;
    w->height = wg_world->height;
    w->tile_type  = (uint16_t*)arena_alloc_aligned(&h->arena, n * sizeof(*w->tile_type), 64);
    w->wall_type  = (uint16_t*)arena_alloc_aligned(&h->arena, n * sizeof(*w->wall_type), 64);
    w->liquid     = (tr_liquid_t*)arena_alloc_aligned(&h->arena, n * sizeof(*w->liquid), 64);
    w->visibility = (uint8_t*)arena_alloc_aligned(&h->arena, n * sizeof(*w->visibility), 64);
    w->state      = (tr_tile_state_t*)arena_alloc_aligned(&h->arena, n * sizeof(*w->state), 64);
    if (!w->tile_type || !w->wall_type || !w->liquid || !w->visibility || !w->state) {
        return -1;
    }
    memcpy(w->tile_type,  wg_world->tile_type,  n * sizeof(*w->tile_type));
    memcpy(w->wall_type,  wg_world->wall_type,  n * sizeof(*w->wall_type));
    memcpy(w->liquid,     wg_world->liquid,     n * sizeof(*w->liquid));
    memcpy(w->visibility, wg_world->visibility, n * sizeof(*w->visibility));
    memcpy(w->state,      wg_world->state,      n * sizeof(*w->state));
    ck->world_owned = 1;

    double surf = wg->main_world_surface > 0.0 ? wg->main_world_surface
                : (wg->gen_world_surface > 0.0 ? wg->gen_world_surface : 320.0);
    double rock = wg->gen_rock_layer > 0.0 ? wg->gen_rock_layer : 480.0;
    sim->world.max_tiles_x = w->width;
    sim->world.max_tiles_y = w->height;
    sim->world.left_world = 0.0f;
    sim->world.right_world = (float)(w->width * 16);
    sim->world.top_world = 0.0f;
    sim->world.bottom_world = (float)(w->height * 16);
    sim->world.world_gen_last_max_tiles_x = w->width;
    sim->world.world_gen_last_max_tiles_y = w->height;
    sim->world.spawn_tile_x = wg->spawn_tile_x > 0 ? wg->spawn_tile_x : (w->width / 2);
    sim->world.spawn_tile_y = wg->spawn_tile_y > 0 ? wg->spawn_tile_y : (int32_t)surf;
    sim->world.world_surface = surf;
    sim->world.rock_layer = rock;
    sim->world.dungeon_x = wg->dungeon_x;
    sim->world.dungeon_y = wg->dungeon_y;
    sim->world.day_time = 1;
    sim->world.time = 13500.0;
    sim->world.day_rate = 1.0;
    sim->world.screen_width = 1920;
    sim->world.screen_height = 1080;
    sim->world.logic_check_screen_width = 1920;
    sim->world.logic_check_screen_height = 1080;
    sim->world.world_id = seed;
    sim->world.item_common_max_stack = 9999;
    sim->world.item_coin_grab_range = 350;
    sim->world.item_life_grab_range = 250;
    sim->world.item_mana_grab_range = 300;
    sim->world.item_treasure_grab_range = 150;
    for (int i = 0; i < 5546; i++) sim->world.item_cached_item_spawns_by_type[i] = -1;
    sim->world.player_default_gravity = 0.4f;
    sim->world.player_default_item_grab_range = 42;
    sim->world.player_item_grab_speed = 0.45f;
    sim->world.player_item_grab_speed_max = 4.0f;
    sim->world.player_jump_height = 15;
    sim->world.player_jump_speed = 5.01f;
    sim->world.player_tile_range_x = 5;
    sim->world.player_tile_range_y = 4;
    sim->world.npc_default_spawn_rate = 600;
    sim->world.npc_default_max_spawns = 5;
    sim->world.npc_spawn_rate = 600;
    sim->world.npc_max_spawns = 5;
    sim->world.npc_active_time = 750;
    sim->world.npc_s_width = 1920;
    sim->world.npc_s_height = 1080;
    sim->world.npc_safe_range_x = 62;
    sim->world.npc_safe_range_y = 35;
    sim->world.npc_active_range_x = 3680;
    sim->world.npc_active_range_y = 2100;
    sim->world.npc_butterfly_chance = 5;
    sim->world.npc_fire_fly_chance = 5;
    sim->world.npc_gold_critter_chance = 400;
    sim->world.npc_stink_bug_chance = 8;

    for (int i = 0; i < 693; i++) {
        sim->world.tile_alch[i] = (uint8_t)(tr_tile_sets_main_tile_alch(i) != 0);
        sim->world.tile_axe[i] = (uint8_t)(tr_tile_sets_main_tile_axe(i) != 0);
        sim->world.tile_blend_all[i] = (uint8_t)(tr_tile_sets_main_tile_blend_all(i) != 0);
        sim->world.tile_block_light[i] = (uint8_t)(tr_tile_sets_main_tile_block_light(i) != 0);
        sim->world.tile_bouncy[i] = (uint8_t)(tr_tile_sets_main_tile_bouncy(i) != 0);
        sim->world.tile_brick[i] = (uint8_t)(tr_tile_sets_main_tile_brick(i) != 0);
        sim->world.tile_container[i] = (uint8_t)(tr_tile_sets_main_tile_container(i) != 0);
        sim->world.tile_cracked[i] = (uint8_t)(tr_tile_sets_main_tile_cracked(i) != 0);
        sim->world.tile_cut[i] = (uint8_t)(tr_tile_sets_main_tile_cut(i) != 0);
        sim->world.tile_dungeon[i] = (uint8_t)(tr_tile_sets_main_tile_dungeon(i) != 0);
        sim->world.tile_flame[i] = (uint8_t)(tr_tile_sets_main_tile_flame(i) != 0);
        sim->world.tile_frame_important[i] = (uint8_t)(tr_tile_sets_main_tile_frame_important(i) != 0);
        sim->world.tile_hammer[i] = (uint8_t)(tr_tile_sets_main_tile_hammer(i) != 0);
        sim->world.tile_large_frames[i] = (uint8_t)tr_tile_sets_main_tile_large_frames(i);
        sim->world.tile_lava_death[i] = (uint8_t)(tr_tile_sets_main_tile_lava_death(i) != 0);
        sim->world.tile_lighted[i] = (uint8_t)(tr_tile_sets_main_tile_lighted(i) != 0);
        sim->world.tile_merge_dirt[i] = (uint8_t)(tr_tile_sets_main_tile_merge_dirt(i) != 0);
        sim->world.tile_moss[i] = (uint8_t)(tr_tile_sets_main_tile_moss(i) != 0);
        sim->world.tile_no_attach[i] = (uint8_t)(tr_tile_sets_main_tile_no_attach(i) != 0);
        sim->world.tile_no_fail[i] = (uint8_t)(tr_tile_sets_main_tile_no_fail(i) != 0);
        sim->world.tile_no_sun_light[i] = (uint8_t)(tr_tile_sets_main_tile_no_sun_light(i) != 0);
        sim->world.tile_obsidian_kill[i] = (uint8_t)(tr_tile_sets_main_tile_obsidian_kill(i) != 0);
        sim->world.tile_ore_finder_priority[i] = (int16_t)tr_tile_sets_main_tile_ore_finder_priority(i);
        sim->world.tile_pile[i] = (uint8_t)(tr_tile_sets_main_tile_pile(i) != 0);
        sim->world.tile_rope[i] = (uint8_t)(tr_tile_sets_main_tile_rope(i) != 0);
        sim->world.tile_sand[i] = (uint8_t)(tr_tile_sets_main_tile_sand(i) != 0);
        sim->world.tile_shine[i] = tr_tile_sets_main_tile_shine(i);
        sim->world.tile_shine2[i] = (uint8_t)(tr_tile_sets_main_tile_shine2(i) != 0);
        sim->world.tile_sign[i] = (uint8_t)(tr_tile_sets_main_tile_sign(i) != 0);
        sim->world.tile_solid[i] = (uint8_t)(tr_tile_sets_main_tile_solid(i) != 0);
        sim->world.tile_solid_top[i] = (uint8_t)(tr_tile_sets_main_tile_solid_top(i) != 0);
        sim->world.tile_spelunker[i] = (uint8_t)(tr_tile_sets_main_tile_spelunker(i) != 0);
        sim->world.tile_stone[i] = (uint8_t)(tr_tile_sets_main_tile_stone(i) != 0);
        sim->world.tile_table[i] = (uint8_t)(tr_tile_sets_main_tile_table(i) != 0);
        sim->world.tile_water_death[i] = (uint8_t)(tr_tile_sets_main_tile_water_death(i) != 0);
    }
    for (int i = 0; i < 688; i++) {
        sim->world.npc_catchable[i] = (uint8_t)(tr_npc_sets_main_npc_catchable(i) != 0);
        int32_t fc = tr_npc_sets_main_npc_frame_count(i);
        sim->world.npc_frame_count[i] = fc > 0 ? fc : 1;
    }
    for (int i = 0; i < 348; i++) {
        sim->world.wall_blend[i] = tr_wall_sets_main_wall_blend(i);
        sim->world.wall_dungeon[i] = (uint8_t)(tr_wall_sets_main_wall_dungeon(i) != 0);
        sim->world.wall_house[i] = (uint8_t)(tr_wall_sets_main_wall_house(i) != 0);
        sim->world.wall_large_frames[i] = (uint8_t)tr_wall_sets_main_wall_large_frames(i);
        sim->world.wall_light[i] = (uint8_t)(tr_wall_sets_main_wall_light(i) != 0);
    }
    for (int i = 0; i < 1022; i++) {
        int32_t pf = tr_proj_sets_main_proj_frames(i);
        sim->world.proj_frames[i] = pf > 0 ? pf : 1;
        sim->world.proj_hook[i] = (uint8_t)(tr_proj_sets_main_proj_hook(i) != 0);
        sim->world.proj_hostile[i] = (uint8_t)(tr_proj_sets_main_proj_hostile(i) != 0);
        sim->world.proj_pet[i] = (uint8_t)(tr_proj_sets_main_proj_pet(i) != 0);
    }
    for (int i = 0; i < 4; i++) {
        sim->world.tree_x[i] = wg->tree_x[i];
        sim->world.cave_back_x[i] = wg->cave_back_x[i];
    }

    tr_rng_stream_init(&sim->main_rand, (uint8_t)TR_RNG_STREAM_MAIN);
    tr_rng_stream_init(&sim->gen_rand, (uint8_t)TR_RNG_STREAM_GEN);
    tr_rng_stream_seed(&sim->main_rand, seed ^ 0x5A17);
    tr_rng_stream_seed(&sim->gen_rand, seed);
    sim->gen_rand_seed = seed;
    sim->last_seed = seed;

    sim->player_count = 1;
    sim->npc_count = 200;
    sim->projectile_count = 1000;
    sim->item_count = 400;
    sim->chest.n = 8000;
    sim->sign.n = 1000;
    sim->sign.present = 1;
    memset(sim->sign.null_mask, 0xFF, sizeof(sim->sign.null_mask));
    for (int i = 0; i < TR_TICK_DUST_N; i++) sim->dust[i].exists = 1;

    sim->rl_skip_light = bank->skip_light ? 1 : 0;
    sim->rl_skip_dust = bank->skip_dust ? 1 : 0;
    sim->rl_skip_dirty = bank->skip_dirty ? 1 : 0;
    sim->rl_liquid_radius = bank->liquid_radius;
    sim->tile_updates_frozen = bank->tile_updates ? 0 : 1;

    populate_starter_player(sim, sim->world.spawn_tile_x, sim->world.spawn_tile_y);

    /* Transfer generated chests (buried/surface/dungeon loot) from worldgen. */
    if (wg->chests) {
        sim->chest.used = 0;
        for (int i = 0; i < TR_WG_CHEST_CAP && sim->chest.used < TR_TICK_SIM_CHEST_CAP; i++) {
            const tr_worldgen_chest_slot_t* src = &wg->chests->chests[i];
            if (!src->occupied) continue;
            tr_tick_chest_t* dst = &sim->chest.slot[sim->chest.used++];
            memset(dst, 0, sizeof(*dst));
            dst->index = i;
            dst->x = src->x;
            dst->y = src->y;
            dst->has_items = 1;
            for (int j = 0; j < TR_WG_CHEST_ITEMS && j < TR_TICK_SIM_CHEST_SLOTS; j++) {
                if (src->item[j].type <= 0 || src->item[j].stack <= 0) continue;
                dst->item[j].present = 1;
                dst->item[j].type = src->item[j].type;
                dst->item[j].stack = src->item[j].stack;
                dst->item[j].prefix = src->item[j].prefix;
                dst->item[j].net_id = src->item[j].type;
            }
        }
    }

    /* Transfer worldgen town NPCs (Guide at spawn, Old Man at Dungeon). */
    for (int i = 0; i < 200 && i < TR_WG_NPC_CAP && i < TR_TICK_SIM_NPC_CAP; i++) {
        const tr_worldgen_npc_slot_t* sn = &wg->npcs[i];
        if (!sn->active || sn->type <= 0) continue;
        tr_tick_npc_t* dn = &sim->npcs[i];
        memset(dn, 0, sizeof(*dn));
        dn->who_am_i = i;
        (void)tr_npc_set_defaults_keep_place(sim, dn, sn->type);
        dn->active = 1;
        dn->position.x = sn->pos_x;
        dn->position.y = sn->pos_y;
        dn->homeless = sn->homeless;
        dn->home_tile_x = sn->home_tile_x;
        dn->home_tile_y = sn->home_tile_y;
        dn->time_left = sn->time_left > 0 ? sn->time_left : 750;
        dn->direction = 1;
    }

    tr_prog_state_t st_tmp;
    if (tr_prog_setup(sim, ck, &st_tmp, 12000) != TR_TICK_OK) {
        fprintf(stderr, "[luminite] tr_prog_setup failed seed=%d: %s\n", (int)seed, sim->err);
        return -1;
    }
    sim->world.ded_serv = sim->client.on ? 0 : 1;
    sim->world.net_mode = 0;

    *end_out = align_up(bank->off_arena + h->arena.used, LUM_PAGE);
    return 0;
}

static uint8_t* map_memfd(int* fd_out) {
#ifdef __linux__
    int fd = memfd_create("lum_puf_world", MFD_CLOEXEC);
#else
    char tmpl[] = "/tmp/lum_puf_world_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd >= 0) unlink(tmpl);
#endif
    if (fd < 0 || ftruncate(fd, (off_t)LUM_REG_BYTES) != 0) {
        if (fd >= 0) close(fd);
        return NULL;
    }
    void* p = mmap(NULL, LUM_REG_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    *fd_out = fd;
    return (uint8_t*)p;
}

/* Build each memfd world image twice at two different virtual addresses and
 * diff 8-byte words to find every internal pointer needing relocation on CoW
 * clone (exact technique from luminite/csrc/sim/tick/mt_env.c). */
static int build_world_image(lum_bank_t* bank, int32_t seed, lum_world_img_t* im) {
    tr_worldgen_sim_t* wg = NULL;
    tr_world_t wg_world;
    if (run_worldgen_once(seed, &wg, &wg_world) != 0) return -1;

    int fda = -1, fdb = -1;
    uint8_t* a = map_memfd(&fda);
    uint8_t* b = map_memfd(&fdb);
    if (!a || !b) {
        if (a) munmap(a, LUM_REG_BYTES);
        if (b) munmap(b, LUM_REG_BYTES);
        if (fda >= 0) close(fda);
        if (fdb >= 0) close(fdb);
        tr_world_free(&wg_world);
        tr_worldgen_sim_free(wg);
        free(wg);
        return -1;
    }
    size_t enda = 0, endb = 0;
    int ok = (setup_tick_sim_at(bank, seed, wg, &wg_world, a, &enda) == 0 &&
              setup_tick_sim_at(bank, seed, wg, &wg_world, b, &endb) == 0 &&
              enda == endb);
    tr_world_free(&wg_world);
    tr_worldgen_sim_free(wg);
    free(wg);
    if (!ok) {
        munmap(a, LUM_REG_BYTES);
        munmap(b, LUM_REG_BYTES);
        close(fda);
        close(fdb);
        return -1;
    }

    intptr_t delta = (intptr_t)b - (intptr_t)a;
    size_t cap = 64, n_rel = 0;
    size_t* rel = (size_t*)malloc(cap * sizeof(size_t));
    for (size_t off = 0; off + 8 <= endb; off += 8) {
        uintptr_t va, vb;
        memcpy(&va, a + off, 8);
        memcpy(&vb, b + off, 8);
        if (va == vb) continue;
        if ((intptr_t)(vb - va) == delta &&
            vb >= (uintptr_t)b && vb <= (uintptr_t)(b + LUM_REG_BYTES)) {
            if (n_rel == cap) {
                cap *= 2;
                rel = (size_t*)realloc(rel, cap * sizeof(size_t));
            }
            rel[n_rel++] = off;
        }
    }
    munmap(a, LUM_REG_BYTES);
    close(fda);

    im->fd = fdb;
    im->base = b;
    im->used = endb;
    im->reloc = rel;
    im->n_reloc = n_rel;
    im->seed = seed;
    return 0;
}

typedef struct {
    lum_bank_t* bank;
    int idx;
    int32_t seed;
    int rc;
} lum_wg_job_t;

static void* lum_wg_worker(void* arg) {
    lum_wg_job_t* j = (lum_wg_job_t*)arg;
    j->rc = -1;
    for (int attempt = 0; attempt < 6; attempt++) {
        int32_t s = j->seed + attempt * 1009;
        if (s <= 0) s = attempt + 1;
        if (build_world_image(j->bank, s, &j->bank->imgs[j->idx]) == 0) {
            j->rc = 0;
            break;
        }
    }
    return NULL;
}

lum_bank_t* lum_bank_create(int reset_pool_size, uint64_t base_seed,
                            int client_mode, int skip_light, int skip_dust,
                            int skip_dirty, int liquid_radius, int tile_updates) {
    if (reset_pool_size < 1) reset_pool_size = 1;
    lum_bank_t* bank = (lum_bank_t*)calloc(1, sizeof(lum_bank_t));
    if (!bank) return NULL;
    bank->n_imgs = reset_pool_size;
    bank->client_mode = client_mode;
    bank->skip_light = skip_light;
    bank->skip_dust = skip_dust;
    bank->skip_dirty = skip_dirty;
    bank->liquid_radius = liquid_radius;
    bank->tile_updates = tile_updates;
    bank->off_sim = align_up(sizeof(lum_img_hdr_t), 64);
    bank->off_ck = align_up(bank->off_sim + sizeof(tr_tick_sim_t), 64);
    bank->off_arena = align_up(bank->off_ck + sizeof(tr_tick_checkpoint_t), 64);
    bank->imgs = (lum_world_img_t*)calloc((size_t)reset_pool_size, sizeof(lum_world_img_t));
    for (int i = 0; i < reset_pool_size; i++) bank->imgs[i].fd = -1;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    /* Initialize worldgen pass table once before parallel threads enter. */
    (void)tr_worldgen_pass_info(0);
    int failed = 0;
    if (reset_pool_size == 1) {
        int32_t seed = (int32_t)(base_seed + 1ull);
        if (seed <= 0) seed = 1;
        if (build_world_image(bank, seed, &bank->imgs[0]) != 0) failed = 1;
    } else {
        int batch = 8;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, (size_t)32 * 1024 * 1024);
        for (int base = 0; base < reset_pool_size && !failed; base += batch) {
            int n = reset_pool_size - base;
            if (n > batch) n = batch;
            pthread_t th[8];
            lum_wg_job_t jobs[8];
            for (int k = 0; k < n; k++) {
                int i = base + k;
                int32_t seed = (int32_t)(base_seed + (uint64_t)i * 7919ull + 1ull);
                if (seed <= 0) seed = i + 1;
                jobs[k] = (lum_wg_job_t){ bank, i, seed, -1 };
                pthread_create(&th[k], &attr, lum_wg_worker, &jobs[k]);
            }
            for (int k = 0; k < n; k++) {
                pthread_join(th[k], NULL);
                if (jobs[k].rc != 0) failed = 1;
            }
        }
        pthread_attr_destroy(&attr);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (failed) {
        lum_bank_destroy(bank);
        return NULL;
    }
    fprintf(stderr, "[luminite] generated %d clean-room 107-pass Terraria 1.4.4.9 worlds in %.2fs (%.1f MB/img, %zu relocs)\n",
            reset_pool_size, dt, (double)bank->imgs[0].used / (1024.0 * 1024.0), bank->imgs[0].n_reloc);
    return bank;
}

void lum_bank_destroy(lum_bank_t* bank) {
    if (!bank) return;
    if (bank->imgs) {
        for (int i = 0; i < bank->n_imgs; i++) {
            if (bank->imgs[i].base) munmap(bank->imgs[i].base, LUM_REG_BYTES);
            if (bank->imgs[i].fd >= 0) close(bank->imgs[i].fd);
            free(bank->imgs[i].reloc);
        }
        free(bank->imgs);
    }
    free(bank);
}

static void clone_world_into_slot(lum_slot_t* slot, int img_idx) {
    lum_bank_t* bank = slot->bank;
    lum_world_img_t* im = &bank->imgs[img_idx];
    if (slot->mem) {
        void* p = mmap(slot->mem, LUM_REG_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, im->fd, 0);
        if (p == MAP_FAILED) {
            munmap(slot->mem, LUM_REG_BYTES);
            slot->mem = (uint8_t*)mmap(NULL, LUM_REG_BYTES, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_NORESERVE, im->fd, 0);
        }
    } else {
        slot->mem = (uint8_t*)mmap(NULL, LUM_REG_BYTES, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_NORESERVE, im->fd, 0);
    }
    if (slot->mem == MAP_FAILED) {
        fprintf(stderr, "[luminite] FATAL: CoW mmap failed (errno=%d)\n", errno);
        exit(1);
    }
    intptr_t delta = (intptr_t)slot->mem - (intptr_t)im->base;
    for (size_t i = 0; i < im->n_reloc; i++) {
        size_t off = im->reloc[i];
        uintptr_t v;
        memcpy(&v, slot->mem + off, 8);
        v = (uintptr_t)((intptr_t)v + delta);
        memcpy(slot->mem + off, &v, 8);
    }
    slot->cur_img = img_idx;
    slot->sim = (tr_tick_sim_t*)(void*)(slot->mem + bank->off_sim);
    slot->ck = (tr_tick_checkpoint_t*)(void*)(slot->mem + bank->off_ck);
}

lum_slot_t* lum_slot_create(lum_bank_t* bank, int slot_id, uint64_t seed) {
    lum_slot_t* slot = (lum_slot_t*)calloc(1, sizeof(lum_slot_t));
    if (!slot) return NULL;
    slot->bank = bank;
    slot->slot_id = slot_id;
    slot->rng = seed ^ ((uint64_t)(slot_id + 1) * 0x9E3779B97F4A7C15ull);
    slot->cur_img = -1;
    return slot;
}

void lum_slot_destroy(lum_slot_t* slot) {
    if (!slot) return;
    if (slot->mem) munmap(slot->mem, LUM_REG_BYTES);
    free(slot);
}

/* Convert luminite's TR_PROG_TILE_* float codes in obs[0..314] into discrete
 * integer tile IDs 0..14 (exact in fp32 and bf16, matching ocean/craftax). */
static void lum_encode_obs_tile_ids(float* obs) {
    if (!obs) return;
    for (int i = 0; i < TR_PROG_GRID_CELLS; i++) {
        float v = obs[i];
        int id;
        if (v < -0.60f) id = 14;
        else if (v < -0.10f) id = 13;
        else if (v <  0.04f) id = 0;
        else if (v <  0.11f) id = 1;
        else if (v <  0.20f) id = 2;
        else if (v <  0.30f) id = 3;
        else if (v <  0.40f) id = 4;
        else if (v <  0.50f) id = 5;
        else if (v <  0.60f) id = 6;
        else if (v <  0.675f) id = 7;
        else if (v <  0.725f) id = 8;
        else if (v <  0.80f) id = 9;
        else if (v <  0.90f) id = 10;
        else if (v <  0.975f) id = 11;
        else id = 12;
        obs[i] = (float)id;
    }
}

void lum_slot_reset(lum_slot_t* slot, float* obs_out) {
    int img_idx = (int)(splitmix64(&slot->rng) % (uint64_t)slot->bank->n_imgs);
    clone_world_into_slot(slot, img_idx);

    int32_t ep_seed = (int32_t)(splitmix64(&slot->rng) & 0x7fffffffu);
    if (ep_seed == 0) ep_seed = 1;
    tr_rng_stream_seed(&slot->sim->main_rand, ep_seed);

    memset(&slot->prog, 0, sizeof(slot->prog));
    (void)tr_prog_setup(slot->sim, slot->ck, &slot->prog, 16000);
    slot->sim->world.ded_serv = slot->sim->client.on ? 0 : 1;
    slot->sim->world.net_mode = 0;
    slot->ep_ret = 0.0f;
    slot->ep_len = 0;
    slot->ep_err = 0;

    if (obs_out) {
        tr_prog_observe_actor(slot->sim, &slot->prog, obs_out);
        lum_encode_obs_tile_ids(obs_out);
    }
}

static inline int clamp_act(float v, int hi) {
    int a = (int)lrintf(v);
    if (a < 0) a = 0;
    if (a >= hi) a = hi - 1;
    return a;
}

void lum_slot_step(lum_slot_t* slot, const float* actions,
                   int frame_skip, int max_steps, int stall_steps,
                   float* obs_out, float* reward_out, float* terminal_out,
                   lum_step_stats_t* stats_out) {
    static const int k_act_sizes[LUM_PUF_NUM_ATNS] = LUM_PUF_ACT_SIZES;
    int32_t act[TR_PROG_ACT];
    for (int i = 0; i < TR_PROG_ACT; i++) {
        act[i] = clamp_act(actions[i], k_act_sizes[i]);
    }
    if (stall_steps > 0 && slot->prog.stall_ticks == 0) {
        tr_prog_set_stall_ticks(&slot->prog, stall_steps * frame_skip);
    }

    int err = 0;
    int done = 0;
    for (int k = 0; k < frame_skip; k++) {
        int32_t sub_act[TR_PROG_ACT];
        memcpy(sub_act, act, sizeof(sub_act));
        if (k > 0) sub_act[5] = 0; /* craft only on subtick 0 */
        if (tr_prog_step(slot->sim, &slot->prog, sub_act) != TR_TICK_OK) {
            static int printed = 0;
            if (!printed) {
                printed = 1;
                fprintf(stderr, "[luminite] first tr_prog_step err: '%s'\n", slot->sim->err);
            }
            err = 1;
            done = 1;
            break;
        }
        if (tr_prog_done(slot->sim, &slot->prog)) {
            done = 1;
            break;
        }
    }

    float rew = err ? -1.0f : tr_prog_reward(slot->sim, &slot->prog, 1);
    slot->ep_ret += rew;
    slot->ep_len++;
    slot->ep_err += err;
    if (max_steps > 0 && slot->ep_len >= max_steps) done = 1;

    *reward_out = rew;
    *terminal_out = done ? 1.0f : 0.0f;

    if (stats_out) {
        stats_out->done = done;
        stats_out->err = slot->ep_err;
        if (done) {
            const tr_tick_player_t* pl = &slot->sim->players[0];
            stats_out->episode_return = slot->ep_ret;
            stats_out->episode_length = slot->ep_len;
            stats_out->milestone_mask = slot->prog.milestones;
            stats_out->milestones = __builtin_popcount(slot->prog.milestones);
            stats_out->wood = count_item_id(pl, 9);
            stats_out->stone = count_item_id(pl, 3);
            stats_out->ore = count_item_id(pl, 11) + count_item_id(pl, 699) +
                             count_item_id(pl, 12) + count_item_id(pl, 700);
            stats_out->bars = count_item_id(pl, 22) + count_item_id(pl, 704);
            stats_out->kills = slot->prog.kills;
        }
    }

    if (done) {
        lum_slot_reset(slot, obs_out);
    } else if (obs_out) {
        tr_prog_observe_actor(slot->sim, &slot->prog, obs_out);
        lum_encode_obs_tile_ids(obs_out);
    }
}

void lum_slot_render_snap_at(const lum_slot_t* slot, int32_t cam_tx, int32_t cam_ty,
                             lum_render_snap_t* out) {
    memset(out, 0, sizeof(*out));
    if (!slot || !slot->sim || !slot->ck) return;
    const tr_tick_sim_t* sim = slot->sim;
    const tr_world_t* w = &slot->ck->world;
    const tr_tick_player_t* pl = &sim->players[0];

    out->world_w = w->width;
    out->world_h = w->height;
    out->surface_ty = (int32_t)sim->world.world_surface;
    out->rock_ty = (int32_t)sim->world.rock_layer;
    out->world_seed = sim->world.world_id;
    out->player_x = pl->position.x + (float)pl->width * 0.5f;
    out->player_y = pl->position.y + (float)pl->height * 0.5f;
    out->player_dir = pl->direction >= 0 ? 1 : -1;
    out->item_anim = pl->item_animation;
    out->item_anim_max = pl->item_animation_max;
    out->life = pl->stat_life;
    out->life_max = pl->stat_life_max2 > 0 ? pl->stat_life_max2 : 100;
    out->selected_slot = pl->selected_item;
    for (int i = 0; i < 10; i++) {
        out->hotbar_type[i] = pl->inventory[i].type;
        out->hotbar_stack[i] = pl->inventory[i].stack;
    }
    out->milestone_mask = slot->prog.milestones;
    out->ticks = slot->prog.ticks;
    out->ep_len = slot->ep_len;
    out->ep_ret = slot->ep_ret;
    out->wood = count_item_id(pl, 9);
    out->stone = count_item_id(pl, 3);
    out->ore = count_item_id(pl, 11) + count_item_id(pl, 699) +
               count_item_id(pl, 12) + count_item_id(pl, 700);
    out->bars = count_item_id(pl, 22) + count_item_id(pl, 704);
    out->kills = slot->prog.kills;
    out->is_day = sim->world.day_time ? 1 : 0;
    out->day_time_frac = (float)(sim->world.time / (sim->world.day_time ? 54000.0 : 32400.0));
    out->aim_tx = sim->world.player_tile_target_x;
    out->aim_ty = sim->world.player_tile_target_y;

    int32_t cx = cam_tx;
    int32_t cy = cam_ty;
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx > w->width - LUM_RENDER_W) cx = w->width - LUM_RENDER_W;
    if (cy > w->height - LUM_RENDER_H) cy = w->height - LUM_RENDER_H;
    out->cam_tx = cx;
    out->cam_ty = cy;

    for (int y = 0; y < LUM_RENDER_H; y++) {
        int32_t ty = cy + y;
        for (int x = 0; x < LUM_RENDER_W; x++) {
            int32_t tx = cx + x;
            size_t id = tr_tile_id(w, tx, ty);
            uint32_t bits = w->state[id].bits;
            uint16_t tt = w->tile_type[id];
            uint8_t tf = 0;
            if (bits & TR_STATE_ACTIVE) tf |= LUM_TF_ACTIVE;
            if (bits & UINT32_C(0x01000000)) tf |= LUM_TF_HALF;
            if (tr_cq_tile_solid[tt % 693]) tf |= LUM_TF_SOLID;
            uint32_t slope = (bits >> 25) & 7u;
            if (slope > 4u) slope = 0u;
            tf |= (uint8_t)(slope << LUM_TF_SLOPE_SH);
            out->tile_type[y][x] = tt;
            out->wall_type[y][x] = w->wall_type[id];
            out->tile_flags[y][x] = tf;
            out->liquid_amt[y][x] = w->liquid[id].amount;
            out->liquid_type[y][x] = w->liquid[id].amount > 8
                ? (uint8_t)((w->liquid[id].flags & 3u) + 1u) : 0;
        }
    }

    int nn = 0;
    for (int i = 0; i < sim->npc_count && i < TR_TICK_SIM_NPC_CAP && nn < LUM_RENDER_MAX_NPCS; i++) {
        const tr_tick_npc_t* npc = &sim->npcs[i];
        if (!npc->active) continue;
        float nx = npc->position.x + (float)npc->width * 0.5f;
        float ny = npc->position.y + (float)npc->height * 0.5f;
        if (nx < (float)cx * 16.0f - 32.0f || nx > (float)(cx + LUM_RENDER_W) * 16.0f + 32.0f) continue;
        if (ny < (float)cy * 16.0f - 32.0f || ny > (float)(cy + LUM_RENDER_H) * 16.0f + 32.0f) continue;
        out->npc_x[nn] = nx;
        out->npc_y[nn] = ny;
        out->npc_friendly[nn] = npc->friendly ? 1 : 0;
        out->npc_boss[nn] = npc->boss ? 1 : 0;
        out->npc_type[nn] = npc->type;
        nn++;
    }
    out->num_npcs = nn;

    int ni = 0;
    for (int i = 0; i < sim->item_count && i < TR_TICK_SIM_ITEM_CAP && ni < LUM_RENDER_MAX_ITEMS; i++) {
        const tr_tick_item_t* it = &sim->items[i];
        if (!it->active || it->stack <= 0 || it->type <= 0) continue;
        float ix = it->position.x + (float)it->width * 0.5f;
        float iy = it->position.y + (float)it->height * 0.5f;
        if (ix < (float)cx * 16.0f - 16.0f || ix > (float)(cx + LUM_RENDER_W) * 16.0f + 16.0f) continue;
        if (iy < (float)cy * 16.0f - 16.0f || iy > (float)(cy + LUM_RENDER_H) * 16.0f + 16.0f) continue;
        out->item_x[ni] = ix;
        out->item_y[ni] = iy;
        out->item_type[ni] = it->type;
        ni++;
    }
    out->num_items = ni;

    int np = 0;
    for (int i = 0; i < sim->projectile_count && i < TR_TICK_SIM_PROJECTILE_CAP && np < LUM_RENDER_MAX_PROJS; i++) {
        const tr_tick_projectile_t* pr = &sim->projectiles[i];
        if (!pr->active) continue;
        float px_w = pr->position.x + (float)pr->width * 0.5f;
        float py_w = pr->position.y + (float)pr->height * 0.5f;
        if (px_w < (float)cx * 16.0f - 16.0f || px_w > (float)(cx + LUM_RENDER_W) * 16.0f + 16.0f) continue;
        if (py_w < (float)cy * 16.0f - 16.0f || py_w > (float)(cy + LUM_RENDER_H) * 16.0f + 16.0f) continue;
        out->proj_x[np] = px_w;
        out->proj_y[np] = py_w;
        np++;
    }
    out->num_projs = np;
}

void lum_slot_render_snap(const lum_slot_t* slot, lum_render_snap_t* out) {
    if (!slot || !slot->sim || !slot->ck) {
        memset(out, 0, sizeof(*out));
        return;
    }
    const tr_tick_player_t* pl = &slot->sim->players[0];
    int32_t cx = (int32_t)((pl->position.x + (float)pl->width * 0.5f) / 16.0f) - LUM_RENDER_W / 2;
    int32_t cy = (int32_t)((pl->position.y + (float)pl->height * 0.5f) / 16.0f) - LUM_RENDER_H / 2;
    lum_slot_render_snap_at(slot, cx, cy, out);
}
