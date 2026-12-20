#ifndef LUMINITE_PUFFER_SIM_API_H
#define LUMINITE_PUFFER_SIM_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LUM_PUF_OBS_SIZE 458
#define LUM_PUF_NUM_ATNS 6
#define LUM_PUF_ACT_SIZES {3, 3, 3, 16, 10, 13}

#define LUM_RENDER_W 64
#define LUM_RENDER_H 36
#define LUM_RENDER_MAX_NPCS 32
#define LUM_RENDER_MAX_PROJS 32
#define LUM_RENDER_MAX_ITEMS 48

/* lum_render_snap_t.tile_flags bit layout */
#define LUM_TF_ACTIVE   0x01u
#define LUM_TF_HALF     0x02u
#define LUM_TF_SOLID    0x04u
#define LUM_TF_SLOPE_SH 3u
#define LUM_TF_SLOPE_MK 0x38u

typedef struct lum_bank lum_bank_t;
typedef struct lum_slot lum_slot_t;

typedef struct {
    int done;
    int err;
    float episode_return;
    int episode_length;
    int milestones;
    int wood;
    int stone;
    int ore;
    int bars;
    int kills;
    uint32_t milestone_mask;
} lum_step_stats_t;

typedef struct {
    int32_t cam_tx;
    int32_t cam_ty;
    int32_t world_w;
    int32_t world_h;
    int32_t surface_ty;
    int32_t rock_ty;
    int32_t world_seed;
    float player_x;
    float player_y;
    int32_t player_dir;
    int32_t item_anim;
    int32_t item_anim_max;
    int32_t life;
    int32_t life_max;
    int32_t selected_slot;
    int32_t hotbar_type[10];
    int32_t hotbar_stack[10];
    uint32_t milestone_mask;
    int32_t ticks;
    int32_t ep_len;
    float ep_ret;
    int32_t wood;
    int32_t stone;
    int32_t ore;
    int32_t bars;
    int32_t kills;
    float day_time_frac;
    int32_t is_day;
    int32_t aim_tx;
    int32_t aim_ty;
    uint16_t tile_type[LUM_RENDER_H][LUM_RENDER_W];
    uint16_t wall_type[LUM_RENDER_H][LUM_RENDER_W];
    uint8_t tile_flags[LUM_RENDER_H][LUM_RENDER_W];
    uint8_t liquid_type[LUM_RENDER_H][LUM_RENDER_W];
    uint8_t liquid_amt[LUM_RENDER_H][LUM_RENDER_W];
    int32_t num_npcs;
    float npc_x[LUM_RENDER_MAX_NPCS];
    float npc_y[LUM_RENDER_MAX_NPCS];
    int32_t npc_friendly[LUM_RENDER_MAX_NPCS];
    int32_t npc_boss[LUM_RENDER_MAX_NPCS];
    int32_t npc_type[LUM_RENDER_MAX_NPCS];
    int32_t num_items;
    float item_x[LUM_RENDER_MAX_ITEMS];
    float item_y[LUM_RENDER_MAX_ITEMS];
    int32_t item_type[LUM_RENDER_MAX_ITEMS];
    int32_t num_projs;
    float proj_x[LUM_RENDER_MAX_PROJS];
    float proj_y[LUM_RENDER_MAX_PROJS];
} lum_render_snap_t;

lum_bank_t* lum_bank_create(int reset_pool_size, uint64_t base_seed,
                            int client_mode, int skip_light, int skip_dust,
                            int skip_dirty, int liquid_radius, int tile_updates);
void lum_bank_destroy(lum_bank_t* bank);

lum_slot_t* lum_slot_create(lum_bank_t* bank, int slot_id, uint64_t seed);
void lum_slot_destroy(lum_slot_t* slot);

void lum_slot_reset(lum_slot_t* slot, float* obs_out);
void lum_slot_step(lum_slot_t* slot, const float* actions,
                   int frame_skip, int max_steps, int stall_steps,
                   float* obs_out, float* reward_out, float* terminal_out,
                   lum_step_stats_t* stats_out);
void lum_slot_render_snap(const lum_slot_t* slot, lum_render_snap_t* out);
void lum_slot_render_snap_at(const lum_slot_t* slot, int32_t cam_tx, int32_t cam_ty,
                             lum_render_snap_t* out);

#ifdef __cplusplus
}
#endif

#endif /* LUMINITE_PUFFER_SIM_API_H */
