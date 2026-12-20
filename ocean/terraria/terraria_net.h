/* ocean/terraria/terraria_net.h - CPU forward net matching ocean/terraria/terraria.cu.
 * Mirrors ocean/craftax/craftax_net.h for ./build.sh terraria --cpu standalone eval/play.
 */
#pragma once

#define LUM_NET_GRID_CELLS  315
#define LUM_NET_NUM_SCALARS (OBS_SIZE - LUM_NET_GRID_CELLS)
#define LUM_NET_TILE_VOCAB  16
#define LUM_NET_EMB_DIM     8
#define LUM_NET_MAP_EMB     (LUM_NET_GRID_CELLS * LUM_NET_EMB_DIM)
#define LUM_NET_CONCAT      (LUM_NET_MAP_EMB + LUM_NET_NUM_SCALARS)
#define LUM_NET_ATN_TOTAL   (3 + 3 + 3 + 16 + 10 + 13)

typedef struct TerrariaNet {
    int num_agents;
    int hidden;
    int greedy;
    float* embed_w;
    float* concat;
    Linear* proj;
    Linear* decoder;
    MinGRU* mingru;
    Multidiscrete* multidiscrete;
} TerrariaNet;

static inline int puf_lum_align8(int n) { return (n + 7) & ~7; }

static inline int lum_cpu_tile_id(float v) {
    if (v < -0.60f) return 14;
    if (v < -0.10f) return 13;
    if (v <  0.04f) return 0;
    if (v <  0.11f) return 1;
    if (v <  0.20f) return 2;
    if (v <  0.30f) return 3;
    if (v <  0.40f) return 4;
    if (v <  0.50f) return 5;
    if (v <  0.60f) return 6;
    if (v <  0.675f) return 7;
    if (v <  0.725f) return 8;
    if (v <  0.80f) return 9;
    if (v <  0.90f) return 10;
    if (v <  0.975f) return 11;
    return 12;
}

static inline int terraria_weight_count(int hidden, int layers) {
    int n = 0;
    n = puf_lum_align8(n + LUM_NET_TILE_VOCAB * LUM_NET_EMB_DIM);
    n = puf_lum_align8(n + hidden * LUM_NET_CONCAT);
    n = puf_lum_align8(n + (LUM_NET_ATN_TOTAL + 1) * hidden);
    for (int l = 0; l < layers; l++) {
        n = puf_lum_align8(n + 3 * hidden * hidden);
    }
    return n;
}

static inline TerrariaNet* init_terraria_net(Weights* weights, int num_agents,
        int hidden, int layers) {
    TerrariaNet* net = (TerrariaNet*)calloc(1, sizeof(TerrariaNet));
    net->num_agents = num_agents;
    net->hidden = hidden;
    net->greedy = 0;
    net->embed_w = get_weights_aligned(weights, LUM_NET_TILE_VOCAB * LUM_NET_EMB_DIM);
    net->concat = (float*)calloc((size_t)num_agents * LUM_NET_CONCAT, sizeof(float));
    net->proj = make_linear(weights, num_agents, LUM_NET_CONCAT, hidden);
    net->decoder = make_linear(weights, num_agents, hidden, LUM_NET_ATN_TOTAL + 1);
    net->mingru = make_mingru(weights, num_agents, hidden, layers);
    int logit_sizes[6] = ACT_SIZES;
    net->multidiscrete = make_multidiscrete(num_agents, logit_sizes, 6);
    return net;
}

static inline void forward_terraria(TerrariaNet* net, const float* observations,
        float* terminals, float* actions, const unsigned char* mask) {
    mingru_zero_term(net->mingru, terminals);
    int B = net->num_agents;
    for (int b = 0; b < B; b++) {
        const float* obs = observations + (size_t)b * OBS_SIZE;
        float* concat = net->concat + (size_t)b * LUM_NET_CONCAT;
        for (int cell = 0; cell < LUM_NET_GRID_CELLS; cell++) {
            int row = lum_cpu_tile_id(obs[cell]);
            memcpy(concat + cell * LUM_NET_EMB_DIM,
                   net->embed_w + row * LUM_NET_EMB_DIM,
                   LUM_NET_EMB_DIM * sizeof(float));
        }
        memcpy(concat + LUM_NET_MAP_EMB, obs + LUM_NET_GRID_CELLS,
               LUM_NET_NUM_SCALARS * sizeof(float));
    }
    linear(net->proj, net->concat);
    mingru(net->mingru, net->proj->output);
    linear(net->decoder, net->mingru->output);
    multidiscrete(net->multidiscrete, net->decoder->output, actions, net->greedy, mask);
}

static inline float terraria_value(TerrariaNet* net, int agent) {
    return net->decoder->output[agent * (LUM_NET_ATN_TOTAL + 1) + LUM_NET_ATN_TOTAL];
}
