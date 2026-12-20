// ocean/terraria/terraria.cu - Custom CUDA encoder for Terraria (Luminite) in PufferLib 5.0.
// Follows ocean/craftax/craftax.cu: learned tile-material embedding over the
// 15x21 tile grid (315 cells, 16 discrete material classes) concatenated with
// the 143 scalar features and projected to hidden_size, with deterministic
// int64 fixed-point atomic scatter on backward. Included by src/ocean.cu.

static constexpr int LUM_GRID_CELLS  = 315;                    // 15x21 tile grid
static constexpr int LUM_NUM_SCALARS = OBS_SIZE - LUM_GRID_CELLS; // 143
static constexpr int LUM_TILE_VOCAB  = 16;
static constexpr int LUM_EMB_DIM     = 8;
static constexpr int LUM_MAP_EMB     = LUM_GRID_CELLS * LUM_EMB_DIM;  // 2520
static constexpr int LUM_CONCAT      = LUM_MAP_EMB + LUM_NUM_SCALARS; // 2663
static constexpr int LUM_EMBED_N     = LUM_TILE_VOCAB * LUM_EMB_DIM;  // 128

static_assert(OBS_SIZE == 458, "luminite encoder expects 458-float progression obs");

#define LUM_FXP 16777216.0f

// Map prog_env's continuous tile material codes into discrete IDs 0..15.
__device__ __forceinline__ int lum_tile_code_to_id(float v) {
    if (v < -0.60f) return 14; // lava (-0.80)
    if (v < -0.10f) return 13; // water/honey/shimmer (-0.40)
    if (v <  0.04f) return 0;  // air (0.00)
    if (v <  0.11f) return 1;  // foliage/torch (0.08)
    if (v <  0.20f) return 2;  // soft solid (0.15)
    if (v <  0.30f) return 3;  // platform (0.25)
    if (v <  0.40f) return 4;  // stone (0.35)
    if (v <  0.50f) return 5;  // tree trunk (0.45)
    if (v <  0.60f) return 6;  // chest/crystal/altar (0.55)
    if (v <  0.675f) return 7; // other metal ore (0.65)
    if (v <  0.725f) return 8; // iron/lead ore (0.70)
    if (v <  0.80f) return 9;  // work bench (0.75)
    if (v <  0.90f) return 10; // furnace (0.85)
    if (v <  0.975f) return 11;// anvil (0.95)
    return 12;                 // other solid / OOB (1.00)
}

__global__ void luminite_fxp_to_precision_kernel(
        precision_t* __restrict__ dst, const long long* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_float((float)((double)src[idx] * (1.0 / (double)LUM_FXP)));
    }
}

__global__ void luminite_embed_grid_kernel(
        precision_t* __restrict__ concat, const precision_t* __restrict__ obs,
        const precision_t* __restrict__ embed_w, int B, int obs_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * LUM_GRID_CELLS * LUM_EMB_DIM) return;
    int d = idx % LUM_EMB_DIM;
    int cell = (idx / LUM_EMB_DIM) % LUM_GRID_CELLS;
    int b = idx / (LUM_GRID_CELLS * LUM_EMB_DIM);
    float code = to_float(obs[(int64_t)b * obs_size + cell]);
    int row = lum_tile_code_to_id(code);
    concat[(int64_t)b * LUM_CONCAT + cell * LUM_EMB_DIM + d] =
        embed_w[row * LUM_EMB_DIM + d];
}

__global__ void luminite_copy_scalars_kernel(
        precision_t* __restrict__ concat, const precision_t* __restrict__ obs,
        int B, int obs_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * LUM_NUM_SCALARS) return;
    int j = idx % LUM_NUM_SCALARS;
    int b = idx / LUM_NUM_SCALARS;
    concat[(int64_t)b * LUM_CONCAT + LUM_MAP_EMB + j] =
        obs[(int64_t)b * obs_size + LUM_GRID_CELLS + j];
}

__global__ void luminite_embed_grid_backward_kernel(
        long long* __restrict__ embed_wgrad_i,
        const precision_t* __restrict__ grad_concat,
        const precision_t* __restrict__ obs, int B, int obs_size) {
    __shared__ long long acc[LUM_EMBED_N];
    for (int i = threadIdx.x; i < LUM_EMBED_N; i += blockDim.x) {
        acc[i] = 0;
    }
    __syncthreads();
    int total = B * LUM_GRID_CELLS * LUM_EMB_DIM;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
            idx += blockDim.x * gridDim.x) {
        int d = idx % LUM_EMB_DIM;
        int cell = (idx / LUM_EMB_DIM) % LUM_GRID_CELLS;
        int b = idx / (LUM_GRID_CELLS * LUM_EMB_DIM);
        int row = lum_tile_code_to_id(to_float(obs[(int64_t)b * obs_size + cell]));
        long long g = __float2ll_rn(to_float(grad_concat[
            (int64_t)b * LUM_CONCAT + cell * LUM_EMB_DIM + d]) * LUM_FXP);
        atomicAdd((unsigned long long*)&acc[row * LUM_EMB_DIM + d],
                  (unsigned long long)g);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < LUM_EMBED_N; i += blockDim.x) {
        if (acc[i] != 0) {
            atomicAdd((unsigned long long*)&embed_wgrad_i[i],
                      (unsigned long long)acc[i]);
        }
    }
}

struct LuminiteEncoderWeights {
    Prec embed_w, proj_w;
    int obs_size, hidden;
};

struct LuminiteEncoderActivations {
    Prec concat, out, saved_obs;
    Prec embed_wgrad, proj_wgrad;
    Long embed_wgrad_i;
};

static Prec luminite_encoder_forward(
        void* w, void* activations, Prec input, cudaStream_t stream) {
    LuminiteEncoderWeights* ew = (LuminiteEncoderWeights*)w;
    LuminiteEncoderActivations* a = (LuminiteEncoderActivations*)activations;
    int B = input.shape[0];
    a->saved_obs = input;

    luminite_embed_grid_kernel<<<grid_size(B * LUM_GRID_CELLS * LUM_EMB_DIM), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, input.data, ew->embed_w.data, B, ew->obs_size);
    luminite_copy_scalars_kernel<<<grid_size(B * LUM_NUM_SCALARS), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, input.data, B, ew->obs_size);

    puf_mm(&a->concat, &ew->proj_w, &a->out, stream);
    return a->out;
}

static void luminite_encoder_backward(
        void* w, void* activations, Prec grad, cudaStream_t stream) {
    LuminiteEncoderWeights* ew = (LuminiteEncoderWeights*)w;
    LuminiteEncoderActivations* a = (LuminiteEncoderActivations*)activations;
    int B = grad.shape[0];

    puf_mm_tn(&grad, &a->concat, &a->proj_wgrad, stream);
    Prec grad_concat = {.data = a->concat.data, .shape = {B, LUM_CONCAT}};
    puf_mm_nn(&grad, &ew->proj_w, &grad_concat, stream);

    cudaMemsetAsync(a->embed_wgrad_i.data, 0, LUM_EMBED_N * sizeof(long), stream);
    int blocks = (B * LUM_GRID_CELLS * LUM_EMB_DIM) / BLOCK_SIZE;
    if (blocks < 1) blocks = 1;
    if (blocks > 2048) blocks = 2048;
    luminite_embed_grid_backward_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        (long long*)a->embed_wgrad_i.data, grad_concat.data, a->saved_obs.data,
        B, ew->obs_size);
    luminite_fxp_to_precision_kernel<<<grid_size(LUM_EMBED_N), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, (long long*)a->embed_wgrad_i.data, LUM_EMBED_N);
}

static void luminite_encoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    LuminiteEncoderWeights* ew = (LuminiteEncoderWeights*)w;
    puf_normal_init(&ew->embed_w, 1.0f, (*seed)++, stream);
    Prec pw = {.data = ew->proj_w.data, .shape = {ew->hidden, LUM_CONCAT}};
    puf_kaiming_init(&pw, 1.0f, (*seed)++, stream);
}

static void luminite_encoder_reg_params(void* w, Allocator* alloc) {
    LuminiteEncoderWeights* ew = (LuminiteEncoderWeights*)w;
    ew->embed_w = {.shape = {LUM_TILE_VOCAB, LUM_EMB_DIM}};
    ew->proj_w  = {.shape = {ew->hidden, LUM_CONCAT}};
    alloc_register(alloc, &ew->embed_w);
    alloc_register(alloc, &ew->proj_w);
}

static void luminite_encoder_reg_train(
        void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    LuminiteEncoderWeights* ew = (LuminiteEncoderWeights*)w;
    LuminiteEncoderActivations* a = (LuminiteEncoderActivations*)activations;
    *a = {};
    a->concat = {.shape = {B_TT, LUM_CONCAT}};
    a->out    = {.shape = {B_TT, ew->hidden}};
    alloc_register(acts, &a->concat);
    alloc_register(acts, &a->out);
    a->embed_wgrad   = {.shape = {LUM_TILE_VOCAB, LUM_EMB_DIM}};
    a->embed_wgrad_i = {.shape = {LUM_TILE_VOCAB, LUM_EMB_DIM}};
    a->proj_wgrad    = {.shape = {ew->hidden, LUM_CONCAT}};
    alloc_register(grads, &a->embed_wgrad);
    alloc_register(acts, &a->embed_wgrad_i);
    alloc_register(grads, &a->proj_wgrad);
}

static void luminite_encoder_reg_rollout(
        void* w, void* activations, Allocator* alloc, int B) {
    LuminiteEncoderWeights* ew = (LuminiteEncoderWeights*)w;
    LuminiteEncoderActivations* a = (LuminiteEncoderActivations*)activations;
    *a = {};
    a->concat = {.shape = {B, LUM_CONCAT}};
    a->out    = {.shape = {B, ew->hidden}};
    alloc_register(alloc, &a->concat);
    alloc_register(alloc, &a->out);
}

static void* luminite_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    LuminiteEncoderWeights* ew =
        (LuminiteEncoderWeights*)calloc(1, sizeof(LuminiteEncoderWeights));
    ew->obs_size = e->in_dim;
    ew->hidden = e->out_dim;
    return ew;
}

static void create_terraria_encoder(Encoder* enc) {
    fprintf(stderr,
        "terraria: using tile-embedding encoder (obs=%d hidden=%d concat=%d)\n",
        enc->in_dim, enc->out_dim, LUM_CONCAT);
    *enc = Encoder{
        .forward = luminite_encoder_forward,
        .backward = luminite_encoder_backward,
        .init_weights = luminite_encoder_init_weights,
        .reg_params = luminite_encoder_reg_params,
        .reg_train = luminite_encoder_reg_train,
        .reg_rollout = luminite_encoder_reg_rollout,
        .create_weights = luminite_encoder_create_weights,
        .in_dim = enc->in_dim, .out_dim = enc->out_dim,
        .activation_size = sizeof(LuminiteEncoderActivations),
    };
}
