#include "osrs_entity_kernels.cu"
#include <mma.h>

static constexpr float OSRS_WORLD_BYTE_SCALE = 1.0f / 256.0f;

static __device__ __forceinline__ int osrs_world_obs_u8(precision_t v) { return (int)to_float(v); }
static __device__ __forceinline__ float osrs_world_obs_f(precision_t v) { return to_float(v); }

struct OsrsWorldTypeTable {
    const float* rows;
    int num_rows;
    int num_cols;
};

/* Record: id lo, id hi, record_bytes - 2 scalar bytes. Table row 0 = empty slot, all zero.
 * One l2 block per record (slot k stays slot k). */
struct OsrsWorldBranchDescriptor {
    int obs_start;
    int num_records;
    int record_bytes;
    const OsrsWorldTypeTable* table;
};

/* Obs layout: num_scalars bytes from offset 0, then the record branches. */
struct OsrsWorldEncoderDescriptor {
    int num_scalars;
    const OsrsWorldBranchDescriptor* branches;
    int num_branches;
};

struct OsrsWorldBranchWeights {
    Prec l1_w;
    precision_t* table;
    int slot_off;
};

struct OsrsWorldEncoderWeights {
    Prec global_w;
    Prec l2_w;
    const OsrsWorldEncoderDescriptor* descriptor;
    int obs_size;
    int hidden;
    int total_slots;
    size_t fwd_smem;
};

struct OsrsWorldBranchActivations {
    Prec z1;
    Float l1_partials;
    Prec l1_wgrad;
};

struct OsrsWorldEncoderActivations {
    Prec obs;  /* forward input, read again by backward */
    Prec out;
    Prec scalars;
    Prec h1_all;
    Prec grad_h1_all;
    Prec global_wgrad;
    Prec l2_wgrad;
    Int branch_active;
};

static OsrsWorldBranchWeights* osrs_world_branch_weights(OsrsWorldEncoderWeights* weights) {
    return (OsrsWorldBranchWeights*)(weights + 1);
}

static OsrsWorldBranchActivations* osrs_world_branch_activations(
    OsrsWorldEncoderActivations* activations
) {
    return (OsrsWorldBranchActivations*)(activations + 1);
}

static int osrs_world_branch_features(const OsrsWorldBranchDescriptor* branch) {
    return 1 + branch->table->num_cols + branch->record_bytes - 2;
}

/* l1 runs on tiles of OSRS_WORLD_TILE records, 16 per warp. Features are built in shared memory, never in global:
 * K padded to 16 with zeros, rows strided by K + 8 elements. l1 wgrad partials cover OSRS_WORLD_WGRAD_CHUNK records. */
static constexpr int OSRS_WORLD_TILE = 64;
static constexpr int OSRS_WORLD_FWD_THREADS = 128;
static constexpr int OSRS_WORLD_TILE_THREADS = 256;
static constexpr int OSRS_WORLD_WGRAD_CHUNK = 256;
static constexpr int OSRS_WORLD_MAX_KPAD = 16 * (OSRS_WORLD_TILE_THREADS / 32);

static __host__ __device__ int osrs_world_kpad(int features) {
    return (features + 15) & ~15;
}

static int osrs_world_wgrad_chunks(const OsrsWorldBranchDescriptor* branch, int B) {
    return (B * branch->num_records + OSRS_WORLD_WGRAD_CHUNK - 1) / OSRS_WORLD_WGRAD_CHUNK;
}

/* The branch geometry the record kernels read. */
struct OsrsWorldRecords {
    const precision_t* obs;
    const precision_t* table;
    int rows;
    int obs_size;
    int obs_start;
    int num_records;
    int record_bytes;
    int table_rows;
    int table_cols;
    int features;
    int slot_off;
    int total_slots;
};

static OsrsWorldRecords osrs_world_records(OsrsWorldEncoderWeights* ew, int i, const precision_t* obs, int B) {
    const OsrsWorldBranchDescriptor* branch = &ew->descriptor->branches[i];
    OsrsWorldBranchWeights* bw = &osrs_world_branch_weights(ew)[i];
    return {obs, bw->table, B * branch->num_records, ew->obs_size, branch->obs_start,
        branch->num_records, branch->record_bytes, branch->table->num_rows, branch->table->num_cols,
        osrs_world_branch_features(branch), bw->slot_off, ew->total_slots};
}

/* Per tile record: type code (-1 past rows, -2 all-zero empty slot), obs offset, and contiguous h1_all row offset. */
struct OsrsWorldTileRows {
    int code[OSRS_WORLD_TILE];
    int src[OSRS_WORLD_TILE];
    int64_t h1_off[OSRS_WORLD_TILE];
};

/* Load tile metadata; returns non-zero if any record in the tile has a non-zero byte. Ends with a block barrier. */
__device__ __forceinline__ int osrs_world_load_tile_rows(
    OsrsWorldTileRows* tr, const OsrsWorldRecords& r, int row0, int n
) {
    int active = 0;
    for (int t = threadIdx.x; t < OSRS_WORLD_TILE; t += blockDim.x) {
        if (t < n) {
            int row = row0 + t;
            int b = row / r.num_records;
            int k = row - b * r.num_records;
            int src = b * r.obs_size + r.obs_start + k * r.record_bytes;
            int code = osrs_world_obs_u8(r.obs[src]) + 256 * osrs_world_obs_u8(r.obs[src + 1]);
            assert(code < r.table_rows);
            int nz = code != 0;
            for (int j = 2; j < r.record_bytes; j++) {
                nz |= osrs_world_obs_u8(r.obs[src + j]) != 0;
            }
            tr->code[t] = nz ? code : -2;
            tr->src[t] = src;
            tr->h1_off[t] = (int64_t)b * r.total_slots + r.slot_off + k * OSRS_ENTITY_BOTTLENECK;
            active |= nz;
        } else {
            tr->code[t] = -1;
            tr->src[t] = 0;
            tr->h1_off[t] = 0;
        }
    }
    return __syncthreads_or(active);
}

/* Pack the immutable presence bit with the type features. The padded stride
 * belongs to the table, not a branch: NPC and Slayer share it but differ in K. */
static void osrs_world_pack_table(precision_t* dst, const OsrsWorldTypeTable* table) {
    int stride = osrs_world_kpad(1 + table->num_cols);
    for (int code = 0; code < table->num_rows; code++) {
        precision_t* row = dst + (size_t)code * stride;
        row[0] = from_float(code != 0 ? 1.0f : 0.0f);
        for (int c = 0; c < table->num_cols; c++)
            row[1 + c] = from_float(table->rows[(size_t)code * table->num_cols + c]);
        for (int f = 1 + table->num_cols; f < stride; f++) row[f] = from_float(0.0f);
    }
}

/* Two rows per warp. x starts on a 32-byte boundary, ld is a multiple of
 * eight elements, and each table row is padded to a multiple of sixteen. */
__device__ __forceinline__ void osrs_world_stage_static(
    precision_t* x, int ld, int start, int count, int lane, const OsrsWorldTileRows* tr, const OsrsWorldRecords& r
) {
    constexpr int width = 16 / sizeof(precision_t);
    int kp = osrs_world_kpad(r.features);
    int stride = osrs_world_kpad(1 + r.table_cols);
    for (int t = start + (lane >> 4); t < start + count; t += 2) {
        int code = tr->code[t];
        for (int f = (lane & 15) * width; f < kp; f += 16 * width) {
            uint4 v = {};
            if (code > 0 && f < stride)
                v = *(const uint4*)(r.table + (int64_t)code * stride + f);
            *(uint4*)(x + t * ld + f) = v;
        }
    }
}

__device__ __forceinline__ void osrs_world_stage_dynamic(
    precision_t* x, int ld, int start, int count, int lane, const OsrsWorldTileRows* tr, const OsrsWorldRecords& r
) {
    for (int t = start + (lane >> 4); t < start + count; t += 2) {
        if (tr->code[t] < 0) continue;
        for (int j = lane & 15; j < r.record_bytes - 2; j += 16)
            x[t * ld + 1 + r.table_cols + j] = from_float(
                osrs_world_obs_f(r.obs[(int64_t)tr->src[t] + 2 + j]) * OSRS_WORLD_BYTE_SCALE);
    }
}

template<int Threads>
__device__ __forceinline__ void osrs_world_stage_x(
    precision_t* x, int ld, const OsrsWorldTileRows* tr, const OsrsWorldRecords& r
) {
    constexpr int count = OSRS_WORLD_TILE / (Threads / 32);
    static_assert(count % 2 == 0 && count * (Threads / 32) == OSRS_WORLD_TILE);
    int start = (threadIdx.x >> 5) * count;
    int lane = threadIdx.x & 31;
    osrs_world_stage_static(x, ld, start, count, lane, tr, r);
    __syncwarp(); // Overlay dynamic bytes only after static stores to the same words.
    osrs_world_stage_dynamic(x, ld, start, count, lane, tr, r);
}

__global__ void osrs_world_gather_scalars(
    precision_t* __restrict__ scalars,
    const precision_t* __restrict__ obs,
    int B,
    int obs_size,
    int num_scalars
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * num_scalars) return;
    int b = idx / num_scalars;
    int s = idx - b * num_scalars;
    scalars[idx] = from_float(
        osrs_world_obs_f(obs[(int64_t)b * obs_size + s]) * OSRS_WORLD_BYTE_SCALE);
}

static size_t osrs_world_fwd_smem(int features) {
    int ld = osrs_world_kpad(features) + 8;
    return sizeof(precision_t) * (OSRS_WORLD_TILE + OSRS_ENTITY_BOTTLENECK) * ld
        + sizeof(float) * OSRS_WORLD_TILE * OSRS_ENTITY_BOTTLENECK;
}

static constexpr int OSRS_WORLD_MAX_BRANCHES = 16;

struct OsrsWorldFwdBranch {
    const precision_t* l1_w;
    const precision_t* table;
    precision_t* z1;
    int tile_start;
    int tile_end;
    int rows;
    int obs_start;
    int num_records;
    int record_bytes;
    int table_rows;
    int table_cols;
    int features;
    int slot_off;
};

struct OsrsWorldFwdBatch {
    const precision_t* obs;
    precision_t* h1_all;
    int* branch_active;
    int obs_size;
    int total_slots;
    int num_branches;
    OsrsWorldFwdBranch b[OSRS_WORLD_MAX_BRANCHES];
};

/* Fused l1 forward across all branches: h1_all is pre-zeroed so empty tiles and dead warps return with zero writes. */
__global__ void osrs_world_l1_fwd(OsrsWorldFwdBatch batch) {
    static_assert(OSRS_WORLD_FWD_THREADS == (OSRS_WORLD_TILE / 16) * 32, "one warp per 16-row tile slice");
    extern __shared__ __align__(32) unsigned char osrs_world_shared[];
    __shared__ OsrsWorldTileRows tr;
    int bid = (int)blockIdx.x;
    int bi = 0;
    while (bi + 1 < batch.num_branches && bid >= batch.b[bi].tile_end) bi++;
    const OsrsWorldFwdBranch& br = batch.b[bi];
    OsrsWorldRecords r = {batch.obs, br.table, br.rows, batch.obs_size, br.obs_start,
        br.num_records, br.record_bytes, br.table_rows, br.table_cols, br.features,
        br.slot_off, batch.total_slots};
    int row0 = (bid - br.tile_start) * OSRS_WORLD_TILE;
    int n = min(OSRS_WORLD_TILE, r.rows - row0);
    if (!osrs_world_load_tile_rows(&tr, r, row0, n)) return;
    if (batch.branch_active && threadIdx.x == 0 && !batch.branch_active[bi]) {
        atomicOr(batch.branch_active + bi, 1);
    }
    int kp = osrs_world_kpad(r.features);
    int ld = kp + 8;
    precision_t* x = (precision_t*)osrs_world_shared;
    precision_t* w = x + OSRS_WORLD_TILE * ld;
    float* z = (float*)(w + OSRS_ENTITY_BOTTLENECK * ld);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int j = warp; j < OSRS_ENTITY_BOTTLENECK; j += blockDim.x >> 5) {
        for (int f = lane; f < kp; f += 32)
            w[j * ld + f] = f < r.features ? br.l1_w[j * r.features + f] : from_float(0.0f);
    }
    if constexpr (USE_BF16) {
        __syncthreads();
        unsigned active_mask = __ballot_sync(0xffffffffu, lane < 16 && tr.code[warp * 16 + lane] >= 0);
        if (!active_mask) return;
        osrs_world_stage_x<OSRS_WORLD_FWD_THREADS>(x, ld, &tr, r);
        __syncwarp();
        using namespace nvcuda;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < kp; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, (const __nv_bfloat16*)x + warp * 16 * ld + k, ld);
            wmma::load_matrix_sync(fb, (const __nv_bfloat16*)w + k, ld);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(z + warp * 16 * OSRS_ENTITY_BOTTLENECK, acc, OSRS_ENTITY_BOTTLENECK, wmma::mem_row_major);
        __syncwarp();
        // Each half warp owns one 16-wide record. Empty rows stay pre-zeroed.
        int d = lane & 15;
        for (int ri = lane >> 4; ri < 16; ri += 2) {
            if (!((active_mask >> ri) & 1u)) continue;
            int t = warp * 16 + ri;
            precision_t zi = from_float(z[t * OSRS_ENTITY_BOTTLENECK + d]);
            if (br.z1) br.z1[(int64_t)(row0 + t) * OSRS_ENTITY_BOTTLENECK + d] = zi;
            batch.h1_all[tr.h1_off[t] + d] = from_float(osrs_entity_gelu_fwd(to_float(zi)));
        }
    } else {
        osrs_world_stage_x<OSRS_WORLD_FWD_THREADS>(x, ld, &tr, r);
        __syncthreads();
        for (int i = threadIdx.x; i < OSRS_WORLD_TILE * OSRS_ENTITY_BOTTLENECK; i += blockDim.x) {
            int t = i / OSRS_ENTITY_BOTTLENECK;
            if (tr.code[t] < 0) continue;
            int j = i - t * OSRS_ENTITY_BOTTLENECK;
            float sum = 0.0f;
            for (int f = 0; f < kp; f++) {
                sum += to_float(x[t * ld + f]) * to_float(w[j * ld + f]);
            }
            z[i] = sum;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < n * OSRS_ENTITY_BOTTLENECK; i += blockDim.x) {
            int t = i / OSRS_ENTITY_BOTTLENECK;
            if (tr.code[t] < 0) continue;
            int d = i - t * OSRS_ENTITY_BOTTLENECK;
            precision_t zi = from_float(z[i]);
            if (br.z1) br.z1[(int64_t)(row0 + t) * OSRS_ENTITY_BOTTLENECK + d] = zi;
            batch.h1_all[tr.h1_off[t] + d] = from_float(osrs_entity_gelu_fwd(to_float(zi)));
        }
    }
}

static size_t osrs_world_wgrad_smem(int features) {
    int ld = osrs_world_kpad(features) + 8;
    return sizeof(precision_t) * OSRS_WORLD_TILE * (ld + OSRS_ENTITY_BOTTLENECK);
}

/* partials[chunk] (bottleneck, kpad) = sum over the chunk's records of grad_z1 (x) features, grad_z1 = grad_h1 gelu'(z1).
 * Reads grad_h1 directly from contiguous grad_h1_all. */
__global__ void osrs_world_l1_wgrad_partials(
    float* __restrict__ partials,
    const precision_t* __restrict__ grad_h1_all,
    const precision_t* __restrict__ z1,
    const int* __restrict__ branch_active,
    OsrsWorldRecords r
) {
    if (!*branch_active) return;
    extern __shared__ __align__(32) unsigned char osrs_world_shared[];
    __shared__ OsrsWorldTileRows tr;
    constexpr int MAX_BLOCKS = 1;
    int kp = osrs_world_kpad(r.features);
    int ld = kp + 8;
    precision_t* x = (precision_t*)osrs_world_shared;
    precision_t* g = x + OSRS_WORLD_TILE * ld;
    int warps = blockDim.x >> 5;
    int warp = threadIdx.x >> 5;
    int chunk0 = blockIdx.x * OSRS_WORLD_WGRAD_CHUNK;
    int chunk_end = min(chunk0 + OSRS_WORLD_WGRAD_CHUNK, r.rows);
    float* out = partials + (int64_t)blockIdx.x * OSRS_ENTITY_BOTTLENECK * kp;
    assert(kp <= 16 * warps * MAX_BLOCKS);
    int chunk_any = 0;
    if constexpr (USE_BF16) {
        using namespace nvcuda;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MAX_BLOCKS];
        for (int c = 0; c < MAX_BLOCKS; c++) wmma::fill_fragment(acc[c], 0.0f);
        for (int tile0 = chunk0; tile0 < chunk_end; tile0 += OSRS_WORLD_TILE) {
            int n = min(OSRS_WORLD_TILE, chunk_end - tile0);
            __syncthreads();
            if (!osrs_world_load_tile_rows(&tr, r, tile0, n)) continue;
            chunk_any = 1;
            for (int i = threadIdx.x; i < OSRS_WORLD_TILE * OSRS_ENTITY_BOTTLENECK; i += blockDim.x) {
                int t = i / OSRS_ENTITY_BOTTLENECK;
                int d = i - t * OSRS_ENTITY_BOTTLENECK;
                g[i] = tr.code[t] >= 0
                    ? from_float(to_float(grad_h1_all[tr.h1_off[t] + d])
                        * osrs_entity_gelu_grad(to_float(z1[(int64_t)(tile0 + t) * OSRS_ENTITY_BOTTLENECK + d])))
                    : from_float(0.0f);
            }
            osrs_world_stage_x<OSRS_WORLD_TILE_THREADS>(x, ld, &tr, r);
            __syncthreads();
            for (int c = 0; c < MAX_BLOCKS; c++) {
                int nb = warp + c * warps;
                if (nb * 16 >= kp) break;
                for (int k = 0; k < OSRS_WORLD_TILE; k += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
                    wmma::load_matrix_sync(fa, (const __nv_bfloat16*)g + k * OSRS_ENTITY_BOTTLENECK, OSRS_ENTITY_BOTTLENECK);
                    wmma::load_matrix_sync(fb, (const __nv_bfloat16*)x + k * ld + nb * 16, ld);
                    wmma::mma_sync(acc[c], fa, fb, acc[c]);
                }
            }
        }
        if (!chunk_any) {
            for (int i = threadIdx.x; i < OSRS_ENTITY_BOTTLENECK * kp; i += blockDim.x) out[i] = 0.0f;
            return;
        }
        __syncthreads();
        float* sums = (float*)osrs_world_shared;
        for (int c = 0; c < MAX_BLOCKS; c++) {
            int nb = warp + c * warps;
            if (nb * 16 >= kp) break;
            wmma::store_matrix_sync(sums + nb * 16, acc[c], kp, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < OSRS_ENTITY_BOTTLENECK * kp; i += blockDim.x) {
            out[i] = sums[i];
        }
    } else {
        float acc[OSRS_ENTITY_BOTTLENECK] = {};
        int f = threadIdx.x;
        for (int tile0 = chunk0; tile0 < chunk_end; tile0 += OSRS_WORLD_TILE) {
            int n = min(OSRS_WORLD_TILE, chunk_end - tile0);
            __syncthreads();
            if (!osrs_world_load_tile_rows(&tr, r, tile0, n)) continue;
            for (int i = threadIdx.x; i < OSRS_WORLD_TILE * OSRS_ENTITY_BOTTLENECK; i += blockDim.x) {
                int t = i / OSRS_ENTITY_BOTTLENECK;
                int d = i - t * OSRS_ENTITY_BOTTLENECK;
                g[i] = tr.code[t] >= 0
                    ? from_float(to_float(grad_h1_all[tr.h1_off[t] + d])
                        * osrs_entity_gelu_grad(to_float(z1[(int64_t)(tile0 + t) * OSRS_ENTITY_BOTTLENECK + d])))
                    : from_float(0.0f);
            }
            osrs_world_stage_x<OSRS_WORLD_TILE_THREADS>(x, ld, &tr, r);
            __syncthreads();
            for (int t = 0; f < kp && t < n; t++) {
                if (tr.code[t] < 0) continue;
                float xv = to_float(x[t * ld + f]);
                for (int j = 0; j < OSRS_ENTITY_BOTTLENECK; j++) {
                    acc[j] += to_float(g[t * OSRS_ENTITY_BOTTLENECK + j]) * xv;
                }
            }
        }
        for (int j = 0; f < kp && j < OSRS_ENTITY_BOTTLENECK; j++) {
            out[j * kp + f] = acc[j];
        }
    }
}

struct OsrsWorldSumBranch {
    precision_t* wgrad;
    const float* partials;
    int chunks;
    int features;
};

struct OsrsWorldSumBatch {
    OsrsWorldSumBranch b[OSRS_WORLD_MAX_BRANCHES];
};

/* Run the independent branches together. Unroll the loads, not the reduction:
 * one thread still adds every chunk for its element in ascending order. */
__global__ void osrs_world_l1_wgrad_sum(OsrsWorldSumBatch batch, const int* __restrict__ branch_active) {
    const OsrsWorldSumBranch& br = batch.b[blockIdx.y];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kp = osrs_world_kpad(br.features);
    int stride = OSRS_ENTITY_BOTTLENECK * kp;
    if (idx >= stride) return;
    int j = idx / kp;
    int f = idx - j * kp;
    if (f >= br.features) return;
    float total = 0.0f;
    if (branch_active[blockIdx.y]) {
#pragma unroll 16
        for (int c = 0; c < br.chunks; c++)
            total = __fadd_rn(total, br.partials[(int64_t)c * stride + idx]);
    }
    br.wgrad[j * br.features + f] = from_float(total);
}

static Prec osrs_world_encoder_forward(
    void* weights,
    void* activations,
    Prec input,
    cudaStream_t stream
) {
    OsrsWorldEncoderWeights* ew = (OsrsWorldEncoderWeights*)weights;
    OsrsWorldEncoderActivations* a = (OsrsWorldEncoderActivations*)activations;
    const OsrsWorldEncoderDescriptor* d = ew->descriptor;
    int B = input.shape[0];
    a->obs = input;
    osrs_world_gather_scalars<<<grid_size(B * d->num_scalars), BLOCK_SIZE, 0, stream>>>(
        a->scalars.data, input.data, B, ew->obs_size, d->num_scalars);
    Prec scalars = {.data = a->scalars.data, .shape = {B, d->num_scalars}};
    Prec out = {.data = a->out.data, .shape = {B, ew->hidden}};
    puf_mm(&scalars, &ew->global_w, &out, stream);
    cudaMemsetAsync(a->h1_all.data, 0,
        (size_t)B * ew->total_slots * sizeof(precision_t), stream);
    if (a->branch_active.data) {
        cudaMemsetAsync(a->branch_active.data, 0,
            (size_t)d->num_branches * sizeof(int), stream);
    }
    OsrsWorldFwdBatch batch = {};
    batch.obs = input.data;
    batch.h1_all = a->h1_all.data;
    batch.branch_active = a->branch_active.data;
    batch.obs_size = ew->obs_size;
    batch.total_slots = ew->total_slots;
    batch.num_branches = d->num_branches;
    int total_tiles = 0;
    for (int i = 0; i < d->num_branches; i++) {
        const OsrsWorldBranchDescriptor* branch = &d->branches[i];
        OsrsWorldBranchWeights* bw = &osrs_world_branch_weights(ew)[i];
        OsrsWorldBranchActivations* ba = &osrs_world_branch_activations(a)[i];
        int rows = B * branch->num_records;
        int tiles = (rows + OSRS_WORLD_TILE - 1) / OSRS_WORLD_TILE;
        batch.b[i] = {bw->l1_w.data, bw->table, ba->z1.data, total_tiles, total_tiles + tiles,
            rows, branch->obs_start, branch->num_records, branch->record_bytes,
            branch->table->num_rows, branch->table->num_cols,
            osrs_world_branch_features(branch), bw->slot_off};
        total_tiles += tiles;
    }
    if (total_tiles > 0) {
        osrs_world_l1_fwd<<<total_tiles, OSRS_WORLD_FWD_THREADS, ew->fwd_smem, stream>>>(batch);
    }
    Prec h1_all = {.data = a->h1_all.data, .shape = {B, ew->total_slots}};
    puf_mm(&h1_all, &ew->l2_w, &out, stream, 1.0f, 1.0f);
    return out;
}

static void osrs_world_encoder_backward(
    void* weights,
    void* activations,
    Prec grad,
    cudaStream_t stream
) {
    OsrsWorldEncoderWeights* ew = (OsrsWorldEncoderWeights*)weights;
    OsrsWorldEncoderActivations* a = (OsrsWorldEncoderActivations*)activations;
    const OsrsWorldEncoderDescriptor* d = ew->descriptor;
    int B = grad.shape[0];
    Prec scalars = {.data = a->scalars.data, .shape = {B, d->num_scalars}};
    Prec h1_all = {.data = a->h1_all.data, .shape = {B, ew->total_slots}};
    Prec grad_h1_all = {.data = a->grad_h1_all.data, .shape = {B, ew->total_slots}};
    puf_mm_tn_async_after(&grad, &scalars, &a->global_wgrad, stream);
    puf_mm_tn(&grad, &h1_all, &a->l2_wgrad, g_dw_stream);
    puf_mm_nn(&grad, &ew->l2_w, &grad_h1_all, stream);
    OsrsWorldSumBatch batch = {};
    int max_kp = 0;
    for (int i = 0; i < d->num_branches; i++) {
        const OsrsWorldBranchDescriptor* branch = &d->branches[i];
        OsrsWorldBranchActivations* ba = &osrs_world_branch_activations(a)[i];
        OsrsWorldRecords r = osrs_world_records(ew, i, a->obs.data, B);
        int chunks = osrs_world_wgrad_chunks(branch, B);
        osrs_world_l1_wgrad_partials<<<chunks, OSRS_WORLD_TILE_THREADS, osrs_world_wgrad_smem(r.features), stream>>>(
            ba->l1_partials.data, a->grad_h1_all.data, ba->z1.data, a->branch_active.data + i, r);
        batch.b[i] = {ba->l1_wgrad.data, ba->l1_partials.data, chunks, r.features};
        int kp = osrs_world_kpad(r.features);
        if (kp > max_kp) max_kp = kp;
    }
    if (max_kp) {
        constexpr int threads = 32;
        dim3 grid(OSRS_ENTITY_BOTTLENECK * max_kp / threads, d->num_branches);
        osrs_world_l1_wgrad_sum<<<grid, threads, 0, stream>>>(batch, a->branch_active.data);
    }
    puf_dw_join(stream);
}

static void osrs_world_encoder_init_weights(void* weights, uint64_t* seed, cudaStream_t stream) {
    OsrsWorldEncoderWeights* ew = (OsrsWorldEncoderWeights*)weights;
    puf_kaiming_init(&ew->global_w, sqrtf(2.0f), (*seed)++, stream);
    puf_kaiming_init(&ew->l2_w, sqrtf(2.0f), (*seed)++, stream);
    for (int i = 0; i < ew->descriptor->num_branches; i++) {
        OsrsWorldBranchWeights* bw = &osrs_world_branch_weights(ew)[i];
        puf_kaiming_init(&bw->l1_w, sqrtf(2.0f), (*seed)++, stream);
    }
}

static void osrs_world_encoder_reg_params(void* weights, Allocator* allocator) {
    OsrsWorldEncoderWeights* ew = (OsrsWorldEncoderWeights*)weights;
    ew->global_w = {.shape = {ew->hidden, ew->descriptor->num_scalars}};
    ew->l2_w = {.shape = {ew->hidden, ew->total_slots}};
    alloc_register(allocator, &ew->global_w);
    alloc_register(allocator, &ew->l2_w);
    for (int i = 0; i < ew->descriptor->num_branches; i++) {
        const OsrsWorldBranchDescriptor* branch = &ew->descriptor->branches[i];
        OsrsWorldBranchWeights* bw = &osrs_world_branch_weights(ew)[i];
        bw->l1_w = {.shape = {OSRS_ENTITY_BOTTLENECK, osrs_world_branch_features(branch)}};
        alloc_register(allocator, &bw->l1_w);
    }
}

static void osrs_world_register_branch(
    const OsrsWorldBranchDescriptor* branch,
    OsrsWorldBranchActivations* ba,
    Allocator* acts,
    Allocator* grads,
    int B
) {
    *ba = {};
    if (!grads) return;
    int rows = B * branch->num_records;
    int features = osrs_world_branch_features(branch);
    ba->z1 = {.shape = {rows, OSRS_ENTITY_BOTTLENECK}};
    ba->l1_partials = {.shape = {osrs_world_wgrad_chunks(branch, B), OSRS_ENTITY_BOTTLENECK * osrs_world_kpad(features)}};
    alloc_register(acts, &ba->z1);
    alloc_register(acts, &ba->l1_partials);
    ba->l1_wgrad = {.shape = {OSRS_ENTITY_BOTTLENECK, features}};
}

static void osrs_world_register(
    OsrsWorldEncoderWeights* ew,
    OsrsWorldEncoderActivations* a,
    Allocator* acts,
    Allocator* grads,
    int B
) {
    const OsrsWorldEncoderDescriptor* d = ew->descriptor;
    int H = ew->hidden;
    *a = {};
    a->out = {.shape = {B, H}};
    a->scalars = {.shape = {B, d->num_scalars}};
    a->h1_all = {.shape = {B, ew->total_slots}};
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->scalars);
    alloc_register(acts, &a->h1_all);
    if (grads) {
        a->grad_h1_all = {.shape = {B, ew->total_slots}};
        a->branch_active = {.shape = {(d->num_branches + 63) & ~63}};
        alloc_register(acts, &a->grad_h1_all);
        alloc_register(acts, &a->branch_active);
    }
    for (int i = 0; i < d->num_branches; i++)
        osrs_world_register_branch(&d->branches[i],
            &osrs_world_branch_activations(a)[i], acts, grads, B);
    if (!grads) return;
    a->global_wgrad = {.shape = {H, d->num_scalars}};
    a->l2_wgrad = {.shape = {H, ew->total_slots}};
    alloc_register(grads, &a->global_wgrad);
    alloc_register(grads, &a->l2_wgrad);
    for (int i = 0; i < d->num_branches; i++) {
        OsrsWorldBranchActivations* ba = &osrs_world_branch_activations(a)[i];
        alloc_register(grads, &ba->l1_wgrad);
    }
}

static void osrs_world_encoder_reg_train(
    void* weights, void* activations, Allocator* acts, Allocator* grads, int B
) {
    osrs_world_register((OsrsWorldEncoderWeights*)weights,
        (OsrsWorldEncoderActivations*)activations, acts, grads, B);
}

static void osrs_world_encoder_reg_rollout(
    void* weights, void* activations, Allocator* allocator, int B
) {
    osrs_world_register((OsrsWorldEncoderWeights*)weights,
        (OsrsWorldEncoderActivations*)activations, allocator, NULL, B);
}

template <const OsrsWorldEncoderDescriptor* descriptor>
static void* osrs_world_encoder_create_weights(void* self) {
    Encoder* encoder = (Encoder*)self;
    OsrsWorldEncoderWeights* ew = (OsrsWorldEncoderWeights*)calloc(1,
        sizeof(OsrsWorldEncoderWeights)
            + (size_t)descriptor->num_branches * sizeof(OsrsWorldBranchWeights));
    ew->descriptor = descriptor;
    ew->obs_size = encoder->in_dim;
    ew->hidden = encoder->out_dim;
    // Upstream saves total_elems, not allocator gaps. Keep all tensors
    // 16-byte aligned in both BF16 and float builds.
    if (ew->hidden <= 0 || ew->hidden % 8) {
        fprintf(stderr, "osrs_world: hidden_size must be a positive multiple of 8\n");
        abort();
    }
    int obs_end = descriptor->num_scalars;
    int total_slots = 0;
    for (int i = 0; i < descriptor->num_branches; i++) {
        const OsrsWorldBranchDescriptor* branch = &descriptor->branches[i];
        assert(branch->obs_start == obs_end && "branches follow the scalars contiguously");
        obs_end += branch->num_records * branch->record_bytes;
        osrs_world_branch_weights(ew)[i].slot_off = total_slots;
        total_slots += branch->num_records * OSRS_ENTITY_BOTTLENECK;
    }
    assert(obs_end == ew->obs_size);
    assert(descriptor->num_branches <= OSRS_WORLD_MAX_BRANCHES);
    ew->total_slots = total_slots;
    size_t fwd_smem = 0, wgrad_smem = 0;
    for (int i = 0; i < descriptor->num_branches; i++) {
        int features = osrs_world_branch_features(&descriptor->branches[i]);
        assert(osrs_world_kpad(features) <= OSRS_WORLD_MAX_KPAD && "l1 tile kernels cover at most 16 features per warp");
        size_t fs = osrs_world_fwd_smem(features), ws = osrs_world_wgrad_smem(features);
        fwd_smem = fs > fwd_smem ? fs : fwd_smem;
        wgrad_smem = ws > wgrad_smem ? ws : wgrad_smem;
    }
    ew->fwd_smem = fwd_smem;
    cudaError_t attr = cudaFuncSetAttribute(osrs_world_l1_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)fwd_smem);
    assert(attr == cudaSuccess);
    attr = cudaFuncSetAttribute(osrs_world_l1_wgrad_partials, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wgrad_smem);
    assert(attr == cudaSuccess);
    for (int i = 0; i < descriptor->num_branches; i++) {
        const OsrsWorldTypeTable* table = descriptor->branches[i].table;
        precision_t** dev = &osrs_world_branch_weights(ew)[i].table;
        int dup = -1;
        for (int j = 0; j < i; j++) {
            if (descriptor->branches[j].table == table) { dup = j; break; }
        }
        if (dup >= 0) {
            *dev = osrs_world_branch_weights(ew)[dup].table;
            continue;
        }
        for (int c = 0; c < table->num_cols; c++)
            assert(table->rows[c] == 0.0f && "type table row 0 is the empty slot");
        size_t n = (size_t)table->num_rows * osrs_world_kpad(1 + table->num_cols);
        precision_t* host = (precision_t*)malloc(n * sizeof(precision_t));
        if (!host) abort();
        osrs_world_pack_table(host, table);
        size_t bytes = n * sizeof(precision_t);
        cudaError_t err = cudaMalloc((void**)dev, bytes);
        assert(err == cudaSuccess);
        cudaMemcpy(*dev, host, bytes, cudaMemcpyHostToDevice);
        free(host);
    }
    return ew;
}

template <const OsrsWorldEncoderDescriptor* descriptor>
static void create_osrs_world_encoder(Encoder* encoder) {
    *encoder = Encoder{
        .forward = osrs_world_encoder_forward,
        .backward = osrs_world_encoder_backward,
        .init_weights = osrs_world_encoder_init_weights,
        .reg_params = osrs_world_encoder_reg_params,
        .reg_train = osrs_world_encoder_reg_train,
        .reg_rollout = osrs_world_encoder_reg_rollout,
        .create_weights = osrs_world_encoder_create_weights<descriptor>,
        .in_dim = encoder->in_dim,
        .out_dim = encoder->out_dim,
        .activation_size = sizeof(OsrsWorldEncoderActivations)
            + (size_t)descriptor->num_branches * sizeof(OsrsWorldBranchActivations),
    };
}
