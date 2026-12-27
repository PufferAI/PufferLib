// Float build as below; -DTEST_BF16 checks the bf16 build against the same float reference at bf16 tolerance.
// nvcc -O2 -std=c++17 -arch=native -I. -Isrc -Ivendor -Iraylib-5.5_linux_amd64/include tests/test_osrs_world_encoder.cu raylib-5.5_linux_amd64/lib/libraylib.a -lcublas -lcurand -lcusolver -lnccl -lnvidia-ml -lGL -lm -lX11 -Xcompiler=-fopenmp -o /tmp/test_osrs_world_encoder
#ifndef TEST_BF16
#define PRECISION_FLOAT
#endif
#define ENV_HEADER "../ocean/minimal/minimal.h"
#define PUFFER_ENV_NAME "minimal"
#include "../src/pufferl.cu"
#include "../ocean/osrs/osrs_world_encoder.cu"

#include <vector>

static constexpr int T_ROWS = 600;
static constexpr int T_COLS = 5;
static constexpr int T2_COLS = 71;
static constexpr int SCALARS = 6;
static constexpr int SLOT_RECORDS = 4;
static constexpr int SLOT_BYTES = 4;
static constexpr int SLOT2_RECORDS = 3;
static constexpr int SLOT2_BYTES = 11;
static constexpr int SLOT_START = SCALARS;
static constexpr int SLOT2_START = SLOT_START + SLOT_RECORDS * SLOT_BYTES;
static constexpr int OBS = SLOT2_START + SLOT2_RECORDS * SLOT2_BYTES;
static constexpr int BATCH = 300;
static constexpr int HIDDEN = 32;
static constexpr int IDS[] = {0, 1, 255, 256, 257, 513, 599};

static float table_rows[T_ROWS * T_COLS];
static float table2_rows[T_ROWS * T2_COLS];
static const OsrsWorldTypeTable TABLE = {table_rows, T_ROWS, T_COLS};
static const OsrsWorldTypeTable TABLE2 = {table2_rows, T_ROWS, T2_COLS};
static const OsrsWorldBranchDescriptor BRANCHES[] = {
    {SLOT_START, SLOT_RECORDS, SLOT_BYTES, &TABLE},
    {SLOT2_START, SLOT2_RECORDS, SLOT2_BYTES, &TABLE2},
};
static const OsrsWorldEncoderDescriptor DESCRIPTOR = {SCALARS, BRANCHES, 2};

static uint32_t rng_state = 0x9e3779b9u;
static uint32_t rng() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static float gelu_grad(float x) {
    float t = tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x));
    float dinner = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * dinner;
}

static std::vector<float> download(Prec p) {
    std::vector<precision_t> raw(numel(p.shape));
    cudaMemcpy(raw.data(), p.data, raw.size() * sizeof(precision_t), cudaMemcpyDeviceToHost);
    std::vector<float> host(raw.size());
    for (size_t i = 0; i < raw.size(); i++) host[i] = (float)raw[i];
    return host;
}

static void upload(precision_t* dst, const std::vector<float>& src) {
    std::vector<precision_t> raw(src.begin(), src.end());
    cudaMemcpy(dst, raw.data(), raw.size() * sizeof(precision_t), cudaMemcpyHostToDevice);
}

/* Rounds to precision_t where the GPU path stores a value. */
static float rb(float x) {
    return (float)(precision_t)x;
}

struct Net {
    std::vector<float> wg, l1[2], l2[2];
};

static std::vector<float> record_features(const float* obs, int start, int record, int bytes, const OsrsWorldTypeTable* tab) {
    const float* src = obs + start + record * bytes;
    int code = (int)src[0] + 256 * (int)src[1];
    std::vector<float> f;
    f.push_back(code != 0 ? 1.0f : 0.0f);
    for (int c = 0; c < tab->num_cols; c++) f.push_back(rb(tab->rows[code * tab->num_cols + c]));
    for (int j = 2; j < bytes; j++) f.push_back(rb(src[j] / 256.0f));
    return f;
}

struct Reference {
    std::vector<float> out, gwg, gl1[2], gl2[2];
};

static Reference reference(const Net& net, const std::vector<float>& obs, const std::vector<float>& grad) {
    Reference r;
    r.out.assign(BATCH * HIDDEN, 0.0f);
    r.gwg.assign(HIDDEN * SCALARS, 0.0f);
    for (int i = 0; i < 2; i++) {
        int features = 1 + BRANCHES[i].table->num_cols + BRANCHES[i].record_bytes - 2;
        int cols = BRANCHES[i].num_records * OSRS_ENTITY_BOTTLENECK;
        r.gl1[i].assign(OSRS_ENTITY_BOTTLENECK * features, 0.0f);
        r.gl2[i].assign(HIDDEN * cols, 0.0f);
    }
    for (int b = 0; b < BATCH; b++) {
        const float* o = &obs[b * OBS];
        const float* g = &grad[b * HIDDEN];
        float* out = &r.out[b * HIDDEN];
        for (int h = 0; h < HIDDEN; h++)
            for (int s = 0; s < SCALARS; s++) {
                out[h] += net.wg[h * SCALARS + s] * rb(o[s] / 256.0f);
                r.gwg[h * SCALARS + s] += g[h] * rb(o[s] / 256.0f);
            }
        for (int h = 0; h < HIDDEN; h++) out[h] = rb(out[h]);
        for (int i = 0; i < 2; i++) {
            int nrec = BRANCHES[i].num_records;
            int features = 1 + BRANCHES[i].table->num_cols + BRANCHES[i].record_bytes - 2;
            std::vector<std::vector<float>> flat, z, hz;
            for (int k = 0; k < nrec; k++) {
                flat.push_back(record_features(o, BRANCHES[i].obs_start, k, BRANCHES[i].record_bytes, BRANCHES[i].table));
                std::vector<float> zk(OSRS_ENTITY_BOTTLENECK), hk(OSRS_ENTITY_BOTTLENECK);
                for (int d = 0; d < OSRS_ENTITY_BOTTLENECK; d++) {
                    for (int f = 0; f < features; f++) zk[d] += net.l1[i][d * features + f] * flat[k][f];
                    zk[d] = rb(zk[d]);
                    hk[d] = rb(gelu(zk[d]));
                }
                z.push_back(zk);
                hz.push_back(hk);
            }
            std::vector<std::vector<float>> gz(nrec, std::vector<float>(OSRS_ENTITY_BOTTLENECK));
            int cols = nrec * OSRS_ENTITY_BOTTLENECK;
            for (int h = 0; h < HIDDEN; h++)
                for (int k = 0; k < nrec; k++)
                    for (int d = 0; d < OSRS_ENTITY_BOTTLENECK; d++) {
                        float w = net.l2[i][h * cols + k * OSRS_ENTITY_BOTTLENECK + d];
                        out[h] += w * hz[k][d];
                        r.gl2[i][h * cols + k * OSRS_ENTITY_BOTTLENECK + d] += g[h] * hz[k][d];
                        gz[k][d] += g[h] * w;
                    }
            for (int k = 0; k < nrec; k++)
                for (int d = 0; d < OSRS_ENTITY_BOTTLENECK; d++) {
                    float gd = rb(rb(gz[k][d]) * gelu_grad(z[k][d]));
                    for (int f = 0; f < features; f++) r.gl1[i][d * features + f] += gd * flat[k][f];
                }
        }
        for (int h = 0; h < HIDDEN; h++) out[h] = rb(out[h]);
    }
    return r;
}

static int failures = 0;

static void expect_close(const char* name, const std::vector<float>& got, const std::vector<float>& want) {
    assert(got.size() == want.size());
    float worst = 0.0f;
    for (size_t i = 0; i < got.size(); i++) {
        float err = fabsf(got[i] - want[i]) / (1.0f + fabsf(want[i]));
        if (!std::isfinite(err)) {
            worst = INFINITY;
            break;
        }
        if (err > worst) worst = err;
    }
    int ok = worst < (USE_BF16 ? 2e-2f : 1e-4f);
    failures += !ok;
    printf("%s %s max_rel_err=%.3g\n", ok ? "PASS" : "FAIL", name, worst);
}

static void expect(const char* name, int ok) {
    failures += !ok;
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
}

static void write_record(float* obs, int start, int record, int bytes, int id) {
    float* dst = obs + start + record * bytes;
    dst[0] = (float)(id & 255);
    dst[1] = (float)(id >> 8);
    for (int j = 2; j < bytes; j++) dst[j] = id == 0 ? 0.0f : (float)(rng() & 255);
}

static std::vector<float> slice_cols(const std::vector<float>& full, int rows, int total_cols, int off, int cols) {
    std::vector<float> out((size_t)rows * cols);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            out[r * cols + c] = full[r * total_cols + off + c];
    return out;
}

int main() {
    for (int r = 1; r < T_ROWS; r++) {
        for (int c = 0; c < T_COLS; c++)
            table_rows[r * T_COLS + c] = (float)(rng() % 2001) / 1000.0f - 1.0f;
        for (int c = 0; c < T2_COLS; c++)
            table2_rows[r * T2_COLS + c] = (float)(rng() % 2001) / 1000.0f - 1.0f;
    }

    cublas_init_handle();
    // An odd decoder width exposes accidental row padding before the MinGRU.
    constexpr int logits = 12;
    Arch arch = build_arch(OBS, HIDDEN, 2, logits, false, 1);
    Encoder& enc = arch.encoder;
    create_osrs_world_encoder<&DESCRIPTOR>(&enc);
    Allocator params = {}, acts = {}, grads = {};
    Weights weights = weights_create(&arch, &params);
    alloc_create(&params);
    auto* w = (OsrsWorldEncoderWeights*)weights.encoder;
    auto* decoder = (DecoderWeights*)weights.decoder;
    auto* gru = (MinGRUWeights*)weights.network;
    expect("unpadded decoder followed by both recurrent layers",
        gru->weights[0].data == decoder->weight.data + (logits + 1) * HIDDEN &&
        gru->weights[1].data == gru->weights[0].data + 3 * HIDDEN * HIDDEN &&
        gru->weights[1].data + 3 * HIDDEN * HIDDEN == (precision_t*)params.mem + params.total_elems);
    void* a = calloc(1, enc.activation_size);
    enc.reg_train(w, a, &acts, &grads, BATCH);
    alloc_create(&acts);
    alloc_create(&grads);
    uint64_t seed = 7;
    weights_init(&arch, weights, &seed, 0);

    Net net;
    net.wg = download(w->global_w);
    std::vector<float> l2_full = download(w->l2_w);
    for (int i = 0; i < 2; i++) {
        OsrsWorldBranchWeights* bw = &osrs_world_branch_weights(w)[i];
        int cols = BRANCHES[i].num_records * OSRS_ENTITY_BOTTLENECK;
        net.l1[i] = download(bw->l1_w);
        net.l2[i] = slice_cols(l2_full, HIDDEN, w->total_slots, bw->slot_off, cols);
    }

    std::vector<float> obs(BATCH * OBS), grad(BATCH * HIDDEN);
    int n_ids = sizeof(IDS) / sizeof(IDS[0]);
    for (int b = 0; b < BATCH; b++) {
        float* o = &obs[b * OBS];
        for (int s = 0; s < SCALARS; s++) o[s] = (float)(rng() & 255);
        for (int k = 0; k < SLOT_RECORDS; k++)
            write_record(o, SLOT_START, k, SLOT_BYTES, IDS[(b + k) % n_ids]);
        for (int k = 0; k < SLOT2_RECORDS; k++)
            write_record(o, SLOT2_START, k, SLOT2_BYTES, b == 0 ? 0 : IDS[(2 * b + k) % n_ids]);
    }
    for (float& g : grad) g = rb((float)(rng() % 2001) / 1000.0f - 1.0f);

    Prec d_obs = {.shape = {BATCH, OBS}}, d_grad = {.shape = {BATCH, HIDDEN}};
    cudaMalloc((void**)&d_obs.data, obs.size() * sizeof(precision_t));
    cudaMalloc((void**)&d_grad.data, grad.size() * sizeof(precision_t));
    upload(d_obs.data, obs);
    upload(d_grad.data, grad);

    Prec out = enc.forward(w, a, d_obs, 0);
    std::vector<float> got_out = download(out);
    enc.backward(w, a, d_grad, 0);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    Reference ref = reference(net, obs, grad);
    OsrsWorldEncoderActivations* act = (OsrsWorldEncoderActivations*)a;
    expect_close("forward", got_out, ref.out);
    expect_close("global_wgrad", download(act->global_wgrad), ref.gwg);
    std::vector<float> l2_wgrad_full = download(act->l2_wgrad);
    for (int i = 0; i < 2; i++) {
        OsrsWorldBranchWeights* bw = &osrs_world_branch_weights(w)[i];
        OsrsWorldBranchActivations* ba = &osrs_world_branch_activations(act)[i];
        int cols = BRANCHES[i].num_records * OSRS_ENTITY_BOTTLENECK;
        expect_close(i == 0 ? "slot_l1_wgrad" : "slot2_l1_wgrad", download(ba->l1_wgrad), ref.gl1[i]);
        expect_close(i == 0 ? "slot_l2_wgrad" : "slot2_l2_wgrad",
            slice_cols(l2_wgrad_full, HIDDEN, w->total_slots, bw->slot_off, cols), ref.gl2[i]);
    }

    std::vector<float> swapped = obs;
    for (int b = 0; b < BATCH; b++) {
        float* o = &swapped[b * OBS];
        for (int j = 0; j < SLOT_BYTES; j++)
            std::swap(o[SLOT_START + j], o[SLOT_START + SLOT_BYTES + j]);
    }
    upload(d_obs.data, swapped);
    std::vector<float> swap_slot = download(enc.forward(w, a, d_obs, 0));
    Reference ref_swap = reference(net, swapped, grad);
    expect_close("forward_after_swap", swap_slot, ref_swap.out);
    int slot_moved = 0;
    for (int b = 1; b < BATCH; b++)
        for (int h = 0; h < HIDDEN; h++)
            slot_moved |= swap_slot[b * HIDDEN + h] != got_out[b * HIDDEN + h];
    expect("swapping two SLOT records changes the encoding", slot_moved);

    std::vector<float> lo_alias = obs;
    write_record(&lo_alias[0], SLOT_START, 0, SLOT_BYTES, 257);
    std::vector<float> hi_alias = lo_alias;
    hi_alias[SLOT_START + 1] = 2.0f;
    std::vector<float> enc_lo, enc_hi;
    for (int pass = 0; pass < 2; pass++) {
        std::vector<float>& src = pass == 0 ? lo_alias : hi_alias;
        upload(d_obs.data, src);
        (pass == 0 ? enc_lo : enc_hi) = download(enc.forward(w, a, d_obs, 0));
    }
    int ids_differ = 0;
    for (int h = 0; h < HIDDEN; h++) ids_differ |= enc_lo[h] != enc_hi[h];
    expect("ids 257 and 513 (same lo byte) encode differently", ids_differ);

    printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures != 0;
}
