// Device sim vs host sim on states imported from real-game traces (test_isaac_parity
// states). Both run is_game_update without the trace hook, so they must agree bit for bit;
// the host sim is the one test_isaac_parity checks against the game.
//
// nvcc -std=c++17 -arch=native --fmad=false -Iocean/isaac -Ibuild/isaac \
//     tests/test_isaac_gpu.cu -o build/isaac/test_isaac_gpu
// build/isaac/test_isaac_gpu STATES [CHAIN_FRAMES]
//
// each: every state advanced one frame by its recorded input. chains: every 100th state
// run free for CHAIN_FRAMES frames (default 300) on the following recorded inputs,
// compared after every frame.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "isaac.h"

// Reuse the level trace decoder and its input import, not the game descriptor outputs.
#define main isaac_parity_main
#include "test_isaac_parity.c"
#undef main

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)

// held == CHAIN_OVER: the chain ended (no input sets more than the 12 ButtonAction bits)
#define CHAIN_OVER 0xffffffffu

__global__ void step_kernel(IsGame* g, const uint32_t* held, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && held[i] != CHAIN_OVER) {
        is_game_update(&g[i], held[i]);
    }
}

__global__ void level_kernel(IsGame* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        is_level_init(&g[i]);
    }
}

static int level_batch(IsGame* input, IsLevel* expected, IsGame* device, int n, int base) {
    CUDA_OK(cudaMemcpy(device, input, (size_t)n * sizeof(IsGame), cudaMemcpyHostToDevice));
    level_kernel<<<1, n>>>(device, n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(input, device, (size_t)n * sizeof(IsGame), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; i++) {
        if (memcmp(&input[i].lev, &expected[i], sizeof(IsLevel))) {
            if (bad < 10) {
                printf("floor %d: host and device levels differ\n", base + i);
            }
            bad++;
        }
    }
    return bad;
}

static int test_gpu_levels(int argc, char** argv) {
    enum { BATCH = 8 };
    IsGame* g = (IsGame*)calloc(1, sizeof(IsGame));
    IsGame* input = (IsGame*)malloc(BATCH * sizeof(IsGame));
    IsLevel* expected = (IsLevel*)malloc(BATCH * sizeof(IsLevel));
    IsGame* device;
    // level_kernel's frame is 54 KB (is_level_init keeps the generator and the candidate
    // arrays); the driver refuses 131072 on this device (it reserves the size per
    // resident thread), 65536 fits
    CUDA_OK(cudaDeviceSetLimit(cudaLimitStackSize, 65536));
    CUDA_OK(cudaMalloc(&device, BATCH * sizeof(IsGame)));
    uint32_t run_seed = 0;
    int n = 0, floors = 0, bad = 0;
    static Rec rec;
    static LevelIn in;
    static DescDump desc[IS_LEVEL_ROOMS];
    for (int a = 0; a < argc; a++) {
        Trace t = trace_open(argv[a]);
        while (trace_next(&t, &rec)) {
            if (rec.kind != 'L') {
                continue;
            }
            const Blob* blob = rec_blob(&rec, 7);
            assert(blob && blob->tag == 7);
            const uint8_t* weights;
            uint32_t nw;
            parse_level(blob, &in, desc, &weights, &nw);
            if (in.start_seed != run_seed) {
                is_level_start(g, in.start_seed);
                run_seed = in.start_seed;
            }
            if (in.has_weights) {
                const uint8_t* q = weights;
                uint32_t loaded = *(const uint32_t*)q;
                q += 4;
                for (uint32_t k = 0; k < loaded; k++) {
                    uint32_t st = *(const uint32_t*)q, cnt = *(const uint32_t*)(q + 4);
                    q += 8;
                    assert(st < IS_N_ROOMCFG_STAGES && cnt == IS_TAB(IS_ROOMCFG_RANGE)[st][1]);
                    memcpy(&g->lev.weight[IS_TAB(IS_ROOMCFG_RANGE)[st][0]], q, cnt * 4);
                    q += cnt * 4;
                }
                assert((uint32_t)(q - weights) == nw);
            }
            import_level(g, &in);
            input[n] = *g;
            is_level_init(g);
            expected[n++] = g->lev;
            floors++;
            if (n == BATCH) {
                bad += level_batch(input, expected, device, n, floors - n);
                n = 0;
            }
        }
    }
    if (n) {
        bad += level_batch(input, expected, device, n, floors - n);
    }
    printf("device levels: %d floors, %d differ\n", floors, bad);
    cudaFree(device);
    free(expected);
    free(input);
    free(g);
    return bad != 0;
}

// First differing byte of two states, named by region
static int report(const char* what, int i, int frame, const IsGame* h, const IsGame* d) {
    const uint8_t* a = (const uint8_t*)h;
    const uint8_t* b = (const uint8_t*)d;
    size_t off = 0;
    while (off < sizeof(IsGame) && a[off] == b[off]) {
        off++;
    }
    if (off == sizeof(IsGame)) {
        return 0;
    }
    size_t ent = offsetof(IsGame, ent);
    if (off >= ent && off < ent + sizeof(h->ent)) {
        printf("%s %d frame %d: ent[%zu] + 0x%zx differs\n", what, i, frame,
            (off - ent) / sizeof(IsEnt), (off - ent) % sizeof(IsEnt));
    } else {
        printf("%s %d frame %d: IsGame + 0x%zx differs\n", what, i, frame, off);
    }
    return 1;
}

int main(int argc, char** argv) {
    no_core_dumps();
    if (argc > 2 && strcmp(argv[1], "levels") == 0) {
        return test_gpu_levels(argc - 2, argv + 2);
    }
    if (argc < 2) {
        fprintf(stderr, "usage: %s STATES [CHAIN_FRAMES]\n", argv[0]);
        return 2;
    }
    int chain_frames = argc > 2 ? atoi(argv[2]) : 300;
    FILE* f = fopen(argv[1], "rb");
    assert(f);
    uint32_t hdr[3];
    assert(fread(hdr, 4, 3, f) == 3 && hdr[0] == 0x54535349 && hdr[1] == sizeof(IsGame));
    int n = (int)hdr[2];
    IsGame* states = (IsGame*)malloc((size_t)n * sizeof(IsGame));
    uint32_t* held = (uint32_t*)malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) {
        assert(fread(&held[i], 4, 1, f) == 1 && fread(&states[i], sizeof(IsGame), 1, f) == 1);
    }
    fclose(f);

    is_init_units();
    CUDA_OK(cudaMemcpyToSymbol(is_units_d, is_units_h, sizeof(is_units_h)));
    CUDA_OK(cudaDeviceSetLimit(cudaLimitStackSize, 8192));

    // each
    IsGame* h = (IsGame*)malloc((size_t)n * sizeof(IsGame));
    IsGame* back = (IsGame*)malloc((size_t)n * sizeof(IsGame));
    memcpy(h, states, (size_t)n * sizeof(IsGame));
    for (int i = 0; i < n; i++) {
        is_game_update(&h[i], held[i]);
    }
    IsGame* dg;
    uint32_t* dh;
    CUDA_OK(cudaMalloc(&dg, (size_t)n * sizeof(IsGame)));
    CUDA_OK(cudaMalloc(&dh, (size_t)n * 4));
    CUDA_OK(cudaMemcpy(dg, states, (size_t)n * sizeof(IsGame), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dh, held, (size_t)n * 4, cudaMemcpyHostToDevice));
    step_kernel<<<(n + 63) / 64, 64>>>(dg, dh, n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(back, dg, (size_t)n * sizeof(IsGame), cudaMemcpyDeviceToHost));
    int bad_each = 0;
    for (int i = 0; i < n; i++) {
        if (memcmp(&h[i], &back[i], sizeof(IsGame)) != 0 && bad_each++ < 10) {
            report("state", i, 1, &h[i], &back[i]);
        }
    }
    printf("each: %d states, %d differ\n", n, bad_each);

    // chains
    int nc = 0;
    int start[1024];
    for (int i = 0; i + chain_frames < n && nc < 1024; i += 100) {
        start[nc++] = i;
    }
    uint32_t* ch_held = (uint32_t*)malloc((size_t)nc * 4);
    int* first_bad = (int*)malloc((size_t)nc * sizeof(int));
    int* over = (int*)calloc((size_t)nc, sizeof(int));
    for (int c = 0; c < nc; c++) {
        h[c] = states[start[c]];
        first_bad[c] = -1;
    }
    CUDA_OK(cudaMemcpy(dg, h, (size_t)nc * sizeof(IsGame), cudaMemcpyHostToDevice));
    for (int k = 0; k < chain_frames; k++) {
        for (int c = 0; c < nc; c++) {
            ch_held[c] = over[c] ? CHAIN_OVER : held[start[c] + k];
            if (!over[c]) {
                is_game_update(&h[c], ch_held[c]);
            }
        }
        CUDA_OK(cudaMemcpy(dh, ch_held, (size_t)nc * 4, cudaMemcpyHostToDevice));
        step_kernel<<<(nc + 63) / 64, 64>>>(dg, dh, nc);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpy(back, dg, (size_t)nc * sizeof(IsGame), cudaMemcpyDeviceToHost));
        for (int c = 0; c < nc; c++) {
            if (first_bad[c] < 0 && report("chain", start[c], k + 1, &h[c], &back[c])) {
                first_bad[c] = k + 1;
            }
            // a walk through a door ends the chain after its first frame, as it ends an env
            // episode: a state from a trace without floor data has no room to walk into
            over[c] |= h[c].trans_state != 0;
        }
    }
    int bad_chains = 0, n_over = 0;
    for (int c = 0; c < nc; c++) {
        bad_chains += first_bad[c] >= 0;
        n_over += over[c];
    }
    printf("chains: %d chains x %d frames (%d ended at a door), %d differ\n", nc, chain_frames,
        n_over, bad_chains);
    return bad_each || bad_chains;
}
