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

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)

__global__ void step_kernel(IsGame* g, const uint32_t* held, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        is_game_update(&g[i], held[i]);
    }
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
    for (int c = 0; c < nc; c++) {
        h[c] = states[start[c]];
        first_bad[c] = -1;
    }
    CUDA_OK(cudaMemcpy(dg, h, (size_t)nc * sizeof(IsGame), cudaMemcpyHostToDevice));
    for (int k = 0; k < chain_frames; k++) {
        for (int c = 0; c < nc; c++) {
            ch_held[c] = held[start[c] + k];
            is_game_update(&h[c], ch_held[c]);
        }
        CUDA_OK(cudaMemcpy(dh, ch_held, (size_t)nc * 4, cudaMemcpyHostToDevice));
        step_kernel<<<(nc + 63) / 64, 64>>>(dg, dh, nc);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpy(back, dg, (size_t)nc * sizeof(IsGame), cudaMemcpyDeviceToHost));
        for (int c = 0; c < nc; c++) {
            if (first_bad[c] < 0 && report("chain", start[c], k + 1, &h[c], &back[c])) {
                first_bad[c] = k + 1;
            }
        }
    }
    int bad_chains = 0;
    for (int c = 0; c < nc; c++) {
        bad_chains += first_bad[c] >= 0;
    }
    printf("chains: %d chains x %d frames, %d differ\n", nc, chain_frames, bad_chains);
    return bad_each || bad_chains;
}
