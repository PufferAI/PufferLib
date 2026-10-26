/* Bit-exactness of the device libm ports (isaac_libm.h) against the host's glibc.
 *
 *   python3 ocean/isaac/gen_libm.py
 *   nvcc -O2 -fmad=false -Xcompiler "-ffp-contract=off -fno-builtin" \
 *       -I ocean/isaac tests/test_isaac_libm.cu -o build/isaac/test_isaac_libm -lm
 *   ./build/isaac/test_isaac_libm
 *
 * -fno-builtin keeps the host compiler from folding the reference calls with its
 * own math (gcc folds fmodf's NaN payloads differently from the libm it links).
 *
 * sinf/cosf/sincosf are checked over all 2^32 inputs; atan2f/fmodf over all pairs
 * of a structured value set plus random pairs; the doubles over a large
 * structured and random set. The host computes the reference with the system libm
 * the game links (glibc 2.42); a kernel compares the device port bit for bit.
 * Pass "quick" for a short smoke run.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include "../ocean/isaac/isaac_libm.h"

extern "C" void sincosf(float x, float* s, float* c);

#define CHUNK (1u << 22)
#define RECS 4

typedef struct {
    unsigned long long idx, in0, in1, want, got;
} Bad;

#define KINDS 6
__device__ unsigned long long d_bad[KINDS];
__device__ Bad d_rec[KINDS][RECS];

static unsigned long long* g_bad;

__device__ void note(int kind, unsigned long long idx, unsigned long long in0,
                     unsigned long long in1, unsigned long long want,
                     unsigned long long got) {
    unsigned long long slot = atomicAdd(&d_bad[kind], 1ull);
    if (slot < RECS) {
        Bad b = {idx, in0, in1, want, got};
        d_rec[kind][slot] = b;
    }
}

__global__ void k_float_unary(const uint32_t* in, const float* refs, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t u = in[i];
    float x = is_asfloat(u);
    uint32_t got = is_asuint(is_ff_sinf(x));
    if (got != is_asuint(refs[i])) note(0, i, u, 0, is_asuint(refs[i]), got);
    got = is_asuint(is_ff_cosf(x));
    if (got != is_asuint(refs[CHUNK + i])) note(1, i, u, 0, is_asuint(refs[CHUNK + i]), got);
    float s, c;
    is_ff_sincosf(x, &s, &c);
    got = is_asuint(s);
    if (got != is_asuint(refs[2 * CHUNK + i])) note(2, i, u, 0, is_asuint(refs[2 * CHUNK + i]), got);
    got = is_asuint(c);
    if (got != is_asuint(refs[3 * CHUNK + i])) note(3, i, u, 1, is_asuint(refs[3 * CHUNK + i]), got);
    got = is_asuint(is_ff_floorf(x));
    if (got != is_asuint(refs[4 * CHUNK + i])) note(4, i, u, 0, is_asuint(refs[4 * CHUNK + i]), got);
    got = is_asuint(is_ff_truncf(x));
    if (got != is_asuint(refs[5 * CHUNK + i])) note(5, i, u, 0, is_asuint(refs[5 * CHUNK + i]), got);
}

__global__ void k_float_pair(const uint32_t* in, const uint32_t* refs, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t v = in[2 * i], u = in[2 * i + 1];
    float y = is_asfloat(v), x = is_asfloat(u);
    uint32_t got = is_asuint(is_ff_atan2f(y, x));
    if (got != refs[i]) note(0, i, v, u, refs[i], got);
    got = is_asuint(is_ff_fmodf(y, x));
    if (got != refs[CHUNK + i]) note(1, i, v, u, refs[CHUNK + i], got);
}

__global__ void k_double_unary(const uint64_t* in, const uint64_t* refs, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t u = in[i];
    double x = is_asdouble(u);
    uint64_t got = is_asuint64(is_ff_sin(x));
    if (got != refs[i]) note(0, i, u, 0, refs[i], got);
    got = is_asuint64(is_ff_cos(x));
    if (got != refs[CHUNK + i]) note(1, i, u, 0, refs[CHUNK + i], got);
}

__global__ void k_double_pair(const uint64_t* in, const uint64_t* refs, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t v = in[2 * i], u = in[2 * i + 1];
    double y = is_asdouble(v), x = is_asdouble(u);
    uint64_t got = is_asuint64(is_ff_atan2(y, x));
    if (got != refs[i]) note(0, i, v, u, refs[i], got);
}

/* Copy the counters, add them to total, print the first records of any mismatch. */
static int report(const char* what, int kinds, const char* const* names,
                  unsigned long long* total, int shape) {
    unsigned long long bad[KINDS];
    if (cudaMemcpyFromSymbol(bad, d_bad, sizeof(bad)) != cudaSuccess) {
        printf("cudaMemcpyFromSymbol: %s\n", cudaGetErrorString(cudaGetLastError()));
        exit(1);
    }
    int any = 0;
    for (int k = 0; k < kinds; k++) {
        total[k] += bad[k];
        if (!bad[k]) continue;
        any = 1;
        printf("%s %s: %llu mismatches\n", what, names[k], bad[k]);
        Bad rec[RECS];
        cudaMemcpyFromSymbol(rec, d_rec, sizeof(rec), k * RECS * sizeof(Bad));
        for (unsigned long long r = 0; r < bad[k] && r < RECS; r++) {
            if (shape == 0) {
                printf("  #%llu x=%08x want=%08x got=%08x\n", rec[r].idx,
                       (unsigned)rec[r].in0, (unsigned)rec[r].want, (unsigned)rec[r].got);
            } else if (shape == 1) {
                printf("  #%llu y=%08x x=%08x want=%08x got=%08x\n", rec[r].idx,
                       (unsigned)rec[r].in0, (unsigned)rec[r].in1,
                       (unsigned)rec[r].want, (unsigned)rec[r].got);
            } else if (shape == 2) {
                printf("  #%llu x=%016llx want=%016llx got=%016llx\n", rec[r].idx,
                       rec[r].in0, rec[r].want, rec[r].got);
            } else {
                printf("  #%llu y=%016llx x=%016llx want=%016llx got=%016llx\n",
                       rec[r].idx, rec[r].in0, rec[r].in1, rec[r].want, rec[r].got);
            }
        }
    }
    return any;
}

static const char* float_unary_names[KINDS] = {"sinf", "cosf", "sincosf sin",
    "sincosf cos", "floorf", "truncf"};
static const char* float_pair_names[KINDS] = {"atan2f", "fmodf"};
static const char* double_unary_names[KINDS] = {"sin", "cos"};
static const char* double_pair_names[KINDS] = {"atan2"};

/* ---- all 2^32 float inputs: sinf, cosf, sincosf ---- */
static unsigned long long run_float_exhaustive(unsigned long long* total, int quick) {
    static uint32_t in[CHUNK];
    static float refs[KINDS * CHUNK];
    uint32_t* din;
    float* drefs;
    cudaMalloc(&din, CHUNK * 4);
    cudaMalloc(&drefs, KINDS * CHUNK * 4);
    unsigned long long stop = quick ? (1ull << 28) : (1ull << 32);
    unsigned long long base = 0;
    for (; base < stop; base += CHUNK) {
        unsigned n = (unsigned)(stop - base < CHUNK ? stop - base : CHUNK);
        float* rs = refs;
        float* rc = refs + CHUNK;
        float* rss = refs + 2 * CHUNK;
        float* rsc = refs + 3 * CHUNK;
        float* rfloor = refs + 4 * CHUNK;
        float* rtrunc = refs + 5 * CHUNK;
        for (unsigned i = 0; i < n; i++) {
            uint32_t u = (uint32_t)(base + i);
            float x = is_asfloat(u);
            in[i] = u;
            rs[i] = sinf(x);
            rc[i] = cosf(x);
            sincosf(x, &rss[i], &rsc[i]);
            rfloor[i] = floorf(x);
            rtrunc[i] = truncf(x);
        }
        cudaMemcpy(din, in, n * 4, cudaMemcpyHostToDevice);
        for (int k = 0; k < KINDS; k++) {
            cudaMemcpy(drefs + k * CHUNK, refs + k * CHUNK, n * 4,
                       cudaMemcpyHostToDevice);
        }
        cudaMemset(g_bad, 0, RECS * sizeof(unsigned long long));
        k_float_unary<<<(n + 255) / 256, 256>>>(din, drefs, n);
        cudaDeviceSynchronize();
        if (report("float", KINDS, float_unary_names, total, 0)) break;
    }
    cudaFree(din);
    cudaFree(drefs);
    return base;
}

/* ---- structured float pairs: atan2f, fmodf ---- */
static unsigned build_float_set(uint32_t* v, unsigned cap) {
    unsigned n = 0;
    static const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
        0x3f000000u, 0xbf000000u, 0x40400000u, 0xc0400000u, 0x41200000u, 0x7f7fffffu,
        0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffc00000u,
        0x7fbfffffu, 0x40490fdbu, 0xc0490fdbu, 0x3fc90fdbu, 0x402df854u, 0x501502f9u,
    };
    for (unsigned i = 0; i < sizeof(specials) / 4; i++) v[n++] = specials[i];
    for (int e = 0; e < 255; e++) {
        for (int m = 0; m < 3; m++) {
            uint32_t mant = m == 0 ? 0x000000u : m == 1 ? 0x400000u : 0x7fffffu;
            v[n++] = ((uint32_t)e << 23) | mant;
        }
    }
    uint32_t r = 0x243f6a88u;
    while (n < cap) {
        r ^= r << 13; r ^= r >> 17; r ^= r << 5;
        v[n++] = r;
    }
    return n;
}

static unsigned long long run_float_pairs(unsigned long long* total, int quick) {
    enum { CAP = 4096, RANDOM = 24000000 };
    static uint32_t set[CAP];
    uint32_t* in = (uint32_t*)malloc(2 * CHUNK * 4);
    uint32_t* refs = (uint32_t*)malloc(2 * CHUNK * 4);
    unsigned nset = build_float_set(set, CAP);
    uint32_t* din;
    uint32_t* drefs;
    cudaMalloc(&din, CHUNK * 8);
    cudaMalloc(&drefs, CHUNK * 8);
    unsigned long long pairs = (unsigned long long)nset * nset + (quick ? 2000000 : RANDOM);
    uint32_t r = 0x9e3779b9u;
    unsigned long long idx = 0;
    while (idx < pairs) {
        unsigned n = 0;
        for (; n < CHUNK && idx < pairs; n++, idx++) {
            uint32_t y, x;
            if (idx < (unsigned long long)nset * nset) {
                y = set[idx / nset];
                x = set[idx % nset];
            } else {
                r ^= r << 13; r ^= r >> 17; r ^= r << 5;
                y = r;
                r ^= r << 13; r ^= r >> 17; r ^= r << 5;
                x = r;
            }
            float fy = is_asfloat(y), fx = is_asfloat(x);
            in[2 * n] = y;
            in[2 * n + 1] = x;
            refs[n] = is_asuint(atan2f(fy, fx));
            refs[CHUNK + n] = is_asuint(fmodf(fy, fx));
        }
        cudaMemcpy(din, in, n * 8, cudaMemcpyHostToDevice);
        for (int k = 0; k < 2; k++) {
            cudaMemcpy(drefs + k * CHUNK, refs + k * CHUNK, n * 4,
                       cudaMemcpyHostToDevice);
        }
        cudaMemset(g_bad, 0, RECS * sizeof(unsigned long long));
        k_float_pair<<<(n + 255) / 256, 256>>>(din, drefs, n);
        cudaDeviceSynchronize();
        if (report("pair", 2, float_pair_names, total, 1)) break;
    }
    free(in);
    free(refs);
    cudaFree(din);
    cudaFree(drefs);
    return idx;
}

/* ---- large double set: sin, cos, atan2 ---- */
static unsigned build_double_set(uint64_t* v, unsigned cap) {
    unsigned n = 0;
    static const uint64_t specials[] = {
        0x0000000000000000ull, 0x8000000000000000ull, 0x0000000000000001ull,
        0x8000000000000001ull, 0x000fffffffffffffull, 0x0010000000000000ull,
        0x8010000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull,
        0x4000000000000000ull, 0x3fe0000000000000ull, 0x400921fb54442d18ull,
        0xc00921fb54442d18ull, 0x3ff921fb54442d18ull, 0x4005bf0a8b145769ull,
        0x7fe0000000000000ull, 0x7fefffffffffffffull, 0xffefffffffffffffull,
        0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull,
        0x7ff0000000000001ull, 0xfff8000000000000ull, 0x7ff7ffffffffffffull,
        0x419921fb54442d18ull, 0x43f0000000000000ull, 0x7fd0000000000000ull,
    };
    for (unsigned i = 0; i < sizeof(specials) / 8; i++) v[n++] = specials[i];
    for (int e = 0; e < 2047; e++) {
        for (int m = 0; m < 2; m++) {
            uint64_t mant = m == 0 ? 0ull : 0xfffffffffffffull;
            v[n++] = ((uint64_t)e << 52) | mant;
        }
    }
    uint64_t r = 0x9e3779b97f4a7c15ull;
    while (n < cap) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        v[n++] = r;
    }
    return n;
}

static unsigned long long run_double_unary(unsigned long long* total, int quick) {
    enum { CAP = 6144, SWEEP = 2000000, RANDOM = 16000000 };
    static uint64_t set[CAP];
    uint64_t* in = (uint64_t*)malloc(CHUNK * 8);
    uint64_t* refs = (uint64_t*)malloc(2 * CHUNK * 8);
    unsigned nset = build_double_set(set, CAP);
    uint64_t* din;
    uint64_t* drefs;
    cudaMalloc(&din, CHUNK * 8);
    cudaMalloc(&drefs, 2 * CHUNK * 8);
    unsigned long long pairs = nset + (quick ? 200000 : SWEEP) +
        (unsigned long long)(quick ? 2000000 : RANDOM);
    uint64_t r = 0x243f6a88deadbeefull;
    unsigned long long idx = 0;
    while (idx < pairs) {
        unsigned n = 0;
        for (; n < CHUNK && idx < pairs; n++, idx++) {
            uint64_t x;
            if (idx < nset) {
                x = set[idx];
            } else if (idx < nset + (unsigned long long)(quick ? 200000 : SWEEP)) {
                /* every exponent with mantissa patterns below the top bits */
                unsigned long long j = idx - nset;
                x = (((j / 1024) % 2047) << 52) | ((j % 1024) << 42);
            } else {
                r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                x = r;
            }
            double dx = is_asdouble(x);
            in[n] = x;
            refs[n] = is_asuint64(sin(dx));
            refs[CHUNK + n] = is_asuint64(cos(dx));
        }
        cudaMemcpy(din, in, n * 8, cudaMemcpyHostToDevice);
        for (int k = 0; k < 2; k++) {
            cudaMemcpy(drefs + k * CHUNK, refs + k * CHUNK, n * 8,
                       cudaMemcpyHostToDevice);
        }
        cudaMemset(g_bad, 0, RECS * sizeof(unsigned long long));
        k_double_unary<<<(n + 255) / 256, 256>>>(din, drefs, n);
        cudaDeviceSynchronize();
        if (report("double", 2, double_unary_names, total, 2)) break;
    }
    free(in);
    free(refs);
    cudaFree(din);
    cudaFree(drefs);
    return idx;
}

static unsigned long long run_double_pairs(unsigned long long* total, int quick) {
    enum { CAP = 4096, RANDOM = 16000000 };
    static uint64_t set[CAP];
    uint64_t* in = (uint64_t*)malloc(2 * CHUNK * 8);
    uint64_t* refs = (uint64_t*)malloc(CHUNK * 8);
    unsigned nset = build_double_set(set, CAP);
    uint64_t* din;
    uint64_t* drefs;
    cudaMalloc(&din, CHUNK * 16);
    cudaMalloc(&drefs, CHUNK * 8);
    unsigned long long pairs = (unsigned long long)nset * nset + (quick ? 2000000 : RANDOM);
    uint64_t r = 0xdeadbeefcafebabeull;
    unsigned long long idx = 0;
    while (idx < pairs) {
        unsigned n = 0;
        for (; n < CHUNK && idx < pairs; n++, idx++) {
            uint64_t y, x;
            if (idx < (unsigned long long)nset * nset) {
                y = set[idx / nset];
                x = set[idx % nset];
            } else {
                r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                y = r;
                r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                x = r;
            }
            in[2 * n] = y;
            in[2 * n + 1] = x;
            refs[n] = is_asuint64(atan2(is_asdouble(y), is_asdouble(x)));
        }
        cudaMemcpy(din, in, n * 16, cudaMemcpyHostToDevice);
        cudaMemcpy(drefs, refs, n * 8, cudaMemcpyHostToDevice);
        cudaMemset(g_bad, 0, RECS * sizeof(unsigned long long));
        k_double_pair<<<(n + 255) / 256, 256>>>(din, drefs, n);
        cudaDeviceSynchronize();
        if (report("double pair", 1, double_pair_names, total, 3)) break;
    }
    free(in);
    free(refs);
    cudaFree(din);
    cudaFree(drefs);
    return idx;
}

int main(int argc, char** argv) {
    int quick = argc > 1 && !strcmp(argv[1], "quick");
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    cudaSetDevice(0);
    cudaGetSymbolAddress((void**)&g_bad, d_bad);
    printf("device: %s (sm_%d%d)%s\n", prop.name, prop.major, prop.minor,
           quick ? " quick" : "");

    unsigned long long fu[KINDS] = {0}, fp[KINDS] = {0};
    unsigned long long du[KINDS] = {0}, dp[KINDS] = {0};
    unsigned long long nfu = run_float_exhaustive(fu, quick);
    unsigned long long nfp = run_float_pairs(fp, quick);
    unsigned long long ndu = run_double_unary(du, quick);
    unsigned long long ndp = run_double_pairs(dp, quick);

    printf("\nresults (count = inputs checked, bad = mismatches)\n");
    printf("  sinf     %10llu  %llu\n", nfu, fu[0]);
    printf("  cosf     %10llu  %llu\n", nfu, fu[1]);
    printf("  sincosf  %10llu  %llu (sin) %llu (cos)\n", nfu, fu[2], fu[3]);
    printf("  floorf   %10llu  %llu\n", nfu, fu[4]);
    printf("  truncf   %10llu  %llu\n", nfu, fu[5]);
    printf("  atan2f   %10llu  %llu\n", nfp, fp[0]);
    printf("  fmodf    %10llu  %llu\n", nfp, fp[1]);
    printf("  sin      %10llu  %llu\n", ndu, du[0]);
    printf("  cos      %10llu  %llu\n", ndu, du[1]);
    printf("  atan2    %10llu  %llu\n", ndp, dp[0]);
    unsigned long long bad = 0;
    for (int k = 0; k < KINDS; k++) bad += fu[k] + fp[k] + du[k] + dp[k];
    printf("%s\n", bad ? "FAIL" : "OK: 0 mismatches");
    return bad != 0;
}
