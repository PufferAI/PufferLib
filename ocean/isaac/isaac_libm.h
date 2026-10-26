/* Bit-reproducible glibc 2.42 math for Isaac. Default IEEE round-to-nearest,
 * gradual underflow; compile host with -ffp-contract=off, CUDA with -fmad=false.
 * Generate LGPL algorithms first: python ocean/isaac/gen_libm.py
 * The generated header retains upstream notices and is not redistributed here.
 */
#ifndef ISAAC_LIBM_H
#define ISAAC_LIBM_H
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <float.h>

#ifdef __CUDACC__
#define IS_FN __host__ __device__
#else
#define IS_FN
#endif
#ifdef __CUDA_ARCH__
#define IS_DATA __device__
#else
#define IS_DATA
#endif

static IS_FN uint32_t is_asuint(float x) {
    union { float f; uint32_t u; } v = {x};
    return v.u;
}
static IS_FN float is_asfloat(uint32_t x) {
    union { uint32_t u; float f; } v = {x};
    return v.f;
}
static IS_FN uint64_t is_asuint64(double x) {
    union { double f; uint64_t u; } v = {x};
    return v.u;
}
static IS_FN double is_asdouble(uint64_t x) {
    union { uint64_t u; double f; } v = {x};
    return v.f;
}
static IS_FN double is_fabs(double x) {
    return is_asdouble(is_asuint64(x) & UINT64_C(0x7fffffffffffffff));
}
static IS_FN float is_fabsf(float x) {
    return is_asfloat(is_asuint(x) & 0x7fffffffU);
}
static IS_FN double is_copysign(double x, double y) {
    return is_asdouble((is_asuint64(x) & UINT64_C(0x7fffffffffffffff)) |
        (is_asuint64(y) & UINT64_C(0x8000000000000000)));
}
static IS_FN float is_copysignf(float x, float y) {
    return is_asfloat((is_asuint(x) & 0x7fffffffU) | (is_asuint(y) & 0x80000000U));
}
static IS_FN double is_fma(double x, double y, double z) {
#ifdef __CUDA_ARCH__
    return __fma_rn(x, y, z);
#else
    return fma(x, y, z);
#endif
}
static IS_FN float is_fmaf(float x, float y, float z) {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(x, y, z);
#else
    return fmaf(x, y, z);
#endif
}
static IS_FN double is_sqrt(double x) {
#ifdef __CUDA_ARCH__
    return __dsqrt_rn(x);
#else
    if (x < 0.0) {
        return is_asdouble(UINT64_C(0x7ff8000000000000));
    }
    return __builtin_sqrt(x);
#endif
}
static IS_FN float is_sqrtf(float x) {
#ifdef __CUDA_ARCH__
    return __fsqrt_rn(x);
#else
    if (x < 0.0f) {
        return is_asfloat(0x7fc00000U);
    }
    return __builtin_sqrtf(x);
#endif
}

/* IEEE integer rounding directly on the significand: mode 0 truncates,
 * -1 floors, 1 ceils, 2 rounds ties to even, 3 rounds ties away from zero. */
static IS_FN uint64_t is_integer_bits(uint64_t bits, int mantissa, int ebits, int mode) {
    uint64_t sign = bits & (UINT64_C(1) << (mantissa + ebits));
    uint64_t magnitude = bits ^ sign;
    int maxexp = (1 << ebits) - 1;
    int rawexp = (int)(magnitude >> mantissa);
    int bias = maxexp >> 1;
    int exponent = rawexp - bias;
    if (rawexp == maxexp) {
        if (magnitude & ((UINT64_C(1) << mantissa) - 1)) {
            bits |= UINT64_C(1) << (mantissa - 1);
        }
        return bits;
    }
    if (exponent >= mantissa || magnitude == 0) {
        return bits;
    }
    if (exponent < 0) {
        uint64_t half = (uint64_t)(bias - 1) << mantissa;
        int up = (mode == -1 && sign) || (mode == 1 && !sign) ||
            (mode >= 2 && (magnitude > half || (mode == 3 && magnitude == half)));
        return sign | (up ? (uint64_t)bias << mantissa : 0);
    }
    uint64_t unit = UINT64_C(1) << (mantissa - exponent);
    uint64_t remainder = magnitude & (unit - 1);
    uint64_t integral = magnitude & ~(unit - 1);
    int up = remainder && ((mode == -1 && sign) || (mode == 1 && !sign));
    if (mode >= 2) {
        up = remainder > unit / 2 ||
            (remainder == unit / 2 && (mode == 3 || (integral & unit)));
    }
    return sign | (integral + (up ? unit : 0));
}
static IS_FN float is_truncf(float x) {
    return is_asfloat((uint32_t)is_integer_bits(is_asuint(x), 23, 8, 0));
}
static IS_FN float is_floorf(float x) {
    return is_asfloat((uint32_t)is_integer_bits(is_asuint(x), 23, 8, -1));
}
static IS_FN float is_ceilf(float x) {
    return is_asfloat((uint32_t)is_integer_bits(is_asuint(x), 23, 8, 1));
}
static IS_FN float is_rintf(float x) {
    return is_asfloat((uint32_t)is_integer_bits(is_asuint(x), 23, 8, 2));
}
static IS_FN float is_roundf(float x) {
    return is_asfloat((uint32_t)is_integer_bits(is_asuint(x), 23, 8, 3));
}
static IS_FN double is_trunc(double x) {
    return is_asdouble(is_integer_bits(is_asuint64(x), 52, 11, 0));
}
static IS_FN double is_floor(double x) {
    return is_asdouble(is_integer_bits(is_asuint64(x), 52, 11, -1));
}
static IS_FN double is_ceil(double x) {
    return is_asdouble(is_integer_bits(is_asuint64(x), 52, 11, 1));
}
static IS_FN double is_rint(double x) {
    return is_asdouble(is_integer_bits(is_asuint64(x), 52, 11, 2));
}
static IS_FN long is_lrint(double x) {
    double y = is_rint(x);
    if (!(y >= -0x1p63 && y < 0x1p63)) {
        return LONG_MIN;
    }
    return (long)y;
}
static IS_FN float is_modff(float x, float *iptr) {
    uint32_t a = is_asuint(x) & 0x7fffffffU;
    *iptr = is_truncf(x);
    if (a > 0x7f800000U) {
        return *iptr;
    }
    if (a == 0x7f800000U) {
        return is_copysignf(0.0f, x);
    }
    return is_copysignf(x - *iptr, x);
}
static IS_FN double is_frexp(double x, int *eptr) {
    uint64_t bits = is_asuint64(x);
    int exponent = (int)((bits >> 52) & 2047);
    *eptr = 0;
    if (exponent == 2047 || x == 0.0) {
        return x + x;
    }
    if (!exponent) {
        x *= 0x1p54;
        bits = is_asuint64(x);
        exponent = (int)((bits >> 52) & 2047) - 54;
    }
    *eptr = exponent - 1022;
    return is_asdouble((bits & UINT64_C(0x800fffffffffffff)) |
        UINT64_C(0x3fe0000000000000));
}
static IS_FN double is_ldexp(double x, int n) {
    uint64_t bits = is_asuint64(x);
    int exponent = (int)((bits >> 52) & 2047);
    if (exponent == 2047 || x == 0.0) {
        return x + x;
    }
    if (!exponent) {
        x *= 0x1p54;
        bits = is_asuint64(x);
        exponent = (int)((bits >> 52) & 2047) - 54;
    }
    int64_t result = (int64_t)exponent + n;
    if (result >= 2047) {
        return is_copysign(INFINITY, x);
    }
    if (result <= -53) {
        return is_copysign(0.0, x);
    }
    if (result > 0) {
        return is_asdouble((bits & UINT64_C(0x800fffffffffffff)) |
            ((uint64_t)result << 52));
    }
    x = is_asdouble((bits & UINT64_C(0x800fffffffffffff)) |
        ((uint64_t)(result + 54) << 52));
    return x * 0x1p-54;
}
static IS_FN double is_scalbn(double x, int n) {
    return is_ldexp(x, n);
}

static IS_FN int is_clz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll(x);
#else
    return __builtin_clzll(x);
#endif
}
static IS_FN int is_ctz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}
static IS_FN double is_math_oflow(uint32_t sign) {
    return is_asdouble(UINT64_C(0x7ff0000000000000) | ((uint64_t)!!sign << 63));
}
static IS_FN double is_math_uflow(uint32_t sign) {
    return is_asdouble((uint64_t)!!sign << 63);
}
static IS_FN double is_math_may_uflow(uint32_t sign) {
    return is_asdouble(((uint64_t)!!sign << 63) | 1);
}
static IS_FN double is_math_divzero(uint32_t sign) {
    return is_math_oflow(sign);
}
static IS_FN double is_math_invalid(double x) {
    return is_asdouble(UINT64_C(0x7ff8000000000000));
}
static IS_FN double is_math_edom(double x) {
    return x;
}
static IS_FN double is_math_check_oflow(double x) {
    return x;
}
static IS_FN double is_math_check_uflow(double x) {
    return x;
}

#include "../../build/isaac/isaac_libm_lgpl.h"
#endif
