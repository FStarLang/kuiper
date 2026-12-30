#ifndef KUIPER_FP8_H
#define KUIPER_FP8_H 1

/*
 * FP8 types: E4M3 (__nv_fp8_e4m3), E5M2 (__nv_fp8_e5m2), E8M0 (__nv_fp8_e8m0).
 *
 * CUDA has no FP8 arithmetic, so each operation converts to float, computes
 * there, and rounds back to nearest even. E4M3 results saturate to +-448
 * (__NV_SATFINITE); E5M2 results do not saturate (__NV_NOSAT), so overflow
 * gives an infinity. Negation flips the sign bit. Casts from wider floats
 * saturate for both, like the PTX cvt instruction and the CUDA constructors.
 *
 * The extraction plugin emits these names, so they must stay in sync with
 * extraction/ExtractKuiper.fst.
 */

#include <stdint.h>
#include <math.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define KPR_FP8_FN static __host__ __device__ __forceinline__

#define KPR_FP8_TYPE(T, CT, INTERP, ARITH_SAT)                                  \
KPR_FP8_FN CT kpr_fp8##T##_of_bits(uint8_t b) { CT r; r.__x = b; return r; }  \
KPR_FP8_FN uint8_t kpr_fp8##T##_to_bits(CT x) { return x.__x; }               \
KPR_FP8_FN float kpr_fp8##T##_to_f32(CT x) { return (float)x; }              \
KPR_FP8_FN CT kpr_fp8##T##_of_f32(float f)                                    \
{ return kpr_fp8##T##_of_bits(__nv_cvt_float_to_fp8(f, ARITH_SAT, INTERP)); } \
KPR_FP8_FN CT kpr_fp8##T##_add(CT x, CT y)                                    \
{ return kpr_fp8##T##_of_f32((float)x + (float)y); }                          \
KPR_FP8_FN CT kpr_fp8##T##_sub(CT x, CT y)                                    \
{ return kpr_fp8##T##_of_f32((float)x - (float)y); }                          \
KPR_FP8_FN CT kpr_fp8##T##_mul(CT x, CT y)                                    \
{ return kpr_fp8##T##_of_f32((float)x * (float)y); }                          \
KPR_FP8_FN CT kpr_fp8##T##_div(CT x, CT y)                                    \
{ return kpr_fp8##T##_of_f32((float)x / (float)y); }                          \
KPR_FP8_FN CT kpr_fp8##T##_neg(CT x)                                          \
{ return kpr_fp8##T##_of_bits((uint8_t)(x.__x ^ 0x80u)); }                    \
KPR_FP8_FN bool kpr_fp8##T##_eq(CT x, CT y) { return (float)x == (float)y; }  \
KPR_FP8_FN bool kpr_fp8##T##_lt(CT x, CT y) { return (float)x < (float)y; }   \
KPR_FP8_FN bool kpr_fp8##T##_lte(CT x, CT y) { return (float)x <= (float)y; } \
KPR_FP8_FN bool kpr_fp8##T##_bit_eq(CT x, CT y) { return x.__x == y.__x; }    \
KPR_FP8_FN CT kpr_fp8##T##_of_int(long long n)                                \
{ return kpr_fp8##T##_of_f32((float)n); }

#define KPR_FP8_MATH(T, CT) \
KPR_FP8_FN CT kpr_fp8##T##_sqrt(CT x) { return kpr_fp8##T##_of_f32(sqrtf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_rsqrt(CT x) { return kpr_fp8##T##_of_f32(rsqrtf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_sin(CT x) { return kpr_fp8##T##_of_f32(sinf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_cos(CT x) { return kpr_fp8##T##_of_f32(cosf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_tan(CT x) { return kpr_fp8##T##_of_f32(tanf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_asin(CT x) { return kpr_fp8##T##_of_f32(asinf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_acos(CT x) { return kpr_fp8##T##_of_f32(acosf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_atan(CT x) { return kpr_fp8##T##_of_f32(atanf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_sinh(CT x) { return kpr_fp8##T##_of_f32(sinhf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_cosh(CT x) { return kpr_fp8##T##_of_f32(coshf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_tanh(CT x) { return kpr_fp8##T##_of_f32(tanhf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_ceil(CT x) { return kpr_fp8##T##_of_f32(ceilf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_floor(CT x) { return kpr_fp8##T##_of_f32(floorf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_round(CT x) { return kpr_fp8##T##_of_f32(roundf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_fabs(CT x) { return kpr_fp8##T##_of_f32(fabsf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_erf(CT x) { return kpr_fp8##T##_of_f32(erff((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_log2(CT x) { return kpr_fp8##T##_of_f32(log2f((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_log10(CT x) { return kpr_fp8##T##_of_f32(log10f((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_exp2(CT x) { return kpr_fp8##T##_of_f32(exp2f((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_fexp(CT x) { return kpr_fp8##T##_of_f32(expf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_flog(CT x) { return kpr_fp8##T##_of_f32(logf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_fexpm1(CT x) { return kpr_fp8##T##_of_f32(expm1f((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_flog1p(CT x) { return kpr_fp8##T##_of_f32(log1pf((float)x)); } \
KPR_FP8_FN CT kpr_fp8##T##_pow(CT x, CT y) { return kpr_fp8##T##_of_f32(powf((float)x, (float)y)); } \
KPR_FP8_FN CT kpr_fp8##T##_atan2(CT x, CT y) { return kpr_fp8##T##_of_f32(atan2f((float)x, (float)y)); } \
KPR_FP8_FN CT kpr_fp8##T##_fmin(CT x, CT y) { return kpr_fp8##T##_of_f32(fminf((float)x, (float)y)); } \
KPR_FP8_FN CT kpr_fp8##T##_fmax(CT x, CT y) { return kpr_fp8##T##_of_f32(fmaxf((float)x, (float)y)); } \
KPR_FP8_FN CT kpr_fp8##T##_fmod(CT x, CT y) { return kpr_fp8##T##_of_f32(fmodf((float)x, (float)y)); } \
KPR_FP8_FN CT kpr_fp8##T##_copysign(CT x, CT y) { return kpr_fp8##T##_of_f32(copysignf((float)x, (float)y)); } \
KPR_FP8_FN CT kpr_fp8##T##_fma(CT x, CT y, CT z) { return kpr_fp8##T##_of_f32(fmaf((float)x, (float)y, (float)z)); }

KPR_FP8_TYPE(e4m3, __nv_fp8_e4m3, __NV_E4M3, __NV_SATFINITE)
KPR_FP8_TYPE(e5m2, __nv_fp8_e5m2, __NV_E5M2, __NV_NOSAT)
KPR_FP8_MATH(e4m3, __nv_fp8_e4m3)
KPR_FP8_MATH(e5m2, __nv_fp8_e5m2)

/* Casts. FP8 widening is exact; narrowing uses the saturating constructors. */
#define KPR_FP8_CASTS(T, CT)                                                     \
KPR_FP8_FN __half kpr_cast_##T##_to_f16(CT x) { return (__half)x; }           \
KPR_FP8_FN __nv_bfloat16 kpr_cast_##T##_to_bf16(CT x) { return (__nv_bfloat16)x; } \
KPR_FP8_FN float kpr_cast_##T##_to_f32(CT x) { return (float)x; }             \
KPR_FP8_FN double kpr_cast_##T##_to_f64(CT x) { return (double)x; }           \
KPR_FP8_FN CT kpr_cast_f16_to_##T(__half x) { return CT(x); }                 \
KPR_FP8_FN CT kpr_cast_bf16_to_##T(__nv_bfloat16 x) { return CT(x); }         \
KPR_FP8_FN CT kpr_cast_f32_to_##T(float x) { return CT(x); }                  \
KPR_FP8_FN CT kpr_cast_f64_to_##T(double x) { return CT(x); }

KPR_FP8_CASTS(e4m3, __nv_fp8_e4m3)
KPR_FP8_CASTS(e5m2, __nv_fp8_e5m2)

KPR_FP8_FN __nv_fp8_e8m0 kpr_fp8e8m0_of_bits(uint8_t b)
{ __nv_fp8_e8m0 r; r.__x = b; return r; }
KPR_FP8_FN uint8_t kpr_fp8e8m0_to_bits(__nv_fp8_e8m0 x) { return x.__x; }
KPR_FP8_FN float kpr_cast_e8m0_to_f32(__nv_fp8_e8m0 x) { return (float)x; }
KPR_FP8_FN __nv_fp8_e8m0 kpr_cast_f32_to_e8m0(float x) { return __nv_fp8_e8m0(x); }

#endif
