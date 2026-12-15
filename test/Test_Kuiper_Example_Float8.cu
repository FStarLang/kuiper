/*
 * FP8 test: checks every extracted FP8 operation and cast on all bit
 * patterns (all pairs for arithmetic) against a reference that decodes the
 * formats by hand and rounds by searching all 256 values. The same checks
 * run on the device through the include/kuiper/fp8.h helpers.
 */

#include "Kuiper_Example_Float8.h"
#include <math.h>
#include <stdio.h>
#include <stdint.h>

enum fmt { E4M3, E5M2 };

static double decode(fmt f, uint8_t b)
{
    int s = b >> 7;
    double v;
    if (f == E4M3) {
        int e = (b >> 3) & 15, m = b & 7;
        if (e == 15 && m == 7)
            return NAN;
        v = e == 0 ? ldexp(m / 8.0, -6) : ldexp(1 + m / 8.0, e - 7);
    } else {
        int e = (b >> 2) & 31, m = b & 3;
        if (e == 31) {
            if (m)
                return NAN;
            v = INFINITY;
        } else
            v = e == 0 ? ldexp(m / 4.0, -14) : ldexp(1 + m / 4.0, e - 15);
    }
    return s ? -v : v;
}

/* Round to nearest even. E4M3 saturates; E5M2 saturates when [sat] and
 * otherwise overflows to infinity like IEEE. */
static uint8_t encode(fmt f, double v, bool sat)
{
    if (isnan(v))
        return f == E4M3 ? 0x7F : 0x7E;
    uint8_t sign = signbit(v) ? 0x80 : 0;
    double a = fabs(v);
    double max = f == E4M3 ? 448 : 57344;
    if (f == E5M2 && !sat && a >= 61440)
        return sign | 0x7C;
    if (a > max)
        a = max;
    uint8_t best = 0;
    double berr = INFINITY;
    for (int b = 0; b < 128; b++) {
        double c = decode(f, b);
        if (isnan(c) || isinf(c))
            continue;
        double err = fabs(c - a);
        if (err < berr || (err == berr && (b & 1) == 0)) {
            best = b;
            berr = err;
        }
    }
    return sign | best;
}

static bool same(fmt f, uint8_t got, uint8_t want)
{
    return got == want || (isnan(decode(f, got)) && isnan(decode(f, want)));
}

static double bits_f16(uint16_t b)
{
    __half_raw r;
    r.x = b;
    return __half2float(__half(r));
}
static double bits_bf16(uint16_t b)
{
    __nv_bfloat16_raw r;
    r.x = b;
    return __bfloat162float(__nv_bfloat16(r));
}

enum { ADD, SUB, MUL, DIV, NOPS };

static uint8_t ref_op(fmt f, int op, uint8_t x, uint8_t y)
{
    float a = decode(f, x), b = decode(f, y), r;
    switch (op) {
    case ADD:
        r = a + b;
        break;
    case SUB:
        r = a - b;
        break;
    case MUL:
        r = a * b;
        break;
    default:
        r = a / b;
        break;
    }
    return encode(f, r, f == E4M3);
}

static int n_fail = 0, n_checks = 0;

static void check(bool ok, const char *what, int x, int y, int got, int want)
{
    n_checks++;
    if (!ok && n_fail++ < 20)
        printf("FAIL %s x=0x%02x y=0x%02x got=0x%02x want=0x%02x\n", what, x, y,
            got, want);
}

#define DEV_OPS(T, CT)                                                         \
    __global__ void dev_ops_##T(uint8_t *out, uint8_t *un)                     \
    {                                                                          \
        int x = blockIdx.x, y = threadIdx.x;                                   \
        CT a = kpr_fp8##T##_of_bits(x), b = kpr_fp8##T##_of_bits(y);           \
        uint8_t *o = out + 4 * (256 * x + y);                                  \
        o[ADD] = kpr_fp8##T##_to_bits(kpr_fp8##T##_add(a, b));                 \
        o[SUB] = kpr_fp8##T##_to_bits(kpr_fp8##T##_sub(a, b));                 \
        o[MUL] = kpr_fp8##T##_to_bits(kpr_fp8##T##_mul(a, b));                 \
        o[DIV] = kpr_fp8##T##_to_bits(kpr_fp8##T##_div(a, b));                 \
        if (y == 0) {                                                          \
            un[3 * x] = kpr_fp8##T##_to_bits(kpr_fp8##T##_neg(a));             \
            un[3 * x + 1] = kpr_fp8##T##_to_bits(kpr_fp8##T##_sqrt(a));        \
            un[3 * x + 2] = kpr_fp8##T##_to_bits(                              \
                kpr_cast_f32_to_##T(kpr_cast_##T##_to_f32(a) * 1.0625f));      \
        }                                                                      \
    }
DEV_OPS(e4m3, __nv_fp8_e4m3)
DEV_OPS(e5m2, __nv_fp8_e5m2)

#define HOST_CHECKS(T, F, CT)                                                  \
    static void host_##T(void)                                                 \
    {                                                                          \
        typedef CT t;                                                          \
        for (int x = 0; x < 256; x++) {                                        \
            t a = Kuiper_Example_Float8_##T##_of_bits(x);                      \
            double da = decode(F, x);                                          \
            check(Kuiper_Example_Float8_##T##_to_bits(a) == x, #T " bits", x,  \
                0, Kuiper_Example_Float8_##T##_to_bits(a), x);                 \
            /* widening is exact */                                            \
            double w[4] = {                                                    \
                __half2float(Kuiper_Example_Float8_##T##_to_f16(a)),           \
                __bfloat162float(Kuiper_Example_Float8_##T##_to_bf16(a)),      \
                Kuiper_Example_Float8_##T##_to_f32(a),                         \
                Kuiper_Example_Float8_##T##_to_f64(a)};                        \
            for (int i = 0; i < 4; i++)                                        \
                check(w[i] == da || (isnan(w[i]) && isnan(da)), #T " widen",   \
                    x, i, 0, 0);                                               \
            uint8_t ng = Kuiper_Example_Float8_##T##_to_bits(                  \
                Kuiper_Example_Float8_##T##_neg(a));                           \
            check(ng == (x ^ 0x80), #T " neg", x, 0, ng, x ^ 0x80);            \
            uint8_t sq = Kuiper_Example_Float8_##T##_to_bits(                  \
                Kuiper_Example_Float8_##T##_sqrt(a));                          \
            uint8_t sqw = encode(F, sqrtf((float) da), F == E4M3);             \
            check(same(F, sq, sqw), #T " sqrt", x, 0, sq, sqw);                \
            for (int y = 0; y < 256; y++) {                                    \
                t b = Kuiper_Example_Float8_##T##_of_bits(y);                  \
                double db = decode(F, y);                                      \
                t r[NOPS] = {Kuiper_Example_Float8_##T##_add(a, b),            \
                    Kuiper_Example_Float8_##T##_sub(a, b),                     \
                    Kuiper_Example_Float8_##T##_mul(a, b),                     \
                    Kuiper_Example_Float8_##T##_div(a, b)};                    \
                for (int op = 0; op < NOPS; op++) {                            \
                    uint8_t g = Kuiper_Example_Float8_##T##_to_bits(r[op]);    \
                    uint8_t want = ref_op(F, op, x, y);                        \
                    check(same(F, g, want), #T " arith", x, y, g, want);       \
                }                                                              \
                check(Kuiper_Example_Float8_##T##_lt(a, b) == (da < db),       \
                    #T " lt", x, y, 0, 0);                                     \
                check(Kuiper_Example_Float8_##T##_eq(a, b) == (da == db),      \
                    #T " eq", x, y, 0, 0);                                     \
                check(Kuiper_Example_Float8_##T##_bit_eq(a, b) == (x == y),    \
                    #T " bit_eq", x, y, 0, 0);                                 \
            }                                                                  \
        }                                                                      \
        /* narrowing from every f16 and bf16 value, and from f32/f64 near      \
           every FP8 value and midpoint */                                     \
        for (int h = 0; h < 65536; h++) {                                      \
            __half_raw hr;                                                     \
            hr.x = h;                                                          \
            uint8_t g = Kuiper_Example_Float8_##T##_to_bits(                   \
                Kuiper_Example_Float8_f16_to_##T(__half(hr)));                 \
            uint8_t want = encode(F, bits_f16(h), true);                       \
            check(same(F, g, want), "f16->" #T, h & 255, h >> 8, g, want);     \
            __nv_bfloat16_raw br;                                              \
            br.x = h;                                                          \
            g = Kuiper_Example_Float8_##T##_to_bits(                           \
                Kuiper_Example_Float8_bf16_to_##T(__nv_bfloat16(br)));         \
            want = encode(F, bits_bf16(h), true);                              \
            check(same(F, g, want), "bf16->" #T, h & 255, h >> 8, g, want);    \
        }                                                                      \
        for (int x = 0; x < 256; x++) {                                        \
            double v = decode(F, x);                                           \
            if (isnan(v) || isinf(v))                                          \
                continue;                                                      \
            double nxt = decode(F, x + 1 < 256 ? x + 1 : x);                   \
            double pts[5] = {v, nextafter(v, 0), nextafter(v, INFINITY),       \
                isnan(nxt) || isinf(nxt) ? v * 1.1 : (v + nxt) / 2, v * 3};    \
            for (int i = 0; i < 5; i++) {                                      \
                float pf = (float) pts[i];                                     \
                uint8_t g = Kuiper_Example_Float8_##T##_to_bits(               \
                    Kuiper_Example_Float8_f32_to_##T(pf));                     \
                uint8_t want = encode(F, pf, true);                            \
                check(same(F, g, want), "f32->" #T, x, i, g, want);            \
                g = Kuiper_Example_Float8_##T##_to_bits(                       \
                    Kuiper_Example_Float8_f64_to_##T(pts[i]));                 \
                want = encode(F, pts[i], true);                                \
                check(same(F, g, want), "f64->" #T, x, i, g, want);            \
            }                                                                  \
        }                                                                      \
        /* constants */                                                        \
        check(decode(F, Kuiper_Example_Float8_##T##_to_bits(                   \
                            Kuiper_Example_Float8_##T##_one())) == 1.0,        \
            #T " one", 0, 0, 0, 0);                                            \
        check(Kuiper_Example_Float8_##T##_to_bits(                             \
                  Kuiper_Example_Float8_##T##_largest()) ==                    \
                  (F == E4M3 ? 0x7E : 0x7B),                                   \
            #T " largest", 0, 0, 0, 0);                                        \
        check(Kuiper_Example_Float8_##T##_to_bits(                             \
                  Kuiper_Example_Float8_##T##_infinity()) ==                   \
                  (F == E4M3 ? 0x7E : 0x7C),                                   \
            #T " infinity", 0, 0, 0, 0);                                       \
        check(Kuiper_Example_Float8_##T##_to_bits(                             \
                  Kuiper_Example_Float8_##T##_lit()) == encode(F, 0.3f, true), \
            #T " literal", 0, 0, 0, 0);                                        \
        for (int n = -600; n <= 600; n += 7)                                   \
            check(same(F,                                                      \
                      Kuiper_Example_Float8_##T##_to_bits(                     \
                          Kuiper_Example_Float8_##T##_of_int(n)),              \
                      encode(F, (float) n, F == E4M3)),                        \
                #T " of_int", n & 255, 0, 0, 0);                               \
    }                                                                          \
    static void dev_##T(void)                                                  \
    {                                                                          \
        uint8_t *d_out, *d_un;                                                 \
        static uint8_t out[4 * 65536], un[3 * 256];                            \
        cudaMalloc(&d_out, sizeof out);                                        \
        cudaMalloc(&d_un, sizeof un);                                          \
        dev_ops_##T<<<256, 256>>>(d_out, d_un);                                \
        cudaMemcpy(out, d_out, sizeof out, cudaMemcpyDeviceToHost);            \
        cudaMemcpy(un, d_un, sizeof un, cudaMemcpyDeviceToHost);               \
        cudaFree(d_out);                                                       \
        cudaFree(d_un);                                                        \
        for (int x = 0; x < 256; x++) {                                        \
            for (int y = 0; y < 256; y++)                                      \
                for (int op = 0; op < NOPS; op++) {                            \
                    uint8_t g = out[4 * (256 * x + y) + op],                   \
                            want = ref_op(F, op, x, y);                        \
                    check(same(F, g, want), "device " #T " arith", x, y, g,    \
                        want);                                                 \
                }                                                              \
            double da = decode(F, x);                                          \
            check(un[3 * x] == (x ^ 0x80), "device " #T " neg", x, 0,          \
                un[3 * x], x ^ 0x80);                                          \
            uint8_t w = encode(F, sqrtf((float) da), F == E4M3);               \
            check(same(F, un[3 * x + 1], w), "device " #T " sqrt", x, 0,       \
                un[3 * x + 1], w);                                             \
            w = encode(F, (float) da * 1.0625f, true);                         \
            check(same(F, un[3 * x + 2], w), "device " #T " cast", x, 0,       \
                un[3 * x + 2], w);                                             \
        }                                                                      \
    }
HOST_CHECKS(e4m3, E4M3, __nv_fp8_e4m3)
HOST_CHECKS(e5m2, E5M2, __nv_fp8_e5m2)

static void e8m0(void)
{
    for (int x = 0; x < 256; x++) {
        __nv_fp8_e8m0 a = Kuiper_Example_Float8_e8m0_of_bits(x);
        check(Kuiper_Example_Float8_e8m0_to_bits(a) == x, "e8m0 bits", x, 0, 0,
            0);
        float v = Kuiper_Example_Float8_e8m0_to_f32(a);
        check(x == 255 ? isnan(v) : v == ldexpf(1.0f, x - 127), "e8m0->f32", x,
            0, 0, 0);
        if (x == 255)
            continue;
        /* rounds up to a power of two */
        float p = ldexpf(1.0f, x - 127);
        int up = x < 254 ? x + 1 : 254;
        check(Kuiper_Example_Float8_e8m0_to_bits(
                  Kuiper_Example_Float8_f32_to_e8m0(p)) == x,
            "f32->e8m0 exact", x, 0, 0, 0);
        uint8_t g = Kuiper_Example_Float8_e8m0_to_bits(
            Kuiper_Example_Float8_f32_to_e8m0(p * 1.25f));
        if (p * 1.25f < INFINITY)
            check(g == up, "f32->e8m0 up", x, 0, g, up);
    }
}

int main()
{
    host_e4m3();
    host_e5m2();
    e8m0();
    dev_e4m3();
    dev_e5m2();
    if (n_fail == 0)
        printf("all FP8 checks OK\n"), fprintf(stderr, "%d checks\n", n_checks);
    else
        printf("%d of %d FP8 checks failed\n", n_fail, n_checks);
    return n_fail != 0;
}
