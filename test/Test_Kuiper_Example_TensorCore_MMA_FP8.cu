#include "test-common.h"
#include <cstring>

#include "Kuiper_Example_TensorCore_MMA_FP8.cu"

// Per-warp regions; the strided case uses subtile (1,1) of 32x64 A,
// 64x16 (column-major) B and 32x16 C.
static constexpr int A_SIZE = 2048;
static constexpr int B_SIZE = 1024;
static constexpr int C_SIZE = 512;

__global__ void mma_test(uint8_t *a, uint8_t *b, float *c, bool e5m2)
{
    unsigned t =
        threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned warp = t / 32;
    if (e5m2)
        Kuiper_Example_TensorCore_MMA_FP8_accumulate_twice_e5m2(
            (__nv_fp8_e5m2 *) a + warp * A_SIZE,
            (__nv_fp8_e5m2 *) b + warp * B_SIZE, c + warp * C_SIZE);
    else
        Kuiper_Example_TensorCore_MMA_FP8_multiply_e4m3(
            (__nv_fp8_e4m3 *) a + warp * A_SIZE,
            (__nv_fp8_e4m3 *) b + warp * B_SIZE, c + warp * C_SIZE);
}

// Independent element-index formulation of the documented PTX m16n8k32
// fragment map; it does not use the implementation's helpers.
__global__ void mma_reference(
    const uint8_t *a, const uint8_t *b, float *c, bool e5m2)
{
    unsigned t =
        threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned lane = t % 32, group = lane / 4, thread = lane % 4;
    a += (t / 32) * A_SIZE + (e5m2 ? 1056 : 0);
    b += (t / 32) * B_SIZE + (e5m2 ? 544 : 0);
    c += (t / 32) * C_SIZE + (e5m2 ? 264 : 0);
    unsigned lda = e5m2 ? 64 : 32, ldb = e5m2 ? 64 : 32, ldc = e5m2 ? 16 : 8;
    uint32_t ar[4] = {}, br[2] = {};
    float d[4];
    for (unsigned i = 0; i < 16; ++i) {
        unsigned row = group + ((i % 8 >= 4) ? 8 : 0);
        unsigned col = thread * 4 + i % 4 + ((i >= 8) ? 16 : 0);
        ar[i / 4] |= uint32_t(a[row * lda + col]) << (8 * (i % 4));
    }
    for (unsigned i = 0; i < 8; ++i) {
        unsigned row = thread * 4 + i % 4 + ((i >= 4) ? 16 : 0);
        br[i / 4] |= uint32_t(b[group * ldb + row]) << (8 * (i % 4));
    }
    for (unsigned i = 0; i < 4; ++i) {
        unsigned row = group + ((i >= 2) ? 8 : 0);
        unsigned col = 2 * thread + i % 2;
        d[i] = e5m2 ? c[row * ldc + col] : 0.0f;
    }
    if (e5m2) {
        for (int step = 0; step < 2; ++step)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(ar[0]), "r"(ar[1]), "r"(ar[2]), "r"(ar[3]), "r"(br[0]),
                "r"(br[1]));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(ar[0]), "r"(ar[1]), "r"(ar[2]), "r"(ar[3]), "r"(br[0]),
            "r"(br[1]));
    }
    for (unsigned i = 0; i < 4; ++i) {
        unsigned row = group + ((i >= 2) ? 8 : 0);
        unsigned col = 2 * thread + i % 2;
        c[row * ldc + col] = d[i];
    }
}

static uint32_t bits(float value)
{
    uint32_t result;
    memcpy(&result, &value, sizeof result);
    return result;
}

static uint8_t fp8_bits(float x, bool e5m2)
{
    return __nv_cvt_float_to_fp8(
        x, __NV_SATFINITE, e5m2 ? __NV_E5M2 : __NV_E4M3);
}

static float fp8_value(uint8_t x, bool e5m2)
{
    __half_raw h = __nv_cvt_fp8_to_halfraw(x, e5m2 ? __NV_E5M2 : __NV_E4M3);
    return __half2float(__half(h));
}

int main()
{
    int device;
    cudaDeviceProp properties;
    MUST(cudaGetDevice(&device));
    MUST(cudaGetDeviceProperties(&properties, device));
    if (properties.major * 10 + properties.minor < 89) {
        fprintf(stderr, "MMA FP8/F32 requires sm_89 or newer.\n");
        return 1;
    }

    static uint8_t a[2 * A_SIZE], b[2 * B_SIZE];
    static float initial[2 * C_SIZE], result[2 * C_SIZE], reference[2 * C_SIZE];
    uint8_t *da, *db;
    float *dc, *dr;
    MUST(cudaMalloc(&da, sizeof a));
    MUST(cudaMalloc(&db, sizeof b));
    MUST(cudaMalloc(&dc, sizeof result));
    MUST(cudaMalloc(&dr, sizeof reference));
    // Finite values include subnormals, the largest finite values and
    // signed zeros; special values add infinities (E5M2) and NaNs.
    const uint8_t finite[] = {
        0x38, 0xb0, 0x39, 0x01, 0x81, 0x00, 0x80, 0x7e, 0xfe, 0x4a, 0x33, 0x07};
    const uint8_t special_e4m3[] = {0x38, 0xb8, 0x00, 0x80, 0x7f, 0xff, 0x7e};
    const uint8_t special_e5m2[] = {0x3c, 0xbc, 0x00, 0x80, 0x7c, 0xfc, 0x7e};
    for (int mode = 0; mode < 3; ++mode) {
        for (int e5m2 = 0; e5m2 < 2; ++e5m2) {
            const uint8_t *special = e5m2 ? special_e5m2 : special_e4m3;
            for (int i = 0; i < 2 * A_SIZE; ++i)
                a[i] = mode == 0
                           ? fp8_bits(float((i * 7 + i / 32) % 7 - 3), e5m2)
                       : mode == 1 ? finite[(i * 7 + i / 32) % 12]
                                   : special[(i * 3 + i / 32) % 7];
            for (int i = 0; i < 2 * B_SIZE; ++i)
                b[i] = mode == 0
                           ? fp8_bits(float((i * 3 + i / 64) % 7 - 3), e5m2)
                       : mode == 1 ? finite[(i * 5 + i / 64) % 12]
                                   : special[(i * 5 + i / 64) % 7];
            for (int i = 0; i < 2 * C_SIZE; ++i)
                initial[i] = float(i % 13 - 6);
            MUST(cudaMemcpy(da, a, sizeof a, cudaMemcpyHostToDevice));
            MUST(cudaMemcpy(db, b, sizeof b, cudaMemcpyHostToDevice));
            MUST(cudaMemcpy(
                dc, initial, sizeof initial, cudaMemcpyHostToDevice));
            MUST(cudaMemcpy(
                dr, initial, sizeof initial, cudaMemcpyHostToDevice));
            // Two independent warps in a three-dimensional block.
            mma_test<<<1, dim3(16, 2, 2)>>>(da, db, dc, e5m2 != 0);
            MUST(cudaGetLastError());
            mma_reference<<<1, dim3(16, 2, 2)>>>(da, db, dr, e5m2 != 0);
            MUST(cudaGetLastError());
            MUST(cudaMemcpy(result, dc, sizeof result, cudaMemcpyDeviceToHost));
            MUST(cudaMemcpy(
                reference, dr, sizeof reference, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 2 * C_SIZE; ++i) {
                if (bits(result[i]) != bits(reference[i])) {
                    fprintf(stderr,
                        "MMA FP8 mismatch: mode=%d e5m2=%d index=%d "
                        "got=0x%08x expected=0x%08x\n",
                        mode, e5m2, i, bits(result[i]), bits(reference[i]));
                    return 1;
                }
            }
            // Small integers admit an exact oracle independent of PTX.
            if (mode != 0)
                continue;
            for (int warp = 0; warp < 2; ++warp)
                for (int row = 0; row < 16; ++row)
                    for (int col = 0; col < 8; ++col) {
                        float product = 0;
                        for (int k = 0; k < 32; ++k) {
                            int ai = warp * A_SIZE + (e5m2 ? 1056 : 0) +
                                     row * (e5m2 ? 64 : 32) + k;
                            int bi = warp * B_SIZE + (e5m2 ? 544 : 0) +
                                     col * (e5m2 ? 64 : 32) + k;
                            product +=
                                fp8_value(a[ai], e5m2) * fp8_value(b[bi], e5m2);
                        }
                        int i = warp * C_SIZE + (e5m2 ? 264 : 0) +
                                row * (e5m2 ? 16 : 8) + col;
                        float expected =
                            e5m2 ? initial[i] + 2 * product : product;
                        if (result[i] != expected) {
                            fprintf(stderr,
                                "MMA FP8 integer oracle mismatch: e5m2=%d at "
                                "%d\n",
                                e5m2, i);
                            return 1;
                        }
                    }
            // Output outside the written tile stays untouched.
            for (int i = 0; i < 2 * C_SIZE; ++i) {
                int j = i % C_SIZE, row = e5m2 ? j / 16 : j / 8,
                    col = e5m2 ? j % 16 : j % 8;
                bool inside = e5m2 ? (row >= 16 && col >= 8) : j < 128;
                if (!inside && bits(result[i]) != bits(initial[i])) {
                    fprintf(stderr, "MMA FP8 wrote padding at %d\n", i);
                    return 1;
                }
            }
        }
    }
    MUST(cudaFree(da));
    MUST(cudaFree(db));
    MUST(cudaFree(dc));
    MUST(cudaFree(dr));
    puts("MMA FP8/F32 16x8x32: OK");
    return 0;
}
