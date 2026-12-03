#include "Kuiper_Example_Float32FTZ.h"
#include <cstring>
#include <vector>

#define FTZ_API(name) Kuiper_Example_Float32FTZ_##name

static float from_bits(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static uint32_t to_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

static void check_bits(const char *name, uint32_t i, float got, float expected)
{
    if (to_bits(got) != to_bits(expected)) {
        fprintf(stderr, "%s[%u]: got 0x%08x, expected 0x%08x\n", name, i,
            to_bits(got), to_bits(expected));
        exit(1);
    }
}

// The PTX nvcc -ftz=true (--use_fast_math) emits for fmaxf, fminf and
// `x < y ? 1.0f : 0.0f`.
__global__ void reference(const float *inputs, float *outputs, uint32_t n)
{
    for (uint32_t i = threadIdx.x + blockIdx.x * blockDim.x; i < n;
        i += blockDim.x * gridDim.x) {
        float x = inputs[2 * i], y = inputs[2 * i + 1], zero = 0.0f;
        float relu, lt, le, eq, fmax, fmin;
        asm("max.ftz.f32 %0, %1, %2;" : "=f"(relu) : "f"(x), "f"(zero));
        asm("{ .reg .pred p; setp.lt.ftz.f32 p, %1, %2; "
            "selp.f32 %0, 0f3F800000, 0f00000000, p; }"
            : "=f"(lt)
            : "f"(x), "f"(y));
        asm("{ .reg .pred p; setp.le.ftz.f32 p, %1, %2; "
            "selp.f32 %0, 0f3F800000, 0f00000000, p; }"
            : "=f"(le)
            : "f"(x), "f"(y));
        asm("{ .reg .pred p; setp.eq.ftz.f32 p, %1, %2; "
            "selp.f32 %0, 0f3F800000, 0f00000000, p; }"
            : "=f"(eq)
            : "f"(x), "f"(y));
        asm("max.ftz.f32 %0, %1, %2;" : "=f"(fmax) : "f"(x), "f"(y));
        asm("min.ftz.f32 %0, %1, %2;" : "=f"(fmin) : "f"(x), "f"(y));
        outputs[6 * i] = relu;
        outputs[6 * i + 1] = lt;
        outputs[6 * i + 2] = le;
        outputs[6 * i + 3] = eq;
        outputs[6 * i + 4] = fmax;
        outputs[6 * i + 5] = fmin;
    }
}

int main()
{
    const uint32_t special[] = {
        0,
        0x80000000,
        1,
        0x80000001,
        0x00000002,
        0x007fffff,
        0x807fffff,
        0x00800000,
        0x80800000,
        0x3f800000,
        0xbf800000,
        0x7f7fffff,
        0xff7fffff,
        0x7f800000,
        0xff800000,
        0x7fc00000,
        0x7fc00001,
        0xffc12345,
        0x7f800001,
    };
    std::vector<float> inputs;
    for (uint32_t x : special)
        for (uint32_t y : special) {
            inputs.push_back(from_bits(x));
            inputs.push_back(from_bits(y));
        }
    uint32_t state = 0x13579bdf;
    for (uint32_t i = 0; i < 65536 * 2; ++i) {
        state = state * 1664525u + 1013904223u;
        // Every fourth value is subnormal or zero.
        inputs.push_back(from_bits(i % 4 ? state : state & 0x807fffffu));
    }
    uint32_t n = static_cast<uint32_t>(inputs.size() / 2);
    float guard = from_bits(0x7fc12345);
    std::vector<float> expected(6 * n), relu(2 * n + 2, guard),
        compared(5 * n + 2, guard);
    float *device_inputs, *device_expected, *device_relu, *device_compared;
    MUST(cudaMalloc(&device_inputs, inputs.size() * sizeof(float)));
    MUST(cudaMalloc(&device_expected, expected.size() * sizeof(float)));
    MUST(cudaMalloc(&device_relu, relu.size() * sizeof(float)));
    MUST(cudaMalloc(&device_compared, compared.size() * sizeof(float)));
    MUST(cudaMemcpy(device_inputs, inputs.data(), inputs.size() * sizeof(float),
        cudaMemcpyHostToDevice));
    MUST(cudaMemcpy(device_relu, relu.data(), relu.size() * sizeof(float),
        cudaMemcpyHostToDevice));
    MUST(cudaMemcpy(device_compared, compared.data(),
        compared.size() * sizeof(float), cudaMemcpyHostToDevice));
    reference<<<128, 128>>>(device_inputs, device_expected, n);
    MUST(cudaGetLastError());
    FTZ_API(relu_array)(2 * n, device_inputs, device_relu + 1);
    FTZ_API(compare)(n, device_inputs, device_compared + 1);
    MUST(cudaMemcpy(expected.data(), device_expected,
        expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
    MUST(cudaMemcpy(relu.data(), device_relu, relu.size() * sizeof(float),
        cudaMemcpyDeviceToHost));
    MUST(cudaMemcpy(compared.data(), device_compared,
        compared.size() * sizeof(float), cudaMemcpyDeviceToHost));
    unsigned flushed = 0;
    for (uint32_t i = 0; i < n; ++i) {
        check_bits("relu", i, relu[2 * i + 1], expected[6 * i]);
        check_bits("lt_ftz", i, compared[5 * i + 1], expected[6 * i + 1]);
        check_bits("lte_ftz", i, compared[5 * i + 2], expected[6 * i + 2]);
        check_bits("eq_ftz", i, compared[5 * i + 3], expected[6 * i + 3]);
        check_bits("fmax_ftz", i, compared[5 * i + 4], expected[6 * i + 4]);
        check_bits("fmin_ftz", i, compared[5 * i + 5], expected[6 * i + 5]);
        uint32_t x = to_bits(inputs[2 * i]);
        flushed += x && x < 0x00800000 && to_bits(relu[2 * i + 1]) == 0;
    }
    // Host fallbacks compute the same flushed operations.
    for (uint32_t i = 0; i < n; ++i) {
        float x = inputs[2 * i], y = inputs[2 * i + 1];
        check_bits(
            "host fmax_ftz", i, kpr_f32_fmax_ftz(x, y), expected[6 * i + 4]);
        check_bits(
            "host fmin_ftz", i, kpr_f32_fmin_ftz(x, y), expected[6 * i + 5]);
        check_bits("host lt_ftz", i, kpr_f32_lt_ftz(x, y) ? 1.0f : 0.0f,
            expected[6 * i + 1]);
        check_bits("host lte_ftz", i, kpr_f32_lte_ftz(x, y) ? 1.0f : 0.0f,
            expected[6 * i + 2]);
        check_bits("host eq_ftz", i, kpr_f32_eq_ftz(x, y) ? 1.0f : 0.0f,
            expected[6 * i + 3]);
    }
    check_bits(
        "positive subnormal flushes", 0, kpr_f32_flush_ftz(from_bits(1)), 0.0f);
    check_bits("negative subnormal flushes", 0,
        kpr_f32_flush_ftz(from_bits(0x807fffff)), -0.0f);
    check_bits("NaN payload is kept", 0,
        kpr_f32_flush_ftz(from_bits(0xffc12345)), from_bits(0xffc12345));
    check_bits("leading guard", 0, relu.front(), guard);
    check_bits("trailing guard", 0, relu.back(), guard);
    check_bits("leading guard", 1, compared.front(), guard);
    check_bits("trailing guard", 1, compared.back(), guard);
    if (!flushed) {
        fprintf(stderr, "missing positive subnormal coverage\n");
        exit(1);
    }
    MUST(cudaFree(device_compared));
    MUST(cudaFree(device_relu));
    MUST(cudaFree(device_expected));
    MUST(cudaFree(device_inputs));
    puts("Float32 FTZ checks passed.");
}
