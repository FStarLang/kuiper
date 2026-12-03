
#include "Kuiper_Example_Float32FTZ.h"

__global__ __launch_bounds__(1)
/**
  hoisted when extracting relu_array
*/
static void
__hoisted_relu_array_0(uint32_t n, float *inputs, float *outputs)
{
    uint32_t i = 0U;
    while (i < n) {
        uint32_t j = i;
        outputs[j] = kpr_f32_fmax_ftz(inputs[j], 0.0f);
        i = j + 1U;
    }
}

__global__ __launch_bounds__(1)
/**
  hoisted when extracting compare
*/
static void
__hoisted_compare_0(uint32_t n, float *inputs, float *outputs)
{
    uint32_t i = 0U;
    for (; i < n; i++) {
        uint32_t j = i;
        float x = inputs[2U * j];
        float y = inputs[2U * j + 1U];
        float ite;
        if (kpr_f32_lt_ftz(x, y))
            ite = 1.0f;
        else
            ite = 0.0f;
        outputs[5U * j] = ite;
        float ite0;
        if (kpr_f32_lte_ftz(x, y))
            ite0 = 1.0f;
        else
            ite0 = 0.0f;
        outputs[5U * j + 1U] = ite0;
        float ite1;
        if (kpr_f32_eq_ftz(x, y))
            ite1 = 1.0f;
        else
            ite1 = 0.0f;
        outputs[5U * j + 2U] = ite1;
        outputs[5U * j + 3U] = kpr_f32_fmax_ftz(x, y);
        outputs[5U * j + 4U] = kpr_f32_fmin_ftz(x, y);
    }
}

__global__ __launch_bounds__(1)
/**
  hoisted when extracting min_array
*/
static void
__hoisted_min_array_0(float *inputs, uint32_t n, float *output)
{
    float m = inputs[0U];
    uint32_t i = 1U;
    while (i < n) {
        uint32_t j = i;
        m = kpr_f32_select_min_ftz(m, inputs[j]);
        i = j + 1U;
    }
    output[0U] = m;
}

__global__ __launch_bounds__(1)
/**
  hoisted when extracting select
*/
static void
__hoisted_select_0(uint32_t n, float *inputs, float *outputs)
{
    uint32_t i = 0U;
    for (; i < n; i++) {
        uint32_t j = i;
        float x = inputs[2U * j];
        float y = inputs[2U * j + 1U];
        outputs[4U * j] = kpr_f32_select_min_ftz(x, y);
        outputs[4U * j + 1U] = kpr_f32_select_min_lte_ftz(x, y);
        outputs[4U * j + 2U] = kpr_f32_select_max_ftz(x, y);
        outputs[4U * j + 3U] = kpr_f32_select_max_lte_ftz(x, y);
    }
}

void Kuiper_Example_Float32FTZ_relu_array(
    uint32_t n, float *inputs, float *outputs)
{
    cudaStream_t s = KPR_FRESH_STREAM();
    KPR_KCALL(__hoisted_relu_array_0, 1U, 1U, 0U, s, n, inputs, outputs);
    MUST(cudaStreamSynchronize(s));
    MUST(cudaStreamDestroy(s));
}

void Kuiper_Example_Float32FTZ_compare(
    uint32_t n, float *inputs, float *outputs)
{
    cudaStream_t s = KPR_FRESH_STREAM();
    KPR_KCALL(__hoisted_compare_0, 1U, 1U, 0U, s, n, inputs, outputs);
    MUST(cudaStreamSynchronize(s));
    MUST(cudaStreamDestroy(s));
}

void Kuiper_Example_Float32FTZ_min_array(
    uint32_t n, float *inputs, float *output)
{
    cudaStream_t s = KPR_FRESH_STREAM();
    KPR_KCALL(__hoisted_min_array_0, 1U, 1U, 0U, s, inputs, n, output);
    MUST(cudaStreamSynchronize(s));
    MUST(cudaStreamDestroy(s));
}

void Kuiper_Example_Float32FTZ_select(uint32_t n, float *inputs, float *outputs)
{
    cudaStream_t s = KPR_FRESH_STREAM();
    KPR_KCALL(__hoisted_select_0, 1U, 1U, 0U, s, n, inputs, outputs);
    MUST(cudaStreamSynchronize(s));
    MUST(cudaStreamDestroy(s));
}
