
#ifndef Kuiper_Example_Float32FTZ_H
#define Kuiper_Example_Float32FTZ_H

#include <kuiper.h>

void Kuiper_Example_Float32FTZ_relu_array(
    uint32_t n, float *inputs, float *outputs);

void Kuiper_Example_Float32FTZ_compare(
    uint32_t n, float *inputs, float *outputs);

void Kuiper_Example_Float32FTZ_min_array(
    uint32_t n, float *inputs, float *output);

void Kuiper_Example_Float32FTZ_select(
    uint32_t n, float *inputs, float *outputs);

#define Kuiper_Example_Float32FTZ_H_DEFINED
#endif /* Kuiper_Example_Float32FTZ_H */
