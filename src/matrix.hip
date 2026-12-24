#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>

// 16x16x16 matrix instructions that sum in float, for waves of 32 threads.
namespace engine {
typedef float Float8 __attribute__((ext_vector_type(8)));
// Lane i of a matrix operand holds row i % 16 of the left matrix or column i % 16
// of the right one: all 16 values on gfx11, 8 on gfx12, where lanes 16 to 31 hold
// the second 8. Lane i of the result holds column i % 16 of the 8 rows result_row.
#if defined(__gfx1201__)
constexpr int OPERAND = 8;
__device__ __forceinline__ int result_row(bool upper, int i) { return upper * 8 + i; }
typedef uint32_t OperandWords __attribute__((ext_vector_type(4)));
typedef _Float16 Operand __attribute__((ext_vector_type(8)));
typedef __bf16 BfOperand __attribute__((ext_vector_type(8)));
__device__ __forceinline__ Float8 multiply_add(Operand a, Operand b, Float8 sum) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sum);
}
__device__ __forceinline__ Float8 multiply_add(BfOperand a, BfOperand b, Float8 sum) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, sum);
}
#else
constexpr int OPERAND = 16;
__device__ __forceinline__ int result_row(bool upper, int i) { return 2 * i + upper; }
typedef uint32_t OperandWords __attribute__((ext_vector_type(8)));
typedef _Float16 Operand __attribute__((ext_vector_type(16)));
typedef __bf16 BfOperand __attribute__((ext_vector_type(16)));
__device__ __forceinline__ Float8 multiply_add(Operand a, Operand b, Float8 sum) {
#if defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sum);
#else
    return sum;  // host pass
#endif
}
__device__ __forceinline__ Float8 multiply_add(BfOperand a, BfOperand b, Float8 sum) {
#if defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, sum);
#else
    return sum;  // host pass
#endif
}
#endif
// The value of the lane 16 away.
__device__ __forceinline__ uint32_t other_half(uint32_t x) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
}
// Two floats that hold BF16 values, as one operand word.
__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
    return __float_as_uint(a) >> 16 | (__float_as_uint(b) & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t half_pair(float a, float b) {
    return __builtin_bit_cast(uint16_t, _Float16(a)) | uint32_t(__builtin_bit_cast(uint16_t, _Float16(b))) << 16;
}
}
