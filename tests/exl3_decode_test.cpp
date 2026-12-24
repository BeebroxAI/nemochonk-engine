#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "exl3.hpp"

#define CHECK(call) do { if ((call) != hipSuccess) return 2; } while (0)

void hadamard(float* values) {
    for (int width = 1; width < 128; width <<= 1) {
        std::vector<float> old(values, values + 128);
        for (int base = 0; base < 128; base += 2 * width)
            for (int j = 0; j < width; ++j) {
                values[base + j] = old[base + j] + old[base + j + width];
                values[base + j + width] = old[base + j] - old[base + j + width];
            }
    }
}

float decode(const uint32_t* tile, int k2, int p) {
    int end = (k2 & 1) ? ((p + 1) * k2 - ((p + 1) & 1)) / 2 : (p + 1) * (k2 / 2);
    int start = (end - 16 + 128 * k2) % (128 * k2);
    int offset = start & 31, hi = start >> 5, lo = offset ? (hi + 1) % (4 * k2) : hi;
    uint32_t combined = offset ? (tile[hi] << offset) | (tile[lo] >> (32 - offset)) : tile[hi];
    uint32_t state = combined >> 16;
    uint32_t hashed = state * 0x83DCD12Du;
    uint32_t sum = (hashed & 255) + ((hashed >> 8) & 255) + ((hashed >> 16) & 255) + ((hashed >> 24) & 255);
    float h = __half2float(__builtin_bit_cast(__half, uint16_t(0x6400 + sum)));
    double a = __half2float(__builtin_bit_cast(__half, uint16_t(0x1EEE)));
    double b = __half2float(__builtin_bit_cast(__half, uint16_t(0xC931)));
    return __half2float(__float2half_rn(float(double(h) * a + b)));
}

int check_projection(int device, int K, int N, int K2) {
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> distribution(-0.5, 0.5);
    std::vector<float> x(K);
    std::vector<uint16_t> suh(K), svh(N), trellis(K / 16 * N / 16 * 8 * K2);
    for (float& value : x) value = distribution(rng);
    for (uint16_t& value : suh) value = __half_as_ushort(__float2half_rn(0.75 + 0.5 * distribution(rng)));
    for (uint16_t& value : svh) value = __half_as_ushort(__float2half_rn(0.75 + 0.5 * distribution(rng)));
    for (uint16_t& value : trellis) value = uint16_t(rng());
    std::vector<float> rotated(K), expected(N), actual(N);
    for (int group = 0; group < K / 128; ++group) {
        for (int i = 0; i < 128; ++i) rotated[group * 128 + i] = x[group * 128 + i] * __half2float(__builtin_bit_cast(__half, suh[group * 128 + i]));
        hadamard(rotated.data() + group * 128);
        for (int i = 0; i < 128; ++i) rotated[group * 128 + i] *= 0.08838834764831845f;
    }
    int p_of[16][16];
    for (int p = 0; p < 256; ++p) {
        int lane = p / 8, j = p % 8;
        int row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1);
        int col = lane / 4 + 8 * (j >> 2);
        p_of[row][col] = p;
    }
    const uint32_t* words = reinterpret_cast<const uint32_t*>(trellis.data());
    for (int nt = 0; nt < N / 16; ++nt)
        for (int col = 0; col < 16; ++col) {
            float sum = 0;
            for (int kt = 0; kt < K / 16; ++kt)
                for (int row = 0; row < 16; ++row)
                    sum += decode(words + (kt * (N / 16) + nt) * (4 * K2), K2, p_of[row][col]) * rotated[kt * 16 + row];
            expected[nt * 16 + col] = sum;
        }
    for (int group = 0; group < N / 128; ++group) {
        hadamard(expected.data() + group * 128);
        for (int i = 0; i < 128; ++i) expected[group * 128 + i] *= 0.08838834764831845f * __half2float(__builtin_bit_cast(__half, svh[group * 128 + i]));
    }
    float *dx, *dy;
    uint16_t *dsuh, *dsvh, *dtrellis;
    CHECK(hipSetDevice(device));
    CHECK(hipMalloc(&dx, K * sizeof(float)));
    CHECK(hipMalloc(&dy, N * sizeof(float)));
    CHECK(hipMalloc(&dsuh, suh.size() * sizeof(uint16_t)));
    CHECK(hipMalloc(&dsvh, svh.size() * sizeof(uint16_t)));
    CHECK(hipMalloc(&dtrellis, trellis.size() * sizeof(uint16_t)));
    CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dsuh, suh.data(), suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dsvh, svh.data(), svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dtrellis, trellis.data(), trellis.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    engine::Exl3View view{dtrellis, dsuh, dsvh, K, N, K2};
    engine::exl3_matvec(view, dx, dy, nullptr);
    CHECK(hipMemcpy(actual.data(), dy, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
    float max_abs = 0, max_rel = 0;
    for (int i = 0; i < N; ++i) {
        max_abs = std::max(max_abs, std::abs(expected[i] - actual[i]));
        max_rel = std::max(max_rel, std::abs(expected[i] - actual[i]) / std::max(1e-4f, std::abs(expected[i])));
    }
    std::cout << "{\"device\":" << device << ",\"rows\":" << K << ",\"cols\":" << N << ",\"k2\":" << K2
              << ",\"max_abs\":" << max_abs << ",\"max_rel\":" << max_rel << "}\n";
    hipFree(dx); hipFree(dy); hipFree(dsuh); hipFree(dsvh); hipFree(dtrellis);
    return max_abs < 2e-3 ? 0 : 1;
}

int main() {
    int devices = 0, result = 0;
    CHECK(hipGetDeviceCount(&devices));
    for (int device = 0; device < devices; ++device)
        for (int k2 : {3, 4, 6, 10, 12})
            for (auto [rows, cols] : {std::pair{256, 256}, {1536, 7168}, {7168, 1536}, {5632, 256}})
                result = std::max(result, check_projection(device, rows, cols, k2));
    return result;
}
