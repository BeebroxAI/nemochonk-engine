#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "model_kernels.hip"
#include "tensor_io.h"

static double decode_fp8(unsigned char x) {
    int exponent = (x >> 3) & 15, mantissa = x & 7;
    double value = exponent ? std::ldexp(1 + mantissa / 8.0, exponent - 7) : mantissa / 512.0;
    return x & 0x80 ? -value : value;
}

// Attention in double precision, before the final BF16 rounding.
static std::vector<double> reference(const std::vector<float>& q, const std::vector<unsigned char>& kv,
                                     const std::vector<float>& scales, const int* rows, int count) {
    std::vector<double> output(q.size());
    for (size_t head = 0; head < q.size() / 256; ++head) {
        std::vector<double> weights(count);
        for (int j = 0; j < count; ++j) {
            int row = rows ? rows[j] : j;
            for (int d = 0; d < 256; ++d)
                weights[j] += q[head * 256 + d] * decode_fp8(kv[row * 512 + d]) * scales[row * 4 + d / 128] / 16;
        }
        double maximum = *std::max_element(weights.begin(), weights.end()), total = 0;
        for (double& w : weights) total += w = std::exp(w - maximum);
        for (int j = 0; j < count; ++j) {
            int row = rows ? rows[j] : j;
            for (int d = 0; d < 256; ++d)
                output[head * 256 + d] += weights[j] / total * decode_fp8(kv[row * 512 + 256 + d]) * scales[row * 4 + 2 + d / 128];
        }
    }
    return output;
}

static float elapsed(hipEvent_t start, hipEvent_t stop) {
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, start, stop)); return ms;
}

int main() {
    try {
        HIP_CHECK(hipSetDevice(0));
        constexpr int heads = 32, dims = 256, max_count = 2048;
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> real(-1.0f, 1.0f);
        std::vector<float> q(heads * dims), scales(max_count * 4);
        std::vector<unsigned char> kv(max_count * 512);
        std::vector<int> selected(max_count);
        for (float& x : q) x = real(rng);
        // All codes but the NaNs (0x7f, 0xff), both signs and subnormals included.
        for (unsigned char& x : kv) do x = static_cast<unsigned char>(rng()); while ((x & 0x7f) == 0x7f);
        // The cache scales the largest value of each group to about 448.
        for (float& x : scales) x = (1.0f + 7.0f * std::abs(real(rng))) / 448.0f;
        std::iota(selected.begin(), selected.end(), 0);
        std::shuffle(selected.begin(), selected.end(), rng);
        float *dq, *ds, *do_old, *do_new;
        unsigned char* dkv; int* dselected;
        HIP_CHECK(hipMalloc(&dq, q.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&ds, scales.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&dkv, kv.size()));
        HIP_CHECK(hipMalloc(&dselected, selected.size() * sizeof(int)));
        HIP_CHECK(hipMalloc(&do_old, q.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&do_new, q.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ds, scales.data(), scales.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dkv, kv.data(), kv.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dselected, selected.data(), selected.size() * sizeof(int), hipMemcpyHostToDevice));
        hipEvent_t a, b; HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b));
        for (int count : {1, 6, 128, 255, 256, 257, 2047, 2048}) for (int* rows : {dselected, static_cast<int*>(nullptr)}) {
            model::sparse_attention_online<<<heads, 256>>>(dq, dkv, ds, rows, count, do_old);
            model::sparse_attention_rows<<<heads, 256>>>(dq, dkv, ds, rows, count, do_new);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> old(q.size()), now(q.size());
            HIP_CHECK(hipMemcpy(old.data(), do_old, old.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(now.data(), do_new, now.size() * sizeof(float), hipMemcpyDeviceToHost));
            // Error beyond BF16 rounding, which alone is up to 2^-8 of the value.
            std::vector<double> exact = reference(q, kv, scales, rows ? selected.data() : nullptr, count);
            double old_error = 0, new_error = 0;
            for (size_t i = 0; i < old.size(); ++i) {
                double rounding = std::abs(exact[i]) / 256;
                old_error = std::max(old_error, std::abs(old[i] - exact[i]) - rounding);
                new_error = std::max(new_error, std::abs(now[i] - exact[i]) - rounding);
            }
            if (!(new_error < 1e-5)) {
                std::cerr << "attention mismatch count=" << count << " rows_error=" << new_error
                          << " online_error=" << old_error << "\n";
                return 1;
            }
            double old_ms = 0, new_ms = 0;
            for (int i = 0; i < 20; ++i) {
                HIP_CHECK(hipEventRecord(a));
                model::sparse_attention_online<<<heads, 256>>>(dq, dkv, ds, rows, count, do_old);
                HIP_CHECK(hipEventRecord(b)); HIP_CHECK(hipEventSynchronize(b)); old_ms += elapsed(a, b);
                HIP_CHECK(hipEventRecord(a));
                model::sparse_attention_rows<<<heads, 256>>>(dq, dkv, ds, rows, count, do_new);
                HIP_CHECK(hipEventRecord(b)); HIP_CHECK(hipEventSynchronize(b)); new_ms += elapsed(a, b);
            }
            std::cout << "count=" << count << (rows ? " selected" : " all") << " online_error=" << old_error << " rows_error=" << new_error
                      << " online_us=" << old_ms * 1000 / 20 << " rows_us=" << new_ms * 1000 / 20
                      << " speedup=" << old_ms / new_ms << "\n";
        }
        HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(ds)); HIP_CHECK(hipFree(dkv));
        HIP_CHECK(hipFree(dselected)); HIP_CHECK(hipFree(do_old)); HIP_CHECK(hipFree(do_new));
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
