#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "model_kernels.hip"
#include "router_fast.hip"

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int main() {
    constexpr int N = 512, ROUNDS = 80;
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> logits(N), bias(N);
    for (float& x : logits) x = dist(rng);
    for (float& x : bias) x = 0.1f * dist(rng);
    // Include exact key ties to check the serial kernel's lower-index rule.
    logits[7] = logits[19];
    bias[7] = bias[19];
    for (int device : {0, 2}) {
        if (hipSetDevice(device) != hipSuccess) return 2;
        float *d_logits, *d_bias, *base_weights, *fast_weights;
        int *base_ids, *fast_ids;
        if (hipMalloc(&d_logits, N * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_bias, N * sizeof(float)) != hipSuccess ||
            hipMalloc(&base_weights, 10 * sizeof(float)) != hipSuccess ||
            hipMalloc(&fast_weights, 10 * sizeof(float)) != hipSuccess ||
            hipMalloc(&base_ids, 10 * sizeof(int)) != hipSuccess ||
            hipMalloc(&fast_ids, 10 * sizeof(int)) != hipSuccess) return 2;
        hipMemcpy(d_logits, logits.data(), N * sizeof(float), hipMemcpyHostToDevice);
        hipMemcpy(d_bias, bias.data(), N * sizeof(float), hipMemcpyHostToDevice);
        hipStream_t stream;
        hipStreamCreate(&stream);
        for (int i = 0; i < 10; ++i) {
            model::route_top10<<<1, 512, 0, stream>>>(d_logits, d_bias, base_ids, base_weights);
            model::route_top10_fast<<<1, 32, 0, stream>>>(d_logits, d_bias, fast_ids, fast_weights);
        }
        std::vector<int> ids_a(10), ids_b(10);
        std::vector<float> weights_a(10), weights_b(10);
        hipMemcpy(ids_a.data(), base_ids, 10 * sizeof(int), hipMemcpyDeviceToHost);
        hipMemcpy(ids_b.data(), fast_ids, 10 * sizeof(int), hipMemcpyDeviceToHost);
        hipMemcpy(weights_a.data(), base_weights, 10 * sizeof(float), hipMemcpyDeviceToHost);
        hipMemcpy(weights_b.data(), fast_weights, 10 * sizeof(float), hipMemcpyDeviceToHost);
        bool ids_equal = ids_a == ids_b;
        float max_weight = 0;
        for (int i = 0; i < 10; ++i) max_weight = std::max(max_weight, std::abs(weights_a[i] - weights_b[i]));
        hipEvent_t begin, end;
        hipEventCreate(&begin); hipEventCreate(&end);
        std::vector<double> base_ms, fast_ms;
        for (int r = 0; r < ROUNDS; ++r) {
            for (int arm = 0; arm < 2; ++arm) {
                bool base_first = (r + arm) % 2 == 0;
                hipEventRecord(begin, stream);
                if (base_first) model::route_top10<<<1, 512, 0, stream>>>(d_logits, d_bias, base_ids, base_weights);
                else model::route_top10_fast<<<1, 32, 0, stream>>>(d_logits, d_bias, fast_ids, fast_weights);
                hipEventRecord(end, stream);
                hipStreamSynchronize(stream);
                float ms;
                hipEventElapsedTime(&ms, begin, end);
                (base_first ? base_ms : fast_ms).push_back(ms);
            }
        }
        double b = median(base_ms), f = median(fast_ms);
        std::cout << "{\"device\":" << device << ",\"ids_equal\":" << (ids_equal ? "true" : "false")
                  << ",\"max_weight_abs\":" << max_weight << ",\"baseline_ms\":" << b
                  << ",\"candidate_ms\":" << f << ",\"speedup\":" << b / f << "}\n";
        if (!ids_equal || max_weight > 1e-7f) return 1;
        hipEventDestroy(begin); hipEventDestroy(end); hipStreamDestroy(stream);
        hipFree(d_logits); hipFree(d_bias); hipFree(base_weights); hipFree(fast_weights); hipFree(base_ids); hipFree(fast_ids);
    }
    return 0;
}
