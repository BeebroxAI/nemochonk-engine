#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "exl3.hpp"
#include "prefill_kernels.hip"
#include "tensor_io.h"

// select_topk alone and with the two launches before it, against a stable sort.
using namespace model;
static std::mt19937 rng(5);
static double microseconds(const std::function<void()>& launch, int repeats) {
    hipEvent_t a, b;
    HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b));
    HIP_CHECK(hipEventRecord(a));
    for (int i = 0; i < repeats; ++i) launch();
    HIP_CHECK(hipEventRecord(b)); HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    HIP_CHECK(hipEventDestroy(a)); HIP_CHECK(hipEventDestroy(b));
    return ms * 1000 / repeats;
}
template<class T> static T* device(size_t n) { T* p; HIP_CHECK(hipMalloc(&p, n * sizeof(T))); return p; }

int main() {
    try {
        constexpr int LIMIT = 1 << 20, TOKENS = 64, k = TOPK;
        constexpr size_t VALUES = 8 * size_t(LIMIT);
        HIP_CHECK(hipSetDevice(0));
        float *scores = device<float>(VALUES), *source = device<float>(VALUES);
        uint16_t* offsets = device<uint16_t>(VALUES);
        int *selected = device<int>(TOKENS * k), *counts = device<int>(TOKENS * 32), *histogram = device<int>(TOKENS * TOPK_BINS);
        HIP_CHECK(hipMemset(histogram, 0, TOKENS * TOPK_BINS * sizeof(int)));
        bool failed = false;
        const char* kinds[] = {"scores", "ties", "equal", "signed", "rising"};
        for (int tokens : {1, 8, 64}) for (int last : {2112, 3072, 8192, 32768, 32769, 65600, 131072, 524288, LIMIT}) {
            if (size_t(tokens) * last > VALUES) continue;
            const int n = last - tokens + 1, tiles = (last + TOPK_TILE - 1) / TOPK_TILE;  // n: positions of the first token
            for (int kind = 0; kind < 5; ++kind) {
                std::normal_distribution<float> normal(0, 1);
                std::vector<float> host(size_t(tokens) * last);
                for (size_t i = 0; i < host.size(); ++i) {
                    float x = normal(rng);
                    host[i] = kind == 0 ? std::exp(x * 0.5f) : kind == 1 ? int(rng() % 4) * 0.5f : kind == 2 ? 0.25f : kind == 3 ? x - 4 : float(i % last);
                }
                HIP_CHECK(hipMemcpy(source, host.data(), host.size() * 4, hipMemcpyHostToDevice));
                auto run = [&](bool tiled) {
                    if (tiled) {
                        topk_histogram<<<dim3(tiles, tokens), 256>>>(scores, last, n, histogram);
                        topk_candidates<<<dim3(tiles, tokens), 256>>>(scores, last, n, k, histogram, offsets, counts);
                    }
                    select_topk<<<tokens, 256>>>(scores, last, n, k, selected, tiled ? tiles : 0, offsets, counts, histogram);
                };
                auto restore = [&] { HIP_CHECK(hipMemcpyAsync(scores, source, host.size() * 4, hipMemcpyDeviceToDevice, 0)); };
                std::vector<int> got[2];
                double us[2], copy = 0;
                for (int tiled = 0; tiled < 2; ++tiled) {
                    restore();
                    HIP_CHECK(hipMemset(selected, 0xFF, tokens * k * 4));
                    run(tiled);
                    got[tiled].resize(tokens * k);
                    HIP_CHECK(hipMemcpy(got[tiled].data(), selected, tokens * k * 4, hipMemcpyDeviceToHost));
                    double total = 0;
                    for (int i = 0; i < 10; ++i) { restore(); HIP_CHECK(hipDeviceSynchronize()); total += microseconds([&] { run(tiled); }, 1); }
                    us[tiled] = total / 10;
                }
                int wrong[2] = {};
                for (int t = 0; t < tokens; t += std::max(1, tokens / 4)) {
                    const float* row = host.data() + size_t(t) * last;
                    std::vector<int> order(n + t);
                    std::iota(order.begin(), order.end(), 0);
                    std::nth_element(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
                    order.resize(k);
                    std::sort(order.begin(), order.end());
                    for (int v = 0; v < 2; ++v) wrong[v] += std::memcmp(order.data(), got[v].data() + t * k, k * 4) != 0;
                }
                const bool bad = wrong[0] || wrong[1] || got[0] != got[1];
                failed |= bad;
                if (bad || kind == 0) std::cout << kinds[kind] << " positions=" << last << " tokens=" << tokens << " wrong_alone=" << wrong[0]
                                                << " wrong_tiled=" << wrong[1] << " alone_us=" << us[0] << " tiled_us=" << us[1] << (bad ? " FAILED" : "") << std::endl;
            }
        }
        std::vector<int> left(TOKENS * TOPK_BINS);
        HIP_CHECK(hipMemcpy(left.data(), histogram, left.size() * 4, hipMemcpyDeviceToHost));
        failed |= std::any_of(left.begin(), left.end(), [](int x) { return x != 0; });

        std::cout << (failed ? "FAIL" : "PASS") << std::endl;
        return failed;
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
