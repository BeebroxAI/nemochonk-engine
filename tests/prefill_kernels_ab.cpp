#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <vector>
#include "mtp.hip"
#include "tensor_io.h"

// The prefill kernels against double precision, next to the one-token kernels where there are any.
static std::mt19937 rng(12345);

template<typename T> struct Buffer {
    T* data;
    size_t size;
    explicit Buffer(size_t n) : size(n) { HIP_CHECK(hipMalloc(&data, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) { HIP_CHECK(hipMemcpy(data, v.data(), size * sizeof(T), hipMemcpyHostToDevice)); }
    ~Buffer() { hipFree(data); }
    std::vector<T> host() const {
        std::vector<T> v(size);
        HIP_CHECK(hipMemcpy(v.data(), data, size * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};
static float round_bf16(float x) { uint32_t b; memcpy(&b, &x, 4); b &= 0xFFFF0000u; memcpy(&x, &b, 4); return x; }
static double decode_fp8(unsigned char x) {
    int exponent = (x >> 3) & 15, mantissa = x & 7;
    double value = exponent ? std::ldexp(1 + mantissa / 8.0, exponent - 7) : mantissa / 512.0;
    return x & 0x80 ? -value : value;
}
static std::vector<float> normal(size_t n, float scale) {
    std::normal_distribution<float> d(0, scale);
    std::vector<float> v(n);
    for (float& x : v) x = round_bf16(d(rng));
    return v;
}
static std::vector<unsigned char> codes(size_t n) {
    std::vector<unsigned char> v(n);
    for (auto& x : v) do x = static_cast<unsigned char>(rng()); while ((x & 0x7f) == 0x7f);
    return v;
}
static std::vector<float> powers(size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = std::ldexp(1.0f, -int(rng() % 4) - 7);
    return v;
}
static double microseconds(const std::function<void()>& launch) {
    launch();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t a, b; HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b));
    HIP_CHECK(hipEventRecord(a));
    for (int i = 0; i < 20; ++i) launch();
    HIP_CHECK(hipEventRecord(b)); HIP_CHECK(hipEventSynchronize(b));
    float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    HIP_CHECK(hipEventDestroy(a)); HIP_CHECK(hipEventDestroy(b));
    return ms * 1000 / 20;
}
// Largest error, less that of rounding to BF16, relative to the largest value.
static double error(const std::vector<float>& got, const std::vector<double>& exact, bool rounded) {
    double worst = 0, largest = 0;
    for (size_t i = 0; i < exact.size(); ++i) {
        double e = std::abs(got[i] - exact[i]) - (rounded ? std::abs(exact[i]) / 256 : 0);
        if (!(e <= worst)) worst = e;
        largest = std::max(largest, std::abs(exact[i]));
    }
    return worst / largest;
}
static bool failed = false;
static void report(const std::string& name, double old_error, double new_error, double old_us, double new_us) {
    bool bad = !(new_error < 1e-5);
    failed |= bad;
    std::cout << name << " old_error=" << old_error << " new_error=" << new_error << " old_us=" << old_us << " new_us=" << new_us
              << (bad ? " FAILED" : "") << std::endl;
}

template<bool HALF> static void dense(int rows, int cols, int tokens) {
    std::vector<float> w = normal(size_t(rows) * cols, 0.02f), x = normal(size_t(tokens) * cols, 1.0f);
    std::vector<uint16_t> bits(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        if (HALF) { _Float16 h = w[i]; memcpy(&bits[i], &h, 2); w[i] = h; }
        else { uint32_t b; memcpy(&b, &w[i], 4); bits[i] = b >> 16; }
    }
    std::vector<double> exact(size_t(tokens) * rows);
    for (int t = 0; t < tokens; ++t) for (int r = 0; r < rows; ++r) {
        double sum = 0;
        for (int c = 0; c < cols; ++c) sum += double(w[size_t(r) * cols + c]) * x[size_t(t) * cols + c];
        exact[size_t(t) * rows + r] = sum;
    }
    Buffer<uint16_t> dw(bits); Buffer<float> dx(x), a(exact.size()), b(exact.size());
    double old_us = microseconds([&] {
        if (HALF) model::dense_f16<<<dim3(rows, tokens), 32>>>(dw.data, dx.data, a.data, rows, cols);
        else model::dense_bf16<<<dim3(rows, tokens), 32>>>(dw.data, dx.data, a.data, rows, cols, false);
    });
    double new_us = microseconds([&] {
        model::dense_matrix<HALF><<<dim3((rows + 31) / 32, (tokens + 63) / 64), 256>>>(dw.data, dx.data, b.data, rows, cols, tokens);
    });
    report(std::string(HALF ? "dense_f16 " : "dense_bf16 ") + std::to_string(rows) + "x" + std::to_string(cols) +
           " tokens=" + std::to_string(tokens), error(a.host(), exact, true), error(b.host(), exact, true), old_us, new_us);
}
static void scores(int positions, int tokens) {
    using namespace model;
    auto q = codes(size_t(tokens) * INDEX_Q), keys = codes(size_t(positions) * INDEX_DIM);
    auto qs = powers(tokens * INDEX_HEADS), ks = powers(positions), w = normal(tokens * INDEX_HEADS, 1.0f);
    std::vector<double> exact(size_t(tokens) * positions);
    for (int t = 0; t < tokens; ++t) for (int p = 0; p < positions; ++p) for (int h = 0; h < INDEX_HEADS; ++h) {
        double dot = 0;
        for (int d = 0; d < INDEX_DIM; ++d) dot += decode_fp8(q[t * INDEX_Q + h * INDEX_DIM + d]) * decode_fp8(keys[p * INDEX_DIM + d]);
        exact[size_t(t) * positions + p] += std::max(dot, 0.0) * qs[t * INDEX_HEADS + h] * ks[p] * w[t * INDEX_HEADS + h] / 32;
    }
    Buffer<unsigned char> dq(q), dk(keys); Buffer<float> dqs(qs), dks(ks), dw(w), b(exact.size());
    double us = microseconds([&] {
        index_scores_matrix<<<dim3((positions + 255) / 256, (tokens + 7) / 8), 256>>>(dq.data, dqs.data, dw.data, dk.data, dks.data, b.data, positions, tokens);
    });
    const double worst = error(b.host(), exact, false);
    const bool bad = !(worst < 1e-5);
    failed |= bad;
    std::cout << "index_scores positions=" << positions << " tokens=" << tokens << " error=" << worst << " us=" << us << (bad ? " FAILED" : "") << std::endl;
}
static void attention(int count, int tokens, bool select) {
    using namespace model;
    const int positions = select ? 6000 : count + tokens - 1;
    auto q = normal(size_t(tokens) * Q, 0.6f), scales = powers(size_t(positions) * 4);
    auto kv = codes(size_t(positions) * 512);
    std::vector<int> selected(size_t(tokens) * TOPK), all(positions);
    for (int i = 0; i < positions; ++i) all[i] = i;
    for (int t = 0; select && t < tokens; ++t) {
        std::vector<int> pick(count);
        std::sample(all.begin(), all.end(), pick.begin(), count, rng);
        std::copy(pick.begin(), pick.end(), selected.begin() + size_t(t) * TOPK);
    }
    std::vector<double> exact(size_t(tokens) * Q);
    for (int t = 0; t < tokens; ++t) for (int h = 0; h < HEADS; ++h) {
        const int rows = select ? count : count + t;
        const float* query = &q[size_t(t) * Q + h * HEAD_DIM];
        std::vector<double> weights(rows);
        auto position = [&](int j) { return select ? selected[size_t(t) * TOPK + j] : j; };
        for (int j = 0; j < rows; ++j) for (int d = 0; d < HEAD_DIM; ++d)
            weights[j] += query[d] * decode_fp8(kv[size_t(position(j)) * 512 + d]) * scales[position(j) * 4 + d / 128] / 16;
        double maximum = *std::max_element(weights.begin(), weights.end()), total = 0;
        for (double& w : weights) total += w = std::exp(w - maximum);
        for (int j = 0; j < rows; ++j) for (int d = 0; d < HEAD_DIM; ++d)
            exact[size_t(t) * Q + h * HEAD_DIM + d] += weights[j] / total * decode_fp8(kv[size_t(position(j)) * 512 + 256 + d]) * scales[position(j) * 4 + 2 + d / 128];
    }
    Buffer<float> dq(q), ds(scales), a(exact.size()), b(exact.size()), weights(size_t(tokens) * HEADS * TOPK), totals(tokens * HEADS);
    Buffer<unsigned char> dkv(kv); Buffer<int> dsel(selected);
    const int* rows = select ? dsel.data : nullptr;
    double old_us = microseconds([&] { sparse_attention_rows<<<dim3(HEADS, tokens), 256>>>(dq.data, dkv.data, ds.data, rows, count, a.data); });
    double new_us = microseconds([&] {
        const int most = select ? count : count + tokens - 1;
        attention_scores<<<dim3((most + 255) / 256, tokens), 256>>>(dq.data, dkv.data, ds.data, rows, count, weights.data);
        attention_softmax<<<dim3(HEADS, tokens), 256>>>(weights.data, totals.data, select, count);
        attention_values<<<tokens, 256>>>(reinterpret_cast<const uint32_t*>(weights.data), totals.data, dkv.data, ds.data, rows, count, b.data);
    });
    report(std::string("attention ") + (select ? "selected" : "all") + " count=" + std::to_string(count) + " tokens=" + std::to_string(tokens),
           error(a.host(), exact, true), error(b.host(), exact, true), old_us, new_us);
}

int main() {
    try {
        HIP_CHECK(hipSetDevice(0));
        constexpr int H = model::H;
        for (int tokens : {8, 17, 64, 200}) {
            dense<true>(512, H, tokens); dense<true>(128, H, tokens); dense<true>(120, H, tokens);
            dense<true>(40, H, tokens); dense<true>(8, H, tokens);
            dense<false>(256, H, tokens); dense<false>(1024, 2 * H, tokens);
        }
        for (int tokens : {1, 2, 8, 13, 64}) for (int positions : {2056, 4096, 8191}) scores(positions, tokens);
        for (int tokens : {8, 13, 64}) {
            for (int count : {1, 15, 256, 1900}) attention(count, tokens, false);
            attention(2048, tokens, true);
        }
        return failed;
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
