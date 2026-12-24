// Compares src/gdp_decode.hip with a baseline copy: bits of every output and state, and time.
// Build: scripts/build_native.py gdp_ab with GDP_BASELINE=<file>.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define gdp gdp_old
#define nemochonk_gdp_tokens old_gdp_tokens
#define nemochonk_gdp_decode old_gdp_decode
#include GDP_BASELINE
#undef gdp
#undef nemochonk_gdp_tokens
#undef nemochonk_gdp_decode
#define gdp gdp_new
#define nemochonk_gdp_tokens new_gdp_tokens
#define nemochonk_gdp_decode new_gdp_decode
#include "gdp_decode.hip"
#undef gdp

#define CHECK(call) do { hipError_t e = (call); if (e) { printf("%s: %s\n", #call, hipGetErrorString(e)); exit(2); } } while (0)

constexpr int Q = 5120, K = 15360, V = 7680, HEADS = 40, OUT = 2560, STATE = (Q + K + V) * 4 + HEADS * 64 * 128;

struct Buffer {
    std::vector<uint8_t> host;
    void* device = nullptr;
    template <class T> void fill(size_t n, float mean, float deviation, std::mt19937& random) {
        std::normal_distribution<float> normal(mean, deviation);
        host.resize(n * sizeof(T));
        for (size_t i = 0; i < n; ++i) {
            float x = normal(random);
            if constexpr (sizeof(T) == 2) { uint32_t bits; memcpy(&bits, &x, 4); uint16_t half = bits >> 16; memcpy(&host[i * 2], &half, 2); }
            else memcpy(&host[i * 4], &x, 4);
        }
        CHECK(hipMalloc(&device, host.size()));
        reset();
    }
    void reset() { CHECK(hipMemcpy(device, host.data(), host.size(), hipMemcpyHostToDevice)); }
    std::vector<uint8_t> read() const {
        std::vector<uint8_t> out(host.size());
        CHECK(hipMemcpy(out.data(), device, out.size(), hipMemcpyDeviceToHost));
        return out;
    }
    float* f() const { return static_cast<float*>(device); }
    uint16_t* h() const { return static_cast<uint16_t*>(device); }
};

int main() {
    CHECK(hipSetDevice(0));
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream));
    std::mt19937 random(7);
    constexpr int T = 1024;
    Buffer q, k, v, decay, beta, gate, qw, kw, vw, a_log, dt_bias, onorm, state, output, gated;
    q.fill<float>(T * Q, 0, 2, random); k.fill<float>(T * K, 0, 2, random); v.fill<float>(T * V, 0, 2, random);
    decay.fill<float>(T * HEADS, 0, 2, random); beta.fill<float>(T * HEADS * 3, 0, 2, random); gate.fill<float>(T * OUT, 0, 2, random);
    qw.fill<uint16_t>(Q * 4, 0, 0.5f, random); kw.fill<uint16_t>(K * 4, 0, 0.5f, random); vw.fill<uint16_t>(V * 4, 0, 0.5f, random);
    a_log.fill<uint16_t>(HEADS, 0, 1, random); dt_bias.fill<uint16_t>(HEADS, -3, 1, random); onorm.fill<uint16_t>(OUT, 1, 0.1f, random);
    state.fill<float>(2 * STATE, 0, 0.3f, random); output.fill<float>(T * OUT, 0, 0, random); gated.fill<float>(T * OUT, 0, 0, random);
    auto run = [&](auto tokens_fn, int tokens, size_t checkpoint) {
        float* s = state.f();
        tokens_fn(stream, tokens, q.f(), k.f(), v.f(), decay.f(), beta.f(), gate.f(), qw.h(), kw.h(), vw.h(), a_log.h(), dt_bias.h(),
                  onorm.h(), s, s + Q * 4, s + (Q + K) * 4, s + (Q + K + V) * 4, output.f(), gated.f(), checkpoint);
    };
    int failures = 0;
    for (int tokens : {1, 2, 3, 5, 8, 32, 63, 64, 255, 256, 1023, 1024})
        for (size_t checkpoint : {size_t(0), size_t(STATE)}) {
            std::vector<std::vector<uint8_t>> results[2];
            double ms[2];
            for (int side = 0; side < 2; ++side) {
                for (Buffer* b : {&q, &k, &v, &state, &output, &gated}) b->reset();
                auto call = [&] { side ? run(new_gdp_tokens, tokens, checkpoint) : run(old_gdp_tokens, tokens, checkpoint); };
                call();
                CHECK(hipStreamSynchronize(stream));
                for (Buffer* b : {&state, &output, &gated, &q, &k, &v}) results[side].push_back(b->read());
                std::vector<double> times;
                for (int i = 0; i < 9; ++i) {
                    auto start = std::chrono::steady_clock::now();
                    for (int n = 0; n < 10; ++n) call();
                    CHECK(hipStreamSynchronize(stream));
                    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 10);
                }
                std::sort(times.begin(), times.end());
                ms[side] = times[4];
            }
            const auto* values = reinterpret_cast<const float*>(results[0][1].data());
            int finite = 0;
            for (int i = 0; i < tokens * OUT; ++i) finite += std::isfinite(values[i]) && values[i] != 0;
            const bool same = results[0] == results[1];
            failures += !same;
            printf("tokens %4d checkpoint %d: %s, %.1f%% of outputs finite and nonzero, old %.4f ms, new %.4f ms, %.1fx\n", tokens,
                   checkpoint != 0, same ? "identical" : "DIFFERENT", 100.0 * finite / (tokens * OUT), ms[0], ms[1], ms[0] / ms[1]);
        }
    return failures != 0;
}
