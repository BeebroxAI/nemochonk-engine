// Time and error of EXL3 products for many inputs, on random weights. The
// reference computes every product alone, which never uses matrix instructions.
// Built with -DOLD_EXL3, it measures a version without them.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "exl3.hpp"

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e)); } while (0)

template<class T> T* upload(const std::vector<T>& values) {
    T* device;
    HIP_CHECK(hipMalloc(&device, values.size() * sizeof(T)));
    HIP_CHECK(hipMemcpy(device, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice));
    return device;
}
template<class T> T* allocate(size_t count) {
    T* device;
    HIP_CHECK(hipMalloc(&device, count * sizeof(T)));
    return device;
}

std::mt19937 rng(19);

struct Projection {
    std::vector<engine::Exl3View> views;
    std::vector<void*> memory;
    Projection(int rows, int cols, int k2, int count) {
        std::normal_distribution<float> normal(0, 1);
        for (int i = 0; i < count; ++i) {
            std::vector<uint16_t> trellis(size_t(rows) * cols * k2 / 32), suh(rows), svh(cols);
            for (auto& v : trellis) v = uint16_t(rng());
            for (auto& v : suh) v = __half_as_ushort(__float2half_rn(normal(rng) < 0 ? -0.9f : 1.1f));
            for (auto& v : svh) v = __half_as_ushort(__float2half_rn(normal(rng) < 0 ? -0.012f : 0.015f));
            views.push_back({upload(trellis), upload(suh), upload(svh), rows, cols, k2});
            memory.insert(memory.end(), {(void*)views.back().trellis, (void*)views.back().suh, (void*)views.back().svh});
        }
    }
    ~Projection() { for (void* p : memory) hipFree(p); }
};

struct Error { double relative = 0, largest = 0; };
Error compare(const float* expected, const float* actual, size_t count) {
    std::vector<float> a(count), b(count);
    HIP_CHECK(hipMemcpy(a.data(), expected, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(b.data(), actual, count * sizeof(float), hipMemcpyDeviceToHost));
    double difference = 0, power = 0, largest = 0;
    for (size_t i = 0; i < count; ++i) {
        double d = double(a[i]) - b[i];
        difference += d * d;
        power += double(a[i]) * a[i];
        largest = std::max(largest, std::isfinite(d) ? std::abs(d) : INFINITY);
    }
    return {std::sqrt(difference / power), largest / std::sqrt(power / count)};
}

template<class F> double milliseconds(F&& launch) {
    for (int i = 0; i < 3; ++i) launch();
    HIP_CHECK(hipStreamSynchronize(nullptr));
    double best = INFINITY;
    for (int round = 0; round < 5; ++round) {
        const int repeats = 8;
        auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) launch();
        HIP_CHECK(hipStreamSynchronize(nullptr));
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / repeats);
    }
    return best;
}

std::vector<float> inputs(size_t count) {
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> x(count);
    for (float& v : x) v = normal(rng);
    return x;
}

// One projection of the main model, `vectors` tokens.
void trunk(int device, const char* name, int rows, int cols, int k2) {
    const int most = 256;
    Projection projection(rows, cols, k2, 1);
    const engine::Exl3View& view = projection.views[0];
    float* x = upload(inputs(size_t(most) * rows));
    float *y = allocate<float>(size_t(most) * cols), *reference = allocate<float>(size_t(most) * cols);
    engine::Exl3Scratch scratch{allocate<float>(size_t(most) * rows), allocate<float>(size_t(most) * cols), most * rows, most * cols};
    for (int v = 0; v < most; ++v) engine::exl3_matvec(view, x + size_t(v) * rows, reference + size_t(v) * cols, nullptr, scratch);
    for (int vectors : {1, 4, 8, 13, 16, 32, 64, 100, 128, 256}) {
        auto launch = [&] { engine::exl3_matmul(&view, 1, vectors, x, vectors, y, nullptr, scratch, engine::Exl3Output::Raw); };
        double ms = milliseconds(launch);
        Error e = compare(reference, y, size_t(vectors) * cols);
        printf("device %d %-10s vectors %3d  %8.4f ms  %7.2f us/vector  error %.2e largest %.2e\n", device, name, vectors, ms,
               ms * 1000 / vectors, e.relative, e.largest);
        fflush(stdout);
    }
    for (void* p : {x, y, reference, scratch.rotated, scratch.partial}) hipFree(p);
}

// A table of `experts` projections with `run` products each.
void experts(int device, const char* name, int rows, int cols) {
    const int count = 24, most = 64;
    Projection projection(rows, cols, 6, count);
    const int limit = count * most;
    float* x = upload(inputs(size_t(limit) * rows));
    float *y = allocate<float>(size_t(limit) * cols), *reference = allocate<float>(size_t(limit) * cols);
    engine::Exl3Scratch scratch{allocate<float>(size_t(limit) * rows), allocate<float>(size_t(limit) * cols), limit * rows, limit * cols};
    for (int run : {1, 2, 3, 5, 8, 16, 32, 64}) {
        const int products = count * run;
        std::vector<const engine::Exl3View*> views;
        for (int i = 0; i < products; ++i) views.push_back(&projection.views[i / run]);
        for (int i = 0; i < products; ++i)
            engine::exl3_matvec(*views[i], x + size_t(i) * rows, reference + size_t(i) * cols, nullptr, scratch);
        for (bool matrix : {false, true}) {
#ifdef OLD_EXL3
            if (matrix) continue;
#endif
            std::vector<char> host(engine::exl3_table_bytes(products));
            char* lists = allocate<char>(host.size());
#ifdef OLD_EXL3
            auto table = engine::exl3_table(views.data(), products, host.data(), lists);
#else
            auto table = engine::exl3_table(views.data(), products, matrix, host.data(), lists);
#endif
            HIP_CHECK(hipMemcpy(lists, host.data(), host.size(), hipMemcpyHostToDevice));
            auto launch = [&] { engine::exl3_matmul(table, x, nullptr, y, nullptr, nullptr, scratch, engine::Exl3Output::Raw); };
            double ms = milliseconds(launch);
            Error e = compare(reference, y, size_t(products) * cols);
            printf("device %d %-10s %d experts x %2d %s  %8.4f ms  %7.2f us/expert  %6.2f us/product  error %.2e largest %.2e\n", device,
                   name, count, run, matrix ? "matrix" : "float ", ms, ms * 1000 / count, ms * 1000 / products, e.relative, e.largest);
            fflush(stdout);
            hipFree(lists);
        }
    }
    for (void* p : {x, y, reference, scratch.rotated, scratch.partial}) hipFree(p);
}

int main(int argc, char** argv) {
    try {
        for (int i = 1; i < argc; ++i) {
            int device = std::stoi(argv[i]);
            HIP_CHECK(hipSetDevice(device));
            experts(device, "expert w1", 1536, 7168);
            experts(device, "expert w2", 7168, 1536);
            if (device == 2) continue;
            trunk(device, "wq", 5632, 8192, 10);
            trunk(device, "down", 5632, 1536, 10);
            trunk(device, "up", 1536, 5632, 10);
            trunk(device, "ffn w1", 5632, 22528, 10);
            trunk(device, "6 bit", 5632, 5632, 12);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
