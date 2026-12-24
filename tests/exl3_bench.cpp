#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "exl3.hpp"
#include "full_tensor_io.h"

struct Case { const char* name; int device; const char* prefix; int rows, cols, iterations; };

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: exl3_bench MANIFEST CKPT_DIR OUTPUT.jsonl\n";
        return 2;
    }
    const Case cases[] = {
        {"expert_w1_r9700_0", 0, "layers.21.experts.365.w1", 1536, 7168, 20},
        {"expert_w2_r9700_0", 0, "layers.21.experts.365.w2", 7168, 1536, 20},
        {"expert_w1_r9700_1", 1, "layers.12.experts.0.w1", 1536, 7168, 20},
        {"expert_w2_r9700_1", 1, "layers.12.experts.0.w2", 7168, 1536, 20},
        {"expert_w1_halo", 2, "layers.33.experts.226.w1", 1536, 7168, 20},
        {"expert_w2_halo", 2, "layers.33.experts.226.w2", 7168, 1536, 20},
        {"gdp_wq", 0, "layers.0.attention.wq", 5632, 5120, 10},
        {"dsa_wq", 0, "layers.5.attention.wq", 5632, 8192, 10},
        {"routed_down", 0, "layers.5.routed_expert_down_proj", 5632, 1536, 10},
        {"routed_up", 0, "layers.5.routed_expert_up_proj", 1536, 5632, 10},
        {"dense_w1", 0, "layers.1.ffn.ffn.w1", 5632, 22528, 10},
        {"head", 0, "output", 5632, 262144, 5},
    };
    try {
        FullCheckpoint source(argv[1], argv[2]);
        std::ofstream output(argv[3]);
        for (const auto& c : cases) {
            HIP_CHECK(hipSetDevice(c.device));
            FullDevice device(c.device);
            std::string prefix = std::string(c.prefix) + ".";
            for (const char* suffix : {"trellis", "suh", "svh"}) device.load(source, prefix + suffix);
            float *x, *y;
            HIP_CHECK(hipMalloc(&x, c.rows * sizeof(float)));
            HIP_CHECK(hipMalloc(&y, c.cols * sizeof(float)));
            std::vector<float> input(c.rows);
            for (int i = 0; i < c.rows; ++i) input[i] = 0.01f * std::sin(0.1f * i);
            HIP_CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
            int k2 = int(16 * device.weight_sizes.at(prefix + "trellis") / (size_t(c.rows) * c.cols));
            engine::Exl3View view{static_cast<const uint16_t*>(device.weight(prefix + "trellis")),
                                  static_cast<const uint16_t*>(device.weight(prefix + "suh")),
                                  static_cast<const uint16_t*>(device.weight(prefix + "svh")), c.rows, c.cols, k2};
            for (int i = 0; i < 3; ++i) engine::exl3_matvec(view, x, y, device.compute);
            std::vector<double> event_times, wall_times;
            hipEvent_t begin, end;
            HIP_CHECK(hipEventCreate(&begin));
            HIP_CHECK(hipEventCreate(&end));
            for (int i = 0; i < c.iterations; ++i) {
                auto wall_begin = std::chrono::steady_clock::now();
                HIP_CHECK(hipEventRecord(begin, device.compute));
                engine::exl3_matvec(view, x, y, device.compute);
                HIP_CHECK(hipEventRecord(end, device.compute));
                HIP_CHECK(hipStreamSynchronize(device.compute));
                auto wall_end = std::chrono::steady_clock::now();
                float event_ms;
                HIP_CHECK(hipEventElapsedTime(&event_ms, begin, end));
                event_times.push_back(event_ms);
                wall_times.push_back(std::chrono::duration<double, std::milli>(wall_end - wall_begin).count());
            }
            HIP_CHECK(hipEventDestroy(begin));
            HIP_CHECK(hipEventDestroy(end));
            HIP_CHECK(hipFree(x));
            HIP_CHECK(hipFree(y));
            double event_ms = median(event_times), wall_ms = median(wall_times);
            size_t bytes = device.weight_sizes.at(prefix + "trellis") + device.weight_sizes.at(prefix + "suh") + device.weight_sizes.at(prefix + "svh");
            output << "{\"name\":\"" << c.name << "\",\"device\":" << c.device
                   << ",\"rows\":" << c.rows << ",\"cols\":" << c.cols << ",\"k2\":" << k2
                   << ",\"weight_bytes\":" << bytes << ",\"event_ms\":" << event_ms
                   << ",\"wall_ms\":" << wall_ms << ",\"host_overhead_ms\":" << wall_ms - event_ms
                   << ",\"event_weight_GBps\":" << bytes / (event_ms * 1e6)
                   << ",\"wall_weight_GBps\":" << bytes / (wall_ms * 1e6) << "}\n";
            output.flush();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
