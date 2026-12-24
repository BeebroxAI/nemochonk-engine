#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include "exl3.hpp"
#include "tensor_io.h"

namespace {
constexpr int H = 5632;
constexpr int LATENT = 1536;
constexpr int INTERMEDIATE = 7168;
constexpr int STREAM_COUNT = 3;
constexpr float EPS = 1e-5f;

__device__ float bf16_bits(uint16_t value) { return __uint_as_float(uint32_t(value) << 16); }
__device__ float bf16(float value) { return bf16_bits(__bfloat16_as_ushort(__float2bfloat16(value))); }
__device__ float half_bits(uint16_t value) { return __half2float(__builtin_bit_cast(__half, value)); }

__device__ void reduce_sum(float& value, float* scratch, int lane, int width) {
    for (int offset = width / 2; offset; offset >>= 1) value += __shfl_down(value, offset, width);
    if (lane == 0) scratch[threadIdx.x / width] = value;
    __syncthreads();
    if (threadIdx.x == 0) {
        value = 0;
        int count = (blockDim.x + width - 1) / width;
        for (int i = 0; i < count; ++i) value += scratch[i];
        scratch[0] = value;
    }
    __syncthreads();
    value = scratch[0];
}

__global__ void wide_read_norm(const float* streams, const uint16_t* logits, const uint16_t* weight,
                               float* output, float* debug_mix, int n) {
    __shared__ float scratch[32];
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = 0;
        for (int s = 0; s < STREAM_COUNT; ++s) {
            float factor = bf16(1.0f / (1.0f + expf(-bf16_bits(logits[s]))));
            x += factor * streams[s * n + i];
        }
        x = bf16(x);
        output[i] = x;
        if (debug_mix) debug_mix[i] = x;
        sum += x * x;
    }
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        output[i] = bf16(output[i] * rsqrtf(sum / n + EPS) * bf16_bits(weight[i]));
}

__global__ void rms_norm(const float* input, const uint16_t* weight, float* output, int n) {
    __shared__ float scratch[32];
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += input[i] * input[i];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        output[i] = bf16(input[i] * rsqrtf(sum / n + EPS) * bf16_bits(weight[i]));
}

__global__ void wide_write(const float* streams, const float* update, const uint16_t* write_logits,
                           const uint16_t* retention_logits, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * STREAM_COUNT) return;
    int s = i / n;
    float write = 2.0f / (1.0f + expf(-bf16_bits(write_logits[s])));
    float retention = 1.0f - 0.1f / (1.0f + expf(bf16_bits(retention_logits[s])));
    output[i] = bf16(update[i % n] * write + streams[i] * retention);
}

__global__ void cast_bf16(float* values, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] = bf16(values[i]);
}

__global__ void dense_f16_matvec(const uint16_t* weight, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x;
    __shared__ float scratch[32];
    float sum = 0;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) sum += half_bits(weight[row * cols + col]) * x[col];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    if (threadIdx.x == 0) y[row] = sum;
}

__global__ void route_top10(const float* logits, const float* bias, int* ids, float* weights) {
    __shared__ float keys[512];
    __shared__ float scores[512];
    int i = threadIdx.x;
    float score = 1.0f / (1.0f + expf(-logits[i]));
    scores[i] = score;
    keys[i] = logits[i] + bias[i];
    __syncthreads();
    if (i == 0) {
        float weight_sum = 0;
        bool used[512] = {};
        for (int k = 0; k < 10; ++k) {
            int best = -1;
            float best_key = -INFINITY;
            for (int j = 0; j < 512; ++j) {
                if (!used[j] && (best < 0 || keys[j] > best_key)) { best = j; best_key = keys[j]; }
            }
            used[best] = true;
            ids[k] = best;
            weights[k] = scores[best];
            weight_sum += scores[best];
        }
        for (int k = 0; k < 10; ++k) weights[k] = weights[k] / weight_sum * 3.16f;
    }
}

__global__ void activation(float* values, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float clamped = 16.0f * tanhf(values[i] / 16.0f);
        float rounded = fmaxf(bf16(clamped), 0.0f);
        values[i] = bf16(rounded * rounded);
    }
}

__device__ float fp8_e4m3(float x) {
    if (x == 0) return 0;
    float sign = x < 0 ? -1.0f : 1.0f;
    float a = fabsf(x);
    int exponent = floorf(log2f(a));
    float step = exponent < -6 ? 0.001953125f : exp2f(exponent - 3);
    return sign * fminf(rintf(a / step) * step, 448.0f);
}

__global__ void fp8_kv_256(const float* input, float* output) {
    __shared__ float values[256];
    __shared__ float scales[2];
    int i = threadIdx.x;
    values[i] = fabsf(input[i]);
    __syncthreads();
    if (i < 2) {
        float amax = 0;
        for (int j = 0; j < 128; ++j) amax = fmaxf(amax, values[i * 128 + j]);
        float scale = amax / 448.0f;
        uint32_t bits = __float_as_uint(scale);
        scales[i] = scale == 0 ? 0 : __uint_as_float((bits + 0x7FFFFFu) & 0x7F800000u);
    }
    __syncthreads();
    float scale = scales[i / 128];
    output[i] = scale == 0 ? 0 : bf16(fp8_e4m3(fminf(fmaxf(input[i] / scale, -448.0f), 448.0f)) * scale);
}

__global__ void tile_32(const float* input, float* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 8192) output[i] = input[i & 255];
}

__global__ void scale_add(float* partial, const float* output, float weight, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) partial[i] += weight * output[i];
}

__global__ void sum_three_bf16(const float* a, const float* b, const float* c, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = bf16((a[i] + b[i]) + c[i]);
}

__global__ void add_bf16(const float* a, const float* b, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = bf16(a[i] + b[i]);
}

__global__ void clear_float(float* values, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] = 0;
}

inline int blocks(int n, int threads = 256) { return (n + threads - 1) / threads; }

void linear(Device& device, const std::string& prefix, const float* input, float* output,
            hipStream_t stream, int k, int n) {
    int k2 = int(16 * device.weight_sizes.at(prefix + ".trellis") / (size_t(k) * n));
    engine::Exl3View view{device.weight(prefix + ".trellis"), device.weight(prefix + ".suh"),
                          device.weight(prefix + ".svh"), k, n, k2};
    engine::exl3_matvec(view, input, output, stream);
    cast_bf16<<<blocks(n), 256, 0, stream>>>(output, n);
}

struct RouteSet { std::vector<int> ids; std::vector<float> weights; };

void run_experts(Device& device, const RouteSet& routes, int wanted_owner, int halo_expert,
                 const std::vector<float>& latent, std::vector<float>& partial) {
    HIP_CHECK(hipSetDevice(device.id));
    hipStream_t stream = device.experts;
    float* x = device.buffer("expert_x", LATENT);
    float* hidden = device.buffer("expert_hidden", INTERMEDIATE);
    float* output = device.buffer("expert_output", LATENT);
    float* sum = device.buffer("expert_partial", LATENT);
    HIP_CHECK(hipMemcpyAsync(x, latent.data(), latent.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    clear_float<<<blocks(LATENT), 256, 0, stream>>>(sum, LATENT);
    for (size_t i = 0; i < routes.ids.size(); ++i) {
        int expert = routes.ids[i];
        int owner = expert == halo_expert ? 2 : expert & 1;
        if (owner != wanted_owner) continue;
        std::string prefix = "layers.5.experts." + std::to_string(expert);
        linear(device, prefix + ".w1", x, hidden, stream, LATENT, INTERMEDIATE);
        activation<<<blocks(INTERMEDIATE), 256, 0, stream>>>(hidden, INTERMEDIATE);
        linear(device, prefix + ".w2", hidden, output, stream, INTERMEDIATE, LATENT);
        scale_add<<<blocks(LATENT), 256, 0, stream>>>(sum, output, routes.weights[i], LATENT);
    }
    partial.resize(LATENT);
    HIP_CHECK(hipMemcpyAsync(partial.data(), sum, partial.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
}

std::vector<float> read_array(float* pointer, int count) {
    std::vector<float> host(count);
    HIP_CHECK(hipMemcpy(host.data(), pointer, host.size() * sizeof(float), hipMemcpyDeviceToHost));
    return host;
}

void append(std::ofstream& output, const std::vector<float>& values) {
    output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}
}

int main(int argc, char** argv) {
    try {
        if (argc < 6) {
            std::cerr << "usage: native_block MANIFEST WEIGHTS INPUT OUTPUT RESULTS [STEPS]\n";
            return 2;
        }
        Weights source(argv[1], argv[2]);
        std::ifstream input(argv[3], std::ios::binary);
        std::vector<float> initial(STREAM_COUNT * H);
        input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
        if (!input) throw std::runtime_error("short input");
        int steps = argc > 6 ? std::stoi(argv[6]) : 3;
        int halo_expert = argc > 7 ? std::stoi(argv[7]) : 0;
        Device r0(0), r1(1), halo(2);
        std::cout << "loading non-expert weights\n";
        for (const auto& [name, info] : source.all()) {
            if (name.find(".experts.") == std::string::npos && name.find(".indexer.") == std::string::npos)
                r0.load(source, name);
        }
        std::cout << "loading 512 experts across R9700 pair\n";
        for (int expert = 0; expert < 512; ++expert) {
            Device& device = (expert & 1) ? r1 : r0;
            std::string prefix = "layers.5.experts." + std::to_string(expert);
            for (const char* matrix : {"w1", "w2"}) {
                for (const char* part : {"trellis", "suh", "svh"})
                    device.load(source, prefix + "." + matrix + "." + part);
            }
        }
        std::cout << "loading expert " << halo_expert << " on Halo\n";
        for (const char* matrix : {"w1", "w2"})
            for (const char* part : {"trellis", "suh", "svh"})
                halo.load(source, "layers.5.experts." + std::to_string(halo_expert) + "." + matrix + "." + part);

        float* streams = r0.buffer("streams", STREAM_COUNT * H);
        float* next_streams = r0.buffer("next_streams", STREAM_COUNT * H);
        float* mixer = r0.buffer("mixer", H);
        float* shortcut = r0.buffer("shortcut", H);
        float* q = r0.buffer("q", 8192);
        float* k = r0.buffer("k", 256);
        float* v = r0.buffer("v", 256);
        float* v8 = r0.buffer("v8", 256);
        float* attention = r0.buffer("attention", 8192);
        float* update = r0.buffer("update", H);
        float* ffn = r0.buffer("ffn", H);
        float* shared_hidden = r0.buffer("shared_hidden", INTERMEDIATE);
        float* shared = r0.buffer("shared", H);
        float* latent = r0.buffer("latent", LATENT);
        float* logits = r0.buffer("logits", 512);
        int* route_ids = reinterpret_cast<int*>(r0.buffer("route_ids", 16));
        float* route_weights = r0.buffer("route_weights", 16);
        float* partial0 = r0.buffer("partial0", LATENT);
        float* partial1 = r0.buffer("partial1", LATENT);
        float* partial2 = r0.buffer("partial2", LATENT);
        float* routed_latent = r0.buffer("routed_latent", LATENT);
        float* routed_norm = r0.buffer("routed_norm", LATENT);
        float* routed = r0.buffer("routed", H);
        std::vector<double> times;
        RouteSet routes;
        std::vector<float> host_latent, host_partial0, host_partial1, host_partial2;

        for (int step = 0; step < steps; ++step) {
            auto started = std::chrono::steady_clock::now();
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipMemcpyAsync(streams, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice, r0.compute));
            wide_read_norm<<<1, 256, 0, r0.compute>>>(streams, r0.weight("layers.5.attention_connection.reader.read_logit"),
                r0.weight("layers.5.attention_norm.weight"), mixer, nullptr, H);
            wide_read_norm<<<1, 256, 0, r0.compute>>>(streams, r0.weight("layers.5.shortcut_moe_reader.read_logit"),
                r0.weight("layers.5.shortcut_moe_pre_norm.weight"), shortcut, nullptr, H);
            dense_f16_matvec<<<512, 256, 0, r0.compute>>>(r0.weight("layers.5.gate.weight"), shortcut, logits, 512, H);
            route_top10<<<1, 512, 0, r0.compute>>>(logits, r0.f32weight("layers.5.router_biases"), route_ids, route_weights);
            linear(r0, "layers.5.routed_expert_down_proj", shortcut, latent, r0.compute, H, LATENT);
            routes.ids.resize(10); routes.weights.resize(10); host_latent.resize(LATENT);
            HIP_CHECK(hipMemcpyAsync(routes.ids.data(), route_ids, 10 * sizeof(int), hipMemcpyDeviceToHost, r0.compute));
            HIP_CHECK(hipMemcpyAsync(routes.weights.data(), route_weights, 10 * sizeof(float), hipMemcpyDeviceToHost, r0.compute));
            HIP_CHECK(hipMemcpyAsync(host_latent.data(), latent, LATENT * sizeof(float), hipMemcpyDeviceToHost, r0.compute));
            HIP_CHECK(hipStreamSynchronize(r0.compute));
            if (step == 0 && std::find(routes.ids.begin(), routes.ids.end(), halo_expert) == routes.ids.end())
                throw std::runtime_error("input does not route the selected expert to Halo");

            auto local_experts = std::async(std::launch::async, run_experts, std::ref(r0), std::cref(routes), 0, halo_expert,
                                            std::cref(host_latent), std::ref(host_partial0));
            auto remote_experts = std::async(std::launch::async, run_experts, std::ref(r1), std::cref(routes), 1, halo_expert,
                                             std::cref(host_latent), std::ref(host_partial1));
            auto halo_experts = std::async(std::launch::async, run_experts, std::ref(halo), std::cref(routes), 2, halo_expert,
                                           std::cref(host_latent), std::ref(host_partial2));

            linear(r0, "layers.5.attention.wq", mixer, q, r0.compute, H, 8192);
            linear(r0, "layers.5.attention.wk", mixer, k, r0.compute, H, 256);
            linear(r0, "layers.5.attention.wv", mixer, v, r0.compute, H, 256);
            fp8_kv_256<<<1, 256, 0, r0.compute>>>(v, v8);
            tile_32<<<blocks(8192), 256, 0, r0.compute>>>(v8, attention);
            linear(r0, "layers.5.attention.wo", attention, update, r0.compute, 8192, H);
            wide_write<<<blocks(STREAM_COUNT * H), 256, 0, r0.compute>>>(streams, update,
                r0.weight("layers.5.attention_connection.writer.write_logit"),
                r0.weight("layers.5.attention_connection.writer.discount.retention_logit"), next_streams, H);
            wide_read_norm<<<1, 256, 0, r0.compute>>>(next_streams, r0.weight("layers.5.ffn_connection.reader.read_logit"),
                r0.weight("layers.5.ffn_norm.weight"), ffn, nullptr, H);
            linear(r0, "layers.5.shared_experts.w1", ffn, shared_hidden, r0.compute, H, INTERMEDIATE);
            activation<<<blocks(INTERMEDIATE), 256, 0, r0.compute>>>(shared_hidden, INTERMEDIATE);
            linear(r0, "layers.5.shared_experts.w2", shared_hidden, shared, r0.compute, INTERMEDIATE, H);
            local_experts.get(); remote_experts.get(); halo_experts.get();
            HIP_CHECK(hipMemcpyAsync(partial0, host_partial0.data(), LATENT * sizeof(float), hipMemcpyHostToDevice, r0.compute));
            HIP_CHECK(hipMemcpyAsync(partial1, host_partial1.data(), LATENT * sizeof(float), hipMemcpyHostToDevice, r0.compute));
            HIP_CHECK(hipMemcpyAsync(partial2, host_partial2.data(), LATENT * sizeof(float), hipMemcpyHostToDevice, r0.compute));
            sum_three_bf16<<<blocks(LATENT), 256, 0, r0.compute>>>(partial0, partial1, partial2, routed_latent, LATENT);
            rms_norm<<<1, 256, 0, r0.compute>>>(routed_latent, r0.weight("layers.5.routed_expert_norm.weight"), routed_norm, LATENT);
            linear(r0, "layers.5.routed_expert_up_proj", routed_norm, routed, r0.compute, LATENT, H);
            add_bf16<<<blocks(H), 256, 0, r0.compute>>>(shared, routed, update, H);
            wide_write<<<blocks(STREAM_COUNT * H), 256, 0, r0.compute>>>(next_streams, update,
                r0.weight("layers.5.ffn_connection.writer.write_logit"),
                r0.weight("layers.5.ffn_connection.writer.discount.retention_logit"), streams, H);
            HIP_CHECK(hipStreamSynchronize(r0.compute));
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
        }

        std::ofstream output(argv[4], std::ios::binary);
        append(output, read_array(streams, STREAM_COUNT * H));
        append(output, read_array(mixer, H));
        append(output, read_array(shortcut, H));
        append(output, read_array(q, 8192));
        append(output, read_array(k, 256));
        append(output, read_array(v8, 256));
        append(output, read_array(ffn, H));
        append(output, read_array(routed_latent, LATENT));
        append(output, read_array(shared, H));
        append(output, read_array(routed, H));
        output.close();
        std::ofstream result(argv[5]);
        result << "{\n  \"transport\": \"host-staged\",\n  \"steps\": " << steps
               << ",\n  \"median_ms\": " << median(times) << ",\n  \"times_ms\": [";
        for (size_t i = 0; i < times.size(); ++i) { if (i) result << ','; result << times[i]; }
        result << "],\n  \"route_ids\": [";
        for (size_t i = 0; i < routes.ids.size(); ++i) { if (i) result << ','; result << routes.ids[i]; }
        result << "],\n  \"devices\": {\"trunk\": 0, \"expert_ranks\": [0,1], \"halo_expert\": " << halo_expert << "},\n";
        result << "  \"weights\": {\"resident_experts\": 512, \"halo_duplicated_experts\": 1}\n}\n";
        std::cout << "median_ms " << median(times) << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "native_block: " << error.what() << "\n";
        return 1;
    }
}
