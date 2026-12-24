#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "exl3.hpp"
#include "tensor_io.h"

namespace {
constexpr int H = 5632, Q = 8192, KV = 256, QKV = 8704;
constexpr int INDEX_Q = 1024, INDEX_HEADS = 8, INDEX_DIM = 128;
constexpr int TOPK = 2048, TOKENS = 6;
constexpr float EPS = 1e-5f;
constexpr float INDEX_EPS = 1e-6f;

__device__ float bf16_bits(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ float bf16(float x) { return bf16_bits(__bfloat16_as_ushort(__float2bfloat16(x))); }
__device__ float half_bits(uint16_t x) { return __half2float(__builtin_bit_cast(__half, x)); }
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
__global__ void cast_bf16(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16(x[i]);
}
__global__ void wide_read(const float* streams, const uint16_t* logits, float* shortcut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float x = 0;
    for (int s = 0; s < 3; ++s) {
        float factor = bf16(1.0f / (1.0f + expf(-bf16_bits(logits[s]))));
        x += factor * streams[s * H + i];
    }
    shortcut[i] = bf16(x);
}
__global__ void rms_norm(const float* x, const uint16_t* w, float* y) {
    __shared__ float scratch[32];
    float sum = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) sum += x[i] * x[i];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    for (int i = threadIdx.x; i < H; i += blockDim.x) y[i] = bf16(x[i] * rsqrtf(sum / H + EPS) * bf16_bits(w[i]));
}
__global__ void layer_norm(const float* x, const uint16_t* w, const uint16_t* b, float* y, int n) {
    __shared__ float scratch[32];
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    float mean = sum / n;
    __syncthreads();
    sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float d = x[i] - mean; sum += d * d; }
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    float inverse = rsqrtf(sum / n + INDEX_EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = bf16((x[i] - mean) * inverse * half_bits(w[i]) + half_bits(b[i]));
}
__global__ void dense_bf16(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x;
    __shared__ float scratch[32];
    float sum = 0;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) sum += half_bits(w[row * cols + col]) * x[col];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    if (threadIdx.x == 0) y[row] = bf16(sum);
}
__device__ unsigned char fp8(float x) {
    float a = fabsf(x);
    unsigned char sign = x < 0 ? 0x80 : 0;
    if (a == 0) return sign;
    int exponent = floorf(log2f(a));
    float step = exponent < -6 ? 0.001953125f : exp2f(exponent - 3);
    a = fminf(rintf(a / step) * step, 448.0f);
    exponent = floorf(log2f(a));
    if (exponent < -6) return sign | (unsigned char)lrintf(a / 0.001953125f);
    return sign | ((exponent + 7) << 3) | lrintf((a / exp2f(exponent) - 1) * 8);
}
__device__ float from_fp8(unsigned char x) {
    int exponent = (x >> 3) & 15, mantissa = x & 7;
    float value = exponent == 0 ? mantissa * 0.001953125f : exp2f(exponent - 7) * (1 + mantissa / 8.0f);
    return x & 0x80 ? -value : value;
}
__device__ float up_scale(float amax) {
    if (amax < 1e-10f) amax = 1e-10f;
    return exp2f(ceilf(log2f(amax / 448.0f)));
}
__global__ void cache_kv(const float* input, unsigned char* cache, float* scales) {
    for (int group = 0; group < 2; ++group) {
        float amax = 0;
        for (int j = threadIdx.x; j < 128; j += blockDim.x) amax = fmaxf(amax, fabsf(input[group * 128 + j]));
        __shared__ float scratch[32];
        float maximum = amax;
        for (int offset = 16; offset; offset >>= 1) maximum = fmaxf(maximum, __shfl_down(maximum, offset));
        if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = maximum;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 1; i < (blockDim.x + 31) / 32; ++i) scratch[0] = fmaxf(scratch[0], scratch[i]);
            scales[group] = up_scale(scratch[0]);
        }
        __syncthreads();
        float scale = scales[group];
        for (int j = threadIdx.x; j < 128; j += blockDim.x)
            cache[group * 128 + j] = fp8(input[group * 128 + j] / scale);
        __syncthreads();
    }
}
__global__ void cache_index_k(const float* k, unsigned char* cache, float* scale) {
    float amax = 0;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) amax = fmaxf(amax, fabsf(k[i]));
    for (int offset = 16; offset; offset >>= 1) amax = fmaxf(amax, __shfl_down(amax, offset));
    __shared__ float shared_scale;
    if (threadIdx.x == 0) { shared_scale = up_scale(amax); *scale = shared_scale; }
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) cache[i] = fp8(k[i] / shared_scale);
}
__global__ void cache_index_q(const float* q, unsigned char* cache, float* scales) {
    int head = blockIdx.x;
    const float* x = q + head * 128;
    float amax = 0;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) amax = fmaxf(amax, fabsf(x[i]));
    for (int offset = 16; offset; offset >>= 1) amax = fmaxf(amax, __shfl_down(amax, offset));
    __shared__ float shared_scale;
    if (threadIdx.x == 0) { shared_scale = up_scale(amax); scales[head] = shared_scale; }
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) cache[head * 128 + i] = fp8(x[i] / shared_scale);
}
__global__ void index_scores(const unsigned char* q, const float* q_scales, const float* weights,
                             const unsigned char* keys, const float* key_scales, float* scores) {
    int position = blockIdx.x;
    float score = 0;
    for (int h = 0; h < INDEX_HEADS; ++h) {
        float dot = 0;
        for (int d = threadIdx.x; d < 128; d += blockDim.x)
            dot += from_fp8(q[h * 128 + d]) * from_fp8(keys[position * 128 + d]);
        __shared__ float scratch[32];
        reduce_sum(dot, scratch, threadIdx.x & 31, 32);
        score += fmaxf(dot, 0.0f) * q_scales[h] * key_scales[position] * bf16(weights[h]);
    }
    if (threadIdx.x == 0) scores[position] = score * 0.03125f;
}
__global__ void sparse_attention(const float* query, const unsigned char* kv, const float* scales,
                                 const int* selected, int count, float* output) {
    int head = blockIdx.x;
    const float* q = query + head * 256;
    float local_max = -INFINITY;
    for (int j = 0; j < count; ++j) {
        int position = selected[j];
        float score = 0;
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            float a = q[d] * from_fp8(kv[position * 512 + d]) * scales[position * 4];
            float b = q[128 + d] * from_fp8(kv[position * 512 + 128 + d]) * scales[position * 4 + 1];
            score += a + b;
        }
        __shared__ float scratch[32];
        __shared__ float row_score;
        reduce_sum(score, scratch, threadIdx.x & 31, 32);
        if (threadIdx.x == 0) row_score = score * 0.0625f;
        __syncthreads();
        local_max = fmaxf(local_max, row_score);
    }
    float denominator = 0;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) output[head * 256 + d] = 0;
    for (int j = 0; j < count; ++j) {
        int position = selected[j];
        float score = 0;
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            score += q[d] * from_fp8(kv[position * 512 + d]) * scales[position * 4];
            score += q[128 + d] * from_fp8(kv[position * 512 + 128 + d]) * scales[position * 4 + 1];
        }
        __shared__ float scratch[32];
        __shared__ float probability;
        reduce_sum(score, scratch, threadIdx.x & 31, 32);
        if (threadIdx.x == 0) probability = expf(score * 0.0625f - local_max);
        __syncthreads();
        denominator += probability;
        for (int d = threadIdx.x; d < 256; d += blockDim.x)
            output[head * 256 + d] += probability * from_fp8(kv[position * 512 + 256 + d]) * scales[position * 4 + 2 + d / 128];
    }
    for (int d = threadIdx.x; d < 256; d += blockDim.x) output[head * 256 + d] = bf16(output[head * 256 + d] / denominator);
}
__global__ void sparse_attention_online(const float* query, const unsigned char* kv, const float* scales,
                                        const int* selected, int count, float* output) {
    int head = blockIdx.x;
    const float* q = query + head * 256;
    float max_score = -INFINITY;
    float denominator = 0;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) output[head * 256 + d] = 0;
    for (int j = 0; j < count; ++j) {
        int position = selected[j];
        float score = 0;
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            score += q[d] * from_fp8(kv[position * 512 + d]) * scales[position * 4];
            score += q[128 + d] * from_fp8(kv[position * 512 + 128 + d]) * scales[position * 4 + 1];
        }
        __shared__ float scratch[32], row_score;
        reduce_sum(score, scratch, threadIdx.x & 31, 32);
        if (threadIdx.x == 0) row_score = score * 0.0625f;
        __syncthreads();
        float next_max = fmaxf(max_score, row_score);
        float old_weight = expf(max_score - next_max);
        float probability = expf(row_score - next_max);
        denominator = denominator * old_weight + probability;
        for (int d = threadIdx.x; d < 256; d += blockDim.x) {
            float value = from_fp8(kv[position * 512 + 256 + d]) * scales[position * 4 + 2 + d / 128];
            output[head * 256 + d] = output[head * 256 + d] * old_weight + probability * value;
        }
        max_score = next_max;
    }
    for (int d = threadIdx.x; d < 256; d += blockDim.x) output[head * 256 + d] = bf16(output[head * 256 + d] / denominator);
}
int blocks(int n) { return (n + 255) / 256; }
void exl3(Device& d, const std::string& prefix, const float* x, float* y, int k, int n) {
    int k2 = int(16 * d.weight_sizes.at(prefix + ".trellis") / (size_t(k) * n));
    engine::Exl3View view{d.weight(prefix + ".trellis"), d.weight(prefix + ".suh"), d.weight(prefix + ".svh"), k, n, k2};
    engine::exl3_matvec(view, x, y, d.compute);
    cast_bf16<<<blocks(n), 256, 0, d.compute>>>(y, n);
}
template<class T> void append(std::ofstream& out, const std::vector<T>& x) {
    out.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(T));
}
template<class T> std::vector<T> download(const T* pointer, size_t count) {
    std::vector<T> x(count);
    HIP_CHECK(hipMemcpy(x.data(), pointer, x.size() * sizeof(T), hipMemcpyDeviceToHost));
    return x;
}
}

int main(int argc, char** argv) {
    if (argc != 5) { std::cerr << "usage: dsa_sequence_test LAYER_MANIFEST LAYER_FILE INPUT_F32 OUTPUT\n"; return 2; }
    try {
        Weights weights(argv[1], argv[2]);
        Device d(0);
        const std::string p = "layers.5.";
        for (const char* name : {"attention.wq.trellis", "attention.wq.suh", "attention.wq.svh",
             "attention.wk.trellis", "attention.wk.suh", "attention.wk.svh",
             "attention.wv.trellis", "attention.wv.suh", "attention.wv.svh",
             "attention.wo.trellis", "attention.wo.suh", "attention.wo.svh", "attention.indexer.wq_b.trellis",
             "attention.indexer.wq_b.suh", "attention.indexer.wq_b.svh", "attention.indexer.wk.weight",
             "attention.indexer.weights_proj.weight",
             "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
             "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias",
             "attention_norm.weight", "attention_connection.reader.read_logit"}) d.load(weights, p + name);
        float* streams = d.buffer("streams", TOKENS * 3 * H);
        std::vector<float> initial(TOKENS * 3 * H);
        std::ifstream fixture(argv[3], std::ios::binary);
        fixture.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
        if (!fixture) throw std::runtime_error("invalid DSA input fixture");
        HIP_CHECK(hipMemcpy(streams, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        auto kv = (unsigned char*)d.buffer("kv_bytes", TOKENS * 512 / 4);
        auto index_k = (unsigned char*)d.buffer("index_k_bytes", TOKENS * 128 / 4);
        float* kv_scales = d.buffer("kv_scales", TOKENS * 4);
        float* index_scales = d.buffer("index_scales", TOKENS);
        float* q_scales = d.buffer("q_scales", INDEX_HEADS);
        auto index_q = (unsigned char*)d.buffer("index_q_bytes", INDEX_Q / 4);
        int* selected = reinterpret_cast<int*>(d.buffer("selected", TOPK));
        float* scores = d.buffer("scores", TOKENS);
        std::ofstream output(argv[4], std::ios::binary);
        for (int token = 0; token < TOKENS; ++token) {
            float* shortcut = d.buffer("shortcut", H);
            float* normed = d.buffer("normed", H);
            float* qkv = d.buffer("qkv", QKV);
            float* q_norm = d.buffer("q_norm", H);
            float* iq = d.buffer("iq", INDEX_Q);
            float* kw = d.buffer("kw", INDEX_DIM + INDEX_HEADS);
            float* ik = d.buffer("ik", INDEX_DIM);
            float* attn = d.buffer("attn", Q);
            float* mixer = d.buffer("mixer", H);
            wide_read<<<blocks(H), 256, 0, d.compute>>>(streams + token * 3 * H,
                                                         d.weight(p + "attention_connection.reader.read_logit"), shortcut);
            rms_norm<<<1, 256, 0, d.compute>>>(shortcut, d.weight(p + "attention_norm.weight"), normed);
            exl3(d, p + "attention.wq", normed, qkv, H, Q);
            exl3(d, p + "attention.wk", normed, qkv + Q, H, KV);
            exl3(d, p + "attention.wv", normed, qkv + Q + KV, H, KV);
            cache_kv<<<1, 256, 0, d.compute>>>(qkv + Q, kv + token * 512, kv_scales + token * 4);
            cache_kv<<<1, 256, 0, d.compute>>>(qkv + Q + KV, kv + token * 512 + KV, kv_scales + token * 4 + 2);
            layer_norm<<<1, 256, 0, d.compute>>>(normed, d.weight(p + "attention.indexer.q_input_norm.weight"),
                                                  d.weight(p + "attention.indexer.q_input_norm.bias"), q_norm, H);
            exl3(d, p + "attention.indexer.wq_b", q_norm, iq, H, INDEX_Q);
            dense_bf16<<<INDEX_DIM, 256, 0, d.compute>>>(d.weight(p + "attention.indexer.wk.weight"), normed, kw, INDEX_DIM, H);
            dense_bf16<<<INDEX_HEADS, 256, 0, d.compute>>>(d.weight(p + "attention.indexer.weights_proj.weight"), normed, kw + INDEX_DIM, INDEX_HEADS, H);
            layer_norm<<<1, 256, 0, d.compute>>>(kw, d.weight(p + "attention.indexer.k_norm.weight"),
                                                  d.weight(p + "attention.indexer.k_norm.bias"), ik, INDEX_DIM);
            cache_index_k<<<1, 128, 0, d.compute>>>(ik, index_k + token * 128, index_scales + token);
            cache_index_q<<<INDEX_HEADS, 128, 0, d.compute>>>(iq, index_q, q_scales);
            index_scores<<<token + 1, 128, 0, d.compute>>>(index_q, q_scales, kw + INDEX_DIM, index_k, index_scales, scores);
            auto host_scores = download(scores, token + 1);
            std::vector<int> order(token + 1);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return host_scores[a] > host_scores[b]; });
            order.resize(TOPK, -1);
            HIP_CHECK(hipMemcpy(selected, order.data(), order.size() * sizeof(int), hipMemcpyHostToDevice));
            sparse_attention_online<<<32, 256, 0, d.compute>>>(qkv, kv, kv_scales, selected, token + 1, attn);
            exl3(d, p + "attention.wo", attn, mixer, Q, H);
            HIP_CHECK(hipStreamSynchronize(d.compute));
            append(output, download(qkv, QKV));
            append(output, order);
            append(output, download(attn, Q));
            append(output, download(mixer, H));
            append(output, host_scores);
            std::cout << "token " << token << " topk";
            for (int i = 0; i < std::min(4, token + 1); ++i) std::cout << " " << order[i];
            std::cout << "\n";
        }
        std::cout << "general DSA sequence complete tokens=" << TOKENS << "\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
