#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include "matrix.hip"

namespace model {
constexpr int H = 5632, LATENT = 1536, MOE_INTERMEDIATE = 7168;
constexpr int DENSE_INTERMEDIATE = 22528, Q = 8192, KV = 256;
constexpr int INDEX_HEADS = 8, INDEX_DIM = 128, INDEX_Q = 1024, TOPK = 2048;
constexpr float EPS = 1e-5f, INDEX_EPS = 1e-6f;

__device__ float bf16_bits(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ float half_bits(uint16_t x) { return __half2float(__builtin_bit_cast(__half, x)); }
__device__ float bf16(float x) { return bf16_bits(__bfloat16_as_ushort(__float2bfloat16(x))); }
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
__global__ void clear(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0;
}
__global__ void wide_read(const float* streams, const uint16_t* logits, float* shortcut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float x = 0;
    for (int s = 0; s < 3; ++s) x += bf16(1.0f / (1.0f + expf(-bf16_bits(logits[s])))) * streams[s * H + i];
    shortcut[i] = bf16(x);
}
// Kernels that run in one group per token take the token from blockIdx.x; the
// others take it from blockIdx.y. Token t's inputs and outputs follow token t-1's.
__global__ void rms_norm(const float* x, const uint16_t* w, float* y, int n) {
    __shared__ float scratch[32];
    x += blockIdx.x * n;
    y += blockIdx.x * n;
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = bf16(x[i] * rsqrtf(sum / n + EPS) * bf16_bits(w[i]));
}
// wide_read followed by rms_norm over H values, in one launch. One group per token.
__global__ void wide_read_norm(const float* streams, const uint16_t* logits, const uint16_t* w, float* y) {
    __shared__ float scratch[32];
    streams += blockIdx.x * 3 * H;
    y += blockIdx.x * H;
    float gates[3], sum = 0;
    for (int s = 0; s < 3; ++s) gates[s] = bf16(1.0f / (1.0f + expf(-bf16_bits(logits[s]))));
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float x = 0;
        for (int s = 0; s < 3; ++s) x += gates[s] * streams[s * H + i];
        y[i] = x = bf16(x);
        sum += x * x;
    }
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    for (int i = threadIdx.x; i < H; i += blockDim.x) y[i] = bf16(y[i] * rsqrtf(sum / H + EPS) * bf16_bits(w[i]));
}
__global__ void layer_norm(const float* x, const uint16_t* w, const uint16_t* b, float* y, int n) {
    __shared__ float scratch[32];
    x += blockIdx.x * n;
    y += blockIdx.x * n;
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i];
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    float mean = sum / n;
    __syncthreads();
    sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float d = x[i] - mean; sum += d * d; }
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    float inverse = rsqrtf(sum / n + INDEX_EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = bf16((x[i] - mean) * inverse * half_bits(w[i]) + half_bits(b[i]));
}
__global__ void wide_write(float* streams, const float* update, const uint16_t* write_logits,
                           const uint16_t* retention_logits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * 3) return;
    streams += blockIdx.y * 3 * H;
    update += blockIdx.y * H;
    int s = i / H;
    float write = 2.0f / (1.0f + expf(-bf16_bits(write_logits[s])));
    float retention = 1.0f - 0.1f / (1.0f + expf(bf16_bits(retention_logits[s])));
    streams[i] = bf16(update[i % H] * write + streams[i] * retention);
}
// 32 threads per row, each with 8 of 256 partial sums. `cols` is a multiple of 256.
// The order of the additions decides the bits of the result.
__global__ void dense_f16(const uint16_t* w, const float* x, float* y, int rows, int cols) {
    constexpr int PER = 8, WIDTH = 32 / PER;
    __shared__ float scratch[PER];
    struct Values { float v[PER]; };
    struct Words { uint32_t v[PER / 2]; };
    const int row = blockIdx.x, lane = threadIdx.x;
    w += size_t(row) * cols;
    x += blockIdx.y * cols;
    y += blockIdx.y * rows;
    float sums[PER] = {};
    for (int col = lane * PER; col < cols; col += 256) {
        const Words words = *reinterpret_cast<const Words*>(w + col);
        const Values values = *reinterpret_cast<const Values*>(x + col);
        #pragma unroll
        for (int i = 0; i < PER; ++i) sums[i] += half_bits(words.v[i / 2] >> (i % 2 * 16)) * values.v[i];
    }
    #pragma unroll
    for (int offset = WIDTH / 2; offset; offset >>= 1)
        #pragma unroll
        for (int i = 0; i < PER; ++i) sums[i] += __shfl_down(sums[i], offset, WIDTH);
    #pragma unroll
    for (int offset = PER / 2; offset; offset >>= 1)
        #pragma unroll
        for (int i = 0; i < offset; ++i) sums[i] += sums[i + offset];
    if (lane % WIDTH == 0) scratch[lane / WIDTH] = sums[0];
    __syncthreads();
    if (lane) return;
    float sum = 0;
    for (float part : scratch) sum += part;
    y[row] = bf16(sum);
}
__global__ void route_top10(const float* logits, const float* bias, int* ids, float* weights) {
    __shared__ float keys[512], scores[512];
    int i = threadIdx.x;
    scores[i] = 1.0f / (1.0f + expf(-logits[i]));
    keys[i] = logits[i] + bias[i];
    __syncthreads();
    if (i == 0) {
        float weight_sum = 0;
        bool used[512] = {};
        for (int k = 0; k < 10; ++k) {
            int best = -1;
            float best_key = -INFINITY;
            for (int j = 0; j < 512; ++j)
                if (!used[j] && (best < 0 || keys[j] > best_key)) { best = j; best_key = keys[j]; }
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
// Row 0 of the grid stores each token's key, row 1 its value. The input holds
// `tokens` keys, then their values; the cache keeps a token's key and value together.
// `first` is the first token's position. The cache holds `capacity` positions
// and starts over at its end.
__global__ void cache_kv(const float* input, int tokens, unsigned char* cache, float* scales, int first, int capacity) {
    const int row = (first + blockIdx.x) % capacity;
    input += (blockIdx.y * tokens + blockIdx.x) * KV;
    cache += size_t(row) * 2 * KV + blockIdx.y * KV;
    scales += row * 4 + blockIdx.y * 2;
    for (int group = 0; group < 2; ++group) {
        float maximum = 0;
        for (int j = threadIdx.x; j < 128; j += blockDim.x) maximum = fmaxf(maximum, fabsf(input[group * 128 + j]));
        for (int offset = 16; offset; offset >>= 1) maximum = fmaxf(maximum, __shfl_down(maximum, offset));
        __shared__ float scratch[32];
        if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = maximum;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 1; i < (blockDim.x + 31) / 32; ++i) scratch[0] = fmaxf(scratch[0], scratch[i]);
            scales[group] = up_scale(scratch[0]);
        }
        __syncthreads();
        float scale = scales[group];
        for (int j = threadIdx.x; j < 128; j += blockDim.x) cache[group * 128 + j] = fp8(input[group * 128 + j] / scale);
        __syncthreads();
    }
}
// The two index caches take the maximum within one wave: launch them with 32 threads.
__global__ void cache_index_k(const float* k, unsigned char* cache, float* scale) {
    k += blockIdx.x * 128;
    cache += blockIdx.x * 128;
    scale += blockIdx.x;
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
__global__ void sparse_attention(const float* query, const unsigned char* kv, const float* scales,
                                 const int* selected, int count, float* output) {
    int head = blockIdx.x;
    const float* q = query + head * 256;
    float local_max = -INFINITY;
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
        __shared__ float scratch[32], probability;
        reduce_sum(score, scratch, threadIdx.x & 31, 32);
        if (threadIdx.x == 0) probability = expf(score * 0.0625f - local_max);
        __syncthreads();
        denominator += probability;
        for (int d = threadIdx.x; d < 256; d += blockDim.x)
            output[head * 256 + d] += probability * from_fp8(kv[position * 512 + 256 + d]) * scales[position * 4 + 2 + d / 128];
    }
    for (int d = threadIdx.x; d < 256; d += blockDim.x) output[head * 256 + d] = bf16(output[head * 256 + d] / denominator);
}
__device__ uint32_t ordered_key(float x) {
    uint32_t bits = __float_as_uint(x + 0.0f);  // + 0 turns -0 into +0, so the two compare equal.
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}
// The k highest scores of up to 2^20 positions. select_topk alone reads every
// score five times with one group per token. For long contexts two launches over
// the whole GPU go first: topk_histogram counts the scores of each tile by their
// upper bits, topk_candidates keeps those that can still be among the k highest.
// Grid of both: (tiles, tokens), 256 threads. In all three, each token has
// `stride` scores and sees one position more than the token before it.
constexpr int TOPK_TILE = 32768, TOPK_BINS = 4096;
__device__ int topk_bin(float x) {
    uint32_t key = ordered_key(x);
    return key & 0x80000000u ? key >> 19 & (TOPK_BINS - 1) : 0;  // 8 exponent and 4 mantissa bits
}
// Adds to `histogram`, TOPK_BINS per token; select_topk sets it back to 0.
__global__ void topk_histogram(const float* scores, int stride, int n, int* histogram) {
    __shared__ int bins[TOPK_BINS];
    scores += size_t(blockIdx.y) * stride;
    histogram += blockIdx.y * TOPK_BINS;
    const int first = blockIdx.x * TOPK_TILE, end = min(first + TOPK_TILE, n + int(blockIdx.y));
    for (int i = threadIdx.x; i < TOPK_BINS; i += 256) bins[i] = 0;
    __syncthreads();
    for (int i = first + threadIdx.x; i < end; i += 256) atomicAdd(&bins[topk_bin(scores[i])], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < TOPK_BINS; i += 256) if (bins[i]) atomicAdd(&histogram[i], bins[i]);
}
// Moves the candidates of each tile to its start, in order: the scores in place,
// their positions within the tile to `offsets`, their number to `counts`.
__global__ void topk_candidates(float* scores, int stride, int n, int k, const int* histogram, uint16_t* offsets, int* counts) {
    constexpr int SPAN = TOPK_BINS / 256;
    __shared__ int span_count[256], wave_count[8], cutoff;
    const int thread = threadIdx.x, wave = thread / 32;
    const uint32_t below = (1u << (thread % 32)) - 1;
    const int first = blockIdx.x * TOPK_TILE, end = min(first + TOPK_TILE, n + int(blockIdx.y));
    scores += size_t(blockIdx.y) * stride;
    offsets += size_t(blockIdx.y) * stride;
    histogram += blockIdx.y * TOPK_BINS;
    // The bin of the k-th highest score.
    int count = 0;
    for (int i = 0; i < SPAN; ++i) count += histogram[thread * SPAN + i];
    span_count[thread] = count;
    __syncthreads();
    if (thread == 0) {
        int span = 255, quota = k;
        while (quota > span_count[span]) quota -= span_count[span--];
        int bin = span * SPAN + SPAN - 1;
        while (quota > histogram[bin]) quota -= histogram[bin--];
        cutoff = bin;
    }
    __syncthreads();
    int kept = 0;
    for (int base = first; base < end; base += 256) {
        const int i = base + thread;
        const float score = i < end ? scores[i] : 0;
        const bool keep = i < end && topk_bin(score) >= cutoff;
        const uint32_t mask = uint32_t(__ballot(keep));
        if (thread % 32 == 0) wave_count[wave] = __popc(mask);
        __syncthreads();  // All of these scores are read before any is overwritten.
        int rank = kept + __popc(mask & below);
        for (int w = 0; w < 8; ++w) {
            if (w < wave) rank += wave_count[w];
            kept += wave_count[w];
        }
        if (keep) {
            scores[first + rank] = score;
            offsets[first + rank] = i - first;
        }
        __syncthreads();
    }
    if (thread == 0) counts[blockIdx.y * gridDim.x + blockIdx.x] = kept;
}
// Writes the positions of the k highest scores in ascending order; the earliest
// positions win ties. Needs k < n and one group of 256 threads per token. Reads
// the candidates of `tiles` tiles, or all n scores if `tiles` is 0.
__global__ void select_topk(const float* scores, int stride, int n, int k, int* selected,
                            int tiles, const uint16_t* offsets, const int* counts, int* histogram) {
    scores += size_t(blockIdx.x) * stride;
    selected += blockIdx.x * k;
    n += blockIdx.x;
    const int lists = tiles ? tiles : 1;
    if (tiles) {
        offsets += size_t(blockIdx.x) * stride;
        counts += blockIdx.x * tiles;
        for (int i = threadIdx.x; i < TOPK_BINS; i += 256) histogram[blockIdx.x * TOPK_BINS + i] = 0;
    }
    __shared__ int bins[256], above_count[8], tie_count[8], quota;
    __shared__ uint32_t threshold;
    const int thread = threadIdx.x, wave = thread / 32;
    const uint32_t below = (1u << (thread % 32)) - 1;
    if (thread == 0) { threshold = 0; quota = k; }
    // Find the k-th highest key, one byte at a time from the top.
    for (int shift = 24; shift >= 0; shift -= 8) {
        bins[thread] = 0;
        __syncthreads();
        for (int list = 0; list < lists; ++list) {
            const int first = list * TOPK_TILE, end = tiles ? first + counts[list] : n;
            for (int i = first + thread; i < end; i += 256) {
                uint32_t key = ordered_key(scores[i]);
                if (shift == 24 || key >> (shift + 8) == threshold) atomicAdd(&bins[key >> shift & 255], 1);
            }
        }
        __syncthreads();
        if (thread == 0) {
            int bin = 255;
            while (quota > bins[bin]) quota -= bins[bin--];
            threshold = threshold << 8 | bin;
        }
        __syncthreads();
    }
    // Keep every key above the threshold and the first `quota` keys equal to it.
    int above_before = 0, ties_before = 0;
    for (int list = 0; list < lists; ++list) {
        const int first = list * TOPK_TILE, end = tiles ? first + counts[list] : n;
        for (int base = first; base < end; base += 256) {
            int i = base + thread;
            uint32_t key = i < end ? ordered_key(scores[i]) : 0;
            bool above = i < end && key > threshold, tie = i < end && key == threshold;
            uint32_t above_mask = uint32_t(__ballot(above)), tie_mask = uint32_t(__ballot(tie));
            if (thread % 32 == 0) { above_count[wave] = __popc(above_mask); tie_count[wave] = __popc(tie_mask); }
            __syncthreads();
            int above_rank = above_before + __popc(above_mask & below), tie_rank = ties_before + __popc(tie_mask & below);
            for (int w = 0; w < 8; ++w) {
                if (w < wave) { above_rank += above_count[w]; tie_rank += tie_count[w]; }
                above_before += above_count[w];
                ties_before += tie_count[w];
            }
            if (above || (tie && tie_rank < quota))
                selected[above_rank + min(tie_rank, quota)] = tiles ? first + offsets[i] : i;
            __syncthreads();
        }
    }
}
// Without `selected`, attends to positions 0..count-1.
__global__ void sparse_attention_online(const float* query, const unsigned char* kv, const float* scales,
                                        const int* selected, int count, float* output) {
    int head = blockIdx.x;
    const float* q = query + head * 256;
    float max_score = -INFINITY;
    float denominator = 0;
    for (int d = threadIdx.x; d < 256; d += blockDim.x) output[head * 256 + d] = 0;
    for (int j = 0; j < count; ++j) {
        int position = selected ? selected[j] : j;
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
// Same value as from_fp8, without exp2f. Subnormals rely on float denormals.
__device__ float fp8_bits(uint32_t x) {
    return __uint_as_float((x & 0x80) << 24 | (x & 0x7f) << 20) * 0x1p120f;
}
// One group of 256 threads per head: threads split the rows to score them, then
// split the dimensions to sum the values. With `selected`, each token attends to
// its own TOPK positions. Without, the first token attends to positions
// 0..count-1 and each later token to one more. No token may exceed TOPK.
__global__ void sparse_attention_rows(const float* query, const unsigned char* kv, const float* scales,
                                      const int* selected, int count, float* output) {
    __shared__ float weights[TOPK], maxima[32], sums[32];
    int head = blockIdx.x, thread = threadIdx.x;
    query += blockIdx.y * Q;
    output += blockIdx.y * Q;
    if (selected) selected += blockIdx.y * TOPK;
    else count += blockIdx.y;
    const float* q = query + head * 256;
    float maximum = -INFINITY;
    for (int j = thread; j < count; j += blockDim.x) {
        int position = selected ? selected[j] : j;
        const uint32_t* key = reinterpret_cast<const uint32_t*>(kv + size_t(position) * 512);
        float score = 0;
        for (int half = 0; half < 2; ++half) {
            float dot = 0;
            for (int d = 0; d < 128; d += 4) {
                uint32_t word = key[(half * 128 + d) / 4];
                for (int b = 0; b < 4; ++b) dot = fmaf(q[half * 128 + d + b], fp8_bits(word >> (8 * b)), dot);
            }
            score += dot * scales[position * 4 + half];
        }
        weights[j] = score * 0.0625f;
        maximum = fmaxf(maximum, weights[j]);
    }
    for (int offset = 16; offset; offset >>= 1) maximum = fmaxf(maximum, __shfl_down(maximum, offset));
    if ((thread & 31) == 0) maxima[thread / 32] = maximum;
    __syncthreads();
    maximum = maxima[0];
    for (int i = 1; i < blockDim.x / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
    float denominator = 0;
    for (int j = thread; j < count; j += blockDim.x) {
        weights[j] = expf(weights[j] - maximum);
        denominator += weights[j];
    }
    reduce_sum(denominator, sums, thread & 31, 32);
    float value = 0;
    for (int j = 0; j < count; ++j) {
        int position = selected ? selected[j] : j;
        value = fmaf(weights[j] * scales[position * 4 + 2 + thread / 128],
                     fp8_bits(kv[size_t(position) * 512 + 256 + thread]), value);
    }
    output[head * 256 + thread] = bf16(value / denominator);
}
__global__ void scale_add(float* sum, const float* value, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sum[i] += scale * value[i];
}
// Only wakes the queue it is launched on.
__global__ void nothing() {}
__global__ void copy_words(const void* from, void* to, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) static_cast<uint32_t*>(to)[i] = static_cast<const uint32_t*>(from)[i];
}
// Copies the rows that `rows` lists, one per blockIdx.y, to the same places. n is even.
__global__ void copy_rows(const uint16_t* from, uint16_t* to, const int* rows, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= n) return;
    size_t at = size_t(rows[blockIdx.y]) * n + i;
    *reinterpret_cast<uint32_t*>(to + at) = *reinterpret_cast<const uint32_t*>(from + at);
}
// Moves BF16 values between floats and words, two per thread. n is even.
__global__ void pack_bf16(const float* from, uint16_t* to, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i < n) *reinterpret_cast<uint32_t*>(to + i) = engine::bf16_pair(from[i], from[i + 1]);
}
__global__ void unpack_bf16(const uint16_t* from, float* to, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= n) return;
    uint32_t pair = *reinterpret_cast<const uint32_t*>(from + i);
    to[i] = __uint_as_float(pair << 16);
    to[i + 1] = __uint_as_float(pair & 0xFFFF0000u);
}
__device__ float value_of(float x) { return x; }
__device__ float value_of(uint16_t x) { return bf16_bits(x); }
// The inputs named T are floats or BF16 words.
template<class T>
__global__ void route_sum(const T* outputs, const float* weights, float* sum, int routes, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    outputs += blockIdx.y * routes * n;
    weights += blockIdx.y * routes;
    sum += blockIdx.y * n;
    float value = 0;
    for (int k = 0; k < routes; ++k) value += weights[k] * value_of(outputs[k * n + i]);
    sum[i] = bf16(value);
}
__global__ void add(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
template<class T>
__global__ void add_bf16(float* a, const T* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = bf16(a[i] + value_of(b[i]));
}
// Starts the three streams of each token with its row of the token table.
__global__ void embedding(const uint16_t* rows, float* streams) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float value = bf16_bits(rows[blockIdx.y * H + i]);
    streams += blockIdx.y * H * 3;
    for (int stream = 0; stream < 3; ++stream) streams[stream * H + i] = value;
}
// The largest of `n` values that one group of argmax read; index -1 if all are -inf.
struct Pick { float value; int index; };
// Each of the gridDim.x groups of 256 threads writes the largest value of its share;
// best_pick chooses between them. `n` is a multiple of 256 * gridDim.x.
__global__ void argmax(const float* logits, int n, Pick* result) {
    __shared__ float values[256];
    __shared__ int indices[256];
    float best = -INFINITY;
    int index = -1;
    const int share = n / gridDim.x, begin = blockIdx.x * share;
    for (int i = begin + threadIdx.x; i < begin + share; i += blockDim.x)
        if (best < logits[i]) { best = logits[i]; index = i; }
    values[threadIdx.x] = best;
    indices[threadIdx.x] = index;
    __syncthreads();
    for (int width = blockDim.x / 2; width; width >>= 1) {
        if (threadIdx.x < width && values[threadIdx.x] < values[threadIdx.x + width]) {
            values[threadIdx.x] = values[threadIdx.x + width];
            indices[threadIdx.x] = indices[threadIdx.x + width];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) result[blockIdx.x] = {values[0], indices[0]};
}
// Equal values are ordered as in argmax: by the reversed bits of index % 256, then by index.
inline int best_pick(const Pick* picks, int count) {
    Pick best = picks[0];
    for (int i = 1; i < count; ++i) {
        const Pick& pick = picks[i];
        if (best.value < pick.value ||
            (best.value == pick.value && __builtin_bitreverse8(pick.index) < __builtin_bitreverse8(best.index)))
            best = pick;
    }
    return best.index;
}
}
