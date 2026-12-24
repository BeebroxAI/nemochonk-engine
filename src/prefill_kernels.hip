#pragma once
#include <algorithm>
#include "exl3.hpp"
#include "matrix.hip"
#include "model_kernels.hip"

// Prefill versions of the kernels in model_kernels.hip for many tokens per call.
// They add in another order, so the last bits differ from the one-token kernels.
namespace model {
constexpr int HEADS = 32, HEAD_DIM = 256;
constexpr int ATTENTION_TOKENS = 64;  // most tokens per launch of the attention kernels

// y = x * w^T with HALF (F16) or BF16 weights. x holds BF16 values. One group of
// 256 threads covers 32 rows and 64 tokens; its 8 waves split the columns, a
// multiple of 128. Grid: (rows / 32, tokens / 64), rounded up.
template<bool HALF>
__global__ void dense_matrix(const uint16_t* w, const float* x, float* y, int rows, int cols, int tokens) {
    using namespace engine;
    constexpr int PARTS = 8, TOKEN_BLOCKS = 4, ROW_BLOCKS = 2;
    __shared__ float sums[PARTS][8][32];
    const int lane = threadIdx.x % 32, part = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    const bool upper = lane >= 16;
    const int skip = upper ? 16 - OPERAND : 0, first_row = blockIdx.x * 32, first_token = blockIdx.y * 64;
    const uint16_t* weights[ROW_BLOCKS];
    const float* inputs[TOKEN_BLOCKS];
    for (int r = 0; r < ROW_BLOCKS; ++r) weights[r] = w + size_t(min(first_row + r * 16 + lane % 16, rows - 1)) * cols + skip;
    for (int t = 0; t < TOKEN_BLOCKS; ++t) inputs[t] = x + size_t(min(first_token + t * 16 + lane % 16, tokens - 1)) * cols + skip;
    Float8 sum[ROW_BLOCKS][TOKEN_BLOCKS] = {};
    const int count = cols / PARTS;
    for (int col = part * count; col < (part + 1) * count; col += 16) {
        OperandWords weight[ROW_BLOCKS];
        #pragma unroll
        for (int r = 0; r < ROW_BLOCKS; ++r) weight[r] = *reinterpret_cast<const OperandWords*>(weights[r] + col);
        #pragma unroll
        for (int t = 0; t < TOKEN_BLOCKS; ++t) {
            OperandWords input;
            #pragma unroll
            for (int i = 0; i < OPERAND / 2; ++i) {
                float a = inputs[t][col + 2 * i], b = inputs[t][col + 2 * i + 1];
                input[i] = HALF ? half_pair(a, b) : bf16_pair(a, b);
            }
            #pragma unroll
            for (int r = 0; r < ROW_BLOCKS; ++r) {
                if constexpr (HALF) sum[r][t] = multiply_add(__builtin_bit_cast(Operand, input), __builtin_bit_cast(Operand, weight[r]), sum[r][t]);
                else sum[r][t] = multiply_add(__builtin_bit_cast(BfOperand, input), __builtin_bit_cast(BfOperand, weight[r]), sum[r][t]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROW_BLOCKS; ++r) {
        #pragma unroll
        for (int t = 0; t < TOKEN_BLOCKS; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sums[part][i][lane] = sum[r][t][i];
            __syncthreads();
            float total = 0;
            #pragma unroll
            for (int p = 0; p < PARTS; ++p) total += sums[p][part][lane];
            const int row = first_row + r * 16 + lane % 16, token = first_token + t * 16 + result_row(upper, part);
            if (row < rows && token < tokens) y[size_t(token) * rows + row] = bf16(total);
            __syncthreads();
        }
    }
}

// How well each position's index key fits the index query of each token. A
// token's scores do not depend on how many tokens a call has. One wave covers 32
// positions and 8 tokens. Grid: (positions / 256, tokens / 8), rounded up; 256
// threads.
__global__ void index_scores_matrix(const unsigned char* q, const float* q_scales, const float* weights, const unsigned char* keys,
                                    const float* key_scales, float* scores, int positions, int tokens) {
#if defined(__gfx1201__)  // The FP8 instructions exist only there, and so does the trunk.
    using namespace engine;
    typedef int Bytes __attribute__((ext_vector_type(2)));
    const int lane = threadIdx.x % 32;
    const bool upper = lane >= 16;
    const int first_position = blockIdx.x * 256 + threadIdx.x / 32 * 32, first_token = blockIdx.y * 8;
    const unsigned char *queries[4], *key[2];
    for (int t = 0; t < 4; ++t)
        queries[t] = q + min(first_token + t * 2 + lane % 16 / 8, tokens - 1) * INDEX_Q + lane % 8 * INDEX_DIM + (upper ? 8 : 0);
    for (int p = 0; p < 2; ++p) key[p] = keys + size_t(min(first_position + p * 16 + lane % 16, positions - 1)) * INDEX_DIM + (upper ? 8 : 0);
    Float8 sum[4][2] = {};
    for (int d = 0; d < INDEX_DIM; d += 16) {
        Bytes right[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) right[p] = *reinterpret_cast<const Bytes*>(key[p] + d);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            Bytes left = *reinterpret_cast<const Bytes*>(queries[t] + d);
            #pragma unroll
            for (int p = 0; p < 2; ++p) sum[t][p] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(left, right[p], sum[t][p]);
        }
    }
    // Each lane now holds the 8 heads of one token and one position.
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int token = first_token + t * 2 + upper;
        if (token >= tokens) continue;
        float scale[INDEX_HEADS];
        #pragma unroll
        for (int h = 0; h < INDEX_HEADS; ++h) scale[h] = q_scales[token * INDEX_HEADS + h] * weights[token * INDEX_HEADS + h];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int position = first_position + p * 16 + lane % 16;
            if (position >= positions) continue;
            float score = 0;
            #pragma unroll
            for (int h = 0; h < INDEX_HEADS; ++h) score += fmaxf(sum[t][p][h], 0.0f) * scale[h];
            scores[size_t(token) * positions + position] = score * key_scales[position] * 0.03125f;
        }
    }
#endif
}

// Attention in three launches, with the arguments of sparse_attention_rows.
// `weights` holds HEADS * TOPK values per token. First the scores: one wave covers
// 32 rows and all heads. Grid: (rows / 256 rounded up, tokens); 256 threads.
// Cached keys and values times their scale, a power of 2, are exact in BF16.
__global__ void attention_scores(const float* query, const unsigned char* kv, const float* scales, const int* selected, int count,
                                 float* weights) {
    using namespace engine;
    query += blockIdx.y * Q;
    weights += size_t(blockIdx.y) * HEADS * TOPK;
    if (selected) selected += blockIdx.y * TOPK;
    else count += blockIdx.y;
    const int lane = threadIdx.x % 32, first = blockIdx.x * 256 + threadIdx.x / 32 * 32;
    const bool upper = lane >= 16;
    const int skip = upper ? 16 - OPERAND : 0;
    const uint32_t* keys[2];
    const float* key_scales[2];
    for (int b = 0; b < 2; ++b) {
        int row = min(first + b * 16 + lane % 16, count - 1), position = selected ? selected[row] : row;
        keys[b] = reinterpret_cast<const uint32_t*>(kv + size_t(position) * 512 + skip);
        key_scales[b] = scales + position * 4;
    }
    Float8 sum[2][2] = {};
    #pragma unroll 1
    for (int d = 0; d < HEAD_DIM; d += 16) {
        OperandWords left[2], right[2];
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float scale = key_scales[b][d / 128];
            #pragma unroll
            for (int i = 0; i < OPERAND / 4; ++i) {
                uint32_t word = keys[b][d / 4 + i];
                right[b][2 * i] = bf16_pair(fp8_bits(word) * scale, fp8_bits(word >> 8) * scale);
                right[b][2 * i + 1] = bf16_pair(fp8_bits(word >> 16) * scale, fp8_bits(word >> 24) * scale);
            }
            const float* q = query + (b * 16 + lane % 16) * HEAD_DIM + d + skip;
            #pragma unroll
            for (int i = 0; i < OPERAND / 2; ++i) left[b][i] = bf16_pair(q[2 * i], q[2 * i + 1]);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int b = 0; b < 2; ++b)
                sum[h][b] = multiply_add(__builtin_bit_cast(BfOperand, left[h]), __builtin_bit_cast(BfOperand, right[b]), sum[h][b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int row = first + b * 16 + lane % 16;
        if (row >= count) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) weights[(h * 16 + result_row(upper, i)) * TOPK + row] = sum[h][b][i] * 0.0625f;
        }
    }
}
// Turns the scores of one head into weights of at most 1 and stores their sum in
// `totals`. Each weight becomes two BF16 values, the larger one in the upper bits,
// that add up to it within 2^-17. Fills the last 16 rows with zeros.
// Grid: (HEADS, tokens); 256 threads.
__global__ void attention_softmax(float* weights, float* totals, bool selected, int count) {
    __shared__ float maxima[32], sums[32];
    const int thread = threadIdx.x;
    if (!selected) count += blockIdx.y;
    weights += (size_t(blockIdx.y) * HEADS + blockIdx.x) * TOPK;
    float maximum = -INFINITY;
    for (int j = thread; j < count; j += blockDim.x) maximum = fmaxf(maximum, weights[j]);
    for (int offset = 16; offset; offset >>= 1) maximum = fmaxf(maximum, __shfl_down(maximum, offset));
    if ((thread & 31) == 0) maxima[thread / 32] = maximum;
    __syncthreads();
    maximum = maxima[0];
    for (int i = 1; i < blockDim.x / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
    float total = 0;
    for (int j = thread; j < (count + 15) / 16 * 16; j += blockDim.x) {
        float weight = j < count ? expf(weights[j] - maximum) : 0.0f;
        total += weight;
        float high = bf16(weight);
        weights[j] = __uint_as_float(engine::bf16_pair(bf16(weight - high), high));
    }
    reduce_sum(total, sums, thread & 31, 32);
    if (thread == 0) totals[blockIdx.y * HEADS + blockIdx.x] = total;
}
// Sums the values. Each of the 8 waves covers 32 dimensions of all heads. One
// group of 256 threads per token.
__global__ void attention_values(const uint32_t* weights, const float* totals, const unsigned char* kv, const float* scales,
                                 const int* selected, int count, float* output) {
    using namespace engine;
    weights += size_t(blockIdx.x) * HEADS * TOPK;
    totals += blockIdx.x * HEADS;
    output += blockIdx.x * Q;
    if (selected) selected += blockIdx.x * TOPK;
    else count += blockIdx.x;
    const int lane = threadIdx.x % 32, first = threadIdx.x / 32 * 32;
    const bool upper = lane >= 16;
    const int skip = upper ? 16 - OPERAND : 0;
    Float8 sum[2][2] = {};
    #pragma unroll 1
    for (int row = 0; row < count; row += 16) {
        OperandWords high[2], low[2], right[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t* w = weights + (h * 16 + lane % 16) * TOPK + row + skip;
            #pragma unroll
            for (int i = 0; i < OPERAND / 2; ++i) {
                uint32_t a = w[2 * i], b = w[2 * i + 1];
                high[h][i] = a >> 16 | (b & 0xFFFF0000u);
                low[h][i] = (a & 0xFFFFu) | b << 16;
            }
        }
        float values[2][OPERAND];
        #pragma unroll
        for (int i = 0; i < OPERAND; ++i) {
            int j = min(row + skip + i, count - 1), position = selected ? selected[j] : j;
            const unsigned char* value = kv + size_t(position) * 512 + 256 + first + lane % 16;
            const float scale = scales[position * 4 + 2 + first / 128];
            values[0][i] = fp8_bits(value[0]) * scale;
            values[1][i] = fp8_bits(value[16]) * scale;
        }
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            #pragma unroll
            for (int i = 0; i < OPERAND / 2; ++i) right[d][i] = bf16_pair(values[d][2 * i], values[d][2 * i + 1]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                sum[h][d] = multiply_add(__builtin_bit_cast(BfOperand, high[h]), __builtin_bit_cast(BfOperand, right[d]), sum[h][d]);
                sum[h][d] = multiply_add(__builtin_bit_cast(BfOperand, low[h]), __builtin_bit_cast(BfOperand, right[d]), sum[h][d]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int head = h * 16 + result_row(upper, i);
            #pragma unroll
            for (int d = 0; d < 2; ++d) output[head * HEAD_DIM + first + d * 16 + lane % 16] = bf16(sum[h][d][i] / totals[head]);
        }
    }
}

// The attention of a whole call, with the arguments of sparse_attention_rows.
// `weights` holds ATTENTION_TOKENS * HEADS * TOPK values, `totals`
// ATTENTION_TOKENS * HEADS.
inline void attend(hipStream_t stream, int tokens, const float* query, const unsigned char* kv, const float* scales,
                   const int* selected, int count, float* weights, float* totals, float* output) {
    for (int first = 0; first < tokens; first += ATTENTION_TOKENS) {
        const int n = std::min(ATTENTION_TOKENS, tokens - first);
        const int rows = selected ? count : count + first, most = selected ? count : rows + n - 1;
        const float* q = query + size_t(first) * Q;
        const int* picks = selected ? selected + size_t(first) * TOPK : nullptr;
        attention_scores<<<dim3((most + 255) / 256, n), 256, 0, stream>>>(q, kv, scales, picks, rows, weights);
        attention_softmax<<<dim3(HEADS, n), 256, 0, stream>>>(weights, totals, selected != nullptr, rows);
        attention_values<<<n, 256, 0, stream>>>(reinterpret_cast<const uint32_t*>(weights), totals, kv, scales, picks, rows,
                                                output + size_t(first) * Q);
    }
}
}
