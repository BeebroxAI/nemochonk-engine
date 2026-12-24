#pragma once
#include "exl3.hpp"
#include "model_kernels.hip"
#include "prefill_kernels.hip"
#include "router_fast.hip"

namespace model {
// The multi-token-prediction layer: one attention + MoE block with BF16 weights
// and EXL3 experts, which drafts the token after next. Row i takes the final
// hidden state of position i and token i + 1, and drafts token i + 2.
struct DraftExpert { engine::Exl3View w1, w2; };
struct Drafter {
    static constexpr int ROUTED = 10;
    // A row attends to the last TOPK positions only. The cache keeps more, so
    // that going back to an earlier position usually finds the rows before it.
    static constexpr int MAX_CACHED = 32768;
    // Weights
    const uint16_t *linear, *norm_e, *norm_h, *norm, *attention_norm, *wq, *wk, *wv, *wo;
    const uint16_t *ffn_norm, *gate, *down, *up, *expert_norm, *w1, *w2;
    const float* biases;  // -inf for experts that are not loaded
    const DraftExpert* experts;
    // One product per route and projection. choose_experts writes the weight
    // pointers of both tables, which lie one after the other in `tables`.
    char* tables;
    engine::Exl3Table w1_products, w2_products;
    const int* first_input;  // ROUTED zeros: every route reads the same latent
    // The rows of the last `cached` positions, in the target's FP8 cache format:
    // position p is in row p % cached.
    int cached;
    unsigned char* kv;
    float* kv_scales;
    // Scratch; the first group holds one entry per row of a call.
    float *input, *x, *normed, *keys_values;
    float *query, *attention, *update, *router_logits, *weights, *latent, *expert_hidden, *expert_outputs, *sum;
    float *shared_hidden, *shared;
    int *ids, *attended;
};

// The cache rows of the `count` positions from `first` on.
__global__ void cached_rows(int first, int count, int capacity, int* rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) rows[i] = (first + i) % capacity;
}
__device__ float relu2(float x) {
    float clamped = fmaxf(bf16(16.0f * tanhf(x / 16.0f)), 0.0f);
    return bf16(clamped * clamped);
}
// mtp_linear's input: the normed embedding of the row's token, then its normed
// hidden state. blockIdx.x is the row, blockIdx.y the half. The embeddings are
// in host memory, so each is read only once.
__global__ void draft_input(const uint16_t* embeddings, const float* hidden, const uint16_t* norm_e,
                            const uint16_t* norm_h, float* input) {
    __shared__ float scratch[32], values[H];
    const int row = blockIdx.x;
    const bool embed = blockIdx.y == 0;
    const uint16_t* w = embed ? norm_e : norm_h;
    embeddings += row * H;
    hidden += row * H;
    input += (row * 2 + blockIdx.y) * H;
    float sum = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float value = embed ? bf16_bits(embeddings[i]) : hidden[i];
        values[i] = value;
        sum += value * value;
    }
    reduce_sum(sum, scratch, threadIdx.x & 31, 32);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        input[i] = bf16(values[i] * rsqrtf(sum / H + EPS) * bf16_bits(w[i]));
}
// One wave per output; blockIdx.y is the row. `cols` is a multiple of 64.
__global__ void dense_bf16(const uint16_t* w, const float* x, float* y, int rows, int cols, bool activate) {
    auto words = reinterpret_cast<const uint32_t*>(w + size_t(blockIdx.x) * cols);
    x += blockIdx.y * cols;
    float sum = 0;
    for (int i = threadIdx.x; i < cols / 2; i += 32) {
        uint32_t pair = words[i];
        sum = fmaf(__uint_as_float(pair << 16), x[2 * i], sum);
        sum = fmaf(__uint_as_float(pair & 0xFFFF0000u), x[2 * i + 1], sum);
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_down(sum, offset);
    if (threadIdx.x == 0) y[blockIdx.y * rows + blockIdx.x] = activate ? relu2(bf16(sum)) : bf16(sum);
}
// Points the product tables at the routed experts; only the GPU knows the routes.
// Each table starts with the suh, svh and trellis pointers of all its products.
__global__ void choose_experts(const DraftExpert* experts, const int* ids, char* tables, size_t table_bytes) {
    const int route = threadIdx.x / 2, second = threadIdx.x % 2;
    if (route >= Drafter::ROUTED) return;
    const engine::Exl3View view = second ? experts[ids[route]].w2 : experts[ids[route]].w1;
    auto pointers = reinterpret_cast<const uint16_t**>(tables + second * table_bytes) + route;
    pointers[0] = view.suh;
    pointers[Drafter::ROUTED] = view.svh;
    pointers[2 * Drafter::ROUTED] = view.trellis;
}

inline void dense_rows(hipStream_t stream, int count, const uint16_t* w, const float* x, float* y, int rows, int cols) {
    if (count >= engine::MATRIX_VECTORS)
        dense_matrix<false><<<dim3((rows + 31) / 32, (count + 63) / 64), 256, 0, stream>>>(w, x, y, rows, cols, count);
    else
        dense_bf16<<<dim3(rows, count), 32, 0, stream>>>(w, x, y, rows, cols, false);
}
// Stores the keys and values of `count` rows from `first` on, which is all that
// later rows need from them. `embeddings` and `hidden` hold one entry per row.
inline void draft_rows(const Drafter& d, hipStream_t stream, const uint16_t* embeddings, const float* hidden,
                       int first, int count) {
    draft_input<<<dim3(count, 2), 256, 0, stream>>>(embeddings, hidden, d.norm_e, d.norm_h, d.input);
    dense_rows(stream, count, d.linear, d.input, d.x, H, 2 * H);
    rms_norm<<<count, 256, 0, stream>>>(d.x, d.attention_norm, d.normed, H);
    dense_rows(stream, count, d.wk, d.normed, d.keys_values, KV, H);
    dense_rows(stream, count, d.wv, d.normed, d.keys_values + count * KV, KV, H);
    cache_kv<<<dim3(count, 2), 256, 0, stream>>>(d.keys_values, count, d.kv, d.kv_scales, first, d.cached);
}
// Finishes the last row of the draft_rows call just made. Writes the hidden state
// that drafts its token, which is also the next row's input when drafting deeper.
// The row attends to at most the last TOPK positions. `scratch` holds ROUTED
// products of an expert and belongs to `stream`.
inline void draft_last(const Drafter& d, hipStream_t stream, const engine::Exl3Scratch& scratch, int first, int count, float* hidden) {
    const int row = first + count - 1, begin = row + 1 > TOPK ? row + 1 - TOPK : 0;
    float *x = d.x + (count - 1) * H, *normed = d.normed + (count - 1) * H;
    dense_bf16<<<Q, 32, 0, stream>>>(d.wq, normed, d.query, Q, H, false);
    cached_rows<<<TOPK / 256, 256, 0, stream>>>(begin, row + 1 - begin, d.cached, d.attended);
    sparse_attention_rows<<<32, 256, 0, stream>>>(d.query, d.kv, d.kv_scales, d.attended, row + 1 - begin, d.attention);
    dense_bf16<<<H, 32, 0, stream>>>(d.wo, d.attention, d.update, H, Q, false);
    add_bf16<<<H / 256, 256, 0, stream>>>(x, d.update, H);
    rms_norm<<<1, 256, 0, stream>>>(x, d.ffn_norm, normed, H);
    dense_bf16<<<512, 32, 0, stream>>>(d.gate, normed, d.router_logits, 512, H, false);
    route_top10_fast<<<1, 32, 0, stream>>>(d.router_logits, d.biases, d.ids, d.weights);
    dense_bf16<<<LATENT, 32, 0, stream>>>(d.down, normed, d.latent, LATENT, H, false);
    choose_experts<<<1, 32, 0, stream>>>(d.experts, d.ids, d.tables, engine::exl3_table_bytes(d.ROUTED));
    engine::exl3_matmul(d.w1_products, d.latent, d.first_input, d.expert_hidden, nullptr, stream, scratch, engine::Exl3Output::Activated);
    engine::exl3_matmul(d.w2_products, d.expert_hidden, nullptr, d.expert_outputs, nullptr, stream, scratch, engine::Exl3Output::Bf16);
    route_sum<<<LATENT / 256, 256, 0, stream>>>(d.expert_outputs, d.weights, d.sum, d.ROUTED, LATENT);
    rms_norm<<<1, 256, 0, stream>>>(d.sum, d.expert_norm, d.latent, LATENT);
    dense_bf16<<<H, 32, 0, stream>>>(d.up, d.latent, d.update, H, LATENT, false);
    dense_bf16<<<MOE_INTERMEDIATE, 32, 0, stream>>>(d.w1, normed, d.shared_hidden, MOE_INTERMEDIATE, H, true);
    dense_bf16<<<H, 32, 0, stream>>>(d.w2, d.shared_hidden, d.shared, H, MOE_INTERMEDIATE, false);
    add_bf16<<<H / 256, 256, 0, stream>>>(d.shared, d.update, H);
    add_bf16<<<H / 256, 256, 0, stream>>>(x, d.shared, H);
    rms_norm<<<1, 256, 0, stream>>>(x, d.norm, hidden, H);
}
}
