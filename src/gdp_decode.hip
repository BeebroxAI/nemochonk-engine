#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdint>
#include <utility>

namespace gdp {
constexpr int HEADS = 40, HOUSE = 3, KD = 128, VD = 64;
constexpr int Q = HEADS * KD, K = HEADS * HOUSE * KD, V = HEADS * HOUSE * VD;
constexpr int MAX_TOKENS = 1024;  // 8 floats per token of shared memory.
__device__ float bf16_bits(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ float bf16(float x) { return bf16_bits(__bfloat16_as_ushort(__float2bfloat16(x))); }

__global__ void conv(float* q, float* k, float* v, const uint16_t* qw, const uint16_t* kw,
                     const uint16_t* vw, float* qs, float* ks, float* vs, int tokens, ptrdiff_t checkpoint) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= Q + K + V) return;
    float* input;
    const uint16_t* weight;
    float* state;
    int index, stride;
    if (channel < Q) {
        input = q; weight = qw; state = qs; index = channel; stride = Q;
    } else if (channel < Q + K) {
        input = k; weight = kw; state = ks; index = channel - Q; stride = K;
    } else {
        input = v; weight = vw; state = vs; index = channel - Q - K; stride = V;
    }
    float* history = state + index * 4;
    float values[4] = {history[0], history[1], history[2], history[3]};
    for (int token = 0; token < tokens; ++token) {
        if (checkpoint && token == tokens - 1)
            for (int i = 0; i < 4; ++i) history[checkpoint + i] = values[i];
        float& x = input[token * stride + index];
        values[0] = values[1]; values[1] = values[2]; values[2] = values[3]; values[3] = x;
        float sum = 0;
        for (int i = 0; i < 4; ++i) sum += bf16_bits(weight[index * 4 + i]) * values[i];
        values[3] = bf16(values[3]);  // Only later tokens see the rounded value.
        x = bf16(sum / (1.0f + expf(-sum)));
    }
    for (int i = 0; i < 4; ++i) history[i] = values[i];
}

__device__ __forceinline__ float square_sum(const float* x) {
    float sum = 0;
#pragma unroll
    for (int d = 0; d < KD; ++d) sum += x[d] * x[d];
    return sum;
}

__device__ __forceinline__ void copy_row(float* to, const float* from) {
#pragma unroll
    for (int d = 0; d < KD; ++d) to[d] = from[d];
}

// A head has only two waves, so nothing hides the latency of dependent instructions or of loads.
// The steps of one element are therefore spread over several iterations, with steps of other
// elements in between, and vectors are loaded one block ahead. Passing every result through an
// empty assembly statement keeps the compiler from undoing this order.
__device__ __forceinline__ float ordered(float x) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(x));
#endif
    return x;
}
constexpr int BLOCK = 16;
typedef float Block __attribute__((ext_vector_type(16)));

// The current and the next block of a vector that all threads of the group share.
struct Vector {
    const float* data;
    Block now, ahead;

    __device__ __forceinline__ Block load(int block) const {
        const float* from = data + block * BLOCK;
#ifdef __HIP_DEVICE_COMPILE__
        // Hides that a key is loaded twice; keeping it would spill scalar registers.
        asm volatile("" : "+s"(from));
#endif
        return *(const __attribute__((address_space(4))) Block*)from;
    }
    __device__ __forceinline__ explicit Vector(const float* x) : data(x) { ahead = load(0); }
    // Must be called with D = 0, 1, 2, ...
    template <int D> __device__ __forceinline__ float at() {
        if constexpr (D % BLOCK == 0) {
            now = ahead;
            if constexpr (D + BLOCK < KD) ahead = load(D / BLOCK + 1);
        }
        return now[D % BLOCK];
    }
};
constexpr bool element(int d) { return d >= 0 && d < KD; }

// Loop pragmas give up on bodies of this size, so the loops are expanded as templates.
template <int I>
__device__ __forceinline__ void decay_step(float (&row)[KD], float (&product)[KD], float& sum, float factor,
                                           Vector& next, float next_inverse) {
    if constexpr (element(I - 6)) sum = ordered(sum + product[I - 6]);
    if constexpr (element(I - 4)) product[I - 4] = ordered(product[I - 4] * next_inverse);
    if constexpr (element(I - 2)) product[I - 2] = ordered(row[I - 2] * next.at<I - 2>());
    if constexpr (element(I)) row[I] = ordered(row[I] * factor);
}

// Scales the state row and returns its dot product with `next`.
template <int... I>
__device__ __forceinline__ float decay_dot(std::integer_sequence<int, I...>, float (&row)[KD], float factor,
                                           Vector next, float next_inverse) {
    float sum = 0, product[KD];
    (decay_step<I>(row, product, sum, factor, next, next_inverse), ...);
    return sum;
}

template <int I>
__device__ __forceinline__ void update_step(float (&row)[KD], float (&change)[KD], float (&product)[KD], float& sum,
                                            float scale, Vector& key, float inverse, Vector& next, float next_inverse) {
    if constexpr (element(I - 5)) sum = ordered(sum + product[I - 5]);
    if constexpr (element(I - 4)) product[I - 4] = ordered(product[I - 4] * next_inverse);
    if constexpr (element(I - 3)) product[I - 3] = ordered(row[I - 3] * next.at<I - 3>());
    if constexpr (element(I - 2)) row[I - 2] = ordered(row[I - 2] + change[I - 2]);
    if constexpr (element(I - 1)) change[I - 1] = ordered(change[I - 1] * inverse);
    if constexpr (element(I)) change[I] = ordered(scale * key.at<I>());
}

// Applies one update to the state row and returns the dot product of the new row with `next`.
template <int... I>
__device__ __forceinline__ float update_dot(std::integer_sequence<int, I...>, float (&row)[KD], float scale,
                                            Vector key, float inverse, Vector next, float next_inverse) {
    float sum = 0, change[KD], product[KD];
    (update_step<I>(row, change, product, sum, scale, key, inverse, next, next_inverse), ...);
    return sum;
}

// Brings a token's keys and query into the scalar cache. Reading past the end of a buffer would
// fault here like a load does.
__device__ __forceinline__ void prefetch(const float* keys, const float* query) {
#ifdef __gfx1201__
    constexpr int CHUNK = 128 / sizeof(float);  // The instruction takes the number of chunks - 1.
    __builtin_amdgcn_s_prefetch_data(keys, HOUSE * KD / CHUNK - 1);
    __builtin_amdgcn_s_prefetch_data(query, KD / CHUNK - 1);
#endif
}

// One thread per state row. The row stays in registers for the whole call; the order of the
// additions is part of the result. The attributes allow the 246 registers this takes; with the
// default of 192 the loop spills to memory.
__global__ __attribute__((amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(1, 6)))
void recurrent(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
               const float* __restrict__ decay, const float* __restrict__ beta,
               const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
               float* __restrict__ states, float* __restrict__ output, int tokens, ptrdiff_t checkpoint) {
    int head = blockIdx.x;
    int row = threadIdx.x;
    // Everything the loop needs once per token, except the values: a load from global memory
    // inside the loop would stall it.
    __shared__ float q_inverse[MAX_TOKENS], k_inverse[MAX_TOKENS][HOUSE], strength[MAX_TOKENS][HOUSE], decay_factor[MAX_TOKENS];
    for (int t = row; t < tokens; t += VD) {
        // KD^-0.5; sets how strongly gated_norm's eps acts.
        q_inverse[t] = rsqrtf(square_sum(q + t * Q + head * KD) + 1e-6f) * 0.08838834764831845f;
        for (int update = 0; update < HOUSE; ++update) {
            k_inverse[t][update] = rsqrtf(square_sum(k + t * K + (head * HOUSE + update) * KD) + 1e-6f);
            strength[t][update] = 1.0f / (1.0f + expf(-beta[(t * HEADS + head) * HOUSE + update]));
        }
        float x = decay[t * HEADS + head] + bf16_bits(dt_bias[head]);
        float softplus = x <= 20.0f ? log1pf(expf(x)) : x;
        decay_factor[t] = expf(fmaxf(-expf(bf16_bits(a_log[head])) * softplus, -20.0f));
    }
    __syncthreads();
    float* stored = states + (head * VD + row) * KD;
    float state[KD];
    copy_row(state, stored);
    const float* values = v + head * HOUSE * VD + row;
    float value[HOUSE], value_ahead[HOUSE];
#pragma unroll
    for (int update = 0; update < HOUSE; ++update) value_ahead[update] = values[update * VD];
    for (int token = 0; token < tokens; ++token) {
        if (checkpoint && token == tokens - 1) copy_row(stored + checkpoint, state);
        const float* keys = k + token * K + head * HOUSE * KD;
        const float* query = q + token * Q + head * KD;
        const int ahead = min(token + 1, tokens - 1);
        prefetch(k + ahead * K + head * HOUSE * KD, q + ahead * Q + head * KD);
#pragma unroll
        for (int update = 0; update < HOUSE; ++update) {
            value[update] = value_ahead[update];
            value_ahead[update] = values[ahead * V + update * VD];
        }
        float dot = decay_dot(std::make_integer_sequence<int, KD + 6>{}, state, decay_factor[token], Vector(keys), k_inverse[token][0]);
#pragma unroll
        for (int update = 0; update < HOUSE; ++update) {
            const float error = value[update] - dot;
            const bool last = update == HOUSE - 1;
            dot = update_dot(std::make_integer_sequence<int, KD + 5>{}, state, strength[token][update] * error, Vector(keys + update * KD), k_inverse[token][update],
                             Vector(last ? query : keys + (update + 1) * KD),
                             last ? q_inverse[token] : k_inverse[token][update + 1]);
        }
        output[(token * HEADS + head) * VD + row] = dot;
    }
    copy_row(stored, state);
}

// Prompts: PART tokens at once instead of one after the other. All keys and queries of a part
// are known, so what its tokens do to each other can be worked out without the state. That
// leaves every error and output as `constant - vector * state`, and one update of the state
// with all errors. Same formula as `recurrent`, other rounding. The idea of splitting the work
// this way is from Project Maya's Mistral 5 Nano engine; the code is not.
constexpr int PART = 16, KEYS = PART * HOUSE, ROWS = KEYS + PART;  // A part's rows: its keys, then its queries.
constexpr int ROUND = 8;     // Parts per pair of launches; their vectors fit into the `gated` buffer.
constexpr int SCALES = 64;   // Per part and head: what the errors and the old state are multiplied with.
constexpr int WAVE = 32;
static_assert(ROUND * (PART * K + HEADS * SCALES) <= MAX_TOKENS * HEADS * VD);
constexpr int token_of(int row) { return row < KEYS ? row / HOUSE : row - KEYS; }

// The number of the thread's wave, in a form that lets the compiler use scalar loads.
__device__ __forceinline__ int wave_index() { return __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE); }
__device__ __forceinline__ Block load_block(const float* from) {
    return *(const __attribute__((address_space(4))) Block*)from;
}
// Like `prefetch`, for `floats` values.
__device__ __forceinline__ void prefetch_values(const float* from, int floats) {
#ifdef __gfx1201__
    __builtin_amdgcn_s_prefetch_data(from, floats * sizeof(float) / 128 - 1);
#endif
}

// Subtracts row I from the rows that depend on it. The factors are loaded only here: the empty
// assembly statement keeps the compiler from loading all rows first, which spills to memory.
template <int I, int... J>
__device__ __forceinline__ void eliminate(std::integer_sequence<int, J...>, float (&x)[ROWS], const float (&link)[KEYS][ROWS]) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" ::: "memory");
#endif
    const float from = x[I];
    ([&] {
        if constexpr (J < KEYS ? J > I : token_of(J) >= token_of(I)) x[J] = ordered(fmaf(-link[I][J], from, x[J]));
    }(), ...);
}
template <int... I>
__device__ __forceinline__ void eliminate_all(std::integer_sequence<int, I...>, float (&x)[ROWS], const float (&link)[KEYS][ROWS]) {
    (eliminate<I>(std::make_integer_sequence<int, ROWS>{}, x, link), ...);
}

// Works out one part of one head. Replaces its values and queries, leaves the constants of the
// queries in `output` and the vectors of the keys in `vectors`.
__global__ __attribute__((amdgpu_flat_work_group_size(192, 192)))
void link_part(float* __restrict__ q, const float* __restrict__ k, float* __restrict__ v,
               const float* __restrict__ decay, const float* __restrict__ beta,
               const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
               float* __restrict__ vectors, float* __restrict__ scales, float* __restrict__ output) {
    const int head = blockIdx.x, part = blockIdx.y, thread = threadIdx.x;
    q += part * PART * Q + head * KD;
    k += part * PART * K + head * HOUSE * KD;
    v += part * PART * V + head * HOUSE * VD;
    decay += part * PART * HEADS + head;
    beta += (part * PART * HEADS + head) * HOUSE;
    vectors += part * PART * K + head * HOUSE * KD;
    scales += (part * HEADS + head) * SCALES;
    output += (part * PART * HEADS + head) * VD;
    auto key = [&](int row) { return k + row / HOUSE * K + row % HOUSE * KD; };
    // Two halves of the products between rows; the first becomes the link matrix.
    __shared__ __attribute__((aligned(16))) float dots[2][KEYS][ROWS];
    __shared__ float squares[2][ROWS];
    __shared__ float factor[PART], after[PART + 1][PART], strength[KEYS], inverse[ROWS];
    constexpr int HALF = KD / 2;
    const int wave = wave_index();
    if (wave < 4) {
        const int row = wave / 2 * WAVE + thread % WAVE, half = wave % 2;
        const float* from = (row < KEYS ? key(row) : q + (row - KEYS) * Q) + half * HALF;
        float mine[HALF], square = 0;
#pragma unroll
        for (int d = 0; d < HALF; ++d) mine[d] = from[d];
#pragma unroll
        for (int d = 0; d < HALF; ++d) square = fmaf(mine[d], mine[d], square);
        squares[half][row] = square;
        const int rows = wave < 2 ? WAVE : KEYS;
        for (int i = 0; i < rows; i += 4) {
#pragma unroll
            for (int n = 4; n < 8; ++n) prefetch_values(key(min(i + n, KEYS - 1)) + half * HALF, HALF);
            float sum[4] = {};
#pragma unroll
            for (int d = 0; d < HALF; d += BLOCK) {
                Block other[4];
#pragma unroll
                for (int n = 0; n < 4; ++n) other[n] = load_block(key(i + n) + half * HALF + d);
#pragma unroll
                for (int e = 0; e < BLOCK; ++e)
#pragma unroll
                    for (int n = 0; n < 4; ++n) sum[n] = fmaf(mine[d + e], other[n][e], sum[n]);
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) dots[half][i + n][row] = sum[n];
        }
    }
    if (thread < PART) {
        const float x = decay[thread * HEADS] + bf16_bits(dt_bias[head]);
        const float softplus = x <= 20.0f ? log1pf(expf(x)) : x;
        factor[thread] = expf(fmaxf(-expf(bf16_bits(a_log[head])) * softplus, -20.0f));
    }
    if (thread < KEYS) strength[thread] = 1.0f / (1.0f + expf(-beta[thread / HOUSE * HEADS * HOUSE + thread % HOUSE]));
    __syncthreads();
    if (thread < ROWS) inverse[thread] = rsqrtf(squares[0][thread] + squares[1][thread] + 1e-6f) * (thread < KEYS ? 1.0f : 0.08838834764831845f);
    // after[s][t]: decay of tokens s to t together; 1 for s > t.
    if (thread <= PART) {
        float product = 1;
        for (int t = 0; t < PART; ++t) after[thread][t] = t < thread ? 1.0f : product *= factor[t];
    }
    __syncthreads();
    for (int n = thread; n < KEYS * ROWS; n += blockDim.x) {
        const int i = n / ROWS, j = n % ROWS;
        const float dot = dots[0][i][j] + dots[1][i][j];
        dots[0][i][j] = (j < KEYS ? dot : -dot) * inverse[i] * inverse[j] * strength[i] * after[token_of(i) + 1][token_of(j)];
    }
    // One thread per column of the keys and queries, then one per state row.
    const int column = thread < KD ? thread : thread - KD;
    float x[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int t = token_of(j);
        if (thread < KD) x[j] = (j < KEYS ? key(j)[column] : -q[t * Q + column]) * inverse[j] * after[0][t];
        else x[j] = j < KEYS ? v[t * V + j % HOUSE * VD + column] : 0.0f;
    }
    __syncthreads();
    eliminate_all(std::make_integer_sequence<int, KEYS>{}, x, dots[0]);
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
        const int t = token_of(j);
        if (thread < KD) (j < KEYS ? vectors + t * K + j % HOUSE * KD : q + t * Q)[column] = x[j];
        else (j < KEYS ? v + t * V + j % HOUSE * VD : output + t * HEADS * VD)[column] = x[j];
    }
    if (thread < KEYS) scales[thread] = strength[thread] * inverse[thread] * after[token_of(thread) + 1][PART - 1];
    if (thread == KEYS) scales[KEYS] = after[0][PART - 1];
}

// Takes 32 state rows of a head through `parts` parts. Each wave holds a quarter of their columns.
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
void advance(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
             const float* __restrict__ vectors, const float* __restrict__ scales,
             float* __restrict__ states, float* __restrict__ output, int parts) {
    constexpr int WAVES = 4, WIDTH = KD / WAVES, SHARE = ROWS / WAVES;
    const int head = blockIdx.x / 2, lane = threadIdx.x % WAVE, row = blockIdx.x % 2 * WAVE + lane;
    const int wave = wave_index();
    __shared__ float partial[WAVES][ROWS][WAVE], errors[KEYS][WAVE];
    float* stored = states + (head * VD + row) * KD + wave * WIDTH;
    float state[WIDTH];
#pragma unroll
    for (int d = 0; d < WIDTH; ++d) state[d] = stored[d];
    for (int part = 0; part < parts; ++part) {
        const int token = part * PART;
        const float* keys = k + token * K + head * HOUSE * KD + wave * WIDTH;
        const float* key_vectors = vectors + token * K + head * HOUSE * KD + wave * WIDTH;
        const float* queries = q + token * Q + head * KD + wave * WIDTH;
        const float* scale = scales + (part * HEADS + head) * SCALES;
        auto key_at = [&](int j) { return keys + j / HOUSE * K + j % HOUSE * KD; };
        auto vector_at = [&](int j) { return j < KEYS ? key_vectors + j / HOUSE * K + j % HOUSE * KD : queries + (j - KEYS) * Q; };
        float constant[SHARE];
#pragma unroll
        for (int n = 0; n < SHARE; ++n) {
            const int j = wave * SHARE + n;
            constant[n] = wave < 3 ? v[(token + j / HOUSE) * V + (head * HOUSE + j % HOUSE) * VD + row]
                                   : output[((token + n) * HEADS + head) * VD + row];
        }
        for (int j = 0; j < ROWS; j += 4) {
#pragma unroll
            for (int n = 4; n < 8; ++n) prefetch_values(j + n < ROWS ? vector_at(j + n) : key_at(j + n - ROWS), WIDTH);
            float sum[4] = {};
#pragma unroll
            for (int d = 0; d < WIDTH; d += BLOCK) {
                Block other[4];
#pragma unroll
                for (int n = 0; n < 4; ++n)
                    other[n] = load_block(vector_at(j + n) + d);
#pragma unroll
                for (int e = 0; e < BLOCK; ++e)
#pragma unroll
                    for (int n = 0; n < 4; ++n) sum[n] = fmaf(state[d + e], other[n][e], sum[n]);
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) partial[wave][j + n][lane] = sum[n];
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < SHARE; ++n) {
            const int j = wave * SHARE + n;
            const float result = constant[n] - ((partial[0][j][lane] + partial[1][j][lane]) + (partial[2][j][lane] + partial[3][j][lane]));
            if (wave < 3) errors[j][lane] = result * scale[j];
            else output[((token + n) * HEADS + head) * VD + row] = result;
        }
        __syncthreads();
        const float kept = scale[KEYS];
#pragma unroll
        for (int d = 0; d < WIDTH; ++d) state[d] *= kept;
        for (int j = 0; j < KEYS; j += 4) {
#pragma unroll
            for (int n = 4; n < 8; ++n) prefetch_values(key_at(min(j + n, KEYS - 1)), WIDTH);
            float error[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) error[n] = errors[j + n][lane];
#pragma unroll
            for (int d = 0; d < WIDTH; d += BLOCK) {
                Block other[4];
#pragma unroll
                for (int n = 0; n < 4; ++n) other[n] = load_block(key_at(j + n) + d);
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int e = 0; e < BLOCK; ++e) state[d + e] = fmaf(error[n], other[n][e], state[d + e]);
            }
        }
    }
#pragma unroll
    for (int d = 0; d < WIDTH; ++d) stored[d] = state[d];
}

__global__ void gated_norm(const float* input, const float* gate, const uint16_t* weight, float* output) {
    int head = blockIdx.x;
    int row = threadIdx.x;
    int index = head * VD + row;
    int token = blockIdx.y * HEADS * VD;
    input += token;
    gate += token;
    output += token;
    float g = gate[index];
    __shared__ float gated[VD], inverse;
    // The checkpoint normalizes the gated value: rms_norm(x * silu(gate)).
    gated[row] = input[index] * (g / (1.0f + expf(-g)));
    __syncthreads();
    if (row == 0) {
        float sum = 0;
        for (int i = 0; i < VD; ++i) sum += gated[i] * gated[i];
        inverse = rsqrtf(sum / VD + 1e-5f);
    }
    __syncthreads();
    output[index] = bf16(gated[row] * inverse * bf16_bits(weight[index]));
}
}

// Runs 1 to 1024 consecutive tokens. `gated` must have room for 1024 tokens, whatever `tokens` is.
// Calls of 64 tokens or more go through the parts, which are slower for short calls and round differently.
// Unless `checkpoint` is 0, the state before the last token is kept that many floats from the state.
extern "C" void nemochonk_gdp_tokens(hipStream_t stream, int tokens, float* q, float* k, float* v,
    const float* decay, const float* beta, const float* gate, const uint16_t* qw, const uint16_t* kw,
    const uint16_t* vw, const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* onorm,
    float* qs, float* ks, float* vs, float* state, float* output, float* gated, ptrdiff_t checkpoint) {
    int channels = gdp::Q + gdp::K + gdp::V;
    gdp::conv<<<(channels + 255) / 256, 256, 0, stream>>>(q, k, v, qw, kw, vw, qs, ks, vs, tokens, checkpoint);
    // Whole parts first; the rest includes the last token if the state before it is to be kept.
    const int parts = tokens < 64 ? 0 : (checkpoint ? tokens - 1 : tokens) / gdp::PART;
    float* scales = gated + gdp::ROUND * gdp::PART * gdp::K;
    auto from = [](auto* rows, int token, int width) { return rows + size_t(token) * width; };
    for (int part = 0; part < parts; part += gdp::ROUND) {
        const int count = std::min(gdp::ROUND, parts - part), t = part * gdp::PART;
        float *round_q = from(q, t, gdp::Q), *round_k = from(k, t, gdp::K), *round_v = from(v, t, gdp::V);
        float* round_output = from(output, t, gdp::HEADS * gdp::VD);
        gdp::link_part<<<dim3(gdp::HEADS, count), 192, 0, stream>>>(round_q, round_k, round_v, from(decay, t, gdp::HEADS),
            from(beta, t, gdp::HEADS * gdp::HOUSE), a_log, dt_bias, gated, scales, round_output);
        gdp::advance<<<gdp::HEADS * 2, 128, 0, stream>>>(round_q, round_k, round_v, gated, scales, state, round_output, count);
    }
    if (const int t = parts * gdp::PART; t < tokens)
        gdp::recurrent<<<gdp::HEADS, gdp::VD, 0, stream>>>(from(q, t, gdp::Q), from(k, t, gdp::K), from(v, t, gdp::V),
            from(decay, t, gdp::HEADS), from(beta, t, gdp::HEADS * gdp::HOUSE), a_log, dt_bias, state,
            from(output, t, gdp::HEADS * gdp::VD), tokens - t, checkpoint);
    gdp::gated_norm<<<dim3(gdp::HEADS, tokens), gdp::VD, 0, stream>>>(output, gate, onorm, gated);
}
// For the full_model.prefill-*.hip copies.
extern "C" void nemochonk_gdp_decode(hipStream_t stream, float* q, float* k, float* v,
    const float* decay, const float* beta, const float* gate, const uint16_t* qw, const uint16_t* kw,
    const uint16_t* vw, const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* onorm,
    float* qs, float* ks, float* vs, float* state, float* output, float* gated) {
    nemochonk_gdp_tokens(stream, 1, q, k, v, decay, beta, gate, qw, kw, vw, a_log, dt_bias, onorm,
                         qs, ks, vs, state, output, gated, 0);
}
