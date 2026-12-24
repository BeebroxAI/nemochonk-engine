#include "exl3.hpp"
#include "matrix.hip"
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>

namespace engine {
namespace {
constexpr std::array<int, 5> CHUNK_SIZES{8, 4, 3, 2, 1};
constexpr std::array<int, 5> MATRIX_SIZES{128, 64, 48, 32, 16};
constexpr float SCALE = 0.08838834764831845f;

__device__ float half(uint16_t value) { return __half2float(__builtin_bit_cast(__half, value)); }

// One weight pointer per projection, in the kernel arguments or in device memory.
struct Weights {
    std::array<const uint16_t*, MAX_BATCH> fixed;
    const uint16_t* const* table;
    __device__ const uint16_t* operator[](int i) const { return table ? table[i] : fixed.data()[i]; }
};

// Hadamard transform of the 128 values of a group, one per lane.
__device__ __forceinline__ void hadamard(float* values, int lane) {
    __syncthreads();
    for (int width = 1; width < 128; width <<= 1) {
        int pair = lane / (2 * width);
        int index = lane % (2 * width);
        float a = 0, b = 0;
        bool lower = index < width;
        int base = pair * 2 * width + index;
        if (lower) { a = values[base]; b = values[base + width]; }
        __syncthreads();
        if (lower) { values[base] = a + b; values[base + width] = a - b; }
        __syncthreads();
    }
}

// blockIdx.y is the product; `vectors` consecutive products share a projection.
// With `matrix`, the results are stored as halves, packed at the start of `rotated`.
__global__ void rotate(const void* x, bool bf16_input, const int* inputs, int wrap, Weights suhs, int vectors, float* rotated, int rows, bool matrix) {
    __shared__ float values[128];
    int product = blockIdx.y;
    const uint16_t* suh = suhs[product / vectors];
    int group = blockIdx.x;
    int lane = threadIdx.x;
    size_t from = size_t(inputs ? inputs[product] : product % wrap) * rows + group * 128 + lane;
    float value = bf16_input ? __uint_as_float(uint32_t(static_cast<const uint16_t*>(x)[from]) << 16) : static_cast<const float*>(x)[from];
    values[lane] = value * half(suh[group * 128 + lane]);
    hadamard(values, lane);
    size_t index = size_t(product) * rows + group * 128 + lane;
    if (matrix) reinterpret_cast<__half*>(rotated)[index] = __float2half(values[lane] * SCALE);
    else rotated[index] = values[lane] * SCALE;
}

using Half2 = _Float16 __attribute__((ext_vector_type(2)));

// Hash of a 16-bit trellis state; bits above the state are ignored.
// The hash is state * 0x83DCD12D. It is split into 24-bit multiplies, which are much
// faster than a 32-bit one; the empty asm stops the compiler from merging them again.
__device__ __forceinline__ uint32_t hashed(uint32_t state) {
    state &= 0xFFFF;
    uint32_t high = state * 0x83DCu;
    asm("" : "+v"(high));
    return state * 0xD12Du + (high << 16);
}
// Codebook value of a state. 0x6400 + byte sum encodes 1024 + sum as a half, so the
// fma is the only rounding.
__device__ __forceinline__ __half codebook(uint32_t state) {
    uint32_t encoded = __builtin_amdgcn_udot4(hashed(state), 0x01010101u, 0x6400u, false);
    __half h = __builtin_bit_cast(__half, uint16_t(encoded));
    return __hfma(h, __builtin_bit_cast(__half, uint16_t(0x1EEE)), __builtin_bit_cast(__half, uint16_t(0xC931)));
}
// The same for two states at once: faster, except in loops that also hold many products.
__device__ __forceinline__ Half2 codebook(uint32_t first, uint32_t second) {
    uint32_t encoded = __builtin_amdgcn_sad_hi_u8(hashed(second), 0, __builtin_amdgcn_sad_u8(hashed(first), 0, 0x64006400u));
    const Half2 scale = __builtin_bit_cast(Half2, 0x1EEE1EEEu), shift = __builtin_bit_cast(Half2, 0xC931C931u);
    return __builtin_elementwise_fma(__builtin_bit_cast(Half2, encoded), scale, shift);
}

constexpr int WAVE = 32, MAX_PARTS = 32, WAVE_SLOTS = 2048;

// Input tiles are split into parts so that narrow projections still fill the GPU.
// The split fixes the summation order, so it depends on the shape alone and every
// device returns the same bits.
int input_parts(int rows, int cols) {
    int parts = 1;
    while (parts < MAX_PARTS && cols / WAVE * parts * 2 <= WAVE_SLOTS && rows / 16 % (parts * 4) == 0) parts *= 2;
    return parts;
}

// Which products a chunk covers when there is no table.
struct Chunks { int per_view, vectors, offset; };

// K2 is twice the bits per weight. The 16 weights of a column in a tile lie in
// SPAN consecutive words (cyclic within the tile), shared with the column 8
// further on. A lane decodes column lane % 16; its window starts 32 bits before
// the column's first bit and reaches the end of its last weight, 14 * K2 bits on.
template<int K2>
struct Column {
    static constexpr int WORDS = 4 * K2, SPAN = (32 + 14 * K2 + 31) / 32;
    uint32_t window[SPAN];
    __device__ __forceinline__ Column(const uint32_t* tile, int lane) {
        int pair_bit = lane % 8 * 16 * K2;
        int first_word = pair_bit / 32, previous = (first_word + WORDS - 1) % WORDS;
        int left = pair_bit % 32 + lane / 8 % 2 * 2 * K2;
        uint32_t words[SPAN + 1];
        words[0] = tile[previous];
        #pragma unroll
        for (int i = 1; i < SPAN; ++i) words[i] = tile[first_word + i - 1];
        words[SPAN] = 0;
        #pragma unroll
        for (int i = 0; i < SPAN; ++i) window[i] = (words[i] << left) | ((words[i + 1] >> 1) >> (31 - left));
    }
    __device__ __forceinline__ uint32_t state(int row) const {
        int position = 8 * (row % 8 / 2) + 2 * (row / 8) + row % 2;
        int end = (position + 1) * K2 / 2, word = end / 32, shift = end % 32;
        return shift ? __builtin_amdgcn_alignbit(window[word], window[word + 1], 32 - shift) : window[word];
    }
    __device__ __forceinline__ __half weight(int row) const { return codebook(state(row)); }
    // The weights of rows 2 * pair and 2 * pair + 1.
    __device__ __forceinline__ Half2 weights(int pair) const { return codebook(state(2 * pair), state(2 * pair + 1)); }
};

// One group computes 32 output columns, one wave per input part and one lane per column.
// blockIdx.y is a chunk: VECTORS consecutive products of one projection, which
// share the decoded weights. Each product is summed in the same order as alone.
template<int K2, int VECTORS>
__global__ void tiled_dot(const float* __restrict__ rotated, Weights trellises, const int* firsts, Chunks chunks,
                          float* __restrict__ partial, int kt_count, int nt_count, int parts) {
    __shared__ float sums[VECTORS][WAVE * MAX_PARTS];
    int chunk = blockIdx.y;
    auto tiles = reinterpret_cast<const uint32_t*>(trellises[chunk / chunks.per_view]);
    int first = firsts ? firsts[chunk]
                       : chunk / chunks.per_view * chunks.vectors + chunks.offset + chunk % chunks.per_view * VECTORS;
    rotated += size_t(first) * kt_count * 16;
    partial += size_t(first) * nt_count * 16;
    constexpr int WORDS = Column<K2>::WORDS;
    int lane = threadIdx.x % WAVE, part = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
    int nt = blockIdx.x * 2 + lane / 16;
    int count = kt_count / parts, begin = part * count;
    float sum[2][VECTORS] = {};
    for (int kt = begin; kt < begin + count; kt += 2) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const Column<K2> column(tiles + size_t(kt + t) * nt_count * WORDS + nt * WORDS, lane);
            const float* input = rotated + (kt + t) * 16;
            const int stride = kt_count * 16;
            #pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                const Half2 weights = column.weights(pair);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int v = 0; v < VECTORS; ++v)
                        sum[t][v] = __builtin_fmaf(float(weights[i]), input[v * stride + 2 * pair + i], sum[t][v]);
                }
            }
        }
    }
    for (int v = 0; v < VECTORS; ++v) sums[v][threadIdx.x] = sum[0][v] + sum[1][v];
    __syncthreads();
    if (threadIdx.x < WAVE) {
        for (int v = 0; v < VECTORS; ++v) {
            float total = sums[v][lane];
            for (int i = 1; i < parts; ++i) total += sums[v][i * WAVE + lane];
            partial[size_t(v) * nt_count * 16 + blockIdx.x * WAVE + lane] = total;
        }
    }
}

// Rows are a multiple of 128, so 8 waves always split the 16-row tiles evenly.
constexpr int MATRIX_PARTS = 8;

// Like tiled_dot, for up to 16 * GROUPS products per chunk, with half inputs and
// matrix instructions that sum in float. PARTS waves split the input tiles.
template<int K2, int GROUPS>
__global__ void matrix_dot(const __half* __restrict__ rotated, Weights trellises, const int* firsts, const int* counts,
                           Chunks chunks, float* __restrict__ partial, int kt_count, int nt_count) {
    constexpr int WORDS = Column<K2>::WORDS, PARTS = MATRIX_PARTS;
    __shared__ float sums[PARTS][16][WAVE];
    int chunk = blockIdx.y;
    auto tiles = reinterpret_cast<const uint32_t*>(trellises[chunk / chunks.per_view]);
    int offset = chunks.offset + chunk % chunks.per_view * GROUPS * 16;
    int first = firsts ? firsts[chunk] : chunk / chunks.per_view * chunks.vectors + offset;
    int products = firsts ? counts[chunk] : min(chunks.vectors - offset, GROUPS * 16);
    rotated += size_t(first) * kt_count * 16;
    partial += size_t(first) * nt_count * 16 + blockIdx.x * WAVE;
    int lane = threadIdx.x % WAVE, part = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
    bool upper = lane >= 16;
    int nt = blockIdx.x * 2 + upper;
    // Rows without a product repeat the last one; their results are dropped.
    int inputs[GROUPS];
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) inputs[g] = min(g * 16 + lane % 16, products - 1) * kt_count * 16 + (upper ? 16 - OPERAND : 0);
    Float8 sum[2][GROUPS] = {};
    int count = kt_count / PARTS, begin = part * count;
    for (int kt = begin; kt < begin + count; ++kt) {
        const Column<K2> column(tiles + size_t(kt) * nt_count * WORDS + nt * WORDS, lane);
        uint32_t words[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            words[i] = GROUPS == 1 ? __builtin_bit_cast(uint32_t, column.weights(i))
                                   : __builtin_bit_cast(uint16_t, column.weight(2 * i)) | uint32_t(__builtin_bit_cast(uint16_t, column.weight(2 * i + 1))) << 16;
        // The lower lanes decoded tile 0 and the upper lanes tile 1.
        OperandWords weights[2];
        #pragma unroll
        for (int i = 0; i < OPERAND / 2; ++i) {
            uint32_t own_lower = words[i], own_upper = words[i + 8 - OPERAND / 2];
            uint32_t other = other_half(upper ? own_lower : own_upper);
            weights[0][i] = upper ? other : own_lower;
            weights[1][i] = upper ? own_upper : other;
        }
        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            Operand input = *reinterpret_cast<const Operand*>(rotated + inputs[g] + kt * 16);
            #pragma unroll
            for (int t = 0; t < 2; ++t) sum[t][g] = multiply_add(input, __builtin_bit_cast(Operand, weights[t]), sum[t][g]);
        }
    }
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) sums[part][i][lane] = sum[i / 8][g][i % 8];
        __syncthreads();
        for (int i = part; i < 16; i += PARTS) {
            float total = 0;
            #pragma unroll
            for (int p = 0; p < PARTS; ++p) total += sums[p][i][lane];
            int product = g * 16 + result_row(upper, i % 8);
            if (product < products) partial[size_t(product) * nt_count * 16 + i / 8 * 16 + lane % 16] = total;
        }
        __syncthreads();
    }
}

__device__ float bf16(float x) {
    return __uint_as_float(uint32_t(__bfloat16_as_ushort(__float2bfloat16(x))) << 16);
}
// The result of one lane from the 128 sums of its group. `sum` and `scale` belong to the lane.
__device__ __forceinline__ float finished(float* values, int lane, float sum, const uint16_t* scale, Exl3Output kind) {
    values[lane] = sum;
    hadamard(values, lane);
    float value = values[lane] * SCALE * half(*scale);
    if (kind != Exl3Output::Raw) value = bf16(value);
    if (kind == Exl3Output::Activated) {
        float clamped = fmaxf(bf16(16.0f * tanhf(value / 16.0f)), 0.0f);
        value = bf16(clamped * clamped);
    }
    return value;
}
__global__ void finish(const float* partial, Weights svhs, int vectors, void* output, bool bf16_output, const int* outputs, int cols,
                       Exl3Output kind) {
    __shared__ float values[128];
    const int product = blockIdx.y, column = blockIdx.x * 128 + threadIdx.x;
    const float value = finished(values, threadIdx.x, partial[size_t(product) * cols + column], svhs[product / vectors] + column, kind);
    size_t to = size_t(outputs ? outputs[product] : product) * cols + column;
    if (bf16_output) static_cast<uint16_t*>(output)[to] = __float_as_uint(value) >> 16;
    else static_cast<float*>(output)[to] = value;
}
// Projections of different widths; the sums and outputs of each hold one row per vector.
struct Fan {
    const uint16_t* svh[MAX_FAN];
    const float* partial[MAX_FAN];
    float* y[MAX_FAN];
    int cols[MAX_FAN];
};
// blockIdx.x counts the column groups of all projections in turn, blockIdx.y the vectors.
__global__ void finish_fan(Fan fan, Exl3Output kind) {
    __shared__ float values[128];
    int i = 0, group = blockIdx.x;
    while (group >= fan.cols[i] / 128) group -= fan.cols[i++] / 128;
    const int column = group * 128 + threadIdx.x;
    const size_t at = size_t(blockIdx.y) * fan.cols[i] + column;
    const float value = finished(values, threadIdx.x, fan.partial[i][at], fan.svh[i] + column, kind);
    fan.y[i][at] = value;
}
}
struct WorkspaceCache {
    std::unordered_map<const uint16_t*, Exl3Scratch> entries;
    ~WorkspaceCache() {
        for (auto& [_, workspace] : entries) {
            if (workspace.rotated) hipFree(workspace.rotated);
            if (workspace.partial) hipFree(workspace.partial);
        }
    }
};
thread_local WorkspaceCache workspace_cache;

namespace {
void check(const Exl3View& shape, int products, bool matrix, const Exl3Scratch& scratch) {
    // Only the drafter's experts have 1.5 and 2 bits, and they never run as matrices.
    const bool low = shape.k2 == 3 || shape.k2 == 4;
    if (shape.rows % 128 || shape.cols % 128 || (low ? matrix : shape.k2 != 6 && shape.k2 != 10 && shape.k2 != 12))
        throw std::runtime_error("unsupported EXL3 geometry");
    if (products < 1 || size_t(products) * shape.rows > size_t(scratch.rows) || size_t(products) * shape.cols > size_t(scratch.cols))
        throw std::runtime_error("EXL3 scratch too small");
}
void check_launch() {
    hipError_t launch = hipGetLastError();
    if (launch != hipSuccess)
        throw std::runtime_error(std::string("EXL3 launch: ") + hipGetErrorString(launch));
}
template<int VECTORS>
void launch_dot(const Exl3View& shape, int count, const Weights& trellis, const int* firsts, const Chunks& chunks,
                hipStream_t stream, const Exl3Scratch& scratch) {
    int parts = input_parts(shape.rows, shape.cols), kt = shape.rows / 16, nt = shape.cols / 16;
    dim3 groups(shape.cols / WAVE, count), threads(WAVE * parts);
    if (shape.k2 == 3) tiled_dot<3, VECTORS><<<groups, threads, 0, stream>>>(scratch.rotated, trellis, firsts, chunks, scratch.partial, kt, nt, parts);
    else if (shape.k2 == 4) tiled_dot<4, VECTORS><<<groups, threads, 0, stream>>>(scratch.rotated, trellis, firsts, chunks, scratch.partial, kt, nt, parts);
    else if (shape.k2 == 6) tiled_dot<6, VECTORS><<<groups, threads, 0, stream>>>(scratch.rotated, trellis, firsts, chunks, scratch.partial, kt, nt, parts);
    else if (shape.k2 == 10) tiled_dot<10, VECTORS><<<groups, threads, 0, stream>>>(scratch.rotated, trellis, firsts, chunks, scratch.partial, kt, nt, parts);
    else tiled_dot<12, VECTORS><<<groups, threads, 0, stream>>>(scratch.rotated, trellis, firsts, chunks, scratch.partial, kt, nt, parts);
}
// `size` is one of CHUNK_SIZES.
void launch_dot(int size, const Exl3View& shape, int count, const Weights& trellis, const int* firsts, const Chunks& chunks,
                hipStream_t stream, const Exl3Scratch& scratch) {
    if (size == 8) launch_dot<8>(shape, count, trellis, firsts, chunks, stream, scratch);
    else if (size == 4) launch_dot<4>(shape, count, trellis, firsts, chunks, stream, scratch);
    else if (size == 3) launch_dot<3>(shape, count, trellis, firsts, chunks, stream, scratch);
    else if (size == 2) launch_dot<2>(shape, count, trellis, firsts, chunks, stream, scratch);
    else launch_dot<1>(shape, count, trellis, firsts, chunks, stream, scratch);
}
template<int GROUPS>
void launch_matrix(const Exl3View& shape, int count, const Weights& trellis, const int* firsts, const int* counts, const Chunks& chunks,
                   hipStream_t stream, const Exl3Scratch& scratch) {
    int kt = shape.rows / 16, nt = shape.cols / 16;
    dim3 groups(shape.cols / WAVE, count), threads(WAVE * MATRIX_PARTS);
    auto rotated = reinterpret_cast<const __half*>(scratch.rotated);
    if (shape.k2 == 6) matrix_dot<6, GROUPS><<<groups, threads, 0, stream>>>(rotated, trellis, firsts, counts, chunks, scratch.partial, kt, nt);
    else if (shape.k2 == 10) matrix_dot<10, GROUPS><<<groups, threads, 0, stream>>>(rotated, trellis, firsts, counts, chunks, scratch.partial, kt, nt);
    else matrix_dot<12, GROUPS><<<groups, threads, 0, stream>>>(rotated, trellis, firsts, counts, chunks, scratch.partial, kt, nt);
}
// `size` is one of MATRIX_SIZES.
void launch_matrix(int size, const Exl3View& shape, int count, const Weights& trellis, const int* firsts, const int* counts,
                   const Chunks& chunks, hipStream_t stream, const Exl3Scratch& scratch) {
    if (size == 128) launch_matrix<8>(shape, count, trellis, firsts, counts, chunks, stream, scratch);
    else if (size == 64) launch_matrix<4>(shape, count, trellis, firsts, counts, chunks, stream, scratch);
    else if (size == 48) launch_matrix<3>(shape, count, trellis, firsts, counts, chunks, stream, scratch);
    else if (size == 32) launch_matrix<2>(shape, count, trellis, firsts, counts, chunks, stream, scratch);
    else launch_matrix<1>(shape, count, trellis, firsts, counts, chunks, stream, scratch);
}
// The products of `count` projections of one shape with `vectors` inputs each.
void launch_dots(const Exl3View& shape, int count, int vectors, const Weights& trellis, hipStream_t stream, const Exl3Scratch& scratch) {
    int offset = 0;
    for (int size : CHUNK_SIZES) {
        int chunks = (vectors - offset) / size;
        if (!chunks) continue;
        launch_dot(size, shape, count * chunks, trellis, nullptr, {chunks, vectors, offset}, stream, scratch);
        offset += chunks * size;
    }
}
// The MATRIX_SIZES entry that takes the next products of a run: the smallest that holds them all.
size_t matrix_size(int products) {
    size_t c = MATRIX_SIZES.size() - 1;
    while (c > 0 && MATRIX_SIZES[c] < products) --c;
    return c;
}
}

void exl3_matmul(const Exl3View* views, int count, int vectors, Exl3Input x, int wrap, Exl3Result y, hipStream_t stream,
                 const Exl3Scratch& scratch, Exl3Output kind) {
    if (count < 1 || count > MAX_BATCH) throw std::runtime_error("unsupported EXL3 batch size");
    const Exl3View& view = views[0];
    Weights trellis{}, suh{}, svh{};
    for (int i = 0; i < count; ++i) {
        if (views[i].rows != view.rows || views[i].cols != view.cols || views[i].k2 != view.k2)
            throw std::runtime_error("EXL3 batch mixes shapes");
        trellis.fixed[i] = views[i].trellis;
        suh.fixed[i] = views[i].suh;
        svh.fixed[i] = views[i].svh;
    }
    int products = count * vectors;
    const bool matrix = vectors >= MATRIX_VECTORS;
    check(view, products, matrix, scratch);
    rotate<<<dim3(view.rows / 128, products), 128, 0, stream>>>(x.data, x.bf16, nullptr, wrap, suh, vectors, scratch.rotated, view.rows, matrix);
    for (int offset = 0; matrix && offset < vectors;) {
        int size = MATRIX_SIZES[matrix_size(vectors - offset)], chunks = std::max((vectors - offset) / size, 1);
        launch_matrix(size, view, count * chunks, trellis, nullptr, nullptr, {chunks, vectors, offset}, stream, scratch);
        offset += chunks * size;
    }
    if (!matrix) launch_dots(view, count, vectors, trellis, stream, scratch);
    finish<<<dim3(view.cols / 128, products), 128, 0, stream>>>(scratch.partial, svh, vectors, y.data, y.bf16, nullptr, view.cols, kind);
    check_launch();
}

void exl3_fan_out(std::span<const Exl3Fan> fans, int vectors, const float* x, hipStream_t stream, const Exl3Scratch& scratch, Exl3Output kind) {
    const int count = fans.size(), rows = fans[0].view.rows;
    if (count > MAX_FAN || vectors >= MATRIX_VECTORS) throw std::runtime_error("unsupported EXL3 fan size");
    Weights suh{};
    Fan fan{};
    int cols = 0;
    for (int i = 0; i < count; ++i) {
        const Exl3View& view = fans[i].view;
        if (view.rows != rows) throw std::runtime_error("EXL3 fan mixes input sizes");
        check(view, count * vectors, false, scratch);
        suh.fixed[i] = view.suh;
        fan.svh[i] = view.svh;
        fan.partial[i] = scratch.partial + size_t(cols) * vectors;
        fan.y[i] = fans[i].y;
        fan.cols[i] = view.cols;
        cols += view.cols;
    }
    rotate<<<dim3(rows / 128, count * vectors), 128, 0, stream>>>(x, false, nullptr, vectors, suh, vectors, scratch.rotated, rows, false);
    for (int i = 0; i < count; ++i) {
        Exl3Scratch own = scratch;
        own.rotated += size_t(i) * vectors * rows;
        own.partial = const_cast<float*>(fan.partial[i]);
        launch_dots(fans[i].view, 1, vectors, Weights{{fans[i].view.trellis}, nullptr}, stream, own);
    }
    finish_fan<<<dim3(cols / 128, vectors), 128, 0, stream>>>(fan, kind);
    check_launch();
}

size_t exl3_table_bytes(int products) { return size_t(products) * (3 * sizeof(void*) + 2 * sizeof(int)); }

Exl3Table exl3_table(const Exl3View* const* views, int products, bool matrix, char* host, char* device) {
    size_t n = products;
    auto suh = reinterpret_cast<const uint16_t**>(host), svh = suh + n, trellis = svh + n;
    auto first = reinterpret_cast<int*>(trellis + n), counts = first + n;
    Exl3Table table{*views[0], products, matrix, {}, device};
    for (int i = 0; i < products; ++i) {
        if (views[i]->rows != table.shape.rows || views[i]->cols != table.shape.cols || views[i]->k2 != table.shape.k2)
            throw std::runtime_error("EXL3 batch mixes shapes");
        suh[i] = views[i]->suh;
        svh[i] = views[i]->svh;
    }
    int chunk = 0;
    for (size_t c = 0; c < CHUNK_SIZES.size(); ++c) {
        int size = CHUNK_SIZES[c];
        for (int begin = 0, end; begin < products; begin = end) {
            for (end = begin + 1; end < products && views[end]->trellis == views[begin]->trellis; ++end) {}
            // Larger sizes have already taken the front of the run.
            int run = end - begin, taken = 0;
            if (matrix) {
                size = MATRIX_SIZES[c];
                taken = run / MATRIX_SIZES[0] * MATRIX_SIZES[0];
                if (c == 0) taken = 0;
                else if (matrix_size(run - taken) != c) continue;
            } else {
                for (size_t larger = 0; larger < c; ++larger) taken += (run - taken) / CHUNK_SIZES[larger] * CHUNK_SIZES[larger];
            }
            const int smallest = !matrix ? size : c == 0 ? MATRIX_SIZES[1] + 1 : 1;
            for (; run - taken >= smallest; taken += size, ++chunk, ++table.chunks[c]) {
                trellis[chunk] = views[begin]->trellis;
                first[chunk] = begin + taken;
                counts[chunk] = std::min(run - taken, size);
            }
        }
    }
    return table;
}

void exl3_matmul(const Exl3Table& table, Exl3Input x, const int* inputs, Exl3Result y, const int* outputs, hipStream_t stream,
                 const Exl3Scratch& scratch, Exl3Output kind) {
    const Exl3View& shape = table.shape;
    size_t n = table.products;
    check(shape, table.products, table.matrix, scratch);
    auto suh = reinterpret_cast<const uint16_t* const*>(table.device), svh = suh + n, trellis = svh + n;
    auto first = reinterpret_cast<const int*>(trellis + n), counts = first + n;
    rotate<<<dim3(shape.rows / 128, table.products), 128, 0, stream>>>(x.data, x.bf16, inputs, table.products, Weights{{}, suh}, 1, scratch.rotated,
                                                                       shape.rows, table.matrix);
    int begin = 0;
    for (size_t c = 0; c < CHUNK_SIZES.size(); begin += table.chunks[c++]) {
        if (!table.chunks[c]) continue;
        const Weights weights{{}, trellis + begin};
        if (table.matrix) launch_matrix(MATRIX_SIZES[c], shape, table.chunks[c], weights, first + begin, counts + begin, {1, 1, 0}, stream, scratch);
        else launch_dot(CHUNK_SIZES[c], shape, table.chunks[c], weights, first + begin, {1, 1, 0}, stream, scratch);
    }
    finish<<<dim3(shape.cols / 128, table.products), 128, 0, stream>>>(scratch.partial, Weights{{}, svh}, 1, y.data, y.bf16, outputs, shape.cols, kind);
    check_launch();
}

void exl3_matvec(const Exl3View& view, const float* x, float* y, hipStream_t stream, const Exl3Scratch& scratch,
                 Exl3Output kind) {
    exl3_matmul(&view, 1, 1, x, 1, y, stream, scratch, kind);
}

void exl3_matvec(const Exl3View& view, const float* x, float* y, hipStream_t stream) {
    Exl3Scratch& workspace = workspace_cache.entries[view.trellis];
    if (workspace.rotated && (workspace.rows != view.rows || workspace.cols != view.cols)) {
        if (hipStreamSynchronize(stream) != hipSuccess) throw std::runtime_error("EXL3 workspace resize");
        hipFree(workspace.rotated);
        hipFree(workspace.partial);
        workspace = Exl3Scratch{};
    }
    if (!workspace.rotated) {
        if (hipMalloc(&workspace.rotated, view.rows * sizeof(float)) != hipSuccess)
            throw std::runtime_error("EXL3 rotate allocation");
        workspace.rows = view.rows;
        workspace.cols = view.cols;
    }
    if (!workspace.partial && hipMalloc(&workspace.partial, view.cols * sizeof(float)) != hipSuccess)
        throw std::runtime_error("EXL3 partial allocation");
    exl3_matvec(view, x, y, stream, workspace);
}
}
