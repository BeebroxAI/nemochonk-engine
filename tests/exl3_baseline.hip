#include "exl3.hpp"
#include <hip/hip_fp16.h>
#include <stdexcept>
#include <unordered_map>

namespace engine_baseline {
using namespace engine;
namespace {
constexpr float SCALE = 0.08838834764831845f;

__device__ float half(uint16_t value) { return __half2float(__builtin_bit_cast(__half, value)); }

__global__ void rotate(const float* x, const uint16_t* suh, float* rotated, int rows) {
    __shared__ float values[128];
    int group = blockIdx.x;
    int lane = threadIdx.x;
    values[lane] = x[group * 128 + lane] * half(suh[group * 128 + lane]);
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
    if (group * 128 + lane < rows) rotated[group * 128 + lane] = values[lane] * SCALE;
}

__device__ uint32_t decode_state(const uint32_t* words, int k2, int p) {
    int lane = p / 8;
    (void)lane;
    int end = (k2 & 1) ? ((p + 1) * k2 - ((p + 1) & 1)) / 2 : (p + 1) * (k2 / 2);
    int start = (end - 16 + 128 * k2) % (128 * k2);
    int offset = start & 31;
    int hi_index = start >> 5;
    int lo_index = offset ? (hi_index + 1) % (4 * k2) : hi_index;
    uint32_t hi = words[hi_index], lo = words[lo_index];
    uint32_t combined = offset ? (hi << offset) | (lo >> (32 - offset)) : hi;
    return combined >> 16;
}

__device__ float decode_value(const uint32_t* words, int k2, int p) {
    uint32_t state = decode_state(words, k2, p);
    uint32_t hashed = state * 0x83DCD12Du;
    uint32_t sum = (hashed & 255) + ((hashed >> 8) & 255) + ((hashed >> 16) & 255) + ((hashed >> 24) & 255);
    __half h = __builtin_bit_cast(__half, uint16_t(0x6400 + sum));
    return __half2float(__hfma(h, __builtin_bit_cast(__half, uint16_t(0x1EEE)), __builtin_bit_cast(__half, uint16_t(0xC931))));
}

struct DecodeWindow { int hi, lo, offset; };

__device__ DecodeWindow decode_window(int k2, int p) {
    int end = (k2 & 1) ? ((p + 1) * k2 - ((p + 1) & 1)) / 2 : (p + 1) * (k2 / 2);
    int start = (end - 16 + 128 * k2) % (128 * k2);
    int offset = start & 31;
    int hi_index = start >> 5;
    int lo_index = offset ? (hi_index + 1) % (4 * k2) : hi_index;
    return {hi_index, lo_index, offset};
}

__device__ float decode_at(const uint32_t* words, DecodeWindow window) {
    uint32_t hi = words[window.hi], lo = words[window.lo];
    int offset = window.offset;
    uint32_t combined = offset ? (hi << offset) | (lo >> (32 - offset)) : hi;
    uint32_t state = combined >> 16;
    uint32_t hashed = state * 0x83DCD12Du;
    uint32_t sum = (hashed & 255) + ((hashed >> 8) & 255) + ((hashed >> 16) & 255) + ((hashed >> 24) & 255);
    __half h = __builtin_bit_cast(__half, uint16_t(0x6400 + sum));
    return __half2float(__hfma(h, __builtin_bit_cast(__half, uint16_t(0x1EEE)), __builtin_bit_cast(__half, uint16_t(0xC931))));
}

__global__ void tiled_dot(const float* rotated, const uint16_t* trellis, float* partial,
                          int rows, int cols, int k2) {
    int kt_count = rows / 16, nt_count = cols / 16;
    int nt = blockIdx.x;
    int p = threadIdx.x;
    int lane = p / 8, j = p % 8;
    int row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1);
    int col = lane / 4 + 8 * (j >> 2);
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(trellis);
    DecodeWindow window = decode_window(k2, p);
    // A warp owns columns warp and warp+8. The 16 lanes sharing a column differ
    // in lane%4 (warp positions bits 3,4) and j&3 (bits 0,1), so reduce with XOR
    // shuffles over masks 1,2,8,16. Accumulate each lane's products over K in a
    // register, then reduce once at the end (no shared memory, no barriers).
    // Block K in pairs with two independent accumulators so the two decode/multiply
    // chains can overlap instead of serializing on one accumulator.
    float value0 = 0, value1 = 0;
    size_t tile_stride = size_t(nt_count) * (4 * k2);
    int kt = 0;
    for (; kt + 1 < kt_count; kt += 2) {
        const uint32_t* tile0 = tiles + size_t(kt) * tile_stride + size_t(nt) * (4 * k2);
        const uint32_t* tile1 = tile0 + tile_stride;
        value0 += decode_at(tile0, window) * rotated[kt * 16 + row];
        value1 += decode_at(tile1, window) * rotated[kt * 16 + 16 + row];
    }
    float value = value0 + value1;
    if (kt < kt_count) {
        const uint32_t* tile = tiles + size_t(kt) * tile_stride + size_t(nt) * (4 * k2);
        value += decode_at(tile, window) * rotated[kt * 16 + row];
    }
    uint64_t mask = warpSize == 64 ? ~0ull : 0xffffffffull;
    value += __shfl_xor_sync(mask, value, 1);
    value += __shfl_xor_sync(mask, value, 2);
    value += __shfl_xor_sync(mask, value, 8);
    value += __shfl_xor_sync(mask, value, 16);
    if (lane % 4 == 0 && (j & 3) == 0) partial[nt * 16 + col] = value;
}

__global__ void finish(const float* partial, const uint16_t* svh, float* output, int cols) {
    __shared__ float values[128];
    int group = blockIdx.x;
    int lane = threadIdx.x;
    values[lane] = partial[group * 128 + lane];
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
    if (group * 128 + lane < cols) output[group * 128 + lane] = values[lane] * SCALE * half(svh[group * 128 + lane]);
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

void exl3_matvec(const Exl3View& view, const float* x, float* y, hipStream_t stream, const Exl3Scratch& scratch) {
    if (view.rows % 128 || view.cols % 128 || view.k2 < 1 || view.k2 > 16)
        throw std::runtime_error("unsupported EXL3 geometry");
    if (view.rows > scratch.rows || view.cols > scratch.cols)
        throw std::runtime_error("EXL3 scratch too small");
    rotate<<<view.rows / 128, 128, 0, stream>>>(x, view.suh, scratch.rotated, view.rows);
    tiled_dot<<<view.cols / 16, 256, 0, stream>>>(scratch.rotated, view.trellis, scratch.partial, view.rows, view.cols, view.k2);
    finish<<<view.cols / 128, 128, 0, stream>>>(scratch.partial, view.svh, y, view.cols);
    hipError_t launch = hipGetLastError();
    if (launch != hipSuccess)
        throw std::runtime_error(std::string("EXL3 launch: ") + hipGetErrorString(launch));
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
    engine_baseline::exl3_matvec(view, x, y, stream, workspace);
}
}
