#pragma once

namespace model {
// One wave of 32 threads per token; each thread holds 16 keys in registers.
// Of equal keys, the one with the lower index wins.
__global__ void route_top10_fast(const float* logits, const float* bias, int* ids, float* weights) {
    constexpr int KEYS = 512 / 32;
    __shared__ float scores[512];
    const int lane = threadIdx.x;
    logits += blockIdx.x * 512;  // One group per token.
    ids += blockIdx.x * 10;
    weights += blockIdx.x * 10;
    float keys[KEYS];
    #pragma unroll
    for (int j = 0; j < KEYS; ++j) {
        const float logit = logits[j * 32 + lane];
        scores[j * 32 + lane] = 1.0f / (1.0f + expf(-logit));
        keys[j] = logit + bias[j * 32 + lane];
    }
    unsigned used = 0;  // One bit per key of this thread.
    int picks[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        int best = -1;
        float best_key = -INFINITY;
        #pragma unroll
        for (int j = 0; j < KEYS; ++j) {
            const bool better = !(used >> j & 1) && (best < 0 || keys[j] > best_key);
            best = better ? j * 32 + lane : best;
            best_key = better ? keys[j] : best_key;
        }
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1) {
            const int other = __shfl_down(best, offset);
            const float other_key = __shfl_down(best_key, offset);
            const bool better = other >= 0 && (best < 0 || other_key > best_key || (other_key == best_key && other < best));
            best = better ? other : best;
            best_key = better ? other_key : best_key;
        }
        picks[k] = __builtin_amdgcn_readfirstlane(best);
        if (picks[k] % 32 == lane) used |= 1u << picks[k] / 32;
    }
    __syncwarp();
    if (lane) return;
    float weight_sum = 0, chosen[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) weight_sum += chosen[k] = scores[picks[k]];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        ids[k] = picks[k];
        weights[k] = chosen[k] / weight_sum * 3.16f;
    }
}
}
