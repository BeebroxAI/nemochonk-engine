#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include "tensor_io.h"
int main() {
    try {
        std::vector<float*> ptr(3);
        for (int d = 0; d < 3; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipMalloc(&ptr[d], 4 * sizeof(float)));
            for (int p = 0; p < 3; ++p) if (p != d) HIP_CHECK(hipDeviceEnablePeerAccess(p, 0));
        }
        for (int src = 0; src < 3; ++src) for (int dst = 0; dst < 3; ++dst) {
            if (src == dst) continue;
            std::vector<float> in{1.25f, -2.5f, 3.75f, 5.0f}, out(4, 0);
            HIP_CHECK(hipSetDevice(src));
            HIP_CHECK(hipMemcpy(ptr[src], in.data(), in.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipSetDevice(dst));
            HIP_CHECK(hipMemset(ptr[dst], 0, out.size() * sizeof(float)));
            HIP_CHECK(hipSetDevice(src));
            hipError_t error = hipMemcpyPeerAsync(ptr[dst], dst, ptr[src], src, out.size() * sizeof(float), 0);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipSetDevice(dst));
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(out.data(), ptr[dst], out.size() * sizeof(float), hipMemcpyDeviceToHost));
            std::cout << src << " -> " << dst << " status=" << hipGetErrorString(error);
            for (float x : out) std::cout << " " << x;
            std::cout << "\n";
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
}
