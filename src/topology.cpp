#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP_CHECK(call) do { hipError_t s = (call); if (s != hipSuccess) throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(s)); } while (0)

namespace {
__global__ void read_kernel(const float4* data, size_t count, float* output) {
    float value = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        float4 x = data[i];
        value += x.x + x.y + x.z + x.w;
    }
    if (value == 1.234567e30f) output[blockIdx.x] = value;
}

__global__ void notify_kernel(float* payload, unsigned* flag, unsigned sequence) {
    payload[0] = float(sequence) + 0.5f;
    __threadfence_system();
    atomicExch_system(flag, sequence);
}

__global__ void wait_kernel(const float* payload, unsigned* flag, unsigned sequence,
                            unsigned long long timeout, float* result) {
    unsigned long long start = clock64();
    while (atomicAdd_system(flag, 0u) != sequence) {
        if (clock64() - start > timeout) { result[0] = -1; return; }
    }
    __threadfence_system();
    result[0] = payload[0] == float(sequence) + 0.5f ? 1.0f : -2.0f;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

struct DeviceInfo {
    hipDeviceProp_t properties;
    char bdf[64];
};

class Topology {
public:
    Topology() {
        HIP_CHECK(hipGetDeviceCount(&count_));
        if (count_ < 1) throw std::runtime_error("no HIP devices");
        devices_.resize(count_);
        for (int device = 0; device < count_; ++device) {
            HIP_CHECK(hipGetDeviceProperties(&devices_[device].properties, device));
            snprintf(devices_[device].bdf, sizeof(devices_[device].bdf), "%04x:%02x:%02x.0",
                     devices_[device].properties.pciDomainID, devices_[device].properties.pciBusID,
                     devices_[device].properties.pciDeviceID);
        }
    }

    void inventory(std::ostream& out) {
        out << "  \"devices\": [\n";
        for (int device = 0; device < count_; ++device) {
            const auto& p = devices_[device].properties;
            out << "    {\"id\": " << device << ", \"name\": \"" << p.name
                << "\", \"gcn\": \"" << p.gcnArchName << "\", \"pci\": \"" << devices_[device].bdf
                << "\", \"bytes\": " << p.totalGlobalMem << ", \"compute_units\": " << p.multiProcessorCount
                << ", \"clock_khz\": " << p.clockRate << ", \"memory_clock_khz\": " << p.memoryClockRate
                << ", \"memory_bus_bits\": " << p.memoryBusWidth << "}"
                << (device + 1 == count_ ? "\n" : ",\n");
        }
        out << "  ],\n";
    }

    void bandwidth(std::ostream& out) {
        out << "  \"streaming_read\": [\n";
        for (int device = 0; device < count_; ++device) {
            HIP_CHECK(hipSetDevice(device));
            size_t bytes = device == count_ - 1 ? size_t(64) << 20 : size_t(1) << 30;
            size_t count = bytes / sizeof(float4);
            float4 *data;
            float* output;
            HIP_CHECK(hipMalloc(&data, bytes));
            HIP_CHECK(hipMalloc(&output, 2048 * sizeof(float)));
            HIP_CHECK(hipMemset(data, 0, bytes));
            hipStream_t stream;
            HIP_CHECK(hipStreamCreate(&stream));
            for (int warm = 0; warm < 2; ++warm) read_kernel<<<2048, 256, 0, stream>>>(data, count, output);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<double> rates;
            for (int repeat = 0; repeat < 6; ++repeat) {
                hipEvent_t start, stop;
                HIP_CHECK(hipEventCreate(&start));
                HIP_CHECK(hipEventCreate(&stop));
                HIP_CHECK(hipEventRecord(start, stream));
                read_kernel<<<2048, 256, 0, stream>>>(data, count, output);
                HIP_CHECK(hipEventRecord(stop, stream));
                HIP_CHECK(hipEventSynchronize(stop));
                float milliseconds;
                HIP_CHECK(hipEventElapsedTime(&milliseconds, start, stop));
                rates.push_back(bytes / (milliseconds * 1e6));
                hipEventDestroy(start); hipEventDestroy(stop);
            }
            out << "    {\"device\": " << device << ", \"bytes\": " << bytes
                << ", \"median_gb_s\": " << median(rates) << ", \"samples_gb_s\": [";
            for (size_t i = 0; i < rates.size(); ++i) { if (i) out << ','; out << rates[i]; }
            out << "]}" << (device + 1 == count_ ? "\n" : ",\n");
            hipFree(data); hipFree(output); hipStreamDestroy(stream);
        }
        out << "  ],\n";
    }

    void peers(std::ostream& out) {
        can_.assign(count_ * count_, 0);
        enabled_.assign(count_ * count_, 0);
        out << "  \"peers\": [\n";
        for (int source = 0; source < count_; ++source) {
            for (int destination = 0; destination < count_; ++destination) {
                if (source == destination) continue;
                HIP_CHECK(hipSetDevice(source));
                int can = 0;
                hipError_t query = hipDeviceCanAccessPeer(&can, source, destination);
                can_[source * count_ + destination] = query == hipSuccess ? can : 0;
                hipError_t enable = hipErrorUnknown;
                if (can) {
                    enable = hipDeviceEnablePeerAccess(destination, 0);
                    if (enable == hipErrorPeerAccessAlreadyEnabled) {
                        enable = hipSuccess;
                        hipGetLastError();
                    }
                }
                enabled_[source * count_ + destination] = enable == hipSuccess;
                out << "    {\"source\": " << source << ", \"destination\": " << destination
                    << ", \"can_access\": " << can_[source * count_ + destination]
                    << ", \"enabled\": " << enabled_[source * count_ + destination]
                    << ", \"enable_status\": " << int(can ? enable : query) << "},\n";
            }
        }
        out.seekp(-2, std::ios_base::cur);
        out << "\n  ],\n";
    }

    void copies(std::ostream& out) {
        const size_t maximum = size_t(64) << 20;
        std::vector<void*> buffers(count_);
        for (int device = 0; device < count_; ++device) {
            HIP_CHECK(hipSetDevice(device));
            HIP_CHECK(hipMalloc(&buffers[device], maximum));
            HIP_CHECK(hipMemset(buffers[device], 0, maximum));
        }
        out << "  \"copies\": [\n";
        bool first = true;
        for (int source = 0; source < count_; ++source) {
            for (int destination = 0; destination < count_; ++destination) {
                if (source == destination) continue;
                bool p2p = enabled_[source * count_ + destination];
                for (size_t bytes : {size_t(3072), size_t(6144), size_t(22528), size_t(1) << 20, size_t(16) << 20, maximum}) {
                    std::vector<double> times;
                    int repeats = bytes < 65536 ? 101 : 11;
                    for (int repeat = 0; repeat < repeats; ++repeat) {
                        auto start = std::chrono::steady_clock::now();
                        if (p2p) {
                            HIP_CHECK(hipSetDevice(source));
                            HIP_CHECK(hipMemcpyPeerAsync(buffers[destination], destination, buffers[source], source, bytes, 0));
                            HIP_CHECK(hipSetDevice(source));
                            HIP_CHECK(hipDeviceSynchronize());
                            HIP_CHECK(hipSetDevice(destination));
                            HIP_CHECK(hipDeviceSynchronize());
                        } else {
                            HIP_CHECK(hipSetDevice(source));
                            HIP_CHECK(hipMemcpy(host_.data(), buffers[source], bytes, hipMemcpyDeviceToHost));
                            HIP_CHECK(hipSetDevice(destination));
                            HIP_CHECK(hipMemcpy(buffers[destination], host_.data(), bytes, hipMemcpyHostToDevice));
                        }
                        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                        if (repeat) times.push_back(us);
                    }
                    if (!first) out << ",\n";
                    first = false;
                    double middle = median(times);
                    out << "    {\"source\": " << source << ", \"destination\": " << destination
                        << ", \"bytes\": " << bytes << ", \"mode\": \"" << (p2p ? "peer" : "host-staged")
                        << "\", \"median_us\": " << middle << ", \"gb_s\": " << (middle > 0 ? bytes / middle / 1000.0 : 0) << "}";
                }
            }
        }
        out << "\n  ],\n";
        for (int device = 0; device < count_; ++device) { hipSetDevice(device); hipFree(buffers[device]); }
    }

    void notifications(std::ostream& out) {
        out << "  \"notifications\": [\n";
        bool first = true;
        for (int source = 0; source < count_; ++source) {
            for (int destination = 0; destination < count_; ++destination) {
                if (source == destination) continue;
                if (!first) out << ",\n";
                first = false;
                out << "    {\"source\": " << source << ", \"destination\": " << destination;
                if (!enabled_[source * count_ + destination] || !enabled_[destination * count_ + source]) {
                    out << ", \"status\": \"unsupported\"}";
                    continue;
                }
                float *payload, *result;
                unsigned* flag;
                HIP_CHECK(hipSetDevice(destination));
                HIP_CHECK(hipMalloc(&payload, sizeof(float)));
                HIP_CHECK(hipMalloc(&result, sizeof(float)));
                HIP_CHECK(hipMalloc(&flag, sizeof(unsigned)));
                HIP_CHECK(hipMemset(flag, 0, sizeof(unsigned)));
                std::vector<double> times;
                bool passed = true;
                for (unsigned sequence = 1; sequence <= 21 && passed; ++sequence) {
                    auto start = std::chrono::steady_clock::now();
                    HIP_CHECK(hipSetDevice(destination));
                    wait_kernel<<<1, 1>>>(payload, flag, sequence, 100000000, result);
                    HIP_CHECK(hipSetDevice(source));
                    notify_kernel<<<1, 1>>>(payload, flag, sequence);
                    HIP_CHECK(hipSetDevice(source));
                    HIP_CHECK(hipDeviceSynchronize());
                    HIP_CHECK(hipSetDevice(destination));
                    HIP_CHECK(hipDeviceSynchronize());
                    float value;
                    HIP_CHECK(hipSetDevice(destination));
                    HIP_CHECK(hipMemcpy(&value, result, sizeof(float), hipMemcpyDeviceToHost));
                    if (value != 1) { passed = false; break; }
                    if (sequence > 1) times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
                }
                out << ", \"status\": \"" << (passed ? "ok" : "failed") << "\"";
                if (passed) out << ", \"median_us\": " << median(times);
                out << "}";
                hipFree(payload); hipFree(result); hipFree(flag);
            }
        }
        out << "\n  ]\n";
    }

private:
    int count_ = 0;
    std::vector<DeviceInfo> devices_;
    std::vector<int> can_, enabled_;
    std::vector<uint8_t> host_ = std::vector<uint8_t>(size_t(64) << 20);
};
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) { std::cerr << "usage: topology OUTPUT.json\n"; return 2; }
        Topology topology;
        std::ofstream out(argv[1]);
        out << "{\n  \"schema\": 1,\n";
        topology.inventory(out);
        topology.peers(out);
        topology.bandwidth(out);
        topology.copies(out);
        topology.notifications(out);
        out << "}\n";
        std::cerr << "wrote " << argv[1] << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "topology: " << error.what() << "\n";
        return 1;
    }
}
