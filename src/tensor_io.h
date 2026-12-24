#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <unistd.h>

#define HIP_CHECK(call) do { hipError_t status = (call); if (status != hipSuccess) throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(status)); } while (0)

struct TensorInfo { size_t offset; size_t size; std::string dtype; };

class Weights {
public:
    Weights(const std::string& manifest, const std::string& file) : file_(file) {
        fd_ = open(file.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("open " + file);
        std::ifstream input(manifest);
        std::string line;
        while (std::getline(input, line)) {
            size_t a = line.find('\t'), b = line.find('\t', a + 1), c = line.find('\t', b + 1);
            if (a == std::string::npos || b == std::string::npos || c == std::string::npos) continue;
            std::string name = line.substr(0, a);
            tensors_[name] = {std::stoull(line.substr(a + 1, b - a - 1)),
                              std::stoull(line.substr(b + 1, c - b - 1)),
                              line.substr(c + 1, line.find('\t', c + 1) - c - 1)};
        }
    }
    ~Weights() { if (fd_ >= 0) close(fd_); }
    const TensorInfo& at(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    void copy(const std::string& name, void* destination, hipStream_t stream) {
        const auto& info = at(name);
        std::vector<uint8_t> host(info.size);
        size_t done = 0;
        while (done < host.size()) {
            ssize_t got = pread(fd_, host.data() + done, host.size() - done, info.offset + done);
            if (got <= 0) throw std::runtime_error("pread " + name);
            done += got;
        }
        HIP_CHECK(hipMemcpyAsync(destination, host.data(), host.size(), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    const std::unordered_map<std::string, TensorInfo>& all() const { return tensors_; }
private:
    int fd_ = -1;
    std::string file_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

struct Device {
    int id;
    hipStream_t compute;
    hipStream_t experts;
    std::unordered_map<std::string, void*> weights;
    std::unordered_map<std::string, size_t> weight_sizes;
    std::unordered_map<std::string, float*> buffers;
    void* slab = nullptr;
    size_t slab_used = 0;
    size_t slab_capacity = 0;
    explicit Device(int device) : id(device) {
        HIP_CHECK(hipSetDevice(id));
        HIP_CHECK(hipStreamCreate(&compute));
        HIP_CHECK(hipStreamCreate(&experts));
    }
    ~Device() {
        hipSetDevice(id);
        if (!slab) for (auto& [name, pointer] : weights) hipFree(pointer);
        if (slab) hipFree(slab);
        for (auto& [name, pointer] : buffers) hipFree(pointer);
        hipStreamDestroy(compute);
        hipStreamDestroy(experts);
    }
    float* buffer(const std::string& name, int count) {
        auto it = buffers.find(name);
        if (it != buffers.end()) return it->second;
        float* pointer;
        HIP_CHECK(hipSetDevice(id));
        HIP_CHECK(hipMalloc(&pointer, size_t(count) * sizeof(float)));
        buffers[name] = pointer;
        return pointer;
    }
    void reserve_slab(size_t bytes) {
        HIP_CHECK(hipSetDevice(id));
        HIP_CHECK(hipMalloc(&slab, bytes));
        slab_capacity = bytes;
    }
    void* allocate(size_t bytes) {
        if (!slab) {
            void* pointer;
            HIP_CHECK(hipMalloc(&pointer, bytes));
            return pointer;
        }
        size_t aligned = (slab_used + 255) & ~size_t(255);
        if (aligned + bytes > slab_capacity) throw std::runtime_error("device slab capacity exceeded");
        void* pointer = static_cast<char*>(slab) + aligned;
        slab_used = aligned + bytes;
        return pointer;
    }
    void load(Weights& source, const std::string& name) {
        if (weights.count(name)) return;
        HIP_CHECK(hipSetDevice(id));
        void* pointer = allocate(source.at(name).size);
        weights[name] = pointer;
        weight_sizes[name] = source.at(name).size;
        source.copy(name, pointer, compute);
    }
    const uint16_t* weight(const std::string& name) const { return static_cast<const uint16_t*>(weights.at(name)); }
    const float* f32weight(const std::string& name) const { return static_cast<const float*>(weights.at(name)); }
};
