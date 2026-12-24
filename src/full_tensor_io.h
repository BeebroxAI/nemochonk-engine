#pragma once
#include "tensor_io.h"
#include <algorithm>
#include <filesystem>
#include <unordered_map>
#include <array>

// Devices `device` to `device + cards - 1` each hold one of `cut` equal parts of the
// columns. A trellis has `rows` rows of tiles, which are cut one by one.
struct FullTensorInfo { std::string file; size_t offset; size_t size; std::string dtype; int device, cards, cut, rows; };

class FullCheckpoint {
public:
    FullCheckpoint(const std::string& manifest, std::filesystem::path root) : root_(std::move(root)) {
        std::ifstream input(manifest);
        std::string line;
        while (std::getline(input, line)) {
            std::vector<std::string> fields;
            size_t start = 0;
            while (true) {
                size_t tab = line.find('\t', start);
                fields.push_back(line.substr(start, tab == std::string::npos ? tab : tab - start));
                if (tab == std::string::npos) break;
                start = tab + 1;
            }
            if (fields.size() != 7) throw std::runtime_error("invalid full manifest row");
            // Several devices, as in "0,1", share an EXL3 matrix. All of them need suh, the signs of its rows.
            const int cards = 1 + std::count(fields[6].begin(), fields[6].end(), ',');
            const int rows = fields[5].find('x') == std::string::npos ? 1 : std::stoi(fields[5]);
            tensors_[fields[0]] = {fields[1], std::stoull(fields[2]), std::stoull(fields[3]), fields[4], std::stoi(fields[6]),
                                   cards, fields[0].ends_with(".suh") ? 1 : cards, rows};
        }
    }
    ~FullCheckpoint() { for (auto& [_, fd] : files_) if (fd >= 0) close(fd); }
    bool contains(const std::string& name) const { return tensors_.count(name) > 0; }
    const FullTensorInfo& at(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing full tensor " + name);
        return it->second;
    }
    std::array<std::pair<size_t, size_t>, 3> device_sizes() const {
        std::array<std::pair<size_t, size_t>, 3> result{};
        for (const auto& [_, info] : tensors_) {
            for (int card = 0; card < info.cards; ++card) {
                result.at(info.device + card).first += info.size / info.cut;
                result.at(info.device + card).second++;
            }
        }
        return result;
    }
    std::vector<uint8_t> read(const std::string& name) {
        const auto& info = at(name);
        int fd;
        auto found = files_.find(info.file);
        if (found == files_.end()) {
            fd = open((root_ / info.file).c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("open checkpoint shard " + info.file);
            files_[info.file] = fd;
        } else fd = found->second;
        std::vector<uint8_t> host(info.size);
        size_t done = 0;
        while (done < host.size()) {
            ssize_t got = pread(fd, host.data() + done, host.size() - done, info.offset + done);
            if (got <= 0) throw std::runtime_error("pread full tensor " + name);
            done += got;
        }
        return host;
    }
    void copy(const std::string& name, void* destination, hipStream_t stream, int card) {
        std::vector<uint8_t> host = read(name);
        const auto& info = at(name);
        if (info.cut > 1) {
            const size_t row = info.size / info.rows, part = row / info.cut;
            for (int r = 0; r < info.rows; ++r) std::copy_n(host.data() + r * row + card * part, part, host.data() + r * part);
            host.resize(info.size / info.cut);
        }
        HIP_CHECK(hipMemcpyAsync(destination, host.data(), host.size(), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }
private:
    std::filesystem::path root_;
    std::unordered_map<std::string, FullTensorInfo> tensors_;
    std::unordered_map<std::string, int> files_;
};

struct FullDevice : Device {
    explicit FullDevice(int id) : Device(id) {}
    void load(FullCheckpoint& source, const std::string& name) {
        const auto& info = source.at(name);
        const int card = id - info.device;
        if (card < 0 || card >= info.cards) throw std::runtime_error("tensor placed on wrong device: " + name);
        if (weights.count(name)) return;
        HIP_CHECK(hipSetDevice(id));
        const size_t size = info.size / info.cut;
        void* pointer = allocate(size);
        weights[name] = pointer;
        weight_sizes[name] = size;
        source.copy(name, pointer, compute, card);
    }
};
