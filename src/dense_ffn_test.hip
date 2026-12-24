#include <fstream>
#include <iostream>
#include <vector>
#include "exl3.hpp"
#include "full_tensor_io.h"
#include "model_kernels.hip"
using namespace model;
int blocks(int n) { return (n + 255) / 256; }
void linear(FullDevice& d, const std::string& prefix, const float* x, float* y, int k, int n) {
    int k2 = int(16 * d.weight_sizes.at(prefix + ".trellis") / (size_t(k) * n));
    engine::Exl3View view{d.weight(prefix + ".trellis"), d.weight(prefix + ".suh"), d.weight(prefix + ".svh"), k, n, k2};
    engine::exl3_matvec(view, x, y, d.compute);
    cast_bf16<<<blocks(n), 256, 0, d.compute>>>(y, n);
}
int main(int argc, char** argv) {
    if (argc != 6) { std::cerr << "usage: dense_ffn_test MANIFEST CKPT_DIR INPUT OUTPUT LAYER\n"; return 2; }
    try {
        FullCheckpoint source(argv[1], argv[2]);
        FullDevice d(0);
        std::string prefix = "layers." + std::string(argv[5]) + ".ffn.ffn.";
        for (const char* matrix : {"w1", "w2"})
            for (const char* suffix : {".trellis", ".suh", ".svh"}) d.load(source, prefix + matrix + suffix);
        float* input = d.buffer("input", H);
        float* hidden = d.buffer("hidden", DENSE_INTERMEDIATE);
        float* output = d.buffer("output", H);
        std::vector<float> x(H);
        std::ifstream fixture(argv[3], std::ios::binary);
        fixture.read(reinterpret_cast<char*>(x.data()), x.size() * sizeof(float));
        if (!fixture) throw std::runtime_error("invalid dense input");
        HIP_CHECK(hipMemcpy(input, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
        linear(d, prefix + "w1", input, hidden, H, DENSE_INTERMEDIATE);
        activation<<<blocks(DENSE_INTERMEDIATE), 256, 0, d.compute>>>(hidden, DENSE_INTERMEDIATE);
        linear(d, prefix + "w2", hidden, output, DENSE_INTERMEDIATE, H);
        std::vector<float> result(H);
        HIP_CHECK(hipMemcpy(result.data(), output, result.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::ofstream file(argv[4], std::ios::binary);
        file.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(float));
        std::cout << "dense FFN complete layer=" << argv[5] << "\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
