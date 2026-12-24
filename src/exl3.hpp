#pragma once
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <span>

namespace engine {
struct Exl3View {
    const uint16_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int rows;
    int cols;
    int k2;
};

// Holds the intermediate vectors of one projection. Projections that run in
// order on one stream can share it.
struct Exl3Scratch {
    float* rotated = nullptr;
    float* partial = nullptr;
    int rows = 0;
    int cols = 0;
};

// What happens to each output before it is stored as a float: nothing, rounding
// to a BF16 value, or rounding followed by the FFN activation.
enum class Exl3Output { Raw, Bf16, Activated };

// Vectors of floats, or of BF16 words, which hold rounded values in half the space.
struct Exl3Input {
    const void* data;
    bool bf16;
    Exl3Input(const float* x) : data(x), bf16(false) {}
    Exl3Input(const uint16_t* x) : data(x), bf16(true) {}
};
// BF16 words need an Exl3Output other than Raw.
struct Exl3Result {
    void* data;
    bool bf16;
    Exl3Result(float* y) : data(y), bf16(false) {}
    Exl3Result(uint16_t* y) : data(y), bf16(true) {}
};

void exl3_matvec(const Exl3View& view, const float* x, float* y, hipStream_t stream, const Exl3Scratch& scratch,
                 Exl3Output kind = Exl3Output::Raw);
// Multiplies each of up to MAX_BATCH projections of one shape by `vectors` inputs.
// Product i = projection * vectors + vector reads x + (i % wrap) * rows and writes
// y + i * cols. Below MATRIX_VECTORS inputs, every product has the same bits as
// when it is computed alone. From there on, matrix instructions multiply inputs
// rounded to halves, which is much faster and slightly less exact.
constexpr int MAX_BATCH = 10, MATRIX_VECTORS = 8;
void exl3_matmul(const Exl3View* views, int count, int vectors, Exl3Input x, int wrap, Exl3Result y, hipStream_t stream,
                 const Exl3Scratch& scratch, Exl3Output kind);

// Multiplies up to MAX_FAN projections of any width by the same inputs, fewer than
// MATRIX_VECTORS. `y` gets one row per input. The bits are those of single calls,
// but the inputs are rotated and the outputs finished in one launch each.
struct Exl3Fan {
    Exl3View view;
    float* y;
};
constexpr int MAX_FAN = 4;
void exl3_fan_out(std::span<const Exl3Fan> fans, int vectors, const float* x, hipStream_t stream, const Exl3Scratch& scratch,
                  Exl3Output kind);

// Any number of products, described by a table in device memory.
struct Exl3Table {
    Exl3View shape;
    int products;
    bool matrix;
    std::array<int, 5> chunks;  // How many groups of each size share their weights, largest first.
    const char* device;
};
size_t exl3_table_bytes(int products);
// Fills `host` for one projection per product; equal projections must be adjacent.
// The caller copies exl3_table_bytes(products) from host to device before use.
// `matrix` selects matrix instructions, as MATRIX_VECTORS does above.
Exl3Table exl3_table(const Exl3View* const* views, int products, bool matrix, char* host, char* device);
// Product i reads x + inputs[i] * rows and writes y + outputs[i] * cols. Without
// `inputs` or `outputs` (both device memory) the index is i.
void exl3_matmul(const Exl3Table& table, Exl3Input x, const int* inputs, Exl3Result y, const int* outputs, hipStream_t stream,
                 const Exl3Scratch& scratch, Exl3Output kind);
// Allocates scratch per trellis on first use and frees it at thread exit.
void exl3_matvec(const Exl3View& view, const float* x, float* y, hipStream_t stream);
}
