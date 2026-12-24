#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "exl3.hpp"
#include "full_tensor_io.h"
#include "model_kernels.hip"
#include "router_fast.hip"

extern "C" void nemochonk_gdp_decode(hipStream_t, float*, float*, float*,
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*,
    const uint16_t*, const uint16_t*, const uint16_t*, float*, float*, float*, float*, float*, float*);

namespace {
using namespace model;
struct Block { int id, attention, ffn; std::string mixer, ffn_type; bool indexer; };
struct Routes { std::vector<int> ids; std::vector<float> weights; };
int blocks(int n) { return (n + 255) / 256; }
int env_int(const char* name, int fallback) { const char* value = getenv(name); return value ? atoi(value) : fallback; }

void linear(FullDevice& d, const std::string& prefix, const float* x, float* y, hipStream_t stream, int k, int n) {
    int k2 = int(16 * d.weight_sizes.at(prefix + ".trellis") / (size_t(k) * n));
    engine::Exl3View view{d.weight(prefix + ".trellis"), d.weight(prefix + ".suh"), d.weight(prefix + ".svh"), k, n, k2};
    engine::exl3_matvec(view, x, y, stream);
    cast_bf16<<<blocks(n), 256, 0, stream>>>(y, n);
}
template<class T> std::vector<T> download(const T* pointer, size_t count) {
    std::vector<T> result(count);
    HIP_CHECK(hipMemcpy(result.data(), pointer, result.size() * sizeof(T), hipMemcpyDeviceToHost));
    return result;
}

class FullModel {
public:
    FullModel(const std::string& manifest, const std::string& root, const std::string& block_file, int max_seq)
        : source_(manifest, root), max_seq_(max_seq) {
        devices_.emplace_back(std::make_unique<FullDevice>(0));
        devices_.emplace_back(std::make_unique<FullDevice>(1));
        devices_.emplace_back(std::make_unique<FullDevice>(2));
        std::ifstream input(block_file);
        std::string line;
        while (std::getline(input, line)) {
            Block b;
            char mixer[8], ffn[8];
            int indexed;
            if (sscanf(line.c_str(), "%d\t%d\t%d\t%7s\t%7s\t%d", &b.id, &b.attention, &b.ffn, mixer, ffn, &indexed) != 6)
                throw std::runtime_error("invalid block row");
            b.mixer = mixer; b.ffn_type = ffn; b.indexer = indexed;
            blocks_.push_back(b);
        }
        int limit = std::min(env_int("MAX_BLOCKS", int(blocks_.size())), int(blocks_.size()));
        blocks_.resize(limit);
        int only = env_int("ONLY_BLOCK", -1);
        block_only_ = only >= 0;
        if (only >= 0) {
            auto found = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& b) { return b.id == only; });
            if (found == blocks_.end()) throw std::runtime_error("ONLY_BLOCK is not present");
            blocks_ = std::vector<Block>{*found};
        }
        if (blocks_.size() == 52) {
            auto sizes = source_.device_sizes();
            for (int i = 0; i < 3; ++i) {
                size_t bytes = sizes[i].first + sizes[i].second * 256;
                std::cout << "reserve device " << i << " " << bytes / double(1ULL << 30) << " GiB\n";
                devices_[i]->reserve_slab(bytes);
            }
        }
        load();
        allocate_state();
    }
    void reset() {
        HIP_CHECK(hipSetDevice(0));
        // Every causal DSA position is written before it can be read, and the
        // position-zero embedding overwrites all three wide streams. Only the
        // recurrent GDP state needs an explicit reset between requests.
        for (const GdpState& state : gdp_states_) {
            HIP_CHECK(hipMemsetAsync(state.q_conv, 0, 5120 * 4 * sizeof(float), devices_[0]->compute));
            HIP_CHECK(hipMemsetAsync(state.k_conv, 0, 15360 * 4 * sizeof(float), devices_[0]->compute));
            HIP_CHECK(hipMemsetAsync(state.v_conv, 0, 7680 * 4 * sizeof(float), devices_[0]->compute));
            HIP_CHECK(hipMemsetAsync(state.recurrent, 0, 40 * 64 * 128 * sizeof(float), devices_[0]->compute));
        }
    }
    int run_token(int token, int position, bool produce_token = true) {
        FullDevice& r0 = *devices_[0];
        HIP_CHECK(hipSetDevice(0));
        if (block_only_) {
            const char* fixture = getenv("STREAMS_INPUT");
            std::vector<float> initial(H * 3);
            std::ifstream input(fixture, std::ios::binary);
            input.seekg(position * initial.size() * sizeof(float));
            input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
            if (!input) throw std::runtime_error("invalid per-token STREAMS_INPUT fixture");
            HIP_CHECK(hipMemcpy(streams_, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        } else if (position == 0) {
            embedding<<<blocks(H * 3), 256, 0, r0.compute>>>(r0.weight("tok_embeddings.weight"), token, streams_);
        }
        for (const Block& block : blocks_) {
            if (!getenv("PROFILE_BLOCKS")) {
                run_block(block, position);
            } else {
                auto started = std::chrono::steady_clock::now();
                run_block(block, position);
                HIP_CHECK(hipStreamSynchronize(r0.compute));
                profile_ms_[block.id] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            }
        }
        if (block_only_) {
            HIP_CHECK(hipStreamSynchronize(r0.compute));
            return 0;
        }
        if (!produce_token) return 0;
        wide_read<<<blocks(H), 256, 0, r0.compute>>>(streams_, r0.weight("wide_residual_readout.read_logit"), normed_);
        rms_norm<<<1, 256, 0, r0.compute>>>(normed_, r0.weight("norm.weight"), head_input_, H);
        linear(r0, "output", head_input_, logits_, r0.compute, H, 262144);
        argmax<<<1, 256, 0, r0.compute>>>(logits_, 262144, next_token_);
        int next = 0;
        HIP_CHECK(hipMemcpyAsync(&next, next_token_, sizeof(next), hipMemcpyDeviceToHost, r0.compute));
        HIP_CHECK(hipStreamSynchronize(r0.compute));
        return next;
    }
    const std::vector<Block>& block_info() const { return blocks_; }
    void print_profile() const {
        double gdp = 0, dsa = 0, moe = 0, dense = 0;
        for (const Block& b : blocks_) {
            double ms = profile_ms_[b.id];
            std::cout << "profile block=" << b.id << " mixer=" << b.mixer << " ffn=" << b.ffn_type << " ms=" << ms << "\n";
            if (b.mixer == "gdp") gdp += ms; else dsa += ms;
            if (b.ffn_type == "moe") moe += ms; else if (b.ffn_type == "dense") dense += ms;
        }
        std::cout << "profile_summary gdp_blocks_ms=" << gdp << " dsa_blocks_ms=" << dsa
                  << " moe_blocks_ms=" << moe << " dense_blocks_ms=" << dense << "\n";
    }
    void dump_streams(const std::string& path) {
        auto values = download(streams_, H * 3);
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        if (const char* debug = getenv("DUMP_GDP")) {
            std::ofstream file(debug, std::ios::binary);
            for (float* pointer : {debug_core_, debug_gated_, debug_mixer_}) {
                auto part = download(pointer, pointer == debug_mixer_ ? H : 2560);
                file.write(reinterpret_cast<const char*>(part.data()), part.size() * sizeof(float));
            }
        }
    }
private:
    FullCheckpoint source_;
    std::vector<std::unique_ptr<FullDevice>> devices_;
    std::vector<Block> blocks_;
    int max_seq_;
    bool block_only_ = false;
    std::array<double, 52> profile_ms_{};
    float *streams_, *shortcut_, *normed_, *head_input_, *logits_;
    int* next_token_;
    float *debug_core_ = nullptr, *debug_gated_ = nullptr, *debug_mixer_ = nullptr;
    struct DsaState { unsigned char *kv, *index_k; float* kv_scales; float* index_scales; };
    std::vector<DsaState> dsa_states_;
    struct GdpState { float *q_conv, *k_conv, *v_conv, *recurrent; };
    std::vector<GdpState> gdp_states_;

    void projection(const std::string& prefix) {
        for (const char* suffix : {".trellis", ".suh", ".svh"}) devices_[0]->load(source_, prefix + suffix);
    }
    void load() {
        auto& r0 = *devices_[0];
        if (!block_only_) {
            for (const char* name : {"tok_embeddings.weight", "norm.weight", "wide_residual_readout.read_logit"}) r0.load(source_, name);
            projection("output");
        }
        for (const Block& b : blocks_) {
            std::string a = "layers." + std::to_string(b.attention) + ".";
            for (const char* name : {"attention_norm.weight", "attention_connection.reader.read_logit",
                 "attention_connection.writer.write_logit", "attention_connection.writer.discount.retention_logit"}) r0.load(source_, a + name);
            if (b.mixer == "dsa") {
                for (const char* p : {"attention.wq", "attention.wk", "attention.wv", "attention.wo"}) projection(a + p);
                if (b.indexer) {
                    projection(a + "attention.indexer.wq_b");
                    for (const char* name : {"attention.indexer.wk.weight", "attention.indexer.weights_proj.weight",
                         "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
                         "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias"}) r0.load(source_, a + name);
                }
            } else {
                for (const char* p : {"attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.wo_gate"}) projection(a + p);
                for (const char* name : {"attention.w_decay.weight", "attention.w_beta.weight", "attention.q_conv1d.weight",
                     "attention.k_conv1d.weight", "attention.v_conv1d.weight", "attention.decay.A_log",
                     "attention.decay.dt_bias", "attention.o_norm.weight"}) r0.load(source_, a + name);
            }
            if (b.ffn_type != "none") {
                std::string f = b.ffn_type == "moe" ? a : "layers." + std::to_string(b.ffn) + ".";
                for (const char* name : {"ffn_norm.weight", "ffn_connection.reader.read_logit",
                     "ffn_connection.writer.write_logit", "ffn_connection.writer.discount.retention_logit"}) r0.load(source_, f + name);
                if (b.ffn_type == "dense") {
                    projection(f + "ffn.ffn.w1"); projection(f + "ffn.ffn.w2");
                } else {
                    for (const char* name : {"gate.weight", "router_biases", "shortcut_moe_pre_norm.weight",
                         "shortcut_moe_reader.read_logit", "routed_expert_norm.weight"}) r0.load(source_, f + name);
                    projection(f + "routed_expert_down_proj"); projection(f + "routed_expert_up_proj");
                    projection(f + "shared_experts.w1"); projection(f + "shared_experts.w2");
                    for (int expert = 0; expert < 512; ++expert) {
                        std::string prefix = f + "experts." + std::to_string(expert) + ".";
                        int owner = source_.at(prefix + "w1.trellis").device;
                        for (const char* matrix : {"w1", "w2"})
                            for (const char* suffix : {".trellis", ".suh", ".svh"})
                                devices_[owner]->load(source_, prefix + matrix + suffix);
                    }
                }
            }
            std::cout << "loaded block " << b.id << " " << b.mixer << " " << b.ffn_type << "\n";
        }
    }
    void allocate_state() {
        auto& r0 = *devices_[0];
        streams_ = r0.buffer("streams", H * 3);
        shortcut_ = r0.buffer("shortcut", H);
        normed_ = r0.buffer("normed", H);
        head_input_ = r0.buffer("head_input", H);
        logits_ = r0.buffer("logits", 262144);
        next_token_ = reinterpret_cast<int*>(r0.buffer("next_token", 1));
        HIP_CHECK(hipMemset(streams_, 0, H * 3 * sizeof(float)));
        if (block_only_) {
            const char* fixture = getenv("STREAMS_INPUT");
            if (!fixture) throw std::runtime_error("ONLY_BLOCK requires STREAMS_INPUT");
            std::vector<float> initial(H * 3);
            std::ifstream input(fixture, std::ios::binary);
            input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
            if (!input) throw std::runtime_error("invalid STREAMS_INPUT fixture");
            HIP_CHECK(hipMemcpy(streams_, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        }
        for (const Block& b : blocks_) {
            HIP_CHECK(hipSetDevice(0));
            if (b.mixer == "dsa") {
                DsaState state;
                HIP_CHECK(hipMalloc(&state.kv, max_seq_ * 512));
                HIP_CHECK(hipMalloc(&state.index_k, max_seq_ * 128));
                HIP_CHECK(hipMalloc(&state.kv_scales, max_seq_ * 4 * sizeof(float)));
                HIP_CHECK(hipMalloc(&state.index_scales, max_seq_ * sizeof(float)));
                dsa_states_.push_back(state);
            } else {
                GdpState state;
                HIP_CHECK(hipMalloc(&state.q_conv, 5120 * 4 * sizeof(float)));
                HIP_CHECK(hipMalloc(&state.k_conv, 15360 * 4 * sizeof(float)));
                HIP_CHECK(hipMalloc(&state.v_conv, 7680 * 4 * sizeof(float)));
                HIP_CHECK(hipMalloc(&state.recurrent, 40 * 64 * 128 * sizeof(float)));
                HIP_CHECK(hipMemset(state.q_conv, 0, 5120 * 4 * sizeof(float)));
                HIP_CHECK(hipMemset(state.k_conv, 0, 15360 * 4 * sizeof(float)));
                HIP_CHECK(hipMemset(state.v_conv, 0, 7680 * 4 * sizeof(float)));
                HIP_CHECK(hipMemset(state.recurrent, 0, 40 * 64 * 128 * sizeof(float)));
                gdp_states_.push_back(state);
            }
        }
    }
    std::vector<float> expert_work(int device_id, const std::string& ffn, const Routes& routes,
                                   const std::vector<float>& latent) {
        FullDevice& d = *devices_[device_id];
        HIP_CHECK(hipSetDevice(device_id));
        float* x = d.buffer("expert_x", LATENT);
        float* hidden = d.buffer("expert_hidden", MOE_INTERMEDIATE);
        float* output = d.buffer("expert_output", LATENT);
        float* sum = d.buffer("expert_sum", LATENT);
        HIP_CHECK(hipMemcpyAsync(x, latent.data(), latent.size() * sizeof(float), hipMemcpyHostToDevice, d.experts));
        clear<<<blocks(LATENT), 256, 0, d.experts>>>(sum, LATENT);
        for (size_t i = 0; i < routes.ids.size(); ++i) {
            std::string prefix = ffn + "experts." + std::to_string(routes.ids[i]) + ".";
            if (source_.at(prefix + "w1.trellis").device != device_id) continue;
            linear(d, prefix + "w1", x, hidden, d.experts, LATENT, MOE_INTERMEDIATE);
            activation<<<blocks(MOE_INTERMEDIATE), 256, 0, d.experts>>>(hidden, MOE_INTERMEDIATE);
            linear(d, prefix + "w2", hidden, output, d.experts, MOE_INTERMEDIATE, LATENT);
            scale_add<<<blocks(LATENT), 256, 0, d.experts>>>(sum, output, routes.weights[i], LATENT);
        }
        std::vector<float> result(LATENT);
        HIP_CHECK(hipMemcpyAsync(result.data(), sum, result.size() * sizeof(float), hipMemcpyDeviceToHost, d.experts));
        HIP_CHECK(hipStreamSynchronize(d.experts));
        return result;
    }
    void run_block(const Block& b, int position) {
        auto& r0 = *devices_[0];
        HIP_CHECK(hipSetDevice(0));
        std::string a = "layers." + std::to_string(b.attention) + ".";
        std::string f = b.ffn_type == "moe" ? a : (b.ffn >= 0 ? "layers." + std::to_string(b.ffn) + "." : "");
        wide_read<<<blocks(H), 256, 0, r0.compute>>>(streams_, r0.weight(a + "attention_connection.reader.read_logit"), shortcut_);
        rms_norm<<<1, 256, 0, r0.compute>>>(shortcut_, r0.weight(a + "attention_norm.weight"), normed_, H);
        std::array<std::future<std::vector<float>>, 3> expert_futures;
        Routes routes;
        bool moe = b.ffn_type == "moe";
        if (moe) {
            float* moe_shortcut = r0.buffer("moe_shortcut", H);
            float* router_logits = r0.buffer("router_logits", 512);
            float* latent = r0.buffer("latent", LATENT);
            int* ids = reinterpret_cast<int*>(r0.buffer("route_ids", 10));
            float* weights = r0.buffer("route_weights", 10);
            wide_read<<<blocks(H), 256, 0, r0.compute>>>(streams_, r0.weight(f + "shortcut_moe_reader.read_logit"), moe_shortcut);
            rms_norm<<<1, 256, 0, r0.compute>>>(moe_shortcut, r0.weight(f + "shortcut_moe_pre_norm.weight"), moe_shortcut, H);
            dense_f16<<<512, 256, 0, r0.compute>>>(r0.weight(f + "gate.weight"), moe_shortcut, router_logits, 512, H);
            route_top10_fast<<<1, 64, 0, r0.compute>>>(router_logits, r0.f32weight(f + "router_biases"), ids, weights);
            linear(r0, f + "routed_expert_down_proj", moe_shortcut, latent, r0.compute, H, LATENT);
            routes.ids.resize(10);
            routes.weights.resize(10);
            std::vector<float> latent_host(LATENT);
            HIP_CHECK(hipMemcpyAsync(routes.ids.data(), ids, routes.ids.size() * sizeof(int), hipMemcpyDeviceToHost, r0.compute));
            HIP_CHECK(hipMemcpyAsync(routes.weights.data(), weights, routes.weights.size() * sizeof(float), hipMemcpyDeviceToHost, r0.compute));
            HIP_CHECK(hipMemcpyAsync(latent_host.data(), latent, latent_host.size() * sizeof(float), hipMemcpyDeviceToHost, r0.compute));
            HIP_CHECK(hipStreamSynchronize(r0.compute));
            if (getenv("DEBUG_MOE")) {
                std::cerr << "MOE " << f << " routes";
                for (int id : routes.ids) std::cerr << " " << id;
                std::cerr << "\n";
            }
            for (int device = 0; device < 3; ++device)
                expert_futures[device] = std::async(std::launch::async, &FullModel::expert_work, this, device, f, routes, latent_host);
        }
        float* update = r0.buffer("mixer_update", H);
        if (b.mixer == "dsa") {
            size_t dsa_index = 0;
            for (const Block& prior : blocks_) { if (&prior == &b) break; if (prior.mixer == "dsa") ++dsa_index; }
            DsaState& state = dsa_states_[dsa_index];
            float* qkv = r0.buffer("qkv", Q + 2 * KV);
            linear(r0, a + "attention.wq", normed_, qkv, r0.compute, H, Q);
            linear(r0, a + "attention.wk", normed_, qkv + Q, r0.compute, H, KV);
            linear(r0, a + "attention.wv", normed_, qkv + Q + KV, r0.compute, H, KV);
            cache_kv<<<1, 256, 0, r0.compute>>>(qkv + Q, state.kv + position * 512, state.kv_scales + position * 4);
            cache_kv<<<1, 256, 0, r0.compute>>>(qkv + Q + KV, state.kv + position * 512 + KV, state.kv_scales + position * 4 + 2);
            int* selected = reinterpret_cast<int*>(r0.buffer("selected", TOPK));
            int count = std::min(position + 1, TOPK);
            if (b.indexer) {
                float* q_norm = r0.buffer("q_norm", H);
                float* iq = r0.buffer("iq", INDEX_Q);
                float* kw = r0.buffer("kw", INDEX_DIM + INDEX_HEADS);
                float* ik = r0.buffer("ik", INDEX_DIM);
                float* scores = r0.buffer("scores", max_seq_);
                auto index_q = reinterpret_cast<unsigned char*>(r0.buffer("index_q", INDEX_Q / 4));
                float* q_scales = r0.buffer("q_scales", INDEX_HEADS);
                layer_norm<<<1, 256, 0, r0.compute>>>(shortcut_, r0.weight(a + "attention.indexer.q_input_norm.weight"),
                                                       r0.weight(a + "attention.indexer.q_input_norm.bias"), q_norm, H);
                linear(r0, a + "attention.indexer.wq_b", q_norm, iq, r0.compute, H, INDEX_Q);
                dense_f16<<<INDEX_DIM, 256, 0, r0.compute>>>(r0.weight(a + "attention.indexer.wk.weight"), shortcut_, kw, INDEX_DIM, H);
                dense_f16<<<INDEX_HEADS, 256, 0, r0.compute>>>(r0.weight(a + "attention.indexer.weights_proj.weight"), shortcut_, kw + INDEX_DIM, INDEX_HEADS, H);
                layer_norm<<<1, 256, 0, r0.compute>>>(kw, r0.weight(a + "attention.indexer.k_norm.weight"),
                                                       r0.weight(a + "attention.indexer.k_norm.bias"), ik, INDEX_DIM);
                cache_index_k<<<1, 128, 0, r0.compute>>>(ik, state.index_k + position * 128, state.index_scales + position);
                cache_index_q<<<INDEX_HEADS, 128, 0, r0.compute>>>(iq, index_q, q_scales);
                index_scores<<<position + 1, 128, 0, r0.compute>>>(index_q, q_scales, kw + INDEX_DIM, state.index_k, state.index_scales, scores);
                std::vector<float> host_scores(position + 1);
                HIP_CHECK(hipMemcpyAsync(host_scores.data(), scores, host_scores.size() * sizeof(float), hipMemcpyDeviceToHost, r0.compute));
                HIP_CHECK(hipStreamSynchronize(r0.compute));
                std::vector<int> order(position + 1);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return host_scores[x] > host_scores[y]; });
                order.resize(count);
                HIP_CHECK(hipMemcpy(selected, order.data(), order.size() * sizeof(int), hipMemcpyHostToDevice));
            } else {
                std::vector<int> order(count);
                std::iota(order.begin(), order.end(), 0);
                HIP_CHECK(hipMemcpy(selected, order.data(), order.size() * sizeof(int), hipMemcpyHostToDevice));
            }
            float* attention = r0.buffer("attention", Q);
            sparse_attention_online<<<32, 256, 0, r0.compute>>>(qkv, state.kv, state.kv_scales, selected, count, attention);
            linear(r0, a + "attention.wo", attention, update, r0.compute, Q, H);
        } else {
            size_t gdp_index = 0;
            for (const Block& prior : blocks_) { if (&prior == &b) break; if (prior.mixer == "gdp") ++gdp_index; }
            GdpState& state = gdp_states_[gdp_index];
            float* q = r0.buffer("gq", 5120);
            float* k = r0.buffer("gk", 15360);
            float* v = r0.buffer("gv", 7680);
            float* decay = r0.buffer("decay", 40);
            float* beta = r0.buffer("beta", 120);
            float* gate = r0.buffer("gdp_gate", 2560);
            float* gdp_output = r0.buffer("gdp_output", 2560);
            float* gdp_gated = r0.buffer("gdp_gated", 2560);
            linear(r0, a + "attention.wq", normed_, q, r0.compute, H, 5120);
            linear(r0, a + "attention.wk", normed_, k, r0.compute, H, 15360);
            linear(r0, a + "attention.wv", normed_, v, r0.compute, H, 7680);
            dense_f16<<<40, 256, 0, r0.compute>>>(r0.weight(a + "attention.w_decay.weight"), normed_, decay, 40, H);
            dense_f16<<<120, 256, 0, r0.compute>>>(r0.weight(a + "attention.w_beta.weight"), normed_, beta, 120, H);
            linear(r0, a + "attention.wo_gate", normed_, gate, r0.compute, H, 2560);
            nemochonk_gdp_decode(r0.compute, q, k, v, decay, beta, gate,
                r0.weight(a + "attention.q_conv1d.weight"), r0.weight(a + "attention.k_conv1d.weight"),
                r0.weight(a + "attention.v_conv1d.weight"), r0.weight(a + "attention.decay.A_log"),
                r0.weight(a + "attention.decay.dt_bias"), r0.weight(a + "attention.o_norm.weight"),
                state.q_conv, state.k_conv, state.v_conv, state.recurrent, gdp_output, gdp_gated);
            linear(r0, a + "attention.wo", gdp_gated, update, r0.compute, 2560, H);
            debug_core_ = gdp_output; debug_gated_ = gdp_gated; debug_mixer_ = update;
            if (getenv("DUMP_GDP")) {
                debug_mixer_ = r0.buffer("debug_mixer_store", H);
                HIP_CHECK(hipMemcpyAsync(debug_mixer_, update, H * sizeof(float), hipMemcpyDeviceToDevice, r0.compute));
            }
        }
        wide_write<<<blocks(H * 3), 256, 0, r0.compute>>>(streams_, update,
            r0.weight(a + "attention_connection.writer.write_logit"), r0.weight(a + "attention_connection.writer.discount.retention_logit"));
        if (const char* dump = getenv("DUMP_ATTENTION_STREAMS")) {
            HIP_CHECK(hipStreamSynchronize(r0.compute));
            auto values = download(streams_, H * 3);
            std::ofstream file(dump, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        }
        if (b.ffn_type == "none") return;
        wide_read<<<blocks(H), 256, 0, r0.compute>>>(streams_, r0.weight(f + "ffn_connection.reader.read_logit"), shortcut_);
        rms_norm<<<1, 256, 0, r0.compute>>>(shortcut_, r0.weight(f + "ffn_norm.weight"), normed_, H);
        if (b.ffn_type == "dense") {
            float* hidden = r0.buffer("dense_hidden", DENSE_INTERMEDIATE);
            linear(r0, f + "ffn.ffn.w1", normed_, hidden, r0.compute, H, DENSE_INTERMEDIATE);
            activation<<<blocks(DENSE_INTERMEDIATE), 256, 0, r0.compute>>>(hidden, DENSE_INTERMEDIATE);
            linear(r0, f + "ffn.ffn.w2", hidden, update, r0.compute, DENSE_INTERMEDIATE, H);
            if (const char* dump = getenv("DUMP_DENSE")) {
                HIP_CHECK(hipStreamSynchronize(r0.compute));
                auto values = download(update, H);
                std::ofstream file(dump, std::ios::binary);
                file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
            }
        } else {
            float* hidden = r0.buffer("shared_hidden", MOE_INTERMEDIATE);
            float* shared = r0.buffer("shared", H);
            linear(r0, f + "shared_experts.w1", normed_, hidden, r0.compute, H, MOE_INTERMEDIATE);
            activation<<<blocks(MOE_INTERMEDIATE), 256, 0, r0.compute>>>(hidden, MOE_INTERMEDIATE);
            linear(r0, f + "shared_experts.w2", hidden, shared, r0.compute, MOE_INTERMEDIATE, H);
            float* latent_sum = r0.buffer("latent_sum", LATENT);
            clear<<<blocks(LATENT), 256, 0, r0.compute>>>(latent_sum, LATENT);
            for (int device = 0; device < 3; ++device) {
                auto partial = expert_futures[device].get();
                if (getenv("DEBUG_MOE")) {
                    std::cerr << "PARTIAL " << device;
                    for (int j = 0; j < 4; ++j) std::cerr << " " << partial[j];
                    std::cerr << "\n";
                }
                float* remote = r0.buffer("remote_" + std::to_string(device), LATENT);
                HIP_CHECK(hipMemcpyAsync(remote, partial.data(), partial.size() * sizeof(float), hipMemcpyHostToDevice, r0.compute));
                add<<<blocks(LATENT), 256, 0, r0.compute>>>(latent_sum, remote, LATENT);
            }
            float* latent_norm = r0.buffer("latent_norm", LATENT);
            float* routed = r0.buffer("routed", H);
            cast_bf16<<<blocks(LATENT), 256, 0, r0.compute>>>(latent_sum, LATENT);
            rms_norm<<<1, 256, 0, r0.compute>>>(latent_sum, r0.weight(f + "routed_expert_norm.weight"), latent_norm, LATENT);
            linear(r0, f + "routed_expert_up_proj", latent_norm, routed, r0.compute, LATENT, H);
            add<<<blocks(H), 256, 0, r0.compute>>>(shared, routed, H);
            cast_bf16<<<blocks(H), 256, 0, r0.compute>>>(shared, H);
            update = shared;
        }
        wide_write<<<blocks(H * 3), 256, 0, r0.compute>>>(streams_, update,
            r0.weight(f + "ffn_connection.writer.write_logit"), r0.weight(f + "ffn_connection.writer.discount.retention_logit"));
    }
};
}

int main(int argc, char** argv) {
    bool interactive = argc > 5 && std::string(argv[5]) == "--interactive";
    if (argc < 5 || (argc < 6 && !interactive)) {
        std::cerr << "usage: full_model MANIFEST CKPT_DIR BLOCKS_TSV MAX_SEQ [--interactive|TOKEN_ID...]\n";
        return 2;
    }
    try {
        FullModel model(argv[1], argv[2], argv[3], atoi(argv[4]));
        auto generate = [&](const std::vector<int>& ids, int count, bool report, bool stream_tokens = false) {
            model.reset();
            int next = 0;
            int position = 0;
            auto advance = [&](int token, bool produce_token = true) {
                auto started = std::chrono::steady_clock::now();
                next = model.run_token(token, position, produce_token);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                if (report) std::cout << "token " << position << " input=" << token << " next=" << next << " elapsed_ms=" << ms << "\n";
                if (stream_tokens && position + 1 >= ids.size()) std::cout << "TOKEN " << next << "\n" << std::flush;
                ++position;
            };
            for (size_t i = 0; i < ids.size(); ++i) advance(ids[i], i + 1 == ids.size());
            for (int i = 0; i < count && next != 2; ++i) advance(next);
            return next;
        };
        if (interactive) {
            std::cout << "READY\n" << std::flush;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line == "QUIT") break;
                if (line.rfind("GENERATE ", 0) != 0) {
                    std::cout << "ERROR invalid command\n" << std::flush;
                    continue;
                }
                std::istringstream input(line.substr(9));
                int count = 0;
                input >> count;
                std::vector<int> ids;
                int id = 0;
                while (input >> id) ids.push_back(id);
                if (ids.empty() || count < 0 || static_cast<int>(ids.size()) + count > env_int("NEMO_MAX_SEQ", 512)) {
                    std::cout << "ERROR invalid generation request\n" << std::flush;
                    continue;
                }
                int last = generate(ids, count, false, true);
                std::cout << "DONE " << last << "\n" << std::flush;
            }
            return 0;
        }
        std::vector<int> ids;
        for (int i = 5; i < argc; ++i) ids.push_back(atoi(argv[i]));
        int generated = generate(ids, env_int("GENERATE", 0), true);
        std::cout << "last_token " << generated << "\n";
        if (const char* dump = getenv("DUMP_STREAMS")) model.dump_streams(dump);
        if (getenv("PROFILE_BLOCKS")) model.print_profile();
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
