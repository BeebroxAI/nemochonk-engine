#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "exl3.hpp"
#include "full_tensor_io.h"
#include "model_kernels.hip"
#include "mtp.hip"
#include "router_fast.hip"

extern "C" void nemochonk_gdp_tokens(hipStream_t, int, float*, float*, float*,
    const float*, const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*,
    const uint16_t*, const uint16_t*, const uint16_t*, float*, float*, float*, float*, float*, float*, ptrdiff_t);

namespace {
using namespace model;
struct Block { int id, attention, ffn; std::string mixer, ffn_type; bool indexer; };
struct DsaState { unsigned char *kv, *index_k; float* kv_scales; float* index_scales; };
struct GdpState { float *q_conv, *k_conv, *v_conv, *recurrent; };
struct Queue { hipStream_t stream; engine::Exl3Scratch scratch; };
struct Connection { const uint16_t *read, *norm, *write, *retention; };
struct Expert { int device; engine::Exl3View w1, w2; };
// Everything a token needs from one block, resolved once after loading.
struct BlockPlan {
    int id, layer;
    bool dsa, indexer, moe, dense;
    Connection attention, ffn;
    engine::Exl3View wq, wk, wv, wo;
    // DSA mixer
    DsaState dsa_state;
    engine::Exl3View index_wq;
    const uint16_t *index_wk, *index_weights, *index_q_norm, *index_q_bias, *index_k_norm, *index_k_bias;
    // GDP mixer
    GdpState gdp_state;
    engine::Exl3View wo_gate;
    const uint16_t *w_decay, *w_beta, *q_conv, *k_conv, *v_conv, *a_log, *dt_bias, *o_norm;
    // Dense FFN, or the shared experts of a MoE block
    engine::Exl3View w1, w2;
    // MoE
    const uint16_t *moe_read, *moe_norm, *gate, *expert_norm;
    const float* router_biases;
    engine::Exl3View down, up;
    std::vector<Expert> experts;
};
int blocks(int n) { return (n + 255) / 256; }
int env_int(const char* name, int fallback) { const char* value = getenv(name); return value ? atoi(value) : fallback; }

engine::Exl3View projection_view(const FullDevice& d, const std::string& prefix, int k, int n) {
    int k2 = int(16 * d.weight_sizes.at(prefix + ".trellis") / (size_t(k) * n));
    return {d.weight(prefix + ".trellis"), d.weight(prefix + ".suh"), d.weight(prefix + ".svh"), k, n, k2};
}
// Products of many tokens run in slices, so that their scratch stays small. The
// last slice is never short enough to change the kernel, and with it the bits.
constexpr int LINEAR_SLICE = 256, LINEAR_TOKENS = LINEAR_SLICE + engine::MATRIX_VECTORS - 1;
int linear_slice(int remaining) { return remaining <= LINEAR_TOKENS ? remaining : LINEAR_SLICE; }
void linear(const Queue& q, const engine::Exl3View& view, int tokens, const float* x, engine::Exl3Result y,
            engine::Exl3Output kind = engine::Exl3Output::Bf16) {
    const size_t row_bytes = view.cols * (y.bf16 ? sizeof(uint16_t) : sizeof(float));
    char* output = static_cast<char*>(y.data);
    for (int first = 0, count; first < tokens; first += count) {
        count = linear_slice(tokens - first);
        y.data = output + first * row_bytes;
        engine::exl3_matmul(&view, 1, count, x + size_t(first) * view.rows, count, y, q.stream, q.scratch, kind);
    }
}
// y = w2 * activation(w1 * x). `hidden` holds LINEAR_TOKENS rows.
void feed_forward(const Queue& q, const engine::Exl3View& w1, const engine::Exl3View& w2, int tokens, const float* x, float* hidden, float* y) {
    for (int first = 0, count; first < tokens; first += count) {
        count = linear_slice(tokens - first);
        linear(q, w1, count, x + size_t(first) * w1.rows, hidden, engine::Exl3Output::Activated);
        linear(q, w2, count, hidden, y + size_t(first) * w2.cols);
    }
}
// y = x * w^T with F16 weights and H columns.
void dense(hipStream_t stream, int tokens, const uint16_t* w, const float* x, float* y, int rows) {
    if (tokens >= engine::MATRIX_VECTORS)
        dense_matrix<true><<<dim3((rows + 31) / 32, (tokens + 63) / 64), 256, 0, stream>>>(w, x, y, rows, H, tokens);
    else
        dense_f16<<<dim3(rows, tokens), 32, 0, stream>>>(w, x, y, rows, H);
}
size_t align8(size_t bytes) { return (bytes + 7) & ~size_t(7); }

struct Sampling { float temperature = 0, top_p = 1, min_p = 0; uint64_t seed = 0; };  // Temperature 0 is greedy.
// Draws from the smallest set of most likely tokens whose probability reaches
// top_p, without those less than min_p times as likely as the first.
int sample(const std::vector<float>& logits, const Sampling& sampling, std::mt19937_64& random) {
    const float highest = *std::max_element(logits.begin(), logits.end());
    std::vector<std::pair<float, int>> choices;
    choices.reserve(logits.size());
    double total = 0, kept = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        float weight = std::exp((logits[i] - highest) / sampling.temperature);
        total += weight;
        if (weight < sampling.min_p) continue;
        kept += weight;
        choices.push_back({weight, int(i)});
    }
    auto first = choices.begin();
    if (sampling.top_p < 1) {
        std::make_heap(choices.begin(), choices.end());
        first = choices.end();
        kept = 0;
        do {
            std::pop_heap(choices.begin(), first);
            kept += (--first)->first;
        } while (first != choices.begin() && kept < sampling.top_p * total);
    }
    double target = std::uniform_real_distribution<double>(0, kept)(random);
    for (; first != choices.end() - 1; ++first)
        if ((target -= first->first) < 0) break;
    return first->second;
}
// GENERATE COUNT [id=N] [reuse=1] [min_tokens=N] [temperature=T] [top_p=P] [min_p=P] [seed=N] TOKEN_ID...
// produces up to COUNT + 1 tokens.
struct Request {
    int count = -1, id = 0, min_tokens = 0;
    bool reuse = false;
    Sampling sampling;
    std::vector<int> ids;
    // Cache positions the request can fill; its last token is never run.
    int positions() const { return int(ids.size()) + count; }
    // False if the line is not a valid request.
    bool parse(const std::string& line, int vocabulary, int max_seq) {
        std::istringstream input(line);
        std::string word;
        if (!(input >> word >> count) || word != "GENERATE" || count < 0) return false;
        try {
            while (input >> word) {
                size_t equals = word.find('=');
                std::string name = word.substr(0, equals), value = equals == std::string::npos ? "" : word.substr(equals + 1);
                if (equals == std::string::npos) {
                    ids.push_back(std::stoi(word));
                    if (ids.back() < 0 || ids.back() >= vocabulary) return false;
                }
                else if (name == "id") id = std::stoi(value);
                else if (name == "reuse") reuse = value == "1";
                else if (name == "min_tokens") min_tokens = std::stoi(value);
                else if (name == "temperature") sampling.temperature = std::stof(value);
                else if (name == "top_p") sampling.top_p = std::stof(value);
                else if (name == "min_p") sampling.min_p = std::stof(value);
                else if (name == "seed") sampling.seed = std::stoull(value);
                else return false;
            }
        } catch (const std::logic_error&) { return false; }  // not a number, or out of range
        return sampling.temperature >= 0 && sampling.top_p >= 0 && sampling.min_p >= 0 && sampling.min_p <= 1 &&
               !ids.empty() && ids.size() + size_t(count) <= size_t(max_seq);
    }
};
// Host memory that kernels on every device read and write directly.
struct HostFree { void operator()(void* pointer) const { hipHostFree(pointer); } };
template<class T> using HostBuffer = std::unique_ptr<T[], HostFree>;
template<class T> HostBuffer<T> host_buffer(size_t count) {
    void* pointer;
    HIP_CHECK(hipHostMalloc(&pointer, count * sizeof(T), hipHostMallocCoherent | hipHostMallocMapped));
    return HostBuffer<T>(static_cast<T*>(pointer));
}
hipEvent_t event() {
    hipEvent_t result;
    HIP_CHECK(hipEventCreateWithFlags(&result, hipEventDisableTiming));
    return result;
}
template<class T> std::vector<T> download(const T* pointer, size_t count) {
    std::vector<T> result(count);
    HIP_CHECK(hipMemcpy(result.data(), pointer, result.size() * sizeof(T), hipMemcpyDeviceToHost));
    return result;
}

class FullModel {
public:
    static constexpr int VOCAB = 262144;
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
                if (i == source_.at(TOKEN_TABLE).device) bytes -= source_.at(TOKEN_TABLE).size;
                std::cout << "reserve device " << i << " " << bytes / double(1ULL << 30) << " GiB\n";
                devices_[i]->reserve_slab(bytes);
            }
        }
        // Both logs would also get the rows of rejected drafts.
        const bool logging = logits_out_ || getenv("ROUTES_OUT");
        drafting_ = blocks_.size() == 52 && batch_ >= PICKS && !logging && env_int("DRAFT", 1) &&
                    source_.contains("mtp_linear.weight");
        load();
        allocate_state();
        build_plan();
        if (drafting_) build_drafter();
        if (const char* path = getenv("ROUTES_OUT")) {
            routes_out_.open(path);
            if (!routes_out_) throw std::runtime_error("cannot open ROUTES_OUT");
        }
    }
    ~FullModel() {
        for (Session& session : sessions_)
            for (Snapshot& snapshot : session.snapshots) hipHostFree(snapshot.state);
    }
    struct Outcome { int id; const char* reason; int last, reused, drafted, accepted; };
    // Called for every part of the prompt with the tokens it ran and, from the
    // last part on, for every generated token `next` (otherwise -1) with the
    // token before it. Within a prompt, returning false ends the turn early.
    using Step = std::function<bool(const int* tokens, int count, int next)>;
    int current() const { return session_->request.id; }
    int running() const { return std::count_if(sessions_.begin(), sessions_.end(), [](const Session& s) { return s.running; }); }
    // Gives the request a session and starts it, with `reuse` from the longest
    // cached prefix. False if it has to wait until a running request ends.
    bool start(Request& request) {
        auto shared = [&](const Session& s) {
            return int(std::mismatch(s.cached.begin(), s.cached.end(), request.ids.begin(), request.ids.end()).first - s.cached.begin());
        };
        // The session that this request goes on with, or else the one unused for
        // longest. A short common beginning does not make it the same chat.
        Session* chosen = nullptr;
        int longest = 0;
        for (Session& s : sessions_) {
            const int common = s.running || !request.reuse ? 0 : shared(s);
            if (common > longest && common >= int(s.cached.size()) - common) chosen = &s, longest = common;
        }
        for (Session& s : sessions_)
            if (!longest && !s.running && (!chosen || s.used < chosen->used)) chosen = &s;
        if (!chosen) return false;
        Session &s = *chosen, &other = sessions_[1 - s.index];
        const int common = request.reuse ? shared(s) : 0;
        // One session has the first positions, the other at most half of them at
        // the end, so that the first can fill the rest.
        const bool occupied = other.running || !other.cached.empty();
        int base = s.base;
        if (common == 0) {
            base = 0;
            if (occupied && other.base == 0)
                base = std::max((max_seq_ + 1) / 2, other.running ? other.request.positions() : int(other.cached.size()));
        }
        const int room = base > 0 ? max_seq_ - base : occupied ? other.base : max_seq_;
        const bool alone = request.positions() > room;
        if (alone && other.running) return false;
        HIP_CHECK(hipSetDevice(0));
        if (common == 0) s.clear();
        if (alone) {
            other.clear();
            if (common > 0 && base > 0) move_rows(base, common);
            base = 0;
        }
        s.base = base;
        s.used = ++clock_;
        s.running = true;
        s.cancelled = false;
        s.common = common;
        s.produced = 0;
        s.seconds = other.running ? other.seconds : 0;
        s.random.seed(request.sampling.seed);
        s.request = std::move(request);
        session_ = &s;
        s.outcome = {s.request.id, nullptr, 0, resume(common, int(s.request.ids.size()) - 1), 0, 0};
        return true;
    }
    // Ends the request in its next turn. False if it is not running.
    bool cancel(int id) {
        for (Session& s : sessions_)
            if (s.running && s.request.id == id) return s.cancelled = true;
        return false;
    }
    // Ends a cancelled request, or else runs a part of the prompt or one
    // generation step for the session that has had the least time. Sessions that
    // both generate take their steps together. Returns the outcomes of the
    // requests that ended.
    std::vector<Outcome> turn(const Step& step) {
        session_ = nullptr;
        auto order = [](const Session& s) { return std::pair(!s.cancelled, s.seconds); };
        for (Session& s : sessions_)
            if (s.running && (!session_ || order(s) < order(*session_))) session_ = &s;
        Session& chosen = *session_;
        // The logs describe the rows of one session.
        const bool together = batch_ >= PICKS * int(sessions_.size()) && !logits_out_ && !routes_out_.is_open() &&
            std::all_of(sessions_.begin(), sessions_.end(), [](const Session& s) { return s.running && !s.cancelled && s.generating(); });
        const auto started = std::chrono::steady_clock::now();
        std::vector<Part> parts;
        if (chosen.cancelled) {
            chosen.outcome.reason = "cancelled";
        } else if (chosen.generating()) {
            int row = 0;
            for (Session& s : sessions_) {
                if (&s != &chosen && !together) continue;
                parts.push_back({&s, s.tokens, row, s.picks, int(s.cached.size())});
                row += s.picks;
            }
            run_tokens(parts, row);
        } else if (auto last = advance_prompt(step)) {
            parts.push_back(*last);
        }
        for (const Part& part : parts) {
            session_ = part.session;
            session_->outcome.reason = pick_tokens(part, step);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::vector<Outcome> ended;
        for (Session& s : sessions_) {
            if (&s == &chosen || together) s.seconds += seconds;
            if (!s.running || !s.outcome.reason) continue;
            s.running = false;
            ended.push_back(s.outcome);
        }
        return ended;
    }
    int max_seq() const { return max_seq_; }
    int cached_positions() const {
        int total = 0;
        for (const Session& s : sessions_) total += s.cached.size();
        return total;
    }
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
        auto values = download(lanes_[0].streams, H * 3);
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        if (dump_gdp_) {
            std::ofstream file(dump_gdp_, std::ios::binary);
            for (float* pointer : {gdp_output_, gdp_gated_, debug_mixer_}) {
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
    std::ofstream routes_out_;  // ROUTES_OUT: "layer id*10" per MoE block and token
    static constexpr int ROUTED = 10, MAX_TOKENS = 1024, EOS = 2;
    static constexpr int EXPERT_SLICE = 128 * 5;  // products per expert launch slice, a multiple of the largest matrix size
    static constexpr int SCORE_TOKENS = 64;  // tokens per index score slice
    static constexpr int TOPK_ALONE = 32768;  // most positions select_topk handles without the tiled launches
    static constexpr int PICKS = 2;  // rows of logits a call can leave: one draft and the token before it
    static constexpr const char* TOKEN_TABLE = "tok_embeddings.weight";  // in host memory, whatever the manifest says
    struct Snapshot { int position = -1; uint64_t used = 0; char* state = nullptr; };
    // A chat with its cached state and, while `running`, its request. Between
    // turns nothing else on the devices belongs to it.
    struct Session {
        int index = 0;
        // The tokens behind the current state. DSA rows are kept for each of them
        // and are written before they are read, so going back to an earlier
        // position only needs the recurrent GDP state from there.
        std::vector<int> cached;
        int base = 0;  // DSA row of its first token
        std::array<Snapshot, 4> snapshots;
        char *gdp_state = nullptr, *before_draft = nullptr;  // the second only until the draft's call has been judged
        Drafter drafter{};  // with its own rows
        uint64_t used = 0;
        bool running = false, cancelled = false;
        Request request;
        int common = 0;    // tokens the prompt shares with what was cached before
        int produced = 0;  // tokens generated so far
        int tokens[PICKS] = {}, picks = 0;  // for the next generation step
        double seconds = 0;  // had by this request; starts level with the other session's
        std::mt19937_64 random;
        Outcome outcome{};

        bool generating() const { return cached.size() >= request.ids.size(); }
        void clear() {
            cached.clear();
            for (Snapshot& snapshot : snapshots) snapshot.position = -1;
        }
    };
    // The tokens of one session in a call: `count` rows from `row` on, whose first
    // has this position. In generation the logits have the same rows; after a prompt
    // they have a single one, and so has the call a single part.
    struct Part { Session* session; const int* tokens; int row, count, position; };
    std::array<Session, 2> sessions_;
    Session* session_ = &sessions_[0];  // whose turn it is
    uint64_t clock_ = 0;
    char* gdp_state_ = nullptr;  // of each session
    size_t gdp_state_bytes_ = 0;

    int position() const { return session_->cached.size(); }
    // Moves the first `count` DSA rows from row `base` on to row 0.
    void move_rows(int base, int count) {
        auto move = [&](auto* rows, size_t width) {
            HIP_CHECK(hipMemcpyAsync(rows, rows + base * width, count * width * sizeof(*rows), hipMemcpyDeviceToDevice, trunk_.stream));
        };
        for (const DsaState& state : dsa_states_) {
            move(state.kv, 512);
            move(state.index_k, 128);
            move(state.kv_scales, 4);
            move(state.index_scales, 1);
        }
    }
    // Runs a part of session_'s prompt. Returns its last call once it is complete.
    std::optional<Part> advance_prompt(const Step& step) {
        Session& s = *session_;
        const std::vector<int>& ids = s.request.ids;
        const int prompt = ids.size();
        // Snapshot where this prompt left the previous one, which other
        // prompts are likely to share too, and before the last token, so
        // that a retry or the next turn has at most that token to repeat.
        int stop = prompt;
        if (s.request.reuse) {
            if (position() > 0 && (position() == s.common || position() == prompt - 1)) save_snapshot();
            for (int at : {prompt - 1, s.common}) if (position() < at) stop = std::min(stop, at);
        }
        s.picks = 1;
        return run_prompt(ids, stop, step);
    }
    // Picks session_'s next tokens after a call with this part and prepares its
    // next generation step. Returns why the request ended, or nullptr.
    const char* pick_tokens(const Part& part, const Step& step) {
        Session& s = *session_;
        const int max_tokens = s.request.count + 1;
        // The call left `picks` rows of logits. With two, its second token was a
        // draft: it counts only if the first row picks that very token, so drafts
        // never change what is generated.
        for (int row = 0;; ++row) {
            const int next = next_token(part.row + row, s.request.sampling, s.random);
            const bool drafted = row + 1 < s.picks, confirmed = drafted && next == s.cached.back();
            s.outcome.accepted += confirmed;
            s.outcome.last = next;
            const int count = ++s.produced == 1 ? part.count : 1;
            step(s.cached.data() + position() - (s.picks - row) - (count - 1), count, next);
            const char* end = nullptr;
            if (next == EOS && s.produced > s.request.min_tokens) end = "stop";
            else if (s.produced == max_tokens) end = "length";
            if (confirmed && !end) continue;
            if (drafted) drop_last_token();
            // Every token still cached from the last call has its successor now.
            const int known = part.count - (drafted ? 1 : 0);
            if (drafting_) add_draft_rows(*last_lane_, part.row, part.position, known, next);
            if (end) return end;
            s.tokens[0] = next;
            s.picks = drafting_ ? batch_size(std::min(PICKS, max_tokens - s.produced)) : 1;
            if (s.picks > 1) {
                s.tokens[1] = draft(part.row, known);
                ++s.outcome.drafted;
            }
            return nullptr;
        }
    }
    // Undoes the draft that ended session_'s part of the last call.
    void drop_last_token() {
        session_->cached.pop_back();
        HIP_CHECK(hipMemcpyAsync(session_->gdp_state, session_->before_draft, gdp_state_bytes_, hipMemcpyDeviceToDevice, trunk_.stream));
    }
    struct Lane;
    // Stores the drafter's rows of `count` cached tokens from `first` on, which
    // the call that ended last had from `row` on; `next` follows them. After going
    // back to an earlier position, the row before it may still belong to another
    // next token. That can only make a draft worse.
    void add_draft_rows(Lane& lane, int row, int first, int count, int next) {
        // The lane's call since the last write to these rows waited for all work
        // launched before it.
        uint16_t* embeddings = lane.draft_embeddings.get() + size_t(row) * H;
        copy_embeddings(session_->cached.data() + first + 1, count - 1, embeddings);
        copy_embeddings(&next, 1, embeddings + size_t(count - 1) * H);
        draft_rows(session_->drafter, trunk_.stream, embeddings, head_input_ + size_t(row) * H, first, count);
    }
    void copy_embeddings(const int* tokens, int count, uint16_t* rows) const {
        auto table = reinterpret_cast<const uint16_t*>(token_table_.data());
        for (int i = 0; i < count; ++i) std::copy_n(table + size_t(tokens[i]) * H, H, rows + size_t(i) * H);
    }
    // Drafts the token after the one that add_draft_rows got with `count` rows.
    // Overwrites `row` of head_input_ and of the logits.
    int draft(int row, int count) {
        std::mt19937_64 unused;
        float* hidden = head_input_ + size_t(row) * H;
        draft_last(session_->drafter, trunk_.stream, trunk_.scratch, position() - count, count, hidden);
        compute_logits(hidden, row, 1);
        return next_token(row, {}, unused);
    }
    // Goes back to the latest known state at or before `limit`, given that the
    // first `common` cached tokens are still wanted. Returns its position.
    int resume(int common, int limit) {
        char* state = session_->gdp_state;
        limit = std::min(limit, common);
        Snapshot* best = nullptr;
        for (Snapshot& snapshot : session_->snapshots) {
            if (snapshot.position > common) snapshot.position = -1;
            if (snapshot.position >= 0 && snapshot.position <= limit && (!best || snapshot.position > best->position)) best = &snapshot;
        }
        if (position() > 0 && position() <= limit) return position();
        if (best) {
            best->used = ++clock_;
            if (gdp_state_bytes_) HIP_CHECK(hipMemcpyAsync(state, best->state, gdp_state_bytes_, hipMemcpyHostToDevice, trunk_.stream));
        } else if (gdp_state_bytes_) {
            HIP_CHECK(hipMemsetAsync(state, 0, gdp_state_bytes_, trunk_.stream));
        }
        session_->cached.resize(best ? best->position : 0);
        return position();
    }
    // Replaces an unused snapshot, or else the one unused for longest.
    void save_snapshot() {
        Snapshot* target = &session_->snapshots[0];
        for (Snapshot& snapshot : session_->snapshots) {
            if (snapshot.position == position()) return;
            auto age = [](const Snapshot& s) { return s.position < 0 ? 0 : s.used; };
            if (age(snapshot) < age(*target)) target = &snapshot;
        }
        if (!target->state && gdp_state_bytes_)
            HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&target->state), gdp_state_bytes_, 0));
        target->position = position();
        target->used = ++clock_;
        if (gdp_state_bytes_) HIP_CHECK(hipMemcpyAsync(target->state, session_->gdp_state, gdp_state_bytes_, hipMemcpyDeviceToHost, trunk_.stream));
    }
    // How many of the next `remaining` tokens one call may take.
    // Tokens on both sides of TOPK attend differently and never share a call.
    int batch_size(int remaining) const {
        int count = std::min(batch_, remaining);
        return position() < TOPK ? std::min(count, TOPK - position()) : count;
    }
    // Runs ids[position()] up to `stop`. The calls overlap, each one block behind
    // the call before it, so that one uses the trunk while another uses the
    // experts. Every stream still runs a block's calls in order, so the results
    // are those of one call after the other. Once `step` returns false, only the
    // calls already begun are finished. Returns the call that ends the prompt.
    std::optional<Part> run_prompt(const std::vector<int>& ids, int stop, const Step& step) {
        struct Call { Lane* lane; Part part; size_t block; };
        std::deque<Call> calls;
        std::optional<Part> last;
        const int prompt = ids.size();
        bool going = true;
        for (size_t begun = 0; !calls.empty() || (going && position() < stop);) {
            if (going && position() < stop && calls.size() < lanes_.size()) {
                const Part part{session_, ids.data() + position(), 0, batch_size(stop - position()), position()};
                Call& call = calls.emplace_back(&lanes_[begun++ % lanes_.size()], part, 0);
                begin_call(*call.lane, {&call.part, 1}, part.count);
            }
            for (Call& call : calls) {
                if (call.block > 0) finish_block(*call.lane, plan_[call.block - 1], call.part.count);
                if (call.block < plan_.size()) start_block(*call.lane, plan_[call.block], {&call.part, 1}, call.part.count, false);
                ++call.block;
            }
            const Call call = calls.front();
            if (call.block <= plan_.size()) continue;
            calls.pop_front();
            const Part& part = call.part;
            const int end = part.position + part.count;
            end_call(*call.lane, part.count, end == prompt ? 1 : 0);
            if (end == prompt) {
                last = part;
                continue;
            }
            if (drafting_) add_draft_rows(*call.lane, 0, part.position, part.count, ids[end]);
            going = step(part.tokens, part.count, -1) && going;
        }
        return last;
    }
    // Runs the generation steps in `parts`, `count` tokens in total, in a single
    // call. Leaves the logits after each token, and what drop_last_token needs
    // for the parts with a draft.
    void run_tokens(std::span<const Part> parts, int count) {
        Lane& lane = lanes_[0];
        begin_call(lane, parts, count);
        for (const BlockPlan& block : plan_) {
            auto started = std::chrono::steady_clock::now();
            start_block(lane, block, parts, count, true);
            finish_block(lane, block, count);
            if (!profile_) continue;
            HIP_CHECK(hipStreamSynchronize(trunk_.stream));
            profile_ms_[block.id] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        }
        end_call(lane, count, count);
    }
    void begin_call(Lane& lane, std::span<const Part> parts, int count) {
        for (const Part& part : parts) part.session->cached.insert(part.session->cached.end(), part.tokens, part.tokens + part.count);
        hipStream_t stream = trunk_.stream;
        HIP_CHECK(hipSetDevice(0));
        if (block_only_) {
            const char* fixture = getenv("STREAMS_INPUT");
            std::vector<float> initial(size_t(count) * H * 3);
            std::ifstream input(fixture, std::ios::binary);
            input.seekg(size_t(parts[0].position) * H * 3 * sizeof(float));
            input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
            if (!input) throw std::runtime_error("invalid per-token STREAMS_INPUT fixture");
            HIP_CHECK(hipMemcpy(lane.streams, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        } else {
            // The lane's previous call has read its rows: it waited for the
            // routes of its MoE blocks, which come after them.
            for (const Part& part : parts) copy_embeddings(part.tokens, part.count, lane.embeddings.get() + size_t(part.row) * H);
            embedding<<<dim3(blocks(H), count), 256, 0, stream>>>(lane.embeddings.get(), lane.streams);
        }
    }
    void end_call(Lane& lane, int count, int picks) {
        last_lane_ = &lane;
        hipStream_t stream = trunk_.stream;
        if (block_only_ || (!picks && !drafting_ && !logits_out_)) return;
        wide_read_norm<<<count, 256, 0, stream>>>(lane.streams, head_read_, head_norm_, head_input_);
        if (!logits_out_) {
            if (picks) compute_logits(head_input_ + (count - picks) * H, 0, picks);
            return;
        }
        for (int t = 0; t < count; ++t) {
            compute_logits(head_input_ + t * H, 0, 1);
            const auto values = read_logits(0);
            std::ofstream file(logits_out_, std::ios::binary | std::ios::app);
            file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        }
    }
    // Computes `count` rows of logits, from `row` on, from as many rows of
    // `hidden` on R9700-0. The host must have waited for the previous ones.
    void compute_logits(const float* hidden, int row, int count) {
        if (head_.size() > 1) {
            for (const HeadShare& share : head_)
                if (share.device) copy_words<<<blocks(count * H), 256, 0, trunk_.stream>>>(hidden, share.input, count * H);
            HIP_CHECK(hipEventRecord(head_input_ready_, trunk_.stream));
        }
        for (const HeadShare& share : head_) {
            HIP_CHECK(hipSetDevice(share.device));
            if (share.device) HIP_CHECK(hipStreamWaitEvent(share.queue->stream, head_input_ready_, 0));
            linear(*share.queue, share.view, count, share.device ? share.input : hidden, share.logits + size_t(row) * share.view.cols);
        }
        HIP_CHECK(hipSetDevice(0));
    }
    std::vector<float> read_logits(int row) {
        std::vector<float> logits(VOCAB);
        for (const HeadShare& share : head_) {
            const size_t cols = share.view.cols;
            HIP_CHECK(hipSetDevice(share.device));
            HIP_CHECK(hipMemcpyAsync(logits.data() + share.first, share.logits + row * cols, cols * sizeof(float), hipMemcpyDeviceToHost,
                                     share.queue->stream));
        }
        for (const HeadShare& share : head_) HIP_CHECK(hipStreamSynchronize(share.queue->stream));
        HIP_CHECK(hipSetDevice(0));
        return logits;
    }
    // Picks a token from one row of logits.
    int next_token(int row, const Sampling& sampling, std::mt19937_64& random) {
        if (block_only_) {
            HIP_CHECK(hipStreamSynchronize(trunk_.stream));
            return 0;
        }
        if (sampling.temperature > 0) return sample(read_logits(row), sampling, random);
        constexpr int GROUP_COLS = VOCAB / ARGMAX_GROUPS;
        for (const HeadShare& share : head_) {
            const int cols = share.view.cols;
            HIP_CHECK(hipSetDevice(share.device));
            argmax<<<cols / GROUP_COLS, 256, 0, share.queue->stream>>>(share.logits + size_t(row) * cols, cols, picks_.get() + share.first / GROUP_COLS);
        }
        for (const HeadShare& share : head_) HIP_CHECK(hipStreamSynchronize(share.queue->stream));
        HIP_CHECK(hipSetDevice(0));
        // Each card counts from its own first column.
        for (const HeadShare& share : head_)
            for (int i = 0; i < share.view.cols / GROUP_COLS; ++i) {
                Pick& pick = picks_[share.first / GROUP_COLS + i];
                if (pick.index >= 0) pick.index += share.first;
            }
        return best_pick(picks_.get(), ARGMAX_GROUPS);
    }
    const bool profile_ = getenv("PROFILE_BLOCKS") != nullptr;
    const char* const logits_out_ = getenv("LOGITS_OUT");
    const char* const dump_gdp_ = getenv("DUMP_GDP");
    const char* const dump_attention_ = getenv("DUMP_ATTENTION_STREAMS");
    const char* const dump_dense_ = getenv("DUMP_DENSE");
    // Tokens per call; the size of every buffer below. The dumps describe a
    // single token.
    const int batch_ = dump_gdp_ || dump_attention_ || dump_dense_ || getenv("DUMP_STREAMS")
        ? 1 : std::clamp(env_int("PREFILL_BATCH", MAX_TOKENS), 1, MAX_TOKENS);
    std::vector<DsaState> dsa_states_;  // the rows of both sessions
    std::vector<GdpState> gdp_states_;  // of the first session
    std::vector<BlockPlan> plan_;
    std::vector<uint8_t> token_table_;
    const uint16_t *head_read_ = nullptr, *head_norm_ = nullptr;
    // The output matrix, cut by columns if the manifest names several cards for
    // it. Each keeps its columns of the logits. The others than R9700-0 use their
    // expert queue, which is idle by then.
    struct HeadShare {
        engine::Exl3View view;
        const Queue* queue;
        float *input, *logits;  // input: nullptr on R9700-0
        int device, first;      // first column
    };
    std::vector<HeadShare> head_;
    hipEvent_t head_input_ready_;
    Queue trunk_;
    // Drafts one token per step if the manifest has the multi-token-prediction
    // layer. DRAFT=0 turns it off.
    bool drafting_ = false;
    // Runs the routed path of every MoE block around the experts: gate, top 10,
    // down, sum, norm and up. The manifest names its device. On R9700-0 it
    // shares the trunk's stream, elsewhere it runs next to the mixer.
    int router_device_ = 0;
    Queue router_;
    std::array<Queue, 3> expert_queues_;
    // Device buffers on R9700-0, shared by all blocks. Those that depend on the
    // token hold one entry per token of the batch.
    float *normed_, *head_input_, *update_;
    static constexpr int ARGMAX_GROUPS = 64;
    HostBuffer<Pick> picks_;
    float *qkv_, *q_norm_, *iq_, *kw_, *ik_, *index_weights_, *scores_, *q_scales_, *attention_, *attention_weights_, *attention_totals_;
    unsigned char* index_q_;
    int *selected_, *topk_counts_, *topk_histogram_;
    uint16_t* topk_offsets_;
    float *gq_, *gk_, *gv_, *decay_, *beta_, *gdp_gate_, *gdp_output_, *gdp_gated_, *debug_mixer_ = nullptr;
    float *ffn_hidden_, *moe_shortcut_;
    // Device buffers on the router's device.
    float *router_input_, *router_logits_, *latent_sum_, *latent_norm_;
    // The product lists of a device: the two weight tables, then the token and
    // the slot (token * ROUTED + route) of each product.
    struct ExpertBuffers {
        char* lists;
        float* hidden;
        std::vector<int> slots;
        std::vector<const engine::Exl3View*> w1, w2;
    };
    std::array<ExpertBuffers, 3> expert_buffers_;
    // What a call keeps while others run: its streams and whatever start_block
    // leaves for finish_block. Everything else is free again within one of them.
    //
    // This is how the devices exchange data, in the order of a block. Each
    // stream waits for the event before it reads:
    //   trunk    shortcut         shortcut_ready
    //   router   (none)           routing, shortly before the ids: wakes Strix Halo
    //   router   ids              routed (the host waits)
    //   router   latents          latents_ready
    //   experts  outputs by slot  experts_done, by device
    //   router   up               summed
    // The chain runs through every stream, so nothing uses a block's data any
    // more when the same call's next block overwrites it. The vectors are BF16
    // words. Those between the trunk and the router are on R9700-0, and the
    // router reaches them over the link, so that the trunk never waits for one.
    // The others are in host memory, as Strix Halo uses them too. In prefill
    // the expert outputs are collected in the router's memory: the R9700s write
    // there, and the router copies what Strix Halo wrote to host memory.
    struct Lane {
        float *streams, *shared;  // on R9700-0
        uint16_t *shortcut, *up;  // on R9700-0
        float* route_weights;     // on the router's device
        uint16_t* collected;      // on the router's device
        HostBuffer<uint16_t> embeddings, draft_embeddings;  // rows of the token table
        HostBuffer<uint16_t> latents, expert_outputs;
        HostBuffer<int> route_ids;
        std::array<HostBuffer<char>, 3> expert_lists;
        hipEvent_t shortcut_ready, routing, routed, latents_ready, summed;
        std::array<hipEvent_t, 3> experts_done;
    };
    static constexpr int MAX_LANES = 4;
    std::vector<Lane> lanes_;
    Lane* last_lane_ = nullptr;  // of the call that ended last

    static std::string draft_expert_name(int expert) { return "mtp_layers.0.experts." + std::to_string(expert) + "."; }
    void projection(const std::string& prefix, int device = 0) {
        for (const char* suffix : {".trellis", ".suh", ".svh"}) devices_[device]->load(source_, prefix + suffix);
    }
    void load() {
        auto& r0 = *devices_[0];
        if (!block_only_) {
            token_table_ = source_.read(TOKEN_TABLE);
            // Every call reads it, so it must not be swapped out.
            if (mlock(token_table_.data(), token_table_.size())) std::cerr << "cannot lock the token table in memory\n";
            for (const char* name : {"norm.weight", "wide_residual_readout.read_logit"}) r0.load(source_, name);
            for (int card = 0; card < source_.at("output.trellis").cards; ++card) projection("output", card);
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
                    router_device_ = source_.at(f + "gate.weight").device;
                    for (const char* name : {"shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit"}) r0.load(source_, f + name);
                    for (const char* name : {"gate.weight", "router_biases", "routed_expert_norm.weight"})
                        devices_[router_device_]->load(source_, f + name);
                    projection(f + "routed_expert_down_proj", router_device_); projection(f + "routed_expert_up_proj", router_device_);
                    projection(f + "shared_experts.w1"); projection(f + "shared_experts.w2");
                    for (int expert = 0; expert < 512; ++expert) {
                        std::string prefix = f + "experts." + std::to_string(expert) + ".";
                        int owner = source_.at(prefix + "w1.trellis").device;
                        projection(prefix + "w1", owner); projection(prefix + "w2", owner);
                    }
                }
            }
            std::cout << "loaded block " << b.id << " " << b.mixer << " " << b.ffn_type << "\n";
        }
        if (!drafting_) return;
        for (const char* name : {"mtp_linear.weight", "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight"}) r0.load(source_, name);
        for (const char* name : {"attention_norm.weight", "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
             "attention.wo.weight", "ffn_norm.weight", "gate.weight", "router_biases", "routed_expert_down_proj.weight",
             "routed_expert_up_proj.weight", "routed_expert_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight"})
            r0.load(source_, std::string("mtp_layers.0.") + name);
        for (int expert = 0; expert < 512; ++expert) {
            const std::string prefix = draft_expert_name(expert);
            if (!source_.contains(prefix + "w1.trellis")) continue;
            projection(prefix + "w1"); projection(prefix + "w2");
        }
    }
    void allocate_state() {
        auto& r0 = *devices_[0];
        const int T = batch_, products = T * ROUTED, slice_products = std::min(products, EXPERT_SLICE);
        const int linear_tokens = std::min(T, LINEAR_TOKENS);
        const size_t list_bytes = 2 * align8(engine::exl3_table_bytes(products)) + 2 * products * sizeof(int);
        auto queue = [](FullDevice& d, const char* name, hipStream_t stream, int rows, int cols) {
            return Queue{stream, {d.buffer(std::string(name) + "_rotated", rows), d.buffer(std::string(name) + "_partial", cols), rows, cols}};
        };
        const int picks = (drafting_ ? PICKS : 1) * sessions_.size();
        for (int i = 0; i < 3; ++i) {
            FullDevice& d = *devices_[i];
            const int expert_rows = slice_products * MOE_INTERMEDIATE;
            expert_queues_[i] = queue(d, "expert", d.experts, expert_rows, std::max(expert_rows, picks * VOCAB));
            ExpertBuffers& buffer = expert_buffers_[i];
            buffer.lists = reinterpret_cast<char*>(d.buffer("expert_lists", list_bytes / sizeof(float)));
            buffer.hidden = d.buffer("expert_hidden", slice_products * MOE_INTERMEDIATE);
        }
        // One dense FFN slice, the logits, or the drafter's experts.
        const int trunk_rows = std::max(linear_tokens * DENSE_INTERMEDIATE, ROUTED * MOE_INTERMEDIATE);
        trunk_ = queue(r0, "trunk", r0.compute, trunk_rows, std::max(trunk_rows, picks * VOCAB));
        FullDevice& router = *devices_[router_device_];
        for (int device : {0, 1}) {
            HIP_CHECK(hipSetDevice(device));
            HIP_CHECK(hipDeviceEnablePeerAccess(1 - device, 0));
        }
        router_ = router_device_ == 0 ? trunk_ : queue(router, "router", router.compute, linear_tokens * H, linear_tokens * H);
        router_input_ = router.buffer("router_input", T * H);
        router_logits_ = router.buffer("router_logits", T * 512);
        latent_sum_ = router.buffer("latent_sum", T * LATENT);
        latent_norm_ = router.buffer("latent_norm", T * LATENT);
        // The profile and the route log describe one call at a time.
        lanes_.resize(batch_ == 1 || profile_ || getenv("ROUTES_OUT") ? 1 : std::clamp(env_int("PREFILL_LANES", 2), 1, MAX_LANES));
        for (size_t i = 0; i < lanes_.size(); ++i) {
            Lane& lane = lanes_[i];
            const std::string name = "lane" + std::to_string(i);
            lane.streams = r0.buffer(name + "_streams", T * H * 3);
            lane.shared = r0.buffer(name + "_shared", T * H);
            lane.route_weights = router.buffer(name + "_route_weights", products);
            lane.collected = reinterpret_cast<uint16_t*>(router.buffer(name + "_collected", products * LATENT / 2));
            lane.shortcut = reinterpret_cast<uint16_t*>(r0.buffer(name + "_shortcut", T * H / 2));
            lane.latents = host_buffer<uint16_t>(T * LATENT);
            lane.expert_outputs = host_buffer<uint16_t>(products * LATENT);
            lane.up = reinterpret_cast<uint16_t*>(r0.buffer(name + "_up", T * H / 2));
            lane.route_ids = host_buffer<int>(products);
            lane.embeddings = host_buffer<uint16_t>(size_t(T) * H);
            if (drafting_) lane.draft_embeddings = host_buffer<uint16_t>(size_t(T) * H);
            for (int device = 0; device < 3; ++device) {
                lane.expert_lists[device] = host_buffer<char>(list_bytes);
                HIP_CHECK(hipSetDevice(device));
                lane.experts_done[device] = event();
            }
            HIP_CHECK(hipSetDevice(router_device_));
            lane.routing = event();
            lane.routed = event();
            lane.latents_ready = event();
            lane.summed = event();
            HIP_CHECK(hipSetDevice(0));
            lane.shortcut_ready = event();
        }
        normed_ = r0.buffer("normed", T * H);
        update_ = r0.buffer("mixer_update", T * H);
        head_input_ = r0.buffer("head_input", T * H);
        const int cards = block_only_ ? 0 : source_.at("output.trellis").cards;
        for (int card = 0; card < cards; ++card) {
            FullDevice& d = *devices_[card];
            const int cols = VOCAB / cards;
            head_.push_back({projection_view(d, "output", H, cols), card ? &expert_queues_[card] : &trunk_,
                             card ? d.buffer("head_input", picks * H) : nullptr, d.buffer("logits", picks * cols), card, card * cols});
        }
        HIP_CHECK(hipSetDevice(0));
        head_input_ready_ = event();
        picks_ = host_buffer<Pick>(ARGMAX_GROUPS);
        qkv_ = r0.buffer("qkv", T * (Q + 2 * KV));
        selected_ = reinterpret_cast<int*>(r0.buffer("selected", T * TOPK));
        q_norm_ = r0.buffer("q_norm", T * H);
        iq_ = r0.buffer("iq", T * INDEX_Q);
        kw_ = r0.buffer("kw", T * INDEX_DIM);
        ik_ = r0.buffer("ik", T * INDEX_DIM);
        index_weights_ = r0.buffer("index_weights", T * INDEX_HEADS);
        constexpr size_t GDP_STATE = (5120 + 15360 + 7680) * 4 + 40 * 64 * 128;
        const size_t gdp_state = std::count_if(blocks_.begin(), blocks_.end(), [](const Block& b) { return b.mixer == "gdp"; }) * GDP_STATE;
        gdp_state_bytes_ = gdp_state * sizeof(float);
        // A generation step scores at most PICKS tokens at once. The states before
        // its drafts are in the rows behind them, which only prompts use.
        const size_t step_scores = size_t(PICKS) * max_seq_;
        scores_ = r0.buffer("scores", std::max(size_t(std::min(T, SCORE_TOKENS)) * max_seq_,
                                               drafting_ ? step_scores + sessions_.size() * gdp_state : 0));
        topk_offsets_ = reinterpret_cast<uint16_t*>(r0.buffer("topk_offsets", (size_t(std::min(T, SCORE_TOKENS)) * max_seq_ + 1) / 2));
        topk_counts_ = reinterpret_cast<int*>(r0.buffer("topk_counts", std::min(T, SCORE_TOKENS) * (max_seq_ / TOPK_TILE + 1)));
        topk_histogram_ = reinterpret_cast<int*>(r0.buffer("topk_histogram", std::min(T, SCORE_TOKENS) * TOPK_BINS));
        HIP_CHECK(hipMemset(topk_histogram_, 0, size_t(std::min(T, SCORE_TOKENS)) * TOPK_BINS * sizeof(int)));
        index_q_ = reinterpret_cast<unsigned char*>(r0.buffer("index_q", T * INDEX_Q / 4));
        q_scales_ = r0.buffer("q_scales", T * INDEX_HEADS);
        attention_ = r0.buffer("attention", T * Q);
        attention_weights_ = r0.buffer("attention_weights", size_t(std::min(T, ATTENTION_TOKENS)) * HEADS * TOPK);
        attention_totals_ = r0.buffer("attention_totals", std::min(T, ATTENTION_TOKENS) * HEADS);
        gq_ = r0.buffer("gq", T * 5120);
        gk_ = r0.buffer("gk", T * 15360);
        gv_ = r0.buffer("gv", T * 7680);
        decay_ = r0.buffer("decay", T * 40);
        beta_ = r0.buffer("beta", T * 120);
        gdp_gate_ = r0.buffer("gdp_gate", T * 2560);
        gdp_output_ = r0.buffer("gdp_output", T * 2560);
        gdp_gated_ = r0.buffer("gdp_gated", std::max(T, 1024) * 2560);  // Also working memory of the GDP kernels.
        if (dump_gdp_) debug_mixer_ = r0.buffer("debug_mixer_store", H);
        ffn_hidden_ = r0.buffer("ffn_hidden", linear_tokens * DENSE_INTERMEDIATE);
        moe_shortcut_ = r0.buffer("moe_shortcut", T * H);
        HIP_CHECK(hipMemset(lanes_[0].streams, 0, H * 3 * sizeof(float)));
        if (block_only_) {
            const char* fixture = getenv("STREAMS_INPUT");
            if (!fixture) throw std::runtime_error("ONLY_BLOCK requires STREAMS_INPUT");
            std::vector<float> initial(H * 3);
            std::ifstream input(fixture, std::ios::binary);
            input.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float));
            if (!input) throw std::runtime_error("invalid STREAMS_INPUT fixture");
            HIP_CHECK(hipMemcpy(lanes_[0].streams, initial.data(), initial.size() * sizeof(float), hipMemcpyHostToDevice));
        }
        // One allocation, so that a snapshot is a single copy.
        HIP_CHECK(hipSetDevice(0));
        if (gdp_state_bytes_) HIP_CHECK(hipMalloc(&gdp_state_, gdp_state_bytes_ * sessions_.size()));
        for (size_t i = 0; i < sessions_.size(); ++i) {
            sessions_[i].index = i;
            sessions_[i].gdp_state = gdp_state_ + i * gdp_state_bytes_;
            if (drafting_) sessions_[i].before_draft = reinterpret_cast<char*>(scores_ + step_scores + i * gdp_state);
        }
        for (const Block& b : blocks_) {
            if (b.mixer == "dsa") {
                DsaState state;
                HIP_CHECK(hipMalloc(&state.kv, size_t(max_seq_) * 512));
                HIP_CHECK(hipMalloc(&state.index_k, size_t(max_seq_) * 128));
                HIP_CHECK(hipMalloc(&state.kv_scales, max_seq_ * 4 * sizeof(float)));
                HIP_CHECK(hipMalloc(&state.index_scales, max_seq_ * sizeof(float)));
                dsa_states_.push_back(state);
            } else {
                float* state = reinterpret_cast<float*>(gdp_state_) + gdp_states_.size() * GDP_STATE;
                gdp_states_.push_back({state, state + 5120 * 4, state + (5120 + 15360) * 4, state + (5120 + 15360 + 7680) * 4});
            }
        }
    }
    void build_drafter() {
        FullDevice& r0 = *devices_[0];
        const int T = batch_;
        Drafter d{};
        const std::string layer = "mtp_layers.0.";
        d.linear = r0.weight("mtp_linear.weight");
        d.norm_e = r0.weight("mtp_norm_e.weight");
        d.norm_h = r0.weight("mtp_norm_h.weight");
        d.norm = r0.weight("mtp_norm.weight");
        d.attention_norm = r0.weight(layer + "attention_norm.weight");
        d.wq = r0.weight(layer + "attention.wq.weight");
        d.wk = r0.weight(layer + "attention.wk.weight");
        d.wv = r0.weight(layer + "attention.wv.weight");
        d.wo = r0.weight(layer + "attention.wo.weight");
        d.ffn_norm = r0.weight(layer + "ffn_norm.weight");
        d.gate = r0.weight(layer + "gate.weight");
        d.down = r0.weight(layer + "routed_expert_down_proj.weight");
        d.up = r0.weight(layer + "routed_expert_up_proj.weight");
        d.expert_norm = r0.weight(layer + "routed_expert_norm.weight");
        d.w1 = r0.weight(layer + "shared_experts.w1.weight");
        d.w2 = r0.weight(layer + "shared_experts.w2.weight");
        // The manifest may leave out rarely used experts; they are never routed to.
        std::vector<float> biases = download(r0.f32weight(layer + "router_biases"), 512);
        std::vector<DraftExpert> experts(512);
        DraftExpert shape{};
        for (int expert = 0; expert < 512; ++expert) {
            const std::string prefix = draft_expert_name(expert);
            if (!source_.contains(prefix + "w1.trellis")) {
                biases[expert] = -INFINITY;
                continue;
            }
            shape = experts[expert] = {projection_view(r0, prefix + "w1", LATENT, MOE_INTERMEDIATE),
                                       projection_view(r0, prefix + "w2", MOE_INTERMEDIATE, LATENT)};
        }
        auto upload = [&](const char* name, const auto& values) {
            const size_t bytes = values.size() * sizeof(values[0]);
            float* target = r0.buffer(name, bytes / sizeof(float));
            HIP_CHECK(hipMemcpy(target, values.data(), bytes, hipMemcpyHostToDevice));
            return target;
        };
        d.biases = upload("draft_biases", biases);
        d.experts = reinterpret_cast<const DraftExpert*>(upload("draft_experts", experts));
        // Each route is one product with its own weights. The pointers that this
        // writes are only placeholders for those of choose_experts.
        const size_t table_bytes = engine::exl3_table_bytes(ROUTED);
        std::vector<char> tables(2 * table_bytes);
        d.tables = reinterpret_cast<char*>(r0.buffer("draft_tables", tables.size() / sizeof(float)));
        auto table = [&](const engine::Exl3View& view, size_t offset) {
            std::array<engine::Exl3View, ROUTED> views;
            std::array<const engine::Exl3View*, ROUTED> pointers;
            for (int i = 0; i < ROUTED; ++i) {
                views[i] = view;
                views[i].trellis += i;  // Different, so that no two products share a launch.
                pointers[i] = &views[i];
            }
            return engine::exl3_table(pointers.data(), ROUTED, false, tables.data() + offset, d.tables + offset);
        };
        d.w1_products = table(shape.w1, 0);
        d.w2_products = table(shape.w2, table_bytes);
        HIP_CHECK(hipMemcpy(d.tables, tables.data(), tables.size(), hipMemcpyHostToDevice));
        d.first_input = reinterpret_cast<const int*>(upload("draft_first_input", std::vector<int>(ROUTED)));
        d.cached = std::min(max_seq_, Drafter::MAX_CACHED);
        d.kv = reinterpret_cast<unsigned char*>(r0.buffer("draft_kv", sessions_.size() * d.cached * (512 / sizeof(float))));
        d.kv_scales = r0.buffer("draft_kv_scales", sessions_.size() * d.cached * 4);
        d.input = r0.buffer("draft_input", T * 2 * H);
        d.x = r0.buffer("draft_x", T * H);
        d.normed = r0.buffer("draft_normed", T * H);
        d.keys_values = r0.buffer("draft_keys_values", T * 2 * KV);
        d.query = r0.buffer("draft_query", Q);
        d.attention = r0.buffer("draft_attention", Q);
        d.update = r0.buffer("draft_update", H);
        d.router_logits = r0.buffer("draft_router_logits", 512);
        d.weights = r0.buffer("draft_weights", ROUTED);
        d.latent = r0.buffer("draft_latent", LATENT);
        d.expert_hidden = r0.buffer("draft_expert_hidden", ROUTED * MOE_INTERMEDIATE);
        d.expert_outputs = r0.buffer("draft_expert_outputs", ROUTED * LATENT);
        d.sum = r0.buffer("draft_sum", LATENT);
        d.shared_hidden = r0.buffer("draft_shared_hidden", MOE_INTERMEDIATE);
        d.shared = r0.buffer("draft_shared", H);
        d.ids = reinterpret_cast<int*>(r0.buffer("draft_ids", ROUTED));
        d.attended = reinterpret_cast<int*>(r0.buffer("draft_attended", TOPK));
        for (Session& session : sessions_) {
            session.drafter = d;
            session.drafter.kv += size_t(session.index) * d.cached * 512;
            session.drafter.kv_scales += size_t(session.index) * d.cached * 4;
        }
    }
    void build_plan() {
        const FullDevice& r0 = *devices_[0];
        if (!block_only_) {
            head_read_ = r0.weight("wide_residual_readout.read_logit");
            head_norm_ = r0.weight("norm.weight");
        }
        auto connection = [&](const std::string& layer, const std::string& kind) {
            std::string name = layer + kind + "_connection.";
            return Connection{r0.weight(name + "reader.read_logit"), r0.weight(layer + kind + "_norm.weight"),
                              r0.weight(name + "writer.write_logit"), r0.weight(name + "writer.discount.retention_logit")};
        };
        size_t dsa = 0, gdp = 0;
        plan_.reserve(blocks_.size());
        for (const Block& b : blocks_) {
            BlockPlan& p = plan_.emplace_back();
            std::string layer = "layers." + std::to_string(b.attention) + ".";
            std::string a = layer + "attention.";
            p.id = b.id;
            p.layer = b.attention;
            p.dsa = b.mixer == "dsa";
            p.indexer = b.indexer;
            p.moe = b.ffn_type == "moe";
            p.dense = b.ffn_type == "dense";
            p.attention = connection(layer, "attention");
            if (p.dsa) {
                p.dsa_state = dsa_states_[dsa++];
                p.wq = projection_view(r0, a + "wq", H, Q);
                p.wk = projection_view(r0, a + "wk", H, KV);
                p.wv = projection_view(r0, a + "wv", H, KV);
                p.wo = projection_view(r0, a + "wo", Q, H);
                if (p.indexer) {
                    p.index_wq = projection_view(r0, a + "indexer.wq_b", H, INDEX_Q);
                    p.index_wk = r0.weight(a + "indexer.wk.weight");
                    p.index_weights = r0.weight(a + "indexer.weights_proj.weight");
                    p.index_q_norm = r0.weight(a + "indexer.q_input_norm.weight");
                    p.index_q_bias = r0.weight(a + "indexer.q_input_norm.bias");
                    p.index_k_norm = r0.weight(a + "indexer.k_norm.weight");
                    p.index_k_bias = r0.weight(a + "indexer.k_norm.bias");
                }
            } else {
                p.gdp_state = gdp_states_[gdp++];
                p.wq = projection_view(r0, a + "wq", H, 5120);
                p.wk = projection_view(r0, a + "wk", H, 15360);
                p.wv = projection_view(r0, a + "wv", H, 7680);
                p.wo = projection_view(r0, a + "wo", 2560, H);
                p.wo_gate = projection_view(r0, a + "wo_gate", H, 2560);
                p.w_decay = r0.weight(a + "w_decay.weight");
                p.w_beta = r0.weight(a + "w_beta.weight");
                p.q_conv = r0.weight(a + "q_conv1d.weight");
                p.k_conv = r0.weight(a + "k_conv1d.weight");
                p.v_conv = r0.weight(a + "v_conv1d.weight");
                p.a_log = r0.weight(a + "decay.A_log");
                p.dt_bias = r0.weight(a + "decay.dt_bias");
                p.o_norm = r0.weight(a + "o_norm.weight");
            }
            if (p.dense) {
                std::string f = "layers." + std::to_string(b.ffn) + ".";
                p.ffn = connection(f, "ffn");
                p.w1 = projection_view(r0, f + "ffn.ffn.w1", H, DENSE_INTERMEDIATE);
                p.w2 = projection_view(r0, f + "ffn.ffn.w2", DENSE_INTERMEDIATE, H);
            } else if (p.moe) {
                p.ffn = connection(layer, "ffn");
                p.w1 = projection_view(r0, layer + "shared_experts.w1", H, MOE_INTERMEDIATE);
                p.w2 = projection_view(r0, layer + "shared_experts.w2", MOE_INTERMEDIATE, H);
                p.moe_read = r0.weight(layer + "shortcut_moe_reader.read_logit");
                p.moe_norm = r0.weight(layer + "shortcut_moe_pre_norm.weight");
                const FullDevice& router = *devices_[router_device_];
                p.gate = router.weight(layer + "gate.weight");
                p.router_biases = router.f32weight(layer + "router_biases");
                p.expert_norm = router.weight(layer + "routed_expert_norm.weight");
                p.down = projection_view(router, layer + "routed_expert_down_proj", H, LATENT);
                p.up = projection_view(router, layer + "routed_expert_up_proj", LATENT, H);
                p.experts.reserve(512);
                for (int expert = 0; expert < 512; ++expert) {
                    std::string prefix = layer + "experts." + std::to_string(expert) + ".";
                    int owner = source_.at(prefix + "w1.trellis").device;
                    p.experts.push_back({owner, projection_view(*devices_[owner], prefix + "w1", LATENT, MOE_INTERMEDIATE),
                                         projection_view(*devices_[owner], prefix + "w2", MOE_INTERMEDIATE, LATENT)});
                }
            }
        }
    }
    // Launches the routed experts that `device` owns and makes the router wait for them.
    void launch_experts(Lane& lane, int device, const BlockPlan& p, int tokens) {
        const int* route_ids = lane.route_ids.get();
        ExpertBuffers& buffer = expert_buffers_[device];
        std::vector<int>& slots = buffer.slots;
        slots.clear();
        for (int slot = 0; slot < tokens * ROUTED; ++slot)
            if (p.experts[route_ids[slot]].device == device) slots.push_back(slot);
        const int products = slots.size();
        if (products == 0) return;
        // Products of one expert must be adjacent to share its weights.
        std::sort(slots.begin(), slots.end(), [&](int a, int b) {
            return route_ids[a] != route_ids[b] ? route_ids[a] < route_ids[b] : a < b;
        });
        const bool matrix = tokens >= engine::MATRIX_VECTORS;
        const bool copy = matrix && device == 2;
        uint16_t* outputs = matrix && !copy ? lane.collected : lane.expert_outputs.get();
        HIP_CHECK(hipSetDevice(device));
        const Queue& queue = expert_queues_[device];
        size_t offset = 0;  // Each slice has its own part of the lists.
        for (int begin = 0; begin < products;) {
            int end = std::min(begin + EXPERT_SLICE, products);
            // Back to the start of an expert, unless it fills the whole slice.
            if (end < products) {
                int start = end;
                while (start > begin && route_ids[slots[start - 1]] == route_ids[slots[end]]) --start;
                if (start > begin) end = start;
            }
            const int count = end - begin;
            const size_t table_bytes = align8(engine::exl3_table_bytes(count)), index_offset = 2 * table_bytes;
            char* host = lane.expert_lists[device].get() + offset;
            char* device_lists = buffer.lists + offset;
            int* index = reinterpret_cast<int*>(host + index_offset);
            buffer.w1.clear();
            buffer.w2.clear();
            for (int i = 0; i < count; ++i) {
                const Expert& expert = p.experts[route_ids[slots[begin + i]]];
                buffer.w1.push_back(&expert.w1);
                buffer.w2.push_back(&expert.w2);
                index[i] = slots[begin + i] / ROUTED;
                index[count + i] = slots[begin + i];
            }
            auto w1 = engine::exl3_table(buffer.w1.data(), count, matrix, host, device_lists);
            auto w2 = engine::exl3_table(buffer.w2.data(), count, matrix, host + table_bytes, device_lists + table_bytes);
            const int words = int(index_offset / sizeof(int)) + 2 * count;
            const int* device_index = reinterpret_cast<const int*>(device_lists + index_offset);
            copy_words<<<blocks(words), 256, 0, queue.stream>>>(host, device_lists, words);
            if (begin == 0) HIP_CHECK(hipStreamWaitEvent(queue.stream, lane.latents_ready, 0));
            engine::exl3_matmul(w1, lane.latents.get(), device_index, buffer.hidden, nullptr, queue.stream, queue.scratch, engine::Exl3Output::Activated);
            engine::exl3_matmul(w2, buffer.hidden, nullptr, outputs, device_index + count, queue.stream, queue.scratch, engine::Exl3Output::Bf16);
            if (copy) {  // Slice by slice, while the next one is computed.
                HIP_CHECK(hipEventRecord(lane.experts_done[device], queue.stream));
                HIP_CHECK(hipSetDevice(router_device_));
                HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.experts_done[device], 0));
                copy_rows<<<dim3(blocks(LATENT / 2), count), 256, 0, router_.stream>>>(outputs, lane.collected, index + count, LATENT);
                HIP_CHECK(hipSetDevice(device));
            }
            offset += index_offset + 2 * count * sizeof(int);
            begin = end;
        }
        if (copy) return;
        HIP_CHECK(hipEventRecord(lane.experts_done[device], queue.stream));
        HIP_CHECK(hipSetDevice(router_device_));
        HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.experts_done[device], 0));
    }
    // Launches a block up to the point where the host needs its routes. `tokens`
    // is the sum of all parts. With `drafts`, the second token of a part is one,
    // and the state before it is kept.
    void start_block(Lane& lane, const BlockPlan& p, std::span<const Part> parts, int tokens, bool drafts) {
        hipStream_t stream = trunk_.stream;
        // The router's input comes first: the block usually waits for its experts.
        if (p.moe) {
            wide_read_norm<<<tokens, 256, 0, stream>>>(lane.streams, p.moe_read, p.moe_norm, moe_shortcut_);
            if (router_device_ != 0) {
                pack_bf16<<<blocks(tokens * H / 2), 256, 0, stream>>>(moe_shortcut_, lane.shortcut, tokens * H);
                HIP_CHECK(hipEventRecord(lane.shortcut_ready, stream));
            }
        }
        wide_read_norm<<<tokens, 256, 0, stream>>>(lane.streams, p.attention.read, p.attention.norm, normed_);
        if (p.moe) {
            const float* input = moe_shortcut_;
            if (router_device_ != 0) {
                HIP_CHECK(hipSetDevice(router_device_));
                HIP_CHECK(hipStreamWaitEvent(router_.stream, lane.shortcut_ready, 0));
                // The gate reads its input 512 times, too often for the link.
                unpack_bf16<<<blocks(tokens * H / 2), 256, 0, router_.stream>>>(lane.shortcut, router_input_, tokens * H);
                input = router_input_;
            }
            // An idle queue takes a while to start again. An empty kernel wakes
            // Strix Halo's just before its experts are known. In prefill the
            // queue is busy, and waiting here would hold up another call.
            const bool wake = tokens < engine::MATRIX_VECTORS;
            if (wake) HIP_CHECK(hipEventRecord(lane.routing, router_.stream));
            dense(router_.stream, tokens, p.gate, input, router_logits_, 512);
            route_top10_fast<<<tokens, 32, 0, router_.stream>>>(router_logits_, p.router_biases, lane.route_ids.get(), lane.route_weights);
            // The host prepares the experts while the router computes their input.
            HIP_CHECK(hipEventRecord(lane.routed, router_.stream));
            linear(router_, p.down, tokens, input, lane.latents.get());
            // The rest of the block up to the expert sum is launched before the
            // host waits for the routes, so that the trunk never runs dry.
            HIP_CHECK(hipEventRecord(lane.latents_ready, router_.stream));
            if (wake) {
                hipStream_t experts = expert_queues_[2].stream;
                HIP_CHECK(hipSetDevice(2));
                HIP_CHECK(hipStreamWaitEvent(experts, lane.routing, 0));
                nothing<<<1, 32, 0, experts>>>();
            }
            HIP_CHECK(hipSetDevice(0));
        }
        if (p.dsa) {
            float* keys_values = qkv_ + tokens * Q;
            linear(trunk_, p.wq, tokens, normed_, qkv_);
            if (tokens <= LINEAR_TOKENS) {
                const engine::Exl3View kv[] = {p.wk, p.wv};
                engine::exl3_matmul(kv, 2, tokens, normed_, tokens, keys_values, stream, trunk_.scratch, engine::Exl3Output::Bf16);
            } else {
                linear(trunk_, p.wk, tokens, normed_, keys_values);
                linear(trunk_, p.wv, tokens, normed_, keys_values + tokens * KV);
            }
            // Every position stores its index key; scoring only matters once
            // there are more positions than attention can take.
            dense(stream, tokens, p.index_wk, normed_, kw_, INDEX_DIM);
            layer_norm<<<tokens, 256, 0, stream>>>(kw_, p.index_k_norm, p.index_k_bias, ik_, INDEX_DIM);
            auto selects = [](const Part& part) { return part.position + 1 > TOPK; };
            if (std::any_of(parts.begin(), parts.end(), selects)) {
                layer_norm<<<tokens, 256, 0, stream>>>(normed_, p.index_q_norm, p.index_q_bias, q_norm_, H);
                linear(trunk_, p.index_wq, tokens, q_norm_, iq_);
                dense(stream, tokens, p.index_weights, normed_, index_weights_, INDEX_HEADS);
                cache_index_q<<<tokens * INDEX_HEADS, 32, 0, stream>>>(iq_, index_q_, q_scales_);
            }
            for (const Part& part : parts) attend_cached(p.dsa_state, part, tokens, keys_values, selects(part));
            linear(trunk_, p.wo, tokens, attention_, update_);
        } else {
            const engine::Exl3Fan fans[] = {{p.wq, gq_}, {p.wk, gk_}, {p.wv, gv_}, {p.wo_gate, gdp_gate_}};
            if (tokens < engine::MATRIX_VECTORS)
                engine::exl3_fan_out(fans, tokens, normed_, stream, trunk_.scratch, engine::Exl3Output::Bf16);
            else
                for (const engine::Exl3Fan& fan : fans) linear(trunk_, fan.view, tokens, normed_, fan.y);
            dense(stream, tokens, p.w_decay, normed_, decay_, 40);
            dense(stream, tokens, p.w_beta, normed_, beta_, 120);
            for (const Part& part : parts) {
                const Session& s = *part.session;
                const size_t own = s.index * (gdp_state_bytes_ / sizeof(float)), row = part.row;
                const GdpState& state = p.gdp_state;
                const ptrdiff_t checkpoint =
                    drafts && part.count > 1 ? reinterpret_cast<float*>(s.before_draft) - reinterpret_cast<float*>(s.gdp_state) : 0;
                nemochonk_gdp_tokens(stream, part.count, gq_ + row * 5120, gk_ + row * 15360, gv_ + row * 7680, decay_ + row * 40,
                                     beta_ + row * 120, gdp_gate_ + row * 2560, p.q_conv, p.k_conv, p.v_conv, p.a_log, p.dt_bias,
                                     p.o_norm, state.q_conv + own, state.k_conv + own, state.v_conv + own, state.recurrent + own,
                                     gdp_output_ + row * 2560, gdp_gated_ + row * 2560, checkpoint);
            }
            linear(trunk_, p.wo, tokens, gdp_gated_, update_);
            if (dump_gdp_) HIP_CHECK(hipMemcpyAsync(debug_mixer_, update_, H * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        wide_write<<<dim3(blocks(H * 3), tokens), 256, 0, stream>>>(lane.streams, update_, p.attention.write, p.attention.retention);
        if (dump_attention_) {
            HIP_CHECK(hipStreamSynchronize(stream));
            auto values = download(lane.streams, H * 3);
            std::ofstream file(dump_attention_, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        }
        if (!p.dense && !p.moe) return;
        wide_read_norm<<<tokens, 256, 0, stream>>>(lane.streams, p.ffn.read, p.ffn.norm, normed_);
        if (p.dense) {
            feed_forward(trunk_, p.w1, p.w2, tokens, normed_, ffn_hidden_, update_);
            if (dump_dense_) {
                HIP_CHECK(hipStreamSynchronize(stream));
                auto values = download(update_, H);
                std::ofstream file(dump_dense_, std::ios::binary);
                file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
            }
            wide_write<<<dim3(blocks(H * 3), tokens), 256, 0, stream>>>(lane.streams, update_, p.ffn.write, p.ffn.retention);
        } else {
            feed_forward(trunk_, p.w1, p.w2, tokens, normed_, ffn_hidden_, lane.shared);
        }
    }
    // Caches the keys and values of one part of a call with `tokens` rows and
    // launches its attention, with `select` over the TOPK best positions only.
    void attend_cached(DsaState state, const Part& part, int tokens, const float* keys_values, bool select) {
        hipStream_t stream = trunk_.stream;
        const size_t base = part.session->base, row = part.row;
        const int count = part.count, position = part.position;
        state.kv += base * 512;
        state.index_k += base * 128;
        state.kv_scales += base * 4;
        state.index_scales += base;
        cache_kv<<<dim3(count, 2), 256, 0, stream>>>(keys_values + row * KV, tokens, state.kv, state.kv_scales, position, max_seq_);
        cache_index_k<<<count, 32, 0, stream>>>(ik_ + row * INDEX_DIM, state.index_k + position * 128, state.index_scales + position);
        // Positions the first token attends to; each later token has one more.
        const int first_total = position + 1, last_total = position + count;
        int* selected = select ? selected_ + row * TOPK : nullptr;
        for (int offset = 0; select && offset < count; offset += SCORE_TOKENS) {
            const int slice = std::min(SCORE_TOKENS, count - offset);
            const size_t first = row + offset;
            index_scores_matrix<<<dim3(blocks(last_total), (slice + 7) / 8), 256, 0, stream>>>(
                index_q_ + first * INDEX_Q, q_scales_ + first * INDEX_HEADS, index_weights_ + first * INDEX_HEADS,
                state.index_k, state.index_scales, scores_, last_total, slice);
            const int tiles = last_total > TOPK_ALONE ? (last_total + TOPK_TILE - 1) / TOPK_TILE : 0;
            if (tiles) {
                topk_histogram<<<dim3(tiles, slice), 256, 0, stream>>>(scores_, last_total, first_total + offset, topk_histogram_);
                topk_candidates<<<dim3(tiles, slice), 256, 0, stream>>>(scores_, last_total, first_total + offset, TOPK,
                                                                       topk_histogram_, topk_offsets_, topk_counts_);
            }
            select_topk<<<slice, 256, 0, stream>>>(scores_, last_total, first_total + offset, TOPK, selected + offset * TOPK,
                                                   tiles, topk_offsets_, topk_counts_, topk_histogram_);
        }
        const float* query = qkv_ + row * Q;
        float* output = attention_ + row * Q;
        const int rows = select ? TOPK : first_total;
        if (count >= engine::MATRIX_VECTORS)
            attend(stream, count, query, state.kv, state.kv_scales, selected, rows, attention_weights_, attention_totals_, output);
        else
            sparse_attention_rows<<<dim3(32, count), 256, 0, stream>>>(query, state.kv, state.kv_scales, selected, rows, output);
    }
    // Launches the rest of the block that start_block began: the routed experts.
    void finish_block(Lane& lane, const BlockPlan& p, int tokens) {
        if (!p.moe) return;
        hipStream_t stream = trunk_.stream;
        HIP_CHECK(hipEventSynchronize(lane.routed));
        if (routes_out_.is_open()) {
            for (int t = 0; t < tokens; ++t) {
                routes_out_ << p.layer;
                for (int i = 0; i < ROUTED; ++i) routes_out_ << ' ' << lane.route_ids[t * ROUTED + i];
                routes_out_ << '\n';
            }
        }
        for (int device : {2, 1, 0}) launch_experts(lane, device, p, tokens);  // Slowest first.
        HIP_CHECK(hipSetDevice(router_device_));
        // Sum in route order on one device, so the result does not depend on
        // which device owns which expert.
        const uint16_t* outputs = tokens >= engine::MATRIX_VECTORS ? lane.collected : lane.expert_outputs.get();
        route_sum<<<dim3(blocks(LATENT), tokens), 256, 0, router_.stream>>>(outputs, lane.route_weights, latent_sum_, ROUTED, LATENT);
        rms_norm<<<tokens, 256, 0, router_.stream>>>(latent_sum_, p.expert_norm, latent_norm_, LATENT);
        linear(router_, p.up, tokens, latent_norm_, lane.up);
        HIP_CHECK(hipEventRecord(lane.summed, router_.stream));
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipStreamWaitEvent(stream, lane.summed, 0));
        add_bf16<<<blocks(tokens * H), 256, 0, stream>>>(lane.shared, lane.up, tokens * H);
        wide_write<<<dim3(blocks(H * 3), tokens), 256, 0, stream>>>(lane.streams, lane.shared, p.ffn.write, p.ffn.retention);
    }
};

// Lines from a file descriptor. Can be read without waiting, so that CANCEL
// gets through while a request runs.
class Input {
public:
    explicit Input(int file) : file_(file) {}
    bool closed() const { return closed_; }
    // False at the end of input, or without `wait` if no line has begun yet.
    bool next(std::string& line, bool wait) {
        for (;;) {
            size_t end = buffer_.find('\n');
            if (end != std::string::npos) {
                line = buffer_.substr(0, end);
                buffer_.erase(0, end + 1);
                return true;
            }
            pollfd ready{file_, POLLIN, 0};
            if (closed_ || (!wait && buffer_.empty() && poll(&ready, 1, 0) <= 0)) return false;
            char chunk[65536];
            ssize_t bytes = read(file_, chunk, sizeof(chunk));
            if (bytes > 0) {
                buffer_.append(chunk, bytes);
            } else {
                closed_ = true;
                if (!buffer_.empty()) buffer_ += '\n';
            }
        }
    }
private:
    int file_;
    std::string buffer_;
    bool closed_ = false;
};

// Serves GENERATE lines, two at a time, and CANCEL ID until QUIT or the end of
// input. Answers TOKEN lines and one DONE or ERROR line per request, each with
// the request's id.
void serve(FullModel& model, int commands, int replies) {
    Input input(commands);
    std::deque<Request> waiting;
    std::string line;
    bool quit = false;
    // Shorter than PIPE_BUF, so a pipe takes the line whole.
    auto reply = [&](const std::string& text) {
        if (write(replies, text.data(), text.size()) != ssize_t(text.size())) throw std::runtime_error("cannot write a reply");
    };
    auto done = [&](const FullModel::Outcome& outcome) {
        std::ostringstream text;
        text << "DONE " << outcome.last << " " << outcome.reason << " reused=" << outcome.reused << " drafted=" << outcome.drafted
             << " accepted=" << outcome.accepted << " cached=" << model.cached_positions() << " id=" << outcome.id << "\n";
        reply(text.str());
    };
    // Reads the lines that are there. True if one of them may change whose turn it is.
    auto read = [&](bool wait) {
        bool changed = false;
        for (; !quit && input.next(line, wait); wait = false) {
            if (line == "QUIT") {
                quit = true;
            } else if (line.rfind("CANCEL ", 0) == 0) {
                const int id = atoi(line.c_str() + 7);
                auto found = std::find_if(waiting.begin(), waiting.end(), [&](const Request& r) { return r.id == id; });
                if (found != waiting.end()) {
                    waiting.erase(found);
                    done({id, "cancelled", 0, 0, 0, 0});
                } else {
                    changed |= model.cancel(id);  // otherwise it had already finished
                }
            } else {
                Request request;
                if (request.parse(line, FullModel::VOCAB, model.max_seq())) {
                    waiting.push_back(std::move(request));
                    changed = true;
                } else {
                    reply("ERROR invalid request id=" + std::to_string(request.id) + "\n");
                }
            }
        }
        quit |= input.closed();  // nobody is listening any more
        return changed || quit;
    };
    std::cout << std::flush;  // the loading messages come first
    reply("READY\n");
    for (;;) {
        read(waiting.empty() && !model.running());
        if (quit) return;
        while (!waiting.empty() && model.start(waiting.front())) waiting.pop_front();
        if (!model.running()) continue;
        auto outcomes = model.turn([&](const int*, int, int next) {
            if (next < 0) return !read(false) && model.running() == 1;
            reply("TOKEN " + std::to_string(next) + " id=" + std::to_string(model.current()) + "\n");
            return true;
        });
        for (const FullModel::Outcome& outcome : outcomes) done(outcome);
    }
}
}

// The engine inside another program: loads the model and serves until QUIT or
// the end of `commands`. Closes both descriptors. Returns 0, or 1 after an error.
extern "C" int nemochonk_serve(const char* manifest, const char* checkpoint, const char* blocks, int max_seq, int commands, int replies) {
    // Signals are for the program's own threads; here they would interrupt read().
    sigset_t all;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, nullptr);
    int code = 0;
    try {
        FullModel model(manifest, checkpoint, blocks, max_seq);
        serve(model, commands, replies);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        code = 1;
    }
    std::cout << std::flush;
    close(commands);
    close(replies);
    return code;
}

int main(int argc, char** argv) {
    bool interactive = argc > 5 && std::string(argv[5]) == "--interactive";
    if (argc < 5 || (argc < 6 && !interactive)) {
        std::cerr << "usage: full_model MANIFEST CKPT_DIR BLOCKS_TSV MAX_SEQ [--interactive|TOKEN_ID...]\n";
        return 2;
    }
    try {
        FullModel model(argv[1], argv[2], argv[3], atoi(argv[4]));
        if (interactive) {
            serve(model, STDIN_FILENO, STDOUT_FILENO);
            return 0;
        }
        Request request;
        request.count = env_int("GENERATE", 0);
        for (int i = 5; i < argc; ++i) request.ids.push_back(atoi(argv[i]));
        int position = 0, last = 0;
        auto started = std::chrono::steady_clock::now();
        // Reports the last token of each call; elapsed_ms covers all `count` tokens.
        const FullModel::Step report = [&](const int* tokens, int count, int next) {
            auto now = std::chrono::steady_clock::now();
            position += count;
            last = std::max(next, 0);
            std::cout << "token " << position - 1 << " input=" << tokens[count - 1] << " next=" << last
                      << " elapsed_ms=" << std::chrono::duration<double, std::milli>(now - started).count() << " batch=" << count << "\n";
            started = std::chrono::steady_clock::now();
            return true;
        };
        model.start(request);
        while (model.turn(report).empty()) {}
        std::cout << "last_token " << last << "\n";
        if (const char* dump = getenv("DUMP_STREAMS")) model.dump_streams(dump);
        if (getenv("PROFILE_BLOCKS")) model.print_profile();
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
