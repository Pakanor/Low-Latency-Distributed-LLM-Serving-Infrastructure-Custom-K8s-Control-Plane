// KV-cache fragmentation SIMULATION: paged vs contiguous allocation.
//
// This is a discrete-step model, not an engine measurement. No tensor data is
// touched and no wall-clock time is reported; "bytes copied" is counted.
//
// WORKLOAD. One trace (arrival step, prompt length, output length per request)
// is generated per (distribution, load, seed) before any policy runs. Every
// policy replays that same trace against its own pool of the same byte size.
// Offered load = arrival rate * E[token-steps of live KV per request] / pool,
// so 1.0 needs a perfectly packed, never idle pool. The definition does not
// depend on any allocator. For one seed, different loads use the same request
// lengths and only rescale the arrival gaps.
//
// RULES, identical for all policies. In every step:
//   1. Arrivals join the tail of one FIFO queue.
//   2. Each active sequence, oldest request first, stores one new token. When
//      its last token is stored it completes and frees its memory at once.
//      If it cannot grow, the YOUNGEST active sequence is preempted (possibly
//      the growing one itself) until growth succeeds. A preempted request goes
//      back to the head of the queue.
//   3. A request never admitted for more than `queue_timeout` steps is refused.
//   4. Unless this step preempted something, the queue head is admitted while
//      the policy can allocate its initial reservation. The head blocks the
//      queue; nobody overtakes it. Admission stores the whole prompt.
//   5. Memory is sampled (the first quarter of the horizon is warm-up and skipped).
// What preemption costs is a modelling choice, so both variants are run:
//   restart   - generated tokens are discarded, the request starts over;
//   recompute - generated tokens are kept, their KV is prefilled again.
// The run stops at a fixed horizon; unfinished requests are counted as such.
//
// POLICIES
//   paged_bN               real PageAllocator, N tokens per block
//   contig_grow_{ff,bf}    exact-size buffer, extend in place if the next bytes
//                          are free, else copy to a new hole. Old and new
//                          buffers coexist during the copy. first/best fit
//   contig_grow2x_ff       same, but a relocation asks for twice the length
//                          (falls back to exact size if that does not fit)
//   contig_exact_*_ORACLE  reserves the final length, which a real server does
//                          not know in advance
//   contig_max_ff          reserves the configured maximum length
//
// EXTERNAL FRAGMENTATION = 1 - largest_free / total_free. It is undefined when
// the pool is full; such samples are left out of the mean and counted in
// full_pool_samples. If every sample was full the mean is undefined too: empty
// in the CSV, n/a in the summary. For paged it is 0 BY CONSTRUCTION (any free
// block serves any request), so it is not evidence. Where all buffers have one
// size (contig_max, or exact with constant lengths) it can be high yet harmless,
// since every hole fits every request. Compare the outcomes instead.
//
// READING THE COMPARISON. paged and contig_grow* admit on the prompt alone, so
// they differ in layout only. contig_exact/max reserve ahead: they never preempt
// but admit later, so paged vs those mixes layout with admission policy. Copies
// are counted but cost no simulated time, which favours contig_grow*.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../include/page_allocator.hpp"

namespace {

using llm_infra::PageAllocator;
using llm_infra::SequenceBlockTable;

// Unlike assert(), active in every build type.
void check(bool condition, const char* what) {
    if (!condition) throw std::logic_error(std::string("invariant violated: ") + what);
}

constexpr size_t kBytesPerToken = 128 * sizeof(float);
constexpr size_t kMaxPart = 256;           // cap for prompt and for output
constexpr size_t kMaxLen = 2 * kMaxPart;   // cap for the whole sequence
constexpr size_t kPoolTokens = 20 * kMaxLen;  // multiple of kMaxLen and of every block size
constexpr size_t kQueueTimeout = 400;
constexpr size_t kAuditEvery = 16;  // steps between full recounts of the pool

struct SimParams {
    size_t pool_tokens = kPoolTokens;
    size_t max_len = kMaxLen;
    size_t horizon = 2000;
    size_t sample_from = 500;
    size_t queue_timeout = kQueueTimeout;
    bool recompute = false;
};

// ---------------------------------------------------------------- workload

struct Request {
    size_t arrival;
    size_t prompt;
    size_t output;
};

enum class Dist { ConstantMax, Uniform, Lognormal, Zipf };
constexpr std::array<Dist, 4> kDists{Dist::ConstantMax, Dist::Uniform, Dist::Lognormal, Dist::Zipf};
constexpr std::array<double, 5> kLoads{0.5, 0.75, 1.0, 1.5, 2.0};

const char* name_of(Dist d) {
    switch (d) {
        case Dist::ConstantMax: return "constant_max";
        case Dist::Uniform: return "uniform";
        case Dist::Lognormal: return "lognormal";
        case Dist::Zipf: return "zipf";
    }
    return "?";
}

// Hand-written transforms: std:: distributions differ between standard libraries.
class Random {
public:
    explicit Random(uint64_t seed) : engine_(seed) {}
    double unit() { return static_cast<double>(engine_() >> 11) * 0x1.0p-53; }  // [0,1)
    double exponential() { return -std::log1p(-unit()); }
    double normal() {
        const double r = std::sqrt(2.0 * exponential());
        return r * std::cos(6.283185307179586 * unit());
    }

private:
    std::mt19937_64 engine_;
};

// Prompt and output are drawn independently from the same family on [1, 256].
size_t draw_length(Dist d, Random& rng) {
    switch (d) {
        case Dist::ConstantMax:
            return kMaxPart;
        case Dist::Uniform:
            return 1 + static_cast<size_t>(rng.unit() * static_cast<double>(kMaxPart));
        case Dist::Lognormal: {  // median 48, sigma 1, clamped
            const double v = std::round(48.0 * std::exp(rng.normal()));
            return static_cast<size_t>(std::clamp(v, 1.0, static_cast<double>(kMaxPart)));
        }
        case Dist::Zipf: {  // P(k) proportional to 1/k
            static const std::vector<double> cdf = [] {
                std::vector<double> c;
                double sum = 0.0;
                for (size_t k = 1; k <= kMaxPart; ++k) c.push_back(sum += 1.0 / static_cast<double>(k));
                for (double& x : c) x /= sum;
                return c;
            }();
            const auto it = std::upper_bound(cdf.begin(), cdf.end(), rng.unit());
            return std::min(static_cast<size_t>(it - cdf.begin()) + 1, kMaxPart);
        }
    }
    throw std::logic_error("unknown distribution");
}

// Live token-steps of an undisturbed request: P, P+1, ..., P+O-1.
double footprint(size_t p, size_t o) {
    const double pd = static_cast<double>(p), od = static_cast<double>(o);
    return od * pd + od * (od - 1.0) / 2.0;
}

double mean_footprint(Dist d) {
    Random rng(0x5EED0000u + static_cast<uint64_t>(d));  // independent of trace seeds
    constexpr int kDraws = 200000;
    double sum = 0.0;
    for (int i = 0; i < kDraws; ++i) {
        const size_t p = draw_length(d, rng);
        const size_t o = draw_length(d, rng);
        sum += footprint(p, o);
    }
    return sum / kDraws;
}

std::vector<Request> make_trace(Dist d, double load, uint64_t seed, double mean_fp, const SimParams& sp) {
    Random rng(seed * 1000003u + static_cast<uint64_t>(d) * 7919u + 17u);
    const double rate = load * static_cast<double>(sp.pool_tokens) / mean_fp;
    std::vector<Request> trace;
    double t = 0.0;
    while (true) {
        t += rng.exponential() / rate;
        const size_t p = draw_length(d, rng);
        const size_t o = draw_length(d, rng);
        if (t >= static_cast<double>(sp.horizon)) return trace;
        trace.push_back({static_cast<size_t>(t), p, o});
    }
}

// ---------------------------------------------------------------- storage

class Store {
public:
    virtual ~Store() = default;
    // Stores `tokens` for a new sequence, or changes nothing and returns false.
    virtual bool admit(size_t id, size_t tokens, size_t final_len) = 0;
    virtual size_t initial_need(size_t tokens, size_t final_len) const = 0;
    // Stores one more token, or changes nothing and returns false.
    virtual bool grow(size_t id) = 0;
    virtual void release(size_t id) = 0;
    virtual size_t free_tokens() const = 0;
    virtual size_t largest_free() const = 0;
    virtual size_t tokens_copied() const { return 0; }
    virtual size_t relocations() const { return 0; }
    // Recounts from per-sequence state, checks it against the pool's own free
    // count, and returns {allocated tokens, live tokens}.
    virtual std::pair<size_t, size_t> audit() const = 0;
};

class PagedStore final : public Store {
public:
    PagedStore(size_t pool_tokens, size_t block)
        : block_(block), alloc_(pool_tokens / block, block, kBytesPerToken, 0) {
        check(pool_tokens % block == 0, "pool is a whole number of blocks");
    }
    size_t initial_need(size_t tokens, size_t) const override {
        return (tokens + block_ - 1) / block_ * block_;
    }
    bool admit(size_t id, size_t tokens, size_t final_len) override {
        if (initial_need(tokens, final_len) > free_tokens()) return false;
        auto [it, inserted] = tables_.try_emplace(id, alloc_);
        check(inserted, "sequence admitted once");
        for (size_t i = 0; i < tokens; ++i) it->second.append_token();
        return true;
    }
    bool grow(size_t id) override {
        SequenceBlockTable& table = tables_.at(id);
        if (table.get_tokens_count() % block_ == 0 && alloc_.get_num_free_blocks() == 0) return false;
        table.append_token();
        return true;
    }
    void release(size_t id) override { check(tables_.erase(id) == 1, "release of a live sequence"); }
    size_t free_tokens() const override { return alloc_.get_num_free_blocks() * block_; }
    size_t largest_free() const override { return free_tokens(); }
    std::pair<size_t, size_t> audit() const override {
        size_t blocks = 0, live = 0;
        for (const auto& [id, table] : tables_) {
            (void)id;
            blocks += table.get_physical_blocks().size();
            live += table.get_tokens_count();
        }
        check(blocks + alloc_.get_num_free_blocks() == alloc_.get_total_blocks(),
              "paged: live + free == pool");
        return {blocks * block_, live};
    }

private:
    size_t block_;
    PageAllocator alloc_;  // must outlive tables_
    std::map<size_t, SequenceBlockTable> tables_;
};

// Address-ordered free list with coalescing.
class ContiguousPool {
public:
    ContiguousPool(size_t size, bool best_fit) : size_(size), free_(size), best_fit_(best_fit) {
        holes_[0] = size;
    }
    std::optional<size_t> allocate(size_t n) {
        auto pick = holes_.end();
        for (auto it = holes_.begin(); it != holes_.end(); ++it) {
            if (it->second < n) continue;
            if (pick == holes_.end() || it->second < pick->second) pick = it;
            if (!best_fit_) break;
        }
        if (pick == holes_.end()) return std::nullopt;
        const size_t start = pick->first;
        take_front(pick, n);
        return start;
    }
    bool extend(size_t end, size_t n) {
        const auto it = holes_.find(end);
        if (it == holes_.end() || it->second < n) return false;
        take_front(it, n);
        return true;
    }
    void free(size_t start, size_t n) {
        check(n > 0 && start + n <= size_, "contiguous: free inside the pool");
        auto next = holes_.lower_bound(start);
        check(next == holes_.end() || start + n <= next->first, "contiguous: no double free");
        size_t s = start, len = n;
        if (next != holes_.begin()) {
            const auto prev = std::prev(next);
            check(prev->first + prev->second <= start, "contiguous: no double free");
            if (prev->first + prev->second == start) {
                s = prev->first;
                len += prev->second;
                holes_.erase(prev);
            }
        }
        if (next != holes_.end() && start + n == next->first) {
            len += next->second;
            holes_.erase(next);
        }
        holes_[s] = len;
        free_ += n;
    }
    size_t free_tokens() const { return free_; }
    size_t largest() const {
        size_t best = 0;
        for (const auto& [start, len] : holes_) {
            (void)start;
            best = std::max(best, len);
        }
        return best;
    }
    const std::map<size_t, size_t>& holes() const { return holes_; }
    size_t size() const { return size_; }

private:
    void take_front(std::map<size_t, size_t>::iterator it, size_t n) {
        const size_t start = it->first, len = it->second;
        holes_.erase(it);
        if (len > n) holes_[start + n] = len - n;
        free_ -= n;
    }
    size_t size_;
    size_t free_;
    bool best_fit_;
    std::map<size_t, size_t> holes_;  // start -> length
};

enum class Reserve { Grow, Grow2x, Exact, Max };

class ContiguousStore final : public Store {
public:
    ContiguousStore(size_t pool_tokens, size_t max_len, Reserve reserve, bool best_fit)
        : pool_(pool_tokens, best_fit), max_len_(max_len), reserve_(reserve) {}

    size_t initial_need(size_t tokens, size_t final_len) const override {
        if (reserve_ == Reserve::Exact) return final_len;
        if (reserve_ == Reserve::Max) return max_len_;
        return tokens;
    }
    bool admit(size_t id, size_t tokens, size_t final_len) override {
        const size_t need = initial_need(tokens, final_len);
        const auto start = pool_.allocate(need);
        if (!start) return false;
        check(buffers_.emplace(id, Buffer{*start, need, tokens}).second, "sequence admitted once");
        return true;
    }
    bool grow(size_t id) override {
        Buffer& b = buffers_.at(id);
        if (b.tokens == b.capacity) {
            if (pool_.extend(b.start + b.capacity, 1)) {
                ++b.capacity;
            } else if (!relocate(b)) {
                return false;
            }
        }
        ++b.tokens;
        return true;
    }
    void release(size_t id) override {
        const auto it = buffers_.find(id);
        check(it != buffers_.end(), "release of a live sequence");
        pool_.free(it->second.start, it->second.capacity);
        buffers_.erase(it);
    }
    size_t free_tokens() const override { return pool_.free_tokens(); }
    size_t largest_free() const override { return pool_.largest(); }
    size_t tokens_copied() const override { return copied_; }
    size_t relocations() const override { return relocations_; }
    std::pair<size_t, size_t> audit() const override {
        // Buffers and holes together must tile the pool: no gap, no overlap.
        std::vector<std::pair<size_t, size_t>> spans(pool_.holes().begin(), pool_.holes().end());
        size_t allocated = 0, live = 0;
        for (const auto& [id, b] : buffers_) {
            (void)id;
            check(b.tokens <= b.capacity, "contiguous: tokens fit their buffer");
            spans.emplace_back(b.start, b.capacity);
            allocated += b.capacity;
            live += b.tokens;
        }
        std::sort(spans.begin(), spans.end());
        size_t pos = 0;
        for (const auto& [start, len] : spans) {
            check(start == pos, "contiguous: spans tile the pool");
            pos += len;
        }
        check(pos == pool_.size() && allocated + pool_.free_tokens() == pool_.size(),
              "contiguous: live + free == pool");
        return {allocated, live};
    }

private:
    struct Buffer {
        size_t start, capacity, tokens;
    };
    bool relocate(Buffer& b) {
        const size_t need = b.tokens + 1;
        size_t want = need;
        if (reserve_ == Reserve::Grow2x) want = std::max(need, std::min(2 * b.tokens, max_len_));
        auto start = pool_.allocate(want);  // the old buffer is still held here
        if (!start && want != need) start = pool_.allocate(want = need);
        if (!start) return false;
        copied_ += b.tokens;
        ++relocations_;
        pool_.free(b.start, b.capacity);
        b.start = *start;
        b.capacity = want;
        return true;
    }
    ContiguousPool pool_;
    size_t max_len_;
    Reserve reserve_;
    std::map<size_t, Buffer> buffers_;
    size_t copied_ = 0;
    size_t relocations_ = 0;
};

struct Policy {
    std::string name;
    size_t block;  // 0 for contiguous
    Reserve reserve;
    bool best_fit;
    std::unique_ptr<Store> make(const SimParams& sp) const {
        if (block) return std::make_unique<PagedStore>(sp.pool_tokens, block);
        return std::make_unique<ContiguousStore>(sp.pool_tokens, sp.max_len, reserve, best_fit);
    }
};

const std::vector<Policy>& policies() {
    static const std::vector<Policy> all{
        {"paged_b8", 8, Reserve::Grow, false},
        {"paged_b16", 16, Reserve::Grow, false},
        {"paged_b32", 32, Reserve::Grow, false},
        {"paged_b64", 64, Reserve::Grow, false},
        {"contig_grow_ff", 0, Reserve::Grow, false},
        {"contig_grow_bf", 0, Reserve::Grow, true},
        {"contig_grow2x_ff", 0, Reserve::Grow2x, false},
        {"contig_exact_ff_ORACLE", 0, Reserve::Exact, false},
        {"contig_exact_bf_ORACLE", 0, Reserve::Exact, true},
        {"contig_max_ff", 0, Reserve::Max, false},
    };
    return all;
}

// ---------------------------------------------------------------- simulation

struct Result {
    size_t arrived = 0, completed = 0, refused = 0, active_end = 0, queued_end = 0;
    size_t output_arrived = 0;    // output tokens requested by all arrivals
    size_t output_served = 0;     // output tokens of completed requests only
    size_t preemptions = 0;       // events; one request can be preempted repeatedly
    size_t requests_preempted = 0;
    size_t tokens_processed = 0;  // every prefilled or decoded token, useful or not
    size_t tokens_wasted = 0;     // tokens whose KV was thrown away by preemption
    size_t tokens_copied = 0, relocations = 0;
    size_t frag_blocked_admission_steps = 0;  // head refused entry although total free sufficed
    // Growth failed although a free token existed. Not only fragmentation: a
    // relocation needs room for a second, whole buffer.
    size_t growth_failures_with_free = 0;
    double mean_wait = 0.0;                   // steps to first admission, admitted requests only
    double util = 0.0, internal = 0.0, ext_frag = 0.0, ext_pool_share = 0.0;
    double concurrent = 0.0;
    size_t max_concurrent = 0, full_pool_samples = 0, samples = 0;
};

Result simulate(const std::vector<Request>& trace, Store& store, const SimParams& sp) {
    struct State {
        size_t generated = 0;
        bool admitted_before = false, preempted_before = false;
    };
    Result r;
    std::vector<State> state(trace.size());
    std::deque<size_t> queue;    // request ids; ids follow arrival order
    std::vector<size_t> active;  // ascending ids, so back() is the youngest
    size_t next = 0, first_admissions = 0, completed_tokens = 0, ext_samples = 0;
    double wait_sum = 0.0;

    for (size_t step = 0; step < sp.horizon; ++step) {
        for (; next < trace.size() && trace[next].arrival == step; ++next) {
            check(trace[next].prompt + trace[next].output <= std::min(sp.max_len, sp.pool_tokens),
                  "request fits the length cap");
            queue.push_back(next);
            r.output_arrived += trace[next].output;
        }

        bool preempted_now = false;
        for (size_t i = 0; i < active.size();) {
            const size_t id = active[i];
            bool grown = store.grow(id);
            if (!grown && store.free_tokens() > 0) ++r.growth_failures_with_free;
            while (!grown) {
                const size_t victim = active.back();
                active.pop_back();
                store.release(victim);
                State& v = state[victim];
                r.tokens_wasted += trace[victim].prompt + v.generated;
                if (!sp.recompute) v.generated = 0;
                if (!v.preempted_before) ++r.requests_preempted;
                v.preempted_before = true;
                ++r.preemptions;
                preempted_now = true;
                queue.push_front(victim);
                if (victim == id) break;
                grown = store.grow(id);
            }
            if (!grown) break;  // `id` was the youngest, so nothing follows it
            ++r.tokens_processed;
            if (++state[id].generated == trace[id].output) {
                store.release(id);
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
                ++r.completed;
                r.output_served += trace[id].output;
                completed_tokens += trace[id].prompt + trace[id].output;
            } else {
                ++i;
            }
        }

        // Preempted requests sit in front and are exempt from the timeout.
        for (auto it = queue.begin(); it != queue.end();) {
            if (state[*it].admitted_before) {
                ++it;
            } else if (step - trace[*it].arrival > sp.queue_timeout) {
                it = queue.erase(it);
                ++r.refused;
            } else {
                break;  // the rest arrived later
            }
        }

        while (!preempted_now && !queue.empty()) {
            const size_t id = queue.front();
            const size_t tokens = trace[id].prompt + state[id].generated;
            const size_t final_len = trace[id].prompt + trace[id].output;
            if (!store.admit(id, tokens, final_len)) {
                if (store.free_tokens() >= store.initial_need(tokens, final_len))
                    ++r.frag_blocked_admission_steps;
                break;
            }
            queue.pop_front();
            check(active.empty() || active.back() < id, "active list ordered by arrival");
            active.push_back(id);
            r.tokens_processed += tokens;
            if (!state[id].admitted_before) {
                state[id].admitted_before = true;
                wait_sum += static_cast<double>(step - trace[id].arrival);
                ++first_admissions;
            }
        }

        size_t live = 0;
        for (size_t id : active) live += trace[id].prompt + state[id].generated;
        const size_t allocated = sp.pool_tokens - store.free_tokens();
        check(live <= allocated, "live tokens fit the allocated memory");
        if (step % kAuditEvery == 0 || step + 1 == sp.horizon)
            check(store.audit() == std::make_pair(allocated, live), "live + free == pool, recounted per sequence");
        if (step >= sp.sample_from) {
            const double pool = static_cast<double>(sp.pool_tokens);
            const size_t free = store.free_tokens(), largest = store.largest_free();
            ++r.samples;
            r.util += static_cast<double>(live) / pool;
            r.internal += static_cast<double>(allocated - live) / pool;
            r.ext_pool_share += static_cast<double>(free - largest) / pool;
            if (free == 0) {
                ++r.full_pool_samples;
            } else {
                ++ext_samples;
                r.ext_frag += 1.0 - static_cast<double>(largest) / static_cast<double>(free);
            }
            r.concurrent += static_cast<double>(active.size());
            r.max_concurrent = std::max(r.max_concurrent, active.size());
        }
    }

    r.arrived = trace.size();
    r.active_end = active.size();
    r.queued_end = queue.size();
    r.tokens_copied = store.tokens_copied();
    r.relocations = store.relocations();
    if (first_admissions) r.mean_wait = wait_sum / static_cast<double>(first_admissions);
    const double n = static_cast<double>(std::max<size_t>(r.samples, 1));
    r.util /= n;
    r.internal /= n;
    r.ext_pool_share /= n;
    r.concurrent /= n;
    r.ext_frag = ext_samples ? r.ext_frag / static_cast<double>(ext_samples)
                             : std::numeric_limits<double>::quiet_NaN();

    size_t in_flight = 0;
    for (size_t id : active) in_flight += trace[id].prompt + state[id].generated;
    check(next == trace.size(), "whole trace replayed");
    check(r.arrived == r.completed + r.refused + r.active_end + r.queued_end, "every request accounted for");
    check(r.tokens_processed == completed_tokens + r.tokens_wasted + in_flight, "every token accounted for");

    for (size_t id : active) store.release(id);
    if (store.free_tokens() != sp.pool_tokens || store.largest_free() != sp.pool_tokens)
        throw std::runtime_error("LEAK: pool not entirely free after releasing every sequence");
    return r;
}

// ---------------------------------------------------------------- hand-checked scenarios

// Expected values below were worked out on paper, not copied from a run.
void self_check() {
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    const auto run = [](const char* policy, const std::vector<Request>& trace, SimParams sp) {
        for (const Policy& p : policies())
            if (p.name == policy) return simulate(trace, *p.make(sp), sp);
        throw std::logic_error("unknown policy");
    };

    // A: pool 16, cap 8. r0 = 3+2 tokens, r1 = 2+3, both at step 0, 4 steps.
    // Live tokens after each step: 5, 7, 4, 0, so mean utilization is 4/16.
    SimParams a;
    a.pool_tokens = 16, a.max_len = 8, a.horizon = 4, a.sample_from = 0;
    const std::vector<Request> ta{{0, 3, 2}, {0, 2, 3}};
    const auto check_a = [&](const char* policy, double waste, double ext_sum, size_t ext_n, size_t copied) {
        const Result r = run(policy, ta, a);
        check(r.completed == 2 && r.output_served == 5 && r.preemptions == 0, "scenario A outcomes");
        check(near(r.util, 4.0 / 16.0), "scenario A utilization");
        check(near(r.internal, waste / 4.0 / 16.0), "scenario A internal waste");
        check(near(r.ext_frag, ext_sum / static_cast<double>(ext_n)), "scenario A external fragmentation");
        check(r.full_pool_samples == 4 - ext_n && r.tokens_copied == copied, "scenario A copies");
    };
    // Exact-size growth at step 1: r0 [0,3) -> [5,9), copy 3; r1 [3,5) -> [0,3),
    // copy 2; holes 2 and 7, fragmentation 2/9. Everything later is in place.
    check_a("contig_grow_ff", 0, 2.0 / 9.0, 4, 5);
    check_a("contig_grow_bf", 0, 2.0 / 9.0, 4, 5);
    // Doubling at step 1: r0 -> [5,11), r1 -> [11,15); slack 3, holes 5 and 1;
    // at step 2 only r1 is left: holes 11 and 1.
    check_a("contig_grow2x_ff", 3, 1.0 / 6.0 + 1.0 / 12.0, 4, 5);
    // Exact: buffers of 5 and 5, slack 5, 3, 1, 0; at step 2 holes 5 and 6.
    check_a("contig_exact_ff_ORACLE", 9, 5.0 / 11.0, 4, 0);
    check_a("contig_exact_bf_ORACLE", 9, 5.0 / 11.0, 4, 0);
    // Max: two 8-token buffers fill the pool for two steps; slack 11, 9, 4, 0.
    check_a("contig_max_ff", 24, 0, 2, 0);
    // Paged, 8-token blocks: same picture as max here.
    check_a("paged_b8", 24, 0, 2, 0);

    // B: pool 16, 8-token blocks, cap 16. Two requests of 7+9 tokens.
    SimParams b;
    b.pool_tokens = 16, b.max_len = 16, b.horizon = 19, b.sample_from = 0;
    const std::vector<Request> tb{{0, 7, 9}, {0, 7, 9}};
    // Paged: both hold 8 at step 1. At step 2 r0 needs a block, r1 is evicted
    // (8 tokens lost). r0 ends at step 9, r1 re-enters then and restarts,
    // ending at step 18. With recompute it re-enters with 8 and ends at 17.
    Result r = run("paged_b8", tb, b);
    check(r.completed == 2 && r.preemptions == 1 && r.tokens_wasted == 8, "scenario B paged restart");
    b.horizon = 18;
    check(run("paged_b8", tb, b).completed == 1, "scenario B paged restart end step");
    b.recompute = true;
    r = run("paged_b8", tb, b);
    check(r.completed == 2 && r.preemptions == 1 && r.tokens_wasted == 8, "scenario B paged recompute");
    b.recompute = false;
    b.horizon = 19;
    // Contiguous: r0 [0,7), r1 [7,14). Step 1: r0 can neither extend nor find 8
    // elsewhere although 2 tokens are free; r1 evicted (7 lost), re-enters at
    // step 2 as [9,16). Step 3: evicted again (7 lost), nothing free this time.
    // r0 ends at step 9, r1 restarts then and ends at 18. No copy ever happens.
    r = run("contig_grow_ff", tb, b);
    check(r.completed == 2 && r.preemptions == 2 && r.requests_preempted == 1 && r.tokens_wasted == 14 &&
              r.tokens_copied == 0 && r.growth_failures_with_free == 1,
          "scenario B contiguous growth");
    // Exact and max: strictly one after the other, ending at steps 9 and 18.
    for (const char* p : {"contig_exact_ff_ORACLE", "contig_max_ff"}) {
        r = run(p, tb, b);
        check(r.completed == 2 && r.preemptions == 0 && near(r.mean_wait, 4.5), "scenario B reservation");
    }
    // Refusal: r1 may wait at most 5 steps, so it is refused at step 6.
    b.queue_timeout = 5;
    r = run("contig_max_ff", tb, b);
    check(r.completed == 1 && r.refused == 1, "scenario B refusal");

    // C: pool 16, cap 16, requests 5+2 and 3+2: buffers [0,5), [5,8), hole of 8.
    // Step 1: doubling needs 10 and does not fit, so r0 takes 6 at [8,14), copy
    // 5; holes 5 and 2 cannot hold 6 for r1, so it takes 4 at [0,4), copy 3.
    // Step 2: both extend in place and complete. No buffer ever has slack.
    // Live 8, 10, 0; holes after step 1 are [4,8) and [14,16).
    SimParams c;
    c.pool_tokens = 16, c.max_len = 16, c.horizon = 3, c.sample_from = 0;
    r = run("contig_grow2x_ff", {{0, 5, 2}, {0, 3, 2}}, c);
    check(r.completed == 2 && r.relocations == 2 && r.tokens_copied == 8 && near(r.internal, 0.0) &&
              near(r.util, 18.0 / 48.0) && near(r.ext_frag, (2.0 / 6.0) / 3.0),
          "scenario C doubling falls back to exact size");

    // D: one request of 8+8 in a pool of 16 sampled only while it holds a full
    // reservation: external fragmentation is undefined, not zero.
    SimParams full;
    full.pool_tokens = 16, full.max_len = 16, full.horizon = 3, full.sample_from = 0;
    r = run("contig_max_ff", {{0, 8, 8}}, full);
    check(r.full_pool_samples == 3 && std::isnan(r.ext_frag), "scenario D undefined fragmentation");

    // Hole choice: holes of 5 and 3 tokens, request for 3.
    for (const bool best_fit : {false, true}) {
        ContiguousPool pool(12, best_fit);
        for (size_t n : {5u, 2u, 3u, 2u}) check(pool.allocate(n).has_value(), "fit setup");
        pool.free(0, 5);
        pool.free(7, 3);
        check(pool.allocate(3) == std::optional<size_t>(best_fit ? 7 : 0), "first/best fit choice");
    }
}

// ---------------------------------------------------------------- reporting

double quantile(std::vector<double> v, double q) {
    check(!v.empty(), "quantile of data");
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

// Seeds where the metric is undefined (NaN) are left out.
std::string med_iqr(std::vector<double> v, int digits) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end());
    if (v.empty()) return "n/a";
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << quantile(v, 0.5) << " [" << quantile(v, 0.25) << ","
      << quantile(v, 0.75) << "]";
    return s.str();
}

using Key = std::tuple<bool, Dist, double, std::string>;  // recompute, distribution, load, policy
using Table = std::map<Key, std::vector<Result>>;         // one Result per seed, in seed order

std::vector<double> column(const std::vector<Result>& rows, const std::function<double(const Result&)>& f) {
    std::vector<double> out;
    for (const Result& r : rows) out.push_back(f(r));
    return out;
}

double pct(size_t part, size_t whole) {
    return whole ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
}

// Paired by seed: output tokens served by `mine` relative to `theirs`, in %.
std::vector<double> served_gain(const std::vector<Result>& mine, const std::vector<Result>& theirs) {
    std::vector<double> diff;
    for (size_t i = 0; i < mine.size(); ++i) {
        const double other = static_cast<double>(std::max<size_t>(theirs[i].output_served, 1));
        diff.push_back(100.0 * (static_cast<double>(mine[i].output_served) - other) / other);
    }
    return diff;
}

// 1 win, 0 tie, -1 loss, by the rule printed in the summary.
int verdict_of(const std::vector<double>& diff) {
    const double med = quantile(diff, 0.5);
    if (med > 1.0 && quantile(diff, 0.25) > 0.0) return 1;
    if (med < -1.0 && quantile(diff, 0.75) < 0.0) return -1;
    return 0;
}

void print_summary(const Table& table) {
    static const std::string kPaged = "paged_b16";  // the repo's default block size, fixed in advance
    static const std::vector<std::string> kRivals{"contig_grow_ff", "contig_grow_bf", "contig_grow2x_ff",
                                                  "contig_exact_ff_ORACLE", "contig_exact_bf_ORACLE",
                                                  "contig_max_ff"};
    std::cout << "\nEvery number is computed from this run: median [p25,p75] over seeds.\n";

    std::cout << "\n== Output tokens served by completed requests, % of tokens requested ==\n";
    for (const bool recompute : {false, true}) {
        std::cout << "\npreemption = " << (recompute ? "recompute" : "restart") << "\n";
        for (const Policy& p : policies()) {
            std::cout << "  " << p.name << "\n";
            for (Dist d : kDists) {
                std::cout << "    " << std::left << std::setw(13) << name_of(d);
                for (double load : kLoads) {
                    std::ostringstream cell;
                    cell << load << ": "
                         << med_iqr(column(table.at({recompute, d, load, p.name}),
                                           [](const Result& r) { return pct(r.output_served, r.output_arrived); }), 1);
                    std::cout << std::setw(26) << cell.str();
                }
                std::cout << "\n";
            }
        }
    }

    std::cout << "\n== " << kPaged << " vs contiguous: paired difference in output tokens served, % ==\n"
              << "Same trace, same seed. WIN/LOSS for paged needs |median| > 1% and p25..p75 on one\n"
              << "side of zero; anything else is a TIE.\n";
    for (const bool recompute : {false, true}) {
        std::cout << "\npreemption = " << (recompute ? "recompute" : "restart") << "\n";
        for (const std::string& rival : kRivals) {
            int wins = 0, ties = 0, losses = 0;
            std::cout << "  vs " << rival << "\n";
            for (Dist d : kDists) {
                std::cout << "    " << std::left << std::setw(13) << name_of(d);
                for (double load : kLoads) {
                    const auto& mine = table.at({recompute, d, load, kPaged});
                    const auto& theirs = table.at({recompute, d, load, rival});
                    const std::vector<double> diff = served_gain(mine, theirs);
                    const int v = verdict_of(diff);
                    const char* verdict = v > 0 ? "WIN" : v < 0 ? "LOSS" : "TIE";
                    ++(v > 0 ? wins : v < 0 ? losses : ties);
                    std::ostringstream cell;
                    cell << load << ": " << verdict << " " << med_iqr(diff, 1);
                    std::cout << std::setw(31) << cell.str();
                }
                std::cout << "\n";
            }
            std::cout << "    paged: " << wins << " win, " << ties << " tie, " << losses << " loss\n";
        }
    }

    std::cout << "\n== Every block size: win/tie/loss over all distributions and loads, same rule ==\n";
    std::vector<std::string> lost;
    for (const bool recompute : {false, true}) {
        const char* mode = recompute ? "recompute" : "restart";
        std::cout << "\npreemption = " << mode << "\n  " << std::left << std::setw(24) << "vs";
        for (const Policy& p : policies())
            if (p.block) std::cout << std::setw(12) << p.name;
        std::cout << "\n";
        for (const std::string& rival : kRivals) {
            std::cout << "  " << std::setw(24) << rival;
            for (const Policy& p : policies()) {
                if (!p.block) continue;
                std::array<int, 3> count{};  // loss, tie, win
                for (Dist d : kDists) {
                    for (double load : kLoads) {
                        const std::vector<double> diff = served_gain(table.at({recompute, d, load, p.name}),
                                                                     table.at({recompute, d, load, rival}));
                        const int v = verdict_of(diff);
                        ++count[static_cast<size_t>(v + 1)];
                        if (v >= 0) continue;
                        std::ostringstream line;
                        line << p.name << " vs " << rival << ", " << name_of(d) << ", load " << load << ", " << mode
                             << ": " << med_iqr(diff, 1);
                        lost.push_back(line.str());
                    }
                }
                std::ostringstream cell;
                cell << count[2] << "/" << count[1] << "/" << count[0];
                std::cout << std::setw(12) << cell.str();
            }
            std::cout << "\n";
        }
    }
    std::cout << "\nPaged losses: " << lost.size() << "\n";
    for (const std::string& line : lost) std::cout << "  " << line << "\n";

    std::cout << "\n== Memory and side costs, preemption = restart ==\n"
              << "util/internal: % of pool. ext: 1 - largest/total free, % (0 by construction for paged).\n"
              << "refused: % of arrivals. wasted: % of all processed tokens.\n";
    for (Dist d : kDists) {
        for (double load : {1.0, 2.0}) {
            std::cout << "\n" << name_of(d) << ", load " << load << "\n  " << std::left << std::setw(24) << "policy"
                      << std::setw(18) << "util" << std::setw(18) << "internal" << std::setw(18) << "ext"
                      << std::setw(21) << "concurrent" << std::setw(18) << "refused" << std::setw(28)
                      << "preemptions" << std::setw(18) << "wasted" << "copied MiB\n";
            for (const Policy& p : policies()) {
                const auto& rows = table.at({false, d, load, p.name});
                const auto cell = [&](int width, const std::function<double(const Result&)>& f) {
                    std::cout << std::setw(width) << med_iqr(column(rows, f), 1);
                };
                std::cout << "  " << std::setw(24) << p.name;
                cell(18, [](const Result& r) { return 100.0 * r.util; });
                cell(18, [](const Result& r) { return 100.0 * r.internal; });
                cell(18, [](const Result& r) { return 100.0 * r.ext_frag; });
                cell(21, [](const Result& r) { return r.concurrent; });
                cell(18, [](const Result& r) { return pct(r.refused, r.arrived); });
                cell(28, [](const Result& r) { return static_cast<double>(r.preemptions); });
                cell(18, [](const Result& r) { return pct(r.tokens_wasted, r.tokens_processed); });
                cell(0, [](const Result& r) {
                    return static_cast<double>(r.tokens_copied * kBytesPerToken) / (1024.0 * 1024.0);
                });
                std::cout << "\n";
            }
        }
    }
}

void write_header(std::ostream& csv) {
    csv << "source,distribution,load,seed,preempt_mode,policy,block_size,pool_bytes,bytes_per_token,max_len,"
           "horizon,sample_from,queue_timeout,arrived,completed,refused,active_end,queued_end,"
           "output_tokens_arrived,output_tokens_served,preemptions,requests_preempted,tokens_processed,"
           "tokens_wasted,bytes_copied,relocations,frag_blocked_admission_steps,growth_failures_with_free,"
           "mean_wait_steps,mean_utilization,mean_internal_waste,mean_external_frag,mean_external_pool_share,"
           "full_pool_samples,samples,mean_concurrent,max_concurrent\n";
}

void write_row(std::ostream& csv, Dist d, double load, uint64_t seed, const Policy& p, const SimParams& sp,
               const Result& r) {
    csv << "simulation," << name_of(d) << ',' << load << ',' << seed << ','
        << (sp.recompute ? "recompute" : "restart") << ',' << p.name << ',' << p.block << ','
        << sp.pool_tokens * kBytesPerToken << ',' << kBytesPerToken << ',' << sp.max_len << ',' << sp.horizon << ','
        << sp.sample_from << ',' << sp.queue_timeout << ',' << r.arrived << ',' << r.completed << ',' << r.refused
        << ',' << r.active_end << ',' << r.queued_end << ',' << r.output_arrived << ',' << r.output_served << ','
        << r.preemptions << ',' << r.requests_preempted << ',' << r.tokens_processed << ',' << r.tokens_wasted << ','
        << r.tokens_copied * kBytesPerToken << ',' << r.relocations << ',' << r.frag_blocked_admission_steps << ','
        << r.growth_failures_with_free << ',' << r.mean_wait << ',' << r.util << ',' << r.internal << ',';
    if (!std::isnan(r.ext_frag)) csv << r.ext_frag;
    csv << ',' << r.ext_pool_share << ',' << r.full_pool_samples << ',' << r.samples << ',' << r.concurrent << ','
        << r.max_concurrent << '\n';
}

int run(int argc, char** argv) {
    std::string out = "fragmentation_results.csv";
    size_t seeds = 25;
    bool seeds_given = false, quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--quick") {
            quick = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out = argv[++i];
        } else if (arg == "--seeds" && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value.empty() || value.size() > 6 || value.find_first_not_of("0123456789") != std::string::npos ||
                (seeds = std::stoul(value)) == 0) {
                std::cerr << "--seeds needs a positive integer\n";
                return 2;
            }
            seeds_given = true;
        } else {
            std::cerr << "usage: fragmentation_bench [--out PATH] [--seeds N] [--quick]\n";
            return arg == "--help" ? 0 : 2;
        }
    }
    SimParams sp;
    if (quick) {
        if (!seeds_given) seeds = 3;
        sp.horizon = 1000;
        sp.sample_from = 250;
    }

    self_check();
    std::ofstream csv(out);
    if (!csv) {
        std::cerr << "cannot write " << out << "\n";
        return 1;
    }
    csv << std::setprecision(10);
    write_header(csv);

    std::cout << "=== KV-CACHE FRAGMENTATION SIMULATION (not an engine measurement) ===\n"
              << "pool " << sp.pool_tokens << " tokens (" << sp.pool_tokens * kBytesPerToken << " bytes), max length "
              << sp.max_len << ", horizon " << sp.horizon << " steps, queue timeout " << sp.queue_timeout
              << " steps, seeds " << seeds << "\nHand-computed scenarios: passed\n";
    if (quick || seeds < 25) std::cout << "NOTE: reduced run; use at least 25 seeds and no --quick for conclusions.\n";

    Table table;
    for (Dist d : kDists) {
        const double mean_fp = mean_footprint(d);
        for (double load : kLoads) {
            for (uint64_t seed = 1; seed <= seeds; ++seed) {
                const std::vector<Request> trace = make_trace(d, load, seed, mean_fp, sp);
                for (const Policy& p : policies()) {
                    Result r;
                    for (const bool recompute : {false, true}) {
                        sp.recompute = recompute;
                        // The two modes only differ after a preemption, so a run
                        // without any is its own recompute result.
                        if (!recompute || r.preemptions > 0) r = simulate(trace, *p.make(sp), sp);
                        write_row(csv, d, load, seed, p, sp, r);
                        table[{recompute, d, load, p.name}].push_back(r);
                    }
                }
            }
        }
    }
    csv.close();
    if (!csv) {
        std::cerr << "error while writing " << out << "\n";
        return 1;
    }
    print_summary(table);
    std::cout << "\nNo leaks and all accounting checks passed in every run.\nCSV: " << out << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
