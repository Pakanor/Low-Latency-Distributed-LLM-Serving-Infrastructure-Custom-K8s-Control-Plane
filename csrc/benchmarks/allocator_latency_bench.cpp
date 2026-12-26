// Latency and thread-scaling microbenchmark for PageAllocator / SequenceBlockTable.
//
// Every operation is measured in two independent ways:
//
//   per-call  Each call sits between two steady_clock reads. This gives the
//             distribution (p50/p99/p99.9/max). A reading INCLUDES the cost of
//             one clock read. Nothing is subtracted: the same loop is run around
//             an empty operation ("timer_only") at the same thread count and is
//             reported next to the results. A percentile is flagged unresolved
//             when it does not exceed the same percentile of timer_only by at
//             least max(2 * clock step, timer_only p50), i.e. when less than
//             about half of the reading can be attributed to the operation.
//   batched   Many calls between two clock reads. This gives a mean in which the
//             clock contributes only batch_timer_share_ns (also reported).
//
// Implementations ("impl"):
//   page_allocator  the real allocator, through its public API only
//   mini_queue      mutex + refcount + std::queue<int>   (FIFO)
//   mini_stack      mutex + refcount + reserved vector   (LIFO)
// The mini_* pair differs only in the free list, so mini_queue - mini_stack is
// the effect of the container (and of FIFO vs LIFO reuse). page_allocator -
// mini_queue is everything else the real allocator does under its lock.
//
// Threads that finish early keep running the same workload, unrecorded, until
// all are done, so contention stays constant for the whole measurement.

#include "page_allocator.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifndef BENCH_CXXFLAGS
#define BENCH_CXXFLAGS "unknown"
#endif
#ifndef BENCH_BUILD_TYPE
#define BENCH_BUILD_TYPE "unknown"
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kBurst = 64;         // blocks held per thread in alloc/free
constexpr size_t kTokensPerBlock = 16;
constexpr size_t kSeqBlocks = 64;     // blocks per sequence in append_token
constexpr size_t kPairBatch = 1024;   // pairs per clock pair in batched mode
constexpr size_t kMinTailSamples = 10;

template <class T>
inline void keep(const T& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}

inline uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

inline uint32_t clamp_ns(uint64_t ns) {
    return static_cast<uint32_t>(std::min<uint64_t>(ns, std::numeric_limits<uint32_t>::max()));
}

// ---------------------------------------------------------------- baselines

struct QueueList {
    std::queue<int> q;
    void init(size_t) {}
    bool empty() const { return q.empty(); }
    void push(int id) { q.push(id); }
    int take() {
        int id = q.front();
        q.pop();
        return id;
    }
};

struct StackList {
    std::vector<int> v;
    void init(size_t n) { v.reserve(n); }
    bool empty() const { return v.empty(); }
    void push(int id) { v.push_back(id); }
    int take() {
        int id = v.back();
        v.pop_back();
        return id;
    }
};

template <class List>
class MiniAllocator {
public:
    MiniAllocator(size_t blocks, size_t tokens_per_block)
        : refs_(blocks, 0), tokens_per_block_(tokens_per_block) {
        list_.init(blocks);
        for (size_t i = 0; i < blocks; ++i) list_.push(static_cast<int>(i));
    }
    int allocate_block() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (list_.empty()) throw std::runtime_error("mini allocator: out of blocks");
        int id = list_.take();
        refs_[static_cast<size_t>(id)] = 1;
        return id;
    }
    void free_block(int id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (id < 0 || static_cast<size_t>(id) >= refs_.size()) throw std::out_of_range("mini allocator: bad id");
        int& refs = refs_[static_cast<size_t>(id)];
        if (refs <= 0) throw std::runtime_error("mini allocator: double free");
        if (--refs == 0) list_.push(id);
    }
    size_t tokens_per_block() const { return tokens_per_block_; }

private:
    std::mutex mutex_;
    List list_;
    std::vector<int> refs_;
    size_t tokens_per_block_;
};

// Minimal counterpart of SequenceBlockTable. It keeps the reserve(size+1) growth
// but no per-block generations, so for appends that cross a boundary the gap to
// page_allocator includes the real table's own bookkeeping (a second vector and a
// second lock acquisition). Compare free lists with mini_queue vs mini_stack.
template <class Alloc>
class MiniTable {
public:
    explicit MiniTable(Alloc& a) : alloc_(a), block_size_(a.tokens_per_block()) {}
    MiniTable(const MiniTable&) = delete;
    MiniTable& operator=(const MiniTable&) = delete;
    void append_token() {
        if (tokens_ % block_size_ == 0) {
            blocks_.reserve(blocks_.size() + 1);
            blocks_.push_back(alloc_.allocate_block());
        }
        ++tokens_;
    }
    void release() {
        for (int id : blocks_) alloc_.free_block(id);
        blocks_.clear();
        tokens_ = 0;
    }

private:
    Alloc& alloc_;
    size_t block_size_;
    size_t tokens_{0};
    std::vector<int> blocks_;
};

// ------------------------------------------------------ systems under test

struct RealSut {
    static constexpr const char* kName = "page_allocator";
    using Table = llm_infra::SequenceBlockTable;
    llm_infra::PageAllocator a;
    // No host swap pool: it is not part of the measured paths and costs memory.
    RealSut(size_t blocks, size_t tpb) : a(blocks, tpb, 1, 0) {}
};
struct QueueSut {
    static constexpr const char* kName = "mini_queue";
    using Table = MiniTable<MiniAllocator<QueueList>>;
    MiniAllocator<QueueList> a;
    QueueSut(size_t blocks, size_t tpb) : a(blocks, tpb) {}
};
struct StackSut {
    static constexpr const char* kName = "mini_stack";
    using Table = MiniTable<MiniAllocator<StackList>>;
    MiniAllocator<StackList> a;
    StackSut(size_t blocks, size_t tpb) : a(blocks, tpb) {}
};
struct NullSut {
    static constexpr const char* kName = "none";
    NullSut(size_t, size_t) {}
};

// Put the free list in random order, as after a long mixed run. A fresh list
// hands out ids 0,1,2,... which flatters the cache and the prefetcher.
template <class Sut>
void shuffle_pool(Sut& sut, size_t pool, uint64_t seed) {
    std::vector<int> ids(pool);
    for (auto& id : ids) id = sut.a.allocate_block();
    std::mt19937_64 rng(seed);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int id : ids) sut.a.free_block(id);
}
inline void shuffle_pool(NullSut&, size_t, uint64_t) {}

// After a run every block must be free exactly once.
template <class Sut>
void check_pool(Sut& sut, size_t pool) {
    std::vector<char> seen(pool, 0);
    for (size_t i = 0; i < pool; ++i) {
        size_t id = static_cast<size_t>(sut.a.allocate_block());
        if (id >= pool || seen[id]) throw std::logic_error("pool corrupted: duplicate or invalid block id");
        seen[id] = 1;
    }
    bool exhausted = false;
    try {
        sut.a.allocate_block();
    } catch (const std::runtime_error&) {
        exhausted = true;
    }
    if (!exhausted) throw std::logic_error("pool corrupted: more blocks than capacity");
}
inline void check_pool(NullSut&, size_t) {}

// --------------------------------------------------------------- recording

struct Channel {
    uint32_t* out{nullptr};
    size_t n{0};
    uint64_t batch_ns{0};
    uint64_t batch_ops{0};
    void sample(uint64_t ns) { out[n++] = clamp_ns(ns); }
    void batch(uint64_t ns, uint64_t ops) {
        batch_ns += ns;
        batch_ops += ops;
    }
};
using Recorder = std::array<Channel, 2>;

// ------------------------------------------------------------------ rounds
// A round is a fixed unit of work. kSamples is the number of per-call samples it
// writes to each channel (0 in batched rounds).

struct TimerRound {
    static constexpr std::array<size_t, 2> kSamples{kBurst, 0};
    template <class Sut>
    static void run(Sut&, Recorder& rec) {
        for (size_t i = 0; i < kBurst; ++i) {
            auto t0 = Clock::now();
            keep(i);
            auto t1 = Clock::now();
            rec[0].sample(ns_between(t0, t1));
        }
    }
};

struct AllocFreeCalls {
    static constexpr std::array<size_t, 2> kSamples{kBurst, kBurst};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        std::array<int, kBurst> held;
        for (int& slot : held) {
            auto t0 = Clock::now();
            int id = sut.a.allocate_block();
            keep(id);
            auto t1 = Clock::now();
            slot = id;
            rec[0].sample(ns_between(t0, t1));
        }
        for (int id : held) {
            auto t0 = Clock::now();
            sut.a.free_block(id);
            auto t1 = Clock::now();
            rec[1].sample(ns_between(t0, t1));
        }
    }
};

struct AllocFreeBatch {
    static constexpr std::array<size_t, 2> kSamples{0, 0};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        std::array<int, kBurst> held;
        auto t0 = Clock::now();
        for (int& slot : held) slot = sut.a.allocate_block();
        keep(held);
        auto t1 = Clock::now();
        for (int id : held) sut.a.free_block(id);
        auto t2 = Clock::now();
        rec[0].batch(ns_between(t0, t1), kBurst);
        rec[1].batch(ns_between(t1, t2), kBurst);
    }
};

struct PairCalls {
    static constexpr std::array<size_t, 2> kSamples{kBurst, 0};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        for (size_t i = 0; i < kBurst; ++i) {
            auto t0 = Clock::now();
            int id = sut.a.allocate_block();
            keep(id);
            sut.a.free_block(id);
            auto t1 = Clock::now();
            rec[0].sample(ns_between(t0, t1));
        }
    }
};

struct PairBatch {
    static constexpr std::array<size_t, 2> kSamples{0, 0};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        auto t0 = Clock::now();
        for (size_t i = 0; i < kPairBatch; ++i) {
            int id = sut.a.allocate_block();
            keep(id);
            sut.a.free_block(id);
        }
        auto t1 = Clock::now();
        rec[0].batch(ns_between(t0, t1), kPairBatch);
    }
};

// A new table per round: SequenceBlockTable grows its block vector as it goes,
// and a reused table would hide that cost. Construction and release are untimed.
struct AppendCalls {
    static constexpr std::array<size_t, 2> kSamples{kSeqBlocks, kSeqBlocks * (kTokensPerBlock - 1)};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        typename Sut::Table table(sut.a);
        for (size_t b = 0; b < kSeqBlocks; ++b) {
            for (size_t t = 0; t < kTokensPerBlock; ++t) {
                auto t0 = Clock::now();
                table.append_token();
                keep(table);
                auto t1 = Clock::now();
                rec[t == 0 ? 0 : 1].sample(ns_between(t0, t1));
            }
        }
        table.release();
    }
};

// Batched non-crossing appends: the 15 tokens after each crossing.
struct AppendInsideBatch {
    static constexpr std::array<size_t, 2> kSamples{0, 0};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        typename Sut::Table table(sut.a);
        for (size_t b = 0; b < kSeqBlocks; ++b) {
            table.append_token();
            keep(table);
            auto t0 = Clock::now();
            for (size_t t = 1; t < kTokensPerBlock; ++t) {
                table.append_token();
                keep(table);
            }
            auto t1 = Clock::now();
            rec[1].batch(ns_between(t0, t1), kTokensPerBlock - 1);
        }
        table.release();
    }
};

// Batched appends over one whole sequence. With tokens_per_block == 1 every
// append crosses a boundary; with 16 it is the amortised per-token cost.
template <size_t TokensPerBlock>
struct AppendSequenceBatch {
    static constexpr std::array<size_t, 2> kSamples{0, 0};
    template <class Sut>
    static void run(Sut& sut, Recorder& rec) {
        constexpr size_t tokens = kSeqBlocks * TokensPerBlock;
        typename Sut::Table table(sut.a);
        auto t0 = Clock::now();
        for (size_t t = 0; t < tokens; ++t) {
            table.append_token();
            keep(table);
        }
        auto t1 = Clock::now();
        rec[0].batch(ns_between(t0, t1), tokens);
        table.release();
    }
};

// ----------------------------------------------------------------- options

struct Options {
    std::string out;
    int reps{7};
    size_t ops{200000};
    std::vector<int> threads{1, 2, 4, 8};
    size_t pool{4096};
    bool pin{false};
    bool quick{false};
    bool smoke{false};
};

// CPUs this process may use, one per physical core first, then SMT siblings.
std::vector<int> pin_order() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    std::vector<int> first, rest;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return first;
    std::set<std::string> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        std::string key;
        if (!std::getline(f, key)) key = "cpu" + std::to_string(cpu);
        (cores.insert(key).second ? first : rest).push_back(cpu);
    }
    first.insert(first.end(), rest.begin(), rest.end());
    return first;
}

// ------------------------------------------------------------------ runner

struct RunResult {
    std::array<std::vector<uint32_t>, 2> samples;  // pooled over threads
    std::array<double, 2> batch_mean{{-1, -1}};    // ns per op as seen by a thread
    std::array<double, 2> batch_mops{{-1, -1}};    // summed over threads
};

template <class Round, class Sut>
void worker(Sut& sut, Recorder& rec, Recorder& scratch, size_t rounds, std::atomic<int>& waiting,
            std::atomic<int>& active) {
    auto spare_round = [&] {
        scratch[0].n = scratch[1].n = 0;
        Round::run(sut, scratch);
    };
    waiting.fetch_sub(1);
    while (waiting.load() > 0) std::this_thread::yield();
    const size_t warmup = std::max<size_t>(rounds / 10, 4);
    for (size_t r = 0; r < warmup; ++r) spare_round();
    for (size_t r = 0; r < rounds; ++r) Round::run(sut, rec);
    active.fetch_sub(1);
    while (active.load(std::memory_order_relaxed) > 0) spare_round();
}

template <class Round, class Sut>
RunResult run_threads(const Options& opt, int threads, size_t rounds, size_t tokens_per_block, uint64_t seed) {
    Sut sut(opt.pool, tokens_per_block);
    shuffle_pool(sut, opt.pool, seed);

    const size_t nthreads = static_cast<size_t>(threads);
    std::vector<Recorder> recs(nthreads);
    std::vector<std::array<std::vector<uint32_t>, 2>> spare(nthreads);
    std::vector<Recorder> scratch(nthreads);
    RunResult result;
    for (size_t c = 0; c < 2; ++c) {
        // Value-initialised, so every page is already faulted in.
        result.samples[c].assign(nthreads * rounds * Round::kSamples[c], 1);
        for (size_t t = 0; t < nthreads; ++t) {
            recs[t][c].out = result.samples[c].data() + t * rounds * Round::kSamples[c];
            spare[t][c].assign(Round::kSamples[c], 1);
            scratch[t][c].out = spare[t][c].data();
        }
    }

    static const std::vector<int> cpus = pin_order();
    std::atomic<int> waiting{threads};
    std::atomic<int> active{threads};
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (size_t t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t] {
            try {
                if (opt.pin && !cpus.empty()) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpus[t % cpus.size()], &set);
                    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
                        throw std::runtime_error("pinning failed");
                }
                // Thread-local copies: recorder counters of different threads
                // must not share a cache line.
                Recorder rec = recs[t];
                Recorder spare_rec = scratch[t];
                worker<Round>(sut, rec, spare_rec, rounds, waiting, active);
                recs[t] = rec;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FATAL: worker thread failed: %s\n", e.what());
                std::_Exit(3);
            }
        });
    }
    for (auto& th : pool) th.join();
    check_pool(sut, opt.pool);

    for (size_t c = 0; c < 2; ++c) {
        double mean_sum = 0, rate_sum = 0;
        bool any = false;
        for (const auto& rec : recs) {
            if (rec[c].n != rounds * Round::kSamples[c]) throw std::logic_error("sample count mismatch");
            if (rec[c].batch_ops == 0 || rec[c].batch_ns == 0) continue;
            any = true;
            double mean = static_cast<double>(rec[c].batch_ns) / static_cast<double>(rec[c].batch_ops);
            mean_sum += mean;
            rate_sum += 1e3 / mean;
        }
        if (any) {
            result.batch_mean[c] = mean_sum / threads;
            result.batch_mops[c] = rate_sum;
        }
    }
    return result;
}

// -------------------------------------------------------------- statistics

enum Metric { P50, P99, P999, MAX, CALL_MEAN, BATCH_MEAN, BATCH_MOPS, kMetrics };
constexpr std::array<const char*, kMetrics> kMetricNames{
    {"p50_ns", "p99_ns", "p999_ns", "max_ns", "call_mean_ns", "batch_mean_ns", "batch_throughput_mops"}};
using Values = std::array<double, kMetrics>;  // negative = not measured

Values empty_values() {
    Values v;
    v.fill(-1);
    return v;
}

// Nearest-rank percentiles, no interpolation.
void fill_percentiles(std::vector<uint32_t>& s, Values& v) {
    if (s.empty()) return;
    std::sort(s.begin(), s.end());
    auto rank = [&](size_t num, size_t den) {
        size_t r = (s.size() * num + den - 1) / den;
        return static_cast<double>(s[std::max<size_t>(r, 1) - 1]);
    };
    v[P50] = rank(50, 100);
    v[P99] = rank(99, 100);
    if (s.size() / 1000 >= kMinTailSamples) v[P999] = rank(999, 1000);
    v[MAX] = s.back();
    v[CALL_MEAN] = std::accumulate(s.begin(), s.end(), 0.0) / static_cast<double>(s.size());
}

struct Key {
    int threads;
    std::string op;
    std::string impl;
    bool operator<(const Key& o) const {
        return std::tie(threads, op, impl) < std::tie(o.threads, o.op, o.impl);
    }
};
struct Series {
    std::vector<Values> reps;
    size_t samples{0};
    double batch_size{0};
};
using Results = std::map<Key, Series>;

struct Spread {
    double median{-1}, lo{-1}, hi{-1};
};
Spread spread(const Series& s, size_t metric) {
    std::vector<double> v;
    for (const auto& r : s.reps)
        if (r[metric] >= 0) v.push_back(r[metric]);
    if (v.empty()) return {};
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    double median = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    return {median, v.front(), v.back()};
}

// Clock granularity: the smallest gap between two distinct values that back-to-back
// reads commonly (>= 0.1%) return. The smallest reading itself is not it: that is
// the cost of a read, already rounded to the granularity.
double clock_step_ns() {
    constexpr int kReads = 200000;
    std::map<uint64_t, int> counts;
    for (int i = 0; i < kReads; ++i) {
        auto a = Clock::now();
        auto b = Clock::now();
        ++counts[ns_between(a, b)];
    }
    uint64_t prev = 0, best = 0;
    for (const auto& [ns, count] : counts) {
        if (ns == 0 || count < kReads / 1000) continue;
        if (best == 0 || ns - prev < best) best = ns - prev;
        prev = ns;
    }
    return static_cast<double>(std::max<uint64_t>(best, 1));
}

// ------------------------------------------------------------- calibration
// Feed the per-call path an operation of known duration and check the output.

struct SpinRound {
    static constexpr std::array<size_t, 2> kSamples{100, 0};
    static constexpr uint64_t kShort = 500, kLong = 5000;  // 98% short, 2% long
    template <class Sut>
    static void run(Sut&, Recorder& rec) {
        for (size_t i = 0; i < 100; ++i) {
            const uint64_t target = i % 50 == 49 ? kLong : kShort;
            auto t0 = Clock::now();
            auto start = Clock::now();
            while (ns_between(start, Clock::now()) < target) {
            }
            auto t1 = Clock::now();
            rec[0].sample(ns_between(t0, t1));
        }
    }
};

bool calibrate(const Options& opt, double timer_p50, std::string& note) {
    RunResult r = run_threads<SpinRound, NullSut>(opt, 1, 100, kTokensPerBlock, 1);
    Values v = empty_values();
    fill_percentiles(r.samples[0], v);
    // The spin itself overshoots by up to a few clock reads.
    const double slack = 6 * timer_p50 + 50;
    bool ok = v[P50] >= SpinRound::kShort && v[P50] <= SpinRound::kShort + slack && v[P99] >= SpinRound::kLong;
    std::ostringstream os;
    os << "98% spins of " << SpinRound::kShort << " ns + 2% of " << SpinRound::kLong << " ns: p50=" << v[P50]
       << " p99=" << v[P99] << " (expected p50 in [" << SpinRound::kShort << ", " << SpinRound::kShort + slack
       << "], p99 >= " << SpinRound::kLong << ") " << (ok ? "PASS" : "FAIL");
    note = os.str();
    return ok;
}

// ------------------------------------------------------------- measurement

void record(Results& res, int threads, const char* op, const char* impl, RunResult& calls, size_t ch,
            double batch_mean, double batch_mops, double batch_size) {
    Values v = empty_values();
    fill_percentiles(calls.samples[ch], v);
    v[BATCH_MEAN] = batch_mean;
    v[BATCH_MOPS] = batch_mops;
    Series& s = res[Key{threads, op, impl}];
    s.reps.push_back(v);
    s.samples = calls.samples[ch].size();
    s.batch_size = batch_size;
}

template <class Sut>
void measure(const Options& opt, int threads, uint64_t seed, Results& res) {
    const size_t bursts = std::max<size_t>(opt.ops / kBurst, 1);
    const size_t seqs = std::max<size_t>(4 * opt.ops / (kSeqBlocks * kTokensPerBlock), 1);
    const size_t tpb = kTokensPerBlock;
    RunResult none;
    {
        auto calls = run_threads<AllocFreeCalls, Sut>(opt, threads, bursts, tpb, seed);
        auto batch = run_threads<AllocFreeBatch, Sut>(opt, threads, bursts, tpb, seed);
        record(res, threads, "allocate_block", Sut::kName, calls, 0, batch.batch_mean[0], batch.batch_mops[0], kBurst);
        record(res, threads, "free_block", Sut::kName, calls, 1, batch.batch_mean[1], batch.batch_mops[1], kBurst);
    }
    {
        auto calls = run_threads<PairCalls, Sut>(opt, threads, bursts, tpb, seed);
        auto batch = run_threads<PairBatch, Sut>(opt, threads, std::max<size_t>(opt.ops / kPairBatch, 1), tpb, seed);
        record(res, threads, "alloc_free_pair", Sut::kName, calls, 0, batch.batch_mean[0], batch.batch_mops[0],
               kPairBatch);
    }
    {
        auto calls = run_threads<AppendCalls, Sut>(opt, threads, seqs, tpb, seed);
        auto cross = run_threads<AppendSequenceBatch<1>, Sut>(opt, threads, bursts, 1, seed);
        auto inside = run_threads<AppendInsideBatch, Sut>(opt, threads, seqs, tpb, seed);
        auto whole = run_threads<AppendSequenceBatch<kTokensPerBlock>, Sut>(opt, threads, seqs, tpb, seed);
        record(res, threads, "append_token_cross", Sut::kName, calls, 0, cross.batch_mean[0], cross.batch_mops[0],
               kSeqBlocks);
        record(res, threads, "append_token_inside", Sut::kName, calls, 1, inside.batch_mean[1], inside.batch_mops[1],
               kTokensPerBlock - 1);
        record(res, threads, "append_token_amortised", Sut::kName, none, 0, whole.batch_mean[0], whole.batch_mops[0],
               kSeqBlocks * kTokensPerBlock);
    }
}

void measure_timer(const Options& opt, int threads, Results& res) {
    auto calls = run_threads<TimerRound, NullSut>(opt, threads, std::max<size_t>(opt.ops / kBurst, 1), 1, 1);
    record(res, threads, "timer_only", "none", calls, 0, -1, -1, 0);
}

// ---------------------------------------------------------------- metadata

std::string first_line(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    return std::getline(f, line) ? line : "unknown";
}

std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(": ");
            if (pos != std::string::npos) return line.substr(pos + 2);
        }
    return "unknown";
}

bool sanitized_build() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#else
    // GCC defines no macro for UBSan; rely on the recorded flags.
    return std::string(BENCH_CXXFLAGS).find("-fsanitize") != std::string::npos;
#endif
}

bool optimised_build() {
#ifdef __OPTIMIZE__
    return true;
#else
    return false;
#endif
}

// ------------------------------------------------------------------ output

bool resolved(double value, double timer_same, double timer_p50, double step) {
    return value >= 0 && timer_same >= 0 && value - timer_same >= std::max(2 * step, timer_p50);
}

std::string num(double v) {
    if (v < 0) return "";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", v);
    return buf;
}

using Metadata = std::vector<std::pair<std::string, std::string>>;

std::ofstream open_csv(const std::string& path, const Metadata& meta) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    for (const auto& [k, v] : meta) f << "# " << k << "=" << v << "\n";
    return f;
}

void write_csv(const Options& opt, const Results& res, const Metadata& meta, double step, unsigned hw) {
    auto f = open_csv(opt.out, meta);
    f << "threads,oversubscribed,op,impl,reps,samples_per_rep";
    for (size_t m = 0; m < kMetrics; ++m) {
        const std::string n = kMetricNames[m];
        f << "," << n << "," << n << "_rep_min," << n << "_rep_max";
        if (m <= MAX) f << "," << n << "_resolved";
    }
    f << ",timer_p50_ns,batch_timer_share_ns\n";
    for (const auto& [k, s] : res) {
        const Series& timer = res.at(Key{k.threads, "timer_only", "none"});
        const double t50 = spread(timer, P50).median;
        f << k.threads << "," << (static_cast<unsigned>(k.threads) > hw) << "," << k.op << "," << k.impl << ","
          << s.reps.size() << "," << s.samples;
        for (size_t m = 0; m < kMetrics; ++m) {
            Spread sp = spread(s, m);
            f << "," << num(sp.median) << "," << num(sp.lo) << "," << num(sp.hi);
            if (m > MAX) continue;
            f << ",";
            if (sp.median >= 0 && k.op != "timer_only")
                f << resolved(sp.median, spread(timer, m).median, t50, step);
        }
        f << "," << num(t50) << "," << (s.batch_size > 0 ? num(t50 / s.batch_size) : "") << "\n";
    }

    std::string raw = opt.out;
    const std::string ext = ".csv";
    if (raw.size() > ext.size() && raw.compare(raw.size() - ext.size(), ext.size(), ext) == 0)
        raw.resize(raw.size() - ext.size());
    raw += "_reps.csv";
    auto g = open_csv(raw, meta);
    g << "threads,op,impl,rep";
    for (auto n : kMetricNames) g << "," << n;
    g << "\n";
    for (const auto& [k, s] : res)
        for (size_t r = 0; r < s.reps.size(); ++r) {
            g << k.threads << "," << k.op << "," << k.impl << "," << r;
            for (double v : s.reps[r]) g << "," << num(v);
            g << "\n";
        }
    if (!f.flush() || !g.flush()) throw std::runtime_error("write failed: " + opt.out);
    std::cout << "\nwrote " << opt.out << " and " << raw << "\n";
}

void print_table(const Results& res, double step, unsigned hw) {
    std::cout << "\nMedian across repetitions. Per-call columns are raw readings that include one clock read.\n"
                 "'~' = unresolved: not clearly above the clock's own reading; use batch mean instead.\n"
                 "'[lo-hi]' = min and max of the batch mean across repetitions. 'timer/op' = clock cost inside it.\n"
                 "Mops/s = sum over threads of ops / time inside the batches.\n";
    int last = -1;
    for (const auto& [k, s] : res) {
        const Series& timer = res.at(Key{k.threads, "timer_only", "none"});
        const double t50 = spread(timer, P50).median;
        if (k.threads != last) {
            last = k.threads;
            std::printf("\n== %d thread(s)%s ==\n%-23s %-15s %9s %9s %9s %11s %10s %19s %9s %9s\n", k.threads,
                        static_cast<unsigned>(k.threads) > hw
                            ? " - OVERSUBSCRIBED: tails and max include scheduler preemption"
                            : "",
                        "op", "impl", "p50", "p99", "p99.9", "max", "batch mean", "[lo-hi]", "timer/op", "Mops/s");
        }
        std::printf("%-23s %-15s", k.op.c_str(), k.impl.c_str());
        for (size_t m = 0; m <= MAX; ++m) {
            double v = spread(s, m).median;
            char cell[32] = "-";
            if (v >= 0)
                std::snprintf(cell, sizeof(cell), "%s%.0f",
                              k.op == "timer_only" || resolved(v, spread(timer, m).median, t50, step) ? "" : "~", v);
            std::printf(" %*s", m == MAX ? 11 : 9, cell);
        }
        Spread b = spread(s, BATCH_MEAN);
        if (b.median >= 0) {
            char range[48];
            std::snprintf(range, sizeof(range), "[%.1f-%.1f]", b.lo, b.hi);
            std::printf(" %10.1f %19s %9.2f %9.2f", b.median, range, t50 / s.batch_size, spread(s, BATCH_MOPS).median);
        }
        std::printf("\n");
    }
    std::fflush(stdout);
}

// -------------------------------------------------------------------- main

void usage() {
    std::cout << "allocator_latency_bench [options]\n"
                 "  --out FILE        summary CSV; per-repetition values go to FILE_reps.csv\n"
                 "  --reps N          repetitions, at least 5 (default 7)\n"
                 "  --ops N           calls per thread and operation (default 200000; append uses 4x)\n"
                 "  --threads A,B     thread counts (default 1,2,4,8)\n"
                 "  --pool N          blocks in the pool (default 4096)\n"
                 "  --pin             pin threads, distinct physical cores first\n"
                 "  --quick           5 reps, 20000 ops\n"
                 "  --smoke           allow unoptimised/sanitizer builds and fewer reps; numbers are not valid\n";
}

size_t parse_count(const std::string& s) {
    if (s.empty() || s.size() > 9 || s.find_first_not_of("0123456789") != std::string::npos || std::stoul(s) == 0)
        throw std::invalid_argument("expected a positive integer, got '" + s + "'");
    return std::stoul(s);
}

Options parse(int argc, char** argv) {
    Options o;
    bool reps_set = false, ops_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[i];
        };
        if (a == "--out") {
            o.out = next();
        } else if (a == "--reps") {
            o.reps = static_cast<int>(parse_count(next()));
            reps_set = true;
        } else if (a == "--ops") {
            o.ops = parse_count(next());
            ops_set = true;
        } else if (a == "--pool") {
            o.pool = parse_count(next());
        } else if (a == "--threads") {
            o.threads.clear();
            std::stringstream ss(next());
            for (std::string item; std::getline(ss, item, ',');)
                o.threads.push_back(static_cast<int>(parse_count(item)));
            if (o.threads.empty()) throw std::invalid_argument("--threads is empty");
        } else if (a == "--pin") {
            o.pin = true;
        } else if (a == "--quick") {
            o.quick = true;
        } else if (a == "--smoke") {
            o.smoke = true;
        } else if (a == "--help" || a == "-h") {
            usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + a);
        }
    }
    if (o.quick) {
        if (!reps_set) o.reps = 5;
        if (!ops_set) o.ops = 20000;
    }
    if (o.reps < 5 && !o.smoke) throw std::invalid_argument("--reps must be at least 5 (or use --smoke)");
    // Each thread holds up to 64 blocks at a time in every workload.
    const size_t max_threads = static_cast<size_t>(*std::max_element(o.threads.begin(), o.threads.end()));
    if (o.pool < 2 * std::max(kBurst, kSeqBlocks) * max_threads)
        throw std::invalid_argument("--pool too small: need at least 128 blocks per thread");
    return o;
}

int run(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    // Fail before the run, not after it, if the output is not writable.
    if (!opt.out.empty() && !std::ofstream(opt.out, std::ios::app)) throw std::runtime_error("cannot write " + opt.out);
    const bool fit = optimised_build() && !sanitized_build();
    if (!fit) {
        std::cerr << "*** " << (sanitized_build() ? "SANITIZER" : "UNOPTIMISED")
                  << " BUILD: timings would be meaningless. ***\n";
        if (!opt.smoke) {
            std::cerr << "Refusing to run. Rebuild with -O2, or pass --smoke to test the harness only.\n";
            return 2;
        }
    }
    if (std::string(BENCH_BUILD_TYPE) != "Release")
        std::cerr << "*** WARNING: build type is '" << BENCH_BUILD_TYPE
                  << "', not Release. Do not publish these numbers. ***\n";
    const std::string load = first_line("/proc/loadavg");
    const bool quiet = std::atof(load.c_str()) <= 0.5;
    if (!quiet)
        std::cerr << "*** WARNING: load average is " << load.substr(0, load.find(' '))
                  << "; other processes will inflate tails and throughput error. ***\n";

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const double step = clock_step_ns();

    Results res;
    // Timer cost first, for the calibration; it is measured again in each rep.
    Results probe;
    measure_timer(opt, 1, probe);
    std::string calibration;
    const bool calibrated =
        calibrate(opt, spread(probe.at(Key{1, "timer_only", "none"}), P50).median, calibration);

    std::string thread_list;
    for (int t : opt.threads) thread_list += (thread_list.empty() ? "" : " ") + std::to_string(t);
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    const Metadata meta{
        {"benchmark", "allocator_latency_bench"},
        {"numbers_valid", fit && calibrated ? "1" : "0 (sanitizer/unoptimised build or failed calibration)"},
        {"quiet_machine", quiet ? "1" : "0 (load average above 0.5 at start)"},
        {"date_utc", stamp},
        {"cpu", cpu_model()},
        {"hardware_threads", std::to_string(hw)},
        {"governor", first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")},
        {"boost", first_line("/sys/devices/system/cpu/cpufreq/boost")},
        {"clocksource", first_line("/sys/devices/system/clocksource/clocksource0/current_clocksource")},
        {"loadavg_at_start", load},
        {"compiler", "GCC-compatible " __VERSION__},
        {"build_type", BENCH_BUILD_TYPE},
        {"cxxflags", BENCH_CXXFLAGS},
        {"reps", std::to_string(opt.reps)},
        {"ops_per_thread", std::to_string(opt.ops)},
        {"threads", thread_list},
        {"pool_blocks", std::to_string(opt.pool)},
        {"tokens_per_block", std::to_string(kTokensPerBlock)},
        {"pinned", opt.pin ? "1" : "0"},
        {"clock_step_ns", num(step)},
        {"timer_treatment", "per-call values include one clock read; nothing subtracted; see op=timer_only"},
        {"calibration", calibration},
    };
    for (const auto& [k, v] : meta) std::cout << k << ": " << v << "\n";
    std::cout << std::flush;

    for (int rep = 0; rep < opt.reps; ++rep) {
        std::cerr << "rep " << rep + 1 << "/" << opt.reps << "\n";
        const uint64_t seed = 1000 + static_cast<uint64_t>(rep);
        for (int threads : opt.threads) {
            measure_timer(opt, threads, res);
            // Rotate the order so that drift (heat, frequency) does not always
            // hit the same implementation.
            for (int i = 0; i < 3; ++i) {
                switch ((i + rep) % 3) {
                    case 0: measure<RealSut>(opt, threads, seed, res); break;
                    case 1: measure<QueueSut>(opt, threads, seed, res); break;
                    default: measure<StackSut>(opt, threads, seed, res); break;
                }
            }
        }
    }

    print_table(res, step, hw);
    if (!opt.out.empty()) write_csv(opt, res, meta, step, hw);
    if (!calibrated) {
        std::cerr << "*** CALIBRATION FAILED: " << calibration << " ***\n";
        return fit ? 4 : 0;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
