#ifndef PAGE_ALLOCATOR_HPP
#define PAGE_ALLOCATOR_HPP

#include <vector>
#include <utility>
#include <queue>
#include <unordered_map>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <ostream>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <memory>
#include <string>
#include <new>
#include <limits>

#ifndef LLM_INFRA_HIP_ENABLED
#define LLM_INFRA_HIP_ENABLED 0
#endif

#include "memory_backend.hpp"
#include "cpu_memory_backend.hpp"
#include "hip_zero_copy_memory_backend.hpp"

namespace llm_infra {

inline std::unique_ptr<MemoryBackend> make_default_memory_backend() {
#if LLM_INFRA_HIP_ENABLED
    return std::make_unique<HipZeroCopyMemoryBackend>();
#else
    return std::make_unique<CpuMemoryBackend>();
#endif
}

struct Block {
    int id;
    int ref_count{0};
    // Changes whenever ownership of the id moves: when it is issued and when its
    // content is swapped out. Lets a holder tell its block from a reissued id.
    uint64_t generation{0};
};

enum class CpuBlockState { FREE, USED };

// Swap contract:
//  - swap_out(gpu_id) returns a cpu_block_id. That id is the only handle to the
//    host slot; the slot stays reserved until swap_in(cpu_block_id) or
//    release_swapped_block(cpu_block_id), even if the GPU id is reissued. An
//    aborted sequence must call release_swapped_block or the slot leaks.
//  - The allocator moves ids, not bytes. swap_out puts the GPU id back in the free
//    list before the caller has copied it, and swap_in does the same with the host
//    slot. The caller must finish the copy before anyone else can allocate or swap,
//    i.e. hold its own lock around "swap + copy". For swap_in, also take
//    get_host_ptr(cpu_block_id) beforehand: it returns 0 once the slot is free.
//
// Raw ids carry no owner: share_block/free_block/swap_out on an id that was freed
// and reissued act on the new owner's block. SequenceBlockTable is protected by
// block generations; direct callers are not.
class PageAllocator {
public:
    PageAllocator(size_t total_blocks, size_t tokens_per_block, size_t bytes_per_token,
                  size_t total_cpu_blocks = 32,
                  std::unique_ptr<MemoryBackend> backend = nullptr)
        : total_blocks_(total_blocks),
          tokens_per_block_(tokens_per_block),
          bytes_per_token_(bytes_per_token),
          total_cpu_blocks_(total_cpu_blocks),
          backend_(backend ? std::move(backend) : make_default_memory_backend()) {
        if (tokens_per_block == 0) {
            throw std::invalid_argument("tokens_per_block must be greater than 0");
        }
        if (bytes_per_token == 0) {
            throw std::invalid_argument("bytes_per_token must be greater than 0");
        }

        if (tokens_per_block > std::numeric_limits<size_t>::max() / bytes_per_token) {
            throw std::overflow_error("tokens_per_block * bytes_per_token overflows size_t");
        }
        size_t block_size_bytes = tokens_per_block_ * bytes_per_token_;

        constexpr size_t max_ids = static_cast<size_t>(std::numeric_limits<int>::max());
        if (total_blocks_ > max_ids || total_cpu_blocks_ > max_ids) {
            throw std::overflow_error("total_blocks and total_cpu_blocks must fit in int block ids");
        }
        if (total_cpu_blocks_ > std::numeric_limits<size_t>::max() / block_size_bytes) {
            throw std::overflow_error("total_cpu_blocks * block_size_bytes overflows size_t");
        }

        for (size_t i = 0; i < total_blocks_; ++i) {
            free_blocks_.push(static_cast<int>(i));
            blocks_.push_back(Block{static_cast<int>(i), 0, 0});
        }

        cpu_block_ptrs_.resize(total_cpu_blocks_);
        cpu_block_states_.resize(total_cpu_blocks_, CpuBlockState::FREE);
        for (size_t i = 0; i < total_cpu_blocks_; ++i) {
            cpu_free_blocks_.push_back(static_cast<int>(i));
        }

        // Last, so that nothing can throw while the host pool is held: the
        // destructor does not run for a half-constructed object.
        if (total_cpu_blocks_ > 0) {
            size_t total_ram_bytes = total_cpu_blocks_ * block_size_bytes;
            base_host_ptr_ = static_cast<uint8_t*>(backend_->allocate_host_block(total_ram_bytes));
            if (!base_host_ptr_) {
                throw std::bad_alloc();
            }
            for (size_t i = 0; i < total_cpu_blocks_; ++i) {
                cpu_block_ptrs_[i] = base_host_ptr_ + (i * block_size_bytes);
            }
        }
    }

    ~PageAllocator() {
        if (base_host_ptr_) {
            backend_->free_host_block(base_host_ptr_);
            base_host_ptr_ = nullptr;
        }
    }
    PageAllocator(const PageAllocator&) = delete;
    PageAllocator& operator=(const PageAllocator&) = delete;

    int allocate_block() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (free_blocks_.empty()) {
            throw std::runtime_error("Out of Memory: No free VRAM pages available in KV-Cache pool!");
        }
        return issue_free_block();
    }

    // allocate_block plus the block's generation, under one lock.
    std::pair<int, uint64_t> allocate_block_with_generation() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (free_blocks_.empty()) {
            throw std::runtime_error("Out of Memory: No free VRAM pages available in KV-Cache pool!");
        }
        int block_id = issue_free_block();
        return {block_id, blocks_[block_id].generation};
    }

    std::vector<int> allocate_blocks(size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (free_blocks_.size() < count) {
            throw std::runtime_error("Out of Memory: Not enough free blocks available in KV-Cache pool!");
        }
        std::vector<int> allocated;
        allocated.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            allocated.push_back(issue_free_block());
        }
        return allocated;
    }

    // Forgets which host slot a GPU id was swapped to. The slot itself stays
    // reserved for the holder of its cpu_block_id. Not locked: internal use only.
    void cleanup_stale_cpu_mapping(int gpu_block_id) {
        gpu_to_cpu_map_.erase(gpu_block_id);
    }

    void share_block(int block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        if (blocks_[block_id].ref_count <= 0) {
            throw std::runtime_error("Cannot share unallocated block " + std::to_string(block_id));
        }
        blocks_[block_id].ref_count++;
    }

    // Drops one reference. On an id that was swapped out and not reissued yet, it
    // discards the host slot instead; prefer release_swapped_block for that, since
    // it does not depend on whether the id has been reissued.
    void free_block(int block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        free_block_locked(block_id);
    }

    // Generation of a live block, for free_block_if_current.
    uint64_t get_block_generation(int block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        if (blocks_[block_id].ref_count <= 0) {
            throw std::runtime_error("Block " + std::to_string(block_id) + " is not allocated");
        }
        return blocks_[block_id].generation;
    }

    // Drops one reference only if the id still names the block the caller saw.
    // Returns false if it has since been swapped out or reissued.
    bool free_block_if_current(int block_id, uint64_t generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        if (blocks_[block_id].generation != generation) {
            return false;
        }
        free_block_locked(block_id);
        return true;
    }

    int swap_out(int gpu_block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(gpu_block_id);

        if (blocks_[gpu_block_id].ref_count != 1) {
            throw std::runtime_error("Cannot swap out block with ref_count != 1");
        }

        if (total_cpu_blocks_ == 0) {
            throw std::runtime_error("Swap unsupported: no host pool configured (total_cpu_blocks == 0)");
        }

        if (cpu_free_blocks_.empty()) {
            throw std::runtime_error("OOM: Host RAM Block Pool exhausted during swap out");
        }

        int cpu_block_id = cpu_free_blocks_.back();
        cpu_free_blocks_.pop_back();
        cpu_block_states_[cpu_block_id] = CpuBlockState::USED;

        blocks_[gpu_block_id].ref_count = 0;
        ++blocks_[gpu_block_id].generation;
        free_blocks_.push(gpu_block_id);

        gpu_to_cpu_map_[gpu_block_id] = cpu_block_id;

        return cpu_block_id;
    }

    int swap_in(int cpu_block_id) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (total_cpu_blocks_ == 0) {
            throw std::runtime_error("Swap unsupported: no host pool configured (total_cpu_blocks == 0)");
        }

        if (static_cast<size_t>(cpu_block_id) >= total_cpu_blocks_) {
            throw std::out_of_range("CPU block ID out of range: " + std::to_string(cpu_block_id));
        }
        if (cpu_block_states_[cpu_block_id] != CpuBlockState::USED) {
            throw std::runtime_error("CPU block " + std::to_string(cpu_block_id) + " is not currently swapped out");
        }

        if (free_blocks_.empty()) {
            throw std::runtime_error("OOM: No free VRAM blocks available to swap in");
        }

        int new_vram_block = issue_free_block();

        cpu_block_states_[cpu_block_id] = CpuBlockState::FREE;
        cpu_free_blocks_.push_back(cpu_block_id);

        // Find and remove the reverse mapping
        for (auto it = gpu_to_cpu_map_.begin(); it != gpu_to_cpu_map_.end(); ++it) {
            if (it->second == cpu_block_id) {
                gpu_to_cpu_map_.erase(it);
                break;
            }
        }

        return new_vram_block;
    }

    // Host slot of a GPU id that was swapped out and not reissued yet. Once the id
    // is reissued it names another block, so this throws; keep the cpu_block_id
    // returned by swap_out instead of looking it up later.
    int get_cpu_block_id(int gpu_block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(gpu_block_id);
        auto it = gpu_to_cpu_map_.find(gpu_block_id);
        if (it == gpu_to_cpu_map_.end()) {
            throw std::runtime_error("Block " + std::to_string(gpu_block_id) + " is not swapped out");
        }
        return it->second;
    }

    // Discards swapped-out content without swapping it back in.
    void release_swapped_block(int cpu_block_id) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (total_cpu_blocks_ == 0) {
            throw std::runtime_error("Swap unsupported: no host pool configured (total_cpu_blocks == 0)");
        }

        if (static_cast<size_t>(cpu_block_id) >= total_cpu_blocks_) {
            throw std::out_of_range("CPU block ID out of range: " + std::to_string(cpu_block_id));
        }
        if (cpu_block_states_[cpu_block_id] != CpuBlockState::USED) {
            throw std::runtime_error("CPU block " + std::to_string(cpu_block_id) + " is not currently swapped out");
        }

        cpu_block_states_[cpu_block_id] = CpuBlockState::FREE;
        cpu_free_blocks_.push_back(cpu_block_id);

        for (auto it = gpu_to_cpu_map_.begin(); it != gpu_to_cpu_map_.end(); ++it) {
            if (it->second == cpu_block_id) {
                gpu_to_cpu_map_.erase(it);
                break;
            }
        }
    }

    uintptr_t get_host_ptr(int cpu_block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);

        if (static_cast<size_t>(cpu_block_id) >= total_cpu_blocks_) {
            throw std::out_of_range("CPU block ID out of range: " + std::to_string(cpu_block_id));
        }
        if (cpu_block_states_[cpu_block_id] != CpuBlockState::USED) {
            return 0;
        }
        return reinterpret_cast<uintptr_t>(cpu_block_ptrs_[cpu_block_id]);
    }

    
    [[deprecated("Returns host pool base pointer; use get_host_ptr(cpu_block_id) for per-block access")]]
    uintptr_t get_device_ptr(int gpu_block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(gpu_block_id);
        if (!backend_->is_zero_copy() || !base_host_ptr_) {
            return 0;
        }
        if (auto* hip_backend = dynamic_cast<const HipZeroCopyMemoryBackend*>(backend_.get())) {
            return hip_backend->get_device_view(base_host_ptr_);
        }
        return reinterpret_cast<uintptr_t>(base_host_ptr_);
    }

    size_t get_block_size() const { return tokens_per_block_; }

    size_t get_bytes_per_token() const { return bytes_per_token_; }

    size_t get_host_pool_bytes() const { return total_cpu_blocks_ * tokens_per_block_ * bytes_per_token_; }

    size_t get_num_free_blocks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return free_blocks_.size();
    }

    size_t get_num_free_cpu_blocks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return cpu_free_blocks_.size();
    }

    size_t get_total_blocks() const { return total_blocks_; }

    void dump_state(std::ostream& os) const {
        std::lock_guard<std::mutex> lock(mutex_);
        os << "total_blocks=" << total_blocks_
           << " free_blocks=" << free_blocks_.size()
           << " cpu_free=" << cpu_free_blocks_.size()
           << " cpu_total=" << total_cpu_blocks_
           << " swapped=" << (total_cpu_blocks_ - cpu_free_blocks_.size())
           << " ref_counts>0={";
        bool first = true;
        for (size_t i = 0; i < blocks_.size(); ++i) {
            if (blocks_[i].ref_count > 0) {
                if (!first) os << ",";
                os << i << ":" << blocks_[i].ref_count;
                first = false;
            }
        }
        os << "}";
    }

    bool is_zero_copy() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return backend_->is_zero_copy();
    }

    double get_utilization_percentage() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (total_blocks_ == 0) return 0.0;
        return 100.0 * (total_blocks_ - free_blocks_.size()) / total_blocks_;
    }

private:
    void validate_block_id(int block_id) const {
        if (block_id < 0 || static_cast<size_t>(block_id) >= total_blocks_) {
            throw std::out_of_range("Block ID out of range: " + std::to_string(block_id));
        }
    }

    // The two helpers below expect mutex_ to be held.
    int issue_free_block() {
        int block_id = free_blocks_.front();
        free_blocks_.pop();
        ++blocks_[block_id].generation;
        cleanup_stale_cpu_mapping(block_id);
        blocks_[block_id].ref_count = 1;
        return block_id;
    }

    void free_block_locked(int block_id) {
        auto it = gpu_to_cpu_map_.find(block_id);
        if (it != gpu_to_cpu_map_.end()) {
            int cpu_block_id = it->second;
            if (blocks_[block_id].ref_count == 0 &&
                static_cast<size_t>(cpu_block_id) < total_cpu_blocks_ &&
                cpu_block_states_[cpu_block_id] == CpuBlockState::USED) {
                cpu_block_states_[cpu_block_id] = CpuBlockState::FREE;
                cpu_free_blocks_.push_back(cpu_block_id);
                gpu_to_cpu_map_.erase(it);
                return;
            }
        }

        if (blocks_[block_id].ref_count <= 0) {
            throw std::runtime_error("Double-free or free on unallocated block detected: ID " + std::to_string(block_id));
        }

        blocks_[block_id].ref_count--;
        if (blocks_[block_id].ref_count == 0) {
            free_blocks_.push(block_id);
        }
    }

    size_t total_blocks_;
    size_t tokens_per_block_;
    size_t bytes_per_token_;
    size_t total_cpu_blocks_;
    uint8_t* base_host_ptr_{nullptr};

    std::unique_ptr<MemoryBackend> backend_;
    std::vector<void*> cpu_block_ptrs_;
    std::vector<CpuBlockState> cpu_block_states_;

    std::vector<Block> blocks_;
    std::queue<int> free_blocks_;
    std::vector<int> cpu_free_blocks_;
    std::unordered_map<int, int> gpu_to_cpu_map_;
    mutable std::mutex mutex_;
};

// Not thread-safe: callers must serialise access to one table. The Python bindings
// do so by keeping the GIL.
class SequenceBlockTable {
public:
    explicit SequenceBlockTable(PageAllocator& allocator)
        : allocator_(&allocator), block_size_(allocator.get_block_size()) {}

    SequenceBlockTable(const SequenceBlockTable&) = delete;
    SequenceBlockTable& operator=(const SequenceBlockTable&) = delete;

    SequenceBlockTable(SequenceBlockTable&& other) noexcept
        : allocator_(other.allocator_),
          block_size_(other.block_size_),
          tokens_count_(other.tokens_count_),
          physical_blocks_(std::move(other.physical_blocks_)),
          generations_(std::move(other.generations_)) {
        other.allocator_ = nullptr;
        other.tokens_count_ = 0;
    }

    SequenceBlockTable& operator=(SequenceBlockTable&& other) noexcept {
        if (this != &other) {
            drop_blocks();
            allocator_ = other.allocator_;
            block_size_ = other.block_size_;
            tokens_count_ = other.tokens_count_;
            physical_blocks_ = std::move(other.physical_blocks_);
            generations_ = std::move(other.generations_);
            other.allocator_ = nullptr;
            other.tokens_count_ = 0;
        }
        return *this;
    }

    ~SequenceBlockTable() {
        drop_blocks();
    }

    // Takes over one reference to an allocated block.
    void append_block(int block_id) {
        check_not_moved();
        uint64_t generation = allocator_->get_block_generation(block_id);
        reserve_one();
        push_block(block_id, generation);
    }

    void replace_block(int old_block_id, int new_block_id) {
        check_not_moved();
        uint64_t generation = allocator_->get_block_generation(new_block_id);
        auto it = std::find(physical_blocks_.begin(), physical_blocks_.end(), old_block_id);
        if (it == physical_blocks_.end()) {
            throw std::runtime_error("Block ID " + std::to_string(old_block_id) + " not found in block table");
        }
        *it = new_block_id;
        generations_[it - physical_blocks_.begin()] = generation;
    }

    void append_token() {
        check_not_moved();
        if (tokens_count_ % block_size_ == 0) {
            reserve_one();
            auto [new_block, generation] = allocator_->allocate_block_with_generation();
            push_block(new_block, generation);
        }
        tokens_count_++;
    }

    // Frees every block the table still owns and empties it. Blocks that were
    // swapped out or reissued since are skipped; a swapped-out host slot belongs to
    // the holder of its cpu_block_id. Throws only after the table is empty, if some
    // block had already been freed by someone else.
    void release() {
        int failed_block = drop_blocks();
        if (failed_block >= 0) {
            throw std::runtime_error("Double-free or free on unallocated block detected: ID " +
                                     std::to_string(failed_block));
        }
    }

    const std::vector<int>& get_physical_blocks() const {
        return physical_blocks_;
    }

    size_t get_tokens_count() const {
        return tokens_count_;
    }

private:
    void check_not_moved() const {
        if (allocator_ == nullptr) {
            throw std::logic_error("SequenceBlockTable used after move");
        }
    }

    // Makes room up front so push_block cannot throw. Doubles the capacity:
    // reserve(size + 1) would reallocate on every new block.
    void reserve_one() {
        const size_t size = physical_blocks_.size();
        if (size == physical_blocks_.capacity()) physical_blocks_.reserve(size ? size * 2 : 8);
        if (size == generations_.capacity()) generations_.reserve(size ? size * 2 : 8);
    }

    void push_block(int block_id, uint64_t generation) noexcept {
        physical_blocks_.push_back(block_id);
        generations_.push_back(generation);
    }

    // Empties the table. Returns the first block that could not be freed, or -1.
    int drop_blocks() noexcept {
        int failed_block = -1;
        if (allocator_ != nullptr) {
            for (size_t i = 0; i < physical_blocks_.size(); ++i) {
                try {
                    allocator_->free_block_if_current(physical_blocks_[i], generations_[i]);
                } catch (const std::exception&) {
                    if (failed_block < 0) failed_block = physical_blocks_[i];
                }
            }
            physical_blocks_.clear();
            generations_.clear();
            tokens_count_ = 0;
        }
        return failed_block;
    }

    PageAllocator* allocator_{nullptr};
    size_t block_size_;
    size_t tokens_count_{0};
    std::vector<int> physical_blocks_;
    std::vector<uint64_t> generations_;  // parallel to physical_blocks_
};

} 

#endif