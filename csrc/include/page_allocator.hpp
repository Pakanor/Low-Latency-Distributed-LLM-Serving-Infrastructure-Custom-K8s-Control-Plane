#ifndef PAGE_ALLOCATOR_HPP
#define PAGE_ALLOCATOR_HPP

#include <vector>
#include <utility>
#include <queue>
#include <algorithm>
#include <stdexcept>
#include <ostream>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <limits>

namespace llm_infra {

struct Block {
    int id;
    int ref_count{0};
    // Changes every time the id is issued. Lets a holder tell its block from a
    // reissued id.
    uint64_t generation{0};
};

// Raw ids carry no owner: share_block/free_block on an id that was freed
// and reissued act on the new owner's block. SequenceBlockTable is protected by
// block generations; direct callers are not.
class PageAllocator {
public:
    PageAllocator(size_t total_blocks, size_t tokens_per_block, size_t bytes_per_token)
        : total_blocks_(total_blocks),
          tokens_per_block_(tokens_per_block),
          bytes_per_token_(bytes_per_token) {
        if (tokens_per_block == 0) {
            throw std::invalid_argument("tokens_per_block must be greater than 0");
        }
        if (bytes_per_token == 0) {
            throw std::invalid_argument("bytes_per_token must be greater than 0");
        }

        if (tokens_per_block > std::numeric_limits<size_t>::max() / bytes_per_token) {
            throw std::overflow_error("tokens_per_block * bytes_per_token overflows size_t");
        }

        constexpr size_t max_ids = static_cast<size_t>(std::numeric_limits<int>::max());
        if (total_blocks_ > max_ids) {
            throw std::overflow_error("total_blocks must fit in int block ids");
        }

        for (size_t i = 0; i < total_blocks_; ++i) {
            free_blocks_.push(static_cast<int>(i));
            blocks_.push_back(Block{static_cast<int>(i), 0, 0});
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

    void share_block(int block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        if (blocks_[block_id].ref_count <= 0) {
            throw std::runtime_error("Cannot share unallocated block " + std::to_string(block_id));
        }
        blocks_[block_id].ref_count++;
    }

    // share_block plus the block's generation, under one lock.
    uint64_t share_block_with_generation(int block_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        if (blocks_[block_id].ref_count <= 0) {
            throw std::runtime_error("Cannot share unallocated block " + std::to_string(block_id));
        }
        blocks_[block_id].ref_count++;
        return blocks_[block_id].generation;
    }

    // 0 for a free block.
    int get_ref_count(int block_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        return blocks_[block_id].ref_count;
    }

    // Drops one reference.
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
    // Returns false if it has since been reissued.
    bool free_block_if_current(int block_id, uint64_t generation) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_block_id(block_id);
        if (blocks_[block_id].generation != generation) {
            return false;
        }
        free_block_locked(block_id);
        return true;
    }

    size_t get_block_size() const { return tokens_per_block_; }

    size_t get_bytes_per_token() const { return bytes_per_token_; }

    size_t get_num_free_blocks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return free_blocks_.size();
    }

    size_t get_total_blocks() const { return total_blocks_; }

    void dump_state(std::ostream& os) const {
        std::lock_guard<std::mutex> lock(mutex_);
        os << "total_blocks=" << total_blocks_
           << " free_blocks=" << free_blocks_.size()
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
        blocks_[block_id].ref_count = 1;
        return block_id;
    }

    void free_block_locked(int block_id) {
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

    std::vector<Block> blocks_;
    std::queue<int> free_blocks_;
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

    // Adds a block already full of tokens, sharing it with its current owners.
    // Tokens after it go to a new block, so a shared block is never written.
    void append_shared_block(int block_id) {
        check_not_moved();
        if (tokens_count_ != physical_blocks_.size() * block_size_) {
            throw std::logic_error("A shared block must follow full blocks only");
        }
        reserve_one();
        push_block(block_id, allocator_->share_block_with_generation(block_id));
        tokens_count_ += block_size_;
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

    // Frees every block the table still owns and empties it. Blocks reissued
    // since are skipped. Throws only after the table is empty, if some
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