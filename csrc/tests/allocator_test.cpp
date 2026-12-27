#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../include/page_allocator.hpp"

using namespace llm_infra;

namespace {

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": "        \
                      << #cond << "\n";                                        \
            ++failures;                                                        \
        }                                                                      \
    } while (false)

#define CHECK_THROWS_AS(expr, exception_type)                                  \
    do {                                                                       \
        bool caught = false;                                                   \
        try {                                                                  \
            (void)(expr);                                                      \
        } catch (const exception_type&) {                                      \
            caught = true;                                                     \
        } catch (...) {                                                        \
        }                                                                      \
        if (!caught) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                 \
                      << ": expected " #exception_type " from " #expr "\n";    \
            ++failures;                                                        \
        }                                                                      \
    } while (false)

void test_page_allocator_geometry() {
    PageAllocator alloc(4, 4, 4);
    CHECK(alloc.get_total_blocks() == 4);
    CHECK(alloc.get_block_size() == 4);
    CHECK(alloc.get_bytes_per_token() == 4);
    CHECK(alloc.get_num_free_blocks() == 4);
    CHECK(alloc.get_utilization_percentage() == 0.0);
}

// Without the check these allocate tens of GB; run under `ulimit -v` if changing it.
void test_block_counts_must_fit_int_ids() {
    const size_t too_many = static_cast<size_t>(std::numeric_limits<int>::max()) + 1;
    CHECK_THROWS_AS((PageAllocator(too_many, 4, 4)), std::overflow_error);
}

void test_allocation_refcounts_and_errors() {
    PageAllocator alloc(3, 4, 4);
    int first = alloc.allocate_block();
    int second = alloc.allocate_block();
    CHECK(first == 0);
    CHECK(second == 1);
    CHECK(alloc.get_num_free_blocks() == 1);

    alloc.share_block(first);
    CHECK(alloc.get_num_free_blocks() == 1);
    alloc.free_block(first);
    CHECK(alloc.get_num_free_blocks() == 1);
    alloc.free_block(first);
    CHECK(alloc.get_num_free_blocks() == 2);
    CHECK_THROWS_AS(alloc.free_block(first), std::runtime_error);
    CHECK_THROWS_AS(alloc.share_block(first), std::runtime_error);

    auto batch = alloc.allocate_blocks(2);
    CHECK(batch.size() == 2);
    CHECK(alloc.get_num_free_blocks() == 0);
    CHECK_THROWS_AS(alloc.allocate_block(), std::runtime_error);
    CHECK_THROWS_AS(alloc.allocate_blocks(1), std::runtime_error);

    for (int block_id : batch) {
        alloc.free_block(block_id);
    }
    alloc.free_block(second);
    CHECK(alloc.get_num_free_blocks() == 3);
}

void test_sequence_block_table_append_and_release_without_argument() {
    PageAllocator alloc(8, 4, 4);
    {
        SequenceBlockTable table(alloc);
        for (int i = 0; i < 5; ++i) {
            table.append_token();
        }
        CHECK(table.get_physical_blocks() == std::vector<int>({0, 1}));
        CHECK(table.get_tokens_count() == 5);
        CHECK(alloc.get_num_free_blocks() == 6);

        table.release();
        CHECK(table.get_physical_blocks().empty());
        CHECK(table.get_tokens_count() == 0);
        CHECK(alloc.get_num_free_blocks() == 8);

        table.release();
        CHECK(alloc.get_num_free_blocks() == 8);
    }
    CHECK(alloc.get_num_free_blocks() == 8);
}

void test_sequence_block_table_append_token_allocates_blocks() {
    PageAllocator alloc(4, 4, 4);
    SequenceBlockTable table(alloc);
    for (int i = 0; i < 4; ++i) {
        table.append_token();
    }
    CHECK(table.get_tokens_count() == 4);
    CHECK(table.get_physical_blocks() == std::vector<int>({0}));

    table.append_token();
    CHECK(table.get_tokens_count() == 5);
    CHECK(table.get_physical_blocks() == std::vector<int>({0, 1}));
    CHECK(alloc.get_num_free_blocks() == 2);

    table.release();
    CHECK(alloc.get_num_free_blocks() == 4);
}

void test_sequence_block_table_validation() {
    PageAllocator alloc(8, 4, 4);
    SequenceBlockTable table(alloc);
    CHECK_THROWS_AS(table.append_block(-1), std::out_of_range);
    CHECK_THROWS_AS(table.append_block(8), std::out_of_range);

    int old_block = alloc.allocate_block();
    int new_block = alloc.allocate_block();
    table.append_block(old_block);
    CHECK_THROWS_AS(table.replace_block(old_block, 8), std::out_of_range);
    CHECK_THROWS_AS(table.replace_block(99, new_block), std::runtime_error);
    table.replace_block(old_block, new_block);
    CHECK(table.get_physical_blocks() == std::vector<int>({new_block}));

    table.release();
    alloc.free_block(old_block);
    CHECK(alloc.get_num_free_blocks() == 8);
}

void test_sequence_block_table_move_ctor_and_move_assignment() {
    PageAllocator alloc(4, 4, 4);

    SequenceBlockTable first(alloc);
    for (int i = 0; i < 5; ++i) {
        first.append_token();
    }
    SequenceBlockTable moved(std::move(first));
    CHECK(moved.get_physical_blocks() == std::vector<int>({0, 1}));
    CHECK(alloc.get_num_free_blocks() == 2);
    moved.release();
    CHECK(alloc.get_num_free_blocks() == 4);

    SequenceBlockTable source(alloc);
    for (int i = 0; i < 5; ++i) {
        source.append_token();
    }

    SequenceBlockTable target(alloc);
    target.append_token();

    target = std::move(source);
    CHECK(target.get_physical_blocks() == std::vector<int>({2, 3}));
    CHECK(alloc.get_num_free_blocks() == 2);

    target.release();
    CHECK(alloc.get_num_free_blocks() == 4);
}

void test_allocator_edge_cases() {
    CHECK_THROWS_AS((PageAllocator(1, 0, 4)), std::invalid_argument);
    CHECK_THROWS_AS((PageAllocator(1, 4, 0)), std::invalid_argument);

    PageAllocator empty(0, 4, 4);
    CHECK(empty.get_num_free_blocks() == 0);
    CHECK(empty.get_utilization_percentage() == 0.0);
    CHECK_THROWS_AS(empty.allocate_block(), std::runtime_error);

    PageAllocator one(1, 4, 4);
    int block = one.allocate_block();
    CHECK_THROWS_AS(one.allocate_block(), std::runtime_error);
    one.share_block(block);
    one.free_block(block);
}

}  // namespace

int main() {
    test_page_allocator_geometry();
    test_block_counts_must_fit_int_ids();
    test_allocation_refcounts_and_errors();
    test_sequence_block_table_append_and_release_without_argument();
    test_sequence_block_table_append_token_allocates_blocks();
    test_sequence_block_table_validation();
    test_sequence_block_table_move_ctor_and_move_assignment();
    test_allocator_edge_cases();

    if (failures != 0) {
        std::cerr << "allocator_test: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "allocator_test: PASS\n";
    return 0;
}
