#include <algorithm>
#include <atomic>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <unordered_map>
#include <vector>
#if defined(__unix__)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "../include/page_allocator.hpp"

using namespace llm_infra;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
        ++g_failures; \
    } \
} while (false)

#define CHECK_EQ(a, b) do { \
    ++g_checks; \
    auto _a = (a); auto _b = (b); \
    if (!(_a == _b)) { \
        std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #a << " == " << #b \
                  << " (actual: " << _a << " vs " << _b << ")\n"; \
        ++g_failures; \
    } \
} while (false)

#define CHECK_NOTHROW(expr) do { \
    ++g_checks; \
    try { (void)(expr); } catch (const std::exception& e) { \
        std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #expr \
                  << " threw " << typeid(e).name() << ": " << e.what() << "\n"; \
        ++g_failures; \
    } catch (...) { \
        std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #expr << " threw unknown\n"; \
        ++g_failures; \
    } \
} while (false)

#define CHECK_THROWS_AS(expr, exception_type) do { \
    ++g_checks; \
    bool _caught = false; std::string _what = "<none>"; std::string _type = "<none>"; \
    try { (void)(expr); } catch (const exception_type& e) { _caught = true; } \
    catch (const std::exception& e) { _type = typeid(e).name(); _what = e.what(); } \
    catch (...) { _type = "<non-std>"; } \
    if (!_caught) { \
        std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": expected " #exception_type \
                  << " from " #expr << " but got " << _type << " (" << _what << ")\n"; \
        ++g_failures; \
    } \
} while (false)

struct TestCase { const char* name; void (*fn)(); };

void run_test(const TestCase& tc) {
    int before = g_failures;
    try {
        tc.fn();
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << tc.name << ": uncaught " << typeid(e).name() << ": " << e.what() << "\n";
        ++g_failures;
    } catch (...) {
        std::cerr << "FAIL " << tc.name << ": uncaught unknown exception\n";
        ++g_failures;
    }
    if (g_failures == before) {
        std::cout << "PASS " << tc.name << "\n";
    } else {
        std::cout << "FAIL " << tc.name << " (" << (g_failures - before) << ")\n";
    }
}

// ---- B2: SequenceBlockTable release/destructor ----
void test_b2_destructor_does_not_throw() {
#if defined(__unix__)
    pid_t pid = fork();
    if (pid == 0) {
        PageAllocator alloc(2, 4, 4);
        {
            SequenceBlockTable table(alloc);
            table.append_token();
            alloc.free_block(0); // freed behind the table's back
        }
        _exit(0);
    }
    int status = 0;
    CHECK(pid > 0 && waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
}

void test_b2_release_reports_error_after_freeing_everything() {
    PageAllocator alloc(3, 1, 4);
    SequenceBlockTable table(alloc);
    for (int i = 0; i < 3; ++i) table.append_token(); // owns 0,1,2
    alloc.free_block(1);

    CHECK_THROWS_AS(table.release(), std::runtime_error);
    CHECK(table.get_physical_blocks().empty());
    CHECK_EQ(table.get_tokens_count(), static_cast<size_t>(0));
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(3));
    CHECK_NOTHROW(table.release());
}

void test_b2_table_rejects_unallocated_blocks() {
    PageAllocator alloc(2, 4, 4);
    SequenceBlockTable table(alloc);
    CHECK_THROWS_AS(table.append_block(0), std::runtime_error);
    CHECK(table.get_physical_blocks().empty());

    int a = alloc.allocate_block();
    table.append_block(a);
    CHECK_THROWS_AS(table.replace_block(a, 1), std::runtime_error);
    CHECK(table.get_physical_blocks() == std::vector<int>({a}));
    table.release();
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(2));
}

void test_b3_stale_table_release_after_free() {
    PageAllocator alloc(1, 4, 4);
    SequenceBlockTable table(alloc);
    table.append_token();
    alloc.free_block(0);
    int other = alloc.allocate_block();

    CHECK_NOTHROW(table.release());
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(0));
    CHECK_NOTHROW(alloc.free_block(other));
}

void test_h4_allocate_blocks_exception_safety() {
    PageAllocator alloc(3, 4, 4);
    alloc.allocate_block(); // 1 free left? total 3, allocated 1 -> 2 free
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(2));
    CHECK_THROWS_AS(alloc.allocate_blocks(5), std::runtime_error);
    // after exception, free count must be unchanged
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(2));
}

void test_h4_append_token_oom_no_leak() {
    PageAllocator alloc(1, 2, 4); // 1 block, 2 tokens per block
    SequenceBlockTable table(alloc);
    table.append_token(); // uses block 0, tokens=1
    table.append_token(); // fills block 0, tokens=2
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(0));
    // next append needs new block but none free
    size_t tokens_before = table.get_tokens_count();
    CHECK_THROWS_AS(table.append_token(), std::runtime_error);
    CHECK_EQ(table.get_tokens_count(), tokens_before);
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(0));
    table.release();
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(1));
}

void test_h4_constructor_invalid_args() {
    CHECK_THROWS_AS(PageAllocator(1, 0, 4), std::invalid_argument);
    CHECK_THROWS_AS(PageAllocator(1, 4, 0), std::invalid_argument);
}

void test_h4_overflow_size() {
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
    std::cerr << "  H4 overflow skipped under ASan (huge alloc is fatal by design)\n";
    return;
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__)
    std::cerr << "  H4 overflow skipped under ASan (huge alloc is fatal by design)\n";
    return;
#endif
    size_t huge = std::numeric_limits<size_t>::max() / 2;
#if defined(__unix__)
    pid_t pid = fork();
    if (pid == 0) {
        try {
            PageAllocator alloc(1, huge, 4);
            _exit(10);
        } catch (...) {
            _exit(20);
        }
    } else if (pid > 0) {
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status)) {
            int code = WEXITSTATUS(status);
            std::cerr << "  H4 overflow child exit=" << code << "\n";
            CHECK_EQ(code, 20);
        } else {
            std::cerr << "  H4 overflow child signaled/crashed status=" << status << "\n";
            CHECK(false);
        }
    } else {
        std::cerr << "  H4 overflow fork failed\n";
        CHECK(false);
    }
#else
    (void)huge;
#endif
}

void test_h5_moved_from_state() {
    PageAllocator alloc(4, 4, 4);
    SequenceBlockTable t(alloc);
    t.append_token();
    SequenceBlockTable moved(std::move(t));
    // Query methods should work on moved-from object
    CHECK(t.get_physical_blocks().empty());
    CHECK_EQ(t.get_tokens_count(), static_cast<size_t>(0));
    CHECK_NOTHROW(t.release());
    CHECK_NOTHROW(t.release()); // idempotent
    moved.release();
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(4));
}

void test_h5_append_on_moved_from() {
    PageAllocator alloc(4, 4, 4);
#if defined(__unix__)
    // Run in child: mutating operations on moved-from should throw logic_error
    pid_t pid = fork();
    if (pid == 0) {
        SequenceBlockTable t(alloc);
        SequenceBlockTable moved(std::move(t));
        try { t.append_block(0); _exit(30); } catch (const std::logic_error&) { _exit(31); } catch (...) { _exit(32); }
    } else if (pid > 0) {
        int status = 0; waitpid(pid, &status, 0);
        if (WIFEXITED(status)) {
            int code = WEXITSTATUS(status);
            std::cerr << "  H5 append_block on moved-from child exit=" << code << " (30=no throw/crash,31=logic_error,32=other)\n";
            CHECK_EQ(code, 31); // desired: throw logic_error cleanly
        } else {
            std::cerr << "  H5 append_block on moved-from crashed/signaled status=" << status << "\n";
            CHECK(false); // crash = not safe
        }
    }
    pid_t pid2 = fork();
    if (pid2 == 0) {
        SequenceBlockTable t(alloc);
        SequenceBlockTable moved(std::move(t));
        try { t.append_token(); _exit(30); } catch (const std::logic_error&) { _exit(31); } catch (...) { _exit(32); }
    } else if (pid2 > 0) {
        int status = 0; waitpid(pid2, &status, 0);
        if (WIFEXITED(status)) {
            int code = WEXITSTATUS(status);
            std::cerr << "  H5 append_token on moved-from child exit=" << code << "\n";
            CHECK_EQ(code, 31);
        } else {
            std::cerr << "  H5 append_token on moved-from crashed/signaled status=" << status << "\n";
            CHECK(false);
        }
    }
#else
    (void)alloc;
#endif
}

void test_h5_move_assign_releases_old() {
    PageAllocator alloc(4, 4, 4);
    SequenceBlockTable target(alloc);
    target.append_token();
    target.append_token();
    target.append_token();
    target.append_token();
    target.append_token(); // owns 0,1
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(2));
    SequenceBlockTable source(alloc);
    source.append_token(); // owns 2
    target = std::move(source);
    // old blocks 0,1 of target must be released; target now owns 2
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(3)); // 0,1,3 free; 2 owned
    target.release();
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(4));
}

void test_h5_self_move() {
    PageAllocator alloc(4, 4, 4);
    SequenceBlockTable t(alloc);
    t.append_token();

    const size_t tokens_before = t.get_tokens_count();
    const std::vector<int> blocks_before = t.get_physical_blocks();
    const size_t free_before = alloc.get_num_free_blocks();

    // Self-move through a reference so -Wself-move stays enabled (-Werror).
    auto& r = t;
    t = std::move(r);

    // A self-move must be a no-op: same tokens, same physical blocks, same pool.
    CHECK_EQ(t.get_tokens_count(), tokens_before);
    CHECK(t.get_physical_blocks() == blocks_before);
    CHECK_EQ(alloc.get_num_free_blocks(), free_before);

    // release() must free exactly the blocks the table owned and return the pool
    // to full. Any exception here fails the test (no catch-all).
    t.release();
    CHECK(t.get_physical_blocks().empty());
    CHECK_EQ(t.get_tokens_count(), static_cast<size_t>(0));
    CHECK_EQ(alloc.get_num_free_blocks(), alloc.get_total_blocks());
}

void test_h6_replace_block_no_refcount_change() {
    PageAllocator alloc(4, 4, 4);
    int a = alloc.allocate_block(); // ref 1
    int b = alloc.allocate_block(); // ref 1
    SequenceBlockTable table(alloc);
    table.append_block(a);
    // replace a with b in table: contract says no ref_count change, no free of old
    table.replace_block(a, b);
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(2));
    // a is still allocated (ref 1) but not in table; must be manually freed or leaked intentionally
    // table release will free b
    table.release();
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(3)); // b freed, a still ref1
    alloc.free_block(a);
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(4));
}

void test_boundaries_block_id() {
    PageAllocator alloc(2, 4, 4);
    int b = alloc.allocate_block();
    CHECK_THROWS_AS(alloc.free_block(-1), std::out_of_range);
    CHECK_THROWS_AS(alloc.free_block(2), std::out_of_range);
    CHECK_THROWS_AS(alloc.share_block(-1), std::out_of_range);
    CHECK_THROWS_AS(alloc.share_block(INT_MAX), std::out_of_range);
    alloc.free_block(b);
}

void test_full_cycle_exhaust_reuse() {
    PageAllocator alloc(4, 4, 4);
    std::vector<int> ids;
    for (int i = 0; i < 4; ++i) ids.push_back(alloc.allocate_block());
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(0));
    CHECK_THROWS_AS(alloc.allocate_block(), std::runtime_error);
    for (int id : ids) alloc.free_block(id);
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(4));
    ids.clear();
    for (int i = 0; i < 4; ++i) ids.push_back(alloc.allocate_block());
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(0));
    for (int id : ids) alloc.free_block(id);
    CHECK_EQ(alloc.get_num_free_blocks(), static_cast<size_t>(4));
}

void test_dump_state_no_throw() {
    PageAllocator alloc(2, 4, 4);
    int a = alloc.allocate_block();
    std::ostringstream oss;
    CHECK_NOTHROW(alloc.dump_state(oss));
    CHECK(!oss.str().empty());
    CHECK(oss.str().find("free_blocks=1") != std::string::npos);
    alloc.free_block(a);
}

void test_utilization_partial() {
    PageAllocator alloc(4, 4, 4);
    CHECK_EQ(alloc.get_utilization_percentage(), 0.0);
    alloc.allocate_block();
    double u = alloc.get_utilization_percentage();
    CHECK(u > 24.9 && u < 25.1);
}

void test_shared_prefix_block() {
    PageAllocator alloc(4, 4, 1);
    SequenceBlockTable first(alloc);
    for (int i = 0; i < 4; ++i) first.append_token();
    const int shared = first.get_physical_blocks()[0];

    SequenceBlockTable second(alloc);
    second.append_shared_block(shared);
    CHECK_EQ(second.get_tokens_count(), size_t{4});
    CHECK_EQ(alloc.get_ref_count(shared), 2);
    second.append_token();
    CHECK(second.get_physical_blocks()[1] != shared);

    // Only after full blocks, and only a live block; a failure changes nothing.
    CHECK_THROWS_AS(second.append_shared_block(shared), std::logic_error);
    CHECK_THROWS_AS(first.append_shared_block(3), std::runtime_error);
    CHECK_THROWS_AS(first.append_shared_block(4), std::out_of_range);
    CHECK_EQ(first.get_physical_blocks().size(), size_t{1});
    CHECK_EQ(alloc.get_ref_count(shared), 2);

    first.release();
    CHECK_EQ(alloc.get_ref_count(shared), 1);
    CHECK_EQ(alloc.get_num_free_blocks(), size_t{2});
    second.release();
    CHECK_EQ(alloc.get_ref_count(shared), 0);
    CHECK_EQ(alloc.get_num_free_blocks(), size_t{4});
}

} // namespace

int main() {
    std::vector<TestCase> tests = {
        {"h4_allocate_blocks_exception_safety", test_h4_allocate_blocks_exception_safety},
        {"h4_append_token_oom_no_leak", test_h4_append_token_oom_no_leak},
        {"h4_constructor_invalid_args", test_h4_constructor_invalid_args},
        {"h4_overflow_size", test_h4_overflow_size},
        {"h5_moved_from_state", test_h5_moved_from_state},
        {"h5_append_on_moved_from", test_h5_append_on_moved_from},
        {"h5_move_assign_releases_old", test_h5_move_assign_releases_old},
        {"h5_self_move", test_h5_self_move},
        {"h6_replace_block_no_refcount_change", test_h6_replace_block_no_refcount_change},
        {"boundaries_block_id", test_boundaries_block_id},
        {"full_cycle_exhaust_reuse", test_full_cycle_exhaust_reuse},
        {"dump_state_no_throw", test_dump_state_no_throw},
        {"utilization_partial", test_utilization_partial},
        {"b2_destructor_does_not_throw", test_b2_destructor_does_not_throw},
        {"b2_release_reports_error_after_freeing_everything", test_b2_release_reports_error_after_freeing_everything},
        {"b2_table_rejects_unallocated_blocks", test_b2_table_rejects_unallocated_blocks},
        {"b3_stale_table_release_after_free", test_b3_stale_table_release_after_free},
        {"shared_prefix_block", test_shared_prefix_block},
    };

    for (const auto& t : tests) run_test(t);

    std::cout << "allocator_audit_test: " << (tests.size() - 0) << " tests, "
              << g_checks << " checks, " << g_failures << " failures\n";
    if (g_failures) {
        std::cout << "allocator_audit_test: FAIL\n";
        return 1;
    }
    std::cout << "allocator_audit_test: PASS\n";
    return 0;
}
