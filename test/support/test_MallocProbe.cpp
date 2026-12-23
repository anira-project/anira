// The counting malloc of the engine extent probes (support/malloc_probe.h), tested on its own: each
// interposed entry is counted with the bytes it asked for, a realloc to 0 bytes and a refused
// request (EINVAL, an overflowing array) are not, a request
// made inside a shared library (libstdc++'s operator new, the C library's strdup) is, another
// thread's request is the process's and not the counting thread's, and two counters at once abort.
// A count the probes compare against would otherwise hold for nothing if the interposition missed.

// posix_memalign, reallocarray and strdup are POSIX or GNU: declared by the C headers alone, not by
// <cstdlib> and <cstring> in namespace std; memalign, valloc and pvalloc by <malloc.h>.
#include <malloc.h>
#include <stdlib.h>  // NOLINT(modernize-deprecated-headers)
#include <string.h>  // NOLINT(modernize-deprecated-headers)

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <thread>

#include "gtest/gtest.h"
#include "malloc_probe.h"

namespace {

using anira_test::MallocCount;
using anira_test::MallocCounter;

// Every block a case makes is stored here before it is freed: a pointer that escapes into a
// volatile object keeps the compiler from eliding the allocation (clang removes a malloc whose
// block nobody reads).
void* volatile g_escape = nullptr;

void escape_and_free(void* block) {
    g_escape = block;
    std::free(g_escape);
    g_escape = nullptr;
}

TEST(MallocProbe, CountsEveryEntryWithItsBytes) {
    MallocCount process;
    MallocCount thread;
    {
        const MallocCounter counter;
        escape_and_free(std::malloc(100));
        escape_and_free(std::calloc(4, 25));
        void* grown = std::malloc(10);
        g_escape = grown;
        grown = std::realloc(grown, 200);
        escape_and_free(grown);
        void* aligned = nullptr;
        ASSERT_EQ(posix_memalign(&aligned, 64, 128), 0);
        escape_and_free(aligned);
        escape_and_free(std::aligned_alloc(64, 128));
        process = counter.process();
        thread = counter.this_thread();
    }
    EXPECT_EQ(process.m_requests, 6U);  // malloc, calloc, malloc, realloc, posix_memalign, aligned
    EXPECT_EQ(process.m_bytes, 100U + 100U + 10U + 200U + 128U + 128U);
    EXPECT_EQ(thread.m_requests, process.m_requests);
    EXPECT_EQ(thread.m_bytes, process.m_bytes);
}

TEST(MallocProbe, CountsTheArrayAndTheObsoleteEntries) {
    MallocCount process;
    {
        const MallocCounter counter;
        escape_and_free(reallocarray(nullptr, 4, 25));
        escape_and_free(memalign(64, 128));
        escape_and_free(valloc(128));
        escape_and_free(pvalloc(128));
        process = counter.process();
    }
    EXPECT_EQ(process.m_requests, 4U);
    EXPECT_EQ(process.m_bytes, 100U + 128U + 128U + 128U);  // what was asked, before any rounding
}

TEST(MallocProbe, ARefusedRequestIsNotCounted) {
    // Through volatile objects, so that no compiler sees the bad arguments as constants.
    const volatile std::size_t not_a_power_of_two = 3;
    const volatile std::size_t below_a_pointer = 2;
    const volatile std::size_t huge = SIZE_MAX;
    int posix_odd = 0;
    int posix_small = 0;
    void* aligned_odd = nullptr;
    void* array_overflow = nullptr;
    MallocCount process;
    {
        const MallocCounter counter;
        void* block = nullptr;
        posix_odd = posix_memalign(&block, not_a_power_of_two, 16);
        posix_small = posix_memalign(&block, below_a_pointer, 16);
        aligned_odd = std::aligned_alloc(not_a_power_of_two, 16);
        array_overflow = reallocarray(nullptr, huge, 2);
        process = counter.process();
    }
    EXPECT_EQ(posix_odd, EINVAL);
    EXPECT_EQ(posix_small, EINVAL);
    // The errno of aligned_alloc and reallocarray (EINVAL, ENOMEM) is not observable in an
    // optimised build: a compiler takes an allocator to touch no memory of its caller's, errno
    // included, and keeps a 0 stored before the call. The refusal is the null block.
    EXPECT_EQ(aligned_odd, nullptr);
    EXPECT_EQ(array_overflow, nullptr);
    EXPECT_EQ(process.m_requests, 0U);
}

TEST(MallocProbe, AReallocToZeroBytesFreesAndIsNotCounted) {
    void* block = std::malloc(32);
    g_escape = block;
    MallocCount process;
    {
        const MallocCounter counter;
        // Not a request: glibc frees the block (and returns NULL) for a size of 0.
        // NOLINTNEXTLINE(clang-analyzer-optin.portability.UnixAPI) the size of 0 is the case
        g_escape = std::realloc(block, 0);
        process = counter.process();
    }
    std::free(g_escape);
    g_escape = nullptr;
    EXPECT_EQ(process.m_requests, 0U);
}

TEST(MallocProbe, CountsTheRequestsMadeInsideASharedLibrary) {
    MallocCount process;
    {
        const MallocCounter counter;
        // libstdc++'s operator new and the C library's strdup call malloc from their own shared
        // libraries: interposed as the engines' runtimes are.
        const auto owned = std::make_unique<std::array<char, 48>>();
        g_escape = owned.get();
        escape_and_free(strdup("an engine's runtime allocates through these entries"));
        process = counter.process();
    }
    g_escape = nullptr;
    EXPECT_EQ(process.m_requests, 2U);
}

TEST(MallocProbe, AnotherThreadsRequestIsTheProcesssAlone) {
    std::atomic<int> step{0};
    // Started before the counter, so that its start's own requests are not counted.
    std::thread other([&step] {
        while (step.load(std::memory_order_acquire) != 1) { std::this_thread::yield(); }
        escape_and_free(std::malloc(64));
        step.store(2, std::memory_order_release);
    });
    MallocCount process;
    MallocCount thread;
    {
        const MallocCounter counter;
        step.store(1, std::memory_order_release);
        while (step.load(std::memory_order_acquire) != 2) { std::this_thread::yield(); }
        process = counter.process();
        thread = counter.this_thread();
    }
    other.join();
    EXPECT_EQ(process.m_requests, 1U);
    EXPECT_EQ(process.m_bytes, 64U);
    EXPECT_EQ(thread.m_requests, 0U);
}

TEST(MallocProbeDeathTest, TwoCountersAtOnceAbort) {
    EXPECT_DEATH(
        {
            const MallocCounter first;
            const MallocCounter second;
        },
        "");
}

}  // namespace
