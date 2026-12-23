#ifndef ANIRA_TEST_SUPPORT_MALLOC_PROBE_H
#define ANIRA_TEST_SUPPORT_MALLOC_PROBE_H

// The allocator count of the engine extent probes (the executable test_engine_extents;
// test/CMakeLists.txt says where it is built and why not everywhere). malloc_probe.cpp defines the
// C library's allocation entries in that executable (malloc, calloc, realloc, reallocarray,
// posix_memalign, aligned_alloc, memalign, valloc, pvalloc, and free), and ELF symbol
// interposition binds every call of the process to them: anira's, the C++ runtime's (operator
// new calls malloc through the PLT) and every engine runtime's shared library's, whose own
// allocators (LibTorch's CPU allocator, TensorFlow Lite's TfLiteIntArrayCreate, LiteRT's
// aligned_alloc) call these entries. Each request is counted while a MallocCounter lives and
// forwarded to glibc's own allocator (__libc_malloc and its siblings), so the counting allocates
// nothing itself. The counts are kept for the process and for the calling thread: an engine that
// hands work to a thread of its own allocates there.
//
// Why not the operator new replacement of test_allocation (support/allocation_probe.cpp): it sees
// C++ allocations alone, and the runtimes allocate through malloc, posix_memalign and
// aligned_alloc as well. Why not RealtimeSanitizer: it stops at the first lock or system call as
// well as at an allocation, and the question these probes answer is the allocation alone; its
// tree carries neither ExecuTorch nor TensorFlow Lite.

#include <cstdint>

namespace anira_test {

/// What the C library's allocator was asked while a MallocCounter lived.
struct MallocCount {
    uint64_t m_requests = 0;  ///< allocation requests: every entry but free
    uint64_t m_bytes = 0;     ///< the bytes those requests asked for
};

/// Counts the allocation requests of the process and of the constructing thread from its
/// construction to its destruction. One at a time: a second counter while one lives is a
/// programming error of the test (it aborts). Reading it allocates nothing.
class MallocCounter {
public:
    MallocCounter() noexcept;
    ~MallocCounter();
    MallocCounter(const MallocCounter&) = delete;
    MallocCounter& operator=(const MallocCounter&) = delete;
    MallocCounter(MallocCounter&&) = delete;
    MallocCounter& operator=(MallocCounter&&) = delete;

    /// Every thread's requests since the construction.
    MallocCount process() const noexcept;
    /// The constructing thread's requests since the construction (read on that thread).
    MallocCount this_thread() const noexcept;

private:
    MallocCount m_thread_start;
};

}  // namespace anira_test

#endif  // ANIRA_TEST_SUPPORT_MALLOC_PROBE_H
