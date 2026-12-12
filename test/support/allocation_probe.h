#ifndef ANIRA_TEST_SUPPORT_ALLOCATION_PROBE_H
#define ANIRA_TEST_SUPPORT_ALLOCATION_PROBE_H

// The allocator of the allocation suites (the executable test_allocation; test/CMakeLists.txt says
// where it is built and why not everywhere). allocation_probe.cpp replaces the global operator new
// and operator delete of that executable: every request a thread makes through them is counted for
// that thread, the n-th request of a thread can be made to fail, and the blocks alive in the
// process are counted. The requests are per thread because the thread under test is rarely the only
// one that runs: an add's warm-up runs on the inference threads beside it. The executable is
// white-box, so the library's objects are part of it and every allocation they make goes through
// these operators.

#include <cstdint>

namespace anira_test {

/// What the calling thread did through operator new. Thread-local, so that what another thread
/// allocates meanwhile is not counted and never fails, and constant-initialised, so that reading
/// it allocates nothing.
struct AllocationProbe {
    uint64_t m_requests = 0;  ///< calls of operator new, failed ones included
    uint64_t m_fail_in = 0;   ///< above 0: the request that many from now fails, once
    bool m_exempt = false;    ///< inside a part of a call whose requests are not failed
    uint64_t m_exempted = 0;  ///< the requests made there
};

/// The calling thread's probe.
extern constinit thread_local AllocationProbe t_probe;

/// The blocks operator new gave out and operator delete did not get back yet, of every thread.
int64_t live_blocks() noexcept;

}  // namespace anira_test

#endif  // ANIRA_TEST_SUPPORT_ALLOCATION_PROBE_H
