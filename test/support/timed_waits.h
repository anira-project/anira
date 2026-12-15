#ifndef ANIRA_TEST_SUPPORT_TIMED_WAITS_H
#define ANIRA_TEST_SUPPORT_TIMED_WAITS_H

// How the suites' three bounds on a time (#282: Backoff.AOneMillisecondSleepEndsCloseToIt,
// SemaphoreTest.TryAcquireUntilEndsCloseToItsDeadline and
// WaitForChunkWindows.ASpinWaitSleepsOnTheSessionsTimer) time their waits of 1 ms, so that the
// bound holds beside the other test processes ctest runs at the same time (-j) and still fails a
// wait that ends on Windows' 15.6 ms timer tick:
// - The waiting thread runs at THREAD_PRIORITY_TIME_CRITICAL while it is timed, as an inference
//   thread does (tanh-lib's RealTime priority) and a host's audio thread at least does. Windows
//   gives a thread a timer wakes no priority boost: at normal priority it waits behind the busy
//   threads of the other tests (on the CI's Windows arm64 image, shared build, the median of 11
//   timed semaphore waits of 1 ms was 10.5 ms beside them, run 49590728000).
// - The bound is on the shortest wait. A load only lengthens a wait; a wait that ends on the tick
//   lasts about the whole tick once the thread is lined up with it, which the first wait, not
//   timed, does.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace anira_test {

/// The calling thread at THREAD_PRIORITY_TIME_CRITICAL while an object of this type lives, at its
/// priority before again after; nothing beside Windows.
class TimeCriticalScope {
public:
#if defined(_WIN32)
    TimeCriticalScope() : m_before(GetThreadPriority(GetCurrentThread())) {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    }
    ~TimeCriticalScope() {
        if (m_before != THREAD_PRIORITY_ERROR_RETURN) {
            SetThreadPriority(GetCurrentThread(), m_before);
        }
    }
#else
    TimeCriticalScope() = default;
    ~TimeCriticalScope() = default;
#endif
    TimeCriticalScope(const TimeCriticalScope&) = delete;
    TimeCriticalScope& operator=(const TimeCriticalScope&) = delete;
    TimeCriticalScope(TimeCriticalScope&&) = delete;
    TimeCriticalScope& operator=(TimeCriticalScope&&) = delete;

private:
#if defined(_WIN32)
    int m_before;
#endif
};

/// `count` waits of the calling thread, timed on the steady clock behind one more that is not,
/// the thread time critical meanwhile (TimeCriticalScope); the times, shortest first.
/// `wait(start)` is one wait, its deadline counted from `start`.
template <typename Wait>
std::vector<std::chrono::nanoseconds> timed_waits(int count, const Wait& wait) {
    const TimeCriticalScope priority;
    wait(std::chrono::steady_clock::now());
    std::vector<std::chrono::nanoseconds> waited;
    waited.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const auto start = std::chrono::steady_clock::now();
        wait(start);
        waited.emplace_back(std::chrono::steady_clock::now() - start);
    }
    std::ranges::sort(waited);
    return waited;
}

}  // namespace anira_test

#endif  // ANIRA_TEST_SUPPORT_TIMED_WAITS_H
