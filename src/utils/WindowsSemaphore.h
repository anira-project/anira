/*
 * anira::Semaphore's backend on Windows (Semaphore.h), private to the library: std::semaphore's
 * interface over a count, a kernel semaphore for the waiters the count parks, and a
 * high-resolution waitable timer (HighResolutionTimer.h) that ends a timed wait at its deadline.
 *
 * The MSVC STL's semaphore waits with WaitOnAddress, whose timeout ends on the system's timer
 * tick: a wait until a deadline 1 ms away returned 15-16 ms past it on the CI's images (#282).
 * Here a timed wait parks on the kernel semaphore and the timer at once, so a release still
 * wakes it at once and the deadline ends it within about half a millisecond.
 *
 * The count is the protocol of moodycamel::LightweightSemaphore: above zero the free units,
 * below zero minus the waiters parked or about to park. A try_acquire() is a compare-exchange on
 * the count, a release() an atomic add and, only when a waiter is parked, a ReleaseSemaphore. The
 * kernel objects are made with the semaphore, never by a wait: a done signal's semaphore is built
 * at the prepare with its chunk. The timer is the semaphore's, so one timed waiter at a time gets
 * the precise end (a done signal has one, its session's driver thread); several waiters stay
 * correct, each ending at its own deadline or later.
 *
 * Windows alone.
 */
#ifndef ANIRA_UTILS_WINDOWSSEMAPHORE_H
#define ANIRA_UTILS_WINDOWSSEMAPHORE_H

#if defined(_WIN32)

#include <atomic>
#include <chrono>
#include <cstddef>

#include "HighResolutionTimer.h"

namespace anira::detail {

class WindowsSemaphore {
public:
    /// A semaphore of `initial_count` free units. @throws std::bad_alloc when Windows refuses its
    /// kernel semaphore or its timer (no kernel resources left), as the native semaphore does for
    /// a refused Mach semaphore: the prepare reports ANIRA_ERROR_OUT_OF_MEMORY.
    explicit WindowsSemaphore(int initial_count);
    ~WindowsSemaphore();
    WindowsSemaphore(const WindowsSemaphore&) = delete;
    WindowsSemaphore& operator=(const WindowsSemaphore&) = delete;
    WindowsSemaphore(WindowsSemaphore&&) = delete;
    WindowsSemaphore& operator=(WindowsSemaphore&&) = delete;

    /// Adds a unit, and hands it to a parked waiter when there is one (the one system call).
    void release() noexcept;

    /// Takes a unit, parking until a release() brings one (a timed wait with a deadline far
    /// away, again until it gets one).
    void acquire() noexcept;

    /// Takes a unit if one is free; never waits and never calls the system.
    bool try_acquire() noexcept {
        std::ptrdiff_t count = m_count.load(std::memory_order::relaxed);
        while (count > 0) {
            if (m_count.compare_exchange_weak(count,
                                              count - 1,
                                              std::memory_order::acquire,
                                              std::memory_order::relaxed)) {
                return true;
            }
        }
        return false;
    }

    /// Takes a unit, parking until a release() brings one or `deadline` passes, whichever comes
    /// first. False at the deadline; a deadline that passed already is a poll (try_acquire()).
    bool try_acquire_until(std::chrono::steady_clock::time_point deadline) noexcept;

private:
    /// How a park ended.
    enum class Woken : unsigned char {
        Unit,    ///< a release's unit, taken
        Time,    ///< the timer's due time (or the tick of the fallback's timeout)
        Failed,  ///< the wait failed (a broken handle, never seen): no unit
    };

    /// Parks the calling thread, counted among the waiters, until a unit comes or `left` passed.
    Woken park(std::chrono::nanoseconds left) noexcept;

    /// After a wait that ended without a unit: leaves the waiters (false), unless a release()
    /// counted this one's wait already, whose unit this one then takes (true), parking in short
    /// steps until it is there.
    bool leave_or_take() noexcept;

    std::atomic<std::ptrdiff_t> m_count;
    void* m_parked = nullptr;  ///< the kernel semaphore (a HANDLE) the waiters park on
    HighResolutionTimer m_timer;
};

}  // namespace anira::detail

#endif  // _WIN32

#endif  // ANIRA_UTILS_WINDOWSSEMAPHORE_H
