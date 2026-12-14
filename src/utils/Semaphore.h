#ifndef ANIRA_SEMAPHORE_H
#define ANIRA_SEMAPHORE_H

#include <chrono>

/**
 * Decide which semaphore implementation backs anira::Semaphore. What matters is the timed wait:
 * it must end at its deadline, not a share of the wait after it, and a release must wake it at
 * once (#281).
 *
 * - Linux, Android and Apple platforms: detail::NativeSemaphore (src/utils/NativeSemaphore.h),
 *   an atomic count over the operating system's wait (a futex with an absolute CLOCK_MONOTONIC
 *   deadline, a Mach semaphore). The standard libraries' timed waits there sleep half the time
 *   waited so far per round, unclamped to the deadline and deaf to a release: libstdc++'s once
 *   its first 16 spin rounds outlast 4 us, libc++'s always (the file comment there has the code
 *   and the measurements). It needs no OS release either, where libc++'s std::counting_semaphore
 *   needs macOS 11.0 / iOS 14.0.
 * - Elsewhere (Windows, WebAssembly): std::binary_semaphore. The MSVC STL's timed wait is
 *   WaitOnAddress with a timeout, which a release wakes at once (its deadline ends on the
 *   system's timer tick, #282). On WebAssembly it is libc++'s polling wait: the driver thread
 *   there is the audio worklet or the page's main thread, neither of which may block, and its
 *   waits spin (driver_wait resolves to ANIRA_WAIT_SPIN_BACKOFF there).
 *
 * Define ANIRA_NATIVE_SEMAPHORE=0 to use std::binary_semaphore everywhere.
 */
#if !defined(ANIRA_NATIVE_SEMAPHORE)
#if defined(__APPLE__) || (defined(__linux__) && !defined(__EMSCRIPTEN__))
#define ANIRA_NATIVE_SEMAPHORE 1
#else
#define ANIRA_NATIVE_SEMAPHORE 0
#endif
#endif

#if ANIRA_NATIVE_SEMAPHORE
#include "NativeSemaphore.h"
#else
#include <semaphore>
#endif

namespace anira {

/**
 * @brief Thin semaphore wrapper that mirrors the std::semaphore interface.
 *
 * Backed by detail::NativeSemaphore on Linux, Android and Apple platforms and by
 * std::binary_semaphore elsewhere, selected at compile time (see above). Call sites use a single
 * uniform API regardless of backend.
 */
class Semaphore {
public:
    explicit Semaphore(int initial_count = 0) : m_semaphore(initial_count) {}

    /** Increment the counter and unblock a waiter (std::semaphore::release). Does not throw:
     * the standard lets release report an error with std::system_error, and none of the
     * implementations behind this wrapper has one to report (the native semaphore's is an
     * atomic add and, for a registered waiter, a wake whose result it does not need; the MSVC
     * STL declares its own noexcept, libc++'s is an atomic add and a notify). A chunk's done
     * signal relies on it (SessionElement::complete_with_zeros). */
    void release() noexcept { m_semaphore.release(); }

    /** Block until the counter is positive, then decrement (std::semaphore::acquire). */
    void acquire() { m_semaphore.acquire(); }

    /** Try to decrement without blocking (std::semaphore::try_acquire). */
    bool try_acquire() { return m_semaphore.try_acquire(); }

    /** Try to decrement, blocking until at most wait_until (std::semaphore::try_acquire_until).
     * Returns false no earlier than wait_until, and on Linux, Android and Apple platforms as
     * soon after it as the kernel's timer allows; a release wakes the wait at once. */
    bool try_acquire_until(std::chrono::steady_clock::time_point wait_until) {
        return m_semaphore.try_acquire_until(wait_until);
    }

private:
#if ANIRA_NATIVE_SEMAPHORE
    detail::NativeSemaphore m_semaphore;
#else
    std::binary_semaphore m_semaphore;
#endif
};

}  // namespace anira

#endif  // ANIRA_SEMAPHORE_H
