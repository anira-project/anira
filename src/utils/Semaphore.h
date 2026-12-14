#ifndef ANIRA_SEMAPHORE_H
#define ANIRA_SEMAPHORE_H

#include <chrono>

#if defined(ANIRA_USE_LIGHTWEIGHT_SEMAPHORE) && ANIRA_USE_LIGHTWEIGHT_SEMAPHORE
#error \
    "ANIRA_USE_LIGHTWEIGHT_SEMAPHORE is gone (#281): anira::Semaphore waits on a Mach semaphore on every Apple release"
#endif

/*
 * The backend of anira::Semaphore. What matters is the timed wait: it must end at its deadline,
 * not a share of the wait after it, and a release must wake it at once (#281).
 * - Linux, Android and Apple platforms: detail::NativeSemaphore, an atomic count over the
 *   operating system's wait (a futex, a Mach semaphore). src/utils/NativeSemaphore.h says why
 *   not the standard library's semaphore there.
 * - Windows: std::counting_semaphore. The MSVC STL's timed wait is WaitOnAddress with a timeout,
 *   which a release wakes at once (its deadline ends on the system's timer tick, #282).
 * - WebAssembly: std::counting_semaphore (libc++'s polling wait). Every wait for a chunk spins
 *   there (the audio worklet and the page's main thread may not block), so no wait reaches
 *   try_acquire_until.
 *
 * A counting semaphore on every platform: a waiter that gives up at its deadline may leave a
 * release's count behind, and the next release makes it 2.
 */
#if defined(__APPLE__) || (defined(__linux__) && !defined(__EMSCRIPTEN__))
#include "NativeSemaphore.h"

namespace anira::detail {
using SemaphoreBackend = NativeSemaphore;
}  // namespace anira::detail
#else
#include <semaphore>

namespace anira::detail {
using SemaphoreBackend = std::counting_semaphore<>;
}  // namespace anira::detail
#endif

namespace anira {

/**
 * @brief Thin semaphore wrapper that mirrors the std::counting_semaphore interface.
 *
 * Backed by detail::NativeSemaphore on Linux, Android and Apple platforms and by
 * std::counting_semaphore elsewhere, selected at compile time (see above). Call sites use a
 * single uniform API regardless of backend.
 */
class Semaphore {
public:
    /** A count of initial_count. @throws std::bad_alloc on Apple platforms when the kernel
     * refuses the Mach semaphore (no kernel resources left). */
    explicit Semaphore(int initial_count = 0) : m_semaphore(initial_count) {}

    /** Increment the counter and unblock a waiter (std::semaphore::release). Does not throw:
     * the standard lets release report an error with std::system_error, and none of the
     * implementations behind this wrapper has one to report (the native semaphore's is an
     * atomic add and, for a registered waiter, a wake whose result it does not need; the MSVC
     * STL declares its own noexcept, libc++'s is an atomic add and a notify). A chunk's done
     * signal relies on it (SessionElement::complete_with_zeros). The caller keeps the semaphore
     * alive until release() returns: it reads the semaphore after it published the count. */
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
    detail::SemaphoreBackend m_semaphore;
};

}  // namespace anira

#endif  // ANIRA_SEMAPHORE_H
