#ifndef ANIRA_SEMAPHORE_H
#define ANIRA_SEMAPHORE_H

#include <atomic>
#include <chrono>
#include <cstdint>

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
 * - Windows: detail::WindowsSemaphore, an atomic count over a kernel semaphore and a
 *   high-resolution waitable timer of its own (#282). The MSVC STL's timed wait is WaitOnAddress
 *   with a timeout, which a release wakes at once but whose deadline ends on the system's timer
 *   tick (15.6 ms); src/utils/WindowsSemaphore.h says why a wait needs the timer beside it.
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
#elif defined(_WIN32)
#include "WindowsSemaphore.h"

namespace anira::detail {
using SemaphoreBackend = WindowsSemaphore;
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
 * Backed by detail::NativeSemaphore on Linux, Android and Apple platforms, by
 * detail::WindowsSemaphore on Windows and by std::counting_semaphore on WebAssembly, selected at
 * compile time (see above). Call sites use a single uniform API regardless of backend.
 *
 * A counting semaphore, not a binary one: the one user, a chunk's completion word
 * (CompletionWord), may leave a count behind for a waiter that gave up at its deadline, and a
 * second release on top of it must not exceed the maximum (a binary semaphore's is 1). The word
 * decides whether a chunk is done; a count is a wake and nothing more.
 *
 * In a build with tests (ANIRA_TEST_SEAMS, which the library's objects and every target that
 * compiles against them get with ANIRA_WITH_TESTS or ANIRA_WITH_ABI_TESTS) every call is counted
 * (releases(), waits()): the white-box seam of the tests that prove which paths touch a
 * semaphore at all, a relaxed increment beside a call that may enter the kernel. In any other
 * build no call counts and both read 0. The counters are members in every build, so that the
 * class's layout does not depend on the macro.
 */
class Semaphore {
public:
    /** A count of initial_count. @throws std::bad_alloc when the kernel refuses the backend's
     * objects (no kernel resources left): on Apple platforms the Mach semaphore, on Windows the
     * kernel semaphore or the waitable timer. */
    explicit Semaphore(int initial_count = 0) : m_semaphore(initial_count) {}

    /** Increment the counter and unblock a waiter (std::semaphore::release). Does not throw:
     * the standard lets release report an error with std::system_error, and none of the
     * implementations behind this wrapper has one to report (the native semaphore's is an
     * atomic add and, for a registered waiter, a wake whose result it does not need; the Windows
     * backend's an atomic add and, for a parked waiter, a ReleaseSemaphore whose result it does
     * not need; libc++'s is an atomic add and a notify). A chunk's done
     * signal relies on it (CompletionWord::complete). The caller keeps the semaphore alive
     * until release() returns: it reads the semaphore after it published the count. */
    void release() noexcept {
        count(m_releases);
        m_semaphore.release();
    }

    /** Block until the counter is positive, then decrement (std::semaphore::acquire). */
    void acquire() {
        count(m_waits);
        m_semaphore.acquire();
    }

    /** Try to decrement without blocking (std::semaphore::try_acquire). */
    bool try_acquire() {
        count(m_waits);
        return m_semaphore.try_acquire();
    }

    /** Try to decrement, blocking until at most wait_until (std::semaphore::try_acquire_until).
     * Returns false no earlier than wait_until, and on Linux, Android and Apple platforms as
     * soon after it as the kernel's timer allows, on Windows within the resolution of the
     * backend's high-resolution timer (about half a millisecond); a release wakes the wait at
     * once. */
    bool try_acquire_until(std::chrono::steady_clock::time_point wait_until) {
        count(m_waits);
        return m_semaphore.try_acquire_until(wait_until);
    }

    /// How many times release() was called on this semaphore (a test seam; 0 in a build without
    /// tests).
    [[nodiscard]] uint32_t releases() const noexcept {
        return m_releases.load(std::memory_order::relaxed);
    }
    /// How many times acquire(), try_acquire() or try_acquire_until() was called on this
    /// semaphore, whatever each returned (a test seam; 0 in a build without tests).
    [[nodiscard]] uint32_t waits() const noexcept {
        return m_waits.load(std::memory_order::relaxed);
    }

private:
    /// One call on a seam's counter, in a build with tests alone (see the class comment).
    static void count([[maybe_unused]] std::atomic<uint32_t>& counter) noexcept {
#ifdef ANIRA_TEST_SEAMS
        counter.fetch_add(1, std::memory_order::relaxed);
#endif
    }

    detail::SemaphoreBackend m_semaphore;
    std::atomic<uint32_t> m_releases{0};
    std::atomic<uint32_t> m_waits{0};
};

}  // namespace anira

#endif  // ANIRA_SEMAPHORE_H
