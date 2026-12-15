/*
 * The timer anira's waits end by on Windows, private to the library.
 *
 * Windows ends a sleep (Sleep, std::this_thread::sleep_for) and the timeout of a wait on an
 * object or an address (WaitForSingleObject, WaitOnAddress, so the MSVC STL's timed semaphore
 * wait) at a tick of the system's timer, every 15.6 ms unless a process raised the resolution:
 * the backoff's sleeps of 10 to 100 us took 15-17 ms on the CI's images, and a wait until a
 * deadline 1 ms away returned 15-16 ms past it (#282). A high-resolution waitable timer
 * (CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, Windows 10 1803 and later) ends within about half a
 * millisecond of its due time, without raising the resolution for the whole system
 * (timeBeginPeriod, whose faster tick costs power for as long as it is held).
 *
 * A timer is a kernel object, so every owner makes its own where no wait runs: an inference
 * thread's object at its construction (scheduler::InferenceThread, whose run_loop() and execute()
 * make it the calling thread's timer for the backoff's sleeps, detail::sleep_for in Backoff.h),
 * a session at its construction (SessionElement::m_driver_timer, which Core::wait_for_chunk makes
 * the driver thread's for a SPIN_BACKOFF wait), a semaphore at its construction (the kernel wait
 * of NativeSemaphore.h, its timed sleeps). A thread without one sleeps by
 * std::this_thread::sleep_for.
 *
 * Windows alone: nothing here exists on another platform, whose sleeps and timed waits end close
 * to their target already.
 */
#ifndef ANIRA_UTILS_HIGHRESOLUTIONTIMER_H
#define ANIRA_UTILS_HIGHRESOLUTIONTIMER_H

#if defined(_WIN32)

#include <atomic>
#include <chrono>
#include <cstdint>

namespace anira::detail {

/// A manual-reset waitable timer: high-resolution where Windows has them, an ordinary one before
/// Windows 10 1803 (it ends on the tick, as a sleep does there). Not copyable and not movable;
/// its handle is closed with it.
class HighResolutionTimer {
public:
    /// Makes the timer. valid() is false when Windows refused both kinds (out of resources).
    HighResolutionTimer() noexcept;
    ~HighResolutionTimer();
    HighResolutionTimer(const HighResolutionTimer&) = delete;
    HighResolutionTimer& operator=(const HighResolutionTimer&) = delete;
    HighResolutionTimer(HighResolutionTimer&&) = delete;
    HighResolutionTimer& operator=(HighResolutionTimer&&) = delete;

    /// Whether the timer exists.
    [[nodiscard]] bool valid() const noexcept { return m_handle != nullptr; }

    /// Whether it is a high-resolution timer, which ends close to its due time.
    [[nodiscard]] bool is_high_resolution() const noexcept { return m_high_resolution; }

    /// The timer's handle (a HANDLE), for a wait on it beside another object. It is signaled from
    /// its due time until the next arm().
    [[nodiscard]] void* handle() const noexcept { return m_handle; }

    /// Sets the timer's due time `after` from now (rounded up to the timer's unit of 100 ns) and
    /// makes it unsignaled until then. False when the timer is not valid or Windows refused.
    bool arm(std::chrono::nanoseconds after) noexcept;

    /// The calling thread sleeps for `duration` on the timer: true once it slept (at once for a
    /// duration of zero or less), false without sleeping when the timer could not be armed, for
    /// the caller's fallback (detail::sleep_for has the one).
    [[nodiscard]] bool sleep_for(std::chrono::nanoseconds duration) noexcept;

    /// Makes a timer the calling thread's for the scope's lifetime (the one before it comes back
    /// at its end): of_this_thread() names it, so every backoff of the thread sleeps on it. The
    /// timer outlives the scope, and the scope ends on the thread that made it.
    class ThreadScope {
    public:
        explicit ThreadScope(HighResolutionTimer& timer) noexcept;
        ~ThreadScope();
        ThreadScope(const ThreadScope&) = delete;
        ThreadScope& operator=(const ThreadScope&) = delete;
        ThreadScope(ThreadScope&&) = delete;
        ThreadScope& operator=(ThreadScope&&) = delete;

    private:
        HighResolutionTimer* m_previous;
    };

    /// The calling thread's timer (the innermost ThreadScope's), or null. Never makes one.
    [[nodiscard]] static HighResolutionTimer* of_this_thread() noexcept;

    /// How many times sleep_for() was called on this timer: a test seam, counted in a build with
    /// tests alone (ANIRA_TEST_SEAMS, as anira::Semaphore's counters), 0 in any other. The
    /// counter is a member in every build, so that the layout does not depend on the macro.
    [[nodiscard]] uint32_t sleeps() const noexcept {
        return m_sleeps.load(std::memory_order::relaxed);
    }

private:
    void* m_handle = nullptr;
    bool m_high_resolution = false;
    std::atomic<uint32_t> m_sleeps{0};
};

}  // namespace anira::detail

#endif  // _WIN32

#endif  // ANIRA_UTILS_HIGHRESOLUTIONTIMER_H
