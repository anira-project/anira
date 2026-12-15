/*
 * anira::Semaphore's backend on Linux, Android, Apple platforms and Windows
 * (src/utils/Semaphore.h), private to the library: a counting semaphore whose waiter sleeps in
 * the operating system's own wait, a futex on Linux and Android, a Mach semaphore on Apple
 * platforms, a kernel semaphore beside a high-resolution waitable timer on Windows, until a
 * release wakes it or its deadline passes.
 *
 * Why not std::counting_semaphore there (#281; the docs, the CHANGELOG and the backoff probe
 * point here): neither standard library's timed wait keeps its deadline, and neither wakes for a
 * release once it backs off.
 * - libstdc++ (bits/atomic_timed_wait.h, GCC 11 to 15: __atomic_semaphore's timed wait calls
 *   __atomic_wait_address_until_bare, whose __timed_waiter::_M_do_wait_until runs it; a DSP
 *   review of #287 read it the same way) first spins 16 rounds (12 CPU pause hints and 4
 *   sched_yield on x86_64, 16 sched_yield on every other architecture) and then asks its backoff
 *   policy (__timed_backoff_spin_policy), which hands the wait to the futex only when those
 *   rounds took 4 us or less. Otherwise it yields until 64 us have passed and from there sleeps
 *   half the time waited so far per round (64 ms per round past 128 ms), looking at the deadline
 *   only between two sleeps: the last sleep ends up to half the wait past the deadline, and a
 *   release's futex wake reaches no thread in nanosleep, so it is seen only when the sleep it
 *   falls into ends. Sixteen sched_yield took 6.0 us on the CI's Linux arm64 image (p50, the
 *   probe's std_spin metric; 0.9 us on x86_64), so there every timed wait took that path: 0.6 ms
 *   late on a 1 ms wait and 7 ms on a 10 ms one (p99, the backoff probe), for a release and for a
 *   missed deadline alike. On x86_64 the rounds mostly fit; a yield that lets another thread run
 *   sends a wait down the same path there too.
 * - libc++ (<semaphore>, __thread/poll_with_backoff.h, __thread/timed_backoff_policy.h; LLVM 19,
 *   which Apple's and the NDK's follow) never waits in the kernel at all: try_acquire_until
 *   polls the count, yields from 4 us on, sleeps half the time waited so far from 64 us on
 *   (8 ms per round past 128 ms), and looks at the deadline before each sleep. On the CI's macOS
 *   image a 1 ms wait ended 2.9 ms past its deadline (p50) and a release 1 ms into a wait was
 *   seen 2.7 ms later.
 * - The MSVC STL (Windows) waits with WaitOnAddress, which a release wakes at once but whose
 *   timeout, like every timed wait on an object there, ends on the system timer's tick: 15.6 ms
 *   unless a process raised the resolution, so a wait of 1 ms returned 15 to 16 ms past its
 *   deadline on the CI's images (#282). Only a waitable timer made with
 *   CREATE_WAITABLE_TIMER_HIGH_RESOLUTION ends close to its due time, and a wait reaches it only
 *   by waiting on it beside the object it waits for.
 *
 * This semaphore never spins and never sleeps by a schedule. A waiter registers in m_waiters,
 * looks at the count, and sleeps in the kernel (KernelWait): on Linux in FUTEX_WAIT_BITSET on the
 * count's own word with the deadline as an absolute CLOCK_MONOTONIC time
 * (std::chrono::steady_clock's clock on Linux, in libstdc++ and libc++ alike), on Apple platforms
 * in semaphore_timedwait, in a chain of sleeps each a share of the time left (chained_sleep says
 * why), on Windows in WaitForMultipleObjects on a kernel semaphore and a high-resolution
 * waitable timer armed for the time left (HighResolutionTimer.h; within about half a millisecond
 * of the deadline). After every return from the kernel the waiter looks at the count and then at
 * its clock. The kernel ends the sleep at the deadline, as late as its timer allows (on Linux about
 * 50 us for a thread in the normal scheduling class, none in a real-time class). A release adds one
 * to the count and wakes one sleeper (FUTEX_WAKE, semaphore_signal) only when a waiter is
 * registered: without one it is an atomic add and a load, no lock and no system call. Nothing spins
 * on another thread's progress: a waiter that gives up at its deadline leaves without waiting for a
 * release in flight.
 *
 * Why no wake is lost: the release's add to the count and its load of m_waiters, and the
 * waiter's add to m_waiters and its load of the count, are sequentially consistent, so of the
 * two loads at least one sees the other side's add. Either the waiter sees the count and takes
 * it, or the release sees the waiter and wakes it. A wake that comes before the waiter sleeps is
 * kept by the kernel: the futex compares the count with the waiter's expected 0 under its own
 * lock and returns at once when it moved, and a Mach semaphore and a Windows kernel semaphore
 * count a signal nobody waited for, so the waiter's next sleep returns at once.
 *
 * Why a wake is only a hint: every return from the kernel makes the waiter look at the count
 * again and sleep again while it is 0 and the deadline has not passed. The count is published
 * before the wake, so a waiter whose sleep ends for another reason (its timer, a stray signal)
 * takes a unit whose wake is still on its way (its releaser preempted between the add and the
 * signal) without waiting for that wake, and one whose deadline passed leaves without it. On
 * Apple platforms and Windows a signal for a waiter that took the count before it slept, or gave
 * up at its deadline, stays on the kernel's semaphore and costs a later sleep one early return,
 * nothing else.
 *
 * A broken kernel wait: the Mach semaphore (Apple) or the kernel semaphore and the timer
 * (Windows) are made with the semaphore, and a kernel that refuses one fails the construction
 * with std::bad_alloc, as a struct without memory does: the prepare
 * that builds a session's chunk structs fails, and the C entry returns
 * ANIRA_ERROR_OUT_OF_MEMORY. A wait the kernel refuses (an unexpected error, such as a futex a
 * seccomp filter forbids) sleeps k_refused_wait_sleep, never past the deadline, before the
 * waiter looks at the count again: a poll, not a hot loop.
 *
 * Lifetime: release() reads m_waiters, and may wake a sleeper, after it published the count, so
 * the releasing thread keeps the semaphore alive until release() returns, as for
 * std::counting_semaphore. A chunk's completer does: its job holds the session, and with it the
 * chunk's struct.
 */
#ifndef ANIRA_UTILS_NATIVESEMAPHORE_H
#define ANIRA_UTILS_NATIVESEMAPHORE_H

#if defined(__APPLE__)
#include <mach/mach.h>  // mach_task_self, semaphore_*, mach_timespec_t, KERN_*

#include <new>  // std::bad_alloc
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <linux/futex.h>  // FUTEX_WAIT_BITSET_PRIVATE, FUTEX_WAKE_PRIVATE, FUTEX_BITSET_MATCH_ANY
#include <sys/syscall.h>  // SYS_futex
#include <unistd.h>       // syscall

#include <cerrno>
#elif defined(_WIN32)
#include "HighResolutionTimer.h"
#else
#error \
    "detail::NativeSemaphore waits on a futex (Linux, Android), a Mach semaphore (Apple) or a kernel semaphore (Windows) only"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>

namespace anira::detail {

/// How one wait in the kernel ended.
enum class KernelWaitEnd : uint8_t {
    /// Woken, timed out, interrupted or spurious: the waiter looks at the count, then its clock.
    Returned,
    /// The kernel refused the wait (an unexpected error): the waiter did not sleep.
    Refused,
};

/// The shortest sleep of a chained timed wait (chained_sleep): a wait with less time left sleeps
/// all of it.
inline constexpr std::chrono::microseconds k_shortest_chained_sleep{100};
/// How many times its length a sleep of a chained timed wait may last and still end by the
/// deadline: each sleep is the time left divided by this (chained_sleep).
inline constexpr int k_tolerated_sleep_stretch = 4;

/**
 * @brief The next sleep of a timed wait that sleeps in a chain up to its deadline, from the time
 * left: KernelWait's timed sleep on Apple platforms (a pure function here, so that the tests of
 * every platform check it)
 *
 * The kernel there stretches a Mach timeout by a share of its length (timer coalescing): on the
 * CI's macOS image one timed wait of 1 ms ended 4.8 ms past its deadline and one of 10 ms 21 ms
 * (p50, build_benchmark run 49408422787), so a single sleep up to the deadline overshoots it by
 * about twice the wait. A chain of the shortest sleeps keeps the deadline (100 us sleeps ended
 * about 1.1 to 1.4 ms late there, usage/context.rst) but wakes the thread every 100 us, 500 times
 * in a 50 ms wait, which iOS and macOS count against a process. So each sleep is the time left
 * divided by k_tolerated_sleep_stretch (4), and never shorter than k_shortest_chained_sleep:
 * - a sleep that the kernel stretches to up to four times its length still ends by the deadline
 *   (the 10 ms waits above lasted about three times their length), and the next one takes a
 *   quarter of what is then left, so the chain closes on the deadline;
 * - where a sleep lasts its length, a wait of 10 ms takes about 16 sleeps and one of 50 ms about
 *   21, where 100 us sleeps took 100 and 500;
 * - its last sleeps are the shortest, whose lateness sets the overshoot, as before.
 *
 * @param left The time to the deadline, above 0
 * @return The sleep, no longer than `left`
 */
constexpr std::chrono::nanoseconds chained_sleep(std::chrono::nanoseconds left) noexcept {
    const std::chrono::nanoseconds share = left / k_tolerated_sleep_stretch;
    return std::min<std::chrono::nanoseconds>(
        left,
        std::max<std::chrono::nanoseconds>(share, k_shortest_chained_sleep));
}

#if defined(__APPLE__)
/// The kernel wait of Apple platforms: a Mach semaphore a release signals, which counts a
/// signal nobody waited for.
class KernelWait {
public:
    using Clock = std::chrono::steady_clock;

    /// @throws std::bad_alloc when the kernel refuses the Mach semaphore (no kernel resources)
    KernelWait() {
        if (semaphore_create(mach_task_self(), &m_semaphore, SYNC_POLICY_FIFO, 0) != KERN_SUCCESS) {
            throw std::bad_alloc();
        }
    }
    ~KernelWait() { semaphore_destroy(mach_task_self(), m_semaphore); }
    KernelWait(const KernelWait&) = delete;
    KernelWait& operator=(const KernelWait&) = delete;
    KernelWait(KernelWait&&) = delete;
    KernelWait& operator=(KernelWait&&) = delete;

    /// Wakes one waiter, or lets the next wait return at once.
    void wake_one(std::atomic<uint32_t>& /*word*/) noexcept { semaphore_signal(m_semaphore); }

    /// One sleep until a signal, or until `until` at most (none: no deadline): of a timed wait,
    /// the chained_sleep of the time left, so that the waiter, which looks at its clock after
    /// every return, chains such sleeps up to the deadline.
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/, const Clock::time_point* until) noexcept {
        kern_return_t result = KERN_SUCCESS;
        if (until == nullptr) {
            result = semaphore_wait(m_semaphore);
        } else {
            const std::chrono::nanoseconds left = *until - Clock::now();
            if (left.count() <= 0) { return KernelWaitEnd::Returned; }
            const std::chrono::nanoseconds sleep = chained_sleep(left);
            const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(sleep);
            const unsigned int max_seconds = std::numeric_limits<unsigned int>::max();
            mach_timespec_t timeout{};
            timeout.tv_sec = seconds.count() >= max_seconds
                                 ? max_seconds
                                 : static_cast<unsigned int>(seconds.count());
            timeout.tv_nsec = static_cast<clock_res_t>((sleep - seconds).count());
            result = semaphore_timedwait(m_semaphore, timeout);
        }
        if (result == KERN_SUCCESS || result == KERN_OPERATION_TIMED_OUT ||
            result == KERN_ABORTED) {
            return KernelWaitEnd::Returned;
        }
        return KernelWaitEnd::Refused;
    }

private:
    semaphore_t m_semaphore = MACH_PORT_NULL;
};
#elif defined(_WIN32)
/// The kernel wait of Windows: a kernel semaphore a release signals, which counts a signal nobody
/// waited for (as a Mach semaphore), and a high-resolution waitable timer (HighResolutionTimer.h)
/// that ends a timed sleep close to its deadline, where a wait's own timeout ends on the system
/// timer's tick (#282). Both are made with the semaphore, never by a wait; their calls are in
/// WindowsKernelWait.cpp, so that this header needs no <windows.h>.
class KernelWait {
public:
    using Clock = std::chrono::steady_clock;

    /// @throws std::bad_alloc when Windows refuses the kernel semaphore or the timer (no kernel
    /// resources left)
    KernelWait();
    ~KernelWait();
    KernelWait(const KernelWait&) = delete;
    KernelWait& operator=(const KernelWait&) = delete;
    KernelWait(KernelWait&&) = delete;
    KernelWait& operator=(KernelWait&&) = delete;

    /// Wakes one waiter, or lets the next wait return at once (ReleaseSemaphore).
    void wake_one(std::atomic<uint32_t>& word) noexcept;

    /// One sleep until a signal, or until `until` at most (none: no deadline): on the kernel
    /// semaphore and the timer armed for the time left at once, so that the deadline ends the
    /// sleep within the timer's resolution.
    KernelWaitEnd wait(std::atomic<uint32_t>& word, const Clock::time_point* until) noexcept;

private:
    void* m_semaphore = nullptr;  ///< the kernel semaphore (a HANDLE)
    /// The timer of the timed sleeps. One per semaphore: the semaphore of a chunk has one waiter,
    /// its session's driver thread; several waiters stay correct, each sleeping again after a
    /// return its own deadline did not cause.
    HighResolutionTimer m_timer;
};
#else
/// The kernel wait of Linux and Android: a futex on the semaphore's count, which holds no state
/// of its own.
class KernelWait {
public:
    using Clock = std::chrono::steady_clock;

    /// Wakes one waiter sleeping on `word`.
    void wake_one(std::atomic<uint32_t>& word) noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg) syscall() is the futex's only entry
        syscall(SYS_futex, futex_word(word), FUTEX_WAKE_PRIVATE, 1);
    }

    /// One sleep while `word` is 0, until a wake, or until `until` at most (none: no deadline).
    KernelWaitEnd wait(std::atomic<uint32_t>& word, const Clock::time_point* until) noexcept {
        KernelTimespec deadline{};
        if (until != nullptr) { deadline = kernel_time(*until); }
        // FUTEX_WAIT_BITSET's timeout is absolute, and without FUTEX_CLOCK_REALTIME it is a
        // CLOCK_MONOTONIC time.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg) syscall() is the futex's only entry
        const long result = syscall(SYS_futex,  // NOLINT(google-runtime-int) syscall's type
                                    futex_word(word),
                                    FUTEX_WAIT_BITSET_PRIVATE,
                                    uint32_t{0},
                                    until != nullptr ? &deadline : nullptr,
                                    nullptr,
                                    FUTEX_BITSET_MATCH_ANY);
        // Woken (by a release, or spuriously), the word moved before the sleep (EAGAIN), a
        // signal (EINTR), the deadline (ETIMEDOUT).
        if (result == 0 || errno == EAGAIN || errno == EINTR || errno == ETIMEDOUT) {
            return KernelWaitEnd::Returned;
        }
        return KernelWaitEnd::Refused;
    }

private:
    /// The timeout the futex system call takes: the kernel's native timespec, two longs on every
    /// Linux ABI anira builds for (the 64-bit ones, and the 32-bit ARM and x86 of Android, whose
    /// SYS_futex takes the 32-bit form).
    struct KernelTimespec {
        long m_seconds;      // NOLINT(google-runtime-int) the kernel's type (tv_sec)
        long m_nanoseconds;  // NOLINT(google-runtime-int) the kernel's type (tv_nsec)
    };

    /// `until` as an absolute CLOCK_MONOTONIC time. The waiter calls it only for a deadline
    /// still ahead, so the time is past the clock's start.
    static KernelTimespec kernel_time(Clock::time_point until) noexcept {
        using Long = long;  // NOLINT(google-runtime-int) the kernel's type
        const std::chrono::nanoseconds since_start = until.time_since_epoch();
        const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(since_start);
        // Reached on the 32-bit ABIs alone (Android's armeabi-v7a and x86), whose long holds 68
        // years of seconds, short of the latest time_point (292 years): the latest a long says.
        if (seconds.count() >= std::numeric_limits<Long>::max()) {
            return KernelTimespec{.m_seconds = std::numeric_limits<Long>::max(),
                                  .m_nanoseconds = 0};
        }
        return KernelTimespec{.m_seconds = static_cast<Long>(seconds.count()),
                              .m_nanoseconds = static_cast<Long>((since_start - seconds).count())};
    }

    static void* futex_word(std::atomic<uint32_t>& word) noexcept {
        return static_cast<void*>(&word);
    }

    static_assert(std::atomic<uint32_t>::is_always_lock_free &&
                      sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
                  "the futex word is the count's 32 bits");
};
#endif

/// A counting semaphore over a kernel wait, with std::counting_semaphore's members: the count,
/// the registration of its waiters and the deadline here, the sleep and the wake in `Kernel`
/// (KernelWait; the tests put a counting or a refusing one in). See the file's comment.
template <typename Kernel>
class BasicNativeSemaphore {
public:
    using Clock = std::chrono::steady_clock;

    /// How long a waiter sleeps between two looks at the count when the kernel refuses its wait.
    static constexpr std::chrono::milliseconds k_refused_wait_sleep{1};

    /// A count of `initial_count`, which must not be negative.
    /// @throws std::bad_alloc when the kernel refuses the wait's object (Apple platforms, Windows)
    explicit BasicNativeSemaphore(int initial_count) noexcept(
        std::is_nothrow_default_constructible_v<Kernel>)
        : m_count(static_cast<uint32_t>(initial_count)) {}
    ~BasicNativeSemaphore() = default;
    BasicNativeSemaphore(const BasicNativeSemaphore&) = delete;
    BasicNativeSemaphore& operator=(const BasicNativeSemaphore&) = delete;
    BasicNativeSemaphore(BasicNativeSemaphore&&) = delete;
    BasicNativeSemaphore& operator=(BasicNativeSemaphore&&) = delete;

    /// Adds one to the count and wakes one sleeping waiter. Without a registered waiter an
    /// atomic add and a load: no lock, no system call. The caller keeps the semaphore alive
    /// until this returns (see the file's comment).
    void release() noexcept {
        m_count.fetch_add(1, std::memory_order::seq_cst);
        if (m_waiters.load(std::memory_order::seq_cst) != 0) { m_kernel.wake_one(m_count); }
    }

    /// Takes one from the count if it is above 0, without waiting: no system call, no yield.
    [[nodiscard]] bool try_acquire() noexcept { return take(std::memory_order::relaxed); }

    /// Waits until the count is above 0 and takes one.
    void acquire() noexcept { (void)wait_for_unit(nullptr); }

    /// Takes one from the count, waiting for a release until `until` at most; whether it took
    /// one. Returns false no earlier than `until`, and as soon after it as the kernel's timer
    /// allows; a deadline that passed already makes it a try_acquire().
    [[nodiscard]] bool try_acquire_until(Clock::time_point until) noexcept {
        if (take(std::memory_order::relaxed)) { return true; }
        if (Clock::now() >= until) { return false; }
        return wait_for_unit(&until);
    }

    /// How many waiters are registered (a test seam).
    [[nodiscard]] uint32_t waiters() const noexcept {
        return m_waiters.load(std::memory_order::seq_cst);
    }
    /// The kernel wait (a test seam: a test's kernel counts its calls).
    [[nodiscard]] const Kernel& kernel() const noexcept { return m_kernel; }

private:
    bool take(std::memory_order load_order) noexcept {
        uint32_t count = m_count.load(load_order);
        while (count != 0) {
            if (m_count.compare_exchange_weak(count,
                                              count - 1,
                                              std::memory_order::acquire,
                                              std::memory_order::relaxed)) {
                return true;
            }
        }
        return false;
    }

    /// Registers as a waiter and sleeps in the kernel until it can take one from the count, or
    /// until `until` passes (none: no deadline). Whether it took one.
    bool wait_for_unit(const Clock::time_point* until) noexcept {
        m_waiters.fetch_add(1, std::memory_order::seq_cst);
        bool taken = false;
        while (true) {
            // Every return from the kernel is a hint: the count decides, then the deadline.
            taken = take(std::memory_order::seq_cst);
            if (taken) { break; }
            if (until != nullptr && Clock::now() >= *until) { break; }
            if (m_kernel.wait(m_count, until) == KernelWaitEnd::Refused) {
                pause_after_refusal(until);
            }
        }
        m_waiters.fetch_sub(1, std::memory_order::seq_cst);
        return taken;
    }

    /// The poll's sleep after a wait the kernel refused: k_refused_wait_sleep, none past
    /// `until`.
    static void pause_after_refusal(const Clock::time_point* until) noexcept {
        std::chrono::nanoseconds pause = k_refused_wait_sleep;
        if (until != nullptr) { pause = std::min(pause, *until - Clock::now()); }
        if (pause.count() > 0) { std::this_thread::sleep_for(pause); }
    }

    [[no_unique_address]] Kernel m_kernel;
    std::atomic<uint32_t> m_count;
    std::atomic<uint32_t> m_waiters{0};
};

/// anira::Semaphore's backend on Linux, Android, Apple platforms and Windows.
using NativeSemaphore = BasicNativeSemaphore<KernelWait>;

}  // namespace anira::detail

#endif  // ANIRA_UTILS_NATIVESEMAPHORE_H
