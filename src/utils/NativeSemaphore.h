/*
 * anira::Semaphore's backend on Linux, Android and Apple platforms (src/utils/Semaphore.h),
 * private to the library: a counting semaphore whose waiter sleeps in the operating system's
 * own wait, a futex on Linux and Android, a Mach semaphore on Apple platforms, until a release
 * wakes it or its deadline passes.
 *
 * Why not std::counting_semaphore there: neither standard library's timed wait keeps its
 * deadline, and neither wakes for a release once it backs off (#281).
 * - libstdc++ (bits/atomic_timed_wait.h, __timed_waiter::_M_do_wait_until, GCC 11 to 15) first
 *   spins 16 rounds (12 CPU pause hints and 4 sched_yield on x86_64, 16 sched_yield on every
 *   other architecture) and then asks its backoff policy (__timed_backoff_spin_policy), which
 *   hands the wait to the futex only when those rounds took 4 us or less. Otherwise it yields
 *   until 64 us have passed and from there sleeps half the time waited so far per round (64 ms
 *   per round past 128 ms), looking at the deadline only between two sleeps: the last sleep
 *   ends up to half the wait past the deadline, and a release's futex wake reaches no thread in
 *   nanosleep, so it is seen only when the sleep it falls into ends. Sixteen sched_yield take
 *   longer than 4 us on the CI's Linux arm64 image, so there every timed wait took that path:
 *   0.6 ms late on a 1 ms wait and 7 ms on a 10 ms one (p99, the backoff probe), for a release
 *   and for a missed deadline alike. On x86_64 the rounds mostly fit; a yield that lets another
 *   thread run sends a wait down the same path there too.
 * - libc++ (<semaphore>, __thread/poll_with_backoff.h, __thread/timed_backoff_policy.h; LLVM 19,
 *   which Apple's and the NDK's follow) never waits in the kernel at all: try_acquire_until
 *   polls the count, yields from 4 us on, sleeps half the time waited so far from 64 us on
 *   (8 ms per round past 128 ms), and looks at the deadline before each sleep. On the CI's macOS
 *   image a 1 ms wait ended 2.9 ms past its deadline (p50) and a release 1 ms into a wait was
 *   seen 2.7 ms later.
 *
 * This semaphore never spins and never sleeps by a schedule. A waiter registers in m_waiters,
 * looks at the count, and sleeps in the kernel: on Linux in FUTEX_WAIT_BITSET on the count's own
 * word with the deadline as an absolute CLOCK_MONOTONIC time (std::chrono::steady_clock's clock
 * on Linux, in libstdc++ and libc++ alike), on Apple platforms in semaphore_timedwait for the
 * time left, recomputed after every early return. The kernel ends the sleep at the deadline, as
 * late as its timer allows (on Linux about 50 us for a thread in the normal scheduling class,
 * none in a real-time class). A release adds one to the count and wakes one sleeper (FUTEX_WAKE,
 * semaphore_signal) only when a waiter is registered: without one it is an atomic add and a
 * load, no lock and no system call. Nothing spins on another thread's progress: a waiter that
 * gives up at its deadline leaves without waiting for a release in flight.
 *
 * Why no wake is lost: the release's add to the count and its load of m_waiters, and the
 * waiter's add to m_waiters and its load of the count, are sequentially consistent, so of the
 * two loads at least one sees the other side's add. Either the waiter sees the count and takes
 * it, or the release sees the waiter and wakes it. A wake that comes before the waiter sleeps is
 * kept by the kernel: the futex compares the count with the waiter's expected 0 under its own
 * lock and returns at once when it moved, and a Mach semaphore counts a signal nobody waited for,
 * so the waiter's next sleep returns at once.
 *
 * Why a wake is only a hint: every return from the kernel makes the waiter look at the count
 * again and sleep again while it is 0 and the deadline has not passed. On Apple platforms a
 * signal for a waiter that took the count before it slept, or gave up at its deadline, stays on
 * the Mach semaphore and costs a later sleep one early return, nothing else.
 */
#ifndef ANIRA_UTILS_NATIVESEMAPHORE_H
#define ANIRA_UTILS_NATIVESEMAPHORE_H

#if defined(__APPLE__)
#include <mach/mach.h>  // mach_task_self, semaphore_*, mach_timespec_t, KERN_*
#else
#include <linux/futex.h>  // FUTEX_WAIT_BITSET_PRIVATE, FUTEX_WAKE_PRIVATE, FUTEX_BITSET_MATCH_ANY
#include <sys/syscall.h>  // SYS_futex
#include <unistd.h>       // syscall

#include <cerrno>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>

namespace anira::detail {

/// A counting semaphore over the operating system's wait, with std::counting_semaphore's members
/// (anira::Semaphore's backend on Linux, Android and Apple platforms; see the file's comment).
class NativeSemaphore {
public:
    /// A count of `initial_count`, which must not be negative.
    explicit NativeSemaphore(int initial_count) noexcept
        : m_count(static_cast<uint32_t>(initial_count)) {
#if defined(__APPLE__)
        // A failure (no kernel resources) leaves MACH_PORT_NULL: every wait then returns at once
        // and a timed one polls the count until its deadline.
        if (semaphore_create(mach_task_self(), &m_kernel, SYNC_POLICY_FIFO, 0) != KERN_SUCCESS) {
            m_kernel = MACH_PORT_NULL;
        }
#endif
    }
    ~NativeSemaphore() {
#if defined(__APPLE__)
        if (m_kernel != MACH_PORT_NULL) { semaphore_destroy(mach_task_self(), m_kernel); }
#endif
    }
    NativeSemaphore(const NativeSemaphore&) = delete;
    NativeSemaphore& operator=(const NativeSemaphore&) = delete;
    NativeSemaphore(NativeSemaphore&&) = delete;
    NativeSemaphore& operator=(NativeSemaphore&&) = delete;

    /// Adds one to the count and wakes one sleeping waiter. Without a registered waiter an
    /// atomic add and a load: no lock, no system call.
    void release() noexcept {
        m_count.fetch_add(1, std::memory_order::seq_cst);
        if (m_waiters.load(std::memory_order::seq_cst) != 0) {
            m_wakes.fetch_add(1, std::memory_order::relaxed);
            wake_one();
        }
    }

    /// Takes one from the count if it is above 0, without waiting: no system call, no yield.
    [[nodiscard]] bool try_acquire() noexcept { return take(std::memory_order::relaxed); }

    /// Waits until the count is above 0 and takes one.
    void acquire() noexcept { (void)wait(nullptr); }

    /// Takes one from the count, waiting for a release until `until` at most; whether it took
    /// one. Returns false no earlier than `until`, and as soon after it as the kernel's timer
    /// allows; a deadline that passed already makes it a try_acquire().
    [[nodiscard]] bool try_acquire_until(std::chrono::steady_clock::time_point until) noexcept {
        if (take(std::memory_order::relaxed)) { return true; }
        if (std::chrono::steady_clock::now() >= until) { return false; }
        return wait(&until);
    }

    /// How many waiters are registered (a test seam).
    [[nodiscard]] uint32_t waiters() const noexcept {
        return m_waiters.load(std::memory_order::seq_cst);
    }
    /// How many releases found a registered waiter and made the wake's system call (a test seam).
    [[nodiscard]] uint32_t wakes() const noexcept {
        return m_wakes.load(std::memory_order::relaxed);
    }

private:
    using Clock = std::chrono::steady_clock;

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

    /// Registers as a waiter and sleeps until it can take one from the count, or until `until`
    /// passes (none: no deadline). Whether it took one.
    bool wait(const Clock::time_point* until) noexcept {
        m_waiters.fetch_add(1, std::memory_order::seq_cst);
        bool taken = false;
        while (!(taken = take(std::memory_order::seq_cst))) {
            // Woken, early or late: the count decides, then the deadline.
            if (!sleep(until)) {
                taken = take(std::memory_order::seq_cst);
                break;
            }
        }
        m_waiters.fetch_sub(1, std::memory_order::seq_cst);
        return taken;
    }

#if defined(__APPLE__)
    void wake_one() noexcept { semaphore_signal(m_kernel); }

    /// One sleep on the Mach semaphore, for the time left until `until` (none: until a signal).
    /// False once `until` has passed.
    bool sleep(const Clock::time_point* until) noexcept {
        if (until == nullptr) {
            semaphore_wait(m_kernel);
            return true;
        }
        const std::chrono::nanoseconds left = *until - Clock::now();
        if (left.count() <= 0) { return false; }
        const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(left);
        const unsigned int max_seconds = std::numeric_limits<unsigned int>::max();
        mach_timespec_t timeout{};
        timeout.tv_sec = seconds.count() >= max_seconds
                             ? max_seconds
                             : static_cast<unsigned int>(seconds.count());
        timeout.tv_nsec = static_cast<clock_res_t>((left - seconds).count());
        // KERN_SUCCESS (a signal), KERN_OPERATION_TIMED_OUT, KERN_ABORTED (an interruption): the
        // caller looks at the count, then this looks at the clock. Without a kernel semaphore
        // (see the constructor) the count is polled until the deadline.
        semaphore_timedwait(m_kernel, timeout);
        return true;
    }

    semaphore_t m_kernel = MACH_PORT_NULL;
#else
    /// The timeout the futex system call takes: the kernel's native timespec, two longs on every
    /// Linux ABI anira builds for (the 64-bit ones, and the 32-bit ARM and x86 of Android, whose
    /// SYS_futex takes the 32-bit form).
    struct KernelTimespec {
        long m_seconds;      // NOLINT(google-runtime-int) the kernel's type (tv_sec)
        long m_nanoseconds;  // NOLINT(google-runtime-int) the kernel's type (tv_nsec)
    };

    /// `until` as an absolute CLOCK_MONOTONIC time; a time before the clock's start is its start
    /// (long past), one beyond a long's seconds the latest a long can say.
    static KernelTimespec kernel_time(Clock::time_point until) noexcept {
        using Long = long;  // NOLINT(google-runtime-int) the kernel's type
        const std::chrono::nanoseconds since_start = until.time_since_epoch();
        if (since_start.count() <= 0) { return KernelTimespec{.m_seconds = 0, .m_nanoseconds = 0}; }
        const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(since_start);
        if (seconds.count() >= std::numeric_limits<Long>::max()) {
            return KernelTimespec{.m_seconds = std::numeric_limits<Long>::max(),
                                  .m_nanoseconds = 0};
        }
        return KernelTimespec{.m_seconds = static_cast<Long>(seconds.count()),
                              .m_nanoseconds = static_cast<Long>((since_start - seconds).count())};
    }

    void* futex_word() noexcept { return static_cast<void*>(&m_count); }

    void wake_one() noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg) syscall() is the futex's only entry
        syscall(SYS_futex, futex_word(), FUTEX_WAKE_PRIVATE, 1);
    }

    /// One sleep on the count's word while it is 0, until `until` (none: until a wake). False
    /// once `until` has passed.
    bool sleep(const Clock::time_point* until) noexcept {
        KernelTimespec deadline{};
        if (until != nullptr) { deadline = kernel_time(*until); }
        // FUTEX_WAIT_BITSET's timeout is absolute, and without FUTEX_CLOCK_REALTIME it is a
        // CLOCK_MONOTONIC time.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg) syscall() is the futex's only entry
        const long result = syscall(SYS_futex,  // NOLINT(google-runtime-int) syscall's type
                                    futex_word(),
                                    FUTEX_WAIT_BITSET_PRIVATE,
                                    uint32_t{0},
                                    until != nullptr ? &deadline : nullptr,
                                    nullptr,
                                    FUTEX_BITSET_MATCH_ANY);
        // Woken (by a release, or spuriously), the count moved before the sleep (EAGAIN), or a
        // signal (EINTR): the caller looks at the count again.
        if (result == 0 || errno == EAGAIN || errno == EINTR) { return true; }
        if (errno == ETIMEDOUT) { return false; }
        // No other error is expected (a futex refused by a seccomp filter would be one): a timed
        // wait then polls the count until its deadline rather than past it.
        return until == nullptr || Clock::now() < *until;
    }

    static_assert(std::atomic<uint32_t>::is_always_lock_free &&
                      sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
                  "the futex word is the count's 32 bits");
#endif

    std::atomic<uint32_t> m_count;
    std::atomic<uint32_t> m_waiters{0};
    std::atomic<uint32_t> m_wakes{0};
};

}  // namespace anira::detail

#endif  // ANIRA_UTILS_NATIVESEMAPHORE_H
