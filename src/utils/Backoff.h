/*
 * The backoff of anira's polling loops, private to the library: a few immediate retries, then
 * retries with a CPU pause hint between them, then a sleep before every further retry, the
 * sleeps growing from a first one by a factor up to a cap, each after a yield where the
 * schedule asks for one (BackoffSchedule; the library's is k_backoff_schedule). The inference
 * thread's wait for work (InferenceThread::exponential_backoff, ANIRA_WAIT_SPIN_BACKOFF), the
 * engine room's wait for a free instance of a loaded model (engine::Loaded::claim_and_run, for
 * a caller that runs a shared call directly) and the spin locks of the scheduler's wait lists
 * (InstanceWaitList) and of the JavaScript engines' list of loaded models (em_hooks.cpp) poll
 * with it, and so does the driver thread's wait for a chunk under the handler's driver_wait
 * ANIRA_WAIT_SPIN_BACKOFF (Core::wait_for_chunk: the ordinary entries under a driver ratio above
 * 0, a _wait twin, the non-real-time mode, a warm-up pass), every sleep clamped to the time its
 * deadline leaves (pause(limit)). ANIRA_WAIT_BLOCKING's two waits spin through a schedule's
 * immediate and paused looks alone and then sleep on a semaphore (spin_then_block). The last
 * phase sleeps, so no nonblocking path of the driver thread ever waits here; a ratio and a _wait
 * twin are the host's choice to wait. Every sleep of the last phase is detail::sleep_for().
 *
 * On WebAssembly the last phase of a Wasm Worker (every inference thread there is one) is a
 * wait on a word nobody notifies, with the sleep's time as its timeout, instead of the yield
 * and the sleep: see pause().
 *
 * On Windows a sleep ends on the system's timer tick (15.6 ms) unless the thread sleeps on a
 * high-resolution timer: an inference thread's object makes one with it, which its run_loop() and
 * execute() install for the calling thread, and a session makes one for its driver thread's
 * waits, which Core::wait_for_chunk installs for the wait (src/utils/HighResolutionTimer.h);
 * every sleep of the last phase is detail::sleep_for(), which sleeps on the installed one.
 *
 * The probe anira_backoff_probe (test/scheduler/backoff_probe.cpp) measures a schedule's
 * pickup, overshoot and CPU; contributing/testing.rst says how to run it.
 */
#ifndef ANIRA_UTILS_BACKOFF_H
#define ANIRA_UTILS_BACKOFF_H

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#include <immintrin.h>
#elif defined(_M_ARM64) && !defined(__aarch64__)
#include <intrin.h>  // MSVC on ARM64: __yield() (cpu_pause())
#endif

#if defined(__EMSCRIPTEN__) && defined(__wasm_atomics__)
#include <pthread.h>

#include <cstdint>
#endif

#if defined(_WIN32)
#include "HighResolutionTimer.h"
#endif

namespace anira::detail {

/// The calling thread sleeps for `duration`: the sleep of a backoff's last phase, and so of a
/// wait that sleeps the time left to its deadline (pause(limit)). std::this_thread::sleep_for,
/// except on Windows, where a thread with a high-resolution timer installed (an inference
/// thread's, or the session's for a driver thread's wait, HighResolutionTimer::ThreadScope)
/// sleeps on it and ends close to `duration` instead of on the next tick of the system's timer;
/// a thread without one, or whose timer could not be armed, sleeps as before.
inline void sleep_for(std::chrono::nanoseconds duration) noexcept {
#if defined(_WIN32)
    HighResolutionTimer* const timer = HighResolutionTimer::of_this_thread();
    if (timer != nullptr && timer->sleep_for(duration)) { return; }
#endif
    std::this_thread::sleep_for(duration);
}

/// A short busy-wait hint to the CPU: a few pause instructions where the architecture has one.
/// Empty on WebAssembly, which has no branch below: there a call returns at once, so a spin
/// "on the pause hint" is a bare busy loop and a paused retry of a Backoff an immediate one.
inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    _mm_pause();
    _mm_pause();
#elif __aarch64__
    // ISB instruction is better than WFE
    // https://stackoverflow.com/questions/70810121/why-does-hintspin-loop-use-isb-on-aarch64
    // Still on linux it maxes out the CPU, so the last phase of Backoff sleeps
    asm volatile("isb sy");
    asm volatile("isb sy");
    asm volatile("isb sy");
    asm volatile("isb sy");
    asm volatile("isb sy");
    asm volatile("isb sy");
    asm volatile("isb sy");
    asm volatile("isb sy");
#elif defined(_M_ARM64)
    // MSVC on ARM64, which defines _M_ARM64 and not __aarch64__ (clang-cl defines both and takes
    // the branch above) and has no GCC-style asm: without this branch the pause was empty. The
    // ARM YIELD hint (__yield() of <intrin.h>) says "this is a spin-wait loop", as x86's PAUSE
    // does; MSVC documents it for exactly that (a thread spinning on a lock), and Windows'
    // YieldProcessor() issues a YIELD on ARM64 too. Not __isb(_ARM64_BARRIER_SY), the GCC/Clang
    // path's instruction: its delay is a side effect of a pipeline flush, which no Windows
    // toolchain names as a spin hint. On a core without SMT a YIELD may retire like a NOP, so
    // this phase can be shorter than on the other paths; the backoff probe's Windows arm64 leg
    // measures it. Four hints, as the 32-bit ARM path below.
    __yield();
    __yield();
    __yield();
    __yield();
#elif __arm__
    asm volatile("yield");
    asm volatile("yield");
    asm volatile("yield");
    asm volatile("yield");
#endif
}

/// The shape of a Backoff: what a polling loop does between two failed retries. Nothing for the
/// first `m_immediate` retries, cpu_pause() for the next `m_paused`, then a sleep before every
/// retry after that (the last phase), each after a yield when `m_yield` is set: the first sleep
/// is `m_first_sleep`, each further one `m_factor` times the one before, none longer than
/// `m_cap`.
struct BackoffSchedule {
    int m_immediate = 0;                        ///< retries without a wait
    int m_paused = 0;                           ///< then retries behind a cpu_pause() each
    bool m_yield = false;                       ///< a yield before every sleep
    std::chrono::nanoseconds m_first_sleep{0};  ///< the first sleep of the last phase
    int m_factor = 1;                           ///< each sleep is the one before times this
    std::chrono::nanoseconds m_cap{0};          ///< and none is longer than this
};

#if defined(__EMSCRIPTEN__)
/// The library's schedule on WebAssembly, every polling loop's: 4 immediate retries, 32 paused
/// ones (immediate ones too here: cpu_pause() is empty on WebAssembly), then a 100 us wait per
/// retry (the schedule before the measurement). An idle inference
/// thread there parks on the wake word instead (InferenceThread), so the schedule serves the spin
/// locks and the engine room's claim loop alone, and no browser has measured another one yet.
inline constexpr BackoffSchedule k_backoff_schedule{
    .m_immediate = 4,
    .m_paused = 32,
    .m_yield = true,
    .m_first_sleep = std::chrono::microseconds(100),
    .m_factor = 1,
    .m_cap = std::chrono::microseconds(100),
};
#else
/// The library's schedule, every polling loop's, measured (anira_backoff_probe; the table is in
/// docs/sphinx/usage/context.rst): 16 immediate retries, 128 paused ones (a few microseconds in
/// all), then sleeps of 10, 20, 40 and 80 us and 100 us from there on, without a yield. Of the
/// shapes measured it keeps the idle CPU at or below the schedule before it (a yield and a fixed
/// 100 us sleep, whose yield gave the thread's CPU away on a loaded machine and cost more CPU on
/// an idle one) and has the shortest pickup on the worst machine: the longer spin takes a job
/// that comes right behind the last one, the short first sleeps one that comes soon after, and
/// the 100 us cap holds the idle CPU where it was.
inline constexpr BackoffSchedule k_backoff_schedule{
    .m_immediate = 16,
    .m_paused = 128,
    .m_yield = false,
    .m_first_sleep = std::chrono::microseconds(10),
    .m_factor = 2,
    .m_cap = std::chrono::microseconds(100),
};
#endif

/// The wait between two retries of a polling loop, one pause() per failed retry, by a
/// BackoffSchedule (the library's k_backoff_schedule unless one is given).
class Backoff {
public:
    constexpr Backoff() noexcept = default;
    explicit constexpr Backoff(const BackoffSchedule& schedule) noexcept
        : m_schedule(schedule), m_sleep(std::min(schedule.m_first_sleep, schedule.m_cap)) {}

    /// Whether the retries have reached the last phase, where pause() sleeps: the inference
    /// thread parks on its wake word there instead on WebAssembly.
    [[nodiscard]] bool in_last_phase() const noexcept {
        return m_step >= m_schedule.m_immediate + m_schedule.m_paused;
    }

    /// The sleep the next pause() of the last phase takes.
    [[nodiscard]] std::chrono::nanoseconds next_sleep() const noexcept { return m_sleep; }

    /// The sleep the next pause(limit) of the last phase takes: next_sleep(), or the limit when
    /// that is shorter (none at a limit of 0 or less).
    [[nodiscard]] std::chrono::nanoseconds sleep_within(
        std::chrono::nanoseconds limit) const noexcept {
        return std::max(std::chrono::nanoseconds(0), std::min(m_sleep, limit));
    }

    /// Waits before the next retry, by the phase the retries so far have reached.
    void pause() noexcept { pause(std::chrono::nanoseconds::max()); }

    /// pause() with the sleep of the last phase no longer than `limit`: a polling loop with a
    /// deadline passes the time it has left, so it never sleeps past the deadline
    /// (sleep_within). The schedule moves on as after an unclamped sleep.
    void pause(std::chrono::nanoseconds limit) noexcept {
        if (m_step < m_schedule.m_immediate) {
            ++m_step;
            return;
        }
        if (m_step < m_schedule.m_immediate + m_schedule.m_paused) {
            ++m_step;
            cpu_pause();
            return;
        }
        const std::chrono::nanoseconds sleep = sleep_within(limit);
        m_sleep = std::min(m_sleep * m_schedule.m_factor, m_schedule.m_cap);
        // The sleep is what matters: without it the thread consumes a whole core, the pause
        // hints (ISB, WFE) included, and on Linux a thread spinning like that was seen to be
        // suspended by the OS for a while now and then (missing samples).
#if defined(__EMSCRIPTEN__) && defined(__wasm_atomics__)
        // WebAssembly: a Wasm Worker is no pthread. It has no thread record (pthread_self() is
        // null), and this libc's sleep is a pthread's: before it waits it runs the queue of
        // calls proxied to the calling thread, by that record. A build with Emscripten's
        // assertions aborts the Worker there (assert(pthread_self()), proxying.c); one without
        // finds no queue for a thread without a record and goes on to sleep. So a thread
        // without a record waits here itself, on a word of its own that nobody notifies, for
        // the sleep's time (what emscripten_wasm_worker_sleep does); no yield, which does
        // nothing on such a thread. The audio worklet has no record either and may not wait at
        // all: it never backs off (see the file comment). A thread with a record (the main
        // thread, a host's pthread) sleeps through the libc below, as everywhere.
        if (pthread_self() == pthread_t{}) {
            int32_t unnotified = 0;
            __builtin_wasm_memory_atomic_wait32(&unnotified, 0, sleep.count());
            return;
        }
#endif
        if (m_schedule.m_yield) { std::this_thread::yield(); }
        detail::sleep_for(sleep);
    }

private:
    BackoffSchedule m_schedule = k_backoff_schedule;
    int m_step = 0;
    std::chrono::nanoseconds m_sleep =
        std::min(k_backoff_schedule.m_first_sleep, k_backoff_schedule.m_cap);
};

/// How a spin_then_block() wait ended.
enum class WaitEnd : uint8_t {
    Done,      ///< What the wait is for came: a look, or a sleep, found it (and took it).
    Deadline,  ///< The deadline passed first.
    Stopped,   ///< A slice ended without it and `stopped` said the wait has nothing to wait for.
};

/**
 * @brief The one wait of ANIRA_WAIT_BLOCKING (#302): `schedule`'s spin, then sleeps on a
 * semaphore, slice by slice, until what the wait is for comes, the deadline passes or the wait
 * is stopped
 *
 * Both of anira's blocking waits run it: an idle inference thread's wait for work
 * (InferenceThread::wait_for_job, `look` a dequeue, `sleep` asleep on the job queue's semaphore,
 * `stopped` its pool's stop) and the driver thread's wait for a chunk under driver_wait
 * ANIRA_WAIT_BLOCKING (Core::wait_for_chunk, `look` the chunk's completion word, `sleep` asleep on
 * its semaphore, `stopped` no inference thread in its loop for an explicit wait). The spin is the
 * schedule's immediate and paused looks, a look before each and one after the last, and nothing
 * else: hot spinning, no sleep (the schedule's last phase never runs here), so its length is the
 * schedule's alone (16 looks at once and 128 behind a CPU pause hint, a few microseconds, for the
 * library's). A job or a completion that comes within it is taken without a system call on
 * either side; one that comes later wakes the sleeper at once, where a thread asleep in a
 * backoff's sleep would see it only when that sleep ended. The semaphore never spins itself
 * (NativeSemaphore.h, #281): its spin is this one, in front of it.
 *
 * The sleeps last a slice each, the deadline's rest at most: a slice that ends without what the
 * wait is for asks `stopped`, since what stops a wait (a pool's stop, its threads gone) is not
 * what the semaphore counts. A bounded wait reads the clock between two looks of the spin and
 * ends there at its deadline; one without a deadline (`until` the latest time_point) reads no
 * clock in the spin.
 *
 * @param look One look: true when what the wait is for is there (and taken)
 * @param sleep One sleep on the semaphore until the time it is given at most: true when what the
 *              wait is for came before it ended
 * @param stopped Asked after a sleep that ended without it: true ends the wait (Stopped)
 * @param until The deadline; the latest time_point for none
 * @param slice The longest one sleep lasts, so how late `stopped` is asked
 * @param schedule The schedule whose immediate and paused looks are the spin
 * @return Done, Deadline or Stopped
 */
template <class Look, class Sleep, class Stopped>
WaitEnd spin_then_block(Look&& look,
                        Sleep&& sleep,
                        Stopped&& stopped,
                        std::chrono::steady_clock::time_point until,
                        std::chrono::steady_clock::duration slice,
                        const BackoffSchedule& schedule = k_backoff_schedule) {
    using Clock = std::chrono::steady_clock;
    const bool bounded = until != Clock::time_point::max();
    Backoff backoff(schedule);
    while (!backoff.in_last_phase()) {
        if (look()) { return WaitEnd::Done; }
        if (bounded && Clock::now() >= until) { return WaitEnd::Deadline; }
        backoff.pause();
    }
    if (look()) { return WaitEnd::Done; }
    while (true) {
        const Clock::time_point now = Clock::now();
        if (now >= until) { return WaitEnd::Deadline; }
        if (sleep(std::min(until, now + slice))) { return WaitEnd::Done; }
        if (stopped()) { return WaitEnd::Stopped; }
    }
}

}  // namespace anira::detail

#endif  // ANIRA_UTILS_BACKOFF_H
