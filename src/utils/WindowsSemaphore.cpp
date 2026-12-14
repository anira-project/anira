// anira::Semaphore's backend on Windows (WindowsSemaphore.h). Built on Windows alone
// (CMakeLists.txt); the guard leaves the file empty for a tool that reads it elsewhere.
#include "WindowsSemaphore.h"

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <anira/abi/status.h>
#include <windows.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>

#include "StatusError.h"

namespace anira::detail {

namespace {

/// The milliseconds of a wait's timeout, rounded up: the wait never ends before `left`.
DWORD timeout_ms(std::chrono::nanoseconds left) noexcept {
    const auto ms = std::chrono::ceil<std::chrono::milliseconds>(left).count();
    constexpr auto k_longest = static_cast<std::chrono::milliseconds::rep>(INFINITE - 1);
    return static_cast<DWORD>(ms < k_longest ? ms : k_longest);
}

/// How long a waiter whose deadline passed parks before it looks at the count again, while the
/// unit a release counted for it has not reached the kernel semaphore yet.
constexpr std::chrono::microseconds k_unit_recheck{50};

/// acquire()'s deadline: a timed wait without one in sight.
constexpr std::chrono::hours k_no_deadline{24};

/// The status of a kernel object the operating system refused: out of resources, as for a
/// thread it refuses (anira_inference_thread_start).
StatusError refused(const char* object) {
    const DWORD error = GetLastError();
    return StatusError(ANIRA_ERROR_OUT_OF_MEMORY,
                       std::string("semaphore: the operating system refused its ") + object +
                           " (error " + std::to_string(error) + ")");
}

}  // namespace

WindowsSemaphore::WindowsSemaphore(int initial_count) : m_count(initial_count) {
    if (!m_timer.valid()) { throw refused("waitable timer"); }
    // Units go to the kernel semaphore one per parked waiter, so its count stays small.
    m_parked = CreateSemaphoreW(nullptr, 0, MAXLONG, nullptr);
    if (m_parked == nullptr) { throw refused("kernel semaphore"); }
}

WindowsSemaphore::~WindowsSemaphore() {
    if (m_parked != nullptr) { CloseHandle(m_parked); }
}

void WindowsSemaphore::release() noexcept {
    // A count below zero before the add: a waiter is parked, or about to park, and the unit
    // goes to it through the kernel semaphore. ReleaseSemaphore orders this thread's writes
    // before the waiter's return (Windows' synchronization functions are full barriers).
    if (m_count.fetch_add(1, std::memory_order::release) < 0) {
        ReleaseSemaphore(m_parked, 1, nullptr);
    }
}

void WindowsSemaphore::acquire() noexcept {
    // The timed wait with a deadline far away, again until it gets a unit: one way to park, whose
    // failed wait (a broken handle, never seen) leaves the waiters instead of passing for a unit.
    while (!try_acquire_until(std::chrono::steady_clock::now() + k_no_deadline)) {}
}

bool WindowsSemaphore::try_acquire_until(std::chrono::steady_clock::time_point deadline) noexcept {
    if (try_acquire()) { return true; }
    // A deadline that passed already is a poll: this thread is never counted among the waiters.
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    // Counted among the waiters; a unit released since the look above is taken here.
    if (m_count.fetch_sub(1, std::memory_order::acquire) > 0) { return true; }
    while (true) {
        const std::chrono::nanoseconds left = deadline - std::chrono::steady_clock::now();
        if (left <= std::chrono::nanoseconds::zero()) { break; }
        const Woken woken = park(left);
        if (woken == Woken::Unit) { return true; }
        if (woken == Woken::Failed) { break; }
        // The timer's due time: the loop looks at the clock again (another waiter of the
        // semaphore may have armed the timer for an earlier deadline).
    }
    return leave_or_take();
}

WindowsSemaphore::Woken WindowsSemaphore::park(std::chrono::nanoseconds left) noexcept {
    // On the kernel semaphore and the timer at once: a release ends the wait at once, the
    // timer within its resolution. A timer Windows refused to arm (it never has) leaves the wait
    // to the timeout's tick, as the standard semaphore's.
    const std::array<HANDLE, 2> handles{m_parked, m_timer.handle()};
    const DWORD woken = m_timer.arm(left)
                            ? WaitForMultipleObjects(static_cast<DWORD>(handles.size()),
                                                     handles.data(),
                                                     FALSE,
                                                     INFINITE)
                            : WaitForSingleObject(m_parked, timeout_ms(left));
    if (woken == WAIT_OBJECT_0) { return Woken::Unit; }
    if (woken == WAIT_FAILED) { return Woken::Failed; }
    return Woken::Time;
}

bool WindowsSemaphore::leave_or_take() noexcept {
    // moodycamel::LightweightSemaphore's way out of a timed wait. While the count is below zero
    // this waiter is still counted: it leaves (the count goes up by one) and the wait failed.
    // Otherwise a release() counted it already and its unit is on the kernel semaphore, or about
    // to be: this waiter takes it. Until the unit is there it parks for a short while rather than
    // spin, which could keep a releaser preempted between its add and its ReleaseSemaphore off
    // this core. Then it looks again, since a waiter that came meanwhile may have taken that
    // unit and be counted in its place. A failed wait (never seen) is no unit: it looks again.
    while (true) {
        std::ptrdiff_t count = m_count.load(std::memory_order::acquire);
        if (count < 0) {
            if (m_count.compare_exchange_strong(count,
                                                count + 1,
                                                std::memory_order::relaxed,
                                                std::memory_order::relaxed)) {
                return false;
            }
            continue;
        }
        if (park(k_unit_recheck) == Woken::Unit) { return true; }
    }
}

}  // namespace anira::detail

#endif  // _WIN32
