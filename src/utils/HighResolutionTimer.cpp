// The timer anira's waits end by on Windows (HighResolutionTimer.h). Built on Windows alone
// (CMakeLists.txt); the guard leaves the file empty for a tool that reads it elsewhere.
#include "HighResolutionTimer.h"

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <atomic>
#include <chrono>

// Windows SDKs before 10.0.17134 (Windows 10 1803) do not name the flag; the value is the
// documented one, which an older Windows refuses at run time.
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace anira::detail {

namespace {

/// The calling thread's timer (HighResolutionTimer::ThreadScope), or null.
thread_local HighResolutionTimer* t_thread_timer = nullptr;

/// SetWaitableTimer to arm it, the waits on it.
constexpr DWORD k_timer_access = TIMER_MODIFY_STATE | SYNCHRONIZE;

/// The waitable timer's unit: a due time counts 100 ns.
constexpr std::chrono::nanoseconds::rep k_ns_per_unit = 100;

}  // namespace

HighResolutionTimer::HighResolutionTimer() noexcept
    : m_handle(CreateWaitableTimerExW(
          nullptr,
          nullptr,
          CREATE_WAITABLE_TIMER_MANUAL_RESET | CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
          k_timer_access)) {
    m_high_resolution = m_handle != nullptr;
    if (m_handle == nullptr) {
        // Before Windows 10 1803 the flag is refused (ERROR_INVALID_PARAMETER): an ordinary
        // timer, which ends on the tick as a sleep does there.
        m_handle = CreateWaitableTimerExW(nullptr,
                                          nullptr,
                                          CREATE_WAITABLE_TIMER_MANUAL_RESET,
                                          k_timer_access);
    }
}

HighResolutionTimer::~HighResolutionTimer() {
    if (m_handle != nullptr) { CloseHandle(m_handle); }
}

bool HighResolutionTimer::arm(std::chrono::nanoseconds after) noexcept {
    if (m_handle == nullptr) { return false; }
    // A negative due time is relative to now (the system's interrupt time, which no clock change
    // moves). Rounded up: the timer never ends before `after`.
    // (Divided first, so that the latest time a wait can name does not overflow.)
    const std::chrono::nanoseconds::rep units =
        (after.count() / k_ns_per_unit) + (after.count() % k_ns_per_unit > 0 ? 1 : 0);
    LARGE_INTEGER due{};
    due.QuadPart = -(units > 0 ? units : 1);
    return SetWaitableTimer(m_handle, &due, 0, nullptr, nullptr, FALSE) != FALSE;
}

bool HighResolutionTimer::sleep_for(std::chrono::nanoseconds duration) noexcept {
#ifdef ANIRA_TEST_SEAMS
    m_sleeps.fetch_add(1, std::memory_order::relaxed);
#endif
    if (duration <= std::chrono::nanoseconds::zero()) { return true; }
    // A wait that failed (a broken handle, never seen) did not sleep: the caller's fallback does.
    return arm(duration) && WaitForSingleObject(m_handle, INFINITE) == WAIT_OBJECT_0;
}

HighResolutionTimer::ThreadScope::ThreadScope(HighResolutionTimer& timer) noexcept
    : m_previous(t_thread_timer) {
    t_thread_timer = &timer;
}

HighResolutionTimer::ThreadScope::~ThreadScope() {
    t_thread_timer = m_previous;
}

HighResolutionTimer* HighResolutionTimer::of_this_thread() noexcept {
    return t_thread_timer;
}

}  // namespace anira::detail

#endif  // _WIN32
