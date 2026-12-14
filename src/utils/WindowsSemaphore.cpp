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
#include <windows.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <system_error>

namespace anira::detail {

namespace {

/// The milliseconds of a wait's timeout, rounded up: the wait never ends before `left`.
DWORD timeout_ms(std::chrono::nanoseconds left) noexcept {
    const auto ms = std::chrono::ceil<std::chrono::milliseconds>(left).count();
    constexpr auto k_longest = static_cast<std::chrono::milliseconds::rep>(INFINITE - 1);
    return static_cast<DWORD>(ms < k_longest ? ms : k_longest);
}

}  // namespace

WindowsSemaphore::WindowsSemaphore(int initial_count) : m_count(initial_count) {
    if (!m_timer.valid()) {
        throw std::system_error(static_cast<int>(GetLastError()),
                                std::system_category(),
                                "anira: the semaphore's waitable timer");
    }
    // Units go to the kernel semaphore one per parked waiter, so its count stays small.
    m_parked = CreateSemaphoreW(nullptr, 0, MAXLONG, nullptr);
    if (m_parked == nullptr) {
        throw std::system_error(static_cast<int>(GetLastError()),
                                std::system_category(),
                                "anira: the semaphore's kernel semaphore");
    }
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
    if (try_acquire()) { return; }
    // Counted among the waiters; a unit released since the look above is taken here.
    if (m_count.fetch_sub(1, std::memory_order::acquire) > 0) { return; }
    WaitForSingleObject(m_parked, INFINITE);
}

bool WindowsSemaphore::try_acquire_until(std::chrono::steady_clock::time_point deadline) noexcept {
    if (try_acquire()) { return true; }
    if (m_count.fetch_sub(1, std::memory_order::acquire) > 0) { return true; }
    const std::array<HANDLE, 2> handles{m_parked, m_timer.handle()};
    while (true) {
        const std::chrono::nanoseconds left = deadline - std::chrono::steady_clock::now();
        if (left <= std::chrono::nanoseconds::zero()) { break; }
        // Parked on the kernel semaphore and the timer at once: a release ends the wait at
        // once, the deadline within the timer's resolution. A timer Windows refused to arm (it
        // never has) leaves the wait to the timeout's tick, as the standard semaphore's.
        const DWORD woken = m_timer.arm(left)
                                ? WaitForMultipleObjects(static_cast<DWORD>(handles.size()),
                                                         handles.data(),
                                                         FALSE,
                                                         INFINITE)
                                : WaitForSingleObject(m_parked, timeout_ms(left));
        if (woken == WAIT_OBJECT_0) { return true; }
        if (woken == WAIT_FAILED) { break; }
        // The timer's due time or a timeout: the loop looks at the clock again (another waiter
        // of the semaphore may have armed the timer for an earlier deadline).
    }
    return leave_or_take();
}

bool WindowsSemaphore::leave_or_take() noexcept {
    // moodycamel::LightweightSemaphore's way out of a timed wait. While the count is below zero
    // this waiter is still counted: it leaves (the count goes up by one) and the wait failed.
    // Otherwise a release() counted it already and its unit is on the kernel semaphore, or about
    // to be: this waiter takes it. The loop looks again whenever the take finds nothing, since a
    // waiter that came meanwhile may have taken that unit and be counted in its place.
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
        if (WaitForSingleObject(m_parked, 0) == WAIT_OBJECT_0) { return true; }
    }
}

}  // namespace anira::detail

#endif  // _WIN32
