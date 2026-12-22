// The kernel wait of anira's native semaphore on Windows (detail::KernelWait in
// NativeSemaphore.h): its calls into Windows, kept out of the header. Built on Windows alone
// (CMakeLists.txt); the guard leaves the file empty for a tool that reads it elsewhere.
#if defined(_WIN32)

#include "NativeSemaphore.h"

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
#include <cstdint>
#include <new>  // std::bad_alloc

namespace anira::detail {

namespace {

/// The milliseconds of a wait's timeout, rounded up: the wait never ends before `left`.
DWORD timeout_ms(std::chrono::nanoseconds left) noexcept {
    const auto ms = std::chrono::ceil<std::chrono::milliseconds>(left).count();
    constexpr auto k_longest = static_cast<std::chrono::milliseconds::rep>(INFINITE - 1);
    return static_cast<DWORD>(ms < k_longest ? ms : k_longest);
}

}  // namespace

KernelWait::KernelWait() {
    // A kernel object Windows refuses is a lack of kernel resources: std::bad_alloc, as for a
    // refused Mach semaphore, which the prepare reports as ANIRA_ERROR_OUT_OF_MEMORY.
    if (!m_timer.valid()) { throw std::bad_alloc(); }
    // A signal nobody waits for stays on it until a later wait takes it (MAXLONG at most).
    m_semaphore = CreateSemaphoreW(nullptr, 0, MAXLONG, nullptr);
    if (m_semaphore == nullptr) { throw std::bad_alloc(); }
}

KernelWait::~KernelWait() {
    if (m_semaphore != nullptr) { CloseHandle(m_semaphore); }
}

void KernelWait::wake(std::atomic<uint32_t>& /*word*/, uint32_t count) noexcept {
    // Its result is not needed: the waiter looks at the count after every return anyway. The
    // count is at most the semaphore's registered waiters, far below MAXLONG.
    ReleaseSemaphore(m_semaphore, static_cast<LONG>(count), nullptr);
}

KernelWaitEnd KernelWait::wait(std::atomic<uint32_t>& /*word*/,
                               const Clock::time_point* until,
                               DeadlineAccuracy accuracy) noexcept {
    DWORD result = WAIT_FAILED;
    if (until == nullptr) {
        result = WaitForSingleObject(m_semaphore, INFINITE);
    } else {
        const std::chrono::nanoseconds left = *until - Clock::now();
        if (left.count() <= 0) { return KernelWaitEnd::Returned; }
        if (accuracy == DeadlineAccuracy::Loose) {
            // A loose deadline: the wait's own timeout, which ends on the system timer's tick,
            // and the timer left alone (the job queue's many waiters would arm it in turn).
            result = WaitForSingleObject(m_semaphore, timeout_ms(left));
        } else if (m_timer.arm(left)) {
            // Asleep on both at once: a signal ends the sleep at once, the deadline within the
            // timer's resolution. Both signaled: the semaphore's index, the lower, is returned.
            const std::array<HANDLE, 2> handles{m_semaphore, m_timer.handle()};
            result = WaitForMultipleObjects(static_cast<DWORD>(handles.size()),
                                            handles.data(),
                                            FALSE,
                                            INFINITE);
        } else {
            // A timer Windows refused to arm (it never has): the wait's own timeout, which ends
            // on the system timer's tick.
            result = WaitForSingleObject(m_semaphore, timeout_ms(left));
        }
    }
    // A signal, the timer's due time or a timeout: the waiter looks at the count and its clock.
    return result == WAIT_FAILED ? KernelWaitEnd::Refused : KernelWaitEnd::Returned;
}

}  // namespace anira::detail

#endif  // _WIN32
