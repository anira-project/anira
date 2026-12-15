#ifndef ANIRA_REALTIMESANITIZER_H
#define ANIRA_REALTIMESANITIZER_H

#ifdef ANIRA_WITH_RTSAN
#include <sanitizer/rtsan_interface.h>

// Marks a function that intentionally blocks (sleeps, waits). RealtimeSanitizer
// reports the moment such a function is CALLED from a [[clang::nonblocking]]
// context — deterministically, even on runs where the blocking branch would not
// have executed — instead of only when a blocking syscall actually fires.
#define ANIRA_BLOCKING [[clang::blocking]]
#else
#define ANIRA_BLOCKING
#endif

namespace anira::detail {

/**
 * @brief RealtimeSanitizer off for the calling thread while an object of this type lives
 *
 * On an ANIRA_WITH_RTSAN build __rtsan::ScopedDisabler, nothing otherwise. For the one wait the
 * library makes inside an ANIRA_NONBLOCKING entry on purpose: an ordinary Hard entry under a
 * driver ratio above 0 waits for its block (Core::wait_for_chunk), and its docs say that the
 * wait is outside RealtimeSanitizer's scope. Everything before and after the wait stays
 * checked. Never to silence a finding of real-time code.
 */
#ifdef ANIRA_WITH_RTSAN
using RtsanExempt = __rtsan::ScopedDisabler;
#else
struct RtsanExempt {
    RtsanExempt() = default;
    RtsanExempt(const RtsanExempt&) = delete;
    RtsanExempt& operator=(const RtsanExempt&) = delete;
    RtsanExempt(RtsanExempt&&) = delete;
    RtsanExempt& operator=(RtsanExempt&&) = delete;
    ~RtsanExempt() = default;
};
#endif

}  // namespace anira::detail

#endif  // ANIRA_REALTIMESANITIZER_H
