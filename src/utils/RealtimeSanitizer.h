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
 * On an ANIRA_WITH_RTSAN build __rtsan::ScopedDisabler, nothing otherwise. For the four things
 * the library runs inside a real-time context on purpose, which its docs put outside
 * RealtimeSanitizer's scope: the wait of an ordinary Hard entry under a driver ratio above 0 for
 * its block (Core::wait_for_chunk); the wake of the inference threads asleep on the run list's
 * semaphore (scheduler::RunList::wake: a call of the driver thread that pushed chunks while an
 * inference thread of an ANIRA_WAIT_BLOCKING pool sleeps, #302; one wake per call: one system call,
 * on Apple platforms one semaphore_signal per thread woken), whose adds to the count before it stay
 * checked; the reset and process of an engine without
 * ANIRA_ENGINE_FLAG_REALTIME_SAFE that a forced inline handler runs on the driver thread
 * (Core::call_engine); and a processor phase whose bit is not in the processor's realtime_phases,
 * on whichever thread runs it (capi::ProcessorRunner::run_phase, which is ANIRA_NONBLOCKING, so
 * an inference hook on an inference thread runs in a real-time context too). Everything around
 * them stays checked. Never to silence a finding of real-time code.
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
