#ifndef ANIRA_CAPI_WAIT_TIMEOUT_H
#define ANIRA_CAPI_WAIT_TIMEOUT_H

/*
 * The timeout of every blocking entry: a Hard handler's _wait twins and an Async handler's
 * anira_handler_ticket_wait and anira_handler_wait_ended. Private: never installed.
 */

#include <anira/abi/enums.h>
#include <anira/abi/export.h>

#include <chrono>

namespace anira::capi {

/// A timeout at or above this many milliseconds (about 31 years) waits without limit: the
/// double -> int64 nanosecond conversion and now() + budget would overflow.
inline constexpr double k_max_wait_ms = 1e12;

/// A blocking entry's timeout_ms is 0 or more milliseconds, or ANIRA_WAIT_FOREVER; any other
/// negative value and NaN are refused as an argument. The alpha's ANIRA_WAIT_CONTRACT (-2.0),
/// which a binary built against it may still pass, is one of them: it would otherwise wait
/// without limit on the caller's thread.
inline bool accepted_timeout(double timeout_ms) noexcept ANIRA_NONBLOCKING {
    return timeout_ms >= 0.0 || timeout_ms == ANIRA_WAIT_FOREVER;
}

/// timeout_ms -> the wait's budget: 0 or more milliseconds below k_max_wait_ms is that budget;
/// ANIRA_WAIT_FOREVER and anything at or above k_max_wait_ms wait without limit. Only a timeout
/// accepted_timeout() accepted reaches it.
inline std::chrono::steady_clock::duration wait_budget(double timeout_ms) noexcept {
    if (timeout_ms >= 0.0 && timeout_ms < k_max_wait_ms) {
        return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double, std::milli>(timeout_ms));
    }
    return std::chrono::steady_clock::duration::max();
}

/// The deadline of a wait of `budget` from now: the latest time_point for one without limit.
inline std::chrono::steady_clock::time_point wait_deadline(
    std::chrono::steady_clock::duration budget) noexcept {
    if (budget == std::chrono::steady_clock::duration::max()) {
        return std::chrono::steady_clock::time_point::max();
    }
    return std::chrono::steady_clock::now() + budget;
}

}  // namespace anira::capi

#endif  // ANIRA_CAPI_WAIT_TIMEOUT_H
