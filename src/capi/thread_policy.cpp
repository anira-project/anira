#include "thread_policy.h"

#include <anira/abi/config.h>
#include <anira/abi/enums.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

#ifndef __EMSCRIPTEN__
#include <tanh/core/threading/Thread.h>
#endif
#if defined(__linux__)
#include <sched.h>  // the policies a thread's read-back names (scheduled_above)
#endif

#include "../scheduler/ThreadGroup.h"
#include "words.h"

namespace anira::capi {

namespace {

// Apple's time-constraint policy of the realtime threads while the context leaves it AUTO,
// until #255 derives the values from the prepared sessions (Windows and Linux ignore them).
// The threads serve every session, whatever its hop and budget, so they cannot ask for the
// cadence of any one of them:
// - no period: the threads have no single cadence;
// - constraint 15 ms: the budget of a 10 ms hop with half a hop to spare, and later than the
//   deadline of a host's I/O thread at buffers up to 720 samples at 48 kHz, so a job never
//   claims more urgency than the audio thread it feeds;
// - computation 7.5 ms: half the constraint, the least the kernel grants for it (it raises a
//   smaller request to that), and about one whole job of the two-model chain it was measured
//   with (2 to 3 ms and 5 to 7 ms per model), so most jobs end inside one real-time quantum.
// A real-time thread must block regularly or the kernel demotes it (about 1 s without blocking):
// both idle waits block between jobs after a few microseconds of spinning (the backoff
// schedule's 16 immediate and 128 paused looks; utils/Backoff.h), BLOCKING asleep on the run
// list's semaphore (detail::spin_then_block, scheduler/RunList.h), SPIN_BACKOFF in the sleeps
// of its last phase (10, 20, 40 and 80 µs, then 100 µs each). Threads whose run list never runs
// dry, under sustained overload, block in neither.
constexpr double k_default_computation_ms = 7.5;
constexpr double k_default_constraint_ms = 15.0;

// The kernel's ranges for the time constraint (tanh-lib refuses the same, never clamps).
constexpr double k_min_computation_ms = 0.05;
constexpr double k_max_computation_ms = 50.0;
constexpr int32_t k_min_fifo_priority = 1;
constexpr int32_t k_max_fifo_priority = 99;
constexpr int32_t k_min_nice = -20;
constexpr int32_t k_max_nice = 19;
constexpr int32_t k_min_relative_priority = -15;

const char* policy_name(scheduler::ThreadGroup group) noexcept {
    return group == scheduler::ThreadGroup::Realtime ? "realtime_thread_policy"
                                                     : "normal_thread_policy";
}

std::string number(double value) {
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%g", value);
    return text.data();
}

bool valid_priority(uint32_t priority) noexcept {
    return priority <= ANIRA_THREAD_PRIORITY_REALTIME;
}

/// A level's own nice on Linux and Android, tanh-lib's ladder: REALTIME's is its fallback's
/// (VERY_HIGH), BACKGROUND's its fallback's where SCHED_IDLE is refused.
int32_t level_nice(anira_thread_priority level) noexcept {
    switch (level) {
        case ANIRA_THREAD_PRIORITY_REALTIME:
        case ANIRA_THREAD_PRIORITY_VERY_HIGH: return -10;
        case ANIRA_THREAD_PRIORITY_HIGH: return -5;
        case ANIRA_THREAD_PRIORITY_LOW: return 10;
        case ANIRA_THREAD_PRIORITY_BACKGROUND: return 19;
        case ANIRA_THREAD_PRIORITY_AUTO:
        case ANIRA_THREAD_PRIORITY_NORMAL:
        case ANIRA_THREAD_PRIORITY_FORCE32: break;
    }
    return 0;
}

}  // namespace

anira_thread_priority resolved_priority(const anira_thread_policy& policy,
                                        scheduler::ThreadGroup group) noexcept {
    if (policy.priority != ANIRA_THREAD_PRIORITY_AUTO) {
        return static_cast<anira_thread_priority>(policy.priority);
    }
    return group == scheduler::ThreadGroup::Realtime ? ANIRA_THREAD_PRIORITY_REALTIME
                                                     : ANIRA_THREAD_PRIORITY_NORMAL;
}

anira_thread_policy resolved_policy(const anira_thread_policy& policy,
                                    scheduler::ThreadGroup group) noexcept {
    anira_thread_policy resolved = policy;
    resolved.struct_size = sizeof(anira_thread_policy);
    resolved.priority = resolved_priority(policy, group);
    resolved.reserved = 0;
    if (resolved.linux_nice == ANIRA_NICE_AUTO) {
        resolved.linux_nice = level_nice(static_cast<anira_thread_priority>(resolved.priority));
    }
    if (resolved.priority == ANIRA_THREAD_PRIORITY_REALTIME) {
        if (resolved.linux_fifo_priority == 0) {
            resolved.linux_fifo_priority = k_default_fifo_priority;
        }
        if (resolved.apple_computation_ms == 0.0) {
            resolved.apple_computation_ms = k_default_computation_ms;
        }
        if (resolved.apple_constraint_ms == 0.0) {
            resolved.apple_constraint_ms = k_default_constraint_ms;
        }
    }
    return resolved;
}

std::string differing_fields(const anira_thread_policy& first, const anira_thread_policy& second) {
    std::string fields;
    const auto add = [&fields](bool differs, const char* field) {
        if (!differs) { return; }
        fields += fields.empty() ? field : std::string(", ") + field;
    };
    add(first.priority != second.priority, "priority");
    add(first.linux_fifo_priority != second.linux_fifo_priority, "linux_fifo_priority");
    add(first.linux_nice != second.linux_nice, "linux_nice");
    add(first.apple_computation_ms != second.apple_computation_ms, "apple_computation_ms");
    add(first.apple_constraint_ms != second.apple_constraint_ms, "apple_constraint_ms");
    add(first.apple_period_ms != second.apple_period_ms, "apple_period_ms");
    add(first.apple_relative_priority != second.apple_relative_priority, "apple_relative_priority");
    return fields;
}

std::string thread_policy_refusal(const anira_thread_policy& policy, scheduler::ThreadGroup group) {
    const std::string name = policy_name(group);
    if (!valid_priority(policy.priority)) {
        return name + ".priority " + std::to_string(policy.priority) +
               " names no anira_thread_priority (ANIRA_THREAD_PRIORITY_AUTO 0 to "
               "ANIRA_THREAD_PRIORITY_REALTIME 6)";
    }
    const anira_thread_priority level = resolved_priority(policy, group);
    const bool realtime = level == ANIRA_THREAD_PRIORITY_REALTIME;
    const std::string read_by_realtime =
        std::string(" is read by the realtime level only, not by ") + priority_word(level);
    if (policy.linux_fifo_priority < 0 || policy.linux_fifo_priority > k_max_fifo_priority) {
        return name + ".linux_fifo_priority " + std::to_string(policy.linux_fifo_priority) +
               " is outside " + std::to_string(k_min_fifo_priority) + " to " +
               std::to_string(k_max_fifo_priority) + " (0 for the default, " +
               std::to_string(k_default_fifo_priority) + ")";
    }
    if (policy.linux_fifo_priority != 0 && !realtime) {
        return name + ".linux_fifo_priority " + std::to_string(policy.linux_fifo_priority) +
               read_by_realtime;
    }
    if (policy.linux_nice != ANIRA_NICE_AUTO &&
        (policy.linux_nice < k_min_nice || policy.linux_nice > k_max_nice)) {
        return name + ".linux_nice " + std::to_string(policy.linux_nice) + " is outside " +
               std::to_string(k_min_nice) + " to " + std::to_string(k_max_nice) +
               " (ANIRA_NICE_AUTO for the level's own)";
    }
    const std::array<std::pair<const char*, double>, 3> apple{{
        {"apple_computation_ms", policy.apple_computation_ms},
        {"apple_constraint_ms", policy.apple_constraint_ms},
        {"apple_period_ms", policy.apple_period_ms},
    }};
    for (const auto& [field, value] : apple) {
        if (!std::isfinite(value)) { return name + "." + field + " is not a finite number"; }
        if (value < 0.0) {
            return name + "." + field + " " + number(value) + " is negative (0 for the default)";
        }
        if (value != 0.0 && !realtime) {
            std::string refusal = name;
            refusal += ".";
            refusal += field;
            refusal += " ";
            refusal += number(value);
            refusal += read_by_realtime;
            return refusal;
        }
    }
    for (const auto& [field, value] : {std::pair{"apple_constraint_ms", policy.apple_constraint_ms},
                                       std::pair{"apple_period_ms", policy.apple_period_ms}}) {
        if (value > k_max_apple_time_ms) {
            return name + "." + field + " " + number(value) + " ms is above " +
                   number(k_max_apple_time_ms) +
                   " ms, the longest every Mac's timebase fits in the kernel's fields";
        }
    }
    if (policy.apple_computation_ms != 0.0 &&
        (policy.apple_computation_ms < k_min_computation_ms ||
         policy.apple_computation_ms > k_max_computation_ms)) {
        return name + ".apple_computation_ms " + number(policy.apple_computation_ms) +
               " is outside " + number(k_min_computation_ms) + " to " +
               number(k_max_computation_ms) + " ms (0 for anira's, " +
               number(k_default_computation_ms) + " ms)";
    }
    if (realtime) {
        const anira_thread_policy resolved = resolved_policy(policy, group);
        if (resolved.apple_constraint_ms < resolved.apple_computation_ms) {
            return name + ".apple_constraint_ms " + number(resolved.apple_constraint_ms) +
                   " ms is below the computation, " + number(resolved.apple_computation_ms) +
                   " ms (apple_computation_ms; 0 stands for anira's " +
                   number(k_default_computation_ms) + " within " + number(k_default_constraint_ms) +
                   " ms)";
        }
    }
    if (policy.apple_relative_priority < k_min_relative_priority ||
        policy.apple_relative_priority > 0) {
        return name + ".apple_relative_priority " + std::to_string(policy.apple_relative_priority) +
               " is outside " + std::to_string(k_min_relative_priority) + " to 0";
    }
    if (policy.apple_relative_priority != 0 && realtime) {
        return name + ".apple_relative_priority " + std::to_string(policy.apple_relative_priority) +
               " is read by the levels below realtime only";
    }
    return {};
}

std::string thread_policies_order_refusal(const anira_thread_policy& realtime,
                                          const anira_thread_policy& normal) {
    const anira_thread_policy realtime_resolved =
        resolved_policy(realtime, scheduler::ThreadGroup::Realtime);
    const anira_thread_policy normal_resolved =
        resolved_policy(normal, scheduler::ThreadGroup::Normal);
    const auto realtime_level = static_cast<anira_thread_priority>(realtime_resolved.priority);
    const auto normal_level = static_cast<anira_thread_priority>(normal_resolved.priority);
    if (realtime_level <= normal_level) {
        return std::string("realtime_thread_policy.priority ") + priority_word(realtime_level) +
               " is not above normal_thread_policy.priority " + priority_word(normal_level) +
               ": the realtime threads' level must stay strictly above the normal threads' "
               "(auto is realtime and normal)";
    }
    return {};
}

const char* priority_word(anira_thread_priority priority) noexcept {
    if (priority == ANIRA_THREAD_PRIORITY_AUTO) { return "auto"; }
    for (const auto& [word, value] : k_thread_priority_words) {
        if (value == priority) { return word; }
    }
    return "unknown";
}

#ifndef __EMSCRIPTEN__
thl::core::ThreadPolicy to_thread_policy(const anira_thread_policy& resolved) noexcept {
    thl::core::ThreadPolicy policy;
    switch (static_cast<anira_thread_priority>(resolved.priority)) {
        case ANIRA_THREAD_PRIORITY_BACKGROUND:
            policy.m_priority = thl::core::ThreadPriority::Background;
            break;
        case ANIRA_THREAD_PRIORITY_LOW: policy.m_priority = thl::core::ThreadPriority::Low; break;
        case ANIRA_THREAD_PRIORITY_HIGH: policy.m_priority = thl::core::ThreadPriority::High; break;
        case ANIRA_THREAD_PRIORITY_VERY_HIGH:
            policy.m_priority = thl::core::ThreadPriority::VeryHigh;
            break;
        case ANIRA_THREAD_PRIORITY_REALTIME:
            policy.m_priority = thl::core::ThreadPriority::RealTime;
            break;
        case ANIRA_THREAD_PRIORITY_AUTO:
        case ANIRA_THREAD_PRIORITY_NORMAL:
        case ANIRA_THREAD_PRIORITY_FORCE32:
            policy.m_priority = thl::core::ThreadPriority::Normal;
            break;
    }
    if (policy.m_priority == thl::core::ThreadPriority::RealTime) {
        // The REALTIME fields: tanh-lib refuses them on any other level.
        policy.m_linux.m_fifo_priority = resolved.linux_fifo_priority;
        policy.m_apple.m_time_constraint = {.m_period_ms = resolved.apple_period_ms,
                                            .m_computation_ms = resolved.apple_computation_ms,
                                            .m_constraint_ms = resolved.apple_constraint_ms};
    } else {
        // Below REALTIME: tanh-lib refuses a relative priority on REALTIME.
        policy.m_apple.m_relative_priority = resolved.apple_relative_priority;
    }
    policy.m_linux.m_nice = resolved.linux_nice;  // the level's own when the context left it AUTO
    return policy;
}

bool scheduled_above(const thl::core::ThreadState& realtime,
                     const thl::core::ThreadState& normal) noexcept {
#if defined(__linux__)
    // SCHED_DEADLINE is 6 in the kernel's uapi; glibc's <sched.h> does not name it.
    constexpr int k_sched_deadline = 6;
    const auto rank = [](const thl::core::LinuxThreadState& state) noexcept {
        if (state.m_policy == k_sched_deadline) { return 3; }
        if (state.m_policy == SCHED_FIFO || state.m_policy == SCHED_RR) { return 2; }
        return state.m_policy == SCHED_IDLE ? 0 : 1;
    };
    const thl::core::LinuxThreadState& high = realtime.m_linux;
    const thl::core::LinuxThreadState& low = normal.m_linux;
    if (rank(high) != rank(low)) { return rank(high) > rank(low); }
    if (rank(high) == 2) { return high.m_fifo_priority > low.m_fifo_priority; }
    return high.m_nice < low.m_nice;
#else
    return realtime.m_priority > normal.m_priority;
#endif
}
#endif

}  // namespace anira::capi
