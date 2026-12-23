/*
 * A thread group's OS policy (anira_thread_policy): what its AUTO fields resolve to, what a
 * context config may not hold (thread_groups_refusal refuses it at anira_context_create and in
 * the context file's parser, the same on every platform), and natively the tanh-lib policy the
 * group's threads apply (scheduler::InferenceThread::start).
 */
#pragma once

#include <anira/abi/config.h>
#include <anira/abi/enums.h>

#include <cstddef>
#include <cstdint>
#include <string>

#ifndef __EMSCRIPTEN__
#include <tanh/core/threading/Thread.h>
#endif

#include "../scheduler/ThreadGroup.h"

namespace anira::capi {

/// The SCHED_FIFO priority anira's realtime threads ask for when linux_fifo_priority is 0:
/// the highest below JACK2's clients at 5, so also below RTKit's PipeWire, JUCE's
/// startRealtimeThread and threaded IRQs, and above every thread that is not real-time (#250:
/// it was 50, above most hosts' audio threads).
inline constexpr int32_t k_default_fifo_priority = 4;

/// The fields every caller of anira_thread_policy fills, through apple_relative_priority: the
/// least struct_size the setters and getters take (the Tier 2 rule).
inline constexpr size_t k_thread_policy_head = offsetof(anira_thread_policy, reserved);

/// Whether every field of a policy is AUTO: the policy a config holds when none was set, and
/// the one a group set to ANIRA_THREADS_SHARED takes.
bool is_auto(const anira_thread_policy& policy) noexcept;

/// A group's level: the policy's, or the group's default for ANIRA_THREAD_PRIORITY_AUTO
/// (REALTIME for the realtime threads, NORMAL for the normal threads). A value that names no
/// level is returned as it is (thread_policy_refusal refuses it).
anira_thread_priority resolved_priority(const anira_thread_policy& policy,
                                        scheduler::ThreadGroup group) noexcept;

/// The policy with its AUTO fields resolved for the group, what the group's threads apply:
/// the level; on REALTIME the SCHED_FIFO priority (k_default_fifo_priority) and Apple's time
/// constraint (anira's computation and constraint until #255 derives them from the prepared
/// sessions); the nice stays ANIRA_NICE_AUTO, the level's own. Two configs whose resolved
/// policies are equal run their threads alike (the mismatch check compares these).
anira_thread_policy resolved_policy(const anira_thread_policy& policy,
                                    scheduler::ThreadGroup group) noexcept;

/// The fields in which two resolved policies differ, comma-separated ("priority, linux_nice"),
/// for the mismatch Warning; empty when they are equal.
std::string differing_fields(const anira_thread_policy& first, const anira_thread_policy& second);

/// Why a group's policy cannot be applied, or empty: a value out of its range, a field its
/// level does not read. The text names the field with the group's setter prefix
/// ("realtime_thread_policy.linux_fifo_priority").
std::string thread_policy_refusal(const anira_thread_policy& policy, scheduler::ThreadGroup group);

/// The word of a level (the context file's "priority" and every message): "background", "low",
/// "normal", "high", "very_high", "realtime"; "auto" for ANIRA_THREAD_PRIORITY_AUTO.
const char* priority_word(anira_thread_priority priority) noexcept;

#ifndef __EMSCRIPTEN__
/// The tanh-lib policy of a resolved policy (resolved_policy), what a thread of the group
/// applies at its start.
thl::core::ThreadPolicy to_thread_policy(const anira_thread_policy& resolved) noexcept;
#endif

}  // namespace anira::capi
