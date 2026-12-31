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
#ifndef __EMSCRIPTEN__
static_assert(k_default_fifo_priority == thl::core::LinuxThreadPolicy::k_default_fifo_priority,
              "anira's realtime threads ask for tanh-lib's default SCHED_FIFO priority");
#endif

/// The longest Apple constraint and period anira takes, in milliseconds: what every Mac's
/// timebase fits in the kernel's 32-bit fields (Intel's 1 ns ticks are the finest); a longer one
/// could be refused when a thread applies it (tanh-lib falls back to VeryHigh).
inline constexpr double k_max_apple_time_ms = 4294.0;

/// The fields every caller of anira_thread_policy fills, through apple_relative_priority: the
/// least struct_size the setters and getters take (the Tier 2 rule).
inline constexpr size_t k_thread_policy_head = offsetof(anira_thread_policy, reserved);

/// A group's level: the policy's, or the group's default for ANIRA_THREAD_PRIORITY_AUTO
/// (REALTIME for the realtime threads, NORMAL for the normal threads). A value that names no
/// level is returned as it is (thread_policy_refusal refuses it).
anira_thread_priority resolved_priority(const anira_thread_policy& policy,
                                        scheduler::ThreadGroup group) noexcept;

/// The policy with its AUTO fields resolved for the group, what the group's threads apply:
/// the level; the nice, the level's own (REALTIME's is its fallback's, VERY_HIGH's: -10); on
/// REALTIME the SCHED_FIFO priority (k_default_fifo_priority) and Apple's time constraint
/// (anira's computation and constraint until #255 derives them from the prepared sessions). Two
/// configs whose resolved policies are equal run their threads alike (the mismatch check
/// compares these).
anira_thread_policy resolved_policy(const anira_thread_policy& policy,
                                    scheduler::ThreadGroup group) noexcept;

/// The fields in which two resolved policies differ, comma-separated ("priority, linux_nice"),
/// for the mismatch Warning; empty when they are equal.
std::string differing_fields(const anira_thread_policy& first, const anira_thread_policy& second);

/// Why a group's policy cannot be applied, or empty: a value out of its range, a field its
/// level does not read. The text names the field with the group's setter prefix
/// ("realtime_thread_policy.linux_fifo_priority").
std::string thread_policy_refusal(const anira_thread_policy& policy, scheduler::ThreadGroup group);

/// Why the two groups' policies cannot run together, or empty: the realtime threads' level not
/// strictly above the normal threads' (D16). Only for two groups with threads of their own.
std::string thread_policies_order_refusal(const anira_thread_policy& realtime,
                                          const anira_thread_policy& normal);

/// The word of a level (the context file's "priority" and every message): "background", "low",
/// "normal", "high", "very_high", "realtime"; "auto" for ANIRA_THREAD_PRIORITY_AUTO.
const char* priority_word(anira_thread_priority priority) noexcept;

#ifndef __EMSCRIPTEN__
/// The tanh-lib policy of a resolved policy (resolved_policy), what a thread of the group
/// applies at its start.
thl::core::ThreadPolicy to_thread_policy(const anira_thread_policy& resolved) noexcept;

/// Whether a thread that runs under `realtime` is scheduled above one under `normal`, by what
/// each read back once it applied its policy (#334's run-time check of what the system granted,
/// beside thread_policies_order_refusal's check of what a context asks for): on Linux and
/// Android the kernel's values (SCHED_DEADLINE above SCHED_FIFO and SCHED_RR, those above
/// SCHED_OTHER and SCHED_BATCH, those above SCHED_IDLE; two real-time threads by their priority,
/// two others by their nice, a lower one above), elsewhere the level in effect.
bool scheduled_above(const thl::core::ThreadState& realtime,
                     const thl::core::ThreadState& normal) noexcept;
#endif

}  // namespace anira::capi
