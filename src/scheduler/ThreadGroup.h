#ifndef ANIRA_SCHEDULER_THREADGROUP_H
#define ANIRA_SCHEDULER_THREADGROUP_H

#include <cstdint>

namespace anira::scheduler {

/**
 * @brief The two thread groups of a context (anira_context_config_set_realtime_threads,
 * anira_context_config_set_normal_threads): the realtime threads run REALTIME work at the
 * real-time OS class, the normal threads NORMAL work at the normal one. A thread's group is its
 * name and OS class (InferenceThread::start) and the idle wait it runs; the work it takes is its
 * work classes (InferenceThread::work_classes), which a group set to ANIRA_THREADS_SHARED widens.
 */
enum class ThreadGroup : uint8_t { Realtime = 0, Normal = 1 };

/**
 * @brief A number of threads per thread group: a context's counts as the core resolved them
 * (Core::register_context, what a later prepare grows a group to while the context lives) or the
 * groups' sizes (Core::prospective_group_sizes).
 */
struct GroupSizes {
    uint32_t m_realtime = 0;
    uint32_t m_normal = 0;

    /// The number of `group`.
    uint32_t of(ThreadGroup group) const noexcept {
        return group == ThreadGroup::Realtime ? m_realtime : m_normal;
    }
    /// The number of `group`, to set.
    uint32_t& of(ThreadGroup group) noexcept {
        return group == ThreadGroup::Realtime ? m_realtime : m_normal;
    }

    friend bool operator==(const GroupSizes&, const GroupSizes&) = default;
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_THREADGROUP_H
