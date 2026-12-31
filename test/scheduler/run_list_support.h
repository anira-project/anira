#ifndef ANIRA_TEST_SCHEDULER_RUN_LIST_SUPPORT_H
#define ANIRA_TEST_SCHEDULER_RUN_LIST_SUPPORT_H

// What the white-box tests of the run list share (test_RunList.cpp, test_RunListAllocation.cpp,
// test_InferenceThread.cpp): a loaded model of shared slots and no engine, a stand-in session of
// chunks of no tensors, an Async stand-in of jobs, and what a thread gives back behind a chunk or
// a job it took.

#include <anira/abi/enums.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "capi/handles.h"
#include "capi/port.h"
#include "capi/processor.h"
#include "capi/validate.h"
#include "engines/Adapter.h"
#include "scheduler/Actor.h"
#include "scheduler/ChunkStorage.h"
#include "scheduler/JobTable.h"
#include "scheduler/RunList.h"
#include "scheduler/SessionElement.h"

namespace anira_test {

/// A loaded model of shared slots and no engine: what a pick claims an instance of.
class SlotsOnly final : public anira::engine::Loaded {
private:
    void do_load(const anira::engine::Model& model) override { static_cast<void>(model); }
    std::unique_ptr<anira::engine::Prepared> do_prepare(
        const anira::engine::PrepareRequest& request) override {
        static_cast<void>(request);
        return nullptr;
    }
};

/// A loaded model of `instances` shared slots.
inline std::unique_ptr<SlotsOnly> slots_only(uint32_t instances) {
    auto loaded = std::make_unique<SlotsOnly>();
    anira::engine::Model model;
    model.m_instances = instances;
    loaded->load(model);
    return loaded;
}

/// A session of no tensors, no processor and no engine with `chunks` chunks of no tensors and a
/// ring of as many, at `priority`: what a pick reads.
class StandIn {
public:
    StandIn(int32_t priority, uint32_t chunks, bool one_at_a_time = false)
        : m_session(std::make_shared<anira::SessionElement>(0,
                                                            nullptr,
                                                            m_runner,
                                                            std::vector<size_t>{},
                                                            m_derived,
                                                            &m_hard,
                                                            1)) {
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            m_session->m_struct_pool.push_back(
                std::make_shared<anira::SessionElement::ThreadSafeStruct>(
                    std::vector<anira::capi::DerivedSpec>{},
                    std::vector<anira::capi::DerivedSpec>{},
                    std::vector<bool>{},
                    std::vector<bool>{},
                    anira::host_chunk_storage(),
                    64));
        }
        m_session->m_priority = priority;
        m_session->m_actor.prepare(chunks, priority, one_at_a_time);
    }

    anira::SessionElement& session() const { return *m_session; }
    anira::scheduler::Actor& actor() const { return m_session->m_actor; }
    int active() const { return m_session->m_active_inferences->load(); }
    /// The session as the core's entries take it.
    const std::shared_ptr<anira::SessionElement>& shared() const { return m_session; }

    /// A chunk reference onto the ring, as the driver thread pushes one.
    bool push(uint32_t entry, int64_t deadline_ns, anira::engine::Loaded* model = nullptr) const {
        return actor().push(anira::scheduler::ChunkRef{.m_entry = entry,
                                                       .m_model = model,
                                                       .m_deadline_ns = deadline_ns});
    }

private:
    anira::capi::Ports m_inputs{0};
    anira::capi::Ports m_outputs{0};
    anira::capi::ProcessorRunner m_runner{nullptr, m_inputs, m_outputs};
    anira::capi::Derived m_derived;
    anira::capi::HardContract m_hard;
    std::shared_ptr<anira::SessionElement> m_session;
};

/// What InferenceThread::run_taken gives back behind a chunk it ran, without the run: the
/// instance, the hold, the in-flight count.
inline void give_back(const anira::scheduler::Taken& taken) {
    if (taken.m_model != nullptr) { taken.m_model->release(taken.m_instance); }
    if (taken.m_held) { taken.m_session->m_actor.let_go(); }
    taken.m_session->m_active_inferences->fetch_sub(1);
}

/// An Async stand-in: a session of no tensors with a job table of `parallel` chunks and a
/// multi-producer ring of `tickets` job references, prepared as the core prepares one; its jobs
/// run one at a time where `one_at_a_time` (a stateful model's, held by the pick that takes one).
class JobStandIn {
public:
    /// `on_late`: what its jobs past their deadline do (a job's deadline is its record's, none
    /// unless a test stores one).
    JobStandIn(int32_t priority,
               uint32_t parallel,
               uint32_t tickets,
               bool one_at_a_time = false,
               anira_late_policy on_late = ANIRA_LATE_FINISH)
        : m_session(std::make_shared<anira::SessionElement>(0,
                                                            nullptr,
                                                            m_runner,
                                                            std::vector<size_t>{},
                                                            m_derived,
                                                            nullptr,
                                                            1)) {
        m_session->install_jobs(std::make_unique<anira::scheduler::JobTable>(
            anira::scheduler::JobForm{.m_on_late = on_late},
            parallel,
            tickets,
            1));
        m_session->prepare();
        m_session->m_priority = priority;
        m_session->m_actor.prepare(tickets, priority, one_at_a_time, /*multi_producer=*/true);
    }

    anira::SessionElement& session() const { return *m_session; }

    /// A job reference onto the ring, as a submit pushes one.
    bool push(uint32_t ticket_slot, int64_t deadline_ns, anira::engine::Loaded* model) const {
        return m_session->m_actor.push_shared(
            anira::scheduler::ChunkRef{.m_entry = ticket_slot,
                                       .m_offer = anira::scheduler::ChunkRef::k_job | 1U,
                                       .m_model = model,
                                       .m_deadline_ns = deadline_ns});
    }

private:
    anira::capi::Ports m_inputs{0};
    anira::capi::Ports m_outputs{0};
    anira::capi::ProcessorRunner m_runner{nullptr, m_inputs, m_outputs};
    anira::capi::Derived m_derived;
    std::shared_ptr<anira::SessionElement> m_session;
};

/// What InferenceThread::run_job gives back behind a job, without the run: the chunk of the pool,
/// then what give_back() gives.
inline void give_back_job(const anira::scheduler::Taken& taken) {
    taken.m_session->release_job_chunk(taken.m_entry);
    give_back(taken);
}

}  // namespace anira_test

#endif  // ANIRA_TEST_SCHEDULER_RUN_LIST_SUPPORT_H
