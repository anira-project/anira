// anira/abi/handler.h, the control entries: the pipeline, the handler's create, prepare,
// add_variant, remove_variant and destroy, and the plan report.
//
// The control entries sit behind the exception firewall of capi_internal.h; prepare,
// add_variant, remove_variant and destroy run one at a time on a handler, under its control
// lock, and the two variant entries run beside the playing stream ("the variants of a
// handler"). The rest of the header lives in files named for their job: the Hard entries in
// hard.cpp, the plan query and the selection entries in selection.cpp; what every entry checks
// is entry.h's. The Async contract's ticket entries, anira/abi/ticket.h's from M3-C on, take
// ticket.{h,cpp}, reserved for them.
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/abi/version.h>
#include <tanh/core/threading/RCU.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "../engines/Adapter.h"
#include "../engines/Adapters.h"
#include "../engines/DescriptorAdapter.h"
#include "../platform/memory_probe.h"
#include "../scheduler/ChunkMark.h"
#include "../scheduler/Core.h"
#include "../scheduler/FigureKey.h"
#include "../scheduler/HardStream.h"
#include "../scheduler/InferenceManager.h"
#include "../scheduler/InferenceThread.h"
#include "../scheduler/JobStream.h"
#include "../scheduler/JobTable.h"
#include "../scheduler/LatencyCalculator.h"
#include "../scheduler/SessionElement.h"
#include "../scheduler/TensorRun.h"
#include "../scheduler/ThreadGroup.h"
#include "../scheduler/TimeEstimate.h"
#include "../scheduler/Warmup.h"
#include "../utils/Logger.h"
#include "../utils/RtLatch.h"
#include "../utils/ThreadIdentity.h"
#include "backend_id.h"
#include "capi_internal.h"
#include "context.h"
#include "engine.h"
#include "enumerate.h"
#include "ext_registry.h"
#include "handler.h"
#include "handles.h"
#include "hard.h"
#include "memory.h"
#include "port.h"
#include "processor.h"
#include "providers.h"
#include "validate.h"
#include "words.h"

#ifdef __EMSCRIPTEN__
#include "../platform/emscripten/em_hooks.h"
#endif

using anira::capi::k_backend_id_head;
using anira::capi::translate_exception;

namespace {

using anira::capi::StatusError;

// The fixed heads of the report records (struct_size and the uint32_t fields before the
// first pointer or double): the least a caller's header must carry.
constexpr uint32_t k_plan_info_head = 4 * sizeof(uint32_t);
constexpr uint32_t k_plan_slot_head = 8 * sizeof(uint32_t);
constexpr uint32_t k_plan_ext_head = 2 * sizeof(uint32_t);

// The three leading slots of a callback descriptor: struct_size, abi_version, user_data.
constexpr uint32_t k_processor_desc_head =
    offsetof(anira_processor_desc, user_data) + sizeof(void*);
constexpr uint32_t k_engine_desc_head = offsetof(anira_engine_desc, user_data) + sizeof(void*);
/// Every bit anira_processor_desc.realtime_phases may carry: the five per-chunk phases of a
/// processor.
constexpr uint32_t k_realtime_phases =
    ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS) |
    ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) | ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE) |
    ANIRA_PHASE_BIT(ANIRA_PHASE_RESET);
/// Every flags bit anira/abi/engine.h defines: an engine's promises.
constexpr uint32_t k_engine_flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL |
                                    ANIRA_ENGINE_FLAG_REALTIME_SAFE |
                                    ANIRA_ENGINE_FLAG_DYNAMIC_TIME | ANIRA_ENGINE_FLAG_STATE_ALIAS;
/// The prefix of the engine ids anira keeps for itself: an engine created under it is refused,
/// with one exception, anira.v2.custom (words.h k_v2_custom_engine), the id
/// anira/compat/v2.hpp creates a 2.x custom backend under.
constexpr const char* k_anira_id_prefix = "anira.";
// The recipe of every slot in this pre-release: host memory. Static storage of the library.
constexpr const char* k_host_recipe = "host";

// ==== the control lock, as an entry asks about it =============================================

// Whether the calling thread is inside a control entry of the handler: the holder of its
// control lock, which the calling thread is when it runs a callback of that entry (an engine's
// or a processor's prepare, a load). One load and a compare of two thread identities
// (anira::detail::ThreadIdentity, which tells a Wasm Worker from nobody too): no lock.
bool holds_control(const anira_handler& handler) noexcept ANIRA_NONBLOCKING {
    return handler.m_control_holder.load(std::memory_order_acquire) ==
           anira::detail::this_thread_identity();
}

// Whether the calling thread is inside a driver-thread entry of the handler (DriverEntry), which
// it is when it runs a processor's phase or hook, or the miss callback, of such an entry. One
// relaxed load and a compare: only the thread that made the mark can find its own identity in
// it, in its own program order; any other thread reads the value-initialised identity or another
// thread's, never its own, whatever store it sees.
bool inside_driver_entry(const anira_handler& handler) noexcept ANIRA_NONBLOCKING {
    return handler.m_driver_entry_thread.load(std::memory_order_relaxed) ==
           anira::detail::this_thread_identity();
}

// Whether the calling thread is an inference thread running a chunk of a session of the handler
// (ChunkMark), which it is when it runs a processor's inference hook or an engine's call there.
// A walk of the thread's own marks, reading the const handler of each marked session (alive while
// its mark is): the handler itself and the session it holds now are never read, so the answer
// holds whatever another thread's control entry does to the handler meanwhile. Not nonblocking:
// a control thread's first access to the library's thread-local storage may allocate.
bool inside_chunk(const anira_handler& handler) noexcept {
    return anira::ChunkMark::runs_chunk_of(handler);
}

// ==== the slots ===============================================================================

// The invariant of create and prepare (anira::capi::stream_port_refusal): asserted in a debug
// build and refused (ANIRA_ERROR_INTERNAL) in every build, before anything reads a ring.
void check_stream_ports(const anira::capi::Derived& derived,
                        const anira_handler& handler,
                        const char* entry) {
    const std::string refusal =
        anira::capi::stream_port_refusal(derived, handler.m_input_ports, handler.m_output_ports);
    assert(refusal.empty() && "a tensor with a stream has no stream port");
    if (!refusal.empty()) {
        throw StatusError(ANIRA_ERROR_INTERNAL, std::string(entry) + ": " + refusal);
    }
}

// ==== prepare's pieces ========================================================================

// A part of a control entry as the allocation test sees it: the handler's probe is told when
// the part starts and when it is done (anira_handler::m_allocation_probe, NULL outside that
// test; anira::capi::AllocationScope says which parts there are).
class ProbedScope {
public:
    ProbedScope(const anira_handler& handler, anira::capi::AllocationScope scope) noexcept
        : m_probe(handler.m_allocation_probe), m_scope(scope) {
        if (m_probe != nullptr) { m_probe(m_scope, true); }
    }
    ~ProbedScope() {
        if (m_probe != nullptr) { m_probe(m_scope, false); }
    }
    ProbedScope(const ProbedScope&) = delete;
    ProbedScope& operator=(const ProbedScope&) = delete;
    ProbedScope(ProbedScope&&) = delete;
    ProbedScope& operator=(ProbedScope&&) = delete;

private:
    void (*m_probe)(anira::capi::AllocationScope scope, bool entered) noexcept;
    anira::capi::AllocationScope m_scope;
};

// The processor's unprepare, once per successful prepare, when no phase call of this handler can
// run any more: what its prepare handed back for this handler goes back to it.
void unprepare_processor(anira_handler& handler) noexcept {
    if (!handler.m_processor_unprepare_owed) { return; }
    handler.m_processor_unprepare_owed = false;
    const anira::capi::ProcessorCarrier* const processor = handler.m_pipeline.m_processor.get();
    if (processor != nullptr && processor->desc().unprepare != nullptr) {
        processor->desc().unprepare(handler.m_processor_prepared, processor->desc().user_data);
    }
    handler.m_processor_prepared = nullptr;
    if (handler.m_pp != nullptr) { handler.m_pp->set_prepared(nullptr); }
}

// Declared state: both buffers of every pair at zeros, and the port forgets the generation it
// was last bound under, while no chunk of the session can touch it (the Static values stay).
void zero_state_ports(anira_handler& handler) noexcept {
    for (anira::capi::Port& port : handler.m_input_ports) {
        auto* state = std::get_if<anira::capi::StatePort>(&port);
        if (state == nullptr || !state->m_value.has_value()) { continue; }
        state->m_value->zero_both();
        state->m_generation = anira::capi::StatePort::k_no_generation;
        state->m_state_epoch = 0;
    }
}

// The domain of every declared State pair of `inputs`, the input ports of a session: the
// declared host-end domain of its slot (`host_domains`, off the contract), set while no chunk
// of that session exists. The pair is the model's, in the engine domain of the plans that run
// it, host memory for every engine of this pre-release; the declared domain of the slot
// overrides it.
void set_state_domains(anira::capi::Ports& inputs, const anira::capi::HostDomains& host_domains) {
    for (size_t slot = 0; slot < inputs.size() && slot < host_domains.m_inputs.size(); ++slot) {
        auto* state = std::get_if<anira::capi::StatePort>(&inputs[slot]);
        if (state == nullptr || !state->m_value.has_value()) { continue; }
        state->m_value->set_domain(host_domains.m_inputs[slot]);
    }
}

/// The plan rows of a handler, built and not yet published: what stage_plan_rows() makes and
/// thl::RCU::commit() publishes. Dropped without a commit, it frees its rows and the handler's
/// published rows are as they were; until the commit its rows may still be changed.
using StagedPlanRows = thl::RCU<anira::capi::PlanRows>::Staged;

// Builds the handler's plan rows as the selection entries read them (anira::capi::PlanRows),
// and makes the room their publication needs: one row per plan of m_plans and then of `added`
// (the plans a control entry is about to append to m_plans), by value, with the two id strings
// copied into the version itself. Everything of the publication that can fail happens here:
// when it throws (std::bad_alloc) nothing was published. handler.m_plan_rows.commit()
// publishes the result and cannot fail; between the two nothing else publishes the rows
// (thl::RCU::commit's rule), which the handler's control lock keeps. Control thread.
StagedPlanRows stage_plan_rows(anira_handler& handler,
                               std::span<const anira::capi::Plan> added = {}) {
    return handler.m_plan_rows.stage_replace([&handler, added](anira::capi::PlanRows& rows) {
        rows.m_rows.reserve(handler.m_plans.size() + added.size());
        const auto append = [&rows](const anira::capi::Plan& plan) {
            anira_plan_info row = plan.m_info;
            if (row.engine_id != nullptr) {
                rows.m_strings.emplace_back(row.engine_id);
                row.engine_id = rows.m_strings.back().c_str();
            }
            if (row.provider_id != nullptr) {
                rows.m_strings.emplace_back(row.provider_id);
                row.provider_id = rows.m_strings.back().c_str();
            }
            rows.m_rows.push_back(row);
        };
        std::ranges::for_each(handler.m_plans, append);
        std::ranges::for_each(added, append);
    });
}

// Publishes the handler's plan rows from m_plans (stage_plan_rows, then the commit). Control
// thread; a selection entry that holds a lease keeps the version it claimed. When it throws
// (std::bad_alloc) nothing was published.
void publish_plan_rows(anira_handler& handler) {
    handler.m_plan_rows.commit(stage_plan_rows(handler));
}

// Releases the session and everything prepare built; the handler is unprepared afterwards.
// The session goes first (Core::release_session drains the in-flight work and joins the pool
// with the last session), then the processor, the processor's unprepare, the reports (the rows
// of the prepare's, and the reports of the control entries since: a host's pointers to those
// end here) and the plan table; the contract snapshot and the derivation stay until the next
// prepare replaces them or destroy frees them. The rings stay in their stream ports, which the
// next prepare re-sizes.
// What the getters answer from goes back to its unprepared value first, behind m_prepared: no
// report, no entries, no latency (the selection stays; the next session starts it at 0).
void unprepare(anira_handler& handler) noexcept {
    handler.m_runnable.store(false, std::memory_order_release);
    handler.m_prepared.store(false, std::memory_order_release);
    handler.m_published_report.store(nullptr, std::memory_order_release);
    handler.m_num_entries.store(0, std::memory_order_relaxed);
    for (std::atomic<uint32_t>& latency : handler.m_latencies) {
        latency.store(0, std::memory_order_relaxed);
    }
    handler.m_manager.reset();
    // An Async session: its release ends the queued jobs CANCELLED and waits for the running
    // ones; the tickets of its table are gone with it, and the next table's generations start
    // past every one it handed out.
    if (handler.m_jobs != nullptr) {
        if (const std::optional<uint16_t> next = handler.m_jobs->release()) {
            handler.m_next_ticket_generation = *next;
        }
    }
    handler.m_jobs.reset();
    handler.m_async.store(false, std::memory_order_relaxed);
    handler.m_pp.reset();
    unprepare_processor(handler);
    // The tensors anira_handler_allocate_input and _output made for the released session.
    handler.m_allocated.clear();
    // The reports of the control entries since the prepare end here. The prepare's own object
    // stays, emptied, and the next prepare fills it again: its address is the handler's for
    // life, as the one report a handler had always was.
    if (handler.m_reports.size() > 1) { handler.m_reports.resize(1); }
    if (!handler.m_reports.empty()) { *handler.m_reports.front() = anira_plan_report{}; }
    handler.m_plans.clear();
    handler.m_plan_strings.clear();
    // No rows for a selection entry either: the published version is the empty table. A
    // publication allocates its version, and this function runs where memory may have run out
    // (a prepare that failed with std::bad_alloc unprepares here, and must still return its
    // status): when the empty version cannot be made, the rows of the released session stay
    // published. No entry reads them: every selection entry asks m_runnable first, which is
    // false from the first line of this function until the next prepare has published its own
    // rows. A version owns what it names, and goes with the next publication or the handler.
    try {
        publish_plan_rows(handler);
    } catch (const std::bad_alloc&) {  // NOLINT(bugprone-empty-catch) the comment above
    }
}

// What the latency getters answer from, after a sizing of the session: one figure per output
// slot off the session's vector, 0 for a slot it does not cover (a tensor without a ring has 0
// there anyway). Control thread.
void publish_latencies(anira_handler& handler) noexcept {
    const std::vector<unsigned int>& latencies = handler.m_manager->latencies();
    for (size_t slot = 0; slot < handler.m_latencies.size(); ++slot) {
        handler.m_latencies[slot].store(
            slot < latencies.size() ? static_cast<uint32_t>(latencies[slot]) : 0U,
            std::memory_order_relaxed);
    }
}

// The host-block rule of prepare: the session is sized for the contract's host_block_max at its
// host_rate, so both must be set. A contract without host blocks is legal at create and to the
// validator (the anchor hops are the model's, whatever the blocks); prepare is where it is first
// needed.
void check_host_blocks(const anira::capi::HardContract& hard) {
    if (!(hard.m_host_block_max > 0.0) || !(hard.m_host_rate > 0.0)) {
        throw StatusError(
            ANIRA_ERROR_CONFIG,
            "contract: Hard host blocks missing (host_block_max " +
                std::to_string(hard.m_host_block_max) + ", host_rate " +
                std::to_string(hard.m_host_rate) +
                "); set it with anira_contract_hard_set_host_blocks before preparing");
    }
}

// The one record of the default quantum below one anchor element: a range that declares no
// host_block_quantum and whose smallest block is below one element of the anchor is counted in
// steps of that smallest block (LatencyCalculator::default_quantum_is_host_block_min, block_grid's
// own rule), which a host whose blocks are finer (a 64-sample host's 1/32 of a control-rate frame,
// yet 65/2048 occurs) must declare instead. A declared quantum, a fixed contract and a smallest
// block of one element or more log nothing. After validate and check_host_blocks: the blocks are
// set and representable.
void warn_default_quantum([[maybe_unused]] const anira::capi::HardContract& hard,
                          [[maybe_unused]] const anira::capi::Derived& derived) {
#ifdef ENABLE_LOGGING
    if (!anira::LatencyCalculator::default_quantum_is_host_block_min(hard)) { return; }
    const anira::LatencyCalculator::BlockGrid grid =
        anira::LatencyCalculator::block_grid(derived, hard);
    if (grid.m_first == grid.m_last) { return; }  // one block: no steps to count
    const anira::LatencyCalculator::Rational minimum =
        anira::LatencyCalculator::rationalize(hard.m_host_block_min);
    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                      "anira_handler_prepare: host blocks counted in steps of host_block_min "
                      "(%lld/%lld of an anchor element); declare host_block_quantum if the host's "
                      "blocks are finer",
                      static_cast<long long>(minimum.m_numerator),
                      static_cast<long long>(minimum.m_denominator));
#endif
}

// The CALLBACK rule of prepare: the policy needs its function (the two setters work in either
// order, and a contract file cannot carry one, so the question is asked here).
// The BYPASS rules of prepare, after validate (the rule is the Hard driver's, so it lives here
// and not in capi::validate): the anchor must be an input, and every
// streamed output must have the anchored input's channel count and its ring dtype (the block
// is copied from host memory to host memory, and nothing converts: an input and an output
// whose rings hold different dtypes cannot take BYPASS).
void check_miss_policy(const anira::capi::HardContract& hard,
                       const anira_model_config& model,
                       const anira::capi::Derived& derived,
                       const anira::RingDtypes& ring_dtypes) {
    if (hard.m_on_miss == ANIRA_MISS_CALLBACK && hard.m_miss_fn == nullptr) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          "contract: on_miss CALLBACK needs a backup function and none is set; "
                          "call anira_contract_hard_set_miss_fn on the contract (a contract "
                          "file names the policy only), or set on_miss to BYPASS, HOLD_LAST or "
                          "ZEROS");
    }
    if (hard.m_on_miss != ANIRA_MISS_BYPASS) { return; }
    if (!derived.m_anchor_is_input) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          "contract: on_miss BYPASS needs an anchored input to pass through, "
                          "but this model's anchor is the output '" +
                              model.m_outputs[derived.m_anchor_index].m_name +
                              "', so no anchored input ring exists; set on_miss to HOLD_LAST "
                              "or ZEROS");
    }
    const anira_tensor_spec& anchor = model.m_inputs[derived.m_anchor_index];
    const int64_t anchor_channels = derived.m_inputs[derived.m_anchor_index].m_channels;
    for (size_t i = 0; i < model.m_outputs.size(); ++i) {
        if (model.m_outputs[i].m_role != ANIRA_ROLE_STREAMED) { continue; }
        const int64_t channels = derived.m_outputs[i].m_channels;
        if (channels != anchor_channels) {
            throw StatusError(ANIRA_ERROR_CONFIG,
                              "contract: on_miss BYPASS: output '" + model.m_outputs[i].m_name +
                                  "' has " + std::to_string(channels) +
                                  " channels but the anchored input '" + anchor.m_name + "' has " +
                                  std::to_string(anchor_channels) +
                                  "; set on_miss to HOLD_LAST or ZEROS");
        }
        const anira_dtype anchor_dtype = ring_dtypes.m_inputs[derived.m_anchor_index];
        if (ring_dtypes.m_outputs[i] != anchor_dtype) {
            throw StatusError(ANIRA_ERROR_CONFIG,
                              "contract: on_miss BYPASS: the ring of output '" +
                                  model.m_outputs[i].m_name + "' holds dtype " +
                                  std::to_string(ring_dtypes.m_outputs[i]) +
                                  " but the ring of the anchored input '" + anchor.m_name +
                                  "' holds dtype " + std::to_string(anchor_dtype) +
                                  ", and nothing converts; set on_miss to HOLD_LAST or ZEROS");
        }
    }
}

// The Buffer rule of a Hard prepare, ahead of validate (whose Hard rules a model of Buffer
// tensors alone breaks too: no Streamed anchor). A Buffer tensor is a per-job payload: the whole
// submitted buffer is one tensor, which is what an Async submit carries. A Hard contract streams
// blocks and has no job to attach it to, so the handler refuses the model here, where the
// contract is first known. The spec itself stays valid (create and the model files take it),
// and the rule lives here and not in capi::validate, like the miss policy's: validate also
// runs at create, with no contract, where a Buffer spec is legal. A persistent side input under
// a Hard contract is the Static role.
void check_buffer_specs(const anira_model_config& model) {
    const auto first_buffer =
        [](const std::vector<anira_tensor_spec>& specs) -> const anira_tensor_spec* {
        const auto found = std::ranges::find_if(specs, [](const anira_tensor_spec& spec) {
            return spec.m_role == ANIRA_ROLE_BUFFER;
        });
        return found != specs.end() ? &*found : nullptr;
    };
    // The inputs before the outputs, each in list order: the first one is named.
    const anira_tensor_spec* spec = first_buffer(model.m_inputs);
    const bool is_input = spec != nullptr;
    if (spec == nullptr) { spec = first_buffer(model.m_outputs); }
    if (spec == nullptr) { return; }
    const std::string side = is_input ? "input" : "output";
    throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                      "contract: " + side + " tensor '" + spec->m_name +
                          "' is a Buffer tensor, and a Hard contract cannot carry one: Buffer "
                          "tensors arrive with the Async contract (a Buffer is a per-job "
                          "payload); use the Static role for a persistent side " +
                          side + " under a Hard contract");
}

// The real-time rule of prepare: the processor's realtime_phases are its promise, per phase,
// checked against where its phases run. Every filled phase the contract runs on the driver
// thread must carry its bit. Under a Hard contract (the only contract of this pre-release)
// those are pre_process, post_process and reset (the reset right before the first pre_process
// of a new stream); under inline and hybrid execution (the execution of `hard`)
// before_inference and after_inference join them, since the driver thread runs a call's
// inferences, hooks included (under hybrid an inference thread runs some of them too).
// Under worker execution the two hooks run on an inference thread and need no promise. The
// default bodies are real-time by construction, so a NULL slot needs nothing, and a promised
// phase that is not filled is no error. anira's own side stays real-time whatever the bits say.
// `hard` is the Hard half as the host set it, before the prepare resolves its execution: under
// ANIRA_EXECUTION_AUTO the two hooks are auto's own question (missing_inline_promise).
void check_realtime_phases(const anira::capi::ProcessorCarrier* processor,
                           const anira::capi::HardContract& hard) {
    if (processor == nullptr) { return; }
    // The execution, in words, under which the driver thread runs the two inference hooks: NULL
    // under worker, auto and the enum's width (which the validator refused).
    const char* hooks_on_driver = nullptr;
    switch (hard.m_execution) {
        case ANIRA_EXECUTION_INLINE:
            hooks_on_driver = "inline execution (ANIRA_EXECUTION_INLINE)";
            break;
        case ANIRA_EXECUTION_HYBRID:
            hooks_on_driver = "hybrid execution (ANIRA_EXECUTION_HYBRID)";
            break;
        case ANIRA_EXECUTION_WORKER:
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: break;
    }
    const bool on_driver_thread = hooks_on_driver != nullptr;
    const anira_processor_desc& desc = processor->desc();
    struct DriverPhase {
        anira_phase m_phase;
        bool m_filled;
        const char* m_bit;  // the bit's spelling, for the message
    };
    const std::array<DriverPhase, 5> on_driver{{
        {.m_phase = ANIRA_PHASE_PRE_PROCESS,
         .m_filled = desc.pre_process != nullptr,
         .m_bit = "ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS)"},
        {.m_phase = ANIRA_PHASE_POST_PROCESS,
         .m_filled = desc.post_process != nullptr,
         .m_bit = "ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS)"},
        {.m_phase = ANIRA_PHASE_RESET,
         .m_filled = desc.reset != nullptr,
         .m_bit = "ANIRA_PHASE_BIT(ANIRA_PHASE_RESET)"},
        {.m_phase = ANIRA_PHASE_BEFORE_INFERENCE,
         .m_filled = on_driver_thread && desc.before_inference != nullptr,
         .m_bit = "ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE)"},
        {.m_phase = ANIRA_PHASE_AFTER_INFERENCE,
         .m_filled = on_driver_thread && desc.after_inference != nullptr,
         .m_bit = "ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE)"},
    }};
    for (const DriverPhase& phase : on_driver) {
        if (!phase.m_filled || (desc.realtime_phases & ANIRA_PHASE_BIT(phase.m_phase)) != 0) {
            continue;
        }
        const bool hook = phase.m_phase == ANIRA_PHASE_BEFORE_INFERENCE ||
                          phase.m_phase == ANIRA_PHASE_AFTER_INFERENCE;
        const std::string word = anira::capi::phase_word(phase.m_phase);
        std::string message = "the processor: ";
        message += word;
        message += " is filled and runs on the driver thread under ";
        message += hook ? hooks_on_driver : "a Hard contract";
        message += ", which requires its bit, ";
        message += phase.m_bit;
        message += ", in anira_processor_desc.realtime_phases (the processor's promise that ";
        message += word;
        message += " allocates nothing, locks nothing and blocks on nothing)";
        throw StatusError(ANIRA_ERROR_CONFIG, message);
    }
}

// Whether a model entry is the variant's default engine (by id for a custom engine, by
// engine otherwise; ANIRA_ENGINE_NONE names none).
bool names_default_engine(const anira_model_config& model, const anira::capi::ModelEntry& row) {
    if (!model.m_default_engine_id.empty()) { return row.m_engine_id == model.m_default_engine_id; }
    return model.m_default_engine != ANIRA_ENGINE_NONE && !row.is_custom() &&
           row.m_engine == model.m_default_engine;
}

// The candidates a pipeline hands the validator: never the bridge's NULL, which keeps every
// row, since a pipeline always names its set; an empty set (the default set of an engine-free
// build whose entries name no custom engine) is a list that names nothing.
const anira_backend_id* candidates_of(const std::vector<anira_backend_id>& ids) noexcept {
    static const anira_backend_id k_none = ANIRA_BACKEND_ID_INIT;
    return ids.empty() ? &k_none : ids.data();
}

// What the default candidate set has for model entries beyond the engines of the build, added
// to `list` where it lacks them: the custom engine every custom entry of `rows` names, on the
// CPU path, then the provider every pinned entry names, on that entry's engine, so that a
// pinned entry runs on its pin and a neutral one on the CPU path. An entry for a built-in
// engine this build lacks adds nothing, its pin included (under the default set it is skipped,
// not refused). What anira_pipeline_add_inference builds the set from for the entries of
// every variant, and anira_handler_add_variant extends it by for the entries of its variant.
void append_default_candidates(std::vector<anira::capi::Candidate>& list,
                               const std::vector<const anira::capi::ModelEntry*>& rows) {
    for (const anira::capi::ModelEntry* const row : rows) {
        if (!row->is_custom()) { continue; }
        const bool listed = std::ranges::any_of(list, [row](const anira::capi::Candidate& c) {
            return c.m_engine_id == row->m_engine_id;
        });
        if (listed) { continue; }
        anira::capi::Candidate custom;
        custom.m_id.engine = static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM);
        custom.m_id.provider = static_cast<uint32_t>(ANIRA_PROVIDER_CPU);
        custom.m_engine_id = row->m_engine_id;
        list.push_back(std::move(custom));
    }
    for (const anira::capi::ModelEntry* const row : rows) {
        if (!row->is_pinned()) { continue; }
        if (!row->is_custom() && !anira::capi::engine_enabled(row->m_engine)) { continue; }
        anira::capi::Candidate pinned;
        pinned.m_id.engine = static_cast<uint32_t>(row->m_engine);
        pinned.m_id.provider = static_cast<uint32_t>(row->m_provider);
        pinned.m_engine_id = row->m_engine_id;
        pinned.m_provider_id = row->m_provider_id;
        const bool listed = std::ranges::any_of(list, [&pinned](const anira::capi::Candidate& c) {
            return c.m_id.engine == pinned.m_id.engine && c.m_id.provider == pinned.m_id.provider &&
                   c.m_engine_id == pinned.m_engine_id && c.m_provider_id == pinned.m_provider_id;
        });
        if (!listed) { list.push_back(std::move(pinned)); }
    }
}

// How a message names the variant it is about: nothing for a stage of one variant, whose
// messages read as they always did, "variants[i]: " for a stage of several.
std::string variant_prefix(const anira_pipeline& pipeline, size_t variant) {
    if (pipeline.m_variants.size() < 2) { return {}; }
    return "variants[" + std::to_string(variant) + "]: ";
}

// One variant of the pipeline through the validator under one contract (NULL: the structural
// rules alone, anira_handler_create's pass): its derivation. A rule a variant of several
// breaks is the validator's refusal with the variant named in front.
anira::capi::Derived validate_variant(const anira_pipeline& pipeline,
                                      size_t variant,
                                      const anira_contract* contract,
                                      const anira::capi::ProcessorFacts& processors,
                                      const anira::capi::EngineFacts& engines) {
    const std::vector<anira_backend_id> ids = pipeline.candidate_ids();
    anira::capi::Derived derived;
    try {
        anira::capi::validate(pipeline.m_variants[variant],
                              contract,
                              candidates_of(ids),
                              static_cast<uint32_t>(ids.size()),
                              derived,
                              &processors,
                              &engines,
                              pipeline.m_default_set);
    } catch (const StatusError& refusal) {
        if (pipeline.m_variants.size() < 2) { throw; }
        throw StatusError(refusal.status(), variant_prefix(pipeline, variant) + refusal.what());
    }
    return derived;
}

// Every variant the pipeline has through the validator under one contract (validate_variant),
// in variant order, each compared with the first of them (anira::capi::check_same_form: the
// variants of a stage have one form). One derivation per index of the stage: a variant a
// handler's copy no longer has (anira_pipeline::m_removed) keeps an empty one, without a plan.
std::vector<anira::capi::Derived> validate_variants(const anira_pipeline& pipeline,
                                                    const anira_contract* contract,
                                                    const anira::capi::ProcessorFacts& processors,
                                                    const anira::capi::EngineFacts& engines) {
    std::vector<anira::capi::Derived> derived(pipeline.m_variants.size());
    const size_t first = pipeline.first_variant();
    for (size_t variant = 0; variant < pipeline.m_variants.size(); ++variant) {
        if (!pipeline.has_variant(variant)) { continue; }
        derived[variant] = validate_variant(pipeline, variant, contract, processors, engines);
        if (variant == first) { continue; }
        anira::capi::check_same_form(pipeline.m_variants[first],
                                     derived[first],
                                     pipeline.m_variants[variant],
                                     derived[variant],
                                     variant,
                                     first);
    }
    return derived;
}

// What sizes the session over the variants (anira::VariantBounds): per output the largest
// internal latency any variant the pipeline has declares, and the instances the variants
// declare, read off the first one: the variants of a shared handler declare one max_instances
// (the form rule, anira::capi::check_same_form), and a stateful session, whose variants may
// differ in it, never reads the figure. The variants have one form, so every one has the first
// one's output count.
anira::VariantBounds variant_bounds(const anira_pipeline& pipeline) {
    const anira_model_config& first = pipeline.m_variants[pipeline.first_variant()];
    anira::VariantBounds bounds;
    bounds.m_internal_latency.assign(first.m_outputs.size(), 0);
    bounds.m_max_instances = first.m_max_instances;
    for (size_t index = 0; index < pipeline.m_variants.size(); ++index) {
        if (!pipeline.has_variant(index)) { continue; }
        const anira_model_config& variant = pipeline.m_variants[index];
        for (size_t slot = 0;
             slot < variant.m_outputs.size() && slot < bounds.m_internal_latency.size();
             ++slot) {
            bounds.m_internal_latency[slot] =
                std::max(bounds.m_internal_latency[slot],
                         static_cast<size_t>(variant.m_outputs[slot].m_latency));
        }
    }
    return bounds;
}

// The one record of variants that differ in their internal latency: the outputs concerned, each
// with every variant's figure, and what the handler reports. A difference is no refusal: the
// handler reports the largest figure per output, and a variant with less plays that many
// samples early.
void warn_internal_latencies([[maybe_unused]] const anira_pipeline& pipeline,
                             [[maybe_unused]] const anira::VariantBounds& bounds) {
#ifdef ENABLE_LOGGING
    std::string differing;
    const anira_model_config& first = pipeline.m_variants[pipeline.first_variant()];
    for (size_t slot = 0; slot < bounds.m_internal_latency.size(); ++slot) {
        // The figure of every variant the pipeline has, in variant order.
        std::string figures;
        bool differs = false;
        for (size_t variant = 0; variant < pipeline.m_variants.size(); ++variant) {
            if (!pipeline.has_variant(variant)) { continue; }
            const int64_t latency = pipeline.m_variants[variant].m_outputs[slot].m_latency;
            differs = differs || latency != first.m_outputs[slot].m_latency;
            figures += (figures.empty() ? "variants[" : ", variants[") + std::to_string(variant) +
                       "] " + std::to_string(latency);
        }
        if (!differs) { continue; }
        differing += differing.empty() ? "" : "; ";
        differing += "output slot " + std::to_string(slot) + " '" + first.m_outputs[slot].m_name +
                     "': " + figures;
        differing +=
            " samples, reported " + std::to_string(bounds.m_internal_latency[slot]) + " samples";
    }
    if (differing.empty()) { return; }
    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                      "anira_handler_prepare: the variants differ in their internal latency (%s); "
                      "the handler reports the largest, and a variant with less plays that many "
                      "samples early",
                      differing.c_str());
#endif
}

bool has_default_engine(const anira_model_config& model) {
    return model.m_default_engine != ANIRA_ENGINE_NONE || !model.m_default_engine_id.empty();
}

bool has_default_provider(const anira_model_config& model) {
    return model.m_default_provider != ANIRA_PROVIDER_NONE || !model.m_default_provider_id.empty();
}

// Whether a plan runs on the variant's default provider (the enum's value, or
// ANIRA_PROVIDER_CUSTOM with a custom name); a variant without one names none.
bool names_default_provider(const anira_model_config& model, const anira::capi::PlanKey& key) {
    return has_default_provider(model) && key.m_provider == model.m_default_provider &&
           key.m_provider_id == model.m_default_provider_id;
}

// The one record of a default no plan of the table runs (the default engine's entry is not a
// plan here, or none of the plans is on the default provider): the pair asked for and the plan
// the handler starts on instead. A fallback, never a refusal: validate refused what the
// configuration alone decides (a default naming no entry it could run), and whether a plan
// runs it here is the candidates' and the context's.
void warn_default_fallback([[maybe_unused]] const anira_model_config& model,
                           [[maybe_unused]] const anira::capi::PlanKey& start,
                           [[maybe_unused]] uint32_t initial) {
    std::string asked;
    if (has_default_engine(model)) {
        asked = "default_engine '" +
                anira::capi::engine_label(model.m_default_engine, model.m_default_engine_id) + "'";
    }
    if (has_default_provider(model)) {
        if (!asked.empty()) { asked += " on "; }
        asked +=
            "default_provider '" +
            anira::capi::provider_label(model.m_default_provider, model.m_default_provider_id) +
            "'";
    }
    const anira::capi::ModelEntry& row = model.m_models[start.m_row];
    [[maybe_unused]] const std::string starts =
        anira::capi::engine_label(row.m_engine, row.m_engine_id) + " on " +
        anira::capi::provider_label(start.m_provider, start.m_provider_id);
    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                      "anira_handler_prepare: no plan runs %s here; the handler starts on plan "
                      "%u (%s)",
                      asked.c_str(),
                      static_cast<unsigned int>(initial),
                      starts.c_str());
}

// The engine of the pipeline a custom row names by its id, or null for a built-in row
// (validate refused a custom id no engine of the pipeline has, anira.v2.custom included).
std::shared_ptr<const anira::capi::EngineCarrier> registered_engine(
    const anira_pipeline& pipeline,
    const anira::capi::ModelEntry& row) {
    if (!row.is_custom()) { return nullptr; }
    for (const std::shared_ptr<const anira::capi::EngineCarrier>& engine : pipeline.m_engines) {
        if (engine->id() == row.m_engine_id) { return engine; }
    }
    return nullptr;
}

// The engine of the pipeline with an id, or null.
std::shared_ptr<const anira::capi::EngineCarrier> engine_by_id(const anira_pipeline& pipeline,
                                                               std::string_view id) {
    for (const std::shared_ptr<const anira::capi::EngineCarrier>& engine : pipeline.m_engines) {
        if (engine->id() == id) { return engine; }
    }
    return nullptr;
}

constexpr const char* k_provider_options_kind = "context:provider_options";

// Whether a custom engine's descriptor lists the "provider_options" context kind: what makes
// its backend's set reach its load record.
bool consumes_provider_options(const anira::capi::EngineCarrier& engine) {
    const std::vector<std::string>& kinds = engine.consumed_kinds();
    return std::ranges::find(kinds, k_provider_options_kind) != kinds.end();
}

// Whether the engine of a row reads the "provider_options" context extension: a built-in
// engine through its adapter's row in the build's consumer table, a custom engine through its
// descriptor. The options of a set join a loaded model's record only where its engine reads
// them, so an ignored set never splits a pool.
bool consumes_provider_options(const anira_pipeline& pipeline, const anira::capi::ModelEntry& row) {
    if (const std::shared_ptr<const anira::capi::EngineCarrier> engine =
            registered_engine(pipeline, row)) {
        return consumes_provider_options(*engine);
    }
    if (row.is_custom()) { return false; }  // validate refused a custom id without an engine
    for (const anira::capi::ExtConsumer& consumer : anira::capi::ext_consumers()) {
        if (consumer.m_engine != row.m_engine) { continue; }
        if (std::ranges::find(consumer.m_consumed, k_provider_options_kind) !=
            consumer.m_consumed.end()) {
            return true;
        }
    }
    return false;
}

// Every set of the context's "provider_options" extension against the backend it names, at
// create, as the plans' providers are checked below, through the one path of providers.h: a
// built-in engine must serve the set's provider on this context (that an adapter reads the
// kind for it was the context's create's question), a custom engine of the pipeline must list
// the kind and serve the provider by its declared list and its query; a set for a custom
// engine this pipeline does not add is another pipeline's and passes. So a misspelled provider
// word, which reads as a custom provider's name, is refused here and never silently ignored,
// and a set no plan of the handler runs on is still no error. A custom engine's query answer is
// asked through `answers` (QueryUse::Ask), which the handler keeps.
void check_option_sets(const anira_context& context,
                       const anira_pipeline& pipeline,
                       anira::capi::QueryAnswers& answers) {
    const auto* options =
        context.m_config.m_ext.payload<anira::capi::ProviderOptionsPayload>("provider_options");
    if (options == nullptr) { return; }
    for (const anira::capi::ProviderOptionSet& set : options->m_sets) {
        std::string message = "handler: provider_options: the set for backend '";
        message += anira::capi::backend_label(set.m_engine,
                                              set.m_engine_id,
                                              set.m_provider,
                                              set.m_provider_id);
        message += "': ";
        anira::capi::ServedProviders served;
        if (!set.m_engine_id.empty()) {
            const std::shared_ptr<const anira::capi::EngineCarrier> engine =
                engine_by_id(pipeline, set.m_engine_id);
            if (engine == nullptr) { continue; }  // another pipeline's engine
            if (!consumes_provider_options(*engine)) {
                message += "custom engine '";
                message += engine->id();
                message +=
                    "' does not consume provider options (its descriptor's "
                    "consumed_kinds lacks \"context:provider_options\")";
                throw StatusError(ANIRA_ERROR_EXTENSION_UNCONSUMED, message);
            }
            served =
                anira::capi::served_by_custom(*engine,
                                              anira::capi::ask_query(context, *engine, answers));
        } else {
            served = anira::capi::served_by_builtin(context, set.m_engine);
        }
        if (served.serves(set.m_provider, set.m_provider_id)) { continue; }
        message += anira::capi::unserved_message(served, set.m_provider, set.m_provider_id);
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED, message);
    }
}

// Whether a custom row's engine declares no providers list: it serves the CPU path alone,
// whatever its query answers.
bool listless_engine(const anira_pipeline& pipeline, const anira::capi::ModelEntry& row) {
    return std::ranges::any_of(pipeline.m_engines, [&row](const auto& engine) {
        return engine->id() == row.m_engine_id && engine->providers().empty();
    });
}

// Keeps the validator's rows that still have a plan, after plans left its table.
void keep_rows_with_plans(anira::capi::Derived& derived) {
    std::erase_if(derived.m_rows, [&derived](size_t row) {
        return std::ranges::none_of(derived.m_plans, [row](const anira::capi::PlanKey& key) {
            return key.m_row == row;
        });
    });
}

// Whether every plan of the table runs on a provider its engine serves here, through the one
// path of providers.h: a built-in engine's provider must be in the context's capabilities
// (what its runtime reported at the last probe), a registered engine's in its descriptor's
// list and reported usable by its query (before its init; asked at create under
// QueryUse::Ask and kept in `answers`, reused at prepare under QueryUse::Reuse, so the query
// runs on the main thread only); an engine without a list serves ANIRA_PROVIDER_CPU alone.
// ANIRA_ERROR_NOT_SUPPORTED naming the entry, the engine, the provider and what is served (a
// declared provider the query cleared says so); a query that fails fails the create with its
// status; the engine's load may still refuse a provider at run time (a device lost between create
// and prepare). Under the default set a plan on a provider its engine declares but cannot use here
// is dropped from the table instead (with its row when no plan of the row is left), and a
// variant left without a plan is ANIRA_ERROR_CONFIG. One variant per call, with its derivation;
// a message of a stage of several variants names the variant.
void check_providers(const anira_context& context,
                     const anira_pipeline& pipeline,
                     size_t variant,
                     anira::capi::Derived& derived,
                     anira::capi::QueryAnswers& answers,
                     anira::capi::QueryUse use) {
    const anira_model_config& model = pipeline.m_variants[variant];
    std::vector<anira::capi::PlanKey> kept;
    kept.reserve(derived.m_plans.size());
    for (anira::capi::PlanKey& key : derived.m_plans) {
        const anira::capi::ModelEntry& row = model.m_models[key.m_row];
        // Every built-in engine serves the CPU path (its first capability row), and so does a
        // custom engine whose descriptor lists no provider, without a bit its query could clear
        // (its query need not run); one with a list serves it only when it lists "cpu".
        if (key.m_provider == ANIRA_PROVIDER_CPU && key.m_provider_id.empty() &&
            (!row.is_custom() || listless_engine(pipeline, row))) {
            kept.push_back(std::move(key));
            continue;
        }
        const anira::capi::ServedProviders served =
            anira::capi::served_providers(context, pipeline, row, answers, use);
        if (served.serves(key.m_provider, key.m_provider_id)) {
            kept.push_back(std::move(key));
            continue;
        }
        // Under the default set a plan on a provider its engine cannot use here is dropped,
        // as an entry for an engine this build lacks is skipped: a built-in engine's provider
        // its context's capabilities lack, a custom engine's declared provider its query
        // cleared. A provider a custom engine does not declare at all is refused as under
        // named candidates.
        if (pipeline.m_default_set &&
            (!row.is_custom() || served.declares(key.m_provider, key.m_provider_id))) {
            continue;
        }
        throw StatusError(
            ANIRA_ERROR_NOT_SUPPORTED,
            "handler: " + variant_prefix(pipeline, variant) + "models[" +
                std::to_string(key.m_row) +
                "]: " + anira::capi::unserved_message(served, key.m_provider, key.m_provider_id));
    }
    const bool dropped = kept.size() != derived.m_plans.size();
    derived.m_plans = std::move(kept);
    if (!dropped) { return; }
    keep_rows_with_plans(derived);
    if (derived.m_plans.empty()) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          "handler: " + variant_prefix(pipeline, variant) + "none of the " +
                              std::to_string(model.m_models.size()) +
                              " model entries runs on a candidate backend usable here (the "
                              "default candidate set drops a plan whose provider its engine "
                              "cannot use here)");
    }
}

// The flags of the engine a plan runs on: a registered engine's descriptor's, a built-in engine's
// adapter's on the plan's provider (engine::builtin_flags); never the model's.
uint32_t plan_engine_flags(const anira_pipeline& pipeline,
                           const anira::capi::ModelEntry& row,
                           anira_provider provider) {
    const std::shared_ptr<const anira::capi::EngineCarrier> engine =
        registered_engine(pipeline, row);
    return engine != nullptr ? engine->desc().flags
                             : anira::engine::builtin_flags(row.m_engine, provider);
}

// A flexible window is a promise (D31): the model runs any legal length per call, so every plan of
// a model with one runs on an engine that runs each call at its own Time extent
// (ANIRA_ENGINE_FLAG_DYNAMIC_TIME), and under an execution that runs inferences on the driver
// thread (`execution` as the host asked for it: inline, or hybrid) also without allocating for a
// new length (ANIRA_ENGINE_FLAG_REALTIME_SAFE beside it, D33; auto asks the real-time promise of
// every plan before it chooses inline, missing_inline_promise). A plan whose engine lacks what is
// needed is dropped under the default set, as a plan on a provider its engine cannot use is
// (check_providers), and refused as a named candidate; a variant left without a plan is refused
// too. Every refusal is ANIRA_ERROR_NOT_SUPPORTED naming the tensor and the engines, with the
// remedy: a fixed window (window_min = window_max) for an engine without per-call lengths, worker
// execution for one without the real-time promise. One variant per call, with its derivation.
void check_per_call_lengths(const anira_pipeline& pipeline,
                            size_t variant,
                            anira::capi::Derived& derived,
                            anira_execution execution) {
    const anira_model_config& model = pipeline.m_variants[variant];
    const std::optional<anira::capi::FlexibleWindow> flexible =
        anira::capi::first_flexible_window(model, derived);
    if (!flexible.has_value()) { return; }
    const std::string tensor = anira::capi::flexible_window_text(*flexible);
    const char* driver_execution = execution == ANIRA_EXECUTION_INLINE   ? "inline"
                                   : execution == ANIRA_EXECUTION_HYBRID ? "hybrid"
                                                                         : nullptr;
    const auto plan_text = [&](const anira::capi::PlanKey& key) {
        const anira::capi::ModelEntry& row = model.m_models[key.m_row];
        return "models[" + std::to_string(key.m_row) + "] on " +
               anira::capi::backend_label(row.m_engine,
                                          row.m_engine_id,
                                          key.m_provider,
                                          key.m_provider_id);
    };
    // What a plan's engine lacks of the promise, as the words after the plan; empty where it
    // gives it.
    const auto lacks = [&](const anira::capi::PlanKey& key) -> std::string {
        const uint32_t flags =
            plan_engine_flags(pipeline, model.m_models[key.m_row], key.m_provider);
        if ((flags & static_cast<uint32_t>(ANIRA_ENGINE_FLAG_DYNAMIC_TIME)) == 0) {
            return "runs on an engine without per-call lengths (ANIRA_ENGINE_FLAG_DYNAMIC_TIME); "
                   "declare a fixed window (window_min = window_max) for such an engine";
        }
        if (driver_execution != nullptr &&
            (flags & static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)) == 0) {
            return std::string(
                       "runs on an engine that does not promise to run a new length without "
                       "allocating (ANIRA_ENGINE_FLAG_REALTIME_SAFE), which execution ") +
                   driver_execution +
                   " needs: it runs lengths on the driver thread; use ANIRA_EXECUTION_WORKER";
        }
        return {};
    };
    std::vector<anira::capi::PlanKey> kept;
    kept.reserve(derived.m_plans.size());
    std::string dropped;
    for (anira::capi::PlanKey& key : derived.m_plans) {
        const std::string missing = lacks(key);
        if (missing.empty()) {
            kept.push_back(std::move(key));
            continue;
        }
        const std::string plan = plan_text(key).append(" ").append(missing);
        if (!pipeline.m_default_set) {
            std::string message = "handler: " + variant_prefix(pipeline, variant);
            message.append(tensor).append(", and ").append(plan);
            throw StatusError(ANIRA_ERROR_NOT_SUPPORTED, message);
        }
        dropped.append(dropped.empty() ? "" : "; ").append(plan);
    }
    // The kept keys were moved out of the list (a custom provider's name with them): the list is
    // the kept one whether or not a plan was dropped, as check_providers keeps it.
    const bool any_dropped = kept.size() != derived.m_plans.size();
    derived.m_plans = std::move(kept);
    if (!any_dropped) { return; }
    keep_rows_with_plans(derived);
    if (derived.m_plans.empty()) {
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                          "handler: " + variant_prefix(pipeline, variant) + tensor +
                              ", and no plan of the default candidate set runs it: " + dropped);
    }
}

// What a record of a row's model takes from the contract a handler is prepared under: under a
// Hard contract the anchor hops its calls run (a Time axis that follows them varies between
// their two windows) and its execution (the shared slots), under an Async one the form of its
// jobs (a Time axis the job sets runs every legal window up to the effective maximum) and worker
// execution.
struct RecordTemplate {
    anira::capi::CallAnchorHops m_calls;
    anira_execution m_execution = ANIRA_EXECUTION_WORKER;
    const anira::scheduler::JobForm* m_jobs = nullptr;
};

RecordTemplate record_template_of(const anira::capi::Derived& derived,
                                  const anira::capi::HardContract& hard) noexcept {
    return RecordTemplate{.m_calls = anira::capi::call_anchor_hops(derived, hard),
                          .m_execution = hard.m_execution};
}

// The record of one row's model for the engine room (anira::engine::Model): the row's path
// or its bytes (kept alive through the row's carrier for the loaded model's life), the entry
// of the row's "entry" extension, one TensorInfo per tensor of either side in slot order (the
// canonical name; the export's name where the row's tensors record names the slot, else
// empty, so that the load binds by the canonical name where its engine has one and by
// position otherwise; the engine's extents under the row's layout; the spec's dtype), the
// shared slots (none for a stateful handler or an inline one, `record_template` what the
// contract the handler is prepared under says, RecordTemplate). Everything copied: a pooled loaded
// model never aliases this handler's configuration. The contract's warm-up is no part of it: it
// runs at prepare, through the session, and every executor warms up once when it is made
// (ExecutorLoaded::k_creation_warm_up).
anira::engine::Model model_of_row(const anira_model_config& model,
                                  const anira::capi::ModelEntry& row,
                                  const anira::capi::Derived& derived,
                                  const RecordTemplate& record_template) {
    anira::engine::Model record;
    record.m_engine = row.m_engine;
    record.m_engine_id = row.m_engine_id;
    if (row.has_bytes()) {
        record.m_bytes = row.m_bytes->data();
        record.m_num_bytes = row.m_bytes->size();
        record.m_bytes_owner = std::shared_ptr<const void>(row.m_bytes, row.m_bytes->data());
        record.m_bytes_hash = row.m_bytes->content_hash();
    } else {
        record.m_path = row.m_path;
    }
    if (const auto* entry = row.m_ext.payload<anira::capi::EntryPayload>("entry")) {
        record.m_entry = entry->m_name;
    }
    // The anchor hops the session's calls can run (D22): a tensor whose dynamic Time extent
    // follows them varies in length between their two windows.
    const anira::capi::CallAnchorHops& calls = record_template.m_calls;
    const auto tensors_of = [&row, &calls](const std::vector<anira_tensor_spec>& specs,
                                           const std::vector<anira::capi::DerivedSpec>& rows,
                                           const std::vector<anira::scheduler::JobSlot>* jobs) {
        std::vector<anira::engine::TensorInfo> tensors;
        tensors.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            anira::engine::TensorInfo info;
            info.m_name = specs[i].m_name;
            const auto binding = row.m_tensors.find(specs[i].m_name);
            const bool bound = binding != row.m_tensors.end();
            if (bound) { info.m_export_name = binding->second.m_name; }
            const std::vector<uint32_t> layout =
                bound ? binding->second.m_layout : std::vector<uint32_t>{};
            info.m_dims = anira::capi::engine_dims_of(specs[i], rows[i], layout);
            info.m_dtype = specs[i].m_dtype;
            // The Time axis in the engine's order. The template's extent there is the largest a
            // call carries, its smallest the window at the smallest anchor hop (the derived one):
            // where the calls vary, a dynamic Time extent that follows the anchor hop runs every
            // window between the two, the template at the largest a call can hold
            // (CallAnchorHops::varying_time_axis); else no call varies in length.
            if (const std::optional<size_t> time = anira::capi::engine_time_axis(rows[i], layout)) {
                int64_t smallest = info.m_dims[*time];
                if (jobs != nullptr && (*jobs)[i].m_time_axis.has_value()) {
                    // An Async job's Time axis: every legal window up to the effective maximum
                    // (D3), the template at that maximum (unbounded: dynamic, which an engine that
                    // needs a bound refuses at load).
                    const anira::scheduler::JobSlot& slot = (*jobs)[i];
                    info.m_dims[*time] = slot.m_window_max;
                    smallest = slot.m_window_min;
                } else if (calls.varying_time_axis(rows[i]).has_value()) {
                    info.m_dims[*time] =
                        anira::capi::window_at_anchor_hop(rows[i], calls.m_largest);
                }
                info.m_time =
                    anira::engine::TensorInfo::TimeAxis{.m_index = *time, .m_min = smallest};
            }
            size_t elements = 1;
            for (const int64_t extent : info.m_dims) {
                elements *= extent > 0 ? static_cast<size_t>(extent) : 0U;
            }
            info.m_num_elements = elements;
            tensors.push_back(std::move(info));
        }
        return tensors;
    };
    record.m_inputs =
        tensors_of(model.m_inputs,
                   derived.m_inputs,
                   record_template.m_jobs != nullptr ? &record_template.m_jobs->m_inputs : nullptr);
    record.m_outputs = tensors_of(
        model.m_outputs,
        derived.m_outputs,
        record_template.m_jobs != nullptr ? &record_template.m_jobs->m_outputs : nullptr);
    // A stateful handler runs one inference at a time on what its own prepare builds, so its
    // loaded model has no shared call slot whatever the model's max_instances: the built-in
    // engines size their shared executors from the count, and a registered engine's load record
    // reads the same count (0 says: the handlers of this model run on what their prepare
    // builds). The model config says whether its handlers are stateful (a stateful model, a
    // declared State pair), so every handler of one variant is of one kind and the pool shares
    // one loaded model between them, prepared per handler. An inline handler runs every
    // inference on the executor its prepare builds too, and builds no shared slot it would never
    // use: a worker and an inline handler of one stateless model load it twice (another record).
    // A hybrid handler runs on the model's ordinary record, a worker's, whose shared slots its
    // calls share with the inference threads beside the executor its prepare builds: a worker
    // and a hybrid handler of one stateless model load it once. The shared slots are the
    // inference threads' (uses_inference_threads).
    record.m_instances =
        derived.m_stateful || !anira::capi::uses_inference_threads(record_template.m_execution)
            ? 0U
            : model.m_max_instances;
    return record;
}

anira::engine::Model model_of_row(const anira_model_config& model,
                                  const anira::capi::ModelEntry& row,
                                  const anira::capi::Derived& derived,
                                  const anira::capi::HardContract& hard) {
    return model_of_row(model, row, derived, record_template_of(derived, hard));
}

// The record of one plan's model as far as the plan decides it, before its request adds the
// device's memory and a registered engine's variant text: the row's record under the Hard half
// `hard` (model_of_row), the plan's provider and the context's option set for that backend (the
// "provider_options" extension of the handler's context config). `model` is the plan's variant,
// `key` the plan, `derived` the variant's derivation.
anira::engine::Model plan_record(const anira_handler& handler,
                                 const anira_model_config& model,
                                 const anira::capi::PlanKey& key,
                                 const anira::capi::Derived& derived,
                                 const RecordTemplate& record_template) {
    const anira::capi::ModelEntry& row = model.m_models[key.m_row];
    anira::engine::Model record = model_of_row(model, row, derived, record_template);
    // The provider is the plan's, part of the pool key: two providers of one row are two loaded
    // models, and so are two option sets of the context for one backend.
    record.m_provider = key.m_provider;
    record.m_provider_id = key.m_provider_id;
    if (const auto* options =
            handler.m_context->m_config.m_ext.payload<anira::capi::ProviderOptionsPayload>(
                "provider_options");
        options != nullptr && consumes_provider_options(handler.m_pipeline, row)) {
        if (const anira::capi::ProviderOptionSet* set =
                options->find(row.m_engine, row.m_engine_id, key.m_provider, key.m_provider_id)) {
            record.m_options = set->m_options;
        }
    }
    return record;
}

anira::engine::Model plan_record(const anira_handler& handler,
                                 const anira_model_config& model,
                                 const anira::capi::PlanKey& key,
                                 const anira::capi::Derived& derived,
                                 const anira::capi::HardContract& hard) {
    return plan_record(handler, model, key, derived, record_template_of(derived, hard));
}

// A variant as canonical JSON text (anira::capi::model_config_json): what the record of a
// registered engine's plan carries, since the engine's load may read the whole variant, so two
// handlers share its loaded model, and its figure, only over an equal one.
std::string variant_json_of(const anira_handler& handler, const anira_model_config& model) {
    // nlohmann::json allocates in the destructor of a value, which is noexcept: an allocation
    // that fails while the record is made terminates the process.
    const ProbedScope record(handler, anira::capi::AllocationScope::ModelRecord);
    return anira::capi::model_config_json(model);
}

// The plans of this handler as the core takes them: one request per plan of the validator's
// table (a surviving row on a provider, in entry order and candidate order). A built-in
// engine's plan asks for its loaded model (pooled by the record, the provider in it); a
// registered engine's plan brings a DescriptorLoaded over its carrier, the row and the variant
// (pooled by the record and the carrier, whether the model is stateful or not: what a stateful
// handler keeps of its own is the prepared handle's, not the model's), with the handler's context
// for the engine's init. Every custom row has a registered engine by then, anira.v2.custom included
// (validate refused one without); the engine-free roundtrip is the 2.x class's alone. The requests
// of one variant (`variant_index`, its derivation `derived`) under the Hard half `hard` (the
// execution decides the records' shared slots, model_of_row), appended to `requests`: the table
// spans the variants in variant order (plan_requests).
void append_plan_requests(const anira_handler& handler,
                          size_t variant_index,
                          const anira::capi::Derived& derived,
                          const RecordTemplate& record_template,
                          std::vector<anira::engine::PlanRequest>& requests) {
    const anira_model_config& model = handler.m_pipeline.m_variants[variant_index];
    // The variant a registered engine's load reads (the load record names it, the plan's own
    // variant): anira's own copy, shared by the registered rows of this variant in this prepare
    // and kept alive by their loaded models, which may outlive this handler in the pool.
    std::shared_ptr<const anira_model_config> variant;
    std::string variant_json;
    for (const anira::capi::PlanKey& key : derived.m_plans) {
        const size_t row_index = key.m_row;
        const anira::capi::ModelEntry& row = model.m_models[row_index];
        anira::engine::PlanRequest request;
        request.m_variant = static_cast<uint32_t>(variant_index);
        request.m_model = plan_record(handler, model, key, derived, record_template);
        // An Async handler's plans load apart from a Hard handler's (D26).
        request.m_async = record_template.m_jobs != nullptr;
        // The memory the provider's device computes in, which its slots' classes follow (the
        // provider rule): the context's kept answer, or the device API's asked now, on this
        // control thread; nothing is asked for a provider that runs over host memory.
        request.m_model.m_device_memory =
            handler.m_context->m_capabilities.m_memory.memory_of(row.m_engine,
                                                                 key.m_provider,
                                                                 key.m_provider_id,
                                                                 request.m_model.m_options);
        if (const std::shared_ptr<const anira::capi::EngineCarrier> engine =
                registered_engine(handler.m_pipeline, row)) {
            if (variant == nullptr) {
                variant = std::make_shared<const anira_model_config>(
                    anira::capi::clone_model_config(model));
                variant_json = variant_json_of(handler, model);
            }
            // The engine's load may read the whole variant (the load record names it), so
            // two handlers share its loaded model only over an equal one: the pool compares
            // the text beside the record. The carrier is the other half of the key: the same
            // engine object, whichever pipeline it was added to.
            request.m_model.m_variant = variant_json;
            request.m_source = anira::engine::Source::Registered;
            request.m_carrier = engine;
            request.m_context = handler.m_context;
            request.m_loaded =
                std::make_shared<anira::engine::DescriptorLoaded>(engine,
                                                                  static_cast<uint32_t>(row_index),
                                                                  variant);
        } else if (row.is_custom()) {
            // validate refused a custom id no engine of the pipeline has.
            throw StatusError(ANIRA_ERROR_INTERNAL,
                              "handler: model entry " + std::to_string(row_index) + " (custom '" +
                                  row.m_engine_id + "') passed validate without an engine");
        } else {
            request.m_source = anira::engine::Source::BuiltIn;
        }
        requests.push_back(std::move(request));
    }
}

// The plan table of this handler as the core takes it under the Hard half `hard`: the requests
// of every variant, in variant order and, within a variant, in the order of its derivation's
// plans. The dense plan index is the position here, in the session's table and in the handler's
// (build_plans walks the same derivations in the same order).
void append_plan_requests(const anira_handler& handler,
                          size_t variant_index,
                          const anira::capi::Derived& derived,
                          const anira::capi::HardContract& hard,
                          std::vector<anira::engine::PlanRequest>& requests) {
    append_plan_requests(handler,
                         variant_index,
                         derived,
                         record_template_of(derived, hard),
                         requests);
}

std::vector<anira::engine::PlanRequest> plan_requests(
    const anira_handler& handler,
    const std::vector<anira::capi::Derived>& variants,
    const anira::capi::HardContract& hard) {
    std::vector<anira::engine::PlanRequest> requests;
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        append_plan_requests(handler, variant, variants[variant], hard, requests);
    }
    return requests;
}

// The plan table of an Async handler as the core takes it: plan_requests under the jobs' form
// (`jobs`), worker execution, every request an Async one (D26).
std::vector<anira::engine::PlanRequest> job_plan_requests(
    const anira_handler& handler,
    const std::vector<anira::capi::Derived>& variants,
    const anira::scheduler::JobForm& jobs) {
    std::vector<anira::engine::PlanRequest> requests;
    const RecordTemplate shape{.m_execution = ANIRA_EXECUTION_WORKER, .m_jobs = &jobs};
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        append_plan_requests(handler, variant, variants[variant], shape, requests);
    }
    return requests;
}

// The loaded model of a plan, off the session's own plan list (SessionElement::m_plans, the
// control side: the caller is inside a control entry of the handler), under the plan's dense
// index; NULL for an index the list does not have, for an entry whose plan was taken out and
// for a plan without a loaded model.
const anira::engine::Loaded* loaded_of(const anira::SessionElement& session, size_t plan) noexcept {
    if (plan >= session.m_plans.size() || session.m_plans[plan] == nullptr) { return nullptr; }
    return session.m_plans[plan]->m_loaded.get();
}

// The memory kind of a plan's provider's device as its loaded model's record carries it (the
// context's answer at the prepare that loaded it); unknown for a plan without a loaded model.
anira_memory_kind memory_kind_of(const anira::engine::Loaded* loaded) noexcept {
    return loaded != nullptr ? loaded->model().m_device_memory.m_kind : ANIRA_MEMORY_UNKNOWN;
}

// The rows of one variant's plans, appended to `plans`: one plan per row and provider of the
// variant's derivation, in entry order and candidate order, the order the plans' slots have in
// `session` from `first` on (the session built from plan_requests over the same derivation: the
// handler's own at prepare, where `first` is the variant's first dense index; the build's own
// at an add, whose table holds the new variant alone). A plan carries its variant; a custom
// row is ANIRA_ENGINE_CUSTOM with its id, a custom provider is ANIRA_PROVIDER_CUSTOM with its
// name in provider_id, both ids the handler's own copies (anira_handler::m_plan_strings), and
// every row reports the flags of its engine as its loaded model answers them, the handler's
// execution (`hard`, the Hard half the handler is prepared under) and the pickup margin
// `session` is sized with.
// What every plan row of a prepare says beside its plan: the budget, the execution and the
// pickup margin the session is sized with.
struct PlanRowFacts {
    double m_budget_ms = 0.0;
    anira_execution m_execution = ANIRA_EXECUTION_WORKER;
    double m_pickup_margin_ms = 0.0;
};

void append_plans(anira_handler& handler,
                  size_t variant,
                  const anira::SessionElement& session,
                  size_t first,
                  const PlanRowFacts& facts,
                  std::vector<anira::capi::Plan>& plans) {
    const anira_model_config& model = handler.m_pipeline.m_variants[variant];
    const double pickup_margin_ms = facts.m_pickup_margin_ms;
    size_t index = first;
    for (const anira::capi::PlanKey& key : handler.m_variant_derived[variant].m_plans) {
        const size_t row_index = key.m_row;
        const anira::capi::ModelEntry& row = model.m_models[row_index];
        anira::capi::Plan plan;
        plan.m_variant = variant;
        plan.m_row = row_index;
        plan.m_info.variant = static_cast<uint32_t>(variant);
        plan.m_info.engine = static_cast<uint32_t>(row.m_engine);
        plan.m_info.provider = static_cast<uint32_t>(key.m_provider);
        plan.m_info.engine_id = nullptr;
        plan.m_info.provider_id = nullptr;
        if (!key.m_provider_id.empty()) {
            handler.m_plan_strings.push_back(key.m_provider_id);
            plan.m_info.provider_id = handler.m_plan_strings.back().c_str();
        }
        plan.m_info.budget_ms = facts.m_budget_ms;
        const anira::engine::Loaded* const loaded = loaded_of(session, index++);
        plan.m_info.memory_kind = static_cast<uint32_t>(memory_kind_of(loaded));
        // The engine's promises as its loaded model answers them (engine::Loaded::flags): a
        // registered engine's descriptor's, a built-in engine's own; the one source of the row's
        // flags and of the plan slot's real-time promise (SessionElement::PlanSlot).
        plan.m_info.engine_flags = loaded != nullptr ? loaded->flags() : 0U;
        // The handler's execution, the same in every row.
        plan.m_info.execution = static_cast<uint32_t>(facts.m_execution);
        plan.m_info.pickup_margin_ms = pickup_margin_ms;
        if (row.is_custom()) {
            handler.m_plan_strings.push_back(row.m_engine_id);
            plan.m_info.engine_id = handler.m_plan_strings.back().c_str();
        }
        plans.push_back(plan);
    }
}

// append_plans for a Hard session: the contract's budget and execution, and the pickup margin
// of the session the rows are built for (HardStream::m_pickup_margin_ms, the one source; 0 for an
// inline session), the same in every row. At an add that is the build's, which equals the playing
// stream's the added plans run in: both sessions come from one core, whose pool keeps the wait
// strategy of its first user while the handler uses it, and both run the handler's execution.
void append_plans(anira_handler& handler,
                  size_t variant,
                  const anira::SessionElement& session,
                  size_t first,
                  const anira::capi::HardContract& hard,
                  std::vector<anira::capi::Plan>& plans) {
    append_plans(handler,
                 variant,
                 session,
                 first,
                 PlanRowFacts{.m_budget_ms = hard.m_budget_ms,
                              .m_execution = hard.m_execution,
                              .m_pickup_margin_ms = session.hard_stream().m_pickup_margin_ms},
                 plans);
}

// The plan table of a prepare: the plans of every variant (append_plans), in variant order, the
// same order the session's table was built in from plan_requests (the dense index is the
// position on both sides); the initial plan is the first variant's: the first of its default
// engine's (of any engine without one) on its default provider, else the first of its default
// engine's, else 0, selected on the fresh session before it is prepared: no chunk exists that
// could be stamped with it.
void build_plans(anira_handler& handler,
                 anira::SessionElement& session,
                 const PlanRowFacts& facts) {
    for (size_t variant = 0; variant < handler.m_variant_derived.size(); ++variant) {
        append_plans(handler, variant, session, handler.m_plans.size(), facts, handler.m_plans);
    }
    // The plans of the first variant the handler has are the table's first ones, in its
    // derivation's order (a variant removed ahead of it has none): the defaults that decide
    // the start are that variant's own.
    const size_t first = handler.m_pipeline.first_variant();
    const anira_model_config& model = handler.m_pipeline.m_variants[first];
    const std::vector<anira::capi::PlanKey>& first_plans = handler.m_variant_derived[first].m_plans;
    std::optional<uint32_t> of_engine;
    std::optional<uint32_t> on_provider;
    for (uint32_t i = 0; i < first_plans.size(); ++i) {
        if (has_default_engine(model) &&
            !names_default_engine(model, model.m_models[first_plans[i].m_row])) {
            continue;
        }
        if (!of_engine.has_value()) { of_engine = i; }
        if (names_default_provider(model, first_plans[i])) {
            on_provider = i;
            break;
        }
    }
    const uint32_t initial = on_provider.value_or(of_engine.value_or(0));
    if ((has_default_engine(model) && !of_engine.has_value()) ||
        (has_default_provider(model) && !on_provider.has_value())) {
        warn_default_fallback(model, first_plans[initial], initial);
    }
    if (!session.select_plan(initial)) {
        throw StatusError(
            ANIRA_ERROR_INTERNAL,
            "handler: the session refused the initial plan " + std::to_string(initial));
    }
}

void build_plans(anira_handler& handler, const anira::capi::HardContract& hard) {
    anira::SessionElement& session = handler.m_manager->session();
    build_plans(handler,
                session,
                PlanRowFacts{.m_budget_ms = hard.m_budget_ms,
                             .m_execution = hard.m_execution,
                             .m_pickup_margin_ms = session.hard_stream().m_pickup_margin_ms});
}

// A slot row of the report: the declared host-end domain of the tensor (the contract's,
// anira_contract_set_host_domain) on the host's side of the row and the engine's domain on
// the other, an input read from its host end into the engine and an output written from the
// engine to its host end; the edge the plan's engine takes with the slot's buffer and who
// moves its bytes (zero-copy where it binds it in place, a copy or a device's transfer with
// its reason where the bytes move; validate refused any domain but the host's); the wait
// strategy the core runs; how the plan's loaded model
// bound the slot to the engine's tensor at load; the spec's dtype and the ring's; the window the
// slot runs at, its hop and whether the window was derived (what the validator derived for the
// slot's spec at prepare, the same in every plan).
struct SlotFacts {
    anira_role m_role = ANIRA_ROLE_STREAMED;
    anira_domain m_host_domain = ANIRA_DOMAIN_HOST;
    anira_binding m_binding = ANIRA_BINDING_POSITION;
    anira::engine::Loaded::SlotEdge m_edge;
    anira_dtype m_dtype = 0;
    anira_dtype m_ring_dtype = 0;  ///< 0: no ring
    const anira::capi::DerivedSpec* m_derived = nullptr;
};

anira_plan_slot host_slot(uint32_t slot,
                          bool is_input,
                          anira_wait_strategy wait,
                          const SlotFacts& facts) noexcept {
    constexpr auto k_engine_domain = static_cast<uint32_t>(ANIRA_DOMAIN_HOST);
    anira_plan_slot row = ANIRA_PLAN_SLOT_INIT;
    row.slot = slot;
    row.is_input = is_input ? 1U : 0U;
    row.from_domain = is_input ? static_cast<uint32_t>(facts.m_host_domain) : k_engine_domain;
    row.to_domain = is_input ? k_engine_domain : static_cast<uint32_t>(facts.m_host_domain);
    row.edge_class = static_cast<uint32_t>(facts.m_edge.m_class);
    row.allocate_class = static_cast<uint32_t>(facts.m_edge.m_class);
    row.moved_by = facts.m_edge.m_moved_by;
    row.wait_strategy = static_cast<uint32_t>(wait);
    row.recipe = k_host_recipe;
    row.reason = facts.m_edge.m_reason;
    row.role = static_cast<uint32_t>(facts.m_role);
    row.binding = static_cast<uint32_t>(facts.m_binding);
    row.dtype = facts.m_dtype;
    row.ring_dtype = facts.m_ring_dtype;
    if (facts.m_derived != nullptr) {
        row.window_derived = facts.m_derived->m_window_derived ? 1U : 0U;
        row.window = facts.m_derived->m_window_used;
        row.hop = facts.m_derived->m_hop;
    }
    return row;
}

// The edge a plan's engine takes with one slot's buffer (anira::engine::Loaded::slot_edge of
// the plan's loaded model); zero-copy for a slot of a plan without a loaded model.
anira::engine::Loaded::SlotEdge edge_of(const anira::engine::Loaded* loaded,
                                        bool is_input,
                                        uint32_t slot) noexcept {
    if (loaded == nullptr) { return {}; }
    return loaded->slot_edge(is_input, slot);
}

// The dtype a slot's ring holds (its stream port's), 0 for a slot without a ring.
anira_dtype ring_dtype_of(const anira::capi::Ports& ports, uint32_t slot) noexcept {
    const auto* stream =
        slot < ports.size() ? std::get_if<anira::capi::StreamPort>(&ports[slot]) : nullptr;
    return stream != nullptr ? stream->m_ring_dtype : 0U;
}

// How the loaded model of a plan bound one slot (anira::engine::Loaded::bindings); by position
// for a plan without a loaded model and for a slot the model's report does not cover (a table
// shorter than the report is anira's own bug and stays visible as such in the rows, never a
// crash).
anira_binding binding_of(const anira::engine::Loaded* loaded,
                         bool is_input,
                         uint32_t slot) noexcept {
    if (loaded == nullptr) { return ANIRA_BINDING_POSITION; }
    const anira::engine::Bindings& bindings = loaded->bindings();
    const std::vector<anira_binding>& side = is_input ? bindings.m_inputs : bindings.m_outputs;
    return slot < side.size() ? side[slot] : ANIRA_BINDING_POSITION;
}

// The contract's edge cost (anira_contract_set_edge_cost) over the plans of a session, whose
// models have loaded: a plan with a slot whose edge (the plan engine's,
// anira::engine::Loaded::slot_edge) is above the worst class allowed is not eligible, an
// ANIRA_EDGE_UNKNOWN edge above every limit, since it is above the scale. No limit
// (ANIRA_EDGE_UNKNOWN, the default) checks nothing. Each such
// plan leaves its variant's table, under the default candidate set and named candidates
// alike, with an Info record of the group anira.capi naming its slots above the threshold,
// their class, who moves their bytes and why; when none of a variant remains,
// ANIRA_ERROR_EDGE_UNREACHABLE names every one of that variant (every variant keeps a plan, as
// under the candidate filter). True when a plan was dropped: the session still holds the table
// before the drop, so the caller makes it again over the plans that remain. `session` is the
// one built from plan_requests over the variants `first_variant` up to `end_variant` (every
// variant at a prepare, the one new variant at an add), so its indices run over their plans
// in order; `entry` names the running entry in the records.
bool drop_plans_over_edge_cost(anira_handler& handler,
                               const anira::SessionElement& session,
                               size_t first_variant,
                               size_t end_variant,
                               anira_edge_class worst_allowed,
                               [[maybe_unused]] const char* entry) {
    if (worst_allowed == ANIRA_EDGE_UNKNOWN) { return false; }  // no limit: every edge is within it
    bool any_dropped = false;
    size_t index = 0;  // the session's index, over the variants in order
    for (size_t variant = first_variant; variant < end_variant; ++variant) {
        const anira_model_config& model = handler.m_pipeline.m_variants[variant];
        const std::string prefix = variant_prefix(handler.m_pipeline, variant);
        std::vector<anira::capi::PlanKey>& plans = handler.m_variant_derived[variant].m_plans;
        std::vector<anira::capi::PlanKey> kept;
        std::string dropped;
        for (anira::capi::PlanKey& key : plans) {
            const size_t plan_index = index++;
            std::string slots;
            for (const bool is_input : {true, false}) {
                const std::vector<anira_tensor_spec>& specs =
                    is_input ? model.m_inputs : model.m_outputs;
                for (uint32_t slot = 0; slot < specs.size(); ++slot) {
                    const anira::engine::Loaded::SlotEdge edge =
                        edge_of(loaded_of(session, plan_index), is_input, slot);
                    if (edge.m_class <= worst_allowed) { continue; }
                    slots += slots.empty() ? "" : "; ";
                    slots += std::string(is_input ? "input " : "output ") + std::to_string(slot) +
                             " '" + specs[slot].m_name + "': edge " +
                             anira::capi::edge_class_word(edge.m_class) + ", moved by " +
                             anira::capi::movers_word(edge.m_moved_by);
                    if (edge.m_reason != nullptr) {
                        slots += std::string(" (") + edge.m_reason + ")";
                    }
                }
            }
            if (slots.empty()) {
                kept.push_back(std::move(key));
                continue;
            }
            const anira::capi::ModelEntry& row = model.m_models[key.m_row];
            const std::string plan = "models[" + std::to_string(key.m_row) + "] on " +
                                     anira::capi::backend_label(row.m_engine,
                                                                row.m_engine_id,
                                                                key.m_provider,
                                                                key.m_provider_id);
            ANIRA_LOG_INFO(anira::log_group::k_capi,
                           "%s: %s%s is dropped, above the contract's edge "
                           "cost (%s at most): %s",
                           entry,
                           prefix.c_str(),
                           plan.c_str(),
                           anira::capi::edge_class_word(worst_allowed),
                           slots.c_str());
            dropped += dropped.empty() ? "" : "; ";
            dropped += plan;
            dropped += ": ";
            dropped += slots;
        }
        // The kept keys were moved out of the list (a custom provider's name with them): the
        // list is the kept one whether or not a plan was dropped, as check_providers keeps it.
        if (dropped.empty()) {
            plans = std::move(kept);
            continue;
        }
        if (kept.empty()) {
            std::string message = "handler: ";
            message += prefix;
            message += "no plan is within the contract's edge cost (";
            message += anira::capi::edge_class_word(worst_allowed);
            message += " at most): ";
            message += dropped;
            throw StatusError(ANIRA_ERROR_EDGE_UNREACHABLE, message);
        }
        plans = std::move(kept);
        keep_rows_with_plans(handler.m_variant_derived[variant]);
        any_dropped = true;
    }
    return any_dropped;
}

// A session over the plans of the variants `first_variant` up to `end_variant` that are within
// the contract's edge cost. `make_session` makes one over the plans those variants' derivations
// name when it is called (Core::create_session loads their models). The edge cost is checked on
// the loaded plans (drop_plans_over_edge_cost: a plan's edges are its engine's), and a plan
// above it leaves its variant's table: the session is then made again over the plans that
// remain while the first one still holds their loaded models, so the pool hands the same ones
// over and none loads twice; the first goes as soon as the second is made. `entry` names the
// running entry in the records.
template <class MakeSession>
auto make_session_within_edge_cost(anira_handler& handler,
                                   size_t first_variant,
                                   size_t end_variant,
                                   anira_edge_class worst_allowed,
                                   const char* entry,
                                   const MakeSession& make_session) {
    // The owner of the session: a Hard handler's anira::InferenceManager, an Async handler's
    // anira::capi::JobSession; either answers session().
    auto owner = make_session();
    if (drop_plans_over_edge_cost(handler,
                                  owner->session(),
                                  first_variant,
                                  end_variant,
                                  worst_allowed,
                                  entry)) {
        const auto over_cost = std::move(owner);
        owner = make_session();
    }
    return owner;
}

// The rows of one plan, appended to a report: the plan's row, its slots (their edge and their
// binding read off `loaded`, the plan's loaded model) and the extensions its candidate consumes
// (`consumers` are the pipeline's: its processor and its registered engines, whose rows read
// the engine's id). The rows are read off the plan's own variant: the model config and the
// derivation of that variant (the form is the same in every one; whether a window was derived
// and the extensions are the variant's). What a row names lives as long as the report: a
// slot's reason and the extension rows' words are copied into the report's own store (a
// reason is its loaded model's, which a plan that leaves the table may unload), the recipe is
// static storage, and the plan row's two ids are the handler's (anira_handler::m_plan_strings),
// which every report of a prepare shares and which lives as long as they do.
void append_report_rows(anira_plan_report& report,
                        const anira_handler& handler,
                        const anira::capi::Plan& plan,
                        const anira::engine::Loaded* loaded,
                        const anira_contract& snapshot,
                        const std::vector<anira::capi::ExtConsumer>& consumers,
                        const anira::capi::HostDomains& host_domains) {
    // How the driver thread waits for a completion on a host edge: the handler's driver_wait as
    // the prepare resolved it into the snapshot (the inference threads' strategy is the
    // context's, which no slot reports).
    const anira_wait_strategy wait =
        snapshot.hard() != nullptr ? snapshot.hard()->m_driver_wait : anira::capi::k_default_wait;
    const anira_model_config& model = handler.m_pipeline.m_variants[plan.m_variant];
    const anira::capi::Derived& derived = handler.m_variant_derived[plan.m_variant];
    report.m_plans.push_back(plan.m_info);
    const auto slots_of = [&](bool is_input) {
        const uint32_t count = is_input ? handler.m_num_inputs : handler.m_num_outputs;
        const anira::capi::Ports& ports = is_input ? handler.m_input_ports : handler.m_output_ports;
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        const std::vector<anira::capi::DerivedSpec>& specs_derived =
            is_input ? derived.m_inputs : derived.m_outputs;
        const std::vector<anira_domain>& domains =
            is_input ? host_domains.m_inputs : host_domains.m_outputs;
        std::vector<anira_plan_slot> slots;
        slots.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const SlotFacts facts{.m_role = anira::capi::port_role(ports[i]),
                                  .m_host_domain = domains[i],
                                  .m_binding = binding_of(loaded, is_input, i),
                                  .m_edge = edge_of(loaded, is_input, i),
                                  .m_dtype = specs[i].m_dtype,
                                  .m_ring_dtype = ring_dtype_of(ports, i),
                                  .m_derived = &specs_derived[i]};
            anira_plan_slot slot = host_slot(i, is_input, wait, facts);
            if (slot.reason != nullptr) {
                report.m_strings.emplace_back(slot.reason);
                slot.reason = report.m_strings.back().c_str();
            }
            slots.push_back(slot);
        }
        return slots;
    };
    report.m_inputs.push_back(slots_of(true));
    report.m_outputs.push_back(slots_of(false));

    anira_backend_id candidate = ANIRA_BACKEND_ID_INIT;
    candidate.engine = plan.m_info.engine;
    candidate.provider = plan.m_info.provider;
    candidate.engine_id = plan.m_info.engine_id;
    candidate.provider_id = plan.m_info.provider_id;
    const std::vector<anira::capi::ExtPlanRow> rows =
        anira::capi::ext_consumed_rows(model, &snapshot, &candidate, 1, &consumers);
    std::vector<anira_plan_ext> exts;
    for (size_t j = 0; j < rows.size(); ++j) {
        anira_plan_ext ext = ANIRA_PLAN_EXT_INIT;
        ext.index = static_cast<uint32_t>(j);
        report.m_strings.push_back(rows[j].m_host);
        ext.host = report.m_strings.back().c_str();
        report.m_strings.push_back(rows[j].m_kind);
        ext.kind = report.m_strings.back().c_str();
        report.m_strings.push_back(rows[j].m_consumer);
        ext.consumer = report.m_strings.back().c_str();
        exts.push_back(ext);
    }
    report.m_exts.push_back(std::move(exts));
}

// The plan report of a prepare: the rows of every plan of the handler's table
// (append_report_rows), each read off the plan's loaded model in the session, under the same
// dense index.
void build_report(anira_handler& handler,
                  const anira::SessionElement& session,
                  anira_plan_report& report,
                  const anira_contract& snapshot,
                  const std::vector<anira::capi::ExtConsumer>& consumers,
                  const anira::capi::HostDomains& host_domains) {
    for (size_t index = 0; index < handler.m_plans.size(); ++index) {
        append_report_rows(report,
                           handler,
                           handler.m_plans[index],
                           loaded_of(session, index),
                           snapshot,
                           consumers,
                           host_domains);
    }
}

// A report as a new one with the same rows, which owns what its rows name as the first one
// does: every pointer into the first one's string store is one into the copy's (the recipe of
// a slot row is static storage, a plan row's ids are the handler's; both stay). What a control
// entry behind the prepare starts its report from: the earlier report stays as it is, for the
// hosts that hold its pointer.
std::unique_ptr<anira_plan_report> copy_report(const anira_plan_report& from) {
    auto copy = std::make_unique<anira_plan_report>();
    copy->m_plans = from.m_plans;
    copy->m_inputs = from.m_inputs;
    copy->m_outputs = from.m_outputs;
    copy->m_exts = from.m_exts;
    std::unordered_map<const char*, const char*> own;
    own.reserve(from.m_strings.size());
    for (const std::string& text : from.m_strings) {
        copy->m_strings.push_back(text);
        own.emplace(text.c_str(), copy->m_strings.back().c_str());
    }
    const auto repoint = [&own](const char*& text) {
        if (const auto found = own.find(text); found != own.end()) { text = found->second; }
    };
    for (std::vector<std::vector<anira_plan_slot>>* side : {&copy->m_inputs, &copy->m_outputs}) {
        for (std::vector<anira_plan_slot>& slots : *side) {
            for (anira_plan_slot& slot : slots) { repoint(slot.reason); }
        }
    }
    for (std::vector<anira_plan_ext>& exts : copy->m_exts) {
        for (anira_plan_ext& ext : exts) {
            repoint(ext.host);
            repoint(ext.kind);
            repoint(ext.consumer);
        }
    }
    return copy;
}

#ifdef ENABLE_LOGGING
// The words of the plan report's log lines: the JSON vocabulary where one exists (the
// engine, provider, domain and edge class words of words.h, a custom engine's or provider's own
// name), the enumerator's own word else.
const char* wait_strategy_word(uint32_t wait) {
    return wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin_backoff";
}

const char* binding_word(uint32_t binding) {
    switch (binding) {
        case ANIRA_BINDING_POSITION: return "position";
        case ANIRA_BINDING_NAME: return "name";
        case ANIRA_BINDING_ENGINE: return "the engine";
        default: return "unknown";
    }
}

// The window of a slot line: nothing for a slot without one; else the window it runs at, how it
// was chosen where it was not declared as it is (derived from the Time extent, or flexible, derived
// or declared, whose row gives the smallest a call runs: each call runs its largest legal windows,
// D22) and its hop.
std::string window_text(const anira_plan_slot& slot, const anira::capi::DerivedSpec* derived) {
    if (slot.window == 0) { return {}; }
    const bool flexible = derived != nullptr && derived->m_window_min != derived->m_window_max;
    std::string text = ", window " + std::to_string(slot.window);
    if (slot.window_derived != 0) {
        text += flexible ? " (derived, flexible: the smallest a call runs)"
                         : " (derived from the Time extent)";
    } else if (flexible) {
        text += " (flexible: the smallest a call runs)";
    }
    return text + ", hop " + std::to_string(slot.hop);
}

// One Info record per slot row: the tensor's canonical name beside its slot number, the edge
// and who moves its bytes, how a completion on it is waited for, the dtypes, the window and how
// the plan bound the slot to the engine's tensor; the reason only when the row carries one.
void log_slots(uint32_t plan,
               const std::vector<anira_plan_slot>& slots,
               const std::vector<anira_tensor_spec>& specs,
               const std::vector<anira::capi::DerivedSpec>& derived,
               const char* side) {
    for (const anira_plan_slot& slot : slots) {
        const char* name = slot.slot < specs.size() ? specs[slot.slot].m_name.c_str() : "";
        const std::string window =
            window_text(slot, slot.slot < derived.size() ? &derived[slot.slot] : nullptr);
        ANIRA_LOG_INFO(
            anira::log_group::k_capi,
            "anira_handler_prepare: plan %u: %s %u '%s': %s -> %s, edge %s (allocate "
            "%s), moved by %s, wait %s, recipe %s, dtype %s, ring %s%s, bound by %s%s%s",
            plan,
            side,
            slot.slot,
            name,
            anira::capi::domain_word(static_cast<anira_domain>(slot.from_domain)),
            anira::capi::domain_word(static_cast<anira_domain>(slot.to_domain)),
            anira::capi::edge_class_word(static_cast<anira_edge_class>(slot.edge_class)),
            anira::capi::edge_class_word(static_cast<anira_edge_class>(slot.allocate_class)),
            anira::capi::movers_word(slot.moved_by),
            wait_strategy_word(slot.wait_strategy),
            slot.recipe != nullptr ? slot.recipe : "none",
            anira::capi::dtype_word(slot.dtype),
            slot.ring_dtype != 0 ? anira::capi::dtype_word(slot.ring_dtype) : "none",
            window.c_str(),
            binding_word(slot.binding),
            slot.reason != nullptr ? ", reason: " : "",
            slot.reason != nullptr ? slot.reason : "");
    }
}
#endif

// The plan report as Info records of the group anira.capi, on the control thread at the end
// of a successful prepare: a head line (the counts and the selected plan), then per plan its
// row (its variant, backend, execution, budget, the pickup margin it is sized with and the
// memory kind), its slot rows and the extensions it consumes. One record per row: a line stays
// readable and well inside the synchronous logger's 1023 characters (these records do not go
// through the real-time queue, whose records hold 255). Nothing is logged under a runtime level
// above Info, and nothing is compiled under ANIRA_WITH_LOGGING=OFF.
void log_report([[maybe_unused]] const anira_handler& handler) {
#ifdef ENABLE_LOGGING
    const anira_plan_report& report = *handler.m_reports.back();
    const auto num_plans = static_cast<uint32_t>(report.m_plans.size());
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_prepare: plan report: plans %u, input slots %u, output slots %u, "
                   "selected plan %u",
                   num_plans,
                   handler.m_num_inputs,
                   handler.m_num_outputs,
                   handler.m_selected_plan.load(std::memory_order_relaxed));
    for (uint32_t i = 0; i < num_plans; ++i) {
        const anira_plan_info& info = report.m_plans[i];
        // The plan's own variant: its tensors' names and what the validator derived for it.
        const anira_model_config& model =
            handler.m_pipeline.m_variants[handler.m_plans[i].m_variant];
        const anira::capi::Derived& derived =
            handler.m_variant_derived[handler.m_plans[i].m_variant];
        const std::string engine =
            anira::capi::engine_label(static_cast<anira_engine>(info.engine),
                                      info.engine_id != nullptr ? info.engine_id : "");
        const std::string provider =
            anira::capi::provider_label(static_cast<anira_provider>(info.provider),
                                        info.provider_id != nullptr ? info.provider_id : "");
        ANIRA_LOG_INFO(
            anira::log_group::k_capi,
            "anira_handler_prepare: plan %u: variant %u, engine %s, provider %s, execution %s, "
            "budget %.3f ms (%s), pickup margin %.3f ms, memory %s",
            i,
            info.variant,
            engine.c_str(),
            provider.c_str(),
            anira::capi::execution_word(static_cast<anira_execution>(info.execution)),
            info.budget_ms,
            handler.m_contract.hard() == nullptr                           ? "none: Async"
            : handler.m_contract.hard()->m_budget == ANIRA_BUDGET_MEASURED ? "measured"
                                                                           : "explicit",
            info.pickup_margin_ms,
            anira::platform::memory_kind_word(static_cast<anira_memory_kind>(info.memory_kind)));
        log_slots(i, report.m_inputs[i], model.m_inputs, derived.m_inputs, "input");
        log_slots(i, report.m_outputs[i], model.m_outputs, derived.m_outputs, "output");
        for (const anira_plan_ext& ext : report.m_exts[i]) {
            ANIRA_LOG_INFO(anira::log_group::k_capi,
                           "anira_handler_prepare: plan %u: ext %u: %s, kind %s, consumer %s",
                           i,
                           ext.index,
                           ext.host,
                           ext.kind,
                           ext.consumer);
        }
    }
#endif
}

// The load (rt_factor / rt_parallel) from which a plan is no longer comfortable: the figure is
// the maximum of a window the criterion accepts within 20 % of its median, and the rest covers
// what one measurement at prepare cannot see (other handlers starting later, other applications,
// the clock speed): a quarter of headroom absorbs a third more inference time.
constexpr double k_marginal_load = 0.75;

// The verdict of a measured plan: its load over the thresholds of anira_rt_verdict.
anira_rt_verdict rt_verdict_of(double rt_factor, uint32_t rt_parallel) noexcept {
    const double load = rt_factor / static_cast<double>(std::max<uint32_t>(rt_parallel, 1));
    if (load >= 1.0) { return ANIRA_RT_NOT_REALTIME; }
    if (load >= k_marginal_load) { return ANIRA_RT_MARGINAL; }
    return ANIRA_RT_COMFORTABLE;
}

// D34's estimate of a plan's inference time at each window from what its warm-up measured: the
// line through the measured ends, or the curve through all three points (TimeEstimate::through); a
// figure without points (one a warm-up of one window measured before it had them) is its one
// figure for every window.
anira::TimeEstimate estimate_of(const anira::WarmupFigure& figure) noexcept {
    if (figure.m_points.m_high.m_window <= 0) {
        return anira::TimeEstimate::flat(figure.m_measured_ms);
    }
    return anira::TimeEstimate::through(figure.m_points);
}

// The same estimate as a plan's row states it: through the row's measured points
// (anira_plan_info.measured_low_window and the five beside it), from which it follows, or without
// a measurement (ANIRA_RT_UNMEASURED) the row's budget for every window. What every figure of a
// built row reads: its inline load, hybrid's driver share, the session's budget.
anira::TimeEstimate estimate_of(const anira_plan_info& info) noexcept {
    if (info.rt_verdict == ANIRA_RT_UNMEASURED) {
        return anira::TimeEstimate::flat(info.budget_ms);
    }
    anira::WarmupFigure figure;
    figure.m_measured_ms = info.measured_ms;
    figure.m_points = {
        .m_low = {.m_window = info.measured_low_window, .m_ms = info.measured_low_ms},
        .m_mid = {.m_window = info.measured_mid_window, .m_ms = info.measured_mid_ms},
        .m_high = {.m_window = info.measured_high_window, .m_ms = info.measured_high_ms}};
    return estimate_of(figure);
}

// The inline load of a plan whose inference at each window takes `times` (D6, D34: estimate_of):
// the largest share of a host block's period the inferences that block completes take on the
// driver thread, over every block of the contract's range, each inference at its window's estimate
// (LatencyCalculator::worst_inline_block; the plan's real-time factor times
// LatencyCalculator::inline_load_factor where the calls run one window).
double inline_load_of(const anira::TimeEstimate& times,
                      const anira::capi::Derived& form,
                      const anira::capi::HardContract& hard) {
    return anira::LatencyCalculator::worst_inline_block(form, hard, times).m_load;
}

// Whether an inline load (inline_load_of) fits the resolved driver ratio: the inferences a host
// block completes take less than the share of its period the driver thread may spend on them.
// What ANIRA_EXECUTION_AUTO asks of every plan to choose inline, and what a comfortable inline
// verdict is. At a ratio of 0 nothing fits.
bool inline_load_fits(double inline_load, double driver_ratio) noexcept {
    return inline_load < driver_ratio;
}

// The verdict of a measured inline plan: its inline load against the resolved driver ratio,
// comfortable below it (inline_load_fits), marginal below 1 (a block's inferences fit its
// period), else not real-time (the host's callback overruns). At a ratio of 0 a plan is at best
// marginal.
anira_rt_verdict inline_verdict_of(double inline_load, double driver_ratio) noexcept {
    if (inline_load >= 1.0) { return ANIRA_RT_NOT_REALTIME; }
    if (inline_load_fits(inline_load, driver_ratio)) { return ANIRA_RT_COMFORTABLE; }
    return ANIRA_RT_MARGINAL;
}

// Whether `engine`, a plan's registered engine (null for a built-in one), is a JavaScript engine
// (anira_em_pipeline_add_js_engine's descriptor), which can never run on the driver thread (#259):
// one is built in the realm of each inference thread's Worker, from the context's worker module,
// and its calls cross into that realm's registry, which the driver thread (the audio worklet, the
// page's main thread) does not have. There is none but on the web. The one test of both the
// promise auto reads (missing_engine_promise) and the refusal of such a plan under inline
// (refuse_javascript_engines_inline).
bool is_javascript_carrier([[maybe_unused]] const anira::capi::EngineCarrier* engine) noexcept {
#ifdef __EMSCRIPTEN__
    return engine != nullptr && anira::em::is_javascript_engine(engine->desc());
#else
    return false;
#endif
}

// What a plan lacks of the engine's promise ANIRA_EXECUTION_AUTO needs to run it inline (D5),
// as the words that follow "runs on", or NULL when the engine gives it: the plan's engine sets
// ANIRA_ENGINE_FLAG_REALTIME_SAFE, a registered engine by its descriptor, a built-in one by its
// adapter on the plan's provider (engine::builtin_flags), never by the model; what the plan's
// loaded model answers (engine::Loaded::flags). On the web a JavaScript engine promises nothing
// here, whatever flags it declared (is_javascript_carrier). `row` is the plan's model entry,
// `provider` its provider. Known before anything loads; the one rule of auto's choice at prepare
// (missing_inline_promise) and of the record an add writes for the plans auto would not have
// chosen (warn_inline_plans).
const char* missing_engine_promise(const anira_handler& handler,
                                   const anira::capi::ModelEntry& row,
                                   anira_provider provider) {
    const std::shared_ptr<const anira::capi::EngineCarrier> engine =
        registered_engine(handler.m_pipeline, row);
    if (is_javascript_carrier(engine.get())) {
        return "a JavaScript engine, which runs on the inference threads alone";
    }
    const uint32_t flags = engine != nullptr ? engine->desc().flags
                                             : anira::engine::builtin_flags(row.m_engine, provider);
    if ((flags & static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)) == 0) {
        return "an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE";
    }
    return nullptr;
}

// The Warnings about the plans of an inline or hybrid handler that one entry built (`entry`: a
// prepare, or an add beside the playing stream), from one walk over their slots in `session`, in
// the order of `rows`; `first` is the dense index of the first row, and a plan is named by its
// index and its backend in both records:
// - one record names every plan whose engine does not promise real-time safety
//   (ANIRA_ENGINE_FLAG_REALTIME_SAFE in the loaded model's flags, SessionElement::PlanSlot::
//   m_realtime_safe), the session's execution named: the execution runs it on the driver thread
//   (under hybrid on the inference threads too), so it runs, and its reset and process run on the
//   driver thread with nothing promised, outside RealtimeSanitizer's scope (Core::call_engine);
// - with `auto_chose_inline` (the plans of one variant an add brings beside a stream whose
//   inline execution ANIRA_EXECUTION_AUTO chose, HardContract::m_requested_execution), one
//   record names every plan that auto would not have chosen inline for, with what it lacks of
//   auto's two conditions: the engine's promise (missing_engine_promise, auto's own rule; a plan
//   on a JavaScript engine never comes here, the add refused it before it built anything:
//   refuse_javascript_engines_inline), and an inline load below the resolved driver ratio
//   (inline_load_fits, from
//   the row's real-time factor, the hooks' estimate included). An add
//   never resolves the execution again (D9): those plans run inline all the same, until the next
//   prepare resolves it over every variant. Under a forced inline nothing would resolve
//   otherwise, and there is no such record.
// No record without a plan to name.
void warn_inline_plans([[maybe_unused]] const char* entry,
                       [[maybe_unused]] const anira_handler& handler,
                       [[maybe_unused]] const anira::SessionElement& session,
                       [[maybe_unused]] const std::vector<anira::capi::Plan>& rows,
                       [[maybe_unused]] size_t first,
                       [[maybe_unused]] bool auto_chose_inline) {
#ifdef ENABLE_LOGGING
    const anira::capi::HardContract& hard = *handler.m_contract.hard();
    std::string unpromised;
    size_t num_unpromised = 0;
    std::string unchosen;
    size_t num_unchosen = 0;
    for (size_t plan = 0; plan < session.m_plans.size() && plan < rows.size(); ++plan) {
        const std::shared_ptr<anira::SessionElement::PlanSlot>& slot = session.m_plans[plan];
        if (slot == nullptr) { continue; }
        const anira::capi::Plan& row = rows[plan];
        const anira_plan_info& info = row.m_info;
        const bool realtime_safe = slot->m_realtime_safe;
        const char* missing = nullptr;
        double load = 0.0;
        bool fits = true;
        if (auto_chose_inline) {
            missing = missing_engine_promise(
                handler,
                handler.m_pipeline.m_variants[row.m_variant].m_models[row.m_row],
                static_cast<anira_provider>(info.provider));
            load = inline_load_of(estimate_of(info), handler.m_derived, hard);
            fits = inline_load_fits(load, hard.m_driver_ratio);
        }
        const bool unchosen_plan = missing != nullptr || !fits;
        if (realtime_safe && !unchosen_plan) { continue; }
        const std::string label =
            std::to_string(first + plan) + " (" +
            anira::capi::backend_label(static_cast<anira_engine>(info.engine),
                                       info.engine_id != nullptr ? info.engine_id : "",
                                       static_cast<anira_provider>(info.provider),
                                       info.provider_id != nullptr ? info.provider_id : "") +
            ")";
        if (!realtime_safe) { unpromised += (num_unpromised++ == 0 ? "" : ", ") + label; }
        if (!unchosen_plan) { continue; }
        unchosen += (num_unchosen++ == 0 ? "plan " : "; plan ") + label + ": ";
        if (missing != nullptr) { unchosen += std::string("runs on ") + missing; }
        if (!fits) {
            std::array<char, 96> rule{};
            static_cast<void>(std::snprintf(rule.data(),
                                            rule.size(),
                                            "%san inline load of %.2f, not below the driver ratio "
                                            "%.2f",
                                            missing == nullptr ? "" : ", and ",
                                            load,
                                            hard.m_driver_ratio));
            unchosen += rule.data();
        }
    }
    if (num_unpromised > 0) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "%s: execution %s on %s without ANIRA_ENGINE_FLAG_REALTIME_SAFE, "
                          "plan%s %s: the engine's reset and process run on the driver thread, "
                          "where they may allocate, lock or block, outside RealtimeSanitizer's "
                          "scope",
                          entry,
                          anira::capi::execution_word(session.execution()),
                          num_unpromised == 1 ? "an engine" : "engines",
                          num_unpromised == 1 ? "" : "s",
                          unpromised.c_str());
    }
    if (num_unchosen > 0) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "%s: variants[%u] runs inline, the execution ANIRA_EXECUTION_AUTO "
                          "chose at the last prepare, which it would not choose for its plan%s: "
                          "%s; the next prepare resolves the execution again",
                          entry,
                          rows.front().m_info.variant,
                          num_unchosen == 1 ? "" : "s",
                          unchosen.c_str());
    }
#endif
}

// Under an inline execution (`hard` resolved: ANIRA_EXECUTION_INLINE, forced, a hybrid one that
// resolved to inline, or the one auto chose at the prepare an add keeps), a model with a flexible
// window runs every call's inferences inside that call's period (D22): a plan whose inferences a
// call of some block of the contract's grid completes take that period or more, each at its
// window's estimate (D34, estimate_of: an inline load of 1 or above, the block
// LatencyCalculator::worst_inline_block names), is refused, ANIRA_ERROR_NOT_SUPPORTED naming the
// plan, the block, its inferences and their estimated time; worker execution counts what the
// calls wait in its latency. Nothing under another execution, and a model of fixed windows keeps
// its verdict (not real-time) as before. `subject` begins the message (the entry), `rows` are the
// plan rows with the figures the verdicts read, the first of them the table's plan `first`, `form`
// the stream's form. A prepare checks its rows after its pass, except in auto's own inline build,
// which stands only below the driver ratio and is built again as worker otherwise; an add checks
// the rows it adds after its own pass.
void refuse_unfit_inline_calls(const char* subject,
                               const anira_handler& handler,
                               const std::vector<anira::capi::Plan>& rows,
                               size_t first,
                               const anira::capi::Derived& form,
                               const anira::capi::HardContract& hard) {
    if (hard.m_execution != ANIRA_EXECUTION_INLINE) { return; }
    const anira_model_config& model =
        handler.m_pipeline.m_variants[handler.m_pipeline.first_variant()];
    const std::optional<anira::capi::FlexibleWindow> flexible =
        anira::capi::first_flexible_window(model, form);
    if (!flexible.has_value()) { return; }
    for (size_t plan = 0; plan < rows.size(); ++plan) {
        const anira_plan_info& info = rows[plan].m_info;
        const anira::LatencyCalculator::InlineBlock worst =
            anira::LatencyCalculator::worst_inline_block(form, hard, estimate_of(info));
        if (worst.m_inferences == 0 || !(worst.m_load >= 1.0)) { continue; }
        const double period_ms = 1000.0 * worst.m_block / hard.m_host_rate;
        std::array<char, 256> numbers{};
        static_cast<void>(
            std::snprintf(numbers.data(),
                          numbers.size(),
                          ": a call of the host block of %g samples of the anchor runs up to "
                          "%lld inferences, estimated at %.3f ms in all, beyond its period of "
                          "%.3f ms (an inline load of %.2f); ",
                          worst.m_block,
                          static_cast<long long>(worst.m_inferences),
                          worst.m_load * period_ms,
                          period_ms,
                          worst.m_load));
        throw StatusError(
            ANIRA_ERROR_NOT_SUPPORTED,
            std::string(subject) + ": execution inline: plan " + std::to_string(first + plan) +
                " (" +
                anira::capi::backend_label(static_cast<anira_engine>(info.engine),
                                           info.engine_id != nullptr ? info.engine_id : "",
                                           static_cast<anira_provider>(info.provider),
                                           info.provider_id != nullptr ? info.provider_id : "") +
                ")" + numbers.data() + anira::capi::flexible_window_text(*flexible) +
                ", and under inline execution every call's inferences fit that call's period: use "
                "ANIRA_EXECUTION_WORKER, whose latency covers them");
    }
}

// How much worse a verdict is: unmeasured below comfortable below marginal below not real-time.
int verdict_rank(anira_rt_verdict verdict) {
    switch (verdict) {
        case ANIRA_RT_COMFORTABLE: return 1;
        case ANIRA_RT_MARGINAL: return 2;
        case ANIRA_RT_NOT_REALTIME: return 3;
        default: return 0;
    }
}

// The verdict of a measured hybrid plan, its row's measured time, real-time factor and parallel
// inferences set: the worse of a worker's verdict of its k parallel inferences (rt_verdict_of
// over the row's real-time factor: the stream keeps up) and the inline verdict of the driver
// thread's share against the resolved driver ratio (inline_verdict_of over
// LatencyCalculator::hybrid_driver_share: the share of a host block's period from a call's start
// to its last batch's end, its ceil(c / k) inferences on the driver thread when every inference
// thread takes its chunk and the pickup margin the row carries (pickup_margin_ms) once, over
// every block of the contract's range: the host's callback keeps up). `times` is the plan's
// estimate (estimate_of), which the row may not state yet.
anira_rt_verdict hybrid_verdict_of(const anira_plan_info& info,
                                   const anira::TimeEstimate& times,
                                   const anira::capi::Derived& form,
                                   const anira::capi::HardContract& hard) {
    const anira_rt_verdict worker = rt_verdict_of(info.rt_factor, info.rt_parallel);
    const anira_rt_verdict driver =
        inline_verdict_of(anira::LatencyCalculator::hybrid_driver_share(form,
                                                                        hard,
                                                                        info.rt_parallel,
                                                                        times,
                                                                        info.pickup_margin_ms),
                          hard.m_driver_ratio);
    return verdict_rank(driver) > verdict_rank(worker) ? driver : worker;
}

// The measured points of a row (its six tail fields, anira_plan_info.measured_low_window and the
// five beside it): the window lengths the warm-up measured and its figure at each (WarmupFigure::
// m_points), all 0 without a measurement.
void set_measured_points(anira_plan_info& info, const anira::MeasuredPoints& points) noexcept {
    info.measured_low_window = points.m_low.m_window;
    info.measured_mid_window = points.m_mid.m_window;
    info.measured_high_window = points.m_high.m_window;
    info.measured_low_ms = points.m_low.m_ms;
    info.measured_mid_ms = points.m_mid.m_ms;
    info.measured_high_ms = points.m_high.m_ms;
}

// The warm-up, hook and real-time fields of one plan row: what the pass measured, or the model's
// figure an earlier prepare measured (`reused`; ANIRA_WARMUP_OUTCOME_REUSED, the stored
// measurement's counts and times), nothing without either; what the processor's two inference
// hooks took of it, the figure's own two times, and where those come from (`hook_source`:
// ANIRA_HOOK_SOURCE_NONE for a figure measured without the hooks, whose two times are 0); the
// measured points (set_measured_points); the real-time factor of the plan's inference time (the
// measurement, else the row's budget) over the anchor's hop period, the worst over the windows
// the calls run where they vary in length (LatencyCalculator::real_time_factor over the
// estimate, estimate_of: the latency model's kappa), the session's parallel inferences and the
// verdict (UNMEASURED without a measurement; under inline execution the inline load against the
// resolved driver ratio, inline_verdict_of; under hybrid execution hybrid_verdict_of, with the
// pickup margin the row carries).
void set_real_time(anira_plan_info& info,
                   const anira::WarmupFigure* figure,
                   bool reused,
                   anira_hook_source hook_source,
                   const anira::capi::Derived& derived,
                   const anira::capi::HardContract& hard,
                   uint32_t parallel) noexcept {
    info.rt_parallel = std::max<uint32_t>(parallel, 1);
    if (figure == nullptr) {
        info.warmup_iterations = 0;
        info.warmup_outcome = ANIRA_WARMUP_OUTCOME_NONE;
        info.measured_ms = 0.0;
        info.median_ms = 0.0;
        info.before_inference_ms = 0.0;
        info.after_inference_ms = 0.0;
        info.hook_source = ANIRA_HOOK_SOURCE_NONE;
        set_measured_points(info, anira::MeasuredPoints{});
        info.rt_factor =
            anira::LatencyCalculator::real_time_factor(derived,
                                                       hard,
                                                       anira::TimeEstimate::flat(info.budget_ms));
        info.rt_verdict = ANIRA_RT_UNMEASURED;
        return;
    }
    assert((hook_source != ANIRA_HOOK_SOURCE_NONE ||
            (figure->m_before_inference_ms == 0.0 && figure->m_after_inference_ms == 0.0)) &&
           "a figure measured without the inference hooks carries hook times");
    info.warmup_iterations = figure->m_iterations;
    info.warmup_outcome =
        static_cast<uint32_t>(reused ? ANIRA_WARMUP_OUTCOME_REUSED : figure->m_outcome);
    info.measured_ms = figure->m_measured_ms;
    info.median_ms = figure->m_median_ms;
    info.before_inference_ms = figure->m_before_inference_ms;
    info.after_inference_ms = figure->m_after_inference_ms;
    info.hook_source = static_cast<uint32_t>(hook_source);
    set_measured_points(info, figure->m_points);
    const anira::TimeEstimate times = estimate_of(*figure);
    info.rt_factor = anira::LatencyCalculator::real_time_factor(derived, hard, times);
    // Inline: the inline load against the driver ratio. Hybrid: the worse of a worker's verdict
    // of its k parallel inferences (rt_parallel) and the driver thread's share against the ratio.
    switch (hard.m_execution) {
        case ANIRA_EXECUTION_INLINE:
            info.rt_verdict = static_cast<uint32_t>(
                inline_verdict_of(inline_load_of(times, derived, hard), hard.m_driver_ratio));
            break;
        case ANIRA_EXECUTION_HYBRID:
            info.rt_verdict = static_cast<uint32_t>(hybrid_verdict_of(info, times, derived, hard));
            break;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER:
            info.rt_verdict =
                static_cast<uint32_t>(rt_verdict_of(info.rt_factor, info.rt_parallel));
            break;
    }
}

// The inferences of one plan that run at once (anira_plan_info.rt_parallel): 1 for a stateful
// session and for an inline one (its driver thread runs a call's inferences one after the
// other), the session's k for a hybrid one (the driver thread's executor beside the shared slots
// the pool can run, Core::create_session), else the shared instances of the plan's loaded model
// (`loaded`): the max_instances
// its variant declares, as the core resolved it and clamped it to the pool when it built the
// plan. The row reads the model's count because that is the plan's own fact: the instances its
// jobs claim. The variants of a shared handler declare one value (the form rule,
// anira::capi::check_same_form), and Core::create_session resolves the session's count and its
// plans' by one rule against one pool size, so in the rows of a prepare the figure is the
// session's count, the one the latency is computed for. A plan anira_handler_add_variant adds
// is resolved in the build's session, against the pool as it is then: where the pool shrank
// under the playing stream since its prepare (issue #211) the added model has fewer instances
// than the playing session's count, and its row carries the model's.
uint32_t parallel_of(const anira::SessionElement& session,
                     const anira::engine::Loaded* loaded) noexcept {
    if (session.stateful() || session.on_driver_thread() || loaded == nullptr) {
        return std::max<uint32_t>(session.m_num_instances, 1);
    }
    return std::max<uint32_t>(loaded->model().m_instances, 1);
}

// What a prepare knows of one plan's inference time: nothing (no warm-up, or not yet), what its
// pass measured now, or the model's figure an earlier prepare measured. And where the figure's
// two hook times come from, which the key the figure is stored under decides (hook_source_of):
// a figure can be reused without them.
struct PlanMeasurement {
    enum class Source : uint8_t { None, Measured, Reused };
    Source m_source = Source::None;
    anira_hook_source m_hook_source = ANIRA_HOOK_SOURCE_NONE;
    anira::ModelFigure m_figure;
};

// Where the hook times of a figure under `key` come from, for a plan that measured it now or
// reuses it (`reused`): a key that names the processor's inference hooks holds a figure whose
// pass called them and timed them; a key that names none holds the model's alone, without hook
// times.
anira_hook_source hook_source_of(const anira::FigureKey& key, bool reused) noexcept {
    if (!key.with_hooks()) { return ANIRA_HOOK_SOURCE_NONE; }
    return reused ? ANIRA_HOOK_SOURCE_REUSED : ANIRA_HOOK_SOURCE_MEASURED;
}

// What the processor's two inference hooks take, as far as a handler's plan rows know it: per
// hook the largest time over the ready rows that have hook times (measured or reused at the
// last prepare, or estimated from it by an earlier add). Every variant runs the same hooks (one
// processor, one form, one prepared pointer), so a hook's time belongs to the processor and
// not to the plan that happened to measure it. Nothing known when no such row exists: the
// contract of the last prepare has no warm-up, or the processor fills no inference hook.
struct HookEstimate {
    bool m_known = false;
    double m_before_inference_ms = 0.0;
    double m_after_inference_ms = 0.0;
};

HookEstimate hook_estimate_of(const std::vector<anira::capi::Plan>& plans) noexcept {
    HookEstimate estimate;
    for (const anira::capi::Plan& plan : plans) {
        const anira_plan_info& row = plan.m_info;
        if (row.state != ANIRA_PLAN_READY || row.hook_source == ANIRA_HOOK_SOURCE_NONE) {
            continue;
        }
        estimate.m_known = true;
        estimate.m_before_inference_ms =
            std::max(estimate.m_before_inference_ms, row.before_inference_ms);
        estimate.m_after_inference_ms =
            std::max(estimate.m_after_inference_ms, row.after_inference_ms);
    }
    return estimate;
}

// The figure of a plan whose pass did not call the processor (a live build's), as its row
// reports it: the engine's pass plus what the hooks take by `estimate`, in every time of the
// figure, with the two hook times and their source saying so. `measurement` is the caller's own
// copy: what the figure index holds for the model stays the engine's alone. Left as it is where
// there is nothing to add or nothing to add to: no estimate, no figure, or a figure that has
// its hook times (one an earlier prepare measured with them). Allocates nothing.
void add_hook_estimate(PlanMeasurement& measurement, const HookEstimate& estimate) noexcept {
    if (!estimate.m_known || measurement.m_source == PlanMeasurement::Source::None ||
        measurement.m_hook_source != ANIRA_HOOK_SOURCE_NONE) {
        return;
    }
    const double hooks_ms = estimate.m_before_inference_ms + estimate.m_after_inference_ms;
    anira::WarmupFigure& figure = measurement.m_figure.m_figure;
    figure.m_measured_ms += hooks_ms;
    figure.m_median_ms += hooks_ms;
    figure.m_fastest_ms += hooks_ms;
    // Every inference of every measured window length runs the hooks: each point takes them too.
    for (anira::MeasuredPoint* point :
         {&figure.m_points.m_low, &figure.m_points.m_mid, &figure.m_points.m_high}) {
        if (point->m_window != 0) { point->m_ms += hooks_ms; }
    }
    figure.m_before_inference_ms = estimate.m_before_inference_ms;
    figure.m_after_inference_ms = estimate.m_after_inference_ms;
    measurement.m_hook_source = ANIRA_HOOK_SOURCE_ESTIMATED;
}

// A claim on one key of the figure index for the length of one plan's pass: published with what
// the pass measured, abandoned when it does not get there (the pass threw), so that the next
// prepare of the key measures and nobody waits for it in vain.
class FigureClaim {
public:
    explicit FigureClaim(const anira::FigureKey& key) : m_key(key) {}
    ~FigureClaim() {
        if (m_claimed) { anira::Core::abandon_figure(m_key); }
    }
    FigureClaim(const FigureClaim&) = delete;
    FigureClaim& operator=(const FigureClaim&) = delete;
    FigureClaim(FigureClaim&&) = delete;
    FigureClaim& operator=(FigureClaim&&) = delete;

    // The figure another prepare stored meanwhile, or the claim (nothing: measure now).
    std::optional<anira::ModelFigure> take(anira_warmup_mode mode, uint32_t iterations) {
        std::optional<anira::ModelFigure> known =
            anira::Core::claim_figure(m_key, mode, iterations);
        m_claimed = !known.has_value();
        return known;
    }
    void publish(const anira::ModelFigure& figure) {
        anira::Core::publish_figure(m_key, figure);
        m_claimed = false;
    }

private:
    const anira::FigureKey& m_key;
    bool m_claimed = false;
};

// Whether the pipeline's processor fills an inference hook (before_inference, after_inference):
// what a plan's figure then includes, and what its key names.
bool fills_inference_hook(const anira::capi::ProcessorCarrier* processor) noexcept {
    return processor != nullptr && (processor->desc().before_inference != nullptr ||
                                    processor->desc().after_inference != nullptr);
}

// The key of one plan's figure (FigureKey): its model's record (a bytes model by the content hash
// of its bytes, never their address or owner, so the index keeps no model in memory), the
// registered engine's id where the row is a custom one (its registration under the 2.x catch-all
// id), and the identity of the processor's inference hooks: its id, else its registration, and
// nothing for a processor that fills neither hook. `record` is the plan's loaded model's record,
// or before anything loads its plan request's (a record without shared slots, which the core
// resolves nothing in, is the one its loaded model will have); `engine` is the plan's registered
// engine, null for a built-in one. Without `with_hooks` the processor's identity is left out:
// the key of the model as a pipeline without inference hooks runs it, which is what a pass that
// does not call the processor measures (an add's).
anira::FigureKey figure_key(const anira_handler& handler,
                            const anira::engine::Model& record,
                            const std::shared_ptr<const anira::capi::EngineCarrier>& engine,
                            bool with_hooks) {
    anira::FigureKey key;
    key.m_model = record;
    // A bytes model by its content (hash and size, the record's m_num_bytes), never by the
    // bytes' address or owner: two plugins that each borrow or copy the same model bytes are
    // one model, and a buffer reused for other bytes never matches.
    key.m_bytes_hash = key.m_model.m_bytes_hash;
    key.m_model.m_bytes = nullptr;
    key.m_model.m_bytes_owner.reset();
    if (engine != nullptr) {
        // The engine's id: every registration of one id shares the figure (identical plugins
        // report the same latency), as a processor's id does for its hooks. The 2.x catch-all
        // id names every 2.x custom backend, so those are told apart by their registration.
        key.m_engine_id = engine->id();
        if (engine->id() == anira::capi::k_v2_custom_engine) {
            key.m_carrier = engine;
            key.m_by_registration = true;
        }
    }
    const std::shared_ptr<anira::capi::ProcessorCarrier>& processor =
        handler.m_pipeline.m_processor;
    if (with_hooks && fills_inference_hook(processor.get())) {
        if (processor->desc().id != nullptr && processor->desc().id[0] != '\0') {
            key.m_hook_id = processor->desc().id;
        } else {
            key.m_hook_owner = processor;
            key.m_hooks_by_registration = true;
        }
    }
    return key;
}

// The key of the figure of a plan of a session: over its loaded model's record (`loaded`) and the
// registered engine its row names.
anira::FigureKey figure_key(const anira_handler& handler,
                            const anira::engine::Loaded& loaded,
                            const anira::capi::Plan& plan,
                            bool with_hooks = true) {
    const anira::capi::ModelEntry& row =
        handler.m_pipeline.m_variants[plan.m_variant].m_models[plan.m_row];
    return figure_key(handler,
                      loaded.model(),
                      registered_engine(handler.m_pipeline, row),
                      with_hooks);
}

// What known_figures() answers: what is known of each plan's inference time before any pass.
struct KnownFigures {
    /// One per plan, the key its pass publishes its figure under; none without a warm-up.
    std::vector<anira::FigureKey> m_keys;
    /// One per plan: the model's figure (Reused), or nothing where a pass has to measure the
    /// plan; the caller's pass writes what it measured into the same entry.
    std::vector<PlanMeasurement> m_measurements;
    /// Whether a pass runs: the contract warms up and a plan has no figure.
    bool m_pass = false;
};

// What is known of the inference time of each of `plans` before any pass; they are the plans
// of `session`, in its order (a plan's loaded model is its slot's). The model's figure comes
// first: the core's figure index (FigureKey) keeps what every pass measured for a model, under
// either budget kind, and a plan whose model has a figure at least as thorough as the
// contract's warm-up asks for reuses it and runs no pass. A contract without a warm-up neither
// measures nor reads the index (its plans stay UNMEASURED).
// `with_hooks` says whether the pass of `session` calls the pipeline's processor, and with it
// which key a plan's figure is stored and looked up under (figure_key). A prepare's pass does:
// the handler's own key. The pass of a live build does not (BuildSession), so what it measures
// is the model as a pipeline without inference hooks runs it. A processor that fills an
// inference hook makes the handler's own key another one: a figure an earlier prepare measured
// under it, hooks included, is the better answer and is asked for first. Which of the two keys
// answered is in the entry's hook source (hook_source_of): the hook times come with a figure of
// the handler's own key alone.
KnownFigures known_figures(const anira_handler& handler,
                           const anira::SessionElement& session,
                           const std::vector<anira::capi::Plan>& plans,
                           const anira::capi::HardContract& hard,
                           bool with_hooks) {
    KnownFigures known;
    known.m_measurements.resize(plans.size());
    if (!hard.warms_up()) { return known; }
    const bool own_key_first =
        !with_hooks && fills_inference_hook(handler.m_pipeline.m_processor.get());
    known.m_keys.reserve(plans.size());
    for (size_t plan = 0; plan < plans.size(); ++plan) {
        const anira::engine::Loaded& loaded = *session.m_plans[plan]->m_loaded;
        known.m_keys.push_back(figure_key(handler, loaded, plans[plan], with_hooks));
        std::optional<anira::ModelFigure> figure;
        anira_hook_source hook_source = ANIRA_HOOK_SOURCE_NONE;
        if (own_key_first) {
            const anira::FigureKey own_key = figure_key(handler, loaded, plans[plan]);
            figure = anira::Core::find_figure(own_key, hard.m_warmup, hard.m_warmup_iterations);
            hook_source = hook_source_of(own_key, /*reused=*/true);
        }
        if (!figure.has_value()) {
            figure = anira::Core::find_figure(known.m_keys.back(),
                                              hard.m_warmup,
                                              hard.m_warmup_iterations);
            hook_source = hook_source_of(known.m_keys.back(), /*reused=*/true);
        }
        if (figure.has_value()) {
            known.m_measurements[plan] = {.m_source = PlanMeasurement::Source::Reused,
                                          .m_hook_source = hook_source,
                                          .m_figure = *figure};
        } else {
            known.m_pass = true;
        }
    }
    return known;
}

// One plan's inference time for a contract that warms up, when the figure index had none for
// it: the pass through `manager`'s prepared session (Core::warm_up_plan, the plan under its
// index there), published as the model's figure under `key`. The key is claimed for the pass
// alone: a prepare of the same model on another thread waits for the figure instead of
// measuring twice, and when one stored it meanwhile that figure is the answer and no pass runs.
// A failed inference or one that never completes throws, and the claim goes back unpublished.
// The hook times of either answer are the key's (hook_source_of): the pass of a session whose
// runner has the processor timed them, and a key without the hooks has none.
PlanMeasurement measure_plan(anira::InferenceManager& manager,
                             uint32_t plan,
                             const anira::FigureKey& key,
                             const anira::capi::HardContract& hard) {
    FigureClaim claim(key);
    if (const std::optional<anira::ModelFigure> known =
            claim.take(hard.m_warmup, hard.m_warmup_iterations)) {
        return {.m_source = PlanMeasurement::Source::Reused,
                .m_hook_source = hook_source_of(key, /*reused=*/true),
                .m_figure = *known};
    }
    PlanMeasurement measurement{.m_source = PlanMeasurement::Source::Measured,
                                .m_hook_source = hook_source_of(key, /*reused=*/false),
                                .m_figure = {.m_figure = manager.warm_up_plan(plan),
                                             .m_mode = hard.m_warmup,
                                             .m_fixed_iterations = hard.m_warmup_iterations,
                                             .m_when = std::chrono::steady_clock::now()}};
    claim.publish(measurement.m_figure);
    return measurement;
}

// What a plan's row says of its inference time, from what is known of it: without a figure the
// real-time factor of the declared budget and no verdict; with one the figure, its hook times
// and their source, its real-time factor and its verdict, and under a MEASURED budget the
// figure as the plan's budget.
// `form` is the form of the stream, `parallel` the plan's parallel inferences (parallel_of). A
// hybrid verdict reads the pickup margin the row carries (append_plans wrote it); a worker's
// verdict is its load's, and an inline row's margin is 0.
void set_measurement(anira_plan_info& row,
                     const PlanMeasurement& measurement,
                     const anira::capi::Derived& form,
                     const anira::capi::HardContract& hard,
                     uint32_t parallel) noexcept {
    if (measurement.m_source == PlanMeasurement::Source::None) {
        set_real_time(row, nullptr, false, ANIRA_HOOK_SOURCE_NONE, form, hard, parallel);
        return;
    }
    const anira::WarmupFigure& figure = measurement.m_figure.m_figure;
    if (hard.m_budget == ANIRA_BUDGET_MEASURED) { row.budget_ms = figure.m_measured_ms; }
    set_real_time(row,
                  &figure,
                  measurement.m_source == PlanMeasurement::Source::Reused,
                  measurement.m_hook_source,
                  form,
                  hard,
                  parallel);
}

#ifdef ENABLE_LOGGING
const char* rt_verdict_word(uint32_t verdict) {
    switch (verdict) {
        case ANIRA_RT_COMFORTABLE: return "comfortable";
        case ANIRA_RT_MARGINAL: return "marginal";
        case ANIRA_RT_NOT_REALTIME: return "not real-time";
        default: return "unmeasured";
    }
}

// One plan's measurement as a record of the group anira.capi, the same after a prepare and
// after a live build: how the figure came about (a pass with its mode, its inferences and how
// it ended; the model's figure from an earlier prepare with its age; or no warm-up), the figure
// and its median, beside the median what the processor's two inference hooks took of it when
// the row has hook times (both are named when the processor fills either, and an added plan's
// are marked as the estimate they are; a row without them reads as it always did), the
// real-time factor of the plan's parallel inferences, its load, the pickup margin the row
// carries (counted once per call, it moves no load) and the verdict; for an inline
// plan the real-time factor, the mode and the inline load against the resolved driver ratio
// instead, which the verdict reads; for a hybrid plan the two loads its verdict reads (the load of
// its k parallel inferences and the driver thread's share against the driver ratio,
// hybrid_verdict_of) beside the mode, the largest delay of a call's batch in calls
// (LatencyCalculator::hybrid_delay, the pickup margin the row carries once per call) and the inline
// load, what the driver thread takes when no inference thread is free. Info, and Warning for a
// marginal or not real-time plan, so that a default run (log level Warning) shows the problem
// without reading the report. `subject` names the entry and the plan in front of the record,
// `info` is the plan's row, `measurement` what its entry knows of the plan, `pass_ran` says where
// a pass of that entry runs, and `form` and `hard` are the handler's form and resolved Hard half
// (the inline load's host blocks).
void log_plan_measurement(const std::string& subject,
                          const anira_plan_info& info,
                          const PlanMeasurement& measurement,
                          const char* pass_ran,
                          const anira::capi::Derived& form,
                          const anira::capi::HardContract& hard) {
    // Per execution: the load the headroom is of, whether the host's callback decides the
    // verdict (it, not the stream, is what overruns) and the figure the verdict reads.
    double load = 0.0;
    bool callback_decides = false;
    std::array<char, 320> factor{};
    // The plan's estimate of each window's time (D34), what its loads read.
    const anira::TimeEstimate times = estimate_of(info);
    switch (hard.m_execution) {
        case ANIRA_EXECUTION_INLINE:
            // The inline load against the driver ratio, which the host's callback carries.
            load = inline_load_of(times, form, hard);
            callback_decides = true;
            static_cast<void>(std::snprintf(factor.data(),
                                            factor.size(),
                                            "real-time factor %.2f, execution inline (inline load "
                                            "%.2f against the driver ratio %.2f)",
                                            info.rt_factor,
                                            load,
                                            hard.m_driver_ratio));
            break;
        case ANIRA_EXECUTION_HYBRID: {
            // The larger of the load of the plan's parallel inferences and the driver thread's
            // share; the share decides where its verdict is not better than the inferences'. Both
            // of the time the real-time factor is of, the share with the pickup once per call.
            const double worker_load = info.rt_factor / static_cast<double>(info.rt_parallel);
            const double driver_share =
                anira::LatencyCalculator::hybrid_driver_share(form,
                                                              hard,
                                                              info.rt_parallel,
                                                              times,
                                                              info.pickup_margin_ms);
            load = std::max(worker_load, driver_share);
            callback_decides = verdict_rank(inline_verdict_of(driver_share, hard.m_driver_ratio)) >=
                               verdict_rank(rt_verdict_of(info.rt_factor, info.rt_parallel));
            static_cast<void>(std::snprintf(
                factor.data(),
                factor.size(),
                "real-time factor %.2f of %u parallel inferences, execution hybrid (load %.2f; "
                "the driver thread's share %.2f against the driver ratio %.2f; a call's batch "
                "collected up to %lld calls later, pickup margin %.3f ms, counted once per call; "
                "inline load %.2f, the driver thread alone)",
                info.rt_factor,
                info.rt_parallel,
                worker_load,
                driver_share,
                hard.m_driver_ratio,
                static_cast<long long>(
                    anira::LatencyCalculator::hybrid_delay(form,
                                                           hard,
                                                           info.rt_parallel,
                                                           times,
                                                           info.pickup_margin_ms)),
                info.pickup_margin_ms,
                inline_load_of(times, form, hard)));
            break;
        }
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER:
            // The load of the plan's parallel inferences, which the stream carries, and the
            // pickup margin the latency counts once per call, as hybrid's record names it.
            load = info.rt_factor / static_cast<double>(info.rt_parallel);
            static_cast<void>(
                std::snprintf(factor.data(),
                              factor.size(),
                              "real-time factor %.2f of %u %s (load %.2f; pickup margin "
                              "%.3f ms, counted once per call)",
                              info.rt_factor,
                              info.rt_parallel,
                              info.rt_parallel == 1 ? "parallel inference" : "parallel inferences",
                              load,
                              info.pickup_margin_ms));
            break;
    }
    if (info.rt_verdict == ANIRA_RT_UNMEASURED) {
        ANIRA_LOG_INFO(anira::log_group::k_capi,
                       "%s: no warm-up; %s from the explicit budget %.3f ms: unmeasured",
                       subject.c_str(),
                       factor.data(),
                       info.budget_ms);
        return;
    }
    const bool reused = info.warmup_outcome == ANIRA_WARMUP_OUTCOME_REUSED;
    // How the measurement ended: this pass's, or the stored one's for a reused figure.
    const anira_warmup_outcome stored = measurement.m_figure.m_figure.m_outcome;
    const bool fixed = stored == ANIRA_WARMUP_OUTCOME_FIXED;
    const char* ended = stored == ANIRA_WARMUP_OUTCOME_CAPPED ? ", capped"
                        : fixed                               ? ""
                                                              : ", stable";
    const int headroom = static_cast<int>(std::lround(std::max(0.0, 1.0 - load) * 100.0));
    std::string verdict = rt_verdict_word(info.rt_verdict);
    if (info.rt_verdict == ANIRA_RT_COMFORTABLE) {
        verdict += " (" + std::to_string(headroom) + " % headroom)";
    } else if (info.rt_verdict == ANIRA_RT_MARGINAL) {
        verdict += " (" + std::to_string(headroom) + " % headroom); " +
                   (callback_decides ? "the host's callback may overrun under load"
                                     : "the stream may miss blocks under load");
    } else {
        verdict = callback_decides ? "NOT real-time on this machine; the host's callback will "
                                     "overrun, which no miss policy fills"
                                   : "NOT real-time on this machine; the stream will miss blocks, "
                                     "which on_miss fills";
    }
    std::array<char, 128> hooks{};
    if (info.hook_source != ANIRA_HOOK_SOURCE_NONE) {
        static_cast<void>(std::snprintf(hooks.data(),
                                        hooks.size(),
                                        "; before_inference %.3f ms, after_inference %.3f ms%s",
                                        info.before_inference_ms,
                                        info.after_inference_ms,
                                        info.hook_source == ANIRA_HOOK_SOURCE_ESTIMATED
                                            ? ", estimated from the last prepare"
                                            : ""));
    }
    // As long as the synchronous logger takes (1023 characters): an added hybrid plan's record
    // with hook times and a long subject passes 512.
    std::array<char, 1024> line{};
    if (reused) {
        const auto age = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - measurement.m_figure.m_when);
        static_cast<void>(std::snprintf(line.data(),
                                        line.size(),
                                        "%s: the model's figure from an earlier prepare (%u "
                                        "inferences%s, %lld s ago): %.3f ms (median %.3f ms%s); "
                                        "%s: %s",
                                        subject.c_str(),
                                        info.warmup_iterations,
                                        ended,
                                        static_cast<long long>(age.count()),
                                        info.measured_ms,
                                        info.median_ms,
                                        hooks.data(),
                                        factor.data(),
                                        verdict.c_str()));
    } else {
        static_cast<void>(std::snprintf(line.data(),
                                        line.size(),
                                        "%s: warm-up %s, %u inferences%s; measured %.3f ms "
                                        "(median %.3f ms%s) %s; %s: %s",
                                        subject.c_str(),
                                        fixed ? "fixed" : "until_stable",
                                        info.warmup_iterations,
                                        ended,
                                        info.measured_ms,
                                        info.median_ms,
                                        hooks.data(),
                                        pass_ran,
                                        factor.data(),
                                        verdict.c_str()));
    }
    if (info.rt_verdict == ANIRA_RT_MARGINAL || info.rt_verdict == ANIRA_RT_NOT_REALTIME) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi, "%s", line.data());
    } else {
        ANIRA_LOG_INFO(anira::log_group::k_capi, "%s", line.data());
    }
}

// The Info record of the estimate a plan's figures read where the calls vary in length (D34),
// one per plan, behind its measurement's record: which estimate it is and why, from the row's
// points (estimate_of). "estimate: line" through the two ends, with where the middle point lay
// (on or below the line, or above it within the warm-up's tolerance; none without a legal window
// between the ends); "estimate: curve, the middle point lay x ms above the line" beyond the
// tolerance; without a measurement the budget for every window. `subject` names the entry and the
// plan.
void log_plan_estimate(const std::string& subject, const anira_plan_info& info) {
    if (info.rt_verdict == ANIRA_RT_UNMEASURED) {
        ANIRA_LOG_INFO(anira::log_group::k_capi,
                       "%s: estimate: the explicit budget %.3f ms for every window, without a "
                       "measurement",
                       subject.c_str(),
                       info.budget_ms);
        return;
    }
    const anira::TimeEstimate times = estimate_of(info);
    const anira::MeasuredPoints& points = times.points();
    const auto window = [](const anira::MeasuredPoint& point) {
        return static_cast<long long>(point.m_window);
    };
    const double tolerance = anira::TimeEstimate::tolerance(points.m_mid.m_ms);
    std::array<char, 512> line{};
    if (times.is_curve()) {
        static_cast<void>(std::snprintf(line.data(),
                                        line.size(),
                                        "%s: estimate: curve, the middle point lay %.3f ms above "
                                        "the line, beyond the warm-up's tolerance of %.3f ms: the "
                                        "parabola through the windows %lld, %lld and %lld (%.3f, "
                                        "%.3f and %.3f ms), only between the two ends",
                                        subject.c_str(),
                                        times.middle_above_line(),
                                        tolerance,
                                        window(points.m_low),
                                        window(points.m_mid),
                                        window(points.m_high),
                                        points.m_low.m_ms,
                                        points.m_mid.m_ms,
                                        points.m_high.m_ms));
    } else {
        std::array<char, 192> middle{};
        if (points.m_mid.m_window == 0) {
            static_cast<void>(
                std::snprintf(middle.data(), middle.size(), "no legal window between them"));
        } else if (times.middle_above_line() > 0.0) {
            static_cast<void>(std::snprintf(middle.data(),
                                            middle.size(),
                                            "the middle point (window %lld, %.3f ms) %.3f ms above "
                                            "it, within the warm-up's tolerance of %.3f ms",
                                            window(points.m_mid),
                                            points.m_mid.m_ms,
                                            times.middle_above_line(),
                                            tolerance));
        } else {
            static_cast<void>(std::snprintf(middle.data(),
                                            middle.size(),
                                            "the middle point (window %lld, %.3f ms) on or below "
                                            "it",
                                            window(points.m_mid),
                                            points.m_mid.m_ms));
        }
        static_cast<void>(std::snprintf(line.data(),
                                        line.size(),
                                        "%s: estimate: line through the windows %lld and %lld "
                                        "(%.3f and %.3f ms), %s",
                                        subject.c_str(),
                                        window(points.m_low),
                                        window(points.m_high),
                                        points.m_low.m_ms,
                                        points.m_high.m_ms,
                                        middle.data()));
    }
    ANIRA_LOG_INFO(anira::log_group::k_capi, "%s", line.data());
}
#endif

// What prepare measured, as records of the group anira.capi, after the session's final sizing
// and before the report's records. One per plan (log_plan_measurement), `measurements` holding
// one entry per plan of the report; a pass that did not settle and an explicit budget below the
// plan's measurement are a Warning each. Then one record for the session: its budget (the
// slowest plan's under MEASURED, where the calls vary in length the estimate covering every
// plan's), its pickup margin (HardStream::m_pickup_margin_ms, counted
// once per call), the worst verdict, the latency of every Streamed output and the entries;
// Warning when the inference threads cannot keep up with the budget the session is sized for (one
// host block's burst, so the stream misses blocks). An inline session is sized for no inference
// time and no pickup: its record names the execution, the resolved driver ratio and the largest
// inline load of its plans instead of a budget, and a plan above an explicit budget only says so
// in its verdict. A hybrid session is sized as a worker's: its record is a worker's with the
// execution, the resolved driver ratio, its k parallel inferences and the largest delay of a
// call's batch in calls in front.
void log_measurement([[maybe_unused]] const anira_handler& handler,
                     [[maybe_unused]] const std::vector<PlanMeasurement>& measurements) {
#ifdef ENABLE_LOGGING
    const anira::capi::HardContract& hard = *handler.m_contract.hard();
    const bool measured = hard.m_budget == ANIRA_BUDGET_MEASURED;
    // Where the pass ran: on the preparing thread for a session on the driver thread (inline and
    // hybrid), on the inference threads for worker.
    const bool on_driver_thread = anira::capi::runs_on_driver_thread(hard.m_execution);
    const anira::SessionElement& session = handler.m_manager->session();
    const anira_plan_report& report = *handler.m_reports.back();
    // Where the calls vary in length every plan's figures read an estimate per window (D34).
    const bool calls_vary = anira::capi::call_anchor_hops(handler.m_derived, hard).varies();
    uint32_t worst = ANIRA_RT_UNMEASURED;
    for (uint32_t i = 0; i < report.m_plans.size(); ++i) {
        const anira_plan_info& info = report.m_plans[i];
        if (verdict_rank(static_cast<anira_rt_verdict>(info.rt_verdict)) >
            verdict_rank(static_cast<anira_rt_verdict>(worst))) {
            worst = info.rt_verdict;
        }
        const std::string engine =
            anira::capi::engine_label(static_cast<anira_engine>(info.engine),
                                      info.engine_id != nullptr ? info.engine_id : "");
        const std::string provider =
            anira::capi::provider_label(static_cast<anira_provider>(info.provider),
                                        info.provider_id != nullptr ? info.provider_id : "");
        std::string subject = "anira_handler_prepare: plan ";
        subject += std::to_string(i);
        subject += " (";
        subject += engine;
        subject += ", ";
        subject += provider;
        subject += ")";
        log_plan_measurement(
            subject,
            info,
            measurements[i],
            on_driver_thread ? "on the preparing thread" : "on the inference threads",
            handler.m_derived,
            hard);
        if (calls_vary) { log_plan_estimate(subject, info); }
        if (info.rt_verdict == ANIRA_RT_UNMEASURED) { continue; }
        // A pass that did not settle said so at the prepare that ran it; a reuse does not. Where
        // the calls vary in length one of the measured lengths' passes did not (their inferences
        // together), the times the largest window's.
        if (info.warmup_outcome == ANIRA_WARMUP_OUTCOME_CAPPED) {
            ANIRA_LOG_WARNING(
                anira::log_group::k_capi,
                "%s: the warm-up did not settle in %u inferences (%sthe last four "
                "%.3f-%.3f ms); %s their maximum, %.3f ms",
                subject.c_str(),
                info.warmup_iterations,
                calls_vary ? "over the measured window lengths; the largest window's: " : "",
                measurements[i].m_figure.m_figure.m_fastest_ms,
                info.measured_ms,
                measured ? "the budget is" : "the measurement is",
                info.measured_ms);
        }
        // An inline session is sized for no inference time: its verdict says what fits. The
        // slowest window's estimate where the calls vary in length.
        if (const double slowest_ms = estimate_of(info).peak();
            anira::capi::uses_inference_threads(hard.m_execution) && !measured &&
            slowest_ms > info.budget_ms) {
            ANIRA_LOG_WARNING(anira::log_group::k_capi,
                              "%s: measured %.3f ms per inference, above the explicit budget "
                              "%.3f ms; the latency is sized for %.3f ms",
                              subject.c_str(),
                              slowest_ms,
                              info.budget_ms,
                              info.budget_ms);
        }
    }
    std::string latency;
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (session.output_hop(i) == 0) { continue; }
        latency +=
            (latency.empty() ? "" : ", ") + std::to_string(session.hard_stream().m_latency[i]);
    }
    // Under a measured budget the session runs the slowest plan's figure, or where the calls vary
    // in length the peak of an estimate at or above every plan's at each window, which may lie
    // above every plan's own.
    const std::string plan_count =
        std::to_string(report.m_plans.size()) + (report.m_plans.size() == 1 ? " plan" : " plans");
    const std::string budget = !measured    ? std::string("explicit")
                               : calls_vary ? "measured (the peak of an estimate covering " +
                                                  plan_count + " at each window)"
                                            : "measured (the slowest of " + plan_count + ")";
    // A hybrid session is sized as a worker's, for its k parallel inferences: its record is a
    // worker's, the execution, the resolved ratio and the largest delay of a call's batch first.
    // Both name the pickup margin beside the budget, the delay of a job's start they are sized for
    // once per call.
    std::string mode;
    switch (hard.m_execution) {
        case ANIRA_EXECUTION_INLINE: {
            double worst_inline_load = 0.0;
            for (const anira_plan_info& info : report.m_plans) {
                worst_inline_load =
                    std::max(worst_inline_load,
                             inline_load_of(estimate_of(info), handler.m_derived, hard));
            }
            ANIRA_LOG_INFO(anira::log_group::k_capi,
                           "anira_handler_prepare: execution inline, driver ratio %.2f, inline "
                           "load %.2f at most, budget %s: %s; latency %s samples, %u entries",
                           hard.m_driver_ratio,
                           worst_inline_load,
                           budget.c_str(),
                           rt_verdict_word(worst),
                           latency.c_str(),
                           handler.m_num_entries.load(std::memory_order_relaxed));
            return;
        }
        case ANIRA_EXECUTION_HYBRID: {
            std::array<char, 224> words{};
            static_cast<void>(std::snprintf(
                words.data(),
                words.size(),
                "execution hybrid, driver ratio %.2f, %u parallel inferences, a call's batch "
                "collected up to %lld calls later, ",
                hard.m_driver_ratio,
                session.m_num_instances,
                static_cast<long long>(anira::LatencyCalculator::hybrid_delay(
                    handler.m_derived,
                    hard,
                    session.m_num_instances,
                    session.hard_stream().m_budget,
                    session.hard_stream().m_pickup_margin_ms))));
            mode = words.data();
            break;
        }
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER: break;
    }
    // The hop periods of the budget the session is sized for: the calculator's feasibility. The
    // pickup margin delays a job's start and costs no throughput.
    const double kappa =
        anira::LatencyCalculator::hop_periods(handler.m_derived,
                                              hard,
                                              session.hard_stream().m_budget.peak());
    if (kappa >= static_cast<double>(std::max<uint32_t>(session.m_num_instances, 1))) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "anira_handler_prepare: %sbudget %.3f ms, %s, pickup margin %.3f ms, "
                          "counted once per call: %s; the inference threads cannot keep up (every "
                          "hop brings "
                          "%.2f hop periods of inference for %u parallel inference%s): latency "
                          "%s samples and %u entries are sized for one host block's burst, and "
                          "the stream will miss blocks",
                          mode.c_str(),
                          session.hard_stream().m_budget.peak(),
                          budget.c_str(),
                          session.hard_stream().m_pickup_margin_ms,
                          rt_verdict_word(worst),
                          kappa,
                          session.m_num_instances,
                          session.m_num_instances == 1 ? "" : "s",
                          latency.c_str(),
                          handler.m_num_entries.load(std::memory_order_relaxed));
        return;
    }
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_prepare: %sbudget %.3f ms, %s, pickup margin %.3f ms, counted "
                   "once per call: %s; latency %s samples, %u entries",
                   mode.c_str(),
                   session.hard_stream().m_budget.peak(),
                   budget.c_str(),
                   session.hard_stream().m_pickup_margin_ms,
                   rt_verdict_word(worst),
                   latency.c_str(),
                   handler.m_num_entries.load(std::memory_order_relaxed));
#endif
}

// The ports of a form, one per tensor of either list of `model` (every variant of a stage has
// the same lists), set in two port vectors made with those counts (capi::Ports never resizes):
// the arm by the spec's role, over `derived`, the model's derivation. A stream port, what
// every port starts as, gets its fields at a session's prepare. A static port holds its zeroed
// value in the spec's shape and dtype, built in place (an atomic does not move). A State input
// holds the state's two buffers, which the processor runner binds the pair's model tensors to
// and flips on the inference thread, and a State output names the input it feeds: the two
// halves of a declared pair name each other (validate resolved the pairs), and the capture
// reaches the input's value through the output's partner. A Buffer tensor is a per-job payload
// of the Async contract, and prepare refuses it under a Hard one (check_buffer_specs), so its
// port holds nothing. What anira_handler_create builds the handler's ports with, and a live
// build the ports of its own session, beside the handler's.
void build_ports(const anira_model_config& model,
                 const anira::capi::Derived& derived,
                 anira::capi::Ports& inputs,
                 anira::capi::Ports& outputs) {
    const auto build_side = [](const std::vector<anira_tensor_spec>& specs,
                               const std::vector<anira::capi::DerivedSpec>& rows,
                               bool is_input,
                               anira::capi::Ports& side) {
        for (size_t i = 0; i < specs.size(); ++i) {  // stream ports until here
            switch (specs[i].m_role) {
                case ANIRA_ROLE_STATIC:
                    if (is_input) {
                        side[i].emplace<anira::capi::StaticPort>(
                            std::in_place_type<anira::capi::StaticInputSlot>,
                            rows[i].m_dims,
                            specs[i].m_dtype);
                    } else {
                        side[i].emplace<anira::capi::StaticPort>(
                            std::in_place_type<anira::capi::StaticOutputSlot>,
                            rows[i].m_dims,
                            specs[i].m_dtype);
                    }
                    break;
                case ANIRA_ROLE_STATE:
                    if (is_input) {
                        side[i].emplace<anira::capi::StatePort>(rows[i].m_dims, specs[i].m_dtype);
                    } else {
                        side[i].emplace<anira::capi::StatePort>();
                    }
                    break;
                case ANIRA_ROLE_BUFFER: side[i].emplace<anira::capi::BufferPort>(); break;
                default: break;  // ANIRA_ROLE_STREAMED
            }
        }
    };
    build_side(model.m_inputs, derived.m_inputs, /*is_input=*/true, inputs);
    build_side(model.m_outputs, derived.m_outputs, /*is_input=*/false, outputs);
    for (const anira::capi::StateLink& link : anira::capi::state_links(model)) {
        auto* input = std::get_if<anira::capi::StatePort>(&inputs[link.m_input]);
        auto* output = std::get_if<anira::capi::StatePort>(&outputs[link.m_output]);
        if (input != nullptr) { input->m_partner = static_cast<uint32_t>(link.m_output); }
        if (output != nullptr) { output->m_partner = static_cast<uint32_t>(link.m_input); }
    }
}

// One empty tensor per slot of a side: rank 2, shape {channels, 0}, the slot's dtype, host
// memory, no pointer. The channel count and the dtype are the stream port's; a slot without a
// host block has 1 channel and the spec's dtype (a static port) or the resolved ring dtype of
// its position (`ring_dtypes`, float32 where the contract names none).
std::vector<anira_tensor> empty_tensors(const anira::capi::Ports& ports,
                                        const std::vector<anira_dtype>& ring_dtypes) {
    std::vector<anira_tensor> tensors(ports.size());
    for (size_t i = 0; i < ports.size(); ++i) {
        uint32_t channels = 1;
        anira_dtype dtype = ring_dtypes[i];
        if (const auto* stream = std::get_if<anira::capi::StreamPort>(&ports[i])) {
            channels = stream->m_channels;
            dtype = stream->m_ring_dtype;
        } else if (const auto* fixed = std::get_if<anira::capi::StaticPort>(&ports[i])) {
            dtype = fixed->layout().dtype();
        }
        const std::array<int64_t, 2> shape{static_cast<int64_t>(channels), 0};
        anira_tensor_init_host(&tensors[i], nullptr, dtype, 2, shape.data());
    }
    return tensors;
}

// The anchor hops the calls of a session run (HardStream::m_call_hops; none without a Hard stream).
anira::capi::CallAnchorHops call_hops_of(const anira::SessionElement& session) noexcept {
    return session.has_hard_stream() ? session.hard_stream().m_call_hops
                                     : anira::capi::CallAnchorHops{};
}

// The template of the model end of every slot of one side, for the processor's prepare record: the
// spec's dtype and the extents the validator derived (what anira_processor_input_tensor fills at
// run time, over the struct's memory), a Streamed slot's Time extent at the largest window a call
// runs where the calls vary (D22, `calls`: the session's chunks are built for it), all-zero
// strides, the slot's declared host domain, no memory. State slots included: one template per
// tensor of the list.
std::vector<anira_tensor> model_end_templates(const std::vector<anira::capi::DerivedSpec>& derived,
                                              const std::vector<anira_tensor_spec>& specs,
                                              const std::vector<anira_domain>& domains,
                                              const anira::capi::CallAnchorHops& calls) {
    std::vector<anira_tensor> templates(specs.size());
    for (size_t slot = 0; slot < specs.size(); ++slot) {
        const bool has_shape = slot < derived.size();
        const uint32_t ndim = has_shape ? static_cast<uint32_t>(derived[slot].m_dims.size()) : 0U;
        const int64_t* extents = has_shape ? derived[slot].m_dims.data() : nullptr;
        anira_tensor_init_host(&templates[slot], nullptr, specs[slot].m_dtype, ndim, extents);
        if (const std::optional<size_t> time =
                has_shape ? calls.varying_time_axis(derived[slot]) : std::nullopt) {
            templates[slot].shape[*time] =
                anira::capi::window_at_anchor_hop(derived[slot], calls.m_largest);
        }
        if (slot < domains.size()) {
            templates[slot].domain = static_cast<uint32_t>(domains[slot]);
        }
    }
    return templates;
}

// The canonical names of one side in slot order, pointing into the handler's model copy, which
// outlives the call.
std::vector<const char*> canonical_names(const std::vector<anira_tensor_spec>& specs) {
    std::vector<const char*> names;
    names.reserve(specs.size());
    for (const anira_tensor_spec& spec : specs) { names.push_back(spec.m_name.c_str()); }
    return names;
}

// The shared prepare record (anira/abi/lifecycle.h) with what its pointers name: the handler,
// a plan report, the entry count the handler's getter answers, a template of the model end of
// every slot (the form's extents, the model's dtypes, the declared host domains), the
// canonical names and the flags (ANIRA_PREPARE_EXCLUSIVE for a stateful form,
// ANIRA_PREPARE_OWN_EXECUTOR where `session` runs on an executor of its own, and what the
// caller adds: ANIRA_PREPARE_LIVE). The same for every registered engine of a plan table and
// for the processor, valid while this object lives. `model` is a variant of the handler's
// pipeline copy, whose names the record points at; every variant has the same.
struct PrepareRecord {
    PrepareRecord(anira_handler& handler,
                  const anira_model_config& model,
                  const anira::capi::Derived& form,
                  const anira::SessionElement& session,
                  const anira::capi::HostDomains& host_domains,
                  const anira_plan_report& report,
                  uint32_t flags)
        : m_input_templates(model_end_templates(form.m_inputs,
                                                model.m_inputs,
                                                host_domains.m_inputs,
                                                call_hops_of(session)))
        , m_output_templates(model_end_templates(form.m_outputs,
                                                 model.m_outputs,
                                                 host_domains.m_outputs,
                                                 call_hops_of(session)))
        , m_input_names(canonical_names(model.m_inputs))
        , m_output_names(canonical_names(model.m_outputs)) {
        m_info.num_entries = handler.m_num_entries.load(std::memory_order_relaxed);
        m_info.handler = &handler;
        m_info.report = &report;
        m_info.inputs = m_input_templates.data();
        m_info.outputs = m_output_templates.data();
        m_info.input_names = m_input_names.data();
        m_info.output_names = m_output_names.data();
        m_info.num_inputs = static_cast<uint32_t>(m_input_templates.size());
        m_info.num_outputs = static_cast<uint32_t>(m_output_templates.size());
        m_info.flags = (form.m_stateful ? ANIRA_PREPARE_EXCLUSIVE : 0U) |
                       (session.own_executor() ? ANIRA_PREPARE_OWN_EXECUTOR : 0U) | flags;
    }
    ~PrepareRecord() = default;
    // The record names the arrays beside it.
    PrepareRecord(const PrepareRecord&) = delete;
    PrepareRecord& operator=(const PrepareRecord&) = delete;
    PrepareRecord(PrepareRecord&&) = delete;
    PrepareRecord& operator=(PrepareRecord&&) = delete;

    std::vector<anira_tensor> m_input_templates;
    std::vector<anira_tensor> m_output_templates;
    std::vector<const char*> m_input_names;
    std::vector<const char*> m_output_names;
    anira_prepare_info m_info = ANIRA_PREPARE_INFO_INIT;
};

// Every registered engine's plan of a session gets the session's prepared handle (the core
// made the other plans' at the session's create): the engine's prepare, on this thread, with
// the record, whose ANIRA_PREPARE_OWN_EXECUTOR the handle's views follow (what the engine
// builds is what the record told it). A plan that has its handle keeps it. Throws StatusError
// naming the engine for a refused prepare; the handles made so far stay in their slots, which
// give them back with the session.
// The processor's init (anira_processor_desc::init), once per registration
// (ProcessorCarrier::ensure_init), with the facts of the core in effect: the level, the thread
// groups as the prepare leaves them (the group that runs the handler's class of work,
// `work_class`, grown), the handler's context. A refusal throws, naming the phase.
void init_processor(const anira_handler& handler,
                    const anira::capi::ProcessorCarrier& processor,
                    uint32_t work_class) {
    const anira::scheduler::GroupSizes groups =
        anira::Core::prospective_group_sizes(handler.m_context->m_config, work_class);
    anira_init_info init = ANIRA_INIT_INFO_INIT;
    init.log_level = static_cast<uint32_t>(anira::get_log_level());
    init.realtime_threads = groups.m_realtime;
    init.normal_threads = groups.m_normal;
    init.context = handler.m_context;
    const anira_status status = processor.ensure_init(init);
    if (status != ANIRA_OK) {
        throw StatusError(status,
                          std::string("the processor refused ") +
                              anira::capi::phase_word(ANIRA_PHASE_INIT) + ": it returned " +
                              std::to_string(static_cast<int>(status)) + " (" +
                              anira_status_string(status) + ")");
    }
}

void prepare_registered_plans(anira::SessionElement& session, const anira_prepare_info& info);

// The user code of a prepare, in this order, with the record: every registered engine's plan
// gets the session's prepared handle (prepare_registered_plans), then the processor's prepare
// function, when it has one. What the processor hands back is the handler's from here (every
// phase call and the reset receive it beside user_data, and the unprepare gets it back once, when
// the session is released). A refusal throws, and the caller unprepares the handler; the
// processor's unprepare is not owed for a refused prepare.
void prepare_user_code(anira_handler& handler,
                       anira::SessionElement& session,
                       const anira_prepare_info& info,
                       const anira::capi::ProcessorCarrier* processor,
                       anira::capi::ProcessorRunner& runner) {
    prepare_registered_plans(session, info);
    if (processor == nullptr || processor->desc().prepare == nullptr) { return; }
    const anira_processor_desc& desc = processor->desc();
    void* processor_prepared = nullptr;
    const anira_status status = desc.prepare(&info, desc.user_data, &processor_prepared);
    if (status != ANIRA_OK) {
        throw StatusError(status,
                          std::string("the processor refused ") +
                              anira::capi::phase_word(ANIRA_PHASE_PREPARE) + ": it returned " +
                              std::to_string(static_cast<int>(status)) + " (" +
                              anira_status_string(status) + ")");
    }
    handler.m_processor_prepared = processor_prepared;
    handler.m_processor_unprepare_owed = true;
    runner.set_prepared(processor_prepared);
}

void prepare_registered_plans(anira::SessionElement& session, const anira_prepare_info& info) {
    for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : session.m_plans) {
        if (slot == nullptr || !slot->m_registered || slot->m_prepared != nullptr) { continue; }
        slot->m_prepared = slot->m_loaded->prepare(anira::engine::PrepareRequest{
            .m_exclusive = session.stateful(),
            .m_own_executor = (info.flags & ANIRA_PREPARE_OWN_EXECUTOR) != 0U,
            .m_info = &info});
    }
}

// ==== ANIRA_EXECUTION_AUTO: the execution a prepare builds in ===================================

// A contract snapshot's Hard half resolved for a build in `execution` (WORKER or INLINE): the
// execution, and the driver ratio as it resolves under it (resolved_driver_ratio: the host's
// share as it is, ANIRA_DRIVER_RATIO_AUTO 0 under worker and 0.5 under inline). The execution the
// host asked for stays beside it (HardContract::m_requested_execution). Once per snapshot.
void resolve_execution(anira_contract& snapshot, anira_execution execution) noexcept {
    anira::capi::HardContract& hard = *snapshot.hard();
    hard.m_requested_execution = hard.m_execution;
    hard.m_execution = execution;
    hard.m_driver_ratio = anira::capi::resolved_driver_ratio(hard.m_driver_ratio, execution);
}

// What a prepare builds its handler in (choose_execution): WORKER or INLINE, and whether the
// inline build is ANIRA_EXECUTION_AUTO's, which stands only where every plan's figure fits
// (build_handler).
struct ExecutionChoice {
    anira_execution m_execution = ANIRA_EXECUTION_WORKER;
    bool m_auto_inline = false;
};

// The Info record of the scheduling class and value a prepare resolved (D15): one per prepare,
// naming the pair the handler runs with and whether the contract set it or AUTO resolved it.
void log_scheduling([[maybe_unused]] anira::capi::Scheduling asked,
                    [[maybe_unused]] anira::capi::Scheduling resolved) {
    // A resolved class is never AUTO, so its value has a word.
    [[maybe_unused]] const char* const value_word =
        anira::capi::scheduling_value_word(resolved.m_policy);
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_prepare: scheduling %s, %s %d (%s)",
                   anira::capi::scheduling_word(resolved.m_policy),
                   value_word != nullptr ? value_word : "value",
                   static_cast<int>(resolved.m_value),
                   asked.m_policy == ANIRA_SCHEDULING_AUTO ? "auto resolves the contract to it"
                                                           : "as the contract sets it");
}

// The Info record of what ANIRA_EXECUTION_AUTO resolved to, and why (D14): one per prepare. When
// auto's inline build did not stand, the record is worker's, and its reason names the plan whose
// inline pass's figure did not fit and says the handler was built again as worker.
void log_auto_execution([[maybe_unused]] anira_execution execution,
                        [[maybe_unused]] const std::string& why) {
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_prepare: execution auto resolves to %s: %s",
                   anira::capi::execution_word(execution),
                   why.c_str());
}

// A plan named by its key before it is built, for a record or a refusal (auto's records, the
// refusal of an inline plan on a JavaScript engine): its entry, its variant in a pipeline of
// several, and its backend (`key`, the plan of `variant`'s derivation), the words the plan
// report's row carries. Never a dense index: before the build the edge cost may still drop a plan
// (it is checked on the loaded models), and an index would then name another row of the report.
std::string plan_key_label(const anira_handler& handler,
                           size_t variant,
                           const anira::capi::PlanKey& key) {
    const anira::capi::ModelEntry& entry =
        handler.m_pipeline.m_variants[variant].m_models[key.m_row];
    std::string label = "models[" + std::to_string(key.m_row) + "]";
    if (handler.m_pipeline.m_variants.size() > 1) {
        label += " of variants[" + std::to_string(variant) + "]";
    }
    return label + " on " +
           anira::capi::backend_label(entry.m_engine,
                                      entry.m_engine_id,
                                      key.m_provider,
                                      key.m_provider_id);
}

// The figure auto judged a plan by, in words: the explicit budget of a contract without a
// warm-up, the model's figure an earlier prepare measured, or what the inline build's pass
// measured.
const char* figure_words(PlanMeasurement::Source source) noexcept {
    switch (source) {
        case PlanMeasurement::Source::Reused: return "the model's figure";
        case PlanMeasurement::Source::Measured: return "the inline pass's figure";
        default: return "the explicit budget";
    }
}

// What auto finds for one plan whose inference at each window takes `times` (D34, estimate_of; the
// hooks included; `figure` says where the time comes from, figure_words): its inline load under
// the Hard half inline resolves
// (`inline_hard`, over the stream's form `form`), whether it fits the driver ratio
// (inline_load_fits), and where it does not, why, in words naming the plan (`plan`).
struct AutoLoad {
    double m_load = 0.0;
    bool m_fits = true;
    std::string m_misfit;  ///< why the load does not fit; empty where it does
};

AutoLoad auto_load_of(const std::string& plan,
                      const anira::TimeEstimate& times,
                      const char* figure,
                      const anira::capi::Derived& form,
                      const anira::capi::HardContract& inline_hard) {
    AutoLoad found;
    found.m_load = inline_load_of(times, form, inline_hard);
    found.m_fits = inline_load_fits(found.m_load, inline_hard.m_driver_ratio);
    if (!found.m_fits) {
        // One figure, or where the calls vary in length the estimate at the two ends.
        const anira::MeasuredPoints& points = times.points();
        std::array<char, 96> time{};
        if (times.spans_windows()) {
            static_cast<void>(std::snprintf(time.data(),
                                            time.size(),
                                            "%.3f ms per inference at the smallest window to "
                                            "%.3f ms at the largest",
                                            points.m_low.m_ms,
                                            points.m_high.m_ms));
        } else {
            static_cast<void>(
                std::snprintf(time.data(), time.size(), "%.3f ms per inference", times.peak()));
        }
        std::array<char, 224> numbers{};
        static_cast<void>(std::snprintf(numbers.data(),
                                        numbers.size(),
                                        "inline load %.2f, not below the driver ratio %.2f (%s, "
                                        "%s)",
                                        found.m_load,
                                        inline_hard.m_driver_ratio,
                                        figure,
                                        time.data()));
        found.m_misfit = plan + ": " + numbers.data();
    }
    return found;
}

// Why auto takes inline, in words: every promise, and the largest inline load of the plans below
// the driver ratio.
std::string auto_fit_words(double largest_load, double driver_ratio) {
    std::array<char, 96> numbers{};
    static_cast<void>(std::snprintf(numbers.data(),
                                    numbers.size(),
                                    "below the driver ratio %.2f (%.2f at most)",
                                    driver_ratio,
                                    largest_load));
    return std::string(
               "every plan's engine and every filled inference hook promise real-time "
               "safety, and every plan's inline load is ") +
           numbers.data();
}

// The first promise ANIRA_EXECUTION_AUTO needs for inline that the handler lacks, in words, or
// the empty string when it has every one; all of them known before anything loads (D5). The
// processor: a filled inference hook (before_inference, after_inference) needs its bit in
// realtime_phases, since inline runs it on the driver thread (the phases every Hard execution
// runs there were checked already, check_realtime_phases). The engines: every plan of the table,
// the plans of every variant included (`variants`, this prepare's derivations, in the table's
// order), has its engine's promise (missing_engine_promise, the rule an add's record reads too).
std::string missing_inline_promise(const anira_handler& handler,
                                   const std::vector<anira::capi::Derived>& variants) {
    if (const anira::capi::ProcessorCarrier* processor = handler.m_pipeline.m_processor.get()) {
        const anira_processor_desc& desc = processor->desc();
        const std::array<std::pair<anira_phase, bool>, 2> hooks{{
            {ANIRA_PHASE_BEFORE_INFERENCE, desc.before_inference != nullptr},
            {ANIRA_PHASE_AFTER_INFERENCE, desc.after_inference != nullptr},
        }};
        for (const auto& [phase, filled] : hooks) {
            if (filled && (desc.realtime_phases & ANIRA_PHASE_BIT(phase)) == 0) {
                return std::string("the processor fills ") + anira::capi::phase_word(phase) +
                       " without its bit in realtime_phases";
            }
        }
    }
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        const anira_model_config& model = handler.m_pipeline.m_variants[variant];
        for (const anira::capi::PlanKey& key : variants[variant].m_plans) {
            const anira::capi::ModelEntry& row = model.m_models[key.m_row];
            if (const char* missing = missing_engine_promise(handler, row, key.m_provider)) {
                return plan_key_label(handler, variant, key) + " runs on " + missing;
            }
        }
    }
    return {};
}

// No plan of an inline handler runs on a JavaScript engine (#259; is_javascript_carrier): an
// inline handler runs every plan on the driver thread, which such an engine cannot reach. The first
// plan of `variant` (`derived`, its derivation) on one is ANIRA_ERROR_NOT_SUPPORTED, naming the
// plan and the engine, the message beginning with `subject`; the remedy follows the execution the
// host asked for (`requested`, HardContract::m_requested_execution): under a forced inline, worker
// or auto; under the inline ANIRA_EXECUTION_AUTO chose (an add, which keeps the execution), a
// variant without that plan, or a prepare under worker. Under auto a prepare never comes here:
// such a plan is a missing promise there (missing_engine_promise), and the handler runs worker.
// Only on the web is there such an engine.
void refuse_javascript_engines_inline(const anira_handler& handler,
                                      size_t variant,
                                      const anira::capi::Derived& derived,
                                      const char* subject,
                                      anira_execution requested) {
    const anira_model_config& model = handler.m_pipeline.m_variants[variant];
    for (const anira::capi::PlanKey& key : derived.m_plans) {
        const anira::capi::ModelEntry& row = model.m_models[key.m_row];
        if (!is_javascript_carrier(registered_engine(handler.m_pipeline, row).get())) { continue; }
        const bool auto_chose = requested == ANIRA_EXECUTION_AUTO;
        std::string message(subject);
        if (auto_chose) {
            message
                .append(
                    ": the handler runs inline, as ANIRA_EXECUTION_AUTO chose at the last prepare, "
                    "and an add keeps the execution, so ")
                .append(plan_key_label(handler, variant, key))
                .append(" would run");
        } else {
            message.append(": execution inline (ANIRA_EXECUTION_INLINE) would run ")
                .append(plan_key_label(handler, variant, key));
        }
        message.append(" on the driver thread, and the JavaScript engine ")
            .append(row.m_engine_id)
            .append(" runs on the inference threads alone (#259); ")
            .append(auto_chose
                        ? "add the model without a plan on that engine, or prepare the "
                          "handler under ANIRA_EXECUTION_WORKER first"
                        : "use ANIRA_EXECUTION_WORKER, or ANIRA_EXECUTION_AUTO, which runs a "
                          "handler with such a plan on the inference threads");
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED, message);
    }
}

// A forced ANIRA_EXECUTION_HYBRID where it can gain nothing over inline resolves to inline, with
// one Info record naming why (QH3, D22): a stateful model (a declared State pair included),
// whose inferences run one at a time and in order; a context without a pool of its own, which
// leaves the driver thread's executor alone (k = 1); a host block range in which no call
// runs two inferences (LatencyCalculator::most_inferences_per_call: two hops, or where the calls
// vary in length two windows), which has no second chunk to share. Else hybrid. `form` is the
// stream's derivation (every variant is stateful alike, the form rule), `hard` the Hard half as
// validated. (A WebAssembly build refused hybrid before: prepare_handler.)
ExecutionChoice choose_hybrid(const anira_handler& handler,
                              const anira::capi::Derived& form,
                              const anira::capi::HardContract& hard) {
    std::string why;
    if (form.m_stateful) {
        why =
            "the model is stateful (ANIRA_MODEL_STATEFUL, or a declared State pair), so its "
            "inferences run one at a time, in order";
    } else if (anira::Core::prospective_realtime_work_threads(handler.m_context->m_config) == 0) {
        why =
            "the context starts no inference threads of its own, so no inference thread shares "
            "a call";
    } else if (const int64_t inferences =
                   anira::LatencyCalculator::most_inferences_per_call(form, hard);
               inferences < 2) {
        std::array<char, 160> numbers{};
        static_cast<void>(std::snprintf(numbers.data(),
                                        numbers.size(),
                                        "no call of the host block range runs two inferences "
                                        "(host_block_max %g samples of the anchor: %lld at most)",
                                        hard.m_host_block_max,
                                        static_cast<long long>(inferences)));
        why = numbers.data();
    }
    if (why.empty()) { return {.m_execution = ANIRA_EXECUTION_HYBRID}; }
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_prepare: execution hybrid resolves to inline: %s",
                   why.c_str());
    return {.m_execution = ANIRA_EXECUTION_INLINE};
}

// The execution a prepare builds in, decided before anything is built (D5). WORKER and INLINE as
// the contract forces them; HYBRID as choose_hybrid resolves it. ANIRA_EXECUTION_AUTO:
// - worker without one of inline's promises (missing_inline_promise), and nothing is built inline;
// - else the time rule over what is known before a build, every plan's inline load below the
//   driver ratio as inline resolves it (auto_load_of): for a contract without a warm-up the
//   explicit budget (every plan's figure); else each plan's figure in the core's index, under the
//   key of the plan's record as an inline prepare makes it (plan_record: without shared slots,
//   which the core resolves nothing in, so it is the loaded model's; a registered engine's with
//   its variant's text), with the processor's inference hooks (the key a prepare's pass stores
//   under). A known figure that does not fit is worker, and nothing is built inline, whether or
//   not the index holds the others' figures. Else inline: the inline build checks every plan's
//   figure once it has them all (its pass measures those the index lacks) and stands only where
//   they fit (build_handler).
// One Info record for a worker decided here; the inline build writes the record of its outcome.
// `variants` are this prepare's derivations, `form` the stream's, `hard` the Hard half as
// validated (the execution and the ratio as the host set them).
ExecutionChoice choose_execution(const anira_handler& handler,
                                 const std::vector<anira::capi::Derived>& variants,
                                 const anira::capi::Derived& form,
                                 const anira::capi::HardContract& hard) {
    if (hard.m_execution == ANIRA_EXECUTION_HYBRID) { return choose_hybrid(handler, form, hard); }
    if (hard.m_execution != ANIRA_EXECUTION_AUTO) { return {.m_execution = hard.m_execution}; }
    const std::string missing = missing_inline_promise(handler, variants);
    if (!missing.empty()) {
        log_auto_execution(ANIRA_EXECUTION_WORKER, missing + "; nothing is built inline");
        return {.m_execution = ANIRA_EXECUTION_WORKER};
    }
    anira::capi::HardContract inline_hard = hard;
    inline_hard.m_execution = ANIRA_EXECUTION_INLINE;
    inline_hard.m_driver_ratio =
        anira::capi::resolved_driver_ratio(hard.m_driver_ratio, ANIRA_EXECUTION_INLINE);
    const ExecutionChoice inline_choice{.m_execution = ANIRA_EXECUTION_INLINE,
                                        .m_auto_inline = true};
    const ExecutionChoice worker_choice{.m_execution = ANIRA_EXECUTION_WORKER};
    if (!hard.warms_up()) {
        const AutoLoad budget = auto_load_of("every plan",
                                             anira::TimeEstimate::flat(hard.m_budget_ms),
                                             figure_words(PlanMeasurement::Source::None),
                                             form,
                                             inline_hard);
        if (budget.m_fits) { return inline_choice; }
        log_auto_execution(ANIRA_EXECUTION_WORKER, budget.m_misfit + "; nothing is built inline");
        return worker_choice;
    }
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        const anira_model_config& model = handler.m_pipeline.m_variants[variant];
        std::string variant_json;  // made once per variant, for its first registered plan
        for (const anira::capi::PlanKey& key : variants[variant].m_plans) {
            anira::engine::Model record =
                plan_record(handler, model, key, variants[variant], inline_hard);
            const std::shared_ptr<const anira::capi::EngineCarrier> engine =
                registered_engine(handler.m_pipeline, model.m_models[key.m_row]);
            if (engine != nullptr) {
                if (variant_json.empty()) { variant_json = variant_json_of(handler, model); }
                record.m_variant = variant_json;
            }
            const std::optional<anira::ModelFigure> figure =
                anira::Core::find_figure(figure_key(handler, record, engine, /*with_hooks=*/true),
                                         hard.m_warmup,
                                         hard.m_warmup_iterations);
            if (!figure.has_value()) { continue; }
            const AutoLoad known = auto_load_of(plan_key_label(handler, variant, key),
                                                estimate_of(figure->m_figure),
                                                figure_words(PlanMeasurement::Source::Reused),
                                                form,
                                                inline_hard);
            if (!known.m_fits) {
                log_auto_execution(ANIRA_EXECUTION_WORKER,
                                   known.m_misfit + "; nothing is built inline");
                return worker_choice;
            }
        }
    }
    return inline_choice;
}

// What a build ended in (build_handler): the handler prepared, or ANIRA_EXECUTION_AUTO's inline
// build stopped before anything of it was logged or published, because a plan's figure does not
// fit inline (`m_misfit` says which and why), for the caller to build the handler again as
// worker.
struct BuildOutcome {
    bool m_prepared = true;
    std::string m_misfit;  ///< why auto's inline build did not stand; empty when prepared
};

// What the validation of anira_handler_prepare found beside the contract snapshot and the
// derivations, which every build of the call reads (build_handler): what the processor and the
// registered engines mean to the validator, the variants' bounds, the ring dtypes.
struct PrepareFacts {
    const anira::capi::ProcessorFacts& m_processors;
    const anira::capi::EngineFacts& m_engines;
    const anira::VariantBounds& m_bounds;
    const anira::RingDtypes& m_ring_dtypes;
};

BuildOutcome build_handler(anira_handler& handler,
                           anira_contract snapshot,
                           std::vector<anira::capi::Derived> variants,
                           const PrepareFacts& facts,
                           bool auto_inline);

// ==== the Async prepare =======================================================================

// The legal windows of [window_min, window_max] (window_min 0 or more) on `quantum`'s grid (0:
// every count): the smallest and the largest, window_max ANIRA_UNBOUNDED staying unbounded;
// nothing when the range holds none, a first multiple past int64 included.
struct LegalWindows {
    int64_t m_min = 0;
    int64_t m_max = 0;
};

std::optional<LegalWindows> legal_windows(int64_t window_min,
                                          int64_t window_max,
                                          int64_t quantum) noexcept {
    if (quantum <= 1) {
        if (window_max != ANIRA_UNBOUNDED && window_max < window_min) { return std::nullopt; }
        return LegalWindows{.m_min = window_min, .m_max = window_max};
    }
    const std::optional<int64_t> first = anira::tensor_run::next_multiple(window_min, quantum);
    if (!first.has_value()) { return std::nullopt; }
    const int64_t smallest = *first;
    if (window_max == ANIRA_UNBOUNDED) {
        return LegalWindows{.m_min = smallest, .m_max = ANIRA_UNBOUNDED};
    }
    const int64_t largest = (window_max / quantum) * quantum;
    if (largest < smallest) { return std::nullopt; }
    return LegalWindows{.m_min = smallest, .m_max = largest};
}

// The Time extents a follower of time ratio num/den (lowest terms, both 1 or more) takes under
// the anchor's windows [anchor_min, anchor_max]: a whole count only where the anchor's window is
// a multiple of den (k * den gives k * num), so its smallest is the first such multiple's and its
// largest the last's (ANIRA_UNBOUNDED under an unbounded anchor, or past int64). No rest product:
// a largest below the smallest means no count of the anchor's range is such a multiple.
struct FollowerRange {
    std::optional<int64_t> m_min;  ///< nothing: the smallest passes int64
    int64_t m_max = ANIRA_UNBOUNDED;
};

FollowerRange follower_range(int64_t anchor_min,
                             int64_t anchor_max,
                             int64_t num,
                             int64_t den) noexcept {
    FollowerRange range;
    const int64_t first = (anchor_min / den) + (anchor_min % den != 0 ? 1 : 0);
    if (first <= INT64_MAX / num) { range.m_min = first * num; }
    if (anchor_max != ANIRA_UNBOUNDED) {
        const int64_t last = anchor_max / den;
        if (last <= INT64_MAX / num) { range.m_max = last * num; }
    }
    return range;
}

// A slot as an Async refusal names it.
std::string job_slot_text(bool is_input, size_t slot, const anira_tensor_spec& spec) {
    return std::string(is_input ? "input" : "output") + " slot " + std::to_string(slot) + " '" +
           spec.m_name + "'";
}

// A job slot's extents as every plan's record holds them (engine::Model, in the spec's order):
// its Time axis at its largest window (unbounded: ANIRA_DYNAMIC), a data-dependent axis
// ANIRA_DATA_DEPENDENT, every other extent the spec's.
std::vector<int64_t> job_record_extents(const anira::scheduler::JobSlot& slot) {
    std::vector<int64_t> dims = slot.m_dims;
    if (slot.m_time_axis.has_value()) { dims[*slot.m_time_axis] = slot.m_window_max; }
    return dims;
}

// The extents of a slot's bytes at its largest window, the warm-up's scratch: the record's
// (job_record_extents), a data-dependent axis, which the record holds as ANIRA_DATA_DEPENDENT, at
// the warm-up's capacity of 1.
std::vector<int64_t> job_warm_up_extents(const anira::scheduler::JobSlot& slot) {
    std::vector<int64_t> dims = job_record_extents(slot);
    if (slot.m_data_dependent_axis.has_value()) { dims[*slot.m_data_dependent_axis] = 1; }
    return dims;
}

// A slot's warm-up extents as a refusal names them.
std::string job_extents_text(const anira::scheduler::JobSlot& slot) {
    std::string extents;
    for (const int64_t extent : job_warm_up_extents(slot)) {
        extents += (extents.empty() ? "" : ", ") + std::to_string(extent);
    }
    return "[" + extents + "] elements" +
           (slot.m_time_axis.has_value() ? " at its largest window" : "");
}

// What bounds a slot's bytes, as a refusal advises: a window_max where its Time axis follows the
// anchor, the spec's window for a window of its own, the spec's extents without a Time axis the
// job sets.
std::string job_bound_text(const anira::scheduler::JobSlot& slot) {
    if (!slot.m_time_axis.has_value()) { return "its extents are the spec's"; }
    return slot.m_follows_anchor
               ? "set a smaller window_max (the contract's, or the spec's window)"
               : "set a smaller window (the spec's: the contract's window_max does not cap a "
                 "tensor that does not follow the anchor)";
}

// The refusal of a slot whose bytes at its warm-up extents pass the address space: the slot, its
// extents, and what bounds them.
std::string past_address_space_text(bool is_input,
                                    size_t slot,
                                    const anira_tensor_spec& spec,
                                    const anira::scheduler::JobSlot& job) {
    return "contract: " + job_slot_text(is_input, slot, spec) + " holds more bytes than this " +
           "address space at " + job_extents_text(job) + ": " + job_bound_text(job);
}

// A window bound as a refusal names it.
std::string window_bound_text(int64_t window) {
    return window == ANIRA_UNBOUNDED ? std::string("unbounded") : std::to_string(window);
}

// The chunk's storage of a job form: every stored slot rounded up to the default boundary (the
// session's chunk sums again at the plans' alignment: ThreadSafeStruct); the refusal names the
// slot at which the sum passes the address space (each slot fits on its own: checked before).
void check_job_chunk(const anira_model_config& model, const anira::scheduler::JobForm& form) {
    constexpr size_t k_boundary = anira::engine::Loaded::k_default_buffer_alignment;
    size_t chunk = 0;
    bool windowed = false;
    for (const bool is_input : {true, false}) {
        const std::vector<anira::scheduler::JobSlot>& slots =
            is_input ? form.m_inputs : form.m_outputs;
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        for (size_t i = 0; i < slots.size(); ++i) {
            const anira::scheduler::JobSlot& slot = slots[i];
            if (!slot.has_storage()) { continue; }
            windowed = windowed || slot.m_time_axis.has_value();
            const std::optional<size_t> bytes =
                anira::tensor_run::bytes_of(slot.m_storage_dims, slot.m_dtype);
            const std::optional<size_t> padded =
                bytes.has_value() ? anira::tensor_run::padded(*bytes, k_boundary) : std::nullopt;
            if (!padded.has_value() || *padded > SIZE_MAX - chunk) {
                throw StatusError(
                    ANIRA_ERROR_CONFIG,
                    "contract: the chunk's storage of a job's tensors, every stored slot up to " +
                        job_slot_text(is_input, i, specs[i]) + " (" + job_extents_text(slot) +
                        "), passes this address space together: " +
                        (windowed ? std::string("set a smaller window_max, or a smaller spec "
                                                "window of a windowed slot")
                                  : std::string("the stored slots' extents are the spec's")));
            }
            chunk += *padded;
        }
    }
}

// The form of an Async handler's jobs over a Streamed anchor (#346, D1, D3): each job a stretch of
// the stream, cut into windows. The anchor hops are the model's (Derived::m_anchor_hops: the
// joint grid of the time ratios and of every following window's quantum, within each window),
// capped by the contract's window_max on the anchor's window (its hop plus its overlap, in its
// elements, D3's effective maximum): the largest legal hop below it is the full window's, and no
// cap leaves every job one window (ANIRA_UNBOUNDED: pass-through). Every Streamed slot follows the
// anchor by its time ratio (a fixed window without one by its own hop's ratio to a fixed anchor
// hop); its windows are its hop plus its overlap, its storage the largest. A Buffer slot is a
// per-job payload of fixed extents beside them: anira's, materialised into every window (an
// input) and captured from the last (an output). Throws ANIRA_ERROR_CONFIG for a window_max that
// leaves the anchor no legal hop, a fixed window of its own beside a flexible anchor, a slot past
// the address space at its largest window, under an unbounded window anything that stages (an
// overlap, a latency, a processor that moves the slot, before_inference), and under the edge cost
// ANIRA_EDGE_ZERO_COPY an input with an overlap (every job's first window stages its history);
// ANIRA_ERROR_NOT_SUPPORTED for a Buffer tensor with a Time axis the job sets and a data-dependent
// output beside a Streamed anchor (in this pre-release).
void streamed_job_form(const anira_model_config& model,
                       const anira::capi::Derived& derived,
                       const anira_contract& snapshot,
                       anira::scheduler::JobForm& form) {
    const anira::capi::AsyncContract& contract = *snapshot.asynchronous();
    form.m_streamed = true;
    form.m_anchor = derived.m_anchor_index;
    form.m_anchor_is_input = derived.m_anchor_is_input;
    const anira_tensor_spec& anchor_spec =
        (derived.m_anchor_is_input ? model.m_inputs : model.m_outputs)[derived.m_anchor_index];
    const anira::capi::DerivedSpec& anchor_row =
        (derived.m_anchor_is_input ? derived.m_inputs : derived.m_outputs)[derived.m_anchor_index];
    const anira::capi::AnchorHops& hops = derived.m_anchor_hops;
    const auto anchor_text = [&]() {
        return job_slot_text(derived.m_anchor_is_input, derived.m_anchor_index, anchor_spec);
    };
    // The legal anchor hops under the cap: the largest is the full window's.
    form.m_hops = hops;
    if (contract.m_window_max != ANIRA_UNBOUNDED) {
        form.m_hops = hops.capped(contract.m_window_max - anchor_row.m_overlap);
        if (form.m_hops.m_first == 0) {
            throw StatusError(ANIRA_ERROR_CONFIG,
                              "contract: window_max " + std::to_string(contract.m_window_max) +
                                  " is below the smallest window of the anchor, " + anchor_text() +
                                  " (" + std::to_string(hops.m_first + anchor_row.m_overlap) +
                                  ": its smallest legal hop " + std::to_string(hops.m_first) +
                                  " plus its overlap " + std::to_string(anchor_row.m_overlap) +
                                  "): no window of a job could run");
        }
    }
    const int64_t largest = form.m_hops.m_last;
    const bool unbounded = form.m_hops.unbounded();
    const bool varies = form.m_hops.varies();

    const auto side = [&](bool is_input) {
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        const std::vector<anira::capi::DerivedSpec>& rows =
            is_input ? derived.m_inputs : derived.m_outputs;
        std::vector<anira::scheduler::JobSlot> slots(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            const anira_tensor_spec& spec = specs[i];
            const anira::capi::DerivedSpec& row = rows[i];
            anira::scheduler::JobSlot& slot = slots[i];
            slot.m_role = spec.m_role;
            slot.m_dtype = spec.m_dtype;
            slot.m_dims = row.m_dims;
            const auto text = [&]() { return job_slot_text(is_input, i, spec); };
            for (const int64_t extent : slot.m_dims) {
                if (extent != ANIRA_DATA_DEPENDENT) { continue; }
                throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                                  "model: " + text() +
                                      " is data-dependent beside the Streamed anchor " +
                                      anchor_text() +
                                      "; in this pre-release a job of several windows keeps a "
                                      "Buffer output of fixed extents");
            }
            if (spec.m_role == ANIRA_ROLE_BUFFER && row.m_window_min > 0 &&
                row.m_time_axis.has_value()) {
                throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                                  "model: " + text() +
                                      " is a Buffer tensor with a Time axis the job sets beside "
                                      "the Streamed anchor " +
                                      anchor_text() +
                                      "; in this pre-release a Buffer tensor beside a Streamed "
                                      "one has fixed extents (it is fed whole to every window)");
            }
            const bool stream = spec.m_role == ANIRA_ROLE_STREAMED;
            if (stream) {
                slot.m_time_axis = row.m_time_axis;
                slot.m_overlap = row.m_overlap;
                slot.m_latency = is_input ? 0 : spec.m_latency;
                slot.m_quantum = row.m_window_quantum;
                slot.m_follows_anchor = true;
                const bool anchor =
                    is_input == derived.m_anchor_is_input && i == derived.m_anchor_index;
                int64_t num = 1;
                int64_t den = 1;
                if (!anchor && row.m_follow_den != 0) {
                    num = row.m_follow_num;
                    den = row.m_follow_den;
                } else if (!anchor) {
                    // A fixed window without a time ratio keeps a hop of its own: its ratio to a
                    // fixed anchor hop, which a flexible anchor does not have.
                    if (varies) {
                        throw StatusError(ANIRA_ERROR_CONFIG,
                                          "model: " + text() +
                                              " has a fixed window without a time ratio, which "
                                              "keeps a hop of its own, but the anchor " +
                                              anchor_text() +
                                              " runs windows of more than one hop: declare its "
                                              "time ratio, or a fixed window on the anchor");
                    }
                    const int64_t common = std::gcd(row.m_hop, hops.m_first);
                    num = row.m_hop / common;
                    den = hops.m_first / common;
                }
                slot.m_ratio_num = num;
                slot.m_ratio_den = den;
                slot.m_window_min = slot.at_anchor(hops.m_first) + slot.m_overlap;
                if (unbounded) {
                    slot.m_window_max = ANIRA_UNBOUNDED;
                } else {
                    const std::optional<int64_t> hop =
                        anira::capi::checked_product(largest / den, num);
                    if (!hop.has_value() || *hop > INT64_MAX - slot.m_overlap) {
                        throw StatusError(ANIRA_ERROR_CONFIG,
                                          "contract: " + text() + " at the anchor's largest hop " +
                                              std::to_string(largest) +
                                              " passes int64 by its time ratio: set a smaller "
                                              "window_max");
                    }
                    slot.m_window_max = *hop + slot.m_overlap;
                }
                if (unbounded) {
                    // D3's pass-through: every window binds in place, so nothing ahead of a hop
                    // and nothing a trim would cut.
                    const bool moves =
                        is_input ? form.m_processor_moves_inputs : form.m_processor_moves_outputs;
                    const std::string why =
                        slot.m_overlap != 0   ? "an overlap of " + std::to_string(slot.m_overlap)
                        : slot.m_latency != 0 ? "a latency of " + std::to_string(slot.m_latency)
                        : moves               ? std::string(is_input ? "a processor that fills "
                                                                       "pre_process"
                                                       : "a processor that fills "
                                                                       "post_process")
                        : is_input && form.m_stage_inputs
                            ? std::string("a processor that fills before_inference")
                            : std::string();
                    if (!why.empty()) {
                        throw StatusError(ANIRA_ERROR_CONFIG,
                                          "contract: window_max is unbounded (ANIRA_UNBOUNDED), "
                                          "so every job is one window bound in place, and " +
                                              text() + " has " + why +
                                              ", which stages: set a window_max");
                    }
                }
                // D10: a job's first window stages its zero history, which the edge cost
                // ANIRA_EDGE_ZERO_COPY refuses at submit: no job could run.
                if (is_input && slot.m_overlap != 0 &&
                    snapshot.m_edge_cost == ANIRA_EDGE_ZERO_COPY) {
                    throw StatusError(ANIRA_ERROR_CONFIG,
                                      "contract: the edge cost is ANIRA_EDGE_ZERO_COPY, and " +
                                          text() + " has an overlap of " +
                                          std::to_string(slot.m_overlap) +
                                          ": every job's first window stages its zero history "
                                          "ahead of the job, so no job could run");
                }
            }
            // The chunk's storage: none for a State slot and an unbounded window; none for an
            // input under the edge cost ANIRA_EDGE_ZERO_COPY, which binds every window in place or
            // is refused at submit (a Streamed and a Buffer input are never empty).
            const bool never_staged = is_input && spec.m_role != ANIRA_ROLE_STATIC &&
                                      snapshot.m_edge_cost == ANIRA_EDGE_ZERO_COPY;
            if (spec.m_role != ANIRA_ROLE_STATE && !slot.unbounded() && !never_staged) {
                slot.m_storage_dims = slot.m_dims;
                if (slot.m_time_axis.has_value()) {
                    slot.m_storage_dims[*slot.m_time_axis] = slot.m_window_max;
                }
            }
            if (!slot.unbounded() &&
                !anira::tensor_run::bytes_of(job_warm_up_extents(slot), slot.m_dtype).has_value()) {
                throw StatusError(ANIRA_ERROR_CONFIG,
                                  past_address_space_text(is_input, i, spec, slot));
            }
        }
        return slots;
    };
    form.m_inputs = side(true);
    form.m_outputs = side(false);
}

// The form of an Async handler's jobs (scheduler::JobForm), from the first variant and its
// derivation under the snapshot (every variant has the form). The anchor, a Buffer input whose
// Time axis the job sets, runs the legal windows of its spec's window on its quantum's grid, at
// most the contract's window_max (D3: the effective maximum); a tensor that states a time ratio
// follows it (an output whose Time axis the job sets follows it 1:1 without one); an input
// without a ratio is a window of its own (an encoder's source beside a decoder's target), which
// the contract's window_max, counted in the anchor's elements, does not cap. A slot's storage
// is its extents with the Time axis at its effective maximum; none for an unbounded one, a
// data-dependent output, a State slot, and a Buffer input under the edge cost
// ANIRA_EDGE_ZERO_COPY (submit binds it in place or refuses it). `processor`: the handler's
// processor, or null; one that fills before_inference stages every input of a job
// (JobForm::m_stage_inputs), one that fills pre_process (post_process) moves every input (output)
// with a view itself. A follower's ratio is kept in lowest terms. Throws ANIRA_ERROR_CONFIG, ahead
// of any load, under the edge cost ANIRA_EDGE_ZERO_COPY for a processor that stages an input no
// job leaves empty (before_inference: a Buffer or a Streamed one; pre_process: one with a view),
// for a
// window_max below the anchor's window_min, an anchor or a follower without a legal window (a
// follower's: on its own grid, within both its own window and the anchor's range by its ratio),
// an output that follows an anchor the model does not have, a follower whose smallest window
// passes int64 or, without a window of its own, whose largest does, an unbounded input that
// before_inference would stage, a slot whose bytes at the extents every plan loads and warms up at
// do not fit the address space (job_warm_up_extents, every bounded slot, stored or not), and a
// chunk whose storage at the largest windows does not.
anira::scheduler::JobForm job_form(const anira_model_config& model,
                                   const anira::capi::Derived& derived,
                                   const anira_contract& snapshot,
                                   const anira_processor_desc* processor) {
    const anira::capi::AsyncContract& contract = *snapshot.asynchronous();
    anira::scheduler::JobForm form;
    form.m_edge_cost = snapshot.m_edge_cost;
    form.m_stage_inputs = processor != nullptr && processor->before_inference != nullptr;
    form.m_deadline_ms = contract.m_deadline_ms;
    form.m_deadline_orders = snapshot.m_scheduling.m_policy == ANIRA_SCHEDULING_REALTIME;
    form.m_on_late = contract.m_on_late;
    const bool anchored = derived.m_has_anchor && derived.m_anchor_is_input &&
                          derived.m_anchor_index < model.m_inputs.size() &&
                          model.m_inputs[derived.m_anchor_index].m_role == ANIRA_ROLE_BUFFER;
    if (anchored) { form.m_anchor = derived.m_anchor_index; }
    form.m_processor_moves_inputs = processor != nullptr && processor->pre_process != nullptr;
    form.m_processor_moves_outputs = processor != nullptr && processor->post_process != nullptr;
    const bool streamed =
        derived.m_has_anchor &&
        (derived.m_anchor_is_input ? model.m_inputs : model.m_outputs)[derived.m_anchor_index]
                .m_role == ANIRA_ROLE_STREAMED;
    // Under the edge cost ANIRA_EDGE_ZERO_COPY a processor that moves every input of a job
    // (before_inference), or every input with a view (pre_process: a Streamed one, a Buffer one
    // of a model without a Streamed anchor), stages what no job leaves empty: no job could run.
    if ((form.m_stage_inputs || form.m_processor_moves_inputs) &&
        snapshot.m_edge_cost == ANIRA_EDGE_ZERO_COPY) {
        for (size_t i = 0; i < model.m_inputs.size(); ++i) {
            const anira_role role = model.m_inputs[i].m_role;
            const bool staged = form.m_stage_inputs
                                    ? role == ANIRA_ROLE_BUFFER || role == ANIRA_ROLE_STREAMED
                                    : anira::scheduler::JobForm::viewed(role, streamed);
            if (!staged) { continue; }
            throw StatusError(
                ANIRA_ERROR_CONFIG,
                std::string("contract: the edge cost is ANIRA_EDGE_ZERO_COPY, and the processor "
                            "fills ") +
                    (form.m_stage_inputs ? "before_inference, which stages every input of a job "
                                           "(it may write the inputs it sees)"
                                         : "pre_process, which moves every input with a view "
                                           "itself") +
                    ": no job could run, every one carrying " +
                    job_slot_text(true, i, model.m_inputs[i]));
        }
    }
    // The host's block maximum sizes the stream's rings of continued jobs (JobStream): a handler
    // without them has nothing it sizes.
    form.m_host_block_max = contract.m_host_block_max;
    const auto refuse_block_max_without_ring = [&](const char* why) {
        if (contract.m_host_block_max == 0) { return; }
        throw StatusError(ANIRA_ERROR_CONFIG,
                          std::string("contract: host_block_max sizes the stream's ring of "
                                      "continued jobs, and this handler has none (") +
                              why + "): leave host_block_max out");
    };
    // A Streamed anchor (#346): every job a stretch of the stream, cut into windows.
    if (streamed) {
        streamed_job_form(model, derived, snapshot, form);
        if (!anira::scheduler::JobStream::streams(form)) {
            refuse_block_max_without_ring(
                !form.m_anchor_is_input ? "its model's Streamed anchor is an output"
                : form.m_edge_cost == ANIRA_EDGE_ZERO_COPY
                    ? "the edge cost is ANIRA_EDGE_ZERO_COPY, and a continued job's inputs are "
                      "copied"
                    : "its effective window is unbounded");
        }
        check_job_chunk(model, form);
        return form;
    }
    refuse_block_max_without_ring("its model has no Streamed tensor");

    // The anchor's legal windows under the contract's cap.
    LegalWindows anchor;
    if (anchored) {
        const size_t index = derived.m_anchor_index;
        const anira_tensor_spec& spec = model.m_inputs[index];
        const anira::capi::DerivedSpec& rows = derived.m_inputs[index];
        int64_t largest = rows.m_window_max;
        if (contract.m_window_max != ANIRA_UNBOUNDED) {
            if (contract.m_window_max < rows.m_window_min) {
                throw StatusError(ANIRA_ERROR_CONFIG,
                                  "contract: window_max " + std::to_string(contract.m_window_max) +
                                      " is below the window_min " +
                                      std::to_string(rows.m_window_min) + " of the anchor, " +
                                      job_slot_text(true, index, spec) +
                                      ": no inference of a job could run");
            }
            largest = largest == ANIRA_UNBOUNDED ? contract.m_window_max
                                                 : std::min(largest, contract.m_window_max);
        }
        const std::optional<LegalWindows> legal =
            legal_windows(rows.m_window_min, largest, rows.m_window_quantum);
        if (!legal.has_value()) {
            throw StatusError(ANIRA_ERROR_CONFIG,
                              "contract: window_max " + window_bound_text(contract.m_window_max) +
                                  " leaves the anchor, " + job_slot_text(true, index, spec) +
                                  ", no legal window: none of its window [" +
                                  window_bound_text(rows.m_window_min) + ", " +
                                  window_bound_text(largest) +
                                  "] is a multiple of its window_quantum " +
                                  std::to_string(rows.m_window_quantum) + " within int64");
        }
        anchor = *legal;
    }

    const auto side = [&](bool is_input) {
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        const std::vector<anira::capi::DerivedSpec>& rows =
            is_input ? derived.m_inputs : derived.m_outputs;
        std::vector<anira::scheduler::JobSlot> slots(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            const anira_tensor_spec& spec = specs[i];
            const anira::capi::DerivedSpec& row = rows[i];
            anira::scheduler::JobSlot& slot = slots[i];
            slot.m_role = spec.m_role;
            slot.m_dtype = spec.m_dtype;
            slot.m_dims = row.m_dims;
            for (size_t axis = 0; axis < slot.m_dims.size(); ++axis) {
                if (slot.m_dims[axis] == ANIRA_DATA_DEPENDENT) {
                    slot.m_data_dependent_axis = axis;
                }
            }
            // A Time axis the job sets: a Buffer's with a window (check_spec gave one exactly to
            // such a Buffer, whose minimum is at least 1).
            const bool job_time = spec.m_role == ANIRA_ROLE_BUFFER && row.m_window_min > 0 &&
                                  row.m_time_axis.has_value();
            if (job_time) {
                slot.m_time_axis = row.m_time_axis;
                const bool is_anchor = is_input && anchored && i == derived.m_anchor_index;
                const bool has_ratio = spec.m_ratio_num != 0 || spec.m_ratio_den != 0;
                if (is_anchor) {
                    slot.m_follows_anchor = true;
                    slot.m_window_min = anchor.m_min;
                    slot.m_window_max = anchor.m_max;
                    slot.m_quantum = row.m_window_quantum;
                } else if (has_ratio || !is_input) {
                    if (!anchored) {
                        throw StatusError(ANIRA_ERROR_CONFIG,
                                          "model: " + job_slot_text(is_input, i, spec) +
                                              " has a Time axis the job sets, which follows the "
                                              "anchor, and the model has none: name a Buffer "
                                              "input with a Time axis as the anchor");
                    }
                    slot.m_follows_anchor = true;
                    // In lowest terms: a whole count by the ratio is then a multiple of its
                    // denominator, and no product of the spec's terms passes int64 needlessly.
                    const int64_t num = has_ratio ? spec.m_ratio_num : 1;
                    const int64_t den =
                        has_ratio ? (spec.m_ratio_den != 0 ? spec.m_ratio_den : 1) : 1;
                    const int64_t common = std::gcd(num, den);
                    slot.m_ratio_num = num / common;
                    slot.m_ratio_den = den / common;
                    // Its extent is the anchor's by the ratio; its own window bounds it beside.
                    const FollowerRange range = follower_range(anchor.m_min,
                                                               anchor.m_max,
                                                               slot.m_ratio_num,
                                                               slot.m_ratio_den);
                    const std::string ratio_text =
                        std::to_string(slot.m_ratio_num) + "/" + std::to_string(slot.m_ratio_den);
                    // No count of the anchor's range a multiple of the denominator: no whole
                    // count (a bounded largest beside a smallest past int64 is such a range too).
                    if (range.m_max != ANIRA_UNBOUNDED &&
                        (!range.m_min.has_value() || range.m_max < *range.m_min)) {
                        throw StatusError(
                            ANIRA_ERROR_CONFIG,
                            "model: " + job_slot_text(is_input, i, spec) +
                                ": no count of the anchor's range [" +
                                std::to_string(anchor.m_min) + ", " + std::to_string(anchor.m_max) +
                                "] is a multiple of its time ratio's denominator " +
                                std::to_string(slot.m_ratio_den) + " (ratio " + ratio_text +
                                "), the windows that give it a whole count: no job could run; "
                                "widen the anchor's window or change the ratio");
                    }
                    // The smallest past int64: no anchor window gives the follower a count.
                    if (!range.m_min.has_value()) {
                        throw StatusError(
                            ANIRA_ERROR_CONFIG,
                            "model: " + job_slot_text(is_input, i, spec) +
                                ": its smallest window, the anchor's smallest " +
                                std::to_string(anchor.m_min) +
                                (slot.m_ratio_den > 1
                                     ? " rounded up to a multiple of its time ratio's "
                                       "denominator " +
                                           std::to_string(slot.m_ratio_den) + ","
                                     : std::string()) +
                                " by its time ratio " + ratio_text +
                                ", passes int64: no job could run; set a smaller window_min of "
                                "the anchor or a smaller time ratio");
                    }
                    const int64_t follower_min = *range.m_min;
                    const int64_t follower_max = range.m_max;
                    // A bounded anchor whose largest window by the ratio passes int64 leaves a
                    // follower without a window of its own no bound a job could reach: refused,
                    // where it would turn unbounded (its own window bounds it otherwise).
                    if (anchor.m_max != ANIRA_UNBOUNDED && follower_max == ANIRA_UNBOUNDED &&
                        row.m_window_max == ANIRA_UNBOUNDED) {
                        throw StatusError(ANIRA_ERROR_CONFIG,
                                          "model: " + job_slot_text(is_input, i, spec) +
                                              ": its largest window, the anchor's " +
                                              std::to_string(anchor.m_max) + " by its time ratio " +
                                              ratio_text +
                                              ", passes int64: set a smaller window_max (the "
                                              "contract's, or the anchor spec's window), or give "
                                              "the tensor a window of its own");
                    }
                    slot.m_window_min = std::max(row.m_window_min, follower_min);
                    slot.m_window_max = row.m_window_max == ANIRA_UNBOUNDED ? follower_max
                                        : follower_max == ANIRA_UNBOUNDED
                                            ? row.m_window_max
                                            : std::min(row.m_window_max, follower_max);
                    slot.m_quantum = row.m_window_quantum;
                    if (!legal_windows(slot.m_window_min, slot.m_window_max, slot.m_quantum)
                             .has_value()) {
                        throw StatusError(
                            ANIRA_ERROR_CONFIG,
                            "model: " + job_slot_text(is_input, i, spec) +
                                " follows the anchor by its time ratio " + ratio_text +
                                ", which gives it windows [" + window_bound_text(follower_min) +
                                ", " + window_bound_text(follower_max) + "]; its own window [" +
                                window_bound_text(row.m_window_min) + ", " +
                                window_bound_text(row.m_window_max) + "] (window_quantum " +
                                std::to_string(row.m_window_quantum) +
                                ") leaves it no legal window there: no job could run");
                    }
                } else {
                    // An input of its own window: its spec's legal windows.
                    const std::optional<LegalWindows> own =
                        legal_windows(row.m_window_min, row.m_window_max, row.m_window_quantum);
                    slot.m_window_min = own.has_value() ? own->m_min : row.m_window_min;
                    slot.m_window_max = own.has_value() ? own->m_max : row.m_window_max;
                    slot.m_quantum = row.m_window_quantum;
                }
            }
            // The chunk's storage of the slot: none for a State slot, a data-dependent output
            // (its adapter writes the destination), an unbounded Time axis, and a Buffer input
            // under the edge cost ANIRA_EDGE_ZERO_COPY, which no job can stage (submit binds it
            // in place or refuses it; a Buffer input is never empty).
            const bool never_staged = is_input && spec.m_role == ANIRA_ROLE_BUFFER &&
                                      snapshot.m_edge_cost == ANIRA_EDGE_ZERO_COPY;
            const bool stored = spec.m_role != ANIRA_ROLE_STATE &&
                                !slot.m_data_dependent_axis.has_value() && !slot.unbounded() &&
                                !never_staged;
            if (stored) {
                slot.m_storage_dims = slot.m_dims;
                if (slot.m_time_axis.has_value()) {
                    slot.m_storage_dims[*slot.m_time_axis] = slot.m_window_max;
                }
            }
            if (is_input && form.m_stage_inputs && slot.unbounded()) {
                throw StatusError(ANIRA_ERROR_CONFIG,
                                  "contract: window_max is unbounded (ANIRA_UNBOUNDED), and the "
                                  "processor fills before_inference, which stages every input of "
                                  "a job; " +
                                      job_slot_text(true, i, spec) +
                                      " is unbounded, and anira stages nothing of a job's size; "
                                      "set a window_max");
            }
            // The slot fits the address space at the extents every plan loads and warms up at
            // (job_warm_up_extents), stored or not; its buffer in the chunk is in the sum below.
            if (!slot.unbounded() &&
                !anira::tensor_run::bytes_of(job_warm_up_extents(slot), slot.m_dtype).has_value()) {
                throw StatusError(ANIRA_ERROR_CONFIG,
                                  past_address_space_text(is_input, i, spec, slot));
            }
        }
        return slots;
    };
    form.m_inputs = side(true);
    form.m_outputs = side(false);
    // A processor that fills pre_process (post_process) moves every Buffer slot's bytes of that
    // side itself, through the chunk's storage: none of them is unbounded (D3's pass-through).
    for (const bool is_input : {true, false}) {
        const std::vector<anira::scheduler::JobSlot>& slots =
            is_input ? form.m_inputs : form.m_outputs;
        const bool moves =
            is_input ? form.m_processor_moves_inputs : form.m_processor_moves_outputs;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!moves || !slots[i].unbounded() || !form.has_view(slots[i])) { continue; }
            throw StatusError(
                ANIRA_ERROR_CONFIG,
                std::string("contract: window_max is unbounded (ANIRA_UNBOUNDED), "
                            "and the processor fills ") +
                    (is_input ? "pre_process" : "post_process") +
                    ", which moves every Buffer slot of its side through the "
                    "chunk's storage; " +
                    job_slot_text(is_input, i, is_input ? model.m_inputs[i] : model.m_outputs[i]) +
                    " is unbounded, and anira stages nothing of a job's size; set a "
                    "window_max");
        }
    }
    check_job_chunk(model, form);
    return form;
}

// The Async contract's refusals in this pre-release, ahead of anything that loads: a parallel
// above 1 for a stateful model (D7: one own executor) and a max_tickets above the slots a ticket's
// 16 bits number.
void check_async_contract(bool stateful, const anira_contract& snapshot) {
    const anira::capi::AsyncContract& contract = *snapshot.asynchronous();
    if (stateful && contract.m_parallel > 1) {
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                          "contract: parallel " + std::to_string(contract.m_parallel) +
                              " for a stateful model, whose jobs run one at a time on the "
                              "handler's own executor; set parallel to 1 or 0 (auto)");
    }
    if (contract.m_max_tickets > anira::scheduler::JobTable::k_max_tickets) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          "contract: max_tickets " + std::to_string(contract.m_max_tickets) +
                              " is above 65536, the slots a ticket's 16 bits number");
    }
}

// Per plan of an Async session, which slots its engine binds in place (D10's plan half) and the
// boundary it needs (PlanSlot::m_in_place_inputs, m_buffer_alignment). Then two refusals that
// need the loaded models: under an unbounded effective window a slot that a plan would stage
// (D3: anira holds nothing of the job's size; ANIRA_ERROR_CONFIG naming window_max), and a
// data-dependent output whose engine side has other extents than the record of its slot holds
// (job_record_extents: a layout moved an axis; the destination's description is the spec's,
// ANIRA_ERROR_NOT_SUPPORTED naming the plan). `first` is the dense index of the session's first
// plan: 0 for the handler's own session, the first new one for an add's build
// (add_variant_async).
void bind_job_plans(const anira_handler& handler,
                    anira::SessionElement& session,
                    const anira::scheduler::JobForm& form,
                    size_t first = 0) {
    const anira_model_config& model =
        handler.m_pipeline.m_variants[handler.m_pipeline.first_variant()];
    for (size_t index = 0; index < session.m_plans.size(); ++index) {
        anira::SessionElement::PlanSlot* plan = session.m_plans[index].get();
        if (plan == nullptr || plan->m_loaded == nullptr) { continue; }
        const anira::engine::Loaded& loaded = *plan->m_loaded;
        plan->m_buffer_alignment = loaded.buffer_alignment();
        const auto side = [&](bool is_input) {
            const std::vector<anira::scheduler::JobSlot>& slots =
                is_input ? form.m_inputs : form.m_outputs;
            std::vector<uint8_t> in_place(slots.size(), 0);
            for (size_t i = 0; i < slots.size(); ++i) {
                const anira::engine::Loaded::SlotEdge edge =
                    loaded.slot_edge(is_input, static_cast<uint32_t>(i));
                in_place[i] = edge.m_class == ANIRA_EDGE_ZERO_COPY && edge.m_moved_by == 0U ? 1 : 0;
                const anira_tensor_spec& spec = is_input ? model.m_inputs[i] : model.m_outputs[i];
                if (slots[i].unbounded() && in_place[i] == 0) {
                    throw StatusError(
                        ANIRA_ERROR_CONFIG,
                        "contract: window_max is unbounded (ANIRA_UNBOUNDED), and plan " +
                            std::to_string(first + index) + " moves the bytes of " +
                            job_slot_text(is_input, i, spec) + " (edge " +
                            anira::capi::edge_class_word(edge.m_class) +
                            "): under an unbounded effective window anira stages nothing of a "
                            "job's size, so every slot binds in place; set a window_max");
                }
                const std::optional<size_t> marked = slots[i].m_data_dependent_axis;
                if (!is_input && marked.has_value()) {
                    const std::vector<anira::engine::TensorInfo>& engine_side =
                        loaded.model().m_outputs;
                    if (i >= engine_side.size() ||
                        engine_side[i].m_dims != job_record_extents(slots[i])) {
                        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                                          "plan " + std::to_string(first + index) + ": " +
                                              job_slot_text(false, i, spec) +
                                              " is data-dependent and its engine side is laid "
                                              "out apart from its spec; a data-dependent output "
                                              "keeps its spec's axes in this pre-release");
                    }
                }
            }
            return in_place;
        };
        plan->m_in_place_inputs = side(true);
        plan->m_in_place_outputs = side(false);
    }
}

// What a plan's slot rows of an Async handler say of a slot with a Time axis the job sets: its
// window is the effective maximum (D3); its hop 0 for a Buffer slot (one object, never advanced),
// a Streamed slot's the hop of that window (the effective maximum less its overlap; ANIRA_UNBOUNDED
// for an unbounded one, every job one window).
void set_job_windows(anira_plan_report& report, const anira::scheduler::JobForm& form) {
    for (size_t plan = 0; plan < report.m_plans.size(); ++plan) {
        for (const bool is_input : {true, false}) {
            std::vector<anira_plan_slot>& rows =
                is_input ? report.m_inputs[plan] : report.m_outputs[plan];
            const std::vector<anira::scheduler::JobSlot>& slots =
                is_input ? form.m_inputs : form.m_outputs;
            for (size_t i = 0; i < rows.size() && i < slots.size(); ++i) {
                const anira::scheduler::JobSlot& slot = slots[i];
                if (!slot.m_time_axis.has_value()) { continue; }
                rows[i].window = slot.m_window_max;
                rows[i].hop = !slot.streamed() ? 0
                              : slot.m_window_max == ANIRA_UNBOUNDED
                                  ? ANIRA_UNBOUNDED
                                  : slot.m_window_max - slot.m_overlap;
            }
        }
    }
}

// The owner of an Async session Core::create_session made and registered: a JobSession, which
// releases it once (JobSession::release). The owner is allocated behind the session, so a
// std::bad_alloc there releases the session here: it would stay registered with its loads, and the
// core with it, past the call that failed.
std::unique_ptr<anira::capi::JobSession> own_job_session(
    const std::shared_ptr<anira::SessionElement>& session) {
    try {
        return std::make_unique<anira::capi::JobSession>(session);
    } catch (...) {
        anira::Core::release_session(session);
        throw;
    }
}

// The form an Async handler's prepare record describes (PrepareRecord): the handler's, each Time
// axis a job sets at its effective maximum (unbounded: ANIRA_DYNAMIC).
anira::capi::Derived job_record_form(const anira::capi::Derived& form,
                                     const anira::scheduler::JobForm& jobs) {
    anira::capi::Derived templates = form;
    for (const bool is_input : {true, false}) {
        std::vector<anira::capi::DerivedSpec>& specs =
            is_input ? templates.m_inputs : templates.m_outputs;
        const std::vector<anira::scheduler::JobSlot>& slots =
            is_input ? jobs.m_inputs : jobs.m_outputs;
        for (size_t i = 0; i < specs.size() && i < slots.size(); ++i) {
            if (const std::optional<size_t> time = slots[i].m_time_axis) {
                specs[i].m_dims[*time] = slots[i].m_window_max;
            }
        }
    }
    return templates;
}

// What every plan row of an Async handler says beside its plan (D15): worker execution, no
// budget, the worst pickup of an idle thread of the group that runs the handler's class of work.
PlanRowFacts job_row_facts(const anira_handler& handler, uint32_t work_class) {
    const anira_wait_strategy idle_wait =
        anira::Core::idle_wait_of_class(handler.m_context->m_config, work_class);
    return PlanRowFacts{
        .m_budget_ms = 0.0,
        .m_execution = ANIRA_EXECUTION_WORKER,
        .m_pickup_margin_ms = anira::scheduler::InferenceThread::worst_pickup_ms(idle_wait)};
}

// The figures of an Async handler's plan row: the handler's parallel inferences, no measurement
// yet (the warm-up pass under a contract deadline writes its figures behind it:
// set_job_measurement).
void set_job_row(anira_plan_info& row, uint32_t parallel) noexcept {
    row.rt_parallel = parallel;
    row.rt_factor = 0.0;
    row.rt_verdict = ANIRA_RT_UNMEASURED;
}

// The real-time factor of an Async plan (D17): one window's figure over the contract's relative
// deadline (a deadline of 0 counts as a nanosecond, the clock's unit: the factor stays finite).
double job_rt_factor(double figure_ms, double deadline_ms) noexcept {
    constexpr double k_least_ms = 1.0e-6;
    return figure_ms / std::max(deadline_ms, k_least_ms);
}

// What a plan's row of an Async handler under a contract deadline says of its figure (D17, no new
// field): the warm-up fields as a Hard row's (this pass, or the model's figure an earlier prepare
// measured: ANIRA_WARMUP_OUTCOME_REUSED), the hook fields, the measured points (the anchor's one
// window at both ends), the figure as its budget, the real-time factor of one window's figure over
// the relative deadline (job_rt_factor), the handler's parallel, and the verdict by the
// thresholds of anira_rt_verdict over that factor itself: a job runs one window at least, whatever
// parallel.
void set_job_measurement(anira_plan_info& row,
                         const PlanMeasurement& measurement,
                         double deadline_ms,
                         uint32_t parallel) noexcept {
    const anira::WarmupFigure& figure = measurement.m_figure.m_figure;
    const bool reused = measurement.m_source == PlanMeasurement::Source::Reused;
    row.warmup_iterations = figure.m_iterations;
    row.warmup_outcome =
        static_cast<uint32_t>(reused ? ANIRA_WARMUP_OUTCOME_REUSED : figure.m_outcome);
    row.measured_ms = figure.m_measured_ms;
    row.median_ms = figure.m_median_ms;
    row.before_inference_ms = figure.m_before_inference_ms;
    row.after_inference_ms = figure.m_after_inference_ms;
    row.hook_source = static_cast<uint32_t>(measurement.m_hook_source);
    set_measured_points(row, figure.m_points);
    row.budget_ms = figure.m_measured_ms;
    row.rt_parallel = std::max<uint32_t>(parallel, 1);
    row.rt_factor = job_rt_factor(figure.m_measured_ms, deadline_ms);
    row.rt_verdict = static_cast<uint32_t>(rt_verdict_of(row.rt_factor, 1));
}

// One plan's figure of an Async handler under a contract deadline: the model's figure where the
// core's index has one at least as thorough as UNTIL_STABLE (another prepare's, claimed as a Hard
// prepare's is: measure_plan), else the pass of `session` on the thread group that runs the
// handler (Core::warm_up_job_plan), published under `key`. A prepare's pass calls the processor's
// inference hooks (the handler's own key); an add's build calls none (figure_key without the
// hooks), and asks the handler's own key first, `own_key`, as the Hard add does (known_figures):
// a figure measured with the hooks is the better answer.
PlanMeasurement measure_job_plan(const std::shared_ptr<anira::SessionElement>& session,
                                 uint32_t plan,
                                 const anira::FigureKey& key,
                                 const anira::FigureKey* own_key = nullptr) {
    if (own_key != nullptr) {
        if (const std::optional<anira::ModelFigure> own =
                anira::Core::find_figure(*own_key, ANIRA_WARMUP_UNTIL_STABLE, 0)) {
            return {.m_source = PlanMeasurement::Source::Reused,
                    .m_hook_source = hook_source_of(*own_key, /*reused=*/true),
                    .m_figure = *own};
        }
    }
    FigureClaim claim(key);
    if (const std::optional<anira::ModelFigure> known = claim.take(ANIRA_WARMUP_UNTIL_STABLE, 0)) {
        return {.m_source = PlanMeasurement::Source::Reused,
                .m_hook_source = hook_source_of(key, /*reused=*/true),
                .m_figure = *known};
    }
    PlanMeasurement measurement{
        .m_source = PlanMeasurement::Source::Measured,
        .m_hook_source = hook_source_of(key, /*reused=*/false),
        .m_figure = {.m_figure = anira::Core::warm_up_job_plan(session, plan),
                     .m_mode = ANIRA_WARMUP_UNTIL_STABLE,
                     .m_fixed_iterations = 0,
                     .m_when = std::chrono::steady_clock::now()}};
    claim.publish(measurement.m_figure);
    return measurement;
}

#ifdef ENABLE_LOGGING
// Why the jobs of a dynamic form have no figure (JobForm::fixed_shape): the first slot that sets
// its extents per job, or a data-dependent output.
std::string dynamic_form_text(const anira::scheduler::JobForm& form,
                              const anira_model_config& model) {
    for (const bool is_input : {true, false}) {
        const std::vector<anira::scheduler::JobSlot>& slots =
            is_input ? form.m_inputs : form.m_outputs;
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        for (size_t i = 0; i < slots.size() && i < specs.size(); ++i) {
            const anira::scheduler::JobSlot& slot = slots[i];
            if (slot.one_shape()) { continue; }
            if (slot.m_data_dependent_axis.has_value()) {
                return job_slot_text(is_input, i, specs[i]) + " is data-dependent";
            }
            return job_slot_text(is_input, i, specs[i]) + " runs windows of [" +
                   window_bound_text(slot.m_window_min) + ", " +
                   window_bound_text(slot.m_window_max) + "]";
        }
    }
    return "its jobs set their extents";
}
#endif

// The call that warms an Async handler's plans up under a contract deadline: its prepare, whose
// pass calls the processor's inference hooks, or an add, whose build's pass calls none.
enum class WarmUpCall : uint8_t { Prepare, Add };

// The entry a record or an error of the call names.
const char* entry_of(WarmUpCall call) noexcept {
    return call == WarmUpCall::Prepare ? "anira_handler_prepare" : "anira_handler_add_variant";
}

// Whether the plans of an Async handler's form get a figure under a contract deadline: a
// fixed-shape form's do (JobForm::fixed_shape); a dynamic form's get none, their rows stay
// ANIRA_RT_UNMEASURED, a Warning of `call` says why (the contract asked for a deadline verdict,
// and the rows give none), and their jobs are cancelled at chunk boundaries alone.
bool fixed_shape_or_warn(const anira_handler& handler,
                         const anira::scheduler::JobForm& form,
                         [[maybe_unused]] WarmUpCall call) {
    if (form.fixed_shape()) { return true; }
    ANIRA_LOG_WARNING(
        anira::log_group::k_capi,
        "%s: Async: no warm-up, no figure: the plans are dynamic (%s), so their rows stay "
        "unmeasured against the contract's deadline and ANIRA_LATE_DROP cancels their jobs at "
        "chunk boundaries alone, never at admission",
        entry_of(call),
        dynamic_form_text(form, handler.m_pipeline.m_variants[handler.m_pipeline.first_variant()])
            .c_str());
    return false;
}

// The warm-up of an Async handler's plans under a contract deadline (D17): each plan of `shared`
// (a fixed-shape form's, fixed_shape_or_warn) gets its figure (measure_job_plan, the pass on the
// session's ring), within the clock's range (a test may stand one of its own in for the measured
// one; the index keeps the measured one); its row in `plans` says it (set_job_measurement), and so
// does its row in `report`, from `first` on (the handler's index of the session's plan 0), with an
// Info record, or a Warning where the verdict is marginal or not real-time (the call never fails
// for slowness); its slot keeps it for admission (SessionElement::PlanSlot::m_figure_ms, which a
// submit copies into its job). A prepare's pass calls the processor's inference hooks. An add's
// build calls none: its figure is the engine's pass plus what the hooks took at the prepare
// (add_hook_estimate, as the Hard add's), the times the playing jobs pay, and a failure names the
// plan by its index in the handler's table beside the build's.
void warm_up_job_plans(anira_handler& handler,
                       const std::shared_ptr<anira::SessionElement>& shared,
                       std::span<anira::capi::Plan> plans,
                       size_t first,
                       anira_plan_report& report,
                       WarmUpCall call,
                       double deadline_ms,
                       uint32_t parallel) {
    const bool with_hooks = call == WarmUpCall::Prepare;
    anira::SessionElement& session = *shared;
    // The scratch of a slot no job stages, on the boundary every plan's engine needs.
    size_t alignment = alignof(std::max_align_t);
    for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : session.m_plans) {
        if (slot != nullptr) { alignment = std::max(alignment, slot->m_buffer_alignment); }
    }
    session.jobs().make_warm_up_scratch(alignment);
    const bool own_key_first =
        !with_hooks && fills_inference_hook(handler.m_pipeline.m_processor.get());
    const HookEstimate hooks = with_hooks ? HookEstimate{} : hook_estimate_of(handler.m_plans);
    for (uint32_t plan = 0; plan < plans.size(); ++plan) {
        const anira::engine::Loaded* const loaded = loaded_of(session, plan);
        if (loaded == nullptr) { continue; }
        const anira::FigureKey key = figure_key(handler, *loaded, plans[plan], with_hooks);
        const std::optional<anira::FigureKey> own_key =
            own_key_first ? std::optional(figure_key(handler, *loaded, plans[plan])) : std::nullopt;
        PlanMeasurement measurement;
        try {
            measurement =
                measure_job_plan(shared, plan, key, own_key.has_value() ? &*own_key : nullptr);
        } catch (const StatusError& failure) {
            if (with_hooks) { throw; }
            // The pass names the plan by its index in the build's session; a caller knows it
            // by its index in the handler's table.
            throw StatusError(failure.status(),
                              std::string(entry_of(call)) + ": the warm-up of the new plan " +
                                  std::to_string(first + plan) + " (plan " + std::to_string(plan) +
                                  " of the call's own session): " + failure.what());
        }
        // The hooks the playing jobs run and the build's pass did not (none for a prepare's).
        add_hook_estimate(measurement, hooks);
        measurement.m_figure.m_figure.m_measured_ms =
            anira::scheduler::JobTable::figure_of(measurement.m_figure.m_figure.m_measured_ms);
        anira_plan_info& row = plans[plan].m_info;
        set_job_measurement(row, measurement, deadline_ms, parallel);
        report.m_plans[first + plan] = row;
        session.m_plans[plan]->m_figure_ms = row.measured_ms;
#ifdef ENABLE_LOGGING
        const std::string subject =
            std::string(entry_of(call)) + ": plan " + std::to_string(first + plan) + " (" +
            anira::capi::engine_label(static_cast<anira_engine>(row.engine),
                                      row.engine_id != nullptr ? row.engine_id : "") +
            ", " +
            anira::capi::provider_label(static_cast<anira_provider>(row.provider),
                                        row.provider_id != nullptr ? row.provider_id : "") +
            ")";
        const char* const source = measurement.m_source == PlanMeasurement::Source::Reused
                                       ? "the model's figure from an earlier pass"
                                       : "warm-up on the threads of the handler's class";
        const char* const call_noun = call == WarmUpCall::Prepare ? "prepare" : "add";
        if (row.rt_verdict == ANIRA_RT_COMFORTABLE) {
            ANIRA_LOG_INFO(anira::log_group::k_capi,
                           "%s: Async: one window takes %.3f ms (%s, %u inferences), %.2f of the "
                           "contract's deadline %.3f ms: comfortable",
                           subject.c_str(),
                           row.measured_ms,
                           source,
                           row.warmup_iterations,
                           row.rt_factor,
                           deadline_ms);
        } else {
            ANIRA_LOG_WARNING(anira::log_group::k_capi,
                              "%s: Async: one window takes %.3f ms (%s, %u inferences), %.2f of "
                              "the contract's deadline %.3f ms: %s; the %s stands, and a job "
                              "of n windows takes about ceil(n / %u) times that: under "
                              "ANIRA_LATE_DROP admission cancels a job whose projected end lies "
                              "past its deadline, under ANIRA_LATE_FINISH it ends LATE",
                              subject.c_str(),
                              row.measured_ms,
                              source,
                              row.warmup_iterations,
                              row.rt_factor,
                              deadline_ms,
                              rt_verdict_word(row.rt_verdict),
                              call_noun,
                              row.rt_parallel);
        }
#endif
    }
}

// The warm-up pass of an Async prepare under a contract deadline (D17, #355): every plan of a
// fixed-shape form gets its figure, its row and its slot's figure (warm_up_job_plans, with the
// processor's inference hooks); a dynamic form's plans get none (fixed_shape_or_warn). The pass
// feeds the declared state: both buffers of every pair start the stream at zeros again behind it.
// `report` is the prepare's, built.
void measure_job_plans(anira_handler& handler,
                       anira_plan_report& report,
                       double deadline_ms,
                       uint32_t parallel) {
    const std::shared_ptr<anira::SessionElement>& shared = handler.m_jobs->shared_session();
    if (!fixed_shape_or_warn(handler, shared->jobs().form(), WarmUpCall::Prepare)) { return; }
    warm_up_job_plans(handler,
                      shared,
                      handler.m_plans,
                      0,
                      report,
                      WarmUpCall::Prepare,
                      deadline_ms,
                      parallel);
    // The pass fed the declared state: both buffers of every pair start the stream at zeros
    // again, and the port forgets the pass's generation.
    zero_state_ports(handler);
}

// anira_handler_prepare under an Async contract (anira/abi/ticket.h): the validation, the
// handler's own loads (D26), the ticket table, the pool of parallel chunks and the session on
// the run list. Any throw leaves through the caller, which unprepares the handler.
void prepare_async_handler(anira_handler& handler, const anira_contract& contract) {
    anira_contract snapshot = contract;
    const size_t first_variant = handler.m_pipeline.first_variant();
    const anira_model_config& model = handler.m_pipeline.m_variants[first_variant];
    const anira::capi::ProcessorCarrier* const processor = handler.m_pipeline.m_processor.get();
    const anira::capi::ProcessorFacts processors = anira::capi::processor_facts(processor);
    const anira::capi::EngineFacts engines =
        anira::capi::engine_facts(handler.m_pipeline.m_engines);
    std::vector<anira::capi::Derived> variants =
        validate_variants(handler.m_pipeline, &snapshot, processors, engines);
    const anira::capi::Derived& derived = variants[first_variant];
    check_async_contract(derived.m_stateful, snapshot);
    // The scheduling class and value (D15), from the contract alone: AUTO is REALTIME 50 with a
    // contract deadline, NORMAL 0 without.
    const anira::capi::Scheduling asked_scheduling = snapshot.m_scheduling;
    snapshot.m_scheduling = anira::capi::resolved_scheduling(snapshot);
    log_scheduling(asked_scheduling, snapshot.m_scheduling);
    // The handler's class of work (D15): a REALTIME handler's jobs on the REALTIME run list and
    // the threads that serve it, a NORMAL handler's on the NORMAL list and the normal threads.
    const uint32_t work_class = snapshot.m_scheduling.m_policy == ANIRA_SCHEDULING_REALTIME
                                    ? ANIRA_THREAD_REALTIME
                                    : ANIRA_THREAD_NORMAL;
    // The plans' providers against what their engines serve, then a flexible Buffer window's
    // promise (D31: a job's extent is the call's, which needs per-call lengths from every plan's
    // engine, ANIRA_ENGINE_FLAG_DYNAMIC_TIME; the inference threads run it, worker execution).
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        if (!handler.m_pipeline.has_variant(variant)) { continue; }
        check_providers(*handler.m_context,
                        handler.m_pipeline,
                        variant,
                        variants[variant],
                        handler.m_query_answers,
                        anira::capi::QueryUse::Reuse);
        check_per_call_lengths(handler.m_pipeline,
                               variant,
                               variants[variant],
                               ANIRA_EXECUTION_WORKER);
    }
    anira::scheduler::JobForm form =
        job_form(model, derived, snapshot, processor != nullptr ? &processor->desc() : nullptr);
    const anira::VariantBounds bounds = variant_bounds(handler.m_pipeline);
    // The processor's init, as a Hard prepare runs it.
    if (processor != nullptr) { init_processor(handler, *processor, work_class); }

    // Quiescence: the previous session is released (its queued jobs end CANCELLED, its running
    // ones are waited for) before the new one is built, and the declared state starts at zeros.
    unprepare(handler);
    zero_state_ports(handler);
    check_stream_ports(derived, handler, "anira_handler_prepare");
    handler.m_contract = std::move(snapshot);
    handler.m_derived = anira::capi::form_of(derived);
    handler.m_variant_derived = std::move(variants);
    const anira_contract& prepared_contract = handler.m_contract;
    const anira::capi::AsyncContract& prepared_async = *prepared_contract.asynchronous();
    const anira::capi::Derived& prepared = handler.m_derived;
    handler.m_pp = std::make_unique<anira::capi::ProcessorRunner>(processor,
                                                                  handler.m_input_ports,
                                                                  handler.m_output_ports);
    // The session: no Hard stream, the handler's own loads (D26), over every variant's plans
    // within the contract's edge cost, of the handler's class of work.
    const auto make_session = [&handler, &bounds, &prepared, &form, work_class] {
        return own_job_session(
            anira::Core::create_session(&handler,
                                        *handler.m_pp,
                                        bounds,
                                        prepared,
                                        nullptr,
                                        job_plan_requests(handler, handler.m_variant_derived, form),
                                        handler.m_context->m_config,
                                        &handler.m_rt,
                                        &handler.m_selected_plan,
                                        work_class));
    };
    handler.m_jobs = make_session_within_edge_cost(handler,
                                                   0,
                                                   handler.m_variant_derived.size(),
                                                   prepared_contract.m_edge_cost,
                                                   "anira_handler_prepare",
                                                   make_session);
    anira::SessionElement& session = handler.m_jobs->session();
    // Its list orders the handler's jobs by its class's value (D15): the REALTIME list by the
    // priority, the NORMAL list by a fair share weighted by the nice.
    if (work_class == ANIRA_THREAD_REALTIME) {
        session.m_priority = prepared_contract.m_scheduling.m_value;
    } else {
        session.m_nice = prepared_contract.m_scheduling.m_value;
    }
    build_plans(handler, session, job_row_facts(handler, work_class));
    bind_job_plans(handler, session, form);

    // parallel and max_tickets resolved (D7): parallel auto is the instances of the load the
    // handler runs on (1 for a stateful model); max_tickets auto is parallel + 1 under a contract
    // deadline, 64 without.
    const uint32_t instances = std::max<uint32_t>(session.m_num_instances, 1);
    const uint32_t parallel = derived.m_stateful               ? 1U
                              : prepared_async.m_parallel == 0 ? instances
                                                               : prepared_async.m_parallel;
    constexpr uint32_t k_auto_max_tickets = 64;
    const uint32_t max_tickets = prepared_async.m_max_tickets != 0 ? prepared_async.m_max_tickets
                                 : prepared_async.m_deadline_ms >= 0.0 ? parallel + 1
                                                                       : k_auto_max_tickets;
    session.install_jobs(
        std::make_unique<anira::scheduler::JobTable>(std::move(form),
                                                     parallel,
                                                     max_tickets,
                                                     handler.m_next_ticket_generation,
                                                     &handler,
                                                     &handler.m_end_word));
    const anira::scheduler::JobForm& jobs = session.jobs().form();

    // The session's prepare: the pool of parallel chunks with storage at the effective maxima,
    // the session on the run list, the threads of its group started.
    anira::Core::prepare_session(handler.m_jobs->shared_session());
    handler.m_pp->bind(session);
    handler.m_num_entries.store(handler.m_pp->num_entries(), std::memory_order_relaxed);
    // No Streamed slot: the signature's empty tensors over the static ports alone.
    const auto spec_dtypes = [](const std::vector<anira_tensor_spec>& specs) {
        std::vector<anira_dtype> dtypes;
        dtypes.reserve(specs.size());
        for (const anira_tensor_spec& spec : specs) { dtypes.push_back(spec.m_dtype); }
        return dtypes;
    };
    handler.m_signature.m_inputs.m_empty =
        empty_tensors(handler.m_input_ports, spec_dtypes(model.m_inputs));
    handler.m_signature.m_outputs.m_empty =
        empty_tensors(handler.m_output_ports, spec_dtypes(model.m_outputs));

    const anira::capi::HostDomains host_domains =
        anira::capi::host_domains_of(prepared_contract, model);
    set_state_domains(handler.m_input_ports, host_domains);
    for (anira::capi::Plan& plan : handler.m_plans) { set_job_row(plan.m_info, parallel); }
    if (handler.m_reports.empty()) {
        handler.m_reports.push_back(std::make_unique<anira_plan_report>());
    }
    anira_plan_report& report = *handler.m_reports.front();
    build_report(handler,
                 session,
                 report,
                 prepared_contract,
                 anira::capi::pipeline_consumers(&processors, &engines),
                 host_domains);
    set_job_windows(report, jobs);
    handler.m_execution.store(ANIRA_EXECUTION_WORKER, std::memory_order_relaxed);
    handler.m_scheduling.store(prepared_contract.m_scheduling, std::memory_order_relaxed);
    handler.m_async.store(true, std::memory_order_relaxed);
    handler.m_published_report.store(&report, std::memory_order_release);
    handler.m_prepared.store(true, std::memory_order_release);

    // The user code of the prepare, as a Hard prepare runs it: every registered engine's
    // prepare, then the processor's, with a record whose model-end templates carry each Time axis
    // the job sets at its effective maximum (unbounded: ANIRA_DYNAMIC).
    const anira::capi::Derived templates = job_record_form(prepared, jobs);
    const PrepareRecord record(handler, model, templates, session, host_domains, report, 0U);
    const anira_prepare_info& info = record.m_info;
    prepare_user_code(handler, session, info, processor, *handler.m_pp);

    // Under a contract deadline the warm-up pass (D17): each fixed-shape plan's figure, its row's
    // deadline verdict, and the figure admission projects its jobs' ends by. Prepare never fails
    // for slowness; a failed inference, or no thread that takes the handler's class, fails it.
    if (prepared_async.m_deadline_ms >= 0.0) {
        measure_job_plans(handler, report, prepared_async.m_deadline_ms, parallel);
    }

    const std::string list_order =
        work_class == ANIRA_THREAD_REALTIME
            ? "the REALTIME list, priority " + std::to_string(session.m_priority)
            : "the NORMAL list, nice " + std::to_string(session.m_nice);
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_prepare: Async: parallel %u, max_tickets %u, %u chunks, on %s",
                   parallel,
                   max_tickets,
                   handler.m_num_entries.load(std::memory_order_relaxed),
                   list_order.c_str());
    log_report(handler);
    const uint32_t suppressed = handler.m_rt.rearm();
    if (suppressed > 0) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "anira_handler_prepare: %u real-time failures were suppressed since "
                          "the last prepare or reset",
                          suppressed);
    }
    publish_plan_rows(handler);
    handler.m_runnable.store(true, std::memory_order_release);
}

// anira_handler_prepare's body, step by step; any throw leaves through the caller, which
// unprepares the handler.
void prepare_handler(anira_handler& handler, const anira_contract& contract) {
    if (!contract.is_hard()) {
        prepare_async_handler(handler, contract);
        return;
    }
    // The snapshot: the handle may be destroyed when the call returns; the handler keeps it
    // (moved into handler.m_contract below, once the previous session is released).
    anira_contract snapshot = contract;
    // The first variant the handler has stands for the form below: the tensors' names, roles
    // and dtypes, the anchor and the extents are the same in every variant (check_same_form).
    // A variant anira_handler_remove_variant took out keeps its index and is skipped: its
    // derivation stays empty, so no plan of the new table is its.
    const size_t first_variant = handler.m_pipeline.first_variant();
    const anira_model_config& model = handler.m_pipeline.m_variants[first_variant];

    // Every rule (the contract's, the structural ones again, the extension walk with the
    // contract's bag) for every variant, each compared with the first under the contract, then
    // the miss policy against the anchor. The
    // processor relaxes the ring dtype rule for a side whose phase it fills, and its consumed
    // kinds join the walk; a registered engine's row is a plan, and its consumed kinds join
    // the walk too.
    const anira::capi::ProcessorCarrier* const processor = handler.m_pipeline.m_processor.get();
    const anira::capi::ProcessorFacts processors = anira::capi::processor_facts(processor);
    const anira::capi::EngineFacts engines =
        anira::capi::engine_facts(handler.m_pipeline.m_engines);
    // The Buffer rule first, ahead of the rules a model of Buffer tensors alone breaks under a
    // Hard contract (no Streamed anchor, a Buffer anchor): such a model is the Async contract's,
    // NOT_SUPPORTED here, as every Buffer spec under a Hard contract is.
    if (snapshot.is_hard()) { check_buffer_specs(model); }
    std::vector<anira::capi::Derived> variants =
        validate_variants(handler.m_pipeline, &snapshot, processors, engines);
    const anira::capi::Derived& derived = variants[first_variant];
#ifdef __EMSCRIPTEN__
    // No hybrid execution on WebAssembly (QH2b): its helpers would be Wasm Workers sharing a
    // call with the audio worklet. Refused first, before any other rule of the execution.
    if (snapshot.hard()->m_execution == ANIRA_EXECUTION_HYBRID) {
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                          "contract: execution hybrid (ANIRA_EXECUTION_HYBRID) is not supported "
                          "on WebAssembly; use ANIRA_EXECUTION_INLINE or ANIRA_EXECUTION_WORKER");
    }
#endif
    // Nor a forced inline over a JavaScript engine (#259; only the web has one), refused next,
    // before anything loads.
    if (snapshot.hard()->m_execution == ANIRA_EXECUTION_INLINE) {
        for (size_t variant = 0; variant < variants.size(); ++variant) {
            if (!handler.m_pipeline.has_variant(variant)) { continue; }
            refuse_javascript_engines_inline(handler,
                                             variant,
                                             variants[variant],
                                             "contract",
                                             ANIRA_EXECUTION_INLINE);
        }
    }
    // The Hard half as the host set it: the execution (worker, inline, hybrid or auto; validate
    // refused Async and any other value) and the driver ratio are resolved below, before the
    // build.
    // The driver's wait is resolved here, whatever the execution: what Core::wait_for_chunk
    // reads through the session and the plan slots report. On WebAssembly a BLOCKING spins: a
    // stored BLOCKING there is always one the host set (the setter, a contract file,
    // TypeScript's driverWait), so the record appears only where the host asked for it.
    const anira_wait_strategy asked_wait = snapshot.hard()->m_driver_wait;
    snapshot.hard()->m_driver_wait = anira::capi::resolved_driver_wait(asked_wait);
    if (snapshot.hard()->m_driver_wait != asked_wait) {
        ANIRA_LOG_INFO(anira::log_group::k_capi,
                       "driver_wait ANIRA_WAIT_BLOCKING resolves to ANIRA_WAIT_SPIN_BACKOFF on "
                       "WebAssembly: the driver thread (the audio worklet, the page's main thread) "
                       "may not block, so its waits spin");
    }
    // The scheduling class and value (D15), resolved once, from the contract alone: what the
    // snapshot holds, anira_handler_get_scheduling answers and the inference threads order the
    // handler's chunks by. One Info record names the pair.
    const anira::capi::Scheduling asked_scheduling = snapshot.m_scheduling;
    snapshot.m_scheduling = anira::capi::resolved_scheduling(snapshot);
    log_scheduling(asked_scheduling, snapshot.m_scheduling);
    const anira::capi::HardContract& hard = *snapshot.hard();
    // The processor's promise for the phases the execution runs on the driver thread: under auto
    // those every Hard execution runs there, the inference hooks being auto's own question
    // (missing_inline_promise).
    check_realtime_phases(processor, hard);
    const anira::RingDtypes ring_dtypes = anira::capi::ring_dtypes_of(snapshot, model);
    check_host_blocks(hard);
    warn_default_quantum(hard, derived);
    check_miss_policy(hard, model, derived, ring_dtypes);
    // The plans' providers against what their engines serve, as at create, variant by variant:
    // a built-in engine's runtime as the context reports it now (a context probed again since is
    // seen here), a custom engine's query as it answered at create (the query runs on the main
    // thread only; a prepare may run on any control thread).
    // Then a flexible window's promise against the plans' engines (D31, D33), under the execution
    // the host asked for.
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        if (!handler.m_pipeline.has_variant(variant)) { continue; }
        check_providers(*handler.m_context,
                        handler.m_pipeline,
                        variant,
                        variants[variant],
                        handler.m_query_answers,
                        anira::capi::QueryUse::Reuse);
        check_per_call_lengths(handler.m_pipeline, variant, variants[variant], hard.m_execution);
    }
    // What sizes the session over the variants: the largest internal latency per output (a
    // difference is one Warning, never a refusal) and the instances they declare.
    const anira::VariantBounds bounds = variant_bounds(handler.m_pipeline);
    warn_internal_latencies(handler.m_pipeline, bounds);
    // The processor's init, once per registration, at the first prepare of a handler of the
    // pipeline that survives validation, before any model loads (a refused init throws none of
    // that work away and is tried again by the next prepare), with the facts of the core in
    // effect: the level, the thread groups as this session's prepare leaves them, this handler's
    // context.
    if (processor != nullptr) { init_processor(handler, *processor, ANIRA_THREAD_REALTIME); }
    // The execution this prepare builds in, decided before anything is built (choose_execution):
    // as the contract forces it, or what ANIRA_EXECUTION_AUTO's promises and time rule allow. The
    // snapshot holds it resolved, with the driver ratio resolved under it (resolve_execution):
    // what the session, the latency calculation and a later add_variant read, and the getters
    // answer.
    const ExecutionChoice choice = choose_execution(handler, variants, derived, hard);
    const PrepareFacts facts{.m_processors = processors,
                             .m_engines = engines,
                             .m_bounds = bounds,
                             .m_ring_dtypes = ring_dtypes};
    if (!choice.m_auto_inline) {
        resolve_execution(snapshot, choice.m_execution);
        build_handler(handler, std::move(snapshot), std::move(variants), facts, false);
        return;
    }
    // Auto's inline build stands where every plan's figure fits it; else the handler is built
    // once more, as worker, within this call, from the contract and the derivations as validated
    // (a model no other handler holds is unloaded and loaded again), and the one record of auto's
    // choice says so.
    anira_contract worker_snapshot = snapshot;
    std::vector<anira::capi::Derived> worker_variants = variants;
    resolve_execution(snapshot, ANIRA_EXECUTION_INLINE);
    const BuildOutcome inline_build =
        build_handler(handler, std::move(snapshot), std::move(variants), facts, true);
    if (inline_build.m_prepared) { return; }
    log_auto_execution(ANIRA_EXECUTION_WORKER, inline_build.m_misfit + "; built again as worker");
    resolve_execution(worker_snapshot, ANIRA_EXECUTION_WORKER);
    build_handler(handler, std::move(worker_snapshot), std::move(worker_variants), facts, false);
}

// The build of anira_handler_prepare, from the release of the previous session on, in the
// execution the snapshot's Hard half holds resolved (WORKER or INLINE, the driver ratio resolved
// under it, resolve_execution): the sequence of a prepare as a function of the execution, so that
// ANIRA_EXECUTION_AUTO can build twice in one call. `snapshot` and `variants` are the contract and
// the derivations the validation made, which the handler keeps from here on; `facts` what it
// found besides. `auto_inline`: the build is the inline one ANIRA_EXECUTION_AUTO chose, which
// stands only where every plan's figure fits (auto_load_of): where one does not, the build stops
// before anything of it is logged or published and says so (BuildOutcome), for the caller to
// build the handler again as worker; a build that stands writes the record of auto's choice.
// Every other build ends prepared. Throws whatever a step throws; the caller unprepares.
BuildOutcome build_handler(anira_handler& handler,
                           anira_contract snapshot,
                           std::vector<anira::capi::Derived> variants,
                           const PrepareFacts& facts,
                           bool auto_inline) {
    const size_t first_variant = handler.m_pipeline.first_variant();
    const anira_model_config& model = handler.m_pipeline.m_variants[first_variant];
    const anira::capi::ProcessorCarrier* const processor = handler.m_pipeline.m_processor.get();
    // The form of the stream; it stays valid once the derivations are the handler's (the move
    // takes the vector's elements along).
    const anira::capi::Derived& derived = variants[first_variant];
    const anira::VariantBounds& bounds = facts.m_bounds;
    const anira::RingDtypes& ring_dtypes = facts.m_ring_dtypes;
    // Quiescence: the previous session is released before the new one is built, and with it
    // the last reader of the previous snapshot and derivation.
    unprepare(handler);
    // Declared state: the port survives the re-prepare, its value does not: the new session
    // starts at zeros (no chunk of the old session can touch it any more).
    zero_state_ports(handler);

    // The session: Core::create_session loads every surviving row's model (every executor warms
    // up once when it is made) and throws NO_SUCH_FILE / MODEL_LOAD / ENGINE,
    // which the firewall classifies. The session records into the handler's latch from its
    // construction. The one processor the session runs every chunk on is the processor runner,
    // whether the pipeline has a processor or not: without one it runs the default bodies, which
    // are the 2.x default processor's. The plan table is the session's from its construction: one
    // plan per variant, surviving row and provider, in variant order and entry order, what
    // build_plans reports under the same indices.
    // The session reads the configuration by reference: the snapshot's Hard half and the form of
    // the stream are the handler's from here on, beside every variant's own derivation.
    check_stream_ports(derived, handler, "anira_handler_prepare");
    handler.m_contract = std::move(snapshot);
    handler.m_derived = anira::capi::form_of(derived);
    handler.m_variant_derived = std::move(variants);
    const anira_contract& prepared_contract = handler.m_contract;
    const anira::capi::HardContract& prepared_hard = *prepared_contract.hard();
    const anira::capi::Derived& prepared = handler.m_derived;
    handler.m_pp = std::make_unique<anira::capi::ProcessorRunner>(processor,
                                                                  handler.m_input_ports,
                                                                  handler.m_output_ports);
    anira::capi::ProcessorRunner* const processor_runner = handler.m_pp.get();
    const auto make_session = [&handler, &bounds, &prepared, &prepared_hard] {
        return std::make_unique<anira::InferenceManager>(
            handler,
            *handler.m_pp,
            bounds,
            prepared,
            prepared_hard,
            plan_requests(handler, handler.m_variant_derived, prepared_hard),
            handler.m_context->m_config,
            &handler.m_rt,
            &handler.m_selected_plan);
    };
    // Over every variant's plans that are within the contract's edge cost: a plan above it
    // leaves the table.
    handler.m_manager = make_session_within_edge_cost(handler,
                                                      0,
                                                      handler.m_variant_derived.size(),
                                                      prepared_contract.m_edge_cost,
                                                      "anira_handler_prepare",
                                                      make_session);
    // The handler's resolved scheduling pair (prepare_handler resolved AUTO above): its priority
    // is what the run list orders the session's chunks by (D15). A Hard handler is REALTIME.
    handler.m_manager->session().m_priority = prepared_contract.m_scheduling.m_value;
    handler.m_manager->set_miss_policy(prepared_hard.m_on_miss);
    handler.m_miss_fn = prepared_hard.m_miss_fn;
    handler.m_miss_user_data = prepared_hard.m_miss_user_data;
    handler.m_manager->set_miss_hook(
        prepared_hard.m_on_miss == ANIRA_MISS_CALLBACK ? &anira::capi::miss_hook : nullptr,
        &handler);
    handler.m_manager->set_drop_hook(
        prepared_hard.m_on_miss == ANIRA_MISS_CALLBACK ? &anira::capi::drop_hook : nullptr,
        &handler);
    // The report's plan rows and the initial selection, on the session before it is prepared.
    build_plans(handler, prepared_hard);
    // An execution on the driver thread (inline, hybrid) runs on every engine the contract forced
    // it onto, and warns about each one that does not promise real-time safety.
    if (anira::capi::runs_on_driver_thread(prepared_hard.m_execution)) {
        warn_inline_plans("anira_handler_prepare",
                          handler,
                          handler.m_manager->session(),
                          handler.m_plans,
                          0,
                          /*auto_chose_inline=*/false);
    }

    // The session sized for an inference time at each window: the session's prepare (its structs,
    // its rings in their stream ports, the latency), the processor bound to it, and what the driver
    // thread knows of it. Run once for a prepare without a warm-up, twice for one with: for the
    // pass, then for what it measured.
    anira::SessionElement& session = handler.m_manager->session();
    const anira::CustomLatencies latencies = anira::capi::latencies_of(prepared_contract, model);
    const auto size_session = [&](const anira::TimeEstimate& budget) {
        handler.m_manager->set_budget(budget);
        handler.m_manager->prepare(latencies, ring_dtypes);
        // What the latency getters answer from: the figures of this sizing.
        publish_latencies(handler);
        // The session's structs exist now, and its rings are sized in their stream ports, and no
        // chunk exists: the processor binds to the session (the plan table included: what a ctx
        // reports for a chunk is the engine and the provider of the plan it was stamped with).
        processor_runner->bind(session);
        // The entries of the session, what anira_processor_ctx.entry indexes and
        // anira_handler_num_entries answers: the processor's prepare (below) sizes its scratch by
        // it.
        handler.m_num_entries.store(processor_runner->num_entries(), std::memory_order_relaxed);

        // What the driver thread knows per Streamed slot, on its stream port: the dtype a host
        // block must carry (the resolved ring dtype), the channel count of a host block and the
        // most samples it may carry (one host block of host_block_max on the slot's stream, from
        // the block in hops the session's prepare computed); then the empty tensors of the slot
        // signature and the arrays the single-tensor forms stage their tensor in, which start
        // as copies of them. A Static slot has no ring and no host block: its entry of either
        // array stays the empty tensor, and its tensors are checked against the static port's
        // value. A State slot has neither a ring nor a value: its entry is an empty tensor
        // nothing ever replaces.
        const anira::LatencyCalculator::Rational block_hops = session.hard_stream().m_block_hops;
        const auto stream_of = [&block_hops](anira::capi::StreamPort& stream,
                                             const anira::capi::DerivedSpec& spec,
                                             anira_dtype ring_dtype) {
            const auto hop = static_cast<size_t>(spec.m_hop);
            stream.m_ring_dtype = ring_dtype;
            stream.m_channels = hop > 0 ? static_cast<uint32_t>(spec.m_channels) : 1U;
            stream.m_max_samples = anira::LatencyCalculator::block_samples(block_hops, hop);
        };
        for (uint32_t slot = 0; slot < handler.m_num_inputs; ++slot) {
            auto* stream = std::get_if<anira::capi::StreamPort>(&handler.m_input_ports[slot]);
            if (stream == nullptr) { continue; }
            stream_of(*stream, prepared.m_inputs[slot], ring_dtypes.m_inputs[slot]);
        }
        for (uint32_t slot = 0; slot < handler.m_num_outputs; ++slot) {
            auto* stream = std::get_if<anira::capi::StreamPort>(&handler.m_output_ports[slot]);
            if (stream == nullptr) { continue; }
            stream_of(*stream, prepared.m_outputs[slot], ring_dtypes.m_outputs[slot]);
        }
        handler.m_signature.m_inputs.m_empty =
            empty_tensors(handler.m_input_ports, ring_dtypes.m_inputs);
        handler.m_signature.m_outputs.m_empty =
            empty_tensors(handler.m_output_ports, ring_dtypes.m_outputs);
        handler.m_staged_inputs = handler.m_signature.m_inputs.m_empty;
        handler.m_staged_outputs = handler.m_signature.m_outputs.m_empty;
    };

    // The contract's warm-up (validate refused a MEASURED budget without one): what decides each
    // plan's inference time, and with it a MEASURED budget. The model's figure comes first
    // (known_figures): a plan that has one runs no pass. This session's pass calls the
    // processor, so its plans' figures are the handler's own key's.
    const bool measured = prepared_hard.m_budget == ANIRA_BUDGET_MEASURED;
    const auto num_plans = static_cast<uint32_t>(handler.m_plans.size());
    KnownFigures figures =
        known_figures(handler, session, handler.m_plans, prepared_hard, /*with_hooks=*/true);
    // The first sizing: the explicit budget for every window; under a MEASURED one, when every plan
    // has a figure (no pass: this is the only sizing), the estimate covering every plan's (D34:
    // the slowest plan's figure where the calls run one window), else for the pass the smallest
    // figure there is above the sizing's instant-inference tolerance (LatencyCalculator::
    // pass_sizing_ms: it sizes the session as every figure below the first struct edge does, so
    // the second sizing below usually keeps the entry count). An inline session is sized at an
    // inference time of 0 both times: a call collects its own inferences, so the latency has no
    // queue term, the entry count never moves and the user code is prepared once; the rows keep
    // the plans' budgets and figures, which the verdict reads. A hybrid session is sized as a
    // worker's, from the figure (QH15'), its count of parallel inferences k: the entry count may
    // move between the two sizings, and the user code is then prepared again, as for worker.
    anira::TimeEstimate first_budget = anira::TimeEstimate::flat(
        session.uses_inference_threads() ? prepared_hard.m_budget_ms : 0.0);
    if (measured && session.uses_inference_threads()) {
        first_budget =
            anira::TimeEstimate::flat(anira::LatencyCalculator::pass_sizing_ms(prepared_hard));
        if (!figures.m_pass) {
            for (const PlanMeasurement& known : figures.m_measurements) {
                first_budget = anira::TimeEstimate::covering(first_budget,
                                                             estimate_of(known.m_figure.m_figure));
            }
        }
    }
    size_session(first_budget);

    // The declared host-end domain per slot (validate refused a name that is no tensor's and,
    // in this pre-release, any domain but host memory): what the slot rows report, and the
    // domain of every declared State pair, set while no chunk exists.
    const anira::capi::HostDomains host_domains =
        anira::capi::host_domains_of(prepared_contract, model);
    set_state_domains(handler.m_input_ports, host_domains);
    // The report: its plan rows carry the budget of the contract, which reads 0 under a MEASURED
    // budget until the pass measured it, and no measurement yet (the real-time factor of the
    // declared budget, UNMEASURED: a prepare without a warm-up keeps that); a plan that reuses the
    // model's figure has it already.
    for (uint32_t plan = 0; plan < num_plans; ++plan) {
        set_measurement(handler.m_plans[plan].m_info,
                        figures.m_measurements[plan],
                        prepared,
                        prepared_hard,
                        parallel_of(session, loaded_of(session, plan)));
    }
    // The report of this prepare: the handler's first report object, which unprepare emptied
    // (a handler's first prepare makes it).
    if (handler.m_reports.empty()) {
        handler.m_reports.push_back(std::make_unique<anira_plan_report>());
    }
    anira_plan_report& report = *handler.m_reports.front();
    build_report(handler,
                 session,
                 report,
                 prepared_contract,
                 anira::capi::pipeline_consumers(&facts.m_processors, &facts.m_engines),
                 host_domains);
    // Under a driver ratio above 0 the ordinary entries wait for their block, whatever runs the
    // inferences. What is checked: the context starts no inference threads of its own, so only a
    // host thread that lends itself (anira_inference_thread_run_loop, or
    // anira_inference_thread_execute concurrently) can run them. An inline handler waits for
    // nothing: its calls run their inferences themselves.
    if (session.uses_inference_threads() && prepared_hard.m_driver_ratio > 0.0 &&
        anira::Core::prospective_realtime_work_threads(handler.m_context->m_config) == 0) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "anira_handler_prepare: driver_ratio %g, and the context starts no "
                          "inference threads of its own: the ordinary Hard entries wait up to "
                          "that share of each block for inferences that only a host thread "
                          "lending itself through anira_inference_thread_run_loop or "
                          "anira_inference_thread_execute can run; without one every such block "
                          "is a miss after the wait",
                          prepared_hard.m_driver_ratio);
    }
    // The getters answer from here on: the report and the resolved driver ratio first, then the
    // flag they check first (the entries and the latencies were stored by the sizing above, the
    // selection by build_plans).
    handler.m_driver_ratio.store(prepared_hard.m_driver_ratio, std::memory_order_relaxed);
    handler.m_execution.store(prepared_hard.m_execution, std::memory_order_relaxed);
    handler.m_scheduling.store(prepared_contract.m_scheduling, std::memory_order_relaxed);
    handler.m_published_report.store(&report, std::memory_order_release);
    handler.m_prepared.store(true, std::memory_order_release);

    // The shared prepare record (PrepareRecord), the same for every registered engine of the
    // plan table and for the processor: the handler, the report that now exists, the entry
    // count, a template of the model end of every slot, the canonical names and the flags of
    // this prepare, valid for the duration of the calls below. The handler counts as prepared
    // while they run, so its getters answer (the entry count among them); no driver thread
    // runs (prepare overlaps no other entry).
    PrepareRecord record(handler, model, prepared, session, host_domains, report, 0U);
    anira_prepare_info& info = record.m_info;

    // The user code of the prepare, in this order, with the record:
    // - every registered engine's plan gets this session's prepared handle (the core made the
    //   other plans' at the session's create): the engine's prepare, on this thread;
    // - last, the processor's prepare function, when it has one (its init ran above, before the
    //   models loaded).
    // A refused prepare (a StatusError naming the engine; a processor's status other than
    // ANIRA_OK) fails this prepare, and the caller unprepares the handler, which gives the
    // handles made so far back with the session; the processor's unprepare is not owed for a
    // refused prepare.
    prepare_user_code(handler, session, info, processor, *processor_runner);

    if (figures.m_pass) {
        // The pass, plan by plan in table order, for every plan without the model's figure, the
        // selected one or not, so that a plan selected later runs at the budget the session is
        // sized for. A plan's key is claimed for its pass alone: a prepare of the same model on
        // another thread waits for the figure instead of measuring twice, and one that stored it
        // meanwhile is reused. A failed inference or one that never completes fails the prepare
        // (Core::warm_up_plan), and the claim goes back unpublished.
        anira::TimeEstimate covering;
        for (uint32_t plan = 0; plan < num_plans; ++plan) {
            PlanMeasurement& measurement = figures.m_measurements[plan];
            if (measurement.m_source == PlanMeasurement::Source::None) {
                measurement =
                    measure_plan(*handler.m_manager, plan, figures.m_keys[plan], prepared_hard);
            }
            // The estimate covering every plan's at each window (D34): the slowest plan's figure
            // where the calls run one window.
            covering =
                anira::TimeEstimate::covering(covering, estimate_of(measurement.m_figure.m_figure));
            // A MEASURED plan's budget is its figure (where the calls vary in length its largest
            // window's); the session runs the estimate covering every plan's. The row takes the
            // figure, its real-time factor and its verdict.
            anira_plan_info& row = handler.m_plans[plan].m_info;
            set_measurement(row,
                            measurement,
                            prepared,
                            prepared_hard,
                            parallel_of(session, loaded_of(session, plan)));
            report.m_plans[plan] = row;
        }
        // The session again, sized for what the pass measured (an explicit budget sizes it as
        // before: the timings are only reported). This is the same session: its plan table and
        // its prepared handles stay. Its prepare drains, bumps the generation (every stateful
        // model's engine is reset at the stream's first inference) and rebuilds the struct pool, so
        // nothing of the pass survives in it; the processor binds again.
        const uint32_t pass_entries = handler.m_num_entries.load(std::memory_order_relaxed);
        size_session(!session.uses_inference_threads() ? anira::TimeEstimate::flat(0.0)
                     : measured                        ? covering
                                : anira::TimeEstimate::flat(prepared_hard.m_budget_ms));
        // The user code saw the record of the pass's sizing: when the entry count moved, it is
        // unprepared and prepared again with the final one (the documented re-prepare sequence,
        // inside this one call). Below the first struct edge nothing moves, and the first prepare
        // stands.
        const uint32_t final_entries = handler.m_num_entries.load(std::memory_order_relaxed);
        if (final_entries != pass_entries) {
            for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : session.m_plans) {
                if (slot->m_registered) { slot->m_prepared.reset(); }
            }
            unprepare_processor(handler);
            info.num_entries = final_entries;
            prepare_user_code(handler, session, info, processor, *processor_runner);
        }
        // The pass fed the declared state: both buffers of every pair start the stream at zeros
        // again, and the port forgets the pass's generation.
        zero_state_ports(handler);
    }

    // Inline over a flexible window: every call fits its period, or the prepare fails (auto's
    // own inline build checks its plans against the driver ratio below instead).
    if (!auto_inline) {
        refuse_unfit_inline_calls("contract", handler, handler.m_plans, 0, prepared, prepared_hard);
    }

    // Auto's inline build stands only where every plan's figure fits; the first plan whose
    // figure does not is why the caller builds the handler again as worker. Nothing of this
    // build is logged or published yet; what its pass measured stays the model's figure. The
    // plans are the table's, in its order: the derivations' after the edge cost (build_plans).
    if (auto_inline) {
        double largest = 0.0;
        uint32_t plan = 0;
        for (size_t variant = 0; variant < handler.m_variant_derived.size(); ++variant) {
            for (const anira::capi::PlanKey& key : handler.m_variant_derived[variant].m_plans) {
                const PlanMeasurement& measurement = figures.m_measurements[plan];
                const anira_plan_info& row = handler.m_plans[plan].m_info;
                const AutoLoad found = auto_load_of(plan_key_label(handler, variant, key),
                                                    estimate_of(row),
                                                    figure_words(measurement.m_source),
                                                    prepared,
                                                    prepared_hard);
                if (!found.m_fits) { return {.m_prepared = false, .m_misfit = found.m_misfit}; }
                largest = std::max(largest, found.m_load);
                ++plan;
            }
        }
        log_auto_execution(ANIRA_EXECUTION_INLINE,
                           auto_fit_words(largest, prepared_hard.m_driver_ratio));
    }

    log_measurement(handler, figures.m_measurements);
    log_report(handler);
    const uint32_t suppressed = handler.m_rt.rearm();
    if (suppressed > 0) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "anira_handler_prepare: %u real-time failures were suppressed since "
                          "the last prepare or reset",
                          suppressed);
    }
    // The rows the selection entries resolve in, final now (the pass wrote its figures into
    // them): published before the entries run.
    publish_plan_rows(handler);
    // Every callback of this prepare returned and every plan has its prepared handle: the
    // Hard entries and reset run from here on (the getters answered since m_prepared above,
    // for the callbacks).
    handler.m_runnable.store(true, std::memory_order_release);
    return {};
}

// ==== the report enumerators ==================================================================

// The enumerate_records convention of context.cpp: NULL count -> INVALID_ARGUMENT, an
// element_size below the record's fixed head -> INVALID_ARGUMENT, NULL out -> the count,
// a short out -> ANIRA_INCOMPLETE; min(element_size, sizeof(T)) bytes per row at the
// caller's stride.
template <class T>
anira_status enumerate_rows(const std::vector<T>& rows,
                            uint32_t head,
                            uint32_t element_size,
                            uint32_t* count,
                            T* out) noexcept {
    if (count == nullptr || element_size < head) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const auto total = static_cast<uint32_t>(rows.size());
    if (out == nullptr) {
        *count = total;
        return ANIRA_OK;
    }
    const uint32_t capacity = *count;
    const uint32_t written = std::min(capacity, total);
    const size_t bytes = std::min<size_t>(element_size, sizeof(T));
    auto* destination = reinterpret_cast<unsigned char*>(out);
    for (uint32_t i = 0; i < written; ++i) {
        std::memcpy(destination + static_cast<size_t>(i) * element_size, &rows[i], bytes);
    }
    *count = total;
    return capacity < total ? ANIRA_INCOMPLETE : ANIRA_OK;
}

// The control lock of a handler for the length of one control entry (anira_handler::m_control),
// with the thread that holds it recorded for that time. The caller is not the holder: a control
// entry called from a callback of the locked region, on the holding thread, is refused before
// it gets here (holds_control), since the mutex is not recursive and the entry must not run
// inside another.
class ControlScope {
public:
    explicit ControlScope(anira_handler& handler) : m_handler(handler) {
        handler.m_control.lock();
        handler.m_control_holder.store(anira::detail::this_thread_identity(),
                                       std::memory_order_release);
    }
    ~ControlScope() {
        m_handler.m_control_holder.store(anira::detail::ThreadIdentity{},
                                         std::memory_order_release);
        m_handler.m_control.unlock();
    }
    ControlScope(const ControlScope&) = delete;
    ControlScope& operator=(const ControlScope&) = delete;
    ControlScope(ControlScope&&) = delete;
    ControlScope& operator=(ControlScope&&) = delete;

private:
    anira_handler& m_handler;
};

// The refusal of a control entry that reenters its handler from inside the handler's own work:
// - from inside a callback of a control entry of the same handler (an engine's or a processor's
//   init, load, prepare, unprepare or unload, which runs on the thread that holds the control
//   lock), where it would wait for itself and must not run inside the entry that called it;
// - from inside a driver-thread entry of the same handler (a processor's phase or hook, or the
//   miss callback, which that entry runs on the driver thread, inside its call under inline
//   execution), where a removal would wait for the slot of the plan table this very thread
//   holds, and a prepare or a destroy would tear down what the entry runs on;
// - on an inference thread while it runs a chunk of a session of the same handler (a
//   processor's inference hook, an engine's call), where a removal of the chunk's variant would
//   wait for the chunk's count on its plan slot, a prepare for the session's quiesce, and any of
//   them for a control entry of another thread that waits for the chunk (#307).
void refuse_reentry(const anira_handler& handler, const char* entry) {
    if (inside_driver_entry(handler)) {
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          std::string(entry) +
                              ": called from inside a driver-thread entry of the same handler (a "
                              "processor's phase or hook, or the miss callback, which run on the "
                              "driver thread inside its call); a control entry runs on a control "
                              "thread, beside the stream");
    }
    if (inside_chunk(handler)) {
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          std::string(entry) +
                              ": called on an inference thread inside a chunk of the same "
                              "handler's session (a processor's inference hook, or an engine's "
                              "call, which run there inside the chunk), which the call could wait "
                              "for; a control entry runs on a control thread, beside the stream");
    }
    if (!holds_control(handler)) { return; }
    throw StatusError(ANIRA_ERROR_INVALID_STATE,
                      std::string(entry) +
                          ": called from inside a callback of a control entry of the same "
                          "handler (anira_handler_prepare, anira_handler_add_variant, "
                          "anira_handler_remove_variant, anira_handler_destroy), which runs on "
                          "this thread; a callback may call the handler's getters");
}

// ==== the variants of a handler ===============================================================

// The session a prepared handler plays: a Hard handler's (its manager's), an Async handler's (its
// job session's). A session exists exactly while the handler is prepared (unprepare releases it).
const std::shared_ptr<anira::SessionElement>& live_session(const anira_handler& handler) noexcept {
    return handler.m_manager != nullptr ? handler.m_manager->shared_session()
                                        : handler.m_jobs->shared_session();
}

// Whether the handler is prepared: it has a session (live_session()).
bool has_session(const anira_handler& handler) noexcept {
    return handler.m_manager != nullptr || handler.m_jobs != nullptr;
}

// A variant that joins the handler's inference stage, for the length of the call that adds it:
// the model as the last variant of the pipeline copy, so that everything that reads a variant
// by its index reads the new one as it reads the others, and the default candidate set grown
// by its entries (what anira_pipeline_add_inference would have built with the variant in its
// list; named candidates stay as they are). Unless commit() ran, the destructor takes both
// back, and with them what the call appended behind: the variant's derivation and the ids the
// call copied into the handler's store, so the handler is as it was. Nothing here is read by
// another thread: the pipeline copy, the derivations and the store are the control side's.
class PendingVariant {
public:
    PendingVariant(anira_handler& handler, const anira_model_config& model)
        : m_handler(handler)
        , m_index(handler.m_pipeline.m_variants.size())
        , m_num_derived(handler.m_variant_derived.size())
        , m_num_strings(handler.m_plan_strings.size()) {
        anira_pipeline& pipeline = handler.m_pipeline;
        // Everything that may throw before anything of the handler changes.
        std::vector<anira::capi::Candidate> candidates = pipeline.m_candidates;
        if (pipeline.m_default_set) {
            std::vector<const anira::capi::ModelEntry*> rows;
            rows.reserve(model.m_models.size());
            for (const anira::capi::ModelEntry& row : model.m_models) { rows.push_back(&row); }
            append_default_candidates(candidates, rows);
        }
        pipeline.m_variants.push_back(anira::capi::clone_model_config(model));
        m_candidates = std::exchange(pipeline.m_candidates, std::move(candidates));
    }
    ~PendingVariant() {
        if (m_committed) { return; }
        m_handler.m_pipeline.m_variants.pop_back();
        m_handler.m_pipeline.m_candidates = std::move(m_candidates);
        while (m_handler.m_variant_derived.size() > m_num_derived) {
            m_handler.m_variant_derived.pop_back();
        }
        while (m_handler.m_plan_strings.size() > m_num_strings) {
            m_handler.m_plan_strings.pop_back();
        }
    }
    PendingVariant(const PendingVariant&) = delete;
    PendingVariant& operator=(const PendingVariant&) = delete;
    PendingVariant(PendingVariant&&) = delete;
    PendingVariant& operator=(PendingVariant&&) = delete;

    /// The variant's index: the next one of the stage.
    size_t index() const noexcept { return m_index; }
    /// The call succeeded: the variant stays.
    void commit() noexcept { m_committed = true; }

private:
    anira_handler& m_handler;
    size_t m_index;
    size_t m_num_derived;
    size_t m_num_strings;
    std::vector<anira::capi::Candidate> m_candidates;  ///< the set before the call
    bool m_committed = false;
};

// What both forms of anira_handler_add_variant check of the variant they bring (`variant`, the
// pending one of the pipeline copy), as a prepare checks every variant: the model through the
// validator under `contract` (NULL: the structural rules alone, as anira_handler_create runs
// them), its form against the first variant's (`first_derived`, the first variant's derivation
// under the same `contract`), and its plans' providers against the answers the handler kept at
// create (no query runs here). The variant's derivation.
anira::capi::Derived derive_added_variant(anira_handler& handler,
                                          size_t variant,
                                          const anira_contract* contract,
                                          const anira::capi::Derived& first_derived,
                                          const anira::capi::ProcessorFacts& processors,
                                          const anira::capi::EngineFacts& engines) {
    const anira_pipeline& pipeline = handler.m_pipeline;
    anira::capi::Derived derived =
        validate_variant(pipeline, variant, contract, processors, engines);
    const size_t first = pipeline.first_variant();
    anira::capi::check_same_form(pipeline.m_variants[first],
                                 first_derived,
                                 pipeline.m_variants[variant],
                                 derived,
                                 variant,
                                 first);
    check_providers(*handler.m_context,
                    pipeline,
                    variant,
                    derived,
                    handler.m_query_answers,
                    anira::capi::QueryUse::Reuse);
    // Under the prepared contract a flexible window's promise too, under the execution the
    // prepare resolved (an add never resolves it again).
    if (const anira::capi::HardContract* hard = contract != nullptr ? contract->hard() : nullptr) {
        check_per_call_lengths(pipeline, variant, derived, hard->m_execution);
    }
    return derived;
}

// anira_handler_add_variant on an unprepared handler: the variant's checks without a contract
// (derive_added_variant). A derivation the handler still holds is one of an earlier prepare,
// made under that prepare's contract, so the first variant's is made here, under the same
// structural rules as the new one's. The variant joins the pipeline copy; the next prepare
// builds it, so its derivation is not kept. Its index.
size_t add_variant_unprepared(anira_handler& handler, const anira_model_config& model) {
    const anira::capi::ProcessorFacts processors =
        anira::capi::processor_facts(handler.m_pipeline.m_processor.get());
    const anira::capi::EngineFacts engines =
        anira::capi::engine_facts(handler.m_pipeline.m_engines);
    PendingVariant pending(handler, model);
    const size_t variant = pending.index();
    const anira_pipeline& pipeline = handler.m_pipeline;
    const anira::capi::Derived first_derived =
        validate_variant(pipeline, pipeline.first_variant(), nullptr, processors, engines);
    static_cast<void>(
        derive_added_variant(handler, variant, nullptr, first_derived, processors, engines));
    pending.commit();
    return variant;
}

// The session of a live build: where anira_handler_add_variant loads, prepares and measures the
// plans of its variant beside the playing stream. It has the handler's form and nothing of the
// handler's stream: ports of its own (its rings, its Static values, its State buffers), a
// processor runner of its own over them WITHOUT the pipeline's processor, and a latch and a
// selection of its own (the session's). So a warm-up inference of the build never touches a
// chunk, a ring or a State pair of the playing stream, records nothing into the handler's
// rt_error, and never calls the processor: its hooks would run beside the stream's with the
// handler's one prepared pointer (a stateful handler's run one at a time, and a hook may hold
// the stream's own state). The plan slots the build made move into the handler's session when
// the call succeeds; what is left (the rings, the chunk pool, the state, a slot that did not
// move) goes with this object: the manager first, which releases the session.
struct BuildSession {
    /// The two port vectors of the handler's form, built as anira_handler_create builds the
    /// handler's (build_ports): complete before the runner below looks at them.
    struct FormPorts {
        FormPorts(const anira_handler& handler, const anira_model_config& model)
            : m_inputs(handler.m_num_inputs), m_outputs(handler.m_num_outputs) {
            build_ports(model, handler.m_derived, m_inputs, m_outputs);
        }
        anira::capi::Ports m_inputs;
        anira::capi::Ports m_outputs;
    };

    BuildSession(const anira_handler& handler, const anira_model_config& model)
        : m_ports(handler, model) {}

    FormPorts m_ports;
    /// No processor: the default bodies, and the library's own binding of the State pairs.
    anira::capi::ProcessorRunner m_runner{nullptr, m_ports.m_inputs, m_ports.m_outputs};
    std::unique_ptr<anira::InferenceManager> m_manager;  ///< last: the session goes first
};

// A plan of a variant as a message names it: its entry and its backend.
std::string plan_label(const anira_handler& handler, const anira::capi::Plan& plan) {
    const anira::capi::ModelEntry& row =
        handler.m_pipeline.m_variants[plan.m_variant].m_models[plan.m_row];
    return "models[" + std::to_string(plan.m_row) + "] on " +
           anira::capi::backend_label(
               row.m_engine,
               row.m_engine_id,
               static_cast<anira_provider>(plan.m_info.provider),
               plan.m_info.provider_id != nullptr ? plan.m_info.provider_id : "");
}

// The alignment rule of a live build: the chunks of the playing stream start on the boundary
// its prepare built them on (SessionElement::m_chunk_alignment, the largest any plan asked for
// then), and their pool cannot be rebuilt under the stream. A plan whose engine binds a
// chunk's buffers on a coarser boundary could not bind them in place and is refused.
void check_chunk_alignment(const anira_handler& handler,
                           const anira::SessionElement& live,
                           const anira::SessionElement& built,
                           const std::vector<anira::capi::Plan>& plans) {
    for (size_t plan = 0; plan < plans.size(); ++plan) {
        const anira::engine::Loaded* const loaded = loaded_of(built, plan);
        if (loaded == nullptr || loaded->buffer_alignment() <= live.m_chunk_alignment) { continue; }
        throw StatusError(ANIRA_ERROR_CONFIG,
                          "handler: " + variant_prefix(handler.m_pipeline, plans[plan].m_variant) +
                              plan_label(handler, plans[plan]) +
                              ": the engine binds a chunk's buffers on a " +
                              std::to_string(loaded->buffer_alignment()) +
                              "-byte boundary, and the chunks of the playing stream start on a " +
                              std::to_string(live.m_chunk_alignment) +
                              "-byte one, which only a prepare builds: prepare a handler whose "
                              "pipeline has the variant in its inference stage "
                              "(anira_pipeline_add_inference)");
    }
}

// The one record of an added variant whose internal latency is not the one the handler
// reports (the largest over the variants of the last prepare, which the receive rings were
// primed for): the outputs concerned, each with the variant's figure, the reported one and
// which way the variant plays against it. No refusal, and nothing changes: a prepare computes
// the latency again over the variants the handler has then.
void warn_added_latency([[maybe_unused]] const anira_handler& handler,
                        [[maybe_unused]] const anira::SessionElement& live,
                        [[maybe_unused]] size_t variant) {
#ifdef ENABLE_LOGGING
    const anira_model_config& model = handler.m_pipeline.m_variants[variant];
    std::string differing;
    for (size_t slot = 0; slot < model.m_outputs.size() && slot < live.m_internal_latency.size();
         ++slot) {
        const auto own = static_cast<size_t>(model.m_outputs[slot].m_latency);
        const size_t reported = live.m_internal_latency[slot];
        if (own == reported) { continue; }
        differing += differing.empty() ? "" : "; ";
        differing += "output slot " + std::to_string(slot) + " '" + model.m_outputs[slot].m_name +
                     "': " + std::to_string(own) + " samples, the handler reports " +
                     std::to_string(reported) + ", so the variant plays " +
                     std::to_string(own > reported ? own - reported : reported - own) +
                     " samples " + (own > reported ? "late" : "early") +
                     " against the reported latency";
    }
    if (differing.empty()) { return; }
    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                      "anira_handler_add_variant: variants[%zu] differs from the handler in its "
                      "internal latency (%s); the latency does not change in this call, and a "
                      "prepare computes it again",
                      variant,
                      differing.c_str());
#endif
}

// What a live build measured, as records of the group anira.capi: one per added plan, the
// record a prepare writes for a plan (log_plan_measurement), under the variant, the plan's
// index and its entry; then one Warning per plan whose inference time is above the budget the
// playing stream is sized for. `first` is the dense index of the first added plan.
void log_added_plans([[maybe_unused]] const anira_handler& handler,
                     [[maybe_unused]] const anira::SessionElement& live,
                     [[maybe_unused]] const std::vector<anira::capi::Plan>& plans,
                     [[maybe_unused]] const std::vector<PlanMeasurement>& measurements,
                     [[maybe_unused]] size_t first) {
#ifdef ENABLE_LOGGING
    const anira::capi::HardContract& hard = *handler.m_contract.hard();
    // Where the calls vary in length every plan's figures read an estimate per window (D34).
    const bool calls_vary = anira::capi::call_anchor_hops(handler.m_derived, hard).varies();
    for (size_t plan = 0; plan < plans.size(); ++plan) {
        const anira_plan_info& info = plans[plan].m_info;
        std::string subject = "anira_handler_add_variant: variants[";
        subject += std::to_string(info.variant);
        subject += "]: plan ";
        subject += std::to_string(first + plan);
        subject += " (";
        subject += plan_label(handler, plans[plan]);
        subject += ")";
        log_plan_measurement(subject,
                             info,
                             measurements[plan],
                             anira::capi::runs_on_driver_thread(hard.m_execution)
                                 ? "on the calling thread, beside the playing stream"
                                 : "on the inference threads, beside the playing stream",
                             handler.m_derived,
                             hard);
        if (calls_vary) { log_plan_estimate(subject, info); }
        if (info.rt_verdict == ANIRA_RT_UNMEASURED) { continue; }
        // The plan's estimate (D34) and its slowest window's time, the figure itself where the
        // calls run one window.
        const anira::TimeEstimate times = estimate_of(info);
        const double slowest_ms = times.peak();
        switch (hard.m_execution) {
            case ANIRA_EXECUTION_INLINE:
                // An inline stream is sized for no inference time: the verdict says what fits.
                break;
            case ANIRA_EXECUTION_HYBRID: {
                // A hybrid stream's latency holds the calls its batches need at the budget it is
                // sized for: a plan whose figure needs more calls than that stream's delay misses
                // where a block needs its batch's late calls, until the next prepare sizes the
                // stream for it (D9). Both delays count the pickup margin the row carries, the
                // stream's (append_plans), as the record above prints it.
                const int64_t needed =
                    anira::LatencyCalculator::hybrid_delay(handler.m_derived,
                                                           hard,
                                                           live.m_num_instances,
                                                           times,
                                                           info.pickup_margin_ms);
                const int64_t sized =
                    anira::LatencyCalculator::hybrid_delay(handler.m_derived,
                                                           hard,
                                                           live.m_num_instances,
                                                           live.hard_stream().m_budget,
                                                           info.pickup_margin_ms);
                if (needed > sized) {
                    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                                      "%s needs %.3f ms per inference, a call's batch collected "
                                      "up to %lld calls later, the hybrid stream is sized for "
                                      "%.3f ms and %lld calls; expect misses on it until the "
                                      "next prepare",
                                      subject.c_str(),
                                      slowest_ms,
                                      static_cast<long long>(needed),
                                      live.hard_stream().m_budget.peak(),
                                      static_cast<long long>(sized));
                }
                break;
            }
            case ANIRA_EXECUTION_AUTO:
            case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
            case ANIRA_EXECUTION_WORKER:
                // The stream is sized for an inference time at each window (D34): the plan's
                // estimate must lie at or below it at every one.
                if (live.hard_stream().m_budget.covers(times)) { break; }
                if (calls_vary) {
                    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                                      "%s needs more per inference than the stream is sized for at "
                                      "some window (up to %.3f ms, the stream up to %.3f ms); "
                                      "expect misses on it until the next prepare",
                                      subject.c_str(),
                                      slowest_ms,
                                      live.hard_stream().m_budget.peak());
                } else {
                    ANIRA_LOG_WARNING(anira::log_group::k_capi,
                                      "%s needs %.3f ms per inference, the stream is sized for "
                                      "%.3f ms; expect misses on it until the next prepare",
                                      subject.c_str(),
                                      slowest_ms,
                                      live.hard_stream().m_budget.peak());
                }
                break;
        }
    }
#endif
}

// What the commit of a live build publishes and writes to, made while the call can still fail
// (stage_added_plans): commit_added_plans takes it and asks for no memory. Dropped without the
// commit, it frees what it made, and the handler and its session are as they were.
struct StagedAddition {
    /// One entry per slot of the build's session, in its order: the engine id and the provider
    /// id as the handler's session holds them once it adopted m_ids (NULL for none).
    struct SlotIds {
        const char* m_engine_id = nullptr;
        const char* m_provider_id = nullptr;
    };
    std::vector<SlotIds> m_slot_ids;
    /// Those of the strings above that the handler's session does not have yet.
    anira::SessionElement::StagedIds m_ids;
    /// The session's plan table with the build's slots behind the ones it has.
    anira::SessionElement::StagedPlanTable m_table;
    /// The handler's plan rows with the new plans' behind the ones it has.
    StagedPlanRows m_rows;
};

// Everything commit_added_plans needs that can fail, which is everything it would have to
// allocate: the two published versions (the session's plan table and the handler's plan rows
// as they are once the new plans joined, staged in their RCUs with the room their publication
// takes), the ids of the new slots as the handler's session keeps them, and the room of the
// three lists the commit appends to (the session's slots, the handler's plans, its reports).
// A throw (std::bad_alloc) leaves the handler and its session as they were: what was staged
// goes with its scope, and room that was made is only room.
StagedAddition stage_added_plans(anira_handler& handler,
                                 const anira::SessionElement& built,
                                 const std::vector<anira::capi::Plan>& plans) {
    const std::shared_ptr<anira::SessionElement>& live = live_session(handler);
    StagedAddition staged;
    staged.m_slot_ids.reserve(built.m_plans.size());
    for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : built.m_plans) {
        staged.m_slot_ids.push_back(
            {.m_engine_id = staged.m_ids.stage(*live, slot->m_engine_id),
             .m_provider_id = staged.m_ids.stage(*live, slot->m_provider_id)});
    }
    anira::Core::reserve_plan_slots(live, built.m_plans.size());
    staged.m_table = live->stage_plans(built.m_plans);
    handler.m_plans.reserve(handler.m_plans.size() + plans.size());
    staged.m_rows = stage_plan_rows(handler, plans);
    handler.m_reports.reserve(handler.m_reports.size() + 1);
    return staged;
}

// The last step of a live build, when nothing can fail any more: the plans join the playing
// handler. Their slots (the loaded model and the prepared handle of each) move from the build's
// session into the handler's, at the dense indices the rows get, and what the stream reads is
// published in the order that keeps every selectable index valid: the session's table first
// (the driver thread could stamp the new plans, but nobody can select them), the handler's
// rows second (the selection entries see them), then the report. A slot goes into the handler's
// list before it leaves the build's, so that a registered session's list holds its model at
// every moment (another handler that releases the same model never drops its pool entry in
// between); it starts the stream's life as a plan does after a prepare: the ids it reports are
// the handler's session's own strings, and its engine's first inference there is the first of a
// new stream (the pass ran on it).
//
// noexcept, and it is: between the first publication and the last there is no way back, so
// nothing in here allocates. Both versions it publishes, the ids and the room of every list it
// appends to are `staged`'s (stage_added_plans); a publication is thl::RCU::commit(), which
// swaps the pointer and retires the old version into room its stage made.
void commit_added_plans(anira_handler& handler,
                        const std::shared_ptr<anira::SessionElement>& built,
                        const std::vector<anira::capi::Plan>& plans,
                        std::unique_ptr<anira_plan_report> report,
                        StagedAddition&& staged) noexcept {
    const ProbedScope scope(handler, anira::capi::AllocationScope::Commit);
    const std::shared_ptr<anira::SessionElement>& live = live_session(handler);
    live->adopt_ids(std::move(staged.m_ids));
    for (uint32_t plan = 0; plan < built->m_plans.size(); ++plan) {
        const std::shared_ptr<anira::SessionElement::PlanSlot> slot = built->m_plans[plan];
        slot->m_engine_id = staged.m_slot_ids[plan].m_engine_id;
        slot->m_provider_id = staged.m_slot_ids[plan].m_provider_id;
        slot->m_engine_generation = anira::SessionElement::k_no_generation;
        slot->m_engine_state_epoch = 0;
        [[maybe_unused]] const uint32_t index = anira::Core::add_plan_slot(live, slot);
        assert(index == handler.m_plans.size() + plan && "the two plan tables left their order");
        static_cast<void>(anira::Core::take_plan_slot(built, plan));
    }
    live->commit_plans(std::move(staged.m_table));
    handler.m_plans.insert(handler.m_plans.end(), plans.begin(), plans.end());
    handler.m_plan_rows.commit(std::move(staged.m_rows));
    handler.m_reports.push_back(std::move(report));
    handler.m_published_report.store(handler.m_reports.back().get(), std::memory_order_release);
}

// anira_handler_add_variant on a prepared handler, step by step; any throw leaves the handler
// as it was (the pending variant, the build's session and the report go with their scopes) and
// publishes nothing. The variant's index.
size_t add_variant_live(anira_handler& handler, const anira_model_config& added) {
    static constexpr const char* k_entry = "anira_handler_add_variant";
    const anira::capi::ProcessorFacts processors =
        anira::capi::processor_facts(handler.m_pipeline.m_processor.get());
    const anira::capi::EngineFacts engines =
        anira::capi::engine_facts(handler.m_pipeline.m_engines);
    const anira_contract& contract = handler.m_contract;
    const anira::capi::HardContract& hard = *contract.hard();
    const anira::SessionElement& live = handler.m_manager->session();

    // The variant's checks under the contract of the last prepare (derive_added_variant): its
    // form against the handler's, which is the first variant's derivation under that contract.
    // Its derivation joins the handler's, behind every variant's the handler has.
    PendingVariant pending(handler, added);
    const size_t variant = pending.index();
    const anira_model_config& model = handler.m_pipeline.m_variants[variant];
    handler.m_variant_derived.push_back(
        derive_added_variant(handler,
                             variant,
                             &contract,
                             handler.m_variant_derived[handler.m_pipeline.first_variant()],
                             processors,
                             engines));
    // An inline handler's added plans run on its driver thread too, whether the host forced
    // inline or auto chose it: none on a JavaScript engine.
    if (hard.m_execution == ANIRA_EXECUTION_INLINE) {
        refuse_javascript_engines_inline(handler,
                                         variant,
                                         handler.m_variant_derived[variant],
                                         "handler",
                                         hard.m_requested_execution);
    }

    // The report of the call, declared ahead of the build's session, which it outlives: an
    // engine whose prepare kept the record's report pointer may read it in its unprepare.
    std::unique_ptr<anira_plan_report> report;

    // The build's session over the new variant's plans alone, sized by what the playing stream
    // is sized by (its instance count, its internal latency), so that it has the stream's entry
    // count when it is prepared. The new variant of a shared handler declares the max_instances
    // the stream's count was resolved from (the form rule, checked above), so its loaded models
    // are resolved from the same value (parallel_of names the one case in which the result
    // differs); a stateful handler's count is 1 whatever a variant declares.
    // Core::create_session loads the models (a model the pool has is shared) and makes the
    // prepared handles of the built-in engines' plans. A plan above the contract's edge cost
    // leaves the variant's table, as at prepare.
    // A hybrid stream's count is k, its shared slots plus the driver thread's executor: the
    // build's session is given the slots, and Core::create_session adds the executor again.
    uint32_t max_instances = live.m_num_instances;
    switch (live.execution()) {
        case ANIRA_EXECUTION_HYBRID: max_instances = live.m_num_instances - 1; break;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER:
        case ANIRA_EXECUTION_INLINE: break;
    }
    const anira::VariantBounds bounds{.m_internal_latency = live.m_internal_latency,
                                      .m_max_instances = max_instances};
    BuildSession build(handler, model);
    const auto make_session = [&] {
        std::vector<anira::engine::PlanRequest> requests;
        append_plan_requests(handler, variant, handler.m_variant_derived[variant], hard, requests);
        return std::make_unique<anira::InferenceManager>(handler,
                                                         build.m_runner,
                                                         bounds,
                                                         handler.m_derived,
                                                         hard,
                                                         std::move(requests),
                                                         handler.m_context->m_config);
    };
    build.m_manager = make_session_within_edge_cost(handler,
                                                    variant,
                                                    variant + 1,
                                                    contract.m_edge_cost,
                                                    k_entry,
                                                    make_session);
    anira::SessionElement& built = build.m_manager->session();
    // The build runs under the handler's scheduling pair, as its playing session does.
    built.m_priority = handler.m_scheduling.load(std::memory_order_relaxed).m_value;

    // The rows of the new plans, in the build's order, which is the order they join the table in.
    std::vector<anira::capi::Plan> plans;
    append_plans(handler, variant, built, 0, hard, plans);
    check_chunk_alignment(handler, live, built, plans);
    const auto num_plans = static_cast<uint32_t>(plans.size());
    const size_t first_index = handler.m_plans.size();

    // What is known of each plan's inference time before any pass: the model's figure, when the
    // contract warms up (known_figures). The pass of a build does not call the processor
    // (BuildSession), so its plans' figures are stored under the key without the inference
    // hooks; a figure an earlier prepare measured with them is asked for first.
    KnownFigures figures = known_figures(handler, built, plans, hard, /*with_hooks=*/false);
    // A figure without the hooks is the engine's alone, while every chunk of the stream runs
    // the hooks too. What they take is taken from the handler's rows (hook_estimate_of: the
    // last prepare timed them) and added to the row's figure, a reused one here and a measured
    // one behind its pass below. The row's budget under a MEASURED contract, its real-time
    // factor, its verdict and the Warning for a plan above the stream's budget follow the sum.
    // Only the entries of `figures` change, which are this call's own: the index keeps the
    // engine's figure, and a call that fails leaves nothing of the estimate anywhere.
    const HookEstimate hooks = hook_estimate_of(handler.m_plans);
    const auto set_row = [&](uint32_t plan) {
        add_hook_estimate(figures.m_measurements[plan], hooks);
        set_measurement(plans[plan].m_info,
                        figures.m_measurements[plan],
                        handler.m_derived,
                        hard,
                        parallel_of(built, loaded_of(built, plan)));
    };
    for (uint32_t plan = 0; plan < num_plans; ++plan) { set_row(plan); }

    // The new report: the rows the handler's newest one has, then the new plans', read off
    // the build's loaded models. Complete before an engine's prepare sees it; published last.
    const anira::capi::HostDomains host_domains = anira::capi::host_domains_of(contract, model);
    const std::vector<anira::capi::ExtConsumer> consumers =
        anira::capi::pipeline_consumers(&processors, &engines);
    report = copy_report(*handler.m_reports.back());
    for (uint32_t plan = 0; plan < num_plans; ++plan) {
        append_report_rows(*report,
                           handler,
                           plans[plan],
                           loaded_of(built, plan),
                           contract,
                           consumers,
                           host_domains);
    }

    // The registered engines' prepares, with the record of a live build: the playing handler,
    // its entry count, the new report. The processor is not prepared again: every variant has
    // the shapes it was prepared for.
    {
        const PrepareRecord record(handler,
                                   model,
                                   handler.m_derived,
                                   built,
                                   host_domains,
                                   *report,
                                   ANIRA_PREPARE_LIVE);
        prepare_registered_plans(built, record.m_info);
    }

    // The pass, for every plan without a figure: the build's session sized as the playing one
    // is (its budget, the contract's host blocks), which gives it the stream's entry count, so
    // an engine's handle prepared for that count sees no entry beyond it.
    if (figures.m_pass) {
        set_state_domains(build.m_ports.m_inputs, host_domains);
        build.m_manager->set_budget(live.hard_stream().m_budget);
        build.m_manager->prepare(anira::capi::latencies_of(contract, model),
                                 anira::capi::ring_dtypes_of(contract, model));
        build.m_runner.bind(built);
        if (build.m_runner.num_entries() > handler.m_num_entries.load(std::memory_order_relaxed)) {
            throw StatusError(
                ANIRA_ERROR_INTERNAL,
                std::string(k_entry) + ": the build's session has " +
                    std::to_string(build.m_runner.num_entries()) +
                    " entries, more than the playing stream's " +
                    std::to_string(handler.m_num_entries.load(std::memory_order_relaxed)));
        }
        for (uint32_t plan = 0; plan < num_plans; ++plan) {
            if (figures.m_measurements[plan].m_source != PlanMeasurement::Source::None) {
                continue;
            }
            try {
                figures.m_measurements[plan] =
                    measure_plan(*build.m_manager, plan, figures.m_keys[plan], hard);
            } catch (const StatusError& failure) {
                // The pass names the plan by its index in the build's session; a caller knows
                // it by its variant and its entry.
                throw StatusError(failure.status(),
                                  "handler: " + variant_prefix(handler.m_pipeline, variant) +
                                      plan_label(handler, plans[plan]) + " (plan " +
                                      std::to_string(plan) +
                                      " of the build's own session): " + failure.what());
            }
            set_row(plan);
            report->m_plans[first_index + plan] = plans[plan].m_info;
        }
    }

    // Inline over a flexible window, forced or auto's: every call of an added plan fits its
    // period too (an add never resolves the execution again, so it cannot fall back to worker).
    refuse_unfit_inline_calls("anira_handler_add_variant",
                              handler,
                              plans,
                              first_index,
                              handler.m_derived,
                              hard);

    warn_added_latency(handler, live, variant);
    log_added_plans(handler, live, plans, figures.m_measurements, first_index);
    // The added plans run in the handler's execution, which an add never resolves again: inline or
    // hybrid, an engine without the promise is named as at the prepare, and where
    // ANIRA_EXECUTION_AUTO chose inline, a plan it would not have chosen inline for is named with
    // what it lacks.
    if (anira::capi::runs_on_driver_thread(hard.m_execution)) {
        warn_inline_plans("anira_handler_add_variant",
                          handler,
                          built,
                          plans,
                          first_index,
                          /*auto_chose_inline=*/hard.m_requested_execution == ANIRA_EXECUTION_AUTO);
    }

    // The last thing that can fail: what the commit publishes and the room it writes into.
    StagedAddition staged = stage_added_plans(handler, built, plans);

    // No inference thread is inside a job of the pass any more (a job gives its count on the
    // slot back behind its done signal): the slots move, and the handler has the variant.
    for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : built.m_plans) {
        anira::Core::wait_until_unused(*slot);
    }
    commit_added_plans(handler,
                       build.m_manager->shared_session(),
                       plans,
                       std::move(report),
                       std::move(staged));
    pending.commit();
    return variant;
}

// The session of a live build beside a prepared Async handler (add_variant_async): what
// BuildSession is to a Hard handler's, its session an Async one of the handler's class of work
// over the handler's own loads (D26), prepared and on the run list of that class only for the
// warm-up pass under a contract deadline (a ticket table of one chunk), never for a job: its plan
// slots move into the handler's session when the call succeeds, and what is left goes with this
// object.
struct AsyncBuild {
    AsyncBuild(const anira_handler& handler, const anira_model_config& model)
        : m_ports(handler, model) {}

    BuildSession::FormPorts m_ports;
    /// No processor: the default bodies of the inference hooks for the pass, the library's own
    /// binding of the State pairs over the build's own ports (the playing stream's declared
    /// state is not touched).
    anira::capi::ProcessorRunner m_runner{nullptr, m_ports.m_inputs, m_ports.m_outputs};
    std::unique_ptr<anira::capi::JobSession> m_jobs;  ///< last: the session goes first
};

// anira_handler_add_variant on a prepared Async handler, step by step, beside its jobs in flight;
// any throw leaves the handler as it was and publishes nothing. The variant's checks under the
// contract of the last prepare (derive_added_variant, a flexible Buffer window's per-call lengths
// as at prepare), its plans loaded (the handler's own loads, D26, sized for the playing session's
// instances) and prepared in a build session of their own (AsyncBuild, the edge cost applied as at
// prepare), each plan's binding of the jobs' slots (bind_job_plans) and the chunks' alignment
// checked, the rows and the report as the prepare builds them, the registered engines' prepares
// with the record of a live build, then the commit: the plans join the handler's table behind the
// others (commit_added_plans), and a submit may choose the variant from there on. Under a
// contract deadline a fixed-shape form's new plans are measured as the prepare's are (D17, the
// same verdict; warm_up_job_plans), by a pass on the build's own session before the commit; a
// dynamic form's, and every plan without a contract deadline, stay ANIRA_RT_UNMEASURED. The
// variant's index.
size_t add_variant_async(anira_handler& handler, const anira_model_config& added) {
    static constexpr const char* k_entry = "anira_handler_add_variant";
    const anira::capi::ProcessorFacts processors =
        anira::capi::processor_facts(handler.m_pipeline.m_processor.get());
    const anira::capi::EngineFacts engines =
        anira::capi::engine_facts(handler.m_pipeline.m_engines);
    const anira_contract& contract = handler.m_contract;
    const anira::SessionElement& live = handler.m_jobs->session();
    const anira::scheduler::JobForm& form = live.jobs().form();

    PendingVariant pending(handler, added);
    const size_t variant = pending.index();
    const anira_model_config& model = handler.m_pipeline.m_variants[variant];
    handler.m_variant_derived.push_back(
        derive_added_variant(handler,
                             variant,
                             &contract,
                             handler.m_variant_derived[handler.m_pipeline.first_variant()],
                             processors,
                             engines));
    check_per_call_lengths(handler.m_pipeline,
                           variant,
                           handler.m_variant_derived[variant],
                           ANIRA_EXECUTION_WORKER);

    // The report of the call, declared ahead of the build's session, which it outlives: an
    // engine whose prepare kept the record's report pointer may read it in its unprepare.
    std::unique_ptr<anira_plan_report> report;

    const anira::VariantBounds bounds{.m_internal_latency = live.m_internal_latency,
                                      .m_max_instances = live.m_num_instances};
    const uint32_t work_class = live.m_work_class;
    AsyncBuild build(handler, model);
    const auto make_session = [&] {
        std::vector<anira::engine::PlanRequest> requests;
        append_plan_requests(handler,
                             variant,
                             handler.m_variant_derived[variant],
                             RecordTemplate{.m_execution = ANIRA_EXECUTION_WORKER, .m_jobs = &form},
                             requests);
        return own_job_session(anira::Core::create_session(&handler,
                                                           build.m_runner,
                                                           bounds,
                                                           handler.m_derived,
                                                           nullptr,
                                                           std::move(requests),
                                                           handler.m_context->m_config,
                                                           nullptr,
                                                           nullptr,
                                                           work_class));
    };
    build.m_jobs = make_session_within_edge_cost(handler,
                                                 variant,
                                                 variant + 1,
                                                 contract.m_edge_cost,
                                                 k_entry,
                                                 make_session);
    anira::SessionElement& built = build.m_jobs->session();

    // The rows of the new plans, in the build's order, which is the order they join the table in.
    std::vector<anira::capi::Plan> plans;
    append_plans(handler, variant, built, 0, job_row_facts(handler, work_class), plans);
    for (anira::capi::Plan& plan : plans) { set_job_row(plan.m_info, live.jobs().parallel()); }
    check_chunk_alignment(handler, live, built, plans);
    const size_t first_index = handler.m_plans.size();
    bind_job_plans(handler, built, form, first_index);

    // The new report: the rows the handler's newest one has, then the new plans', read off the
    // build's loaded models. Complete before an engine's prepare sees it; published last.
    const anira::capi::HostDomains host_domains = anira::capi::host_domains_of(contract, model);
    report = copy_report(*handler.m_reports.back());
    const std::vector<anira::capi::ExtConsumer> consumers =
        anira::capi::pipeline_consumers(&processors, &engines);
    for (size_t plan = 0; plan < plans.size(); ++plan) {
        append_report_rows(*report,
                           handler,
                           plans[plan],
                           loaded_of(built, plan),
                           contract,
                           consumers,
                           host_domains);
    }
    set_job_windows(*report, form);

    // The registered engines' prepares, with the record of a live build: the playing handler,
    // its entry count, its form as its jobs bind it, the new report. The processor is not
    // prepared again: every variant has the shapes it was prepared for.
    {
        const anira::capi::Derived templates = job_record_form(handler.m_derived, form);
        const PrepareRecord
            record(handler, model, templates, live, host_domains, *report, ANIRA_PREPARE_LIVE);
        prepare_registered_plans(built, record.m_info);
    }

    // Under a contract deadline the pass (D17): the build's session gets a ticket table of one
    // chunk over the handler's form (the pass runs one inference at a time) and joins the run list
    // of the handler's class at its priority or nice (Core::prepare_session), where the threads of
    // that class take its inferences ahead of the playing session's queued jobs (under
    // REALTIME of those not due yet, each due at once; under NORMAL of all, the fair share
    // never charging the pass), one at a time; it runs no processor's
    // hook (figure_key without the hooks, the handler's own key asked first, then the hooks' times
    // at the prepare added: warm_up_job_plans). Its State pairs are the build's own, on the
    // contract's host domains, so nothing of the playing stream moves. A pass that fails fails
    // the call, and the build goes with its scope (Core::release_session).
    const anira::capi::AsyncContract& async = *contract.asynchronous();
    const bool measured =
        async.m_deadline_ms >= 0.0 && fixed_shape_or_warn(handler, form, WarmUpCall::Add);
    if (measured) {
        set_state_domains(build.m_ports.m_inputs, host_domains);
        built.m_priority = live.m_priority;
        built.m_nice = live.m_nice;
        built.install_jobs(
            std::make_unique<anira::scheduler::JobTable>(form,
                                                         /*parallel=*/1U,
                                                         /*max_tickets=*/1U,
                                                         handler.m_next_ticket_generation,
                                                         &handler));
        anira::Core::prepare_session(build.m_jobs->shared_session());
        build.m_runner.bind(built);
        warm_up_job_plans(handler,
                          build.m_jobs->shared_session(),
                          plans,
                          first_index,
                          *report,
                          WarmUpCall::Add,
                          async.m_deadline_ms,
                          live.jobs().parallel());
        // A warm-up inference's count on its plan slot goes back behind its model's instance,
        // after the pass read its end: the slots join the playing session with none left.
        for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : built.m_plans) {
            anira::Core::wait_until_unused(*slot);
        }
    }

    // The last thing that can fail: what the commit publishes and the room it writes into.
    StagedAddition staged = stage_added_plans(handler, built, plans);
    commit_added_plans(handler,
                       build.m_jobs->shared_session(),
                       plans,
                       std::move(report),
                       std::move(staged));
    pending.commit();
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_add_variant: variants[%zu] added with %zu plan%s (from plan "
                   "%zu), beside the jobs in flight; %s",
                   variant,
                   plans.size(),
                   plans.size() == 1 ? "" : "s",
                   first_index,
                   measured                     ? "measured against the contract's deadline"
                   : async.m_deadline_ms >= 0.0 ? "unmeasured (dynamic plans)"
                                                : "unmeasured (no contract deadline)");
    return variant;
}

// The refusals of anira_handler_remove_variant that a prepared and an unprepared handler share:
// an index that names no variant of the handler (never one, or removed before) is not found,
// and a handler keeps one variant, the stream's form being the form of its variants.
void check_removable(const anira_handler& handler, size_t variant) {
    const anira_pipeline& pipeline = handler.m_pipeline;
    if (!pipeline.has_variant(variant)) {
        throw StatusError(ANIRA_ERROR_NOT_FOUND,
                          "handler: variants[" + std::to_string(variant) + "] " +
                              (variant < pipeline.m_variants.size()
                                   ? "was removed from the handler before"
                                   : "is no variant of the handler (its inference stage has "
                                     "had " +
                                         std::to_string(pipeline.m_variants.size()) + ")"));
    }
    if (pipeline.num_variants() == 1) {
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          "handler: variants[" + std::to_string(variant) +
                              "] is the last variant of the handler, which keeps one; add the "
                              "variant that replaces it first (anira_handler_add_variant)");
    }
}

// A variant leaves the pipeline copy: its entry stays, emptied (the model's entries, bytes and
// specs are released), and its index joins the removed ones, in order, so that no other
// variant's index moves and none is given out again; its derivation, where the handler holds
// one for it, is emptied too (no plan of a later table is its). The caller reserved the room
// of the list, so nothing in here allocates: an empty config and an empty derivation are
// empty containers. Control side only: nothing of this is read by another thread.
void forget_variant(anira_handler& handler, size_t variant) noexcept {
    anira_pipeline& pipeline = handler.m_pipeline;
    pipeline.m_variants[variant] = anira_model_config{};
    pipeline.m_removed.insert(std::ranges::upper_bound(pipeline.m_removed, variant), variant);
    if (variant < handler.m_variant_derived.size()) {
        handler.m_variant_derived[variant] = anira::capi::Derived{};
    }
}

// anira_handler_remove_variant on an unprepared handler: the refusals, then the variant leaves
// the pipeline copy. Nothing is loaded, so nothing is released.
void remove_variant_unprepared(anira_handler& handler, size_t variant) {
    check_removable(handler, variant);
    handler.m_pipeline.m_removed.reserve(handler.m_pipeline.m_removed.size() + 1);
    forget_variant(handler, variant);
}

// What finish_removal publishes and writes to, made while the call can still be refused
// (stage_removal): finish_removal takes it and asks for no memory. Dropped without it, it
// frees what it made, and the handler and its session are as they were.
struct StagedRemoval {
    /// The handler's plan rows with the variant's plans marked removed.
    StagedPlanRows m_rows;
    /// The session's plan table without the variant's slots: their entries empty.
    anira::SessionElement::StagedPlanTable m_table;
    /// Room for the slots taken out of the session's list, which finish_removal holds until no
    /// chunk counts on them.
    std::vector<std::shared_ptr<anira::SessionElement::PlanSlot>> m_taken;
};

// Everything finish_removal needs that can fail, which is everything it would have to
// allocate: the two published versions (the handler's plan rows with the plans of `plans`
// marked removed and the session's plan table with their entries empty, staged in their RCUs
// with the room their publication takes), room for the slots it takes out, and the room of
// the two lists it appends to (the handler's reports, the removed variants). A throw
// (std::bad_alloc) leaves the handler and its session as they were, the variant still there
// and still running.
StagedRemoval stage_removal(anira_handler& handler, const std::vector<uint32_t>& plans) {
    StagedRemoval staged;
    staged.m_rows = stage_plan_rows(handler);
    for (const uint32_t plan : plans) {
        staged.m_rows->m_rows[plan].state = static_cast<uint32_t>(ANIRA_PLAN_REMOVED);
    }
    staged.m_table = live_session(handler)->stage_plans({}, plans);
    staged.m_taken.reserve(plans.size());
    handler.m_reports.reserve(handler.m_reports.size() + 1);
    handler.m_pipeline.m_removed.reserve(handler.m_pipeline.m_removed.size() + 1);
    return staged;
}

/// A selection finish_removal found on a plan of the variant it removes, and where it moved it.
struct MovedSelection {
    uint32_t m_from = 0;  ///< the removed plan a selection entry had stored
    uint32_t m_to = 0;    ///< the first ready plan
};

/// What finish_removal did that its caller logs (a log record allocates).
struct Removal {
    /// The selection step 2 moved, if it moved one.
    std::optional<MovedSelection> m_moved;
    /// The references of an Async handler's jobs of the variant that step 4 took off the ring.
    uint32_t m_withdrawn = 0;
};

// The part of a removal from a prepared handler that cannot be refused any more, in the order
// that keeps every index a thread can read valid at every moment (the reverse of an add's):
//
// 1. The handler's rows with the variant's plans marked removed, and the new report with them.
//    From here on no selection entry resolves to one of the plans or accepts its index. The
//    wait behind it (the rows' synchronize) is for the selection entries that read the rows
//    while the plans were ready: such an entry stores inside its lease.
// 2. A selection one of those entries left on a removed plan (a set_plan that raced the call)
//    is moved to the first ready plan, by compare-and-swap, so a selection made meanwhile
//    stands. The table still has the plans: a chunk the driver thread formed on one of them
//    in between is a chunk in flight like any other.
// 3. The session's table without the plans (their entries stay, empty: the indices are the
//    session's for its life), and the wait for the leases of the driver thread's entries and of
//    an Async handler's submits (synchronize_plans): no entry that could still stamp one of the
//    plans is running, and every job a submit stamped with one is on the session's ring (a
//    submit pushes inside its lease) or taken by a thread.
// 4. An Async handler's jobs of the plans leave the ring, their windows that no thread took cut
//    (a queued job's every one, a Streamed job's rest: a job of several windows stays at the
//    ring's head until a thread takes its last one). A job with no window in flight ends
//    CANCELLED with ANIRA_ERROR_NOT_FOUND here, its count on its plan's slot given back,
//    without its on_end: the control thread runs no function of the host's, as at a prepare or
//    a destroy, and the call that cancels it is the host's own; one with a window in flight
//    ends behind the last of them, on its inference thread, its on_end there. Their tickets stay
//    open, ended, for the host to reap. The other jobs keep their order (Core::withdraw_jobs).
//    So the wait below is for the windows a thread took before, one inference each, never for
//    the backlog.
// 5. The wait for the chunks stamped with one of the plans to leave the inference threads
//    (Core::wait_until_unused, then the run list's grace period, behind which no pick reads a
//    ring entry that named one of the plans' models). Such chunks are
//    delivered as every chunk is: their results are in their structs, whose slot nothing on
//    the driver thread reads; a job taken before runs to its end.
// 6. The release, on this thread: the prepared handle of each plan goes back (a registered
//    engine's unprepare), then its loaded model, which the pool forgets when no plan of any
//    registered session holds it any more and which dies here then (the engine's unload); a
//    model another handler, or another variant, still runs stays loaded.
// 7. The variant leaves the pipeline copy (forget_variant).
//
// noexcept, and it is: behind the first publication there is no way back, so nothing in here
// allocates (an engine's unprepare and unload are the engine's own code). Both versions it
// publishes and the room for the slots it takes and for the two lists it appends to are
// `staged`'s (stage_removal); a publication is thl::RCU::commit(), which swaps the pointer and
// retires the old version into room its stage made. `plans` are the dense indices of the
// variant's plans, `report` the new report, complete. The answer is what the caller logs, since a
// log record allocates: the selection step 2 moved, if it moved one, and the jobs step 4 ended.
Removal finish_removal(anira_handler& handler,
                       size_t variant,
                       const std::vector<uint32_t>& plans,
                       std::unique_ptr<anira_plan_report> report,
                       StagedRemoval&& staged) noexcept {
    const ProbedScope scope(handler, anira::capi::AllocationScope::Commit);
    for (const uint32_t plan : plans) {
        handler.m_plans[plan].m_info.state = static_cast<uint32_t>(ANIRA_PLAN_REMOVED);
    }
    handler.m_plan_rows.commit(std::move(staged.m_rows));
    handler.m_reports.push_back(std::move(report));
    handler.m_published_report.store(handler.m_reports.back().get(), std::memory_order_release);
    handler.m_plan_rows.synchronize();

    // The first ready plan exists: the handler keeps a variant, and a variant has a plan.
    uint32_t first_ready = 0;
    while (first_ready < handler.m_plans.size() &&
           handler.m_plans[first_ready].m_info.state != static_cast<uint32_t>(ANIRA_PLAN_READY)) {
        ++first_ready;
    }
    // At most one of the plans is the selection, and behind the synchronize no entry selects
    // one of them again.
    Removal removal;
    for (const uint32_t plan : plans) {
        uint32_t expected = plan;
        if (handler.m_selected_plan.compare_exchange_strong(expected,
                                                            first_ready,
                                                            std::memory_order_relaxed,
                                                            std::memory_order_relaxed)) {
            removal.m_moved = MovedSelection{.m_from = plan, .m_to = first_ready};
        }
    }

    const std::shared_ptr<anira::SessionElement>& session = live_session(handler);
    std::vector<std::shared_ptr<anira::SessionElement::PlanSlot>>& taken = staged.m_taken;
    for (const uint32_t plan : plans) {
        taken.push_back(anira::Core::take_plan_slot(session, plan));
    }
    session->commit_plans(std::move(staged.m_table));
    session->synchronize_plans();

    if (session->has_jobs()) { removal.m_withdrawn = anira::Core::withdraw_jobs(*session, taken); }

    for (std::shared_ptr<anira::SessionElement::PlanSlot>& slot : taken) {
        if (slot == nullptr) { continue; }
        anira::Core::wait_until_unused(*slot);
        slot->m_prepared.reset();
        std::shared_ptr<anira::engine::Loaded> loaded = std::move(slot->m_loaded);
        slot.reset();
        anira::Core::release_loaded_if_unheld(loaded);
        // The last reference when the pool let the model go: it unloads here.
        loaded.reset();
    }
    forget_variant(handler, variant);
    return removal;
}

// anira_handler_remove_variant on a prepared handler: the refusals, the new report and what
// the removal publishes (everything that can fail), then the removal itself (finish_removal).
// A call that is refused or cannot allocate changes nothing.
void remove_variant_live(anira_handler& handler, size_t variant) {
    check_removable(handler, variant);
    // The plans of the variant, by their dense indices, and the selection, which must be on
    // another variant: the stream runs the selected plan from its next chunk on. The check
    // is on the selection as it is now; one that moves onto the variant behind it is the
    // race finish_removal resolves.
    std::vector<uint32_t> plans;
    for (uint32_t plan = 0; plan < handler.m_plans.size(); ++plan) {
        if (handler.m_plans[plan].m_variant == variant) { plans.push_back(plan); }
    }
    const uint32_t selected = handler.m_selected_plan.load(std::memory_order_relaxed);
    if (selected < handler.m_plans.size() && handler.m_plans[selected].m_variant == variant) {
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          "handler: variants[" + std::to_string(variant) +
                              "] runs the selected plan " + std::to_string(selected) +
                              "; select a plan of another variant first "
                              "(anira_handler_set_variant, anira_handler_set_plan)");
    }
    std::unique_ptr<anira_plan_report> report = copy_report(*handler.m_reports.back());
    for (const uint32_t plan : plans) {
        report->m_plans[plan].state = static_cast<uint32_t>(ANIRA_PLAN_REMOVED);
    }
    // The last thing that can fail: what the removal publishes and the room it writes into.
    StagedRemoval staged = stage_removal(handler, plans);
    [[maybe_unused]] const Removal removal =
        finish_removal(handler, variant, plans, std::move(report), std::move(staged));
    if (removal.m_moved.has_value()) {
        ANIRA_LOG_WARNING(anira::log_group::k_capi,
                          "anira_handler_remove_variant: plan %u of variants[%zu] was "
                          "selected while the variant was being removed; the selection "
                          "moves to plan %u, the first ready plan",
                          static_cast<unsigned int>(removal.m_moved->m_from),
                          variant,
                          static_cast<unsigned int>(removal.m_moved->m_to));
    }
    if (handler.m_jobs != nullptr) {
        ANIRA_LOG_INFO(anira::log_group::k_capi,
                       "anira_handler_remove_variant: variants[%zu] removed with its %zu plan%s "
                       "and %u job%s cut, ended ANIRA_TICKET_CANCELLED with ANIRA_ERROR_NOT_FOUND "
                       "(one an earlier cancel or failure decided keeps it; one with a window "
                       "in flight behind it); the handler has %zu variant%s",
                       variant,
                       plans.size(),
                       plans.size() == 1 ? "" : "s",
                       static_cast<unsigned int>(removal.m_withdrawn),
                       removal.m_withdrawn == 1 ? "" : "s",
                       handler.m_pipeline.num_variants(),
                       handler.m_pipeline.num_variants() == 1 ? "" : "s");
        return;
    }
    ANIRA_LOG_INFO(anira::log_group::k_capi,
                   "anira_handler_remove_variant: variants[%zu] removed with its %zu plan%s; "
                   "the handler has %zu variant%s",
                   variant,
                   plans.size(),
                   plans.size() == 1 ? "" : "s",
                   handler.m_pipeline.num_variants(),
                   handler.m_pipeline.num_variants() == 1 ? "" : "s");
}

}  // namespace

namespace anira::capi {

void prepare_or_unprepare(anira_handler& handler, const anira_contract& contract) {
    // One control entry of the handler at a time (a destroy on another thread waits here); a
    // prepare from inside a callback of one is refused, and the handler stays as that entry
    // leaves it.
    refuse_reentry(handler, "anira_handler_prepare");
    const ControlScope control(handler);
    try {
        // The Hard reserve's places of the previous session stay counted until the new session's
        // prepare takes them over (Core::ReserveHold): no Async job starts on them in between. A
        // hold that cannot be made fails the prepare as any step does.
        const anira::Core::ReserveHold hold(&handler);
        prepare_handler(handler, contract);
    } catch (...) {
        // A failed prepare leaves the handler unprepared whatever step failed: a refused
        // contract on a prepared handler releases the previous session too.
        unprepare(handler);
        throw;
    }
}

anira_model_config clone_model_config(const anira_model_config& model) {
    anira_model_config copy;
    copy.m_models = model.m_models;
    copy.m_inputs = model.m_inputs;
    copy.m_outputs = model.m_outputs;
    copy.m_default_engine = model.m_default_engine;
    copy.m_default_engine_id = model.m_default_engine_id;
    copy.m_default_provider = model.m_default_provider;
    copy.m_default_provider_id = model.m_default_provider_id;
    copy.m_state = model.m_state;
    copy.m_max_instances = model.m_max_instances;
    copy.m_anchor = model.m_anchor;
    copy.m_ext = model.m_ext;
    copy.m_upgraded = model.m_upgraded;
    // m_legacy_contract stays null: the copy is what the handler runs, not a JSON upgrade.
    return copy;
}

std::string stream_port_refusal(const Derived& derived, const Ports& inputs, const Ports& outputs) {
    const auto side = [](const std::vector<DerivedSpec>& rows,
                         const Ports& ports,
                         const char* word) -> std::string {
        if (rows.size() != ports.size()) {
            return std::string("the ") + word + " side has " + std::to_string(ports.size()) +
                   " ports for " + std::to_string(rows.size()) + " tensors";
        }
        for (size_t slot = 0; slot < rows.size(); ++slot) {
            if (rows[slot].m_hop > 0 && !std::holds_alternative<StreamPort>(ports[slot])) {
                return std::string(word) + " slot " + std::to_string(slot) +
                       " has a stream (a hop of " + std::to_string(rows[slot].m_hop) +
                       ") but no stream port";
            }
        }
        return {};
    };
    std::string refusal = side(derived.m_inputs, inputs, "input");
    if (refusal.empty()) { refusal = side(derived.m_outputs, outputs, "output"); }
    return refusal;
}

}  // namespace anira::capi

std::vector<anira_backend_id> anira_pipeline::candidate_ids() const {
    std::vector<anira_backend_id> ids;
    ids.reserve(m_candidates.size());
    for (const anira::capi::Candidate& candidate : m_candidates) {
        anira_backend_id id = candidate.m_id;
        id.engine_id = candidate.m_engine_id.empty() ? nullptr : candidate.m_engine_id.c_str();
        id.provider_id =
            candidate.m_provider_id.empty() ? nullptr : candidate.m_provider_id.c_str();
        ids.push_back(id);
    }
    return ids;
}

bool anira_pipeline::has_variant(size_t variant) const noexcept {
    return variant < m_variants.size() && !std::ranges::binary_search(m_removed, variant);
}

size_t anira_pipeline::first_variant() const noexcept {
    size_t first = 0;
    while (first < m_variants.size() && !has_variant(first)) { ++first; }
    return first;
}

anira_pipeline::anira_pipeline(const anira_pipeline& other)
    : m_removed(other.m_removed)
    , m_candidates(other.m_candidates)
    , m_default_set(other.m_default_set)
    , m_has_inference(other.m_has_inference)
    , m_processor(other.m_processor)  // the carriers are shared, never cloned
    , m_engines(other.m_engines) {
    m_variants.reserve(other.m_variants.size());
    for (const anira_model_config& variant : other.m_variants) {
        m_variants.push_back(anira::capi::clone_model_config(variant));
    }
}

// ==== the pipeline ==========================================================================

anira_status ANIRA_CALL anira_pipeline_create(anira_pipeline** out, anira_error* err) ANIRA_NOEXCEPT
    try {
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "pipeline: NULL out");
    auto pipeline = std::make_unique<anira_pipeline>();
    *out = pipeline.release();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_pipeline_add_inference(anira_pipeline* pipeline,
                                                     const anira_model_config* const* variants,
                                                     uint32_t num_variants,
                                                     const anira_backend_id* candidates,
                                                     uint32_t num_candidates,
                                                     anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(pipeline != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: NULL pipeline");
    ANIRA_CAPI_REQUIRE(variants != nullptr && num_variants > 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: NULL or empty variant list");
    for (uint32_t i = 0; i < num_variants; ++i) {
        ANIRA_CAPI_REQUIRE(variants[i] != nullptr,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: variants[%u] is NULL",
                           i);
    }
    ANIRA_CAPI_REQUIRE(!pipeline->m_has_inference,
                       err,
                       ANIRA_ERROR_CONFIG,
                       "pipeline: a second inference stage; a pipeline holds exactly one");
    ANIRA_CAPI_REQUIRE(candidates != nullptr || num_candidates == 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: NULL candidates with num_candidates %u",
                       num_candidates);
    // The array's stride is its first record's struct_size (an array has one): every record
    // is read at it, within min(struct_size, the library's record size).
    const uint32_t stride = num_candidates > 0 ? candidates[0].struct_size : 0;
    ANIRA_CAPI_REQUIRE(num_candidates == 0 || stride >= k_backend_id_head,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: candidates[0].struct_size %u is below the record's head",
                       stride);
    for (uint32_t i = 0; i < num_candidates; ++i) {
        const anira_backend_id& id = *anira::capi::record_at(candidates, i, stride);
        ANIRA_CAPI_REQUIRE(id.struct_size == stride,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: candidates[%u].struct_size %u differs from candidates[0]'s "
                           "%u; an array has one stride",
                           i,
                           id.struct_size,
                           stride);
        // The pair's syntax, both axes under the pair rule: a built-in engine, or
        // ANIRA_ENGINE_CUSTOM with a reverse-URI id (ANIRA_ENGINE_NONE names no engine); a
        // provider of the enum, or ANIRA_PROVIDER_CUSTOM with a non-empty name. The ids are
        // readable only where the caller's record has the slot. Whether the engine serves the
        // provider is anira_handler_create's question, where the context is.
        const auto engine = static_cast<anira_engine>(id.engine);
        const char* const engine_id =
            id.struct_size >= offsetof(anira_backend_id, engine_id) + sizeof(const char*)
                ? id.engine_id
                : nullptr;
        ANIRA_CAPI_REQUIRE(anira::capi::known_engine(engine) || engine == ANIRA_ENGINE_CUSTOM,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: candidates[%u].engine %u is neither a built-in engine nor "
                           "ANIRA_ENGINE_CUSTOM",
                           i,
                           id.engine);
        ANIRA_CAPI_REQUIRE(anira::capi::engine_pair_ok(engine, engine_id),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: candidates[%u]: the engine_id is set if and only if the "
                           "engine is ANIRA_ENGINE_CUSTOM, and a custom engine id is reverse-URI "
                           "(contains a '.')",
                           i);
        const auto provider = static_cast<anira_provider>(id.provider);
        ANIRA_CAPI_REQUIRE(provider != ANIRA_PROVIDER_NONE,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: candidates[%u] names no provider (ANIRA_PROVIDER_NONE); the "
                           "CPU path is ANIRA_PROVIDER_CPU",
                           i);
        ANIRA_CAPI_REQUIRE(anira::capi::known_provider(provider),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: candidates[%u].provider %u is not a provider this header "
                           "names",
                           i,
                           id.provider);
        const char* const provider_id =
            id.struct_size >= sizeof(anira_backend_id) ? id.provider_id : nullptr;
        ANIRA_CAPI_REQUIRE(anira::capi::provider_pair_ok(provider, provider_id),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: candidates[%u]: the provider_id is set if and only if the "
                           "provider is ANIRA_PROVIDER_CUSTOM, and never empty",
                           i);
    }

    std::vector<anira::capi::Candidate> list;
    if (candidates == nullptr || num_candidates == 0) {
        // The default set: every engine this build carries, on the CPU path, plus every
        // custom engine an entry names (ANIRA_ENGINE_CUSTOM with its id), plus the provider
        // every pinned entry names, on that entry's engine, so that a pinned entry runs on its
        // pin and a neutral one on the CPU path: the union over the entries of every variant,
        // in variant order. Under it an entry for an engine this build lacks is skipped, not
        // refused (with a NULL list check_rows would refuse it), its pin included.
        std::vector<const anira::capi::ModelEntry*> rows;
        for (uint32_t i = 0; i < num_variants; ++i) {
            for (const anira::capi::ModelEntry& row : variants[i]->m_models) {
                rows.push_back(&row);
            }
        }
        for (const anira_engine engine : anira::capi::enabled_engines()) {
            anira::capi::Candidate candidate;
            candidate.m_id.engine = static_cast<uint32_t>(engine);
            candidate.m_id.provider = static_cast<uint32_t>(ANIRA_PROVIDER_CPU);
            list.push_back(std::move(candidate));
        }
        append_default_candidates(list, rows);
    } else {
        for (uint32_t i = 0; i < num_candidates; ++i) {
            const anira_backend_id* record = anira::capi::record_at(candidates, i, stride);
            anira::capi::Candidate candidate;
            std::memcpy(&candidate.m_id,
                        record,
                        std::min<size_t>(record->struct_size, sizeof(anira_backend_id)));
            // The caller's two strings are readable only when the caller's record has the
            // slot; they are owned from here on and candidate_ids() re-points at them.
            if (record->struct_size >=
                    offsetof(anira_backend_id, engine_id) + sizeof(const char*) &&
                candidate.m_id.engine_id != nullptr) {
                candidate.m_engine_id = candidate.m_id.engine_id;
            }
            if (record->struct_size >= sizeof(anira_backend_id) &&
                candidate.m_id.provider_id != nullptr) {
                candidate.m_provider_id = candidate.m_id.provider_id;
            }
            candidate.m_id.engine_id = nullptr;
            candidate.m_id.provider_id = nullptr;
            list.push_back(std::move(candidate));
        }
    }
    pipeline->m_variants.reserve(num_variants);
    for (uint32_t i = 0; i < num_variants; ++i) {
        pipeline->m_variants.push_back(anira::capi::clone_model_config(*variants[i]));
    }
    pipeline->m_default_set = candidates == nullptr || num_candidates == 0;
    pipeline->m_candidates = std::move(list);
    pipeline->m_has_inference = true;
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_pipeline_add_processor(anira_pipeline* pipeline,
                                                     const anira_processor_desc* desc,
                                                     anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(pipeline != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: NULL pipeline");
    ANIRA_CAPI_REQUIRE(desc != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "pipeline: NULL desc");
    ANIRA_CAPI_REQUIRE(desc->struct_size >= k_processor_desc_head,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: the processor's struct_size %u is below the three leading slots "
                       "{struct_size, abi_version, user_data}",
                       desc->struct_size);
    // Within the caller's struct_size, over the defaults: a slot an older header lacks reads
    // as in ANIRA_PROCESSOR_DESC_INIT.
    anira_processor_desc value = ANIRA_PROCESSOR_DESC_INIT;
    std::memcpy(&value, desc, std::min<size_t>(desc->struct_size, sizeof(anira_processor_desc)));
    value.struct_size = sizeof(anira_processor_desc);
    ANIRA_CAPI_REQUIRE(
        !ANIRA_FAILED(anira_check_abi(value.abi_version)),
        err,
        ANIRA_ERROR_ABI_VERSION,
        "pipeline: the processor was compiled against ABI 0x%08x, which this library "
        "does not serve",
        value.abi_version);
    ANIRA_CAPI_REQUIRE((value.realtime_phases & ~k_realtime_phases) == 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: the processor's realtime_phases 0x%x carry a bit of no "
                       "per-chunk phase (ANIRA_PHASE_BIT of pre_process, post_process, "
                       "before_inference, after_inference and reset is 0x%x)",
                       value.realtime_phases,
                       k_realtime_phases);
    ANIRA_CAPI_REQUIRE(value.consumed_kinds != nullptr || value.num_consumed_kinds == 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: the processor's consumed_kinds is NULL with a count of %u",
                       value.num_consumed_kinds);
    for (uint32_t i = 0; i < value.num_consumed_kinds; ++i) {
        ANIRA_CAPI_REQUIRE(value.consumed_kinds[i] != nullptr,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "pipeline: the processor's consumed_kinds[%u] is NULL",
                           i);
    }
    // One processor per pipeline: the processor owns every phase it fills for every slot, and
    // composes what it does not handle itself by calling the default bodies. Checked last, so that
    // a malformed descriptor is reported as such whatever the pipeline holds.
    ANIRA_CAPI_REQUIRE(pipeline->m_processor == nullptr,
                       err,
                       ANIRA_ERROR_INVALID_STATE,
                       "pipeline: the pipeline already has a processor; a pipeline holds at most "
                       "one, which composes the default bodies itself");
    // The carrier copies the kinds.
    pipeline->m_processor = std::make_shared<anira::capi::ProcessorCarrier>(value);
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_custom_engine_create(const char* engine_id,
                                                   const anira_engine_desc* desc,
                                                   anira_custom_engine** out,
                                                   anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(engine_id != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: NULL engine_id");
    // The engine's name for its whole life: a reverse-URI id that is not one of anira's own,
    // anira.v2.custom excepted.
    ANIRA_CAPI_REQUIRE(std::strchr(engine_id, '.') != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: the engine id '%s' is no reverse-URI name (it must contain a "
                       "'.')",
                       engine_id);
    ANIRA_CAPI_REQUIRE(
        std::strncmp(engine_id, k_anira_id_prefix, std::strlen(k_anira_id_prefix)) != 0 ||
            std::strcmp(engine_id, anira::capi::k_v2_custom_engine) == 0,
        err,
        ANIRA_ERROR_INVALID_ARGUMENT,
        "engine: the engine id '%s' carries the prefix \"%s\", which is anira's own (the one "
        "exception is \"%s\", a 2.x custom backend's id)",
        engine_id,
        k_anira_id_prefix,
        anira::capi::k_v2_custom_engine);
    ANIRA_CAPI_REQUIRE(desc != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "engine: NULL desc");
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "engine: NULL out");
    ANIRA_CAPI_REQUIRE(desc->struct_size >= k_engine_desc_head,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: the engine's struct_size %u is below the three leading slots "
                       "{struct_size, abi_version, user_data}",
                       desc->struct_size);
    // Within the caller's struct_size, over the defaults: a slot an older header lacks reads
    // as in ANIRA_ENGINE_DESC_INIT.
    anira_engine_desc value = ANIRA_ENGINE_DESC_INIT;
    std::memcpy(&value, desc, std::min<size_t>(desc->struct_size, sizeof(anira_engine_desc)));
    value.struct_size = sizeof(anira_engine_desc);
    ANIRA_CAPI_REQUIRE(!ANIRA_FAILED(anira_check_abi(value.abi_version)),
                       err,
                       ANIRA_ERROR_ABI_VERSION,
                       "engine: the engine was compiled against ABI 0x%08x, which this library "
                       "does not serve",
                       value.abi_version);
    ANIRA_CAPI_REQUIRE((value.flags & ~k_engine_flags) == 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: the engine's flags 0x%x carry a bit this library does not "
                       "define (ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | ANIRA_ENGINE_FLAG_REALTIME_SAFE "
                       "| ANIRA_ENGINE_FLAG_DYNAMIC_TIME | ANIRA_ENGINE_FLAG_STATE_ALIAS is 0x%x)",
                       value.flags,
                       k_engine_flags);
    ANIRA_CAPI_REQUIRE(value.process != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: the engine's process is NULL; the engine call is the one "
                       "required slot of anira_engine_desc");
    ANIRA_CAPI_REQUIRE(value.consumed_kinds != nullptr || value.num_consumed_kinds == 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: the engine's consumed_kinds is NULL with a count of %u",
                       value.num_consumed_kinds);
    for (uint32_t i = 0; i < value.num_consumed_kinds; ++i) {
        ANIRA_CAPI_REQUIRE(value.consumed_kinds[i] != nullptr,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "engine: the engine's consumed_kinds[%u] is NULL",
                           i);
    }
    ANIRA_CAPI_REQUIRE(value.providers != nullptr || value.num_providers == 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "engine: the engine's providers is NULL with a count of %u",
                       value.num_providers);
    for (uint32_t i = 0; i < value.num_providers; ++i) {
        ANIRA_CAPI_REQUIRE(value.providers[i] != nullptr && value.providers[i][0] != '\0',
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "engine: the engine's providers[%u] is NULL or empty",
                           i);
        ANIRA_CAPI_REQUIRE(!anira::capi::reserved_provider_word(value.providers[i]),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "engine: the engine's providers[%u] '%s' %s",
                           i,
                           value.providers[i],
                           anira::capi::k_reserved_provider_reason);
    }
    // The carrier copies the id, the kinds and the providers.
    *out = new anira_custom_engine{
        .m_carrier = std::make_shared<anira::capi::EngineCarrier>(std::string(engine_id), value)};
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

void ANIRA_CALL anira_custom_engine_destroy(anira_custom_engine* engine) ANIRA_NOEXCEPT try {
    delete engine;
} catch (...) { anira::capi::report_void_failure(__func__); }

void ANIRA_CALL anira_custom_engine_detach(anira_custom_engine* engine) ANIRA_NOEXCEPT try {
    if (engine == nullptr || engine->m_carrier == nullptr) { return; }
    engine->m_detached = engine->m_carrier;
    // The last reference releases the engine here; the handle then names nothing.
    engine->m_carrier.reset();
} catch (...) { anira::capi::report_void_failure(__func__); }

anira_status ANIRA_CALL anira_pipeline_add_engine(anira_pipeline* pipeline,
                                                  const anira_custom_engine* engine,
                                                  anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(pipeline != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: NULL pipeline");
    ANIRA_CAPI_REQUIRE(engine != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "pipeline: NULL engine");
    // A detached handle names its engine while something holds it.
    const std::shared_ptr<const anira::capi::EngineCarrier> carrier = engine->carrier();
    ANIRA_CAPI_REQUIRE(carrier != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_STATE,
                       "pipeline: the engine was released: the detached handle names an engine "
                       "no pipeline, handler or loaded model holds any more");
    // One engine per id in a pipeline, since the id is how its model entries name the engine;
    // the engine itself may sit in several pipelines, under its one id.
    const std::string& id = carrier->id();
    for (const std::shared_ptr<const anira::capi::EngineCarrier>& added : pipeline->m_engines) {
        ANIRA_CAPI_REQUIRE(added != carrier,
                           err,
                           ANIRA_ERROR_INVALID_STATE,
                           "pipeline: the engine '%s' is already added to this pipeline",
                           id.c_str());
        ANIRA_CAPI_REQUIRE(added->id() != id,
                           err,
                           ANIRA_ERROR_INVALID_STATE,
                           "pipeline: the pipeline already has an engine '%s', another object; "
                           "the engines of one pipeline need distinct ids",
                           id.c_str());
    }
    pipeline->m_engines.push_back(carrier);
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_pipeline_capabilities_backends(const anira_pipeline* pipeline,
                                                             const anira_context* context,
                                                             uint32_t element_size,
                                                             uint32_t* count,
                                                             anira_backend_id* out) ANIRA_NOEXCEPT
    try {
    if (pipeline == nullptr || context == nullptr || count == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    // The context's rows first, then the custom engines' (their queries run here); a failed
    // query is a StatusError the firewall returns as its status.
    const anira::capi::CustomRows custom = anira::capi::custom_rows(*context, *pipeline);
    std::vector<anira_backend_id> rows;
    {
        const std::scoped_lock<std::mutex> lock(context->m_capabilities.m_mutex);
        rows = context->m_capabilities.m_backends;
    }
    rows.insert(rows.end(), custom.m_backends.begin(), custom.m_backends.end());
    return anira::capi::enumerate_records(rows, element_size, count, out);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_pipeline_capabilities_edge(const anira_pipeline* pipeline,
                                                         const anira_context* context,
                                                         anira_edge_info* edge) ANIRA_NOEXCEPT try {
    if (pipeline == nullptr || context == nullptr || edge == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (edge->struct_size < anira::capi::k_edge_info_baseline) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (edge->from_engine_id == nullptr && edge->to_engine_id == nullptr) {
        // No custom engine end: the context's registry answers.
        return anira_capabilities_edge(anira_context_capabilities(context), edge);
    }
    // A custom engine end: the pipeline's rows, two per custom engine on a provider usable here
    // (custom_rows; the engines' queries run here), matched by both ends; anything else has no
    // row.
    anira::capi::CustomRows rows = anira::capi::custom_rows(*context, *pipeline);
    for (anira_edge_info& listed : rows.m_edges) {
        if (!anira::capi::same_ends(listed, *edge)) { continue; }
        // This row's memory kind alone (a device provider's, the context's kept answer).
        anira::capi::complete_custom_edge(*context, listed);
        std::memcpy(edge, &listed, std::min<size_t>(edge->struct_size, sizeof(anira_edge_info)));
        return ANIRA_OK;
    }
    return ANIRA_ERROR_EDGE_UNREACHABLE;
} catch (...) { return translate_exception(nullptr, __func__); }

void ANIRA_CALL anira_pipeline_destroy(anira_pipeline* pipeline) ANIRA_NOEXCEPT try {
    delete pipeline;
} catch (...) { anira::capi::report_void_failure(__func__); }

// ==== the handler: create, destroy, prepare, the plan report ================================

anira_status ANIRA_CALL anira_handler_create(anira_context* context,
                                             const anira_pipeline* pipeline,
                                             anira_handler** out,
                                             anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(context != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL context");
    ANIRA_CAPI_REQUIRE(pipeline != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL pipeline");
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "handler: NULL out");
    ANIRA_CAPI_REQUIRE(pipeline->m_has_inference,
                       err,
                       ANIRA_ERROR_CONFIG,
                       "handler: the pipeline has no inference stage "
                       "(anira_pipeline_add_inference)");
    // The structural check with no contract, variant by variant: the tensors, the axes, the
    // layouts, the named candidates against this build and the pipeline's registrations, the
    // extension walk over the model and its specs; a variant no candidate matches is CONFIG
    // here, and so is a variant of another form than the first (the contract-less derivation;
    // prepare compares again under the contract). Nothing loads: the models load at prepare,
    // where the session needs the contract.
    const anira::capi::ProcessorFacts processors =
        anira::capi::processor_facts(pipeline->m_processor.get());
    const anira::capi::EngineFacts engines = anira::capi::engine_facts(pipeline->m_engines);
    std::vector<anira::capi::Derived> variants =
        validate_variants(*pipeline, nullptr, processors, engines);
    // The custom engines' queries run here, on the main thread, and the handler keeps their
    // answers for its prepares.
    anira::capi::QueryAnswers answers;
    for (size_t variant = 0; variant < variants.size(); ++variant) {
        check_providers(*context,
                        *pipeline,
                        variant,
                        variants[variant],
                        answers,
                        anira::capi::QueryUse::Ask);
    }
    check_option_sets(*context, *pipeline, answers);
    // Every other engine of the pipeline that declares providers is asked too, whether a plan
    // of this handler reaches it or not: of the handler's entries only this one calls a query, and
    // a plan that reaches the engine later (a variant added to the handler) is checked against the
    // answer the handler kept. An engine without a list has no bit its query could clear and is not
    // asked. A query that fails fails the create, as for an engine a plan reaches.
    for (const std::shared_ptr<const anira::capi::EngineCarrier>& engine : pipeline->m_engines) {
        if (engine->providers().empty()) { continue; }
        static_cast<void>(anira::capi::ask_query(*context, *engine, answers));
    }
    // The form of the stream: the first variant's, which every other one has.
    const anira::capi::Derived& derived = variants.front();

    // The ports, one per tensor of either list of the first variant (every variant has the same
    // lists, and so has the copy below), made with the handler.
    auto handler = std::make_unique<anira_handler>(pipeline->m_variants[0].m_inputs.size(),
                                                   pipeline->m_variants[0].m_outputs.size());
    handler->m_pipeline = anira_pipeline(*pipeline);
    handler->m_query_answers = std::move(answers);
    // The ports (build_ports): the arm by the spec's role, and the copy fixes the specs, so no
    // arm ever changes. From here on the two Static entries work, prepared or not; no entry of
    // the handler carries a State tensor.
    const anira_model_config& model = handler->m_pipeline.m_variants[0];
    build_ports(model, derived, handler->m_input_ports, handler->m_output_ports);
    check_stream_ports(derived, *handler, "anira_handler_create");
    // The slot counts, the lengths of the model config's two lists: the bound of every entry
    // that names a slot, the two Static entries on an unprepared handler included.
    handler->m_num_inputs = static_cast<uint32_t>(model.m_inputs.size());
    handler->m_num_outputs = static_cast<uint32_t>(model.m_outputs.size());
    // The names of the slot signature: the handler's own copy of every tensor's canonical name
    // (the same in every variant), which the records of the real-time entries name a slot by.
    for (size_t slot = 0; slot < model.m_inputs.size(); ++slot) {
        handler->m_signature.m_inputs.m_names[slot] = model.m_inputs[slot].m_name;
    }
    for (size_t slot = 0; slot < model.m_outputs.size(); ++slot) {
        handler->m_signature.m_outputs.m_names[slot] = model.m_outputs[slot].m_name;
    }
    // A handler counts as a user of the core (anira_shutdown refuses while one lives) and
    // holds its context's memory until destroy.
    anira::Core::register_handler();
    anira::capi::context_add_ref(context);
    handler->m_context = context;
    *out = handler.release();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

void ANIRA_CALL anira_handler_destroy(anira_handler* handler) ANIRA_NOEXCEPT try {
    if (handler == nullptr) { return; }
    // The session goes first: in-flight work drains, the pool joins with the last session of
    // this copy (the !loader-lock tag). Then the processor, the report and the plan table;
    // the contract snapshot and the derivation go with the handler. Under the control lock,
    // which a control entry on another thread holds until it is done; given back before the
    // handler, and the lock with it, is deleted. A destroy from inside a callback of a control
    // entry of this handler, or from inside one of its driver-thread entries (a processor's
    // phase or hook, the miss callback), would free the handler under that entry, and one on an
    // inference thread inside a chunk of the handler's session would wait for that chunk in the
    // session's quiesce: it does nothing, and says so (the entry has no status to return).
    if (holds_control(*handler)) {
        ANIRA_LOG_ERROR(anira::log_group::k_capi,
                        "anira_handler_destroy: called from inside a callback of a control entry "
                        "of the same handler, which runs on this thread; nothing is destroyed");
        return;
    }
    if (inside_driver_entry(*handler)) {
        ANIRA_LOG_ERROR(anira::log_group::k_capi,
                        "anira_handler_destroy: called from inside a driver-thread entry of the "
                        "same handler (a processor's phase or hook, or the miss callback); "
                        "nothing is destroyed");
        return;
    }
    if (inside_chunk(*handler)) {
        ANIRA_LOG_ERROR(anira::log_group::k_capi,
                        "anira_handler_destroy: called on an inference thread inside a chunk of "
                        "the same handler's session (a processor's inference hook, or an "
                        "engine's call), which the destroy would wait for; nothing is destroyed");
        return;
    }
    {
        const ControlScope control(*handler);
        unprepare(*handler);
    }
    // create registers the handler with the core and add-refs the context together.
    if (handler->m_context != nullptr) {
        anira::Core::unregister_handler();
        anira::capi::context_release(handler->m_context);
    }
    delete handler;
} catch (...) { anira::capi::report_void_failure(__func__); }

anira_status ANIRA_CALL anira_handler_prepare(anira_handler* handler,
                                              const anira_contract* contract,
                                              anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(handler != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL handler");
    ANIRA_CAPI_REQUIRE(contract != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL contract");
    ANIRA_CAPI_REQUIRE(handler->m_audio_nodes.load(std::memory_order_acquire) == 0,
                       err,
                       ANIRA_ERROR_INVALID_STATE,
                       "handler: %u audio node(s) stream through it, whose render callback may "
                       "be inside a process call; re-prepare through the node "
                       "(anira_em_audio_node_prepare), which holds the callback off",
                       handler->m_audio_nodes.load(std::memory_order_relaxed));
    anira::capi::prepare_or_unprepare(*handler, *contract);
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

const anira_plan_report* ANIRA_CALL anira_handler_plan_report(const anira_handler* handler)
    ANIRA_NOEXCEPT {
    if (handler == nullptr || !handler->m_prepared.load(std::memory_order_acquire)) {
        return nullptr;
    }
    // One load of the handler's own atomic, which prepare stored before the flag above: never
    // a read of the session.
    return handler->m_published_report.load(std::memory_order_acquire);
}

uint32_t ANIRA_CALL anira_handler_num_entries(const anira_handler* handler) ANIRA_NOEXCEPT {
    if (handler == nullptr || !handler->m_prepared.load(std::memory_order_acquire)) { return 0U; }
    return handler->m_num_entries.load(std::memory_order_relaxed);
}

uint32_t ANIRA_CALL anira_plan_report_num_plans(const anira_plan_report* report) ANIRA_NOEXCEPT {
    return report != nullptr ? static_cast<uint32_t>(report->m_plans.size()) : 0U;
}

anira_status ANIRA_CALL anira_plan_report_plans(const anira_plan_report* report,
                                                uint32_t element_size,
                                                uint32_t* count,
                                                anira_plan_info* out) ANIRA_NOEXCEPT try {
    if (report == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return enumerate_rows(report->m_plans, k_plan_info_head, element_size, count, out);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_plan_report_slots(const anira_plan_report* report,
                                                uint32_t plan,
                                                anira_bool inputs,
                                                uint32_t element_size,
                                                uint32_t* count,
                                                anira_plan_slot* out) ANIRA_NOEXCEPT try {
    if (report == nullptr || plan >= report->m_plans.size()) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const std::vector<anira_plan_slot>& rows =
        inputs != 0 ? report->m_inputs[plan] : report->m_outputs[plan];
    return enumerate_rows(rows, k_plan_slot_head, element_size, count, out);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_plan_report_exts(const anira_plan_report* report,
                                               uint32_t plan,
                                               uint32_t element_size,
                                               uint32_t* count,
                                               anira_plan_ext* out) ANIRA_NOEXCEPT try {
    if (report == nullptr || plan >= report->m_plans.size()) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    return enumerate_rows(report->m_exts[plan], k_plan_ext_head, element_size, count, out);
} catch (...) { return translate_exception(nullptr, __func__); }

// ==== the variants of a handler ===============================================================
// Control entries: under the handler's control lock, which a control entry on another thread
// holds until it is done, and refused from inside a callback of one (refuse_reentry).
// They run beside the playing stream of a prepared handler.

anira_status ANIRA_CALL anira_handler_add_variant(anira_handler* handler,
                                                  const anira_model_config* model,
                                                  uint32_t* variant,
                                                  anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(handler != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL handler");
    ANIRA_CAPI_REQUIRE(model != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "handler: NULL model");
    ANIRA_CAPI_REQUIRE(variant != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL variant");
    refuse_reentry(*handler, __func__);
    const ControlScope control(*handler);
    // A session exists exactly while the handler is prepared (unprepare releases it).
    size_t index = 0;
    if (handler->m_manager != nullptr) {
        index = add_variant_live(*handler, *model);
    } else if (handler->m_jobs != nullptr) {
        index = add_variant_async(*handler, *model);
    } else {
        index = add_variant_unprepared(*handler, *model);
    }
    *variant = static_cast<uint32_t>(index);
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_handler_remove_variant(anira_handler* handler,
                                                     uint32_t variant,
                                                     anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(handler != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "handler: NULL handler");
    refuse_reentry(*handler, __func__);
    const ControlScope control(*handler);
    if (has_session(*handler)) {
        remove_variant_live(*handler, variant);
    } else {
        remove_variant_unprepared(*handler, variant);
    }
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }
